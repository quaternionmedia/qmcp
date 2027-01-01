# Tools

Tools are the **primary capability exposed by the MCP server**.

In this system:
- Tools are **stateless**
- Tools are **pure functions where possible**
- Tools do not orchestrate or call other tools

There are no persistent "agents".
Planner, executor, and reviewer are simply tools with different roles.

---

## Tool Discovery

### Endpoint

```
GET /v1/tools
```

### Example Response

```json
{
  "tools": [
    {
      "name": "echo",
      "description": "Echo the input message back. Useful for testing.",
      "input_schema": {
        "type": "object",
        "properties": {
          "message": {"type": "string", "description": "The message to echo back"}
        },
        "required": ["message"]
      },
      "reads_only": false
    },
    {
      "name": "planner",
      "description": "Create a step-by-step execution plan from a goal.",
      "input_schema": {
        "type": "object",
        "properties": {
          "goal": {"type": "string", "description": "The goal to create a plan for"},
          "context": {"type": "string", "description": "Optional context to inform planning"}
        },
        "required": ["goal"]
      }
    }
  ]
}
```

---

## Tool Invocation

### Endpoint

```
POST /v1/tools/{tool_name}
```

### Request Example

```json
{
  "input": {
    "goal": "Deploy a new service"
  },
  "correlation_id": "req-123"
}
```

### Response Example

```json
{
  "result": {
    "goal": "Deploy a new service",
    "steps": [
      {"step": 1, "action": "Analyze requirements"},
      {"step": 2, "action": "Identify dependencies"},
      {"step": 3, "action": "Create execution order"},
      {"step": 4, "action": "Validate plan"}
    ],
    "estimated_steps": 4
  },
  "error": null,
  "invocation_id": "08aa2d53-50b9-49d0-afad-61b95f9dd39a"
}
```

Every invocation returns an `invocation_id` for audit and tracing.

---

## Invocation History

All tool invocations are logged to the database for audit.
Pass `X-Correlation-ID` to tie invocations back to higher-level workflows.

### List Invocations

```
GET /v1/invocations?tool_name=echo&status=success&limit=50
```

### Get Single Invocation

```
GET /v1/invocations/{invocation_id}
```

### Response Example

```json
{
  "id": "08aa2d53-50b9-49d0-afad-61b95f9dd39a",
  "tool_name": "echo",
  "input_params": {"message": "hello"},
  "result": "hello",
  "status": "success",
  "duration_ms": 1,
  "created_at": "2026-01-18T12:00:00Z",
  "completed_at": "2026-01-18T12:00:00Z",
  "correlation_id": null,
  "door": "http"
}
```

### The door a call came through

Every way to a tool ends at `POST /v1/tools/{name}`, and the request may name
the door it came through in `door`:

| `door` | The caller |
|---|---|
| `http` | The route called directly, and any call that names no door |
| `mcp` | `qmcp_mcp.py`, qmcp's MCP server on stdio |
| `toolset` | `QMCPToolset`, the PydanticAI toolset |
| `protocol` | An act a turn of the Agent Host Protocol started |
| `act` | An act any other instruction started: one spoken, typed, sent from a page or taken from the queue |

A request may also name `act`, the id of the instruction whose act makes the
call. The `scripted` runtime names it. It is the caller's word too: a tool
that acts on it checks that instruction's own record, as `family_fire` does
([family.md](integrations/family.md)).

`qmcp_mcp.py` and `QMCPToolset` each name their own. Any other word is refused
with 422. The door is the caller's word: the server records it and does not
verify it, and it says nothing of who called or from where. A row the server
wrote itself, as a self-check does, has no door.

`tests/test_tool_doors.py` calls each family tool through each of the first
three and holds the answers equal.

---

## Tool Design Rules

All tools must:

1. Accept a single JSON payload (`input` field)
2. Return a JSON-serializable result
3. Be deterministic when possible
4. Avoid side effects unless explicitly required
5. Be stateless

---

## Built-in Tools

### echo

**Purpose:** Echo the input message back. Useful for testing connectivity.

**Input:**
```json
{"message": "Hello, MCP!"}
```

**Output:**
```json
"Hello, MCP!"
```

### planner

**Purpose:** Create a high-level execution plan from a goal.

**Input:**
```json
{"goal": "Deploy a new service", "context": "Production environment"}
```

**Output:**
```json
{
  "goal": "Deploy a new service",
  "steps": [
    {"step": 1, "action": "Analyze requirements"},
    {"step": 2, "action": "Identify dependencies"},
    {"step": 3, "action": "Create execution order"},
    {"step": 4, "action": "Validate plan"}
  ],
  "estimated_steps": 4
}
```

### executor

**Purpose:** Execute an approved plan. Returns execution summary.

**Input:**
```json
{"plan": {"steps": [...]}, "dry_run": true}
```

**Output:**
```json
{
  "mode": "dry_run",
  "steps_executed": 4,
  "results": [...],
  "success": true
}
```

### reviewer

**Purpose:** Review results and provide a summary assessment.

**Input:**
```json
{"result": {...}, "criteria": ["completeness", "correctness"]}
```

**Output:**
```json
{
  "reviewed_result": {...},
  "checks": [...],
  "overall_status": "approved",
  "recommendation": "Proceed with next steps"
}
```

---

## alfred Tools

`alfred_projects`, `alfred_project`, `alfred_templates`, `alfred_render_enqueue`,
`alfred_render_status`, `alfred_render_deliver`, `alfred_health`,
`alfred_captions`, `alfred_captions_transcribe`, `alfred_captions_set`,
`alfred_cues_set`, `alfred_recipes`, `alfred_drafts`, `alfred_drafts_status`
and `alfred_drafts_drop` drive
alfred, a self-hosted video editor, over its HTTP API;
[integrations/alfred.md](integrations/alfred.md) is their reference.

Each call is a request or two to alfred, made inline with a short timeout. A
transcription is started by one call and followed by others, never waited for
inside one. A delivery is the exception: it waits up to
`QMCP_ALFRED_DELIVER_TIMEOUT`, because alfred answers only once the whole
render is copied or uploaded. The tools keep alfred's token between calls, so a
call does not log in again.

---

## apothecary Tools

`apothecary_parts`, `apothecary_part`, `apothecary_sites`, `apothecary_site`,
`apothecary_jobs`, `apothecary_job` and `apothecary_health` read apothecary,
the workshop's parts and machines, over its HTTP API;
[integrations/apothecary.md](integrations/apothecary.md) is their reference.

Each call is one GET to apothecary, made inline with a short timeout. No tool
writes.

---

## looksatwords Tools

`looksatwords_conversations`, `looksatwords_conversation`,
`looksatwords_transcript`, `looksatwords_collections`,
`looksatwords_collection` and `looksatwords_health` read looksatwords, the
conversations it has analysed and what was in them, over its HTTP API;
[integrations/looksatwords.md](integrations/looksatwords.md) is their
reference.

No tool writes. A transcript one of them returns is kept with its invocation.

---

## dossier Tools

`dossier_projects`, `dossier_project`, `dossier_docs` and `dossier_health`
read dossier, the projects it tracks and what it holds on each, over its HTTP
API; [integrations/dossier.md](integrations/dossier.md) is their reference.

No tool writes, syncs, or has dossier ask GitHub.

---

## Repository Tools

`repository_facts`, `repository_successor`, `repository_references`,
`repository_archive_proposal` and `repository_triage` say what the host and a
clone hold on one repository, computed with no model;
[integrations/repository.md](integrations/repository.md) is their reference.

No tool writes. The proposal names the act of archiving, which a person makes.

---

## codecartographer Tools

`codecartographer_projects`, `codecartographer_project`,
`codecartographer_families`, `codecartographer_constructs`,
`codecartographer_construct` and `codecartographer_sources` read
codecartographer, the projects it can draw and how languages write a
construct, over its HTTP API;
[integrations/codecartographer.md](integrations/codecartographer.md) is their
reference.

No tool has it parse a repository or open a path.

---

## Family Tools

`family_identity`, `family_deliveries` and `family_member` read a family's
hub over the routes `family/1` gives every hub;
[integrations/family.md](integrations/family.md) is their reference.

Each call is a GET to a hub named in `QMCP_FAMILY_HUBS`, made inline with a
short timeout.

`family_fire` fires a cue at a hub. Its first call asks a person on the human
queue and returns; a later call fires what that request holds, once the queue
holds `approve` for it. No call waits for the person.

---

## What Tools Must NOT Do

- ❌ Call other tools
- ❌ Store global state
- ❌ Block on human input
- ❌ Perform orchestration logic
- ❌ Make autonomous decisions

---

### A tool that only reads

Each definition carries `reads_only`. It is true when the tool's registration
says the tool reads from a service qmcp is configured with and changes nothing
there: the alfred, apothecary, looksatwords, dossier,
codecartographer, family and repository tools that list or look something up.
False says only that nothing declared it, so `echo`, which changes nothing
either, is published as false. The mark is the registration's word. Nothing
checks a handler against it, so a tool marked wrongly is published wrongly.

The local runtime offers its model every tool published with the mark, and no
other ([voice.md](integrations/voice.md), *The local runtime*).

## Adding Custom Tools

[changing-tools.md](changing-tools.md) is the protocol for adding, changing or
removing one, and [contributing.md](contributing.md) sets up the clone.

```python
from qmcp.tools import tool_registry

@tool_registry.register(
    name="my_tool",
    description="What this tool does",
    reads_only=True,  # only for a tool that reads from a service and changes nothing
    input_schema={
        "type": "object",
        "properties": {
            "param": {"type": "string"}
        },
        "required": ["param"],
    },
)
def my_tool(params: dict) -> Any:
    return params.get("param")
```
