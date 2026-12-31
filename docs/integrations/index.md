# Integrations

QMCP integrates with external libraries to provide a complete agent development stack while avoiding duplication of maintained functionality.

## Philosophy

QMCP follows a "best of both worlds" approach:

1. **Use PydanticAI** for agent runtime, typed tools, and output validation
2. **Keep QMCP** for audit trails, HITL, model metadata, and multi-agent topologies

This hybrid architecture leverages actively-maintained libraries while preserving QMCP's unique production features.

## Available Integrations

### [PydanticAI](pydantic-ai.md)

LLM agent framework for Python. Provides:
- Agent execution with dependency injection
- Typed tool definitions with auto-generated schemas
- Output validation against Pydantic models
- Streaming and retry support
- Message history management

**Status**: Production-ready

```python
from qmcp.integrations.pydantic_ai import create_agent, QMCPToolset

agent = create_agent(
    Models.CLAUDE_SONNET_4,
    toolsets=[QMCPToolset()],
)
```

### [Voice](voice.md)

Answers a pending human-in-the-loop request by speech instead of by typing.
Provides:
- `VoiceApprovalLoop`, speaking a prompt and submitting the transcribed reply
- A yes/no parse tolerant of transcript punctuation and casing
- Option selection that reads a request's `options` rather than their order
- A retry budget, so an ambiguous answer is re-asked rather than guessed

Speech-to-text is delegated over HTTP to a speech engine. The
[vox](https://github.com/quaternionmedia/vox) seam states the contract and
names no engine; `vox.adapters.joe` names the one this uses by default. vox is
vendored as a submodule at `vendor/vox`.

**Status**: Works end to end; `run_forever` is not bounded on an idle queue.

```python
from qmcp.integrations.voice import VoiceApprovalLoop
from vox import HttpSTT
from vox.adapters import JOE
from vox.adapters.pyttsx3 import Pyttsx3TTS

stt = HttpSTT("http://127.0.0.1:8000", contract=JOE)
VoiceApprovalLoop(stt=stt, tts=Pyttsx3TTS()).run_once("deploy-001")
```

### [alfred](alfred.md)

Drives alfred, a self-hosted video editor, over its HTTP API. Provides:
- `alfred_projects`, `alfred_project` and `alfred_templates`: what alfred holds, a
  project's saved timeline included
- `alfred_render_enqueue`, `alfred_render_status` and `alfred_render_deliver`:
  a saved timeline or an explicit EDL rendered, followed to a download link,
  and sent to a destination alfred offers
- `alfred_cues_set`: a project's timeline marked, for its editor to draw
- `alfred_captions`, `alfred_captions_transcribe` and `alfred_captions_set`: a
  project's captions read, transcribed by alfred's audio engine, and corrected
- `alfred_health`: whether alfred has a renderer running and an audio engine
  answering
- `examples/flows/alfred_render.py`: a render put to a person for approval
- `examples/flows/alfred_caption_render.py`: the transcript put to a person
  before it is burned in, then the render, then delivery on approval when asked
  for
- `examples/flows/alfred_excerpts.py`: a long recording's transcript cut into
  chapters and the stretches that stand alone, each put to a person, each
  approved one rendered as an excerpt of its own with its captions, and put to
  a person again with its link

Configured by the `QMCP_ALFRED_*` settings; imports nothing from alfred.

**Status**: Tested against a stand-in alfred, as walkthrough pages 10, 11 and
12 show; a running alfred is checked by hand.

### [apothecary](apothecary.md)

Reads apothecary, the workshop's parts and machines, over its HTTP API.
Provides:
- `apothecary_parts` and `apothecary_part`: the parts library, and one part
  with its size, its parameters and what it needs bought
- `apothecary_sites` and `apothecary_site`: the sites, and one site's
  structures with their status and build volume
- `apothecary_jobs` and `apothecary_job`: the jobs machines ran or are running
- `apothecary_health`: whether apothecary answers

Configured by `QMCP_APOTHECARY_URL`; imports nothing from apothecary. Every
tool reads.

**Status**: Tested against a stand-in holding an apothecary's own answers; a
running apothecary is checked by hand.

### [looksatwords](looksatwords.md)

Reads looksatwords, which analyses conversations, over its HTTP API: the
conversations and collections it holds, who spoke, the topics, the tangents,
and what was said. Configured by `QMCP_LOOKSATWORDS_URL`. Every tool reads.

**Status**: Tested against a stand-in holding looksatwords' own answers.

### [dossier](dossier.md)

Reads dossier, which tracks projects, over its HTTP API: the projects, one
project's version, dependencies and open work, and what its documentation
says. Configured by `QMCP_DOSSIER_URL`. Every tool reads.

**Status**: Tested against a stand-in holding dossier's own answers.

### [Repository triage](repository.md)

Answers what a person asks before archiving a repository: whether it is
empty, which like-named repository holds work, what a clone still names it
in, and the exact act. The host is asked through `gh`. No tool changes
anything, and no model is asked.

**Status**: Tested against a stand-in for `gh` that answers in its shapes.

### [codecartographer](codecartographer.md)

Reads codecartographer over its HTTP API: the projects on its map, their
families and capabilities, and how each language writes a construct.
Configured by `QMCP_CODECARTOGRAPHER_URL`. Every tool reads.

**Status**: Tested against a stand-in holding codecartographer's own answers.

### [Family hubs](family.md)

Reads a family's hub over the routes `family/1` gives every hub. Provides:
- `family_identity`: what a hub says it is
- `family_deliveries`: a hub's members, and what became of each recent delivery
- `family_member`: one member, with the last delivery that named it and, for a
  member the hub pushes to, its state

- `family_fire`: a cue fired at a hub, once a person approves it on the human
  queue

Configured by `QMCP_FAMILY_HUBS`, which names each hub; imports nothing from
hearth. `family_fire` is the one tool that writes.

**Status**: Tested against a hub in each shape one takes, built from hearth's
coordinator; a running hub is checked by hand.

### [Agent Host Protocol](agent-host-protocol.md)

Speaks the Agent Host Protocol on both sides. Provides:
- `--runtime ahp`: a host that speaks the protocol, as one of qmcp's runtimes
- `/v1/ahp`: a WebSocket the protocol's clients attach to, where a session
  runs one of qmcp's runtimes and a turn is an instruction acted on

Consent stays on the human queue in both roles, and a turn over the protocol
runs under the act's default budget.

**Status**: Each role is tested against a stand-in in the same process, and
the two against each other. Neither has run against another program's host or
client.

## Decision Matrix

When to use what:

| Need | Use |
|------|-----|
| Run an LLM agent | PydanticAI via `create_agent()` |
| Define typed tools for agents | PydanticAI `@agent.tool` |
| Expose tools via HTTP | QMCP `tool_registry` |
| Audit all tool calls | QMCP MCP Server |
| Human approval workflow | QMCP human request API |
| Answer an approval by speaking | QMCP `integrations.voice` over vox |
| Render a video project, behind approval | QMCP `alfred_*` tools and the `alfred-render` flow |
| Caption a video project, the transcript read before it is burned in | QMCP `alfred_captions*` tools and the `alfred-caption-render` flow |
| Model pricing/limits | QMCP `Models` registry |
| Multi-agent patterns | QMCP Topologies |
| Structured output | PydanticAI `output_type` |
| Token limits | PydanticAI `UsageLimits` |
| Persistent memory | QMCP `MemoryMixin` |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Your Application                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────┐     ┌─────────────────────┐       │
│  │   PydanticAI Agent  │────▶│    QMCP Topologies  │       │
│  │   (Runtime)         │     │    (Orchestration)  │       │
│  └─────────────────────┘     └─────────────────────┘       │
│           │                           │                     │
│           ▼                           ▼                     │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              QMCP Model Registry                     │   │
│  │   (Pricing, Limits, Capabilities, Fallbacks)        │   │
│  └─────────────────────────────────────────────────────┘   │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │           QMCP MCP Server (FastAPI)                  │   │
│  │   (Audit Trail, HITL, Metrics)                       │   │
│  └─────────────────────────────────────────────────────┘   │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │         QMCPToolset (PydanticAI Adapter)             │   │
│  │   (Connect agents to QMCP server)                    │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Future Integrations

Planned integrations:

| Integration | Purpose | Status |
|-------------|---------|--------|
| LangChain | Alternative agent framework | Planned |
| Instructor | Structured extraction | Considered |
| Marvin | AI functions | Considered |
