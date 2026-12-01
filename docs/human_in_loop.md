# Human-in-the-Loop (HITL) Guide

This document describes the Human-in-the-Loop capabilities of the QMCP server.

## Overview

HITL enables AI-driven workflows to pause and request human input before proceeding with critical operations. This is essential for:

- **Approval workflows**: Deploy to production, delete resources, send emails
- **Input collection**: Gather additional context, clarify ambiguous requests
- **Review checkpoints**: Validate AI-generated content before publication

## Architecture

```
┌─────────────┐     1. Create Request     ┌─────────────┐
│   Client    │ ──────────────────────────▶│    QMCP     │
│  (Metaflow) │                            │   Server    │
└─────────────┘                            └─────────────┘
      │                                           │
      │         2. Poll for Response              │
      │ ◀────────────────────────────────────────┤
      │                                           │
      │                                     ┌─────────────┐
      │                                     │   Human     │
      │                                     │  Operator   │
      │                                     └─────────────┘
      │                                           │
      │                                    3. Submit Response
      │                                           │
      │         4. Receive Response               ▼
      │ ◀────────────────────────────────────────┤
      ▼                                           │
┌─────────────┐                            ┌─────────────┐
│  Continue   │                            │  Response   │
│  Workflow   │                            │   Stored    │
└─────────────┘                            └─────────────┘
```

## API Reference

### Create a Human Request

```http
POST /v1/human/requests
Content-Type: application/json

{
  "id": "approve-deploy-001",
  "request_type": "approval",
  "prompt": "Approve deployment to production?",
  "options": ["approve", "reject"],
  "timeout_seconds": 3600,
  "context": {
    "service": "api-gateway",
    "environment": "production",
    "commit": "abc123"
  },
  "correlation_id": "flow-123"
}
```

**Response (201 Created):**
```json
{
  "id": "approve-deploy-001",
  "request_type": "approval",
  "prompt": "Approve deployment to production?",
  "status": "pending",
  "created_at": "2026-01-18T22:00:00Z",
  "expires_at": "2026-01-18T23:00:00Z"
}
```

### List Human Requests

```http
GET /v1/human/requests?status=pending&request_type=approval&limit=50
```

**Response:**
```json
{
  "requests": [
    {
      "id": "approve-deploy-001",
      "request_type": "approval",
      "prompt": "Approve deployment to production?",
      "status": "pending",
      "created_at": "2026-01-18T22:00:00Z",
      "expires_at": "2026-01-18T23:00:00Z"
    }
  ],
  "count": 1
}
```

### Get a Single Request

```http
GET /v1/human/requests/approve-deploy-001
```

**Response (with response):**
```json
{
  "request": {
    "id": "approve-deploy-001",
    "request_type": "approval",
    "prompt": "Approve deployment to production?",
    "options": ["approve", "reject"],
    "context": {
      "service": "api-gateway",
      "environment": "production"
    },
    "status": "responded",
    "created_at": "2026-01-18T22:00:00Z",
    "expires_at": "2026-01-18T23:00:00Z"
  },
  "response": {
    "id": "resp-001",
    "request_id": "approve-deploy-001",
    "response": "approve",
    "responded_by": "alice@example.com",
    "created_at": "2026-01-18T22:05:00Z"
  }
}
```

### Submit a Human Response

```http
POST /v1/human/responses
Content-Type: application/json

{
  "request_id": "approve-deploy-001",
  "response": "approve",
  "responded_by": "alice@example.com",
  "response_metadata": {
    "notes": "Reviewed and approved"
  }
}
```

**Response (201 Created):**
```json
{
  "id": "resp-001",
  "request_id": "approve-deploy-001",
  "response": "approve",
  "responded_by": "alice@example.com",
  "created_at": "2026-01-18T22:05:00Z"
}
```

## Request Types

| Type | Description | Typical Use |
|------|-------------|-------------|
| `approval` | Yes/no decision | Deploy, delete, send |
| `input` | Free-form text | Clarification, context |
| `review` | Content validation | Document review, code review |

## Answering by voice

An `approval` request can be answered by speaking rather than by typing
`qmcp human respond`. The prompt is spoken aloud, the reply is transcribed,
and the transcribed answer is submitted through this same API, recorded with
`responded_by` set to `vox`. Nothing else about the request differs.

```bash
qmcp human voice deploy-001     # answer that request
qmcp human voice --forever      # keep answering as new ones arrive
```

An answer that parses as neither yes nor no is re-asked rather than guessed
at, and submits nothing if the retry budget is exhausted.
`docs/integrations/voice.md` covers the setup, the bounds and the caveats.

## Which surface a question is shown on

A person may have several places open that show the queue: a window, a
terminal front end, a page, a session that reads the queue through a tool,
on one machine or several. Each is a surface. The server deals each waiting
question to one of them, so a question is shown first where it can be read
in full and no surface is handed all of them.

**A question says what it needs shown**, in its context, as words:

```json
{"context": {"needs": ["text", "code-graph"]}}
```

A question that says nothing needs `text`. The words are the creator's and
the surfaces' to agree on; the server compares them and gives none a meaning.

**A surface says it attends**, with the device it is on and what it shows:

```bash
curl -X PUT http://localhost:3141/v1/human/surfaces/window:workstation \
  -H "Content-Type: application/json" \
  -d '{"device": "workstation", "shows": ["text", "options", "code-graph"]}'
```

It goes on attending while it says so again inside the lease the answer
states, and `DELETE` on the same address says it has stopped. A name is
lower-case letters, digits and `. _ : -`.

**`GET /v1/human/deal`** lists the surfaces attending, with how many
questions each is dealt, and every waiting question, oldest first, with what
it needs and the surface it is dealt to. `?surface=` lists one surface's.

```json
{
  "surfaces": [
    {"name": "terminal", "device": "workstation", "shows": ["options", "text"], "dealt": 1, "seen_seconds_ago": 2.0},
    {"name": "window:workstation", "device": "workstation", "shows": ["code-graph", "options", "text"], "dealt": 1, "seen_seconds_ago": 0.4}
  ],
  "questions": [
    {"id": "review-001", "needs": ["text"], "surface": "terminal"},
    {"id": "change-014", "needs": ["code-graph", "text"], "surface": "window:workstation"},
    {"id": "spoken-002", "needs": ["voice"], "surface": null}
  ],
  "waiting": 3,
  "undealt": 1,
  "lease_seconds": 30.0
}
```

How a question is dealt:

- to a surface that shows everything it needs, and to none when no attending
  surface does;
- to the surface with the fewest questions among those, the questions fewest
  surfaces can show being dealt first;
- between surfaces with as few, to the one that shows less;
- and it stays there while that surface attends and still shows what it
  needs, so a person reading it does not see it leave.

The deal says where a question is shown first and locks nothing. A question
is answered through `POST /v1/human/responses` from any surface, and the
queue takes the first answer. Attending and reading the deal answer nothing.

The server keeps who attends and what was dealt in memory. A restart
forgets both and deals again. A surface is not told that its deal changed;
it asks. The server does not know that a person is at a surface, or that a
surface shows what it says.

`qmcp_mcp.py` offers both to a session over the Model Context Protocol:
`attend_human_queue` and `human_queue_deal`. Neither answers a question.

## Status Lifecycle

```
pending ─────┬────▶ responded (human submitted response)
             │
             └────▶ expired (timeout elapsed, no response)
```

## Error Responses

| Status | Condition |
|--------|-----------|
| 404 | Request ID not found |
| 409 | Request ID already exists |
| 409 | Already responded (cannot respond twice) |
| 410 | Request has expired |
| 400 | Response not in allowed options |

## Client Integration Example

```python
import httpx
import time

# Create request
response = httpx.post("http://localhost:3141/v1/human/requests", json={
    "id": f"approve-{run_id}",
    "request_type": "approval",
    "prompt": "Deploy to production?",
    "options": ["approve", "reject"],
    "timeout_seconds": 3600,
})
request_id = response.json()["id"]

# Poll for response
while True:
    result = httpx.get(f"http://localhost:3141/v1/human/requests/{request_id}")
    data = result.json()
    
    if data["request"]["status"] == "responded":
        decision = data["response"]["response"]
        if decision == "approve":
            # Continue with deployment
            pass
        else:
            # Abort deployment
            pass
        break
    elif data["request"]["status"] == "expired":
        raise TimeoutError("Human approval timed out")
    
    time.sleep(30)  # Poll every 30 seconds
```

## End-to-End Walkthrough (Live Server)

This mirrors `tests/test_hitl.py::TestHITLWorkflow::test_complete_approval_workflow`.

Start the server in one terminal:

```bash
uv run qmcp serve
```

Then run the workflow in another terminal.

### Bash (curl)

```bash
curl -s -X POST http://localhost:3141/v1/human/requests \
  -H "Content-Type: application/json" \
  -d '{"id":"workflow-001","request_type":"approval","prompt":"Approve deployment to production?","options":["approve","reject"],"context":{"service":"api-gateway","environment":"prod"}}'

curl -s http://localhost:3141/v1/human/requests/workflow-001

curl -s -X POST http://localhost:3141/v1/human/responses \
  -H "Content-Type: application/json" \
  -d '{"request_id":"workflow-001","response":"approve","responded_by":"ops@example.com","response_metadata":{"reason":"Looks good"}}'

curl -s http://localhost:3141/v1/human/requests/workflow-001
```

### PowerShell

```powershell
$create = @{
  id = "workflow-001"
  request_type = "approval"
  prompt = "Approve deployment to production?"
  options = @("approve","reject")
  context = @{ service = "api-gateway"; environment = "prod" }
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://localhost:3141/v1/human/requests -ContentType "application/json" -Body $create
Invoke-RestMethod -Method Get -Uri http://localhost:3141/v1/human/requests/workflow-001

$respond = @{
  request_id = "workflow-001"
  response = "approve"
  responded_by = "ops@example.com"
  response_metadata = @{ reason = "Looks good" }
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://localhost:3141/v1/human/responses -ContentType "application/json" -Body $respond
Invoke-RestMethod -Method Get -Uri http://localhost:3141/v1/human/requests/workflow-001
```

## Where a request comes from, when a model produced it

The API above takes a request from anything that can post one. **When the thing
being reviewed is a model's output, it arrives through one seam and not through
that endpoint directly** -- `qmcp/governed.py`.

    in -> budget -> model -> bound -> draft -> a person
            |                  |
            v                  v
         refused            stopped

A fixed sequence of total stages around exactly one call to something with no
halting guarantee: budgeted before it through `qmcp.spend`, bounded after it,
and ending here. `governed.queued(outcome)` builds the `POST
/v1/human/requests` payload above and does nothing with it. **Building it is not
posting it, and posting it is not answering it.**

Three things follow that a caller of this API should know:

- **A refused run is queued too.** A run that never called anything because the
  budget was zero produces a request with `context.state == "refused"` and an
  empty draft. Somebody deciding whether to authorise a paid retry needs that in
  front of them more than they need the runs that succeeded.
- **`context.this_is_a_draft` is always `true`.** Said outright rather than left
  for a reader to infer from a text field.
- **Answering is a person's.** `governance/qm/ci/attested-registry.yaml` names
  answering a question in this queue as one of the acts reserved for a person,
  and `qmcp.governed` offers no function that does it -- a test fails the moment
  somebody adds one.

One thing the seam **does not enforce: a slow call is not stopped.**
`Bound.seconds` is measured, and `context.over_bound` reports whether it was
exceeded, but nothing interrupts the call — a run can exceed its expectation and
still arrive as a draft. Python offers no free way to interrupt a callable the
module does not own, and the seam reports the measurement rather than claiming
an enforcement it does not carry out. `chars` is enforced.

The shape is servable and drawable:

```bash
uv run qmcp topology show governed --level 2   # as text
curl localhost:3141/v1/topology/shape/governed # as a payload, for a window
```

Why the seam exists at all is `governance/qm/records/DRAFT-shrink-the-black-box.md`.

## Best Practices

1. **Use meaningful IDs**: Include flow/run context in request IDs for traceability
2. **Set appropriate timeouts**: Match timeout to workflow urgency
3. **Provide rich context**: Include all information needed for decision
4. **Use options for constraints**: Prevent invalid responses with predefined choices
5. **Handle expiration gracefully**: Design workflows to handle timeout scenarios
