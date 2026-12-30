# QMCP Development Roadmap

The phases of qmcp's work: what is built, what is planned, and what each phase
was bounded by. [`roles.md`](roles.md) says what qmcp is now.

---

## Current State

- ✅ Project skeleton with `pyproject.toml`
- ✅ Documentation vision (architecture, overview, tools)
- ✅ Dependencies: `fastapi`, `click`, `sqlmodel`, `aiosqlite`, `httpx`, `metaflow`, `structlog`
- ✅ MCP server with tool discovery and invocation
- ✅ Persistence layer with audit logging
- ✅ Human-in-the-loop (HITL) endpoints
- ✅ Python client library (`qmcp.client`)
- ✅ Example Metaflow flows
- ✅ Structured logging with structlog
- ✅ Request tracing middleware (correlation IDs)
- ✅ Prometheus-compatible metrics endpoint
- ✅ The built-in tools, and the `alfred_*` tools that drive alfred's projects, renders and captions, the `apothecary_*` tools that read apothecary's parts, sites and jobs, the `looksatwords_*` tools that read the conversations looksatwords has analysed, the `dossier_*` tools that read the projects dossier tracks, the `codecartographer_*` tools that read codecartographer's map, and the `family_*` tools that read a family's hub and fire a cue at one on a person's approval; `qmcp tools list` names them
- ✅ The instruction loop: an instruction recorded, consent asked, the act run in the project's clone, by voice or by command
- ✅ The Agent Host Protocol, as a client and as a host
- ✅ The local model a person chose for each app, its licence checked and its use counted (`docs/app-models.md`)
- ✅ Agent framework schemas + mixins
- ✅ PydanticAI integration for agent execution
- ✅ A test suite that runs under `uv run pytest -q` and in `tests.yml`; a reader who wants the count runs it

---

## Phase 1: Foundation (Core MCP Server)

**Goal**: Minimal working MCP server with tool discovery and invocation.

### Deliverables

1. **Project Structure**
   ```
   qmcp/
   ├── __init__.py
   ├── server.py          # FastAPI app
   ├── cli.py             # Click CLI entrypoint
   ├── config.py          # Settings via pydantic-settings
   ├── tools/
   │   ├── __init__.py
   │   ├── registry.py    # Tool registration system
   │   └── builtin.py     # Example tools (echo, planner)
   └── schemas/
       ├── __init__.py
       └── mcp.py         # MCP protocol schemas
   ```

2. **MCP Endpoints**
   - `GET /health` – Health check
   - `GET /v1/tools` – List available tools
   - `POST /v1/tools/{tool_name}` – Invoke a tool

3. **CLI Commands**
   - `qmcp serve` – Start the MCP server
   - `qmcp tools list` – List registered tools

4. **Dependencies to Add**
   - `pydantic-settings` – Configuration management
   - `uvicorn` – ASGI server (included in fastapi[standard])

### Acceptance Criteria
- [x] Server starts via `uv run qmcp serve`
- [x] `GET /v1/tools` returns tool list
- [x] `POST /v1/tools/echo` returns echoed input
- [x] Basic tests pass

---

## Phase 2: Persistence Layer

**Goal**: Add SQLModel-based persistence for audit and HITL support.

### Deliverables

1. **Database Models**
   ```
   qmcp/
   └── db/
       ├── __init__.py
       ├── engine.py       # SQLModel engine setup
       └── models.py       # ToolInvocation, HumanRequest, etc.
   ```

2. **Models**
   - `ToolInvocation` – Log of every tool call
   - `HumanRequest` – Pending human approval requests
   - `HumanResponse` – Completed human responses

3. **Dependencies to Add**
   - `sqlmodel` – ORM with Pydantic integration
   - `aiosqlite` – Async SQLite driver

### Acceptance Criteria
- [x] Tool invocations are logged to database
- [x] Database initializes on startup
- [x] Query endpoints for invocation history (`GET /v1/invocations`)

---

## Phase 3: Human-in-the-Loop ✅ COMPLETE

**Goal**: First-class HITL as described in architecture.

### Deliverables

1. **HITL Endpoints**
   - `POST /v1/human/requests` – Create approval request
   - `GET /v1/human/requests` – List requests with filtering
   - `GET /v1/human/requests/{id}` – Get request with response
   - `POST /v1/human/responses` – Submit human decision

2. **HITL Lifecycle**
   - Request creation with configurable timeout (default 1 hour)
   - Durable persistence in SQLite
   - Status tracking (pending, responded, expired)
   - Polling endpoint returns request + response together
   - Options validation for constrained choices

### Acceptance Criteria
- [x] Can create human request with timeout, options, context
- [x] Can submit response (validates against options if provided)
- [x] Can poll and receive request status + response
- [x] Expired requests are detected and marked
- [x] HITL-specific tests pass

---

## Phase 4: Metaflow Client Integration ✅ COMPLETE

**Goal**: Example Metaflow flows demonstrating MCP client usage.

### Deliverables

1. **Client Library**
   ```
   qmcp/
   └── client/
       ├── __init__.py
       └── mcp_client.py   # HTTP client for MCP server
   ```

2. **Example Flows**
   ```
   examples/
   └── flows/
       ├── simple_plan.py       # Basic tool invocation
       └── approved_deploy.py   # HITL approval flow
   ```

3. **Dependencies Added**
   - `metaflow` – Workflow orchestration
   - `httpx` – HTTP client

### Acceptance Criteria
- [x] Python client library with full API coverage
- [x] Example flow calls MCP tools
- [x] Example flow demonstrates HITL
- [x] Client tests pass

---

## Phase 5: Production Hardening ✅ COMPLETE

**Goal**: Make the server observable: structured logs, request tracing and metrics.

### Deliverables

1. **Observability**
   ```
   qmcp/
   ├── log.py          # Structured logging with structlog
   ├── middleware.py   # Request tracing middleware
   └── metrics.py      # Prometheus-compatible metrics
   ```

2. **Features Added**
   - JSON structured logging (production) / console logging (dev)
   - Request tracing with `X-Request-ID` and `X-Correlation-ID` headers
   - `/metrics` endpoint (Prometheus text format)
   - `/metrics/json` endpoint (JSON format)
   - HTTP request counters and latency histograms
   - Tool invocation metrics
   - HITL request metrics

3. **Testing**
   - Unit tests for tools
   - Contract tests for MCP routes
   - Client library tests
   - Metrics and observability tests

### Acceptance Criteria
- [x] Tests passing
- [x] Structured logs in JSON (production mode)
- [x] Request tracing with correlation IDs
- [x] Prometheus-compatible metrics

---

## Phase 6: Agent Framework (Schema + Mixins) ✅ COMPLETE

**Goal**: Provide agent schemas and capability mixins without server-side orchestration.

### Deliverables

1. **Agent Framework Models**
   ```
   qmcp/
   └── agentframework/
       ├── models.py     # AgentType, Topology, Execution, etc.
       └── mixins.py     # Capability mixins + registry
   ```

2. **Topology and Runner Registries (Skeletons)**
   ```
   qmcp/
   └── agentframework/
       ├── topologies.py
       └── runners.py
   ```

3. **Tests**
   - `tests/test_agentframework_models.py`
   - `tests/test_agentframework_mixins.py`

### Acceptance Criteria
- [x] Agent framework imports cleanly from `qmcp.agentframework`
- [x] Agent framework tests pass

---

## Phase 7: PydanticAI Integration ✅ COMPLETE

**Goal**: Integrate with PydanticAI for agent execution while preserving QMCP's unique capabilities.

### Deliverables

1. **Integration Module**
   ```
   qmcp/
   └── integrations/
       └── pydantic_ai/
           ├── __init__.py    # Public exports
           ├── models.py      # Model conversion utilities
           ├── agents.py      # Agent creation adapters
           └── toolsets.py    # QMCPToolset for server connection
   ```

2. **Features**
   - `model_to_pydantic_ai()` - Convert QMCP ModelConfig to PydanticAI string
   - `create_agent()` - Create PydanticAI agents from QMCP model configs
   - `QMCPToolset` - Connect PydanticAI agents to QMCP server with audit trail
   - `estimate_cost()` - Cost estimation using QMCP pricing metadata
   - `AgentBuilder` - Fluent API for agent configuration

3. **Documentation**
   - `docs/integrations/index.md` - Integration overview
   - `docs/integrations/pydantic-ai.md` - Full usage documentation

### Acceptance Criteria
- [x] PydanticAI agents can be created from QMCP model configs
- [x] QMCPToolset connects agents to QMCP server
- [x] HITL support through toolset
- [x] Integration tests pass

---

## Prioritization Rationale

| Phase | Value | Complexity | Dependencies |
|-------|-------|------------|--------------|
| 1     | High  | Low        | None         |
| 2     | Medium| Medium     | Phase 1      |
| 3     | High  | Medium     | Phase 2      |
| 4     | Medium| Medium     | Phase 1, 3   |
| 5     | High  | High       | All          |

**Start with Phase 1** – it delivers immediate value and validates the architecture.

---

## Phase 8: Composable Cookbook & MetaflowRunner ✅ COMPLETE

**Goal**: Extract duplicated flow patterns into `qmcp.cookbook` as composable, first-class modules and wire the MetaflowRunner to execute flows.

### Deliverables

1. **Cookbook Package**
   ```
   qmcp/
   └── cookbook/
       ├── __init__.py          # Re-exports for convenience
       ├── agent_builders.py    # LocalLLMConfig, build_local_agent, build_qmcp_agent
       ├── persistence.py       # FlowPersistence context manager + SQLModel entities
       └── mcp_tools.py         # MCPToolInvoker + tool input models
   ```

2. **MetaflowRunner** (`qmcp/agentframework/runners.py`)
   - Resolves topology type → flow script via `_TOPOLOGY_FLOW_MAP`
   - Executes flows via subprocess with timeout handling
   - Injects `--mcp-url` and `METAFLOW_USER` automatically
   - Returns `RunResult` with execution status, output, and timing

3. **Flow Refactoring**
   - All 4 flows (`local_agent_chain`, `local_qc_gauntlet`, `local_release_notes`, `council_deliberation`) import from `qmcp.cookbook`
   - Deleted `local_dev_db.py` and `local_mcp.py` (no shims)
   - Council flow now uses `FlowPersistence` for deliberation record tracking

4. **Tests**
   - `tests/test_cookbook.py` — agent builders, persistence lifecycle, MCP invoker
   - `tests/test_metaflow_runner.py` — registry, flow resolution, command building, async run

### Acceptance Criteria
- [x] `from qmcp.cookbook import build_local_agent, FlowPersistence, MCPToolInvoker` works
- [x] All flows import from `qmcp.cookbook` (no local helper references)
- [x] MetaflowRunner resolves topologies and launches flows
- [x] Cookbook modules auto-available in Docker runner (copied with `qmcp/`)
- [x] New tests pass

---

## Phase 9: The Designer's Seam

The routes a window draws from, so that no window carries its own copy of what
a shape is or what running one would do. `docs/agentframework/topologies.md`,
*Over HTTP, for a designer*, is the reference; `walkthrough/07-saving-a-shape-is-not-running-it.md`
exercises every route. The window that reads them is codecartographer, and the
plan they serve is the corpus's `plans/the-web-window.md`; its
`handbook/handoffs/the-web-window.md` names what each remaining phase asks of
this server.

### Deliverables

- [x] `GET /v1/orchestration/plane` and `GET /v1/orchestration/runnable` -- the plane as a document, and what a declared hand could run
- [x] `GET /v1/topology/schema/{kind}` -- the form a designer builds from
- [x] `/v1/topologies` (POST, GET, GET one, PUT) over the table that existed with no route; a refused shape saves and says so
- [x] The `topology` address kind, ahead of the corpus's grammar; the shared-vectors test reads the corpus's vector once it exists
- [ ] **An execution route.** Run a shape whose plane status is `runs` against declared workers and a declared budget, through the governed seam; the spend declared and consented here (`records/DRAFT-no-unattended-spending.md` in the corpus), the refusal asked of `orchestration.refuses` at run. Nothing a window sends turns a draft into a decision
- [ ] **An event stream** (`/v1/events`), after the window's polling overlay exists -- one more surface to govern, so it comes second by decision
- [ ] Answering the human queue from a web window, in part. A page may **start a spoken answer** -- `POST /v1/human/requests/{id}/voice`, loopback-only, is what joe's "Answer by voice" calls -- and the answer is still spoken and recorded as a voice answer. **Typing an answer into a window remains deferred by decision** in the corpus's plan; build nothing for it until it has been reviewed

### Acceptance Criteria

- [x] Every designer route is documented and walked through in `walkthrough/07`
- [ ] The execution route's walkthrough shows a run refused before it spends, and a run consented before it starts
- [ ] The corpus's `project-seed/address-vectors.json` carries a `topology` vector and `tests/test_addresses.py` passes against it

---

## Phase 10: The Spoken Instruction

The voice loop answers questions an agent asks: a closed choice, spoken and
recorded on the human queue (`docs/integrations/voice.md`). This phase runs the
other direction. A person speaks an instruction, it is recorded against a
project, the local model this server stands up reads that project's clone after
a spoken approval, and the answer is spoken back. **Continuity comes from qmcp,
not the model**: each instruction is handed the project's earlier instructions
and what they found, from this server's own record, so the work continues
across sessions and projects whichever runtime carries it.

What it composes already exists: joe records until the speaker stops and
transcribes; vox carries the engine contract and the synthesizer; the human
queue holds consent; `qmcp.spend` and `qmcp.governed` refuse unconsented
spending; and `qmcp.localmodel` pins the local model and plans its install.
The cleanup sequence and proposed follow-on capabilities for the voice loop
are documented in
[Voice loop: cleanup before new capabilities](voice-loop-next-phases.md).

### Deliverables

One pull request each, in this order; each is useful before the next exists.

- [x] **Free-text answers by voice.** (#58) `run_once` asks every request as a closed choice and gives a request without `options` the options approve and reject, so an `input` request answered "yes" records `approve`. A request without options takes the transcript as its answer, read back once for confirmation
- [x] **An instruction inbox.** (#61) `/v1/instructions` (POST, GET), loopback-only as the voice routes are, records an utterance, the project it resolved to, and its source. Recording executes nothing. Resolution reuses `consolidate`'s roster matching, and an ambiguous or unmatched name is asked back as a closed choice rather than guessed. joe's page offers it beside "Answer by voice"
- [x] **Acting on an instruction.** (#62) A worker takes an instruction, declares its spend, asks consent on the human queue -- the existing voice approval -- and hands a runtime a brief: the instruction, the clone, and the project's earlier instructions and outcomes from qmcp's record. `local`, the model `qmcp.localmodel` stands up, reads the clone with tools that cannot write and spends nothing; a coding assistant's command line sits behind the same contract and is given the same brief; no runtime resumes a conversation of its own. The clone is given once and remembered for the project
- [x] **The result, spoken.** (#63) The outcome is recorded against the instruction and spoken as a short summary; the full result stays in the record. Progress uses the announcement states joe's conversation panel already reads

### Acceptance Criteria

- [ ] An instruction spoken at joe's page appears in `/v1/instructions` with its project, and nothing runs until consent is given
- [x] A refused or unanswered consent spends nothing, and a walkthrough shows it (`walkthrough/09`)
- [x] A second instruction in a project is told what the first one found, by a different runtime, after every process has restarted -- the history is in the record, not in the runtime. The server and the process that acts both restart between the two; a scripted runtime takes the first, and the local model, given no clone, names the commit the first one found, which the clone does not hold (`tests/test_local_model.py`, run with `-m local_model`, so not in CI). With only the server restarted, it runs in the default suite (`tests/test_integration_server_process.py`)
- [x] A cookbook check in the shape of `qmcp cookbook voice` runs the path offline on vox's deterministic engine, and has been seen to go red (`qmcp cookbook instruct`)

### Constraints going in

- **Endpointing is tuned for short answers.** The engine ends a take a set pause after the speaker stops, and an instruction has pauses mid-thought. The pause is a parameter of vox's engine contract, sent only on the instruction's take, so the vendored vox must carry it
- **Project names transcribe reliably on synthesized speech, except `vox` in noise and `pi`; on a person's voice it is unmeasured.** `governance/qm/perspectives/2026-10-25-what-whisper-heard.md` measured it: `qmcp`, `joe` and `qm` were heard as said, `vox` was heard as "box" on every noisy take, and "pi" was never written as said. Resolution confirms rather than trusts, so a misheard name is asked back, not acted on
- **Latency on a sentence-length utterance is unmeasured.** The faster-whisper comparison in `governance/qm/perspectives/2026-09-28-the-voice-loop-meets-the-field.md` bears on it, and is evidence rather than a decision
- **A small local model is a quick reader, not a reviewer.** It reads a few files and answers; the person who said approve hears what it found and judges it. Against the service it was built on, the model did not use the service's tool field, so its tools are a protocol stated in its prompt
- **The local model service can stall.** On this phase's live runs a generation that reused a cached prompt prefix stopped producing tokens until its call's cap cancelled it, and later calls queued behind it until the model was unloaded. Every call is capped, so a stall is a failed run that names the endpoint, not a hang
- **`run_forever` has no bound on an idle queue**, and a standing worker needs one
- **One conversation at a time, on loopback, with synthesis in a process of its own** (the synthesizer needs a main thread on Windows). An instruction and its consent question share that slot

---

## Phase 11: Habits into Auto-Approvals

Every act is asked, for every runtime, the local model included. A person who
answers the same question the same way, again and again, has a habit; this
phase lets them turn it into a rule they wrote, so the loop asks less without
deciding anything on its own. It comes after Phase 10 has been used, because a
habit is something the record shows, not something designed in advance.

### Deliverables

- [ ] **The habit, read from the record.** How each kind of consent has been answered -- by project, runtime, and whether the run could write -- with the counts and the most recent holds. Read-only
- [ ] **A rule a person writes.** An auto-approval names its project, its runtime and a ceiling, is created by a person and never inferred, and is shown beside the habit that suggested it
- [ ] **A rule that says when it acted.** An act a rule approves records the rule as its approver, so the record tells a person's consent from a rule's
- [ ] **A rule that ends.** Every rule expires, and one command withdraws it; anything outside a rule's terms is asked as before

### Acceptance Criteria

- [ ] No rule exists that a person did not create, and a walkthrough shows a habit offered as a rule and declined
- [ ] An act approved by a rule is told apart from one a person approved, on the row and on the queue
- [ ] A run that spends, or that can write, is never approved by a rule written for one that does neither

### Constraints going in

- **A rule covers only runs that spend nothing.** `governance/qm/records/DRAFT-no-unattended-spending.md` clause 5 says consent to a paid call does not carry forward: no remembered permission and no session-level grant. The local model makes no paid call; a runtime that does is asked every time, whatever rule exists
- **A standing approval is the case that record names as its revision trigger** -- "anybody proposing a remembered approval" -- and its rejected alternatives call the same mechanism the way a careful rule becomes a habit of clicking through. This phase is that proposal for runs that spend nothing, and is built only after the corpus has read it
- **A read is not harmless by being free.** A rule's terms include whether the runtime can write, because a run that spends nothing can still change a clone

---

## Phase 12: A Model for Each App

Each app in the estate is helped by a local model a person chose for it, and
qmcp is where it is reached and counted. The decision is
`adr/DRAFT-a-person-chooses-the-model-that-assists-each-app.md` on the
corpus's `project/qmcp` branch, and [`app-models.md`](app-models.md) is the
reference.

### Deliverables

- [x] **The choice.** A row per choice, appended and never edited, with the model's digest and licence; every app without one reads `undecided`
- [x] **The licence check.** An SPDX identifier outside the generated list of open licences is refused before anything is written
- [x] **The act on the chosen model.** The written consent names it, and a service that does not hold it ends the act before anybody is asked
- [x] **The board.** `qmcp localmodel choices` and a read-only route, with what has run on each model
- [ ] **An app's need, declared in its own repository.** The job, the tools, the model family and the question set, in `ci/services.yaml`, read by qmcp
- [x] **The question set, asked.** `qmcp localmodel measure` puts an app's questions to a candidate more than once and keeps each answer, with the result beside the choice; `localmodel ask` puts one question to the chosen model
- [ ] **The first app, apothecary.** Its questions exist and its tools are here
- [ ] **The core apps,** then **the performing family,** ShowRunner and leo with their lead's agreement

### Acceptance Criteria

- [x] A model under a licence that is not open cannot be chosen, and a walkthrough shows the refusal (`walkthrough/13`)
- [x] A model that changed under its name is not run
- [ ] Apothecary's questions are answered by its chosen model on both classes of machine, and the choice's reason names the run
- [x] A model that claims an act it has no tool for is marked as doing so, and a walkthrough shows it (`walkthrough/14`)

### Constraints going in

- **Local models only.** An app is assisted by a model on the machine that asks
- **The size is the machine's and the family is the app's.** A choice is held on the machine and never committed
- **One run of a question set does not tell models apart.** The corpus's `plans/the-shop-assistant.md` put the same questions to several models and most scored the same

---

## Current Sprint

Phases 1 through 8 are complete and Phase 9's routes are shipped; its runtime items above are the open work, Phase 10 is built (#58, #61, #62, #63), and Phase 11 follows its use. Phase 12 is the current work: the choice is built, and apothecary is the first app to be measured. Outside the phases, qmcp drives alfred's projects, renders and captions with a person's approval (#85, `docs/integrations/alfred.md`), and cuts a long project into excerpts a person chooses from its transcript. QMCP is an MCP server with PydanticAI integration and composable workflow building blocks; it authenticates nobody, so it serves loopback unless told otherwise:

**Phase Summary:**
| Phase | Description |
|-------|-------------|
| 1. Foundation | Core MCP server |
| 2. Persistence | SQLite audit logging |
| 3. HITL | Human-in-the-loop |
| 4. Client | Python client + Metaflow |
| 5. Hardening | Observability + metrics |
| 6. Agent Framework | Schemas + mixins |
| 7. PydanticAI | Agent runtime integration |
| 8. Cookbook & Runner | Composable modules + MetaflowRunner |
| 9. Designer's seam | Topology designs, declared before they run |
| 10. Spoken instruction | Recorded, consented, run, said back |
| 11. Auto-approvals | A person's habit made a rule they wrote (planned) |
| 12. App models | A local model chosen for each app |

Each phase's tests run with the whole suite under `uv run pytest -q`; the count is the suite's to report.

**Production Features:**
- Structured JSON logging (structlog)
- Request tracing with correlation IDs
- Prometheus-compatible `/metrics` endpoint
- PydanticAI agent execution with QMCP audit trail
- Composable `qmcp.cookbook` modules for flow building
- MetaflowRunner for topology-to-flow execution
- Comprehensive test coverage

**Next Steps (Future Work):**
- Topology runtime execution (Pipeline, Council, etc.) with PydanticAI built-in -- Phase 9's execution route is the governed way in. Shipped separately: the consent-gated, read-only voice runner for saved designs (`qmcp.integrations.agents.topology_design`); the framework `BaseTopology.run` is still a stub
- Continuous delivery. The workflows under `.github/workflows` test every pull request and gate a version tag; nothing deploys
- HumanInLoopMixin HITL API integration; until then the mixin refuses a tool that needs approval
- AsyncRunner implementation
- Add authentication/authorization
- Webhook notifications for HITL
- Redis/PostgreSQL backend options
- Kubernetes deployment manifests
