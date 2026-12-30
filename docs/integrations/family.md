# Family Hubs

qmcp reads a family's hub. A family is a set of programs that take cues from
one hub, and `family/1` is the contract every hub and member answers; hearth
holds it. Three tools read: what a hub says it is, its members and what became
of each recent delivery, and one member. One writes: `family_fire` fires a cue
at a hub, and only once a person approves it on qmcp's human queue.

The tools use the routes the contract gives every hub and import no hearth
code. Every call is a tool invocation, so qmcp records it.

## Configuration

| Setting | Meaning |
|---|---|
| `QMCP_FAMILY_HUBS` | A JSON object of name to address, one entry per hub, such as `{"workshop": "http://127.0.0.1:8000", "stage": "http://127.0.0.1:8200"}`. The name is the operator's choice and is what a tool's `hub` input takes. Unset, every tool says no hub is configured |
| `QMCP_FAMILY_TIMEOUT` | Seconds a hub or a member has to answer one request; the default is in `qmcp/config.py`. A connection must open within `CONNECT_TIMEOUT` (`qmcp.tools.family`) |
| `QMCP_FAMILY_FIRE_CONSENT_SECONDS` | Seconds a person has to answer the consent `family_fire` asks; the default is in `qmcp/config.py`. After it the request is expired and nothing fires on it |

qmcp reads them as it reads every setting: once per server process, from the
environment or a `.env` file in the directory the server starts in.

The contract's routes ask for no account, so the tools send none. A hub that
keeps its routes behind a login is not read.

## Tools

Every tool takes `hub`, a name from `QMCP_FAMILY_HUBS`. It is optional when
the settings name one hub.

| Tool | Input | Output |
|---|---|---|
| `family_identity` | `hub` | What the hub says it is: `hub` (the program), `family`, `contract`, `conformance` (the version of the contract's vectors it answers), `version` and `instance` |
| `family_deliveries` | `hub`; `member`, optional: only the deliveries that named it | `members`: each member's name and how the hub reaches it, `push`, `local` or `pull`. `deliveries`, the oldest first: each one's `cue`, `member`, `action`, `via`, `status`, `done`, `error`, `ms` and `instance` |
| `family_member` | `hub`; `name` | `name`, `via` and `last_delivery`, the newest delivery that named it or null. A `push` member adds `identity`, `state` (the member's own answer) and `state_error` |

A hub keeps a bounded list of deliveries and drops the oldest, so
`family_deliveries` is the recent ones and never a history.

`family_member` reads a `push` member's state from the member, at the address
the hub holds for it: the one request a tool makes that is not to an address in
the settings. A member that does not answer leaves `state` null and says why in
`state_error`; the hub's record of it is still returned. A `local` member lives
in the hub's process and the contract gives it no route, so the tool returns
no state for it.

A `pull` member reads its action from the hub at `/family/members/<name>`, and
the hub records a read of that route as the member taking the action. No tool
asks that route, so a tool call never stands as a delivery. `last_delivery`
is read from the hub's record of deliveries, where each row carries the
`action` it was sent: it holds what the member is waiting for and says whether
the member has taken it, in `done`. A hub that replays a conformance version
before `0.0.3` keeps no action on the row, and `action` is then null.

## Firing

`family_fire` is two calls with a person between them.

| Call | Input | Output |
|---|---|---|
| The ask | `hub`; `cue`, what fires: its `number`, `name` and `fired_at`; `family`, each member's name and the action it is handed | `status: asked`, the `request_id`, the `prompt` the person reads and `expires_in_seconds`. Nothing reaches the hub |
| The fire | `request_id` | `status`, with the `request_id` and the `hub`: `waiting` while nobody has answered, `held` with the `answer` when it is not `approve`, `expired` when nobody answered in time, and `fired` with `named`, the members the block named |

The ask puts a request of type `approval` on the human queue, with the options
`approve` and `hold` and the hub, the cue and the block in its context. It is
answered like any other request on the queue ([human_in_loop.md](../human_in_loop.md)).

The fire sends `POST /family/fire` to the hub, which a hub serves when its
exemplar gives the route its own fire, and answers for a caller on its own
loopback only. So a hub is fired by a qmcp on the hub's machine, at a
loopback address; one on another machine is refused 403, which the tool
raises as its error. What is sent is the cue and the block
the request holds: a `cue` or `family` given with a `request_id` is not read.
A consent fires once, and a second fire on it is an error. A fire the hub
refuses, with a status in the four hundreds, fired nothing, and the same
consent can be fired on again. A fire the hub does not answer, or answers with
a server error or with something that is not the fire's answer, may have
reached it: the consent is spent, the error says so, and firing again takes a
new ask. `fired` says the
hub took the cue; how each delivery went is read with `family_deliveries`.

### A fire a script spells out

An instruction acted on by the `scripted` runtime is a script: each
`call <tool> <JSON object>` line is one call, and the person who approved the
act read those lines in its consent. So a `family_fire` such an act makes is
fired at once, on that approval, and asks no second consent. The result is
`status: fired` with `named` and `approved_with`, the instruction and the
consent its act stands on.

The runtime names its instruction in the call, as `act` beside `door`
([tools.md](../tools.md)). That id is the caller's word, so the tool takes
from it only where to look. It fires when the server's own record shows an
instruction that is being acted on, by the `scripted` runtime, on a consent,
whose text holds a `family_fire` line for this hub with this cue and this
block. Each such line covers one fire; a line the hub refused is free again,
and one the hub did not answer is spent. Anything the record does not bear
out asks a consent of its own: an act that has ended, a runtime that chooses
its own calls, a cue or a block the script does not hold.

What this cannot tell is who made the call. Whoever reaches the route and
names a scripted act that is running can fire what its script spells out, in
the script's place, and no more than that.

A fire is refused, and nothing is sent, when the request is not one
`family_fire` asked, or when the settings name another address for the hub
than they did at the ask.

## Errors

A tool that cannot answer raises, and the server records the message as the
invocation's error.

| What happened | The error says |
|---|---|
| `QMCP_FAMILY_HUBS` is unset or empty | no family hub is configured, and which setting names one |
| `hub` is not a name the setting holds | the name asked for, and the names it holds |
| `hub` is left out and the setting names several | that `hub` is required, and the names |
| Nothing answers at the hub's address | the hub by name, its address and the request |
| The hub did not answer in time | which request, and the seconds it had |
| The hub refused the request | its status and its own `detail` |
| The answer is not JSON, or not the shape `family/1` serves | what was answered instead; the address may name another server |
| `name` is not a member of the hub | the name asked for, and the hub's members |
| The hub serves no fire route | its 404 and its own `detail` |
| The hub or its exemplar refuses the cue | its status and its own `detail` |
| `request_id` names no consent `family_fire` asked | the id, and that it is not one |
| The consent was fired on before | the id, and that a consent fires once |
| An earlier fire on the consent may have reached the hub | the id, that it is spent, and what the hub did |

## Testing

`tests/test_family_tools.py` runs every tool against a hub in each shape one
takes, served on loopback by `tests/family_hubs.py` from hearth's own
coordinator, and against a stand-in behind `httpx.MockTransport` for a hub that
refuses and a member that is down. `tests/test_family_hubs.py` holds those hubs
to hearth's checker. `tests/test_family_fire.py` asks, holds, approves and
lets expire a fire through each door to a tool, and reads what each left in
the hub's audit. A running hub is checked by hand:

```bash
QMCP_FAMILY_HUBS='{"workshop": "http://127.0.0.1:8000"}' uv run python -c "from qmcp.tools.family import family_identity as f; print(f({}))"
```
