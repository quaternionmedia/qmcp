# Testing

The suite runs offline: no network, no paid call, no microphone, no speakers,
no model. This page is what it isolates, and the harness a check uses to stand
up a qmcp of its own.

```
uv sync --all-extras
uv run pytest tests walkthrough -q
```

`.github/workflows/tests.yml` runs the same command on Linux. On Windows the
Metaflow flow tests skip, because `import metaflow` needs `fcntl`.

## What every test is isolated from

| The machine's | What the suite does instead |
|---|---|
| `QMCP_*` variables in the shell that ran pytest | removed before every test and walkthrough page (`qmcp.testing.plugin`, loaded from `addopts`) |
| a `.env` in the working directory | not read |
| `./qmcp.db`, the configured queue | never opened; each test builds its own database, in memory or under `tmp_path` |
| port 3141, the configured port | never bound; a server a test starts listens on port 0 |
| `~/.qmcp/voice-vocabulary.json`, a person's added phrases | an empty file of the test's own |
| the network | refused past loopback, in the test's process and in every Python child it starts; an attempt fails the test even when the code caught the refusal (`qmcp.testing.netguard`) |

The guard is installed before collection, so a module that reaches out when
imported stops the run. A child inherits it through `PYTHONPATH`, whose first
entry is a directory holding a `sitecustomize.py`, and records its attempts in
a file the session reads after each test; `UV_OFFLINE=1` keeps a `uv` the
child runs from fetching. A test marked `live_anthropic` is about a real
service and is let through.

Loopback is let through except on two ports: qmcp's default, where somebody's
queue answers, and the speech engine's, where a microphone opens. A test that
needs either starts its own on port 0. The local model service's port is let
through: a model on this machine is offline, and a test that runs one is an
offline test.

The settings isolation is `qmcp.testing.isolate_settings(monkeypatch)`.
`qmcp.config.get_settings` caches its first answer for the process, and
`qmcp.server` and `qmcp.db.engine` bind it at import, so the `client` fixture
replaces all three bindings with one `Settings` built for the test.

## A qmcp of the check's own

`qmcp.testing.throwaway_server(database)` is a real uvicorn server on
127.0.0.1, port 0, over the database file it is given. It yields the server's
URL and puts the settings cache and database engine back afterwards.
`walkthrough/09-nothing-runs-before-consent.md` runs one, with a client over
it.

Its callers:

- the product's offline checks: `uv run qmcp cookbook voice` and
  `uv run qmcp cookbook instruct`
- walkthrough pages 09 to 12
- the tests that drive a flow over HTTP

The server runs in a thread of the caller's process. It sees the caller's
monkeypatches and shares its settings cache, so it cannot stand for a separate
server process. A path that crosses a process boundary needs a server started
as one.

## Stand-ins

| For | Stand-in | Held to |
|---|---|---|
| a speech engine | vox's deterministic engine (`vendor/vox/vox/engine.py`), on port 0 | vox's engine contract; it proves the wire, not transcription |
| an agent runtime | `qmcp.integrations.agents.scripted`; an instruction's `call <tool> <JSON>` lines are its script of tool calls | the runtime contract; spends nothing |
| alfred | `tests/alfred_stub.py`, behind `httpx.MockTransport`, or on a socket | `tests/alfred_health.json`, `alfred_captions.json` and `alfred_refusals.json`, copied from alfred |
| apothecary | a stand-in in `tests/test_apothecary_tools.py`, behind `httpx.MockTransport` | `tests/apothecary_answers.json`, an apothecary's own answers |
| looksatwords | a stand-in in `tests/test_looksatwords_tools.py`, behind `httpx.MockTransport` | `tests/looksatwords_answers.json`, looksatwords' own answers |
| dossier | a stand-in in `tests/test_dossier_tools.py`, behind `httpx.MockTransport` | `tests/dossier_answers.json`, dossier's own answers |
| codecartographer | a stand-in in `tests/test_codecartographer_tools.py`, behind `httpx.MockTransport` | `tests/codecartographer_answers.json`, codecartographer's own answers, cut to a few rows |
| a family's hub | `tests/family_hubs.py`: hearth's coordinator and members on loopback sockets, as a hub that hosts its members, one with a push and a pull member beside it, and one fired on a beat | `hearth.conformance.check_hub`, at the hearth commit `pyproject.toml` pins (`tests/test_family_hubs.py`) |
| the local model service | `httpx.MockTransport` answering `/api/chat` (`tests/test_agents_local.py`), or the model itself with `-m local_model` | the shape the Ollama adapter reads |

A stand-in written for `httpx.MockTransport` reaches only the client it is
handed. `qmcp.testing.loopback.serve(handler)` puts the same handler on
127.0.0.1, port 0, so code that builds its own client from a configured URL
reaches it as it would the service. The tests marked `integration` cross a
real socket this way: the client library against a server, the alfred tools
logging in from `QMCP_ALFRED_*`, and a server over a database the migration
chain built. They run in the default suite.

## A server in its own process

`qmcp.testing.process.server_process(database, run_dir, session)` starts
`qmcp serve --port 0` as the command a person types, finds it through the
run-file it leaves (`qmcp/instance.py`), checks that `/health` on that port
states the same identity, and stops it with Ctrl-Break (SIGINT elsewhere), so
it shuts down cleanly. `tests/test_integration_server_process.py` uses it to
show that the human queue and an instruction's history survive a restart, and
that `qmcp_mcp.py`, run on stdio as an assistant runs it, reads a server in
another process.

## On the local model

`tests/test_local_model.py` runs on the model `uv run qmcp localmodel check`
reports on this machine: `qmcp.localmodel.MODEL` served at
`qmcp.localmodel.ENDPOINT`. A model on this machine is offline. The tests are
marked `local_model` and deselected by default, because CI has no model:

```
uv run pytest -m local_model
```

On a machine without the model they fail and say what is missing; they do not
skip. The runtime asks at temperature 0, so on one model the answers repeat
from run to run -- given the same prompt.

The continuity and spoken-session tests are given a prompt that is not the
same from minute to minute: each earlier instruction carries the time it was
recorded. At some minutes `qwen2.5-coder:7b` answers the follow-up ("what did
that file say qmcp is for?") with its earlier answer word for word ("... is
README.md"), and the test fails. That is the model repeating itself, and the
test is right to fail on it. Marking the history as answered and as context
cut such repeats from 2 of 24 to 0 of 24 on the follow-up pairs, which fix the
time; it did not make them impossible.

One test restarts every qmcp process between two instructions. Each is
recorded on a `server_process` of its own and carried out by a process of its
own, its consent answered over HTTP from the test. The first outcome names a
commit; the second instruction, on the local model and given no clone, asks
for it, and the clone does not hold it. With the runtime handed no history,
and the record still saying the first was carried, it goes red: the model
answers that it found nothing. The model service is the one process it does
not restart; its chat endpoint keeps no conversation between requests.

## What a green run does not show

- That anything outside the stand-ins behaves as they do. A stand-in held to a
  copied file drifts when the original changes, and nothing here compares them.
- `qmcp serve --converse` in a process of its own. Its takes would have to be
  scripted across a process boundary, which the speech engine's one-transcript
  stand-in cannot do without timing; it is shown in process instead.
- An attempt the guard cannot see: from a child that is not Python, a child
  given an environment of its own making, or an extension with its own
  resolver.
- The flows on Windows, where they skip. A skip is not a pass.
- `-m live_anthropic` and the `--live` forms of the cookbook checks, which a
  person runs against real services.
