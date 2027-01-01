# Changing a tool or a route

What to do, in order, when a tool or an HTTP route of qmcp is added, changed
or removed. A caller is often a small local model that sees only a tool's
name, description and inputs, so most of these steps are about what it is
told. `tests/test_tool_rules.py` holds every published tool to the ones a
test can check; the rest are for the person making the change.

[`tools.md`](tools.md) is what a tool is and
[`http-api.md`](http-api.md) lists the routes.

## Adding a tool that reads an app

1. **Read the code behind each route the tool will call.** A GET can still
   write, spend or be slow: qmcp's own `GET /v1/human/requests/{id}` expires a
   question. Leave out a route that writes, one that calls a host outside this
   machine, and one that takes a path on the disk.
2. **Run the app on scratch data and keep its real answers** as the test's
   stand-in, in `tests/<app>_answers.json`, with the commit that gave them.
   Data anybody made about a real person or a private project stays out.
3. **Use `qmcp/tools/reader.py`.** `AppReader` gives the address, the timeout
   and the messages for each way an app can fail to answer. Add
   `<app>_url` and `<app>_timeout` to `qmcp/config.py`.
4. **Start every name with the app's name on the roster**, as in
   `looksatwords_conversation`. A model asked about an app is offered the
   tools with that prefix.
5. **Import the module in `published_registry()`**, `qmcp/tools/__init__.py`.
   A module nobody imports there is not published.
6. **Write the reference page**, `docs/integrations/<app>.md`, and link it from
   `docs/README.md`, `docs/integrations/index.md` and `docs/tools.md`.

## Adding a tool that asks the host or reads a clone

The repository tools, [`integrations/repository.md`](integrations/repository.md),
ask the host that holds the repositories and search a clone on this machine.
The steps above hold, with these in place of the first and third:

1. **Ask the host through `gh`, with a read and nothing else.** Each call
   draws on the allowance of the account signed in there, so the reference
   page says how many requests a tool makes. A tool never runs a command that
   changes the host: it returns the command, as a proposal a person makes.
2. **Take a path only as a clone to search**, refuse one that is not a git
   clone, and read tracked files only.
3. **Check the name before anything is run.** It is an argument to a command.

## What prevents a wrong call

| The mistake | What prevents it |
|---|---|
| The model makes up an id | Take a name or a title as well as an id. When none or several match, refuse and list what there is |
| It reads an empty list as "there are none" | When a search finds nothing, return the names there are |
| It answers from a summary | Say in the description, and in the result, which tool holds the detail |
| It picks the wrong one of two tools | Begin each description with what only that tool answers |
| It takes a cut list for a whole one | Return the count, or where to read on |
| It cannot tell why a call failed | Raise with what was asked, what came back and what to do; never return an empty answer for a failure |
| It runs out of room | Return the fields a question needs, not the app's whole answer |

**Required inputs are the few with no sensible default.** An input that is
one of two, such as a title or an id, is required by neither and refused by the
handler when both are missing.

**The server does not check a call against its schema.** An input the tool does
not declare is passed to the handler, which ignores it. A misspelled or renamed
input is therefore silent unless the handler requires it.

## Changing a tool

1. **Find who uses it** before editing: this repository, the walkthrough, and
   each app's `ci/assistant-questions.json`, which names tools.
2. **Add; do not repurpose.** A new optional input or a new field in the result
   breaks nobody. An input or a field that changes meaning keeps its name and
   breaks everybody without an error.
3. **To rename an input**, accept both names, move the callers, then remove the
   old one in a change of its own.
4. **To rename or remove a tool**, move the question sets that list it first. A
   set that names a missing tool fails a model for being right.
5. **Never change `reads_only` from false to true** to make a tool available to
   a model. The mark is the registration's word that the handler changes
   nothing, and no test can check it.
6. **Measure again** when a description, a name or an input changes, since that
   text is what the model works from ([app-models.md](app-models.md)). Scores
   from before the change are not comparable.

## Changing a route

1. A route that writes, speaks or returns a person's own words is registered
   only on loopback. The server asks nobody who they are.
2. Add the new shape beside the old one while another program reads it.
   dossier, looksatwords and codecartographer read qmcp's routes.
3. Change its row in [`http-api.md`](http-api.md) in the same commit.
4. A GET that writes says so in that row.

## Before the pull request

```bash
uv run pytest tests/test_tool_rules.py tests/test_<app>_tools.py -q
uv run ruff check qmcp/tools tests/test_<app>_tools.py
```

- Break each refusal in the handler once and see a test fail.
- Start a server of your own (`uv run qmcp serve --port 0`), ask
  `/v1/tools` for the change, and call the tool once against the app.
- Say in the pull request which names, inputs or fields changed.

## After it merges

A running server keeps the tools it started with. Restart it, then ask
`/v1/tools`, before concluding that a change did not work.

## When a call fails

`GET /v1/invocations` holds each call with its input and its error.

| The error says | Look at |
|---|---|
| `Tool '...' not found` | the name, then whether the server was restarted |
| `... is not configured` | the setting it names, in the environment the server started with |
| `could not be reached` | whether the app is running at that address |
| `did not answer ... in time` | the first call after an app starts can be the slowest; try once more, then raise `QMCP_<APP>_TIMEOUT` |
| `may name another server` | which program answers at that port |
| `is required` | the input's name, against `/v1/tools` |
