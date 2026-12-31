# dossier Integration

qmcp reads dossier, which tracks projects: what each one is, what it is
written in and depends on, how much is open on it, and what its documentation
says. Every tool reads what dossier already holds. None syncs, clones or
registers a project, and none calls a route of dossier's that asks GitHub.

What dossier holds is as old as its last sync, so an answer about a project
carries `synced_at`. A project dossier tracks may be private, and qmcp records
what a tool returns: what a model reads through these tools is kept in qmcp's
database on the machine that asked.

dossier also reads qmcp, for its harness view. The two directions are apart.

## Configuration

| Setting | Meaning |
|---|---|
| `QMCP_DOSSIER_URL` | Where dossier's server answers, as `dossier serve` prints it. Unset, every tool says dossier is not configured |
| `QMCP_DOSSIER_TIMEOUT` | Seconds dossier has to answer one request; the default is in `qmcp/config.py` |

A project a sync added is named `owner/repo`. A dossier that answers `Not Found`
for such a name predates the routes that serve it, and needs updating.

## Tools

| Tool | Input | Output |
|---|---|---|
| `dossier_projects` | `search`, optional: words, any of which the name, description or language carries; `archived` and `fork` find those that are | `projects`, at most `LIST_ROWS`: each one's `name`, `description`, `language`, `synced_at`, `archived` and `fork`. `count`. `names_there_are`, only when a search finds none |
| `dossier_project` | `name` | `version`, `languages`, `depends_on` with `dependency_counts`, `activity` (the last release, and the counts of open issues, open pull requests, contributors and branches), `synced_at` |
| `dossier_docs` | `name`; `search`, optional: a word or phrase. dossier finds a phrase only as it is written, so when nothing carries it each of its first `SEARCH_WORDS` words is looked for, and the sections carrying the most of them come first | With a search, `sections`: the title and text of the first `SECTIONS` that carry it, and `cut` where a text was shortened. Without one, or when nothing carries it, `titles` |
| `dossier_health` | none | dossier's own answer |

A name may be the whole of it or the words that tell it apart: `kite` finds
`acme/kite`. When none or several match, the tool raises an error listing what
there is.

## Errors

A tool that cannot answer raises, and the server records the message as the
invocation's error: dossier is not configured, could not be reached, did not
answer in time, refused (with its own `detail`), or answered something it does
not serve there.

## Testing

`tests/test_dossier_tools.py` runs every tool against a stand-in that gives
dossier's own answers, held in `tests/dossier_answers.json`.
