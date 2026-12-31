# codecartographer Integration

qmcp reads codecartographer, which draws code and the projects around it. Its
tools list the public projects on the map and read one, list the families,
and say how each language writes a programming construct.

Every tool reads what codecartographer holds. **None asks it to parse a
repository or to open a path**: its parsing routes read whatever folder or
GitHub address they are given, which is more than a model should be able to
name. A question about the inside of a repository is therefore one these tools
cannot answer.

The map comes from the governance corpus codecartographer has pinned, so it is
as current as that pin. A private project is counted and never named.

## Configuration

| Setting | Meaning |
|---|---|
| `QMCP_CODECARTOGRAPHER_URL` | Where codecartographer's backend answers, such as `http://127.0.0.1:2718`. Unset, every tool says codecartographer is not configured |
| `QMCP_CODECARTOGRAPHER_TIMEOUT` | Seconds it has to answer one request; the default is in `qmcp/config.py` |

## Tools

| Tool | Input | Output |
|---|---|---|
| `codecartographer_projects` | `family` and `search`, both optional | `projects`: each one's `name`, `description`, `families`, `phase` and `governed`. `count`, `private_and_not_named`, and `names_there_are` when a search finds none |
| `codecartographer_project` | `name` | The project's row, and `capabilities`: each one declared for it, with how far it has `reached`, `what` it is and what it `cannot_see` |
| `codecartographer_families` | none | Each family's `name`, what it `drives`, the family it is `within`, a `count` of its projects with those of the families within it, and `projects`, the names of the public ones that state it |
| `codecartographer_constructs` | `search`, optional | `constructs`: each one's `name`, `gloss` and `languages` |
| `codecartographer_construct` | `name` | `languages`: for each, the keywords it is `written` with, and a `note` |
| `codecartographer_sources` | none | Each source codecartographer draws from, whether it is `there`, and the `problem` and `remedy` when it is not |

A name may be the whole of it or the words that tell it apart. When none or
several match, the tool raises an error listing what there is.

## Errors

A tool that cannot answer raises, and the server records the message as the
invocation's error. codecartographer answers 200 with `unreadable` or
`unreachable` when a source of its own is missing; the tools raise that too,
with codecartographer's own remedy.

## Testing

`tests/test_codecartographer_tools.py` runs every tool against a stand-in that
gives codecartographer's own answers, held in
`tests/codecartographer_answers.json`.
