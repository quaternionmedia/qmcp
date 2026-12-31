# Repository triage

qmcp answers what a person asks of a repository before archiving it: is it
empty, what replaces it, what still names it, and what exactly the act would
be. Every answer is computed, with no model. The host is asked through `gh`,
as the account signed in there, and a clone on this machine through
`git grep`.

No tool changes anything, on the host or here. Archiving is a person's act:
`repository_archive_proposal` names the command and the page, and qmcp runs
neither.

## Tools

A repository is `owner/name`. Anything else is refused before the host is
asked.

| Tool | Input | Output |
|---|---|---|
| `repository_facts` | `repository` | `empty`, `archived`, `private`, `fork_of`, `created_at`, `pushed_at`, `default_branch`, `size_kb`, `open_pull_requests`, `open_issues`, `description`, `url` |
| `repository_successor` | `repository` | `like_named`: the owner's other repositories whose names are at least `ALIKE` alike, each with `empty`, `archived` and `pushed_at`. `successor`: the one that holds work and is not archived, when exactly one does. `compared`: how many names were read |
| `repository_references` | `repository`; `where`, a git clone on this machine | `files`, at most `FILES`: each path that holds the name as a whole word, its `count` and its first `LINES` lines. `file_count` and `line_count` for all of them |
| `repository_archive_proposal` | `repository` | `act`, `command`, `page`, `undone_by`, `lost`, and `holds`: each reason found for not archiving yet. `made_by` is a person and `qmcp_runs_it` is false |
| `repository_triage` | `repository`; `where`, optional | `facts`, `successor`, `references` and `proposal` as above, `suggests` and `says` |

`repository_triage` suggests by these rules, in order:

| The repository | `suggests` |
|---|---|
| is archived | `nothing` |
| is empty, and nothing holds the proposal | `archive` |
| anything else | `read` |

`says` gives the same in plain sentences, for a page to show as they are.

## What a call costs

`repository_facts` and `repository_archive_proposal` ask the host once.
`repository_successor` asks once for the owner's repositories, up to `OWNED`.
`repository_triage` makes both requests. `repository_references` asks the
host nothing. The requests draw on the allowance of the account `gh` is
signed in as.

## Asking a model

The names begin with `repository_`, so a model asked about `repository` by
`qmcp.questions` is offered these tools and no other. It can read what they
return and cannot act.

## What it cannot do

- Read a repository's files on the host. `empty` is the host's word.
- Tell that a like-named repository does the same job: names are compared,
  and a person reads the two.
- Find a name in a file git does not track, or in a clone that is not on this
  machine.

## Errors

A tool that cannot answer raises, and the server records the message as the
invocation's error: `gh` or `git` is not installed, did not answer in time,
or refused, with what it printed.

## Testing

`tests/test_repository_tools.py` runs every tool against a stand-in for `gh`
that answers about invented repositories in the shapes `gh` prints, held in
`tests/repository_answers.json`, and searches a clone the test makes.
