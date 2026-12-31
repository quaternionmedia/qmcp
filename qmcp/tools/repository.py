"""Tools that answer what a person triaging a repository asks, with no model.

`repository_facts`, `repository_successor`, `repository_references`,
`repository_archive_proposal` and `repository_triage` take a repository as
`owner/name`. `docs/integrations/repository.md` is the reference.

Each answer is computed: the host is asked through `gh`, and a clone on this
machine through `git grep`. None changes anything, on the host or here.
Archiving is a person's act: `repository_archive_proposal` names the command
and the page, and nothing in qmcp runs either.

A call to the host draws on the allowance of the account `gh` is signed in
as: one request for the facts, and one more for the owner's other
repositories.

What this cannot do: read a repository's files on the host, or know that a
like-named repository does the same job. `repository_successor` compares
names; a person reads the two.
"""

from __future__ import annotations

import difflib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from qmcp.tools.registry import tool_registry

SECONDS = 30
"""The most one `gh` or `git` call may take."""

OWNED = 1_000
"""The most of an owner's repositories that are compared by name."""

ALIKE = 0.8
"""How alike two names are, as `difflib` measures it, to be offered as a successor."""

FILES = 40
LINES = 5
"""The most files a search returns, and the most lines of each."""

LINE_CHARS = 200

REPOSITORY = {"type": "string",
              "description": "The repository as owner/name, such as acme/kite"}

FACTS = ("name,description,isEmpty,isArchived,isFork,isPrivate,parent,createdAt,pushedAt,"
         "defaultBranchRef,diskUsage,url,pullRequests,issues")
LISTED = "name,description,isEmpty,isArchived,pushedAt,url"


class RepositoryError(RuntimeError):
    """The host or git could not be asked, or refused what it was asked."""


def run(argv: list[str]) -> tuple[int, str, str]:
    """One command, its exit status and what it printed. A test replaces it."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=SECONDS, check=False)
    except FileNotFoundError as exc:
        raise RepositoryError(f"{argv[0]} is not installed here, so nothing was asked") from exc
    except subprocess.TimeoutExpired as exc:
        raise RepositoryError(f"{argv[0]} did not answer in {SECONDS} s") from exc
    return done.returncode, done.stdout, done.stderr


def named(params: dict[str, Any]) -> tuple[str, str]:
    """The owner and the name asked for, or `ValueError` saying the shape."""
    asked = str(params.get("repository") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+", asked):
        raise ValueError(f"repository is owner/name, such as acme/kite; got {asked!r}")
    owner, name = asked.split("/")
    return owner, name


def _host(argv: list[str], about: str) -> Any:
    status, out, err = run(["gh", *argv])
    if status != 0:
        raise RepositoryError(f"the host refused {about}: {err.strip()[:300] or f'exit {status}'}")
    try:
        return json.loads(out)
    except ValueError as exc:
        raise RepositoryError(f"the host answered {about} with something that is not JSON") from exc


def facts(owner: str, name: str) -> dict[str, Any]:
    held = _host(["repo", "view", f"{owner}/{name}", "--json", FACTS], f"{owner}/{name}")
    parent = held.get("parent") or {}
    return {
        "repository": f"{owner}/{held['name']}",
        "description": held.get("description") or "",
        "empty": bool(held.get("isEmpty")),
        "archived": bool(held.get("isArchived")),
        "fork_of": (f"{(parent.get('owner') or {}).get('login', '?')}/{parent.get('name')}"
                    if parent else None),
        "private": bool(held.get("isPrivate")),
        "created_at": held.get("createdAt"),
        "pushed_at": held.get("pushedAt"),
        "default_branch": (held.get("defaultBranchRef") or {}).get("name") or None,
        "size_kb": held.get("diskUsage") or 0,
        "open_pull_requests": (held.get("pullRequests") or {}).get("totalCount", 0),
        "open_issues": (held.get("issues") or {}).get("totalCount", 0),
        "url": held.get("url"),
    }


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def alike(one: str, other: str) -> bool:
    """Whether two names are near enough to be the same project renamed."""
    a, b = _plain(one), _plain(other)
    if not a or not b or a == b:
        return bool(a) and a == b
    return difflib.SequenceMatcher(None, a, b).ratio() >= ALIKE


def successor(owner: str, name: str) -> dict[str, Any]:
    listed = _host(["repo", "list", owner, "--limit", str(OWNED), "--json", LISTED],
                   f"the repositories of {owner}")
    like = [{"repository": f"{owner}/{row['name']}", "description": row.get("description") or "",
             "empty": bool(row.get("isEmpty")), "archived": bool(row.get("isArchived")),
             "pushed_at": row.get("pushedAt"), "url": row.get("url")}
            for row in listed if row["name"] != name and alike(row["name"], name)]
    like.sort(key=lambda row: row["repository"].lower())
    live = [row for row in like if not row["empty"] and not row["archived"]]
    return {"repository": f"{owner}/{name}", "like_named": like, "compared": len(listed),
            "successor": live[0]["repository"] if len(live) == 1 else None}


def references(name: str, where: str) -> dict[str, Any]:
    root = Path(where)
    if not root.is_dir():
        raise ValueError(f"where is a directory on this machine; {where!r} is not one")
    status, top, err = run(["git", "-C", str(root), "rev-parse", "--show-toplevel"])
    if status != 0:
        raise ValueError(f"where is a git clone; {where!r} is not one ({err.strip()[:120]})")
    # Whole words, as text and not a pattern: ShowEo is not found in ShowEos.
    status, out, err = run(["git", "-C", str(root), "grep", "-n", "-I", "-w", "-F", "-e", name])
    if status not in (0, 1):
        raise RepositoryError(f"git could not search {where}: {err.strip()[:300]}")
    files: dict[str, list[dict[str, Any]]] = {}
    for line in out.splitlines():
        path, number, text = (line.split(":", 2) + ["", ""])[:3]
        if number.isdigit():
            files.setdefault(path, []).append(
                {"line": int(number), "text": text.strip()[:LINE_CHARS]})
    return {"name": name, "where": Path(top.strip() or where).name,
            "files": [{"path": path, "count": len(lines), "lines": lines[:LINES]}
                      for path, lines in list(files.items())[:FILES]],
            "file_count": len(files), "line_count": sum(map(len, files.values()))}


def proposal(held: dict[str, Any]) -> dict[str, Any]:
    """The act of archiving, named for a person to make. `holds` is every
    reason this module can compute for not making it yet."""
    repository = held["repository"]
    holds = []
    if held["archived"]:
        holds.append("it is archived already")
    if held["open_pull_requests"]:
        holds.append(
            f"{held['open_pull_requests']} open pull request(s) would be frozen as they are")
    if held["open_issues"]:
        holds.append(f"{held['open_issues']} open issue(s) would be frozen as they are")
    lost = ("Nothing: it has no commits." if held["empty"] else
            "Nothing is deleted. Its branches, issues and pull requests become read-only.")
    return {"act": "archive", "repository": repository, "made_by": "a person",
            "command": f"gh repo archive {repository}",
            "page": f"{held['url']}/settings",
            "undone_by": f"gh repo unarchive {repository}",
            "lost": lost, "holds": holds, "qmcp_runs_it": False}


def said(held: dict[str, Any], after: dict[str, Any], used: dict[str, Any] | None,
         act: dict[str, Any]) -> tuple[str, list[str]]:
    """What is suggested, as one word, and the sentences that say why."""
    name = held["repository"]
    says = [f"{name} is archived already." if held["archived"] else
            f"{name} is empty: it has no commits." if held["empty"] else
            f"{name} holds {held['size_kb']} kB, last pushed {str(held['pushed_at'])[:10]}."]
    if held["fork_of"]:
        says.append(f"It is a fork of {held['fork_of']}.")
    if after["successor"]:
        says.append(f"{after['successor']} has a like name and holds work.")
    elif after["like_named"]:
        says.append(
            "Like-named: " + ", ".join(row["repository"] for row in after["like_named"]) + ".")
    else:
        says.append("No other repository of its owner has a like name,"
                    f" of {after['compared']} compared.")
    if used is not None:
        says.append(f"{used['where']} names it in {used['file_count']} file(s)"
                    + (": " + ", ".join(one["path"] for one in used["files"][:3])
                       if used["files"] else "") + ".")
    if held["archived"]:
        return "nothing", says
    if act["holds"]:
        says.append("Before archiving: " + "; ".join(act["holds"]) + ".")
    if held["empty"] and not act["holds"]:
        says.append(f"Archiving it loses nothing. qmcp does not archive: {act['command']}, "
                    f"or the settings page, is a person's to run.")
        return "archive", says
    says.append("Whether to archive it is for a person who has read it. "
                f"qmcp does not archive: {act['command']} is a person's to run.")
    return "read", says


WHERE = {"type": "string",
         "description": "A git clone on this machine to search, as a directory's path"}


@tool_registry.register(
    name="repository_facts",
    reads_only=True,
    description=(
        "What the host says of one repository, by owner/name: whether it is empty, archived, "
        "private or a fork and of what, when it was made and last pushed, its size, and how "
        "many pull requests and issues are open. Asks the host once. For what would replace "
        "it, use repository_successor."
    ),
    input_schema={"type": "object", "properties": {"repository": REPOSITORY},
                  "required": ["repository"]},
)
def repository_facts(params: dict[str, Any]) -> dict[str, Any]:
    return facts(*named(params))


@tool_registry.register(
    name="repository_successor",
    reads_only=True,
    description=(
        "The other repositories of the same owner whose names are like this one's, each with "
        "whether it is empty or archived and when it was last pushed. `successor` is the one "
        "that holds work and is not archived, when there is exactly one. Names are compared, "
        "not contents."
    ),
    input_schema={"type": "object", "properties": {"repository": REPOSITORY},
                  "required": ["repository"]},
)
def repository_successor(params: dict[str, Any]) -> dict[str, Any]:
    return successor(*named(params))


@tool_registry.register(
    name="repository_references",
    reads_only=True,
    description=(
        "Where a clone on this machine names a repository: each file that holds its name as a "
        "whole word, with the lines. `where` is the clone to search. It searches tracked "
        "files only, and asks the host nothing."
    ),
    input_schema={"type": "object", "properties": {"repository": REPOSITORY, "where": WHERE},
                  "required": ["repository", "where"]},
)
def repository_references(params: dict[str, Any]) -> dict[str, Any]:
    _, name = named(params)
    return references(name, str(params.get("where") or ""))


@tool_registry.register(
    name="repository_archive_proposal",
    reads_only=True,
    description=(
        "The act of archiving one repository, named and not made: the command, the settings "
        "page, what undoes it, what would be lost, and `holds`, every reason found for not "
        "doing it yet. qmcp never archives; a person runs the command or presses on the page."
    ),
    input_schema={"type": "object", "properties": {"repository": REPOSITORY},
                  "required": ["repository"]},
)
def repository_archive_proposal(params: dict[str, Any]) -> dict[str, Any]:
    return proposal(facts(*named(params)))


@tool_registry.register(
    name="repository_triage",
    reads_only=True,
    description=(
        "Everything the other repository tools answer about one repository, in one call: its "
        "`facts`, its `successor`, its `references` when `where` names a clone to search, and "
        "the `proposal` to archive it. `suggests` is archive, read or nothing, by fixed rules, "
        "and `says` gives the reasons in plain sentences. It changes nothing."
    ),
    input_schema={"type": "object", "properties": {
        "repository": REPOSITORY,
        "where": {**WHERE, "description": WHERE["description"] + "; left out, none is searched"}},
        "required": ["repository"]},
)
def repository_triage(params: dict[str, Any]) -> dict[str, Any]:
    owner, name = named(params)
    held = facts(owner, name)
    after = successor(owner, name)
    where = str(params.get("where") or "").strip()
    used = references(name, where) if where else None
    act = proposal(held)
    suggests, says = said(held, after, used, act)
    return {"repository": held["repository"], "suggests": suggests, "says": says,
            "facts": held, "successor": after, "references": used, "proposal": act}
