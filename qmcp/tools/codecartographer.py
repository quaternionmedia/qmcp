"""Tools that read codecartographer: the projects it can draw, and how languages write a thing.

`codecartographer_projects`, `codecartographer_project`,
`codecartographer_families`, `codecartographer_constructs`,
`codecartographer_construct` and `codecartographer_sources` ask the
codecartographer named by `QMCP_CODECARTOGRAPHER_URL`.
`docs/integrations/codecartographer.md` is the reference.

Every tool here reads what codecartographer holds. None asks it to parse a
repository or to open a path, so no tool reads a file somebody names, and none
reaches GitHub.
"""

from __future__ import annotations

from typing import Any

from qmcp.tools.reader import AppError, AppReader, segment, telling, the_one
from qmcp.tools.registry import tool_registry

CODECARTOGRAPHER = AppReader("codecartographer", "http://127.0.0.1:2718")

SMALL_WORDS = frozenset({"a", "an", "the", "of", "project", "family", "construct"})


def _results(path: str) -> dict[str, Any]:
    """What codecartographer found. It answers 200 with `unreadable` or
    `unreachable` when a source of its own is missing, which is raised here."""
    results = CODECARTOGRAPHER.get(path, dict).get("results")
    if not isinstance(results, dict):
        raise AppError(f"codecartographer answered GET {path} without results; the address may"
                       " name another server")
    if results.get("unreadable") or results.get("unreachable"):
        raise AppError(f"codecartographer could not read what GET {path} needs:"
                       f" {results.get('problem')}. {results.get('remedy') or ''}".strip())
    return results


def _project(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in ("name", "description", "families", "phase", "governed")}


@tool_registry.register(
    name="codecartographer_projects",
    reads_only=True,
    description=(
        "List the public projects on the map: each one's name, what it is, the families it is in, "
        "its phase, and whether it is governed. `family` keeps one family's, and `search` the "
        "ones whose name or description carries any of its words. For a project you can name, use "
        "codecartographer_project."
    ),
    input_schema={"type": "object", "properties": {
        "family": {"type": "string",
                   "description": "A family, as codecartographer_families lists it"},
        "search": {"type": "string", "description": "Words to look for, such as lighting"}}},
)
def codecartographer_projects(params: dict[str, Any]) -> dict[str, Any]:
    held = _results("/show/subjects")
    rows = [_project(row) for row in held.get("projects") or []]
    if str(params.get("family") or "").strip():
        family = the_one([{"family": f["name"]} for f in held.get("families") or []], "family",
                         params["family"], small=SMALL_WORDS)["family"]
        rows = [row for row in rows if family in (row["families"] or [])]
    words = set(telling(params.get("search"), SMALL_WORDS))
    found = [r for r in rows if words & set(telling(f"{r['name']} {r['description'] or ''}"))
             ] if words else rows
    answer: dict[str, Any] = {"projects": found, "count": len(found),
                              "private_and_not_named": held.get("private")}
    if words and not found:
        answer["names_there_are"] = [row["name"] for row in rows]
    return answer


@tool_registry.register(
    name="codecartographer_project",
    reads_only=True,
    description=(
        "One project on the map, by name. Use it for any question about a project you can name: "
        "what it is, which families it is in, what phase or version it is at, whether it is "
        "governed, and the capabilities declared for it, each with how far it has got and what it "
        "cannot do."
    ),
    input_schema={"type": "object", "properties": {
        "name": {"type": "string", "description": "The project's name, such as qmcp"}},
        "required": ["name"]},
)
def codecartographer_project(params: dict[str, Any]) -> dict[str, Any]:
    row = the_one(_results("/show/subjects").get("projects") or [], "name", params.get("name"),
                  small=SMALL_WORDS)
    declared = _results("/capabilities/data").get("capabilities") or []
    return {**_project(row), "capabilities": [
        {"title": c.get("title"), "reached": c.get("phase"), "what": c.get("what"),
         "cannot_see": c.get("cannot_see")}
        for c in declared if str(c.get("repo") or "").split("/")[-1] == row["name"]]}


@tool_registry.register(
    name="codecartographer_families",
    reads_only=True,
    description=(
        "List the families there are: each one's name, what it is for, how many projects are in "
        "it, and the names of the public ones. For more on a project, use "
        "codecartographer_project."
    ),
    input_schema={"type": "object", "properties": {}},
)
def codecartographer_families(params: dict[str, Any]) -> list[dict[str, Any]]:
    held = _results("/show/subjects")
    return [{"name": f.get("name"), "drives": f.get("drives"), "count": f.get("all_members"),
             "projects": [p.get("name") for p in held.get("projects") or []
                          if f.get("name") in (p.get("families") or [])],
             "within": f.get("within")} for f in held.get("families") or []]


@tool_registry.register(
    name="codecartographer_constructs",
    reads_only=True,
    description=(
        "List the programming constructs it compares across languages, such as a loop, a class or "
        "a macro: each one's name, what it means, and which languages have it."
    ),
    input_schema={"type": "object", "properties": {
        "search": {"type": "string", "description": "Words to look for, such as memory"}}},
)
def codecartographer_constructs(params: dict[str, Any]) -> dict[str, Any]:
    rows = [{key: c.get(key) for key in ("name", "gloss", "languages")}
            for c in _results("/lexicon/constructs").get("constructs") or []]
    words = set(telling(params.get("search"), SMALL_WORDS))
    found = [r for r in rows if words & set(telling(f"{r['name']} {r['gloss']}"))
             ] if words else rows
    answer: dict[str, Any] = {"constructs": found, "count": len(found)}
    if words and not found:
        answer["names_there_are"] = [row["name"] for row in rows]
    return answer


@tool_registry.register(
    name="codecartographer_construct",
    reads_only=True,
    description=(
        "How each language writes one programming construct, by name: the keywords that spell it, "
        "and a note, which says so where a language has no spelling for it."
    ),
    input_schema={"type": "object", "properties": {
        "name": {"type": "string",
                 "description": "The construct's name, such as Volatile access or loop"}},
        "required": ["name"]},
)
def codecartographer_construct(params: dict[str, Any]) -> dict[str, Any]:
    row = the_one([{"name": c["name"], "at": c["id"]}
                   for c in _results("/lexicon/constructs").get("constructs") or []],
                  "name", params.get("name"), small=SMALL_WORDS)
    read = _results(f"/lexicon/chrestomathy/{segment(row['at'])}")
    return {"name": row["name"], "gloss": (read.get("construct") or {}).get("gloss"),
            "languages": {one.get("display_name"): {
                "written": [t.get("token") for t in one.get("tokens") or []],
                "note": one.get("note")} for one in read.get("languages") or []}}


@tool_registry.register(
    name="codecartographer_sources",
    reads_only=True,
    description=(
        "Whether codecartographer answers, and whether each source it draws from is there: the "
        "harness, the corpus, the overview, the families and the conversations, with what is "
        "wrong and how to fix it."
    ),
    input_schema={"type": "object", "properties": {}},
)
def codecartographer_sources(params: dict[str, Any]) -> dict[str, Any]:
    held = _results("/estate/seams")
    return {"sources": [{"name": s.get("name"), "role": s.get("role"), "there": s.get("ok"),
                         "problem": s.get("problem") or None, "remedy": s.get("remedy") or None}
                        for s in held.get("seams") or []], "there": held.get("live")}
