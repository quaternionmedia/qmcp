"""Tools that read dossier: the projects it tracks, and what it holds on each.

`dossier_projects`, `dossier_project`, `dossier_docs` and `dossier_health` ask
the dossier named by `QMCP_DOSSIER_URL`. `docs/integrations/dossier.md` is the
reference.

Every tool here reads what dossier already holds. None syncs, clones or
registers, and none calls a route of dossier's that asks GitHub, whose
allowance other work shares. What dossier holds is as old as its last sync, so
each answer about a project carries `synced_at`.
"""

from __future__ import annotations

from typing import Any

from qmcp.tools.reader import AppReader, segment, telling, the_one
from qmcp.tools.registry import tool_registry

DOSSIER = AppReader("dossier", "http://127.0.0.1:8000")

SMALL_WORDS = frozenset({"a", "an", "the", "of", "project", "repo", "repository"})
LIST_ROWS = 60
SECTIONS = 5
"""The most sections a search returns with their text."""

SECTION_CHARS = 1_200
DEPENDENCIES = 40

NAME = {"type": "string",
        "description": "The project's name, such as kite or acme/kite"}


def _path(route: str, params: dict[str, Any]) -> str:
    row = the_one(DOSSIER.get("/projects", list), "name", params.get("name"),
                  small=SMALL_WORDS, shown=LIST_ROWS)
    return f"/{route}/{segment(row['name'])}"


@tool_registry.register(
    name="dossier_projects",
    reads_only=True,
    description=(
        "List the projects dossier tracks: each one's name, what it is, its main language, when "
        "dossier last synced it, and whether it is archived or a fork. `search` keeps the ones "
        "whose name, description or language carries any of its words."
    ),
    input_schema={"type": "object", "properties": {
        "search": {"type": "string", "description": "Words to look for, such as python or kite"}}},
)
def dossier_projects(params: dict[str, Any]) -> dict[str, Any]:
    rows = [{"name": p.get("name"), "description": p.get("description"),
             "language": p.get("github_language"), "synced_at": p.get("last_synced_at"),
             "archived": bool(p.get("is_archived")), "fork": bool(p.get("is_fork"))}
            for p in DOSSIER.get("/projects", list)]
    rows.sort(key=lambda row: str(row["name"]).lower())
    words = set(telling(params.get("search"), SMALL_WORDS))
    found = [r for r in rows if words & set(telling(
        f"{r['name']} {r['description'] or ''} {r['language'] or ''}"))] if words else rows
    answer: dict[str, Any] = {"projects": found[:LIST_ROWS], "count": len(found)}
    if words and not found:
        answer["names_there_are"] = [r["name"] for r in rows[:LIST_ROWS]]
    return answer


@tool_registry.register(
    name="dossier_project",
    reads_only=True,
    description=(
        "One project's facts, by name: its version, languages and dependencies, its last release, "
        "and how many open issues, open pull requests, contributors and branches it had when "
        "dossier last synced it, at `synced_at`. For what its documentation says, use dossier_docs."
    ),
    input_schema={"type": "object", "properties": {"name": NAME}, "required": ["name"]},
)
def dossier_project(params: dict[str, Any]) -> dict[str, Any]:
    held = DOSSIER.get(_path("dossier", params), dict)
    project, needs = held.get("project") or {}, held.get("dependencies") or {}
    return {
        **{key: project.get(key) for key in
           ("name", "description", "language", "version", "synced_at")},
        "languages": {one["name"]: f"{one['percentage']}%" for one in held.get("tech_stack") or []},
        "depends_on": {kind: [f"{one['name']} {one.get('version') or ''}".strip()
                              for one in ones[:DEPENDENCIES]] for kind, ones in needs.items()},
        "dependency_counts": {kind: len(ones) for kind, ones in needs.items()},
        "activity": held.get("activity"),
        "documentation_sections": (held.get("overview") or {}).get("doc_sections"),
    }


@tool_registry.register(
    name="dossier_docs",
    reads_only=True,
    description=(
        "What one project's own documentation says, by name: how to install, run or use it. "
        "`search` is one word or phrase to find in it, and returns the text of the sections that "
        "carry it. Without a search, or when nothing carries it, it lists the sections' titles."
    ),
    input_schema={"type": "object", "properties": {
        "name": NAME,
        "search": {"type": "string",
                   "description": "One word or exact phrase to find, such as install"}},
        "required": ["name"]},
)
def dossier_docs(params: dict[str, Any]) -> dict[str, Any]:
    path, search = _path("docs", params), str(params.get("search") or "").strip()
    every = {"level": "technical"}
    if search:
        read = DOSSIER.get(path, dict, {**every, "search": search})
        found = read.get("sections") or []
        if found:
            return {"project": read.get("project_name"), "count": len(found), "sections": [
                {"title": s.get("title"), "text": str(s.get("content") or "")[:SECTION_CHARS],
                 "cut": len(str(s.get("content") or "")) > SECTION_CHARS}
                for s in found[:SECTIONS]]}
    read = DOSSIER.get(path, dict, every)
    answer = {"project": read.get("project_name"),
              "titles": [s.get("title") for s in read.get("sections") or []][:LIST_ROWS]}
    return {**answer, "none_carry": search} if search else answer


@tool_registry.register(
    name="dossier_health",
    reads_only=True,
    description="Whether dossier answers.",
    input_schema={"type": "object", "properties": {}},
)
def dossier_health(params: dict[str, Any]) -> dict[str, Any]:
    return DOSSIER.get("/health", dict)
