"""The codecartographer tools.

codecartographer is a stand-in behind `httpx.MockTransport`; nothing here
needs a running one. What it answers is `tests/codecartographer_answers.json`:
its own answers, by route, with the lists cut to a few rows.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import qmcp.config
import qmcp.tools.codecartographer as cc
from qmcp.tools import published_registry
from qmcp.tools.reader import AppError

ANSWERS = json.loads(
    Path(__file__).with_name("codecartographer_answers.json").read_text(encoding="utf-8"))


@pytest.fixture
def app(monkeypatch):
    held = SimpleNamespace(asked=[], routes=json.loads(json.dumps(ANSWERS)))

    def handle(request: httpx.Request) -> httpx.Response:
        held.asked.append((request.method, request.url.path))
        answer = held.routes.get(request.url.path)
        if answer is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(cc.CODECARTOGRAPHER, "transport", httpx.MockTransport(handle))
    settings = SimpleNamespace(codecartographer_url="http://cc.test", codecartographer_timeout=2.0)
    monkeypatch.setattr(qmcp.config, "get_settings", lambda: settings)
    return held


def names(rows):
    return {row["name"] for row in rows}


def test_the_projects_are_listed_and_the_private_ones_counted(app):
    listed = cc.codecartographer_projects({})
    assert {"qmcp", "rad", "moat"} <= names(listed["projects"])
    assert listed["count"] == 6 and listed["private_and_not_named"] == 9


@pytest.mark.parametrize("family", ["infra", "the INFRA family"])
def test_a_family_keeps_its_own_projects(app, family):
    listed = cc.codecartographer_projects({"family": family})
    assert names(listed["projects"]) == {"moat", "ztgui"}


def test_a_family_nobody_declared_is_refused_with_the_ones_there_are(app):
    with pytest.raises(AppError, match="no family matches 'boats'; there are commons; core"):
        cc.codecartographer_projects({"family": "boats"})


def test_a_search_reads_the_name_and_the_description(app):
    assert names(cc.codecartographer_projects({"search": "radial"})["projects"]) == {
        "rad", "rad-godot"}
    missed = cc.codecartographer_projects({"search": "submarine"})
    assert missed["count"] == 0 and "rad" in missed["names_there_are"]


def test_a_project_carries_only_its_own_capabilities(app):
    read = cc.codecartographer_project({"name": "qmcp"})
    assert read["families"] == ["core"]
    reached = {c["title"]: c["reached"] for c in read["capabilities"]}
    assert reached["The governed seam"] == "execution" and len(reached) == 2
    assert cc.codecartographer_project({"name": "moat"})["capabilities"] == []


def test_a_full_name_is_not_confused_with_a_longer_one(app):
    assert cc.codecartographer_project({"name": "rad"})["name"] == "rad"


def test_the_families_say_what_they_are_for(app):
    [infra] = [f for f in cc.codecartographer_families({}) if f["name"] == "infra"]
    assert infra["count"] == 5 and infra["drives"].startswith("where a thing runs")


def test_a_family_names_the_public_projects_that_state_it(app):
    held = {f["name"]: f["projects"] for f in cc.codecartographer_families({})}
    assert held["infra"] == ["moat", "ztgui"] and held["irl"] == ["apothecary"]
    assert held["performing"] == []


def test_the_constructs_are_searched_by_meaning(app):
    found = cc.codecartographer_constructs({"search": "volatile"})["constructs"]
    assert names(found) == {"Volatile access"}
    assert "Loop" in cc.codecartographer_constructs({"search": "boat"})["names_there_are"]


@pytest.mark.parametrize("name", ["Volatile access", "volatile"])
def test_a_construct_says_how_each_language_writes_it(app, name):
    read = cc.codecartographer_construct({"name": name})
    assert read["languages"]["C"]["written"] == ["volatile"]
    assert read["languages"]["Rust"]["written"] == []
    assert "read_volatile" in read["languages"]["Rust"]["note"]


def test_a_source_that_is_missing_says_how_to_fix_it(app):
    sources = {s["name"]: s for s in cc.codecartographer_sources({})["sources"]}
    assert sources["families"]["there"] is True and sources["families"]["problem"] is None
    assert sources["overview"]["there"] is False and sources["overview"]["remedy"]


@pytest.mark.parametrize("key", ["unreadable", "unreachable"])
def test_an_absence_inside_a_200_is_an_error(app, key):
    app.routes["/show/subjects"] = {"results": {
        key: True, "problem": "no families document", "remedy": "check out the submodule"}}
    with pytest.raises(AppError, match="no families document. check out the submodule"):
        cc.codecartographer_families({})


def test_an_answer_without_results_is_another_servers(app):
    app.routes["/show/subjects"] = {"status": "ok"}
    with pytest.raises(AppError, match="may name another server"):
        cc.codecartographer_families({})


def test_no_tool_has_it_parse_or_open_a_path(app):
    ours = [t for t in published_registry().list_tools()
            if t.name.startswith("codecartographer_")]
    assert len(ours) == 6 and all(t.reads_only for t in ours)
    for tool in ours:
        tool.handler({"name": "volatile" if tool.name.endswith("construct") else "rad"})
    assert {method for method, _ in app.asked} == {"GET"}
    assert not any(path.startswith(("/repo", "/parse", "/c-parser")) for _, path in app.asked)
