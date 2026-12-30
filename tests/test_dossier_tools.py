"""The dossier tools.

dossier is a stand-in behind `httpx.MockTransport`; nothing here needs a
running one. What it answers is `tests/dossier_answers.json`: dossier's own
answers about invented projects, by route, with a documentation search after
the `?`.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import qmcp.config
import qmcp.tools.dossier as dossier
from qmcp.tools import published_registry
from qmcp.tools.reader import AppError

ANSWERS = json.loads(Path(__file__).with_name("dossier_answers.json").read_text(encoding="utf-8"))


@pytest.fixture
def app(monkeypatch):
    held = SimpleNamespace(asked=[], routes=json.loads(json.dumps(ANSWERS)))

    def handle(request: httpx.Request) -> httpx.Response:
        held.asked.append(request)
        search = request.url.params.get("search")
        answer = held.routes.get(request.url.path + (f"?{search}" if search else ""))
        if answer is None:
            return httpx.Response(404, json={"detail": "Project not found"})
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(dossier.DOSSIER, "transport", httpx.MockTransport(handle))
    settings = SimpleNamespace(dossier_url="http://dossier.test", dossier_timeout=2.0)
    monkeypatch.setattr(qmcp.config, "get_settings", lambda: settings)
    return held


def names(listed):
    return [row["name"] for row in listed["projects"]]


def test_the_projects_are_listed_with_what_sets_them_apart(app):
    listed = dossier.dossier_projects({})
    assert names(listed) == ["acme/kite", "acme/lantern", "acme/old-press"]
    assert [row["archived"] for row in listed["projects"]] == [False, False, True]
    assert listed["count"] == 3 and listed["projects"][0]["synced_at"].startswith("2026-03-02")


@pytest.mark.parametrize(("search", "found"), [
    ("RUST", ["acme/lantern"]), ("the kite", ["acme/kite"]), ("letterpress", ["acme/old-press"]),
    ("which are archived", ["acme/old-press"])])
def test_a_search_reads_the_name_the_description_and_the_language(app, search, found):
    assert names(dossier.dossier_projects({"search": search})) == found


def test_a_search_that_finds_nothing_says_what_there_is(app):
    missed = dossier.dossier_projects({"search": "the submarine"})
    assert missed["projects"] == [] and "acme/kite" in missed["names_there_are"]


@pytest.mark.parametrize("name", ["acme/kite", "kite", "the kite project"])
def test_a_project_is_found_by_its_name_or_its_repository(app, name):
    read = dossier.dossier_project({"name": name})
    assert read["name"] == "acme/kite" and read["version"] == "1.4.0"
    assert app.asked[-1].url.raw_path == b"/dossier/acme%2Fkite"


def test_a_projects_facts_are_the_ones_dossier_holds(app):
    read = dossier.dossier_project({"name": "kite"})
    assert read["languages"] == {"Python": "88.0%", "Shell": "12.0%"}
    assert read["depends_on"]["runtime"] == ["httpx >=0.28", "numpy >=2.0"]
    assert read["dependency_counts"] == {"runtime": 2, "dev": 1}
    assert read["activity"]["open_issues"] == 3 and read["activity"]["open_prs"] == 1
    assert read["synced_at"].startswith("2026-03-02")


def test_a_cut_list_of_dependencies_still_says_how_many(app, monkeypatch):
    monkeypatch.setattr(dossier, "DEPENDENCIES", 1)
    read = dossier.dossier_project({"name": "kite"})
    assert len(read["depends_on"]["runtime"]) == 1 and read["dependency_counts"]["runtime"] == 2


def test_a_project_nobody_tracks_is_refused_with_the_names_there_are(app):
    with pytest.raises(AppError, match="no name matches 'submarine'.*acme/lantern"):
        dossier.dossier_project({"name": "submarine"})
    with pytest.raises(AppError, match="3 match the name 'acme'"):
        dossier.dossier_docs({"name": "acme"})


def test_the_documentation_is_searched_and_its_text_returned(app):
    read = dossier.dossier_docs({"name": "kite", "search": "gust"})
    [section] = read["sections"]
    assert section["title"] == "Wind" and "40 km/h" in section["text"] and not section["cut"]
    assert app.asked[-1].url.params["level"] == "technical"


def test_a_long_section_says_it_was_cut(app, monkeypatch):
    monkeypatch.setattr(dossier, "SECTION_CHARS", 10)
    [section] = dossier.dossier_docs({"name": "kite", "search": "gust"})["sections"]
    assert len(section["text"]) == 10 and section["cut"]


def titles(search):
    read = dossier.dossier_docs({"name": "kite", "search": search})
    return [section["title"] for section in read["sections"]]


def test_a_phrase_no_section_carries_is_looked_for_by_its_words(app):
    assert titles("gust speed") == ["Wind"]
    assert titles("is gust") == ["Wind"]


def test_the_section_carrying_the_most_words_comes_first(app):
    for word, found in (("one", ["Install", "Wind"]),
                        ("two", ["Wind"]), ("one two", [])):
        app.routes[f"/docs/acme/kite?{word}"] = {
            "sections": [{"title": title, "content": title} for title in found]}
    assert titles("one two") == ["Wind", "Install"]


def test_a_search_nothing_carries_returns_the_titles(app):
    read = dossier.dossier_docs({"name": "kite", "search": "boat"})
    assert read["none_carry"] == "boat" and read["titles"] == ["Install", "Wind"]
    assert "none_carry" not in dossier.dossier_docs({"name": "kite"})


def test_no_tool_changes_dossier_or_has_it_ask_github(app):
    ours = [t for t in published_registry().list_tools() if t.name.startswith("dossier_")]
    assert len(ours) == 4 and all(t.reads_only for t in ours)
    for tool in ours:
        tool.handler({"name": "kite", "search": "gust"})
    assert {request.method for request in app.asked} == {"GET"}
    assert not any(request.url.path.startswith(("/github", "/clones")) for request in app.asked)


@pytest.mark.parametrize("handler", [dossier.dossier_project, dossier.dossier_docs])
def test_a_name_is_required(app, handler):
    with pytest.raises(ValueError, match="name is required"):
        handler({"name": " "})
