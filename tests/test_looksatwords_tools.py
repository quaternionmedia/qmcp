"""The looksatwords tools, and the reader they share with the apps after them.

looksatwords is a stand-in behind `httpx.MockTransport`; nothing here needs a
running one. What it answers is `tests/looksatwords_answers.json`:
looksatwords' own answers, by route, from the commit its `_source` names.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import qmcp.config
import qmcp.tools.looksatwords as law
from qmcp.tools import published_registry
from qmcp.tools.reader import AppError, segment

ANSWERS = json.loads(
    Path(__file__).with_name("looksatwords_answers.json").read_text(encoding="utf-8"))
URL = "http://looksatwords.test"


@pytest.fixture
def app(monkeypatch):
    """The stand-in: what it was asked, and the routes a test may change."""
    held = SimpleNamespace(asked=[], routes=dict(ANSWERS), raises=None)

    def handle(request: httpx.Request) -> httpx.Response:
        held.asked.append((request.method, request.url.path))
        if held.raises:
            raise held.raises
        answer = held.routes.get(request.url.path)
        if isinstance(answer, httpx.Response):
            return answer
        if answer is None:
            return httpx.Response(404, json={"detail": "Conversation not found"})
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(law.LOOKSATWORDS, "transport", httpx.MockTransport(handle))
    configure(monkeypatch, URL + "/")
    return held


def configure(monkeypatch, url):
    settings = SimpleNamespace(looksatwords_url=url, looksatwords_timeout=2.0)
    monkeypatch.setattr(qmcp.config, "get_settings", lambda: settings)


def test_the_conversations_are_listed_newest_first(app):
    listed = law.looksatwords_conversations({})
    assert [row["id"] for row in listed["conversations"]] == [3, 2, 1]
    assert listed["count"] == 3 and "titles_there_are" not in listed
    assert listed["conversations"][0]["speakers"] == 3


def test_a_search_that_finds_nothing_says_what_there_is(app):
    found = law.looksatwords_conversations({"search": "PRINTER"})
    assert [row["title"] for row in found["conversations"]] == ["The broken printer"]
    missed = law.looksatwords_conversations({"search": "the football"})
    assert missed["count"] == 0 and "Choosing a paint" in missed["titles_there_are"]


def test_a_conversation_carries_its_speakers_topics_and_tangents(app):
    read = law.looksatwords_conversation({"id": 1})
    assert read["speakers"]["Maya"] == {"messages": 4, "words": 20, "mood": "positive"}
    assert read["topics"][:2] == ["Theatre", "Lighting"]
    assert read["mood"] == "positive"
    [tangent] = read["tangents"]
    assert tangent["came_back"] and "cat" in tangent["began_with"]
    assert "text" not in read


def test_topics_are_ordered_by_how_much_they_carried(app):
    held = json.loads(json.dumps(ANSWERS["/api/conversations/1"]))
    held["threads"].reverse()
    app.routes["/api/conversations/1"] = held
    assert law.looksatwords_conversation({"id": 1})["topics"][0] == "Theatre"


def test_a_tangent_nobody_returned_from_did_not_come_back(app):
    held = json.loads(json.dumps(ANSWERS["/api/conversations/1"]))
    held["tangents"][0]["resolution_text"] = None
    app.routes["/api/conversations/1"] = held
    assert law.looksatwords_conversation({"id": 1})["tangents"][0]["came_back"] is False


def test_a_long_transcript_is_read_in_parts_that_join(app, monkeypatch):
    monkeypatch.setattr(law, "TRANSCRIPT_CHARS", 100)
    parts, start = [], 0
    while start is not None:
        part = law.looksatwords_transcript({"id": 1, "start": start})
        parts.append(part["text"])
        start = part["next_start"]
    assert len(parts) > 2 and "".join(parts) == ANSWERS["/api/conversations/1"]["text"]


def test_collections_are_listed_and_read(app):
    assert law.looksatwords_collections({})[0]["name"] == "Spring show"
    read = law.looksatwords_collection({"id": 1})
    assert [c["mood"] for c in read["conversations"]] == ["positive", "negative"]
    assert set(read["speakers"]) == {"Maya", "Theo", "Ines", "Omar"}


def test_every_tool_reads_and_says_so(app):
    ours = [t for t in published_registry().list_tools() if t.name.startswith("looksatwords_")]
    assert len(ours) == 6 and all(t.reads_only for t in ours)
    for tool in ours:
        published_registry().get(tool.name).handler({"id": 1})
    assert {method for method, _ in app.asked} == {"GET"}


@pytest.mark.parametrize("title", ["Planning the spring show", "the spring show",
                                   "the conversation about the spring show", "SPRING"])
def test_a_title_or_its_telling_words_find_the_conversation(app, title):
    assert law.looksatwords_conversation({"title": title})["id"] == 1
    assert law.looksatwords_transcript({"title": title})["id"] == 1


def test_a_collection_is_found_by_its_name(app):
    assert law.looksatwords_collection({"name": "spring show"})["id"] == 1


@pytest.mark.parametrize("title", ["the football match", "the", "print", "the broken promise"])
def test_a_title_nobody_gave_is_refused_with_the_titles_there_are(app, title):
    with pytest.raises(AppError, match="no title matches .* 2: The broken printer"):
        law.looksatwords_transcript({"title": title})


def test_words_two_titles_hold_are_not_guessed_between(app):
    rows = json.loads(json.dumps(ANSWERS["/api/conversations"]))
    rows[1]["title"] = "The spring show, again"
    app.routes["/api/conversations"] = rows
    with pytest.raises(AppError, match="2 match the title") as refused:
        law.looksatwords_conversation({"title": "spring show"})
    assert "Choosing a paint" not in str(refused.value)


def test_a_full_title_wins_over_one_that_holds_it(app):
    rows = json.loads(json.dumps(ANSWERS["/api/conversations"]))
    rows[1]["title"] = "Planning the spring show again"
    app.routes["/api/conversations"] = rows
    assert law.looksatwords_conversation({"title": "planning the spring show"})["id"] == 1


def test_the_analysis_says_where_what_was_said_is(app):
    assert "looksatwords_transcript" in law.looksatwords_conversation({"id": 1})["note"]


def test_an_id_stays_one_segment_of_the_path():
    assert segment("../database/export") == "..%2Fdatabase%2Fexport"


@pytest.mark.parametrize("given", [{}, {"id": None}, {"id": ""}, {"title": " "}])
def test_no_id_is_refused_before_anything_is_asked(app, given):
    with pytest.raises(ValueError, match="id or title is required"):
        law.looksatwords_conversation(given)
    assert app.asked == []


@pytest.mark.parametrize("url", [None, "", "  "])
def test_unset_says_which_setting_names_it(app, monkeypatch, url):
    configure(monkeypatch, url)
    with pytest.raises(AppError, match="not configured: set QMCP_LOOKSATWORDS_URL"):
        law.looksatwords_health({})


@pytest.mark.parametrize(("raised", "said"), [
    (httpx.ReadTimeout("slow"), r"in time \(ReadTimeout, 2 s\)"),
    (httpx.ConnectError("refused"), "could not be reached"),
])
def test_no_answer_is_said_to_be_none(app, raised, said):
    app.raises = raised
    with pytest.raises(AppError, match=said):
        law.looksatwords_collections({})


def test_a_refusal_carries_the_apps_own_words(app):
    with pytest.raises(AppError, match=r"\(404\): Conversation not found"):
        law.looksatwords_transcript({"id": 99})


@pytest.mark.parametrize("answer", [httpx.Response(200, text="<html>"),
                                    httpx.Response(200, json={"a": 1})])
def test_another_servers_answer_is_not_taken_for_looksatwords(app, answer):
    app.routes["/api/conversations"] = answer
    with pytest.raises(AppError, match="may name another server"):
        law.looksatwords_conversations({})
