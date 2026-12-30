"""Tools that read looksatwords: the conversations it has analysed, and what was in them.

`looksatwords_conversations`, `looksatwords_conversation`,
`looksatwords_transcript`, `looksatwords_collections`,
`looksatwords_collection` and `looksatwords_health` ask the looksatwords named
by `QMCP_LOOKSATWORDS_URL`. `docs/integrations/looksatwords.md` is the
reference: each tool's input and output, and the errors.

Every tool here reads. None analyses, generates, gathers, imports or deletes;
looksatwords does those through routes no tool names. A transcript is what
people said, and the server records a tool's result: reading one puts its text
in qmcp's database on this machine.
"""

from __future__ import annotations

import re
from typing import Any

from qmcp.tools.reader import AppError, AppReader, segment
from qmcp.tools.registry import tool_registry

LOOKSATWORDS = AppReader("looksatwords", "http://127.0.0.1:1414")

TOP_WORDS = 10
TRANSCRIPT_CHARS = 4_000
"""The most of a transcript one call returns; `start` reads on."""

LIST_ROWS = 50

SMALL_WORDS = {"a", "an", "the", "about", "of", "on", "conversation", "collection"}
"""Words that tell no title from another."""

SAID_ELSEWHERE = ("This is an analysis, not what was said. A number, a decision or a detail "
                  "somebody gave is in looksatwords_transcript.")


def _telling(text: Any) -> list[str]:
    """The words of a title or a search, lowercased, without the small ones."""
    words = re.findall(r"\w+", str(text or "").lower())
    return [word for word in words if word not in SMALL_WORDS]


def _which(params: dict[str, Any], path: str, name: str) -> str:
    """The path of the one row of `path` that is asked for, by `id` or by `name`.

    A name is one row's in full, or words only one row's name holds. Anything
    else is refused with the names there are, so that no row is guessed at.
    """
    if params.get("id") not in (None, ""):
        return f"{path}/{segment(params['id'])}"
    asked = str(params.get(name) or "").strip()
    if not asked:
        raise ValueError(f"id or {name} is required")
    rows = LOOKSATWORDS.get(path, list)
    found = [r for r in rows if str(r.get(name)).lower() == asked.lower()]
    if not found and (words := _telling(asked)):
        found = [r for r in rows if set(words) <= set(_telling(r.get(name)))]
    if len(found) == 1:
        return f"{path}/{segment(found[0]['id'])}"
    listed = "; ".join(f"{r.get('id')}: {r.get(name)}" for r in (found or rows)[:LIST_ROWS])
    raise AppError(f"{len(found) or 'no'} {name}s match {asked!r}; there are {listed or 'none'}")


def _row(conversation: dict[str, Any]) -> dict[str, Any]:
    return {"id": conversation.get("id"), "title": conversation.get("title"),
            "created_at": conversation.get("created_at"),
            "speakers": conversation.get("speaker_count"),
            "topics": conversation.get("thread_count"),
            "tangents": conversation.get("tangent_count")}


def _speakers(said: dict[str, Any] | None) -> dict[str, Any]:
    return {name: {"messages": one.get("message_count"), "words": one.get("total_words"),
                   "mood": one.get("sentiment_label")}
            for name, one in (said or {}).items()}


def _words(counted: list[dict[str, Any]] | None) -> dict[str, int]:
    return {one["word"]: one["count"] for one in (counted or [])[:TOP_WORDS]}


def _tangent(tangent: dict[str, Any]) -> dict[str, Any]:
    came_back = tangent.get("resolution_text")
    return {"began_with": tangent.get("start_text"), "came_back": came_back is not None,
            "came_back_with": came_back}


def _asks_for(name: str, listed_by: str, **more: Any) -> dict[str, Any]:
    """An input that names one row, by its `id` or its `name`."""
    return {"type": "object", "properties": {
        name: {"type": "string", "description": f"Its {name}, or the words that tell it apart"},
        "id": {"type": "integer", "description": f"Its id, only as {listed_by} listed it"},
        **more}}


@tool_registry.register(
    name="looksatwords_conversations",
    reads_only=True,
    description=(
        "List the conversations looksatwords has analysed, newest first: each one's id, title, "
        "when it was added, and how many speakers, topics and tangents it has. `search` keeps "
        "the ones whose title carries any of its words."
    ),
    input_schema={"type": "object", "properties": {
        "search": {"type": "string", "description": "Words to look for in the title"}}},
)
def looksatwords_conversations(params: dict[str, Any]) -> dict[str, Any]:
    rows = [_row(c) for c in LOOKSATWORDS.get("/api/conversations", list)]
    rows.sort(key=lambda row: row["id"] or 0, reverse=True)
    words = _telling(params.get("search"))
    found = [r for r in rows if any(w in str(r["title"]).lower() for w in words)] if words else rows
    answer: dict[str, Any] = {"conversations": found[:LIST_ROWS], "count": len(found)}
    if words and not found:
        # What there is, so a search in the wrong words is not read as nothing there.
        answer["titles_there_are"] = [r["title"] for r in rows[:LIST_ROWS]]
    return answer


@tool_registry.register(
    name="looksatwords_conversation",
    reads_only=True,
    description=(
        "What was in one conversation, by title or id: who spoke, with each speaker's messages, "
        "words and mood; the topics, strongest first; the tangents, where it wandered off and "
        "whether it came back; its overall mood; and its commonest words. It does not hold what "
        "was said: "
        "for a number, a decision or a detail, use looksatwords_transcript."
    ),
    input_schema=_asks_for("title", "looksatwords_conversations"),
)
def looksatwords_conversation(params: dict[str, Any]) -> dict[str, Any]:
    path = _which(params, "/api/conversations", "title")
    held = LOOKSATWORDS.get(path, dict)
    read = LOOKSATWORDS.get(f"{path}/analytics", dict)
    whole = read.get("aggregated") or {}
    topics = sorted(held.get("threads") or [], key=lambda t: t.get("total_intensity") or 0,
                    reverse=True)
    return {"id": held.get("id"), "title": held.get("title"),
            "messages": whole.get("total_messages"), "words": whole.get("total_words"),
            "mood": whole.get("overall_sentiment"),
            "speakers": _speakers(read.get("speaker_analytics")),
            "topics": [t.get("name") for t in topics],
            "tangents": [_tangent(t) for t in held.get("tangents") or []],
            "commonest_words": _words(whole.get("word_frequency")),
            "note": SAID_ELSEWHERE}


@tool_registry.register(
    name="looksatwords_transcript",
    reads_only=True,
    description=(
        "What was said in one conversation, by title or id: its text, a speaker to a line. Read it "
        "for a number, a decision or a detail somebody gave. A long one is cut, and "
        "`next_start` is the `start` that reads on."
    ),
    input_schema=_asks_for("title", "looksatwords_conversations", start={
        "type": "integer", "description": "Where to read from, in characters; 0 is the beginning"}),
)
def looksatwords_transcript(params: dict[str, Any]) -> dict[str, Any]:
    held = LOOKSATWORDS.get(_which(params, "/api/conversations", "title"), dict)
    text, start = str(held.get("text") or ""), max(0, int(params.get("start") or 0))
    end = start + TRANSCRIPT_CHARS
    return {"id": held.get("id"), "title": held.get("title"), "text": text[start:end],
            "next_start": end if end < len(text) else None}


@tool_registry.register(
    name="looksatwords_collections",
    reads_only=True,
    description=("List the collections, which are named groups of conversations: each one's id, "
                 "name, description, and how many conversations, messages and words it holds."),
    input_schema={"type": "object", "properties": {}},
)
def looksatwords_collections(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": c.get("id"), "name": c.get("name"), "description": c.get("description"),
             "conversations": c.get("conversation_count"), "messages": c.get("total_messages"),
             "words": c.get("total_words")}
            for c in LOOKSATWORDS.get("/api/collections", list)]


@tool_registry.register(
    name="looksatwords_collection",
    reads_only=True,
    description=("What was in one collection taken together, by name or id: its conversations "
                 "with each one's mood, its speakers, its overall mood and its commonest words."),
    input_schema=_asks_for("name", "looksatwords_collections"),
)
def looksatwords_collection(params: dict[str, Any]) -> dict[str, Any]:
    read = LOOKSATWORDS.get(_which(params, "/api/collections", "name") + "/analytics", dict)
    return {"id": read.get("collection_id"), "name": read.get("collection_name"),
            "messages": read.get("total_messages"), "words": read.get("total_words"),
            "mood": read.get("overall_sentiment"),
            "conversations": [{"id": c.get("id"), "title": c.get("title"),
                               "mood": c.get("sentiment")}
                              for c in read.get("conversation_summaries") or []],
            "speakers": _speakers(read.get("speaker_stats")),
            "commonest_words": _words(read.get("word_frequency"))}


@tool_registry.register(
    name="looksatwords_health",
    reads_only=True,
    description="Whether looksatwords answers.",
    input_schema={"type": "object", "properties": {}},
)
def looksatwords_health(params: dict[str, Any]) -> dict[str, Any]:
    return LOOKSATWORDS.get("/health", dict)
