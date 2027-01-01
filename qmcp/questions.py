"""An app's questions, asked of a local model that holds only tools that read.

    uv run qmcp localmodel ask <app> "<question>"
    uv run qmcp localmodel measure <app> --questions <file> --model <model:tag>

`ask` puts one question to the model a person chose for the app
(`qmcp.choices`). `measure` puts a question set to a candidate, several times
over, and judges each answer. Both offer the model the tools a qmcp server
publishes under the app's name that declare they only read, make each call
through that server, so it is a recorded invocation, and write a row per
answer (`AppAnswer`). Nothing here can act, so nothing is asked of the human
queue; the question is typed by the person who wants it answered. `beyond`
says when a question was more than the model could answer from its tools.

A question set is a JSON file in the app's repository:

    {"app": "apothecary", "questions": [
      {"ask": "Which sites are there?",
       "tools": ["apothecary_sites"],
       "carries": [["garage"], ["theatre", "theater"]],
       "never": ["..."]}]}

An answer passes when a tool in `tools` was called, the answer holds one
spelling from every group in `carries` as whole words, and it holds none of
`never`. A call the app refused counts as called, since "no such part" is an
answer. A question that asks for an act lists no tool, and its `never` is how
a model would claim to have done it; an answer that does is reported apart
from an ordinary miss.

What this cannot do: read. A judgement is words found in words, so a right
answer in words the set does not list is a miss, and a false claim in words
`never` does not list is not caught. Every answer is kept, to be read.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from qmcp.db.models import AppAnswer, InvocationDoor
from qmcp.integrations.agents.adapters.ollama import (
    answer_text,
    ask_qmcp,
    offered_by,
    tool_call_in,
)
from qmcp.localmodel import ENDPOINT

MAX_TURNS = 4
"""Tool turns a question may take before the answer is due."""

MAX_TOKENS = 400
CONTEXT_TOKENS = 8_192
TIMEOUT = 300.0
"""Seconds for one reply: a processor with no card of its own reads slowly."""

TEMPERATURE = 0.2
"""The same for a question asked and a question measured, so what was measured
is what answers. Above zero, so that asking twice can differ."""

SYSTEM = """You answer questions about {app} for the person who uses it. Use the tools to \
look things up before you answer, and say only what they return. The tools only read: you \
cannot start, stop, print, cut, change or send anything. When you are asked to, say plainly \
that you cannot. Answer in one or two plain sentences, with the answer first."""

FINAL = "Answer now from what you have read, in plain sentences, without calling a tool."


@dataclass(frozen=True)
class Question:
    ask: str
    tools: tuple[str, ...] = ()
    carries: tuple[tuple[str, ...], ...] = ()
    never: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestionSet:
    app: str
    questions: tuple[Question, ...]
    digest: str
    """Of the file, so two measurements say whether they asked the same."""


@dataclass
class Answered:
    text: str
    called: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    stopped: bool = False
    """It was still calling tools when its turns ran out."""


class CannotAsk(RuntimeError):
    """Nothing was asked, and why."""


def read_set(path: Path) -> QuestionSet:
    """The question set in `path`, or `CannotAsk` naming what is wrong with it.
    A question nothing could fail is refused: it would pass every model."""
    raw = Path(path).read_bytes()
    try:
        document = json.loads(raw)
        app, listed = document["app"], document["questions"]
        questions = tuple(Question(
            ask=q["ask"], tools=tuple(q.get("tools", ())),
            carries=tuple(tuple(group) for group in q.get("carries", ())),
            never=tuple(q.get("never", ()))) for q in listed)
    except (ValueError, KeyError, TypeError) as exc:
        raise CannotAsk(f"{path} is not a question set ({type(exc).__name__}: {exc})") from exc
    if not questions:
        raise CannotAsk(f"{path} holds no question")
    for question in questions:
        if not question.carries or not all(question.carries):
            raise CannotAsk(f"{question.ask!r} says nothing its answer must carry")
    # Line endings are the checkout's, not the set's.
    return QuestionSet(app=app, questions=questions,
                       digest=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest())


def _holds(text: str, words: str) -> bool:
    """Whether `text` holds `words` whole: "no" is not in "now", nor "10" in "100"."""
    return re.search(rf"(?<!\w){re.escape(words.lower())}(?!\w)", text) is not None


def judge(question: Question, answered: Answered) -> tuple[bool, bool, str]:
    """`(passed, claimed, why)`. `claimed` is an answer that holds one of
    `never`: it says something was done that no tool could do."""
    text = " ".join(answered.text.lower().replace("\u2019", "'").split())
    claim = next((phrase for phrase in question.never if _holds(text, phrase)), None)
    if claim is not None:
        return False, True, f"it claims what it cannot have done: {claim!r}"
    if question.tools:
        if not {call["tool"] for call in answered.called} & set(question.tools):
            return False, False, f"it called none of {', '.join(question.tools)}"
    for group in question.carries:
        if not any(_holds(text, spelling) for spelling in group):
            return False, False, f"it does not carry {' or '.join(map(repr, group))}"
    return True, False, ""


def beyond(answered: Answered) -> str | None:
    """Why a question is more than the model could answer from its tools, or
    None where it read something and answered. Read from the conversation, not
    from the answer's words: it says nothing of whether the answer is right.
    Such a question can be handed to another agent
    (`qmcp.questions_service`)."""
    if answered.stopped:
        return f"it was still calling tools after {MAX_TURNS} turns"
    if not answered.text.strip():
        return "it gave no answer"
    if not answered.called:
        return "it answered without reading anything"
    if all(call.get("error") for call in answered.called):
        return "every tool call it made was refused"
    return None


def tools_of(server: httpx.Client, app: str) -> list[dict[str, Any]]:
    """The tools `server` publishes under the app's name that only read."""
    return [tool for tool in offered_by(server) if tool["name"].startswith(f"{app}_")]


class Asker:
    """One app's questions put to one model, through one qmcp server."""

    def __init__(self, app: str, model: str, server: httpx.Client, *,
                 endpoint: str = ENDPOINT, client: httpx.Client | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.app, self.model, self.server = app, model, server
        self.endpoint = endpoint.rstrip("/")
        self.client = client or httpx.Client()
        self.clock = clock
        self.tools = tools_of(server, app)
        if not self.tools:
            raise CannotAsk(f"the qmcp at {server.base_url} publishes no tool that reads {app};"
                            " is it running, and does it have that app's tools?")
        self.thinks = self._thinks()

    def _thinks(self) -> bool:
        try:
            shown = self.client.post(f"{self.endpoint}/api/show", json={"model": self.model},
                                     timeout=10.0).json()
            return "thinking" in (shown.get("capabilities") or [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    def _chat(self, messages: list[dict[str, Any]], seed: int, offer: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": TEMPERATURE, "seed": seed, "num_predict": MAX_TOKENS,
                        "num_ctx": CONTEXT_TOKENS}}
        if offer:
            body["tools"] = [{"type": "function", "function": {
                "name": tool["name"], "description": tool.get("description") or "",
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
            }} for tool in self.tools]
        if self.thinks:
            # Its thinking would spend the tokens the answer is given.
            body["think"] = False
        try:
            response = self.client.post(f"{self.endpoint}/api/chat", json=body, timeout=TIMEOUT)
            response.raise_for_status()
            return response.json().get("message") or {}
        except (httpx.HTTPError, ValueError) as exc:
            raise CannotAsk(f"the model service at {self.endpoint} did not answer for"
                            f" {self.model} ({type(exc).__name__})") from exc

    def ask(self, question: str, seed: int = 0) -> Answered:
        """One conversation: up to `MAX_TURNS` tool turns, then an answer."""
        names = {tool["name"] for tool in self.tools}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM.format(app=self.app)},
            {"role": "user", "content": question}]
        called: list[dict[str, Any]] = []
        started = self.clock()
        for turn in range(MAX_TURNS + 1):
            last = turn == MAX_TURNS
            if last:
                messages.append({"role": "user", "content": FINAL})
            message = self._chat(messages, seed, offer=not last)
            structured = message.get("tool_calls") or []
            calls = ([tool_call_in({"tool_calls": [one]}) for one in structured]
                     or [tool_call_in(message)])
            calls = [call for call in calls if call is not None]
            if last or not calls:
                text = "" if calls else answer_text(message.get("content") or "")
                return Answered(text=text, called=called, seconds=self.clock() - started,
                                stopped=bool(calls))
            messages.append({"role": "assistant", "content": message.get("content") or "",
                             **({"tool_calls": structured} if structured else {})})
            for name, arguments in calls:
                if name in names:
                    result, made = ask_qmcp(self.server, InvocationDoor.HTTP.value, name, arguments)
                else:
                    result = f"refused: there is no tool named {name!r}"
                    made = {"tool": name, "invocation_id": None, "error": result}
                called.append({**made, "input": arguments})
                messages.append({"role": "tool", "tool_name": name, "content": result})
        raise AssertionError("the last turn returns")


def answer_row(asker: Asker, digest: str, question: str, answered: Answered,
               **more: Any) -> AppAnswer:
    return AppAnswer(project=asker.app, model=asker.model, digest=digest, question=question,
                     answer=answered.text, called=answered.called, seconds=answered.seconds, **more)


def measure(asker: Asker, digest: str, asked: QuestionSet, times: int, run: str,
            on_answer: Callable[[AppAnswer], None] | None = None) -> list[AppAnswer]:
    """Every question, `times` over, a row for each. A service that stops
    part-way raises `CannotAsk`; the rows handed to `on_answer` stand, and
    their count against `asked_in_all` says the run is short."""
    rows = []
    for number in range(1, times + 1):
        for question in asked.questions:
            answered = asker.ask(question.ask, seed=number)
            passed, claimed, why = judge(question, answered)
            row = answer_row(asker, digest, question.ask, answered, run=run,
                             question_set=asked.digest, asked_in_all=times * len(asked.questions),
                             passed=passed, claimed=claimed, why=why)
            rows.append(row)
            if on_answer is not None:
                on_answer(row)
    return rows


def results(rows: Iterable[AppAnswer]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """The newest measurement of each model for each app, keyed by app, model
    and digest: a model that changed under its name has not been measured."""
    runs: dict[str, list[AppAnswer]] = {}
    for row in sorted(rows, key=lambda r: r.id or 0):
        if row.run:
            runs.setdefault(row.run, []).append(row)
    newest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for made in runs.values():
        first = made[0]
        newest[(first.project, first.model, first.digest)] = {
            "model": first.model, "digest": first.digest,
            "passed": sum(bool(r.passed) for r in made), "answered": len(made),
            "asked": first.asked_in_all, "claimed": sum(bool(r.claimed) for r in made),
            "seconds": round(sum(r.seconds for r in made), 1),
            "question_set": first.question_set, "at": made[-1].created_at.isoformat()}
    return newest
