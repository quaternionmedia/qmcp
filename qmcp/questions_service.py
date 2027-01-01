"""A question for a local model that holds only tools that read, over HTTP.

    POST /v1/questions                take one; 202 with where to read it, 404, 409 or 422
    GET  /v1/questions/{id}           the question, its state, and its answer once there is one
    POST /v1/questions/{id}/hand-on   record it as an instruction for another agent; 201, 404 or 409

`about` names the tools: the model is offered the ones this server publishes
whose names begin `<about>_` and that declare they only read, and nothing
else (`qmcp.questions.Asker`). It reads no file and cannot act, so no consent
is asked on the human queue. Each call it makes is a recorded invocation.

The model is the one `qmcp.choices.model_to_ask` names: the one chosen for
`about`, else qmcp's own, else one chosen for another app. The answer says
which, and for whom it is chosen.

The question runs as `qmcp localmodel answer <id>`, in a process of its own,
through the voice routes' tracker: one conversation, act or question at a time
on this machine. The routes exist only on a loopback bind, since a question is
a person's own words and the route starts a process.

**A question that is more than this model can answer is handed on.**
`qmcp.questions.beyond` reads the conversation for it: no answer, an answer
with nothing read, every call refused, or turns run out. The hand-on route
records the question, what was read and what was answered as an instruction,
and runs nothing. Another agent takes it through either door: `POST
/v1/instructions/{id}/act` with a runtime or a topology, which asks consent
first, or a client of the Agent Host Protocol sending the instruction's text
as a turn (`qmcp.integrations.agents.host`). A question sent with `hand_on`
is handed on by its command as soon as it is found to be beyond the model; a
caller may hand on any question that has ended.

What this cannot do: say that the answer is right. It is a small model's
reading of what the tools returned, kept with the calls it made.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

# Module level, not inside `register`: the routes' annotations are strings
# under `from __future__ import annotations`, and FastAPI resolves them here.
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from qmcp.choices import NotChosen, model_to_ask
from qmcp.db.models import (
    AppAnswer,
    AskedQuestion,
    Instruction,
    InstructionSource,
    ModelChoice,
)
from qmcp.instructions import resolve, roster_names
from qmcp.integrations.voice.service import VoiceRuns

RUNNING, ANSWERED, FAILED, STOPPED = "running", "answered", "failed", "stopped"

Served = Callable[[], Mapping[str, Mapping[str, Any]] | None]
"""What the model service lists, by name, or None where it does not answer."""

Published = Callable[[], Iterable[Any]]
"""The definitions of the tools this server publishes."""


class QuestionCreate(BaseModel):
    """What a caller sends to have a question answered."""

    about: str = Field(..., min_length=1,
                       description="The name the tools begin with, as in `repository`")
    question: str = Field(..., min_length=1, description="The question, in the person's words")
    hand_on: bool = Field(
        default=False,
        description="Record it as an instruction for another agent as soon as it is"
                    " found to be more than the model can answer from its tools")
    project: str | None = Field(
        default=None,
        description="The project a handed-on instruction is for; without it, the one"
                    " the text names on the roster")

    @field_validator("about", "question")
    @classmethod
    def _said_something(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("a question names what it is about and asks something")
        return text.strip()


def reads(published: Iterable[Any], about: str) -> list[str]:
    """The names of the tools a question about `about` is offered."""
    return [tool.name for tool in published
            if tool.name.startswith(f"{about}_") and tool.reads_only is True]


class HandOn(BaseModel):
    """What a caller sends to hand a question on."""

    project: str | None = Field(
        default=None, description="The project the instruction is for; without it, the"
                                  " question's own, or the one its text names")
    source: InstructionSource = Field(
        default=InstructionSource.TYPED, description="How the question arrived")


def handed_text(asked: AskedQuestion, answer: AppAnswer | None) -> str:
    """The instruction a question is handed on as: the question, why it is
    handed on, what the model read and what it said."""
    why = asked.beyond or asked.why or "the person who asked it wants another reading"
    lines = [f"Answer this question about {asked.about}: {asked.question}",
             f"A small model holding only the tools named {asked.about}_... was asked first,"
             f" and it is handed on because: {why}."]
    for call in (answer.called if answer is not None else None) or []:
        given = ", ".join(f"{key}={value!r}" for key, value in (call.get("input") or {}).items())
        lines.append(f"It called {call.get('tool')}({given})"
                     + (f", which was refused: {call['error']}" if call.get("error") else "."))
    if answer is not None and answer.answer.strip():
        lines.append(f"It answered: {answer.answer.strip()}")
    return "\n".join(lines)


def _served() -> Mapping[str, Mapping[str, Any]] | None:
    from qmcp.integrations.agents.adapters.ollama import Runtime

    return Runtime().listed()


def as_data(asked: AskedQuestion, answer: AppAnswer | None,
            status: Mapping[str, Any]) -> dict[str, Any]:
    """One question as the routes return it. `status` is the tracker's."""
    mine = status.get("kind") == "question" and status.get("request_id") == asked.id
    if answer is not None:
        state = ANSWERED
    elif asked.why:
        state = FAILED
    elif mine and status.get("running"):
        state = RUNNING
    else:
        state = STOPPED
    why = asked.why
    if state == STOPPED:
        why = "the command that asks it ended without an answer"
    return {
        "id": asked.id, "about": asked.about, "question": asked.question, "state": state,
        "model": {"name": asked.model, "digest": asked.digest, "chosen_for": asked.chosen_for},
        "answer": answer.answer if answer is not None else None,
        "called": list(answer.called or []) if answer is not None else [],
        "seconds": answer.seconds if answer is not None else None,
        "why": why,
        "beyond": asked.beyond,
        "instruction": asked.instruction_id,
        "output": list(status.get("output") or []) if mine and state in (FAILED, STOPPED) else [],
        "asked_at": asked.created_at.isoformat(),
    }


def register(app: Any, runs: VoiceRuns, published: Published, sessions: Any = None,
             served: Served | None = None,
             names: Callable[[], Iterable[str]] | None = None) -> None:
    """Attach the question routes. `runs` is the machine's one conversation,
    `published` the server's tools. `sessions` defaults to the configured
    database, `served` to the local model service and `names` to the
    checkout's roster; a test hands in its own.
    """
    from fastapi.concurrency import run_in_threadpool
    from sqlmodel import select

    if sessions is None:
        from qmcp.db import get_session
        sessions = get_session

    @app.post("/v1/questions", status_code=202)
    async def ask_a_question(body: QuestionCreate, request: Request) -> dict[str, Any]:
        """Put one question to a local model that holds the tools named
        `<about>_...` that only read.

        202 once the command has started; `GET /v1/questions/{id}` holds the
        answer when it ends. 404 where this server publishes no such tool, 409
        while a conversation, an act or another question runs and where no
        model can be asked, with the reason. Nothing is asked of the human
        queue.
        """
        if not reads(published(), body.about):
            raise HTTPException(
                status_code=404,
                detail=f"This server publishes no tool that reads {body.about!r}."
                       " `GET /v1/tools` lists what it has.")
        busy = runs.running()
        if busy is not None:
            raise HTTPException(
                status_code=409,
                detail=f"A conversation, an act or a question is already running, for"
                       f" '{busy}'. One at a time.")
        async with sessions() as session:
            made = (await session.execute(select(ModelChoice))).scalars().all()
        listed = await run_in_threadpool(served or _served)
        try:
            model, digest, chosen_for = model_to_ask(body.about, made, listed)
        except NotChosen as exc:
            raise HTTPException(status_code=409, detail=f"Nothing was asked: {exc}.")

        asked = AskedQuestion(about=body.about, question=body.question, model=model,
                              digest=digest, chosen_for=chosen_for, hand_on=body.hand_on,
                              project=(body.project or "").strip() or None)
        async with sessions() as session:
            session.add(asked)
        # The socket this request arrived on, not the Host header.
        host, port = request.scope.get("server") or ("127.0.0.1", 3141)
        argv = [sys.executable, "-m", "qmcp", "localmodel", "answer", asked.id,
                "--base-url", f"http://{host}:{port}"]
        try:
            runs.start(argv, kind="question", request_id=asked.id)
        except RuntimeError as exc:
            why = f"it was not started: '{exc}' was running"
            async with sessions() as session:
                row = await session.get(AskedQuestion, asked.id)
                row.why, row.finished_at = why, datetime.now(UTC)
            raise HTTPException(
                status_code=409,
                detail=f"A conversation, an act or a question is already running, for"
                       f" '{exc}'. One at a time.")
        return as_data(asked, None, runs.status())

    @app.get("/v1/questions/{question_id}")
    async def read_a_question(question_id: str) -> dict[str, Any]:
        """One question: `state` is `running`, `answered`, `failed` or
        `stopped`. An answered one carries the answer, each tool call with its
        invocation id, the seconds it took and the model that gave it; one
        that was not carries `why`."""
        async with sessions() as session:
            asked = await session.get(AskedQuestion, question_id)
            answer = (await session.get(AppAnswer, asked.answer_id)
                      if asked is not None and asked.answer_id is not None else None)
        if asked is None:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")
        return as_data(asked, answer, runs.status())

    @app.post("/v1/questions/{question_id}/hand-on", status_code=201)
    async def hand_a_question_on(question_id: str, body: HandOn | None = None) -> dict[str, Any]:
        """Record a question that has ended as an instruction, for another
        agent. Nothing runs: `POST /v1/instructions/{id}/act` starts an act on
        it behind consent, and a client of the Agent Host Protocol sends
        `text` as a turn.

        201 with the instruction's id and text, and the same answer for a
        question already handed on. 404 for no such question, 409 for one
        still being asked.
        """
        body = body or HandOn()
        async with sessions() as session:
            asked = await session.get(AskedQuestion, question_id)
            if asked is None:
                raise HTTPException(status_code=404,
                                    detail=f"Question '{question_id}' not found")
            answer = (await session.get(AppAnswer, asked.answer_id)
                      if asked.answer_id is not None else None)
            if as_data(asked, answer, runs.status())["state"] == RUNNING:
                raise HTTPException(
                    status_code=409,
                    detail=f"Question '{question_id}' is still being asked; it is handed on"
                           " once it has ended.")
            row = (await session.get(Instruction, asked.instruction_id)
                   if asked.instruction_id else None)
            if row is None:
                text = handed_text(asked, answer)
                found = resolve(text, names() if names is not None else roster_names(),
                                project=body.project or asked.project)
                now = datetime.now(UTC)
                row = Instruction(text=text, project=found.project, source=body.source,
                                  status=found.status, created_at=now, updated_at=now,
                                  detail={**found.detail(), "question": asked.id})
                session.add(row)
                asked.instruction_id = row.id
        return {"question": asked.id, "instruction": row.id, "text": row.text,
                "project": row.project, "status": row.status,
                "act": f"/v1/instructions/{row.id}/act"}
