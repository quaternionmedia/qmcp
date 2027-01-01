"""The inbox over HTTP, for a page and for the CLI.

    POST /v1/instructions              record one; 201 with the row
    GET  /v1/instructions?status=      what has been recorded, newest first
    GET  /v1/instructions/{id}         one row
    POST /v1/instructions/voice        take one by voice on this machine; 202 or 409
    GET  /v1/instructions/voice        whether that is running, and how the last ended
    GET  /v1/voice/vocabulary          what can be said to the spoken loop, by group
    POST /v1/instructions/{id}/act     act on one, behind consent; 202, 404, 409 or 422
    GET  /v1/notes?project=            the notes kept among them, and which are settled

The routes exist only on a loopback bind. The spoken and act routes run their
commands in processes of their own through the voice routes' tracker, so one
conversation or act runs at a time. `docs/integrations/voice.md` describes each route.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

# Module level, not inside `register`: the routes' annotations are strings
# under `from __future__ import annotations`, and FastAPI resolves them here.
from fastapi import HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from qmcp.agentframework.models.entities.topologies import Topology
from qmcp.db.models import Instruction, InstructionSource, InstructionStatus
from qmcp.instructions import notes, resolve, roster_names
from qmcp.integrations.agents import runtime_names
from qmcp.integrations.agents.topologies import CROSSCHECK
from qmcp.integrations.voice.service import VoiceRuns

Sessions = Callable[[], Any]
"""A callable returning an async context manager that yields a session,
committed on exit -- what `qmcp.db.get_session` is."""

Names = Callable[[], Iterable[str]]
"""Where the roster comes from, asked on every record so a changed workspace
is seen without a restart."""


class InstructionCreate(BaseModel):
    """What a caller sends to record an instruction."""

    text: str = Field(..., min_length=1, description="The instruction, in the person's words")
    source: InstructionSource = Field(
        default=InstructionSource.TYPED,
        description="How it arrived: voice, typed, or page")
    project: str | None = Field(
        default=None,
        description="The project it is for, stated outright; skips the matching."
                    " Blank is nothing stated.")
    heard: list[str] | None = Field(
        default=None,
        description="For a spoken instruction, every transcript the dialog took, in order")

    @field_validator("text")
    @classmethod
    def _said_something(cls, text: str) -> str:
        # Stripped before the length is read: whitespace alone is not an
        # instruction, and `min_length` alone would record it as one.
        if not text.strip():
            raise ValueError("an instruction has to say something")
        return text.strip()


class ActRequest(BaseModel):
    """What a caller sends to act on an instruction. Nothing here has a default
    that runs anything: a runtime or a topology is required, one and not both,
    and the budget is zero."""

    runtime: str | None = Field(
        default=None, min_length=1,
        description="The agent runtime, by the name its adapter declares")
    topology: str | None = Field(
        default=None, min_length=1,
        description=f"In place of a runtime, several agents: {CROSSCHECK}, or the name of"
                    " a design saved for the instruction's project")
    budget: int = Field(default=0, ge=0,
                        description="Runs the command may make; 0 declares and stops")
    cwd: str | None = Field(default=None,
                            description="The clone to run in; without it, the one the"
                                        " project's last act ran in. Blank is none.")
    voice: bool = Field(default=False,
                        description="Ask the consent aloud on this machine, in the command")

    @field_validator("runtime")
    @classmethod
    def _a_runtime_that_exists(cls, runtime: str | None) -> str | None:
        # Checked here, before the command is started: the command refuses a
        # name the registry lacks, but by then this route has answered 202
        # and a page reads that as an act under way.
        if runtime is not None and runtime not in runtime_names():
            raise ValueError(f"{runtime!r} is not a runtime. The names are:"
                             f" {', '.join(runtime_names())}.")
        return runtime

    @field_validator("cwd")
    @classmethod
    def _blank_is_none(cls, cwd: str | None) -> str | None:
        # A page that sends an empty field means no clone was given, and a
        # directory of spaces is not one the act could run in.
        return cwd.strip() or None if cwd is not None else None

    @model_validator(mode="after")
    def _one_way_to_run(self) -> ActRequest:
        if (self.runtime is None) == (self.topology is None):
            raise ValueError("name a runtime or a topology, one and not both")
        return self


def register(app: Any, runs: VoiceRuns, engine: str = "joe",
             engine_url: str | None = None, names: Names | None = None,
             sessions: Sessions | None = None) -> None:
    """Attach the inbox routes. `runs` is the machine's one conversation.

    `names` defaults to the checkout's own roster, read when a row is
    recorded; `sessions` defaults to the configured database. A walkthrough
    or a test hands in its own, because the configured one is somebody's queue.
    """
    from sqlmodel import col, select

    if sessions is None:
        from qmcp.db import get_session
        sessions = get_session

    def known() -> Iterable[str]:
        # Looked up on each call rather than bound as a default, so the roster
        # a route reads is the module's at that moment.
        return names() if names is not None else roster_names()

    async def _held(topology: str, project: str | None) -> None:
        """Refuse a topology that is neither built in nor saved for the project,
        before a 202 a page would read as an act under way."""
        if topology == CROSSCHECK:
            return
        if not project:
            raise HTTPException(
                status_code=422,
                detail="A saved topology belongs to a project, and this instruction's"
                       " project is unresolved.")
        async with sessions() as session:
            saved = (await session.execute(
                select(Topology.id).where(Topology.name == topology.lower(),
                                          Topology.project == project.lower())
            )).scalar_one_or_none()
        if saved is None:
            raise HTTPException(
                status_code=404,
                detail=f"No topology {topology!r} is saved for {project}. {CROSSCHECK} is"
                       " built in; `GET /v1/topologies?project=` lists the saved ones.")

    # Registered before `/v1/instructions/{instruction_id}`: a path is matched
    # in registration order, and `voice` would otherwise be read as an id.
    @app.post("/v1/instructions/voice", status_code=202)
    async def instruct_by_voice(request: Request) -> dict[str, Any]:
        """Take one instruction by voice, here, as `qmcp instruct --voice`.

        202 once the dialog has started; `GET /v1/instructions/voice` says how
        it ends. 409 while any conversation runs on this machine, an approval
        included.
        """
        # The socket this request arrived on, not the Host header: a page
        # reaches this through a dev server's proxy, whose Host names the page.
        host, port = request.scope.get("server") or ("127.0.0.1", 3141)
        argv = [sys.executable, "-m", "qmcp", "instruct", "--voice",
                "--base-url", f"http://{host}:{port}", "--engine", engine]
        if engine_url:
            argv += ["--engine-url", engine_url]
        try:
            return runs.start(argv, kind="instruction")
        except RuntimeError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"A conversation is already running, for '{exc}'. One at a time:"
                       " there is one microphone.")

    @app.get("/v1/instructions/voice")
    async def voice_status() -> dict[str, Any]:
        """Whether a conversation is running on this machine, and how the last
        one ended: its kind, its exit code and the last lines it printed."""
        return runs.status()

    @app.get("/v1/voice/vocabulary")
    async def voice_vocabulary() -> dict[str, Any]:
        """What can be said to the spoken loop: each group with what it does and
        its phrases, and the core projects with their terms, as `qmcp
        vocabulary --json` prints them -- for a page that shows what to say."""
        from qmcp.integrations.voice import vocabulary

        return {"phrases": vocabulary.entries(), "projects": vocabulary.projects()}

    @app.post("/v1/instructions", status_code=201)
    async def record_instruction(body: InstructionCreate) -> Instruction:
        """Record one instruction. Nothing runs.

        The project is read from the text against the roster unless stated;
        the row says which names matched and by what rule, and is
        `unresolved` rather than guessed when none or several did.
        """
        found = resolve(body.text, known(), project=body.project)
        detail = found.detail()
        if body.heard is not None:
            detail["heard"] = body.heard
        now = datetime.now(UTC)
        row = Instruction(text=body.text, project=found.project, source=body.source,
                          status=found.status, created_at=now, updated_at=now,
                          detail=detail)
        async with sessions() as session:
            session.add(row)
        return row

    @app.get("/v1/instructions")
    async def list_instructions(
        status_filter: InstructionStatus | None = Query(
            default=None, alias="status", description="recorded or unresolved"),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        """What has been recorded, newest first."""
        async with sessions() as session:
            query = select(Instruction).order_by(Instruction.created_at.desc())
            if status_filter is not None:
                query = query.where(Instruction.status == status_filter)
            rows = (await session.execute(query.limit(limit))).scalars().all()
        return {"instructions": list(rows), "count": len(rows)}

    @app.get("/v1/notes")
    async def list_notes(
        project: str | None = Query(
            default=None, min_length=1, description="One project's notes; every project's without it"),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> notes.Notes:
        """The notes kept in the inbox, newest first, each with when it was
        settled. It reads and nothing else. `qmcp.instructions.notes` says
        what a note is and how one is settled."""
        async with sessions() as session:
            rows = (await session.execute(select(Instruction).where(
                col(Instruction.text).startswith(notes.NOTE, autoescape=True)
                | col(Instruction.text).startswith(notes.SETTLES, autoescape=True)
            ))).scalars().all()
        return notes.read(rows, project, limit)

    @app.get("/v1/instructions/{instruction_id}")
    async def get_instruction(instruction_id: str) -> Instruction:
        """One instruction, with its evidence."""
        async with sessions() as session:
            row = (await session.execute(
                select(Instruction).where(Instruction.id == instruction_id)
            )).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404,
                                detail=f"Instruction '{instruction_id}' not found")
        return row

    @app.post("/v1/instructions/{instruction_id}/act", status_code=202)
    async def act_on_instruction(instruction_id: str, body: ActRequest,
                                 request: Request) -> dict[str, Any]:
        """Act on one instruction, here, as `qmcp instructions act`.

        202 once the command has started; `GET /v1/instructions/voice` says
        how it ends, as it does for a conversation. 404 for no such
        instruction or no such saved design, 409 while a conversation or
        another act runs, 422 for a runtime the registry does not name. The
        command asks consent on the human queue and runs nothing until it is
        approved; the row's status says where it got to.
        """
        async with sessions() as session:
            row = (await session.execute(
                select(Instruction).where(Instruction.id == instruction_id)
            )).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404,
                                detail=f"Instruction '{instruction_id}' not found")

        if body.topology is not None:
            await _held(body.topology, row.project)
        carrier = (["--topology", body.topology] if body.topology is not None
                   else ["--runtime", body.runtime])
        host, port = request.scope.get("server") or ("127.0.0.1", 3141)
        argv = [sys.executable, "-m", "qmcp", "instructions", "act", instruction_id,
                *carrier, "--budget", str(body.budget),
                "--base-url", f"http://{host}:{port}"]
        if body.cwd:
            argv += ["--cwd", body.cwd]
        if body.voice:
            argv += ["--voice", "--engine", engine]
            if engine_url:
                argv += ["--engine-url", engine_url]
        try:
            return runs.start(argv, kind="act", request_id=instruction_id)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"A conversation or an act is already running, for '{exc}'."
                       " One at a time.")
