"""Database models for QMCP persistence.

All models use SQLModel for Pydantic + SQLAlchemy integration.
These models support:
- Tool invocation audit logging
- Human-in-the-loop request/response tracking
- The instruction inbox: what a person asked for, recorded and not run
- The local model a person chose to assist each app
- What a local model answered about an app, and how a measured answer was judged
- A question a route took for such a model, and where its answer is
"""

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from sqlmodel import JSON, Column, Field, SQLModel

# Ensure agent framework tables are registered in SQLModel metadata.
from qmcp.agentframework import models as _agent_models  # noqa: F401


def utc_now() -> datetime:
    """Get current UTC time."""
    return datetime.now(UTC)


def generate_uuid() -> str:
    """Generate a new UUID string."""
    return str(uuid4())


class InvocationStatus(str, Enum):
    """Status of a tool invocation."""

    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"


class HumanRequestStatus(str, Enum):
    """Status of a human request."""

    PENDING = "pending"
    RESPONDED = "responded"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class InvocationDoor(str, Enum):
    """Which way a tool call came in, as its caller said: the HTTP route called
    directly, qmcp's MCP server, the PydanticAI toolset, an act a turn of the
    Agent Host Protocol started, or an act any other instruction started.

    A caller that names no door is recorded as `http`. The door is the
    caller's word and is not verified, and it says nothing of who called or
    from where.
    """

    HTTP = "http"
    MCP = "mcp"
    TOOLSET = "toolset"
    PROTOCOL = "protocol"
    ACT = "act"


class ToolInvocation(SQLModel, table=True):
    """Record of a tool invocation.

    Every tool call is logged here for audit and debugging.
    """

    __tablename__ = "tool_invocations"
    __table_args__ = {"extend_existing": True}

    id: str = Field(default_factory=generate_uuid, primary_key=True)
    tool_name: str = Field(index=True)
    input_params: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    result: Any | None = Field(default=None, sa_column=Column(JSON))
    error: str | None = Field(default=None)
    status: InvocationStatus = Field(default=InvocationStatus.PENDING)
    duration_ms: int | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now, index=True)
    completed_at: datetime | None = Field(default=None)

    # Optional correlation ID for tracing across systems
    correlation_id: str | None = Field(default=None, index=True)

    # The door the call came through. A row the server wrote itself, as a
    # self-check does, came through none.
    door: InvocationDoor | None = Field(default=None, index=True)


class HumanRequest(SQLModel, table=True):
    """A request for human input or approval.

    Human requests are durable and survive server restarts.
    """

    __tablename__ = "human_requests"
    __table_args__ = {"extend_existing": True}

    id: str = Field(primary_key=True)  # Client-provided ID
    request_type: str = Field(index=True)  # e.g., "approval", "input", "review"
    prompt: str
    options: list[str] | None = Field(default=None, sa_column=Column(JSON))
    context: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    timeout_seconds: int = Field(default=3600)
    status: HumanRequestStatus = Field(default=HumanRequestStatus.PENDING, index=True)
    created_at: datetime = Field(default_factory=utc_now, index=True)
    expires_at: datetime | None = Field(default=None)

    # Optional correlation ID for tracing
    correlation_id: str | None = Field(default=None, index=True)


class HumanResponse(SQLModel, table=True):
    """A human's response to a request.

    Linked to a HumanRequest by request_id.
    """

    __tablename__ = "human_responses"
    __table_args__ = {"extend_existing": True}

    id: str = Field(default_factory=generate_uuid, primary_key=True)
    request_id: str = Field(index=True)  # Links to HumanRequest.id
    response: str  # The human's response (e.g., "approve", "reject", free text)
    response_metadata: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    responded_by: str | None = Field(default=None)  # Optional: who responded
    created_at: datetime = Field(default_factory=utc_now, index=True)


class InstructionSource(str, Enum):
    """How an instruction arrived: spoken, typed at a terminal, sent by a page,
    started as a turn by a client of the Agent Host Protocol, or named by an
    answer on the human queue."""

    VOICE = "voice"
    TYPED = "typed"
    PAGE = "page"
    PROTOCOL = "protocol"
    QUEUE = "queue"


class InstructionStatus(str, Enum):
    """Where an instruction is, from recorded to acted on.

    The first two describe a record and nothing else: an instruction is
    `recorded` against a project or `unresolved` without one, and nothing has
    been asked or run. The rest are the path `qmcp.instructions.act` walks,
    and a row is on it only because a person issued the command that put it
    there. `asking` is a consent request waiting on the human queue;
    `consented`, `refused` and `unanswered` are how that request ended --
    approved, held, or expired -- and only the first is followed by `acting`,
    which ends `done` or `failed` by the runtime's exit code. Nothing runs on
    any other path.
    """

    RECORDED = "recorded"
    UNRESOLVED = "unresolved"
    ASKING = "asking"
    CONSENTED = "consented"
    REFUSED = "refused"
    UNANSWERED = "unanswered"
    ACTING = "acting"
    DONE = "done"
    FAILED = "failed"


class Instruction(SQLModel, table=True):
    """What a person asked for, in their words, against a project.

    Recording one executes nothing. `detail` carries the evidence for the
    project: which roster names the text matched and the rule that read them,
    and for a spoken instruction every transcript the dialog took, in order.

    The columns from `consent_request_id` on are empty until somebody acts on
    the row, and then say what was asked, where and with what, and how it
    went. `declared` is `qmcp.spend.declare` for the act, written on every
    path including the ones that ran nothing, so a reader can tell a refusal
    from a run without inferring either from an empty field.
    """

    __tablename__ = "instructions"
    __table_args__ = {"extend_existing": True}

    id: str = Field(default_factory=generate_uuid, primary_key=True)
    text: str
    project: str | None = Field(default=None, index=True)
    source: InstructionSource = Field(index=True)
    status: InstructionStatus = Field(default=InstructionStatus.RECORDED, index=True)
    created_at: datetime = Field(default_factory=utc_now, index=True)
    updated_at: datetime = Field(default_factory=utc_now)
    detail: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))

    consent_request_id: str | None = Field(default=None, index=True)
    runtime: str | None = Field(default=None)
    cwd: str | None = Field(default=None)
    outcome_text: str | None = Field(default=None)
    exit_code: int | None = Field(default=None)
    acted_at: datetime | None = Field(default=None)
    declared: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON, nullable=True))


class ModelChoice(SQLModel, table=True):
    """The local model a person chose to assist one app on this machine.

    Rows are appended and never edited: the newest for an app is what stands,
    and one that is `withdrawn` returns the app to undecided. `digest` is the
    model's, so a tag that moves is not taken for the model that was chosen;
    `spdx` was admitted by `qmcp.licences` when the row was written, and
    `license_page` is where the person read it. `reason` is what the choice
    rests on, in their words. The row does not say who they were.
    """

    __tablename__ = "model_choices"
    __table_args__ = {"extend_existing": True}

    id: int | None = Field(default=None, primary_key=True)
    project: str = Field(index=True)
    family: str
    model: str
    digest: str
    spdx: str
    license_page: str
    reason: str
    withdrawn: bool = Field(default=False)
    created_at: datetime = Field(default_factory=utc_now)


class AppAnswer(SQLModel, table=True):
    """One question about an app, put to a local model that held only tools
    that read, and what it answered (`qmcp.questions`).

    `run` groups the answers of one measurement and is null for a question a
    person asked. On a measured row `passed`, `claimed` and `why` are the
    judgement, `question_set` is the digest of the file asked, and
    `asked_in_all` is how many answers the run set out to take, so a run that
    stopped part-way shows as one. `called` holds each tool call, with the id
    of its invocation.
    """

    __tablename__ = "app_answers"
    __table_args__ = {"extend_existing": True}

    id: int | None = Field(default=None, primary_key=True)
    project: str = Field(index=True)
    model: str
    digest: str
    question: str
    answer: str
    called: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    seconds: float = Field(default=0.0)
    run: str | None = Field(default=None, index=True)
    question_set: str | None = Field(default=None)
    asked_in_all: int | None = Field(default=None)
    passed: bool | None = Field(default=None)
    claimed: bool | None = Field(default=None)
    why: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)


class AskedQuestion(SQLModel, table=True):
    """One question a route took for a local model that holds only tools that
    read (`qmcp.questions_service`), and where its answer is.

    `about` is the name the offered tools begin with. `model` and `digest` are
    the model that answers, and `chosen_for` is the app it is chosen for: null
    for qmcp's own, and another name than `about` where it stands in. A row
    with `answer_id` is answered, by that `AppAnswer`; one with `why` was not,
    and that is the reason; one with neither is being asked, or its command
    ended without saying.

    `beyond` is why the question is more than that model could answer from
    its tools, where it is. `instruction_id` is the instruction it was handed
    on as, for another agent to act on; `hand_on` asks for that as soon as
    `beyond` is known, and `project` is the project that instruction is for.
    """

    __tablename__ = "asked_questions"
    __table_args__ = {"extend_existing": True}

    id: str = Field(default_factory=generate_uuid, primary_key=True)
    about: str = Field(index=True)
    question: str
    model: str
    digest: str
    chosen_for: str | None = Field(default=None)
    answer_id: int | None = Field(default=None)
    why: str | None = Field(default=None)
    beyond: str | None = Field(default=None)
    hand_on: bool = Field(default=False)
    project: str | None = Field(default=None)
    instruction_id: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = Field(default=None)
