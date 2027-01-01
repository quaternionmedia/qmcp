"""The qmcp HTTP server.

Routes for tool discovery, invocation and history, the human queue, the
topology vocabulary and the orchestration plane; on a loopback bind only, also
saved designs, the thread archive, the voice routes, the instruction inbox,
the model chosen for each app, a question
for a model that only reads, and the Agent Host Protocol's WebSocket. `docs/http-api.md` lists them by role.

It starts processes of its own, only on a loopback bind: the standing
conversation `serve --converse` asks for, a spoken answer to one human request,
a spoken instruction, and `qmcp instructions act`, which asks a person's
consent before it acts and which a turn over the Agent Host Protocol starts too,
and `qmcp localmodel answer`, which asks no consent because it can only read. Tools do not call each other, and nothing here answers
a human request.
"""

import asyncio
import contextlib
import sys
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from sqlmodel import select

from qmcp import __version__, instance
from qmcp.choices import register as register_choices
from qmcp.config import get_settings
from qmcp.db import HumanRequest, HumanResponse, ToolInvocation, get_session, init_db
from qmcp.db.engine import close_db
from qmcp.db.models import HumanRequestStatus, Instruction, InvocationDoor, InvocationStatus
from qmcp.instructions import answered, roster_names
from qmcp.instructions.service import register as register_instructions
from qmcp.integrations.agents.host import register as register_agent_host
from qmcp.integrations.voice.service import register as register_voice
from qmcp.log import configure_logging, get_logger
from qmcp.metrics import metrics, record_hitl_request, record_tool_invocation
from qmcp.middleware import RequestTracingMiddleware
from qmcp.orchestration_service import register as register_orchestration
from qmcp.questions_service import register as register_questions
from qmcp.schemas.mcp import (
    HumanRequestCreate,
    HumanRequestListResponse,
    HumanRequestResponse,
    HumanResponseCreate,
    HumanResponseResult,
    InvocationListResponse,
    ToolInvokeRequest,
    ToolInvokeResponse,
    ToolListResponse,
)
from qmcp.surfaces import register as register_surfaces
from qmcp.threads.cache import DEFAULT_ROOT as THREAD_CACHE
from qmcp.threads.service import register as register_threads
from qmcp.tools import published_registry
from qmcp.tools.context import acting
from qmcp.topology_designs import register as register_topology_designs
from qmcp.topology_service import register as register_topology
from qmcp.topology_service import register_readings as register_topology_readings

tool_registry = published_registry()

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    settings = get_settings()

    # Configure logging based on environment
    configure_logging(
        json_format=not settings.debug,  # JSON in production, console in dev
        level="DEBUG" if settings.debug else "INFO",
    )

    # Startup
    logger.info(
        "server_starting",
        version=__version__,
        host=settings.host,
        port=settings.port,
        debug=settings.debug,
    )
    logger.info(
        "tools_registered",
        tools=[t.name for t in tool_registry.list_tools()],
    )
    logger.info("database_init", database_url=settings.database_url)
    await init_db()
    logger.info("database_ready")
    app.state.instance = instance.describe(settings)
    run_file = None
    if getattr(settings, "run_file", False):
        run_file = instance.write_run_file(app.state.instance, instance.run_dir(settings))
        logger.info("run_file_written", path=str(run_file))
    conversation = start_conversation(app, settings)
    yield
    # Shutdown
    if conversation:
        app.state.voice_runs.stop()
    if run_file is not None:
        instance.remove_run_file(run_file)
    await close_db()
    logger.info("server_shutdown")


# Loopback, by name and by address. `localhost` resolves to one of these on a
# sane machine and to whatever the hosts file says on somebody else's, which is
# why the addresses are listed rather than trusted to resolution.
LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost", ""})


def is_loopback(host: str | None) -> bool:
    """Whether this host is only reachable from this machine.

    Anything not recognised is treated as remote. A guard that fails open on an
    unfamiliar string is one that stops guarding the first time somebody
    configures an interface by name.
    """
    return (host or "").strip().lower() in LOOPBACK


def conversation_argv(settings) -> list[str]:
    """The standing conversation's command line: `qmcp converse`, in a process of
    its own because the synthesizer wants a process's main thread on Windows,
    against this server and the configured speech engine."""
    argv = [sys.executable, "-m", "qmcp", "converse",
            "--runtime", settings.converse_runtime,
            "--base-url", f"http://{settings.host}:{settings.port}",
            "--engine", settings.voice_engine]
    for flag, value in (("--engine-url", settings.voice_engine_url),
                        ("--clones", settings.converse_clones),
                        ("--wake", settings.converse_wake),
                        ("--synth", settings.converse_synth)):
        if value:
            argv += [flag, value]
    return argv


def start_conversation(app: FastAPI, settings) -> bool:
    """Start the spoken conversation through the voice routes' tracker, when one
    was asked for. Only on loopback, where the tracker exists: a server bound
    elsewhere has no business making this machine speak and listen. Holding
    the tracker means the page's voice buttons answer that a conversation is
    running, rather than opening the microphone a second time."""
    # Read with a default: a settings stand-in written before this field
    # existed is still a server with no conversation, not a broken one.
    if not getattr(settings, "converse_runtime", None):
        return False
    runs = getattr(app.state, "voice_runs", None)
    if runs is None:
        logger.info("conversation_not_started", reason="bound off loopback")
        return False
    runs.start(conversation_argv(settings), kind="conversation")
    logger.info("conversation_started", runtime=settings.converse_runtime)
    return True


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="QMCP Server",
        description="A spec-aligned Model Context Protocol server",
        version=__version__,
        debug=settings.debug,
        lifespan=lifespan,
    )

    # Add request tracing middleware
    app.add_middleware(RequestTracingMiddleware)

    # The thread archive, only when this is bound to loopback: it publishes a
    # person's own conversation history, where every other route publishes
    # what this server produced.
    #
    # `qmcp cookbook serve` offers `--host 0.0.0.0` so a Docker container can
    # reach the server. Off loopback the routes are not registered at all, so
    # there is nothing to reach; a 403 would still tell a caller the archive
    # is there.
    # The topology *shapes* name nobody and are served wherever this is bound.
    # The *readings* are derived from the archive and follow it exactly.
    # The orchestration plane is a shape too and is served beside the shapes.
    # Saved designs and components are writable and carry no authorization
    # of their own, so they sit behind the loopback guard.
    register_topology(app)
    register_orchestration(app)
    # Which attending surfaces can show each waiting question. It starts
    # nothing and answers nothing, so a surface on another machine attends
    # wherever the queue itself is reached.
    app.state.attending = register_surfaces(app)

    if is_loopback(settings.host):
        register_topology_designs(app)
        register_threads(app, THREAD_CACHE)
        register_topology_readings(app, THREAD_CACHE)
        # Speaking and listening happen on this machine; nobody elsewhere
        # may start them. The instruction inbox shares the one conversation
        # the machine can hold, and its rows are a person's own words.
        app.state.voice_runs = register_voice(
            app, settings.voice_engine, settings.voice_engine_url)
        register_instructions(app, app.state.voice_runs,
                              settings.voice_engine, settings.voice_engine_url)
        # Which model a person chose for each app, beside the instructions
        # that ran on it, whose counts it reads.
        register_choices(app)
        # A question for a model that holds only tools that read. It asks no
        # consent and shares the tracker, so it excludes an act and is
        # excluded by one.
        register_questions(app, app.state.voice_runs, tool_registry.list_definitions)
        # The Agent Host Protocol's clients start acts, through the same
        # tracker, so a turn and a conversation exclude each other.
        register_agent_host(app, app.state.voice_runs,
                            f"http://{settings.host}:{settings.port}")
    else:
        logger.info(
            "thread_archive_not_served",
            host=settings.host,
            reason=("bound off loopback; the archive holds personal "
                    "conversations and is served only to this machine"),
        )

    # Health check
    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        """Health check endpoint, and which server this is (`qmcp/instance.py`)."""
        stated = getattr(request.app.state, "instance", None)
        return {"status": "healthy", "version": __version__,
                **(stated.public() if stated is not None else {})}

    # Metrics endpoint (Prometheus format)
    @app.get("/metrics", include_in_schema=False)
    async def get_metrics() -> str:
        """Return Prometheus-formatted metrics."""
        from starlette.responses import PlainTextResponse
        return PlainTextResponse(
            content=metrics.to_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    # Metrics endpoint (JSON format)
    @app.get("/metrics/json")
    async def get_metrics_json() -> dict:
        """Return metrics as JSON."""
        return metrics.get_stats()

    # MCP Tool Discovery
    @app.get("/v1/tools", response_model=ToolListResponse)
    async def list_tools() -> ToolListResponse:
        """List all available MCP tools.

        Returns tool definitions including name, description, and input schema.
        """
        return ToolListResponse(tools=tool_registry.list_definitions())

    # MCP Tool Invocation
    acts_alone = asyncio.Lock()

    @app.post("/v1/tools/{tool_name}", response_model=ToolInvokeResponse)
    async def invoke_tool(
        tool_name: str,
        request: ToolInvokeRequest,
    ) -> ToolInvokeResponse:
        """Invoke an MCP tool by name.

        Args:
            tool_name: The name of the tool to invoke
            request: The tool invocation request with input parameters

        Returns:
            The tool execution result

        Raises:
            404: Tool not found
            500: Tool execution error
        """
        tool = tool_registry.get(tool_name)
        if tool is None:
            logger.warning("tool_not_found", tool_name=tool_name)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tool '{tool_name}' not found",
            )

        # Create invocation record
        invocation = ToolInvocation(
            tool_name=tool_name,
            input_params=request.input,
            correlation_id=request.correlation_id,
            door=request.door or InvocationDoor.HTTP,
        )

        logger.info(
            "tool_invocation_start",
            tool_name=tool_name,
            invocation_id=invocation.id,
            correlation_id=request.correlation_id,
        )

        start_time = time.perf_counter()
        try:
            with acting(request.act):
                # Off the event loop: a tool may read a slow file, or another
                # application that asks this server something in turn. One that
                # may act still runs alone, since it can check a consent and
                # then spend it.
                async with contextlib.nullcontext() if tool.reads_only else acts_alone:
                    result = await run_in_threadpool(tool.invoke, request.input)
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)

            # Update invocation record
            invocation.result = result
            invocation.status = InvocationStatus.SUCCESS
            invocation.duration_ms = elapsed_ms
            invocation.completed_at = datetime.now(UTC)

            # Persist to database
            async with get_session() as session:
                session.add(invocation)

            logger.info(
                "tool_invocation_success",
                tool_name=tool_name,
                invocation_id=invocation.id,
                duration_ms=elapsed_ms,
            )

            # Record metrics
            record_tool_invocation(tool_name, "success", elapsed_ms / 1000)

            return ToolInvokeResponse(
                result=result,
                invocation_id=invocation.id,
            )
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)

            # Update invocation record with error
            invocation.error = str(e)
            invocation.status = InvocationStatus.FAILED
            invocation.duration_ms = elapsed_ms
            invocation.completed_at = datetime.now(UTC)

            # Persist to database
            async with get_session() as session:
                session.add(invocation)

            logger.error(
                "tool_invocation_failed",
                tool_name=tool_name,
                invocation_id=invocation.id,
                error=str(e),
                duration_ms=elapsed_ms,
            )

            # Record metrics
            record_tool_invocation(tool_name, "error", elapsed_ms / 1000)

            return ToolInvokeResponse(
                result=None,
                error=f"Tool execution failed: {str(e)}",
                invocation_id=invocation.id,
            )

    # Invocation History
    @app.get("/v1/invocations", response_model=InvocationListResponse)
    async def list_invocations(
        tool_name: str | None = Query(default=None, description="Filter by tool name"),
        status_filter: InvocationStatus | None = Query(
            default=None, alias="status", description="Filter by status"
        ),
        limit: int = Query(default=50, ge=1, le=500, description="Max results"),
        offset: int = Query(default=0, ge=0, description="Offset for pagination"),
    ) -> InvocationListResponse:
        """List tool invocation history.

        Supports filtering by tool name and status, with pagination.
        """
        async with get_session() as session:
            query = select(ToolInvocation).order_by(ToolInvocation.created_at.desc())

            if tool_name:
                query = query.where(ToolInvocation.tool_name == tool_name)
            if status_filter:
                query = query.where(ToolInvocation.status == status_filter)

            query = query.offset(offset).limit(limit)
            result = await session.execute(query)
            invocations = result.scalars().all()

            return InvocationListResponse(
                invocations=list(invocations),
                count=len(invocations),
            )

    # Get single invocation
    @app.get("/v1/invocations/{invocation_id}")
    async def get_invocation(invocation_id: str) -> ToolInvocation:
        """Get a specific invocation by ID."""
        async with get_session() as session:
            result = await session.execute(
                select(ToolInvocation).where(ToolInvocation.id == invocation_id)
            )
            invocation = result.scalar_one_or_none()

            if invocation is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Invocation '{invocation_id}' not found",
                )

            return invocation

    # =========================================================================
    # Human-in-the-Loop Endpoints
    # =========================================================================

    @app.post("/v1/human/requests", response_model=HumanRequestResponse, status_code=201)
    async def create_human_request(request: HumanRequestCreate) -> HumanRequestResponse:
        """Create a new human approval/input request.

        The request will be persisted and can be polled for a response.
        Requests expire after timeout_seconds.
        """
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=request.timeout_seconds)

        human_request = HumanRequest(
            id=request.id,
            request_type=request.request_type,
            prompt=request.prompt,
            options=request.options,
            context=request.context,
            timeout_seconds=request.timeout_seconds,
            correlation_id=request.correlation_id,
            created_at=now,
            expires_at=expires_at,
        )

        async with get_session() as session:
            # Check if request ID already exists
            existing = await session.execute(
                select(HumanRequest).where(HumanRequest.id == request.id)
            )
            if existing.scalar_one_or_none():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Request with ID '{request.id}' already exists",
                )
            session.add(human_request)

        # Record metrics
        record_hitl_request(request.request_type, "created")

        return HumanRequestResponse(
            id=human_request.id,
            request_type=human_request.request_type,
            prompt=human_request.prompt,
            status=human_request.status.value,
            created_at=human_request.created_at,
            expires_at=human_request.expires_at,
        )

    @app.get("/v1/human/requests", response_model=HumanRequestListResponse)
    async def list_human_requests(
        status_filter: HumanRequestStatus | None = Query(
            default=None, alias="status", description="Filter by status"
        ),
        request_type: str | None = Query(default=None, description="Filter by type"),
        limit: int = Query(default=50, ge=1, le=500, description="Max results"),
        offset: int = Query(default=0, ge=0, description="Offset for pagination"),
        oldest_first: bool = Query(
            default=False, description="Order by creation, oldest first"
        ),
    ) -> HumanRequestListResponse:
        """List human requests with optional filtering.

        A pending request past its expiry is not listed as pending: nobody can
        answer it, and a reader taking the first pending request would ask
        about it. Its stored status is left alone, so listing stays free of
        side effects.
        """
        async with get_session() as session:
            created = HumanRequest.created_at
            query = select(HumanRequest).order_by(created if oldest_first else created.desc())

            if status_filter:
                query = query.where(HumanRequest.status == status_filter)
            if status_filter == HumanRequestStatus.PENDING:
                now = datetime.now(UTC)
                query = query.where(
                    (HumanRequest.expires_at == None) | (HumanRequest.expires_at > now)  # noqa: E711
                )
            if request_type:
                query = query.where(HumanRequest.request_type == request_type)

            query = query.offset(offset).limit(limit)
            result = await session.execute(query)
            requests = result.scalars().all()

            return HumanRequestListResponse(
                requests=list(requests),
                count=len(requests),
            )

    @app.get("/v1/human/requests/{request_id}")
    async def get_human_request(request_id: str) -> dict:
        """Get a human request by ID, including any response.

        Use this endpoint to poll for a response. `instruction` is the
        instruction whose consent this request's answer is, with where it is
        and the first line of what it came to, or null.
        """
        async with get_session() as session:
            # Get the request
            result = await session.execute(
                select(HumanRequest).where(HumanRequest.id == request_id)
            )
            request = result.scalar_one_or_none()

            if request is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Request '{request_id}' not found",
                )

            # Check if expired
            now = datetime.now(UTC)
            if (
                request.status == HumanRequestStatus.PENDING
                and request.expires_at
            ):
                # SQLite stores naive datetimes, treat as UTC
                expires_at = request.expires_at.replace(tzinfo=UTC) if request.expires_at.tzinfo is None else request.expires_at
                if expires_at < now:
                    request.status = HumanRequestStatus.EXPIRED

            # Get any response
            response_result = await session.execute(
                select(HumanResponse).where(HumanResponse.request_id == request_id)
            )
            response = response_result.scalar_one_or_none()

            started = (await session.execute(
                select(Instruction)
                .where(Instruction.consent_request_id == request_id)
                .order_by(Instruction.created_at.desc())
            )).scalars().first()

            return {
                "request": request,
                "response": response,
                "instruction": answered.said(started) if started is not None else None,
            }

    @app.post("/v1/human/responses", response_model=HumanResponseResult, status_code=201)
    async def submit_human_response(response: HumanResponseCreate) -> HumanResponseResult:
        """Submit a human response to a pending request.

        Where the request names an instruction for the option answered, and
        the answer names who gave it, that instruction is recorded with this
        answer as its consent and `instruction_id` says which. Nothing runs.
        """
        async with get_session() as session:
            # Get the request
            result = await session.execute(
                select(HumanRequest).where(HumanRequest.id == response.request_id)
            )
            request = result.scalar_one_or_none()

            if request is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Request '{response.request_id}' not found",
                )

            # Check if already responded
            if request.status == HumanRequestStatus.RESPONDED:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Request has already been responded to",
                )

            # Check if expired
            now = datetime.now(UTC)
            if request.expires_at:
                # SQLite stores naive datetimes, treat as UTC
                expires_at = request.expires_at.replace(tzinfo=UTC) if request.expires_at.tzinfo is None else request.expires_at
                if expires_at < now:
                    request.status = HumanRequestStatus.EXPIRED
                    raise HTTPException(
                        status_code=status.HTTP_410_GONE,
                        detail="Request has expired",
                    )

            # Validate response against options if provided
            if request.options and response.response not in request.options:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Response must be one of: {request.options}",
                )

            # Create the response
            human_response = HumanResponse(
                request_id=response.request_id,
                response=response.response,
                responded_by=response.responded_by,
                response_metadata=response.response_metadata,
                created_at=now,
            )
            session.add(human_response)

            # The instruction the option stands for, recorded and not run.
            started = answered.record(request, response.response, response.responded_by,
                                      roster_names(), now)
            if started is not None:
                session.add(started)

            # Update request status
            request.status = HumanRequestStatus.RESPONDED

            # Record metrics
            record_hitl_request(request.request_type, "responded")

            return HumanResponseResult(
                id=human_response.id,
                request_id=human_response.request_id,
                response=human_response.response,
                responded_by=human_response.responded_by,
                created_at=human_response.created_at,
                instruction_id=started.id if started is not None else None,
            )

    return app


# Application instance for uvicorn
app = create_app()
