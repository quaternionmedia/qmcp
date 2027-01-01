"""Tools that drive alfred, the self-hosted video editor, over its HTTP API.

`alfred_projects`, `alfred_templates`, `alfred_render_enqueue`,
`alfred_render_status`, `alfred_render_deliver`, `alfred_health`, the
caption tools `alfred_captions`, `alfred_captions_transcribe` and
`alfred_captions_set`, and `alfred_cues_set`, which marks a project's
timeline, each ask the alfred named by `QMCP_ALFRED_URL` and
return what it answered, reshaped for a caller that is not alfred's own
editor. `docs/integrations/alfred.md` is the reference: the settings, each
tool's input and output, and the errors.

Nothing from alfred or its render engine is imported; every call is HTTP. A
request alfred refuses raises `AlfredError` carrying alfred's own `detail`,
which the server records as the invocation's error, and the `code` alfred
puts beside it, when it sends one. Between calls the tools keep one thing: the
client, with alfred's token, so a call does not log in again while the token
works.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from qmcp import config
from qmcp.tools.registry import tool_registry

# Seconds alfred has to answer one request when `QMCP_ALFRED_TIMEOUT` is unset,
# and a delivery when `QMCP_ALFRED_DELIVER_TIMEOUT` is (the settings' own
# defaults), and the most a connection may take to open.
DEFAULT_TIMEOUT: float = config.Settings.model_fields["alfred_timeout"].default
DEFAULT_DELIVER_TIMEOUT: float = config.Settings.model_fields["alfred_deliver_timeout"].default
CONNECT_TIMEOUT = 3.0

# A token with fewer seconds than this left is renewed before it is sent.
RENEW_MARGIN = 300.0

# What a render is asked to be, beside its EDL. A project's saved
# `render_settings` supply any of these the caller leaves out.
RENDER_OPTIONS = ("width", "height", "fps", "quality")

NOT_CONFIGURED = (
    "alfred is not configured: set QMCP_ALFRED_URL to its API's address, with "
    "QMCP_ALFRED_EMAIL and QMCP_ALFRED_PASSWORD, or QMCP_ALFRED_TOKEN, for an "
    "alfred that asks for an account"
)

# How `alfred_captions_transcribe` opens the refusals a transcription can meet,
# which `qmcp.cookbook.alfred_captions` tells apart through the error the
# server records. alfred answers 503 for two reasons (its routes/captions.py):
# no audio engine it can ask, and a job its broker would not take; and 409
# while one of the project's transcriptions is running. alfred names each with
# a `code` beside its `detail` (alfred's docs/api/errors.md), and the code
# decides: TRANSCRIPTION_REFUSALS. An alfred from before codes sends the detail
# alone, read as it words them: the engine or an ALFRED_AUDIO_ENGINE_* setting
# named for no audio engine, an opening of QUEUE_REFUSED for a job not queued.
# A refusal with any other code, or with none that says neither, is passed on
# unopened.
NO_AUDIO_ENGINE = "alfred has no audio engine"
TRANSCRIPTION_NOT_QUEUED = "alfred could not queue the transcription"
TRANSCRIPTION_RUNNING = "a transcription is already running"
QUEUE_REFUSED = "The transcription could not be queued"

# alfred's code for each of those refusals, and the opening it is given.
TRANSCRIPTION_REFUSALS: dict[str, str] = {
    "audio_engine_missing": NO_AUDIO_ENGINE,
    "transcription_not_queued": TRANSCRIPTION_NOT_QUEUED,
    "transcription_running": TRANSCRIPTION_RUNNING,
}


class AlfredError(RuntimeError):
    """alfred could not be asked, or refused what it was asked.

    `status` is alfred's HTTP status when it answered, and `detail` its `detail`.
    `code` is the `code` alfred puts beside its `detail` to say what the refusal
    means; None from an alfred that sends none, and for a refusal alfred's own
    code did not make, such as FastAPI's validation list or a proxy's page.
    """

    def __init__(self, message: str, *, status: int | None = None, detail: Any = None,
                 code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail
        self.code = code


class AlfredNotConfiguredError(AlfredError):
    """The settings name no alfred, or half of an account."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlfredConfig:
    """Where alfred answers and who asks it. The secrets stay out of `repr`."""

    url: str
    email: str | None = None
    password: str | None = field(default=None, repr=False)
    token: str | None = field(default=None, repr=False)
    timeout: float = DEFAULT_TIMEOUT
    deliver_timeout: float = DEFAULT_DELIVER_TIMEOUT

    @property
    def can_log_in(self) -> bool:
        return bool(self.email and self.password)

    @classmethod
    def from_settings(cls, settings: Any = None) -> AlfredConfig:
        """The configuration qmcp's settings hold.

        Raises `AlfredNotConfiguredError` for no URL, or for an email without a
        password or the reverse. Fields are read with defaults, so a settings
        object without them is an unconfigured alfred.
        """
        settings = settings if settings is not None else config.get_settings()
        url = (getattr(settings, "alfred_url", None) or "").strip().rstrip("/")
        if not url:
            raise AlfredNotConfiguredError(NOT_CONFIGURED)
        email = (getattr(settings, "alfred_email", None) or "").strip() or None
        password = _reveal(getattr(settings, "alfred_password", None))
        if bool(email) != bool(password):
            missing = "QMCP_ALFRED_PASSWORD" if email else "QMCP_ALFRED_EMAIL"
            raise AlfredNotConfiguredError(
                f"alfred's account is half configured: {missing} is unset"
            )
        return cls(
            url=url,
            email=email,
            password=password,
            token=_reveal(getattr(settings, "alfred_token", None)),
            timeout=float(getattr(settings, "alfred_timeout", None) or DEFAULT_TIMEOUT),
            deliver_timeout=float(getattr(settings, "alfred_deliver_timeout", None)
                                  or DEFAULT_DELIVER_TIMEOUT),
        )


def _reveal(value: Any) -> str | None:
    """A secret's text, exactly, from a `SecretStr` or a plain string; blank is None."""
    if value is None:
        return None
    text = value.get_secret_value() if hasattr(value, "get_secret_value") else str(value)
    return text if text.strip() else None


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


def _claims(token: str) -> dict[str, Any]:
    """A JWT's payload, read without verifying it; {} when it is not one."""
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError):
        return {}
    return claims if isinstance(claims, dict) else {}


def _seconds_left(token: str, *, issued_now: bool) -> float | None:
    """Seconds `token` works for from now, or None when it does not say.

    A token alfred has just issued works for `exp - iat`, both on alfred's
    clock. A token issued earlier is measured against this machine's clock.
    """
    claims = _claims(token)
    exp, iat = claims.get("exp"), claims.get("iat")
    if not isinstance(exp, (int, float)):
        return None
    if issued_now and isinstance(iat, (int, float)):
        return float(exp - iat)
    return float(exp) - time.time()


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class AlfredClient:
    """One alfred, asked as one account.

    The token is kept and reused. One about to lapse is renewed with
    `POST /auth/jwt/refresh` before it is sent, and a request refused with 401
    is sent once more after a fresh login, when an account is configured.
    With neither an account nor a token, requests carry no token.
    """

    def __init__(
        self,
        cfg: AlfredConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = cfg
        self._clock = clock
        self._http = httpx.Client(
            base_url=cfg.url,
            timeout=httpx.Timeout(cfg.timeout, connect=min(CONNECT_TIMEOUT, cfg.timeout)),
            transport=transport,
        )
        self._lock = threading.Lock()
        self._token: str | None = None
        self._renew_at: float | None = None
        if cfg.token:
            self._keep(cfg.token, issued_now=False)

    def close(self) -> None:
        self._http.close()

    def url_for(self, path: str) -> str:
        """`path` on this alfred as an absolute URL; an absolute URL is returned as it is."""
        if urlsplit(path).scheme:
            return path
        return f"{self.config.url}/{path.lstrip('/')}"

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self.request("GET", path, params=params)

    def post(self, path: str, body: Any) -> Any:
        return self.request("POST", path, json=body)

    def put(self, path: str, body: Any) -> Any:
        return self.request("PUT", path, json=body)

    def request(self, method: str, path: str, *, timeout: float | None = None,
                **kwargs: Any) -> Any:
        """alfred's JSON answer to one request; `AlfredError` for anything else.
        `timeout` is the seconds alfred has to answer it, the configured
        `timeout` unless given."""
        token = self._authorization()
        response = self._send(method, path, token, timeout=timeout, **kwargs)
        if response.status_code == 401 and self.config.can_log_in:
            response = self._send(method, path, self._log_in_again(token), timeout=timeout,
                                  **kwargs)
        return self._answer(method, path, response)

    # --- the token ----------------------------------------------------------

    def _keep(self, token: str, *, issued_now: bool) -> None:
        left = _seconds_left(token, issued_now=issued_now)
        self._token = token
        self._renew_at = None if left is None else self._clock() + left - RENEW_MARGIN

    def _authorization(self) -> str | None:
        with self._lock:
            if self._token is None:
                if self.config.can_log_in:
                    self._log_in()
            elif self._renew_at is not None and self._clock() >= self._renew_at:
                self._renew()
            return self._token

    def _log_in_again(self, refused: str | None) -> str | None:
        with self._lock:
            if self._token == refused:
                self._log_in()
            return self._token

    def _log_in(self) -> None:
        response = self._send(
            "POST",
            "/auth/jwt/login",
            None,
            data={"username": self.config.email, "password": self.config.password},
        )
        if response.is_error:
            detail = _detail(response)
            raise AlfredError(
                f"alfred refused the login for {self.config.email} "
                f"({response.status_code}): {_text(detail)}",
                status=response.status_code,
                detail=detail,
                code=_code(response),
            )
        self._keep(_access_token(response, "/auth/jwt/login"), issued_now=True)

    def _renew(self) -> None:
        response = self._send("POST", "/auth/jwt/refresh", self._token)
        if response.status_code == 200:
            try:
                self._keep(_access_token(response, "/auth/jwt/refresh"), issued_now=True)
                return
            except AlfredError:
                pass
        if self.config.can_log_in:
            self._log_in()
        else:
            # Sent as it is from here on; alfred's answer says whether it works.
            self._renew_at = None

    # --- one exchange -------------------------------------------------------

    def _send(self, method: str, path: str, token: str | None, *,
              timeout: float | None = None, **kwargs: Any) -> httpx.Response:
        headers = {"Authorization": f"Bearer {token}"} if token else None
        if timeout is not None:
            kwargs["timeout"] = httpx.Timeout(timeout, connect=min(CONNECT_TIMEOUT, timeout))
        try:
            return self._http.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException as exc:
            waited = self.config.timeout if timeout is None else timeout
            raise AlfredError(
                f"alfred at {self.config.url} did not answer {method} {path} in time "
                f"({type(exc).__name__}, {waited:g} s)"
            ) from exc
        except httpx.HTTPError as exc:
            raise AlfredError(
                f"alfred at {self.config.url} could not be reached for {method} {path}: {exc}"
            ) from exc

    def _answer(self, method: str, path: str, response: httpx.Response) -> Any:
        if response.is_error:
            detail = _detail(response)
            message = f"alfred refused {method} {path} ({response.status_code}): {_text(detail)}"
            if response.status_code == 401:
                message += f"; {self._unauthorized()}"
            elif response.status_code == 404 and detail == "Not Found":
                message += self._who_answers()
            raise AlfredError(message, status=response.status_code, detail=detail,
                              code=_code(response))
        try:
            return response.json()
        except ValueError:
            kind = response.headers.get("content-type", "a body")
            raise AlfredError(
                f"alfred answered {method} {path} with {kind}, not JSON{self._who_answers()}",
                status=response.status_code,
            ) from None

    def _unauthorized(self) -> str:
        if self.config.can_log_in:
            return f"it refused {self.config.email} after a fresh login"
        if self.config.token:
            return (
                "it refused QMCP_ALFRED_TOKEN, and the tokens alfred issues expire; set "
                "QMCP_ALFRED_EMAIL and QMCP_ALFRED_PASSWORD so qmcp can log in again"
            )
        return (
            "it asks for an account: set QMCP_ALFRED_EMAIL and QMCP_ALFRED_PASSWORD, "
            "or QMCP_ALFRED_TOKEN"
        )

    def _who_answers(self) -> str:
        """What the server at the configured address calls itself, for an error
        that suggests it may not be alfred; empty when it does not say."""
        try:
            title = self._http.get("/openapi.json").json()["info"]["title"]
        except Exception:  # noqa: BLE001 -- a note on an error already being raised
            return ""
        return f" (the server at {self.config.url} calls itself {title!r})"


def _access_token(response: httpx.Response, path: str) -> str:
    try:
        token = response.json().get("access_token")
    except (ValueError, AttributeError):
        token = None
    if not isinstance(token, str) or not token:
        raise AlfredError(f"alfred answered POST {path} without an access_token")
    return token


def _detail(response: httpx.Response) -> Any:
    """alfred's `detail` for a refusal, or the body when it carries none."""
    try:
        body = response.json()
    except ValueError:
        return response.text.strip()[:300] or response.reason_phrase
    if isinstance(body, dict) and "detail" in body:
        return body["detail"]
    return body


def _code(response: httpx.Response) -> str | None:
    """The `code` alfred puts beside a refusal's `detail`, or None when there is none."""
    try:
        body = response.json()
    except ValueError:
        return None
    code = body.get("code") if isinstance(body, dict) else None
    return code if isinstance(code, str) and code else None


def _text(detail: Any) -> str:
    """A `detail` as one line: a string as it is, a validation error list as
    `where: what` pairs joined by semicolons."""
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list) and detail and all(isinstance(e, dict) for e in detail):
        parts = []
        for error in detail:
            where = ".".join(str(step) for step in error.get("loc") or ())
            what = error.get("msg", json.dumps(error, default=str))
            parts.append(f"{where}: {what}" if where else str(what))
        return "; ".join(parts)
    return json.dumps(detail, default=str)


_current: AlfredClient | None = None
_current_lock = threading.Lock()


def client() -> AlfredClient:
    """The client for the alfred qmcp's settings name, kept while they name the same one.

    Raises `AlfredNotConfiguredError` when they name none.
    """
    global _current
    cfg = AlfredConfig.from_settings()
    with _current_lock:
        if _current is None or _current.config != cfg:
            if _current is not None:
                _current.close()
            _current = AlfredClient(cfg)
        return _current


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


def _expect(value: Any, kind: type, method: str, path: str) -> Any:
    if not isinstance(value, kind):
        raise AlfredError(
            f"alfred answered {method} {path} with {type(value).__name__}, "
            f"not the {kind.__name__} alfred serves there"
        )
    return value


def _path_id(value: Any) -> str:
    """An id as one path segment: `/` and every other reserved character escaped."""
    return quote(str(value), safe="")


def _required(params: dict[str, Any], key: str) -> Any:
    value = params.get(key)
    if value is None or value == "":
        raise ValueError(f"{key} is required")
    return value


def captions_view(project_id: Any, held: dict[str, Any]) -> dict[str, Any]:
    """A project's captions as alfred holds them (`GET /project/{id}/captions`)."""
    return {
        "project_id": str(project_id),
        "captions": held.get("captions"),
        "style": held.get("style"),
        "job": held.get("job"),
    }


def project_captions(
    project: dict[str, Any], wanted: bool | None
) -> tuple[list[Any], dict[str, Any]] | None:
    """The captions and caption style a render of `project` carries, or None.

    Unset (`wanted` None), the project decides: its captions go when its
    caption style is enabled. `True` sends them with the style switched on,
    whatever the project saved; `False` sends none. They go as alfred stores
    them: alfred turns them into clips, not qmcp.
    """
    if wanted is False:
        return None
    captions = project.get("captions")
    captions = captions if isinstance(captions, list) else []
    style = project.get("caption_style")
    style = style if isinstance(style, dict) else None
    if wanted is None:
        if not captions or style is None or style.get("enabled") is not True:
            return None
        return captions, style
    if not captions:
        raise AlfredError(
            f"alfred project {project.get('_id') or project.get('id')} "
            f"({project.get('name')!r}) has no captions to burn in; "
            "alfred_captions_transcribe makes them"
        )
    return captions, {**(style or {}), "enabled": True}


def project_summary(project: dict[str, Any]) -> dict[str, Any]:
    """One project as `alfred_projects` lists it."""
    edl = project.get("edl") or {}
    return {
        "id": project.get("_id") or project.get("id"),
        "name": project.get("name"),
        "clips": len(edl.get("clips") or []),
        "duration": edl.get("duration"),
    }


def link_expiry(link: str | None) -> str | None:
    """When a signed alfred link stops working, from its `exp`, as ISO 8601 UTC;
    None when it carries no `exp`."""
    if not link:
        return None
    try:
        seconds = int(parse_qs(urlsplit(link).query)["exp"][0])
        return datetime.fromtimestamp(seconds, UTC).isoformat()
    except (KeyError, IndexError, ValueError, OverflowError, OSError):
        return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool_registry.register(
    name="alfred_projects",
    reads_only=True,
    description=(
        "List the alfred projects the configured account can see: each one's id, name, "
        "the number of clips on its timeline, and the duration saved with it (null when "
        "none was saved)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "skip": {
                "type": "integer",
                "minimum": 0,
                "description": "Projects to skip, for paging",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": "The most projects to return; alfred's own default when unset",
            },
        },
    },
)
def alfred_projects(params: dict[str, Any]) -> list[dict[str, Any]]:
    query = {key: params[key] for key in ("skip", "limit") if params.get(key) is not None}
    projects = client().get("/project", params=query or None)
    return [project_summary(p) for p in _expect(projects, list, "GET", "/project")]


@tool_registry.register(
    name="alfred_templates",
    reads_only=True,
    description=(
        "List the render templates alfred accepts for a template clip: each one's name, "
        "description, the parameters it takes, and whether it is deprecated."
    ),
    input_schema={"type": "object", "properties": {}},
)
def alfred_templates(params: dict[str, Any]) -> list[dict[str, Any]]:
    return _expect(client().get("/templates"), list, "GET", "/templates")


@tool_registry.register(
    name="alfred_project",
    description=(
        "One alfred project as alfred holds it: its id, name, saved timeline (edl), saved "
        "render settings, how many clips the timeline has and how long it runs. The "
        "timeline is what alfred_render_enqueue renders for the project; a timeline cut "
        "from it, given as edl, renders part of it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "The project's id"},
        },
        "required": ["project_id"],
    },
)
def alfred_project(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    path = f"/project/{_path_id(project_id)}"
    project = _expect(client().get(path), dict, "GET", path)
    return {
        **project_summary(project),
        "edl": project.get("edl"),
        "render_settings": project.get("render_settings"),
    }


@tool_registry.register(
    name="alfred_render_enqueue",
    description=(
        "Queue a render in alfred, of a saved project's timeline sent exactly as it is "
        "stored (project_id) or of an explicit EDL (edl); give one of the two. A project "
        "whose caption style is enabled has its captions burned in; an EDL has the captions "
        "given with it burned in. Returns the render's id, the settings it was queued "
        "with, and how many captions went with it; alfred_render_status follows it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {
                "type": "string",
                "description": "Render this project's saved timeline, unchanged",
            },
            "edl": {
                "type": "object",
                "description": 'Render this EDL instead: {"clips": [...], "duration": seconds}',
            },
            "name": {
                "type": "string",
                "description": "What the render is called; a project's name by default",
            },
            "description": {"type": "string", "description": "A note kept with the render"},
            "width": {
                "type": "integer",
                "description": "Frame width in pixels; a project's saved size, else alfred's",
            },
            "height": {
                "type": "integer",
                "description": "Frame height in pixels; a project's saved size, else alfred's",
            },
            "fps": {
                "type": "number",
                "description": "Frames per second; a project's saved rate, else alfred's",
            },
            "quality": {
                "type": "string",
                "description": "An encoding preset alfred offers: draft, standard or high",
            },
            "captions": {
                "type": ["boolean", "array"],
                "description": (
                    "With project_id, burn the project's captions in: true sends them with "
                    "its caption style switched on, false sends none; unset sends them when "
                    "the project's caption style is enabled. With edl, a list of captions "
                    "to burn in, each {start, end, text} in the EDL's seconds"
                ),
            },
            "caption_style": {
                "type": "object",
                "description": (
                    "With edl and a list of captions, the style they are drawn in, as "
                    "alfred_captions answers one; it is sent switched on"
                ),
            },
        },
    },
)
def alfred_render_enqueue(params: dict[str, Any]) -> dict[str, Any]:
    project_id = params.get("project_id") or None
    edl = params.get("edl")
    if (project_id is None) == (edl is None):
        raise ValueError("give exactly one of project_id, to render a saved project, or edl")
    wanted = params.get("captions")
    given: list[Any] | None = None
    style = params.get("caption_style")
    if isinstance(wanted, list):
        if project_id is not None:
            raise ValueError("a saved project's captions are alfred's: with project_id, "
                             "captions is true, false, or left out")
        if style is not None and not isinstance(style, dict):
            raise ValueError("caption_style is an object, as alfred_captions answers one")
        given, wanted = wanted, None
    elif wanted is not None and not isinstance(wanted, bool):
        raise ValueError("captions is true, false, or left out, or a list of captions with edl")
    elif style is not None:
        raise ValueError("caption_style goes with a list of captions and edl")
    if wanted and project_id is None:
        raise ValueError("captions come from a saved project: give project_id to burn them in")

    alfred = client()
    burned: tuple[list[Any], dict[str, Any]] | None = None
    if project_id is not None:
        path = f"/project/{_path_id(project_id)}"
        project = _expect(alfred.get(path), dict, "GET", path)
        edl = project.get("edl")
        if not isinstance(edl, dict) or not edl.get("clips"):
            raise AlfredError(
                f"alfred project {project_id} ({project.get('name')!r}) has no clips on its "
                "timeline to render"
            )
        burned = project_captions(project, wanted)
        name = project.get("name")
        body: dict[str, Any] = {"project": name, "project_id": str(project_id), "name": name}
        saved = project.get("render_settings") or {}
    else:
        if not isinstance(edl, dict) or not isinstance(edl.get("clips"), list):
            raise ValueError('edl must be an object with a list of clips: {"clips": [...]}')
        body, saved = {}, {}
        if given:
            # As given, in the EDL's own seconds: alfred checks each one and
            # turns them into clips, as it does a project's.
            burned = list(given), {**(style or {}), "enabled": True}

    # The EDL goes as alfred gave it or the caller sent it: a null is a value
    # (`fadeIn: null` is no fade, where an absent `fadeIn` is the engine's).
    body["edl"] = edl
    for key in ("name", "description"):
        if params.get(key):
            body[key] = params[key]
    for key in RENDER_OPTIONS:
        value = params[key] if params.get(key) is not None else saved.get(key)
        if value is not None:
            body[key] = value
    duration = edl.get("duration")
    if isinstance(duration, (int, float)) and not isinstance(duration, bool):
        body["duration"] = duration
    if burned is not None:
        body["captions"], body["caption_style"] = burned

    answer = alfred.post("/render", body)
    render_id = answer.strip('"') if isinstance(answer, str) else ""
    if not render_id:
        raise AlfredError(f"alfred answered POST /render with {answer!r}, not a render id")
    return {
        "render_id": render_id,
        "project_id": body.get("project_id"),
        "name": body.get("name"),
        **{key: body.get(key) for key in RENDER_OPTIONS},
        "captions": len(burned[0]) if burned else 0,
    }


@tool_registry.register(
    name="alfred_render_status",
    reads_only=True,
    description=(
        "Where an alfred render has got to: its state (queued, rendering, rendered or "
        "failed), progress, the error when it failed, and once it is rendered an absolute "
        "download link and when that link expires, when this alfred issues one."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "render_id": {
                "type": "string",
                "description": "The id alfred_render_enqueue returned",
            },
        },
        "required": ["render_id"],
    },
)
def alfred_render_status(params: dict[str, Any]) -> dict[str, Any]:
    render_id = params.get("render_id")
    if not render_id:
        raise ValueError("render_id is required")
    alfred = client()
    path = f"/render/{_path_id(render_id)}/status"
    status = _expect(alfred.get(path), dict, "GET", path)
    link = status.get("download_url")
    return {
        "render_id": status.get("id") or str(render_id),
        "state": status.get("state"),
        "progress": status.get("progress"),
        "error": status.get("error"),
        "download_url": alfred.url_for(link) if link else None,
        "download_expires_at": link_expiry(link),
    }


@tool_registry.register(
    name="alfred_render_deliver",
    description=(
        "Send a finished alfred render to a destination alfred offers, and say where it "
        "went: the destination, and the location as an absolute link. Unset, the "
        "destination is the one the render was last sent to, else alfred's local store. "
        "alfred answers once it has copied or uploaded the whole render, and qmcp waits "
        "QMCP_ALFRED_DELIVER_TIMEOUT for that."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "render_id": {
                "type": "string",
                "description": "The id alfred_render_enqueue returned",
            },
            "destination": {
                "type": "string",
                "description": "A destination alfred offers, such as local; alfred's choice "
                "when unset",
            },
        },
        "required": ["render_id"],
    },
)
def alfred_render_deliver(params: dict[str, Any]) -> dict[str, Any]:
    render_id = _required(params, "render_id")
    destination = params.get("destination") or None
    alfred = client()
    path = f"/render/{_path_id(render_id)}/deliver"
    query = {"destination": destination} if destination else None
    try:
        delivered = alfred.request("POST", path, params=query,
                                   timeout=alfred.config.deliver_timeout)
    except AlfredError as failed:
        if not isinstance(failed.__cause__, httpx.TimeoutException):
            raise
        raise AlfredError(
            f"{failed}; alfred answers a delivery once it has copied or uploaded the whole "
            "render, and carries on with one nobody waits for: QMCP_ALFRED_DELIVER_TIMEOUT is "
            "how long qmcp waits"
        ) from failed
    delivered = _expect(delivered, dict, "POST", path)
    location = delivered.get("location")
    return {
        "render_id": str(render_id),
        "destination": delivered.get("destination"),
        "location": alfred.url_for(location) if location else None,
    }


_PROJECT_ID = {
    "type": "object",
    "properties": {
        "project_id": {"type": "string", "description": "The alfred project's id"},
    },
    "required": ["project_id"],
}


@tool_registry.register(
    name="alfred_captions",
    reads_only=True,
    description=(
        "An alfred project's captions -- each one's start and end in timeline seconds and "
        "its text -- the caption style its renders use, with whether it is enabled, and its "
        "last transcription job: queued, transcribing, done or failed, and why it failed."
    ),
    input_schema=_PROJECT_ID,
)
def alfred_captions(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    path = f"/project/{_path_id(project_id)}/captions"
    return captions_view(project_id, _expect(client().get(path), dict, "GET", path))


def transcription_refusal(status: int | None, detail: Any,
                          code: str | None = None) -> str | None:
    """How `alfred_captions_transcribe` opens alfred's refusal with `status`,
    `detail` and `code`; None for one it passes on as it came.

    The code decides when alfred sends one. Only a refusal without one is read
    by its status and wording, as an alfred from before codes words it."""
    if code is not None:
        return TRANSCRIPTION_REFUSALS.get(code)
    if status == 409:
        return TRANSCRIPTION_RUNNING
    if status != 503 or not isinstance(detail, str):
        return None
    if detail.startswith(QUEUE_REFUSED):
        return TRANSCRIPTION_NOT_QUEUED
    if "audio engine" in detail.replace("_", " ").lower():
        return NO_AUDIO_ENGINE
    return None


@tool_registry.register(
    name="alfred_captions_transcribe",
    description=(
        "Start transcribing an alfred project's saved timeline with alfred's audio engine. "
        "alfred stores the captions on the project when it is done; alfred_captions follows "
        "the job. An error says so when alfred has no audio engine, when it could not queue "
        "the transcription, or when a transcription of the project is already running."
    ),
    input_schema=_PROJECT_ID,
)
def alfred_captions_transcribe(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    path = f"/project/{_path_id(project_id)}/captions/transcribe"
    try:
        started = client().request("POST", path)
    except AlfredError as refused:
        opening = transcription_refusal(refused.status, refused.detail, refused.code)
        if opening is None:
            raise
        raise AlfredError(
            f"{opening}: {refused}", status=refused.status, detail=refused.detail,
            code=refused.code,
        ) from refused
    started = _expect(started, dict, "POST", path)
    return {"project_id": str(project_id), "job": started.get("job")}


@tool_registry.register(
    name="alfred_captions_set",
    description=(
        "Store an alfred project's captions, its caption style, or both: a person's "
        "correction of a transcript. alfred checks each caption -- it starts at 0 or later, "
        "ends after it starts and has text -- keeps them in order of when they start, and "
        "stores only these; one left out is sent back as alfred holds it. Returns the "
        "captions, style and job as alfred then holds them."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "The alfred project's id"},
            "captions": {
                "type": "array",
                "description": "Every caption: start and end in timeline seconds, and the "
                "text; alfred puts them in order of when they start",
                "items": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "number"},
                        "end": {"type": "number"},
                        "text": {"type": "string"},
                    },
                    "required": ["start", "end", "text"],
                },
            },
            "style": {
                "type": "object",
                "description": "The caption style: enabled, and the text box's fontsize, "
                "color, bg, position, align and font; alfred takes a colour as #rrggbb, and "
                "keeps the enabled it holds when this leaves it out",
            },
        },
        "required": ["project_id"],
    },
)
def alfred_captions_set(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    captions, style = params.get("captions"), params.get("style")
    if captions is None and style is None:
        raise ValueError("give captions, style, or both")
    if captions is not None and not isinstance(captions, list):
        raise ValueError("captions must be a list of {start, end, text}")
    if style is not None and not isinstance(style, dict):
        raise ValueError("style must be an object")

    alfred = client()
    path = f"/project/{_path_id(project_id)}/captions"
    if captions is None or style is None:
        held = _expect(alfred.get(path), dict, "GET", path)
        captions = held.get("captions") if captions is None else captions
        style = held.get("style") if style is None else style
    body = {key: value for key, value in (("captions", captions), ("style", style))
            if value is not None}
    stored = alfred.put(path, body)
    if not (isinstance(stored, dict) and isinstance(stored.get("captions"), list)
            and "style" in stored):
        stored = _expect(alfred.get(path), dict, "GET", path)
    return captions_view(project_id, stored)


@tool_registry.register(
    name="alfred_cues_set",
    description=(
        "Mark an alfred project's timeline: store its cues, each a moment or a stretch in "
        "timeline seconds with a label, which the editor draws under the clips -- a chapter, a "
        "stretch proposed as an excerpt with where it stands, a mark to come back to. With a "
        "source, replaces the cues that source wrote and keeps every other writer's; without "
        "one, replaces them all. Returns the cues alfred then holds, in order of start."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "The alfred project's id"},
            "cues": {
                "type": "array",
                "description": "Every cue of this source: start, and end for a stretch, in "
                "timeline seconds; a label of at most 200 characters; kind and state, each a "
                "word such as chapter, excerpt or mark and proposed, waiting, approved, "
                "rejected, rendered or delivered; ref, the writer's own reference; and note, "
                "what a reader may want to know",
                "items": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "number"},
                        "end": {"type": ["number", "null"]},
                        "label": {"type": "string"},
                        "kind": {"type": "string"},
                        "state": {"type": "string"},
                        "ref": {"type": "string"},
                        "note": {"type": "string"},
                    },
                    "required": ["start", "label"],
                },
            },
            "source": {
                "type": "string",
                "description": "Who these cues are: given, the cues replace this source's "
                "alone and are stamped with it; left out, they replace every cue",
            },
        },
        "required": ["project_id", "cues"],
    },
)
def alfred_cues_set(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    cues = params.get("cues")
    if not isinstance(cues, list):
        raise ValueError("cues must be a list of {start, end, label, kind, state, ref, note}")
    source = params.get("source")
    if source is not None and not isinstance(source, str):
        raise ValueError("source must be a string")

    alfred = client()
    path = f"/project/{_path_id(project_id)}/cues"
    body: dict[str, Any] = {"cues": cues}
    if source:
        body["source"] = source
    stored = alfred.put(path, body)
    if not (isinstance(stored, dict) and isinstance(stored.get("cues"), list)):
        stored = _expect(alfred.get(path), dict, "GET", path)
    return {"project_id": str(project_id), "cues": stored["cues"]}


def recipe_summary(recipe: dict[str, Any]) -> dict[str, Any]:
    """A recipe as the tool answers it: alfred's view, its knobs as `{name,
    text, default}` and its steps as the operations they name."""
    knobs = []
    for declared in recipe.get("fields") or []:
        attrs = declared.get("attrs") if isinstance(declared, dict) else None
        if isinstance(attrs, dict) and attrs.get("name"):
            knobs.append({"name": attrs["name"], "text": attrs.get("text") or attrs["name"],
                          "default": attrs.get("defaultValue")})
    return {
        "id": str(recipe.get("id")),
        "name": recipe.get("name"),
        "label": recipe.get("label") or recipe.get("name"),
        "description": recipe.get("description") or "",
        "builtin": bool(recipe.get("builtin")),
        "knobs": knobs,
        "steps": [step.get("op") for step in recipe.get("steps") or []
                  if isinstance(step, dict)],
    }


@tool_registry.register(
    name="alfred_recipes",
    description=(
        "The recipes alfred runs over a long project to cut it into drafts: the built-in "
        "ones every account has, then the account's own, each with its id, which "
        "alfred_drafts names it by, its knobs (name, text and default value) and the "
        "operations its steps run. alfred's docs/drafts.md says what each operation does."
    ),
    input_schema={"type": "object", "properties": {}},
)
def alfred_recipes(params: dict[str, Any]) -> list[dict[str, Any]]:
    listed = _expect(client().get("/recipes"), list, "GET", "/recipes")
    return [recipe_summary(r) for r in listed if isinstance(r, dict)]


def _recipe_requests(value: Any) -> list[dict[str, Any]]:
    """`recipes` as alfred's drafts route takes them: each `{recipe, values}`,
    the values as text, since a knob is typed."""
    if not isinstance(value, list) or not value:
        raise ValueError("recipes must be a list of {recipe, values}, with at least one")
    asked = []
    for item in value:
        if not isinstance(item, dict) or not item.get("recipe"):
            raise ValueError("each of recipes names a recipe by its id, as {recipe, values}")
        values = item.get("values") or {}
        if not isinstance(values, dict):
            raise ValueError("a recipe's values are an object of knob names to values")
        asked.append({"recipe": str(item["recipe"]),
                      "values": {str(k): str(v) for k, v in values.items()}})
    return asked


@tool_registry.register(
    name="alfred_drafts",
    description=(
        "Run recipes over a long alfred project: alfred's worker cuts it into drafts, each "
        "a project of its own carrying its source, the spans it took and its scores, with "
        "its captions and words moved into it, and marks the source's timeline with a cue "
        "per draft. Returns the job as queued; alfred_drafts_status follows it to done. "
        "An error says so when the project has no transcript, when recipes are already "
        "running over it, when a recipe is not one alfred has, or when alfred could not "
        "queue the run."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "The source project's id"},
            "recipes": {
                "type": "array",
                "description": "The recipes to run, each {recipe, values}: the recipe by "
                "its id from alfred_recipes, and values for its knobs by name, each as "
                "text; a knob left out keeps its default",
                "items": {
                    "type": "object",
                    "properties": {
                        "recipe": {"type": "string"},
                        "values": {"type": "object"},
                    },
                    "required": ["recipe"],
                },
            },
        },
        "required": ["project_id", "recipes"],
    },
)
def alfred_drafts(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    recipes = _recipe_requests(params.get("recipes"))
    path = f"/project/{_path_id(project_id)}/drafts"
    queued = _expect(client().post(path, {"recipes": recipes}), dict, "POST", path)
    return {"project_id": str(project_id), "job": queued.get("job")}


@tool_registry.register(
    name="alfred_drafts_status",
    description=(
        "Where the last run of recipes over an alfred project has got to, and the drafts "
        "the project has: the job (state queued, running, done or failed; error; the "
        "recipes; how many were made; notes) and each draft's id, name, description, "
        "duration and source (the project, the recipe, the values, the spans of the "
        "source it took, and its scores). A draft is a project: alfred_captions reads "
        "its words and alfred_render_enqueue renders it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "The source project's id"},
        },
        "required": ["project_id"],
    },
)
def alfred_drafts_status(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    path = f"/project/{_path_id(project_id)}/drafts"
    answered = _expect(client().get(path), dict, "GET", path)
    return {"project_id": str(project_id), "job": answered.get("job"),
            "drafts": answered.get("drafts") or []}


@tool_registry.register(
    name="alfred_drafts_drop",
    description=(
        "Let go of drafts of an alfred project: deletes the drafts named, each a project "
        "of its own, with their cues on the source. Refused, and nothing dropped, when a "
        "project named is not one of the source's drafts. Returns the ids dropped."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "The source project's id"},
            "drafts": {
                "type": "array",
                "description": "The drafts to drop, by id, at least one",
                "items": {"type": "string"},
            },
        },
        "required": ["project_id", "drafts"],
    },
)
def alfred_drafts_drop(params: dict[str, Any]) -> dict[str, Any]:
    project_id = _required(params, "project_id")
    drafts = params.get("drafts")
    if not isinstance(drafts, list) or not drafts or not all(isinstance(d, str) and d
                                                              for d in drafts):
        raise ValueError("drafts must be a list of draft ids, with at least one")
    path = f"/project/{_path_id(project_id)}/drafts"
    answered = client().request("DELETE", path, json={"drafts": drafts})
    answered = _expect(answered, dict, "DELETE", path)
    return {"project_id": str(project_id), "dropped": answered.get("dropped") or []}


@tool_registry.register(
    name="alfred_health",
    reads_only=True,
    description=(
        "alfred's report on itself, as alfred answers it: whether its API and database "
        "answer, how many render workers are running, how many renders are waiting (null "
        "when alfred could not count them), and whether the audio engine it transcribes "
        "captions with is configured and answering, with why not. An alfred without the "
        "report answers this with an error."
    ),
    input_schema={"type": "object", "properties": {}},
)
def alfred_health(params: dict[str, Any]) -> dict[str, Any]:
    return _expect(client().get("/health"), dict, "GET", "/health")


__all__ = [
    "NO_AUDIO_ENGINE",
    "QUEUE_REFUSED",
    "TRANSCRIPTION_NOT_QUEUED",
    "TRANSCRIPTION_REFUSALS",
    "TRANSCRIPTION_RUNNING",
    "AlfredClient",
    "AlfredConfig",
    "AlfredError",
    "AlfredNotConfiguredError",
    "captions_view",
    "client",
    "link_expiry",
    "project_captions",
    "project_summary",
    "recipe_summary",
    "transcription_refusal",
]
