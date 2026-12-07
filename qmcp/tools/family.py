"""Tools that read a family's hub, over the routes `family/1` gives every hub.

A family is a set of programs that take cues from one hub. `family_identity`,
`family_deliveries` and `family_member` each ask a hub named in
`QMCP_FAMILY_HUBS` and return what it answered. `docs/integrations/family.md`
is the reference: the setting, each tool's input and output, and the errors.

Those three read. `family_fire` is the one write: it fires a cue at a hub that
serves `POST /family/fire`, and only on a consent a person gave on qmcp's
human queue. A first call asks the consent and reaches no hub; a later call
naming that request fires what the request holds, once, when the queue holds
`approve` for it.

Nothing from hearth, which holds the contract, is imported; every read is an
HTTP GET. `family_member` makes one request past the hub: a member the hub
pushes to is asked for its state at the address the hub holds for it. No tool
asks a hub's `/family/members/<name>`: that route is the pull member's own,
and a read of it is recorded as the member taking its action. The
contract's routes ask for no account, so the tools send none. A request a hub
refuses raises `FamilyError` carrying the hub's own words, which the server
records as the invocation's error. Between calls the tools keep one thing: an
HTTP client per hub.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from qmcp import config
from qmcp.tools.registry import tool_registry

# Seconds a hub or a member has to answer one request when
# `QMCP_FAMILY_TIMEOUT` is unset (the setting's own default), and the most a
# connection may take to open.
DEFAULT_TIMEOUT: float = config.Settings.model_fields["family_timeout"].default
CONNECT_TIMEOUT = 3.0

NOT_CONFIGURED = (
    "no family hub is configured: set QMCP_FAMILY_HUBS to a JSON object of "
    'name to address, such as {"workshop": "http://127.0.0.1:8000"}'
)

# What a hub says it is, and what one delivery's outcome carries.
IDENTITY_FACTS = ("hub", "family", "contract", "conformance", "version", "instance")
DELIVERY_FACTS = ("cue", "member", "action", "via", "status", "done", "error", "ms",
                  "instance")


class FamilyError(RuntimeError):
    """A hub or a member could not be asked, or refused what it was asked.

    `status` is the HTTP status when there was an answer, and `detail` what the
    answer said was wrong.
    """

    def __init__(self, message: str, *, status: int | None = None, detail: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail


class FamilyNotConfiguredError(FamilyError):
    """The settings name no hub, or not the hub asked for."""


# ---------------------------------------------------------------------------
# Configuration and the clients
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HubConfig:
    """One hub: the name the settings give it, where it answers, and how long it has."""

    name: str
    url: str
    timeout: float = DEFAULT_TIMEOUT


def hubs_of(settings: Any = None) -> dict[str, HubConfig]:
    """Every hub qmcp's settings name, by name.

    Fields are read with defaults, so a settings object without them names no
    hub. A name with no address is left out.
    """
    settings = settings if settings is not None else config.get_settings()
    named = getattr(settings, "family_hubs", None) or {}
    timeout = getattr(settings, "family_timeout", None)
    timeout = DEFAULT_TIMEOUT if timeout is None else float(timeout)
    found = {}
    for name, url in named.items():
        url = str(url or "").strip().rstrip("/")
        if url:
            found[str(name)] = HubConfig(name=str(name), url=url, timeout=timeout)
    return found


def hub_named(name: Any, settings: Any = None) -> HubConfig:
    """The hub the settings hold under `name`, or their one hub when no name is given.

    Raises `FamilyNotConfiguredError` when the settings name no hub, when
    `name` is not one of them, and when no name is given and they name several.
    """
    hubs = hubs_of(settings)
    if not hubs:
        raise FamilyNotConfiguredError(NOT_CONFIGURED)
    listed = ", ".join(sorted(hubs))
    if name is None or name == "":
        if len(hubs) == 1:
            return next(iter(hubs.values()))
        raise FamilyNotConfiguredError(f"hub is required, one of: {listed}")
    if str(name) not in hubs:
        raise FamilyNotConfiguredError(
            f"{name} is not a hub QMCP_FAMILY_HUBS names; it names: {listed}")
    return hubs[str(name)]


class HubClient:
    """One hub, read."""

    def __init__(self, cfg: HubConfig, *, transport: httpx.BaseTransport | None = None) -> None:
        self.config = cfg
        self._http = httpx.Client(
            timeout=httpx.Timeout(cfg.timeout, connect=min(CONNECT_TIMEOUT, cfg.timeout)),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def get(self, path: str) -> Any:
        """The JSON the hub answers `GET path` with."""
        return self.ask(f"the {self.config.name} hub", self.config.url, path)

    def post(self, path: str, body: Any) -> Any:
        """The JSON the hub answers `POST path` with, sent `body` as JSON."""
        return self.ask(f"the {self.config.name} hub", self.config.url, path, body=body)

    def ask(self, who: str, base: str, path: str, *, body: Any = None) -> Any:
        """The JSON `who`, answering at `base`, gives `GET path`, or `POST path`
        when there is a `body` to send."""
        verb = "GET" if body is None else "POST"
        try:
            if body is None:
                response = self._http.get(base.rstrip("/") + path)
            else:
                response = self._http.post(base.rstrip("/") + path, json=body)
        except httpx.TimeoutException as exc:
            raise FamilyError(
                f"{who} at {base} did not answer {verb} {path} in time "
                f"({type(exc).__name__}, {self.config.timeout:g} s)"
            ) from exc
        except httpx.HTTPError as exc:
            raise FamilyError(
                f"{who} at {base} could not be reached for {verb} {path}: {exc}"
            ) from exc
        if response.is_error:
            detail = _detail(response)
            raise FamilyError(
                f"{who} refused {verb} {path} ({response.status_code}): {detail}",
                status=response.status_code, detail=detail,
            )
        try:
            return response.json()
        except ValueError:
            kind = response.headers.get("content-type", "a body")
            raise FamilyError(
                f"{who} answered {verb} {path} with {kind}, not JSON",
                status=response.status_code,
            ) from None


def _detail(response: httpx.Response) -> Any:
    """What a refusal says was wrong: a hub's `detail`, a member's `error`, or the body."""
    try:
        body = response.json()
    except ValueError:
        return response.text.strip()[:300] or response.reason_phrase
    if isinstance(body, dict):
        for key in ("detail", "error"):
            if body.get(key):
                return body[key]
    return body


_clients: dict[str, HubClient] = {}
_clients_lock = threading.Lock()


def client(hub: Any = None) -> HubClient:
    """The client for the hub the settings hold under `hub`, kept while they name it the same.

    Raises `FamilyNotConfiguredError` as `hub_named` does.
    """
    cfg = hub_named(hub)
    with _clients_lock:
        kept = _clients.get(cfg.name)
        if kept is None or kept.config != cfg:
            if kept is not None:
                kept.close()
            kept = _clients[cfg.name] = HubClient(cfg)
        return kept


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


def _expect(value: Any, kind: type, who: str, path: str) -> Any:
    if not isinstance(value, kind):
        raise FamilyError(
            f"{who} answered GET {path} with {type(value).__name__}, "
            f"not the {kind.__name__} family/1 serves there"
        )
    return value


def _index(asked: HubClient) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A hub's members and its recent deliveries, oldest first, as `GET /family/` holds them."""
    who = f"the {asked.config.name} hub"
    index = _expect(asked.get("/family/"), dict, who, "/family/")
    members = _expect(index.get("members"), dict, who, "/family/")
    last = _expect(index.get("last"), list, who, "/family/")
    return members, [entry for entry in last if isinstance(entry, dict)]


def delivery_row(outcome: dict[str, Any]) -> dict[str, Any]:
    """One delivery: the cue, the member it named, how it travelled and how it went."""
    return {key: outcome.get(key) for key in DELIVERY_FACTS}


def _via(entry: Any) -> Any:
    return entry.get("via") if isinstance(entry, dict) else None


HUB_INPUT = {
    "type": "string",
    "description": "The hub's name in QMCP_FAMILY_HUBS; optional when the settings name one hub",
}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool_registry.register(
    name="family_identity",
    reads_only=True,
    description=(
        "What a family's hub says it is: the program that is the hub, the family it "
        "coordinates, the contract it keeps (family/1), the version of the conformance "
        "vectors it answers, its own version and which running instance it is."
    ),
    input_schema={"type": "object", "properties": {"hub": HUB_INPUT}},
)
def family_identity(params: dict[str, Any]) -> dict[str, Any]:
    asked = client(params.get("hub"))
    said = _expect(asked.get("/family/identity"), dict,
                   f"the {asked.config.name} hub", "/family/identity")
    return {key: said.get(key) for key in IDENTITY_FACTS}


@tool_registry.register(
    name="family_deliveries",
    reads_only=True,
    description=(
        "A hub's members and what became of each recent delivery, the oldest first. "
        "`members` maps each member's name to how the hub reaches it: push (the hub sends "
        "to it), local (it lives in the hub) or pull (it reads from the hub). Each delivery "
        "has the cue, the member it named, the action it was sent, how it travelled, the "
        "member's HTTP status, "
        "whether it is done, the error if it failed and the milliseconds it took. `member` "
        "narrows the deliveries to one member's."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "hub": HUB_INPUT,
            "member": {"type": "string",
                       "description": "Only the deliveries that named this member"},
        },
    },
)
def family_deliveries(params: dict[str, Any]) -> dict[str, Any]:
    members, last = _index(client(params.get("hub")))
    only = params.get("member")
    return {
        "members": {name: _via(entry) for name, entry in members.items()},
        "deliveries": [delivery_row(outcome) for outcome in last
                       if not only or outcome.get("member") == only],
    }


@tool_registry.register(
    name="family_member",
    reads_only=True,
    description=(
        "One member of a family, by its name in the hub: how the hub reaches it, the last "
        "delivery that named it, and what it holds now. For a member the hub pushes to, "
        "`state` is the member's own state and `identity` what it says it is. A member that "
        "reads from the hub, or lives in it, publishes no state: `last_delivery` holds "
        "the `action` it was sent and says whether it has taken it, in `done`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "hub": HUB_INPUT,
            "name": {"type": "string",
                     "description": "The member's name, as family_deliveries lists it"},
        },
        "required": ["name"],
    },
)
def family_member(params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    if name is None or name == "":
        raise ValueError("name is required")
    name = str(name)
    asked = client(params.get("hub"))
    members, last = _index(asked)
    if name not in members:
        raise FamilyError(
            f"{name} is not a member of the {asked.config.name} hub; "
            f"its members are: {', '.join(sorted(members)) or 'none'}")
    entry = members[name] if isinstance(members[name], dict) else {}
    named = [outcome for outcome in last if outcome.get("member") == name]
    view: dict[str, Any] = {
        "name": name,
        "via": entry.get("via"),
        "last_delivery": delivery_row(named[-1]) if named else None,
    }
    if view["via"] == "push":
        view["identity"] = entry.get("identity")
        view["state"], view["state_error"] = None, None
        try:
            view["state"] = asked.ask(f"the member {name}", str(entry.get("url") or ""),
                                      "/family/state")
        except FamilyError as unanswered:
            view["state_error"] = str(unanswered)
    return view


# ---------------------------------------------------------------------------
# The one write: firing, on a person's consent
# ---------------------------------------------------------------------------

FIRE = "family_fire"
APPROVE, HOLD = "approve", "hold"
DEFAULT_CONSENT_SECONDS: int = config.Settings.model_fields["family_fire_consent_seconds"].default


def _rows() -> Any:
    """Sessions over the server's database, where the human queue and the
    invocation rows are. Read here and not through the server's own routes: a
    tool runs inside the server's request, and a request to itself would wait
    on itself."""
    from qmcp.instructions.act import configured_rows

    return configured_rows()


def _consent_seconds() -> int:
    seconds = getattr(config.get_settings(), "family_fire_consent_seconds", None)
    return DEFAULT_CONSENT_SECONDS if seconds is None else int(seconds)


def _ask_consent(hub: HubConfig, cue: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """Put one fire to a person on the human queue. Nothing reaches the hub."""
    from qmcp.db.models import HumanRequest

    seconds = _consent_seconds()
    now = datetime.now(UTC)
    request_id = f"family-fire-{uuid.uuid4()}"
    named = ", ".join(sorted(block)) or "no member"
    said = " ".join(str(cue[key]) for key in ("number", "name") if cue.get(key)) or "a cue"
    prompt = f"Fire {said} at the {hub.name} hub, naming {named}?"
    with _rows()() as session:
        session.add(HumanRequest(
            id=request_id, request_type="approval", prompt=prompt, options=[APPROVE, HOLD],
            context={"tool": FIRE, "hub": hub.name, "url": hub.url, "cue": cue, "family": block},
            timeout_seconds=seconds, created_at=now, expires_at=now + timedelta(seconds=seconds)))
        session.commit()
    return {"status": "asked", "request_id": request_id, "prompt": prompt,
            "expires_in_seconds": seconds}


SPENT = "spent"
"""The key of a consent's context that says a fire on it may have reached the
hub, and why. A consent that holds it fires nothing more."""

IN_FLIGHT = "a fire on it was sent to the hub and no outcome was recorded"


def _spend(request_id: str, why: str | None) -> None:
    """Write why the consent is spent into its request, or take that away."""
    from qmcp.db.models import HumanRequest

    with _rows()() as session:
        request = session.get(HumanRequest, request_id)
        context = dict(request.context or {})
        if why is None:
            context.pop(SPENT, None)
        else:
            context[SPENT] = why
        request.context = context
        session.add(request)
        session.commit()


FIRES = "fires"
"""The key of an instruction's detail that holds each fire its script spelled
out and its act made: the script line's number, and how the fire went."""


def _mark_line(instruction_id: str, line: int, how: str | None) -> None:
    """Write how a script line's fire went onto its instruction, or free the line."""
    from qmcp.db.models import Instruction

    with _rows()() as session:
        row = session.get(Instruction, instruction_id)
        fires = dict((row.detail or {}).get(FIRES) or {})
        if how is None:
            fires.pop(str(line), None)
        else:
            fires[str(line)] = how
        row.detail = {**(row.detail or {}), FIRES: fires}
        session.add(row)
        session.commit()


def _scripted_line(hub: HubConfig, cue: dict[str, Any],
                   block: dict[str, Any]) -> tuple[str, int, str | None] | None:
    """The line of an approved script that spells out this fire and has not
    been fired on: the instruction's id, the line's number and the consent the
    act stands on. None when the call names no act, or the server's record
    does not bear it out.

    The call's word is the instruction's id and nothing more. The record must
    show an instruction that is being acted on, by the scripted runtime, whose
    text a person approved and which holds a `family_fire` line for this hub
    with this cue and this block. Each such line covers one fire.
    """
    from qmcp.db.models import Instruction, InstructionStatus
    from qmcp.integrations.agents import SCRIPTED
    from qmcp.integrations.agents.scripted import ScriptError, script_of
    from qmcp.tools.context import current_act

    instruction_id = current_act()
    if not instruction_id:
        return None
    with _rows()() as session:
        row = session.get(Instruction, instruction_id)
        if (row is None or row.status != InstructionStatus.ACTING or row.runtime != SCRIPTED
                or not row.consent_request_id):
            return None
        text, consent = row.text, row.consent_request_id
        taken = set((row.detail or {}).get(FIRES) or {})
    try:
        script = script_of(text)
    except ScriptError:
        return None
    for number, (tool, given) in enumerate(script):
        if tool != FIRE or given.get("request_id") or str(number) in taken:
            continue
        try:
            named = hub_named(given.get("hub"))
        except FamilyError:
            continue
        if named.name == hub.name and given.get("cue") == cue and given.get("family") == block:
            return instruction_id, number, consent
    return None


def _fire_for_script(hub: HubConfig, cue: dict[str, Any], block: dict[str, Any],
                     instruction_id: str, line: int, consent: str | None) -> dict[str, Any]:
    """Fire what a line of an approved script spells out. The line is marked
    before the fire is sent and freed if the hub refuses, as a consent is."""
    _mark_line(instruction_id, line, IN_FLIGHT)
    try:
        answered = client(hub.name).post("/family/fire", {"cue": cue, "family": block})
        answered = _expect(answered, dict, f"the {hub.name} hub", "/family/fire")
    except FamilyError as failed:
        if failed.status is not None and 400 <= failed.status < 500:
            _mark_line(instruction_id, line, None)  # the hub refused, so nothing fired
            raise
        _mark_line(instruction_id, line, f"the fire may have reached the hub ({failed})")
        raise FamilyError(f"{failed}. The fire may have reached the hub, so the script's "
                          f"line is spent and firing again takes a consent",
                          status=failed.status, detail=failed.detail) from failed
    _mark_line(instruction_id, line, "fired")
    return {"status": "fired", "hub": hub.name, "named": answered.get("named"),
            "approved_with": {"instruction": instruction_id, "consent": consent}}


def _fire_on_consent(request_id: str) -> dict[str, Any]:
    """Fire what the request holds, when the queue holds `approve` for it and
    no fire on it may have reached the hub before. Any other state is returned
    and fires nothing.

    A hub that refuses the fire, with a status in the four hundreds, fired
    nothing, and the consent can be fired on again. A hub that did not answer,
    or answered anything else that is not the fire's own answer, may have
    fired: the consent is spent. It is marked spent before the request is sent
    and unmarked on a refusal, so a call that ends between the two leaves it
    spent."""
    from sqlmodel import select

    from qmcp.db.models import (
        HumanRequest,
        HumanRequestStatus,
        HumanResponse,
        InvocationStatus,
        ToolInvocation,
    )

    with _rows()() as session:
        request = session.get(HumanRequest, request_id)
        if request is None or (request.context or {}).get("tool") != FIRE:
            raise FamilyError(f"{request_id} is not a consent {FIRE} asked")
        context = dict(request.context)
        answers = session.exec(select(HumanResponse).where(
            HumanResponse.request_id == request_id).order_by(HumanResponse.created_at)).all()
        answer = answers[-1].response if answers else None
        expires = request.expires_at
        if expires is not None and expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        expired = request.status == HumanRequestStatus.EXPIRED or (
            answer is None and expires is not None and expires <= datetime.now(UTC))
        earlier = session.exec(select(ToolInvocation).where(
            ToolInvocation.tool_name == FIRE,
            ToolInvocation.status == InvocationStatus.SUCCESS)).all()
        fired = any(isinstance(row.result, dict) and row.result.get("status") == "fired"
                    and row.result.get("request_id") == request_id for row in earlier)
    told = {"request_id": request_id, "hub": context.get("hub")}
    if answer is None:
        return {**told, "status": "expired" if expired else "waiting"}
    if answer != APPROVE:
        return {**told, "status": "held", "answer": answer}
    if fired:
        raise FamilyError(f"{request_id} was fired on already; a consent fires once")
    if context.get(SPENT):
        raise FamilyError(f"{request_id} is spent: {context[SPENT]}. A new consent is "
                          f"needed to fire again")
    hub = hub_named(context.get("hub"))
    if hub.url != context.get("url"):
        raise FamilyError(
            f"the {hub.name} hub was at {context.get('url')} when {request_id} was approved, "
            f"and the settings now name {hub.url}; nothing was fired")
    _spend(request_id, IN_FLIGHT)
    try:
        answered = client(hub.name).post("/family/fire", {"cue": context.get("cue"),
                                                          "family": context.get("family")})
        answered = _expect(answered, dict, f"the {hub.name} hub", "/family/fire")
    except FamilyError as failed:
        if failed.status is not None and 400 <= failed.status < 500:
            _spend(request_id, None)  # the hub refused, so nothing fired
            raise
        _spend(request_id, f"the fire may have reached the hub ({failed})")
        raise FamilyError(f"{failed}. The fire may have reached the hub, so {request_id} is "
                          f"spent and a new consent is needed to fire again",
                          status=failed.status, detail=failed.detail) from failed
    return {**told, "status": "fired", "named": answered.get("named")}


@tool_registry.register(
    name=FIRE,
    description=(
        "Fire a cue at a family's hub, on a person's consent. Called with `cue` and "
        "`family`, it asks a person on qmcp's human queue and returns `status: asked` with "
        "a `request_id`; nothing reaches the hub. Called again with that `request_id`, it "
        "returns `waiting` until a person answers, `held` if they did not approve, `expired` "
        "if nobody answered in time, and `fired` with the members the block named once "
        "they approved. `family` maps each member's name to the action it is handed. A "
        "consent fires once, and fires what it was asked for. A fire the hub refuses "
        "leaves the consent to be fired on again; one the hub does not answer spends it. "
        "A fire that an approved script spells out is fired at once, with no second consent."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "hub": HUB_INPUT,
            "cue": {"type": "object",
                    "description": "What fires: its `number`, its `name` and, if known, "
                                   "`fired_at`"},
            "family": {"type": "object",
                       "description": "Each member's name and the action it is handed, such "
                                      'as {"counter": {"set": 4}}'},
            "request_id": {"type": "string",
                           "description": "The consent an earlier call asked; with it, `cue` "
                                          "and `family` are not read"},
        },
    },
)
def family_fire(params: dict[str, Any]) -> dict[str, Any]:
    request_id = params.get("request_id")
    if request_id:
        return _fire_on_consent(str(request_id))
    cue, block = params.get("cue"), params.get("family")
    if not isinstance(cue, dict) or not cue:
        raise ValueError("cue is required, as an object")
    if not isinstance(block, dict) or not block:
        raise ValueError("family is required, as an object of member name to action")
    hub = hub_named(params.get("hub"))
    scripted = _scripted_line(hub, cue, block)
    if scripted is not None:
        return _fire_for_script(hub, cue, block, *scripted)
    return _ask_consent(hub, cue, block)


__all__ = [
    "FamilyError",
    "FamilyNotConfiguredError",
    "HubClient",
    "HubConfig",
    "client",
    "delivery_row",
    "hub_named",
    "hubs_of",
]
