"""Tools that read a family's hub, over the routes `family/1` gives every hub.

A family is a set of programs that take cues from one hub. `family_identity`,
`family_deliveries` and `family_member` each ask a hub named in
`QMCP_FAMILY_HUBS` and return what it answered. `docs/integrations/family.md`
is the reference: the setting, each tool's input and output, and the errors.

Every tool here reads. None fires a cue or hands a member an action.

Nothing from hearth, which holds the contract, is imported; every call is an
HTTP GET. `family_member` makes one request past the hub: a member the hub
pushes to is asked for its state at the address the hub holds for it. The
contract's routes ask for no account, so the tools send none. A request a hub
refuses raises `FamilyError` carrying the hub's own words, which the server
records as the invocation's error. Between calls the tools keep one thing: an
HTTP client per hub.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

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
DELIVERY_FACTS = ("cue", "member", "via", "status", "done", "error", "ms", "instance")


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

    def ask(self, who: str, base: str, path: str) -> Any:
        """The JSON `who`, answering at `base`, gives `GET path`."""
        try:
            response = self._http.get(base.rstrip("/") + path)
        except httpx.TimeoutException as exc:
            raise FamilyError(
                f"{who} at {base} did not answer GET {path} in time "
                f"({type(exc).__name__}, {self.config.timeout:g} s)"
            ) from exc
        except httpx.HTTPError as exc:
            raise FamilyError(
                f"{who} at {base} could not be reached for GET {path}: {exc}"
            ) from exc
        if response.is_error:
            detail = _detail(response)
            raise FamilyError(
                f"{who} refused GET {path} ({response.status_code}): {detail}",
                status=response.status_code, detail=detail,
            )
        try:
            return response.json()
        except ValueError:
            kind = response.headers.get("content-type", "a body")
            raise FamilyError(
                f"{who} answered GET {path} with {kind}, not JSON",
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
    description=(
        "A hub's members and what became of each recent delivery, the oldest first. "
        "`members` maps each member's name to how the hub reaches it: push (the hub sends "
        "to it), local (it lives in the hub) or pull (it reads from the hub). Each delivery "
        "has the cue, the member it named, how it travelled, the member's HTTP status, "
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
    description=(
        "One member of a family, by its name in the hub: how the hub reaches it, the last "
        "delivery that named it, and what it holds now. For a member the hub pushes to, "
        "`state` is the member's own state and `identity` what it says it is. For a member "
        "that reads from the hub, `waiting` is the cue and action the hub holds for it. A "
        "member that lives in the hub publishes no state."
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
    if view["via"] == "pull":
        path = f"/family/members/{quote(name, safe='')}"
        view["waiting"] = _expect(asked.get(path), dict, f"the {asked.config.name} hub", path)
    elif view["via"] == "push":
        view["identity"] = entry.get("identity")
        view["state"], view["state_error"] = None, None
        try:
            view["state"] = asked.ask(f"the member {name}", str(entry.get("url") or ""),
                                      "/family/state")
        except FamilyError as unanswered:
            view["state_error"] = str(unanswered)
    return view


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
