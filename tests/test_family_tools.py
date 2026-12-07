"""The family tools: which hub a call asks, what each tool answers for each shape
a hub takes, and how a refusal reaches the caller.

The hubs that answer are `tests/family_hubs.py`'s, served on loopback from
hearth's own coordinator, so each tool reads a hub hearth's checker calls
conforming (`tests/test_family_hubs.py`). A hub that refuses, and a member
that is down, are stand-ins behind `httpx.MockTransport`.

Each test names the mutation it was seen to fail under.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest

import qmcp.config
import qmcp.tools.family as family_tools
from qmcp.tools.family import (
    FamilyError,
    FamilyNotConfiguredError,
    HubClient,
    HubConfig,
    hub_named,
    hubs_of,
)
from tests.family_hubs import SHAPES, standing

URL = "http://hub.test"
MEMBER_URL = "http://member.test"
CUE = {"number": "7", "name": "House to half", "fired_at": "2026-12-06T20:00:00+00:00"}


def settings(**fields) -> SimpleNamespace:
    return SimpleNamespace(**fields)


@pytest.fixture(autouse=True)
def no_kept_clients(monkeypatch):
    monkeypatch.setattr(family_tools, "_clients", {})


@pytest.fixture(params=SHAPES)
def family(request, monkeypatch):
    """A hub in each shape, named `stage` in the settings the tools read."""
    with standing(request.param) as served:
        monkeypatch.setattr(qmcp.config, "get_settings",
                            lambda: settings(family_hubs={"stage": served.url}))
        yield served


class FakeHub:
    """A stand-in for a hub and one member: answers each address it is given,
    and FastAPI's 404 for any other."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.routes: dict[str, httpx.Response | Exception] = {}

    def route(self, address: str, body: object = None, *, status: int = 200,
              text: str | None = None, raises: Exception | None = None) -> None:
        if raises is not None:
            self.routes[address] = raises
        elif text is not None:
            self.routes[address] = httpx.Response(status, text=text)
        else:
            self.routes[address] = httpx.Response(status, json=body)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes.get(str(request.url))
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(answer.status_code, content=answer.content,
                              headers=answer.headers)


@pytest.fixture
def fake(monkeypatch) -> FakeHub:
    """The tools, pointed at the stand-in through `qmcp.tools.family.client`."""
    hub = FakeHub()
    connected = HubClient(HubConfig(name="stage", url=URL),
                          transport=httpx.MockTransport(hub.handle))
    monkeypatch.setattr(family_tools, "client", lambda name=None: connected)
    return hub


# --- configuration -----------------------------------------------------------


def test_no_hub_is_not_configured_and_says_which_setting():
    """Mutation: fall back to a default address when none is named -- red."""
    with pytest.raises(FamilyNotConfiguredError, match="QMCP_FAMILY_HUBS"):
        hub_named("stage", settings(family_hubs={}))
    with pytest.raises(FamilyNotConfiguredError):
        hub_named(None, settings(database_url="sqlite://"))
    with pytest.raises(FamilyNotConfiguredError):
        hub_named("stage", settings(family_hubs={"stage": " "}))


def test_the_hubs_are_read_from_qmcp_environment_names(monkeypatch):
    """Mutation: keep the trailing slash -- red."""
    monkeypatch.setenv("QMCP_FAMILY_HUBS",
                       '{"stage": "http://127.0.0.1:8200/", "workshop": "http://127.0.0.1:8000"}')
    monkeypatch.setenv("QMCP_FAMILY_TIMEOUT", "4.5")
    read = hubs_of(qmcp.config.Settings(_env_file=None))
    assert read == {
        "stage": HubConfig("stage", "http://127.0.0.1:8200", 4.5),
        "workshop": HubConfig("workshop", "http://127.0.0.1:8000", 4.5),
    }


def test_one_hub_needs_no_name_and_several_need_one():
    """Mutation: answer the first hub when several are named -- red."""
    one = settings(family_hubs={"stage": URL})
    several = settings(family_hubs={"stage": URL, "workshop": "http://workshop.test"})
    assert hub_named(None, one).url == URL
    assert hub_named("workshop", several).url == "http://workshop.test"
    with pytest.raises(FamilyNotConfiguredError, match="one of: stage, workshop"):
        hub_named(None, several)
    with pytest.raises(FamilyNotConfiguredError, match="garden is not a hub.*stage, workshop"):
        hub_named("garden", several)


def test_a_client_is_kept_per_hub_while_the_settings_name_it_the_same(monkeypatch):
    """Mutation: build a client on every call -- red."""
    current = settings(family_hubs={"stage": URL, "workshop": "http://workshop.test"})
    monkeypatch.setattr(qmcp.config, "get_settings", lambda: current)
    first = family_tools.client("stage")
    assert family_tools.client("stage") is first
    assert family_tools.client("workshop") is not first
    current.family_hubs = {"stage": "http://elsewhere.test"}
    second = family_tools.client("stage")
    assert second is not first and second.config.url == "http://elsewhere.test"
    assert first._http.is_closed


def test_a_tool_says_no_hub_is_configured(monkeypatch):
    monkeypatch.setattr(qmcp.config, "get_settings", lambda: settings(family_hubs={}))
    with pytest.raises(FamilyNotConfiguredError, match="no family hub is configured"):
        family_tools.family_identity({})


# --- each tool, against each shape a hub takes -------------------------------


@pytest.mark.integration
def test_identity_is_what_the_hub_says_it_is(family):
    """Mutation: ask `/family/` for the identity -- red, every fact is null."""
    said = family_tools.family_identity({"hub": "stage"})

    assert said["hub"] == f"{family.shape}-hub"
    assert said["family"] == family.family
    assert said["contract"] == "family/1"
    assert said["conformance"] and said["instance"]
    assert "pid" not in said


@pytest.mark.integration
def test_deliveries_list_the_members_and_each_outcome_oldest_first(family):
    """Mutation: drop the `member` filter -- red, the refused delivery is listed too."""
    family.fire(CUE, {"counter": {"set": 4}})
    family.fire({**CUE, "number": "8"}, {"counter": {"set": "four"}, "nobody": {"set": 1}})

    found = family_tools.family_deliveries({})

    reached = "local" if family.shape == "hosted" else "push"
    assert found["members"]["counter"] == reached
    assert [(d["cue"]["number"], d["member"], d["status"]) for d in found["deliveries"]] == [
        ("7", "counter", 200), ("8", "counter", 422), ("8", "nobody", None)]
    assert found["deliveries"][0]["via"] == reached and found["deliveries"][0]["done"] is True
    assert "counter sets a whole number" in found["deliveries"][1]["error"]
    only = family_tools.family_deliveries({"member": "nobody"})["deliveries"]
    assert [d["member"] for d in only] == ["nobody"]
    assert "nobody is not a member" in only[0]["error"]


@pytest.mark.integration
def test_a_member_is_read_as_the_hub_reaches_it(family):
    """Mutation: skip the member's own state -- red for the shapes that push."""
    family.fire(CUE, {"counter": {"set": 4}})

    read = family_tools.family_member({"name": "counter"})

    assert read["name"] == "counter"
    assert read["last_delivery"]["cue"] == CUE and read["last_delivery"]["status"] == 200
    if family.shape == "hosted":
        assert read["via"] == "local"
        assert "state" not in read and "waiting" not in read
    else:
        assert read["via"] == "push"
        assert read["state"]["state"] == {"value": 4}
        assert read["state_error"] is None
        assert read["identity"]["member"] == "counter"


@pytest.mark.integration
@pytest.mark.parametrize("shape", [shape for shape in SHAPES if shape != "hosted"])
def test_reading_a_pull_member_is_not_its_delivery(shape, monkeypatch):
    """Mutation: ask the hub's `/family/members/<name>` -- red, the hub records
    the tool's read as the member taking its action. Mutation: the action left
    out of a delivery's facts -- red, what is waiting is not returned.

    The hosted hub has no pull member."""
    with standing(shape) as family:
        monkeypatch.setattr(qmcp.config, "get_settings",
                            lambda: settings(family_hubs={"stage": family.url}))
        before = family_tools.family_member({"name": family.pull})
        family.fire(CUE, {family.pull: {"show": "act two"}})
        waiting = family_tools.family_member({"name": family.pull})
        again = family_tools.family_member({"name": family.pull})
        taken = httpx.get(f"{family.url}/family/members/{family.pull}").json()
        after = family_tools.family_member({"name": family.pull})

    assert before == {"name": family.pull, "via": "pull", "last_delivery": None}
    assert waiting["last_delivery"]["cue"] == CUE
    assert waiting["last_delivery"]["action"] == {"show": "act two"}
    assert waiting["last_delivery"]["done"] is False and waiting == again
    assert taken == {"cue": CUE, "action": {"show": "act two"}}
    assert after["last_delivery"]["done"] is True and after["last_delivery"]["status"] == 200


@pytest.mark.integration
def test_a_name_the_hub_does_not_hold_is_refused_with_the_names_it_does(family):
    """Mutation: answer a view for any name -- red."""
    held = "counter, lamp" if family.shape == "hosted" else f"counter, {family.pull}"
    with pytest.raises(FamilyError, match=f"nobody is not a member.*{held}"):
        family_tools.family_member({"name": "nobody"})
    with pytest.raises(ValueError, match="name is required"):
        family_tools.family_member({})


# --- a hub that refuses, and a member that is down ---------------------------


INDEX = {"members": {"counter": {"via": "push", "url": MEMBER_URL, "identity": None},
                     "page": {"via": "pull"}},
         "last": []}


def test_a_refusal_carries_the_hubs_status_and_its_own_words(fake):
    """Mutation: return an error body as the answer -- red."""
    fake.route(f"{URL}/family/identity", {"detail": "the show is closed"}, status=503)
    with pytest.raises(FamilyError, match=r"stage hub refused GET /family/identity \(503\): "
                                          "the show is closed") as raised:
        family_tools.family_identity({})
    assert raised.value.status == 503 and raised.value.detail == "the show is closed"


def test_an_answer_that_is_not_a_hubs_says_what_was_answered(fake):
    """Mutation: drop the shape check -- red, the list reaches the caller."""
    fake.route(f"{URL}/family/identity", text="<html>welcome</html>")
    with pytest.raises(FamilyError, match="not JSON"):
        family_tools.family_identity({})
    fake.route(f"{URL}/family/", ["counter"])
    with pytest.raises(FamilyError, match="with list, not the dict family/1 serves"):
        family_tools.family_deliveries({})
    fake.route(f"{URL}/family/", {"members": {}, "last": "none"})
    with pytest.raises(FamilyError, match="with str, not the list"):
        family_tools.family_deliveries({})


def test_a_hub_that_is_slow_or_absent_says_which_request(fake):
    fake.route(f"{URL}/family/", raises=httpx.ReadTimeout("slow"))
    with pytest.raises(FamilyError, match=r"did not answer GET /family/ in time \(ReadTimeout"):
        family_tools.family_deliveries({})
    fake.route(f"{URL}/family/identity", raises=httpx.ConnectError("refused"))
    with pytest.raises(FamilyError, match=f"stage hub at {URL} could not be reached"):
        family_tools.family_identity({})


def test_a_push_member_that_is_down_is_still_read_from_the_hub(fake):
    """Mutation: let the member's failure raise -- red, the hub's record is lost."""
    fake.route(f"{URL}/family/", {**INDEX, "last": [
        {"cue": CUE, "member": "counter", "via": "push", "status": None, "done": True,
         "error": "connection refused", "ms": 3, "instance": None, "answer": None}]})
    fake.route(f"{MEMBER_URL}/family/state", raises=httpx.ConnectError("refused"))

    read = family_tools.family_member({"name": "counter"})

    assert read["state"] is None
    assert f"the member counter at {MEMBER_URL} could not be reached" in read["state_error"]
    assert read["last_delivery"]["error"] == "connection refused"
    assert "answer" not in read["last_delivery"]

    fake.route(f"{MEMBER_URL}/family/state", {"ok": False, "error": "counter is starting"},
               status=503)
    waiting = family_tools.family_member({"name": "counter"})
    assert "refused GET /family/state (503): counter is starting" in waiting["state_error"]


# --- what the tools are ------------------------------------------------------


def test_the_tools_send_nothing_but_gets(fake):
    """Every tool, run once: each request the stand-in saw is a GET."""
    fake.route(f"{URL}/family/identity", {"hub": "stage-hub", "family": "show-control"})
    fake.route(f"{URL}/family/", INDEX)
    fake.route(f"{MEMBER_URL}/family/state", {"member": "counter", "state": {}})
    family_tools.family_identity({})
    family_tools.family_deliveries({})
    family_tools.family_member({"name": "counter"})
    family_tools.family_member({"name": "page"})

    assert len(fake.requests) == 5
    assert {request.method for request in fake.requests} == {"GET"}
    assert not any(request.content for request in fake.requests)
    assert not any("/family/members/" in request.url.path for request in fake.requests)


def test_the_server_publishes_the_family_tools():
    """Mutation: leave the module out of `published_registry` -- red.

    Asked in a process of its own: this file imports the module, which
    registers its tools whatever `published_registry` imports.
    """
    asked = subprocess.run(
        [sys.executable, "-c",
         "from qmcp.tools import published_registry\n"
         "print('\\n'.join(t.name for t in published_registry().list_tools()))"],
        capture_output=True, text=True, timeout=120)
    assert asked.returncode == 0, asked.stderr
    names = {name for name in asked.stdout.split() if name.startswith("family_")}
    assert names == {"family_identity", "family_deliveries", "family_member", "family_fire"}
