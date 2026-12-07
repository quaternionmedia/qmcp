"""`family_fire`, the one write among the family tools: nothing reaches a hub
until a person approves the fire on qmcp's human queue.

Each case runs through each door that ends at `POST /v1/tools/{name}`
(`tests/test_tool_doors.py`), against a hub `tests/family_hubs.py` serves with
a push member and a pull member, and a server of its own. What a case leaves
is read from the hub's own audit, `GET /family/`, and from the member.

Each test names the mutation it was seen to fail under.
"""

from __future__ import annotations

import contextlib
import json

import httpx
import pytest

pytest.importorskip("mcp.server.fastmcp", reason="requires the 'mcp' extra (<2.0)")
pytest.importorskip("pydantic_ai", reason="requires the 'pydantic-ai' extra")

import qmcp.tools.family as family_tools  # noqa: E402
from qmcp.client import MCPClient  # noqa: E402
from qmcp.testing import throwaway_server  # noqa: E402
from tests.family_hubs import standing  # noqa: E402
from tests.test_tool_doors import CALLERS, DOORS  # noqa: E402

pytestmark = pytest.mark.integration

CUE = {"number": "7", "name": "House to half", "fired_at": "2026-12-06T20:00:00+00:00"}
BLOCK = {"counter": {"set": 4}, "page": {"show": "act two"}}
FIRE = {"hub": "stage", "cue": CUE, "family": BLOCK}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """`stage(seconds)` is a hub, and a qmcp of the test's own whose settings
    name it `stage` and give a consent `seconds` to be answered."""
    @contextlib.contextmanager
    def served(seconds: int = 600):
        with standing("beside") as hub:
            monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": hub.url}))
            monkeypatch.setenv("QMCP_FAMILY_FIRE_CONSENT_SECONDS", str(seconds))
            monkeypatch.setattr(family_tools, "_clients", {})
            with throwaway_server(tmp_path / "queue.db") as url:
                yield hub, url

    return served


def call(door: str, url: str, params: dict) -> dict:
    """`family_fire` through `door`: its result, or `{"error": ...}`."""
    try:
        answered = CALLERS[door](url, "family_fire", params)
    except RuntimeError as refused:  # the toolset raises a tool's error
        return {"error": str(refused)}
    return answered["result"] if answered.get("error") is None else {"error": answered["error"]}


def audit(hub) -> list[dict]:
    return httpx.get(f"{hub.url}/family/").json()["last"]


def answer(url: str, request_id: str, response: str) -> None:
    with MCPClient(base_url=url) as queue:
        queue.submit_human_response(request_id, response, responded_by="a-test")


@pytest.mark.parametrize("door", DOORS)
def test_an_approved_fire_reaches_the_hub_once(stage, door) -> None:
    """Mutation seen red: the first call firing as well as asking -- the audit
    held a delivery before anybody answered. And a consent fired on twice --
    the second call fired again."""
    with stage() as (hub, url):
        asked = call(door, url, FIRE)
        before = audit(hub)
        waiting = call(door, url, {"request_id": asked["request_id"]})
        with MCPClient(base_url=url) as queue:
            request, _ = queue.get_human_request(asked["request_id"])
        answer(url, asked["request_id"], "approve")
        fired = call(door, url, {"request_id": asked["request_id"]})
        assert hub.running.wait(10)
        after = audit(hub)
        again = call(door, url, {"request_id": asked["request_id"]})
        rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]

        assert asked["status"] == "asked" and before == []
        assert request.options == ["approve", "hold"]
        assert request.prompt == "Fire 7 House to half at the stage hub, naming counter, page?"
        assert request.context["cue"] == CUE and request.context["family"] == BLOCK
        assert waiting == {"request_id": asked["request_id"], "hub": "stage",
                           "status": "waiting"}
        assert fired == {"request_id": asked["request_id"], "hub": "stage", "status": "fired",
                         "named": ["counter", "page"]}
        assert hub.members["counter"].value == 4
        assert [(entry["member"], entry["cue"]) for entry in after] == [
            ("counter", CUE), ("page", CUE)]
        assert "fired on already" in again["error"] and audit(hub) == after
        assert {row["door"] for row in rows} == {door} and len(rows) == 4


@pytest.mark.parametrize("door", DOORS)
def test_a_held_fire_leaves_the_hub_as_it_was(stage, door) -> None:
    """Mutation seen red: any answer taken as consent -- the held cue fired."""
    with stage() as (hub, url):
        asked = call(door, url, FIRE)
        answer(url, asked["request_id"], "hold")
        held = call(door, url, {"request_id": asked["request_id"]})

        assert held == {"request_id": asked["request_id"], "hub": "stage", "status": "held",
                        "answer": "hold"}
        assert audit(hub) == [] and hub.members["counter"].value == 0


@pytest.mark.parametrize("door", DOORS)
def test_an_expired_fire_leaves_the_hub_as_it_was(stage, door) -> None:
    """Mutation seen red: an unanswered consent read as waiting for ever -- the
    expired request said `waiting`."""
    with stage(seconds=0) as (hub, url):
        asked = call(door, url, FIRE)
        expired = call(door, url, {"request_id": asked["request_id"]})

        assert asked["expires_in_seconds"] == 0
        assert expired == {"request_id": asked["request_id"], "hub": "stage",
                           "status": "expired"}
        assert audit(hub) == [] and hub.members["counter"].value == 0


def test_a_fire_is_what_was_approved_whatever_the_later_call_says(stage) -> None:
    """Mutation seen red: the later call's `cue` read -- a second consent was
    asked for the number nobody approved, and nothing fired."""
    with stage() as (hub, url):
        asked = call("http", url, FIRE)
        answer(url, asked["request_id"], "approve")
        fired = call("http", url, {"request_id": asked["request_id"], "hub": "stage",
                                   "cue": {"number": "99"}, "family": {"counter": {"set": 99}}})
        assert hub.running.wait(10)

        assert fired["status"] == "fired" and hub.members["counter"].value == 4


def test_only_a_consent_family_fire_asked_can_be_fired_on(stage) -> None:
    """Mutation seen red: any approved request taken as a fire's consent -- the
    call tried to fire a request that holds no cue."""
    with stage() as (hub, url):
        with MCPClient(base_url=url) as queue:
            queue.create_human_request(request_id="another-approval", request_type="approval",
                                       prompt="Ship it?", options=["approve", "hold"])
        answer(url, "another-approval", "approve")
        other = call("http", url, {"request_id": "another-approval"})
        unknown = call("http", url, {"request_id": "family-fire-nobody-asked"})
        nothing = call("http", url, {"hub": "stage", "cue": CUE})

        assert "another-approval is not a consent family_fire asked" in other["error"]
        assert "is not a consent family_fire asked" in unknown["error"]
        assert "family is required" in nothing["error"]
        assert audit(hub) == []


@contextlib.contextmanager
def moody(tmp_path, monkeypatch, moods: list[str]):
    """A hub whose exemplar's fire does what the next of `moods` says: `refuse`
    the cue, `break`, or `fire`. Yields its coordinator, a qmcp's URL and the
    cues its fire was called with."""
    from fastapi import FastAPI
    from hearth import coordinator, testing

    running = coordinator.Coordinator(pull=["page"])
    called: list[dict] = []

    def fire(cue: dict, block: dict) -> list[str]:
        called.append(cue)
        mood = moods.pop(0)
        if mood == "refuse":
            raise coordinator.NotFired("not while the house is open")
        if mood == "break":
            raise RuntimeError("the exemplar fell over")
        return running.fire(cue, block)

    app = FastAPI()
    app.include_router(coordinator.router(
        lambda: running, lambda: coordinator.identity("moody-hub", "show-control", "1"),
        fire=fire))
    try:
        with testing.serving(app) as hub_url:
            monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": hub_url}))
            monkeypatch.setattr(family_tools, "_clients", {})
            with throwaway_server(tmp_path / "queue.db") as url:
                yield running, url, called
    finally:
        running.close()


def test_a_fire_the_hub_refused_leaves_the_consent_to_be_fired_on_again(tmp_path,
                                                                        monkeypatch) -> None:
    """Mutation seen red: a refusal spending the consent -- the second fire
    was an error and the hub's audit stayed empty."""
    with moody(tmp_path, monkeypatch, ["refuse", "fire"]) as (running, url, called):
        asked = call("http", url, {"cue": CUE, "family": {"page": {"show": "act two"}}})
        answer(url, asked["request_id"], "approve")
        refused = call("http", url, {"request_id": asked["request_id"]})
        fired = call("http", url, {"request_id": asked["request_id"]})
        again = call("http", url, {"request_id": asked["request_id"]})

        assert "(422)" in refused["error"] and "not while the house is open" in refused["error"]
        assert "spent" not in refused["error"]
        assert fired["status"] == "fired" and fired["named"] == ["page"]
        assert "fired on already" in again["error"]
        assert len(called) == 2 and len(running.snapshot()["last"]) == 1


def test_a_fire_the_hub_broke_on_spends_the_consent(tmp_path, monkeypatch) -> None:
    """Mutation seen red: a server error leaving the consent unspent -- the
    exemplar's fire was called a second time on one approval."""
    with moody(tmp_path, monkeypatch, ["break", "fire"]) as (running, url, called):
        asked = call("http", url, {"cue": CUE, "family": {"page": {"show": "act two"}}})
        answer(url, asked["request_id"], "approve")
        broke = call("http", url, {"request_id": asked["request_id"]})
        again = call("http", url, {"request_id": asked["request_id"]})

        assert "(500)" in broke["error"] and "is spent" in broke["error"]
        assert "is spent" in again["error"] and "new consent" in again["error"]
        assert len(called) == 1 and running.snapshot()["last"] == []


def test_a_fire_the_hub_did_not_answer_spends_the_consent(tmp_path, monkeypatch) -> None:
    """Mutation seen red: a fire with no answer leaving no mark on the consent
    -- the second call asked the hub again, and would have fired one that had
    come back. The mark made before the request is sent, for a call that ends
    before any answer, is held by no test."""
    with stage_gone(tmp_path, monkeypatch) as url:
        asked = call("http", url, FIRE)
        answer(url, asked["request_id"], "approve")
        gone = call("http", url, {"request_id": asked["request_id"]})
        again = call("http", url, {"request_id": asked["request_id"]})

    assert "could not be reached" in gone["error"] and "is spent" in gone["error"]
    assert again["error"].split(": ", 1)[1].startswith(f"{asked['request_id']} is spent: ")


@contextlib.contextmanager
def stage_gone(tmp_path, monkeypatch):
    """A qmcp whose settings name a hub at an address nothing answers at."""
    from hearth import testing

    monkeypatch.setenv("QMCP_FAMILY_HUBS",
                       json.dumps({"stage": f"http://127.0.0.1:{testing.free_port()}"}))
    monkeypatch.setattr(family_tools, "_clients", {})
    with throwaway_server(tmp_path / "queue.db") as url:
        yield url


def test_a_hub_that_serves_no_fire_route_refuses_in_its_own_words(tmp_path, monkeypatch) -> None:
    """Mutation seen red: a refused fire returned as `fired` -- the tool said
    a hub fired that had answered 404."""
    from fastapi import FastAPI
    from hearth import coordinator, testing

    running = coordinator.Coordinator(pull=["page"])
    app = FastAPI()
    app.include_router(coordinator.router(
        lambda: running, lambda: coordinator.identity("quiet-hub", "show-control", "1")))
    try:
        with testing.serving(app) as hub_url:
            monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": hub_url}))
            monkeypatch.setattr(family_tools, "_clients", {})
            with throwaway_server(tmp_path / "queue.db") as url:
                asked = call("http", url, {"cue": CUE, "family": {"page": {"show": "act two"}}})
                answer(url, asked["request_id"], "approve")
                refused = call("http", url, {"request_id": asked["request_id"]})
                rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]
    finally:
        running.close()

    assert "refused POST /family/fire (404)" in refused["error"]
    assert "fires over no route" in refused["error"]
    assert [row["status"] for row in rows] == ["failed", "success"]
    assert running.snapshot()["last"] == []
