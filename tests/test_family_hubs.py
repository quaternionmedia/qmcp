"""The families `tests/family_hubs.py` stands up answer `family/1`, in every shape.

hearth's own checker judges each hub by its routes alone
(`hearth.conformance.check_hub`), so a family a later test reads through qmcp
is one hearth calls conforming. The rest holds the fixture to what its
docstring says: a fire reaches the members it names, by a call, a push or a
read, and the hub's audit says how each delivery went.
"""

from __future__ import annotations

import httpx
import pytest
from hearth import CONFORMANCE, CONTRACT, conformance

from tests.family_hubs import SHAPES, standing

pytestmark = pytest.mark.integration

PINNED = "0.0.3"
"""The version of hearth's vector set these tests are held to."""

CUE = {"number": "7", "name": "House to half", "fired_at": "2026-12-06T20:00:00+00:00"}


@pytest.fixture(params=SHAPES)
def family(request):
    with standing(request.param) as served:
        yield served


def test_the_pinned_hearth_replays_the_pinned_vector_set() -> None:
    assert CONTRACT == "family/1"
    assert CONFORMANCE == PINNED


def test_hearths_checker_passes_every_shape(family) -> None:
    # Mutation seen red: `_hub` built without `coordinator.router` -- the
    # checker reported the identity route answering 404 for every shape.
    report = conformance.check_hub(family.url, pull=family.pull, fire=True)

    assert report.status == 0, [str(finding) for finding in report.findings]
    assert report.findings, "the checker asked nothing"


def test_a_hub_says_what_it_is(family) -> None:
    said = httpx.get(f"{family.url}/family/identity").json()

    assert said["contract"] == CONTRACT
    assert said["conformance"] == PINNED
    assert said["family"] == family.family
    assert said["hub"] == f"{family.shape}-hub"


def test_a_fire_reaches_the_member_it_names_and_the_audit_says_so(family) -> None:
    # Mutation seen red: `Counter.understand` returning a change that sets
    # nothing -- the member's value stayed 0 in every shape.
    assert family.fire(CUE, {"counter": {"set": 4}}) == ["counter"]

    assert family.members["counter"].value == 4
    audit = httpx.get(f"{family.url}/family/").json()
    [outcome] = [entry for entry in audit["last"] if entry["member"] == "counter"]
    assert outcome["cue"] == CUE
    assert outcome["done"] is True and outcome["error"] is None
    assert outcome["status"] == 200
    assert outcome["via"] == ("local" if family.shape == "hosted" else "push")
    assert outcome["instance"] == family.members["counter"].instance


def test_a_refused_action_is_recorded_in_the_members_own_words(family) -> None:
    family.fire(CUE, {"counter": {"set": "four"}})

    assert family.members["counter"].value == 0
    audit = httpx.get(f"{family.url}/family/").json()
    [outcome] = [entry for entry in audit["last"] if entry["member"] == "counter"]
    assert outcome["status"] == 422
    assert "counter sets a whole number" in outcome["error"]


def test_a_name_the_hub_does_not_hold_is_recorded_and_reaches_nobody(family) -> None:
    family.fire(CUE, {"nobody": {"set": 1}})

    audit = httpx.get(f"{family.url}/family/").json()
    [outcome] = audit["last"]
    assert outcome["member"] == "nobody"
    assert outcome["via"] is None and outcome["status"] is None
    assert "nobody is not a member" in outcome["error"]


def test_a_pull_member_reads_the_action_a_fire_left_it() -> None:
    with standing("beside") as family:
        before = httpx.get(f"{family.url}/family/members/page").json()
        family.fire(CUE, {"page": {"show": "act two"}})
        after = httpx.get(f"{family.url}/family/members/page").json()
        audit = httpx.get(f"{family.url}/family/").json()

    assert before == {"cue": None, "action": None}
    assert after == {"cue": CUE, "action": {"show": "act two"}}
    [outcome] = audit["last"]
    assert outcome["via"] == "pull" and outcome["done"] is True


def test_the_beat_hub_fires_from_its_own_trigger() -> None:
    # Mutation seen red: the `/beat` route firing an empty block -- the route
    # answered `[]` and the counter stayed 0.
    with standing("beat") as family:
        named = httpx.post(f"{family.url}/beat").json()
        assert family.running.wait(10)
        waiting = httpx.get(f"{family.url}/family/members/lights").json()

        assert named == ["counter", "lights"]
        assert family.members["counter"].value == 1
        assert waiting["action"] == {"flash": 1}
        assert waiting["cue"]["number"] == "bar 1"
