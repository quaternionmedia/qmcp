"""A fire an approved script spells out: fired on the act's approval, with no second consent.

The scripted runtime names the instruction whose act it is in each call. That
id is the caller's word, so `family_fire` takes nothing from it but where to
look: the server's own record must show an instruction being acted on, by the
scripted runtime, on a consent, whose text holds a `family_fire` line for this
hub with this cue and this block. Each such line covers one fire. Anything
else asks a consent of its own, as any fire does.

The first test carries a turn of the Agent Host Protocol from its approval to
the hub. The rest put an instruction's row in the server's database as an act
leaves it mid-run, and call the tool as that act's runtime would. Each test
names the mutation it was seen to fail under.
"""

from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("mcp.server.fastmcp", reason="requires the 'mcp' extra (<2.0)")
pytest.importorskip("pydantic_ai", reason="requires the 'pydantic-ai' extra")

import qmcp.tools.family as family_tools  # noqa: E402
from qmcp.db.models import Instruction, InstructionSource, InstructionStatus  # noqa: E402
from qmcp.instructions.act import rows_at  # noqa: E402
from qmcp.testing import throwaway_server  # noqa: E402
from tests.family_hubs import standing  # noqa: E402
from tests.test_family_fire import moody  # noqa: E402
from tests.test_turn_reaches_a_tool import _a_turn  # noqa: E402

pytestmark = pytest.mark.integration

CUE = {"number": "7", "name": "House to half", "fired_at": "2026-12-06T20:00:00+00:00"}
BLOCK = {"counter": {"set": 4}}
FIRE = {"hub": "stage", "cue": CUE, "family": BLOCK}
LINE = f"call family_fire {json.dumps(FIRE)}"


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """A hub with a push member, a qmcp of the test's own whose settings name
    it `stage`, that qmcp's database, and a directory to work in."""
    work = tmp_path / "work"
    work.mkdir()
    with standing("beside") as hub:
        monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": hub.url}))
        monkeypatch.setattr(family_tools, "_clients", {})
        with throwaway_server(tmp_path / "queue.db") as url:
            yield hub, url, tmp_path / "queue.db", work


def an_act(database, text: str, *, status=InstructionStatus.ACTING, runtime: str = "scripted",
           consent: str | None = "the-acts-consent") -> str:
    """An instruction's row as an act leaves it: by default mid-run, on the
    scripted runtime, on a consent. Returns its id."""
    with rows_at(database)() as session:
        row = Instruction(text=text, source=InstructionSource.TYPED, status=status,
                          runtime=runtime, consent_request_id=consent)
        session.add(row)
        session.commit()
        return row.id


def fire(url: str, act: str | None, given: dict | None = None) -> dict:
    """`family_fire` as an act's runtime calls it: its result, or `{"error": ...}`."""
    answered = httpx.post(f"{url}/v1/tools/family_fire", timeout=60,
                          json={"input": given or FIRE, "door": "act", "act": act}).json()
    return answered["result"] if answered.get("error") is None else {"error": answered["error"]}


def asked_of_a_person(url: str) -> list[dict]:
    return httpx.get(f"{url}/v1/human/requests").json()["requests"]


def test_an_approved_turn_fires_what_its_script_spells_out_on_one_approval(stage) -> None:
    """Mutation seen red: the runtime naming no act -- the fire asked a second
    consent, and the hub was left as it was."""
    hub, url, _, work = stage

    turn = _a_turn(url, work, LINE, "approve")
    assert hub.running.wait(10)
    rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]

    assert turn["ended"] == "chat/turnComplete", turn
    assert hub.members["counter"].value == 4
    assert [(row["tool_name"], row["door"], row["result"]["status"]) for row in rows] == [
        ("family_fire", "protocol", "fired")]
    approved = rows[0]["result"]["approved_with"]
    [the_turns] = asked_of_a_person(url)
    assert approved["consent"] == the_turns["id"] and LINE in the_turns["prompt"]


def test_a_held_turn_fires_nothing(stage) -> None:
    hub, url, _, work = stage

    turn = _a_turn(url, work, LINE, "hold")

    assert "nothing ran" in turn["text"]
    assert httpx.get(f"{hub.url}/family/").json()["last"] == []


def test_a_script_s_line_covers_one_fire(stage) -> None:
    """Mutation seen red: a line never marked as fired on -- the second call
    fired again on the one approval."""
    hub, url, database, _ = stage
    act = an_act(database, f"House to half.\n{LINE}")

    first = fire(url, act)
    second = fire(url, act)
    assert hub.running.wait(10)
    with rows_at(database)() as session:
        kept = session.get(Instruction, act).detail

    assert first["status"] == "fired" and first["named"] == ["counter"]
    assert first["approved_with"] == {"instruction": act, "consent": "the-acts-consent"}
    assert second["status"] == "asked"
    assert kept["fires"] == {"0": "fired"}
    assert len(httpx.get(f"{hub.url}/family/").json()["last"]) == 1
    assert len(asked_of_a_person(url)) == 1


def test_a_line_written_twice_covers_two_fires(stage) -> None:
    hub, url, database, _ = stage
    act = an_act(database, f"{LINE}\n{LINE}")

    said = [fire(url, act)["status"] for _ in range(3)]

    assert said == ["fired", "fired", "asked"]


@pytest.mark.parametrize(("why", "row", "given"), [
    ("the act has ended", {"status": InstructionStatus.DONE}, None),
    ("the act is only consented to", {"status": InstructionStatus.CONSENTED}, None),
    ("a model chose the call", {"runtime": "local"}, None),
    ("the act stands on no consent", {"consent": None}, None),
    ("the script names another block", {}, {**FIRE, "family": {"counter": {"set": 99}}}),
    ("the script names another cue", {}, {**FIRE, "cue": {**CUE, "number": "8"}}),
    ("the script fires nothing", {"text": 'call family_identity {"hub": "stage"}'}, None),
    ("the script is not one", {"text": "call family_fire {not json"}, None),
])
def test_a_fire_the_record_does_not_bear_out_asks_its_own_consent(stage, why, row, given) -> None:
    """Mutation seen red: the act's id taken at its word -- each of these
    fired with nobody asked. Mutation seen red: the block left uncompared -- a
    block nobody approved was fired on the script's approval."""
    hub, url, database, _ = stage
    act = an_act(database, row.pop("text", LINE), **row)

    said = fire(url, act, given)

    assert said["status"] == "asked", why
    assert httpx.get(f"{hub.url}/family/").json()["last"] == []
    assert len(asked_of_a_person(url)) == 1


def test_an_act_nobody_recorded_and_no_act_at_all_each_ask(stage) -> None:
    hub, url, _, _ = stage

    assert fire(url, "no-such-instruction")["status"] == "asked"
    assert fire(url, None)["status"] == "asked"
    assert httpx.get(f"{hub.url}/family/").json()["last"] == []


def test_a_line_the_hub_refused_is_free_and_one_it_broke_on_is_spent(tmp_path,
                                                                     monkeypatch) -> None:
    """Mutation seen red: a line the hub broke on left free -- the exemplar's
    fire was called again on the one approval."""
    given = {"cue": CUE, "family": {"page": {"show": "act two"}}}
    line = f"call family_fire {json.dumps(given)}"
    with moody(tmp_path, monkeypatch, ["refuse", "break", "fire"]) as (running, url, called):
        act = an_act(tmp_path / "queue.db", f"{line}\n{line}")
        refused = fire(url, act, given)
        broke = fire(url, act, given)
        fired = fire(url, act, given)
        after = fire(url, act, given)

        assert "(422)" in refused["error"] and "spent" not in refused["error"]
        assert "(500)" in broke["error"] and "line is spent" in broke["error"]
        assert fired["status"] == "fired" and after["status"] == "asked"
        assert len(called) == 3 and len(running.snapshot()["last"]) == 1
