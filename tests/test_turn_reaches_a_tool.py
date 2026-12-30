"""A turn reaches a tool: the scripted runtime's script of tool calls, and the
path from a turn of the Agent Host Protocol to a family tool's answer.

`ScriptedRuntime` reads `call <tool> <JSON>` lines out of its instruction and
makes each through the qmcp its brief hands over, so the whole path runs with
no model: a client starts a turn over `/v1/ahp`, the act asks consent on the
human queue, and once a person approves, the runtime reads a hub
`tests/family_hubs.py` serves through `family_identity`. The turn ends with
the tool's answer, and the call's row names the door `protocol`.

The path is driven twice: by a client written here, with the consent answered
on the queue, and by the protocol's published TypeScript client
(`tests/published_client/turn.mjs`), which answers it in the chat. The second
needs Node and the package, as `tests/test_agents_host_published_client.py`
says.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import httpx
import pytest

import qmcp.tools.family as family_tools
from qmcp.client import MCPClient
from qmcp.db.models import InstructionSource
from qmcp.instructions.act import tools_for
from qmcp.integrations.agents import Brief, ToolsAt
from qmcp.integrations.agents.adapters.ahp import ROOT, WebSocketStream
from qmcp.integrations.agents.scripted import ScriptedRuntime, ScriptError, script_of
from qmcp.testing import throwaway_server
from tests.family_hubs import standing
from tests.test_agents_host_published_client import HERE, PACKAGE, missing, refuse

SCRIPT = 'call family_identity {"hub": "stage"}'
TURN_SECONDS = 120.0


# --- the script ----------------------------------------------------------------


def test_a_script_is_the_call_lines_of_an_instruction_in_order() -> None:
    """Mutation seen red: a line read as a call when `call` only begins its
    first word -- `recall the cue` raised."""
    read = script_of('Read the stage.\n  call family_identity {"hub": "stage"}\ncall echo\n')

    assert read == [("family_identity", {"hub": "stage"}), ("echo", {})]
    assert script_of("Say what qmcp is.") == []
    assert script_of("recall the cue") == []


@pytest.mark.parametrize(("line", "why"), [
    ("call", "names a tool"),
    ("call echo {not json", "is not JSON"),
    ('call echo ["a"]', "is not a JSON object"),
])
def test_a_call_line_that_is_not_a_call_is_refused(line, why) -> None:
    with pytest.raises(ScriptError, match=why):
        script_of(line)
    outcome = ScriptedRuntime().run(Brief(instruction=line, cwd=Path(".")))
    assert outcome.exit_code == 1 and why in outcome.text


def test_an_instruction_with_no_call_is_answered_as_configured() -> None:
    outcome = ScriptedRuntime(text="as built").run(
        Brief(instruction="Say what qmcp is.", cwd=Path("."), tools=ToolsAt("http://qmcp.test")))
    assert (outcome.text, outcome.exit_code, outcome.detail) == ("as built", 0, {})


def test_a_script_handed_no_tools_fails_and_calls_nothing() -> None:
    outcome = ScriptedRuntime().run(Brief(instruction="call echo", cwd=Path(".")))
    assert outcome.exit_code == 1 and "handed no tools" in outcome.text
    assert outcome.detail == {}


def test_the_tools_an_act_hands_over_name_the_door_its_instruction_came_by() -> None:
    """Mutation seen red: every act naming `protocol` -- a spoken instruction's
    call would be recorded as a turn's. Mutation seen red: an act that no turn
    started naming `http` -- its call would read as one made of the route."""
    client = MCPClient(base_url="http://127.0.0.1:1/")
    assert tools_for(client, InstructionSource.PROTOCOL) == ToolsAt("http://127.0.0.1:1",
                                                                     "protocol")
    for source in InstructionSource:
        if source is not InstructionSource.PROTOCOL:
            assert tools_for(client, source) == ToolsAt("http://127.0.0.1:1", "act")
    assert tools_for(object(), InstructionSource.PROTOCOL) is None


@pytest.mark.integration
def test_a_script_runs_each_call_in_order_and_answers_with_the_last(tmp_path) -> None:
    """Mutation seen red: the runtime naming no door -- both rows said `http`."""
    with throwaway_server(tmp_path / "queue.db") as url:
        outcome = ScriptedRuntime().run(Brief(
            instruction='call echo {"message": "one"}\ncall echo {"message": "two"}',
            cwd=tmp_path, tools=ToolsAt(url, "protocol")))
        ScriptedRuntime().run(Brief(instruction='call echo {"message": "three"}',
                                    cwd=tmp_path, tools=ToolsAt(url, "act")))
        rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]
    assert rows.pop(0)["door"] == "act"  # the newest row is listed first

    assert outcome.exit_code == 0 and json.loads(outcome.text) == "two"
    assert outcome.spent == 0
    assert [call["tool"] for call in outcome.detail["tool_calls"]] == ["echo", "echo"]
    assert {row["id"] for row in rows} == {
        call["invocation_id"] for call in outcome.detail["tool_calls"]}
    assert [row["door"] for row in rows] == ["protocol", "protocol"]


@pytest.mark.integration
def test_a_call_that_fails_ends_the_run_with_the_tools_error(tmp_path) -> None:
    """Mutation seen red: a failed call's error dropped -- the run exited 0
    and the later call was made."""
    with throwaway_server(tmp_path / "queue.db") as url:
        outcome = ScriptedRuntime().run(Brief(
            instruction='call family_identity\ncall echo {"message": "after"}',
            cwd=tmp_path, tools=ToolsAt(url)))
        missing_tool = ScriptedRuntime().run(Brief(
            instruction="call no_such_tool", cwd=tmp_path, tools=ToolsAt(url)))
        rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]

    assert outcome.exit_code == 1 and "no family hub is configured" in outcome.text
    assert [row["tool_name"] for row in rows] == ["family_identity"]
    assert missing_tool.exit_code == 1 and "404" in missing_tool.text


# --- a turn, over the protocol ---------------------------------------------------


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """A hub, a qmcp of the test's own whose settings name it `stage`, and a
    directory for the turn to work in."""
    work = tmp_path / "work"
    work.mkdir()
    with standing("hosted") as served:
        monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": served.url}))
        monkeypatch.setattr(family_tools, "_clients", {})
        with throwaway_server(tmp_path / "queue.db") as url:
            yield served, url, work


def _a_turn(url: str, work: Path, text: str, answer: str) -> dict:
    """One turn by a client written here: the handshake, a session on the
    scripted runtime, a chat, the turn, and `answer` given on the human queue
    when the consent is asked. Returns the markdown the turn said and how it
    ended."""
    session, chat = f"ahp-session:/{uuid.uuid4()}", f"ahp-chat:/{uuid.uuid4()}"
    stream = WebSocketStream(url.replace("http://", "ws://") + "/v1/ahp")
    number = 0

    def ask(method: str, **params) -> dict:
        nonlocal number
        number += 1
        stream.send({"jsonrpc": "2.0", "id": number, "method": method, "params": params})
        while True:
            message = stream.receive(30)
            if message.get("id") == number:
                assert "error" not in message, message
                return message["result"]

    try:
        ask("initialize", channel=ROOT, protocolVersions=["1.0.0"], clientId="a-test")
        ask("createSession", channel=session, provider="scripted",
            workingDirectories=[work.as_uri()])
        ask("createChat", channel=session, chat=chat)
        ask("subscribe", channel=chat)
        stream.send({"jsonrpc": "2.0", "method": "dispatchAction", "params": {
            "channel": chat, "clientSeq": 1, "action": {
                "type": "chat/turnStarted", "turnId": "t-1",
                "startedAt": "2026-12-06T20:00:00Z",
                "message": {"text": text, "origin": {"kind": "user"}}}}})
        said: list[str] = []
        ended, answered = None, False
        deadline = time.monotonic() + TURN_SECONDS
        with MCPClient(base_url=url) as queue:
            while ended is None:
                assert time.monotonic() < deadline, f"the turn did not end: {said}"
                action = (stream.receive(30).get("params") or {}).get("action") or {}
                kind = action.get("type")
                part = action.get("part") or {}
                if kind == "chat/responsePart" and part.get("kind") == "markdown":
                    said.append(str(part.get("content", "")))
                elif kind == "chat/delta":
                    said.append(str(action.get("content", "")))
                elif kind == "chat/inputRequested" and not answered:
                    [pending] = queue.list_human_requests(status_filter="pending")
                    queue.submit_human_response(pending.id, answer, responded_by="a-test")
                    answered = True
                elif kind in ("chat/turnComplete", "chat/error"):
                    if kind == "chat/error":
                        said.append(json.dumps(part))
                    ended = kind
    finally:
        stream.close()
    return {"text": "\n".join(said), "ended": ended}


@pytest.mark.integration
def test_an_approved_turn_reads_a_hub_through_a_family_tool(stage) -> None:
    """Mutation seen red: the act handing its runtime no tools -- the turn
    ended in an error saying so, and no tool was called."""
    served, url, work = stage

    turn = _a_turn(url, work, SCRIPT, "approve")
    rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]

    assert turn["ended"] == "chat/turnComplete", turn
    expected = family_tools.family_identity({"hub": "stage"})
    assert expected["hub"] == "hosted-hub" and expected["family"] == served.family
    assert json.dumps(expected, sort_keys=True) in turn["text"]
    assert [(row["tool_name"], row["door"], row["status"]) for row in rows] == [
        ("family_identity", "protocol", "success")]
    assert rows[0]["result"] == expected


@pytest.mark.integration
def test_a_held_turn_calls_no_tool(stage) -> None:
    """Mutation seen red: the run started whatever the answer -- the tool's
    row was written."""
    _, url, work = stage

    turn = _a_turn(url, work, SCRIPT, "hold")

    assert turn["ended"] == "chat/turnComplete" and "nothing ran" in turn["text"]
    assert httpx.get(f"{url}/v1/invocations").json()["invocations"] == []


@pytest.mark.integration
def test_the_published_client_reads_a_hub_through_a_family_tool(stage) -> None:
    """The same turn from `@microsoft/agent-host-protocol`, which answers the
    consent in the chat."""
    lack = missing(shutil.which("node"), PACKAGE)
    if lack is not None:
        refuse(lack, os.environ.get("QMCP_PUBLISHED_CLIENT") == "required")
    _, url, work = stage

    done = subprocess.run(
        [shutil.which("node"), "turn.mjs", url.replace("http://", "ws://") + "/v1/ahp",
         work.as_uri(), "scripted", "approve", SCRIPT],
        cwd=HERE, capture_output=True, text=True, timeout=180)
    lines = done.stdout.strip().splitlines()
    assert lines, done.stderr
    verdict = json.loads(lines[-1])
    rows = httpx.get(f"{url}/v1/invocations").json()["invocations"]

    assert done.returncode == 0, json.dumps(verdict, indent=1) + done.stderr
    assert verdict["turn"]["state"] == "complete" and verdict["problems"] == []
    expected = family_tools.family_identity({"hub": "stage"})
    assert json.dumps(expected, sort_keys=True) in verdict["turn"]["text"]
    assert [(row["tool_name"], row["door"]) for row in rows] == [
        ("family_identity", "protocol")]
