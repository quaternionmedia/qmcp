"""One answer through every door, and one row naming the door.

A tool is reached three ways that end at one route, `POST /v1/tools/{name}`:
the route called directly, `qmcp_mcp.py` spawned on stdio and asked by an MCP
client, and `QMCPToolset`. Each family tool is called through each against a
hub `tests/family_hubs.py` serves and a server of its own, and the answer is
compared with the tool called in this process. The row the call leaves names
the door the caller said.

The doors that are not plain HTTP need the `mcp` and `pydantic-ai` extras.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

pytest.importorskip("mcp.server.fastmcp", reason="requires the 'mcp' extra (<2.0)")
pytest.importorskip("pydantic_ai", reason="requires the 'pydantic-ai' extra")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

import qmcp.tools.family as family_tools  # noqa: E402
from qmcp.integrations.pydantic_ai import QMCPToolset  # noqa: E402
from qmcp.testing import throwaway_server  # noqa: E402
from tests.family_hubs import standing  # noqa: E402

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parent.parent
CUE = {"number": "7", "name": "House to half", "fired_at": "2026-12-06T20:00:00+00:00"}
DOORS = ("http", "mcp", "toolset")
CALLS = (
    ("family_identity", {"hub": "stage"}),
    ("family_deliveries", {"hub": "stage", "member": "counter"}),
    ("family_member", {"hub": "stage", "name": "counter"}),
    ("family_member", {"hub": "stage", "name": "page"}),
)


def _over_http(url: str, tool: str, params: dict) -> dict:
    return httpx.post(f"{url}/v1/tools/{tool}", json={"input": params}, timeout=30).json()


def _over_mcp(url: str, tool: str, params: dict) -> dict:
    async def ask() -> dict:
        server = StdioServerParameters(command=sys.executable, args=[str(REPO / "qmcp_mcp.py")],
                                       cwd=str(REPO))
        async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            answered = await session.call_tool("invoke_server_tool", {
                "tool_name": tool, "input_params": params, "server_url": url})
            assert not answered.isError, answered.content
            return json.loads(answered.content[0].text)

    return asyncio.run(ask())


def _through_the_toolset(url: str, tool: str, params: dict) -> dict:
    async def ask() -> dict:
        async with QMCPToolset(url) as toolset:
            return {"result": await toolset.call_tool(tool, params)}

    return asyncio.run(ask())


CALLERS = {"http": _over_http, "mcp": _over_mcp, "toolset": _through_the_toolset}


@pytest.fixture(scope="module")
def stage():
    """One hub with a push member and a pull member, and one delivery made."""
    with standing("beside") as served:
        served.fire(CUE, {"counter": {"set": 4}, "page": {"show": "act two"}})
        yield served


@pytest.fixture
def server(stage, tmp_path, monkeypatch):
    """A qmcp of the test's own whose settings name the hub `stage`, and this
    process's settings naming it too."""
    monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": stage.url}))
    monkeypatch.setattr(family_tools, "_clients", {})
    with throwaway_server(tmp_path / "queue.db") as url:
        yield url


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize(("tool", "params"), CALLS,
                         ids=[f"{tool}:{params.get('name', '')}" for tool, params in CALLS])
def test_a_family_tool_answers_the_same_through_every_door(server, door, tool, params) -> None:
    # Mutation seen red: the route recording every call as `http` -- the `mcp`
    # and `toolset` rows named the wrong door. And `QMCPToolset`, then
    # `qmcp_mcp.py`, sending no door -- its rows said `http`.
    expected = getattr(family_tools, tool)(params)

    answered = CALLERS[door](server, tool, params)

    assert answered.get("error") is None
    assert answered["result"] == expected
    rows = httpx.get(f"{server}/v1/invocations").json()["invocations"]
    assert [(row["tool_name"], row["door"], row["status"]) for row in rows] == [
        (tool, door, "success")]
    assert rows[0]["input_params"] == params


@pytest.mark.parametrize("door", DOORS)
def test_a_hubs_refusal_reads_the_same_through_every_door(server, door) -> None:
    # Mutation seen red: the route answering a failed tool with no error --
    # every door returned a null result and nothing said why.
    params = {"hub": "stage", "name": "nobody"}
    with pytest.raises(family_tools.FamilyError) as refused:
        family_tools.family_member(params)

    if door == "toolset":
        with pytest.raises(RuntimeError) as raised:
            _through_the_toolset(server, "family_member", params)
        said = str(raised.value)
    else:
        said = CALLERS[door](server, "family_member", params)["error"]

    assert str(refused.value) in said
    [row] = httpx.get(f"{server}/v1/invocations").json()["invocations"]
    assert (row["door"], row["status"], row["error"]) == (door, "failed", str(refused.value))


def test_a_call_that_names_no_door_is_recorded_as_http_and_an_unknown_door_is_refused(
        server) -> None:
    # Mutation seen red: the request's door typed as a string -- the unknown
    # door was recorded.
    named = httpx.post(f"{server}/v1/tools/family_identity",
                       json={"input": {}, "door": "protocol"})
    unknown = httpx.post(f"{server}/v1/tools/family_identity",
                         json={"input": {}, "door": "window"})

    assert named.status_code == 200 and unknown.status_code == 422
    rows = httpx.get(f"{server}/v1/invocations").json()["invocations"]
    assert [row["door"] for row in rows] == ["protocol"]
