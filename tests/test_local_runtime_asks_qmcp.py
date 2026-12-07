"""The local runtime, handed qmcp's tools: what it offers the model and what a call leaves.

The model service is the scripted stand-in `test_agents_local` uses, so each
test decides what the model replies. The qmcp is a real one, started for the
test on a port of its own, and the hub it reads is hearth's coordinator on
loopback, so every tool call here is a real request and a real row.

What this cannot show: that a model asks for a tool when it should. One run
against a served model is the only evidence of that, and no test here makes one.
"""

from __future__ import annotations

import json

import httpx
import pytest

import qmcp.tools.family as family_tools
from qmcp.integrations.agents import Brief, ToolsAt
from qmcp.integrations.agents.adapters import ollama
from qmcp.testing import throwaway_server
from tests.family_hubs import standing
from tests.test_agents_local import _reads, _results, _Service

pytestmark = pytest.mark.integration


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """A hub, a qmcp of the test's own whose settings name it `stage`, and a
    directory for the run to read."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "README.md").write_text("# a show\n", encoding="utf-8")
    with standing("hosted") as served:
        monkeypatch.setenv("QMCP_FAMILY_HUBS", json.dumps({"stage": served.url}))
        monkeypatch.setattr(family_tools, "_clients", {})
        with throwaway_server(tmp_path / "queue.db") as url:
            yield served, url, work


def _rows(url: str) -> list[dict]:
    return httpx.get(f"{url}/v1/invocations").json()["invocations"]


def _brief(work, url, door="protocol"):
    return Brief(instruction="What is the stage's hub?", cwd=work, tools=ToolsAt(url, door))


def test_the_model_is_offered_the_read_tools_qmcp_publishes_and_no_other(stage) -> None:
    """Mutation seen red: every published tool offered -- the prompt named
    `family_fire` and `echo`."""
    from qmcp.tools import tool_registry

    reads = [tool.name for tool in tool_registry.list_tools() if tool.reads_only]
    writes = [tool.name for tool in tool_registry.list_tools() if not tool.reads_only]
    assert {"family_identity", "family_deliveries", "family_member"} <= set(reads)
    assert {"family_fire", "echo", "alfred_render_enqueue"} <= set(writes)
    _, url, work = stage
    service = _Service({"content": "done"}, {"content": "done"})

    outcome = ollama.Runtime(client=service.client()).run(_brief(work, url))

    system = service.requests[0]["messages"][0]["content"]
    assert system.startswith(ollama.SYSTEM + ollama.ALSO)
    for name in reads:
        assert f'"tool": "{name}"' in system
    for name in writes:
        assert f'"tool": "{name}"' not in system
    assert '{"tool": "family_member", "name": "..."}' in system
    assert '{"tool": "family_identity"}' in system and "Optional: hub, member." in system
    assert outcome.detail["offered"] == reads
    assert outcome.detail["tool_calls"] == [] and _rows(url) == []


def test_a_call_the_model_makes_of_qmcp_is_a_row_that_names_the_brief_s_door(stage) -> None:
    """Mutation seen red: the call made with no door -- the row said `http`.
    Mutation seen red: the result kept from the model -- its next request held
    nothing of the hub."""
    served, url, work = stage
    service = _Service(_reads("family_identity", hub="stage"),
                       {"content": "It is the hub of the stage."})

    outcome = ollama.Runtime(client=service.client()).run(_brief(work, url))
    rows = _rows(url)

    assert outcome.exit_code == 0 and outcome.text == "It is the hub of the stage."
    assert [(row["tool_name"], row["door"]) for row in rows] == [("family_identity", "protocol")]
    assert outcome.detail["tool_calls"] == [
        {"tool": "family_identity", "invocation_id": rows[0]["id"], "error": None}]
    assert outcome.detail["read"] == ["family_identity(stage)"]
    (result,) = _results(service.requests[1])
    assert json.loads(result.split("\n", 1)[1])["instance"] == httpx.get(
        f"{served.url}/family/identity").json()["instance"]


def test_a_field_called_name_reaches_the_tool_that_takes_one(stage) -> None:
    """Mutation seen red: `name` beside `tool` dropped as the call's own --
    qmcp refused the call for the field it requires."""
    served, url, work = stage
    member = next(iter(httpx.get(f"{served.url}/family/").json()["members"]))
    service = _Service(_reads("family_member", hub="stage", name=member),
                       {"content": "It is there."})

    outcome = ollama.Runtime(client=service.client()).run(_brief(work, url))

    (made,) = outcome.detail["tool_calls"]
    assert made["error"] is None
    (result,) = _results(service.requests[1])
    assert json.loads(result.split("\n", 1)[1])["name"] == member


def test_a_tool_of_qmcp_that_is_not_offered_is_refused_and_leaves_no_row(stage) -> None:
    """Mutation seen red: any name the three file tools do not hold sent to
    qmcp -- `family_fire` left a row and a request on the human queue."""
    _, url, work = stage
    service = _Service(_reads("family_fire", hub="stage", cue={"number": "1"}, family={}),
                       _reads("echo", message="hello"),
                       {"content": "Neither is a tool."})

    outcome = ollama.Runtime(client=service.client()).run(_brief(work, url))

    assert outcome.exit_code == 0
    refused = _results(service.requests[2])
    assert len(refused) == 2 and all("refused: there is no tool named" in r for r in refused)
    assert outcome.detail["tool_calls"] == [] and _rows(url) == []
    assert httpx.get(f"{url}/v1/human/requests").json()["requests"] == []


def test_an_error_from_qmcp_goes_back_to_the_model_and_the_run_goes_on(stage) -> None:
    """Mutation seen red: a tool's error read as its result -- the model was
    sent `null`."""
    _, url, work = stage
    service = _Service(_reads("family_identity", hub="house"),
                       {"content": "No hub is named house."})

    outcome = ollama.Runtime(client=service.client()).run(_brief(work, url))

    assert outcome.exit_code == 0 and outcome.text == "No hub is named house."
    (result,) = _results(service.requests[1])
    assert "refused: " in result and "house" in result
    (made,) = outcome.detail["tool_calls"]
    assert made["tool"] == "family_identity" and "house" in made["error"]


def test_a_qmcp_that_does_not_answer_offers_nothing_and_the_files_are_still_read(tmp_path) -> None:
    (tmp_path / "README.md").write_text("# a show\n", encoding="utf-8")
    with throwaway_server(tmp_path / "queue.db") as url:
        gone = url
    service = _Service(_reads("read_file", path="README.md"), {"content": "It is a show."})

    outcome = ollama.Runtime(client=service.client()).run(_brief(tmp_path, gone))

    assert service.requests[0]["messages"][0]["content"] == ollama.SYSTEM
    assert outcome.exit_code == 0 and outcome.text == "It is a show."
    assert outcome.detail["offered"] == [] and outcome.detail["tool_calls"] == []


def test_a_runtime_given_names_offers_the_read_tools_among_them_and_no_other(stage) -> None:
    """Mutation seen red: the names widening what is offered -- a runtime
    given `family_fire` offered it."""
    _, url, work = stage
    service = _Service({"content": "done"}, {"content": "done"})

    outcome = ollama.Runtime(client=service.client(),
                             offered=("family_member", "family_fire", "echo")).run(
        _brief(work, url))

    assert outcome.detail["offered"] == ["family_member"]
    assert "family_fire" not in service.requests[0]["messages"][0]["content"]


def test_a_runtime_that_offers_none_asks_qmcp_for_nothing(stage) -> None:
    _, url, work = stage
    service = _Service(_reads("family_identity", hub="stage"), {"content": "done"})

    outcome = ollama.Runtime(client=service.client(), offered=()).run(_brief(work, url))

    assert service.requests[0]["messages"][0]["content"] == ollama.SYSTEM
    assert "refused: there is no tool named" in _results(service.requests[1])[0]
    assert outcome.detail["offered"] == [] and _rows(url) == []
