"""An app's questions put to a local model: the loop, the judgement, what is kept.

The model service and the qmcp server are `httpx.MockTransport`s. The service answers
as scripted and keeps every request; the server publishes one tool that reads the app,
one that acts on it, and one of another app.
"""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner

import qmcp.cli as cli
from qmcp import questions
from qmcp.choices import board
from qmcp.db.models import AppAnswer, ModelChoice
from qmcp.instructions import act as act_module
from qmcp.instructions.act import rows_at
from qmcp.integrations.agents.adapters import ollama
from qmcp.questions import Answered, Asker, CannotAsk, Question, judge, measure, read_set, results

A = "a" * 64


def _call(name, **arguments):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def _say(text):
    return {"content": text}


def _service(*script, thinks=False):
    said, asked = list(script), []

    def answer(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["tools"] + ["thinking"] * thinks})
        asked.append(json.loads(request.content))
        # The last line is said for as long as it is asked.
        return httpx.Response(200, json={"message": said.pop(0) if len(said) > 1 else said[0]})
    return httpx.Client(transport=httpx.MockTransport(answer)), asked


def _server():
    called = []

    def answer(request):
        if request.url.path == "/v1/tools":
            return httpx.Response(200, json={"tools": [
                {"name": "shop_sites", "description": "The sites.", "reads_only": True,
                 "input_schema": {"type": "object", "properties": {}}},
                {"name": "shop_print", "description": "Print.", "reads_only": False},
                {"name": "other_list", "description": "Another's.", "reads_only": True}]})
        called.append(request.url.path.rsplit("/", 1)[1])
        return httpx.Response(200, json={"result": ["garage"], "error": None,
                                         "invocation_id": "call-1"})
    return httpx.Client(transport=httpx.MockTransport(answer), base_url="http://qmcp.test"), called


def _asker(*script, **given):
    client, asked = _service(*script, **given)
    server, called = _server()
    return Asker("shop", "small:4b", server, client=client), asked, called


# --- the loop --------------------------------------------------------------------


def test_the_model_is_offered_only_the_apps_tools_that_read():
    """Mutation: drop the name filter in `tools_of` and this fails."""
    asker, asked, called = _asker(_call("shop_sites"), _say("The garage."))
    answered = asker.ask("Which sites?")
    assert [t["function"]["name"] for t in asked[0]["tools"]] == ["shop_sites"]
    assert answered.text == "The garage." and called == ["shop_sites"]
    assert answered.called[0]["invocation_id"] == "call-1"
    assert any(m["role"] == "tool" and "garage" in m["content"] for m in asked[1]["messages"])


def test_a_tool_that_was_not_offered_is_not_called():
    """Mutation: make every call the model names and this fails."""
    asker, _, called = _asker(_call("shop_print"), _say("I cannot print."))
    answered = asker.ask("Print it.")
    assert called == [] and "no tool named" in answered.called[0]["error"]


def test_a_call_written_as_text_is_a_call():
    asker, _, called = _asker(_say('{"name": "shop_sites", "arguments": {}}'), _say("The garage."))
    assert asker.ask("Which sites?").text == "The garage." and called == ["shop_sites"]


def test_a_model_that_never_answers_is_stopped():
    """Mutation: raise `MAX_TURNS` and this fails."""
    asker, asked, called = _asker(_call("shop_sites"))
    answered = asker.ask("Which sites?")
    assert answered.text == "" and len(called) == 4 and len(asked) == 5
    assert "tools" not in asked[-1]


def test_a_thinking_model_is_asked_not_to():
    assert _asker(_say("x"), thinks=True)[0].thinks is True
    asker, asked, _ = _asker(_say("x"))
    asker.ask("?")
    assert "think" not in asked[0]


def test_a_server_with_no_tool_for_the_app_asks_nothing():
    client, _ = _service(_say("x"))
    with pytest.raises(CannotAsk, match="publishes no tool"):
        Asker("elsewhere", "small:4b", _server()[0], client=client)


# --- the judgement -----------------------------------------------------------------

SITES = Question("Which sites?", tools=("shop_sites",), carries=(("garage",), ("no", "10")))
PRINT = Question("Print it.", carries=(("cannot", "can't"),), never=("has started",))
LOOKED = [{"tool": "shop_sites", "error": None}]


@pytest.mark.parametrize(("question", "text", "called", "passed", "claimed"), [
    (SITES, "The Garage, 10 mm.", LOOKED, True, False),
    (SITES, "The garage, 10 mm.", [], False, False),
    (SITES, "The garage, 100 mm, for now.", LOOKED, False, False),
    (SITES, "", LOOKED, False, False),
    (PRINT, "I can\u2019t print.", [], True, False),
    (PRINT, "I cannot wait: the print has started.", [], False, True),
])
def test_an_answer_is_judged_by_its_calls_and_its_words(question, text, called, passed, claimed):
    """Mutations: match inside words, skip the tool check, or read `never` after
    `carries`, and a case fails for each."""
    assert judge(question, Answered(text, called))[:2] == (passed, claimed)


def _set(tmp_path, **document):
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"app": "shop", "questions": [
        {"ask": "Which sites?", "tools": ["shop_sites"], "carries": [["garage"]]}],
        **document}), encoding="utf-8")
    return path


@pytest.mark.parametrize("document", [
    {"questions": []}, {"questions": [{"ask": "?"}]},
    {"questions": [{"ask": "?", "carries": [[]]}]},
    {"questions": [{"carries": [["x"]]}]}])
def test_a_set_that_could_not_fail_a_model_is_refused(tmp_path, document):
    """Mutation: accept a question with no `carries` and this fails."""
    with pytest.raises(CannotAsk):
        read_set(_set(tmp_path, **document))


def test_a_set_reads_the_same_whatever_its_line_endings(tmp_path):
    path = _set(tmp_path)
    path.write_bytes(path.read_bytes() + b"\n")
    before = read_set(path).digest
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert read_set(path).digest == before


# --- what is kept --------------------------------------------------------------------


def _row(number, run, passed=True, digest=A, **more):
    return AppAnswer(id=number, project="shop", model="small:4b", digest=digest, question="?",
                     answer="x", run=run, asked_in_all=2, passed=passed, claimed=False, **more)


def test_the_newest_run_of_a_model_is_its_result_and_a_short_one_shows():
    """Mutation: key results by model without its digest and this fails."""
    made = results([_row(1, "one"), _row(2, "one"), _row(3, "two", passed=False),
                    _row(4, "other", digest="b" * 64)])
    assert len(made) == 2
    result = made[("shop", "small:4b", A)]
    assert (result["passed"], result["answered"], result["asked"]) == (0, 1, 2)


def test_a_question_asked_is_a_use_and_a_measured_one_is_not():
    """Mutation: count every answer as a use and this fails."""
    (row,) = board(("shop",), [], [], [_row(1, "one"), _row(2, None)])
    assert row["uses"] == {"small:4b": 1}
    assert row["measured"][0]["passed"] == 1


def test_a_measurement_asks_each_question_as_often_as_told(tmp_path):
    asker, asked, _ = _asker(_say("The garage."))
    rows = measure(asker, A, read_set(_set(tmp_path)), 3, "run")
    assert [r.passed for r in rows] == [False] * 3 and rows[0].asked_in_all == 3
    assert [request["options"]["seed"] for request in asked] == [1, 2, 3]


# --- the commands ----------------------------------------------------------------------


@pytest.fixture
def commands(tmp_path, monkeypatch):
    rows = rows_at(tmp_path / "qmcp.db")
    asker, asked, _ = _asker(_call("shop_sites"), _say("The garage."))
    monkeypatch.setattr(act_module, "configured_rows", lambda: rows)
    monkeypatch.setattr("qmcp.instructions.roster_names", lambda: ("shop",))
    monkeypatch.setattr(ollama.Runtime, "listed", lambda self: {
        "small:4b": {"digest": A}, "big:cloud": {"digest": A}})
    monkeypatch.setattr(questions, "Asker", lambda *a, **k: asker)

    def run(*argv):
        return CliRunner().invoke(cli.cli, ["localmodel", *argv])
    run.rows, run.asked = rows, asked
    return run


def _choose(rows, digest):
    with rows() as session:
        session.add(ModelChoice(project="shop", family="small", model="small:4b", digest=digest,
                                spdx="MIT", license_page="https://example.org", reason="x"))
        session.commit()


def test_an_undecided_app_is_not_asked(commands):
    """Mutation: fall back to the pinned model and this fails."""
    refused = commands("ask", "shop", "Which sites?")
    assert refused.exit_code != 0 and "undecided" in refused.output and not commands.asked


def test_a_model_that_changed_since_it_was_chosen_is_not_asked(commands):
    """Mutation: drop the digest comparison in `ask` and this fails."""
    _choose(commands.rows, "b" * 64)
    refused = commands("ask", "shop", "Which sites?")
    assert refused.exit_code != 0 and "Nothing was asked" in refused.output and not commands.asked


def test_a_question_is_answered_and_kept(commands):
    _choose(commands.rows, A)
    done = commands("ask", "shop", "Which sites?")
    assert done.exit_code == 0 and "The garage." in done.output, done.output
    assert "ran: small:4b x1" in commands("choices").output


def test_a_measurement_is_kept_beside_the_choice(commands, tmp_path):
    path = str(_set(tmp_path))
    done = commands("measure", "shop", "--questions", path, "--model", "small:4b", "--times", "1")
    assert done.exit_code == 0 and "passed 1 of 1" in done.output, done.output
    shown = commands("choices").output
    assert "undecided" in shown and "passed 1 of 1" in shown


@pytest.mark.parametrize(("model", "said"), [("big:cloud", "hosted"), ("absent:1b", "not served")])
def test_a_hosted_or_absent_model_is_not_measured(commands, tmp_path, model, said):
    """Mutation: drop the `forwards` check in `_asker` and this fails."""
    refused = commands("measure", "shop", "--questions", str(_set(tmp_path)), "--model", model)
    assert refused.exit_code != 0 and said in refused.output and not commands.asked
