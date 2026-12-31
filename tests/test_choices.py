"""The model chosen for each app: what a choice refuses, what stands, and what an
act does with it.

The model service is an `httpx.MockTransport`, the queue is the in-memory one of
`tests/test_instructions_act.py`, and every row is in a database made for the test.
"""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

import qmcp.cli as cli
from qmcp import choices, licences
from qmcp.agentframework.models import Models
from qmcp.agentframework.models.enums import ModelProvider
from qmcp.choices import NotChosen, board, chosen_for, prepare, standing, standing_in, withdrawal
from qmcp.db.models import Instruction, InstructionSource, InstructionStatus, ModelChoice
from qmcp.instructions import act as act_module
from qmcp.instructions.act import act, rows_at
from qmcp.integrations.agents.adapters import ollama
from qmcp.localmodel import MODEL, MODEL_DIGEST, MODEL_LICENSE
from qmcp.spend import Budget
from qmcp.topology_designs import sessions_at
from tests.test_instructions_act import _Queue

NAMES = ("qmcp", "apothecary", "rad")
A, B = "a" * 64, "b" * 64
PAGE = "https://example.org/model"


def _prepare(project="apothecary", model="small:4b", **given):
    given = {"spdx": "Apache-2.0", "page": PAGE, "reason": "not measured yet",
             "names": NAMES, "served": {"small:4b": {"digest": A}}, **given}
    return prepare(project, model, **given)


def _service(served, said="It has three parts."):
    """A model service listing `served` (name -> digest), and what it was asked."""
    asked: list[dict] = []

    def answer(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": name, "digest": digest} for name, digest in served.items()]})
        asked.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": said}})
    return httpx.Client(transport=httpx.MockTransport(answer)), asked


# --- the licence -------------------------------------------------------------------


@pytest.mark.parametrize("identifier", ["Apache-2.0", "MIT"])
def test_an_open_licence_is_admitted(identifier):
    assert licences.refusal(identifier) is None


@pytest.mark.parametrize("identifier", [None, "", "  ", "llama3.1", "other", "apache-2.0",
                                        "BUSL-1.1", "GPL-3.0"])
def test_any_other_licence_is_refused_with_a_reason(identifier):
    """An absent, unknown, misspelt, source-available or deprecated identifier.

    Mutation: return None for an identifier that is not listed and this fails."""
    assert licences.refusal(identifier)


def test_the_list_is_what_the_generator_makes_and_an_empty_one_is_an_error():
    """Mutation: drop the deprecated test in `generate` and this fails."""
    def entry(name, osi=False, fsf=False, old=False):
        return {"licenseId": name, "isOsiApproved": osi, "isFsfLibre": fsf,
                "isDeprecatedLicenseId": old}

    document = {"licenseListVersion": "1", "releaseDate": "2026-01-01T00:00:00Z", "licenses": [
        entry("Osi", osi=True), entry("Fsf", fsf=True), entry("Old", osi=True, old=True),
        entry("Neither")]}
    assert licences.generate(document)["admitted"] == ["Fsf", "Osi"]
    with pytest.raises(ValueError):
        licences.generate({**document, "licenses": [entry("Neither")]})


def test_every_local_model_qmcp_names_states_an_admitted_licence():
    """Mutation: take the licence off the registry's local entry and this fails."""
    local = Models.by_provider(ModelProvider.OLLAMA)
    assert local
    for config in local:
        assert licences.refusal(config.license) is None, config.model_id
    assert licences.refusal(MODEL_LICENSE) is None


# --- what a choice refuses -----------------------------------------------------------


def test_a_choice_takes_the_digest_the_service_states():
    row = _prepare()
    assert (row.project, row.family, row.model, row.digest) == (
        "apothecary", "small", "small:4b", A)


@pytest.mark.parametrize(("given", "said"), [
    ({"project": "nowhere"}, "roster"),
    ({"model": "small"}, "size"),
    ({"model": "big:cloud"}, "hosted"),
    ({"model": "big:480b-cloud"}, "hosted"),
    ({"served": {"small:4b": {"digest": A, "remote_host": "https://example.org"}}}, "hosted"),
    ({"spdx": "llama3.1"}, "admitted"),
    ({"spdx": None}, "no licence"),
    ({"page": "the model card"}, "page"),
    ({"reason": " "}, "rests on"),
    ({"digest": "abc"}, "64"),
    ({"digest": B}, "not at"),
    ({"served": {}}, "not served"),
    ({"served": None}, "not served"),
])
def test_a_choice_that_cannot_stand_is_refused_and_says_why(given, said):
    """Mutation: remove any one check in `prepare` and its case fails."""
    with pytest.raises(NotChosen, match=said):
        _prepare(**given)


def test_a_model_not_served_here_can_be_chosen_by_its_digest():
    assert _prepare(served=None, digest=B).digest == B


# --- what stands ---------------------------------------------------------------------


def _numbered(*rows):
    for number, row in enumerate(rows, start=1):
        row.id = number
    return list(rows)


def test_the_newest_row_stands_and_a_withdrawal_returns_the_app_to_undecided():
    """Mutation: ignore `withdrawn` in `standing` and this fails."""
    first, second = _prepare(), _prepare(served={"small:4b": {"digest": B}})
    rows = _numbered(first, second)
    assert standing(reversed(rows))["apothecary"].digest == B
    rows = _numbered(first, second, withdrawal("apothecary", "it was slow", second))
    assert standing(rows) == {}
    with pytest.raises(NotChosen, match="no choice"):
        withdrawal("rad", "why", None)


def test_the_board_lists_every_app_and_counts_every_run():
    """Mutation: skip undecided apps, or runs that name no model, and this fails."""
    def ran(outcome, runtime="local"):
        return Instruction(text="x", project="apothecary", source=InstructionSource.TYPED,
                           runtime=runtime, detail={"outcome": outcome})

    never = Instruction(text="x", project="apothecary", source=InstructionSource.TYPED)
    shown = board(NAMES, _numbered(_prepare()),
                  [ran({"model": "small:4b"}), ran({"model": "small:4b"}),
                   ran({}, "scripted"), never])
    assert [(row["project"], row["state"]) for row in shown] == [
        ("qmcp", "undecided"), ("apothecary", "chosen"), ("rad", "undecided")]
    assert shown[1]["uses"] == {"small:4b": 2, "[scripted]": 1}


def test_a_choice_for_an_app_the_roster_lost_is_still_shown():
    (row,) = board((), _numbered(_prepare()), [])
    assert row["project"] == "apothecary" and row["rostered"] is False


# --- the act ---------------------------------------------------------------------------


def _inbox(tmp_path, *made):
    rows = rows_at(tmp_path / "inbox.db")
    with rows() as session:
        session.add(Instruction(id="row-1", text="Which parts are there?", project="apothecary",
                                source=InstructionSource.TYPED,
                                status=InstructionStatus.RECORDED))
        for row in made:
            session.add(row)
        session.commit()
    return rows


def _act(rows, tmp_path, client, answer="approve"):
    queue = _Queue({"instruction-row-1": answer})
    return queue, act("row-1", ollama.Runtime(client=client, offered=()), Budget(authorised=1),
                      client=queue, cwd=tmp_path, rows=rows, sleep=queue.settle,
                      clock=queue.clock)


def test_an_act_runs_on_the_chosen_model_and_the_consent_names_it(tmp_path):
    """Mutation: leave the runtime as it was handed in and this fails."""
    rows = _inbox(tmp_path, _prepare())
    client, asked = _service({"small:4b": A, MODEL: MODEL_DIGEST})

    queue, done = _act(rows, tmp_path, client)

    assert done.status == "done"
    assert {request["model"] for request in asked} == {"small:4b"}
    assert "small:4b" in queue.requests["instruction-row-1"]["prompt"]
    with rows() as session:
        outcome = session.get(Instruction, "row-1").detail["outcome"]
    assert (outcome["model"], outcome["digest"]) == ("small:4b", A)


def test_an_undecided_app_runs_on_the_pinned_model(tmp_path):
    client, asked = _service({MODEL: MODEL_DIGEST})
    queue, done = _act(_inbox(tmp_path), tmp_path, client)
    assert done.status == "done" and {r["model"] for r in asked} == {MODEL}
    assert "chosen for" not in queue.requests["instruction-row-1"]["prompt"]


def test_a_model_chosen_for_another_app_stands_in_where_the_pinned_one_is_not_here(tmp_path):
    """Mutation: run on the pinned model all the same, and the run fails after a
    person has been asked; or leave out whose it is, and the consent misleads."""
    rows = _inbox(tmp_path, _prepare(project="rad"))
    client, asked = _service({"small:4b": A})

    queue, done = _act(rows, tmp_path, client)

    assert done.status == "done" and {r["model"] for r in asked} == {"small:4b"}
    asked_for = queue.requests["instruction-row-1"]
    assert "small:4b, chosen for rad and standing in" in asked_for["prompt"]
    assert "small:4b, chosen for rad and standing in" in asked_for["context"]["spoken"]
    with rows() as session:
        assert session.get(Instruction, "row-1").detail["model"] == {
            "name": "small:4b", "chosen_for": "rad"}


def test_nothing_is_asked_where_no_model_is_ready(tmp_path):
    """Another app's at another digest does not stand in."""
    rows = _inbox(tmp_path, _prepare(project="rad"))
    client, asked = _service({"small:4b": B})
    queue, done = _act(rows, tmp_path, client)
    assert queue.requests == {} and asked == []
    assert done.status == "recorded" and MODEL in done.why


def test_the_model_most_apps_have_stands_in_first_and_a_withdrawn_one_never(tmp_path):
    rows = _inbox(tmp_path)
    with rows() as session:
        for project, model, digest, gone in (("a", "one:1b", A, False), ("b", "one:1b", A, False),
                                             ("c", "two:1b", B, False), ("d", "three:1b", B, True)):
            session.add(ModelChoice(project=project, family=model, model=model, digest=digest,
                                    spdx="MIT", license_page="https://x", reason="r",
                                    withdrawn=gone))
        session.commit()
    assert [c.model for c in standing_in(rows)] == ["one:1b", "two:1b"]


@pytest.mark.parametrize("served", [{}, {"small:4b": B}])
def test_a_chosen_model_the_service_does_not_hold_asks_nobody_and_runs_nothing(tmp_path, served):
    """Not served, and served under the name at another digest.

    Mutation: ask before reading `ready` and this fails."""
    rows = _inbox(tmp_path, _prepare())
    client, asked = _service(served)

    queue, done = _act(rows, tmp_path, client)

    assert queue.requests == {} and asked == []
    assert done.status == "recorded" and "small:4b" in done.why


def test_a_database_with_no_table_for_choices_has_none(tmp_path):
    """An inbox no server has opened since the table was added still acts."""
    rows = _inbox(tmp_path)
    with rows() as session:
        ModelChoice.__table__.drop(session.connection())
        session.commit()
    assert chosen_for(rows, "apothecary") is None


# --- the commands and the routes ----------------------------------------------------------


@pytest.fixture
def commands(tmp_path, monkeypatch):
    rows = _inbox(tmp_path)
    monkeypatch.setattr(act_module, "configured_rows", lambda: rows)
    monkeypatch.setattr("qmcp.instructions.roster_names", lambda: NAMES)
    monkeypatch.setattr(ollama.Runtime, "listed", lambda self: {"small:4b": {"digest": A}})

    def run(*argv):
        return CliRunner().invoke(cli.cli, ["localmodel", *argv])
    run.rows = rows
    return run


CHOOSE = ("choose", "apothecary", "small:4b", "--license-page", PAGE, "--reason", "not measured")


def test_a_choice_is_made_shown_and_withdrawn_by_command(commands):
    with commands.rows() as session:
        ModelChoice.__table__.drop(session.connection())
        session.commit()
    assert "undecided" in commands("choices").output

    made = commands(*CHOOSE, "--license", "Apache-2.0")
    assert made.exit_code == 0, made.output
    (row,) = [r for r in json.loads(commands("choices", "--json").output)
              if r["project"] == "apothecary"]
    assert row["choice"]["model"] == "small:4b" and row["choice"]["license"] == "Apache-2.0"

    assert commands("withdraw", "apothecary", "--reason", "slow").exit_code == 0
    shown = commands("choices", "--app", "apothecary").output
    assert "undecided" in shown and "withdrew small:4b: slow" in shown


def test_a_refused_choice_writes_nothing(commands):
    """Mutation: write the row before `prepare` answers and this fails."""
    refused = commands(*CHOOSE, "--license", "llama3.1")
    assert refused.exit_code != 0 and "Nothing was written" in refused.output
    assert chosen_for(commands.rows, "apothecary") is None


def test_the_board_is_read_over_http_and_no_route_writes_it(tmp_path):
    rows = _inbox(tmp_path, _prepare())
    app = FastAPI()
    choices.register(app, names=lambda: NAMES, sessions=sessions_at(tmp_path / "inbox.db"))
    client = TestClient(app)

    listed = client.get("/v1/model-choices").json()
    assert listed["count"] == 3 and listed["apps"][0]["state"] == "undecided"
    one = client.get("/v1/model-choices/apothecary").json()
    assert one["choice"]["digest"] == A and len(one["history"]) == 1
    assert client.get("/v1/model-choices/nowhere").status_code == 404
    for method in (client.post, client.put, client.delete):
        assert method("/v1/model-choices/apothecary").status_code == 405
    assert chosen_for(rows, "apothecary") is not None


def test_the_server_serves_the_board_on_loopback(client):
    assert client.get("/v1/model-choices").status_code == 200
