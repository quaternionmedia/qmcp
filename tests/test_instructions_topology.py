"""An instruction acted on by several agents: the route starts it, the consent
stands in front of it, and the row holds each answer and where they disagree.

The agents are scripted, one answer each in order. The design service is the
real one over its own file; the human queue is `tests.test_instructions_act`'s.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import qmcp.cli as cli
from qmcp.instructions import act as act_module
from qmcp.integrations.agents import AgentOutcome, runtime_names
from qmcp.integrations.agents.topologies import CROSSCHECK, claim_of, topology_named
from tests.test_instructions_act import PROJECT, _act, _Queue, clone, inbox  # noqa: F401
from tests.test_instructions_route import (  # noqa: F401
    NAMED,
    _record,
    _roster,
    launched,
)
from tests.test_topology_voice_end_to_end import service  # noqa: F401

CLAIM = "The reader cannot write."
YES = "VERDICT: YES\nEVIDENCE: README.md | it says so"
NO = "VERDICT: NO\nEVIDENCE: README.md | it says otherwise"


class _Agents:
    """Hands out one scripted agent per call, and keeps every brief."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.briefs = []

    def __call__(self):
        return self

    def ready(self):
        return None

    def run(self, brief, on_event=None):
        self.briefs.append(brief)
        return AgentOutcome(text=self.texts[len(self.briefs) - 1], exit_code=0, spent=0,
                            detail={"model_calls": 1, "read": ["read_file(README.md)"]})


def _through(inbox, clone, name, agents, answer="approve", client=None):  # noqa: F811
    """One act of CLAIM through a topology: the row afterwards, and the consent."""
    instruction_id = inbox.record(CLAIM)
    queue = _Queue({f"instruction-{instruction_id}": answer})
    _act(inbox, instruction_id, queue, cwd=clone,
         runtime=topology_named(name, CLAIM, PROJECT, client, agents))
    return inbox.read(instruction_id), queue.requests[f"instruction-{instruction_id}"]


# --- the row ---------------------------------------------------------------------


def test_the_row_holds_each_answer_and_where_they_disagree(inbox, clone):  # noqa: F811
    """Mutation: count a response with no verdict as a no -- red on `none`."""
    agents = _Agents(YES, NO, "I would say so.")

    row, consent = _through(inbox, clone, CROSSCHECK, agents)

    outcome = row.detail["outcome"]
    assert [(a["name"], a["verdict"]) for a in outcome["answers"]] == [
        ("checker 1", "yes"), ("checker 2", "no"), ("checker 3", "none")]
    assert outcome["answers"][1]["reason"] == "README.md: it says otherwise"
    assert outcome["answers"][2]["text"] == "I would say so."
    assert outcome["disagreement"] == {
        "split": True, "yes": ["checker 1"], "no": ["checker 2"], "none": ["checker 3"]}
    assert row.runtime == CROSSCHECK and row.consent_request_id == consent["id"]
    assert row.status == "failed"  # one checker did not answer in the declared form
    for brief in agents.briefs:
        assert brief.instruction in consent["prompt"]


def test_agents_that_agree_are_not_a_split(inbox, clone):  # noqa: F811
    row, _ = _through(inbox, clone, CROSSCHECK, _Agents(NO, NO, NO))

    assert row.status == "done"
    assert row.detail["outcome"]["disagreement"] == {
        "split": False, "yes": [], "no": ["checker 1", "checker 2", "checker 3"], "none": []}


@pytest.mark.parametrize(("answer", "status"), [("hold", "refused"), (None, "unanswered")])
def test_no_agent_is_reached_without_an_approve(inbox, clone, answer, status):  # noqa: F811
    agents = _Agents(YES, YES, YES)

    row, _ = _through(inbox, clone, CROSSCHECK, agents, answer=answer)

    assert row.status == status and agents.briefs == []
    assert "outcome" not in row.detail


def test_a_saved_design_answers_by_component_and_by_the_design_composed_into_it(
        inbox, clone, service):  # noqa: F811
    """Mutation: leave a child's answers unprefixed -- red."""
    for name in ("critic", "advocate"):
        service.create_topology_component({
            "project": PROJECT, "name": name, "description": name,
            "instruction": f"You are the {name}."})
    both = [{"name": "critic"}, {"name": "advocate"}]
    service.create_topology({"project": PROJECT, "name": "votes", "description": "votes",
                             "topology_type": "crosscheck", "config": {"components": both}})
    service.create_topology({"project": PROJECT, "name": "review", "description": "review",
                             "topology_type": "pipeline",
                             "config": {"components": both[:1], "compose": ["votes"]}})

    row, consent = _through(inbox, clone, "review", _Agents("A gap.", NO, YES), client=service)

    outcome = row.detail["outcome"]
    assert row.status == "done", row.outcome_text
    assert "You are the advocate." in consent["prompt"] and CLAIM in consent["prompt"]
    assert [(a["name"], a["verdict"], a["text"]) for a in outcome["answers"]] == [
        ("critic", None, "A gap."), ("votes/critic", "no", NO), ("votes/advocate", "yes", YES)]
    assert outcome["disagreement"] == {
        "split": True, "yes": ["votes/advocate"], "no": ["votes/critic"], "none": []}


def test_a_design_with_no_verdict_asked_reports_no_disagreement(inbox, clone, service):  # noqa: F811
    service.create_topology_component({"project": PROJECT, "name": "critic",
                                       "description": "c", "instruction": "Look."})
    service.create_topology({"project": PROJECT, "name": "one", "description": "one",
                             "topology_type": "chain",
                             "config": {"components": [{"name": "critic"}]}})

    row, _ = _through(inbox, clone, "one", _Agents("Fine."), client=service)

    assert row.detail["outcome"]["disagreement"] is None
    assert row.detail["outcome"]["answers"][0]["text"] == "Fine."


class _Choosable(_Agents):
    """Agents that take a model, and say whether the service holds it."""

    def __init__(self, *texts, missing=None):
        super().__init__(*texts)
        self.missing, self.on = missing, []

    def with_model(self, model, digest):
        self.on.append((model, digest))
        return self

    def ready(self):
        return self.missing


@pytest.mark.parametrize("name", [CROSSCHECK, "votes"])
def test_every_agent_runs_on_the_model_chosen_for_the_project(
        inbox, clone, service, monkeypatch, name):  # noqa: F811
    """Mutation: drop `with_model` from the topologies -- red, the default
    model runs and the consent names none."""
    service.create_topology({"project": PROJECT, "name": "votes", "description": "v",
                             "topology_type": "crosscheck", "config": {}})
    monkeypatch.setattr(act_module, "chosen_for",
                        lambda rows, project: SimpleNamespace(model="small:1b", digest="abc",
                                                              project=project))
    held, absent = _Choosable(YES, YES, YES), _Choosable(missing="it is not served")

    row, consent = _through(inbox, clone, name, held, client=service)

    assert row.status == "done" and "model small:1b, chosen" in consent["prompt"]
    assert len(held.briefs) == 3 and set(held.on) == {("small:1b", "abc")}
    # The service does not hold it: nobody is asked.
    instruction_id, queue = inbox.record(CLAIM), _Queue()
    done, _ = _act(inbox, instruction_id, queue, cwd=clone,
                   runtime=topology_named(name, CLAIM, PROJECT, service, absent))
    assert "it is not served" in done.why and queue.requests == {} and absent.briefs == []


def test_the_claim_is_the_text_without_its_spoken_phrase():
    assert claim_of("Cross-check: the reader cannot write.") == "the reader cannot write"
    assert claim_of(f" {CLAIM} ") == CLAIM
    assert CROSSCHECK not in runtime_names()


# --- the route -------------------------------------------------------------------


def test_the_route_starts_the_command_with_the_topology(client, launched):  # noqa: F811
    """Mutation: pass `--runtime` too -- red; the command refuses the pair."""
    row = _record(client, f"Triage {NAMED}.")

    response = client.post(f"/v1/instructions/{row['id']}/act",
                           json={"topology": CROSSCHECK, "budget": 1})

    assert response.status_code == 202, response.text
    argv = launched[0].argv
    assert argv[argv.index("--topology") + 1] == CROSSCHECK and "--runtime" not in argv
    assert argv[argv.index("--budget") + 1] == "1"
    again = client.post(f"/v1/instructions/{row['id']}/act", json={"topology": CROSSCHECK})
    assert again.status_code == 409


def test_the_route_takes_a_runtime_or_a_topology_and_not_both(client, launched):  # noqa: F811
    row = _record(client, f"Triage {NAMED}.")

    for body in ({}, {"topology": ""}, {"runtime": "scripted", "topology": CROSSCHECK}):
        assert client.post(f"/v1/instructions/{row['id']}/act", json=body).status_code == 422
    assert launched == []


def test_the_route_refuses_a_design_the_project_has_not_saved(client, launched):  # noqa: F811
    """Mutation: look the name up without its project -- red, vox's design
    starts for this project's instruction."""
    saved = client.post("/v1/topologies", json={
        "project": NAMED, "name": "votes", "description": "v",
        "topology_type": "crosscheck", "config": {}})
    assert saved.status_code == 201, saved.text
    client.post("/v1/topologies", json={"project": "vox", "name": "theirs", "description": "t",
                                        "topology_type": "crosscheck", "config": {}})
    row = _record(client, f"Triage {NAMED}.")
    nowhere = _record(client, "Rotate the logs.")

    def act(which, name):
        return client.post(f"/v1/instructions/{which['id']}/act", json={"topology": name})

    assert act(row, "theirs").status_code == 404
    assert act(row, "--voice").status_code == 404
    assert act(nowhere, "votes").status_code == 422
    assert launched == []
    assert act(row, "votes").status_code == 202


# --- the command -----------------------------------------------------------------


@pytest.fixture
def command(inbox, clone, service, monkeypatch):  # noqa: F811
    """`qmcp instructions act` over this inbox, the real design service and no
    consent: a zero budget declares and stops."""
    monkeypatch.setattr(act_module, "configured_rows", lambda: inbox)
    monkeypatch.setattr("qmcp.client.MCPClient", lambda *a, **k: service)
    instruction_id = inbox.record(CLAIM)
    return lambda *argv: CliRunner().invoke(
        cli.cli, ["instructions", "act", instruction_id, "--cwd", str(clone), *argv])


def test_a_topology_stands_in_place_of_the_environments_runtime(command, monkeypatch):
    """Mutation: refuse whenever a runtime name is set -- red; the server's
    environment may carry one."""
    monkeypatch.setenv("QMCP_AGENT_RUNTIME", "scripted")

    result = command("--topology", CROSSCHECK)

    assert result.exit_code == 0, result.output
    assert "issued against 0 runs" in result.output


def test_the_command_refuses_the_pair_and_a_design_that_cannot_run(
        command, inbox, service):  # noqa: F811
    service.create_topology({"project": PROJECT, "name": "empty", "description": "e",
                             "topology_type": "chain", "config": {}})

    both = command("--topology", CROSSCHECK, "--runtime", "scripted")
    empty = command("--topology", "empty")

    assert both.exit_code == 2 and "pass one" in both.output
    assert empty.exit_code == 1 and "nothing ran" in empty.output
    assert "no components" in empty.output
