"""An answer that names work records its instruction, with the answer as the consent.

The routes run on the test server over a database made for the test. The act
on such a row is driven as `test_instructions_act.py` drives any act: an
in-memory queue with the client's surface, an inbox file, the scripted runtime.

Each test names the mutation it was seen to fail under.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace

from qmcp.db.models import Instruction, InstructionSource, InstructionStatus
from qmcp.instructions import answered
from qmcp.integrations.agents.scripted import ScriptedRuntime

from .test_instructions_act import PROJECT, _act, _Queue, clone, inbox  # noqa: F401 -- fixtures

REVIEW = "Review pull request https://host.invalid/org/qmcp/pull/1: say what stands in the way."
MERGE = "Merge pull request https://host.invalid/org/qmcp/pull/1 where the rules allow."
NAMED = {"review": {"text": REVIEW, "project": PROJECT}, "merge": {"text": f"  {MERGE}  "}}
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


# --- what a question names -------------------------------------------------------------


def test_an_option_names_the_instruction_its_context_gives_and_nothing_else_does():
    """Mutations: take a blank text as an instruction; take text of any
    length; keep a blank project as a project."""
    context = {"instructions": NAMED}
    assert answered.named(context, "review") == {"text": REVIEW, "project": PROJECT}
    assert answered.named(context, "merge") == {"text": MERGE, "project": None}
    for none in ("later", "", None, 7):
        assert answered.named(context, none) is None
    for shape in (None, {}, {"instructions": None}, {"instructions": ["review"]},
                  {"instructions": {"review": REVIEW}}, {"instructions": {"review": {"text": "   "}}},
                  {"instructions": {"review": {"text": 7}}},
                  {"instructions": {"review": {"text": "x" * (answered.TEXT + 1)}}}):
        assert answered.named(shape, "review") is None, shape
    assert answered.named({"instructions": {"review": {"text": "x" * answered.TEXT, "project": "  "}}},
                          "review") == {"text": "x" * answered.TEXT, "project": None}


def test_the_row_an_answer_records_says_which_request_what_answer_and_who():
    """Mutations: record for an answer that names nobody; leave the request
    off the row; record under another source."""
    request = SimpleNamespace(id="question-1", context={"instructions": NAMED})
    row = answered.record(request, "review", " Pat Example ", ["qmcp", "dossier"], NOW)
    assert (row.text, row.project, row.source, row.status) == (
        REVIEW, PROJECT, InstructionSource.QUEUE, InstructionStatus.RECORDED)
    assert row.consent_request_id == "question-1"
    assert row.detail["consent"] == {"request_id": "question-1", "answer": "review",
                                     "by": "Pat Example", "at": NOW.isoformat()}
    assert row.detail["rule"] == "stated"
    for nobody in (None, "", "   "):
        assert answered.record(request, "review", nobody, [], NOW) is None
    assert answered.record(request, "later", "Pat Example", [], NOW) is None
    # No project stated: read from the text against the roster, as a typed one is.
    read = answered.record(request, "merge", "Pat Example", ["qmcp", "dossier"], NOW)
    assert (read.project, read.status) == ("qmcp", InstructionStatus.RECORDED)
    unknown = answered.record(request, "merge", "Pat Example", ["dossier"], NOW)
    assert (unknown.project, unknown.status) == (None, InstructionStatus.UNRESOLVED)


def test_an_answer_is_the_consent_to_one_act_of_a_row_it_recorded():
    """Mutations: let the consent stand after the row was acted on; take a
    row of another source that carries the same words."""
    request = SimpleNamespace(id="question-1", context={"instructions": NAMED})
    row = answered.record(request, "review", "Pat Example", [], NOW)
    assert answered.consent(row)["answer"] == "review"
    for acted in (InstructionStatus.ASKING, InstructionStatus.CONSENTED, InstructionStatus.ACTING,
                  InstructionStatus.DONE, InstructionStatus.FAILED, InstructionStatus.REFUSED):
        row.status = acted
        assert answered.consent(row) is None, acted
    row.status = InstructionStatus.UNRESOLVED
    assert answered.consent(row) is not None
    typed = Instruction(text=REVIEW, project=PROJECT, source=InstructionSource.TYPED,
                        detail={"consent": dict(row.detail["consent"])})
    assert answered.consent(typed) is None
    whole = dict(row.detail["consent"])
    for missing in ("request_id", "answer"):
        row.detail = {"consent": {**whole, missing: ""}}
        assert answered.consent(row) is None, missing
    row.detail = {"consent": whole}
    assert answered.consent(row) == whole


def test_an_instruction_is_shown_with_whether_it_ended_and_the_first_line_it_said():
    """Mutations: call an instruction that is running ended; show the whole
    outcome; show an outcome's blank first line."""
    row = Instruction(text=REVIEW, project=PROJECT, source=InstructionSource.QUEUE)
    assert answered.said(row) == {"id": row.id, "status": "recorded", "ended": False,
                                  "said": None, "project": PROJECT}
    for status, ended in ((InstructionStatus.ACTING, False), (InstructionStatus.ASKING, False),
                          (InstructionStatus.CONSENTED, False), (InstructionStatus.DONE, True),
                          (InstructionStatus.FAILED, True), (InstructionStatus.REFUSED, True),
                          (InstructionStatus.UNANSWERED, True)):
        row.status = status
        assert answered.said(row)["ended"] is ended, status
    row.outcome_text = "\n  Nothing stands in the way.  \nThe rest.\n"
    assert answered.said(row)["said"] == "Nothing stands in the way."
    row.outcome_text = "x" * 1000
    assert len(answered.said(row)["said"]) == answered.SAID


# --- the routes -------------------------------------------------------------------------


def ask(client, ident: str, named: dict | None = None) -> None:
    context = {"instructions": named} if named is not None else {}
    answer = client.post("/v1/human/requests", json={
        "id": ident, "request_type": "approval", "prompt": f"What is done with {ident}?",
        "options": ["merge", "review", "later"], "context": context, "timeout_seconds": 3600})
    assert answer.status_code == 201, answer.text


def rows() -> list[Instruction]:
    from sqlmodel import select

    from qmcp.db import get_session

    async def read() -> list[Instruction]:
        async with get_session() as session:
            return list((await session.execute(select(Instruction))).scalars().all())

    return asyncio.run(read())


def test_answering_with_an_option_that_names_work_records_it_and_runs_nothing(client):
    """Mutations: record nothing; record the instruction of another option;
    leave the instruction off what the answer returns."""
    ask(client, "q-1", NAMED)
    given = client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "review", "responded_by": "Pat Example"})
    assert given.status_code == 201, given.text
    recorded = rows()
    assert [(r.text, r.project, r.source, r.status, r.consent_request_id) for r in recorded] == [
        (REVIEW, PROJECT, InstructionSource.QUEUE, InstructionStatus.RECORDED, "q-1")]
    assert given.json()["instruction_id"] == recorded[0].id
    assert recorded[0].detail["consent"]["by"] == "Pat Example"
    assert (recorded[0].runtime, recorded[0].acted_at, recorded[0].outcome_text) == (None, None, None)


def test_an_answer_that_names_no_work_or_nobody_records_nothing(client):
    """Mutations: record for `later`; record for an answer nobody is named
    on; record for a request that names no instructions."""
    ask(client, "q-1", NAMED)
    ask(client, "q-2", NAMED)
    ask(client, "q-3")
    for ident, body in (("q-1", {"response": "later", "responded_by": "Pat Example"}),
                        ("q-2", {"response": "review"}),
                        ("q-3", {"response": "review", "responded_by": "Pat Example"})):
        given = client.post("/v1/human/responses", json={"request_id": ident, **body})
        assert given.status_code == 201, given.text
        assert given.json()["instruction_id"] is None, ident
        assert client.get(f"/v1/human/requests/{ident}").json()["instruction"] is None
    assert rows() == []


def test_a_refused_answer_records_nothing(client):
    """Mutation: record before the answer is checked -- a second answer, or
    one outside the options, leaves an instruction behind."""
    ask(client, "q-1", NAMED)
    assert client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "ship", "responded_by": "Pat Example"}).status_code == 400
    assert rows() == []
    first = client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "merge", "responded_by": "Pat Example"})
    assert first.status_code == 201
    assert client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "review", "responded_by": "Pat Example"}).status_code == 409
    assert [r.text for r in rows()] == [MERGE]


def test_an_answered_request_shows_the_instruction_its_answer_started(client):
    """Mutations: leave the instruction off the request; show another
    request's instruction."""
    ask(client, "q-1", NAMED)
    ask(client, "q-2", NAMED)
    started = client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "review", "responded_by": "Pat Example"}).json()["instruction_id"]
    found = client.get("/v1/human/requests/q-1").json()
    assert found["instruction"] == {"id": started, "status": "recorded", "ended": False,
                                    "said": None, "project": PROJECT}
    assert found["response"]["response"] == "review"
    assert client.get("/v1/human/requests/q-2").json()["instruction"] is None
    later = client.post("/v1/human/responses", json={
        "request_id": "q-2", "response": "merge", "responded_by": "Pat Example"}).json()["instruction_id"]
    assert later != started
    # Each request shows its own, whichever was recorded last.
    assert client.get("/v1/human/requests/q-1").json()["instruction"]["id"] == started
    assert client.get("/v1/human/requests/q-2").json()["instruction"]["id"] == later


# --- the act on a consent already given --------------------------------------------------


def answered_row(inbox, queue, answer: str = "review", held: str | None = "review",  # noqa: F811
                 text: str = REVIEW, request_id: str = "question-1") -> str:
    """A question that names work on the queue, and the row its answer recorded."""
    context = {"instructions": {"review": {"text": text, "project": PROJECT},
                                "merge": {"text": MERGE, "project": PROJECT}}}
    queue.requests[request_id] = {"id": request_id, "prompt": "What is done with it?",
                                  "options": ["merge", "review", "later"], "context": context,
                                  "timeout_seconds": 3600, "request_type": "approval"}
    if held is not None:
        queue.responses[request_id] = held
    row = answered.record(SimpleNamespace(id=request_id, context={"instructions": {
        "review": {"text": REVIEW, "project": PROJECT}, "merge": {"text": MERGE, "project": PROJECT}}}),
        answer, "Pat Example", [], NOW)
    with inbox() as session:
        session.add(row)
        session.commit()
        return row.id


def test_an_instruction_an_answer_recorded_runs_without_asking_again(inbox, clone):  # noqa: F811
    """Mutations: ask again -- a second request is on the queue; run without
    reading the answer back -- red on the three tests below."""
    queue = _Queue()
    instruction_id = answered_row(inbox, queue)
    done, runtime = _act(inbox, instruction_id, queue, cwd=clone)

    assert done.status == "done" and done.ran
    assert done.stages == ("instruction", "clone", "budget", "answer", "run", "record")
    assert list(queue.requests) == ["question-1"]
    assert (done.request_id, done.answer) == ("question-1", "review")
    assert [brief.instruction for brief in runtime.briefs] == [REVIEW]
    row = inbox.read(instruction_id)
    assert (row.status, row.runtime, row.cwd, row.outcome_text) == (
        InstructionStatus.DONE, "scripted", str(clone), "pinned")
    assert row.consent_request_id == "question-1"
    assert row.detail["consent"]["by"] == "Pat Example" and row.detail["clone"]["cwd"] == str(clone)
    assert row.declared["made"] == 1
    assert queue.reads_while_pending == 0


def test_a_zero_budget_on_an_answered_instruction_declares_and_stops(inbox, clone):  # noqa: F811
    """Mutation: run on the answer whatever the budget."""
    queue = _Queue()
    instruction_id = answered_row(inbox, queue)
    done, runtime = _act(inbox, instruction_id, queue, budget=0, cwd=clone)

    assert not done.ran and runtime.briefs == []
    assert done.stages == ("instruction", "clone", "budget")
    assert "the consent its answer gave" in done.why
    assert inbox.read(instruction_id).status == InstructionStatus.RECORDED
    assert queue.reads == 0


def test_an_answer_the_queue_does_not_hold_runs_nothing(inbox, clone):  # noqa: F811
    """Mutation: take the row's word for its consent -- an answer changed,
    never given, or on no queue runs."""
    for held, said in (("merge", "the queue holds 'merge' for it"),
                       (None, "the queue holds None for it")):
        queue = _Queue()
        instruction_id = answered_row(inbox, queue, held=held)
        done, runtime = _act(inbox, instruction_id, queue, cwd=clone)
        assert not done.ran and runtime.briefs == [], held
        assert said in done.why and done.why.endswith("nothing ran")
        assert inbox.read(instruction_id).status == InstructionStatus.RECORDED
        assert list(queue.requests) == ["question-1"]

    queue = _Queue()
    instruction_id = answered_row(inbox, queue)
    done, runtime = _act(inbox, instruction_id, _Queue(), cwd=clone)
    assert not done.ran and "could not be read back" in done.why


def test_a_request_that_does_not_name_the_instruction_runs_nothing(inbox, clone):  # noqa: F811
    """Mutation: check the answer and not what it stands for -- a row
    pointed at somebody's answer to another question runs."""
    queue = _Queue()
    instruction_id = answered_row(inbox, queue, text="Review something else entirely.")
    done, runtime = _act(inbox, instruction_id, queue, cwd=clone)

    assert not done.ran and runtime.briefs == []
    assert "does not name this instruction for that answer" in done.why
    assert done.stages == ("instruction", "clone", "budget", "answer")


def test_one_answer_is_the_consent_to_one_act(inbox, clone):  # noqa: F811
    """Mutation: let the answer stand for every later act -- the second runs
    with nobody asked."""
    queue = _Queue()
    instruction_id = answered_row(inbox, queue)
    queue.script = {f"instruction-{instruction_id}": "hold"}
    first, _ = _act(inbox, instruction_id, queue, cwd=clone)
    second, runtime = _act(inbox, instruction_id, queue, cwd=clone)

    assert (first.status, second.status) == ("done", "refused")
    assert runtime.briefs == []
    assert second.request_id == f"instruction-{instruction_id}"
    assert "ask" in second.stages


def test_a_row_of_another_source_that_claims_a_consent_is_asked_as_any_other(inbox, clone):  # noqa: F811
    """Mutation: read the consent off any row -- a typed row carrying the
    words runs with nobody asked."""
    queue = _Queue()
    instruction_id = answered_row(inbox, queue)
    with inbox() as session:
        row = session.get(Instruction, instruction_id)
        row.source = InstructionSource.TYPED
        session.add(row)
        session.commit()
    queue.script = {f"instruction-{instruction_id}": "hold"}
    done, runtime = _act(inbox, instruction_id, queue, cwd=clone, runtime=ScriptedRuntime(text="ran"))

    assert done.status == "refused" and runtime.briefs == []
    assert f"instruction-{instruction_id}" in queue.requests
