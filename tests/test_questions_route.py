"""`/v1/questions`: a question taken over HTTP for a model that only reads.

No process is started and no model is asked: the launcher is stood in for, as
`tests/test_voice_route.py` does, and the command the route would start is run
here against the same database file, with the asker scripted as in
`tests/test_questions.py`.
"""

from __future__ import annotations

import httpx
import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select

import qmcp.cli as cli
from qmcp import questions
from qmcp.choices import NotChosen, model_to_ask
from qmcp.db.engine import session_scope
from qmcp.db.models import AppAnswer, AskedQuestion, Instruction, ModelChoice
from qmcp.instructions import act as act_module
from qmcp.instructions.act import rows_at
from qmcp.integrations.agents.adapters import ollama
from qmcp.integrations.voice.service import VoiceRuns
from qmcp.localmodel import MODEL, MODEL_DIGEST
from qmcp.questions import MAX_TURNS, Answered, CannotAsk, beyond
from qmcp.questions_service import register
from qmcp.schemas.mcp import ToolDefinition

A, B = "a" * 64, "b" * 64
OWN = {MODEL: {"digest": MODEL_DIGEST}}
SMALL = {"small:4b": {"digest": A}}


def _choice(project, model="small:4b", digest=A, **more):
    return ModelChoice(project=project, family=model.split(":")[0], model=model, digest=digest,
                       spdx="MIT", license_page="https://example.org", reason="x", **more)


# --- which model -----------------------------------------------------------------


def test_the_model_chosen_for_what_is_asked_about_answers():
    """Mutation: try qmcp's own first in `model_to_ask` -- red."""
    made = [_choice("repository"), _choice("shop", "big:7b", B)]
    assert model_to_ask("repository", made, {**OWN, **SMALL}) == ("small:4b", A, "repository")


def test_where_nobody_chose_qmcps_own_answers_and_then_one_chosen_for_another_app():
    """Mutation: return the first stand-in before the own model is tried -- red."""
    made = [_choice("shop")]
    assert model_to_ask("repository", made, {**OWN, **SMALL}) == (MODEL, MODEL_DIGEST, None)
    assert model_to_ask("repository", made, SMALL) == ("small:4b", A, "shop")


def test_a_model_is_taken_only_at_the_digest_it_was_chosen_at():
    """Mutation: compare names only in `held` -- red, three times."""
    moved = {"small:4b": {"digest": B}, MODEL: {"digest": B}}
    with pytest.raises(NotChosen, match="neither"):
        model_to_ask("repository", [_choice("shop")], moved)
    with pytest.raises(NotChosen, match="chosen for repository"):
        model_to_ask("repository", [_choice("repository")], moved)
    with pytest.raises(NotChosen, match="does not answer"):
        model_to_ask("repository", [_choice("shop")], None)


def test_a_withdrawn_choice_stands_in_for_nothing():
    made = [_choice("shop"), _choice("shop", withdrawn=True)]
    for row, number in zip(made, (1, 2), strict=True):
        row.id = number
    with pytest.raises(NotChosen):
        model_to_ask("repository", made, SMALL)


# --- the routes, over a database file the command can open ---------------------------


class _Process:
    def __init__(self, argv):
        self.argv, self.code = argv, None

    def poll(self):
        return self.code


class _Tool:
    def __init__(self, name, reads_only):
        self.name, self.reads_only = name, reads_only


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """The routes on an app of their own, the processes they started, and the
    command they would have run."""
    path = tmp_path / "qmcp.db"
    rows = rows_at(path)
    engine = create_async_engine(f"sqlite+aiosqlite:///{path.as_posix()}")
    started: list[_Process] = []

    def popen(argv, stdout, stderr, env):
        stdout.write("Nothing was answered: the service stopped.\n")
        started.append(_Process(argv))
        return started[-1]

    runs = VoiceRuns(log_dir=tmp_path, popen=popen)
    app, listed = FastAPI(), {"served": SMALL}
    register(app, runs,
             published=lambda: [ToolDefinition(name="repository_facts", description="Facts.",
                                               reads_only=True),
                                ToolDefinition(name="shop_print", description="Print.")],
             sessions=lambda: session_scope(engine), served=lambda: listed["served"],
             names=lambda: ("shop", "thing"))
    monkeypatch.setattr(act_module, "configured_rows", lambda: rows)
    monkeypatch.setattr(ollama.Runtime, "listed", lambda self: listed["served"])

    class Desk:
        client = TestClient(app)

        def choose(self, *choices):
            with rows() as session:
                session.add_all(choices)
                session.commit()

        def command(self, asker=None, fails=None):
            """Run what the route started, with a scripted asker, and end it."""
            def build(about, model, server):
                if fails:
                    raise CannotAsk(fails)
                return asker
            monkeypatch.setattr(questions, "Asker", build)
            # The command reaches the server it was started from.
            monkeypatch.setattr(httpx, "Client", lambda **given: self.client)
            done = CliRunner().invoke(cli.cli, started[-1].argv[3:])
            started[-1].code = done.exit_code
            return done

    made = Desk()
    made.started, made.runs, made.rows, made.listed = started, runs, rows, listed
    return made


READ = {"tool": "repository_facts", "invocation_id": "call-1", "error": None,
        "input": {"name": "org/thing"}}


class _Asker:
    app, model = "repository", "small:4b"

    def __init__(self, text="It is empty.", called=(READ,)):
        self.asked, self.text, self.called = [], text, list(called)

    def ask(self, question, seed=0):
        self.asked.append(question)
        return Answered(text=self.text, seconds=4.0, called=self.called)


def _ask(desk, about="repository", question="Is org/thing empty?", **more):
    return desk.client.post("/v1/questions",
                            json={"about": about, "question": question, **more})


def test_a_question_starts_the_command_and_asks_nobodys_consent(desk):
    """Mutation: start `instructions act` in the route -- red at the argv."""
    desk.choose(_choice("shop"))
    taken = _ask(desk)

    assert taken.status_code == 202, taken.text
    body = taken.json()
    assert body["state"] == "running" and body["answer"] is None
    assert body["model"] == {"name": "small:4b", "digest": A, "chosen_for": "shop"}
    (process,) = desk.started
    assert process.argv[2:6] == ["qmcp", "localmodel", "answer", body["id"]]
    assert "--base-url" in process.argv
    assert desk.runs.status()["kind"] == "question"


def test_the_answer_is_read_with_the_calls_that_made_it(desk):
    """Mutation: leave `answer_id` unwritten in `localmodel answer` -- red, the
    question reads `stopped`."""
    desk.choose(_choice("shop"))
    taken, asker = _ask(desk).json(), _Asker()

    done = desk.command(asker)

    assert done.exit_code == 0, done.output
    assert asker.asked == ["Is org/thing empty?"]
    read = desk.client.get(f"/v1/questions/{taken['id']}").json()
    assert read["state"] == "answered" and read["answer"] == "It is empty."
    assert read["seconds"] == 4.0 and read["why"] is None
    assert [(call["tool"], call["invocation_id"]) for call in read["called"]] == [
        ("repository_facts", "call-1")]
    with desk.rows() as session:
        (kept,) = session.exec(select(AppAnswer)).all()
    assert (kept.project, kept.model, kept.digest, kept.run) == ("repository", "small:4b", A, None)


def test_a_question_that_could_not_be_asked_says_why(desk):
    """Mutation: drop `ended(why=...)` from the command -- red, it reads `stopped`."""
    desk.choose(_choice("shop"))
    taken = _ask(desk).json()

    done = desk.command(fails="the model service did not answer")

    assert done.exit_code != 0
    read = desk.client.get(f"/v1/questions/{taken['id']}").json()
    assert read["state"] == "failed" and "did not answer" in read["why"]
    assert read["answer"] is None and read["output"]
    again = desk.command(_Asker())
    assert again.exit_code != 0 and "asked once" in again.output


def test_a_command_that_ended_without_a_word_reads_stopped(desk):
    desk.choose(_choice("shop"))
    taken = _ask(desk).json()
    desk.started[-1].code = 1

    read = desk.client.get(f"/v1/questions/{taken['id']}").json()
    assert read["state"] == "stopped" and "without an answer" in read["why"]


def test_a_model_that_moved_after_the_question_was_taken_is_not_asked(desk):
    """Mutation: drop the digest comparison in `localmodel answer` -- red."""
    desk.choose(_choice("shop"))
    taken, asker = _ask(desk).json(), _Asker()
    desk.listed["served"] = {"small:4b": {"digest": B}}

    done = desk.command(asker)

    assert done.exit_code != 0 and not asker.asked
    assert desk.client.get(f"/v1/questions/{taken['id']}").json()["state"] == "failed"


def test_nothing_is_started_where_no_tool_reads_what_is_asked_about(desk):
    """Mutation: drop `reads_only is True` from `reads` -- red for `shop`,
    whose one tool acts."""
    desk.choose(_choice("shop"))
    for about in ("shop", "nothing", "repo"):
        refused = _ask(desk, about=about)
        assert refused.status_code == 404, refused.text
    assert not desk.started


def test_nothing_is_started_where_no_model_can_be_asked(desk):
    """Mutation: catch `NotChosen` and start anyway -- red."""
    refused = _ask(desk)

    assert refused.status_code == 409 and "nobody has chosen" in refused.json()["detail"]
    assert not desk.started
    with desk.rows() as session:
        assert not session.exec(select(AskedQuestion)).all()


def test_one_question_at_a_time(desk):
    """Mutation: drop the `runs.running()` check -- red, a question nobody
    is asking is kept."""
    desk.choose(_choice("shop"))
    first = _ask(desk)
    second = _ask(desk, question="And its successor?")

    assert first.status_code == 202 and second.status_code == 409
    assert first.json()["id"] in second.json()["detail"]
    assert len(desk.started) == 1
    with desk.rows() as session:
        assert len(session.exec(select(AskedQuestion)).all()) == 1


@pytest.mark.parametrize("body", [{"about": "repository", "question": "  "},
                                  {"about": " ", "question": "Is it empty?"},
                                  {"question": "Is it empty?"}])
def test_a_question_that_asks_nothing_is_refused(desk, body):
    assert desk.client.post("/v1/questions", json=body).status_code == 422
    assert not desk.started


def test_a_question_nobody_took_is_not_found(desk):
    assert desk.client.get("/v1/questions/nothing").status_code == 404


# --- a question that is more than the model can answer -----------------------------


REFUSED = {**READ, "error": "no such repository"}


@pytest.mark.parametrize("answered, why", [
    (Answered(text="It is empty.", called=[READ]), None),
    (Answered(text="It is empty.", called=[REFUSED, READ]), None),
    (Answered(text="It is empty."), "without reading"),
    (Answered(text=" ", called=[READ]), "no answer"),
    (Answered(text="No such thing.", called=[REFUSED]), "refused"),
    (Answered(text="", called=[READ], stopped=True), f"after {MAX_TURNS} turns"),
])
def test_a_question_is_beyond_the_model_by_what_the_conversation_shows(answered, why):
    """Mutation: return None from `beyond` -- red for every case but the first two."""
    found = beyond(answered)
    assert (found is None) if why is None else (why in found)


def test_a_question_beyond_the_model_is_handed_on_where_that_was_asked(desk):
    """Mutation: drop `hands_on and` from the command's `ended` -- the test
    below goes red; drop the post to the hand-on route -- this one does."""
    desk.choose(_choice("shop"))
    taken = _ask(desk, question="Why was thing made?", hand_on=True).json()

    done = desk.command(_Asker(text="I think it was for a show.", called=()))

    assert done.exit_code == 0 and "Handed on as instruction" in done.output, done.output
    read = desk.client.get(f"/v1/questions/{taken['id']}").json()
    assert read["state"] == "answered" and "without reading" in read["beyond"]
    with desk.rows() as session:
        (row,) = session.exec(select(Instruction)).all()
    assert read["instruction"] == row.id
    assert (row.status, row.project, row.detail["question"]) == ("recorded", "thing", taken["id"])
    assert "Why was thing made?" in row.text and "I think it was for a show." in row.text
    assert "without reading" in row.text
    assert len(desk.started) == 1     # recorded, and nothing was started on it


def test_a_question_beyond_the_model_is_only_marked_where_nobody_asked_to_hand_it_on(desk):
    desk.choose(_choice("shop"))
    taken = _ask(desk).json()

    desk.command(_Asker(text="", called=(READ,)))

    read = desk.client.get(f"/v1/questions/{taken['id']}").json()
    assert read["beyond"] == "it gave no answer" and read["instruction"] is None
    with desk.rows() as session:
        assert not session.exec(select(Instruction)).all()


def test_a_question_that_could_not_be_asked_is_handed_on_too(desk):
    desk.choose(_choice("shop"))
    taken = _ask(desk, hand_on=True, project="shop").json()

    desk.command(fails="the model service did not answer")

    read = desk.client.get(f"/v1/questions/{taken['id']}").json()
    assert read["state"] == "failed" and read["instruction"]
    with desk.rows() as session:
        (row,) = session.exec(select(Instruction)).all()
    assert row.project == "shop" and "did not answer" in row.text


def test_a_person_hands_on_an_answered_question_once(desk):
    """Mutation: drop the `instruction_id` lookup in the route -- red, a second
    instruction is recorded."""
    desk.choose(_choice("shop"))
    taken = _ask(desk).json()
    waiting = desk.client.post(f"/v1/questions/{taken['id']}/hand-on")
    assert waiting.status_code == 409, waiting.text
    desk.command(_Asker())

    first = desk.client.post(f"/v1/questions/{taken['id']}/hand-on", json={"source": "page"})
    second = desk.client.post(f"/v1/questions/{taken['id']}/hand-on")

    assert first.status_code == 201 and second.status_code == 201, first.text
    assert first.json()["instruction"] == second.json()["instruction"]
    assert first.json()["act"] == f"/v1/instructions/{first.json()['instruction']}/act"
    assert "It called repository_facts(name='org/thing')." in first.json()["text"]
    assert "It answered: It is empty." in first.json()["text"]
    with desk.rows() as session:
        (row,) = session.exec(select(Instruction)).all()
    assert row.source == "page"
    assert desk.client.post("/v1/questions/nothing/hand-on").status_code == 404


# --- on the server ---------------------------------------------------------------------


def test_the_server_takes_a_question_about_a_repository_and_an_act_waits(client, monkeypatch):
    """The server's own tools and tracker. Mutation: register the routes with a
    tracker of their own -- red, the act is started beside the question."""
    started = []

    def popen(argv, stdout, stderr, env):
        started.append(_Process(argv))
        return started[-1]

    monkeypatch.setattr(client.app.state.voice_runs, "_popen", popen)
    monkeypatch.setattr("qmcp.questions_service._served", lambda: OWN)
    monkeypatch.setattr("qmcp.instructions.service.roster_names", lambda: ("qmcp",))

    taken = client.post("/v1/questions", json={"about": "repository",
                                               "question": "Is org/thing empty?"})
    assert taken.status_code == 202, taken.text
    assert taken.json()["model"] == {"name": MODEL, "digest": MODEL_DIGEST, "chosen_for": None}
    assert client.get("/v1/human/requests").json()["requests"] == []

    row = client.post("/v1/instructions", json={"text": "Tidy qmcp."}).json()
    act = client.post(f"/v1/instructions/{row['id']}/act", json={"runtime": "local"})
    assert act.status_code == 409 and len(started) == 1

    read = client.get(f"/v1/questions/{taken.json()['id']}")
    assert read.status_code == 200 and read.json()["state"] == "running"
