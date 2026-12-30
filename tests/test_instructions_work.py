"""`qmcp.instructions.work`: the rows answers named are acted on in turn, within one budget.

Driven as `test_instructions_act.py` drives an act: an in-memory queue with
the client's surface, an inbox file, the scripted runtime.

Each test names the mutation it was seen to fail under.
"""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

from click.testing import CliRunner

from qmcp.db.models import Instruction, InstructionSource, InstructionStatus
from qmcp.instructions import answered
from qmcp.instructions.act import RULE_RECORD, RULE_SIBLING
from qmcp.instructions.work import clone_named, waiting, work
from qmcp.integrations.agents.scripted import ScriptedRuntime
from qmcp.spend import Budget

from .test_instructions_act import PROJECT, _Queue, clone, inbox  # noqa: F401 -- fixtures
from .test_instructions_answered import NOW

OTHER = "dossier"


def named(queue, inbox, number: int, project: str = PROJECT, held: bool = True) -> str:  # noqa: F811
    """A question about change `number`, answered `review`, and the row that answer recorded."""
    request_id = f"question-{number}"
    text = f"Review change {number} of {project}."
    context = {"instructions": {"review": {"text": text, "project": project}}}
    queue.requests[request_id] = {"id": request_id, "prompt": "What is done with it?",
                                  "options": ["review", "later"], "context": context,
                                  "timeout_seconds": 3600, "request_type": "approval"}
    if held:
        queue.responses[request_id] = "review"
    row = answered.record(SimpleNamespace(id=request_id, context=context), "review", "Pat Example",
                          [], NOW + timedelta(minutes=number))
    with inbox() as session:
        session.add(row)
        session.commit()
        return row.id


def texts(runtime) -> list[str]:
    return [brief.instruction for brief in runtime.briefs]


def never(_seconds: float) -> None:
    """The wait of a call that must end without one. A command that wrongly
    goes on looking fails here, where it would otherwise wait for ever."""
    raise AssertionError("the command went on looking")


def test_the_rows_answers_named_are_acted_on_oldest_first(inbox, clone):  # noqa: F811
    """Mutations: take the newest first; take one row and stop."""
    queue, runtime = _Queue(), ScriptedRuntime(text="read")
    second = named(queue, inbox, 2)
    first = named(queue, inbox, 1)
    done = work(runtime, Budget(authorised=5), client=queue, rows=inbox, clones=clone.parent, once=True,
                sleep=never)

    assert [d.instruction_id for d in done] == [first, second]
    assert texts(runtime) == [f"Review change 1 of {PROJECT}.", f"Review change 2 of {PROJECT}."]
    assert {inbox.read(i).status for i in (first, second)} == {InstructionStatus.DONE}
    assert waiting(inbox) == []
    assert [r for r in queue.requests if r.startswith("instruction-")] == []


def test_the_budget_is_the_runs_made_in_all_and_what_is_left_waits(inbox, clone):  # noqa: F811
    """Mutation: give each act a budget of its own -- every row runs."""
    queue, runtime = _Queue(), ScriptedRuntime(text="read")
    ids = [named(queue, inbox, n) for n in (1, 2, 3)]
    budget = Budget(authorised=2)
    done = work(runtime, budget, client=queue, rows=inbox, clones=clone.parent, sleep=never)

    assert [d.instruction_id for d in done] == ids[:2] and budget.made == 2
    assert len(runtime.briefs) == 2
    assert [i for i, _ in waiting(inbox)] == ids[2:]
    assert inbox.read(ids[2]).status == InstructionStatus.RECORDED
    assert inbox.read(ids[1]).declared["made"] == 2


def test_only_a_row_an_answer_recorded_and_nobody_acted_on_waits(inbox, clone):  # noqa: F811
    """Mutation: list a row with no standing consent -- a typed row, one
    already acted on and one the queue named with no answer are all taken,
    and the last two are asked about or run again."""
    queue = _Queue()
    typed = inbox.record("Typed, and nobody consented.")
    with inbox() as session:
        row = Instruction(text="Named by the queue, with no answer on it.", project=PROJECT,
                          source=InstructionSource.QUEUE, detail={})
        session.add(row)
        session.commit()
        bare = row.id
    ended = named(queue, inbox, 1)
    with inbox() as session:
        row = session.get(Instruction, ended)
        row.status = InstructionStatus.FAILED
        session.add(row)
        session.commit()
    fresh = named(queue, inbox, 2)

    assert waiting(inbox) == [(fresh, PROJECT)]
    runtime = ScriptedRuntime(text="read")
    work(runtime, Budget(authorised=5), client=queue, rows=inbox, clones=clone.parent, once=True,
         sleep=never)
    assert texts(runtime) == [f"Review change 2 of {PROJECT}."]
    assert {inbox.read(i).status for i in (typed, bare)} == {InstructionStatus.RECORDED}
    assert inbox.read(ended).status == InstructionStatus.FAILED
    assert [r for r in queue.requests if r.startswith("instruction-")] == []


def test_a_row_that_could_not_run_is_left_and_not_tried_again(inbox, clone, tmp_path):  # noqa: F811
    """Mutations: try a row again on every look -- the queue is read for it
    each time; stop at the first row that could not run."""
    queue, runtime = _Queue(), ScriptedRuntime(text="read")
    unheld = named(queue, inbox, 1, held=False)
    cloneless = named(queue, inbox, 2, project=OTHER)
    runs = named(queue, inbox, 3)
    waits: list[float] = []
    done = work(runtime, Budget(authorised=5), client=queue, rows=inbox, clones=clone.parent,
                every=7.0, sleep=waits.append, looks=3)

    assert [(d.instruction_id, d.ran) for d in done] == [(unheld, False), (cloneless, False), (runs, True)]
    assert "nothing ran" in done[0].why and "no clone" in done[1].why
    assert waits == [7.0, 7.0]
    assert queue.reads == 2  # the consent of the first and of the third, once each
    assert [i for i, _ in waiting(inbox)] == [unheld, cloneless]


def test_a_row_that_arrives_while_it_waits_is_acted_on_at_the_next_look(inbox, clone):  # noqa: F811
    """Mutation: look once whatever was asked -- the later row is never run."""
    queue, runtime = _Queue(), ScriptedRuntime(text="read")
    first = named(queue, inbox, 1)
    arrived: list[str] = []

    def sleep(_seconds: float) -> None:
        if not arrived:
            arrived.append(named(queue, inbox, 2))

    done = work(runtime, Budget(authorised=5), client=queue, rows=inbox, clones=clone.parent,
                sleep=sleep, looks=2)
    assert [d.instruction_id for d in done] == [first, arrived[0]]
    once = work(ScriptedRuntime(text="read"), Budget(authorised=5), client=queue, rows=inbox,
                clones=clone.parent, once=True, sleep=never)
    assert once == []


def test_the_clone_is_the_one_remembered_or_the_one_named_for_the_project(inbox, clone, tmp_path):  # noqa: F811
    """Mutations: pass the named clone whatever the record remembers; pass
    none -- a project never acted on has no clone."""
    assert clone_named(clone.parent, PROJECT) == clone
    assert clone_named(clone.parent, f"org/{PROJECT}") == clone
    assert clone_named(clone.parent, OTHER) is None
    assert clone_named(None, PROJECT) is None and clone_named(clone.parent, None) is None

    queue, runtime = _Queue(), ScriptedRuntime(text="read")
    first = named(queue, inbox, 1)
    work(runtime, Budget(authorised=1), client=queue, rows=inbox, clones=clone.parent, once=True,
         sleep=never)
    assert inbox.read(first).detail["clone"] == {"cwd": str(clone), "rule": RULE_SIBLING}

    elsewhere = tmp_path / "moved"
    elsewhere.mkdir()
    with inbox() as session:
        row = session.get(Instruction, first)
        row.cwd = str(elsewhere)
        session.add(row)
        session.commit()
    second = named(queue, inbox, 2)
    work(runtime, Budget(authorised=1), client=queue, rows=inbox, clones=clone.parent, once=True,
         sleep=never)
    assert inbox.read(second).detail["clone"] == {"cwd": str(elsewhere), "rule": RULE_RECORD}


def test_each_act_is_reported_as_it_ends(inbox, clone):  # noqa: F811
    """Mutation: report nothing -- a person watching sees no row until the command ends."""
    queue = _Queue()
    ids = [named(queue, inbox, n) for n in (1, 2)]
    seen: list[tuple[str, str]] = []
    work(ScriptedRuntime(text="read"), Budget(authorised=5), client=queue, rows=inbox,
         clones=clone.parent, once=True, sleep=never,
         report=lambda done: seen.append((done.instruction_id, done.status)))
    assert seen == [(ids[0], "done"), (ids[1], "done")]


# --- the command ------------------------------------------------------------------------


def test_the_command_lists_what_waits_on_a_zero_budget_and_runs_nothing(inbox, clone, monkeypatch):  # noqa: F811
    """Mutations: run on the default budget; leave the waiting rows unsaid."""
    from qmcp import cli
    from qmcp.instructions import act as act_module

    queue = _Queue()
    first = named(queue, inbox, 1)
    monkeypatch.setattr(act_module, "configured_rows", lambda: inbox)
    result = CliRunner().invoke(cli.cli, ["instructions", "work", "--runtime", "scripted"])

    assert result.exit_code == 0, result.output
    assert first in result.output and "1 instruction(s) wait" in result.output
    assert "--budget" in result.output
    assert inbox.read(first).status == InstructionStatus.RECORDED


def test_the_command_needs_a_runtime_and_a_known_one(inbox, monkeypatch):  # noqa: F811
    """Mutation: default the runtime -- a paid agent runs because nobody chose."""
    from qmcp import cli
    from qmcp.instructions import act as act_module

    # The test's own inbox and one look, so a command that wrongly went ahead
    # would read nothing of anybody's and end.
    monkeypatch.setattr(act_module, "configured_rows", lambda: inbox)
    monkeypatch.delenv("QMCP_AGENT_RUNTIME", raising=False)
    missing = CliRunner().invoke(cli.cli, ["instructions", "work", "--budget", "1", "--once"])
    assert missing.exit_code == 2 and "--runtime is required" in missing.output
    unknown = CliRunner().invoke(cli.cli, ["instructions", "work", "--runtime", "nobody", "--budget", "1",
                                           "--once"])
    assert unknown.exit_code == 2
