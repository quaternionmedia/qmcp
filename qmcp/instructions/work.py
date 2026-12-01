"""Acting on the instructions that answers on the human queue have named, in turn.

    uv run qmcp instructions work --runtime <name> [--budget N] [--clones PATH] [--every S] [--once]

An answer that names work records an instruction and is the consent to it
(`qmcp.instructions.answered`). This is what acts on those rows at one
machine: oldest first, one at a time, each through `qmcp.instructions.act`,
which reads the answer back from the queue before it runs anything. A person
starts it at the machine the work runs on, and its budget is the number of
runs it may make in all.

A row it could not run, for want of a clone or of a consent the queue still
holds, is left as it was and is not tried again by the same command.

What this cannot do: act on an instruction nobody consented to, which
`qmcp instructions act` asks about; choose a runtime for each instruction; or
run two at once.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlmodel import col, select

from qmcp.db.models import Instruction
from qmcp.instructions.act import RULE_SIBLING, Acted, Rows, act, configured_rows
from qmcp.instructions.answered import WAITING, consent
from qmcp.instructions.continuity import last_clone
from qmcp.integrations.agents import AgentRuntime, OnEvent
from qmcp.spend import Budget


def waiting(rows: Rows) -> list[tuple[str, str | None]]:
    """The rows an answer recorded that nobody has acted on, oldest first: the id and the project.

    `consent` decides which those are. The query's own condition narrows what
    is read to the rows nothing has been asked of, and decides nothing.
    """
    with rows() as session:
        found = session.exec(
            select(Instruction)
            .where(col(Instruction.status).in_(list(WAITING)))
            .order_by(col(Instruction.created_at))).all()
        return [(row.id, row.project) for row in found if consent(row) is not None]


def clone_named(clones: Path | None, project: str | None) -> Path | None:
    """The directory under `clones` named for the project, when there is one."""
    if clones is None or not project:
        return None
    candidate = Path(clones) / project.rsplit("/", 1)[-1]
    return candidate if candidate.is_dir() else None


def work(runtime: AgentRuntime, budget: Budget, *, client: Any, rows: Rows | None = None,
         clones: Path | None = None, once: bool = False, every: float = 5.0,
         sleep: Callable[[float], None] | None = None, looks: int | None = None,
         on_event: OnEvent | None = None,
         report: Callable[[Acted], None] | None = None) -> list[Acted]:
    """Act on each waiting row in turn until the budget is spent, and return what each act did.

    `budget` is the runs this call may make in all. `clones` holds a
    directory named for each project, used for a project whose clone the
    record does not remember. With `once` the inbox is looked at one time;
    otherwise it is looked at again every `every` seconds, and `looks` ends
    that after so many. `report` is called with each act as it ends.
    """
    rows = rows or configured_rows()
    sleep = sleep if sleep is not None else time.sleep
    tried: set[str] = set()
    acted: list[Acted] = []
    looked = 0
    while True:
        for instruction_id, project in waiting(rows):
            if instruction_id in tried:
                continue
            if budget.remaining < 1:
                return acted
            tried.add(instruction_id)
            # The clone the record remembers is the act's to read. Failing
            # that, the one named for the project.
            remembered = last_clone(rows, project, before=instruction_id)
            cwd = None if remembered is not None else clone_named(clones, project)
            done = act(instruction_id, runtime, budget, client=client, rows=rows, cwd=cwd,
                       cwd_rule=RULE_SIBLING, on_event=on_event)
            acted.append(done)
            if report is not None:
                report(done)
        looked += 1
        if once or budget.remaining < 1 or (looks is not None and looked >= looks):
            return acted
        sleep(every)


__all__ = ["clone_named", "waiting", "work"]
