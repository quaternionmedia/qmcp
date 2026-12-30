"""The instruction an answer on the human queue names, recorded with that answer as its consent.

A question may say what each of its options starts, in its context under
`instructions`: the option, and for it the instruction's `text` and, where the
asker knows it, the `project`. An answer that names a person and gives such an
option records that instruction, as `POST /v1/instructions` would, and the row
says which request was answered, with what, and by whom. Recording runs
nothing.

Acting on such a row asks nobody again: the answer is the consent
(`qmcp.instructions.act`). One answer is the consent to one act, and the act
reads the answer back from the queue before it runs anything.

`docs/human_in_loop.md`, *An answer that names work*, shows the shapes.

What this cannot do: tell that the person who answered read the instruction
the option stands for, which a window shows or does not; choose the runtime
or the clone, which are the acting machine's; or start anything.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any

from qmcp.db.models import Instruction, InstructionSource, InstructionStatus
from qmcp.instructions import resolve

ENDED = frozenset({InstructionStatus.DONE, InstructionStatus.FAILED,
                   InstructionStatus.REFUSED, InstructionStatus.UNANSWERED})
"""The states an instruction ends in. A row in one changes only when it is acted on again."""

WAITING = frozenset({InstructionStatus.RECORDED, InstructionStatus.UNRESOLVED})
"""The states in which an answer still stands as the consent to an act."""

TEXT = 4000
"""The most characters of an instruction a question may name for one option."""

SAID = 300
"""Characters of an outcome's first line an answered request shows."""


def named(context: Any, option: Any) -> dict[str, Any] | None:
    """The instruction `option` starts, as a question's context names it, or None."""
    every = context.get("instructions") if isinstance(context, dict) else None
    found = every.get(option) if isinstance(every, dict) and isinstance(option, str) else None
    text = found.get("text") if isinstance(found, dict) else None
    if not isinstance(text, str) or not text.strip() or len(text) > TEXT:
        return None
    project = found.get("project")
    return {"text": text.strip(),
            "project": project.strip() if isinstance(project, str) and project.strip() else None}


def record(request: Any, answer: str, by: str | None, names: Iterable[str],
           now: datetime) -> Instruction | None:
    """The row an answer records, or None when it names no instruction or no person.

    `request` is the answered request, `answer` the option given and `by` who
    gave it. A consent names a person, so an answer that names nobody records
    nothing.
    """
    found = named(request.context, answer)
    if found is None or not (by or "").strip():
        return None
    resolved = resolve(found["text"], names, project=found["project"])
    return Instruction(
        text=found["text"], project=resolved.project, source=InstructionSource.QUEUE,
        status=resolved.status, created_at=now, updated_at=now, consent_request_id=request.id,
        detail={**resolved.detail(),
                "consent": {"request_id": request.id, "answer": answer, "by": by.strip(),
                            "at": now.isoformat()}})


def consent(row: Instruction) -> dict[str, Any] | None:
    """The answer a row was recorded with, while it stands as the consent to an act.

    None once the row has been acted on: acting again asks, as any act does.
    """
    given = (row.detail or {}).get("consent")
    if row.source != InstructionSource.QUEUE or not isinstance(given, dict):
        return None
    if row.status not in WAITING or not given.get("request_id") or not given.get("answer"):
        return None
    return given


def said(row: Instruction) -> dict[str, Any]:
    """An instruction as its answered request shows it: where it is, whether it
    has ended, and the first line of what it came to."""
    lines = [line.strip() for line in (row.outcome_text or "").splitlines() if line.strip()]
    return {"id": row.id, "status": row.status.value, "ended": row.status in ENDED,
            "said": lines[0][:SAID] if lines else None, "project": row.project}


__all__ = ["ENDED", "SAID", "TEXT", "WAITING", "consent", "named", "record", "said"]
