"""A project's notes, read from the inbox: what was kept, and what is settled.

A note is an instruction nobody acted on whose text opens with `NOTE`: a
decision or a meeting note a person kept against a project. It is settled by
recording another instruction whose text is `settling(id)`. Both are rows of
the inbox, recorded through `POST /v1/instructions`, and neither is edited
afterwards, so a note and its settling each keep the time they were recorded.

`GET /v1/notes` is the reading. It writes nothing and runs nothing.

What this cannot do: tell a note from any other instruction that opens with
the same words, or undo a settling.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from pydantic import BaseModel, Field

from qmcp.db.models import Instruction

NOTE = "A note on "
SETTLES = "Settled: the note "


class Note(BaseModel):
    """One note, as `GET /v1/notes` gives it."""

    id: str = Field(..., description="The instruction that holds it")
    project: str | None = Field(..., description="The project it was kept against")
    text: str = Field(..., description="The whole text recorded, opening words included")
    kept_at: datetime = Field(..., description="When it was recorded")
    settled_at: datetime | None = Field(..., description="When its settling was recorded, if it was")


class Notes(BaseModel):
    """What `GET /v1/notes` answers."""

    notes: list[Note] = Field(..., description="Newest first")
    count: int = Field(..., description="How many are in `notes`")
    more: bool = Field(..., description="Whether the limit left older ones out")
    projects: list[str] = Field(..., description="Every project that holds a note, whatever was asked for")


def settling(note_id: str) -> str:
    """The text that settles the note `note_id` when it is recorded."""
    return f"{SETTLES}{note_id}."


def _settled(rows: Iterable[Instruction]) -> dict[str, Instruction]:
    """By note id, the first row that settles it."""
    found: dict[str, Instruction] = {}
    for row in sorted(rows, key=lambda row: row.created_at):
        if row.text.startswith(SETTLES):
            found.setdefault(row.text[len(SETTLES):].strip().rstrip("."), row)
    return found


def read(rows: Iterable[Instruction], project: str | None = None,
         limit: int = 100) -> Notes:
    """The notes among `rows`, newest first, each with when it was settled.

    `project` keeps one project's; `projects` names every project that holds a
    note whatever was asked for, so an empty list is told from a wrong name.
    """
    rows = list(rows)
    settled = _settled(rows)
    kept = sorted((row for row in rows if row.text.startswith(NOTE) and row.acted_at is None
                   and row.consent_request_id is None),
                  key=lambda row: row.created_at, reverse=True)
    mine = [row for row in kept if project is None or row.project == project]
    notes = [Note(id=row.id, project=row.project, text=row.text, kept_at=row.created_at,
                  settled_at=settled[row.id].created_at if row.id in settled else None)
             for row in mine[:limit]]
    return Notes(notes=notes, count=len(notes), more=len(mine) > limit,
                 projects=sorted({row.project for row in kept if row.project}))
