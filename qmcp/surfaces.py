"""Which attending surfaces can show each waiting question.

A surface is a place a person reads the queue and answers it: a window, a
terminal front end, a page, a session that reads the queue through a tool. A
surface attends by saying its name, the device it is on and what it shows, as
words. It goes on attending while it keeps saying so, and stops `LEASE`
seconds after it last did.

A question says what it needs shown in its context, under `needs`, as words
of the same kind. One that says nothing needs `text`.

A question fits a surface that shows everything the question needs. Every
surface it fits lists it, so a question that needs only text is on each
screen a person has open, and one that needs more is only where that can be
shown. A question that fits no attending surface says so.

Fitting says where a question can be read. It gives a question to nobody and
locks nothing: the queue takes the first answer a question is given, from
whichever surface gives it.

The words are compared and never interpreted. This module names no surface
and no kind of display.

What this cannot do: know that a person is at a surface, or that a surface
shows what it says. It keeps who attends in memory, so a restart forgets
them until they say so again. It does not tell a surface that a question now
fits it; a surface asks.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

LEASE = 30.0
"""Seconds a surface goes on attending after it last said so."""

TEXT = "text"
"""What a question needs when it says nothing."""

NAME = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")
WORD = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
WORDS = 16
"""The most words a surface shows or a question needs."""


def words(value: Any) -> frozenset[str] | None:
    """A list of words as a set, or None when it is not one."""
    if not isinstance(value, list) or not 0 < len(value) <= WORDS:
        return None
    if not all(isinstance(word, str) and WORD.match(word) for word in value):
        return None
    return frozenset(value)


def needs_of(context: Any) -> frozenset[str]:
    """What a question needs shown: its context's `needs`, or `text`.

    A `needs` that is not a list of words is read as saying nothing, so a
    question a creator wrote badly is still shown somewhere.
    """
    found = words(context.get("needs")) if isinstance(context, dict) else None
    return found or frozenset({TEXT})


@dataclass(frozen=True)
class Surface:
    """One surface as it last said it was."""

    name: str
    device: str
    shows: frozenset[str]
    seen_at: float


class Attend(BaseModel):
    """What a surface says of itself when it attends."""

    device: str = Field(default="", max_length=64)
    shows: Any = Field(default_factory=lambda: [TEXT])


class Attending:
    """Who attends the queue now."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, lease: float = LEASE) -> None:
        self._clock = clock
        self.lease = lease
        self._surfaces: dict[str, Surface] = {}

    def attend(self, name: str, device: str, shows: frozenset[str]) -> Surface:
        """A surface says it is attending, and what it shows now."""
        surface = Surface(name=name, device=device, shows=shows, seen_at=self._clock())
        self._surfaces[name] = surface
        return surface

    def leave(self, name: str) -> bool:
        """A surface says it has stopped. True when it was attending."""
        return self._surfaces.pop(name, None) is not None

    def present(self) -> list[Surface]:
        """The surfaces attending now, by name. One whose lease ran out is forgotten."""
        now = self._clock()
        for name in [name for name, surface in self._surfaces.items()
                     if now - surface.seen_at > self.lease]:
            del self._surfaces[name]
        return [self._surfaces[name] for name in sorted(self._surfaces)]

    def seconds_since(self, surface: Surface) -> float:
        return max(0.0, self._clock() - surface.seen_at)

    def fit(self, needs: frozenset[str]) -> list[str]:
        """The attending surfaces that show everything `needs` names, by name."""
        return [surface.name for surface in self.present() if needs <= surface.shows]


def register(app: Any, attending: Attending | None = None) -> Attending:
    """Attach the surfaces' routes and the fit to a FastAPI app."""
    from datetime import UTC, datetime

    from fastapi import HTTPException
    from sqlmodel import select

    from qmcp.db import HumanRequest, get_session
    from qmcp.db.models import HumanRequestStatus

    held = attending or Attending()

    def said(surface: Surface, count: int | None = None) -> dict[str, Any]:
        found: dict[str, Any] = {
            "name": surface.name, "device": surface.device, "shows": sorted(surface.shows),
            "seen_seconds_ago": round(held.seconds_since(surface), 1),
        }
        if count is not None:
            found["fits"] = count
        return found

    @app.put("/v1/human/surfaces/{name}")
    async def attend(name: str, body: Attend) -> dict[str, Any]:
        """A surface says it attends the queue, on which device, showing what.

        Said again before the lease runs out, it goes on attending. 422 for a
        name or a word that is not one.
        """
        shows = words(body.shows)
        if not NAME.match(name) or shows is None:
            raise HTTPException(
                status_code=422,
                detail=("a surface's name is lower-case letters, digits and . _ : -, and what it "
                        f"shows is a list of at most {WORDS} words of lower-case letters, digits and -"))
        return {**said(held.attend(name, body.device.strip(), shows)), "lease_seconds": held.lease}

    @app.delete("/v1/human/surfaces/{name}")
    async def leave(name: str) -> dict[str, Any]:
        """A surface says it has stopped attending."""
        if not held.leave(name):
            raise HTTPException(status_code=404, detail=f"no surface named '{name}' is attending")
        return {"name": name, "attending": False}

    @app.get("/v1/human/fit")
    async def fit(surface: str | None = None) -> dict[str, Any]:
        """Each waiting question with the attending surfaces that can show it, oldest first.

        With `surface`, only the questions that fit that surface. A question
        past its expiry is not waiting and is not listed. This reads; it
        gives a question to no surface and answers nothing.
        """
        async with get_session() as session:
            now = datetime.now(UTC)
            rows = (await session.execute(
                select(HumanRequest)
                .where(HumanRequest.status == HumanRequestStatus.PENDING)
                .where((HumanRequest.expires_at == None) | (HumanRequest.expires_at > now))  # noqa: E711
                .order_by(HumanRequest.created_at)
            )).scalars().all()
            waiting = [(row.id, needs_of(row.context)) for row in rows]
        present = held.present()
        questions = [{"id": ident, "needs": sorted(needs), "surfaces": held.fit(needs)}
                     for ident, needs in waiting]
        counts = {found.name: sum(1 for question in questions if found.name in question["surfaces"])
                  for found in present}
        return {
            "surfaces": [said(found, counts[found.name]) for found in present],
            "questions": [found for found in questions if surface is None or surface in found["surfaces"]],
            "waiting": len(questions),
            "unshown": sum(1 for found in questions if not found["surfaces"]),
            "lease_seconds": held.lease,
        }

    return held
