"""Which surface each waiting question is dealt to.

A surface is a place a person reads the queue and answers it: a window, a
terminal front end, a page, a session that reads the queue through a tool. A
surface attends by saying its name, the device it is on and what it shows, as
words. It goes on attending while it keeps saying so, and stops `LEASE`
seconds after it last did.

A question says what it needs shown in its context, under `needs`, as words
of the same kind. One that says nothing needs `text`.

The deal gives each waiting question to one attending surface that shows
everything the question needs:

- a question stays with the surface it was dealt to while that surface
  attends and still shows what it needs, so a person reading it does not see
  it leave;
- a question not yet dealt goes to the surface with the fewest, among those
  that can show it, and the questions fewest surfaces can show are dealt
  first, so they are not crowded out by ones any surface could take;
- between surfaces with as few, the one that shows less takes it, which
  leaves the surface that shows more for what only it can show;
- a question no attending surface can show is dealt to none, and says so.

The deal says where a question is shown first. It locks nothing: the queue
takes the first answer a question is given, from whichever surface gives it.

The words are compared and never interpreted. This module names no surface
and no kind of display.

What this cannot do: know that a person is at a surface, or that a surface
shows what it says. It keeps who attends and what was dealt in memory, so a
restart forgets both and deals again. It does not tell a surface that its
deal changed; a surface asks.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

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
    """Who attends the queue now, and which question each was dealt."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, lease: float = LEASE) -> None:
        self._clock = clock
        self._lease = lease
        self._surfaces: dict[str, Surface] = {}
        self._dealt: dict[str, str] = {}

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
                     if now - surface.seen_at > self._lease]:
            del self._surfaces[name]
        return [self._surfaces[name] for name in sorted(self._surfaces)]

    def seconds_since(self, surface: Surface) -> float:
        return max(0.0, self._clock() - surface.seen_at)

    def deal(self, waiting: list[tuple[str, frozenset[str]]]) -> dict[str, str | None]:
        """Each waiting question's surface, or None for one no surface can show.

        `waiting` is every waiting question with what it needs, oldest first.
        What was dealt before is kept where it still holds, and a question
        that is no longer waiting is forgotten.
        """
        present = {surface.name: surface for surface in self.present()}
        dealt: dict[str, str | None] = {}
        load = {name: 0 for name in present}
        for ident, needs in waiting:
            prior = self._dealt.get(ident)
            if prior in present and needs <= present[prior].shows:
                dealt[ident] = prior
                load[prior] += 1

        def able(needs: frozenset[str]) -> list[Surface]:
            return [surface for surface in present.values() if needs <= surface.shows]

        order = {ident: place for place, (ident, _) in enumerate(waiting)}
        fresh = [(ident, needs) for ident, needs in waiting if ident not in dealt]
        fresh.sort(key=lambda found: (len(able(found[1])), order[found[0]]))
        for ident, needs in fresh:
            could = able(needs)
            if not could:
                dealt[ident] = None
                continue
            pick = min(could, key=lambda surface: (load[surface.name], len(surface.shows), surface.name))
            dealt[ident] = pick.name
            load[pick.name] += 1
        self._dealt = {ident: name for ident, name in dealt.items() if name is not None}
        return {ident: dealt[ident] for ident, _ in waiting}


def register(app: Any, attending: Attending | None = None) -> Attending:
    """Attach the surfaces' routes and the deal to a FastAPI app."""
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
            found["dealt"] = count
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
        return {**said(held.attend(name, body.device.strip(), shows)), "lease_seconds": held._lease}

    @app.delete("/v1/human/surfaces/{name}")
    async def leave(name: str) -> dict[str, Any]:
        """A surface says it has stopped attending. What it was dealt is dealt again."""
        if not held.leave(name):
            raise HTTPException(status_code=404, detail=f"no surface named '{name}' is attending")
        return {"name": name, "attending": False}

    @app.get("/v1/human/deal")
    async def deal(surface: str | None = None) -> dict[str, Any]:
        """Each waiting question with the surface it is dealt to, oldest first.

        With `surface`, only the questions dealt to that surface. A question
        past its expiry is not waiting and is not dealt. Reading the deal
        deals: a question nobody had asked about is given its surface here.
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
        dealt = held.deal(waiting)
        present = held.present()
        counts = {found.name: 0 for found in present}
        for name in dealt.values():
            if name is not None:
                counts[name] += 1
        questions = [{"id": ident, "needs": sorted(needs), "surface": dealt[ident]}
                     for ident, needs in waiting]
        return {
            "surfaces": [said(found, counts[found.name]) for found in present],
            "questions": [found for found in questions if surface is None or found["surface"] == surface],
            "waiting": len(questions),
            "undealt": sum(1 for found in questions if found["surface"] is None),
            "lease_seconds": held._lease,
        }

    return held
