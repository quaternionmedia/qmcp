"""A family on loopback sockets, built from hearth's own pieces, in each shape a hub takes.

hearth holds `family/1`, the contract a family's members and hubs answer, and
the coordinator a hub runs. `standing(shape)` serves a hub on 127.0.0.1 with
its members, from `hearth.coordinator`, `hearth.Member` and `hearth.testing`,
so a test reads a hub that answers the contract and needs no other clone:

    hosted   the members live in the hub's process and are handed each
             action by a call
    beside   a push member on a socket of its own, and a pull member that
             reads its action from the hub
    beat     the hub fires on its own trigger, `POST /beat`, to a push member
             and a pull member

Firing is the exemplar's own, as the contract leaves it: `Family.fire` calls
the coordinator, and the `beat` hub also fires from its route. Every shape
names a member `counter`, which takes `{"set": n}`.

What this cannot stand in for: a hub in another language, a hub behind a
login, and a member that is slow or down. A test of those starts its own.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass, field

from fastapi import FastAPI
from hearth import Member, Refused, coordinator, shown, testing, web

SHAPES = ("hosted", "beside", "beat")
"""Every shape `standing` serves."""

DELIVERS_WITHIN = 10.0  # seconds


class Counter(Member):
    """A member whose whole state is one number, set by `{"set": n}`."""

    verbs = ("set",)

    def __init__(self, name: str, family: str) -> None:
        super().__init__()
        self.name = name
        self.family = family
        self.value = 0

    def understand(self, action: dict):
        value = action["set"]
        if not isinstance(value, int) or isinstance(value, bool):
            raise Refused(f"{self.name} sets a whole number, not {shown(value)}")

        def change() -> None:
            self.value = value

        return change

    def state(self) -> dict:
        return {"value": self.value}


@dataclass
class Family:
    """A hub being served, and what a test needs to drive it and read it."""

    shape: str
    url: str
    family: str
    running: coordinator.Coordinator
    members: dict[str, Counter] = field(default_factory=dict)
    pull: str | None = None

    def fire(self, cue: dict, block: dict) -> list[str]:
        """Fire `block` as the exemplar does, and wait for every push and call to land."""
        named = self.running.fire(cue, block)
        if not self.running.wait(DELIVERS_WITHIN):
            raise RuntimeError(f"a delivery did not land within {DELIVERS_WITHIN:g}s")
        return named


def _hub(name: str, family: str, running: coordinator.Coordinator) -> FastAPI:
    app = FastAPI(title=name)
    app.include_router(coordinator.router(
        lambda: running, lambda: coordinator.identity(name, family, "1"),
        fire=running.fire))
    return app


@contextlib.contextmanager
def _hosted() -> Iterator[Family]:
    counter, lamp = Counter("counter", "irl"), Counter("lamp", "irl")
    running = coordinator.Coordinator(
        local={"counter": counter.receive, "lamp": lamp.receive})
    try:
        with testing.serving(_hub("hosted-hub", "irl", running)) as url:
            yield Family("hosted", url, "irl", running, {"counter": counter, "lamp": lamp})
    finally:
        running.close()


@contextlib.contextmanager
def _beside() -> Iterator[Family]:
    counter = Counter("counter", "show-control")
    with testing.serving(web.app(counter)) as member_url:
        running = coordinator.Coordinator({"counter": member_url}, pull=["page"])
        try:
            with testing.serving(_hub("beside-hub", "show-control", running)) as url:
                yield Family("beside", url, "show-control", running,
                             {"counter": counter}, pull="page")
        finally:
            running.close()


@contextlib.contextmanager
def _beat() -> Iterator[Family]:
    counter = Counter("counter", "instruments")
    with testing.serving(web.app(counter)) as member_url:
        running = coordinator.Coordinator({"counter": member_url}, pull=["lights"])
        app = _hub("beat-hub", "instruments", running)
        bars = iter(range(1, 10_000))

        @app.post("/beat")
        def beat() -> list[str]:  # the hub's own trigger: the downbeat of each bar
            bar = next(bars)
            return running.fire({"number": f"bar {bar}", "name": "downbeat", "fired_at": None},
                                {"counter": {"set": bar}, "lights": {"flash": bar}})

        try:
            with testing.serving(app) as url:
                yield Family("beat", url, "instruments", running,
                             {"counter": counter}, pull="lights")
        finally:
            running.close()


_SHAPES = {"hosted": _hosted, "beside": _beside, "beat": _beat}


@contextlib.contextmanager
def standing(shape: str) -> Iterator[Family]:
    """Serve a family in `shape` on loopback; everything started stops on the way out."""
    with _SHAPES[shape]() as family:
        yield family
