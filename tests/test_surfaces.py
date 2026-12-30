"""A waiting question is listed for every attending surface that shows what it needs.

Who attends is driven with a clock a test moves. The routes run on the test
server, with questions put on the queue through its own route.

Each test names the mutation it was seen to fail under.
"""

from __future__ import annotations

from qmcp.surfaces import LEASE, TEXT, Attending, needs_of, words

GRAPH = frozenset({"text", "code-graph"})
PLAIN = frozenset({"text"})
WINDOW = frozenset({"text", "options", "code-graph"})
TERMINAL = frozenset({"text", "options"})


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def attending(*surfaces: tuple[str, frozenset[str]]) -> tuple[Attending, Clock]:
    clock = Clock()
    held = Attending(clock=clock)
    for name, shows in surfaces:
        held.attend(name, "this-machine", shows)
    return held, clock


# --- what a question needs ------------------------------------------------------------


def test_a_question_needs_what_its_context_says_and_text_when_it_says_nothing():
    """Mutations: read a `needs` that is not a list of words as given -- a
    string is taken letter by letter; need nothing when nothing is said -- a
    question fits a surface that shows no text."""
    assert needs_of({"needs": ["code-graph", "text"]}) == GRAPH
    for said in ({}, None, {"needs": []}, {"needs": "code-graph"}, {"needs": ["Code Graph"]},
                 {"needs": ["text", 7]}, {"needs": ["x"] * 40}):
        assert needs_of(said) == frozenset({TEXT}), said
    assert words(["text", "code-graph"]) == GRAPH
    assert words(["-text"]) is None and words("text") is None and words([]) is None
    silent, _ = attending(("speaker", frozenset({"voice"})))
    assert silent.fit(needs_of({})) == []


# --- which surfaces a question fits ---------------------------------------------------


def test_a_question_fits_every_surface_that_shows_all_it_needs_and_no_other():
    """Mutations: fit any surface -- the graph question is on the terminal;
    require one word in common -- the same; give a question to the first
    surface alone -- a text question is on one screen and not the other."""
    held, _ = attending(("terminal", TERMINAL), ("window", WINDOW))
    assert held.fit(PLAIN) == ["terminal", "window"]
    assert held.fit(GRAPH) == ["window"]
    assert held.fit(frozenset({"voice"})) == []
    assert attending()[0].fit(PLAIN) == []


def test_a_surface_that_stops_saying_it_attends_is_forgotten_and_one_that_says_so_stays():
    """Mutations: keep a surface for ever -- a question goes on fitting a
    screen nobody is at; forget a surface that is still saying so."""
    held, clock = attending(("a", TERMINAL), ("b", TERMINAL))
    clock.now += LEASE - 1
    held.attend("b", "this-machine", TERMINAL)
    assert held.fit(PLAIN) == ["a", "b"]
    clock.now += 2
    assert held.fit(PLAIN) == ["b"]
    clock.now += LEASE + 1
    assert held.fit(PLAIN) == []


def test_a_surface_that_leaves_or_shows_less_no_longer_fits_what_it_cannot_show():
    """Mutations: keep what a surface first said it shows -- a window that
    lost its graph still fits a graph question; keep a surface that left."""
    held, _ = attending(("window", WINDOW))
    assert held.fit(GRAPH) == ["window"]
    held.attend("window", "this-machine", TERMINAL)
    assert held.fit(GRAPH) == [] and held.fit(PLAIN) == ["window"]
    assert held.leave("window") is True and held.leave("window") is False
    assert held.fit(PLAIN) == []


# --- the routes ------------------------------------------------------------------------


def ask(client, ident: str, needs: list[str] | None = None, seconds: int = 3600) -> None:
    context = {"needs": needs} if needs is not None else {}
    answer = client.post("/v1/human/requests", json={
        "id": ident, "request_type": "approval", "prompt": f"Is {ident} yours?",
        "options": ["accept", "reject"], "context": context, "timeout_seconds": seconds})
    assert answer.status_code == 201, answer.text


def attend(client, name: str, shows: list[str], device: str = "this-machine") -> dict:
    answer = client.put(f"/v1/human/surfaces/{name}", json={"shows": shows, "device": device})
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_a_surface_attends_by_saying_its_name_its_device_and_what_it_shows(client):
    """Mutations: take any name -- one with a slash or a space is kept; take
    words that are not words; leave the device off what is said back."""
    said = attend(client, "window:workstation", ["text", "code-graph"], device="workstation")
    assert said == {"name": "window:workstation", "device": "workstation", "shows": ["code-graph", "text"],
                    "seen_seconds_ago": 0.0, "lease_seconds": LEASE}
    for name, body in (("Window", {"shows": ["text"]}), ("a b", {"shows": ["text"]}),
                       ("window", {"shows": ["Code Graph"]}), ("window", {"shows": []}),
                       ("window", {"shows": "text"})):
        assert client.put(f"/v1/human/surfaces/{name}", json=body).status_code == 422, (name, body)
    assert client.put("/v1/human/surfaces/terminal", json={}).json()["shows"] == ["text"]


def test_each_waiting_question_is_listed_with_every_surface_it_fits_oldest_first(client):
    """Mutations: list newest first; leave out a question no surface can
    show; count a question for a surface it does not fit."""
    attend(client, "terminal", ["text", "options"])
    attend(client, "window", ["text", "options", "code-graph"], device="another-machine")
    ask(client, "q-1")
    ask(client, "q-2", ["text", "code-graph"])
    ask(client, "q-3", ["voice"])
    found = client.get("/v1/human/fit").json()
    assert found["questions"] == [
        {"id": "q-1", "needs": ["text"], "surfaces": ["terminal", "window"]},
        {"id": "q-2", "needs": ["code-graph", "text"], "surfaces": ["window"]},
        {"id": "q-3", "needs": ["voice"], "surfaces": []},
    ]
    assert (found["waiting"], found["unshown"], found["lease_seconds"]) == (3, 1, LEASE)
    assert [(s["name"], s["device"], s["fits"]) for s in found["surfaces"]] == [
        ("terminal", "this-machine", 1), ("window", "another-machine", 2)]


def test_a_surface_asks_for_the_questions_that_fit_it(client):
    """Mutation: ignore the surface asked for -- the terminal is handed a
    question it cannot show."""
    attend(client, "terminal", ["text"])
    attend(client, "window", ["text", "code-graph"])
    ask(client, "q-1")
    ask(client, "q-2", ["code-graph"])
    terminal = client.get("/v1/human/fit", params={"surface": "terminal"}).json()
    assert [found["id"] for found in terminal["questions"]] == ["q-1"]
    window = client.get("/v1/human/fit", params={"surface": "window"}).json()
    assert [found["id"] for found in window["questions"]] == ["q-1", "q-2"]
    assert terminal["waiting"] == 2
    assert client.get("/v1/human/fit", params={"surface": "nobody"}).json()["questions"] == []


def test_an_answered_or_expired_question_is_not_listed_and_any_surface_may_answer(client):
    """Mutations: list questions whatever their status -- an answered one is
    still listed; list one past its expiry."""
    from datetime import UTC, datetime, timedelta

    attend(client, "terminal", ["text"])
    ask(client, "q-1")
    ask(client, "q-2")
    assert client.get("/v1/human/fit").json()["waiting"] == 2
    answered = client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "accept", "responded_by": "somebody at another surface"})
    assert answered.status_code == 201
    assert [found["id"] for found in client.get("/v1/human/fit").json()["questions"]] == ["q-2"]

    import asyncio

    from qmcp.db import HumanRequest, get_session

    async def lapse() -> None:
        async with get_session() as session:
            row = await session.get(HumanRequest, "q-2")
            row.expires_at = datetime.now(UTC) - timedelta(seconds=5)
            session.add(row)

    asyncio.run(lapse())
    assert client.get("/v1/human/fit").json()["questions"] == []


def test_a_surface_that_leaves_is_told_so_and_one_that_was_not_there_is_not_found(client):
    """Mutation: answer a leaving nobody made as done -- a misspelt name reads as gone."""
    attend(client, "terminal", ["text"])
    ask(client, "q-1")
    assert client.get("/v1/human/fit").json()["questions"][0]["surfaces"] == ["terminal"]
    assert client.delete("/v1/human/surfaces/terminal").json() == {"name": "terminal", "attending": False}
    assert client.delete("/v1/human/surfaces/terminal").status_code == 404
    found = client.get("/v1/human/fit").json()
    assert found["surfaces"] == [] and found["questions"][0]["surfaces"] == [] and found["unshown"] == 1


def test_attending_and_reading_the_fit_answer_nothing(client):
    """Mutation: answer a question from the fit -- the queue holds a response nobody gave."""
    attend(client, "terminal", ["text"])
    ask(client, "q-1")
    client.get("/v1/human/fit")
    found = client.get("/v1/human/requests", params={"status": "pending"}).json()
    assert [row["id"] for row in found["requests"]] == ["q-1"]
    assert client.get("/v1/human/requests", params={"status": "responded"}).json()["count"] == 0
