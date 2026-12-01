"""The queue is dealt to the surfaces attending it, by what each question needs shown.

The pure deal is driven with a clock a test moves. The routes run on the test
server, with questions put on the queue through its own route.

Each test names the mutation it was seen to fail under.
"""

from __future__ import annotations

from qmcp.dealing import LEASE, TEXT, Attending, needs_of, words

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
    question could be dealt to a surface that shows no text."""
    assert needs_of({"needs": ["code-graph", "text"]}) == GRAPH
    for said in ({}, None, {"needs": []}, {"needs": "code-graph"}, {"needs": ["Code Graph"]},
                 {"needs": ["text", 7]}, {"needs": ["x"] * 40}):
        assert needs_of(said) == frozenset({TEXT}), said
    assert words(["text", "code-graph"]) == GRAPH
    assert words(["-text"]) is None and words("text") is None and words([]) is None


# --- the deal --------------------------------------------------------------------------


def test_a_question_goes_to_a_surface_that_shows_all_it_needs_and_to_none_otherwise():
    """Mutations: deal to any surface -- the graph question lands on the
    terminal; require one word in common -- the same."""
    held, _ = attending(("terminal", TERMINAL))
    assert held.deal([("q-graph", GRAPH), ("q-plain", PLAIN)]) == {"q-graph": None, "q-plain": "terminal"}
    held.attend("window", "this-machine", WINDOW)
    assert held.deal([("q-graph", GRAPH), ("q-plain", PLAIN)]) == {"q-graph": "window", "q-plain": "terminal"}


def test_questions_any_surface_can_show_are_spread_evenly():
    """Mutation: give every question to the first surface by name -- `b` is dealt none."""
    held, _ = attending(("a", TERMINAL), ("b", TERMINAL))
    dealt = held.deal([(f"q{n}", PLAIN) for n in range(6)])
    assert sorted(dealt.values()).count("a") == 3 and sorted(dealt.values()).count("b") == 3


def test_what_only_one_surface_can_show_is_dealt_first_so_the_rest_balance_round_it():
    """Mutation: deal in the order asked -- the two plain questions are split
    and the window ends with three of the four."""
    held, _ = attending(("window", WINDOW), ("terminal", TERMINAL))
    dealt = held.deal([("p1", PLAIN), ("p2", PLAIN), ("g1", GRAPH), ("g2", GRAPH)])
    assert dealt == {"p1": "terminal", "p2": "terminal", "g1": "window", "g2": "window"}


def test_between_surfaces_with_as_few_the_one_that_shows_less_takes_it():
    """Mutation: break the tie by name alone -- `a-window` takes the plain question."""
    held, _ = attending(("a-window", WINDOW), ("b-terminal", TERMINAL))
    assert held.deal([("p1", PLAIN)]) == {"p1": "b-terminal"}


def test_a_question_stays_where_it_was_dealt_while_that_surface_attends():
    """Mutation: deal afresh on every asking -- a new surface takes
    questions a person may be reading on the old one."""
    held, _ = attending(("a", TERMINAL))
    first = held.deal([("q1", PLAIN), ("q2", PLAIN)])
    assert first == {"q1": "a", "q2": "a"}
    held.attend("b", "another-machine", TERMINAL)
    again = held.deal([("q1", PLAIN), ("q2", PLAIN), ("q3", PLAIN), ("q4", PLAIN)])
    assert (again["q1"], again["q2"]) == ("a", "a")
    assert (again["q3"], again["q4"]) == ("b", "b")


def test_a_surface_that_stops_saying_it_attends_is_forgotten_and_its_questions_dealt_again():
    """Mutations: keep a surface for ever -- its questions stay with a
    surface nobody is at; forget a surface that is still saying so."""
    held, clock = attending(("a", TERMINAL), ("b", TERMINAL))
    held.deal([("q1", PLAIN), ("q2", PLAIN)])
    clock.now += LEASE - 1
    held.attend("b", "this-machine", TERMINAL)
    assert [surface.name for surface in held.present()] == ["a", "b"]
    clock.now += 2
    assert [surface.name for surface in held.present()] == ["b"]
    assert held.deal([("q1", PLAIN), ("q2", PLAIN)]) == {"q1": "b", "q2": "b"}
    clock.now += LEASE + 1
    assert held.deal([("q1", PLAIN)]) == {"q1": None}


def test_a_surface_that_leaves_or_shows_less_gives_up_what_it_can_no_longer_show():
    """Mutations: keep a question on a surface that no longer shows what it
    needs; keep it on one that has left."""
    held, _ = attending(("window", WINDOW), ("terminal", TERMINAL))
    assert held.deal([("g1", GRAPH)]) == {"g1": "window"}
    held.attend("window", "this-machine", TERMINAL)
    assert held.deal([("g1", GRAPH)]) == {"g1": None}
    held.attend("window", "this-machine", WINDOW)
    assert held.deal([("g1", GRAPH)]) == {"g1": "window"}
    assert held.leave("window") is True and held.leave("window") is False
    assert held.deal([("g1", GRAPH)]) == {"g1": None}


def test_a_question_that_is_no_longer_waiting_is_forgotten():
    """Mutation: keep every question ever dealt -- one answered and asked
    again under its id goes back to a surface that has since filled."""
    held, _ = attending(("a", TERMINAL), ("b", TERMINAL))
    assert held.deal([("q1", PLAIN)]) == {"q1": "a"}
    held.deal([])
    assert held.deal([("x1", PLAIN)]) == {"x1": "a"}
    # Asked again under its id, it is dealt as a new question: to `b`, which holds none.
    assert held.deal([("x1", PLAIN), ("q1", PLAIN)]) == {"x1": "a", "q1": "b"}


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


def test_the_deal_lists_each_waiting_question_with_its_surface_oldest_first(client):
    """Mutations: list newest first; count a question on two surfaces; say
    nothing of a question no surface can show."""
    attend(client, "terminal", ["text", "options"])
    attend(client, "window", ["text", "options", "code-graph"], device="another-machine")
    ask(client, "q-1")
    ask(client, "q-2", ["text", "code-graph"])
    ask(client, "q-3", ["voice"])
    deal = client.get("/v1/human/deal").json()
    assert deal["questions"] == [
        {"id": "q-1", "needs": ["text"], "surface": "terminal"},
        {"id": "q-2", "needs": ["code-graph", "text"], "surface": "window"},
        {"id": "q-3", "needs": ["voice"], "surface": None},
    ]
    assert (deal["waiting"], deal["undealt"], deal["lease_seconds"]) == (3, 1, LEASE)
    assert [(s["name"], s["device"], s["dealt"]) for s in deal["surfaces"]] == [
        ("terminal", "this-machine", 1), ("window", "another-machine", 1)]


def test_a_surface_asks_for_its_own_questions(client):
    """Mutation: ignore the surface asked for -- every question is listed."""
    attend(client, "terminal", ["text"])
    attend(client, "window", ["text", "code-graph"])
    ask(client, "q-1")
    ask(client, "q-2", ["code-graph"])
    mine = client.get("/v1/human/deal", params={"surface": "window"}).json()
    assert [found["id"] for found in mine["questions"]] == ["q-2"]
    assert mine["waiting"] == 2
    assert client.get("/v1/human/deal", params={"surface": "nobody"}).json()["questions"] == []


def test_the_deal_locks_nothing_and_an_answered_or_expired_question_is_not_dealt(client):
    """Mutations: deal questions whatever their status -- an answered one is
    still dealt; deal one past its expiry."""
    from datetime import UTC, datetime, timedelta

    attend(client, "terminal", ["text"])
    ask(client, "q-1")
    ask(client, "q-2")
    assert client.get("/v1/human/deal").json()["waiting"] == 2
    answered = client.post("/v1/human/responses", json={
        "request_id": "q-1", "response": "accept", "responded_by": "somebody at another surface"})
    assert answered.status_code == 201
    assert [found["id"] for found in client.get("/v1/human/deal").json()["questions"]] == ["q-2"]

    import asyncio

    from qmcp.db import HumanRequest, get_session

    async def lapse() -> None:
        async with get_session() as session:
            row = await session.get(HumanRequest, "q-2")
            row.expires_at = datetime.now(UTC) - timedelta(seconds=5)
            session.add(row)

    asyncio.run(lapse())
    assert client.get("/v1/human/deal").json()["questions"] == []


def test_a_surface_that_leaves_is_told_so_and_one_that_was_not_there_is_not_found(client):
    """Mutation: answer a leaving nobody made as done -- a misspelt name reads as gone."""
    attend(client, "terminal", ["text"])
    ask(client, "q-1")
    assert client.get("/v1/human/deal").json()["questions"][0]["surface"] == "terminal"
    assert client.delete("/v1/human/surfaces/terminal").json() == {"name": "terminal", "attending": False}
    assert client.delete("/v1/human/surfaces/terminal").status_code == 404
    deal = client.get("/v1/human/deal").json()
    assert deal["surfaces"] == [] and deal["questions"][0]["surface"] is None


def test_attending_and_reading_the_deal_answer_nothing(client):
    """Mutation: answer a question from the deal -- the queue holds a response nobody gave."""
    attend(client, "terminal", ["text"])
    ask(client, "q-1")
    client.get("/v1/human/deal")
    found = client.get("/v1/human/requests", params={"status": "pending"}).json()
    assert [row["id"] for row in found["requests"]] == ["q-1"]
    assert client.get("/v1/human/requests", params={"status": "responded"}).json()["count"] == 0
