"""`GET /v1/notes`: the notes kept in the inbox, and which of them are settled.

A note and its settling are recorded through `POST /v1/instructions`, as a
page records them; the route under test reads and nothing else.
"""

from __future__ import annotations

import pytest

from qmcp.instructions import notes

FIELDS = {"id", "project", "text", "kept_at", "settled_at"}


@pytest.fixture(autouse=True)
def _roster(monkeypatch):
    monkeypatch.setattr("qmcp.instructions.service.roster_names", lambda: ("qmcp", "vox"))


def _record(client, text, project="qmcp"):
    response = client.post("/v1/instructions",
                           json={"text": text, "source": "page", "project": project})
    assert response.status_code == 201, response.text
    return response.json()


def _notes(client, **asked):
    response = client.get("/v1/notes", params=asked)
    assert response.status_code == 200, response.text
    return response.json()


def test_a_note_is_listed_with_its_project_and_no_other_instruction_is(client):
    """Mutation: drop the `startswith(NOTE)` in `notes.read` -- red, the
    instruction that is no note is listed beside it."""
    _record(client, "Deploy qmcp to the pi.")
    kept = _record(client, f"{notes.NOTE}the to-do item Review: qmcp. Ship it on Friday.")

    found = _notes(client)

    assert [note["id"] for note in found["notes"]] == [kept["id"]]
    assert set(found["notes"][0]) == FIELDS
    assert found["notes"][0]["project"] == "qmcp"
    assert found["notes"][0]["text"].endswith("Ship it on Friday.")
    assert found["notes"][0]["kept_at"] == kept["created_at"]
    assert found["notes"][0]["settled_at"] is None
    assert (found["count"], found["more"], found["projects"]) == (1, False, ["qmcp"])


def test_notes_are_newest_first(client):
    """Mutation: sort `kept` without `reverse=True` -- red."""
    first = _record(client, f"{notes.NOTE}one.")
    second = _record(client, f"{notes.NOTE}two.")

    assert [note["id"] for note in _notes(client)["notes"]] == [second["id"], first["id"]]


def test_one_project_is_asked_for_and_every_project_with_a_note_is_named(client):
    """Mutation: filter `projects` by the project asked for -- red, a wrong
    name reads as an inbox with no notes."""
    mine = _record(client, f"{notes.NOTE}the tools.", project="qmcp")
    _record(client, f"{notes.NOTE}the microphone.", project="vox")

    found = _notes(client, project="qmcp")
    elsewhere = _notes(client, project="dossier")

    assert [note["id"] for note in found["notes"]] == [mine["id"]]
    assert found["projects"] == ["qmcp", "vox"]
    assert (elsewhere["notes"], elsewhere["projects"]) == ([], ["qmcp", "vox"])


def test_a_note_is_settled_by_recording_its_settling(client):
    """The settling is a row of its own, and is no note. Mutation: return
    `settled_at: None` whatever was recorded -- red."""
    kept = _record(client, f"{notes.NOTE}the tools.")
    other = _record(client, f"{notes.NOTE}the docs.")
    settled = _record(client, notes.settling(kept["id"]))

    found = {note["id"]: note for note in _notes(client)["notes"]}

    assert set(found) == {kept["id"], other["id"]}
    assert found[kept["id"]]["settled_at"] == settled["created_at"]
    assert found[other["id"]]["settled_at"] is None


def test_a_second_settling_does_not_move_when_it_was_settled(client):
    """Mutation: keep the last settling and not the first -- red."""
    kept = _record(client, f"{notes.NOTE}the tools.")
    first = _record(client, notes.settling(kept["id"]))
    _record(client, notes.settling(kept["id"]))

    assert _notes(client)["notes"][0]["settled_at"] == first["created_at"]


def test_the_list_is_cut_at_its_limit_and_says_so(client):
    """Mutation: answer `more: False` always -- red."""
    _record(client, f"{notes.NOTE}one.")
    newest = _record(client, f"{notes.NOTE}two.")

    found = _notes(client, limit=1)

    assert [note["id"] for note in found["notes"]] == [newest["id"]]
    assert (found["count"], found["more"]) == (1, True)


def test_reading_the_notes_records_nothing(client):
    """Mutation: record a row in the route -- red."""
    _record(client, f"{notes.NOTE}one.")
    before = client.get("/v1/instructions").json()

    _notes(client)
    _notes(client, project="qmcp")

    assert client.get("/v1/instructions").json() == before


def test_a_limit_out_of_range_and_a_blank_project_are_refused(client):
    assert client.get("/v1/notes", params={"limit": 0}).status_code == 422
    assert client.get("/v1/notes", params={"limit": 501}).status_code == 422
    assert client.get("/v1/notes", params={"project": ""}).status_code == 422
