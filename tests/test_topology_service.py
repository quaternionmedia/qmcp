"""The topology over HTTP, and the line the readings must not cross.

The topology *shapes* are this harness's own vocabulary and name nobody. The
*readings* are derived from a person's conversations and are served only on
loopback.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from qmcp import topology_service as ts
from qmcp import topology_view as tv


@pytest.fixture()
def shapes_only() -> TestClient:
    """A server with the shapes registered and no readings -- what an
    off-loopback bind produces."""
    app = FastAPI()
    ts.register(app)
    return TestClient(app)


@pytest.fixture()
def everything(tmp_path) -> TestClient:
    app = FastAPI()
    ts.register(app)
    # Both stores are the test's own: the default session store is a person's.
    ts.register_readings(app, tmp_path, tmp_path / "sessions")
    return TestClient(app)


# --- the boundary --------------------------------------------------------------


def test_readings_are_absent_rather_than_refused_when_only_shapes_are_served():
    """Off loopback the readings route does not exist. A 403 would tell a
    caller an archive is on this machine. `qmcp.threads.service` is
    registered the same way.

    Mutation: register the readings unconditionally and this fails.
    """
    app = FastAPI()
    ts.register(app)
    client = TestClient(app)

    assert client.get("/v1/topology").status_code == 200
    assert client.get("/v1/topology/relations/dossier").status_code == 404

    served = {r.path for r in app.routes if hasattr(r, "path")}
    assert not any("relations" in path for path in served), (
        "a readings route is registered on a server that only serves shapes")


def test_the_two_registrations_are_separate_functions():
    """A caller must not be able to serve the readings by accident. One
    function that took a flag would put the decision at the call site of
    whoever forgot it.
    """
    assert callable(ts.register) and callable(ts.register_readings)
    import inspect

    assert "root" not in inspect.signature(ts.register).parameters, (
        "the shapes route takes no archive, so it cannot read one")


def test_the_server_registers_readings_only_on_loopback():
    """The wiring, not just the module. `create_app` is read because the
    decision lives there and this module must not second-guess it.

    It walks the syntax tree and asks whether the call sits inside an
    `if is_loopback(...)` body; the order of lines in the file does not show
    nesting.

    Mutation: move the call out of the guard and this fails.
    """
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(ts.__file__).parent.joinpath("server.py")
                     .read_text(encoding="utf-8"))

    guarded = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Call)
                and getattr(test.func, "id", "") == "is_loopback"):
            continue
        for inner in ast.walk(ast.Module(body=node.body, type_ignores=[])):
            if isinstance(inner, ast.Call) and \
                    getattr(inner.func, "id", "") == "register_topology_readings":
                guarded = True

    assert guarded, "the readings are registered outside the loopback guard"


# --- the shapes ----------------------------------------------------------------


def test_every_topology_is_listed_with_the_encoding(shapes_only):
    body = shapes_only.get("/v1/topology").json()
    assert body["topologies"], "a listing with no topologies asserts nothing"
    assert {c["channel"] for c in body["encoding"]} == {
        "line_weight", "line_style", "line_colour", "node_shape"}


def test_a_named_topology_comes_back_as_a_payload(shapes_only):
    listed = shapes_only.get("/v1/topology").json()["topologies"]
    kind = listed[0]["topology"]

    body = shapes_only.get(f"/v1/topology/shape/{kind}").json()
    assert body["payload"]["topology"] == kind
    assert set(body["payload"]) >= {"topology", "level", "caption", "status",
                                    "marks", "boxes", "arrows"}
    for arrow in body["payload"]["arrows"]:
        assert set(arrow) == {"from", "to", "label", "kind", "weight", "basis"}


def test_an_unknown_topology_is_a_404_naming_where_to_look(shapes_only):
    answer = shapes_only.get("/v1/topology/shape/nonsense")
    assert answer.status_code == 404
    assert "GET /v1/topology" in answer.json()["detail"]


def test_the_level_is_bounded_rather_than_trusted(shapes_only):
    assert shapes_only.get("/v1/topology/shape/delegation?level=99"
                           ).status_code == 422
    assert shapes_only.get("/v1/topology/shape/delegation?level=-1"
                           ).status_code == 422


def test_the_encoding_can_be_fetched_without_a_view(shapes_only):
    """A window checking which mapping it must honour should not have to fetch
    a topology it does not want."""
    body = shapes_only.get("/v1/topology/encoding").json()
    assert body["encoding"] == tv.encoding_payload()


def test_the_shape_route_cannot_be_confused_for_the_readings_route(shapes_only):
    """`/shape/` is in the path so a topology named `relations` could never
    collide with a subject named `relations`.

    Mutation: serve shapes at `/v1/topology/{kind}` and this fails.
    """
    served = {r.path for r in shapes_only.app.routes if hasattr(r, "path")}
    assert "/v1/topology/shape/{kind}" in served


# --- the readings --------------------------------------------------------------


def test_an_absent_archive_is_an_absent_answer_rather_than_no_relations(everything):
    """An archive that could not be read is a 404, not a 200 with `[]`: a
    subject with no relations and an unreadable archive are different facts.

    Mutation: return an empty payload instead of 404 and this fails.
    """
    answer = everything.get("/v1/topology/relations/dossier")
    assert answer.status_code == 404
    assert "absent answer" in answer.json()["detail"]


def test_a_subject_that_is_not_a_repository_name_is_refused(everything):
    assert everything.get(
        "/v1/topology/relations/" + "x" * 500).status_code in (400, 404)


def test_min_share_is_bounded(everything):
    assert everything.get(
        "/v1/topology/relations/dossier?min_share=3").status_code == 422


def _corpus(tmp_path, *names):
    roster = tmp_path / "ci" / "workspace.yaml"
    roster.parent.mkdir(parents=True)
    roster.write_text("repositories:\n" + "".join(
        f"  - name: {name}\n" for name in names), encoding="utf-8")
    return tmp_path


def test_a_rostered_subject_has_its_address_whatever_its_case(tmp_path, monkeypatch):
    """Mutation: return "" from `_rostered_address` and this fails."""
    from qmcp import identity

    monkeypatch.setattr(identity, "owner", lambda: "owner")
    corpus = _corpus(tmp_path, "alpha", "ShowRunner")
    assert ts._rostered_address("alpha", corpus) == "owner/alpha"
    assert ts._rostered_address("showrunner", corpus) == "owner/ShowRunner"


def test_a_subject_the_roster_does_not_name_gets_no_address(tmp_path, monkeypatch):
    """No owner is guessed. Mutation: return `f"owner/{subject}"` for any
    subject and this fails."""
    from qmcp import identity

    monkeypatch.setattr(identity, "owner", lambda: "owner")
    assert ts._rostered_address("gamma", _corpus(tmp_path, "alpha")) == ""
    # And with no roster to read there is nothing to say.
    assert ts._rostered_address("alpha", tmp_path / "absent") == ""


def test_the_relations_route_gives_a_rostered_subject_its_address(everything, monkeypatch):
    """The route, with the archive stood in for: a subject with no relations
    is still drawn at its address.

    Mutation: drop `address=` from the route's call and this fails.
    """
    monkeypatch.setattr(ts, "_survey", lambda root, subject, min_share=None, sessions=None: ([], 3))
    monkeypatch.setattr(ts, "_rostered_address",
                        lambda subject, corpus=None: f"owner/{subject}")
    answer = everything.get("/v1/topology/relations/alpha")
    assert answer.status_code == 200
    boxes = answer.json()["payload"]["boxes"]
    assert [(b["id"], b["note"]) for b in boxes] == [("subject", "owner/alpha")]


def test_a_survey_counts_threads_and_relations_separately(tmp_path):
    """Zero relations and zero threads are different answers, and a single
    number cannot carry both."""
    relations, surveyed = ts._survey(
        tmp_path, "dossier", sessions=tmp_path / "sessions")
    assert relations == [] and surveyed == 0


def test_a_session_the_index_lists_is_one_the_survey_reads(tmp_path, monkeypatch):
    """A machine whose only conversations are local sessions has an archive:
    the index lists them, so the relations route answers from them.

    Mutation: leave `claude-code` out of the sources `_survey` reads and the
    route answers 404.
    """
    import json

    from qmcp.threads import consolidate

    # A roster of the test's own, so the answer does not turn on the pinned
    # corpus or on how many repositories it names.
    names = {name: f"owner/{name}" for name in
             ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")}
    corpus = _corpus(tmp_path / "governance" / "qm", *names)
    assert (corpus / "ci" / "workspace.yaml").is_file()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(consolidate, "roster", lambda corpus: names)

    store = tmp_path / "sessions"
    (store / "work").mkdir(parents=True)
    (store / "work" / "s1.jsonl").write_text("".join(json.dumps(
        {"type": "user", "uuid": f"u-{n}", "sessionId": "s-1",
         "message": {"content": "alpha reads what beta writes"}}) + "\n"
        for n in range(3)), encoding="utf-8")

    app = FastAPI()
    ts.register_readings(app, tmp_path / "cache", store)
    answer = TestClient(app).get("/v1/topology/relations/alpha")

    assert answer.status_code == 200, answer.text
    assert answer.json()["surveyed"] == 1
    assert answer.json()["relations"] > 0


def test_a_survey_authorises_no_spend():
    """These sources read local files. The budget is stated rather than
    defaulted, because an amount is what somebody consents to.

    Mutation: raise the budget and this fails.
    """
    assert ts.SURVEY_BUDGET == 0


# --- the governed seam, served beside the vocabulary ---------------------------


def test_the_governed_seam_is_in_the_gallery(shapes_only):
    """A shape a front end cannot list is a shape nobody will draw.

    The reason `council` is listed rather than dropped, in the other
    direction: the gallery is where somebody choosing a shape looks.
    """
    listed = shapes_only.get("/v1/topology").json()["topologies"]
    names = [entry["topology"] for entry in listed]

    assert "governed" in names
    assert names.count("governed") == 1


def test_the_governed_seam_is_served_off_loopback(shapes_only):
    """It is a shape. It names nobody and holds nothing personal."""
    response = shapes_only.get("/v1/topology/shape/governed")

    assert response.status_code == 200
    assert response.json()["payload"]["topology"] == "governed"


def test_the_governed_payload_declares_that_it_spends(shapes_only):
    """The plane's declarations are part of the picture, over HTTP too."""
    payload = shapes_only.get(
        "/v1/topology/shape/governed?level=2").json()["payload"]

    assert "spends" in payload["marks"]
    assert any(arrow["kind"] == "refusal" for arrow in payload["arrows"])


def test_the_governed_seam_answers_at_every_level(shapes_only):
    for level in (0, 1, 2):
        response = shapes_only.get(f"/v1/topology/shape/governed?level={level}")
        assert response.status_code == 200
        assert response.json()["payload"]["level"] == level


def test_an_unknown_shape_is_still_a_404(shapes_only):
    """Adding a name outside the enum must not make every name resolve."""
    assert shapes_only.get("/v1/topology/shape/govern").status_code == 404


# --- the configuration schema, a shape-class fact ------------------------------


def test_a_kinds_configuration_schema_is_the_classs_own(shapes_only):
    """What a designer's form is built from. The class is the one
    `Topology.get_typed_config` validates through, read from the same table.

    Mutation: serve `{}` as the schema and this fails.
    """
    from qmcp.agentframework.models.entities.topologies import config_class_for
    from qmcp.agentframework.models.enums import TopologyType

    body = shapes_only.get("/v1/topology/schema/debate").json()
    assert body["schema"] == 1
    assert body["topology"] == "debate"
    assert body["config_class"] == "DebateConfig"
    assert body["json_schema"] == config_class_for(TopologyType.DEBATE).model_json_schema()
    assert "max_rounds" in body["json_schema"]["properties"]
    assert body["status"] == "brainstorm"


def test_every_kind_with_a_config_class_answers(shapes_only):
    from qmcp.agentframework.models.entities.topologies import config_class_for
    from qmcp.agentframework.models.enums import TopologyType

    for kind in TopologyType:
        answer = shapes_only.get(f"/v1/topology/schema/{kind.value}")
        if config_class_for(kind) is None:
            assert answer.status_code == 404, kind
        else:
            assert answer.status_code == 200, kind
            assert answer.json()["json_schema"]["title"] == config_class_for(kind).__name__


def test_a_kind_with_no_capability_still_has_a_schema_and_no_status(shapes_only):
    """`mesh` has a config class and no declared capability. The schema is a
    fact about the class; the status is the plane's and the plane is silent."""
    body = shapes_only.get("/v1/topology/schema/mesh").json()
    assert body["config_class"] == "MeshConfig"
    assert body["status"] is None


def test_governed_has_no_schema_and_the_404_says_it_is_a_seam(shapes_only):
    """An empty schema would read as a shape that takes no configuration.

    Mutation: return `{}` for governed and this fails.
    """
    answer = shapes_only.get("/v1/topology/schema/governed")
    assert answer.status_code == 404
    detail = answer.json()["detail"]
    assert "seam" in detail and "not a configurable shape" in detail
    assert "GET /v1/topology/shape/governed" in detail


def test_an_unknown_kind_has_no_schema_and_the_404_lists_the_kinds(shapes_only):
    answer = shapes_only.get("/v1/topology/schema/hexagon")
    assert answer.status_code == 404
    assert "debate" in answer.json()["detail"]
    assert "council" in answer.json()["detail"]


def test_no_route_that_reads_the_archive_runs_on_the_event_loop(tmp_path):
    """A survey of every conversation has held the server for most of a minute,
    and an act asked for meanwhile was lost.

    Mutation: make one a coroutine again and this fails."""
    from inspect import iscoroutinefunction

    from qmcp.threads import service

    app = FastAPI()
    ts.register_readings(app, tmp_path, tmp_path / "sessions")
    service.register(app, tmp_path, tmp_path / "sessions")
    archive = ("/v1/threads", "/v1/topology/relations")
    reading = [r for r in app.routes if r.path.startswith(archive)]
    assert len(reading) > 5
    assert not [r.path for r in reading if iscoroutinefunction(r.endpoint)]
