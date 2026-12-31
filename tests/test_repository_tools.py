"""The repository tools.

`gh` is a stand-in that prints what `tests/repository_answers.json` holds:
invented repositories, in the shapes `gh` prints. `git` is the real one, run
in a clone the test makes. Nothing here asks a host.

Mutations seen red, each alone: `git grep` without `-w`; no hold for open pull
requests; archive suggested for a repository that holds work; a name checked
only for a `/`; an empty namesake counted as the successor.
"""

import json
import subprocess
from pathlib import Path

import pytest

import qmcp.tools.repository as repository
from qmcp.tools import published_registry

ANSWERS = json.loads(
    Path(__file__).with_name("repository_answers.json").read_text(encoding="utf-8"))
REAL = repository.run


@pytest.fixture
def host(monkeypatch):
    asked: list[list[str]] = []

    def run(argv):
        if argv[0] != "gh":
            return REAL(argv)
        asked.append(argv)
        if argv[1:3] == ["repo", "view"]:
            held = ANSWERS["view"].get(argv[3])
            if held is None:
                return 1, "", "GraphQL: Could not resolve to a Repository with the name"
            return 0, json.dumps(held), ""
        if argv[1:3] == ["repo", "list"]:
            return 0, json.dumps(ANSWERS["list"].get(argv[3], [])), ""
        raise AssertionError(f"the tools ask the host nothing else: {argv}")

    monkeypatch.setattr(repository, "run", run)
    return asked


@pytest.fixture
def clone(tmp_path):
    def git(*argv):
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "inventory.yaml").write_text("- name: kite\n- name: kites\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("kites are flown.\nSee acme/kite.\n", encoding="utf-8")
    (tmp_path / "untracked.md").write_text("kite\n", encoding="utf-8")
    git("add", "inventory.yaml", "notes.md")
    return tmp_path


def test_the_facts_are_the_hosts(host):
    facts = repository.repository_facts({"repository": "acme/kite"})
    assert facts["empty"] is True and facts["archived"] is False
    assert facts["default_branch"] is None and facts["size_kb"] == 0
    assert facts["open_pull_requests"] == 0 and facts["url"] == "https://github.com/acme/kite"
    assert len(host) == 1


def test_a_fork_names_what_it_is_a_fork_of(host):
    fork = repository.repository_facts({"repository": "acme/textual"})
    assert fork["fork_of"] == "upstream/textual"
    assert repository.repository_facts({"repository": "acme/kite"})["fork_of"] is None


def test_the_successor_is_the_one_like_named_repository_that_holds_work(host):
    found = repository.repository_successor({"repository": "acme/kite"})
    assert [row["repository"] for row in found["like_named"]] == ["acme/kites"]
    assert found["successor"] == "acme/kites" and found["compared"] == len(ANSWERS["list"]["acme"])


def test_no_successor_is_named_where_nothing_is_like_named(host):
    found = repository.repository_successor({"repository": "acme/lantern"})
    assert found["like_named"] == [] and found["successor"] is None


def test_an_empty_namesake_is_listed_and_is_not_the_successor(host):
    found = repository.repository_successor({"repository": "acme/kites"})
    assert [row["repository"] for row in found["like_named"]] == ["acme/kite"]
    assert found["successor"] is None


def test_references_are_whole_words_in_tracked_files(host, clone):
    found = repository.repository_references({"repository": "acme/kite", "where": str(clone)})
    assert {one["path"]: [line["line"] for line in one["lines"]] for one in found["files"]} == {
        "inventory.yaml": [1], "notes.md": [2]}
    assert found["file_count"] == 2 and found["line_count"] == 2
    assert host == []


def test_references_refuse_a_directory_that_is_no_clone(host, tmp_path):
    with pytest.raises(ValueError, match="git clone"):
        repository.repository_references({"repository": "acme/kite", "where": str(tmp_path)})
    with pytest.raises(ValueError, match="directory"):
        repository.repository_references({"repository": "acme/kite", "where": str(tmp_path / "no")})


def test_the_proposal_names_the_act_and_makes_none(host):
    act = repository.repository_archive_proposal({"repository": "acme/kite"})
    assert act["command"] == "gh repo archive acme/kite"
    assert act["undone_by"] == "gh repo unarchive acme/kite"
    assert act["page"] == "https://github.com/acme/kite/settings"
    assert act["holds"] == [] and act["lost"].startswith("Nothing")
    assert act["made_by"] == "a person" and act["qmcp_runs_it"] is False
    assert [argv[1:3] for argv in host] == [["repo", "view"]]


def test_the_proposal_holds_for_open_work_and_for_one_archived_already(host):
    held = repository.repository_archive_proposal({"repository": "acme/lantern"})["holds"]
    assert any("2 open pull request" in one for one in held)
    assert any("1 open issue" in one for one in held)
    assert repository.repository_archive_proposal({"repository": "acme/old-press"})["holds"] == [
        "it is archived already"]


def test_triage_suggests_archiving_an_empty_repository_and_says_why(host, clone):
    found = repository.repository_triage({"repository": "acme/kite", "where": str(clone)})
    assert found["suggests"] == "archive"
    said = " ".join(found["says"])
    assert "acme/kite is empty" in said and "acme/kites has a like name and holds work" in said
    assert "names it in 2 file(s)" in said and "gh repo archive acme/kite" in said
    assert found["proposal"]["qmcp_runs_it"] is False


@pytest.mark.parametrize(("name", "suggests"), [
    ("acme/kites", "read"), ("acme/lantern", "read"), ("acme/old-press", "nothing")])
def test_triage_leaves_a_repository_that_holds_work_to_a_person(host, name, suggests):
    found = repository.repository_triage({"repository": name})
    assert found["suggests"] == suggests and found["references"] is None


def test_every_tool_only_reads_the_host(host, clone):
    for tool in published_registry().list_tools():
        if tool.name.startswith("repository_"):
            assert tool.reads_only
            tool.invoke({"repository": "acme/lantern", "where": str(clone)})
    assert host and {tuple(argv[1:3]) for argv in host} == {("repo", "view"), ("repo", "list")}


@pytest.mark.parametrize("asked", ["kite", "acme/", "acme/kite/x", "acme/kite --yes", "", None])
def test_a_name_that_is_not_owner_and_name_is_refused_before_the_host_is_asked(host, asked):
    with pytest.raises(ValueError, match="owner/name"):
        repository.repository_triage({"repository": asked})
    assert host == []


def test_a_repository_the_host_does_not_have_is_an_error_that_says_so(host):
    with pytest.raises(repository.RepositoryError, match="Could not resolve"):
        repository.repository_facts({"repository": "acme/nothing"})


def test_a_machine_without_gh_says_so(monkeypatch):
    def gone(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(repository.subprocess, "run", gone)
    with pytest.raises(repository.RepositoryError, match="gh is not installed"):
        repository.repository_facts({"repository": "acme/kite"})


def test_the_server_publishes_them_and_records_a_call(client, host):
    names = {tool["name"] for tool in client.get("/v1/tools").json()["tools"]}
    assert {"repository_facts", "repository_successor", "repository_references",
            "repository_archive_proposal", "repository_triage"} <= names
    made = client.post("/v1/tools/repository_triage",
                       json={"input": {"repository": "acme/kite"}}).json()
    assert made["error"] is None and made["result"]["suggests"] == "archive"
    kept = client.get(f"/v1/invocations/{made['invocation_id']}").json()
    assert kept["result"]["proposal"]["command"] == "gh repo archive acme/kite"
