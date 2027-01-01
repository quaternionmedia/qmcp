"""The copies qmcp keeps of the corpus's seed are the seed's, at the pin.

An agent that acts in this clone is told the corpus's rules by `AGENTS.md`,
which is a copy: the seed's page at `governance/qm/project-seed/ide/AGENTS.md`
with the project's name filled in, followed by qmcp's own sections. The seed's
workflows are copied the same way, and so are the commands under
`.claude/commands/`, from the corpus's adapter. A pin that moves without a
re-copy leaves each stating the rules of an earlier corpus, and nothing else
reports it.

What this cannot see: whether the pin is behind the corpus's `main`, whether a
runtime reads `AGENTS.md` at all, and the pages under `governance/qm/handbook/`
that the page names, which arrive with the pin and are not copied.

The mutations, quoted as they printed:

One sentence of the seed's page deleted from `AGENTS.md`:

    AssertionError: AGENTS.md differs from the seed's page at the pin, first at line 84

A step's name changed in `.github/workflows/one-pr-check.yml`:

    AssertionError: these workflows differ from the seed's at the pin: ['one-pr-check.yml']

A line deleted from `.claude/commands/handoff.md`:

    AssertionError: these commands differ from the adapter's at the pin: ['handoff.md']
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT / "governance" / "qm" / "project-seed"
ADAPTER = ROOT / "governance" / "qm" / "adapters" / "claude-code" / "commands"
OWN = "## Setting up, and running the suite"
"""The heading qmcp's own sections start at; everything above it is the seed's."""


def seed_page() -> str:
    """The seed's page as a project carries it: no copying note, and the
    project's name where the seed leaves a placeholder."""
    page = SEED / "ide" / "AGENTS.md"
    assert page.is_file(), (
        "governance/qm is not checked out, so the seed cannot be read: "
        "git submodule update --init governance/qm"
    )
    text = page.read_text(encoding="utf-8")
    return re.sub(r"\A<!--.*?-->\n", "", text, flags=re.S).replace("<name>", "qmcp")


def test_the_agents_page_is_the_seeds_at_the_pin() -> None:
    mine = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert OWN in mine, f"AGENTS.md has no heading {OWN!r}"
    copied = mine[: mine.index(OWN)].rstrip("\n").split("\n")
    seed = seed_page().rstrip("\n").split("\n")
    differs = next(
        (n for n, (a, b) in enumerate(zip(copied, seed, strict=False), start=1) if a != b),
        min(len(copied), len(seed)) + 1 if len(copied) != len(seed) else None,
    )
    assert differs is None, (
        f"AGENTS.md differs from the seed's page at the pin, first at line {differs}"
    )


def test_each_copied_workflow_is_the_seeds_at_the_pin() -> None:
    seeds = sorted((SEED / "ci").glob("*.yml"))
    assert seeds, "the seed at the pin holds no workflow, so nothing was compared"
    copies = [(s, ROOT / ".github" / "workflows" / s.name) for s in seeds]
    held = [(s, c) for s, c in copies if c.is_file()]
    assert held, "no seed workflow is copied here, so nothing was compared"
    stale = [s.name for s, c in held if s.read_bytes().replace(b"\r\n", b"\n")
             != c.read_bytes().replace(b"\r\n", b"\n")]
    assert not stale, f"these workflows differ from the seed's at the pin: {stale}"


def test_each_copied_command_is_the_adapters_at_the_pin() -> None:
    held = [(a, ROOT / ".claude" / "commands" / a.name) for a in sorted(ADAPTER.glob("*.md"))]
    held = [(a, c) for a, c in held if c.is_file()]
    assert held, "no adapter command is copied here, so nothing was compared"
    stale = [a.name for a, c in held if a.read_bytes().replace(b"\r\n", b"\n")
             != c.read_bytes().replace(b"\r\n", b"\n")]
    assert not stale, f"these commands differ from the adapter's at the pin: {stale}"
