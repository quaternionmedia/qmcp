"""Whether a model's licence is one this organisation admits.

    python -m qmcp.licences <licenses.json>

The rule is `governance/qm/records/DRAFT-open-license-exclusion-and-upstream-remediation.md`:
a component carries a licence that is OSI-approved or FSF-free, and a model's
weights are a component. The identifiers admitted are `licences.json`, written
by the command above from SPDX's own `licenses.json`, with its version and the
criterion beside them. Changing the list is running it again and committing
the difference.

What this cannot do: know that an identifier is the one the publisher states.
The person who gives it gives the page it was read from.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

ALLOWLIST = Path(__file__).with_name("licences.json")

CRITERION = "isOsiApproved or isFsfLibre, and not isDeprecatedLicenseId"


def generate(spdx: dict) -> dict:
    """The allowlist SPDX's document yields. An empty one is an error: it would
    refuse every model, for a reason that is the input's."""
    admitted = sorted(
        entry["licenseId"] for entry in spdx["licenses"]
        if (entry.get("isOsiApproved") or entry.get("isFsfLibre"))
        and not entry.get("isDeprecatedLicenseId"))
    if not admitted:
        raise ValueError("no identifier met the criterion; is this SPDX's licenses.json?")
    return {
        "source": "https://github.com/spdx/license-list-data, json/licenses.json",
        "version": spdx["licenseListVersion"],
        "released": spdx["releaseDate"][:10],
        "criterion": CRITERION,
        "admitted": admitted,
    }


@lru_cache
def admitted() -> frozenset[str]:
    return frozenset(json.loads(ALLOWLIST.read_text(encoding="utf-8"))["admitted"])


def refusal(identifier: str | None) -> str | None:
    """None for an admitted identifier; otherwise why it is refused. Total:
    an absent, unknown or misspelt one is a refusal and never a pass."""
    given = (identifier or "").strip()
    if not given:
        return "no licence was given; give its SPDX identifier, as the publisher states it"
    if given in admitted():
        return None
    near = next((known for known in admitted() if known.lower() == given.lower()), None)
    if near is not None:
        return f"{given!r} is not an SPDX identifier; {near!r} is"
    return (f"{given!r} is not among the licences admitted (OSI-approved or FSF-free, by"
            " SPDX identifier)")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m qmcp.licences <SPDX's licenses.json>", file=sys.stderr)
        return 2
    made = generate(json.loads(Path(argv[0]).read_text(encoding="utf-8")))
    ALLOWLIST.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(made['admitted'])} identifiers from SPDX {made['version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
