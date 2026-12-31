"""The topology an act runs, by the name a page or a command gives it.

`topology-crosscheck` is the built-in cross-check: independent local checkers
each asked whether the project's files support one claim. Any other name is a
design saved for the instruction's project, run as it is saved. Both are
runtimes to `qmcp.instructions.act`, so the consent, the budget and the record
are the ones every act has.

These names are kept out of `runtime_names()`: a runtime there is built from
its name alone, and a topology needs the instruction it is about.

What this cannot do: create or change a design. The only operation it makes of
a saved design is a run.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, Self

from qmcp.integrations.agents import AgentRuntime
from qmcp.integrations.agents.crosscheck import NAME as CROSSCHECK
from qmcp.integrations.agents.crosscheck import CrossCheckRuntime
from qmcp.integrations.agents.topology_design import TopologyDesignRuntime


class _OnTheChosenModel:
    """Every agent on the model a person chose for the project, at its digest.

    `qmcp.instructions.act` reads the choice, asks `ready` before it asks
    anybody for consent, and names the model in the request.
    """

    runtime_factory: Callable[[], Any]

    def with_model(self, model: str, digest: str) -> Self:
        built = self.runtime_factory
        chosen = copy.copy(self)
        chosen.runtime_factory = lambda: built().with_model(model, digest)
        return chosen

    def ready(self) -> str | None:
        """What the agents' runtime is missing. One that cannot say has nothing to report."""
        ready = getattr(self.runtime_factory(), "ready", None)
        return ready() if ready else None


class CrossCheck(_OnTheChosenModel, CrossCheckRuntime):
    """The built-in cross-check, on the project's model."""


class SavedTopology(_OnTheChosenModel, TopologyDesignRuntime):
    """One run of a saved design, on the project's model."""


def claim_of(text: str) -> str:
    """The claim an instruction gives the cross-check: what follows its spoken
    phrase where the text opens with one, else the whole text."""
    from qmcp.integrations.voice import vocabulary

    spoken = vocabulary.match_topology(text)
    return spoken.prompt if spoken and spoken.name == "crosscheck" else text.strip()


def topology_named(name: str, text: str, project: str | None, client: Any,
                   runtime_factory: Callable[[], AgentRuntime] | None = None) -> AgentRuntime:
    """The runtime that takes `text` through the topology `name`.

    `client` reads a saved design from the server that holds it, and
    `runtime_factory` builds each agent, the bounded local reader when it is
    not given. Raises `ValueError` for a design that cannot run and
    `httpx.HTTPError` for one that cannot be read; both before any consent is
    asked.
    """
    agents = {"runtime_factory": runtime_factory} if runtime_factory else {}
    if name == CROSSCHECK:
        return CrossCheck(claim_of(text), **agents)
    if not project:
        raise ValueError("a saved topology belongs to a project, and the instruction's"
                         " project is unresolved")
    from qmcp.integrations.voice.vocabulary import TopologyCommand

    command = TopologyCommand(action="run", project=project.lower(), name=name.lower(),
                              prompt=text.strip())
    return SavedTopology(client, command, **agents)


__all__ = ["CROSSCHECK", "claim_of", "topology_named"]
