"""Which act a tool call says it was made in.

A caller may name an instruction in its request, as the id of the act the call
is part of. The server sets it here around the tool's run, and a tool that
cares reads it. The id is the caller's word, as a call's door is: a tool that
acts on it checks the server's own record of that instruction and takes
nothing else on trust.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_ACT: ContextVar[str | None] = ContextVar("qmcp_tool_act", default=None)


@contextmanager
def acting(instruction_id: str | None) -> Iterator[None]:
    """Run a tool as part of the act of `instruction_id`, or of none."""
    token = _ACT.set(instruction_id or None)
    try:
        yield
    finally:
        _ACT.reset(token)


def current_act() -> str | None:
    """The instruction the running tool call named as its act, or None."""
    return _ACT.get()


__all__ = ["acting", "current_act"]
