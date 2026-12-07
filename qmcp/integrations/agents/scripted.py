"""A runtime that does what its script says and spends nothing.

For tests, walkthroughs and the offline check. It answers with the text and
exit code it was built with, keeps every brief it was given, and reports
`spent` as zero -- a real count here, because nothing was called. It is a
runtime in every respect the contract names, so the path from consent to
record is exercised end to end without an agent, a model or a bill, and the
brief it keeps is how a test sees what continuity qmcp handed over.

An instruction may itself be a script of tool calls. Each line of the form

    call <tool> <JSON object>

is one call to a tool of the qmcp the brief hands over (`Brief.tools`), made
in order through `POST /v1/tools/<tool>`, naming the brief's door and the
instruction whose act this is, where the brief names one. The
answer is then the last call's result as JSON, and every call is listed in
the outcome's `detail`. A call the server answers with an error ends the run
with that error and exit code 1, as does a script handed no tools. An
instruction with no such line is answered as configured.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from qmcp.integrations.agents import SCRIPTED, AgentOutcome, Brief, OnEvent

CALL = "call"
"""The word a line of a script begins with."""

CALL_SECONDS = 60.0


class ScriptError(ValueError):
    """A line that begins as a call and is not one."""


def script_of(instruction: str) -> list[tuple[str, dict[str, Any]]]:
    """The tool calls an instruction scripts, in order: `(tool, input)` for each
    `call <tool> <JSON object>` line. The JSON may be left out for no input.

    Raises `ScriptError` for a call line that names no tool or whose input is
    not a JSON object.
    """
    calls = []
    for line in instruction.splitlines():
        words = line.strip().split(None, 2)
        if not words or words[0] != CALL:
            continue
        if len(words) < 2:
            raise ScriptError(f"a call names a tool: {line.strip()!r}")
        try:
            given = json.loads(words[2]) if len(words) > 2 else {}
        except ValueError as exc:
            raise ScriptError(f"the input of {words[1]} is not JSON: {exc}") from None
        if not isinstance(given, dict):
            raise ScriptError(f"the input of {words[1]} is not a JSON object")
        calls.append((words[1], given))
    return calls


class ScriptedRuntime:
    """Answers as configured; records what it was given."""

    name = SCRIPTED

    def __init__(self, text: str = "done, as scripted", exit_code: int = 0) -> None:
        self.text = text
        self.exit_code = exit_code
        # Every brief, in order. A test asserts on this to show what ran, what
        # history it was handed, and, more often, that nothing ran at all.
        self.briefs: list[Brief] = []

    @property
    def calls(self) -> list[dict[str, str]]:
        """The briefs as plain values: the instruction and the directory."""
        return [{"instruction": b.instruction, "cwd": str(b.cwd)} for b in self.briefs]

    def run(self, brief: Brief, on_event: OnEvent | None = None) -> AgentOutcome:
        self.briefs.append(brief)
        if on_event:
            on_event("started", f"{SCRIPTED} in {brief.cwd}")
        text, exit_code, made = self._follow(brief, on_event)
        if on_event:
            on_event("finished", str(exit_code))
        return AgentOutcome(text=text, exit_code=exit_code, elapsed_seconds=0.0, spent=0,
                            argv=(SCRIPTED,), detail={"tool_calls": made} if made else {})

    def _follow(self, brief: Brief,
                on_event: OnEvent | None) -> tuple[str, int, list[dict[str, Any]]]:
        """The script in the brief's instruction, run: the answer, the exit code
        and each call made."""
        made: list[dict[str, Any]] = []
        try:
            script = script_of(brief.instruction)
        except ScriptError as wrong:
            return str(wrong), 1, made
        if not script:
            return self.text, self.exit_code, made
        if brief.tools is None:
            return "the script calls a tool, and this act was handed no tools", 1, made
        result: Any = None
        with httpx.Client(base_url=brief.tools.url, timeout=CALL_SECONDS) as server:
            for tool, given in script:
                if on_event:
                    on_event("output", f"{CALL} {tool}")
                try:
                    response = server.post(f"/v1/tools/{tool}",
                                           json={"input": given, "door": brief.tools.door,
                                                 "act": brief.tools.act})
                    answered = response.json() if response.status_code == 200 else {
                        "error": f"qmcp answered {response.status_code} for {tool}: "
                                 f"{response.text[:300]}"}
                except (httpx.HTTPError, ValueError) as exc:
                    answered = {"error": f"qmcp could not be asked for {tool}: {exc}"}
                made.append({"tool": tool, "invocation_id": answered.get("invocation_id"),
                             "error": answered.get("error")})
                if answered.get("error"):
                    return str(answered["error"]), 1, made
                result = answered.get("result")
        return json.dumps(result, sort_keys=True), 0, made
