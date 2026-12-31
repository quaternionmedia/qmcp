# 15 — Agents check one claim, and the row says where they disagree

`09` acts on an instruction with one runtime. A topology puts several local
agents behind the same consent. `topology-crosscheck` asks each of them,
separately, whether the project's files support one claim, and counts only an
answer that cites a file the agent read. The agents on this page are scripted,
so no model runs:

    >>> import tempfile
    >>> from pathlib import Path
    >>> from qmcp.client import MCPClient
    >>> from qmcp.db.models import Instruction, InstructionSource
    >>> from qmcp.instructions.act import act, rows_at
    >>> from qmcp.integrations.agents import AgentOutcome
    >>> from qmcp.integrations.agents.topologies import topology_named
    >>> from qmcp.spend import Budget
    >>> from qmcp.testing import throwaway_server

    >>> root = Path(tempfile.mkdtemp())
    >>> server = throwaway_server(root / "queue.db")
    >>> client = MCPClient(base_url=server.__enter__())
    >>> rows = rows_at(root / "queue.db")
    >>> with rows() as session:
    ...     session.add(Instruction(id="the-claim", text="The reader cannot write.",
    ...                             project="qmcp", source=InstructionSource.PAGE))
    ...     session.commit()

    >>> class Agent:
    ...     says = iter(["VERDICT: YES\nEVIDENCE: README.md | it lists read tools only",
    ...                  "VERDICT: NO\nEVIDENCE: README.md | one tool saves a file",
    ...                  "VERDICT: YES\nEVIDENCE: README.md | nothing there writes"])
    ...     def run(self, brief, on_event=None):
    ...         return AgentOutcome(text=next(self.says), exit_code=0, spent=0, detail={
    ...             "model_calls": 1, "read": ["read_file(README.md)"]})

The person approves on the queue, once, for the whole topology. The request
they read holds each agent's exact prompt and the ceiling on model requests:

    >>> def approve(_seconds):
    ...     (waiting,) = client.list_human_requests(status_filter="pending")
    ...     print("Budget: one topology run" in waiting.prompt)
    ...     _ = client.submit_human_response(waiting.id, "approve")
    >>> done = act("the-claim", topology_named("topology-crosscheck", "The reader cannot write.",
    ...                                        "qmcp", client, Agent),
    ...            Budget(authorised=1), client=client, rows=rows, cwd=root, sleep=approve,
    ...            poll_interval=0.0)
    True

The row, as `GET /v1/instructions/{id}` serves it, holds every answer and the
sides they took:

    >>> outcome = client.get_instruction("the-claim")["detail"]["outcome"]
    >>> for answer in outcome["answers"]:
    ...     print(answer["name"], "|", answer["verdict"], "|", answer["reason"])
    checker 1 | yes | README.md: it lists read tools only
    checker 2 | no | README.md: one tool saves a file
    checker 3 | yes | README.md: nothing there writes
    >>> outcome["disagreement"]
    {'split': True, 'yes': ['checker 1', 'checker 3'], 'no': ['checker 2'], 'none': []}

    >>> client.close()
    >>> _ = server.__exit__(None, None, None)

## What this page does not claim

That the majority is right. The agents are one model asked in different words,
so they can be wrong together, and the row reports votes without deciding.
