# 13 — A person chooses each app's model

Everything on this page runs. It is executed by the ordinary test command, so
an example that stops being true fails the build rather than sitting here
misleading somebody.

Each app is helped by one local model that a person chose for it. This page
makes a choice, shows the ones that are refused, and runs an instruction on
the model chosen. The model service is a stand-in that lists two models and
answers as told, so nothing is downloaded and no model runs.

    >>> import json, tempfile
    >>> from pathlib import Path
    >>> import httpx
    >>> from qmcp.choices import NotChosen, board, chosen_for, prepare, withdrawal
    >>> from qmcp.client import MCPClient
    >>> from qmcp.db.models import Instruction, InstructionSource
    >>> from qmcp.instructions.act import act, rows_at
    >>> from qmcp.integrations.agents.adapters.ollama import Runtime
    >>> from qmcp.localmodel import MODEL, MODEL_DIGEST
    >>> from qmcp.spend import Budget
    >>> from qmcp.testing import throwaway_server

    >>> root = Path(tempfile.mkdtemp())
    >>> server = throwaway_server(root / "queue.db")
    >>> client = MCPClient(base_url=server.__enter__())
    >>> rows = rows_at(root / "queue.db")

    >>> held = {MODEL: MODEL_DIGEST, "reader:4b": "4" * 64}
    >>> asked = []
    >>> def service(request):
    ...     if request.url.path == "/api/tags":
    ...         return httpx.Response(200, json={"models": [
    ...             {"name": name, "digest": digest} for name, digest in held.items()]})
    ...     asked.append(json.loads(request.content)["model"])
    ...     return httpx.Response(200, json={"message": {"content": "Three sites."}})
    >>> local = Runtime(client=httpx.Client(transport=httpx.MockTransport(service)))

## Nobody has chosen, and the board says so

    >>> roster = ("apothecary", "rad")
    >>> for app in board(roster, [], []):
    ...     print(app["project"], app["state"])
    apothecary undecided
    rad undecided

## A choice that cannot stand is refused

The licence is that of the exact model and size, by SPDX identifier. One that
is not open is refused, and so is an absent one:

    >>> def choose(model="reader:4b", spdx="Apache-2.0"):
    ...     return prepare("apothecary", model, spdx=spdx, page="https://example.org/reader",
    ...                    reason="not measured yet", names=roster, served=local.listed())
    >>> def refused(**given):
    ...     try:
    ...         choose(**given)
    ...     except NotChosen as why:
    ...         print(why)
    >>> refused(spdx="llama3.1")
    'llama3.1' is not among the licences admitted (OSI-approved or FSF-free, by SPDX identifier)
    >>> refused(spdx=None)
    no licence was given; give its SPDX identifier, as the publisher states it

So is a hosted model that answers through the local service:

    >>> refused(model="reader:cloud")
    'reader:cloud' is a hosted model the local service forwards to, and an app is assisted by a local one

## A choice carries the digest the service states

    >>> def write(row):
    ...     with rows() as session:
    ...         session.add(row)
    ...         session.commit()
    >>> write(choose())
    >>> chosen = chosen_for(rows, "apothecary")
    >>> chosen.model, chosen.digest[:12], chosen.spdx, chosen.reason
    ('reader:4b', '444444444444', 'Apache-2.0', 'not measured yet')

## The act runs on it, once a person approves

The consent names the model. It is answered here by voice, with the person's
word stood in for:

    >>> class Hears:
    ...     def listen(self, duration=5.0, *, pause_ms=None): return "approve", "take.wav"
    >>> class Says:
    ...     def speak(self, text, out_path=None): return "out.wav"
    >>> def ask(name):
    ...     write(Instruction(id=name, text="How many sites are there?",
    ...                       project="apothecary", source=InstructionSource.TYPED))
    ...     return act(name, local, Budget(authorised=1), client=client, rows=rows,
    ...                cwd=root, stt=Hears(), tts=Says(), poll_interval=0.05)
    >>> ask("first").status
    'done'
    >>> set(asked)
    {'reader:4b'}
    >>> request, _ = client.get_human_request("instruction-first")
    >>> "model reader:4b, chosen for this project" in request.prompt
    True

The count is read from what the runtime reported:

    >>> with rows() as session:
    ...     board(roster, [chosen], [session.get(Instruction, "first")])[0]["uses"]
    {'reader:4b': 1}

## A model that changed under its name is not run

The service now holds another model under the same name. Nobody is asked to
approve it, and nothing runs:

    >>> held["reader:4b"] = "5" * 64
    >>> asked.clear()
    >>> changed = ask("second")
    >>> changed.status, changed.request_id, asked
    ('recorded', None, [])

## Withdrawn is undecided again

    >>> write(withdrawal("apothecary", "the model changed", chosen))
    >>> chosen_for(rows, "apothecary") is None
    True

    >>> client.close()
    >>> _ = server.__exit__(None, None, None)

## What this page does not claim

That any model is fit to help apothecary. The choice says it is not measured,
and a stand-in answered. Putting an app's questions to a real model on a real
machine is a person's run, and its result is what the next choice's reason
names.
