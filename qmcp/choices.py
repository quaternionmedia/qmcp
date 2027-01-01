"""The model a person chose to assist each app, and what has used it.

    uv run qmcp localmodel choices
    uv run qmcp localmodel choose <app> <model> --license <SPDX id> --license-page <url> --reason ...
    uv run qmcp localmodel withdraw <app> --reason ...

A choice names one rostered app and one local model, with its digest and its
licence. Rows are appended and never edited; the newest row for an app is what
stands, and an app with none, or whose newest is a withdrawal, is `undecided`.
`qmcp.instructions.act` runs an app's instructions on the model chosen for it,
where the runtime is one that takes a model. `readiness` says whether that
model is served and the one step that makes it so, and `GET /v1/model-ready`
answers with it. `model_to_ask` names the model a
question over HTTP is put to (`qmcp.questions_service`).

The decision is `adr/DRAFT-a-person-chooses-the-model-that-assists-each-app.md`
on the corpus's `project/qmcp` branch.

`docs/app-models.md` is the reference. What this cannot do: say that a model is fit for an app, or who made a choice.
`reason` is what the person said it rests on, in their words.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from qmcp.db.models import AppAnswer, Instruction, ModelChoice
from qmcp.licences import refusal
from qmcp.questions import results

UNDECIDED = "undecided"
CHOSEN = "chosen"

DIGEST = re.compile(r"[0-9a-f]{64}")


class NotChosen(ValueError):
    """A choice that was refused, and why. Nothing was written."""


def family_of(model: str) -> str:
    """`qwen2.5:7b` -> `qwen2.5`: the name a size is one of."""
    return model.split(":", 1)[0]


def forwards(model: str, entry: Mapping[str, Any] | None = None) -> bool:
    """Whether a name the local service answers to is a hosted model it
    forwards to: by its tag, or by what the service says of it."""
    tag = model.partition(":")[2].lower()
    return (tag == "cloud" or tag.endswith("-cloud")
            or bool(entry and (entry.get("remote_host") or entry.get("remote_model"))))


def prepare(project: str, model: str, *, spdx: str | None, page: str | None,
            reason: str | None, names: Iterable[str],
            served: Mapping[str, Mapping[str, Any]] | None,
            digest: str | None = None) -> ModelChoice:
    """The row a choice would write, or `NotChosen` with the reason.

    `served` is what the model service lists, by name, or None where it does
    not answer. A served model's digest is the service's to state; one that is
    not served needs the digest given.
    """
    model = model.strip()
    if project not in tuple(names):
        raise NotChosen(f"{project!r} is not on the roster (governance/qm/ci/workspace.yaml)")
    if not re.fullmatch(r"[^\s:]+:[^\s:]+", model):
        raise NotChosen(f"{model!r} names no size; give the tag too, as in `name:7b`")
    entry = (served or {}).get(model)
    if forwards(model, entry):
        raise NotChosen(f"{model!r} is a hosted model the local service forwards to, and an"
                        " app is assisted by a local one")
    refused = refusal(spdx)
    if refused:
        raise NotChosen(refused)
    if not re.match(r"https?://\S+$", (page or "").strip()):
        raise NotChosen("give the publisher's page the licence was read from, as a URL")
    if not (reason or "").strip():
        raise NotChosen("say what the choice rests on; a choice nobody measured says so")
    stated = entry.get("digest") if entry else None
    if digest and not DIGEST.fullmatch(digest):
        raise NotChosen("a digest is 64 hexadecimal digits, not the short form a listing prints")
    if stated and digest and stated != digest:
        raise NotChosen(f"the service serves {model} at {stated[:12]}, not at {digest[:12]}")
    held = stated or digest
    if not held:
        raise NotChosen(f"{model} is not served here, so its digest is unknown; pull it"
                        " first, or give --digest")
    return ModelChoice(project=project, family=family_of(model), model=model, digest=held,
                       spdx=str(spdx).strip(), license_page=str(page).strip(),
                       reason=str(reason).strip())


def withdrawal(project: str, reason: str | None, standing: ModelChoice | None) -> ModelChoice:
    """The row that returns an app to `undecided`. It repeats what it withdraws,
    so the row reads alone."""
    if standing is None:
        raise NotChosen(f"{project!r} has no choice to withdraw")
    if not (reason or "").strip():
        raise NotChosen("say why it is withdrawn")
    return ModelChoice(project=project, family=standing.family, model=standing.model,
                       digest=standing.digest, spdx=standing.spdx,
                       license_page=standing.license_page, reason=str(reason).strip(),
                       withdrawn=True)


def standing(rows: Iterable[ModelChoice]) -> dict[str, ModelChoice]:
    """The choice in force for each app that has one. `rows` in any order."""
    newest: dict[str, ModelChoice] = {}
    for row in sorted(rows, key=lambda r: r.id or 0):
        newest[row.project] = row
    return {project: row for project, row in newest.items() if not row.withdrawn}


def uses(rows: Iterable[Instruction],
         answers: Iterable[AppAnswer] = ()) -> dict[str, dict[str, int]]:
    """For each project, how many of its instructions ran on each model, read
    from what the runtime reported, and how many questions a person asked of
    it. A measured answer is no use of the app and is not counted. A run whose runtime names no model is
    counted under the runtime's name in brackets, so the sum is every run."""
    counted: dict[str, dict[str, int]] = {}
    for row in rows:
        outcome = (row.detail or {}).get("outcome")
        if not row.project or outcome is None:
            continue
        by = outcome.get("model") or f"[{row.runtime or 'unknown runtime'}]"
        models = counted.setdefault(row.project, {})
        models[by] = models.get(by, 0) + 1
    for answer in answers:
        if answer.run is None:
            models = counted.setdefault(answer.project, {})
            models[answer.model] = models.get(answer.model, 0) + 1
    return counted


def as_data(row: ModelChoice) -> dict[str, Any]:
    return {"model": row.model, "family": row.family, "digest": row.digest,
            "license": row.spdx, "license_page": row.license_page, "reason": row.reason,
            "withdrawn": row.withdrawn, "at": row.created_at.isoformat()}


def board(names: Iterable[str], choices: Iterable[ModelChoice],
          instructions: Iterable[Instruction],
          answers: Iterable[AppAnswer] = ()) -> list[dict[str, Any]]:
    """Every rostered app in the roster's order, undecided ones included, then
    any app with a choice the roster does not name. `measured` is the newest
    measurement of each model for the app, whichever is chosen."""
    answers = tuple(answers)
    stands, used = standing(choices), uses(instructions, answers)
    measured: dict[str, list[dict[str, Any]]] = {}
    for (app, _, _), result in results(answers).items():
        measured.setdefault(app, []).append(result)
    names = tuple(names)
    return [{"project": name, "rostered": name in names,
             "state": CHOSEN if name in stands else UNDECIDED,
             "choice": as_data(stands[name]) if name in stands else None,
             "uses": used.get(name, {}), "measured": measured.get(name, [])}
            for name in (*names, *(p for p in sorted(stands) if p not in names))]


def chosen_for(rows: Any, project: str | None) -> ModelChoice | None:
    """The choice in force for `project` in the database `rows` opens. None in
    a database that has no table for choices: nobody has made one there."""
    from sqlalchemy import inspect
    from sqlmodel import select

    if project is None:
        return None
    with rows() as session:
        if not inspect(session.connection()).has_table(ModelChoice.__tablename__):
            return None
        found = session.exec(select(ModelChoice).where(ModelChoice.project == project)).all()
        session.expunge_all()
    return standing(found).get(project)


def standing_in(rows: Any) -> list[ModelChoice]:
    """The models chosen for other apps, one row for each model and digest, the
    one most apps have first and then the newest. What a project with no choice
    of its own may run on where qmcp's own model is not installed: a person has
    admitted each of them, its licence and its digest, on this machine."""
    from sqlalchemy import inspect
    from sqlmodel import select

    with rows() as session:
        if not inspect(session.connection()).has_table(ModelChoice.__tablename__):
            return []
        made = session.exec(select(ModelChoice)).all()
        session.expunge_all()
    return stand_ins(made)


def stand_ins(made: Iterable[ModelChoice]) -> list[ModelChoice]:
    """`standing_in`'s order, over rows already read."""
    held: dict[tuple[str, str], list[ModelChoice]] = {}
    for row in standing(made).values():
        held.setdefault((row.model, row.digest), []).append(row)
    return [max(group, key=lambda r: r.id or 0) for group in
            sorted(held.values(), key=lambda g: (-len(g), -max(r.id or 0 for r in g)))]


def model_to_ask(about: str, made: Iterable[ModelChoice],
                 served: Mapping[str, Mapping[str, Any]] | None,
                 own: tuple[str, str] | None = None) -> tuple[str, str, str | None]:
    """The model a question about `about` is put to, as `(model, digest,
    chosen_for)`, or `NotChosen` saying why there is none. The rule an act
    follows: the model chosen for `about`; where nobody chose one, qmcp's own
    (`own`, a name and its digest), and `chosen_for` is None; where that is
    not served, one chosen for another app, in `stand_ins`' order. `served`
    is what the model service lists, by name, or None where it does not
    answer. A model is taken only at the digest it was chosen at."""
    from qmcp.localmodel import MODEL, MODEL_DIGEST

    made = tuple(made)
    if served is None:
        raise NotChosen("the local model service does not answer;"
                        " `uv run qmcp localmodel check` says what is here")

    def held(model: str, digest: str) -> bool:
        return (served.get(model) or {}).get("digest") == digest

    choice = standing(made).get(about)
    if choice is not None:
        if not held(choice.model, choice.digest):
            raise NotChosen(f"{choice.model} is chosen for {about} and is not served here at"
                            f" {choice.digest[:12]}")
        return choice.model, choice.digest, about
    name, digest = own or (MODEL, MODEL_DIGEST)
    if held(name, digest):
        return name, digest, None
    for other in stand_ins(made):
        if held(other.model, other.digest):
            return other.model, other.digest, other.project
    raise NotChosen(f"nobody has chosen a model for {about}, and the service serves neither"
                    f" {name} nor a model chosen for another app")


NOT_INSTALLED, STOPPED, NO_MODEL, READY = (
    "not installed", "stopped", "running without the model", "ready")
"""What `readiness` says of the model service, in the order a machine passes
through them."""


def readiness(project: str | None, made: Iterable[ModelChoice],
              served: Mapping[str, Mapping[str, Any]] | None,
              install: tuple[str | None, bool] = (None, True),
              installer: bool = False) -> dict[str, Any]:
    """Whether an act for `project` would find its model, and what to do where
    it would not.

    `model` is what `model_to_ask` names: the model the act would run on now,
    or None. `wanted` is the model that makes it ready: the one chosen for
    `project`, else qmcp's own. `fix` is one step, by `act` (`install`,
    `start` or `pull`), with the command that makes it and the bytes it
    downloads where qmcp knows them; None once `state` is `ready`.

    `served` is what the model service lists, by name, or None where it does
    not answer. `install` is `qmcp.localmodel.installed`'s answer, and
    `installer` whether `winget` is here. Reads what it is handed and nothing
    else.
    """
    from qmcp.localmodel import ENDPOINT, INSTALL, MODEL, MODEL_BYTES, MODEL_DIGEST

    made = tuple(made)
    path, on_path = install
    choice = standing(made).get(project) if project else None
    name, digest = (choice.model, choice.digest) if choice else (MODEL, MODEL_DIGEST)
    size = MODEL_BYTES if (name, digest) == (MODEL, MODEL_DIGEST) else None
    wanted = {"name": name, "digest": digest, "bytes": size,
              "chosen_for": choice.project if choice else None}
    program = "ollama" if path is None or on_path else f'& "{path}"'
    model, why, fix = None, "", None
    try:
        held, at, whose = model_to_ask(project or "this project", made, served)
        model = {"name": held, "digest": at, "chosen_for": whose,
                 "stands_in": whose is not None and whose != project}
        state = READY
        why = (f"{held} is served here at the digest it was chosen at"
               + (f"; it is chosen for {whose} and stands in, since nobody has chosen"
                  f" one for {project or 'this project'} and {MODEL} is not served"
                  if model["stands_in"] else ""))
    except NotChosen as exc:
        why = str(exc)
        if served is not None:
            state = NO_MODEL
            listed = (served.get(name) or {}).get("digest")
            fix = {"act": "pull", "command": f"{program} pull {name}", "bytes": size,
                   "says": (f"Downloads {name}"
                            + (f", about {size / 1e9:.1f} GB" if size else "")
                            + (f". The service holds it at {listed[:12]} and not at"
                               f" {digest[:12]}; this fetches what the name holds now"
                               if listed else ""))}
        elif path is not None:
            state = STOPPED
            fix = {"act": "start", "command": f"{program} serve", "bytes": None,
                   "says": f"Starts the model service at {ENDPOINT}. It downloads nothing"}
        else:
            state = NOT_INSTALLED
            fix = {"act": "install",
                   "command": INSTALL if installer else "uv run qmcp localmodel plan",
                   "bytes": None,
                   "says": ("Installs the model service" if installer else
                            "Prints the commands that install the model service, and"
                            " runs none")}
    return {"project": project, "state": state, "why": why, "model": model, "wanted": wanted,
            "service": {"endpoint": ENDPOINT, "answers": served is not None,
                        "installed": path is not None or served is not None, "path": path},
            "fix": fix}


def _served() -> Mapping[str, Mapping[str, Any]] | None:
    from qmcp.integrations.agents.adapters.ollama import Runtime

    return Runtime().listed()


def _install() -> tuple[tuple[str | None, bool], bool]:
    import shutil

    from qmcp.localmodel import installed

    return installed(), shutil.which("winget") is not None


def register(app: Any, names: Any = None, sessions: Any = None, served: Any = None,
             install: Any = None) -> None:
    """The board over HTTP, read-only: `GET /v1/model-choices`, and one app's
    with every row at `GET /v1/model-choices/{project}`. No route writes a
    choice; a person's command does. `GET /v1/model-ready` is `readiness`
    over HTTP. `served` and `install` default to the local model service and
    this machine; a test hands in its own."""
    from fastapi import HTTPException
    from fastapi.concurrency import run_in_threadpool
    from sqlmodel import select

    if sessions is None:
        from qmcp.db import get_session
        sessions = get_session

    def known() -> tuple[str, ...]:
        from qmcp.instructions import roster_names

        return tuple(names() if names is not None else roster_names())

    @app.get("/v1/model-choices")
    async def model_choices() -> dict[str, Any]:
        """Every rostered app, the model chosen for it, and what has run."""
        async with sessions() as session:
            made = (await session.execute(select(ModelChoice))).scalars().all()
            ran = (await session.execute(select(Instruction))).scalars().all()
            answered = (await session.execute(select(AppAnswer))).scalars().all()
        apps = board(known(), made, ran, answered)
        return {"apps": apps, "count": len(apps)}

    @app.get("/v1/model-choices/{project}")
    async def model_choice(project: str) -> dict[str, Any]:
        """One app, with every choice made for it, newest first."""
        async with sessions() as session:
            made = (await session.execute(select(ModelChoice).where(
                ModelChoice.project == project))).scalars().all()
            ran = (await session.execute(select(Instruction).where(
                Instruction.project == project))).scalars().all()
            answered = (await session.execute(select(AppAnswer).where(
                AppAnswer.project == project))).scalars().all()
        row = next((r for r in board(known(), made, ran, answered) if r["project"] == project), None)
        if row is None:
            raise HTTPException(status_code=404, detail=f"{project!r} is not on the roster")
        history = [as_data(r) for r in sorted(made, key=lambda r: r.id or 0, reverse=True)]
        return {**row, "history": history}

    @app.get("/v1/model-ready")
    async def model_ready(project: str | None = None) -> dict[str, Any]:
        """Whether an act for `project` would find its model on the local
        service, and the one step that makes it so where it would not. With
        no `project`, an act for a project nobody chose a model for. It
        starts, installs and pulls nothing."""
        async with sessions() as session:
            made = (await session.execute(select(ModelChoice))).scalars().all()
        listed = await run_in_threadpool(served or _served)
        found, installer = await run_in_threadpool(install or _install)
        return readiness((project or "").strip() or None, made, listed, found, installer)
