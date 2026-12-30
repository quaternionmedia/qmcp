# The model that assists each app

A person chooses one local model for each app on the roster. qmcp holds the
choice, runs the app's instructions on that model, and counts what ran.
`walkthrough/13-a-person-chooses-each-apps-model.md` runs what this page
describes, and `qmcp.choices` is the module.

## Choosing

```bash
uv run qmcp localmodel choices                 # every app, undecided ones included
uv run qmcp localmodel choices --app <name>    # one app, with every choice made for it
uv run qmcp localmodel choose <name> <model:tag> --license <SPDX id> \
    --license-page <url> --reason "what the choice rests on"
uv run qmcp localmodel withdraw <name> --reason "why"
```

An app nobody has chosen for reads `undecided`, and its instructions run on
`qmcp.localmodel.MODEL`. A choice replaces the one before it; every row is
kept. Nothing is pulled and nothing runs when a choice is made.

A choice is refused, and nothing is written, when:

- the app is not on the roster, `governance/qm/ci/workspace.yaml`;
- the name has no tag, since a licence and a digest belong to one size;
- the name is a hosted model the local service forwards to;
- the licence is missing or not admitted;
- the publisher's page or the reason is missing;
- the digest given is not the one the service holds, or the service does not
  hold the model and no digest is given.

A choice belongs to the machine it is made on. It is a row in that machine's
database and is never committed, because the size that runs well is a fact
about the machine.

## The licence

A model's weights are a component, and a component's licence is OSI-approved
or FSF-free. `qmcp/licences.json` is the list of SPDX identifiers that meet
that, generated from SPDX's own data and never typed:

```bash
python -m qmcp.licences <SPDX's licenses.json>
```

One family can carry several licences, so the identifier is the one stated for
the exact model and size. qmcp checks that the identifier is admitted. It
cannot check that it is the one the publisher states; `--license-page` records
where a person read it.

## What an act does with it

`--runtime local` takes the model chosen for the instruction's project. The
written consent on the human queue names it. A service that does not hold that model,
or holds another one under its name, ends the act before anybody is asked. A
runtime that takes no model, such as a coding assistant's command line, runs
as it does without a choice, and is counted under its own name in brackets.

## Reading it from another program

`GET /v1/model-choices` lists every app with its state, its choice and its
counts, and `GET /v1/model-choices/{project}` adds every row. Both are
served on loopback only. No route writes a choice.

## What it does not do

- It does not say that a model is fit for an app. `reason` is the person's.
- It does not count a model an app calls itself, without qmcp.
- It does not say who made a choice.
