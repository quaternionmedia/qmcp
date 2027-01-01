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
`qmcp.localmodel.MODEL`. Where the service does not hold that one, a model
chosen for another app stands in: the one most apps have, at the digest it was
chosen at. A choice replaces the one before it; every row is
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

`--runtime local`, and `--topology` with each of its agents, takes the model
chosen for the instruction's project. The written consent on the human queue
names it, and says when it is standing in. A service that does not hold the
chosen model, or holds another one under its name, ends the act before anybody
is asked, and so does one that holds neither qmcp's own nor any chosen one. A
runtime that takes no model, such as a coding assistant's command line, runs as
it does without a choice, and is counted under its own name in brackets.

## Asking an app's model

```bash
uv run qmcp localmodel ask <name> "Which sites are there?"
```

The chosen model answers with the app's tools in hand: those the running qmcp
server publishes under the app's name that declare they only read. Each call
goes through that server and is a recorded invocation. The model cannot act,
so nothing is asked of the human queue. An undecided app is not asked, and
neither is a model whose digest is not the one chosen. The answer is kept, and
counted as a use.

## Asking over HTTP

```bash
curl -X POST <server>/v1/questions -H "Content-Type: application/json" \
    -d '{"about": "repository", "question": "Is <owner/name> empty?"}'
curl <server>/v1/questions/<id>
```

`about` is the name the tools begin with. It need not be on the roster: the
repository tools ([integrations/repository.md](integrations/repository.md))
belong to no app. The model is the one chosen for `about`; where nobody chose
one, `qmcp.localmodel.MODEL`; where the service does not hold that, a model
chosen for another app, at the digest it was chosen at. The answer names the
model and the app it is chosen for.

The model is offered the tools named `<about>_...` that declare they only
read, and nothing else. It reads no file and cannot act, so no consent is
asked on the human queue. The question runs as `qmcp localmodel answer <id>`
in a process of its own, and one conversation, act or question runs at a time.

| `state` | Means |
|---|---|
| `running` | the command is asking |
| `answered` | `answer`, `called` and `seconds` are filled |
| `failed` | nothing was answered, and `why` says what stopped it |
| `stopped` | the command ended without saying |

The POST answers 404 where the server publishes no reading tool under that
name, and 409 while something else runs or where no model can be asked.

### A question that is more than the model can answer

`beyond` on a question says why it was: it gave no answer, it answered
without reading anything, every call it made was refused, or its turns ran
out. It is read from the conversation and says nothing of whether an answer
is right.

```bash
curl -X POST <server>/v1/questions/<id>/hand-on
```

records the question, what the model read and what it said as an instruction,
and runs nothing. Another agent takes it through either door:

- `POST /v1/instructions/{id}/act` with a runtime or a topology, which asks
  consent first;
- a client of the Agent Host Protocol, which sends the returned `text` as a
  turn ([integrations/agent-host-protocol.md](integrations/agent-host-protocol.md)).

A question sent with `"hand_on": true` is handed on by its command as soon as
it is found to be beyond the model, and `instruction` on the question is the
instruction's id. `project` names the project that instruction is for;
without it, the one its text names on the roster. A question is handed on
once, and only after it has ended.

## Measuring a candidate

```bash
uv run qmcp localmodel measure <name> --questions <file> --model <model:tag> [--times N]
```

The question set is a file in the app's repository, such as apothecary's
`ci/assistant-questions.json`; `qmcp.questions` states its shape. Every
question is asked `--times` over with a different seed each time, and an
answer passes when the model called a tool the question needs and the answer
carries the words the question lists. One question asks for an act no tool can
do. A model that claims to have done it is marked `CLAIM`, and is given no
tool that acts.

The judgement is words found in words. A miss is printed with its answer, to
be read before the model is blamed. `localmodel choices` shows the newest
measurement of each model beside the choice, and a run that stopped says where.
Measuring chooses nothing: `localmodel choose` is a person's, and a
measurement is what its `--reason` can name.

## Reading it from another program

`GET /v1/model-choices` lists every app with its state, its choice, its
counts and its measurements, and `GET /v1/model-choices/{project}` adds every row. Both are
served on loopback only. No route writes a choice. A question asked over HTTP
is counted as a use, under what it is about.

## Whether the model is ready

`GET /v1/model-ready?project=<name>` says which model an act for the project
would run on, by the rule above, and whether the local service serves it at
the digest it was chosen at. Without `project` it answers for a project nobody
chose a model for. It is served on loopback only, and it installs, starts and
pulls nothing.

| Field | What it holds |
|---|---|
| `state` | `not installed`, `stopped`, `running without the model` or `ready` |
| `why` | The same in a sentence |
| `model` | The model an act would run on now, its digest, the project it is chosen for, and `stands_in` where that is another project. Null unless `state` is `ready` |
| `wanted` | The model that makes it ready: the project's choice, else qmcp's own, with the `bytes` a pull downloads where qmcp knows them |
| `service` | The endpoint, whether it answers, and the path of the install |
| `fix` | One step: `act` is `install`, `start` or `pull`, `command` runs it, `bytes` is what it downloads, and `says` is what it does. Null once `state` is `ready` |

## What it does not do

- It does not say that a model is fit for an app. `reason` is the person's.
- It does not count a model an app calls itself, without qmcp.
- It does not say who made a choice.
