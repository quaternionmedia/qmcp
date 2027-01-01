# Voice Integration

Speech reaches qmcp three ways, over one seam. A pending human-in-the-loop
request can be answered by speaking, instead of by typing `qmcp human
respond`: the prompt is spoken aloud, the reply is transcribed, and the
transcribed answer is submitted to the same HITL API a typed answer goes
through — so the audit trail does not distinguish the two except by
`responded_by`. An instruction can be spoken, recorded against a project, and
acted on behind consent asked aloud ("An instruction is recorded, not run" and
the sections after it). And one standing conversation does both, so that once
two servers start nothing is typed ("Talking to qmcp").
`docs/voice-loop-demo.md` is the loop's onboarding and cookbook.

## Overview

| QMCP provides | vox provides |
|---|---|
| The HITL queue, its API and its audit trail | The speech seam: an engine contract, a client, and synthesis |
| `VoiceApprovalLoop`, which turns a transcript into a response | `EngineContract`, `HttpSTT`, `VoiceSession` |
| The retry budget and the yes/no parse | The engine contract and a deterministic stand-in for it |
| The instruction inbox, the act behind consent, and the standing conversation | The same client and synthesizer, for every take and every sentence |

Speech-to-text is not performed locally. `vox.HttpSTT` is an HTTP client
against whatever engine an `EngineContract` describes, and it is that engine's
machine whose microphone is used. vox names no engine; `vox.adapters.joe` is
the contract for the one used here. Text-to-speech is local and offline.

```
prompt --> vox TTS --> speaker
                                 microphone --> speech engine --> transcript
                                                                      |
                                                     parse_yes_no  <--+
                                                                      |
                                              qmcp HITL response  <---+
```

## Installation

vox is vendored as a git submodule at `vendor/vox` and pinned deliberately rather
than floated:

```bash
git submodule update --init vendor/vox
uv sync --all-extras
```

vox and `pyttsx3` are **default dependencies**, not an extra: any `uv sync`
installs them, and none removes them. `--all-extras`
rather than `--extra dev` for the rest: the latter omits `pydantic-ai` and
other extras, and the resulting ImportError in unrelated tests reads as a
code regression rather than as a missing dependency. The submodule line
comes first either way: `vox` is a path dependency, and a sync on a fresh
clone exits 2 while the directory is empty.

On Windows, a server started with `uv run qmcp serve` holds
`Scripts/qmcp.exe`, so a sync that has to reinstall qmcp fails with *os
error 32* while it runs. That happens after pulling a change to qmcp's own
dependencies, when the server needs restarting anyway: stop it, sync, and
start it again.

`qmcp.integrations.voice` is structurally typed against vox's shape and does
not import it, so qmcp imports even where vox is absent. Only running
`VoiceApprovalLoop` against real backends requires it.

## Usage

```python
from qmcp.integrations.voice import VoiceApprovalLoop
from vox import HttpSTT
from vox.adapters import JOE
from vox.adapters.pyttsx3 import Pyttsx3TTS

stt = HttpSTT("http://127.0.0.1:8000", contract=JOE)
loop = VoiceApprovalLoop(stt=stt, tts=Pyttsx3TTS())
loop.run_once("deploy-001")   # answer one pending request
loop.run_forever()            # keep answering as new ones arrive
```

From the CLI, alongside `qmcp human list` and `qmcp human respond`:

```bash
uv run qmcp human voice deploy-001     # answer that request
uv run qmcp human voice                # answer whatever is oldest and pending
uv run qmcp human voice --forever      # keep answering; Ctrl+C to stop
uv run qmcp human voice --engine joe   # which vox.adapters entry to talk to
```

The engine must be reachable. `vox doctor` reports which of the three
preconditions is missing — engine unreachable, no microphone on the engine's
machine, or synthesis failing — rather than failing partway through a
recording.

**joe serves its microphone only once it is let.** A fresh joe serves its
media API alone. Start it with both:

```bash
uv run joe dev --allow microphone --allow transcripts
```

| Flag | In joe's environment | Lets joe |
|---|---|---|
| `--allow microphone` | `JOE_ALLOW_MICROPHONE=1` | serve its microphone |
| `--allow transcripts` | `JOE_ALLOW_TRANSCRIPTS=1` | show the conversation on its page |

joe has no authentication; its `docs/security.md` says what each lets in to
whatever reaches its port. Before anything is spoken, `human voice` asks the
engine's health and refuses, naming the setting, when joe says its microphone
is off (`allowed.microphone`). A joe without those settings does not say, and
is taken as answering.

A page can start the same thing over HTTP, which is how joe's front end
offers "Answer by voice" for what is waiting:

| Route | What it does |
|---|---|
| `POST /v1/human/requests/{id}/voice` | asks that request aloud on this machine; `202` once started, `404` for no such request, `409` for one not waiting or while another conversation runs |
| `GET /v1/human/voice` | whether a conversation is running, and how the last one ended: its exit code and the last lines it printed |

The conversation runs as `qmcp human voice <id>` in a process of its own, so
it carries the same preflight and messages as the command, and the
synthesizer gets a process's main thread, which it needs on Windows. One runs
at a time. `QMCP_VOICE_ENGINE` and `QMCP_VOICE_ENGINE_URL` choose the engine.
Both routes are served only when the server is bound to loopback: a caller
elsewhere has no business making this machine speak and listen.

**Typed to answer by voice: two commands**, one per server —
`uv run joe dev --allow microphone --allow transcripts` in joe's checkout and
`uv run qmcp serve` here. Everything after that happens
in joe's page. **Typed to talk to qmcp: the same two**, with `--converse` on the
second; everything after that is spoken ("Talking to qmcp", below). The count is
kept here because a rise without a stated reason is a regression
(`governance/qm/records/DRAFT-clis-are-for-machines-and-debugging.md`).

## Which microphone

Recording happens on the engine's machine, and its default input is often
not a microphone. One workstation here lists twenty inputs across four host
APIs, with the same microphone appearing four times under a byte-identical
name, and the default is a capture card.

One command, in the engine's own checkout — the engine owns its microphone:

```bash
uv run joe voice setup
```

It counts down and tries every input while you keep talking. Loudness picks
the microphone; among that microphone's entries, the host API decides. WDM-KS
bypasses the system mixer and so reads loudest, and it is also where inputs
open and return garbage, so it is tried last. It finishes by transcribing a
sentence you say, and saves only an entry that recorded it, moving on to the
next entry that heard you when one cannot open.

The choice is saved in the engine's checkout and read at record time, so a
running backend uses it on its next recording with no restart and no
environment variable. `uv run joe voice devices` marks it; `JOE_INPUT_DEVICE`,
where set in the backend's environment, still overrides it.

A name fragment matching several devices is refused rather than guessed.
Devices that open and return samples outside `[-1, 1]` are refused too —
some do, and a level meter reads that as the loudest input on the machine.

## Which voice

The prompt is spoken by a `vox` synthesizer, and there are three:

| backend | audible | needs installing | transcribable |
|---|---|---|---|
| `recording` | no | nothing | only by vox's own engine |
| `formant` | yes | nothing | no |
| `pyttsx3` | yes | a system voice | yes |

`pyttsx3` is what this uses and what a spoken prompt should use: `formant`
is audible but whisper cannot read it, which matters if a loop ever
transcribes its own output. `vox.synth.SPEECH_IS_NOT_TRANSCRIBABLE` carries
the measurement.

## How a spoken answer becomes a response

It is a closed-choice dialog in the shape VoiceXML gives one: the request's
own `options` are the grammar, and the prompt says them — a request carrying
`["approve", "hold"]` is spoken as *"Launch the audit? Approve or
hold?"*

`parse_yes_no` normalizes casing and punctuation before matching, because a
transcript carries both ("Yes.", "Yeah, go ahead."). Negatives are
matched before positives, so "no, don't" is not read as a stray positive.
`choose_option` maps a yes or no onto the options **by reading them**, not by
their position: a request carrying `["reject", "approve"]` records a spoken
"yes" as `approve`.

An answer that is neither yes nor no is matched against the options by name
(`match_option`), so "hold" answers `["approve", "hold"]` and "wait" answers
`["ship it", "wait"]`. Naming none, or more than one, is no match.

Each closed question tells the speech engine the words its answer is expected
to be (`listen(hint=...)`; joe hands them to its transcriber as a prompt) and
announces them as the `speaking` state's `options`, which joe's page offers as
numbered buttons and keys. A prompt echoed back on unclear audio names every
option, which is no match and is asked again. "repeat" -- or "what?",
"pardon", "say that again", or the page's `R` -- says the question again
without spending a retry, up to `MAX_REPEATS`. A transcript repeating one word
("No. No. No.") is read as that word. A backend written before `hint` or
`options` existed is asked without them (`listen_for`, `announce_to`).

The re-ask says which of two things went wrong, up to `max_retries` (default
2): *"Didn't catch that."* when the transcript is empty (VoiceXML's
noinput), or *"Heard banana."* when something was heard and was unusable
(nomatch) — echoing the mishearing lets the speaker hear it. Each re-ask
repeats the options. Exhausting the budget raises `UnclearResponse` and
submits nothing: an ambiguous answer is never guessed at.

A request with no `options` is an open question, and the transcript is the
answer: *"What should the branch be called?"* is spoken as it is, and what is
heard is read back once as a closed choice — *"I heard: release candidate.
Agree or again?"* — hinted, offered and said again on "repeat" as every closed
question is; the answer itself is not hinted. The read-back goes through the
same helpers, so a yes records and a no listens again; `again` re-speaks the
question; silence and a confirmation that matches neither are re-asked as
noinput and nomatch. One budget covers the dialog: each turn the speaker has
to be asked a second time, whether for the answer or for the confirmation,
costs a retry, and exhausting it raises and submits nothing. An `input`
request answered "yes" therefore records `yes`, not `approve`; a request with
options is unaffected.

## What can be said

Every phrase the loop acts on without a model is declared once, in
`qmcp/integrations/voice/vocabulary.toml`: the conversation's controls (stop,
repeat, done, more), the answers to a closed question (yes and no, agree and
again, and the phrases that are neither), and the core projects with the terms
their instructions carry. The code reads its lists from there, so `uv run qmcp
vocabulary` -- and `GET /v1/voice/vocabulary`, which joe's page reads -- shows
exactly what is acted on. A phrase is compared lower-case with punctuation and
apostrophes gone; a phrase heard as a whole utterance means one thing, and no
word is both a yes and a no.

Between instructions, the conversation answers a few things itself, without
a model: `iteration.*` takes the last instruction again ("try again"), for
another project ("same in vox"), or drops what is being asked ("never mind",
which raises `Abandoned` at a read-back and is a hold to a consent); and
`diagnostic.*` says what it heard last, how the last instruction ended, how
many questions are waiting, that it can hear, which projects it knows, and what
can be said. Each is matched on the whole utterance, so "what happened in vox
yesterday" is an instruction and "what happened" is a question about the loop.

Each core project also declares **checks**: its own commands an instruction
can run by voice -- the test suite, an offline loop, a scan. An instruction
whose words contain a check's phrase, as whole words, and that is recorded for
that project, is acted on by `qmcp.integrations.agents.check.CheckRuntime`
instead of the conversation's runtime: through the same gate, consent asked for
every run, the written consent naming the command, the declared spend nothing.
The command is the declared `argv`, run without a shell in the project's clone
with no word of the instruction added to it, stopped after its `minutes`; each
declared one leaves the clone's tracked files as they were. Its outcome's first
line is the last line the command printed, which is what is said back. Unlike
the model runtimes, which only read, a check runs a command: that is the
reason each is declared by name and asked for every time.

The projects' terms are shown, and reach the transcriber with an instruction's
take only when `QMCP_VOICE_HINT_TERMS` is set. On synthesized speech they helped
the jargon be heard; on the first real takes they lowered whisper's confidence --
which decides whether an instruction is agreed tacitly -- and lost one take's
words, so names alone stay the default until more real takes say otherwise.

## What is said

Every sentence is said through `speakable`, whoever wrote it: a "(s)" is
dropped, a path is said by its last name, a link as "a link", "3/3" as "3 of
3", and brackets, slashes and markdown marks are not read. What is announced to
the engine -- and shown on joe's page -- keeps the full text, so the ear gets a
few plain words and the eye the detail. The grammar is a short question
(*"Approve or hold?"*), counts are words (*"one run"*), and an accepted answer
is acknowledged with its word: *"Approved."*, *"Holding."*. The consent to act
is said as where, what, how and how many -- *"Run in qmcp: Deploy qmcp to the
pi. The local model, one run, with what came before. Approve or hold?"* -- and
the request written on the queue keeps the clone's path and the budget.

## Answering before the question ends

Every closed question -- a consent, a question an agent put on the queue, the
read-back of an instruction, a choice of project, "Anything else?" -- is said
through `ask_over`, so it can be answered before it ends. The engine is
watched first (`HttpSTT.watch`, with the parameters of the listen that
follows), and the voice stops as soon as the engine says the person
interrupted (`HttpSTT.interrupted`): a key or button answered, the talk key
held, or speech louder than the question's own echo. An answer said over the
question is heard from its first word, and an answer by key is taken the
moment it is pressed. A backend without the routes, or a voice that cannot be
cut short, says the question whole, as before.

## Watching the exchange

The loop announces its own states to the STT backend as it goes: `speaking`
before each question or re-ask (a re-ask carries `reason`, `noinput` or
`nomatch`; an open question's read-back carries `confirm`, and the question
re-spoken after `again` carries `again`), `recorded` with the answer once it
is submitted, and `gave_up` with what was last heard. vox's `HttpSTT.announce`
posts them to the engine's `conversation` route when its contract names one.
joe's does, and joe's front end shows the whole turn live: the question, the
open microphone, the person speaking, the pause, the reading, and the answer.
The engine reports the microphone's states itself.

Announcing is optional on both sides. A backend without `announce`, or an
engine without the route, changes nothing, and an announcement that fails is
dropped rather than stopping the question.

## Bounds and caveats

- **`run_forever` has no upper bound on an idle queue.** With
  `max_iterations` unset it sleeps and polls indefinitely. That is correct at
  a terminal and is not suitable for running unattended.
- **Discovery uses `list_human_requests(status_filter="pending",
  oldest_first=True)`**, which has no side effects. Polling
  `get_human_request` in its place would expire requests as a consequence of
  looking at them. A pending listing leaves out requests past their expiry,
  so nobody is asked a question that can no longer be answered; the server
  lists newest first unless `oldest_first` is passed.
- **A request that already carries a response is returned unchanged.**
  `run_once` does not ask twice.
- **`run_forever` asks each request once per run.** One that gets no usable
  answer stays pending, is not asked again by that run, and is named when
  the loop stops (`VoiceApprovalLoop.unanswered`); the next request is still
  asked. Nobody at the speaker costs one prompt and its re-asks, not the
  same question on repeat. `qmcp human voice <id>` asks it again.
- **`responded_by` is recorded as `vox`.** A voice answer is attributable as a
  voice answer, and is otherwise an ordinary human response.

## An instruction is recorded, not run

Everything above answers a question an agent asked. The inbox runs the other
direction: a person speaks or types an instruction, it is recorded against a
project, and **recording executes nothing**. Recording reaches two statuses,
`recorded` and `unresolved`, and neither describes a run; acting on an
instruction is a command a person issues, behind consent on the human queue,
and is the section after this one. Keeping the two apart lets a person speak
freely into the inbox: nothing said there spends, writes or runs.
`walkthrough/08-an-instruction-is-recorded-not-run.md` runs the routes.

The commands:

```bash
uv run qmcp instruct "Deploy qmcp to the pi."     # typed; prints the row
uv run qmcp instruct --voice                       # spoken
uv run qmcp instructions list [--status unresolved]
uv run qmcp instructions show <id>
```

The project is read from the text by the whole-word match `qmcp threads
consolidate` uses, against the roster in `governance/qm`: a substring inside
another word is not a match, casing is ignored, a name followed by punctuation
still matches, and a hyphenated name matches as a transcript says it, so `rad
godot` is `rad-godot` -- and `rad` too, which leaves that text between the two.
Exactly one match resolves. None or several leaves the row `unresolved` with
the candidates and the rule in `detail`, and `--project` states the project
outright, recorded as `stated`; a blank states nothing.

Spoken, the dialog asks *"What should be done?"*, listens with a long cap and a
long pause (`--duration`, `--pause-ms`; an instruction has pauses mid-thought,
which is what `pause_ms` on the engine contract is for), and reads the
transcript back: *"I heard: Deploy qmcp to the pi. Agree or again?"* A yes
or `agree` records; a no or `again` listens again; the re-asks are the ones
above. An instruction naming several projects is asked back as a closed choice
by name (*"Which project? Qmcp or vox?"*), where a spoken `rad godot`
chooses `rad-godot` over `rad`; one naming none is asked for the project once.
A text that named its project is sent for the server to read, so the row
carries the match; a project the person chose or spoke is `stated`, with the
answer among the transcripts in `detail.heard`. The states reach the engine's
conversation route as the approval dialog's do, with `confirm` on the read-back
and `again` on a second take.

**A confident instruction is agreed to tacitly.** When the speech engine says
how sure it is of a take (joe does; `HttpSTT.last_confidence`) and that is at
least `QMCP_VOICE_TACIT_CONFIDENCE` -- 0.7 by default, above 1 to always ask --
the read-back says *"I heard: ..."* and asks nothing, and a moment of silence
agrees. Any interruption cancels the tacit agreement: a word or a key in that
moment, `agree` or a yes records, `again` or a no takes it again, and anything
else is asked about outright. "record", the read-back's earlier word, is still
taken as `agree`. Consent to act is never tacit.

An instruction's take is hinted with the project names it is likely to carry
-- those of the most recent instructions first, then the roster's -- which a
transcriber spells as given -- "qmcp" with the hint where it hears "camcp"
without one.

| Route | What it does |
|---|---|
| `POST /v1/instructions` | records `{text, source, project?, heard?}`; `201` with the row, `recorded` or `unresolved` |
| `GET /v1/instructions?status=` | the inbox, newest first |
| `GET /v1/instructions/{id}` | one row, with its evidence |
| `POST /v1/instructions/voice` | takes one by voice on this machine, as `qmcp instruct --voice` in a process of its own; `202` once started, `409` while any conversation runs |
| `GET /v1/instructions/voice` | whether a conversation is running, its kind, and how the last one ended |

The routes are served only on loopback, as the voice routes are. The spoken
route shares the voice route's tracker, so an approval being asked and an
instruction being taken cannot overlap: there is one microphone.

Without `--runtime`, `uv run qmcp cookbook instruct` is the check, offline: a
server on an ephemeral port over its own database, vox's deterministic engine, and one
scripted dialog per way a spoken instruction can end, through the real path --
one project named and recorded; none named, the project asked for and the
spoken one recorded; several named and chosen by name; and `again`, which takes
the instruction a second time. It also checks that the instruction's take
carried the long pause and the confirmation did not, and that each row says how
its project was settled. `tests/test_cookbook_instruct.py` runs it and makes
sure it can fail.

### Notes

A note is an instruction nobody acts on, kept for what it says: a decision, or
what a meeting settled. Its text opens with `A note on `, and it is recorded
through `POST /v1/instructions` against a project like any other. A note is
settled by recording a second instruction, `Settled: the note <id>.`, and no
row is edited, so each keeps the time it was recorded.

| Route | What it does |
|---|---|
| `GET /v1/notes?project=&limit=` | the notes, newest first, as `{notes, count, more, projects}`. Each note is `{id, project, text, kept_at, settled_at}`, and `settled_at` is null until its settling is recorded. `project` keeps one project's; `projects` names every project that holds a note whatever was asked for. `limit` is from 1 to 500 and `more` says whether it left older notes out |

The route reads and nothing else. It cannot tell a note from another
instruction that opens with the same words, and a settling is not undone.
`qmcp.instructions.notes` holds both openings.

## Acting on an instruction

```bash
uv run qmcp instructions act <id> (--runtime NAME | --topology NAME) [--budget N] [--cwd PATH] [--voice]
```

A worker takes a recorded instruction, declares what it may spend, asks
consent on the human queue, and runs it in the project's clone only on
`approve`. Every runtime is asked, the local model included. The consent is an ordinary
approval, `instruction-<id>` with the options `approve` and `hold`, so it is
answered wherever approvals are: `qmcp human voice`, `qmcp human respond`, a
page, or in the command itself with `--voice`. Its prompt says the
instruction, the project, the clone, the runtime, the budget and how much
history is carried, and it expires after `CONSENT_SECONDS` in
`qmcp.instructions.act`.

An instruction an answer on the human queue recorded is the exception: that
answer is its consent, so the act asks nobody again and reads the answer back
from the queue before it runs. `docs/human_in_loop.md`, *An answer that names
work*, describes it, and `qmcp instructions work`, which acts on those rows in
turn within one budget.

**Continuity comes from qmcp, not the model.** The runtime is handed a brief:
the instruction, the project, the clone, and the project's earlier
instructions that ran, with what each found, read from this server's record
(`qmcp.instructions.continuity`). No runtime resumes a conversation of its
own, so the next instruction can go to a different runtime and still know what
the last one found; the row's `detail` names the turns carried. The clone is
`--cwd` when it is given; without it, the clone the project's last act ran in,
so a path given once is remembered. The standing conversation, failing both,
looks for a clone named for the project ("Talking to qmcp").

`--runtime` has no default (`QMCP_AGENT_RUNTIME` stands in for it). `local` is
the model `qmcp localmodel` stands up on this machine, reading the clone with
tools that cannot write and spending nothing; a coding assistant's command line
is another runtime behind the same contract, given the same brief, and `ahp` is
a host that speaks the Agent Host Protocol, reached at `QMCP_AHP_URL`. A product is
named only in its adapter under `qmcp.integrations.agents.adapters`, and
`scripted` runs nothing and is for checks. `--budget` is runs, and zero -- the
default -- declares and stops. The row's status says where the act got to: `asking`,
then `consented`, `refused` or `unanswered`, then `acting` and `done` or
`failed`; `declared` is written on every path, so a reader can tell a refusal,
a hold, an expiry and a run apart without inferring it from empty fields.
`walkthrough/09-nothing-runs-before-consent.md` runs it.

**Why every runtime is asked.** A run that spends nothing still acts in
somebody's clone, and the consent is for that run only
(`DRAFT-no-unattended-spending.md` clause 5). Growing a habit of approval into
an automatic one is a decision for the person, not for the command.

**How the act waits.** Reading one request expires it once its time has passed
(`AGENTS.md`), and the pending listing applies no expiry. So the act watches
the listing until the request leaves it -- answered, or past its expiry -- and
reads the request itself once, afterwards, to learn which; polling the single
request would expire the gate it waits on. A deadline on the act's own clock,
two polls past the expiry, covers a server whose listing never drops the
request: the act records `unanswered` and runs nothing, while the request may
still sit pending there, answerable by anyone.


### The local runtime

`--runtime local` is the model `qmcp localmodel` stands up, reached over the
service's chat route at `qmcp.localmodel.ENDPOINT`: no command line, no
account, nothing paid, so `spent` is a real zero.

Where a person chose a model for the project, that model runs instead, at the
digest chosen, and the written consent names it ([app-models.md](../app-models.md)).

It reads the clone and changes nothing. The model is offered three tools --
list a directory, read a file, search for text -- each confined to the brief's
directory: a path resolving outside it is refused, and so is anything under
`.git` or an environment directory. The tools are a protocol stated in the
prompt rather than the service's tool field: a call is one JSON object, read
from the reply's text or from the structured field where a service fills it,
so it works with any model the service serves. A model that answers before
reading anything is sent back once to read, and one that asks for a read it
already made is told so and asked to answer. Sampling is at temperature zero,
so a run can be repeated, and what was read is kept in the outcome's `detail`.

Where the act hands it qmcp's tools, the model is also offered every tool the
server publishes with `reads_only` ([tools.md](../tools.md)): the alfred,
apothecary and family tools that list or look something up. A tool whose
service the settings do not name is offered all the same, and answers with
its error. Each is a
line of the prompt, built from the tool's published description and input
schema, and a call is the same one JSON object. The runtime makes it at
`POST /v1/tools/{name}`, naming the door the act was handed, so it is an
invocation row like any other; the result goes back to the model as JSON, and
a tool's error goes back as a refusal the model can read. The outcome's
`detail` lists what was offered and each call made. A tool published without
the mark is not offered, `family_fire` included, and a name that is not
offered is refused without a request. The prompt grows by a line for each
tool offered, into the same window the model reads files in. A server that does not list its tools
offers none, and the run reads the clone as it would alone.

What this cannot do is make the model ask well. Whether it picks the tool
that answers the question, or asks again after a refusal, is the model's, and
no test here measures it.

Every call is bounded: at most `MAX_STEPS` model calls a run, each capped at
`MAX_TOKENS` tokens and `TIMEOUT` seconds. A service that does not answer is a
failed run naming the endpoint, never a hang; the service finishes a request it
has started even after its caller gives up, so an uncapped request could
occupy it long after anyone is waiting. A call that times out unloads the model
through the service's keep-alive and is made once more against a fresh load; a
second timeout is a failed run.

| Route | What it does |
|---|---|
| `POST /v1/instructions/{id}/act` | `{runtime or topology, budget?, cwd?, voice?}`; runs the command in a process of its own, as the spoken route does; `202` once started, `404` for no such instruction or no such saved design, `409` while a conversation or an act runs, `422` for a runtime no adapter declares, for both or neither of `runtime` and `topology`, or for a saved design where the instruction's project is unresolved |

`GET /v1/instructions/voice` reports an act as it reports a conversation, with
`kind: act`.

### Several agents on one instruction

`topology` in place of `runtime` puts several local agents behind the same
consent, one act at a time as any other:

```text
POST /v1/instructions/{id}/act   {"topology": "topology-crosscheck", "budget": 1, "cwd": "<clone>"}
```

`uv run qmcp instructions act <id> --topology NAME` is the same act.

| `topology` | What runs |
|---|---|
| `topology-crosscheck` | Independent checkers, each asked whether the project's files support one claim |
| any other name | The design saved under that name for the instruction's project ([topologies.md](../agentframework/topologies.md)); the route cannot create or change one |

The instruction's text is the claim, or the task a saved design is given. To
have one agent's answer checked, record that answer as a new instruction with
its `project` stated, and act on it with `topology-crosscheck`. A question is
not a claim: a checker answers only yes or no.

The consent names every agent's exact prompt, or the saved design's whole tree,
with the ceiling on model requests. One approve covers the topology's one run.
A design that changed after the consent was asked does not run. Each agent has
the local runtime's read-only file tools and none of qmcp's own, is told
nothing of the project's earlier instructions, and runs on the model chosen for
the project, which the consent names ([app-models.md](../app-models.md)), or on
the local runtime's default where none is chosen.

The agents run one after another, and each request may take its full time limit,
so an act on a slow machine can last many minutes. The routes that start an act
or a conversation answer `409` until it ends.

The row's `detail.outcome` holds what a page shows:

| Field | What it holds |
|---|---|
| `answers` | One entry per agent, in the order they ran: `name`, `text`, `verdict` and `reason` |
| `disagreement` | `split`, true when both a yes and a no were counted, and the agents' names under `yes`, `no` and `none`. Null when no agent was asked for a verdict |

`verdict` is `yes`, `no`, or `none` for a checker whose response was not
counted: it failed, broke the format, or cited a file it did not read, and
`reason` says which. It is null for an agent asked for a report, whose `reason`
is null too. An agent of a design composed into another is named
`<design>/<agent>`. A cross-check in which any checker was not counted ends
`failed`, with its answers on the row all the same. `outcome_text` is the whole
report as prose.

A design that exists and cannot run, such as one with no components, is refused
by the command after the `202`. The row stays as it was, and
`GET /v1/instructions/voice` gives the exit code and the reason.

What this cannot do is make agreement mean correctness: the checkers are one
model asked in different words, and they report votes without deciding.
`walkthrough/15-agents-check-one-claim.md` runs it.

### The AHP runtime

`--runtime ahp` is a host that speaks the
[Agent Host Protocol](https://microsoft.github.io/agent-host-protocol/), with
qmcp as its client. `QMCP_AHP_URL` is the host's WebSocket address, such as
`ws://127.0.0.1:8123`, and the transport needs the `ahp` extra
(`uv sync --extra ahp`). With no address set, or no host answering there, the
run is a sentence saying so and nothing else.

One run is one connection, one session whose working directory is the clone,
one chat and one turn carrying the brief. The text the host streams for that
turn is the outcome. What the host's agent may read or change in the clone is
the host's to decide; qmcp cannot confine it, and `spent` is unknown, because
the host does not report a turn's cost to this runtime.

It approves nothing. A tool call the host holds for confirmation is answered
denied, a tool result held for confirmation is answered denied, and the row's
`detail` counts and names them; the consent a person gave was for the run, not
for each thing the host's agent then asks to do. A question the host asks
mid-turn has nobody to answer it, so the turn is cancelled.

Each wait for a message, the whole run and the collected text are bounded
(`MESSAGE_TIMEOUT`, `TURN_TIMEOUT` and `TEXT_CHARS` in
`qmcp.integrations.agents.adapters.ahp`), and a run that stops on a bound tells
the host to cancel the turn. The session it created stays on the host.
`tests/test_agents_ahp.py` runs the exchange against a host in the same
process.

## The result, spoken

With `--voice`, the act says *"Approved."* and *"Running in qmcp."* between
the approval and the run, so the wait is not silence, and when the run ends it
says what the row came to: whether it ran, where, and the outcome's first
sentence -- *"Done in qmcp. Added a health route that answers with the
version; the suite passes."* The whole outcome
stays on the row. Without `--voice` the same sentence is printed. A held or
unanswered consent says that nothing ran, and a refusal before anything was
asked says so without reading out the flags it names.

```bash
uv run qmcp instructions say <id> [--speak]   # what an instruction came to, again
```

The summary is announced to the engine's conversation route as `speaking` and
the turn then ends `idle` carrying it, so joe's panel shows it as the last
thing said; it is never `recorded`, which the panel shows as an answer
accepted. The summary is a sentence rather than the whole outcome because an
agent's outcome can run to pages, and a loop that read pages aloud would be
slower than reading the terminal.

`uv run qmcp cookbook instruct` is the loop, end to end and offline: after the
inbox's cases it takes one instruction the whole way in one conversation --
spoken and recorded, consent asked aloud and answered `approve`, the
`scripted` runtime run in a directory standing in for the clone, and the
summary said back -- and a second whose consent is answered `hold`, which runs
nothing and says so. Each loop prints as the conversation it was, said and
heard in order, and `tests/test_cookbook_instruct.py` makes sure it can fail.
`--runtime scripted` and `--runtime local` instead take two instructions in
one project, the second answerable only from what qmcp recorded of the first;
`docs/voice-loop-demo.md` says what to look for.

## Talking to qmcp

```bash
uv run joe dev --allow microphone --allow transcripts   # in joe's checkout: the speech engine
uv run qmcp serve --converse --runtime local             # here: the server, and the conversation
```

Nothing after those two is typed, once the workstation is set up as the
onboarding in `docs/voice-loop-demo.md` says. The conversation starts with the server,
waits for the speech engine in either order, says *"Ready. What should be
done?"*, and from then on is spoken:

| Say | And |
|---|---|
| an instruction | it is read back -- *"I heard: ..."*, and heard confidently, nothing more: silence agrees |
| `agree` / `again` | it is recorded against its project, or taken again; either one also interrupts a tacit agreement |
| `approve` / `hold` | to the consent -- what will run, where, and how much history is carried; only `approve` runs |
| -- | the runtime carries it out, *"Running in qmcp."*, and the answer is said back |
| `yes` / `no` | to *"Anything else?"*: asks for the next instruction, or goes back to waiting |
| `stop listening` / `goodbye` | ends the conversation |
| `repeat` / `what?` | the last question again |

joe's page offers each question's answers as buttons and number keys, `R` to
repeat, `Shift`+`Esc` to stop and `~` held to keep a turn open, and plays a
tone when it is the person's turn and another once heard; an answer by key
needs no wake word. Silence is waited through: the microphone stays open, take
after take, and the page shows it listening. Before each instruction, questions agents have put on
the human queue are asked aloud, oldest first, and answered by voice; one
nobody answers stays pending for anyone. A project acted on for the first time
runs in a clone named for it beside this checkout, or in `--clones`, and after
that in the clone its last act ran in, from the record. `--wake WORD` makes an
instruction begin with a word, for a room where people talk; without it every
utterance is read back before anything is recorded, and nothing runs without
`approve`. A turn that fails says so and the conversation goes on.

**What it keeps.** While the conversation runs it listens take after take, and
the speech engine keeps what it records: joe writes every take to `Data/Voice`
in its checkout, as `capture_<time>.wav`, and nothing deletes them. Everything
said near the microphone while the conversation runs stays on that disk until
someone deletes it.

The conversation holds the one conversation this machine can hold, so the
page's **Answer by voice** and **Instruct by voice** answer that one is running
rather than opening the microphone a second time; it ends when the server
stops. `uv run qmcp converse --runtime local` runs it on its own against a
running server, and `--synth recording` writes each sentence to a file instead
of speaking it, for a check on a machine nobody is at. `qmcp.instructions.converse`
states what the conversation does, `uv run qmcp cookbook converse` is one whole session
offline, every take scripted, and the cookbook in `docs/voice-loop-demo.md` is
what to say.

## Testing the integration

`docs/voice-loop-demo.md` is the whole loop's onboarding -- set up once, then
the offline checks, continuity on the local model, and a person at the
microphone -- and its cookbook. This section is the voice-answer check on its
own.

`qmcp cookbook voice` is the check, in two forms that answer different
questions:

```bash
uv run qmcp cookbook voice          # the wiring, with no hardware
uv run qmcp cookbook voice --live   # a person at this machine is heard
```

**Offline**, a qmcp server is started on an ephemeral port over a database
made for the run, and vox's deterministic engine stands in for the speech
engine. Scripted answers go through the real path: the request created over
HTTP, the prompt synthesized to a file, the answer returned over the engine
contract, and the response submitted and read back. Each ending is checked
against its script:

| heard | the queue afterwards |
|---|---|
| "Yes, go ahead." | `approve`, by `vox`: a yes read onto the options |
| "Hold." | `hold`, by `vox`: an option by name |
| "banana" | nothing; re-asked "Heard banana." |
| (silence) | nothing; re-asked "Didn't catch that." |
| "release candidate", then "agree" | `release candidate`, by `vox`: an open question, read back and confirmed |

The configured queue is not touched, and no microphone, speaker or model is
needed. `tests/test_cookbook_voice.py` runs it and makes sure it can fail: a
loop that records the first option for an answer it cannot match turns it red.

**`--live`** asks one question aloud, *"Voice check. Approve or hold?"*,
through the configured server and a running engine, after the same
preflight `human voice` runs. It queues one request, `voice-check-<time>`,
which expires in five minutes, and reports what was recorded.

The deterministic engine is a codec wearing an `EngineContract`. It proves the
wiring and makes no claim about transcription accuracy, which only `--live`
tests. vox's own `uv run vox loop --offline` checks the layer below: the audio
→ text → audio → text round trip, with no queue.
