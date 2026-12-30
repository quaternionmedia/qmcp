# looksatwords Integration

qmcp reads looksatwords, which analyses conversations: who spoke, which topics
were live, where a conversation wandered off and whether it came back. Its
tools list the conversations and read one, and list the collections and read
one. Every tool reads; none analyses, generates, gathers, imports or deletes.

The tools use looksatwords' HTTP API and import no looksatwords code. Every
call is a tool invocation, so qmcp records it, with what it returned. **A
transcript read through qmcp is therefore kept in qmcp's database**, on the
machine that asked.

looksatwords also reads qmcp's thread archive. The two directions are apart:
these tools ask only for what looksatwords has saved, and none of them makes
it read the archive.

## Configuration

| Setting | Meaning |
|---|---|
| `QMCP_LOOKSATWORDS_URL` | Where looksatwords' server answers, such as `http://127.0.0.1:1414`. Unset, every tool says looksatwords is not configured |
| `QMCP_LOOKSATWORDS_TIMEOUT` | Seconds looksatwords has to answer one request; the default is in `qmcp/config.py` |

## Tools

| Tool | Input | Output |
|---|---|---|
| `looksatwords_conversations` | `search`, optional: words, any of which the title carries | `conversations`, newest first and at most `LIST_ROWS`: each one's `id`, `title`, `created_at`, and its counts of `speakers`, `topics` and `tangents`. `count`: how many there are. `titles_there_are`, only when a search finds none |
| `looksatwords_conversation` | `title` or `id` | `speakers`, each with `messages`, `words` and `mood`; `topics`, strongest first; `tangents`, each with what it began with and whether it came back; `mood`, `messages`, `words` and `commonest_words`; and `note`, which says that what was said is in the transcript |
| `looksatwords_transcript` | `title` or `id`; `start`, optional, in characters | `text`, at most `TRANSCRIPT_CHARS` of it, and `next_start`, null at the end |
| `looksatwords_collections` | none | Each collection's `id`, `name`, `description`, and its counts of `conversations`, `messages` and `words` |
| `looksatwords_collection` | `name` or `id` | `conversations`, each with its `mood`; `speakers`; `mood`, `messages`, `words` and `commonest_words` over all of them |
| `looksatwords_health` | none | looksatwords' own answer |

A title or a name may be given in full or by the words that tell it apart, such
as *the spring show* for *Planning the spring show*. When none or several match,
the tool raises an error listing what there is, and guesses at none.

`words` counts the words looksatwords' analysis keeps, which leaves out common
ones such as *the*: it is less than the length of the text. A mood is its
reading of the words used, and not of what was meant.

## Errors

A tool that cannot answer raises, and the server records the message as the
invocation's error: looksatwords is not configured, could not be reached, did
not answer in time, refused (with its own `detail`), or answered something it
does not serve there, when the address may name another server.

## Testing

`tests/test_looksatwords_tools.py` runs every tool against a stand-in behind
`httpx.MockTransport` that gives looksatwords' own answers, held in
`tests/looksatwords_answers.json`.
