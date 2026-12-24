# ObsidianWikiAgent

A local-first tool that maintains one or more Obsidian "LLM wikis" — Andrej
Karpathy's raw-notes-in, LLM-organized-wiki-out pattern. The daily ingests run
against a **local LLM served by Ollama** and send nothing off the box.

There is one opt-in exception, and it is worth knowing about before you put
anything private in a vault: setting `LLM_PROVIDER=gemini` routes that run to
Google's API instead, which means the vault pages and raw sources it reads
leave your machine. The default is Ollama and nothing in this repo picks
Gemini for you — no plist template in `launchd/` sets `LLM_PROVIDER`, so every
scheduled job you install stays local until you edit one yourself. The weekly
lint template shipped `LLM_PROVIDER=gemini` until 2026-09-10; it now documents
the two lines to add instead, and `install.sh` prints a warning naming the
provider whenever a job it generates carries one. See SECURITY.md before you
turn it on.

Vault-agnostic by design: the script has no idea what subject any given
vault covers. Every vault supplies its own `RULES.md` (folder structure,
page format, citation rules); the Python is the same for all of them.

Sibling project to `LocalLLMAgent` (same Ollama-calling pattern, same
launchd-scheduling convention) but with no dependency on it — this repo only
knows about vaults, not calendars or email. Nor is there a code dependency the
other way: `LocalLLMAgent`'s dashboard can *report* on these jobs — schedules,
run history, failures — by reading this repo's `launchd/` and `logs/` directly,
which needs nothing from here beyond the log format the scripts already use.
Optional on both sides; see the `WREN_RUN_LOG` key in
`launchd/template.plist.txt`.

`LocalLLMAgent` is a separate repo; nothing here needs it. The whole of the
integration is the log format described under [Scheduling](#scheduling--launchd),
and this repo runs standalone without it.

## Coding-agent guidance

Codex and Claude Code are both supported for development. [`AGENTS.md`](AGENTS.md)
is the canonical repository guidance; [`CLAUDE.md`](CLAUDE.md) imports it as a
compatibility bridge, and [`docs/agent-context.md`](docs/agent-context.md) holds
the detailed project history agents load only when it is relevant. Neither
coding agent is a runtime dependency. A vault's `RULES.md` remains separate
runtime policy for that vault.

## Architecture

```
launchd (per-vault .plist, timed)
   -> python wiki_ingest.py --vault <path>
       -> reads <vault>/RULES.md for the vault's policy (scope, page
          format, citations); the ingest procedure lives in wiki_ingest.py
       -> sorts freshly dropped raw/ files into the subdirectories the
          vault declares under "## Raw folders" (local model picks the
          folder per file; no-op for vaults that declare none)
       -> finds raw/ sources not yet in wiki/.ingested.json, OLDEST FIRST
       -> for each source, three stages, each its OWN conversation:
          1. plan    read_raw_file, search_wiki_pages,
                     list_index_sections -> submit_plan
                     (decides which pages to touch; writes nothing)
          2. execute one conversation PER PLANNED PAGE — read_raw_file,
                     read_wiki_page, and ONE of write_wiki_page /
                     edit_wiki_page (filing is Python's job, not a tool call)
          3. log     append_log, once, for the whole source
       -> marks it ingested only if every planned page landed, and logs
          everything to logs/wiki_ingest.<vault>.log
       -> writes <vault>/runs/<date>.md — what the run created, updated
          and failed on, and which sources it left for next time
```

### Why the ingest is three stages and not one loop

One source used to be one conversation. The model keeps nothing between calls,
so the whole transcript is re-sent every turn, and every tool result stays in it
for the rest of the source. Measured on 2026-08-20, one source over 25 turns
peaked at 27,528 tokens — 84% of a 32,768 window, with 33 warnings. 74% of that
peak was material already on disk: 5,590 tokens listing all 418 page names, 7,490
re-sending three pages it had finished reading, 7,330 re-sending nine pages it
had already written.

Splitting it makes the cost per page flat. Planning peaks around 15k, and each
page's own conversation around 10–11k regardless of how many pages the source
touches — which matters because RULES.md puts 10–15 pages per source at normal,
and the page list grows with the vault forever.

Two rules need cross-page awareness and would break in isolated conversations:
links must point both ways, and one idea must not become two pages in a single
run. Each stage-2 prompt therefore carries every page name in the batch — about
150 tokens, against the ~7,500 that reading those pages cost when they shared one
context.

`--plan-only` runs stage 1 for every pending source and prints what it would do.
Stage 1 has no tool that writes, so this cannot touch the vault.

### Two rules the ingest queue and index depend on

**The queue is oldest-first, not alphabetical.** The order decides who starves
when a run hits its budget, and alphabetical order looks neutral while being
anything but: feeds drop files under stable prefixes, so the same prefix sits
at the tail every single day. `Daily-YouTube-*` went unfiled from 2026-07-31
onward behind `Daily-Chrome-*` and `AI-Chat-Learnings-*` — each day added two
sources that sorted ahead of it while the run only ever reached two. FIFO
cannot starve anything indefinitely: waiting longest is what earns a turn.

**`update_index` files one page, and never takes the document.** It used to
accept the whole of `index.md` as a string, which made it the most expensive
thing in an ingest: regenerating a 45 KB table of contents is ~12k output
tokens against a 32k context already holding the source and several pages. On
2026-08-04 the model spent 30 of one run's 45 budgeted minutes on five attempts
(45426, 45460, 45450, 12224, 3108 chars), timed out three times, and each retry
came back shorter until a truncated 3 KB stub was written over the real index,
stripping 91 descriptions. That was not the model failing at its job — it was
being asked to do Python's. Naming a page and a section is ~15 tokens and
cannot be truncated into a valid-looking wrong answer. Descriptions come from
each page's own `**Summary**:` line, so they cannot be fabricated either.

The read side follows: the ingest is offered `list_index_sections`, not
`read_index`. Filing a page only requires knowing which headings exist — a few
dozen names — while the index itself is 57 KB on a 336-page vault, about a
quarter of the default context window, and grows with every page added. Both
`write_wiki_page` calls on `index.md` and `log.md` are refused outright, so
neither file can be rewritten by a route that skips these guarantees.

`wiki_query.py --vault <path> "question"` is the read side — manual and
on-demand only, since a question needs a live human to ask it.

### `agent/loop.py`

Same `run_agent()` / `complete_text()` pair as `LocalLLMAgent` — a
tool-calling loop that dispatches to Ollama's `/api/chat` by default, or to
Gemini's `generateContent` when `LLM_PROVIDER=gemini`. Only the wire format
differs; each provider owns its own request/history translation and they share
the tool-dispatch step.

The 6-iteration cap is only the default for callers that don't say otherwise —
`wiki_ingest.py` sets 14 for its plan stage, 12 for execute and 4 for log (each
is a short conversation with one job; execute carries the extra slack because
the cut-off nudge in `agent/loop.py` costs an iteration every time it fires,
and one page in the 2026-08-20 run burned three that way before its write
landed),
`wiki_lint.py --deep` to 120, and `wiki_query.py` to 15 (a search or two plus
several pages — neither read-only path can read the whole index, because a
table of contents is a tool result sized by the vault instead of by the
question). A loop that runs out of turns returns a `[incomplete: …]` marker rather
than an answer; `wiki_query.py` exits non-zero when it sees one, so a truncated
run can't pass for a real reply.

`OLLAMA_MODEL` has no fallback: an unset one raises with the fix rather than
sending a bare family name Ollama can't resolve and retrying the 404 five
times. Context overflow is silent (Ollama drops the oldest messages), so a run
whose opening prompt already fills half of `OLLAMA_NUM_CTX` logs a warning
before it starts accumulating tool results. That estimate only covers the part
of a run that can't grow, so every Ollama turn also logs the prompt size Ollama
itself reports (`prompt_eval_count`) at INFO, and warns past 70% of the window.
Output length is capped by
`OLLAMA_NUM_PREDICT` (2000): Ollama's own default is unlimited, so a repetition
loop generates until the client times out — one such call cost a whole 45-minute
run. A cut-off reply is never silent or accepted inside the tool loop: the
model is told to answer shorter, and that logs at INFO because it usually
recovers. A cut-off one-shot answer logs a warning.

Every call either provider makes also appends one JSON line to
`logs/usage.jsonl` (`agent/usage_ledger.py`) — timestamp, task, backend,
model, prompt/output/thinking tokens, `num_ctx`, duration, finish reason, and
an estimated cost that is `0.0` for Ollama and `null`, never `0.0`, for a
Gemini model missing from the price table. One row per loop iteration, not per
run: a 30-iteration ingest really is 30 prompts, each bigger than the last.

Nothing in this repo reads that file, and nothing here should: it is written
here and read by a tool outside this repo, so the field names are a contract.
Writes are flock'd (several launchd jobs can overlap), never raise, and prune
themselves — see `WIKI_USAGE_MAX_BYTES` and `WIKI_USAGE_RETENTION_DAYS` in
`config/.env.example`.

### `agent/wiki_tools.py`

Vault-path-parameterized file I/O against `raw/` and `wiki/` — every
function takes `vault_path` explicitly, so the same functions serve any
vault. The OpenAI-style tool schemas passed to `run_agent` live here too, one
list per job rather than one list for everything: `PLAN_TOOL_SCHEMAS`,
`CREATE_PAGE_TOOL_SCHEMAS`, `UPDATE_PAGE_TOOL_SCHEMAS` and `LOG_TOOL_SCHEMAS`
for the three ingest stages, and `QUERY_TOOL_SCHEMAS` for the read side. Eight
distinct tools across the ingest, and no stage sees all eight.

Stage 2 having two lists is the point, not a convenience. Which one a unit gets
is decided by whether its page is already on disk — not by what the plan called
the action, because the plan was a guess made before anything was read. A unit
updating an existing page is offered `edit_wiki_page` and **no tool that can
replace a file**; a unit creating a new one is offered `write_wiki_page` and no
way to edit what isn't there. Neither set can do the other's job, so the model
cannot pick wrong, and the whole-file rewrite that used to lose lines and bake
in escaping cannot happen on an update at all.

The dispatch then binds each step to its one planned page, because the split
picks the tool and both tools take the page name as an argument — so a step
created for a page that didn't exist could otherwise name one that did and
replace it. A call naming any other page is refused, and told which page this
step is for. That also keeps the batch honest: every sibling page links to this
one by its *planned* name, so a step that wrote itself somewhere else would
leave those links pointing at nothing.

It also has a small CLI for inspecting what the agent would see, which is the
quickest way to check the ingest queue's order or spot a page the model filed
under a name you didn't expect:

```bash
.venv/bin/python -m agent.wiki_tools list-raw --vault ~/Vaults/llm-wiki-learnings
.venv/bin/python -m agent.wiki_tools list-wiki --vault ~/Vaults/llm-wiki-learnings
```

### `agent/wikilinks.py`

One owner for Obsidian's `[[wiki-link]]` syntax — the pattern, and what counts
as a link's target. It exists because four regexes across two files used to
parse this and only one of them carried the hardening, which is how
`wiki_lint --fix` came to write links back to disk using the pattern the
detector had already been fixed to stop using. A check and the fix that repairs
it cannot drift apart again without changing this one file.

The pattern excludes backticks and newlines, so a `[[` inside a code span never
opens a match and one unclosed `[[` never swallows the rest of the page — both
from an observed failure, and both matching what Obsidian itself renders. A
whole link inside a code span is text too: the check and every rewrite skip it.
`link_target` is the other half: `[[foo]]`, `[[foo.md]]`, `[[foo|alias]]` and
`[[foo#section]]` all mean `foo`.

## Setup (from scratch)

1. Install [Ollama](https://ollama.com) and pull a **tool-calling-capable**
   model — the ingest is nothing but tool calls, so a model without that
   support fails every run. Verify with `ollama list`, and set `OLLAMA_MODEL`
   to the exact tag it prints: a bare family name like `gemma4` is not a tag
   Ollama resolves, and the machine this was built on runs
   `OLLAMA_MODEL=gemma4:26b-mlx`.
2. Create the venv:
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.lock
   ```
   Install from `requirements.lock`, not `requirements.txt`. The lock is the
   full closure at exact versions; `requirements.txt` pins only the two
   packages this repo imports directly and leaves their dependencies free to
   move on a rebuild. To change a dependency, edit `requirements.txt` and
   regenerate the lock — the steps are in the lock's own header, and
   `tests/test_requirements.py` fails if the two files disagree.
3. Copy `config/.env.example` to `config/.env` and set `OLLAMA_MODEL` to your
   tag from step 1. `OLLAMA_HOST` defaults to `http://localhost:11434`.
4. For each vault, make sure it has:
   ```
   <vault>/RULES.md   -- folder structure, page format, citation rules
   <vault>/raw/       -- source documents
   <vault>/wiki/       -- maintained pages (index.md, log.md created on first run)
   ```
   Keep the vault out of `~/Documents`, `~/Desktop` and `~/Downloads`. macOS
   gates those behind a consent prompt keyed to the interpreter's exact path,
   so a `brew upgrade python@3.12` silently revokes it — and the next scheduled
   run then blocks on a dialog nobody is there to answer. That cost one run
   seven hours on 2026-08-13.
5. Test manually before scheduling:
   ```bash
   .venv/bin/python wiki_ingest.py --vault ~/Vaults/llm-wiki-learnings
   .venv/bin/python wiki_query.py --vault ~/Vaults/llm-wiki-learnings "some question"
   ```
6. Load the launchd plist (see below).

## Using it day to day

Once a vault is set up and scheduled, this is the actual workflow:

1. **Drop raw material into `<vault>/raw/`.** Notes, transcripts, exported
   docs — whatever the vault ingests. That's the only manual step; you
   don't organize it or tell the agent it's there.

   Text sources only. A binary — a PDF, a screenshot, anything with a NUL byte
   in its first 8 KB — is skipped rather than decoded, and the run logs which
   ones it skipped. That is deliberate: a PNG read as text returns hundreds of
   thousands of replacement characters, and the model then writes what the
   *filename* implies and cites the file for every claim (see `_is_text_source`
   in `agent/wiki_tools.py`). OCR it first, or transcribe it, then drop the
   text in.
2. **Ingestion runs on its own schedule** (the vault's launchd `.plist`).
   To see it happen right away instead of waiting — e.g. just after
   dropping a file in — trigger it on demand:
   ```bash
   launchctl start local.wikiagent.<vault-name>-ingest
   ```
   or run it directly, bypassing launchd entirely:
   ```bash
   .venv/bin/python wiki_ingest.py --vault ~/Vaults/llm-wiki-learnings
   ```
3. **Check what it did.** `<vault>/runs/<date>.md` is the first thing to
   read: one block per run, written by Python from what the run actually did.
   It gives the headline — sources ingested, pages created, pages updated,
   pages failed, wall clock — then names the pages under each source, and says
   which sources were left unmarked for the next run to redo. Runs that were
   abandoned on budget or crashed write one too; those are the ones worth
   reading. A run that found nothing pending says so, which is how an upstream
   job that stopped producing sources becomes visible.

   `runs/` sits beside `wiki/`, not inside it, and that is load-bearing: every
   tool the model is given resolves under `raw/` or `wiki/`, and `wiki_lint`
   walks `wiki/` only. So a run note can never reach a prompt, the index, or a
   lint finding, and it does not count toward the vault's page total.

   `<vault>/wiki/log.md` is the agent's own account of what it read, what it
   changed, and any judgment calls it made (it runs unattended, so it never
   stops to ask). Read it as a summary, not as
   evidence: the model writes it, so it is only as reliable as the run that
   produced it. `logs/wiki_ingest.<vault-name>.log` is the record Python
   writes — one line per tool call, with its arguments and result — and it is
   what to read when a run's behaviour is actually in question. A source is
   marked done only when **every page its plan named actually landed** and the
   `log.md` entry closing out the source was written. A run that wrote some of
   its pages and then died leaves the source unmarked, so the next run redoes
   it in full. That redo plans again from scratch, so it can restate material
   on the pages the first attempt wrote, and lint cannot see this. Read the
   diff after a redo. If the local model reads a file but returns without writing
   anything at all (a transient no-op that happens on dense sources), the run
   re-attempts it a few times, then leaves it for the next scheduled run — so a
   stuck file clears itself without intervention.

   What that does *not* cover is a plan that was wrong in the first place: a
   source whose plan never named a page it owed is marked done having written
   everything it planned. That is what `wiki_lint.py`'s source-coverage check
   reports after the fact — see step 6.
4. **Browse the result in Obsidian.** `<vault>/wiki/` is plain markdown —
   open the vault normally in the Obsidian app and start from
   `wiki/index.md`, the table of contents the agent maintains.
5. **Ask it a question directly**, any time, without waiting for a
   scheduled run:
   ```bash
   .venv/bin/python wiki_query.py --vault ~/Vaults/llm-wiki-learnings "What have we learned about scoping agent tool schemas?"
   ```
   This is read-only — it answers by citing the specific wiki pages it
   drew from and never edits anything.
6. **Audit the wiki** for problems that creep in over time:
   ```bash
   .venv/bin/python wiki_lint.py --vault ~/Vaults/llm-wiki-learnings
   ```
   Report-only by default — without `--fix` it never writes to the vault.
   Structural checks (broken and self links, orphan pages, index gaps, source
   coverage, page format, misspelled slugs, duplicate titles, template twins,
   lens integrity, escaped text) run in Python, so they are instant, free, and
   cannot miss a page. Exits non-zero when it finds something.

   Source coverage catches an ingest that stopped early. The staged ingest
   already marks a source done only when every page it planned actually landed,
   so the old failure — marked complete on the strength of one write — cannot
   happen any more. This is the backstop for the case the *plan* was wrong: a
   dated capture that owes a page named after it and does not have one is
   reported here. Read that day's note in `runs/` before acting: a finished run
   can give the dated page another name, and then the fix is to rename that
   page. Re-run the source by removing its name from `wiki/.ingested.json` only
   when material is missing, and read the diff after, because a redo can
   restate material (see step 3).

   Add `--deep` for the checks code can't do — contradictions between pages,
   one concept split across two names, out-of-scope pages, and claims a newer
   source has overtaken. That pass calls the model once per page before it
   samples, so it takes hours on a large vault: 241 minutes for 1,186 pages on
   2026-12-06, against a 300-minute budget.

   Add `--fix` to apply the three mechanical fixes that need no judgment:
   stripping self-links, de-linking index entries pointing at pages that
   no longer exist, and decoding escaped text (`\"` where a quote belongs).
   Each reuses the code the matching check reads with, so a fix can never
   recognise damage its check did not report. This is the only way
   `wiki_lint.py` writes to the vault — the scheduled job does not pass it —
   and it is deliberately narrow: every judgment call (which of two
   overlapping pages survives, whether an orphan earns its page, a bad date, an
   invented citation) is left for you.

   Add `--json` to get the structural findings as one JSON object on stdout
   instead of prose, for a caller that renders its own UI (LocalLLMAgent's
   `/wiki/lint` view shells out to exactly this):

   ```bash
   .venv/bin/python wiki_lint.py --vault ~/Vaults/llm-wiki-learnings --json
   ```

   Structural pass only, and it deliberately writes no log — this path is
   driven by a button, and a click that logged "Starting wiki lint run" would
   invent a scheduled run that never happened in the file the dashboard parses
   for run history. `--deep` is refused rather than ignored, since a page load
   cannot wait on a multi-minute model conversation. `--fix` *is* honoured, so
   `--json --fix` writes to the vault like the prose path does. The exit code
   means the same thing either way: 1 means findings exist, not that the run
   failed.

   A vault can audit itself on a schedule too:
   `./launchd/install.sh <vault-path> lint` fills in
   `launchd/template-lint.plist.txt` and loads the job. `lint` has to be asked
   for by name — `install.sh` with no job named installs `ingest`,
   `snapshot` and `selfheal` only — because the audit is only worth scheduling once a vault
   has grown past the point where reading every page by hand is realistic.
   The setup this was built against runs Sunday 22:00 and lands its report in
   `logs/<vault-name>-lint.launchd.log`. Late on purpose: `--deep` sweeps every
   page with one model call each, Ollama serves one request at a time, and a
   few hundred pages turn that into hours that would otherwise queue in front
   of everything else. The
   template sets no provider, so this pass runs on the local model like
   everything else. It is still the one job where model quality decides
   whether the findings are worth reading, and so the one worth pointing at a
   cloud model on purpose: the template names the two lines to add, and
   `install.sh` warns you when it finds them.

   The prose report is for a human; alongside it the run is logged through
   `setup_logger` like the ingest and snapshot jobs are — run boundaries,
   per-section counts, and the judgment pass's tool calls, in
   `logs/wiki_lint.<vault-name>.log`. Findings log at INFO, never WARNING: a
   weekly audit result is something you read, not something that should page
   you. A run that finds problems still exits non-zero, but it logs as a
   completed run — the lint worked.
7. **Back the vault up to git**, if it has a remote:
   ```bash
   .venv/bin/python vault_snapshot.py --vault ~/Vaults/llm-wiki-learnings
   ```
   Stages everything, commits as `Vault snapshot <date>: <n> files`, pushes.
   Exits without committing when nothing changed, so it is safe to schedule
   as often as you like. It still pushes a commit an earlier run could not. A failed run pushes an ntfy alert naming the cause
   (see below) — an offsite backup that quietly stops backing up is the one
   failure you will not notice on your own.

   **Use an SSH remote, not HTTPS.** An HTTPS remote authenticates through
   git's `osxkeychain` helper, and a job scheduled overnight wakes the Mac
   into *dark wake*, where the keychain refuses any access that could need
   UI. The helper fails with `failed to get: -25320` (`errSecInDarkWake`),
   git falls back to asking for a username, and `GIT_TERMINAL_PROMPT=0`
   turns that into a hard failure — every night, while the commits keep
   succeeding. An SSH remote with a passphrase-less key reads the key file
   directly and touches no keychain, so it works in dark wake:

   ```bash
   git -C ~/Vaults/llm-wiki-learnings remote set-url origin git@github.com:<you>/<vault>.git
   ```

   This is a separate job from the ingest, deliberately: a vault has two
   writers — the scheduled ingest and you editing in Obsidian — and a step
   at the end of `wiki_ingest.py` would miss every hand edit made on a day
   with no new `raw/` sources, and would let an ingest failure cost you the
   backup of those edits too.

   It never force-pushes. A failed push is almost always a non-fast-forward
   from a second machine, which wants a human choosing a side; the commit is
   already safe locally, so the job just logs and stops.

## Adding a new vault

1. Create the vault folder with `RULES.md`, `raw/`, `wiki/`.
2. Install its scheduled jobs:
   ```bash
   ./launchd/install.sh ~/Vaults/<vault-name>
   ```
   The script derives every placeholder from the vault path, checks the result
   with `plutil -lint`, copies it into `~/Library/LaunchAgents/`, and
   bootstraps it. Re-running it is safe. Two flags: `--dry-run` prints the
   generated plists instead of installing them, and `--name` sets a job label
   other than the vault folder's own name.
3. Confirm they loaded:
   ```bash
   launchctl list | grep wikiagent
   ```

It installs the `ingest`, `snapshot` and `selfheal` jobs by default.
`selfheal` is one job per checkout, not per vault; see "After `brew upgrade
python@3.12`" below. The snapshot job commits and pushes the vault daily, so it only does anything useful if the
vault has a git remote. Name the jobs explicitly to add the weekly lint:

```bash
./launchd/install.sh ~/Vaults/<vault-name> ingest lint snapshot selfheal
```

`lint` is opt-in rather than default because a weekly audit only earns its
keep once a vault is too big to read through by hand. Like the other two
templates it sets no `LLM_PROVIDER`, so it runs on the local model.

Only `selfheal` runs at install time, and it changes nothing unless a job is
stale. Every other template ships `RunAtLoad` false, so its first run is on
schedule. To fire one now:

```bash
launchctl kickstart -k gui/$(id -u)/local.wikiagent.<vault-name>-ingest
```

The generated `.plist` files land beside the templates in `launchd/` and are
gitignored: a real one names a personal vault path, so it stays on your
machine and there is nothing to commit.

No Python changes required — this is the whole point of the vault-path
parameterization in `agent/wiki_tools.py`.

### Why scheduled jobs must run through `.venv/bin/python`

A vault under `~/Documents` (or `~/Desktop`) is protected by macOS TCC, and
the grant is per-binary. The `.venv` interpreter has one; a launchd-spawned
`/bin/bash` does not. A shell script scheduled the same way fails on every
vault file with `Operation not permitted` — including `git`, which reports
the vault as "not a git repository" — while the identical script run from
your terminal works, because the terminal has its own grant. Keep the
`ProgramArguments` interpreter as `.venv/bin/python` and this never bites.

## Scheduling — launchd

Each vault's jobs are installed by `./launchd/install.sh` — see
[Adding a new vault](#adding-a-new-vault). It writes the real `.plist` into
`launchd/` and into `~/Library/LaunchAgents/`, then bootstraps it. Re-running
it is safe: an already-loaded job is booted out first, so the same command
installs and reloads.

```bash
# check status
launchctl print gui/$(id -u)/local.wikiagent.<vault-name>-ingest

# trigger on demand (bypasses the schedule, useful for testing)
launchctl kickstart -k gui/$(id -u)/local.wikiagent.<vault-name>-ingest

# reload after editing a template
./launchd/install.sh ~/Vaults/<vault-name>

# after a Python upgrade — see below
./launchd/reload-after-upgrade.sh
```

Logs land in `logs/wiki_ingest.<vault-basename>.log` (structured, written by
the script) and `logs/<vault-name>-ingest.launchd.log` (raw stdout/stderr).
The first is named after the vault directory's own last path component,
because that is what `setup_logger` uses; the second after the job label.
They match unless you passed `--name`.

Both are capped. The structured log rotates at 5 MB, keeping three backups.
The launchd log can't rotate — launchd opens it when the job starts and the
job's stdout *is* that descriptor, so renaming it would send the rest of the
run's output to a file nobody reads — so the script instead rewrites its tail
in place at startup, keeping the last 1 MB once it passes 5 MB. That needs the
script to know which file launchd chose, which is why the `.plist` repeats the
path in `EnvironmentVariables` as `WIKI_LAUNCHD_LOG`; if you leave it out,
nothing breaks and nothing gets trimmed.

### After `brew upgrade python@3.12`

An upgrade replaces the interpreter `.venv/bin/python` resolves to, and launchd
still holds the code signature it recorded when the job was loaded. It then
refuses to exec the replacement: the job dies at launch with
`OS_REASON_CODESIGNING`, before any of our code runs, so nothing is logged and
no failure push goes out. The job simply appears not to have run.

`./launchd/reload-after-upgrade.sh` is the fix. It compares the interpreter
against the fingerprint in `config/.interpreter_id`, reloads every job that
execs it, and re-records the fingerprint. `--check` reports and changes
nothing; `--quiet` says nothing unless it acts. A job that is currently running
is skipped, because an ingest routinely takes one to three hours and bouncing
it would throw that away.

You should not need to run it by hand. `install.sh` installs
`local.wikiagent.selfheal`, which runs the script with `--quiet` every hour and
at login, under `/bin/bash` rather than the venv's interpreter, because that
interpreter is the thing that broke. A repair writes one line to
`logs/selfheal.launchd.log` and sends one push. A job that refuses to reload is
named in both, on every pass until it loads. Install it on a checkout set up
before 2026-10-22 with `./launchd/install.sh <vault-path> selfheal`. Without
it, a reinstall on 2026-10-17 was healed by hand for two jobs and the Sunday
lint on 2026-10-18 died at launch.

The same upgrade can also revoke the TCC folder grant, which is keyed to the
interpreter's exact path — see the note above. The script does not fix that
half; only re-granting does.

## When a run goes wrong

A scheduled ingest is bounded twice over, because an unbounded one does real
damage beyond being late: Ollama runs with `OLLAMA_NUM_PARALLEL=1`, so a run
that keeps retrying holds the only slot every other consumer of that Ollama is
queued behind. On 2026-08-03 a wedged MLX runner had the 09:00 ingest retrying
until 11:54 — nearly three hours during which nothing else could get a model
call through.

- **A wall-clock budget for the whole run**, 45 minutes by default
  (`WIKI_RUN_BUDGET_MINUTES` in `config/.env`, or `--budget-minutes` for a
  one-off). The deadline is enforced from inside the HTTP retry loop, not just
  between sources, since that is where the hours actually go: the script won't
  start a backoff it can't finish, and shortens a request timeout that would
  overshoot.
- **A retry ceiling per source** (8), counted across all of that source's
  attempts and loop iterations. The per-call cap alone was never enough —
  30 iterations x 5 HTTP attempts x 3 ingest attempts is up to 450 retries for
  one file.

Either limit stops the whole run, logs an error, and exits non-zero. Work
already done is kept: finished sources stay marked, unfinished ones stay
unmarked and are picked up by the next scheduled run.

A stopped or failed run also pushes a phone alert via ntfy, so it doesn't wait
on someone opening a log. Set `NTFY_URL` (and usually `NTFY_TOKEN`) in
`config/.env` — the same self-hosted server `LocalLLMAgent` alerts through.
Leaving `NTFY_URL` unset switches push off; runs still log and still exit
non-zero. Delivery is best-effort and never masks the failure it reports.

A run can also finish cleanly while individual pages did not. Stage 2 gives each
page a fixed number of turns. One that spends them all logs an
`[incomplete: hit max_iterations=12 ...]` marker, which is never written to the
page. If its write had already landed, the page counts as done and nothing
tells you. If not, the step is retried. To count them:

```bash
.venv/bin/python tools/measure_stage2.py --vault <vault-name>
```

`tools/` holds hand-run scripts: log analysis, local model benchmarks run on a
vault copy, and `backfill_run_notes.py`, which writes `<vault>/runs/` notes unless
given `--dry-run`. Nothing there is scheduled. This one exists because
the number has to be recomputed against the current log, and rebuilding the
parser each time is how a measurement quietly changes definition between two
runs meant to be compared.

## Running the tests

Deterministic unit tests cover the file I/O, path safety and reserved-name
guards in `agent/wiki_tools.py`, every structural check in `wiki_lint.py`, the
agent loop's dispatch/retry/provider plumbing in `agent/loop.py`, the raw-file
sort step in `wiki_ingest.py`, and the run budget and failure alerting in
`agent/budget.py`, `wiki_ingest.py`, `wiki_lint.py` and `vault_snapshot.py`.
The LLM HTTP layer is mocked, so no Ollama or Gemini is needed and nothing hits
the network — and the suite pins its own model settings, so it does not depend
on whether you have a `config/.env`. `tests/test_requirements.py` also guards
`requirements.txt` against `requirements.lock`.

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```

That one command is enough: `requirements-dev.txt` includes the lock.

## What's NOT here

- No Anthropic/Claude API usage at runtime — Claude Code was only used to
  *write* this code. The one external API this can call is Gemini, and only
  when `LLM_PROVIDER=gemini` is set for that run (see the top of this file).
- `config/.env` and `logs/*.log*` are gitignored — the trailing `*` covers the
  rotated `.log.1` backups, which contain clipped tool-call arguments and
  results and may still hold excerpts of vault content. `logs/usage.jsonl*`
  needs its own rule: token counts are not vault content, but a file appended
  to on every model call has no business in the history either.
- No "what have I spent" command. The usage ledger is written here and read
  outside this repo; a reader on this side would be a second answer to the
  same question, free to disagree with the first.
