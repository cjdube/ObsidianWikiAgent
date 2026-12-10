# Security

## Reporting a vulnerability

Use GitHub's private vulnerability reporting on this repo — **Security** tab →
**Report a vulnerability**. That keeps the report private until there's a fix,
which a public issue does not. There's no email address here on purpose; the
GitHub form is the only channel.

This is a personal project maintained in spare time. Expect a reply in days,
not hours, and no backported fixes — only `main` is supported.

## What leaves your machine

By default, nothing. The ingest talks to Ollama on `localhost` and writes only
to the vault.

Four exceptions, all in your control:

- **`LLM_PROVIDER=gemini`** sends the vault pages and raw sources that run
  reads to Google's API. `DEFAULT_PROVIDER` is `ollama`, `config/.env.example`
  ships the line commented out, and **no plist template in `launchd/` sets
  it**, so you have to turn it on yourself, per run or per job. The scheduled
  jobs all stay on Ollama as installed. `launchd/template-lint.plist.txt` set
  `LLM_PROVIDER=gemini` until 2026-09-10, on the argument that the weekly deep
  pass is the one place model quality decides whether the findings are worth
  reading. That argument still holds — against 12 planted defects Gemini named
  4 and the local model 2, so local is a working audit and not an equal one —
  and it is still not a good enough reason for a tracked file to route somebody
  else's vault off their machine the first time they run `install.sh`. That
  template now documents the two lines to add, and `install.sh` prints a
  warning naming the provider when a generated plist carries one. To switch
  per run instead:
  `LLM_PROVIDER=gemini .venv/bin/python wiki_ingest.py …`. Concrete plists are
  gitignored, so a generated job's settings never travel with a clone.
- **`ALLOW_REMOTE_OLLAMA=1` with a remote `OLLAMA_HOST`** sends the same
  material to that server instead of `localhost`. Without the first setting, a
  run refuses to call a host that is not loopback.
- **ntfy failure alerts** (`NTFY_URL`) carry the job name and an error string,
  truncated to 500 characters. In practice that error is a filename or a path.
  It is not *guaranteed* to be content-free, though: the detail passed to
  `notify_failure` is whatever exception ended the run, and a few carry a
  fragment of what they were reading — a `JSONDecodeError` from a malformed
  model response quotes part of that response, which mid-run is the page being
  written. Treat it as "filenames and paths, with a small tail risk", not as a
  guarantee.
- **`vault_snapshot.py`** pushes the vault to whatever git remote *the vault*
  has. That remote is yours to choose; make sure a private vault has a private
  remote.

## Treat `raw/` as untrusted input

This is the one that matters. Files you drop into `<vault>/raw/` are fed
verbatim to a tool-calling model that holds write access to `<vault>/wiki/`.
Anything in a source document is therefore reaching a model that can act on it,
and a document written to manipulate that model is a real attack, not a
theoretical one.

What contains it: `_safe_page_path` and `_safe_raw_path` in
`agent/wiki_tools.py` resolve every model-supplied filename and reject anything
landing outside `<vault>/wiki` and `<vault>/raw`. Both are tested directly
against `../`, `../../etc/passwd` and absolute paths; because they compare
against `.resolve()`d paths, a symlink pointing out of the vault is caught by
the same check. The exposed tools are all vault file I/O — no shell, no
network, and no path argument that bypasses those two guards. (Eight distinct
tools are advertised across the three ingest stages — `PLAN_TOOL_SCHEMAS`,
`CREATE_PAGE_TOOL_SCHEMAS`, `UPDATE_PAGE_TOOL_SCHEMAS` and `LOG_TOOL_SCHEMAS`
in `agent/wiki_tools.py`. No stage sees all eight; each is offered only what its
one job needs. Each ingest stage's dispatch resolves a ninth, `read_index`,
which is deliberately callable-but-unadvertised so a vault's `RULES.md` naming
it in prose still works. It is a read, and it is inside the same guards. The
read-only side does not resolve it at all: the index grows with the vault, so
it finds pages with `search_wiki_pages` instead. `wiki_query.py` runs on
`query_dispatch` and holds nothing beyond it. The deep lint's judgment pass
runs on `lint_dispatch`, which is `query_dispatch` plus a tenth tool,
`list_wiki_pages` — a bare page-name list with no summaries. That is the single
measured exception to the rule that a model-visible result must be bounded by
the answer rather than by vault size, and `AGENTS.md` records the 2026-09-11
measurement behind it, scopes it to that one pass and that one tool, and says
to re-measure before widening it.)

The sharpest of those limits is the split between the two stage-2 sets. Which
one a unit is offered is decided by whether its page is already on disk, not by
what the model or its plan asked for: a unit updating an existing page holds
`edit_wiki_page` and no tool that can replace a file, and a unit creating a new
one holds `write_wiki_page` and no way to edit. An update therefore cannot
throw the existing page away — the worst it can do is add wrong text, which the
diff still shows.

The split alone constrained which tool each unit got, not which file that tool
could be pointed at — and both tools take the page name as an argument. So a
unit handed `write_wiki_page`, because *its* page did not exist, could name a
page that did and replace it. Stage 2 now also binds each unit to its one
planned page (`_execute_dispatch` in `wiki_ingest.py`): a call naming any other
page is refused rather than quietly redirected, and the refusal names the page
that unit is there to write.

So the remaining blast radius of an argued-into-it model is the pages its own
plan named — wrong text on a page that was going to be touched anyway, which
the diff still shows.

`write_wiki_page` additionally refuses the two filenames Python owns,
`index.md` and `log.md` (`RESERVED` in `agent/wiki_tools.py`). Both sit inside
`wiki/`, so the path guards admit them; without the name check that tool was a
way to truncate the table of contents that `update_index` exists to protect, or
the operation log below.

What does **not** contain it: nothing stops a model from being argued into
writing wrong or attacker-chosen *content* at a legitimate path inside the
vault, including overwriting a page you trust. The blast radius is the vault's
contents, and that is the guarantee — file the untrusted material in a vault
you don't treat as authoritative.

### Which record to trust afterwards

`wiki/log.md` is written by the model, from the text it passes to `append_log`.
It is a useful narrative of what a run thought it was doing, but it is **not
evidence**: a source written to manipulate the model is also, by the same
means, writing that account of itself.

The record outside the model's reach is the structured log,
`logs/wiki_ingest.<vault>.log`. Python writes one line per dispatch — `tool_call
<name>(<args>) -> <result>` — from the actual call, before the model sees the
outcome and with no tool that can edit it. If a run's behaviour is in question,
that is the file to read. Each logged argument and result is clipped at 2,000
characters (`_LOG_VALUE_MAX_CHARS` in `agent/loop.py`) so the log keeps the
shape of a run rather than a second copy of the vault — but 2,000 characters of
a source or a page is still source and page content, which is why `logs/*.log*`
is gitignored.

Binaries in `raw/` are refused rather than decoded, for a related reason
documented at `_is_text_source`: a PNG decoded with `errors="replace"` yields
noise that the model confidently narrates into cited, entirely fabricated
claims.

## Secrets and local state

- `config/.env` holds `GEMINI_API_KEY` and `NTFY_TOKEN`. It is gitignored and
  has never been committed.
- Concrete `launchd/*.plist` files are gitignored — they carry absolute paths
  and may carry an API key in `EnvironmentVariables`. Only the placeholder
  templates are tracked.
- `logs/*.log*` is gitignored, trailing `*` included: rotated `.log.1` backups
  hold tool-call arguments and results, clipped at 2,000 characters each, which
  is still raw-source and wiki-page content.
- `logs/usage.jsonl*` is gitignored by its own rule. It holds token counts, not
  vault content.

If you fork this, re-check those four rules before your first push.

## Scope

A single-user CLI plus launchd jobs. No network listener, no daemon, no auth,
no multi-tenancy — the security boundary is your user account and macOS TCC.
It is not hardened for shared machines or for ingesting material from people
you don't trust.
