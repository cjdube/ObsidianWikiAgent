"""Audit a vault's wiki and report problems, on demand.

Report-only by default: without --fix it never writes to the vault. RULES.md
asks for "findings as a numbered list with suggested fixes", and the fixes
that matter need a human — deciding which of two overlapping pages survives is
judgment, not mechanics. The opt-in --fix flag applies only the provably-safe,
mechanical subset — stripping self-links, de-linking dead index entries, and
decoding escaped text back into the prose it damaged — and leaves every
judgment call untouched. The third one rewrites the body of a page a human
wrote, so it is the one to know about before you pass --fix; see
apply_safe_fixes for what "provably safe" means for each.

Two passes, split by what each is actually good at:

  Structural checks run in Python. Link integrity, orphans, index
  completeness and page format are exact, enumerable facts over every page.
  Asking a model to enumerate every page correctly is what produced the
  orphaned index in the first place (see update_index in agent/wiki_tools.py),
  so these run as code: instant, free, and they cannot miss one.

  --deep adds the checks code cannot do: contradictions between pages, two
  pages covering one concept under different names, pages whose subject is out
  of scope, and claims a newer source has overtaken. Both its passes receive
  the structural findings as context so they do not re-derive them.

  It runs two passes, split by how many pages a check needs at once. The scope
  sweep asks about one page per call and Python supplies the text, so it reads
  every page and answers the one question a single page can settle: is this
  subject out of scope. The judgment pass then searches and reads for itself,
  which is the only way to see the other three — they all need a second page to
  compare against, outdated claims included. That pass samples rather than
  sweeps, and says so in its own coverage line.

The prose report goes to stdout, for a human. Alongside it the run is logged
through setup_logger like the ingest and snapshot jobs are — run boundaries,
per-section counts, and the judgment pass's tool calls. That is what makes a
scheduled lint show up as a run in LocalLLMAgent's dashboard, which reports on
this repo's launchd jobs (see its docs/external-tasks.md). Findings log at INFO,
never WARNING: they're a weekly read, not an alert.

--json swaps the prose report for a machine-readable one, for a caller that
renders its own UI (LocalLLMAgent's /wiki/lint view shells out to exactly this).
It is the structural pass only, and it is deliberately silent — see _lint_json.

Usage:
    python wiki_lint.py --vault ~/Vaults/llm-wiki-learnings
    python wiki_lint.py --vault ~/Vaults/llm-wiki-learnings --deep
    python wiki_lint.py --vault ~/Vaults/llm-wiki-learnings --fix
    python wiki_lint.py --vault ~/Vaults/llm-wiki-learnings --json
"""

import argparse
import datetime
import functools
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from agent import budget
from agent.common import setup_logger, trim_launchd_log
from agent.loop import INCOMPLETE_PREFIX, complete_text, run_agent
from agent.notify import notify_failure
from agent.wiki_tools import (
    LIST_WIKI_PAGES_SCHEMA,
    QUERY_TOOL_SCHEMAS,
    RawScan,
    UNFILED_HEADING,
    atomic_write,
    get_ingested_sources,
    list_wiki_pages,
    query_dispatch,
    read_index,
    scan_raw,
)
# The ingest's own escaping guard, borrowed rather than re-implemented — see
# check_escaped_text.
from agent.wiki_tools import _quotes_outside_json
# What update_index reads a heading with, and the comparison it makes to decide
# two spellings name one section — see _index_section_twins.
from agent.wiki_tools import _section_title, _squash
from agent.wikilinks import (
    LINK_RE,
    delink_broken,
    linked_page_names,
    strip_links_to,
)

# Bounds for the --deep pass only. This is a scheduled unattended job against a
# provider that can be slow or down, and 120 iterations x 5 HTTP attempts is the
# same unbounded product that had wiki_ingest retrying for three hours.
#
# Raised from 30 on 2026-09-11, when the scope sweep joined this pass. 30 was
# sized for one conversation costing a couple of minutes. The sweep is one call
# per page: measured at 17.1s a page over 70 real pages with a second model
# resident on the GPU, which is 2.7 hours at 569 pages. The job moved from
# Sunday 10:00 to Sunday 22:00 so those hours fall where nothing competes for
# the one Ollama slot — see launchd/local.wikiagent.learnings-lint.plist.
#
# Because the number got big it stopped being what catches a wedged server.
# SWEEP_PAGE_CEILING_SECONDS does that now, in minutes rather than four
# hours. This is the outer stop for a run that is merely far slower than it has
# ever been measured to be.
#
# Raised from 240 on 2026-11-26: at 1,100 pages the sweep took 199 min and the
# judgment pass ran out of time. 300 still ends by 03:00 Monday, before the
# 03:30 source writes. Numbers in docs/agent-context.md.
DEEP_RUN_BUDGET_MINUTES = 300
MAX_DEEP_RETRIES = 8

# Raised from 60 on 2026-09-03. At 60, three of three measured Gemini passes
# over a 533-page vault spent the whole allowance searching and returned
# [incomplete] instead of a report, so the weekly job produced nothing; the
# local model self-limits around 20-28 calls and was never the binding
# constraint. At 120 both providers finish, the slowest measured pass was 235s,
# and DEEP_RUN_BUDGET_MINUTES still stops a wedged run. This bounds sampling
# effort, not thoroughness: the pass samples the vault, it does not sweep it.
MAX_DEEP_ITERATIONS = 120

# Bounds for the scope sweep only. A per-run deadline cannot protect the shared
# Ollama slot here the way it protects one conversation: the sweep is 569
# separate calls, so a server that wedges on call three would sit inside the
# whole run budget without finishing anything, and a longer budget makes that
# worse rather than better. These bound the wedge at one page.
#
# The ceiling is each call's HTTP timeout, not a check made after the call
# returns: until 2026-10-16 it was the latter, which stopped slow pages that
# finished but never a call that hung, so a wedge actually ran 3 x
# OLLAMA_TIMEOUT (600s), about 30 minutes. Now a wedged page dies after
# 1 + MAX_SWEEP_RETRIES attempts of SWEEP_PAGE_CEILING_SECONDS plus backoff,
# about 7.6 minutes, and a page that times out once is retried, not fatal.
#
# 150s is 1.4x the slowest healthy page measured, and the margin stays 1.4x
# because the idle box has the worse tail. On qwen3.8:27b-mlx: 70 real pages
# with a second model resident on the GPU gave mean 17.1s, median 13.5s,
# slowest 61.1s; the whole 569-page vault on an idle GPU gave mean 10.0s,
# median 7.6s, slowest 83.8s. The ceiling was 120s until the 807-page run of
# 2026-10-11: 'ibis-framework' took 101.5s and finished normally with a CLEAN
# verdict. Its prompt was the same 3,921 tokens as the week it took 4.9s; the
# reply grew from 92 to 2,937 tokens. So a page past the ceiling is not always
# stuck: a large page ('wren', 14.8k prompt tokens, 97.0s) and a long reply
# are both slow and healthy. Raise this only against a fresh slowest-page
# figure, and remember that raising it widens the wedge these two constants
# exist to bound.
#
# Two retries because a page is one unit of work and there are hundreds of
# them. The judgment pass gets eight for one conversation; giving each page
# eight would restore exactly the unbounded product agent/budget.py exists to
# stop.
SWEEP_PAGE_CEILING_SECONDS = 150
MAX_SWEEP_RETRIES = 2

LINT_WRAPPER = """

You are auditing this wiki. A structural pass has already run in code and
found every broken link, orphan page, index gap and page-format violation —
those are listed below, and you must NOT repeat them or re-check them.

Your job is only the checks that need judgment:

1. Contradictions — two pages asserting incompatible things.
2. Duplicate concepts — two pages covering the same subject under different
   names (they will not share a title, or the structural pass would have
   caught them).
3. Out-of-scope pages — subjects the Scope section above excludes.
4. Outdated claims — a claim a later source has superseded.

Call list_wiki_pages to see every page name, and search_wiki_pages to find
the pages a category concerns, then read them.
Report findings as a numbered list, each naming the specific pages and a
suggested fix. Report only
what you actually verified by reading the pages — if you find nothing in a
category, say so rather than inventing something. Do not write to the wiki."""


SWEEP_CLEAN, SWEEP_FINDING, SWEEP_UNPARSED = "CLEAN", "FINDING", "UNPARSED"
_VERDICT = "VERDICT:"

# Pass A. One page per call, the page's text supplied by the caller, no read
# tool offered — so "every page was judged" is a property of a for-loop rather
# than a claim about the model's diligence. LINT_WRAPPER's pass samples: over a
# 70-page slice it opened 24 of 70, called the wiki clean, and stopped with 20
# minutes of its budget unspent.
#
# ONE CATEGORY, NOT FOUR. Only out-of-scope survives being shown a single page.
# Contradictions and duplicates obviously need two, and so do outdated claims:
# every `outdated` defect in tools/lint_defects/seed.json names a DIFFERENT
# superseding page. Nine of those twelve planted defects are pairwise, which is
# why LINT_WRAPPER's pass is not replaced by this one.
#
# THE VERDICT GOES LAST, and that ordering is the whole trick. think=False
# leaves the model's reasoning nowhere to live but the reply, so demanding the
# verdict on line one is demanding a guess: measured that way it flagged 15 of
# 35 fixture pages and then argued itself back to clean inside nine of them.
# Verdict-last on the same fixture: 3 of 3 recall, zero false positives.
SCOPE_SWEEP_WRAPPER = f"""

You are auditing ONE page of this wiki. That page is below, in full. It is the
only page you can see and the only page you may judge.

Judge one thing only: does the Scope section above exclude this page's subject?

Do NOT report contradictions, duplicate concepts, or outdated claims. Each of
those needs a second page to compare against and you do not have one. Another
pass does that work.

Work it out in a few sentences if you need to. Then finish.

The LAST line of your reply must be exactly one of these two lines:

{_VERDICT} {SWEEP_CLEAN}
{_VERDICT} {SWEEP_FINDING}

Use {_VERDICT} {SWEEP_FINDING} only when the Scope section excludes this page's
subject. When it does, put one numbered item directly above that line naming
this page, quoting the Scope line that excludes it, and giving a one-sentence
fix.

Write nothing after the verdict line."""


# MEASURED 2026-09-11. This is the one deviation from QUERY_TOOL_SCHEMAS, and
# it is deliberately narrow: the judgment pass gets list_wiki_pages,
# wiki_query.py does not.
#
# AGENTS.md says to keep model-visible catalogue results bounded by the answer
# rather than by vault size, and that rule is right about the *index*: with
# summaries it is 90.8 KB, about 35% of a 65,536-token window, and it grows
# forever. A bare list of page names is a different object — 12.7 KB and 4.9%
# of the window at 609 pages — and the ban was never measured separately for
# it. The incident behind the rule is LocalLLMAgent's, where a 62 KB index met
# an 8 KB result cap and exposed 42 of 388 entries silently; no such cap exists
# on this side.
#
# LINT_WRAPPER used to tell the model no such tool existed, so the pass guessed
# its search terms and could not miss what it could not name. Six Tier B trials
# against a 609-page copy say the names are worth having:
#
#     no list tool, 3 trials   recall 1.0 of 12, 29 pages read, 603s
#     list tool, 6 trials      recall 4.2 of 12, 56 pages read, 964s
#
# The gain is coverage, not cleverness: the pass reads roughly twice as many
# pages and finds roughly four times as many planted defects. It costs about
# 60% more wall clock, well inside DEEP_RUN_BUDGET_MINUTES.
#
# The list itself is not what fills the window; the extra page reads are. The
# first three of those trials ran at OLLAMA_NUM_CTX=65536 and peaked at 113%,
# which Ollama does not report as an error — it drops the oldest messages, so
# one report in three was written without RULES.md. config/.env now pins
# 131072, where the same run peaks at 42%. Do not lower it back.
LINT_TOOL_SCHEMAS = QUERY_TOOL_SCHEMAS + [LIST_WIKI_PAGES_SCHEMA]


def lint_dispatch(vault_path: str) -> dict:
    """query_dispatch plus the one tool only the judgment pass advertises."""
    return {
        **query_dispatch(vault_path),
        "list_wiki_pages": functools.partial(list_wiki_pages, vault_path),
    }


def _pages(vault_path: str) -> dict[str, str]:
    """{slug: content} for every real wiki page."""
    wiki_dir = Path(vault_path) / "wiki"
    return {
        name[: -len(".md")]: (wiki_dir / name).read_text(encoding="utf-8", errors="replace")
        for name in list_wiki_pages(vault_path)["pages"]
    }


def _field(content: str, label: str) -> str | None:
    for line in content.splitlines():
        if line.startswith(f"**{label}**:"):
            return line.split(":", 1)[1].strip()
    return None


def _title(content: str) -> str | None:
    """The page's '# Title' heading, or None if it has none."""
    return next(
        (l[2:].strip() for l in content.splitlines() if l.startswith("# ")), None
    )


def check_links(pages: dict[str, str]) -> list[str]:
    """Wiki-links pointing at pages that do not exist, and self-links."""
    findings = []
    for slug, content in sorted(pages.items()):
        for target in sorted(linked_page_names(content)):
            if target == slug:
                findings.append(f"{slug}.md links to itself — remove the self-link.")
            elif target not in pages:
                findings.append(
                    f"{slug}.md links to [[{target}]], which has no page — "
                    f"create it, repoint the link, or make it plain text."
                )
    return findings


# A slug ending in an ISO date is a dated chronological log (daily-chrome-…,
# ai-chat-learnings-…, strategic-weekly-review-…), not a concept. Nothing has
# reason to link *to* "July 22's browsing log," so being reachable only from
# the index is the right bar for these — flagging them as orphans reports a
# non-problem every ingest run creates.
_DATED_LOG = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def check_orphans(pages: dict[str, str]) -> list[str]:
    """Concept pages nothing links to. The index does not count: being listed
    in the table of contents is not the same as being reachable from related
    work. Dated chronological logs are exempt (see _DATED_LOG) — they are leaf
    notes by nature, and still count as linkers to the pages they reference."""
    inbound = {slug: set() for slug in pages}
    for slug, content in pages.items():
        for target in linked_page_names(content):
            if target in inbound and target != slug:
                inbound[target].add(slug)
    return [
        f"{slug}.md is an orphan — no other page links to it. Link it from a "
        f"related page, or reconsider whether it earns its own page."
        for slug in sorted(pages)
        if not inbound[slug] and not _DATED_LOG.search(slug)
    ]


def _unfiled_entries(content: str) -> set[str]:
    """Page names listed under the index's Unfiled heading."""
    names, inside = set(), False
    for line in content.splitlines():
        if line.strip() == UNFILED_HEADING:
            inside = True
            continue
        if inside and line.startswith("## "):
            break
        if inside:
            names |= linked_page_names(line)
    return names


def _index_section_twins(content: str) -> list[str]:
    """Headings that name one section under different spellings.

    update_index has reused a section that differs only in punctuation since
    2026-09-07, but a heading typed by hand in Obsidian never goes through it.
    'AI & Agent-Development' sat beside 'AI & Agent Development' from
    2026-08-26 to 2026-09-07 holding one stranded page, and no check saw it:
    every link resolved, nothing was Unfiled, lint reported zero findings.
    _squash is the comparison update_index itself makes, so the write path and
    the lint agree on what counts as the same section.
    """
    by_squash: dict[str, list[str]] = {}
    for line in content.splitlines():
        if (title := _section_title(line)) is not None:
            by_squash.setdefault(_squash(title), []).append(title)
    return [
        f"index.md has {len(titles)} headings for one section: "
        f"{', '.join(repr(t) for t in titles)}. Only the first one receives "
        f"pages, so the rest strand whatever sits under them — keep the first, "
        f"move those pages below it, and delete the spare headings."
        for _, titles in sorted(by_squash.items())
        if len(titles) > 1
    ]


def check_index(vault_path: str, pages: dict[str, str]) -> list[str]:
    """Index completeness in both directions, plus the Unfiled backlog.

    update_index guarantees every page is listed, but it never prunes links to
    pages that were deleted.

    Section twins are checked here for the same reason as Unfiled: this is the
    only check that reads the index, and a second heading for one section is
    invisible to every other one.

    Unfiled is counted here because nothing else watches it. _normalize_index
    recomputes that heading on every update_index call, so deleting a section
    heading by hand silently drops its pages there; the ingest's own warning
    (see _file_planned_page in wiki_ingest.py) only covers pages that one run
    wrote. Zero is the baseline — the vault has had no Unfiled heading since
    2026-08-31 — so any count at all is drift, and one finding reports the
    whole backlog rather than one per page.
    """
    content = read_index(vault_path)["content"]
    linked = linked_page_names(content)
    findings = [
        f"{slug}.md is not linked from index.md — update_index should have "
        f"caught this; check it ran."
        for slug in sorted(set(pages) - linked)
    ]
    findings += [
        f"index.md links to [[{name}]], which has no page — the page was "
        f"deleted and the index entry left behind; remove the entry."
        for name in sorted(linked - set(pages))
    ]
    findings += _index_section_twins(content)
    if unfiled := _unfiled_entries(content):
        shown = sorted(unfiled)
        listed = ", ".join(shown[:5])
        if len(shown) > 5:
            listed += f", and {len(shown) - 5} more"
        findings.append(
            f"{len(shown)} page(s) sit under the index's Unfiled heading "
            f"({listed}). File each under a real section, and check why they "
            f"landed there — a section heading removed by hand, or an ingest "
            f"that planned pages without one."
        )
    return findings


def _cited_sources(sources: str, raw: set[str]) -> list[str]:
    """Split a Sources line into the filenames it cites.

    Entries are comma-separated, but a filename may itself contain a comma —
    clippings are named after the article title, and titles have commas in
    them. Splitting blind turns one real citation into two fragments that
    match nothing, and the page gets reported for inventing sources it cited
    correctly. Observed 2026-08-02: six pages citing one clipping produced
    twelve findings, every one of them false.

    There is no delimiter that tells a separating comma from a filename's own,
    so the raw/ listing arbitrates: consecutive fragments are rejoined when
    they spell a file that actually exists, longest run first. A citation that
    matches nothing is left split on its commas — it is already being reported
    as unresolvable, and guessing at its boundaries would not change that."""
    parts = sources.split(",")
    cited, i = [], 0
    while i < len(parts):
        for j in range(len(parts), i, -1):
            candidate = ",".join(parts[i:j]).strip().strip("[]`")
            if candidate in raw:
                cited.append(candidate)
                i = j
                break
        else:
            cited.append(parts[i].strip().strip("[]`"))
            i += 1
    return cited


def _letters(s: str) -> str:
    """A name reduced to its letters and digits, for comparing a slug against a
    title without tripping over how each spells the gaps between words."""
    # NFKC first, so the title 'Harness²' matches the slug 'harness-2'.
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("&", "and"))


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance. Only ever called on two spellings of one page
    name, so the quadratic cost is over a few dozen characters."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def check_slug_typos(pages: dict[str, str]) -> list[str]:
    """Pages whose filename looks like a misspelling of their own title.

    write_wiki_page takes the slug as an argument rather than deriving it, so
    the model can title a page 'Ollama Thread Wedges' and file it as
    olloma-thread-wedges.md. Nothing downstream notices: the page is written,
    the index entry is built from the same wrong slug, and the run exits clean
    (observed 2026-08-05). The result is a page whose filename contradicts its
    subject and which no search for the real spelling will find.

    Slug and title legitimately diverge all the time, so the comparison ignores
    everything that is not a letter or digit — 'Innovator's Dilemma' filing as
    innovators-dilemma, 'LocalLLMAgent' as local-llm-agent and 'Context Routing
    Trade-offs' as context-routing-tradeoffs are all differences in separators
    only, and all reduce to a distance of 0. What is left is a difference
    *inside* a word, which is what a typo is.

    The threshold is one character, which is narrow on purpose. Over the 312
    pages this was tuned against, distance 1 flagged exactly the real typo and
    nothing else; distance 2 additionally flagged hybrid-agent-architecture,
    titled 'Hybrid AI Agent Architecture', where the shorter slug is a
    deliberate choice and not a mistake. A two-character typo therefore slips
    through — the trade is deliberate, since a check that cries wolf on
    correct pages is one nobody reads.
    """
    findings = []
    for slug, content in sorted(pages.items()):
        # _letters ignores separators, so the comparison below cannot see this.
        if re.search(r"\s", slug):
            findings.append(
                f"{slug}.md has a space in its name. Rename it to "
                f"{'-'.join(slug.split())}.md and update the links to it."
            )
        title = _title(content)
        if not title:
            continue
        if _edit_distance(_letters(title), _letters(slug)) == 1:
            findings.append(
                f"{slug}.md is titled '# {title}', which spells the name "
                f"differently — the filename looks like a typo. Rename the "
                f"page and update the [[{slug}]] link in index.md."
            )
    return findings


def check_format(
    vault_path: str,
    pages: dict[str, str],
    today: datetime.date,
    scan: RawScan = None,
) -> list[str]:
    """The page format RULES.md requires — the defect classes a weaker model
    reliably produces: slug-as-title, placeholder and future dates, and
    citations to sources that do not exist."""
    # Binaries too: the queue deliberately hides them from the *model*, but a
    # citation's job is to point at a file that exists, and a PDF or screenshot
    # in raw/ does. Checking against the readable set alone reported every page
    # citing one as having invented the source — the same class of false
    # positive _cited_sources was written to kill, through another door.
    scan = scan or scan_raw(vault_path)
    raw = set(scan.text) | set(scan.binary)
    findings = []
    for slug, content in sorted(pages.items()):
        title = _title(content)
        if not title:
            findings.append(f"{slug}.md has no '# Title' heading.")
        elif title == slug:
            findings.append(
                f"{slug}.md uses its slug as the title ('# {title}') — "
                f"give it a real human-readable title."
            )

        for label in ("Summary", "Sources", "Last updated"):
            if _field(content, label) is None:
                findings.append(f"{slug}.md is missing its '**{label}**:' line.")

        updated = _field(content, "Last updated")
        if updated is not None:
            # The regex only proves the shape. '2026-13-45' matches it and then
            # makes fromisoformat raise — which aborted the entire lint run,
            # report and all, on a page this very check exists to report. An
            # invented month is exactly what a model that invents dates emits,
            # so it is reported like any other unusable date rather than raised.
            parsed = None
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", updated):
                try:
                    parsed = datetime.date.fromisoformat(updated)
                except ValueError:
                    pass
            if parsed is None:
                findings.append(
                    f"{slug}.md has a non-ISO 'Last updated' ({updated!r}) — "
                    f"use a plain date like {today.isoformat()}."
                )
            elif parsed > today:
                findings.append(
                    f"{slug}.md is dated {updated}, in the future — "
                    f"the model invented a date."
                )

        sources = _field(content, "Sources")
        if sources:
            for src in _cited_sources(sources, raw):
                if not src:
                    continue
                if "/" in src:
                    findings.append(
                        f"{slug}.md cites '{src}' with a directory prefix — "
                        f"cite the bare filename '{Path(src).name}'."
                    )
                elif src not in raw:
                    findings.append(
                        f"{slug}.md cites '{src}', which is not a file in raw/ — "
                        f"the citation is invented or the source was removed."
                    )
    return findings


# A lens page carries YAML frontmatter — `lens: true` plus its own check
# config — that a consuming agent reads to discover and configure it. Only the
# body reliably survives an ingest: write_wiki_page replaces the whole file and
# the model rebuilds the page from what it read, dropping frontmatter it has no
# reason to reproduce. Observed 2026-07-27: ai-slop.md lost `lens: true`,
# max_em_dashes_per_sentence and banned_phrases in a single run, silently fell
# out of the consumer's lens list, and took its mechanical prose checks with it
# — no error anywhere, because nothing reads frontmatter to know it's missing.
# The body always names the consuming tool, so that prose is the tell that the
# marker should still be there.
#
# This is the one check keyed to a convention outside the vault; every other
# check here is pure wiki structure. It earns the coupling by catching silent
# deletion of hand-authored config that nothing else can detect.
_LENS_PROSE = re.compile(r"evaluate_against")
_LENS_MARKER = re.compile(r"^lens:\s*true\s*$", re.MULTILINE | re.IGNORECASE)
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)


def check_lens_frontmatter(pages: dict[str, str]) -> list[str]:
    """Pages that describe themselves as an evaluation lens but no longer carry
    the `lens: true` marker that makes them one.

    Dated logs are exempt (see _DATED_LOG). A lens is a concept page a human
    authored; a dated capture is a record of one day, and RULES.md's "What earns
    a page" names it after its source rather than after any concept. So a dated page can only
    ever *mention* the tool — ai-chat-learnings-2026-08-03.md was reported for
    the line "Updated `docs/tool-loading.md` to include `evaluate_against` in
    the `web` group", which is a note about a day's work, not a self-description.
    Exempting them cannot hide a real lens, and the alternative (reading around
    inline code) would still flag the next page that discusses the tool in prose.
    """
    findings = []
    for slug, content in sorted(pages.items()):
        if _DATED_LOG.search(slug) or not _LENS_PROSE.search(content):
            continue
        block = _FRONTMATTER.match(content)
        if block and _LENS_MARKER.search(block.group(1)):
            continue
        findings.append(
            f"{slug}.md describes itself as an evaluate_against lens but has no "
            f"'lens: true' frontmatter — an ingest rewrite drops the whole YAML "
            f"block; restore it from a vault snapshot or the lens is invisible."
        )
    return findings


def check_escaped_text(pages: dict[str, str]) -> list[str]:
    """Pages holding JSON escaping as literal text — `\\"` where a quote
    belongs, `\\u2019` where a curly apostrophe does.

    The damage this looks for is the quiet kind. A body that arrives collapsed
    into one line is caught at the boundary and is obvious besides; a body whose
    newlines are fine but whose every quotation carries a backslash lands
    looking almost right, renders as backslashes in Obsidian, and was invisible
    to every check here. 41 lines across 23 pages accumulated that way and were
    found only by reading the vault, on 2026-08-21.

    write_wiki_page and edit_wiki_page both decode this now, so the ingest
    cannot be the source any more. What this catches is the other routes — a
    hand edit, a page restored from an older snapshot, a vault touched by
    something that never went through the tools.

    The test *is* the guard: a page is damaged exactly when running it through
    _quotes_outside_json would change it. Sharing the rule rather than restating
    it is deliberate, and the same reasoning that gave [[wiki-link]] syntax one
    owner — a check and the code that repairs it must not be able to disagree
    about what counts, or the report names pages that the fix then leaves alone.
    That also means the two exemptions come along for free: a ```json fence,
    where the backslash is real syntax, and a line about escaping, which is
    showing one on purpose.
    """
    findings = []
    for slug, content in sorted(pages.items()):
        decoded = _quotes_outside_json(content)
        if decoded == content:
            continue
        bad = [
            i for i, (before, after)
            in enumerate(zip(content.split("\n"), decoded.split("\n")), 1)
            if before != after
        ]
        where = f"line {bad[0]}" if len(bad) == 1 else f"{len(bad)} lines, first at {bad[0]}"
        findings.append(
            f"{slug}.md holds JSON escaping as literal text ({where}) — a "
            f"quote or apostrophe written as `\\\"` or `\\u2019`. It renders "
            f"with the backslashes in Obsidian. The ingest decodes this now, so "
            f"a page still carrying it was edited outside the tools."
        )
    return findings


def check_duplicate_titles(pages: dict[str, str]) -> list[str]:
    """Two pages with the same title are the same page. Concepts duplicated
    under *different* titles need judgment and are left to the --deep pass."""
    by_title: dict[str, list[str]] = {}
    for slug, content in pages.items():
        title = _title(content)
        if title:
            by_title.setdefault(title.lower(), []).append(slug)
    return [
        f"{' and '.join(f'{s}.md' for s in sorted(slugs))} share the title "
        f"'{title}' — merge them and redirect inbound links."
        for title, slugs in sorted(by_title.items())
        if len(slugs) > 1
    ]


# Two pages whose text is identical once each one's own name is blanked out were
# written from a single template with the subject swapped. Observed 2026-08-02:
# fable.md and sol.md, two genuinely different products that one source named in
# a single clause and distinguished in no way, so the model asserted the same
# four facts about both. Nothing structural caught it — the titles differ so
# check_duplicate_titles was blind, and each links to the other so neither was an
# orphan — and it took a model pass over the whole vault to notice something a
# string comparison settles for free.
#
# Names are blanked instead of comparing pages pairwise so this stays one pass
# over the vault. Blanking every link target is what absorbs the asymmetry these
# pairs always have: each twin links to the other, and to nothing else different.
_UPDATED_LINE = re.compile(r"^\*\*Last updated\*\*:.*$", re.MULTILINE)

# Below this, a skeleton is too short to mean anything — two pages that are
# little more than a heading would otherwise match each other on structure alone.
_MIN_SKELETON = 80


def _skeleton(slug: str, content: str) -> str:
    """The page with everything naming *this particular page* removed: its slug
    and title wherever they appear, every link target, and the Last updated date
    (metadata, and the one field twins routinely differ on). What survives is the
    template the page was filled in from."""
    body = _UPDATED_LINE.sub("", content)
    body = LINK_RE.sub("[[·]]", body)
    title = _title(content) or ""
    names = {n for n in (slug, slug.replace("-", " "), title) if n}
    # Longest first, so "model fusion" is blanked before a bare "model" can
    # carve it up into something that no longer matches its twin.
    for name in sorted(names, key=len, reverse=True):
        body = re.sub(rf"\b{re.escape(name)}\b", "·", body, flags=re.IGNORECASE)
    return " ".join(body.split())


def check_template_twins(pages: dict[str, str]) -> list[str]:
    """Pages that are one template filled in twice. Unlike check_duplicate_titles
    this catches twins with different names, and unlike the --deep pass it costs
    nothing and cannot hallucinate: the pages really are character-identical
    apart from what names them."""
    by_skeleton: dict[str, list[str]] = {}
    for slug, content in sorted(pages.items()):
        skeleton = _skeleton(slug, content)
        if len(skeleton) >= _MIN_SKELETON:
            by_skeleton.setdefault(skeleton, []).append(slug)
    return [
        f"{' and '.join(f'{s}.md' for s in slugs)} are one template filled in "
        f"twice — identical once each page's own name is removed. Merge them, or "
        f"give each page content specific to its own subject."
        for slugs in sorted(by_skeleton.values())
        if len(slugs) > 1
    ]


def check_source_coverage(
    vault_path: str, pages: dict[str, str], scan: RawScan = None
) -> list[str]:
    """Dated sources the ingest recorded as done that produced no page of their
    own — the one thing RULES.md's "What earns a page" makes mandatory for a
    dated capture.

    _ingest_source used to mark a source ingested as soon as *any* write landed,
    so a run that wrote one topic page and stopped was indistinguishable from one
    that did the whole job, and .ingested.json then guaranteed it was never
    retried. Observed 2026-08-03: AI-Chat-Learnings-2026-08-03.md was marked done
    having written 3 of its 8 sessions into topic pages, with no dated page and
    no log.md entry at all. Two sessions' material is simply absent from the
    vault, and nothing reported it for two weeks.

    The staged ingest closed that hole at the source — it plans the page set up
    front and marks a source only when every planned page landed. This check
    stays because it is the backstop for the case the plan itself is wrong: a
    stage 1 that never proposes the dated page produces a "complete" run with the
    same gap, and only a rule that knows the page must exist can see it.

    The dated page is the check because it is the only per-source artefact whose
    name is knowable in advance. Topic pages vary by content and cannot be
    predicted; the log entry is free text. A missing dated page does not prove
    material was lost, but every loss of this shape shows up as one.

    Scoped to sources still present in raw/ and already marked ingested: a
    source still in the queue has not failed at anything, and one deleted from
    raw/ is a decision, not a gap."""
    ingested = set(get_ingested_sources(vault_path))
    named = {_letters(slug) for slug in pages}
    findings = []
    for name in sorted((scan or scan_raw(vault_path)).text):
        stem = name.rsplit(".", 1)[0]
        if name not in ingested or not _DATED_LOG.search(stem):
            continue
        if _letters(stem) not in named:
            findings.append(
                # Not "stopped early": on 2026-11-06 a finished run named the
                # dated page from the source's H1, and a re-run would restate it.
                f"{name} is recorded as ingested but has no page named after "
                f"it. Read that run's note in runs/ first. If its dated page "
                f"exists under another name, rename that page to "
                f"{stem.lower()}. Re-run the source only if material is "
                f"missing, and read the diff after: a re-run plans again and "
                f"can restate what is already there."
            )
    return findings


def structural_findings(
    vault_path: str,
    today: datetime.date = None,
    pages: dict[str, str] = None,
    scan: RawScan = None,
) -> dict[str, list[str]]:
    """Every structural check, over one read of the pages and one walk of raw/.

    `pages` and `scan` exist for the same reason: two checks each need the raw/
    listing and every check needs the pages, and each used to fetch its own. A
    lint therefore walked raw/ three times, probing every file for a NUL byte
    each time.
    """
    today = today or datetime.date.today()
    pages = _pages(vault_path) if pages is None else pages
    scan = scan_raw(vault_path) if scan is None else scan
    return {
        "Broken and self links": check_links(pages),
        "Orphan pages": check_orphans(pages),
        "Index integrity": check_index(vault_path, pages),
        "Source coverage": check_source_coverage(vault_path, pages, scan),
        "Page format": check_format(vault_path, pages, today, scan),
        "Misspelled slugs": check_slug_typos(pages),
        "Duplicate titles": check_duplicate_titles(pages),
        "Template twins": check_template_twins(pages),
        "Lens integrity": check_lens_frontmatter(pages),
        "Escaped text": check_escaped_text(pages),
    }


def apply_safe_fixes(vault_path: str, pages: dict[str, str]) -> list[str]:
    """Apply only the provably-safe, mechanical fixes and return a log of what
    changed. This is the one place wiki_lint writes to the vault, gated behind
    --fix. Every judgment call — orphans, duplicate concepts, broken body links
    (create-vs-delink), bad dates, invented citations — is deliberately left
    for a human. `pages` is updated in place to reflect the writes.

    Three fixes qualify as safe:
      1. Self-links — a page linking to itself is never meaningful.
      2. Dead index links — a table-of-contents entry pointing at no real page
         (reusing the same de-linking the ingest guard applies).
      3. Escaped text — `\\"` where a quote belongs, `\\u2019` where an
         apostrophe does (reusing the ingest's own decode).

    Each goes through the module the matching check reads with — agent/
    wikilinks.py for the two link fixes, _quotes_outside_json for the third.
    That shared code is the point: this function writes to the vault on the
    strength of what a check reported, so a fix that recognised damage the check
    did not could edit a page nobody was told about.

    Fix 3 earns its place here on evidence rather than on argument. Run against
    the 23 pages that held this damage on 2026-08-21 it reproduces, byte for
    byte, a sweep that was done by hand and inspected line by line; run against
    the vault as it now stands it changes nothing. Its two exemptions — a
    ```json fence, where the backslash is real syntax, and a line about escaping,
    which is showing one on purpose — come from the shared function, so the check
    and the fix cannot disagree about them either."""
    wiki_dir = Path(vault_path) / "wiki"
    changes: list[str] = []

    for slug in sorted(pages):
        original = pages[slug]
        content = original
        notes: list[str] = []

        # Before the link pass, so anything the decode reveals is a real link by
        # the time strip_links_to reads it.
        decoded = _quotes_outside_json(content)
        if decoded != content:
            n = sum(
                1 for before, after in zip(content.split("\n"), decoded.split("\n"))
                if before != after
            )
            content = decoded
            notes.append(f"decoded escaped text on {n} line{'s' if n > 1 else ''}")

        content, n = strip_links_to(content, slug)
        if n:
            notes.append(f"removed {n} self-link{'s' if n > 1 else ''}")

        # One write per page however many fixes applied, reported separately.
        if content != original:
            atomic_write(wiki_dir / f"{slug}.md", content)
            pages[slug] = content
            changes.extend(f"{slug}.md: {note}" for note in notes)

    index_path = wiki_dir / "index.md"
    if index_path.is_file():
        cleaned, n = delink_broken(index_path.read_text(encoding="utf-8"), set(pages))
        if n:
            atomic_write(index_path, cleaned)
            changes.append(f"index.md: de-linked {n} dead link{'s' if n > 1 else ''}")

    return changes


def _render(findings: dict[str, list[str]]) -> tuple[str, int]:
    lines, n = [], 0
    for section, items in findings.items():
        if not items:
            continue
        lines.append(f"\n## {section}\n")
        for item in items:
            n += 1
            lines.append(f"{n}. {item}")
    return "\n".join(lines), n


def verdict_of(reply: str) -> str:
    """SWEEP_CLEAN, SWEEP_FINDING or SWEEP_UNPARSED, from the last verdict line.

    Scanned from the end because the model reasons on its way there and may use
    both words while doing so; reading the first line scored nine in-scope
    fixture pages as scope violations.

    A reply with no verdict line is SWEEP_UNPARSED on purpose and is never
    folded into clean. A sweep that treats prose it could not read as a clean
    page prints exactly the false all-clear this whole design exists to stop —
    and on the first measured run three of ten flagged replies were the model
    reasoning its way to clean without ever saying so.
    """
    for line in reversed(reply.strip().splitlines()):
        line = line.strip().lstrip("*# ").rstrip("*.")
        if line.upper().startswith(_VERDICT):
            answer = line[len(_VERDICT):].strip().upper()
            if answer.startswith(SWEEP_FINDING):
                return SWEEP_FINDING
            if answer.startswith(SWEEP_CLEAN):
                return SWEEP_CLEAN
    return SWEEP_UNPARSED


_NUMBERED = re.compile(r"^\s*\d+[.)]\s+")


def _sweep_body(reply: str) -> str:
    """The finding the prompt asked for: one numbered item, directly above the
    verdict line.

    Read from the end for the same reason the verdict is — the model reasons on
    its way there, and that reasoning is often itself a numbered list. Two
    rules, in this order:

    Take the last paragraph. Reading the last numbered line of the whole reply
    was not enough: on the 569-page run one page worked through a numbered
    checklist of Scope lines and then concluded in prose below it, so the
    report led with 'Is it "Meetings, social..."? No.' A conclusion that comes
    after a blank line is the finding; the checklist above it is not.

    Then, inside that paragraph, take the last numbered line. The model usually
    writes one sentence of reasoning and the numbered item under it with no
    blank line between, and only the numbered item belongs in the report.

    Nothing is ever dropped to nothing: the verdict already said FINDING and
    scope_sweep prints the page name beside this text, so a flagged page cannot
    go quiet. A stray paragraph of reasoning is a nuisance; a silent page is
    the false all-clear this pass exists to prevent.
    """
    kept = "\n".join(
        ln for ln in reply.strip().splitlines()
        if not ln.strip().lstrip("*# ").rstrip("*.").upper()
        .startswith(_VERDICT)
    ).strip()
    last = re.split(r"\n\s*\n", kept)[-1].strip().splitlines()
    starts = [i for i, ln in enumerate(last) if _NUMBERED.match(ln)]
    if starts:
        last = last[starts[-1]:]
        last[0] = _NUMBERED.sub("", last[0])
    return "\n".join(last).strip()


def scope_sweep(pages: dict[str, str], rules: str,
                logger=None) -> tuple[list[str], list[str], dict[str, int]]:
    """Judge every page against the Scope section. Returns (findings,
    unreadable page slugs, verdict counts).

    Runs before the judgment pass because it is the deterministic half of the
    report and reads better first. It is not insurance against the budget: a
    wedged page dies after its retries at SWEEP_PAGE_CEILING_SECONDS each,
    and a sweep that legitimately
    outruns DEEP_RUN_BUDGET_MINUTES has been sized wrong, not unlucky.

    A sweep that does die still hands back what it found. BudgetExceeded is
    re-raised with the partial result attached as `.partial`, because the cost
    of losing it is the whole pass: this is the one pass whose wall clock grows
    with the vault, so hitting the ceiling is the expected end for a vault that
    has outgrown its budget, not a rare crash. The findings used to be local to
    this function and simply vanished — only the per-page verdict lines in the
    log survived, and those carry the verdict without the finding text.
    """
    system_prompt = rules + SCOPE_SWEEP_WRAPPER
    findings: list[str] = []
    unreadable: list[str] = []
    counts = {SWEEP_CLEAN: 0, SWEEP_FINDING: 0, SWEEP_UNPARSED: 0}

    try:
        for i, (slug, content) in enumerate(pages.items(), 1):
            budget.check(f"scope sweep at {slug}")
            # Each page is its own unit of work for the retry ceiling. Counting
            # retries across the whole sweep would let a wedged server stay
            # under every per-call cap while the total ran to hundreds, which is
            # the failure agent/budget.py was written for.
            budget.start_source(f"scope sweep: {slug}", MAX_SWEEP_RETRIES)
            started = time.monotonic()
            reply = complete_text(
                system_prompt=system_prompt,
                user_prompt=f"Page: {slug}\n\n{content}",
                logger=logger,
                # See agent/loop._run_ollama. Measured 2026-09-11, reasoning
                # cost 46s a page against 0.4s with it off. The stage-1 warning
                # there does not transfer: that failure was a model not calling
                # a tool, and this call offers none.
                think=False,
                # Per attempt. A wedge times out, retries against this page's
                # ceiling from start_source above, and then raises
                # BudgetExceeded naming the page.
                timeout=SWEEP_PAGE_CEILING_SECONDS,
            ).strip()
            spent = time.monotonic() - started

            verdict = verdict_of(reply)
            counts[verdict] += 1
            # One line per page, because this pass can run for hours and the log
            # is the only thing anyone can look at while it does. Without it a
            # working sweep and a wedged one look identical from outside:
            # silence. INFO, like every other lint line — LocalLLMAgent's
            # log_inspector reports WARNINGs, and normal progress is not an
            # alert.
            if logger:
                logger.info(
                    f"Scope sweep {i}/{len(pages)} {verdict} {slug} ({spent:.1f}s)"
                )
            if verdict == SWEEP_FINDING:
                findings.append(f"{slug} — {_sweep_body(reply)}")
            elif verdict == SWEEP_UNPARSED:
                unreadable.append(slug)
    except budget.BudgetExceeded as e:
        # The run still ends the way it always did — this re-raises. The only
        # change is that the hours of work already done leave with it, so the
        # caller can print them before the exception unwinds.
        e.partial = (findings, unreadable, counts)
        raise

    return findings, unreadable, counts


def _sweep_line(counts: dict[str, int], total: int | None = None) -> str:
    """One sentence saying what the sweep covered and what it did not.

    Separate from scope_sweep so the wording is testable without a model run,
    for the same reason _coverage_line is. The second sentence is the point:
    this pass sweeps, but it sweeps one of the four judgment categories, and a
    report that said only "swept 569 of 569" would be read as all four.
    """
    swept = sum(counts.values())
    # total is the vault; swept is what this run reached. They differ only when
    # the sweep was cut short, and a report that still said "n of n" would read
    # as full coverage of the one category this pass does cover.
    total = swept if total is None else total
    line = f"Scope sweep read {swept} of {total} pages. Out-of-scope check only."
    if swept < total:
        line += (
            f" The sweep stopped early: {total - swept} page(s) were NOT swept, "
            f"so this list is partial."
        )
    if counts[SWEEP_UNPARSED]:
        line += (
            f" {counts[SWEEP_UNPARSED]} gave no readable verdict and were NOT "
            f"judged."
        )
    return line


def _coverage_line(read: int, total: int) -> str:
    """One sentence saying how much of the vault the judgment pass saw.

    Separate from _PagesRead so the wording is testable without a model run.
    """
    share = f" ({read / total:.1%})" if total else ""
    return (
        f"Judgment pass read {read} of {total} pages{share}. "
        f"This is a sample, not a sweep."
    )


class _PagesRead:
    """Counts the distinct pages the judgment pass actually opened.

    The pass samples the vault — it searches, reads what the search surfaced,
    and stops when it believes it is done. Nothing said so. A clean report over
    27 of 582 pages read exactly like a clean vault, which is the failure mode
    docs/agent-context.md has warned about since 2026-09-03.

    This does not widen the sample. It reports its size, so a later change has
    a number to move. Wrapping the dispatch entry rather than read_wiki_page
    itself keeps the count scoped to this one run: the tool is shared with
    wiki_query.py, which is not sampling anything.
    """

    def __init__(self, dispatch: dict):
        self.slugs: set[str] = set()
        self._read = dispatch["read_wiki_page"]
        dispatch["read_wiki_page"] = self._count

    def _count(self, name: str) -> dict:
        result = self._read(name)
        if "content" in result:
            # _safe_page_path lower-cases the name and appends '.md', so for
            # any name that resolved to a real page this is its on-disk slug.
            # Refusals and misses are not reads and must not inflate coverage.
            self.slugs.add(name.lower().removesuffix(".md"))
        return result

    def __len__(self) -> int:
        return len(self.slugs)


def _lint(args, rules_path: Path, logger) -> int:
    """Run the passes and print the report. Returns the structural finding
    count. Split out of main() so main() owns the run markers and the one
    try/except that turns a crash into a phone alert."""
    pages = _pages(args.vault)
    today = datetime.date.today()

    # Dated so each run stands apart in the appended launchd log.
    print(f"# Wiki lint — {Path(args.vault).name} — {today.isoformat()}\n")
    if args.fix:
        changes = apply_safe_fixes(args.vault, pages)
        print("## Auto-fixes applied\n")
        for c in changes:
            print(f"- {c}")
        if not changes:
            print("No mechanical fixes needed.")
        print()
        pages = _pages(args.vault)  # reload from disk to report the fixed state

    findings = structural_findings(args.vault, today=today, pages=pages)
    report, count = _render(findings)

    print(f"{len(pages)} pages checked{' (after fixes)' if args.fix else ''}.")
    if count:
        print(report)
    else:
        print("\nNo structural problems found.")

    # Counts, not the findings themselves: the prose report above is the thing a
    # human reads, and duplicating every line into the log would double a report
    # that is already long. INFO, never WARNING — LocalLLMAgent's log_inspector
    # reports every WARNING it finds, and a weekly lint result is a dashboard
    # read, not a 7am phone push.
    for section, items in findings.items():
        if items:
            logger.info(f"{section}: {len(items)}")

    if args.deep:
        rules = rules_path.read_text(encoding="utf-8")

        print("\n---\n\n## Scope sweep\n")
        # A sweep that runs out of budget still reports. It is the longest pass
        # here and the only one whose cost grows with the vault, so a vault that
        # outgrows DEEP_RUN_BUDGET_MINUTES loses this pass every week — and the
        # lint is weekly, so each loss is two weeks with no scope check. Print
        # first, then let the exception end the run exactly as before.
        stopped = None
        # Newest first, so a sweep cut short drops pages already swept in an
        # earlier week. Alphabetical order cut the same tail every time: on
        # 2026-11-29 it stopped at 438 of 1,156, and the pages after
        # daily-chrome-2026-11-03, the newest among them, were never reached.
        # A stable sort keeps ties alphabetical.
        wiki_dir = Path(args.vault) / "wiki"
        newest_first = dict(sorted(
            pages.items(),
            key=lambda kv: (wiki_dir / f"{kv[0]}.md").stat().st_mtime,
            reverse=True,
        ))
        try:
            sweep_findings, unreadable, counts = scope_sweep(newest_first, rules, logger)
        except budget.BudgetExceeded as e:
            stopped = e
            sweep_findings, unreadable, counts = e.partial

        for i, finding in enumerate(sweep_findings, 1):
            print(f"{i}. {finding}\n")
        if not sweep_findings:
            print("No out-of-scope pages found.\n")
        if unreadable:
            # Named, not just counted. These are the pages nobody judged, and a
            # number alone gives a reader no way to go and judge them.
            print(f"No readable verdict: {', '.join(unreadable)}\n")
        print(_sweep_line(counts, len(pages)))
        logger.info(
            f"Scope sweep: {sum(counts.values())} pages, "
            f"{counts[SWEEP_FINDING]} finding{'' if counts[SWEEP_FINDING] == 1 else 's'}, "
            f"{counts[SWEEP_UNPARSED]} unreadable"
        )
        if stopped is not None:
            raise stopped

        print("\n---\n\n## Judgment pass\n")
        context = report if count else "The structural pass found no problems."
        dispatch = lint_dispatch(args.vault)
        pages_read = _PagesRead(dispatch)
        # The judgment pass is one unit of work for retry-ceiling purposes: 120
        # iterations x 5 HTTP attempts is up to 600 retries against a provider
        # that may simply be down, and nothing else here bounds that.
        budget.start_source("judgment pass", MAX_DEEP_RETRIES)
        # logger= gives the run a tool-call timeline (`tool_call name(args) ->
        # result`), which is the shape LocalLLMAgent's dashboard renders.
        judgment = run_agent(
            system_prompt=rules + LINT_WRAPPER
            + "\n\nStructural findings already reported (do not repeat these):\n"
            + context,
            user_prompt="Audit the wiki and report your findings.",
            tools=LINT_TOOL_SCHEMAS,
            dispatch=dispatch,
            max_iterations=MAX_DEEP_ITERATIONS,
            logger=logger,
        )
        print(judgment)
        print(f"\n{_coverage_line(len(pages_read), len(pages))}")
        logger.info(
            f"Judgment pass read {len(pages_read)} of {len(pages)} pages"
        )
        if judgment.startswith(INCOMPLETE_PREFIX):
            raise RuntimeError(f"deep judgment incomplete: {judgment}")

    logger.info(
        f"Wiki lint run complete — {len(pages)} pages checked, "
        f"{count} structural finding{'' if count == 1 else 's'}"
    )
    return count


def _lint_json(args) -> int:
    """The structural pass as one JSON object on stdout, for a UI to render.

    Nothing here logs. That is the point, not an oversight: this path is driven
    by a button, and setup_logger writes logs/wiki_lint.<vault>.log — the file
    LocalLLMAgent's dashboard parses for this job's run history (see its
    docs/external-tasks.md). A click that logged "Starting wiki lint run" would
    invent a scheduled run that never happened, and a click that crashed
    mid-write would leave a run its log_inspector reports as started-and-never-
    finished. So no logger, no launchd-log trim, and no failure push either —
    the caller gets the exception through a non-zero exit and reports it itself.

    --deep is refused rather than ignored: it is a multi-minute model
    conversation, which is not something a page load can wait on.

    --fix, by contrast, is honoured. Nothing above should be read as making
    this path read-only: --json --fix writes to the vault exactly as the prose
    path does, so a button wired to it is a button that edits pages.

    Exit code matches the prose path — 1 means findings exist, not failure.
    """
    if args.deep:
        print("error: --json cannot be combined with --deep (the judgment pass "
              "is a multi-minute model run)", file=sys.stderr)
        return 2

    vault = Path(args.vault)
    if not (vault / "wiki").is_dir():
        print(json.dumps({"error": f"no wiki/ directory in {vault}"}))
        return 2

    pages = _pages(args.vault)
    fixes = []
    if args.fix:
        fixes = apply_safe_fixes(args.vault, pages)
        pages = _pages(args.vault)  # reload so findings describe the fixed state

    findings = structural_findings(args.vault, pages=pages)
    print(json.dumps({
        "vault": str(vault),
        "pages": len(pages),
        "sections": findings,
        "fixes": fixes,
    }))
    return 1 if any(findings.values()) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", required=True, help="Path to the Obsidian vault.")
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Also run the model pass for contradictions, duplicate concepts, "
             "out-of-scope pages and outdated claims.",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Apply the safe, mechanical fixes (strip self-links, de-link dead "
             "index entries, unescape marked text) before reporting. Judgment "
             "calls are left alone.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the structural findings as JSON instead of prose, and log "
             "nothing. For a UI that renders its own report. Not valid with --deep.",
    )
    args = parser.parse_args()

    # Before setup_logger, deliberately — see _lint_json.
    if args.json:
        return _lint_json(args)

    vault_name = Path(args.vault).name
    logger = setup_logger(f"wiki_lint.{vault_name}")
    trim_launchd_log(logger)
    # setup_logger flushes each record to stdout, while print() is block-buffered
    # when launchd points stdout at a file — without this the prose report and the
    # log lines interleave out of order in the launchd log.
    sys.stdout.reconfigure(line_buffering=True)

    rules_path = Path(args.vault) / "RULES.md"
    if not rules_path.is_file():
        print(f"error: {rules_path} not found", file=sys.stderr)
        return 1

    logger.info(f"Starting wiki lint run for vault: {args.vault}")

    # Only --deep talks to a model, and only a model call can hang. The
    # structural pass is pure Python over local files and consults no budget, so
    # starting one for it would bound nothing.
    if args.deep:
        budget.start_run(DEEP_RUN_BUDGET_MINUTES * 60)

    job = f"wiki_lint[{vault_name}]"
    try:
        count = _lint(args, rules_path, logger)
    except budget.BudgetExceeded as e:
        logger.error(f"Wiki lint run abandoned: {e}")
        notify_failure(job, f"abandoned — {e}", logger)
        return 1
    except Exception as e:
        # A weekly unattended audit that dies leaves no trace anyone reads: the
        # report simply doesn't appear, which looks identical to a clean week.
        logger.exception(f"Wiki lint run failed: {e}")
        notify_failure(job, e, logger)
        return 1

    # A run that finds problems still RAN — the nonzero exit is for a human or a
    # CI check, and the completion marker is what the dashboard reads. Findings
    # are deliberately not an alert: a weekly audit result is something you read,
    # not something that should page you.
    return 1 if count else 0


if __name__ == "__main__":
    sys.exit(main())
