"""
fact_inventory.py — the paper-wide fact list behind a field's FACT PLAN (2026-11-16).

`fact_plan.build_plan` picks evidence sentences by cue words. It cannot tell whether a sentence answers the
field's question or matters to the paper, and on four papers it held 4 to 17 of 35 to 51 reference facts
(docs/design/summary_fact_recall_analysis.md, G1). Here one extraction pass reads the paper once:

- `extract(passages, llm, questions)`: the model lists the paper's facts, a few passages per call
  (`batches`). Each fact is one self-contained sentence with its source passage, the summary field(s) it
  answers and its importance.
- `verify`: a fact is kept only when its numbers are in its passage, its names are in the paper and the
  passage shares its words. A fact that points at the wrong passage of its batch is moved to the one that
  states it; anything else is recorded in `rejected`. The writer never sees an unverified fact.
- `field_plan(field, evidence, ids, facts)`: the field's facts whose passage is in its evidence, as
  `fact_plan.PlannedFact`s (requirement `PAPER_FACT`, a `paper_claim`), so the prompt block, the length cap,
  the coverage report and the recovery call work as they do for the cue-word plan.
- `sources(facts, field)`: the passages a field's facts come from, for retrieval to admit.

On by default (`V2_FACT_INVENTORY=off` restores the cue-word plan). The model's replies are cached by passages,
prompt and model chain (`V2_FACT_INVENTORY_CACHE`), so repeat runs of one paper share one list and verify it again.
Design: docs/design/fact_inventory.md.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

import progress
from fact_plan import (
    PAPER_FACT,
    PLAN_MAX_OPTIONAL,
    PLAN_MAX_REQUIRED,
    PlannedFact,
    _evidence_items,
    _keywords,
    _named,
    _names,
    _stem,
    _value_matches,
    normalise,
    number_values,
    paper_claim,
    pointer_numbers,
    word_rarity,
)
from llm_client import AttemptReserved, LLMUnavailable

_log = logging.getLogger("fact_inventory")

PROMPT_VERSION = "fact-inventory/2"  # /2 (Step 2.1): charts with read values are passages too
MODE_ENV = "V2_FACT_INVENTORY"
BATCH_ENV = "V2_FACT_INVENTORY_BATCH_CHARS"
CACHE_ENV = "V2_FACT_INVENTORY_CACHE"
MODES = ("off", "on")
DEFAULT_MODE = "on"  # since Step 2.1 (2026-12-06); `V2_FACT_INVENTORY=off` restores the cue-word plan
DEFAULT_BATCH_CHARS = 20000  # about 5K tokens of passages per call: 2 to 5 calls for a conference paper
DEFAULT_CACHE_DIR = "scratch/cache/fact_inventory"
BATCH_MAX_TOKENS = 8000
MAX_FACT_CHARS = 400
MIN_PASSAGE_SHARE = 0.5  # of a fact's content words, the share its passage must hold
MIN_SHARE_WITH_VALUES = 0.35  # when the passage holds every value of the fact: the values tie it to the passage
MIN_BATCH_CHARS = 200  # below this a call could not carry one passage worth reading
SAME_FACT_SHARE = 0.8  # two facts with the same values and this share of common words are one fact
# Of a field's required plan facts, the share one section may take while another section's facts wait (`field_plan`).
PLAN_SECTION_SHARE = 0.5
SMALL_COUNT = 12  # integers up to this are outside summarize_v2.unsupported_numbers; `verify` checks them itself
_EXPONENT_FORM = re.compile(r"\d[eE][-+]?\d")
_ABSURD_EXPONENT = re.compile(r"\d[eE][-+]?\d{4,}")  # past any real value, and past what Decimal reads
SKIP_ROLES = frozenset({"references", "acknowledgments", "contents"})
# A chart passage (Step 2.1): a picture whose stage-1 text carries the values the vision model read from it
# (richy_v2's "Values shown: ..." line and [KV: ...] tag). Its description is the vision model's prose, not the
# paper's, so a fact from a chart is checked against the caption and the read values only (`_checkable`), and
# its names against the paper's own text (`paper_text`). Pictures without read values are never passages.
CHART_VALUES = "[KV:"
_CAPTION = re.compile(r"^\s*(?:Figure|Fig\.)\s*\d", re.I)
_VALUES_LINE = re.compile(r"^\s*(?:Values shown:|\[KV:)")

Unsupported = Callable[[str, str], list[str]]


class ExtractedFact(BaseModel):
    text: str = Field(description="one self-contained sentence stating the fact")
    source: str = Field(description="the id in brackets of the passage that states it")
    fields: list[str] = Field(description="the one or two summary fields whose question it answers")
    importance: int = Field(default=2, description="1: a reader must know it; 2: a supporting detail")


class ExtractedFacts(BaseModel):
    facts: list[ExtractedFact]


@dataclass(frozen=True)
class InventoryFact:
    id: str  # "P1"
    text: str
    fields: tuple[str, ...]
    chunk_id: str
    importance: int = 2
    resourced: bool = False  # moved to another passage of its batch than the one the model named

    def as_dict(self) -> dict:
        return asdict(self)


SYSTEM = (
    "You list the checkable facts of a research paper for a summary writer. You use only the passages you are "
    "given and you copy every number and name exactly as written."
)
PROMPT = """Paper: {title}

A summary of this paper answers these questions, one per field:
{questions}

PASSAGES
{passages}

List the facts in these passages that a complete answer to one of the questions needs. Go passage by
passage: a body passage of a paper usually holds two to four. Rules:
- One fact is one sentence that can be read alone. It states one point with all its parts: every value with
  its unit, the model, dataset, metric or setting the value belongs to, the condition it holds under, and the
  baseline and its value when the passage compares.
- Keep the reason with the point. When the passage says why (what a design choice is for, what a result is
  attributed to, what a failure is caused by), the reason is part of the fact.
- Copy numbers and names exactly as the passage writes them. Use nothing the passages do not state, and write
  no fact about what they lack.
- Cover every field, not only the results:
  - the problem the paper addresses, what makes it hard, and what prior approaches lack (the introduction
    and the related work say this);
  - the core idea, each design choice and how it differs from prior work;
  - what the paper defines (its own components, metrics, benchmarks and data), what each part does and how
    the parts connect, with sizes and configuration;
  - training data and settings, and how the evaluation is run (benchmarks, baselines, metrics, protocol);
  - every main result, and every comparison or ablation with the conclusion the authors draw from it;
  - the limitations, failure cases and future work the authors state.
- From a table, state the results the text points to and the main result: the value of the paper's own
  method on one metric, next to the strongest baseline or the reference row on the same metric and condition.
  One fact covers one metric or one comparison, never a whole row of unrelated columns.
- A figure passage describes a chart and lists the values read from it ("Values shown"). Take a fact from
  it only for a value that list gives, with the series, metric and setting the list names; never from the
  description alone.
- Up to {per_passage} facts per passage. Leave out a passage that only lists citations or repeats another.
- "source": the id of the one passage that states the fact. "fields": the one or two fields above whose
  question it answers. "importance": 1 when a reader of the summary must know it, 2 for a supporting detail."""
FACTS_PER_PASSAGE = 6


def enabled() -> bool:
    """On unless `V2_FACT_INVENTORY=off` (an empty value is unset)."""
    mode = os.getenv(MODE_ENV) or DEFAULT_MODE
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}")
    return mode == "on"


def _batch_chars() -> int:
    value = int(os.getenv(BATCH_ENV) or DEFAULT_BATCH_CHARS)
    if value < 1:
        raise ValueError(f"{BATCH_ENV} must be a positive number of characters")
    return value


def _room(prompt_tokens: int, title: str, questions: Mapping[str, str]) -> int:
    """UTF-8 bytes of rendered passages (`_rendered_bytes`) one call can carry inside a prompt allocation, in
    the estimate `summary_policy.EvidencePolicy.check` uses (prompt and system bytes / 2 + 128, plus the
    output tokens)."""
    frame = len((extraction_prompt(title, questions, []) + SYSTEM).encode("utf-8"))
    return (prompt_tokens - BATCH_MAX_TOKENS - 128) * 2 - frame


def _rendered_bytes(p: Mapping[str, Any]) -> int:
    """Bytes a passage adds to the extraction prompt: its header, its text and the blank line before it."""
    return len(_render(p).encode("utf-8")) + 2


def is_chart(p: Mapping[str, Any]) -> bool:
    """A picture whose text holds the values read from it (`CHART_VALUES`)."""
    return p.get("type") == "picture" and CHART_VALUES in str(p.get("text", ""))


def _checkable(p: Mapping[str, Any]) -> str:
    """The text a fact from this passage is checked against: a chart's caption and read values, without the
    vision model's description; any other passage whole."""
    text = str(p.get("text", ""))
    if not is_chart(p):
        return text
    return "\n".join(ln for ln in text.splitlines() if _CAPTION.match(ln) or _VALUES_LINE.match(ln))


def paper_text(passages: Sequence[Mapping[str, Any]]) -> str:
    """The paper's own words: every passage but the pictures, whose descriptions the vision model wrote, plus
    the pictures' captions. A fact's names must be in it (`verify`)."""
    out = []
    for p in passages:
        text = str(p.get("text", ""))
        if p.get("type") == "picture":
            text = "\n".join(ln for ln in text.splitlines() if _CAPTION.match(ln))
        out.append(text)
    return "\n".join(out)


def batches(
    passages: Sequence[Mapping[str, Any]], max_chars: int, max_bytes: int | None = None
) -> list[list[Mapping[str, Any]]]:
    """Consecutive readable passages (no references; pictures only as charts with read values, `is_chart`),
    grouped up to `max_chars` of
    text and, when given, `max_bytes` of rendered prompt (`_rendered_bytes`). A passage is never split; one
    longer than a limit is a batch of its own."""
    out: list[list[Mapping[str, Any]]] = []
    size = rendered = 0
    for p in passages:
        if (
            (p.get("type") == "picture" and not is_chart(p))
            or p.get("role") in SKIP_ROLES
            or not str(p.get("text", "")).strip()
        ):
            continue
        n, b = len(p["text"]), _rendered_bytes(p)
        if not out or size + n > max_chars or (max_bytes is not None and rendered + b > max_bytes):
            out.append([])
            size = rendered = 0
        out[-1].append(p)
        size += n
        rendered += b
    return out


def _render(p: Mapping[str, Any]) -> str:
    meta = ", ".join(x for x in (p.get("section", ""), p.get("page", "")) if x)
    kind = {"table": " table", "picture": " figure"}.get(str(p.get("type", "")), "")
    return f"[{p['id']}]{kind} ({meta}) {p['text']}"


def extraction_prompt(title: str, questions: Mapping[str, str], batch: Sequence[Mapping[str, Any]]) -> str:
    return PROMPT.format(
        title=title or "unknown",
        questions="\n".join(f"- {name}: {q}" for name, q in questions.items()),
        passages="\n\n".join(_render(p) for p in batch),
        per_passage=FACTS_PER_PASSAGE,
    )


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in _keywords(text, limit=10**6)}


def _passage_share(text: str, source: str) -> float:
    words = _stems(text)
    return len(words & _stems(source)) / len(words) if words else 1.0


def verify(text: str, source: str, paper: str, unsupported: Unsupported) -> str:
    """ "" when the passage supports the fact, else why not: `number: …` (a value the passage does not
    give), `name: …` (a named term the paper never uses) or `passage: …` (the passage does not share the
    fact's words). `unsupported`: summarize_v2's `unsupported_numbers`, the check the answers go through."""
    if not _stems(text):
        return "passage: the fact has no content words"
    absurd = _ABSURD_EXPONENT.search(text)
    if absurd:
        return f"number: {absurd.group(0)} is not a readable value"
    bad = unsupported(text, source)
    if not bad:
        # `unsupported` does not judge integers up to 12 or numbers in exponent form: a wrong layer, head or
        # stage count, or a wrong "5e-5", must not pass. These are compared with the passage as quantities.
        unjudged = {
            v
            for raw, v in _value_matches(text)
            if _EXPONENT_FORM.search(raw) or (v == v.to_integral_value() and abs(v) <= SMALL_COUNT)
        }
        bad = [str(v) for v in sorted(unjudged - number_values(source, words=True))]
    if bad:
        return f"number: {', '.join(bad)} not in the passage"
    missing = [t for t in dict.fromkeys(t for t, _ in _named(text)) if not number_values(t) and not _names(paper, t)]
    if missing:
        return f"name: {', '.join(missing)} not in the paper"
    share = _passage_share(text, source)
    if share < (MIN_SHARE_WITH_VALUES if number_values(text) else MIN_PASSAGE_SHARE):
        return f"passage: it holds {share:.0%} of the fact's words"
    return ""


# ── Relations (Step 2.1) ─────────────────────────────────────────────────
# `verify` checks a fact's values, names and words, not the relation between them. Paper2Video P66 (2026-11-17)
# joined the text's "highest pairwise winning rate" with the table's 17.0% and added "compared to human-made
# videos", whose row in the same table is 50.0%: every part was in the paper and the comparison was false.
# A fact that claims to beat a row it names is checked against that row's value in the same column of the same
# table (a table split over passages is one table: they share its caption line). Only an arrow (↑ / ↓) in the
# column name gives the direction; without one nothing is judged.
_BETTER = re.compile(r"\b(?:highest|lowest|best|better|outperform\w*|surpass\w*|beat\w*|exceed\w*|superior)\b", re.I)
_AGAINST = re.compile(
    r"\b(?:compared (?:to|with)|than|over|against|versus|vs\.?|outperform\w*|surpass\w*|beat\w*|exceed\w*)\s+"
    r"([^.;,()]+)",
    re.I,
)
_CELL_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _table_rows(text: str) -> dict[str, dict[str, str]]:
    """label → {column: value} for each row line ("label — column: value; column: value") of a table passage."""
    rows: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        if " — " not in line or line.startswith("Columns:"):
            continue
        label, _, cells = line.partition(" — ")
        row = rows.setdefault(label.strip(), {})
        for cell in cells.split("; "):
            column, sep, value = cell.rpartition(": ")
            if sep:
                row[column.strip()] = value.strip().rstrip(".")
    return rows


def _cell(value: str) -> Decimal | None:
    m = _CELL_NUMBER.search(value.replace(",", ""))
    return Decimal(m.group(0)) if m else None


def relation_issue(text: str, source: Mapping[str, Any], passages: Sequence[Mapping[str, Any]]) -> str:
    """ "" unless the fact claims to beat a row it names and that row's value in the same column of the same
    table is better: then `relation: …`. `source`: the fact's passage; `passages`: the paper's."""
    if source.get("type") != "table" or not _BETTER.search(text):
        return ""
    caption = str(source.get("text", "")).split("\n", 1)[0]
    rows: dict[str, dict[str, str]] = {}
    for p in passages:
        if p.get("type") == "table" and str(p.get("text", "")).split("\n", 1)[0] == caption:
            for label, row in _table_rows(str(p["text"])).items():
                rows.setdefault(label, {}).update(row)
    targets = " ".join(m.group(1) for m in _AGAINST.finditer(normalise(text)))
    values = number_values(text) - {Decimal(n.split()[-1]) for n in pointer_numbers(text) if n.split()[-1].isdigit()}
    for label, row in rows.items():
        for column, cell in row.items():
            v = _cell(cell)
            if v is None or v not in values or not ("↑" in column or "↓" in column):
                continue
            higher = "↑" in column
            for other, other_row in rows.items():
                w = _cell(other_row.get(column, ""))
                if other == label or w is None or not targets or not _names(targets, other):
                    continue
                if (w > v) if higher else (w < v):
                    return f"relation: {other} has {other_row[column]} on {column}, better than {cell}"
    return ""


# A change is a value that went from one number to another. The Freehand inventory (2026-12-08) turned the paper's
# "cutting mean per-task cost by 49% ($3.73 vs. $7.34)" into "by 49% from $3.73 vs. $7.34": every value was in the
# passage, so `verify` passed it; the writer copied it into the summary, and the film read it as "from $3.73 down to
# $7.34", a cut that went up. "from A vs. B" is never a change, so it is put back as the comparison it was; a
# change whose direction contradicts its own verb (or its "down to" / "up to") cannot be told apart from its
# reverse, so the fact is rejected.
_AMOUNT = r"[$€£]?\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|pp\b|[KMB]\b|x\b|×))?"
_FROM_VS = re.compile(rf"\bfrom\s+({_AMOUNT})\s+(?:vs\.?|versus)\s+({_AMOUNT})", re.I)
_FROM_TO = re.compile(rf"\bfrom\s+({_AMOUNT})\s+(?:(down|up)\s+)?to\s+({_AMOUNT})", re.I)
# Only forms that are always verbs: "reductions from 40.0% to 54.2%" (a range of cuts, seen in the same Freehand
# inventory), "drops of 2 to 5 points" or "a cut from" name an amount, not a change of one.
_FALL = re.compile(
    r"\b(?:cutting|reduc(?:e|es|ed|ing)|lower(?:s|ed|ing)|decreas(?:ed|ing)|drop(?:ped|ping)|fell|fallen|falling|"
    r"shr(?:ink|inks|inking|ank|unk)|declin(?:ed|ing)|trim(?:s|med|ming)|slash(?:es|ed|ing))\b",
    re.I,
)
_RISE = re.compile(
    r"\b(?:increas(?:ed|ing)|rais(?:e|es|ed|ing)|grow(?:s|ing|n)?|grew|ris(?:en|ing)|rose|boost(?:ed|ing)|"
    r"climb(?:ed|ing))\b",
    re.I,
)
VERB_SPAN = 60  # characters before "from" in which the verb of a change is looked for


def _amount(raw: str) -> tuple[Decimal, str] | None:
    """A written amount as (value, unit): "$3.73" → (3.73, "$"), "49%" → (49, "%"); its sign is not read."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", raw)
    if not m:
        return None
    unit = (raw[: m.start()] + raw[m.end() :]).replace(" ", "").casefold().replace("×", "x")
    return Decimal(m.group(0).replace(",", "")), unit


def repair_change(text: str) -> str:
    """ "from A vs. B", a comparison written as a change, put back as the comparison: "(A vs. B)"."""
    return _FROM_VS.sub(lambda m: f"({m.group(1).strip()} vs. {m.group(2).strip()})", text)


def change_issue(text: str) -> str:
    """ "" unless the text states a change whose direction contradicts its own words: a cut "from 3.73 to 7.34",
    a rise "from 9 to 4", "from 3.73 down to 7.34". Then `change: …`. Amounts in other units are not compared, and
    a "from A to B" with no verb of change (a range, a span) is not judged."""
    for m in _FROM_VS.finditer(text):
        return f"change: 'from {m.group(1).strip()} vs. {m.group(2).strip()}' writes a comparison as a change"
    for m in _FROM_TO.finditer(text):
        a, b = _amount(m.group(1)), _amount(m.group(3))
        if a is None or b is None or a[0] == b[0] or (a[1] and b[1] and a[1] != b[1]):
            continue
        said = m.group(2).casefold() if m.group(2) else ""
        before = text[max(0, m.start() - VERB_SPAN) : m.start()]
        verbs = [(v.end(), "fall") for v in _FALL.finditer(before)] + [
            (v.end(), "rise") for v in _RISE.finditer(before)
        ]
        way = {"down": "fall", "up": "rise"}.get(said) or (max(verbs)[1] if verbs else "")
        if way and (way == "fall") != (b[0] < a[0]):
            change = "goes up" if b[0] > a[0] else "goes down"
            return f"change: '{m.group(0)}' {change}, but the sentence says it {'fell' if way == 'fall' else 'rose'}"
    return ""


def _same_fact(a: str, b: str) -> bool:
    if number_values(a) != number_values(b) or pointer_numbers(a) != pointer_numbers(b):
        return False  # other values, or another table / figure / section
    wa, wb = _stems(a), _stems(b)
    return bool(wa or wb) and len(wa & wb) / max(1, len(wa | wb)) >= SAME_FACT_SHARE


def _key(
    passages: Sequence[Mapping[str, Any]],
    questions: Mapping[str, str],
    title: str,
    chain: Sequence[str],
    limit: int | Sequence[int],
) -> str:
    payload = [
        PROMPT_VERSION,
        SYSTEM,
        PROMPT,
        list(chain),
        title,
        sorted(questions.items()),
        limit,  # max_chars, or [max_chars, max_bytes] under a prompt allocation
        FACTS_PER_PASSAGE,  # in the prompt
        BATCH_MAX_TOKENS,  # in the call
        [
            (p["id"], p.get("section", ""), p.get("page", ""), p.get("type", ""), p.get("role", ""), p["text"])
            for p in passages
        ],
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def _cache_dir(cache_dir: Path | None) -> Path | None:
    setting = os.getenv(CACHE_ENV) or ""
    if setting == "off":
        return None
    return Path(setting) if setting else (cache_dir or Path(DEFAULT_CACHE_DIR))


def _load(path: Path, n_batches: int) -> list[list[dict]] | None:
    """The cached model replies, one list of raw facts per batch, or None when the entry is unusable."""
    try:
        replies = json.loads(path.read_text(encoding="utf-8"))["replies"]
        return (
            [[ExtractedFact(**f).model_dump() for f in batch] for batch in replies]
            if len(replies) == n_batches
            else None
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save(path: Path, replies: Sequence[Sequence[dict]]) -> None:
    """Write the replies atomically. A cache that cannot be written (read-only folder, full disk) is a
    warning: the calls are already paid for and the run goes on with their replies."""
    name = ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as tmp:
            name = tmp.name
            json.dump({"version": PROMPT_VERSION, "replies": replies}, tmp, ensure_ascii=False)
        os.replace(name, path)
    except OSError as e:
        _log.warning(f"   fact inventory: the cache was not written ({e})")
        if name:
            Path(name).unlink(missing_ok=True)


def record(inventory: Mapping[str, Any]) -> dict:
    """The inventory as plain JSON, for the debug file."""
    return {**inventory, "facts": [f.as_dict() for f in inventory["facts"]]}


def _ask(
    groups: Sequence[Sequence[Mapping[str, Any]]], llm: Any, questions: Mapping[str, str], title: str, keep: int = 0
) -> tuple:
    """One model call per batch: ({batch number: its raw facts}, calls made, failed batches). A batch no model
    could read, or one that came back with no fact, is asked once more after the others (an overloaded model
    often answers minutes later). `keep`: attempts of a request allowance left for the run's planned calls; a
    batch refused for that reason is not asked again."""
    replies: dict[int, list[dict]] = {}
    failed: list[dict] = []
    calls = 0
    work = [(n, batch, True) for n, batch in enumerate(groups, 1)]
    retry: list[tuple[int, Sequence[Mapping[str, Any]], bool]] = []
    while work or retry:
        if not work:
            work, retry = retry, []
        n, batch, first = work.pop(0)
        progress.step("Listing the paper's facts", n, len(groups))
        calls += 1
        try:
            res = llm.generate(
                extraction_prompt(title, questions, batch),
                system=SYSTEM,
                schema=ExtractedFacts,
                max_tokens=BATCH_MAX_TOKENS,
                keep=keep,
            )
            replies[n] = [f.model_dump() for f in res.parsed.facts]
            if first and not replies[n]:  # no fact in a batch of the paper: more likely a bad reply than the truth
                del replies[n]
                retry.append((n, batch, False))
        except LLMUnavailable as e:
            if first and not isinstance(e, AttemptReserved):
                retry.append((n, batch, False))
                continue
            _log.warning(f"   fact inventory: batch {n} of {len(groups)} failed ({str(e)[:120]})")
            progress.warning(f"The fact list skipped part {n} of {len(groups)} of the paper (no model available)")
            failed.append({"batch": n, "passages": [p["id"] for p in batch], "error": str(e)[:200]})
    return replies, calls, failed


def extract(
    passages: Sequence[Mapping[str, Any]],
    llm: Any,
    questions: Mapping[str, str],
    *,
    title: str = "",
    unsupported: Unsupported,
    cache_dir: Path | None = None,
    keep: int = 0,
    prompt_tokens: int = 0,
) -> dict:
    """The verified facts of a paper: `{version, facts, rejected, calls, failed_batches, batches, cached,
    skipped}` (`batches`: per batch, the passages sent and the facts listed and kept).
    `keep`: attempts of a request allowance the run's planned calls still need (`llm.generate(keep=…)`).
    `prompt_tokens`: the run's prompt allocation (`EvidencePolicy.total_tokens`, 0: none); a batch is sized to
    fit it, and with no room for one the pass is `skipped` with the reason.
    One model call per batch of passages (`_ask`); a batch that fails twice is recorded and the rest stand,
    so a summary is never blocked by this pass. The cache holds the model's replies, not the verified
    facts: every run verifies again, so a change to `verify` needs no new call.
    `questions`: field name → its question (`SUMMARY_SCHEMA`)."""
    max_chars, max_bytes, skipped = _batch_chars(), None, ""
    if prompt_tokens:
        max_bytes = _room(prompt_tokens, title, questions)
        if max_bytes < MIN_BATCH_CHARS:
            skipped = f"the prompt allocation of {prompt_tokens} tokens leaves no room for a batch of the paper"
            _log.warning(f"   fact inventory skipped: {skipped}")
            progress.warning("The fact list was skipped: the prompt allocation is too small for it")
    groups = [] if skipped else batches(passages, max_chars, max_bytes)
    limit = max_chars if max_bytes is None else [max_chars, max_bytes]
    store = _cache_dir(cache_dir)
    path = store / f"{_key(passages, questions, title, getattr(llm, 'chain', []), limit)}.json" if store else None
    cached = _load(path, len(groups)) if path is not None and path.exists() else None
    calls, failed = 0, []
    if cached is not None:
        replies = dict(enumerate(cached, 1))
    else:
        replies, calls, failed = _ask(groups, llm, questions, title, keep)
        if path is not None and not failed:
            _save(path, [replies[n] for n in range(1, len(groups) + 1)])
    paper = paper_text(passages)
    facts: list[InventoryFact] = []
    rejected: list[dict] = []
    counts: list[dict] = []
    for n, batch in enumerate(groups, 1):
        if n not in replies:
            continue
        by_id = {p["id"]: {**p, "text": _checkable(p)} for p in batch}
        before = len(facts)
        for raw in replies[n]:
            item = ExtractedFact(**raw)
            source = item.source.strip().strip("[]").strip()  # the model copies the brackets of "[id]"
            text = " ".join(item.text.split())
            fields = tuple(dict.fromkeys(f for f in item.fields if f in questions))
            if not text or not fields:
                rejected.append({"text": text, "source": source, "reason": "field: none of the summary's fields"})
                continue
            if len(text) > MAX_FACT_CHARS:  # a paragraph, not one fact; cutting it could cut a value in two
                rejected.append({"text": text, "source": source, "reason": f"length: {len(text)} characters"})
                continue
            chunk_id, reason = _place(text, source, by_id, paper, unsupported)
            if not chunk_id:
                rejected.append({"text": text, "source": source, "reason": reason})
                continue
            if is_chart(by_id[chunk_id]) and not number_values(text):
                # without a read value the fact can only come from the vision model's description
                rejected.append({"text": text, "source": source, "reason": "figure: no value the chart lists"})
                continue
            text = repair_change(text)
            relation = change_issue(text) or relation_issue(
                text, next(p for p in batch if p["id"] == chunk_id), passages
            )
            if relation:
                rejected.append({"text": text, "source": source, "reason": relation})
                continue
            importance = 1 if item.importance <= 1 else 2  # the model's number, held to the two levels
            twin = next((i for i, f in enumerate(facts) if _same_fact(f.text, text)), None)
            if twin is not None:
                old = facts[twin]
                facts[twin] = replace(
                    old,
                    fields=tuple(dict.fromkeys((*old.fields, *fields))),
                    importance=min(old.importance, importance),
                )
                continue
            facts.append(InventoryFact(f"P{len(facts) + 1}", text, fields, chunk_id, importance, chunk_id != source))
        counts.append({"passages": len(batch), "listed": len(replies[n]), "kept": len(facts) - before})
    source_note = "from the cache" if cached is not None else f"{calls} call(s)"
    _log.info(f"   fact inventory: {len(facts)} facts kept, {len(rejected)} rejected, {source_note}")
    return {
        "version": PROMPT_VERSION,
        "facts": facts,
        "rejected": rejected,
        "calls": calls,
        "failed_batches": failed,
        "batches": counts,
        "cached": cached is not None,
        "skipped": skipped,
    }


def _place(
    text: str, source: str, by_id: Mapping[str, Mapping[str, Any]], paper: str, unsupported: Unsupported
) -> tuple[str, str]:
    """(passage id, "") for the passage that supports the fact: the one the model named, else the passage
    of the batch that holds the largest share of its words and passes `verify`. A fact whose words are in the
    named passage and whose values are in another one (the text discusses a table) is filed under the passage
    with the values, when the two together pass. ("", reason) when nothing does."""
    named = by_id.get(source)
    reason = verify(text, named["text"], paper, unsupported) if named else "passage: unknown id"
    if not reason:
        return source, ""
    if reason.startswith("name"):
        return "", reason
    others = sorted((p for p in by_id.values() if p is not named), key=lambda p: -_passage_share(text, p["text"]))
    for p in others:
        if not verify(text, p["text"], paper, unsupported):
            return p["id"], ""
    if named and reason.startswith("number"):
        missing = set(unsupported(text, named["text"]))
        for p in sorted(others, key=lambda p: len(missing & set(unsupported(text, p["text"])))):
            if not verify(text, f"{named['text']}\n{p['text']}", paper, unsupported):
                return p["id"], ""
    if named and reason.startswith("passage"):  # the values are in the named passage (a table), the words elsewhere
        for p in others:
            if not verify(text, f"{named['text']}\n{p['text']}", paper, unsupported):
                return source, ""
    return "", reason


def sources(facts: Sequence[InventoryFact], field_name: str) -> list[str]:
    """The passages a field's facts come from: those of the facts whose first field it is, then those of the
    facts that also name it, each group the most important fact's first.

    `retrieve` admits only the first `FACT_SOURCE_SHARE` of the field's passages, and `field_plan` makes only
    a primary fact (`fields[0]`) required. Ordered by importance alone, a field that many other fields' facts
    name (comparisons, beside results) spent its slots on those: Freehand's comparisons evidence held 14
    passages of results facts and 1 of its own 32 facts' passages, so its plan had 1 required fact and the
    harness table (Table 1) the field is about never reached it."""
    mine = sorted((f for f in facts if field_name in f.fields), key=lambda f: (f.fields[0] != field_name, f.importance))
    return list(dict.fromkeys(f.chunk_id for f in mine))


def _spread(
    ranked: Sequence[InventoryFact], slots: int, section: Callable[[InventoryFact], str]
) -> list[InventoryFact]:
    """The first `slots` of `ranked`, with no section past `PLAN_SECTION_SHARE` of them while another section's
    fact is left; then the rest in order. Returned in `ranked` order."""
    cap = max(1, math.ceil(slots * PLAN_SECTION_SHARE))
    taken: dict[str, int] = {}
    picked: set[int] = set()
    for i, f in enumerate(ranked):
        if len(picked) < slots and taken.get(section(f), 0) < cap:
            picked.add(i)
            taken[section(f)] = taken.get(section(f), 0) + 1
    for i in range(len(ranked)):
        if len(picked) < slots:
            picked.add(i)
    return [f for i, f in enumerate(ranked) if i in picked]


def _eligible_facts(
    field_name: str,
    evidence: str,
    ids: Mapping[str, Any],
    facts: Sequence[InventoryFact],
    values_first: bool = False,
) -> tuple[dict[str, tuple[str, str]], set[str], set[str], dict[str, str], list[InventoryFact]]:
    parsed = list(_evidence_items(evidence))
    items = {eid: (section, body) for eid, _, section, body in parsed}
    figures = {eid for eid, kind, _, _ in parsed if kind == "figure"}
    tables = {eid for eid, kind, _, _ in parsed if kind == "table"}
    eid_of = {cid: eid for eid, cid in ids.items() if isinstance(cid, str) and eid in items}

    def shown(f: InventoryFact) -> bool:
        eid = eid_of.get(f.chunk_id)
        if eid is None:
            return False
        values = number_values(f.text)
        return eid not in figures or bool(values and values <= number_values(items[eid][1]))

    order = {eid: n for n, eid in enumerate(items)}
    mine = [f for f in facts if field_name in f.fields and shown(f)]
    mine.sort(key=lambda f: (f.importance, values_first and not number_values(f.text), order[eid_of[f.chunk_id]]))
    return items, figures, tables, eid_of, mine


def primary_fact_ids(
    field_name: str,
    evidence: str,
    ids: Mapping[str, Any],
    facts: Sequence[InventoryFact],
    max_required: int = PLAN_MAX_REQUIRED,
    values_first: bool = False,
) -> list[str]:
    """Inventory fact ids taken as primary required facts (`fields[0] == field_name`) for `field_name`."""
    items, _, _, eid_of, mine = _eligible_facts(field_name, evidence, ids, facts, values_first)
    primary = [f for f in mine if f.fields[0] == field_name]
    return [f.id for f in _spread(primary, max_required, lambda f: items[eid_of[f.chunk_id]][0])]


def _section_of(items: Mapping[str, tuple[str, str]], eid_of: Mapping[str, str]) -> Callable[[InventoryFact], str]:
    return lambda f: items[eid_of[f.chunk_id]][0]


def allocate_claimed(
    fields: Mapping[str, tuple[str, Mapping[str, Any]]],
    facts: Sequence[InventoryFact],
    caps: Mapping[str, int],
    numeric_fields: Collection[str] = (),
) -> dict[str, frozenset[str]]:
    """For a multi-field run, map each field to the fact ids already required elsewhere, so empty required slots
    can backfill from unclaimed secondary facts (`fields[1:]`) without repeating a fact across fields."""
    all_claimed: set[str] = set()
    for name, (ev, ids) in fields.items():
        all_claimed.update(primary_fact_ids(name, ev, ids, facts, caps[name], values_first=name in numeric_fields))
    out: dict[str, frozenset[str]] = {}
    for name, (ev, ids) in fields.items():
        out[name] = frozenset(all_claimed)
        items, _, _, eid_of, mine = _eligible_facts(name, ev, ids, facts, name in numeric_fields)
        primary = _spread([f for f in mine if f.fields[0] == name], caps[name], _section_of(items, eid_of))
        if len(primary) < caps[name]:
            promoted = [f.id for f in mine if f not in primary and f.id not in all_claimed][: caps[name] - len(primary)]
            all_claimed.update(promoted)
    return out


def field_plan(
    field_name: str,
    evidence: str,
    ids: Mapping[str, Any],
    facts: Sequence[InventoryFact],
    max_required: int = PLAN_MAX_REQUIRED,
    values_first: bool = False,
    claimed: Collection[str] | None = None,
) -> list[PlannedFact]:
    """The FACT PLAN of a field from the inventory: its facts whose passage is an [E#] item of `evidence`
    (`ids`: `build_evidence`'s E# → passage id), the importance-1 facts first, then evidence order. The first
    `max_required` are required and the next `PLAN_MAX_OPTIONAL` optional. `values_first` (results,
    comparisons, evaluation): within one importance level a fact with a value comes before one without, so
    the abstract's general claim does not take the place of a measured result.
    Provenance (`also`): another item that holds the fact's values and words (passages overlap by a
    sentence), or a table that holds its values (the text discusses the table).

    Primary field (Step 2.1): a fact is required only in its first field (`fields[0]`, the model's first
    choice); in another field it names it is optional. A fact required in two fields was written in both: 6 to
    11 sentences per summary repeated across fields (docs/design/fact_inventory.md). It stays optional rather
    than leaving the plan, because planning it only in its first field kept 46 reference facts in the right
    field instead of 65. When `claimed` (the ids actually required elsewhere, from `allocate_claimed`) is
    given, secondary facts not in `claimed` (e.g. facts overflowed past another field's `max_required` cap)
    backfill remaining required slots, and unclaimed facts are preferred ahead of already-claimed ones in the
    optional slots.
    A chart fact (`is_chart`) is planned only when the figure's evidence item still shows its values: the
    evidence keeps the first `FIGURE_CHARS` of a picture's text, and the read values come last."""
    items, figures, tables, eid_of, mine = _eligible_facts(field_name, evidence, ids, facts, values_first)
    primary = [f for f in mine if f.fields[0] == field_name]
    chosen = _spread(primary, max_required, lambda f: items[eid_of[f.chunk_id]][0])
    if claimed is not None and len(chosen) < max_required:
        unclaimed = [f for f in mine if f not in chosen and f.id not in claimed]
        chosen = (chosen + unclaimed)[:max_required]
    rest = [f for f in mine if f not in chosen]
    if claimed is not None:
        rest.sort(key=lambda f: f.id in claimed)
    extra = rest[:PLAN_MAX_OPTIONAL]
    rarity = word_rarity([body for e, (_, body) in items.items() if e not in figures])
    plan: list[PlannedFact] = []
    for f in chosen + extra:
        eid = eid_of[f.chunk_id]
        section = items[eid][0]
        values, words = number_values(f.text), _stems(f.text)
        also = tuple(
            e
            for e, (_, body) in items.items()
            if e != eid
            and e not in figures
            and (values or words)
            and values <= number_values(body)
            and (_passage_share(f.text, body) >= SAME_FACT_SHARE or bool(values and e in tables))
        )
        plan.append(
            PlannedFact(
                id=f"F{len(plan) + 1}",
                requirement=PAPER_FACT,
                priority="required" if f in chosen else "optional",
                eid=eid,
                stage=section.rpartition(">")[2].strip(),
                section=section,
                subjects=(),
                quantities=(),
                text=normalise(f.text),
                also=also,
                claim=paper_claim(f.text, rarity),
            )
        )
    return plan
