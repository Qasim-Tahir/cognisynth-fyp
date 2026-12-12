"""
evidence_conflicts.py — table-versus-figure and text-versus-table numeric conflicts in the summary evidence (FYP-40).

A chart is read by a vision model and is an estimate; a parsed table cell is the printed number. When
both state the same quantity and disagree (chart 85.8% vs Table 2 85.9%), the summary must not present
the chart value as an uncontested result. Pure text logic: no model, no Neo4j, no new LLM call.

  parse_figure_facts   "Values shown: <entity> — <metric> on <dataset>: <value>; …" → FigureFact
  parse_table_facts    a table chunk ("Columns: …", "<row> — <column>: <value>; …") → TableFact
  identity             do a figure fact and a table cell describe the same quantity?
                       "match" / "different" / "unknown" (never guessed)
  values_conflict      real disagreement at the precision both values share; approximate readings
                       ("~86%", "about 86") and rounding differences are not conflicts
  reconcile_figures    rewrites figure texts and returns the conflict records

Resolution per figure value that matches a table cell and disagrees with it:
  table_preferred  the table parsed cleanly: the figure's value is replaced by the table value in the
                   evidence text, with a note (the figure number is not repeated in the text)
  uncertain        the table itself looks unreliable (merged cells, short rows) or several matching
                   cells disagree: both values stay, annotated; nothing is overwritten
  possible         only the metric and part of the identity match: reported, evidence untouched
Text versus table (`reconcile_texts`): a sentence of the paper that states a table cell's result under the
same conditions (row, column header path, year, split, named table) with another number has that number
replaced by the table value, marked as the table's: the table is primary.
See docs/design/evidence_conflicts.md.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from doc_utils import numeric_tokens

FIGURE_CHARS = 2500  # source text retained before chart/table reconciliation

APPROX_MARK = re.compile(r"[~≈∼]|\b(?:about|approx\.?|approximately|around|roughly|nearly)\b|^\s*[<>≤≥]", re.I)
_PAREN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_ALNUM = re.compile(r"[a-z0-9]+")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_TABLE_LABEL = re.compile(r"^\s*(Table\s+[A-Za-z]?\d+[a-z]?)\b", re.I)
_VALUES_LINE = re.compile(r"(?m)^(Values shown:\s*)(.+)$")


@dataclass
class FigureFact:
    entity: str
    metric: str
    dataset: str
    value: str
    span: tuple[int, int] = (0, 0)  # where `value` sits in the figure text


@dataclass
class TableFact:
    chunk: str
    label: str  # "Table 2" or ""
    row: str
    column: str  # full header path, "Vision Tokens =64 / Precision"
    terms: list[str]  # row label + the header segments before the metric
    metric: str  # last header segment
    value: str
    reliable: bool = True


@dataclass
class Conflict:
    status: str  # table_preferred | uncertain | possible
    entity: str
    metric: str
    dataset: str
    figure_chunk: str
    figure_value: str
    tables: list[TableFact] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "metric": self.metric,
            "entity": self.entity,
            "dataset": self.dataset,
            "figure": {"id": self.figure_chunk, "value": self.figure_value},
            "tables": [
                {
                    "id": t.chunk,
                    "label": t.label,
                    "row": t.row,
                    "column": t.column,
                    "value": t.value,
                    "reliable": t.reliable,
                }
                for t in self.tables
            ],
        }


# ─────────────────────────────────────────────
# PARSING
# ─────────────────────────────────────────────
def parse_figure_facts(text: str) -> list[FigureFact]:
    """Facts from a figure chunk's "Values shown:" line (richy_v2._format_data_points)."""
    facts: list[FigureFact] = []
    for m in _VALUES_LINE.finditer(text or ""):
        body, base = m.group(2), m.start(2)
        pos = 0
        for part in body.split("; "):
            start = pos
            pos += len(part) + 2
            if ": " not in part or " — " not in part:
                continue
            head, _, val = part.rpartition(": ")
            entity, _, rest = head.partition(" — ")
            metric, _, dataset = rest.partition(" on ")
            raw = val.rstrip(". ")
            if not numeric_tokens(raw):
                continue
            v_start = base + start + len(head) + 2
            facts.append(
                FigureFact(entity.strip(), metric.strip(), dataset.strip(), raw, (v_start, v_start + len(raw)))
            )
    return facts


def _merged_cell(value: str) -> bool:
    """'0.258 0.35': two numbers in one cell, the sign TableFormer merged two columns."""
    toks = value.split()
    return len(toks) >= 2 and all(_NUM.fullmatch(t.strip("%×x")) for t in toks)


def parse_table_facts(chunk_id: str, text: str) -> list[TableFact]:
    """Cells of a table chunk in `linearize_row` format. `reliable` is False for a chunk whose rows
    show the parse went wrong (a merged cell, or rows that fill under half the columns)."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return []
    m = _TABLE_LABEL.match(lines[0])
    label = re.sub(r"\s+", " ", m.group(1)).title() if m else ""
    columns: list[str] = []
    rows: list[tuple[str, list[tuple[str, str]]]] = []
    for ln in lines[1:]:
        if ln.startswith("Columns:"):
            columns = [c.strip() for c in ln[len("Columns:") :].split("|")]
            continue
        if " — " not in ln:
            continue
        row, rest = ln.split(" — ", 1)
        cells = []
        for part in rest.split("; "):
            if ": " in part:
                col, val = part.rsplit(": ", 1)
                cells.append((col.strip(), val.strip()))
        rows.append((re.sub(r"\s*\(group:[^)]*\)", "", row).strip(), cells))
    if not rows:
        return []
    width = max(len(columns) - 1, 1)
    reliable = bool(columns) and not any(_merged_cell(v) for _, cells in rows for _, v in cells)
    if reliable and sum(len(cells) < width / 2 for _, cells in rows) > len(rows) / 2:
        reliable = False
    facts = []
    for row, cells in rows:
        for col, val in cells:
            segs = [s.strip() for s in col.split(" / ")]
            facts.append(TableFact(chunk_id, label, row, col, [row, *segs[:-1]], segs[-1], val, reliable))
    return facts


# ─────────────────────────────────────────────
# IDENTITY
# ─────────────────────────────────────────────
def _norm(text: str) -> str:
    return " ".join(_ALNUM.findall(_PAREN.sub(" ", text.lower())))


def _words(text: str) -> list[str]:
    return [w for w in _ALNUM.findall(_PAREN.sub(" ", text.lower())) if not w.isdigit()]


def _prefix_compatible(a: Iterable[str], b: Iterable[str]) -> bool:
    """Every word of the shorter list prefix-matches a word of the other ("vis" ~ "vision")."""
    a, b = list(a), list(b)
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return True
    return all(any(x[:3] == y[:3] and (x.startswith(y[:3]) or y.startswith(x[:3])) for y in long) for x in short)


def term_relation(a: str, b: str) -> str:
    """ "same", "conflict" (clearly the same kind of thing with a different number) or "unrelated"."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return "unrelated"
    if na == nb:
        return "same"
    nums_a, nums_b = set(_NUM.findall(_PAREN.sub(" ", a))), set(_NUM.findall(_PAREN.sub(" ", b)))
    wa, wb = _words(a), _words(b)
    if nums_a and nums_b:
        if wa and wb and _prefix_compatible(wa, wb):
            return "same" if nums_a == nums_b else "conflict"
        if not wa and not wb:
            return "conflict"  # two bare numbers or ranges ("900-1000" vs "1000-1100"): another row
        return "unrelated"
    if not nums_a and not nums_b and wa and wb and (set(wa) <= set(wb) or set(wb) <= set(wa)):
        return "same"
    return "unrelated"


def _metric_match(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    return bool(na) and bool(nb) and (na == nb or na in nb or nb in na)


def identity(fig: FigureFact, tab: TableFact) -> str:
    """ "match": same metric and every part of the identity agrees; "different": metric differs or a part
    clearly differs (another setting, another row); "unknown": the metric and some part agree but
    something cannot be compared. Only "match" may change the evidence."""
    if not _metric_match(fig.metric, tab.metric):
        return "different"
    terms_f = [t for t in (fig.entity, fig.dataset) if t]
    if not terms_f:
        return "different"
    used: set[int] = set()
    unmatched = 0
    for tf in terms_f:
        rels = [(j, term_relation(tf, tt)) for j, tt in enumerate(tab.terms)]
        same = [j for j, r in rels if r == "same"]
        if same:
            used.add(same[0])
        elif any(r == "conflict" for _, r in rels):
            return "different"
        else:
            unmatched += 1
    if unmatched == len(terms_f):
        return "different"
    return "match" if unmatched == 0 and len(used) == len(tab.terms) else "unknown"


# ─────────────────────────────────────────────
# VALUES
# ─────────────────────────────────────────────
def _unit(value: str) -> str:
    return "%" if "%" in value else "x" if re.search(r"[×x]\s*$", value.strip()) else ""


def _decimals(num: str) -> int:
    return len(num.split(".")[1]) if "." in num else 0


def values_conflict(fig_value: str, tab_value: str) -> bool:
    """Do two readings of one quantity genuinely disagree? Compared at the precision both share, so
    "86" vs "85.9" agrees; an approximate figure reading ("~86%") agrees within 5 %; a percentage
    vs a multiplier is not comparable."""
    fu, tu = _unit(fig_value), _unit(tab_value)
    if fu and tu and fu != tu:
        return False
    f_nums, t_nums = numeric_tokens(fig_value), numeric_tokens(tab_value)
    if len(f_nums) != 1 or len(t_nums) != 1:
        return False
    a, b = float(f_nums[0]), float(t_nums[0])
    if APPROX_MARK.search(fig_value):
        return abs(a - b) > 0.05 * max(abs(a), abs(b), 1e-9)
    d = min(_decimals(f_nums[0]), _decimals(t_nums[0]))
    return round(a, d) != round(b, d)


# ─────────────────────────────────────────────
# RECONCILIATION
# ─────────────────────────────────────────────
def _table_note(t: TableFact) -> str:
    return t.label or "a table"


def reconcile_figure(chunk_id: str, text: str, tables: Sequence[TableFact]) -> tuple[str, list[Conflict]]:
    """The figure text with conflicting values resolved or annotated, and the conflict records."""
    conflicts: list[Conflict] = []
    edits: list[tuple[int, int, str]] = []
    for fact in parse_figure_facts(text):
        matches = [t for t in tables if identity(fact, t) == "match"]
        if matches:
            disagree = [t for t in matches if values_conflict(fact.value, t.value)]
            if len(disagree) < len(matches):  # some matching cell agrees with the figure
                continue
            reliable = [t for t in disagree if t.reliable]
            values = {tuple(numeric_tokens(t.value)) for t in disagree}
            if reliable and len(reliable) == len(disagree) and len(values) == 1:
                t = reliable[0]
                conflicts.append(
                    Conflict("table_preferred", fact.entity, fact.metric, fact.dataset, chunk_id, fact.value, disagree)
                )
                edits.append((*fact.span, f"{t.value} ({_table_note(t)}; the chart reading differs and is not used)"))
            else:
                conflicts.append(
                    Conflict("uncertain", fact.entity, fact.metric, fact.dataset, chunk_id, fact.value, disagree)
                )
                shown = " / ".join(dict.fromkeys(t.value for t in disagree))
                edits.append(
                    (
                        *fact.span,
                        f"{fact.value} (disagrees with {_table_note(disagree[0])}: {shown}; the value is uncertain)",
                    )
                )
            continue
        maybe = [t for t in tables if identity(fact, t) == "unknown" and values_conflict(fact.value, t.value)]
        if maybe and len(maybe) <= 3:
            conflicts.append(Conflict("possible", fact.entity, fact.metric, fact.dataset, chunk_id, fact.value, maybe))
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text, conflicts


def build_table_index(table_chunks: Iterable[Any]) -> list[TableFact]:
    """TableFacts of every table chunk (objects or dicts with `id` and `text`)."""
    out: list[TableFact] = []
    for c in table_chunks:
        cid, text = (c["id"], c["text"]) if isinstance(c, dict) else (c.id, c.text)
        out.extend(parse_table_facts(cid, text))
    return out


def reconcile_figures(figures: Sequence[dict], tables: Sequence[TableFact]) -> tuple[list[dict], list[dict]]:
    """Figure dicts (`id`, `text`, …) with conflicts resolved, plus the conflict records as dicts.
    Figures without a conflict are returned unchanged (same objects)."""
    out: list[dict] = []
    records: list[dict] = []
    for fig in figures:
        text, conflicts = reconcile_figure(fig["id"], fig["text"], tables)
        out.append(fig if text == fig["text"] else {**fig, "text": text})
        records.extend(c.to_dict() for c in conflicts)
    return out, records


# ─────────────────────────────────────────────
# PROSE VERSUS TABLE
# ─────────────────────────────────────────────
# A sentence of the paper's own text that states a table cell's result under the same conditions, with
# another number (Attention §6.1 "our big model achieves a BLEU score of 41.0" on WMT 2014 EN-FR; Table 2,
# Transformer (big), BLEU / EN-FR: 41.8). The table is the primary value: the sentence's number is replaced
# by it, marked as the table's (the paper's revisions fix tables and abstract first). A sentence is compared
# with a cell only when every condition agrees: one table row
# is named (its words, with the proposed method implied by "our"/"we"), every word of the column header path
# ("BLEU (dev)" needs "dev"; a language pair "EN-DE" needs English … German in that order), any year the
# sentence names is in the table's caption or header, a split word (dev / validation / test) the sentence
# names is in the table too, and a sentence naming a table is compared with that table only.
LANGUAGE_CODES = {
    "ar": "arabic", "cs": "czech", "da": "danish", "de": "german", "el": "greek", "en": "english",
    "es": "spanish", "et": "estonian", "fa": "persian", "fi": "finnish", "fr": "french", "gu": "gujarati",
    "he": "hebrew", "hi": "hindi", "hu": "hungarian", "it": "italian", "ja": "japanese", "kk": "kazakh",
    "ko": "korean", "lt": "lithuanian", "lv": "latvian", "nl": "dutch", "pl": "polish", "pt": "portuguese",
    "ro": "romanian", "ru": "russian", "sv": "swedish", "th": "thai", "tr": "turkish", "uk": "ukrainian",
    "vi": "vietnamese", "zh": "chinese",
}  # fmt: skip
_LANG_PAIR = re.compile(r"^\s*([A-Za-z]{2})\s*(?:-|→|->|–|>|2)\s*([A-Za-z]{2})\s*$")
_ROW_FILLER = {"model", "models", "the", "a", "an", "of", "and", "ours", "our", "method", "et", "al", "el"}
_SELF = re.compile(r"\b(?:our|ours|we)\b", re.I)
_SPLITS = ("dev", "development", "validation", "val", "held-out", "heldout", "test")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_TEXT_NUM = re.compile(r"(?<![\w.^·])(\d+(?:\.\d+)?)(?![\w^·]|\.\d)")
_REF_BEFORE = re.compile(r"(?:table|tab\.|figure|fig\.|section|sec\.|§|eq\.|equation|appendix)\s*$", re.I)
_RELATIVE_BEFORE = re.compile(
    r"\b(?:by|over|than|gain|gains|improv\w*|drop\w*|increase\w*|decrease\w*|up\s+to|plus|minus)\s+(?:of\s+)?$"
    r"|[+±−-]\s*$",
    re.I,
)
_TABLE_REF = re.compile(r"\bTable\s+([A-Za-z]?\d+[a-z]?)\b", re.I)
METRIC_WINDOW = 6  # words between a number and its metric word
_PLAIN_CELL = re.compile(r"^\s*[-−]?\d+(?:\.\d+)?\s*%?\s*$")  # "41.8", "85.9%": not "100K", "2.3 × 10^19"
# Words that may follow a stated result without changing what it measures ("41.0, outperforming", "28.4 on").
_AFTER_OK = {
    "on",
    "in",
    "for",
    "and",
    "or",
    "with",
    "at",
    "vs",
    "versus",
    "while",
    "from",
    "to",
    "point",
    "points",
    "which",
    "that",
    "compared",
    "against",
    "when",
    "after",
    "as",
    "than",
    "the",
    "a",
    "is",
    "was",
}


@dataclass
class TableContext:
    label: str
    caption: str  # the table chunk's first line plus its Columns line, lower case
    rows: dict[str, list[TableFact]]  # row label → its cells


def _word_list(text: str) -> list[str]:
    return _ALNUM.findall(re.sub(r"\[[^\]]*\]", " ", text.lower()))


def _same_word(a: str, b: str) -> bool:
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def _row_words(row: str) -> set[str]:
    return {w for w in _word_list(row) if w not in _ROW_FILLER}


def _abbrev(x: str, words: Sequence[str]) -> bool:
    """A header word ("dev", "acc") is covered by a sentence word it abbreviates ("development")."""
    return any(_same_word(x, w) or (len(x) >= 3 and w.startswith(x)) for w in words)


def _lang_pair_covered(seg: str, text: str) -> bool | None:
    """None when `seg` is not a language pair; else whether the sentence names it, in order."""
    m = _LANG_PAIR.match(seg)
    if not m or m.group(1).lower() not in LANGUAGE_CODES or m.group(2).lower() not in LANGUAGE_CODES:
        return None
    low = text.lower()
    if re.search(rf"\b{m.group(1)}\s*(?:-|→|->|–|2)\s*{m.group(2)}\b", low, re.I):
        return True
    src, tgt = LANGUAGE_CODES[m.group(1).lower()], LANGUAGE_CODES[m.group(2).lower()]
    i, j = low.find(src), low.rfind(tgt)
    return i >= 0 and j > i


def _column_covered(column: str, text: str, words: Sequence[str]) -> bool:
    for seg in (s.strip() for s in column.split(" / ")):
        pair = _lang_pair_covered(seg, text)
        if pair is False:
            return False
        if pair is None and not all(_abbrev(x, words) for x in _word_list(seg)):
            return False
    return True


def _metric_words(column: str) -> list[str]:
    """The words of the header segments that are not a language pair (the metric and its qualifiers)."""
    return [w for s in column.split(" / ") if _lang_pair_covered(s, "") is None for w in _word_list(s)]


def table_contexts(table_chunks: Iterable[Any]) -> list[TableContext]:
    """Row-indexed tables of every table chunk (objects or dicts with `id` and `text`)."""
    out: list[TableContext] = []
    for c in table_chunks:
        cid, text = (c["id"], c["text"]) if isinstance(c, dict) else (c.id, c.text)
        facts = parse_table_facts(cid, text)
        if not facts:
            continue
        head = [ln for ln in (text or "").splitlines() if ln.strip()]
        caption = " ".join(ln for ln in head if ln is head[0] or ln.startswith("Columns:")).lower()
        rows: dict[str, list[TableFact]] = {}
        for f in facts:
            if _row_words(f.row):
                rows.setdefault(f.row, []).append(f)
        out.append(TableContext(facts[0].label, caption, rows))
    return out


def _matched_rows(table: TableContext, words: set[str], implied: set[str]) -> list[str]:
    """The rows whose every word the sentence names (the proposed method's words count when the sentence
    says "our"/"we"). A row whose words are a subset of another matched row's is dropped (ConvS2S vs
    ConvS2S Ensemble); more than one remaining row means the sentence is about several: no match."""
    have = words | implied
    hits = [r for r in table.rows if all(any(_same_word(x, w) for w in have) for x in _row_words(r))]
    hits = [r for r in hits if _row_words(r) & words]  # at least one row word said outright
    best = [r for r in hits if not any(_row_words(r) < _row_words(o) for o in hits)]
    return best if len(best) == 1 else []


def _conditions_agree(table: TableContext, sentence: str) -> bool:
    years = set(re.findall(r"\b(19\d\d|20\d\d)\b", sentence))
    if any(y not in table.caption for y in years):
        return False
    low = sentence.lower()
    for split in _SPLITS:
        if re.search(rf"\b{re.escape(split)}\b", low) and split[:3] not in table.caption:
            return False
    named = {m.group(1).lower() for m in _TABLE_REF.finditer(sentence)}
    return not named or table.label.lower().removeprefix("table ").strip() in named


def _claimed_numbers(sentence: str, metric_words: Sequence[str]) -> list[tuple[str, int, int]]:
    """Numbers stated as an absolute result for the metric: within METRIC_WINDOW words of a metric word,
    not a year, a table / section reference or a difference ("by 2.0 BLEU", "+1.3")."""
    tokens = [(m.group(0).lower(), m.start()) for m in re.finditer(r"[A-Za-z][A-Za-z0-9-]*|\d+(?:\.\d+)?", sentence)]
    metric_pos = [i for i, (t, _) in enumerate(tokens) if any(_abbrev(x, _word_list(t)) for x in metric_words)]
    out = []
    masked = re.sub(r"\[[^\]]*\]", lambda m: " " * len(m.group(0)), sentence)  # "[34]": a citation
    for m in _TEXT_NUM.finditer(masked):
        num, a, b = m.group(1), m.start(1), m.end(1)
        before = sentence[:a]
        if re.fullmatch(r"19\d\d|20\d\d", num) or _REF_BEFORE.search(before) or _RELATIVE_BEFORE.search(before):
            continue
        if sentence[b : b + 1] == "/":
            continue  # "1/4": a fraction of something else
        pct = sentence[b : b + 1] == "%"
        if APPROX_MARK.search(before[-16:]):
            continue  # "about 0.4": not a stated result
        idx = next((i for i, (_, s) in enumerate(tokens) if s == a), None)
        if idx is None or not any(abs(idx - p) <= METRIC_WINDOW for p in metric_pos):
            continue
        nxt = tokens[idx + 1][0] if idx + 1 < len(tokens) and tokens[idx + 1][1] == b + 1 + pct else ""
        if nxt and nxt not in _AFTER_OK and not any(_abbrev(x, [nxt]) for x in metric_words):
            continue  # "0.4 seconds", "8 GPUs": another quantity
        out.append((num + "%" if pct else num, a, b))
    return out


def text_conflicts(chunk_id: str, text: str, tables: Sequence[TableContext], own: Sequence[str] = ()) -> list[dict]:
    """Records of the sentences in `text` that state a table cell's result, same conditions, another value.

    status `text_vs_table`: one cell, a cleanly parsed table, one stated number: the table value is primary,
    the number at `span` is replaced by `replacement` (the table value and where it is from).
    `text_possible`: the same, but the table chunk looks
    unreliable (merged cells, short rows), so it may be a parse error: recorded only. Several stated numbers or
    several matching cells with different values: the identity is not settled, nothing is recorded."""
    implied = {w for name in own if name for w in _row_words(name)}  # "our big model" → Transformer (big)
    records: list[dict] = []
    for sm in re.finditer(r"[^\n]+", text or ""):
        line, base = sm.group(0), sm.start()
        starts = [0, *[m.end() for m in _SENTENCE.finditer(line)]]
        for s0, s1 in zip(starts, [*starts[1:], len(line)], strict=True):
            sentence = line[s0:s1]
            words = set(_word_list(sentence))
            says_own = implied if _SELF.search(sentence) else set()
            cells: list[TableFact] = []
            for table in tables:
                if not _conditions_agree(table, sentence):
                    continue
                for row in _matched_rows(table, words, says_own):
                    cells += [c for c in table.rows[row] if _column_covered(c.column, sentence, list(words))]
            cells = [c for c in cells if _PLAIN_CELL.match(c.value)]
            # each cell is compared only with the numbers stated next to its own metric words
            bound = [
                (c, [n for n in _claimed_numbers(sentence, _metric_words(c.column)) if _unit(n[0]) == _unit(c.value)])
                for c in cells
            ]  # a percent is compared only with a percent cell ("95%" vs IoU 0.84 is not a conflict)
            bound = [(c, ns) for c, ns in bound if ns]
            if not bound or any(not values_conflict(n[0], c.value) for c, ns in bound for n in ns):
                continue  # nothing stated for these cells, or the sentence agrees with one of them
            claims = list(dict.fromkeys(n for _, ns in bound for n in ns))
            cells = [c for c, _ in bound]
            values = {tuple(numeric_tokens(c.value)) for c in cells}
            if len(claims) != 1 or len(values) != 1:
                continue  # several numbers or several different cells: the identity is not settled
            num, a, b = claims[0]
            clean = all(c.reliable for c in cells)
            t = cells[0]
            # The table is the primary value (a paper's revision fixes its tables first: Attention v5+ Table 2 and
            # abstract say 41.8, §6.1 still 41.0). The text's number is not repeated, so the existing number check
            # flags the writer if it still states it.
            replacement = (
                f"{t.value} (as in {t.label or 'the table'}; the paper's text gives another number here, not used)"
            )
            records.append(
                {
                    "status": "text_vs_table" if clean else "text_possible",
                    "metric": t.column,
                    "entity": t.row,
                    "dataset": "",
                    "text": {
                        "id": chunk_id,
                        "value": num,
                        "sentence": sentence.strip(),
                        "span": [base + s0 + a, base + s0 + b],
                        "replacement": replacement if clean else "",
                    },
                    "tables": [
                        {"id": c.chunk, "label": c.label, "row": c.row, "column": c.column, "value": c.value,
                         "reliable": c.reliable}
                        for c in cells
                    ],
                }
            )  # fmt: skip
    return records


def apply_text_notes(text: str, records: Sequence[dict]) -> str:
    """`text` with each record's number replaced by the table value (the replay of `reconcile_texts`)."""
    for r in sorted((r["text"] for r in records if r.get("text", {}).get("replacement")), key=lambda x: -x["span"][1]):
        a, b = r["span"]
        text = text[:a] + r["replacement"] + text[b:]
    return text


def reconcile_texts(
    chunks: Sequence[dict], tables: Sequence[TableContext], own: Sequence[str] = ()
) -> tuple[list[dict], list[dict]]:
    """Prose chunk dicts (`id`, `text`, `type`) with each number that a table of the paper states differently
    for the same result replaced by the table value, plus the records. `own`: the paper's own model names (primary
    model, proposed method), implied where a sentence says "our" / "we". Table chunks and chunks without a conflict
    are returned unchanged (same objects)."""
    out: list[dict] = []
    records: list[dict] = []
    for c in chunks:
        if c.get("type") == "table":
            out.append(c)
            continue
        found = text_conflicts(c["id"], c["text"], tables, own)
        text = apply_text_notes(c["text"], found)
        out.append(c if text == c["text"] else {**c, "text": text})
        records.extend(found)
    return out, records
