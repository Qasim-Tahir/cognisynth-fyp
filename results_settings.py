"""
results_settings.py — numbers and units in result settings. Pure: no I/O, no Neo4j, no LLM.

A SCORED_ON edge's `setting` mixes a table's row and column context ("Vision Tokens=64; Text
Tokens 600-700", "100 vision tokens", "dev; h=4; d_k=128; d_v=128"). A chat question states a
condition instead ("under 100 tokens", "<100", "at least 400 vision tokens"). A substring test
cannot meet the two, so both sides are parsed here into `Quantity` items and compared as numbers:

  parse_quantities(text)          every quantity in a setting or a slot term
  quantity_term(term)             the quantities of a term made only of quantities, else None
  satisfies(query, stored)        one stored quantity meets one query quantity
  setting_matches(setting, qs)    every query quantity is met by some quantity of the setting
  split_by_condition(setting, qs) (quantities that met a query, the others)

Semantics (docs/design/results_table.md → Settings by number and unit):
  - Upper bounds are budgets and inclusive: "under / below / less than / fewer than / at most /
    up to / within", "<", "<=" and "≤" all keep the bound ("under 100 tokens" keeps 100). Only
    "strictly under / strictly less than" is strict.
  - Lower bounds: "at least", ">=", "≥", "or more" keep the bound; "more than / over / above /
    greater than / exceeding" and ">" do not.
  - Units: "tokens" meets "vision tokens" (either way round), but "text tokens" meets only
    itself: the length of the input text is not a token budget, nor is a "valid tokens" count. A query without a unit
    ("<= 400") meets any quantity.
  - A range ("Text Tokens 600-700") meets a bound only with both ends.
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple

COMPARATORS = ("=", "<", "<=", ">", ">=")
# Units a generic one does not stand for: "under 100 tokens" is a token budget (DeepSeek-OCR's
# vision tokens), never the length of the input text ("Text Tokens 600-700").
EXACT_UNITS = frozenset({"texttokens"})
# "Valid Tokens=182" counts the tokens that carry content, not the budget: a unit that starts with
# "valid" meets only itself, so "under 200 tokens" never reads a valid count as a budget.
EXACT_PREFIXES = ("valid",)


class Quantity(NamedTuple):
    """One number with its unit. `quantity` is the normalised unit ("tokens", "visiontokens",
    "resolution", "n", "dk"); None for a bare number. `upper` is the high end of a range
    ("600-700") or of a resolution ("1024×768"); None for a single number."""

    quantity: str | None
    number: float
    comparator: str = "="
    upper: float | None = None

    @property
    def high(self) -> float:
        return self.number if self.upper is None else self.upper

    def describe(self) -> str:
        value = f"{self.number:g}" + ("" if self.upper is None else f"-{self.upper:g}")
        head = "" if self.comparator == "=" else self.comparator + " "
        return head + value + (f" {self.quantity}" if self.quantity else "")


# ─────────────────────────────────────────────
# TEXT → TOKENS
# ─────────────────────────────────────────────
# Private operator marks the phrases are rewritten to before tokenising.
_LT, _LE, _GT, _GE, _POST_LE, _POST_GE = "‹", "≤", "›", "≥", "⊑", "⊒"
_OPS = {_LT: "<", _LE: "<=", _GT: ">", _GE: ">="}
_POSTFIX = {_POST_LE: "<=", _POST_GE: ">="}

# (pattern, mark), applied in this order: longer and negated phrases before the short ones
# they contain ("no more than" before "more than", "at least" before "less than").
_PHRASES = [
    (r"\bor\s+(?:more|greater|higher|above|over)\b|\band\s+(?:above|over|up)\b", _POST_GE),
    (r"\bor\s+(?:less|fewer|lower|below|under)\b|\band\s+(?:below|under)\b", _POST_LE),
    (r"\bstrictly\s+(?:(?:less|fewer|lower|smaller)\s+than|under|below)\b", _LT),
    (
        r"\b(?:at\s+least|no\s+(?:less|fewer)\s+than|not\s+(?:less|fewer)\s+than|"
        r"(?:greater|more)\s+than\s+or\s+equal\s+to|a\s+minimum\s+of)\b",
        _GE,
    ),
    (
        r"\b(?:at\s+most|up\s+to|no\s+more\s+than|not\s+more\s+than|(?:less|fewer)\s+than\s+or\s+equal\s+to|"
        r"(?:less|fewer|lower|smaller)\s+than|under|below|within|a\s+maximum\s+of)\b",
        _LE,
    ),
    (r"\b(?:(?:more|greater|higher|larger)\s+than|over|above|exceeding|beyond)\b", _GT),
    (r"\b(?:exactly|equal\s+to|equals)\b", "="),
]

_TOKEN = re.compile(
    r"(?P<res>\d{2,}\s*[×x*]\s*\d{2,})(?![\d.])"
    r"|(?P<num>\d+(?:\.\d+)?(?:e[-+]?\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)(?P<mult>[kmb](?![a-z0-9_]))?"
    r"|(?P<op>[‹≤›≥⊑⊒=:])"
    r"|(?P<pct>%)"
    r"|(?P<word>[a-z_][a-z0-9_]*)"
)
_CLAUSE_SPLIT = re.compile(r"[;,()\[\]/|]")
_MULT = {"k": 1e3, "m": 1e6, "b": 1e9}

# Unit words: a second word is taken only next to one of these heads ("vision tokens",
# "train steps", "compression ratio"), so "base; N=6" stays "n" and "64 tokens tiny" stays "tokens".
_HEADS = {"tokens", "token", "steps", "step", "resolution", "ratio", "size", "rate", "length", "pages", "layers"}
_STOP = {
    "of", "the", "a", "an", "and", "or", "with", "at", "in", "on", "for", "per", "by", "to", "than",
    "from", "vs", "is", "are", "that", "which", "using", "use", "only", "each", "all",
}  # fmt: skip
# Words a quantity-only slot term may also carry ("a 100-token budget", "Tiny mode" does not qualify).
_NOISE = _STOP | {"budget", "mode", "modes", "setting", "settings", "approximately", "about", "around", "roughly"}
_SYNONYMS = {
    "tok": "tokens",
    "toks": "tokens",
    "visualtokens": "visiontokens",
    "imagetokens": "visiontokens",
    "vistokens": "visiontokens",
    "px": "resolution",
    "pixel": "resolution",
    "pixels": "resolution",
    "res": "resolution",
    "page": "pages",
    "shots": "shot",
    "step": "steps",
    "%": "percent",
}


def _prepare(text: str) -> str:
    t = str(text or "").lower()
    t = re.sub(r"\{(\w+?)_\1\}", r"\1", t)  # Docling's doubled LaTeX subscripts: d_{ff_ff} → d_ff
    t = t.replace("\\", " ").replace("{", "").replace("}", "").replace("$", "")
    t = t.replace("−", "-").replace("–", "-")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # 1,024 → 1024
    for a, b in (("<=", _LE), ("=<", _LE), ("⩽", _LE), (">=", _GE), ("=>", _GE), ("⩾", _GE)):
        t = t.replace(a, f" {b} ")
    t = t.replace("<", f" {_LE} ").replace(">", f" {_GT} ")  # "<100" is the plan's "under 100": a budget
    for pattern, mark in _PHRASES:
        t = re.sub(pattern, f" {mark} ", t)
    return t


class _Tok(NamedTuple):
    kind: str
    text: str
    low: float = 0.0
    high: float | None = None


def _tokens(clause: str) -> list[_Tok]:
    out = []
    for m in _TOKEN.finditer(clause):
        if m.group("res"):
            w, h = (float(x) for x in re.split(r"\s*[×x*]\s*", m.group("res")))
            out.append(_Tok("res", m.group(0), min(w, h), max(w, h)))
        elif m.group("num"):
            parts = re.split(r"\s*-\s*(?=\d)", m.group("num"))
            mult = _MULT.get(m.group("mult") or "", 1.0)
            try:
                nums = [float(p) * mult for p in parts]
            except ValueError:
                continue
            out.append(_Tok("num", m.group(0), nums[0], nums[1] if len(nums) > 1 else None))
        elif m.group("op"):
            out.append(_Tok("op", m.group("op")))
        elif m.group("pct"):
            out.append(_Tok("pct", "%"))
        else:
            out.append(_Tok("word", m.group("word")))
    return out


def canonical_unit(words: list[str]) -> str | None:
    """Unit words → one normalised unit: "Vision Tokens" → "visiontokens", "token" → "tokens",
    "px" → "resolution", "d_model" → "dmodel". None for no words."""
    unit = "".join(re.sub(r"[^a-z0-9%]", "", w.lower()) for w in words)
    if not unit:
        return None
    unit = _SYNONYMS.get(unit, unit)
    return unit + "s" if unit.endswith("token") else unit


def _word(toks: list[_Tok], i: int) -> str | None:
    return toks[i].text if 0 <= i < len(toks) and toks[i].kind == "word" and toks[i].text not in _STOP else None


def _clause(clause: str) -> tuple[list[Quantity], list[str]]:
    """Quantities of one clause, and its words that belong to none of them."""
    toks = _tokens(clause)
    used: set[int] = set()
    out: list[Quantity] = []
    for i, tok in enumerate(toks):
        if tok.kind == "res":  # "1024×1024", "512 × 512 px": the unit is implied
            used.add(i)
            used.update(k for k in (i - 1, i + 1) if canonical_unit([_word(toks, k) or ""]) == "resolution")
            out.append(Quantity("resolution", tok.low, "=", tok.high))
            continue
        if tok.kind != "num":
            continue
        used.add(i)
        comparator, j = "=", i - 1
        if j >= 0 and toks[j].kind == "op" and toks[j].text in _OPS:  # "≤ 400", "tokens < 100"
            comparator = _OPS[toks[j].text]
            used.add(j)
            j -= 1
        separated = j >= 0 and toks[j].kind == "op" and toks[j].text in "=:"  # "Vision Tokens=64"
        if separated:
            used.add(j)
            j -= 1
        of = j if j >= 0 and toks[j].kind == "word" and toks[j].text == "of" else None
        if of is not None:  # "compression ratio of 20"
            j -= 1
        # A name before the number is its unit after "=" / ":" / a comparator, or when it is a head
        # word ("Text Tokens 600-700"); "Section 23" or "LLaMA-7B" are names with a number in them.
        named = separated or comparator != "=" or (_word(toks, j) or "") in _HEADS
        before = [j] if named and _word(toks, j) else []
        if before and toks[j].text in _HEADS and _word(toks, j - 1):
            before.insert(0, j - 1)
        if before and _word(toks, before[0] - 1) == "valid":  # "Valid Vision Tokens=182" stays a valid count
            before.insert(0, before[0] - 1)
        after: list[int] = []
        k = i + 1
        if k < len(toks) and toks[k].kind == "pct":
            after = [k]
        elif _word(toks, k):
            after = [k]
            if toks[k].text not in _HEADS and _word(toks, k + 1) and toks[k + 1].text in _HEADS:
                after.append(k + 1)
            nxt = after[-1] + 1
            if nxt < len(toks) and toks[nxt].kind == "op" and toks[nxt].text in "=:":
                after = []  # those words name the next quantity ("600 vision tokens=64")
        unit_idx = before if (separated and before) or not after else after
        if unit_idx is before and before and of is not None:
            used.add(of)
        used.update(unit_idx)
        last = max([i, *unit_idx])
        if last + 1 < len(toks) and toks[last + 1].kind == "op" and toks[last + 1].text in _POSTFIX:
            used.add(last + 1)  # "100 tokens or fewer"
            if comparator == "=":
                comparator = _POSTFIX[toks[last + 1].text]
        unit = canonical_unit(["%" if toks[x].kind == "pct" else toks[x].text for x in unit_idx])
        out.append(Quantity(unit, tok.low, comparator, tok.high))
    rest = [t.text for n, t in enumerate(toks) if n not in used and t.kind == "word"]
    return out, rest


def _parse(text: str) -> tuple[list[Quantity], list[str]]:
    quantities: list[Quantity] = []
    rest: list[str] = []
    for clause in _CLAUSE_SPLIT.split(_prepare(text)):
        qs, words = _clause(clause)
        quantities.extend(qs)
        rest.extend(words)
    return quantities, rest


def parse_quantities(text: str) -> list[Quantity]:
    """Every quantity in a setting or a slot term, in order:
    "Vision Tokens=64; Text Tokens 600-700" → [(visiontokens, 64, =), (texttokens, 600, =, 700)];
    "under 100 vision tokens" → [(visiontokens, 100, <=)]; "≤ 400" → [(None, 400, <=)];
    "1024×1024" → [(resolution, 1024, =, 1024)]; "train steps=100K" → [(trainsteps, 100000, =)]."""
    return _parse(text)[0]


def quantity_term(term: str) -> list[Quantity] | None:
    """The quantities of a slot term that says nothing else ("<100 tokens", "under 100 vision
    tokens", "Vision Tokens=100", "64"); None when the term has no number or also names
    something ("Tiny (64 tokens)", "LLaMA-7B", "Section 23", "dev"): those keep substring matching."""
    quantities, rest = _parse(term)
    if not quantities or any(w not in _NOISE for w in rest):
        return None
    return quantities


# ─────────────────────────────────────────────
# MATCHING
# ─────────────────────────────────────────────
def units_compatible(query: str | None, stored: str | None) -> bool:
    """A query without a unit meets anything. Otherwise the units are equal, or one ends with
    the other and the shorter has at least 4 characters ("tokens" ↔ "visiontokens"; "k" never
    meets "dk", "n" never meets "section"). A unit in EXACT_UNITS meets only itself."""
    if query is None:
        return True
    if stored is None:
        return False
    if query == stored:
        return True
    if any(u in EXACT_UNITS or u.startswith(EXACT_PREFIXES) for u in (query, stored)):
        return False
    short, long = sorted((query, stored), key=len)
    return len(short) >= 4 and long.endswith(short)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _le(a: float, b: float) -> bool:
    return a < b or _close(a, b)


def satisfies(query: Quantity, stored: Quantity) -> bool:
    """Does one stored quantity (a number or a range; its own comparator is ignored) meet one
    query quantity? "=": the stored range contains the number (or lies inside a queried range);
    "<=" / "<": its high end is at most / below the bound; ">=" / ">": its low end is at least /
    above the bound (the queried range's high end for a range)."""
    if query.comparator not in COMPARATORS or not units_compatible(query.quantity, stored.quantity):
        return False
    lo, hi, op = stored.number, stored.high, query.comparator
    if op == "=":
        if query.upper is None:
            return _le(lo, query.number) and _le(query.number, hi)
        return _le(query.number, lo) and _le(hi, query.high)
    if op == "<=":
        return _le(hi, query.high)
    if op == "<":
        return hi < query.number and not _close(hi, query.number)
    if op == ">=":
        return _le(query.number, lo)
    return lo > query.high and not _close(lo, query.high)  # ">"


def setting_matches(setting: str, query: list[Quantity]) -> bool:
    """Every query quantity is met by at least one quantity of the stored setting."""
    stored = parse_quantities(setting)
    return bool(query) and all(any(satisfies(q, s) for s in stored) for q in query)


def split_by_condition(setting: str, query: list[Quantity]) -> tuple[list[Quantity], list[Quantity]]:
    """(the setting's quantities that meet any query quantity, its other quantities). Rows whose
    settings share the "other" part differ only in the queried quantity, so they can be ranked
    against each other ("Vision Tokens=64 / 100", both with "Text Tokens 600-700")."""
    hits: list[Quantity] = []
    others: list[Quantity] = []
    for s in parse_quantities(setting):
        (hits if any(satisfies(q, s) for q in query) else others).append(s)
    return hits, others
