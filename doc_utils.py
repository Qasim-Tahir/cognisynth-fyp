"""
doc_utils.py — document-structure helpers shared by richy_v2.py and kg_v2.py
(and, for section-role fallback, summarize_v2.py).

Contents
  1. Section handling  — heading number parsing, pseudo-heading detection,
                         canonical section *roles* (method / results / ...).
  2. Table handling    — TableView (composite multi-level headers, row groups,
                         row labels), quality checks, multi-page merging,
                         rebuilding TableData from a VLM repair, serialisation.
  3. Markdown renderer — v1-compatible "[TYPE]\\n<desc>\\n\\n<!-- image -->"
                         figure blocks so server.js /api/figures keeps working.

Everything here is deterministic (no LLM calls) so it can be unit-tested
offline — see test_v2_offline.py.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Iterable, Optional

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    PictureItem,
    SectionHeaderItem,
    TableCell,
    TableData,
    TableItem,
    TextItem,
)

# ═════════════════════════════════════════════
# 1. SECTIONS
# ═════════════════════════════════════════════
# "3", "3.2", "3.2.1", "A", "A.1" (letters only with a sub-number, or when
# already inside an appendix — "A Study of X" must not parse as appendix A).
_HEADING_NUM_RE = re.compile(r"^\s*((?:\d{1,2}|[A-H])(?:\.\d{1,2})*)\.?\s+(\S.*)$")

# Ordered: first match wins. Patterns run on the heading text with the
# numbering stripped and lower-cased.
SECTION_ROLE_PATTERNS: list[tuple[str, str]] = [
    ("references",      r"^(references?|bibliography|works cited|literature cited)\b"),
    ("acknowledgments", r"^acknowledg"),
    ("contents",        r"^(table of )?contents\b"),
    ("appendix",        r"^(appendix|appendices|supplementary|supplemental)"),
    ("abstract",        r"^abstract\b"),
    ("introduction",    r"^(introduction|motivation)\b"),
    ("related_work",    r"(related work|related research|background|prior work|literature review|preliminar)"),
    ("limitations",     r"(limitation|broader impact|ethic|societal impact|threats to validity)"),
    ("conclusion",      r"(conclusion|concluding|future work|future direction)"),
    ("discussion",      r"\bdiscussion"),
    ("experiments",     r"(experiment|evaluation|benchmark|empirical|setup|settings)"),
    ("results",         r"(result|performance|comparison|ablation|analysis|study|findings)"),
    ("training",        r"(training|pre-?train|fine-?tun|implementation|optimi[sz]ation|hyper-?param)"),
    ("data",            r"(\bdata\b|dataset|corpus|corpora|data engine|annotation)"),
    ("method",          r"(method|approach|architecture|\bmodel\b|framework|design|proposed|pipeline|"
                        r"algorithm|encoder|decoder|module|overview|formulation|system)"),
]
_ROLE_RES = [(role, re.compile(p)) for role, p in SECTION_ROLE_PATTERNS]

# Roles that carry no content worth embedding / extracting from.
NON_CONTENT_ROLES = frozenset({"references", "acknowledgments", "contents"})
# A subsection of these keeps the parent's role whatever its own heading says:
# "5 Results > 5.2 EfficientNetB7 with fine-tuned U-Net decoder" reports results, and
# "4 Future Directions > 4.1 Exploration of training with noisy data" is future work.
INHERITED_ROLES = frozenset({"results", "conclusion"})


def parse_heading(text: str, in_appendix: bool = False) -> tuple[Optional[str], str, Optional[int]]:
    """Return (number, title, level) — level is inferred from dotted numbering."""
    t = (text or "").strip()
    m = _HEADING_NUM_RE.match(t)
    if m:
        number, title = m.group(1), m.group(2).strip()
        is_letter = number[0].isalpha()
        if is_letter and "." not in number and not in_appendix:
            return None, t, None
        return number, title, number.count(".") + 1
    return None, t, None


def classify_section(title: str) -> Optional[str]:
    """Map a heading (numbering already stripped or not) to a canonical role."""
    _, bare, _ = parse_heading(title, in_appendix=True)
    norm = re.sub(r"\s+", " ", bare.lower()).strip(" .:")
    for role, rx in _ROLE_RES:
        if rx.search(norm):
            return role
    return None


_PSEUDO_HEADING_CHARS = re.compile(r"(<\||\|>|<image>|&lt;|\\n|```|https?://)")


def is_pseudo_heading(text: str, numbered_ratio: float, inside_picture: bool = False) -> bool:
    """
    Docling labels OCR'd text inside example figures as section headers
    (v1 produced "## Result" and "## <image>\\n<|grounding|>..." headings in the
    DeepSeek-OCR run). Those headings hijack section tracking for everything
    that follows. Treat a heading as body text when:
      * it sits inside a picture's bounding box, or
      * it contains markup / prompt tokens or is implausibly long, or
      * the paper numbers its headings (≥50%) but this one is unnumbered and
        is not a standard unnumbered heading (Abstract, References, ...).
    """
    t = (text or "").strip()
    if not t or inside_picture:
        return True
    if len(t) > 150 or _PSEUDO_HEADING_CHARS.search(t):
        return True
    number, _, _ = parse_heading(t, in_appendix=True)
    if numbered_ratio >= 0.5 and number is None:
        return classify_section(t) not in {
            "abstract", "references", "acknowledgments", "contents", "appendix",
            "introduction", "conclusion", "limitations", "related_work", "discussion",
        }
    return False


def _bbox_tl(item, doc: DoclingDocument, prov_index: int = 0):
    """Bounding box of an item in top-left page coordinates (or None)."""
    if not getattr(item, "prov", None) or len(item.prov) <= prov_index:
        return None, None
    prov = item.prov[prov_index]
    page = doc.pages.get(prov.page_no) if doc.pages else None
    if page is None or page.size is None:
        return prov.page_no, None
    return prov.page_no, prov.bbox.to_top_left_origin(page_height=page.size.height)


def picture_boxes(doc: DoclingDocument) -> dict[int, list]:
    boxes: dict[int, list] = {}
    for pic in doc.pictures:
        for i in range(len(pic.prov or [])):
            page, bb = _bbox_tl(pic, doc, i)
            if bb is not None:
                boxes.setdefault(page, []).append(bb)
    return boxes


def _inside_any(item, doc: DoclingDocument, boxes: dict[int, list]) -> bool:
    page, bb = _bbox_tl(item, doc)
    if bb is None:
        return False
    cx, cy = (bb.l + bb.r) / 2, (bb.t + bb.b) / 2
    return any(p.l <= cx <= p.r and p.t <= cy <= p.b for p in boxes.get(page, []))


@dataclass
class SectionInfo:
    id: str
    title: str          # heading text as printed (numbering kept)
    number: Optional[str]
    level: int
    role: str
    path: list[str]     # titles from the root down to this section
    parent_id: Optional[str]
    order: int


def build_section_index(doc: DoclingDocument) -> tuple[list[SectionInfo], dict[str, str], set[str]]:
    """
    Walk the document once and resolve the section hierarchy.

    Returns
      sections        — list of SectionInfo in reading order
      item_section    — self_ref of every body item → SectionInfo.id
      pseudo_headings — self_refs of headings demoted to body text
    """
    items = list(doc.iterate_items())
    headings = [it for it, _ in items if isinstance(it, SectionHeaderItem)]
    numbered = sum(1 for h in headings if parse_heading(h.text, True)[0] is not None)
    numbered_ratio = numbered / max(1, len(headings))
    boxes = picture_boxes(doc)

    front = SectionInfo(id="sec_000", title="Front Matter", number=None, level=0,
                        role="abstract", path=["Front Matter"], parent_id=None, order=0)
    sections: list[SectionInfo] = [front]
    stack: list[SectionInfo] = []
    current = front
    in_appendix = False
    after_references = False
    item_section: dict[str, str] = {}
    pseudo: set[str] = set()

    for it, _ in items:
        if isinstance(it, SectionHeaderItem) or (
            isinstance(it, TextItem) and it.label == DocItemLabel.SECTION_HEADER
        ):
            if is_pseudo_heading(it.text, numbered_ratio, _inside_any(it, doc, boxes)):
                pseudo.add(it.self_ref)
                item_section[it.self_ref] = current.id
                continue
            number, title, level = parse_heading(it.text, in_appendix or after_references)
            if level is None:
                level = getattr(it, "level", None) or 1
            # Unnumbered headings in a numbered paper are top level ("References").
            if number is None and numbered_ratio >= 0.5:
                level = 1
            while stack and stack[-1].level >= level:
                stack.pop()
            parent = stack[-1] if stack else None
            role = classify_section(it.text)
            if role == "references":
                after_references = True
            if role == "appendix":
                in_appendix = True
            elif (in_appendix or after_references) and number and number[0].isalpha():
                # "B Proofs of the main results", "C.2 Detailed results": appendix
                # sections, not the paper's results (their keywords used to win)
                role = "appendix"
            if role is None:
                role = parent.role if parent else ("appendix" if in_appendix else "other")
            elif parent and parent.role in INHERITED_ROLES and role not in NON_CONTENT_ROLES | {"appendix"}:
                role = parent.role
            # Everything after "References" that is not numbered like body text
            # belongs to back matter (appendix) unless it classifies otherwise.
            sec = SectionInfo(
                id=f"sec_{len(sections):03d}", title=it.text.strip(), number=number,
                level=level, role=role,
                path=([*parent.path] if parent else []) + [it.text.strip()],
                parent_id=parent.id if parent else None, order=len(sections),
            )
            sections.append(sec)
            stack.append(sec)
            current = sec
        item_section[it.self_ref] = current.id
    return sections, item_section, pseudo


# Journal front-page boxes that are not the title ("Highlights" opened the salt-dome review's markdown).
_FRONT_HEADING = re.compile(
    r"^(?:highlights?|research highlights|abstract|graphical abstract|article info(?:rmation)?|keywords?|contents)\s*:?$", re.I)


def detect_title(doc: DoclingDocument, fallback: str = "") -> str:
    for it, _ in doc.iterate_items():
        if isinstance(it, TextItem) and it.label == DocItemLabel.TITLE and it.text.strip():
            return it.text.strip()
    headings = [
        it
        for it, _ in doc.iterate_items()
        if isinstance(it, SectionHeaderItem) and it.text.strip() and not _FRONT_HEADING.match(it.text.strip())
    ]
    # Journals print an article-type label ("ORIGINAL PAPER", "Highlights") above the
    # title, and Docling labels both as headings. Among the first page's headings before
    # the body starts (Abstract, Introduction or a numbered heading), the title is the
    # tallest: it is set larger and usually spans several lines.
    front: list[SectionHeaderItem] = []
    for it in headings:
        page = it.prov[0].page_no if it.prov else None
        if page != 1 or parse_heading(it.text)[0] or classify_section(it.text) in ("abstract", "introduction"):
            break
        front.append(it)
    if front:
        return max(front, key=lambda it: it.prov[0].bbox.height).text.strip()
    if headings:
        return headings[0].text.strip()
    return fallback or doc.name


# ═════════════════════════════════════════════
# 2. TABLES
# ═════════════════════════════════════════════
_NUM_TOKEN = re.compile(r"^[-+−–]?\(?\d+(?:[.,]\d+)*\)?%?[×x]?$")
# A leading '-' is a minus sign only when it does not follow a word character,
# so the range "1200-1300" yields 1200 and 1300 (not -1300).
_NUMBER_RE = re.compile(r"(?:(?<![\w.])[-−])?\d+(?:[.,]\d+)*")
_DOT_LEADER = re.compile(r"(?:\.\s?){4,}")
_CITATION = re.compile(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]")
_CONTINUED = re.compile(r"\b(continued|cont\.|contd\.?)\b", re.IGNORECASE)
_TABLE_LABEL = re.compile(r"^\s*(table\s+[a-z]?\d+[a-z]?)", re.IGNORECASE)


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean(text: Optional[str]) -> str:
    # Some PDF fonts map glyphs to C0 control codes (DeepSeek-OCR's "×" comes out of
    # the text layer as "\x15"). Left in, "10.5\x15" is not a numeric cell and the
    # whole Compression column of Table 2 silently produced no SCORED_ON edges.
    return re.sub(r"\s+", " ", _CONTROL.sub("", text or "")).strip()


# "21.45 ± 0.07", "85.3±0.2", "0.91 (± 0.01)", "71.2 +/- 1.3": a result with its spread
_MEAN_STD = re.compile(r"^[-+−–]?\d+(?:[.,]\d+)*%?\s*\(?\s*(?:±|\+/-|\+-)\s*\d+(?:[.,]\d+)*%?\s*\)?$")


# One complete reported result, shared by graph admission and result ranking.
_RESULT_ATOM = (r"[-+−–]?(?:\d{1,3}(?:[,\u00a0\u202f\u2009]\d{3})+|\d+)(?:\.\d+)?"
                r"(?:[eE][-+−–]?\d+|\s*[·×x*]\s*10\s*\^\s*(?:\{[-+−–]?\d+\}|[-+−–]?\d+))?")
_RESULT_UNIT = r"(?:%|percent|[×x]|[kMGTPE]?FLOPs?|ms|seconds?|s|hours?|tokens?)(?![a-z])"
_RESULT_QUANTITY = re.compile(
    r"(?P<mean>" + _RESULT_ATOM + r")\s*(?P<unit>" + _RESULT_UNIT + r")?"
    r"(?:\s*\(?\s*(?:±|\+/-|\+-)\s*(?P<spread>" + _RESULT_ATOM + r")"
    r"\s*(?P<spread_unit>" + _RESULT_UNIT + r")?\s*\)?)?", re.IGNORECASE)
_AMBIGUOUS_EXPONENT = re.compile(r"\d(?:\.\d+)?\s*[·×*]\s*10\d{1,3}\b")
# A VLM's multiplication sign before a power of ten, written as LaTeX or as a stray control code.
_LATEX_TIMES = re.compile(r"\s*(?:\\(?:cdot|times|ast)(?![A-Za-z])|[\x00-\x08\x0b\x0c\x0e-\x1f])\s*(?=10\s*\^)")
_BRACED_POWER = re.compile(r"10\s*\^\s*\{\s*([-+−–]?\d+)\s*\}")


_LATEX_SIGNS = {"pm": "±", "mp": "∓", "dagger": "†", "ddagger": "‡"}
_LATEX_SIGN = re.compile(r"\\(" + "|".join(_LATEX_SIGNS) + r")(?![A-Za-z])")
_BRACED_MARK = re.compile(r"\^\s*\{\s*([^\d{}\s]{1,3})\s*\}")


def normalise_repaired_cell(text: str) -> str:
    """A VLM table cell in plain text: "2.3 \\cdot 10^{19}" (or "\\times", or a control code the JSON left
    for it) → "2.3 × 10^19", "88.55 \\pm 0.04" → "88.55 ± 0.04", a footnote mark "88.5^{*}" → "88.5*", and
    $...$ delimiters dropped. A LaTeX ± kept the ViT Table 2 repair's first row from reading as numbers, so
    the rebuilt table took it for a header row. Nothing else changes."""
    t = (text or "").replace("$", "")
    t = _LATEX_TIMES.sub(" × ", t)
    t = _LATEX_SIGN.sub(lambda m: _LATEX_SIGNS[m.group(1)], t)
    t = _BRACED_MARK.sub(lambda m: _LATEX_SIGN.sub(lambda s: _LATEX_SIGNS[s.group(1)], m.group(1)), t)
    return _BRACED_POWER.sub(r"10^\1", t).strip()


def restores_exponent(original: str, proposed: str) -> bool:
    """`proposed` re-reads a flattened power of `original` ("3.3 · 1018": Docling drops the superscript) as
    scientific notation with the same digits in the same order ("3.3 × 10^18"). The text layer corroborates
    every digit; only the superscript's position came from the image."""
    q = parse_result_quantity(proposed)
    return (bool(_AMBIGUOUS_EXPONENT.search(original or "")) and q is not None and q.scientific
            and re.sub(r"\D", "", original) == re.sub(r"\D", "", proposed))


@dataclass(frozen=True)
class ResultQuantity:
    raw: str
    mean: Decimal
    spread: Optional[Decimal]
    unit: str
    scientific: bool


def parse_result_quantity(text: str) -> Optional[ResultQuantity]:
    """A full cell, preserving its printed value. Ambiguous flattened powers are rejected."""
    if not isinstance(text, str) or _AMBIGUOUS_EXPONENT.search(text):
        return None
    cleaned = _clean(text)
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    match = _RESULT_QUANTITY.fullmatch(cleaned)
    if not match:
        return None

    def number(value):
        value = re.sub(r"[,\u00a0\u202f\u2009]", "", value).replace("−", "-").replace("–", "-")
        value = re.sub(r"\s*[·×x*]\s*10\s*\^\s*\{?([-+]?\d+)\}?", r"e\1", value)
        return Decimal(value)

    def unit(value):
        return {"x": "×", "percent": "%", "seconds": "s", "second": "s", "hours": "hour"}.get(value.lower(), value.lower())

    a, b = unit(match['unit'] or ''), unit(match['spread_unit'] or '')
    if a and b and a != b:
        return None
    try:
        return ResultQuantity(text, number(match['mean']), number(match['spread']) if match['spread'] else None,
                              a or b, bool(re.search(r"[eE]|\^", match['mean'] + (match['spread'] or ''))))
    except InvalidOperation:
        return None


def result_quantities_in_text(text: str) -> list[ResultQuantity]:
    """Complete quantities with token boundaries, suitable for checking source evidence."""
    quantities = []
    for match in _RESULT_QUANTITY.finditer(text):
        endpoint = match.start() + len(match.group().rstrip())
        before, after = text[:match.start()], text[endpoint:]
        if (before and (before[-1].isalnum() or before[-1] in "_.")) or re.match(
            r"\w|\.\d|\s*(?:±|\+/-|\+-)", after
        ):
            continue
        # Do not reinterpret pieces of a malformed or flattened scientific expression.
        if re.match(r"\s*(?:[·×x*]\s*10|\^)", after) or re.search(
            r"(?:[·×x*]\s*|\^\s*\{?\s*[-+−–]?)$", before
        ):
            continue
        quantity = parse_result_quantity(match.group())
        if quantity is not None and not (quantity.unit == "×" and re.match(r"\s*10", after)):
            quantities.append(quantity)
    return quantities


def is_numeric_cell(text: str, *, allow_scientific: bool = False) -> bool:
    """One result, with scientific notation admitted only for a typed metric column."""
    q = parse_result_quantity(text)
    if q is not None:
        return allow_scientific or not q.scientific
    # Historical parenthesised bare numbers remain numeric cells.
    t = _clean(text)
    return bool(re.fullmatch(r"\([-+−–]?\d+(?:[.,]\d+)*\)%?", t))


# Written right after a number in the summary that the checks could not support (summarize_v2).
# Shared here so export_pptx can recognise it without importing the summary stage. Docs: generation.md.
UNVERIFIED_MARK = " ⚠[unverified]"


def numeric_tokens(text: str) -> list[str]:
    return [m.group(0).replace("−", "-").replace(",", "") for m in _NUMBER_RE.finditer(text or "")]


def _number_key(token: str) -> str:
    """A numeric token compared by value ("0.50" = "0.5"); one that is no number ("1.2.3", a version or an
    OCR misread) as printed."""
    try:
        return str(Decimal(token).normalize())
    except InvalidOperation:
        return token


# A thousands gap between digit groups (FYP-130). A thin, narrow no-break or no-break space is always one
# (gpt-oss writes "1\u202f853"); a plain space may be one when exactly three digits follow ("1 853"), but it
# may as well separate two numbers ("Table 3 100", a merged cell "100 256"). summarize_v2 shares both.
THIN_GAP = r"[\u00a0\u202f\u2009]"
DIGIT_GROUP_GAP = rf"(?:{THIN_GAP}| (?=\d{{3}}(?!\d)))"
_GROUP_JOIN = r"(?<![\d.,])(\d{{1,3}}){gap}(?=\d{{3}}(?!\d))"
_JOIN_ANY = re.compile(_GROUP_JOIN.format(gap=DIGIT_GROUP_GAP))
_JOIN_THIN = re.compile(_GROUP_JOIN.format(gap=THIN_GAP))


def join_digit_groups(text: str, plain: bool = True, sep: str = "") -> str:
    """'1\u202f853' (and, with `plain`, '1 853') → '1853': the gaps between a 1–3 digit group and 3-digit
    ones become `sep`. sep="," keeps every offset ("1,853"), for callers that slice the original text."""
    return (_JOIN_ANY if plain else _JOIN_THIN).sub(lambda m: m.group(1) + sep, text or "")


_SCI_TOKEN = re.compile(r"^[-+−–]?\(?\d+(?:[.,]\d+)*(?:[eE][-+−–]?\d+)?\)?%?[×x]?$")


def _is_multi_number_cell(text: str, scientific: bool = False) -> bool:
    """'0.258 0.35' — two numbers in one cell: TableFormer merged two columns. With `scientific`, a
    token in E notation counts as a number too ('16 30 5E-04': LoRA Table 9's batch size, epochs and
    learning rate, three rows stacked into one cell)."""
    toks = _clean(text).split()
    return len(toks) >= 2 and all((_SCI_TOKEN if scientific else _NUM_TOKEN).match(t) for t in toks)


def _drifted_label(upper: str, lower: str) -> Optional[tuple[str, str]]:
    """The labels of two rows whose boundary TableFormer drew too low, put back; None without that sign.

    LoRA Table 4: 'GPT-3 (FT) GPT-3' over '(BitFit)' → 'GPT-3 (FT)', 'GPT-3 (BitFit)'. The upper label ends
    with the words that open it, and the lower one starts with the parenthesis that followed them.
    """
    m = re.match(r"(.+?)\s*\(", upper)
    if not m or not lower.startswith("("):
        return None
    lead = m.group(1).strip()
    if not upper.endswith(" " + lead) or len(upper) <= 2 * len(lead) + 1:
        return None
    return upper[: -len(lead)].rstrip(), f"{lead} {lower}"


def split_stacked_rows(rows: list[list[str]], label_col: int, groups: Optional[list[str]] = None) -> int:
    """Split the values TableFormer stacked into one row when it drew a row boundary too low, in place.

    The sign is all of: a row's cell holds exactly two numbers ('89.5 91.0'), the same column is
    empty in the next row while that row fills every other column the first one fills, no other row
    of that column holds two numbers, and the row labels show the drift (`_drifted_label`). The second
    number moves down and the labels are put back. Two numbers in a cell without that sign stay as they
    are (a column merge, flagged by `table_quality_flags`). Returns the number of rows split.
    """
    split = 0
    for i in range(len(rows) - 1):
        upper, lower = rows[i], rows[i + 1]
        if (groups and groups[i] != groups[i + 1]) or label_col >= min(len(upper), len(lower)):
            continue
        labels = _drifted_label(upper[label_col], lower[label_col])
        stacked = [j for j, cell in enumerate(upper) if j != label_col and _is_multi_number_cell(cell)]
        if labels is None or not stacked or any(len(upper[j].split()) != 2 or j >= len(lower) or lower[j]
                                                for j in stacked):
            continue
        if any(cell and j not in stacked and not (j < len(lower) and lower[j]) for j, cell in enumerate(upper)):
            continue
        if any(_is_multi_number_cell(row[j]) for k, row in enumerate(rows) if k != i for j in stacked if j < len(row)):
            continue
        for j in stacked:
            upper[j], lower[j] = upper[j].split()
        upper[label_col], lower[label_col] = labels
        split += 1
    return split


@dataclass
class TableView:
    ref: str
    label: str                      # "Table 3" (from the caption) or ""
    caption: str
    pages: list[int]
    header_paths: list[list[str]]   # one path per column, top → bottom
    rows: list[list[str]]           # body rows (same width as header_paths)
    row_groups: list[str]           # group label per body row ("" if none)
    footnotes: list[str] = field(default_factory=list)
    is_toc: bool = False
    quality_flags: list[str] = field(default_factory=list)
    repaired_by: str = ""           # model key when a VLM repair was accepted
    merged_from: list[str] = field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return [" / ".join(p) if p else f"col{i + 1}" for i, p in enumerate(self.header_paths)]

    @property
    def label_col(self) -> int:
        """Index of the column holding row labels (first mostly-non-numeric column)."""
        for j in range(len(self.header_paths)):
            vals = [r[j] for r in self.rows if j < len(r) and r[j]]
            if vals and sum(is_numeric_cell(v) for v in vals) / len(vals) < 0.5:
                return j
        return 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["columns"] = self.columns
        return d


def _header_row_count(grid: list[list[TableCell]]) -> int:
    """
    Count leading header rows. Docling flags only the first header row in many
    multi-level tables (the 'EN/ZH' row under 'OmniDocBench' ends up as body),
    so besides `column_header` we treat any leading row that has no numeric
    cells and is followed by a numeric row as a header. Group rows (one label
    spanning the whole width) stop the scan.
    """
    n = len(grid)
    if n < 2:
        return 0
    has_numeric_later = [False] * (n + 1)
    for r in range(n - 1, -1, -1):
        has_numeric_later[r] = has_numeric_later[r + 1] or any(is_numeric_cell(c.text) for c in grid[r])

    count = 0
    for r in range(min(5, n - 1)):
        cells = [c for c in grid[r] if _clean(c.text)]
        if not cells:
            if count == r:
                count += 1      # leading blank row
                continue
            break
        texts = {_clean(c.text) for c in cells}
        spans_all = len(texts) == 1 and len(cells) == len(grid[r]) and len(grid[r]) > 2
        flagged = all(c.column_header for c in cells)
        numeric = any(is_numeric_cell(c.text) for c in cells)
        if numeric or (spans_all and not flagged):
            break
        if flagged or has_numeric_later[r + 1]:
            count = r + 1
            continue
        break
    return count


def _caption_inside_grid(grid: list[list[TableCell]]) -> tuple[str, list[list[TableCell]]]:
    """
    TableFormer sometimes reads the caption as part of the table: a first row that is
    one spanning "Table 3 …" cell, or (side captions in journal layouts) a first
    column whose top cell starts "Table 9 …" and whose other cells are text
    fragments of the same caption. Returns (caption, grid without it).
    """
    if not grid or not grid[0]:
        return "", grid
    row0 = list(dict.fromkeys(_clean(c.text) for c in grid[0] if _clean(c.text)))
    if len(row0) == 1 and _TABLE_LABEL.match(row0[0]) and len(grid) > 1:
        return row0[0], grid[1:]
    # "Table 4: Ablation study" | "on cursor." — the caption spread over the first row's cells
    if (row0 and _CAPTION_START.match(row0[0]) and len(grid) > 2
            and not any(is_numeric_cell(t) for t in row0)):
        return " ".join(row0), grid[1:]
    col0 = [_clean(r[0].text) if r else "" for r in grid]
    if (len(grid[0]) > 2 and _TABLE_LABEL.match(col0[0])
            and not any(is_numeric_cell(t) for t in col0[1:] if t)):
        return " ".join(dict.fromkeys(t for t in col0 if t)), [r[1:] for r in grid]
    return "", grid


def build_table_view(item: TableItem, doc: DoclingDocument) -> TableView:
    grid = item.data.grid
    caption = caption_of(item, doc)
    if not caption:
        caption, grid = _caption_inside_grid(grid)
    n_cols = len(grid[0]) if grid else item.data.num_cols
    m = _TABLE_LABEL.match(caption)
    footnotes = []
    for ref in getattr(item, "footnotes", []) or []:
        try:
            footnotes.append(_clean(ref.resolve(doc).text))
        except Exception:
            pass

    h = _header_row_count(grid)
    header_paths: list[list[str]] = []
    for j in range(n_cols):
        path: list[str] = []
        for r in range(h):
            t = _clean(grid[r][j].text) if j < len(grid[r]) else ""
            if t and (not path or path[-1] != t):
                path.append(t)
        header_paths.append(path)

    body_raw = [[_clean(c.text) for c in row] + [""] * (n_cols - len(row)) for row in grid[h:]]

    # 1) Classify body rows: group rows ("Pipeline Models" spanning the whole
    #    width, or a lone label with every other cell empty) vs data rows.
    labelled: list[tuple[str, list[str]]] = []      # (group_label, raw_row)
    current_group = ""
    for r in body_raw:
        nonempty = [v for v in r if v]
        if not nonempty:
            continue
        spans_width = len(set(nonempty)) == 1 and len(nonempty) >= max(2, n_cols - 1)
        only_first = bool(r[0]) and not any(r[1:]) and n_cols > 2
        if (spans_width or only_first) and not is_numeric_cell(nonempty[0]):
            current_group = nonempty[0]
            continue
        labelled.append((current_group, r))

    # 2) Keep columns that carry data (or a header), dropping right-hand
    #    duplicates produced by docling copying spanned cells into each column.
    keep: list[int] = []
    for j in range(n_cols):
        col = [r[j] for _, r in labelled]
        if not any(col) and not header_paths[j]:
            continue
        if keep:
            k = keep[-1]
            prev = [r[k] for _, r in labelled]
            if prev == col and header_paths[k] == header_paths[j] and any(col):
                continue
        keep.append(j)

    rows = [[r[j] for j in keep] for _, r in labelled]
    groups = [g for g, _ in labelled]
    label_col = TableView("", "", "", [], [header_paths[j] for j in keep], rows, groups).label_col
    split_stacked_rows(rows, label_col, groups)

    view = TableView(
        ref=item.self_ref,
        label=m.group(1).title() if m else "",
        caption=caption,
        pages=sorted({p.page_no for p in item.prov}) if item.prov else [],
        header_paths=[header_paths[j] for j in keep],
        rows=rows,
        row_groups=groups,
        footnotes=[f for f in footnotes if f],
    )
    view.is_toc = _looks_like_toc(view)
    view.quality_flags = table_quality_flags(view, grid, h)
    return view


def _looks_like_toc(view: TableView) -> bool:
    cells = [c for r in view.rows for c in r if c] + [c for p in view.header_paths for c in p]
    if not cells:
        return False
    leaders = sum(1 for c in cells if _DOT_LEADER.search(c))
    return leaders / len(cells) >= 0.12 or "contents" in view.caption.lower()


def stacks_numbers(view: TableView) -> bool:
    """Some cell holds several numbers ('0.258 0.35', '16 30 5E-04'): the grid understates the table's size."""
    return any(_is_multi_number_cell(c, scientific=True) for r in view.rows for c in r)


def table_quality_flags(view: TableView, grid: list[list[TableCell]], header_rows: int) -> list[str]:
    """
    Cheap structural sanity checks on TableFormer output. Any flag makes the
    table a candidate for VLM repair in richy_v2.
      merged_cells     — ≥2 numbers in one cell ('0.258 0.35', '16 30 5E-04'): columns or rows merged
      missing_spanner  — top header row blank above numeric columns while it
                         has text elsewhere (a spanning header such as
                         'English' over the first block was lost)
      no_header        — numeric table with no detectable header row
      sparse_rows      — many body rows fill < half the columns (misalignment)
    """
    flags: list[str] = []
    body_cells = [c for r in view.rows for c in r if c]
    if not body_cells or view.is_toc:
        return flags
    if any(_AMBIGUOUS_EXPONENT.search(c) for c in body_cells):
        flags.append("ambiguous_exponent")
    result_columns = [j for j, path in enumerate(view.header_paths) if re.search(
        r"\b(?:accuracy|precision|recall|f1|bleu|rouge|flops|perplexity|error|wer|cer)\b",
        " ".join(path), re.I)]
    for column in result_columns:
        cells = [row[column] for row in view.rows if column < len(row)]
        if cells and all(not cell.strip() for cell in cells):
            flags.append("missing_numeric_cells")
            break
    if any(re.search(r"\d", row[column]) and parse_result_quantity(row[column]) is None
           and not _is_multi_number_cell(row[column])
           for row in view.rows for column in result_columns if column < len(row)):
        flags.append("corrupt_numeric_cells")
    numeric_cells = [c for c in body_cells if is_numeric_cell(c) or _is_multi_number_cell(c, scientific=True)]
    multi = sum(1 for c in body_cells if _is_multi_number_cell(c, scientific=True))
    if multi >= 2 or (numeric_cells and multi / len(numeric_cells) >= 0.1):
        flags.append("merged_cells")

    if header_rows >= 1 and grid:
        top = [_clean(c.text) for c in grid[0]]
        if any(top):
            body_numeric_cols = {
                j for j in range(len(top))
                if any(j < len(r) and is_numeric_cell(_clean(r[j].text)) for r in grid[header_rows:])
            }
            blank_over_numeric = [j for j in body_numeric_cols if not top[j]]
            labelled_over_numeric = [j for j in body_numeric_cols if top[j]]
            if blank_over_numeric and labelled_over_numeric and header_rows >= 2:
                flags.append("missing_spanner")
    elif len(numeric_cells) >= 4:
        flags.append("no_header")

    width = len(view.header_paths)
    if width >= 3 and len(view.rows) >= 4:
        sparse = sum(1 for r in view.rows if sum(1 for c in r if c) < width / 2)
        if sparse / len(view.rows) >= 0.3:
            flags.append("sparse_rows")
    return flags


# ── Serialisation ─────────────────────────────────────────────────
def _md_escape(t: str) -> str:
    return t.replace("|", "\\|")


def render_table_markdown(view: TableView) -> str:
    """One composite header row; group rows become a leading 'Group' column."""
    cols = view.columns
    use_group = any(view.row_groups)
    header = (["Group"] if use_group else []) + cols
    lines = ["| " + " | ".join(_md_escape(c) for c in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for g, row in zip(view.row_groups, view.rows):
        cells = ([g] if use_group else []) + row
        lines.append("| " + " | ".join(_md_escape(c) for c in cells) + " |")
    out = "\n".join(lines)
    if view.caption:
        out = f"{view.caption}\n\n{out}"
    if view.footnotes:
        out += "\n\n" + "\n".join(view.footnotes)
    return out


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text or "").strip()


def linearize_row(view: TableView, i: int) -> str:
    """'Dolphin (group: Pipeline Models) — English / text: 0.352; ...'"""
    row = view.rows[i]
    lc = view.label_col
    label = strip_citations(row[lc]) if lc < len(row) else f"row {i + 1}"
    parts = []
    for j, val in enumerate(row):
        if j == lc or not val:
            continue
        parts.append(f"{view.columns[j]}: {val}")
    g = f" (group: {view.row_groups[i]})" if view.row_groups[i] else ""
    return f"{label}{g} — " + "; ".join(parts)


def table_text_chunks(view: TableView, max_chars: int = 1800) -> list[tuple[str, int, int]]:
    """
    Split a table into retrieval chunks that each repeat the caption and the
    composite header, so no chunk ever holds numbers without their column
    meaning (v1 split tables with a sentence regex, losing headers).
    Returns [(text, first_row, last_row_exclusive)].
    """
    head = (f"{view.label or 'Table'}: {view.caption}\n" if view.caption else "") + \
           "Columns: " + " | ".join(view.columns)
    out: list[tuple[str, int, int]] = []
    buf: list[str] = []
    start = 0
    for i in range(len(view.rows)):
        line = linearize_row(view, i)
        if buf and len(head) + sum(len(b) + 1 for b in buf) + len(line) > max_chars:
            out.append((head + "\n" + "\n".join(buf), start, i))
            buf, start = [], i
        buf.append(line)
    if buf or not out:
        out.append((head + ("\n" + "\n".join(buf) if buf else ""), start, len(view.rows)))
    return out


# ── Rebuilding TableData from a header-path representation ──────
def table_data_from_paths(header_paths: list[list[str]], rows: list[list[str]],
                          row_groups: Optional[list[str]] = None) -> TableData:
    """
    Inverse of build_table_view: emit a TableData whose header cells *span*
    (col_span) across columns sharing a header prefix, so docling's own
    exporters and our build_table_view both recover the hierarchy.
    """
    n_cols = len(header_paths)
    depth = max((len(p) for p in header_paths), default=0)
    padded = [(p + [p[-1]] * (depth - len(p))) if p else [""] * depth for p in header_paths]
    cells: list[TableCell] = []

    for lvl in range(depth):
        j = 0
        while j < n_cols:
            k = j + 1
            while k < n_cols and padded[k][: lvl + 1] == padded[j][: lvl + 1]:
                k += 1
            cells.append(TableCell(
                text=padded[j][lvl], row_span=1, col_span=k - j,
                start_row_offset_idx=lvl, end_row_offset_idx=lvl + 1,
                start_col_offset_idx=j, end_col_offset_idx=k, column_header=True,
            ))
            j = k

    r = depth
    groups = row_groups or [""] * len(rows)
    current = ""
    for g, row in zip(groups, rows):
        if g and g != current:
            cells.append(TableCell(
                text=g, row_span=1, col_span=n_cols,
                start_row_offset_idx=r, end_row_offset_idx=r + 1,
                start_col_offset_idx=0, end_col_offset_idx=n_cols, row_section=True,
            ))
            r += 1
            current = g
        for j in range(n_cols):
            cells.append(TableCell(
                text=row[j] if j < len(row) else "", row_span=1, col_span=1,
                start_row_offset_idx=r, end_row_offset_idx=r + 1,
                start_col_offset_idx=j, end_col_offset_idx=j + 1, row_header=(j == 0),
            ))
        r += 1
    return TableData(num_rows=r, num_cols=n_cols, table_cells=cells)


def _path_key(path: list[str]) -> str:
    """A header path's identity. A level repeated below itself is one header cell spanning two header rows
    (a repair writes "Model" as ["Model", "Model"] next to two-level columns), so it counts once."""
    levels = [level for k, level in enumerate(path) if k == 0 or level.strip().lower() != path[k - 1].strip().lower()]
    return " / ".join(levels).lower()


def _same_reading(original: str, proposed: str) -> bool:
    """`proposed` states the value of `original` cell: the same text, a restored power, or the same quantity."""
    if _clean(original) == _clean(proposed) or restores_exponent(original, proposed):
        return True
    a, b = parse_result_quantity(original), parse_result_quantity(proposed)
    return a is not None and b is not None and (a.mean, a.spread, a.unit) == (b.mean, b.spread, b.unit)


def restore_spanned_copies(view: TableView, rows: list[list[str]],
                           header_paths: list[list[str]]) -> tuple[list[list[str]], list[dict]]:
    """Put back the copies of a spanning value that a VLM repair dropped.

    Docling's grid repeats a cell that spans several columns in each of them (Attention Table 2: one
    Transformer training cost centred under EN-DE and EN-FR), so `view` holds the same text in those columns.
    A repair that keeps the value in one column and leaves the others "" would tie it to one column. A
    dropped copy is filled from a kept one only when the original row had that same text in both columns and
    the kept copy still states it. Rows and columns are matched by label and header path, as in
    `validate_table_repair`. Returns the rows (copied) and one record per filled cell.
    """
    def label(row):
        return re.sub(r"\s+", " ", strip_citations(row[view.label_col] if len(row) > view.label_col else "")).strip().lower()

    old_labels = [label(r) for r in view.rows]
    new_labels = [label(r) for r in rows]
    column_of = {}
    for j, path in enumerate(view.header_paths):
        matches = [k for k, p in enumerate(header_paths) if _path_key(p) == _path_key(path)]
        if len(matches) == 1:
            column_of[j] = matches[0]
    out = [list(r) for r in rows]
    fills: list[dict] = []
    for i, row in enumerate(out):
        name = new_labels[i]
        if not name or old_labels.count(name) != 1 or new_labels.count(name) != 1:
            continue
        original = view.rows[old_labels.index(name)]
        for j, text in enumerate(original):
            target = column_of.get(j)
            if (j == view.label_col or target is None or target >= len(row) or not numeric_tokens(text)
                    or numeric_tokens(row[target])):
                continue
            for k, other in enumerate(original):
                source = column_of.get(k)
                if (k != j and k != view.label_col and source is not None and source < len(row)
                        and _clean(other) == _clean(text) and row[source] and _same_reading(text, row[source])):
                    row[target] = row[source]
                    fills.append({"row": i, "column": target, "from_column": source, "value": row[source]})
                    break
    return out, fills


# Letters OCR reads for digits at the start of a number ("A7.4" for 47.4): only a leading letter, never one
# inside a word ("EfficientNetB7"), and a result is still accepted only when every value of the row matches.
_OCR_LEADING_LETTER = re.compile(r"(?<![A-Za-z])[AOlISB](?=\d)")
_OCR_DIGIT = {"A": "4", "O": "0", "l": "1", "I": "1", "S": "5", "B": "8"}


def _ocr_digits(text: str) -> str:
    return _OCR_LEADING_LETTER.sub(lambda m: _OCR_DIGIT[m.group(0)], text)


def key_columns(view: TableView) -> list[int]:
    """The leading text columns that together name a row (Benchmark │ Model │ Harness), when the label column is
    one of two or more of them: no cell of theirs is a result, or several numbers the parser stacked into one
    cell ('16 30 5E-04': LoRA Table 9, where no cell reads as one result and every column looked like a key).
    Empty for a table named by one column."""
    keys = []
    for j in range(len(view.header_paths)):
        if any(j < len(r) and (parse_result_quantity(r[j]) is not None or _is_multi_number_cell(r[j], scientific=True))
               for r in view.rows):
            break
        keys.append(j)
    return keys if len(keys) >= 2 and view.label_col in keys else []


def validate_table_repair(view: TableView, rows: list[list[str]],
                          ocr_lines: Optional[list[str]] = None,
                          header_paths: Optional[list[list[str]]] = None) -> dict:
    """Align labelled rows and numeric cells. New digits require independent OCR of that row.

    A trusted cell is a complete numeric result or an unambiguously merged sequence of numbers.
    Its ordered numbers and multiplicity must survive. The function never changes a table.

    A table named by several leading text columns (`key_columns`: Benchmark │ Model │ Harness, with the
    outer labels printed once per block) leaves most label cells blank, so its rows cannot be matched by label.
    Such a row, unless kept exactly, needs OCR instead: a line holding its innermost key ("Codex") followed by
    exactly its values, each line used once; and no number of the original table may be lost. A value OCR left
    unreadable passes only in a column whose numbers the repair keeps in text-layer order. An outer label
    the repair joins from two printed lines ("Terminal-Bench 4" + "(63 tasks, 5 rounds)") is not a missing row.
    """
    from collections import Counter

    def label(row):
        return re.sub(r"\s+", " ", strip_citations(row[view.label_col] if len(row) > view.label_col else "")).strip().lower()

    def numbers(row, trusted=False):
        result = []
        for j, cell in enumerate(row):
            if j == view.label_col:
                continue
            quantity = parse_result_quantity(cell)
            if quantity is not None:
                result.extend([str(quantity.mean)] + ([str(quantity.spread)] if quantity.spread is not None else []))
            elif not trusted or _is_multi_number_cell(cell):
                result.extend(numeric_tokens(cell))
        return [_number_key(n) for n in result]

    old_labels, new_labels = [label(r) for r in view.rows], [label(r) for r in rows]
    old_counts, new_counts = Counter(old_labels), Counter(new_labels)
    keys = key_columns(view)
    # A header the parser filled with body values ("Ours-JFT (ViT-H/14)" over "88.55±0.04 90.72±0.05 …":
    # ViT Table 2) aligns nothing, so the repair is checked as a new table: column order against the text
    # layer, no number lost or invented, and every row read back from OCR.
    new_paths = header_paths if header_paths is not None else view.header_paths
    header_text = re.sub(r"\s+", " ", " ".join(" ".join(p) for p in view.header_paths)).lower()
    restructured = not keys and len(re.findall(r"\d+\.\d+", header_text)) >= 2

    def joined(name):  # an outer or split label the repair wrote together with the next printed line
        return (bool(keys) or restructured) and any(n != name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", n) for n in new_labels)

    # Spacing is not a label: the text layer's "Adpt P (3M)" is the image's "AdptP (3M)" (a superscript).
    compact = Counter(re.sub(r"\s+", "", n) for n in new_labels)
    missing = [name for name in old_labels if name and compact[re.sub(r"\s+", "", name)] < old_counts[name]
               and not joined(name)]
    report = {"accepted": True, "mode": "structural", "rows": [], "uncertain_cells": [],
              "missing_rows": missing, "needs_ocr": False, "cell_alignment": [], "restored_exponents": []}
    def signature(cell):
        q = parse_result_quantity(cell)
        return (q.mean, q.spread, q.unit) if q is not None else None
    path_key = _path_key
    # A flattened power the repair re-reads with the same digits (`restores_exponent`) is a trusted cell in
    # its restored form: the rows below then compare as preserved instead of as new digits.
    trusted_rows = [list(r) for r in view.rows]
    for i, row in enumerate(rows):
        name = label(row)
        if not name or old_counts[name] != 1 or new_counts[name] != 1:
            continue
        k = old_labels.index(name)
        for column, cell in enumerate(view.rows[k]):
            if column == view.label_col or column >= len(view.header_paths):
                continue
            matches = [j for j, path in enumerate(new_paths) if path_key(path) == path_key(view.header_paths[column])]
            if len(matches) == 1 and matches[0] < len(row) and restores_exponent(cell, row[matches[0]]):
                trusted_rows[k][column] = row[matches[0]]
                report["restored_exponents"].append({"row": i, "column": matches[0], "original": cell,
                                                     "value": row[matches[0]]})
    if keys:  # rows matched by OCR one at a time; the table as a whole must still keep every printed number
        def all_numbers(table):
            return Counter(_number_key(n) for r in table for c in r for n in numeric_tokens(c))
        report["lost_numbers"] = sorted((all_numbers(view.rows) - all_numbers(rows)).elements())
        missing = missing + [f"number {n}" for n in report["lost_numbers"]]
        report["missing_rows"] = missing
    printed = Counter(_number_key(n) for n in numeric_tokens(
        " ".join(c for r in view.rows for c in r) + " " + header_text))
    if restructured:
        written = Counter(_number_key(n) for n in numeric_tokens(
            " ".join(c for r in rows for c in r) + " " + " ".join(" ".join(p) for p in new_paths)))
        report["lost_numbers"] = sorted((printed - written).elements())
        report["new_numbers"] = sorted(set(written) - set(printed))
        at, order = 0, True
        for path in new_paths:  # each column header is printed, left to right
            text = re.sub(r"\s+", " ", " ".join(path)).strip().lower()
            found = header_text.find(text, at) if text else at
            order, at = order and found >= 0, max(at, found)
        missing = missing + [f"number {n}" for n in report["lost_numbers"]] + [
            f"new number {n}" for n in report["new_numbers"]] + ([] if order else ["column order"])
        report["missing_rows"] = missing
    if missing:
        report["accepted"] = False
    unused_ocr = list(ocr_lines or [])
    # A keyed column whose numbers read top to bottom as in the text layer: there a value OCR could not read
    # ("ATA" for 47.4) is placed by its rank in the column, the rest of its row by OCR.
    in_order = set()
    for j, path in enumerate(view.header_paths):
        same = [k for k, p in enumerate(new_paths) if path_key(p) == path_key(path)]
        if keys and j not in keys and len(same) == 1:
            down = [[_number_key(n) for r in t if c < len(r) for n in numeric_tokens(r[c])]
                    for t, c in ((view.rows, j), (rows, same[0]))]
            if down[0] == down[1] and down[1]:
                in_order.add(same[0])
    report["columns_in_text_order"] = sorted(in_order)

    def ocr_reads(text, cells):
        """OCR after a row's key states `cells`: each value read exactly, or, in a column kept in text-layer
        order, left unreadable (a token without digits) by OCR."""
        found = [(q.mean, q.spread, q.unit) for q in result_quantities_in_text(_ocr_digits(text))]
        if found == [signature(row[j]) for j in cells]:
            return True
        tokens = _ocr_digits(text).split()
        return len(tokens) == len(cells) and all(
            ((q := parse_result_quantity(tok)) is not None and (q.mean, q.spread, q.unit) == signature(row[j]))
            or (not re.search(r"\d", tok) and j in in_order) for tok, j in zip(tokens, cells))

    def column_text(j):  # the original column's printed numbers, for a repaired column `j`
        same = [k for k, p in enumerate(view.header_paths) if path_key(p) == path_key(new_paths[j])]
        return Counter(_number_key(n) for k in same for r in view.rows if k < len(r)
                       for n in numeric_tokens(r[k]))

    def ocr_reads_spanned(text, cells):
        """OCR after a row's key against the row's filled cells, each printed, or a value repeated in adjacent
        cells counted once (a span printed once, written under every column it covers). One whitespace token
        per value; a token OCR misread ("45-04" for 4E-04: no clean number) passes when the value's digits are
        printed in that column of the text layer, and at least half of the row's values must be read exactly."""
        tokens = [tok for tok in _ocr_digits(text).split() if re.search(r"\d", tok)]
        every = [j for j in cells if numeric_tokens(row[j])]
        runs = [j for n, j in enumerate(every) if n == 0 or _clean(row[j]) != _clean(row[every[n - 1]])]
        return any(len(tokens) == len(read) and reads_tokens(tokens, read) for read in (every, runs))

    def reads_tokens(tokens, runs):
        exact = 0
        for tok, j in zip(tokens, runs):
            want = [_number_key(n) for n in numeric_tokens(row[j])]
            if [_number_key(n) for n in numeric_tokens(tok)] == want:
                exact += 1
            elif parse_result_quantity(tok) is not None or Counter(want) - column_text(j):
                return False  # a clean reading of another value is a disagreement, not a misread
        return 2 * exact >= len(runs)

    def ocr_reads_row(text, cells):
        """A restructured row: one OCR token per cell, left to right ("88.55+0.04", a "-" for a dash), each
        reading the cell's numbers. At most one number may be misread, and only as a number printed nowhere
        in the table ("40.11" for 0.11), while the repaired one is printed."""
        tokens = re.sub(r"\s*([+±])\s*", r"\1", _ocr_digits(text)).split()
        if len(tokens) != len(cells):
            return False
        misread = 0
        for tok, j in zip(tokens, cells):
            want = [_number_key(n) for n in numeric_tokens(row[j])]
            got = [_number_key(n) for n in numeric_tokens(tok)]
            if len(want) != len(got) or (not row[j].strip()):
                return False
            for w, g in zip(want, got):
                if w != g:
                    if printed[g] or not printed[w]:
                        return False
                    misread += 1
        return misread <= 1

    def key_pattern(key):  # OCR reads a Greek letter as a Latin one ("LoRA α" → "LoRA a")
        return r"(?<!\w)" + "".join(r"\S" if ord(ch) > 127 else re.escape(ch) for ch in key) + r"(?!\w)"

    for i, row in enumerate(rows):
        name = label(row)
        unambiguous = bool(name) and old_counts[name] <= 1 and new_counts[name] == 1
        old_index = old_labels.index(name) if name in old_labels and unambiguous else None
        original = numbers(trusted_rows[old_index], trusted=True) if old_index is not None else []
        proposed = numbers(row)
        detail = {"row": i, "label": name, "original_row": old_index,
                  "original_numbers": original, "proposed_numbers": proposed, "status": "preserved"}
        report["rows"].append(detail)
        cells_preserved = True
        emptied = []
        if old_index is not None:
            for column, cell in enumerate(trusted_rows[old_index]):
                expected = signature(cell)
                if column == view.label_col:
                    continue
                key = path_key(view.header_paths[column])
                matches = [j for j, path in enumerate(new_paths) if path_key(path) == key]
                if expected is None:
                    # A value the parser cannot read ("3.3 · 1018") still must not vanish from its column.
                    if (len(matches) == 1 and numeric_tokens(cell) and not _is_multi_number_cell(cell)
                            and not (matches[0] < len(row) and numeric_tokens(row[matches[0]]))):
                        emptied.append(matches[0])
                        report["cell_alignment"].append({"row": i, "original_row": old_index,
                            "original_column": column, "column": matches[0], "status": "emptied"})
                        cells_preserved = False
                    continue
                if len(matches) == 1:
                    new_column = matches[0]
                    preserved = new_column < len(row) and signature(row[new_column]) == expected
                    report["cell_alignment"].append({"row": i, "original_row": old_index,
                        "original_column": column, "column": new_column,
                        "status": "preserved" if preserved else "uncertain"})
                    cells_preserved = cells_preserved and preserved
        # Every occurrence must survive in order. This prevents swapping values between rows.
        remaining = iter(proposed)
        preserves = cells_preserved and all(any(n == candidate for candidate in remaining) for n in original)
        if unambiguous and preserves and proposed == original and old_index is not None:
            continue
        detail["status"] = "uncertain"
        reason = "trusted cells changed or row alignment is ambiguous"
        inner = next((strip_citations(row[j]).strip() for j in reversed(keys) if j < len(row) and row[j].strip()), "")
        if keys and inner:  # a keyed row's label names only its block, so OCR of the row decides
            report["mode"] = "digit_recovery"
            report["needs_ocr"] = True
            reason = "recovered digits lack independent OCR corroboration for this row"
            values = [j for j in range(len(row)) if j not in keys]
            aligned = [path_key(new_paths[j]) for j in values if j < len(new_paths)] == [
                path_key(view.header_paths[j]) for j in values if j < len(view.header_paths)] and all(
                signature(row[j]) is not None for j in values)
            filled = [j for j in values if row[j].strip()]
            same_columns = [path_key(new_paths[j]) for j in values if j < len(new_paths)] == [
                path_key(view.header_paths[j]) for j in values if j < len(view.header_paths)]
            for n, line in enumerate(unused_ocr if same_columns else []):
                match = re.search(key_pattern(inner), line, re.IGNORECASE)
                if match and ((aligned and ocr_reads(line[match.end():], values))
                              or ocr_reads_spanned(line[match.end():], filled)):
                    del unused_ocr[n]  # one printed row corroborates one repaired row
                    detail["status"] = "ocr_corroborated"
                    detail["ocr_key"] = inner
                    report["cell_alignment"].extend({"row": i, "column": j, "original_row": None,
                                                     "status": "ocr_corroborated", "value": row[j]} for j in values)
                    break
        elif restructured and name:
            report["mode"] = "digit_recovery"
            report["needs_ocr"] = True
            reason = "recovered digits lack independent OCR corroboration for this row"
            printed_label = strip_citations(row[view.label_col]).strip()
            values = [j for j in range(len(row)) if j != view.label_col]
            for n, line in enumerate(unused_ocr):
                match = re.search(key_pattern(printed_label), line, re.IGNORECASE)
                if match and ocr_reads_row(line[match.end():], values):
                    del unused_ocr[n]
                    detail["status"] = "ocr_corroborated"
                    report["cell_alignment"].extend({"row": i, "column": j, "original_row": None,
                                                     "status": "ocr_corroborated", "value": row[j]} for j in values)
                    break
        elif unambiguous and preserves:
            report["mode"] = "digit_recovery"
            report["needs_ocr"] = True
            reason = "recovered digits lack independent OCR corroboration for this row"
            # A text line locates every column only when the proposed row is fully occupied
            # and its columns retain the original meanings. Blank cells need geometric OCR
            # evidence, which this conservative path does not infer from word order.
            aligned = [path_key(p) for p in new_paths] == [path_key(p) for p in view.header_paths] and all(
                signature(cell) is not None for j, cell in enumerate(row) if j != view.label_col)
            for line in (ocr_lines or []) if aligned else []:
                # Exact row-label boundaries and ordered multiplicity, not a table-wide set.
                match = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", line, re.IGNORECASE)
                if not match:
                    continue
                observed = [(q.mean, q.spread, q.unit) for q in result_quantities_in_text(line[match.end():])]
                expected = [signature(cell) for j, cell in enumerate(row) if j != view.label_col]
                if observed == expected:
                    detail["status"] = "ocr_corroborated"
                    for column, cell in enumerate(row):
                        if column != view.label_col:
                            report["cell_alignment"].append({"row": i, "column": column,
                                "original_row": old_index, "status": "ocr_corroborated", "value": cell})
                    break
        if detail["status"] == "uncertain":
            report["accepted"] = False
            for j, cell in enumerate(row):
                if j != view.label_col and numeric_tokens(cell):
                    report["uncertain_cells"].append({"row": i, "column": j, "value": cell, "reason": reason})
            for j in emptied:
                report["uncertain_cells"].append({"row": i, "column": j, "value": "",
                                                  "reason": "a filled cell of the original is empty in the repair"})
    return report


def number_agreement(original_text: str, new_text: str) -> float:
    """
    Fraction of numbers in `new_text` that also occur in `original_text`.
    Used to accept a VLM table repair only if it re-arranges the numbers the
    PDF text layer already contains rather than inventing new ones.
    """
    new = numeric_tokens(new_text)
    if not new:
        return 0.0
    orig = set(numeric_tokens(original_text))
    orig |= {t.rstrip("0").rstrip(".") for t in orig if "." in t}
    hits = sum(1 for t in new if t in orig or (("." in t) and t.rstrip("0").rstrip(".") in orig))
    return hits / len(new)


# ── Multi-page table merging ─────────────────────────────────────
def _norm_row(cells: Iterable[TableCell]) -> tuple[str, ...]:
    return tuple(_clean(c.text).lower() for c in cells)


def _continuation_candidate(a: TableItem, b: TableItem, doc: DoclingDocument,
                            between: list) -> tuple[bool, int]:
    """
    Decide whether table `b` continues table `a` on the next page.
    Returns (is_continuation, header_rows_to_drop_from_b).
    """
    if not a.prov or not b.prov:
        return False, 0
    a_page, b_page = a.prov[-1].page_no, b.prov[0].page_no
    if b_page != a_page + 1:
        return False, 0

    # Nothing substantial may sit between the two fragments.
    for it in between:
        if isinstance(it, (TableItem, PictureItem)):
            return False, 0
        if isinstance(it, SectionHeaderItem):
            return False, 0
        if isinstance(it, TextItem):
            if it.label in (DocItemLabel.CAPTION, DocItemLabel.FOOTNOTE,
                            DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
                continue
            if len(_clean(it.text)) > 60 and not _CONTINUED.search(it.text):
                return False, 0

    b_caption = caption_of(b, doc)
    says_continued = bool(_CONTINUED.search(b_caption))
    if b_caption and not says_continued:
        return False, 0             # b is its own captioned table

    # Geometry: a should end in the lower part of its page, b start near the top.
    _, a_bb = _bbox_tl(a, doc, len(a.prov) - 1)
    _, b_bb = _bbox_tl(b, doc, 0)
    if a_bb is not None and b_bb is not None and not says_continued:
        a_h = doc.pages[a_page].size.height
        b_h = doc.pages[b_page].size.height
        if a_bb.b < 0.55 * a_h or b_bb.t > 0.45 * b_h:
            return False, 0

    ga, gb = a.data.grid, b.data.grid
    if not ga or not gb:
        return False, 0
    if abs(a.data.num_cols - b.data.num_cols) > 1 and not says_continued:
        return False, 0

    ha = _header_row_count(ga)
    a_head = [_norm_row(r) for r in ga[:ha]]
    drop = 0
    for r in gb[: max(ha, 1)]:
        if drop < len(a_head) and _norm_row(r) == a_head[drop]:
            drop += 1
        else:
            break
    if drop == 0 and _header_row_count(gb) > 0 and not says_continued:
        # b starts with a *different* header → a new table, not a continuation
        return False, 0
    if a.data.num_cols != b.data.num_cols and drop == 0:
        return False, 0
    return True, drop


def merge_multipage_tables(doc: DoclingDocument) -> list[dict]:
    """
    Merge table fragments split across consecutive pages into the first
    fragment (cells appended with row offsets, provenance concatenated,
    repeated header rows dropped), then delete the continuation items.
    Must run BEFORE any self_ref is stored: docling renumbers refs on delete.
    """
    merges: list[dict] = []
    items = [it for it, _ in doc.iterate_items()]
    to_delete: list[TableItem] = []
    anchor: Optional[TableItem] = None
    between: list = []

    for it in items:
        if isinstance(it, TableItem):
            if anchor is not None:
                ok, drop = _continuation_candidate(anchor, it, doc, between)
                if ok:
                    offset = anchor.data.num_rows - drop
                    for c in it.data.table_cells:
                        if c.start_row_offset_idx < drop:
                            continue
                        anchor.data.table_cells.append(c.model_copy(update={
                            "start_row_offset_idx": c.start_row_offset_idx + offset,
                            "end_row_offset_idx": c.end_row_offset_idx + offset,
                        }))
                    anchor.data.num_rows += it.data.num_rows - drop
                    anchor.data.num_cols = max(anchor.data.num_cols, it.data.num_cols)
                    anchor.prov.extend(it.prov)
                    merges.append({"into": anchor.self_ref, "from": it.self_ref,
                                   "pages": [p.page_no for p in anchor.prov],
                                   "dropped_header_rows": drop})
                    to_delete.append(it)
                    between = []
                    continue        # anchor stays — a table can span 3+ pages
            anchor, between = it, []
        elif anchor is not None:
            between.append(it)

    if to_delete:
        doc.delete_items(node_items=to_delete)
    return merges


_CAPTION_START = re.compile(r"^\s*table\s+[a-z]?\d+[a-z]?\s*[|:.\-\u2013\u2014]", re.IGNORECASE)
# "Table 6" alone on a line — journal layouts break the caption into short lines
_CAPTION_BARE = re.compile(r"^\s*table\s+[a-z]?\d+[a-z]?\s*$", re.IGNORECASE)
# Springer prints "Table 10 Comparison of Encoder Performance ..." with no separator: the label, then a
# capitalised title. A sentence about a table goes on in lower case ("Table 10 shows ...").
_CAPTION_TITLED = re.compile(r"^\s*(?i:table)\s+[A-Za-z]?\d+[a-z]?\s+[A-Z(]")
_TITLED_CHARS = 300       # longer, it is a paragraph that starts with a table's name
_FRAGMENT_CHARS = 80      # "Table 5 Performance on": a caption line cut off by a glued paragraph
_FIG_CAPTION_START = re.compile(r"^\s*(?:fig\.?|figure)\s*[a-z]?\d+[a-z]?\s*[|:.\-\u2013\u2014]", re.IGNORECASE)
_FIG_LABEL = re.compile(r"^\s*(?:fig\.?|figure)\s*[a-z]?\d+[a-z]?\b", re.IGNORECASE)
_CAPTION_TEXT_LABELS = (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.CAPTION)


def caption_of(item, doc: DoclingDocument) -> str:
    """Caption text of a table/picture. docling's caption_text() concatenates the
    caption items without a separator ("Table 6" + "Performance on" → "Table 6Performance on")."""
    parts = []
    for ref in getattr(item, "captions", None) or []:
        try:
            parts.append(_clean(ref.resolve(doc).text))
        except Exception:
            pass
    return " ".join(p for p in parts if p)


def _table_caption_items(order: list, i: int, pages: set[int], used: set[str]) -> list[TextItem]:
    """
    Caption paragraph(s) for the table at order[i]: "Table N |/:/." directly before
    (else after) it on the same page, or a bare "Table N" line followed by up to three
    short fragments ("Table 6" / "Performance on" / "F3 dataset", as Springer's layout
    comes out of the PDF). Pictures in between (journal logos) are skipped. Also:
    - Springer's "Table 10 Comparison of ..." (label and a capitalised title, no separator);
    - a caption that ends the page before a table that starts the next one (dual Table 5), when it
      is the item right before the table and Docling labelled it a caption;
    - a short cut-off caption line ("Table 5 Performance on") with one paragraph glued to its tail
      between it and the table (ensemble Table 5): the line alone is the caption.
    """
    def ok(it, prev_page: bool = False) -> bool:
        if not (isinstance(it, TextItem) and it.self_ref not in used and it.label in _CAPTION_TEXT_LABELS
                and bool(it.prov)):
            return False
        page = it.prov[0].page_no
        return page in pages or (prev_page and it.label == DocItemLabel.CAPTION and page + 1 in pages)

    def starts(text: str) -> bool:
        return bool(_CAPTION_START.match(text) or (_CAPTION_TITLED.match(text) and len(text) <= _TITLED_CHARS))

    tail: list[TextItem] = []
    for j in range(i - 1, max(-1, i - 7), -1):
        it = order[j]
        if isinstance(it, PictureItem):
            continue
        if not ok(it, prev_page=j == i - 1):
            break
        text = _clean(it.text)
        if starts(text) or (_CAPTION_BARE.match(text) and tail):
            return [it, *reversed(tail)]
        if len(text) > 100 and not tail and j - 1 >= 0 and ok(order[j - 1]):
            before = _clean(order[j - 1].text)
            if (_CAPTION_TITLED.match(before) and len(before) <= _FRAGMENT_CHARS
                    and not before.rstrip().endswith((".", ":", "|"))):
                return [order[j - 1]]
        if len(text) > 100 or len(tail) >= 3 or _FIG_LABEL.match(text):
            break
        tail.append(it)
    for j in range(i + 1, min(len(order), i + 3)):
        it = order[j]
        if isinstance(it, PictureItem):
            continue
        if ok(it) and starts(_clean(it.text)):
            return [it]
        break
    return []


def attach_orphan_captions(doc: DoclingDocument) -> list[dict]:
    """
    Docling sometimes leaves a caption unattached: a table's caption paragraph
    ("Table 4 | Edit distances for …") labelled as plain text, or a correctly
    labelled "Fig. 3 …" caption with no link to its picture. A caption-less table
    loses its label and the only statement of what its numbers measure
    (DeepSeek-OCR Table 4 was typed as "compression ratio" instead of edit
    distance); a caption-less figure is described without its caption.
    Re-attach captions found next to the item in reading order on the same page
    (tables: see _table_caption_items; figures: a "Fig. N" caption directly after,
    else before). Labels already used by another table are not attached twice.
    Idempotent; deletes nothing, so no self_ref changes.
    """
    used = caption_refs(doc)
    order = [it for it, _ in doc.iterate_items() if getattr(it, "prov", None)]
    pos = {it.self_ref: i for i, it in enumerate(order)}
    have = {m.group(1).lower() for t in doc.tables
            if (m := _TABLE_LABEL.match(caption_of(t, doc)))}
    fixes = []
    for table in doc.tables:
        if table.captions or table.self_ref not in pos:
            continue
        items = _table_caption_items(order, pos[table.self_ref], {p.page_no for p in table.prov}, used)
        if not items:
            continue
        label = _TABLE_LABEL.match(_clean(items[0].text)).group(1).lower()
        if label in have:
            continue
        for it in items:
            it.label = DocItemLabel.CAPTION
            table.captions.append(it.get_ref())
            used.add(it.self_ref)
        have.add(label)
        fixes.append({"table": table.self_ref, "caption": caption_of(table, doc)[:90]})

    for pic in doc.pictures:
        if pic.captions or pic.self_ref not in pos:
            continue
        i, pages = pos[pic.self_ref], {p.page_no for p in pic.prov}
        for j in (i + 1, i - 1):            # figure captions sit below figures
            if not 0 <= j < len(order):
                continue
            cand = order[j]
            if (not isinstance(cand, TextItem) or cand.self_ref in used or not cand.prov
                    or cand.prov[0].page_no not in pages):
                continue
            text = _clean(cand.text)
            if not ((cand.label == DocItemLabel.CAPTION and _FIG_LABEL.match(text))
                    or (cand.label in _CAPTION_TEXT_LABELS and _FIG_CAPTION_START.match(text))):
                continue
            cand.label = DocItemLabel.CAPTION
            pic.captions.append(cand.get_ref())
            used.add(cand.self_ref)
            fixes.append({"picture": pic.self_ref, "caption": text[:90]})
            break
    return fixes


def split_glued_captions(doc: DoclingDocument) -> list[dict]:
    """
    Split a figure/table caption back out of a paragraph docling merged across a page break.
    Without OCR, nothing sits between a paragraph that ends a page and a caption at the top
    of the next page, and docling joins them ("… we use pyecharts and matplotlib Figure 6 |
    For charts, …", DeepSeek-OCR p.8-9), so attach_orphan_captions cannot find the caption.
    Only a text item on two or more pages is split, and only where a later page's fragment
    (its prov charspan) starts with "Figure N |/:/." or "Table N |/:/.", never at an
    in-sentence mention. The caption becomes a TEXT item right after the paragraph.
    Run before attach_orphan_captions. Idempotent.
    """
    fixes = []
    for item in list(doc.texts):
        provs = item.prov or []
        if item.label not in (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH) or len({p.page_no for p in provs}) < 2:
            continue
        for k in range(1, len(provs)):
            start = provs[k].charspan[0]
            if provs[k].page_no == provs[k - 1].page_no or not 0 < start < len(item.text):
                continue
            tail = item.text[start:].strip()
            if not (_FIG_CAPTION_START.match(tail) or _CAPTION_START.match(tail)):
                continue
            head = item.text[:start].rstrip()
            cap_provs = [p.model_copy(update={"charspan": (p.charspan[0] - start, p.charspan[1] - start)})
                         for p in provs[k:]]
            item.text, item.orig, item.prov = head, head, provs[:k]
            new = doc.insert_text(sibling=item, label=DocItemLabel.TEXT, text=tail, prov=cap_provs[0])
            new.prov.extend(cap_provs[1:])
            fixes.append({"text": item.self_ref, "caption": tail[:90]})
            break
    return fixes


def table_mentions(view: TableView, text: str, limit: int = 4) -> list[str]:
    """Sentences outside the caption that cite the table ("As shown in Table 4, …")."""
    if not view.label:
        return []
    pat = re.compile(rf"\b{re.escape(view.label)}\b(?!\s*[|:])", re.IGNORECASE)
    out = []
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text):
        if pat.search(sent) and not _CAPTION_START.match(sent):
            out.append(_clean(sent)[:300])
            if len(out) >= limit:
                break
    return out


def table_home_sections(
    doc: DoclingDocument, sections: list[SectionInfo], item_section: dict[str, str]
) -> dict[str, str]:
    """
    Table ref → id of the section that discusses it, for tables Docling floated elsewhere.

    Docling files a table where it lands in reading order, often after the next heading
    (the ensemble paper's TGS Table 4 sat under "5.5 … SEAM dataset", so its IoUs were
    read as SEAM results). A table whose own section never cites it moves to the content
    section that cites it most (the earliest on a tie). A table cited where it is placed,
    or cited nowhere, stays put and is absent from the result.
    """
    by_id = {s.id: s for s in sections}
    pats: dict[str, re.Pattern[str]] = {}
    for t in doc.tables:
        label = build_table_view(t, doc).label  # also finds a caption TableFormer read into the grid
        if label:
            pats[t.self_ref] = re.compile(rf"\b{re.escape(label)}\b(?!\s*[|:])", re.IGNORECASE)
    if not pats:
        return {}
    cites: dict[str, dict[str, int]] = {ref: {} for ref in pats}
    for it, _ in doc.iterate_items():
        if not isinstance(it, TextItem) or it.label == DocItemLabel.SECTION_HEADER:
            continue
        # A table caption is not a citation. A figure caption can be: Docling sometimes
        # glues the following paragraph onto it (paper2video's ablation section).
        text = it.text or ""
        if _CAPTION_START.match(text) or (it.label == DocItemLabel.CAPTION and _TABLE_LABEL.match(text)):
            continue
        sid = item_section.get(it.self_ref, "sec_000")
        if by_id[sid].role in NON_CONTENT_ROLES:
            continue
        for ref, pat in pats.items():
            if pat.search(it.text or ""):
                cites[ref][sid] = cites[ref].get(sid, 0) + 1
    home: dict[str, str] = {}
    for ref, counts in cites.items():
        own = item_section.get(ref, "sec_000")
        if counts and own not in counts:
            home[ref] = max(counts, key=lambda sid: (counts[sid], -by_id[sid].order))
    return home


def remove_toc_tables(doc: DoclingDocument) -> int:
    toc = [t for t in doc.tables if build_table_view(t, doc).is_toc]
    if toc:
        doc.delete_items(node_items=toc)
    return len(toc)


# ═════════════════════════════════════════════
# 3. MARKDOWN RENDERING
# ═════════════════════════════════════════════
_DISPLAY_MATH = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_KV_TAG = re.compile(r"\[KV:[^\]]*\]")


def rerank_passage(text: str, section: str = "", max_chars: int = 1500) -> str:
    """
    The passage as the cross-encoder should see it: section path first (so "7 Conclusion"
    is visible to it), display LaTeX collapsed to "[equation]", capped in length.
    LaTeX tokenises into hundreds of word pieces that tell the reranker nothing, and
    rerank time grows with length: on a theory paper full-length LaTeX chunks took the
    summary stage to 21 min and outranked the prose Conclusion for "conclusion".
    """
    t = _KV_TAG.sub("", _DISPLAY_MATH.sub(" [equation] ", text or ""))
    t = re.sub(r"\s+", " ", t).strip()
    return (f"{section}: {t}" if section else t)[:max_chars]


def picture_description(pic: PictureItem) -> str:
    meta = getattr(pic, "meta", None)
    desc = getattr(meta, "description", None) if meta is not None else None
    return (getattr(desc, "text", "") or "").strip()


def caption_refs(doc: DoclingDocument) -> set[str]:
    refs: set[str] = set()
    for it in [*doc.tables, *doc.pictures]:
        for c in it.captions or []:
            refs.add(c.cref)
    return refs


def render_markdown(doc: DoclingDocument, table_views: dict[str, TableView],
                    pseudo_headings: set[str]) -> str:
    """
    Markdown export that (a) writes tables with composite headers instead of
    docling's single-header-row flattening, (b) demotes pseudo-headings to
    text, and (c) keeps v1's figure block format, which server.js parses:
        [RESULT_CHART]\\n<description>\\n\\n<!-- image -->
    """
    caps = caption_refs(doc)
    out: list[str] = []
    for it, _ in doc.iterate_items():
        ref = it.self_ref
        if ref in caps:
            continue
        if isinstance(it, SectionHeaderItem) or (
            isinstance(it, TextItem) and it.label == DocItemLabel.SECTION_HEADER
        ):
            if ref in pseudo_headings:
                out.append(it.text.strip())
            else:
                number, _, level = parse_heading(it.text, True)
                out.append("#" * min(6, (level or 1) + 1) + " " + it.text.strip())
        elif isinstance(it, TextItem) and it.label == DocItemLabel.TITLE:
            out.append("# " + it.text.strip())
        elif isinstance(it, FormulaItem) or (isinstance(it, TextItem) and it.label == DocItemLabel.FORMULA):
            if it.text.strip():
                out.append(f"$$\n{it.text.strip()}\n$$")
        elif isinstance(it, TableItem):
            view = table_views.get(ref) or build_table_view(it, doc)
            out.append(render_table_markdown(view))
        elif isinstance(it, PictureItem):
            desc = picture_description(it)
            cap = caption_of(it, doc)
            block = f"{desc}\n\n<!-- image -->" if desc else "<!-- image -->"
            if cap:
                block += f"\n{cap}"
            out.append(block)
        elif isinstance(it, TextItem):
            t = it.text.strip()
            if t:
                prefix = "- " if it.label == DocItemLabel.LIST_ITEM else ""
                out.append(prefix + t)
    return "\n\n".join(out) + "\n"


_CREDENTIAL_SHAPES = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_-]{20,}|Bearer\s+[0-9A-Za-z._-]{16,})"
)
_URL_PASS = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)")


def sanitize(text: object, limit: int = 300) -> str:
    """User-visible error text with common API key / password shapes redacted and truncated."""
    s = _URL_PASS.sub(r"\1[redacted]\3", _CREDENTIAL_SHAPES.sub("[redacted]", str(text or "")))
    return s if len(s) <= limit else s[:limit] + "…"
