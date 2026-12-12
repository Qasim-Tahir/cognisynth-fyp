"""
export_pptx.py — a PowerPoint deck built from the summary, figures and results tables.

Everything on the slides already exists after a pipeline run, so the export makes no
LLM call, costs no quota and takes about a second:

  title         <stem>.graph.json → title (kg_v2's detect_title)
  text slides   paper_summary.md (summarize_v2): At a Glance + one slide per field.
                The slide shows the first sentences as bullets; the full field
                answer goes into the speaker notes.
  figures       <stem>.figures.json (richy_v2 VLM types + captions) and the PNGs in
                pictures/<stem>/ (a saved run's pictures/): architecture / method diagrams after "Architecture",
                result charts after "Results". Uncaptioned sub-figures are skipped.
  results       results_table.py over <stem>.graph.json: one slide per source table,
                best values and the primary model's rows first.

Usage
    python export_pptx.py                                 # latest run → scratch/v2/<stem>.pptx
    python export_pptx.py --stem deepseek --summary paper_summary.md --output deck.pptx
    python export_pptx.py --out-dir outputs/run/artifacts --summary outputs/run/paper_summary.md

Design notes: docs/design/export_pptx.md.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from doc_utils import UNVERIFIED_MARK
from results_table import TEXT_GROUP, ResultRow, ResultTable, build_tables, find_graph_json, table_captions

_log = logging.getLogger("export_pptx")

OUT_DIR_DEFAULT = Path("scratch/v2")
SUMMARY_DEFAULT = Path("paper_summary.md")
DEBUG_CANDIDATES = (Path("summary_debug_v2.json"), Path("summary_debug.json"))

# Field order on the slides. Abstract is left out: "At a Glance" already says it.
FIELD_SLIDES = (
    "problem",
    "approach",
    "architecture",
    "training",
    "evaluation",
    "results",
    "comparisons",
    "contributions",
    "implications",
    "conclusion",
)
GLANCE_KEYS = ("Core Claim", "Key Method", "Best Result", "Why It Matters")
FIGURES_AFTER = {"architecture": ("ARCHITECTURE_DIAGRAM", "METHODOLOGY_FIGURE"), "results": ("RESULT_CHART",)}
MAX_FIGURES_PER_FIELD = 2
MAX_BULLETS = 5
BULLET_BUDGET = 850  # characters of bullet text per slide (the rest is in the notes)
MAX_BULLET_CHARS = 320
TABLE_ROWS_PER_SLIDE = 12
CELL_CHARS = 60

# 16:9, in EMU (914400 per inch)
SLIDE_W, SLIDE_H = 12_192_000, 6_858_000
MARGIN = 457_200
ACCENT = (0x00, 0x7A, 0x99)  # darker shade of the app's #00d2ff, readable on white
INK = (0x1F, 0x23, 0x2B)
MUTED = (0x6B, 0x72, 0x80)

_SP = r"[\s\u200b\u202f\u00a0]*"  # gpt-oss puts zero-width / narrow spaces inside markers
_ID = rf"{_SP}(?:Ref:{_SP})?(?:[EGC]\d+|chunk_\d+)"
_BRACKETED = rf"\[{_ID}(?:{_SP}[,;]{_ID})*{_SP}\]"  # [E1], [E1, E2], [Ref: chunk_00012]
_PARENS = rf"\({_SP}[EG]\d+(?:{_SP}[,;]{_SP}[EG]\d+)*{_SP}\)"  # (E1)
_CITE = re.compile(rf"{_SP}(?:{_BRACKETED}|{_PARENS}|【[^】]*】)")
_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|vs|Fig|Figs|Eq|Eqs|Sec|approx|resp|cf)\.", re.I)


# ─────────────────────────────────────────────
# INPUTS
# ─────────────────────────────────────────────
@dataclass
class Figure:
    ref: str
    kind: str
    caption: str
    page: int | None
    image: Path


@dataclass
class DeckInputs:
    title: str
    glance: dict[str, str]
    fields: dict[str, str]
    figures: list[Figure]
    tables: list[ResultTable]
    primary_model: str = ""


def strip_citations(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _CITE.sub("", text)).strip()


def parse_summary(markdown: str) -> tuple[dict[str, str], dict[str, str]]:
    """paper_summary.md → (At a Glance items, field name → answer). Handles both layouts
    summarize_v2 writes (### fields under "Field-by-Field Breakdown", or ## fields with --no-synth)."""
    glance: dict[str, str] = {}
    for key in GLANCE_KEYS:
        m = re.search(rf"\*\*{re.escape(key)}:?\*\*:?\s*(.+)", markdown)
        if m:
            glance[key] = strip_citations(m.group(1))
    fields: dict[str, str] = {}
    for m in re.finditer(r"^#{2,3}\s+(.+?)\s*\n(.*?)(?=^#{1,3}\s|\Z)", markdown, re.M | re.S):
        name = m.group(1).strip().lower()
        body = strip_citations(m.group(2)).strip()
        if name in ("at a glance", "field-by-field breakdown", "paper summary") or not body:
            continue
        fields[name] = re.sub(r"\s*\n\s*", " ", body)
    return glance, fields


def split_sentences(text: str) -> list[str]:
    protected = _ABBREV.sub(lambda m: m.group(0).replace(".", "․"), text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", protected)
    return [p.replace("․", ".").strip() for p in parts if p.strip()]


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for m in re.finditer(re.escape(UNVERIFIED_MARK.strip()), text):
        if m.start() < limit < m.end():  # never cut inside a marker: drop it and the number before it
            cut = text[: m.start()].rstrip()
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"


def bullets_for(text: str) -> list[str]:
    """Whole sentences, in order, until the slide's character budget is spent. Only a single
    sentence longer than MAX_BULLET_CHARS is cut, so most bullets read as complete statements."""
    out: list[str] = []
    used = 0
    for sent in split_sentences(text):
        sent = shorten(sent, MAX_BULLET_CHARS)
        if out and (used + len(sent) > BULLET_BUDGET or len(out) >= MAX_BULLETS):
            break
        out.append(sent)
        used += len(sent)
    return out


_FIG_LABEL = re.compile(r"^\s*(Figure|Fig\.?)\s*(\d+[a-z]?)", re.I)


def figure_label(caption: str) -> str:
    m = _FIG_LABEL.match(caption)
    return f"Figure {m.group(2)}" if m else ""


def load_figures(out_dir: Path, stem: str) -> list[Figure]:
    path = out_dir / f"{stem}.figures.json"
    pics = out_dir / "pictures" / stem
    if not pics.exists():
        pics = out_dir / "pictures"  # a saved run (scratch/v2/runs/<id>) keeps its pictures directly here
    if not path.exists() or not pics.exists():
        return []
    figures = []
    for ref, rec in json.loads(path.read_text(encoding="utf-8")).items():
        caption = (rec.get("caption") or "").strip()
        if rec.get("skipped") or rec.get("duplicate_of") or not caption:
            continue
        files = sorted(pics.glob(f"pic_*_{ref.replace('/', '_')}.png"))
        if not files:
            continue
        pages = rec.get("pages") or []
        figures.append(
            Figure(ref=ref, kind=rec.get("type", ""), caption=caption, page=pages[0] if pages else None, image=files[0])
        )
    return figures


def load_inputs(stem: str | None, out_dir: Path, summary_path: Path, debug_path: Path | None = None) -> DeckInputs:
    graph_path = find_graph_json(stem, out_dir)
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    stem = graph.get("stem") or graph_path.name.removesuffix(".graph.json")
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found — run summarize_v2.py first")
    glance, fields = parse_summary(summary_path.read_text(encoding="utf-8"))

    tables = build_tables(graph, table_captions(graph_path, stem))

    primary = ""
    for cand in [debug_path] if debug_path else list(DEBUG_CANDIDATES):
        if cand and cand.exists():
            with contextlib.suppress(json.JSONDecodeError, OSError):
                primary = json.loads(cand.read_text(encoding="utf-8")).get("primary_model", "") or ""
            break
    return DeckInputs(
        title=graph.get("title") or stem,
        glance=glance,
        fields=fields,
        figures=load_figures(graph_path.parent, stem),
        tables=tables,
        primary_model=primary,
    )


def slide_rows(table: ResultTable, primary: str) -> list[ResultRow]:
    """Best values and the primary model's rows first, then the rest, in the table's order."""

    def first(r: ResultRow) -> bool:
        return r.best or (bool(primary) and r.model.lower() == primary.lower())

    return [r for r in table.rows if first(r)] + [r for r in table.rows if not first(r)]


# ─────────────────────────────────────────────
# SLIDES
# ─────────────────────────────────────────────
class Deck:
    """Thin layer over python-pptx: blank 16:9 slides with our own text boxes, so the deck
    looks the same whatever default template python-pptx ships."""

    def __init__(self) -> None:
        from pptx import Presentation
        from pptx.util import Emu

        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Emu(SLIDE_W), Emu(SLIDE_H)
        self.blank = self.prs.slide_layouts[6]

    # ── primitives ──
    def _rgb(self, c: tuple[int, int, int]):
        from pptx.dml.color import RGBColor

        return RGBColor(*c)

    def _text(
        self,
        slide,
        x: int,
        y: int,
        w: int,
        h: int,
        paragraphs: list[str],
        size: int,
        color=INK,
        bold: bool = False,
        bullets: bool = False,
    ):
        from pptx.util import Emu, Pt

        box = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
        tf = box.text_frame
        tf.word_wrap = True
        for i, text in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = ("•  " if bullets else "") + text
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = self._rgb(color)
            if bullets:
                p.space_after = Pt(10)
        return box

    def _header(self, slide, title: str, kicker: str = "") -> None:
        from pptx.util import Emu

        bar = slide.shapes.add_shape(1, Emu(0), Emu(0), Emu(SLIDE_W), Emu(91_440))  # 1 = rectangle
        bar.fill.solid()
        bar.fill.fore_color.rgb = self._rgb(ACCENT)
        bar.line.fill.background()
        if kicker:
            self._text(slide, MARGIN, 228_600, SLIDE_W - 2 * MARGIN, 300_000, [kicker.upper()], 12, ACCENT, True)
        self._text(slide, MARGIN, 457_200, SLIDE_W - 2 * MARGIN, 700_000, [title], 30, INK, True)

    def _footer(self, slide, text: str) -> None:
        self._text(slide, MARGIN, SLIDE_H - 420_000, SLIDE_W - 2 * MARGIN, 300_000, [text], 10, MUTED)

    def _notes(self, slide, text: str) -> None:
        if text:
            slide.notes_slide.notes_text_frame.text = text

    # ── slide types ──
    def title_slide(self, title: str, subtitle: str) -> None:
        s = self.prs.slides.add_slide(self.blank)
        self._header(s, "")
        self._text(s, MARGIN, 2_100_000, SLIDE_W - 2 * MARGIN, 1_500_000, [title], 40, INK, True)
        self._text(s, MARGIN, 3_800_000, SLIDE_W - 2 * MARGIN, 900_000, [subtitle], 16, MUTED)

    def text_slide(self, title: str, bullets: list[str], notes: str = "", kicker: str = "", footer: str = "") -> None:
        s = self.prs.slides.add_slide(self.blank)
        self._header(s, title, kicker)
        total = sum(len(b) for b in bullets)
        size = 22 if total <= 650 else 20 if total <= 850 else 18
        self._text(s, MARGIN, 1_350_000, SLIDE_W - 2 * MARGIN, SLIDE_H - 2_000_000, bullets, size, bullets=True)
        if footer:
            self._footer(s, footer)
        self._notes(s, notes)

    def figure_slide(self, title: str, fig: Figure, paper: str, kicker: str = "Figure") -> None:
        from PIL import Image
        from pptx.util import Emu

        s = self.prs.slides.add_slide(self.blank)
        self._header(s, title, kicker)
        box_w, box_h = SLIDE_W - 2 * MARGIN, SLIDE_H - 1_350_000 - 1_250_000
        with Image.open(fig.image) as im:
            w, h = im.size
        scale = min(box_w / w, box_h / h)
        pw, ph = int(w * scale), int(h * scale)
        s.shapes.add_picture(str(fig.image), Emu((SLIDE_W - pw) // 2), Emu(1_300_000), Emu(pw), Emu(ph))
        self._text(
            s, MARGIN, 1_300_000 + ph + 80_000, SLIDE_W - 2 * MARGIN, 700_000, [shorten(fig.caption, 300)], 13, MUTED
        )
        where = f", p. {fig.page}" if fig.page else ""
        self._footer(
            s, f"Figure reproduced from “{shorten(paper, 90)}”{where}. Check the paper's licence before sharing."
        )
        self._notes(s, fig.caption)

    def table_slide(self, table: ResultTable, rows: list[ResultRow]) -> None:
        from pptx.util import Emu, Pt

        s = self.prs.slides.add_slide(self.blank)
        pages = f" (p. {', '.join(map(str, table.pages))})" if table.pages else ""
        self._header(s, f"{table.name}{pages}", "Reported results")
        shown = rows[:TABLE_ROWS_PER_SLIDE]
        cols = ("Model", "Metric", "Dataset", "Setting", "Value")
        widths = (0.24, 0.16, 0.2, 0.28, 0.12)
        top = 1_300_000
        height = min(SLIDE_H - top - 1_000_000, 330_000 * (len(shown) + 1))
        shape = s.shapes.add_table(
            len(shown) + 1, len(cols), Emu(MARGIN), Emu(top), Emu(SLIDE_W - 2 * MARGIN), Emu(height)
        )
        grid = shape.table
        for j, frac in enumerate(widths):
            grid.columns[j].width = Emu(int((SLIDE_W - 2 * MARGIN) * frac))
        for j, name in enumerate(cols):
            cell = grid.cell(0, j)
            cell.text = name
            cell.text_frame.paragraphs[0].font.size = Pt(12)
            cell.text_frame.paragraphs[0].font.bold = True
        for i, r in enumerate(shown, 1):
            for j, val in enumerate((r.model, r.metric, r.dataset, r.setting, r.value)):
                cell = grid.cell(i, j)
                cell.text = shorten(val or "—", CELL_CHARS)
                para = cell.text_frame.paragraphs[0]
                para.font.size = Pt(11)
                if j == 4 and r.best:
                    para.font.bold = True
                    para.font.color.rgb = self._rgb(ACCENT)
        more = f"Showing {len(shown)} of {len(rows)} rows, best values first. " if len(rows) > len(shown) else ""
        self._footer(
            s,
            f"{more}Bold = best value among models on the same metric, dataset and setting. "
            "Values copied from the paper's table; full table: Results page → CSV / LaTeX.",
        )
        self._notes(s, table.caption)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))


_OWN_FIGURE_WORDS = ("architecture", "overview", "framework", "pipeline", "our ", "proposed")


def _about_this_paper(fig: Figure, inputs: DeckInputs) -> bool:
    """Captions that describe the paper's own system ("The architecture of DeepSeek-OCR"),
    so they go before figures of prior work ("Typical vision encoders in popular VLMs")."""
    caption = fig.caption.lower()
    names = [n.lower() for n in (inputs.primary_model, inputs.title.split(":")[0]) if n and len(n) < 40]
    return any(n in caption for n in names) or any(w in caption for w in _OWN_FIGURE_WORDS)


def build_deck(inputs: DeckInputs) -> Deck:
    deck = Deck()
    deck.title_slide(
        inputs.title,
        f"Summary deck generated by CogniSynth from the paper's text, tables and figures · {date.today():%d %B %Y}",
    )
    if inputs.glance:
        deck.text_slide(
            "At a glance",
            [f"{k}: {v}" for k, v in inputs.glance.items()],
            notes="\n\n".join(f"{k}: {v}" for k, v in inputs.glance.items()),
            kicker="Overview",
        )

    used: set[str] = set()
    for name in FIELD_SLIDES:
        text = inputs.fields.get(name, "")
        if text and not text.startswith(("Error:", "Insufficient context")):
            deck.text_slide(
                name.capitalize(),
                bullets_for(text),
                notes=text,
                kicker="Summary",
                footer="Full answer in the speaker notes.",
            )
        kinds = FIGURES_AFTER.get(name, ())
        picks = [f for f in inputs.figures if f.kind in kinds and f.ref not in used]
        picks.sort(key=lambda f: (kinds.index(f.kind), not _about_this_paper(f, inputs)))  # stable: page order
        for fig in picks[:MAX_FIGURES_PER_FIELD]:
            used.add(fig.ref)
            deck.figure_slide(
                figure_label(fig.caption) or name.capitalize(), fig, inputs.title, kicker=f"{name} · figure"
            )
        if name == "results":
            for table in inputs.tables:
                if table.name != TEXT_GROUP and table.rows:
                    deck.table_slide(table, slide_rows(table, inputs.primary_model))

    flagged = any(UNVERIFIED_MARK.strip() in t for t in (*inputs.glance.values(), *inputs.fields.values()))
    deck.text_slide(
        "About this deck",
        [
            "Generated without a language model: the text is the pipeline's grounded summary, the tables come "
            "from the knowledge graph's SCORED_ON edges, and the figures are the paper's own.",
            "Every number in the summary was checked against the paper's text and table rows."
            + (
                f" A number followed by {UNVERIFIED_MARK.strip()} failed that check even after a rewrite: "
                "verify it in the paper before presenting it."
                if flagged
                else ""
            ),
            "Speaker notes hold the full answer for each field and the full figure and table captions.",
            "Figures belong to the paper's authors. Check the paper's licence before publishing these slides.",
        ],
        kicker="Provenance",
    )
    return deck


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description="Export a PowerPoint deck from a CogniSynth run")
    ap.add_argument("--stem", default=None, help="paper stem (default: the latest kg_v2 build)")
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT), help="where <stem>.graph.json etc. live")
    ap.add_argument("--summary", default=str(SUMMARY_DEFAULT))
    ap.add_argument("--summary-debug", default=None, help="summary_debug JSON (for the primary model)")
    ap.add_argument("--output", default=None, help="default: <out-dir>/<stem>.pptx")
    ap.add_argument("--plan", type=Path, help="saved grounded plan/evidence package; bypass legacy inputs")
    ap.add_argument(
        "--artifact-dir", type=Path, default=Path("scratch/v2/presentations"), help="parent of versioned plan exports"
    )
    ap.add_argument("--allow-legacy", action="store_true", help="explicitly permit an unbound historical plan")
    args = ap.parse_args()

    if args.plan:
        if args.output:
            ap.error("--plan exports a complete version directory; use --artifact-dir instead of --output")
        from presentation_render import export_plan

        version = export_plan(args.plan, args.artifact_dir, allow_legacy=args.allow_legacy)
        print(version / "deck.pptx")
        return

    out_dir = Path(args.out_dir)
    inputs = load_inputs(
        args.stem, out_dir, Path(args.summary), Path(args.summary_debug) if args.summary_debug else None
    )
    stem = args.stem or find_graph_json(None, out_dir).name.removesuffix(".graph.json")
    output = Path(args.output) if args.output else out_dir / f"{stem}.pptx"
    deck = build_deck(inputs)
    deck.save(output)
    print(f"✅ {len(deck.prs.slides)} slides → {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as e:
        sys.exit(f"❌ {e}")
