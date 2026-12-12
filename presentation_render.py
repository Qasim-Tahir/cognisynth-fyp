"""Editable, offline rendering of saved presentation plans (FYP-61)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
import textwrap
import time
from collections import Counter
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from pydantic import Field

import progress
from presentation_context import metric_label
from presentation_evidence import Schema, claim_notes
from presentation_plan import PROFILE_BOUNDS, PlanPackage, SlidePlan, load_plan, sentence_spans
from presentation_validate import ValidationIssue, validate_plan

_log = logging.getLogger("presentation_render")
RENDERER_VERSION = "controlled-v3"
NOTES_WORD_LIMIT = 120
BODY_PT = 20
TABLE_PT = 18
CAPTION_PT = 14
FONT = "Arial"
WIDTH, HEIGHT = 13.333333, 7.5
INK, MUTED, ACCENT = "1F232B", "4E5867", "007A99"
COL_NAMES = ("Model", "Metric", "Dataset", "Setting", "Value")
COL_KEYS = ("model", "metric", "dataset", "setting", "value")
COL_WIDTHS = (2.8, 1.8, 2.2, 3.333333, 2.2)
TABLE_TOP, TABLE_SPACE = 1.7, 4.95


class FigureGeometry(Schema):
    source_width_px: int
    source_height_px: int
    rendered_width_in: float
    rendered_height_in: float
    layout: str


class RenderedSlide(Schema):
    number: int
    plan_slide_id: str
    section: str
    layout: str
    result_row_ids: list[str] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    notes_only: list[str] = Field(default_factory=list)
    figure_geometry: dict[str, FigureGeometry] = Field(default_factory=dict)


class RenderReport(Schema):
    schema_version: int = 1
    renderer_version: str = RENDERER_VERSION
    notes_style: str = "archive-audit"
    renderer_sha256: str
    content_id: str
    evidence_sha256: str
    run_id: str | None
    paper_sha256: str | None
    provenance: str
    valid: bool = True
    slides: list[RenderedSlide] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    expected_appendix_rows: int
    rendered_appendix_rows: int = 0
    core_slides: int = 0
    appendix_slides: int = 0
    body_min_pt: int = TABLE_PT
    font: str = FONT
    timings: dict[str, float] = Field(default_factory=dict)
    limitation: str = (
        "Checks plan traceability and appendix coverage. Text fit uses conservative estimates; "
        "rendered visual QA and scientific/numeric verification are separate checks."
    )


def _lines(text: str, width: float, size: int) -> int:
    # Reserve width for glyph variation and cell padding. Handle unbroken labels too.
    count = max(1, int((width * 72 - 16) / (size * 0.62)))
    return sum(max(1, len(textwrap.wrap(line, count))) for line in text.splitlines()) or 1


def _height(text: str, width: float, size: int) -> float:
    return _lines(text, width, size) * size * 1.45 / 72 + 0.15


def chart_context(results: list) -> str:
    """The experimental-conditions line drawn under a results chart."""
    first = results[0].row
    parts = (first.get("group", ""), first.get("metric", ""), first.get("dataset", ""), first.get("setting", ""))
    return " | ".join(str(part) for part in (*parts, results[0].table) if part)


def chart_context_fits(results: list, size: int = BODY_PT) -> bool:
    """Whether the chart's conditions line fits its 0.85 in box; the planner asks this before choosing a chart."""
    return _height(chart_context(results), WIDTH - 1, size) <= 0.85


class ControlledDeck:
    """Editable slides with brief presenter notes; complete evidence lives in saved files."""

    def __init__(self, package: PlanPackage, asset_root: Path) -> None:
        from pptx import Presentation
        from pptx.util import Inches

        self.package, self.asset_root = package, asset_root
        self.archive = any(s.section == "appendix" for s in package.plan.slides)
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
        self.blank = self.prs.slide_layouts[6]
        self.rows = {r.id: r for r in package.evidence.results}
        self.figures = {f.id: f for f in package.evidence.figures}
        self.row_labels = {r.id: f"R{i}" for i, r in enumerate(package.evidence.results, 1)}
        self.report = RenderReport(
            notes_style="archive-audit" if self.archive else "presenter-v2",
            body_min_pt=TABLE_PT if self.archive else BODY_PT,
            renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            content_id=package.plan.content_id,
            evidence_sha256=package.plan.evidence_sha256,
            run_id=package.plan.run_id,
            paper_sha256=package.plan.paper_sha256,
            provenance=package.plan.provenance,
            expected_appendix_rows=len(package.evidence.results) if self.archive else 0,
        )

    def _presenter_notes(self, planned: SlidePlan, record: RenderedSlide) -> str:
        """Select whole original sentences, without copying the planner's audit dump."""
        from export_pptx import strip_citations

        # Curated statements retain their source text in the saved plan. Do not revive
        # rejected claims or entire captions while preparing the presenter's copy.
        candidates = [
            self._display(s)
            for s in planned.statements
            if s.origin != "result" or s.reference_id in record.result_row_ids
        ]
        if not candidates:
            candidates = [self.figures[fid].caption for fid in record.figure_ids]
        if record.figure_ids:
            from presentation_plan import _figure_copy, _normal

            used = {_normal(self._display(statement)) for statement in planned.statements}
            extra = []
            for fid in record.figure_ids:
                extra.extend(
                    _figure_copy(
                        self.package.evidence, self.figures[fid], used, 2, allowed_source_ids=set(planned.source_ids)
                    )
                )
            candidates = [*(self._display(statement) for statement in extra), *candidates]
        # A retained scientific caption can carry the mechanism absent from a
        # short body excerpt. Keep a short caption intact to retain its named
        # subject before "It"; long captions use complete original sentences.
        from presentation_copy import clean_copy, scientific_sentence

        caption_points: list[str] = []
        for fid in record.figure_ids:
            caption = re.sub(r"^Figure\s+\d+\s*[|:.]\s*", "", self.figures[fid].caption, flags=re.I)
            caption = clean_copy(caption)
            pieces = [caption] if len(caption.split()) <= 50 else sentence_spans(caption)
            caption_points.extend(
                p
                for p in pieces
                if scientific_sentence(p)
                and re.search(
                    r"\b(?:is|are|consists|compris\w*|combines|uses|select\w*|bridges|integrat\w*|configur\w*)\b",
                    p,
                    re.I,
                )
            )
        candidates = [*caption_points, *candidates]
        points: list[str] = []
        seen: set[str] = set()
        words = 0
        for candidate in candidates:
            candidate = re.sub(r"^Figure\s+\d+\s*[|:.]\s*", "", candidate, flags=re.I)
            for sentence in [candidate] if candidate in caption_points else sentence_spans(candidate):
                text = " ".join(strip_citations(sentence).split())
                key = text.casefold()
                count = len(text.split())
                if (
                    re.match(r"^(?:the\s+)?(?:architecture|overview|pipeline|framework)\s+of\b", key)
                    and len(sentence_spans(text)) == 1
                ):
                    continue
                # Never cut a sentence or a numerical qualifier to meet the note budget.
                if (
                    not text
                    or key in seen
                    or "unverified" in key
                    or count > 50
                    or words + count > NOTES_WORD_LIMIT - 20
                ):
                    continue
                seen.add(key)
                points.append("- " + text)
                words += count
                if len(points) == 3:
                    break
            if len(points) == 3:
                break
        pages = {
            p
            for source in self.package.evidence.sources
            if source.id in planned.source_ids
            for location in source.locations
            for p in location.pages
        }
        pages.update(p for fid in record.figure_ids for p in self.figures[fid].pages)
        pages.update(
            p for rid in record.result_row_ids for location in self.rows[rid].locations for p in location.pages
        )
        if pages:
            labels = ", ".join(map(str, sorted(pages)[:8]))
            points.append("\nSource pages: " + labels + (" (and others)." if len(pages) > 8 else "."))
        return "\n".join(points)

    def _result_caveats(self, row_ids: list[str]) -> list[str]:
        caveats = []
        for rid in row_ids:
            result = self.rows[rid]
            values = list(dict.fromkeys(str(value) for value in result.row.get("values", [])))
            if len(values) > 1:
                caveats.append(
                    f"Source uncertainty: {result.row.get('model', '')}, reported values "
                    + " | ".join(values)
                    + f" ({result.table})."
                )
            context = (self.package.plan.result_context or {}).get(rid)
            if not context:
                continue
            for conflict in context.conflicts:
                caveat = (
                    f"Source discrepancy: {result.row.get('model', '')}, {conflict.selected_value} in {result.table}; "
                    f"{conflict.other_value} in prose. Unresolved."
                )
                if caveat not in caveats:
                    caveats.append(caveat)
        return caveats

    def _result_notes(self, planned: SlidePlan, row_ids: list[str]) -> str:
        lines = ["Read each value with its model, metric and recorded conditions."]
        for rid in row_ids:
            result = self.rows[rid]
            context = (self.package.plan.result_context or {}).get(rid)
            label = metric_label(result, context)
            row = result.row
            scope = "; ".join(str(row.get(key, "")) for key in ("dataset", "setting") if row.get(key))
            pages = sorted({page for loc in result.locations for page in loc.pages})
            source = result.table + (" p. " + ", ".join(map(str, pages)) if pages else "")
            if context and context.conflicts:
                self._warning("source_discrepancy", f"{rid}: saved table and prose disagree", planned)
            lines.append(
                f"- {row.get('model', '')}: {label} = {row.get('value', '')}"
                + (f"; {scope}" if scope else "")
                + f". Source: {source}."
            )
            if context and not context.unit and re.search(r"\b(?:cost|time|tokens?|duration)\b", label, re.I):
                self._warning("measurement_unit", f"{rid}: source measurement unit is missing or ambiguous", planned)
                lines.append(
                    "Source headers disagree on the unit; leave it unresolved."
                    if "ambiguous_source_units" in context.warnings
                    else "The source unit is not recorded; do not assume a currency or scale."
                )
        lines.extend(self._result_caveats(row_ids))
        # Keep the selected setup's complete facts when the short profile merges
        # them into a result table. Never overwrite them with setting/value pairs.
        for statement in planned.statements:
            if statement.origin != "result":
                line = "Setup: " + self._display(statement)
                if len(" ".join([*lines, line]).split()) <= NOTES_WORD_LIMIT:
                    lines.append(line)
                else:
                    self._warning(
                        "setup_in_saved_evidence", "Complete selected setup exceeds presenter-note budget", planned
                    )
        text = "\n".join(lines)
        if len(text.split()) > NOTES_WORD_LIMIT:
            raise ValueError("Selected result identities/caveats exceed readable presenter-note bounds")
        return text

    @staticmethod
    def _display(statement) -> str:
        """Use approved display copy while older saved plans retain their original text."""
        from presentation_copy import display_excerpt

        return display_excerpt(statement)

    def _warning(self, code: str, message: str, plan_slide: SlidePlan | None = None) -> None:
        issue = ValidationIssue(code=code, message=message, slide_id=plan_slide.id if plan_slide else None)
        if issue not in self.report.warnings:
            self.report.warnings.append(issue)

    def _text(
        self,
        slide,
        text: str,
        x: float,
        y: float,
        w: float,
        h: float,
        size: int,
        *,
        bold=False,
        color=INK,
        bullet=False,
    ):
        from pptx.dml.color import RGBColor
        from pptx.enum.text import MSO_AUTO_SIZE
        from pptx.oxml.xmlchemy import OxmlElement
        from pptx.util import Inches, Pt

        from export_pptx import strip_citations

        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = 0
        frame.margin_top = frame.margin_bottom = 0
        # Never let the office application reduce the body font to fit dense copy.
        frame.auto_size = MSO_AUTO_SIZE.NONE
        # A single paragraph preserves original newlines as soft breaks.
        frame.text = strip_citations(text)
        for p in frame.paragraphs:
            p.font.name, p.font.size, p.font.bold = FONT, Pt(size), bold
            p.font.color.rgb = RGBColor.from_string(color)
            p.line_spacing = 1.2
            if bullet:
                properties = p._p.get_or_add_pPr()
                properties.set("marL", str(Inches(0.22)))
                properties.set("indent", str(-Inches(0.22)))
                mark = OxmlElement("a:buChar")
                mark.set("char", "•")
                properties.append(mark)
        return box

    def _new(self, planned: SlidePlan, *, continuation=False, rows=None, figures=None, notes_only=None):
        slide = self.prs.slides.add_slide(self.blank)
        record = RenderedSlide(
            number=len(self.prs.slides),
            plan_slide_id=planned.id,
            section=planned.section,
            layout=planned.layout,
            result_row_ids=rows or [],
            figure_ids=figures or [],
            notes_only=notes_only or [],
        )
        self.report.slides.append(record)
        title = planned.title
        if planned.purpose == "appendix_figure":
            title = "Source figure"
        if continuation:
            title += " (continued)"
        title_size = 42 if planned.layout == "title" else 32
        title_height = 2.0 if planned.layout == "title" else 1.0
        if _height(title, WIDTH - 1, title_size) > title_height:
            self._warning(
                "title_in_notes" if self.archive else "title_in_saved_evidence",
                "Display title shortened; full title retained in " + ("notes" if self.archive else "plan.json"),
                planned,
            )
            record.notes_only.append("full_title")
            title = textwrap.shorten(title, width=85, placeholder="…")
        self._text(
            slide,
            title,
            0.5,
            1.9 if planned.layout == "title" else 0.4,
            WIDTH - 1,
            title_height + 0.05,
            title_size,
            bold=True,
        )
        self._text(
            slide,
            str(record.number),
            WIDTH - 1,
            7.0,
            0.5,
            0.3,
            12,
            color=MUTED,
        )
        if not self.archive:
            slide.notes_slide.notes_text_frame.text = (
                self._result_notes(planned, record.result_row_ids)
                if record.result_row_ids
                else self._presenter_notes(planned, record)
            )
            return slide, record
        notes = [
            f"Plan slide: {planned.id}\nPurpose: {planned.purpose}\nTitle: {planned.title}",
            f"Paper: {self.package.evidence.title}\nRun: {self.package.plan.run_id}\n"
            f"PDF SHA-256: {self.package.plan.paper_sha256}\nProvenance: {self.package.plan.provenance}",
            f"Takeaway (unchanged): {planned.takeaway}",
            planned.notes
            if rows is None
            else "Full plan notes retained in plan.json. Rendered rows below include complete evidence and locations.",
            "Selected excerpts (unchanged):\n"
            + "\n\n".join(
                s.text
                for s in planned.statements
                if rows is None or s.origin != "result" or s.reference_id in record.result_row_ids
            ),
        ]
        if rows is not None:
            notes.extend(
                claim_notes(self.package.evidence, c) for c in self.package.evidence.claims if c.id in planned.claim_ids
            )
            notes.extend(
                s.model_dump_json(indent=2) for s in self.package.evidence.sources if s.id in planned.source_ids
            )
        for rid in record.result_row_ids:
            result = self.rows[rid]
            notes.append(
                f"Rendered row {self.row_labels[rid]}: {rid}\n"
                + json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
            )
        slide.notes_slide.notes_text_frame.text = "\n\n".join(notes)
        return slide, record

    def _notes_only(self, slide, record: RenderedSlide, key: str, text: str, planned: SlidePlan) -> None:
        record.notes_only.append(key)
        self._warning(
            "detail_in_notes" if self.archive else "detail_in_saved_evidence",
            f"{key}: complete text retained in " + ("notes" if self.archive else "plan.json / evidence.json"),
            planned,
        )
        if self.archive:
            slide.notes_slide.notes_text_frame.text += f"\n\nNotes-only detail {key}:\n{text}"

    def _text_pages(self, planned: SlidePlan, texts: list[tuple[str, str]], *, continuation=False) -> None:
        slide, record = self._new(planned, continuation=continuation)
        y = 1.7
        if not texts:
            return
        for key, text in texts:
            height = _height(text, WIDTH - 1, BODY_PT)
            if height > TABLE_SPACE:
                self._notes_only(slide, record, key, text, planned)
                # Never substitute debugging text for the slide's scientific content.
                sentences = [s for s in sentence_spans(text) if _height(s, WIDTH - 1, BODY_PT) <= TABLE_SPACE]
                if not sentences:
                    continue
                text = sentences[0]
                height = _height(text, WIDTH - 1, BODY_PT)
            if y + height > 6.65 and planned.section == "core":
                self._notes_only(slide, record, key, text, planned)
                continue
            if y + height > 6.65:
                self._warning("content_split", "Crowded text split into continuation slides", planned)
                slide, record = self._new(planned, continuation=True)
                y = 1.7
            self._text(
                slide,
                text,
                0.5,
                y,
                WIDTH - 1,
                height,
                BODY_PT,
                bold=False,
                color=INK,
                bullet=not self.archive,
            )
            y += height + 0.2

    def _row_display(self, rid: str, planned: SlidePlan) -> tuple[list[str], float, list[str]]:
        result = self.rows[rid]
        values = [str(result.row.get(k) or "") for k in COL_KEYS]
        if planned.section == "appendix":
            values[0] = f"{self.row_labels[rid]}\n{values[0]}"
        if result.warnings:
            if "relative_value_requires_comparison_context" in result.warnings:
                notice = "relative value"
            elif any(w.startswith("multiple_values") for w in result.warnings):
                notice = "multiple values"
            else:
                notice = "unverified"
            values[4] += "\n" + notice
        notes_only = []
        for i, text in enumerate(values):
            if _height(text, COL_WIDTHS[i], TABLE_PT) > 2.1:
                if not self.archive:
                    raise ValueError(f"Selected result {COL_NAMES[i].lower()} exceeds readable table bounds")
                # Preserve every field and the complete row in notes; never silently ellipsize data.
                notes_only.append(f"{rid}:{COL_KEYS[i]}")
                values[i] = f"{self.row_labels[rid]} {COL_NAMES[i].lower()} in notes"
                self._warning("table_label_in_notes", f"{rid}: full {COL_KEYS[i]} retained in row notes", planned)
        return values, max(_height(t, w, TABLE_PT) for t, w in zip(values, COL_WIDTHS, strict=True)), notes_only

    def _core_table(self, planned: SlidePlan) -> None:
        """Present recorded configurations without repeating the shared experimental context."""
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt

        from results_core import parse_number

        row_ids = list(planned.result_row_ids)
        settings = {rid: [s.strip() for s in self.rows[rid].row["setting"].split(";") if s.strip()] for rid in row_ids}
        for rid in row_ids:
            if _height(self.rows[rid].row["setting"], WIDTH - 1, BODY_PT) > 2.0:
                raise ValueError("Selected result setting exceeds readable table bounds")
        common = {
            key: str(self.rows[row_ids[0]].row.get(key, ""))
            for key in COL_KEYS[:3]
            if len({str(self.rows[rid].row.get(key, "")) for rid in row_ids}) == 1
        }
        labels = {
            rid: metric_label(self.rows[rid], (self.package.plan.result_context or {}).get(rid)) for rid in row_ids
        }
        if len(set(labels.values())) == 1:
            common["metric"] = labels[row_ids[0]]
        else:
            common.pop("metric", None)
        shared = [part for part in settings[row_ids[0]] if all(part in settings[rid] for rid in row_ids)]
        modes = {
            rid: next((part for part in settings[rid] if re.match(r"Mode\s*=", part, re.I)), "") for rid in row_ids
        }
        has_mode = all(modes.values())
        if has_mode:
            shared = [part for part in shared if not re.match(r"Mode\s*=", part, re.I)]

        def order(rid):
            token = next((part.partition("=")[2] for part in settings[rid] if re.match(r"Tokens\s*=", part, re.I)), "")
            value = parse_number(token)
            return (value is None, value or 0, modes[rid], row_ids.index(rid))

        row_ids = sorted(row_ids, key=order)
        keys = [key for key in COL_KEYS[:3] if key not in common]
        groups = {str(self.rows[rid].row.get("group", "")) for rid in row_ids}
        if len(groups) > 1:
            keys.append("group")
        headers = [key.capitalize() for key in keys]
        if has_mode:
            headers.append("Mode")
        remaining = {
            rid: "; ".join(
                part for part in settings[rid] if part not in shared and (not has_mode or part != modes[rid])
            )
            for rid in row_ids
        }
        has_conditions = any(remaining.values())
        if has_conditions:
            headers.append("Recorded conditions")
        headers.append(common.get("metric") or "Value")
        values = []
        for rid in row_ids:
            row = self.rows[rid].row
            fields = [labels[rid] if key == "metric" else str(row.get(key, "")) for key in keys]
            if has_mode:
                fields.append(modes[rid].partition("=")[2].strip())
            if has_conditions:
                fields.append(remaining[rid])
            fields.append(str(row["value"]))
            values.append(fields)
        group = next(iter(groups)) if len(groups) == 1 else ""
        model = common.get("model", "")
        # A printed group can already contain the full model label, e.g. the
        # original end-to-end-model grouping. Preserve it without duplicating it.
        model_context = group if model and model in group else " · ".join(part for part in (model, group) if part)
        context = " · ".join(part for part in (model_context, common.get("dataset", "")) if part)
        scope = "; ".join(shared)
        directions = {self.rows[rid].row.get("higher_is_better", "") for rid in row_ids}
        direction = "Lower is better" if directions == {"no"} else "Higher is better" if directions == {"yes"} else ""
        measure = "; ".join(part for part in (common.get("metric", ""), scope, direction) if part)
        # The measure line may wrap to two lines; the table then starts lower and gets that much less room.
        measure_height = _height(measure, WIDTH - 1, BODY_PT)
        if _height(context, WIDTH - 1, BODY_PT) > 0.7 or measure_height > 1.0:
            raise ValueError("Selected result context exceeds readable table bounds")
        shift = max(0.0, measure_height - 0.65)
        weights = [2.2] * len(keys) + ([2.0] if has_mode else []) + ([5.5] if has_conditions else []) + [2.5]
        widths = [weight / sum(weights) * (WIDTH - 1) for weight in weights]
        heights = [max(0.65, max(_height(t, w, BODY_PT) for t, w in zip(headers, widths, strict=True)))]
        heights.extend(
            max(0.7, max(_height(t, w, BODY_PT) for t, w in zip(row, widths, strict=True))) for row in values
        )
        if sum(heights) > 3.65 - shift:
            raise ValueError("Selected result conditions exceed readable table bounds")
        slide, _ = self._new(planned, rows=row_ids)
        self._text(slide, context, 0.5, 1.45, WIDTH - 1, 0.5, BODY_PT, bold=True)
        self._text(slide, measure, 0.5, 2.0, WIDTH - 1, 0.65 + shift, BODY_PT)
        shape = slide.shapes.add_table(
            len(values) + 1, len(headers), Inches(0.5), Inches(2.8 + shift), Inches(WIDTH - 1), Inches(sum(heights))
        )
        grid = shape.table
        for column, width in zip(grid.columns, widths, strict=True):
            column.width = Inches(width)
        for i, cells in enumerate([headers, *values]):
            grid.rows[i].height = Inches(heights[i])
            for j, text in enumerate(cells):
                cell = grid.cell(i, j)
                cell.text = text
                cell.margin_left = cell.margin_right = Inches(0.1)
                cell.margin_top = cell.margin_bottom = Inches(0.07)
                cell.text_frame.word_wrap = True
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.font.name, paragraph.font.size, paragraph.font.bold = FONT, Pt(BODY_PT), i == 0
                    paragraph.font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else INK)
                if i == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor.from_string(ACCENT)
        sources = sorted({self.rows[rid].table for rid in row_ids if self.rows[rid].table})
        pages = sorted({page for rid in row_ids for location in self.rows[rid].locations for page in location.pages})
        attribution = "; ".join(
            part for part in (", ".join(sources), "p. " + ", ".join(map(str, pages)) if pages else "") if part
        )
        self._text(slide, attribution, 0.5, 6.65, WIDTH - 1, 0.3, 14, color=MUTED)
        caveats = self._result_caveats(row_ids)
        if caveats:
            text = " ".join(caveats)
            if sum(heights) > 3.1 - shift or _height(text, WIDTH - 1, 14) > 0.6:
                raise ValueError("Selected result caveats exceed readable table bounds")
            self._text(slide, text, 0.5, 6.0, WIDTH - 1, 0.6, 14, color=MUTED)
        for rid in row_ids:
            if self.rows[rid].warnings:
                self._warning("result_uncertainty", f"{rid}: source uncertainty retained in evidence.json", planned)

    def _table_pages(self, planned: SlidePlan) -> None:
        if not self.archive:
            self._core_table(planned)
            return
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt

        pages: list[list[tuple[str, list[str], float, list[str]]]] = [[]]
        used = 0.5
        for rid in planned.result_row_ids:
            values, height, notes_only = self._row_display(rid, planned)
            if pages[-1] and (used + height > TABLE_SPACE or len(pages[-1]) >= 6):
                pages.append([])
                used = 0.5
            pages[-1].append((rid, values, height, notes_only))
            used += height
        if len(pages) > 1:
            self._warning(
                "table_paginated", f"{len(planned.result_row_ids)} rows rendered on {len(pages)} pages", planned
            )
        overflow = []
        if planned.section == "core" and len(pages) > 1:
            overflow = [row for page in pages[1:] for row in page]
            pages = pages[:1]
        for i, page in enumerate(pages):
            slide, record = self._new(planned, continuation=i > 0, rows=[r[0] for r in page])
            groups = {self.rows[row[0]].row.get("group", "") for row in page}
            if len(groups) == 1 and next(iter(groups)):
                self._text(
                    slide,
                    "Recorded model group: " + str(next(iter(groups))),
                    0.5,
                    1.35,
                    WIDTH - 1,
                    0.3,
                    14,
                    color=MUTED,
                )
            heights = [0.5, *[r[2] for r in page]]
            shape = slide.shapes.add_table(
                len(page) + 1,
                len(COL_NAMES),
                Inches(0.5),
                Inches(TABLE_TOP),
                Inches(WIDTH - 1),
                Inches(sum(heights)),
            )
            grid = shape.table
            for j, width in enumerate(COL_WIDTHS):
                grid.columns[j].width = Inches(width)
            for row_number, values in enumerate([list(COL_NAMES), *[r[1] for r in page]]):
                grid.rows[row_number].height = Inches(heights[row_number])
                for j, value in enumerate(values):
                    cell = grid.cell(row_number, j)
                    cell.text = value
                    cell.margin_left = cell.margin_right = Inches(0.05)
                    cell.margin_top = cell.margin_bottom = Inches(0.04)
                    cell.text_frame.word_wrap = True
                    for p in cell.text_frame.paragraphs:
                        p.font.name, p.font.size, p.font.bold = FONT, Pt(TABLE_PT), row_number == 0
                        p.font.color.rgb = RGBColor.from_string("FFFFFF" if row_number == 0 else INK)
                    if row_number == 0:
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = RGBColor.from_string(ACCENT)
            for rid, _, _, keys in page:
                record.notes_only.extend(keys)
                row = self.rows[rid]
                if row.warnings or len(row.row.get("values", [])) > 1:
                    self._warning(
                        "result_uncertainty",
                        f"{rid}: full printed values and warnings retained in "
                        + ("notes" if self.archive else "evidence.json"),
                        planned,
                    )
            for rid, _, _, _ in overflow:
                self._notes_only(slide, record, rid, self.rows[rid].model_dump_json(indent=2), planned)
        extra = [(s.id, s.text) for s in planned.statements if s.origin != "result"]
        if extra:
            # Retain the planned core count when detail can fit beside the table or in notes.
            # The full original statements and their sources already belong to these notes.
            y = TABLE_TOP + sum(heights) + 0.25
            for key, text in extra:
                height = _height(text, WIDTH - 1, BODY_PT)
                if y + height > 6.65:
                    self._notes_only(slide, record, key, text, planned)
                else:
                    self._text(slide, text, 0.5, y, WIDTH - 1, height, BODY_PT)
                    y += height + 0.15

    def _core_figure(self, planned: SlidePlan) -> None:
        """Fit original figures to portrait or full-width regions without cropping.

        Image bytes stay untouched. Physical size does not imply new image detail.
        Scientific prose that cannot fit stays in the presenter's grounded notes.
        """
        from PIL import Image, UnidentifiedImageError
        from pptx.util import Inches

        for index, fid in enumerate(planned.figure_ids):
            figure = self.figures[fid]
            slide, record = self._new(planned, continuation=index > 0, figures=[fid])
            asset = self.package.assets.get(fid)
            portrait = False
            data = None
            if asset:
                data = (self.asset_root / asset.path).read_bytes()
                if hashlib.sha256(data).hexdigest() != asset.sha256:
                    raise ValueError("Image changed during rendering")
                try:
                    with Image.open(BytesIO(data)) as image:
                        source_width, source_height = image.size
                    portrait = source_width / source_height < 0.85
                    x, y, box_width, box_height = (0.65, 1.45, 4.9, 5.05) if portrait else (0.5, 1.45, WIDTH - 1, 4.7)
                    scale = min(box_width / source_width, box_height / source_height)
                    rendered_width, rendered_height = source_width * scale, source_height * scale
                    slide.shapes.add_picture(
                        BytesIO(data),
                        Inches(x + (box_width - rendered_width) / 2),
                        Inches(y + (box_height - rendered_height) / 2),
                        Inches(rendered_width),
                        Inches(rendered_height),
                    )
                    record.figure_geometry[fid] = FigureGeometry(
                        source_width_px=source_width,
                        source_height_px=source_height,
                        rendered_width_in=rendered_width,
                        rendered_height_in=rendered_height,
                        layout="portrait_with_side_copy" if portrait else "full_width",
                    )
                except (OSError, ValueError, UnidentifiedImageError):
                    data = None
            if not data:
                self._warning("unavailable_image", f"{fid}: original figure unavailable; attribution retained", planned)
                self._text(slide, "Original figure unavailable", 0.5, 2.5, WIDTH - 1, 1, BODY_PT)
            x, y, width = (5.9, 1.7, WIDTH - 6.5) if portrait else (0.65, 6.25, WIDTH - 1.3)
            for statement in planned.statements:
                text = self._display(statement)
                height = _height(text, width, BODY_PT)
                if y + height > 6.55:
                    self._notes_only(slide, record, statement.id, statement.text, planned)
                    continue
                self._text(slide, text, x, y, width, height, BODY_PT, bullet=True)
                y += height + 0.2
            number = re.search(r"\bFigure\s+\d+\b", figure.caption, re.I)
            label = number[0] if number else "Original figure; number not recorded"
            pages = "p. " + ", ".join(map(str, figure.pages)) if figure.pages else "page not recorded"
            prefix = (
                "Panel from the paper's original figure. "
                if "caption_covers_multiple_assets" in figure.warnings
                else ""
            )
            self._text(slide, prefix + label + "; " + pages, 0.5, 6.7, WIDTH - 1, 0.3, CAPTION_PT, color=MUTED)

    def _figure_pages(self, planned: SlidePlan) -> None:
        if not self.archive:
            self._core_figure(planned)
            return
        from PIL import Image, UnidentifiedImageError
        from pptx.util import Inches

        for i, fid in enumerate(planned.figure_ids):
            fig = self.figures[fid]
            slide, record = self._new(planned, continuation=i > 0, figures=[fid])
            side_text = bool(planned.statements) and self.archive
            image_x, image_w = (5.6, WIDTH - 6.1) if side_text else (0.5, WIDTH - 1)
            image_h = 3.6 if self.archive else 3.45
            asset = self.package.assets.get(fid)
            missing = asset is None
            if asset:
                path = self.asset_root / asset.path
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != asset.sha256:
                    raise ValueError("Image changed during rendering")
                try:
                    with Image.open(BytesIO(data)) as image:
                        w, h = image.size
                    scale = min(image_w / w, image_h / h)
                    pw, ph = w * scale, h * scale
                    slide.shapes.add_picture(
                        BytesIO(data),
                        Inches(image_x + (image_w - pw) / 2),
                        Inches((1.7 if self.archive else 1.45) + (image_h - ph) / 2),
                        Inches(pw),
                        Inches(ph),
                    )
                except (OSError, ValueError, UnidentifiedImageError) as exc:
                    missing = True
                    self._warning(
                        "unavailable_image", f"{fid}: cannot decode original image ({type(exc).__name__})", planned
                    )
            if missing:
                self._warning(
                    "unavailable_image", f"{fid}: original figure unavailable; caption and provenance retained", planned
                )
                self._text(slide, "Original figure unavailable", image_x, 2.5, image_w, 1, BODY_PT)
            caption = fig.caption
            if "caption_covers_multiple_assets" in fig.warnings:
                self._notes_only(slide, record, f"caption:{fid}", caption, planned)
                caption = "Panel from the paper's original figure."
            if _height(caption, image_w, CAPTION_PT) > 1.05:
                self._notes_only(slide, record, f"caption:{fid}", caption, planned)
                caption = next((s for s in sentence_spans(fig.caption) if _height(s, image_w, CAPTION_PT) <= 1.05), "")
            self._text(slide, caption, image_x, 5.5, image_w, 1.05, CAPTION_PT, color=MUTED)
            self._text(
                slide,
                "Source pages: " + (", ".join(map(str, fig.pages)) or "unavailable"),
                image_x,
                6.65,
                image_w,
                0.25,
                12,
                color=MUTED,
            )
            if side_text:
                y = 1.7
                for statement in sorted(planned.statements, key=lambda s: _height(s.text, 4.6, BODY_PT) > 4.9):
                    height = _height(statement.text, 4.6, BODY_PT)
                    if y + height > 6.6:
                        self._notes_only(slide, record, statement.id, statement.text, planned)
                        continue
                    self._text(slide, statement.text, 0.5, y, 4.6, height, BODY_PT)
                    y += height + 0.2

    def _chart_page(self, planned: SlidePlan) -> None:
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
        from pptx.util import Inches, Pt

        from presentation_numeric import chart_verdict
        from results_core import parse_number

        results = [self.rows[rid] for rid in planned.result_row_ids]
        chart_size = 18 if self.archive else BODY_PT
        ok, reasons = chart_verdict(results)
        if not ok:
            raise ValueError("Unsafe chart: " + "; ".join(reasons))
        slide, _ = self._new(planned, rows=planned.result_row_ids)
        first = results[0].row
        direction = "Higher is better" if first["higher_is_better"] == "yes" else "Lower is better"
        label = metric_label(results[0], (self.package.plan.result_context or {}).get(results[0].id))
        self._text(slide, f"{label}. {direction}.", 0.5, 1.5, WIDTH - 1, 0.5, chart_size)
        data = CategoryChartData()
        data.categories = [r.row["model"] for r in results]
        data.add_series(label, [parse_number(r.row["value"]) for r in results])
        chart = slide.shapes.add_chart(
            XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(2.1), Inches(WIDTH - 1.2), Inches(3.65), data
        ).chart
        chart.has_legend = False
        chart.font.name, chart.font.size = FONT, Pt(chart_size)
        chart.category_axis.tick_labels.font.size = Pt(chart_size)
        chart.value_axis.tick_labels.font.size = Pt(chart_size)
        chart.value_axis.minimum_scale = min(
            0.0, *(value for r in results if (value := parse_number(r.row["value"])) is not None)
        )
        plot = chart.plots[0]
        plot.has_data_labels = True
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        for point, result in zip(chart.series[0].points, results, strict=True):
            point.data_label.text_frame.text = str(result.row["value"])
            for paragraph in point.data_label.text_frame.paragraphs:
                paragraph.font.name, paragraph.font.size = FONT, Pt(chart_size)
        context = chart_context(results)
        if not chart_context_fits(results, chart_size):
            raise ValueError("Chart experimental labels exceed readable bounds; use table")
        caveats = self._result_caveats(planned.result_row_ids)
        if caveats and not self.archive:
            text = " ".join(caveats)
            if _height(context, WIDTH - 1, chart_size) > 0.6 or _height(text, WIDTH - 1, 14) > 0.6:
                raise ValueError("Chart source caveats exceed readable bounds; use table")
            self._text(slide, context, 0.5, 5.8, WIDTH - 1, 0.6, chart_size)
            self._text(slide, text, 0.5, 6.4, WIDTH - 1, 0.6, 14, color=MUTED)
        else:
            self._text(slide, context, 0.5, 5.95, WIDTH - 1, 0.85, chart_size)

    def build(self) -> RenderReport:
        """Render validated planned content and enforce exactly-once appendix row coverage."""
        validation = validate_plan(self.package.plan, self.package.evidence)
        if not validation.valid:
            raise ValueError("Cannot render invalid plan: " + "; ".join(i.message for i in validation.errors))
        if not self.package.plan.slides:
            raise ValueError("Cannot render an empty plan")
        # A hand-edited valid plan must still retain the complete results appendix.
        archive = any(s.section == "appendix" for s in self.package.plan.slides)
        expected = Counter(r.id for r in self.package.evidence.results) if archive else Counter()
        planned = Counter(rid for s in self.package.plan.slides if s.section == "appendix" for rid in s.result_row_ids)
        if planned != expected:
            raise ValueError("Results appendix must contain each evidence row exactly once")
        self.report.warnings.extend(validation.warnings)
        for done, slide in enumerate(self.package.plan.slides, 1):
            if slide.result_row_ids and slide.layout not in ("results_table", "results_chart"):
                raise ValueError("Result references require the results table layout")
            if slide.figure_ids and slide.layout != "figure_explanation":
                raise ValueError("Figure references require the figure explanation layout")
            if slide.layout == "results_chart":
                self._chart_page(slide)
            elif slide.layout == "results_table":
                self._table_pages(slide)
            elif slide.layout == "figure_explanation":
                self._figure_pages(slide)
            elif slide.layout == "title":
                s, _ = self._new(slide)
                self._text(
                    s,
                    self.package.plan.profile.capitalize() + " research presentation",
                    0.5,
                    4.2,
                    WIDTH - 1,
                    0.8,
                    BODY_PT,
                    color=MUTED,
                )
                citation = self.package.evidence.paper_citation
                if citation:
                    authors = ", ".join(citation.authors)
                    display_authors = authors if len(authors) <= 160 else (citation.authors[0] + " et al.")
                    label = " · ".join(
                        part for part in (display_authors, str(citation.year) if citation.year else "") if part
                    )
                    self._text(
                        s, label or "Author/year metadata not recorded", 0.5, 5.1, WIDTH - 1, 0.9, 18, color=MUTED
                    )
                    link = "https://doi.org/" + citation.doi if citation.doi else citation.url
                    if link:
                        box = self._text(s, "Source paper", 0.5, 6.15, WIDTH - 1, 0.4, 16, color=ACCENT)
                        box.text_frame.paragraphs[0].runs[0].hyperlink.address = link
                    s.notes_slide.notes_text_frame.text += (
                        "\nSource paper: "
                        + self.package.evidence.title
                        + ("\nAuthors: " + authors if authors else "")
                        + ("\nYear: " + str(citation.year) if citation.year else "")
                        + ("\nSource: " + link if link else "")
                    )
                else:
                    self._text(s, "Bibliographic metadata not recorded", 0.5, 5.1, WIDTH - 1, 0.55, 18, color=MUTED)
            else:
                self._text_pages(
                    slide, [(s.id, s.text if self.archive else self._display(s)) for s in slide.statements]
                )
            progress.step("Rendering presentation", done, len(self.package.plan.slides))
        actual = Counter(rid for s in self.report.slides if s.section == "appendix" for rid in s.result_row_ids)
        if actual != expected:
            raise ValueError("Rendered appendix row coverage mismatch")
        self.report.rendered_appendix_rows = sum(actual.values())
        self.report.core_slides = sum(s.section == "core" for s in self.report.slides)
        self.report.appendix_slides = len(self.report.slides) - self.report.core_slides
        if not archive and len(self.report.slides) > PROFILE_BOUNDS[self.package.plan.profile][1]:
            raise ValueError("Rendered presentation exceeds the selected profile's slide limit")
        if self.report.core_slides != sum(s.section == "core" for s in self.package.plan.slides):
            self._warning("core_slide_count_changed", "Layout pagination changed the planned core slide count")
        selected = {fid for s in self.package.plan.slides for fid in s.figure_ids}
        for figure in self.package.evidence.figures:
            if figure.id not in selected:
                self._warning(
                    "figure_not_selected", f"{figure.id}: figure is retained in evidence but absent from deck"
                )
        if self.report.warnings:
            progress.warning(f"Presentation has {len(self.report.warnings)} audit diagnostics; see validation.json.")
        return self.report


def render_plan(path: Path) -> tuple[ControlledDeck, RenderReport]:
    """Load a portable saved plan with strict identity/assets checks and render it offline."""
    package = load_plan(path)
    deck = ControlledDeck(package, path.parent)
    return deck, deck.build()


def export_plan(path: Path, output_dir: Path, *, allow_legacy=False) -> Path:
    """Publish a new version directory atomically with plan, evidence, deck and report hashes."""
    package = load_plan(path)
    if package.plan.provenance == "legacy-unbound" and not allow_legacy:
        raise ValueError("Legacy plan requires explicit --allow-legacy")
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    version = f"{package.plan.content_id[:16]}-{stamp}-{uuid4().hex[:8]}"
    temp = Path(tempfile.mkdtemp(prefix=".presentation-", dir=output_dir))
    try:
        copied = package.model_copy(deep=True)
        for asset in copied.assets.values():
            data = (path.parent / asset.path).read_bytes()
            if hashlib.sha256(data).hexdigest() != asset.sha256:
                raise ValueError("Image changed during export")
            asset.path = f"plan.assets/{asset.sha256}.png"
            dest = temp / asset.path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (temp / "plan.json").write_text(copied.model_dump_json(indent=2), encoding="utf-8")
        clock = time.perf_counter()
        deck, report = render_plan(temp / "plan.json")
        report.timings["layout_and_preflight_seconds"] = time.perf_counter() - clock
        clock = time.perf_counter()
        deck.prs.save(str(temp / "deck.pptx"))
        report.timings["pptx_save_seconds"] = time.perf_counter() - clock
        (temp / "evidence.json").write_text(copied.evidence.model_dump_json(indent=2), encoding="utf-8")
        (temp / "validation.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        artifacts = {
            p.relative_to(temp).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(temp.rglob("*"))
            if p.is_file()
        }
        manifest = {
            "schema_version": 1,
            "version": version,
            "renderer_version": RENDERER_VERSION,
            "renderer_sha256": report.renderer_sha256,
            "content_id": report.content_id,
            "run_id": report.run_id,
            "paper_sha256": report.paper_sha256,
            "evidence_sha256": report.evidence_sha256,
            "provenance": report.provenance,
            "created_at": datetime.now(UTC).isoformat(),
            "artifacts": artifacts,
        }
        (temp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        final = output_dir / version
        temp.rename(final)
        return final
    finally:
        if temp.exists():
            shutil.rmtree(temp)
