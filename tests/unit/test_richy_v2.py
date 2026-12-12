"""
richy_v2 (stage 1) post-conversion steps with the VLM stubbed and synthetic page images:
figure guards and context, description formatting, the server.js picture-file contract,
table-repair rejection paths, formula batching. No PDF is converted.
"""

from __future__ import annotations

import pytest
from docling_core.types.doc import DocItemLabel, ImageRef
from PIL import Image

import richy_v2 as rv
from llm_client import LLMUnavailable
from tests.fixtures.docs import H, make_doc, new_doc, prov
from tests.fixtures.fakes import StubLLM


def with_page_images(doc):
    for p in doc.pages.values():
        p.image = ImageRef.from_pil(Image.new("RGB", (600, int(H)), "white"), dpi=72)
    return doc


def picture_doc(size=(900, 500), caption: str | None = None, text_before: str | None = None):
    d = new_doc("pic")
    if text_before:
        d.add_text(label=DocItemLabel.TEXT, text=text_before, prov=prov(1, 10, 40))
    pic = d.add_picture(prov=prov(1, 50, 400))
    pic.image = ImageRef.from_pil(Image.new("RGB", size, "gray"), dpi=72)
    if caption:
        cap = d.add_text(label=DocItemLabel.CAPTION, text=caption, prov=prov(1, 401, 410))
        pic.captions.append(cap.get_ref())
    return d, pic


def fa(desc="FooNet beats Marker.", readable=True, ftype="RESULT_CHART", points=None):
    return rv.FigureAnalysis(image_readable=readable, figure_type=ftype, description=desc, data_points=points or [])


# ─────────────────────────────────────────────
# Guards and formatting
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("w", "h", "caption", "reason"),
    [
        (40, 400, True, "tiny"),
        (400, 40, True, "tiny"),
        (100, 100, True, "micro/line"),  # < 15 000 px²
        (1800, 200, True, "micro/line"),  # aspect ratio > 8
        (700, 150, False, "banner/logo"),  # wide, small, uncaptioned
        (700, 150, True, None),  # the same shape with a caption is a figure
        (900, 500, False, None),
    ],
)
def test_skip_reason(w, h, caption, reason):
    assert rv._skip_reason(Image.new("RGB", (w, h)), caption) == reason


def test_clean_description_strips_reward_hacking_artifacts():
    raw = "Good text.\nThe final answer is: 42\n## Step 1: think\n$\\boxed{42}$\n\n\n\nMore."
    assert rv._clean_description(raw) == "Good text.\n\nMore."


def test_format_data_points_keeps_only_numeric_values_and_sanitises_separators():
    pts = [
        rv.DataPoint(entity="Foo, Net", metric="acc=top1", dataset="", value="97.3%"),
        rv.DataPoint(entity="Bar", metric="acc", dataset="Fox", value="n/a"),
        rv.DataPoint(entity="Baz|x", metric="F1 [macro]", dataset="Fox", value="0.81"),
    ]
    readable, kv = rv._format_data_points(pts)
    assert readable == "Values shown: Foo, Net — acc=top1: 97.3%; Baz|x — F1 [macro] on Fox: 0.81."
    assert kv == "[KV: Foo  Net|acc top1=97.3%, Baz x|F1  macro|Fox=0.81]"
    assert rv._format_data_points([rv.DataPoint(entity="a", metric="b", dataset="", value="none")]) == ("", "")


def test_context_block_variants():
    assert rv._context_block({"caption": "", "mentions": [], "before": ""}) == "No caption or context available.\n"
    block = rv._context_block({"caption": "Figure 1: x", "mentions": ["see Figure 1"], "before": "ignored"})
    assert block == "Figure caption: Figure 1: x\nPaper text referring to this figure: …see Figure 1…\n"
    assert "Text just before the figure: …ctx" in rv._context_block({"caption": "", "mentions": [], "before": "ctx"})


def test_figure_context_collects_mentions_by_figure_number():
    d, pic = picture_doc(caption="Figure 3: Accuracy curve.", text_before="As Figure 3 shows, FooNet wins.")
    d.add_text(label=DocItemLabel.TEXT, text="Fig. 3 again, and Figure 4 elsewhere.", prov=prov(1, 500, 520))
    ctx = rv.FigureContext(d).for_picture(pic)
    assert ctx["caption"] == "Figure 3: Accuracy curve."
    assert len(ctx["mentions"]) == 2 and all("3" in m for m in ctx["mentions"])
    assert ctx["before"].endswith("FooNet wins.")


# ─────────────────────────────────────────────
# process_figures
# ─────────────────────────────────────────────
def test_figure_description_is_written_in_the_v1_markdown_format():
    d, pic = picture_doc(caption="Figure 1: Results.")
    llm = StubLLM({"FigureAnalysis": fa(points=[rv.DataPoint(entity="FooNet", metric="acc", dataset="", value="9")])})
    records, stats = rv.process_figures(d, llm, "Paper", None)
    assert stats["described"] == 1
    text = pic.meta.description.text
    assert text == "[RESULT_CHART]\nFooNet beats Marker.\nValues shown: FooNet — acc: 9.\n[KV: FooNet|acc=9]"
    assert pic.meta.description.created_by == "richy_v2:stub:model"
    rec = records[pic.self_ref]
    assert rec["caption"] == "Figure 1: Results." and rec["pages"] == [1] and rec["index"] == 0
    call = llm.calls[0]
    assert call["images"] == 1 and call["system"] == rv.FIGURE_SYSTEM and "Paper: Paper" in call["prompt"]


def test_small_images_are_guarded_without_a_vlm_call():
    d, pic = picture_doc(size=(30, 30))
    llm = StubLLM({})
    _, stats = rv.process_figures(d, llm, "t", None)
    assert stats["skipped_guard"] == 1 and llm.calls == []
    assert pic.meta.description.text.startswith("[OTHER]\nSmall decorative image")


def test_hallucination_retry_then_unreadable():
    d, pic = picture_doc()
    llm = StubLLM(
        {"FigureAnalysis": [fa("Based on the context provided, a chart."), fa("I can't see the image clearly.")]}
    )
    records, stats = rv.process_figures(d, llm, "t", None)
    assert len(llm.calls) == 2 and "ignore the context" in llm.calls[1]["prompt"]
    assert stats["hallucination_skips"] == 1 and records[pic.self_ref]["skipped"] == "unreadable/hallucination"


def test_unavailable_vlm_counts_a_failure_and_continues():
    d, _ = picture_doc()
    _, stats = rv.process_figures(d, StubLLM({"FigureAnalysis": LLMUnavailable("down")}), "t", None)
    assert stats["failed"] == 1 and stats["described"] == 0


def test_max_figures_and_missing_vlm_stop_descriptions():
    d, pic = picture_doc()
    for llm, cap in ((StubLLM({"FigureAnalysis": fa()}), 0), (None, None)):
        _, stats = rv.process_figures(d, llm, "t", cap)
        assert stats["described"] == 0
    assert pic.meta is None


# ─────────────────────────────────────────────
# Output files (server.js /api/figures contract)
# ─────────────────────────────────────────────
def test_save_pictures_uses_the_v1_file_names_server_js_parses(tmp_path):
    d, _ = picture_doc()
    d.add_picture(prov=prov(1, 500, 600))  # no image: numbered but not written
    n = rv.save_pictures(d, tmp_path / "pics")
    assert n == 2
    assert sorted(f.name for f in (tmp_path / "pics").iterdir()) == ["pic_1_#_pictures_0.png"]


def test_strip_page_images_drops_bitmaps():
    doc = with_page_images(make_doc())
    rv.strip_page_images(doc)
    assert all(p.image is None for p in doc.pages.values()) and all(t.image is None for t in doc.tables)


# ─────────────────────────────────────────────
# Table repair rejection paths
# ─────────────────────────────────────────────
def _flagged_table(doc):
    import doc_utils as du

    du.remove_toc_tables(doc)
    t = doc.tables[0]
    return t, du.build_table_view(t, doc)


def test_repair_without_images_or_vision_model_is_skipped():
    doc = make_doc()  # no page images → no crops
    t, view = _flagged_table(doc)
    out = rv.repair_table(t, view, doc, StubLLM({}))
    assert out["accepted"] is False and out["reason"] == "no table image / no vision model"
    doc = with_page_images(make_doc())
    t, view = _flagged_table(doc)
    out = rv.repair_table(t, view, doc, StubLLM({}, max_images=0))
    assert out["reason"] == "no table image / no vision model"


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (LLMUnavailable("all models failed"), "all models failed"),
        (rv.RepairedTable(readable=False, columns=[], rows=[]), "model reported unreadable / empty"),
    ],
)
def test_repair_failure_reasons(reply, reason):
    doc = with_page_images(make_doc())
    t, view = _flagged_table(doc)
    before = t.data
    out = rv.repair_table(t, view, doc, StubLLM({"RepairedTable": reply}))
    assert not out["accepted"] and reason in out["reason"] and t.data is before


def test_repair_that_drops_numbers_is_rejected_twice_with_feedback():
    doc = with_page_images(make_doc())
    t, view = _flagged_table(doc)
    thin = rv.RepairedTable(
        readable=True,
        columns=[rv.HeaderPath(path=["Model"]), rv.HeaderPath(path=["text"])],
        rows=[rv.RepairedRow(group="", cells=["FooNet", "0.054"])],
    )
    llm = StubLLM({"RepairedTable": thin})
    out = rv.repair_table(t, view, doc, llm)
    assert not out["accepted"] and out["reason"] == "numbers disagree with PDF text layer"
    assert len(llm.calls) == 2 and "YOUR PREVIOUS ANSWER WAS REJECTED" in llm.calls[1]["prompt"]
    assert out["numbers_after"] < 0.8 * out["numbers_before"]


def test_formula_batches_split_when_a_batch_fails():
    doc = with_page_images(make_doc())
    for i in range(4):
        doc.add_text(label=DocItemLabel.FORMULA, text="garbled", prov=prov(2, 520 + i * 40, 550 + i * 40))

    def batch(prompt, images):
        if len(images) > 2:
            raise LLMUnavailable("fell back to a 2-image model")
        return rv.FormulaBatch(formulas=[rv.FormulaLatex(index=i, latex=f"x_{i}") for i in range(len(images))])

    llm = StubLLM({"FormulaBatch": batch})
    rep = rv.process_formulas(doc, llm, batch_size=4)
    assert rep["transcribed"] == 4 and [c["images"] for c in llm.calls] == [4, 2, 2]
    assert [t.text for t in doc.texts if t.label == DocItemLabel.FORMULA] == ["x_0", "x_1", "x_0", "x_1"]


# ─────────────────────────────────────────────
# OCR only when a page has no text layer (FYP-46)
# ─────────────────────────────────────────────
@pytest.mark.parametrize("raw, mode", [(None, "auto"), ("", "auto"), (" ON ", "on"), ("off", "off")])
def test_ocr_mode_reads_richy_ocr(raw, mode):
    assert rv.ocr_mode({} if raw is None else {"RICHY_OCR": raw}) == mode


def test_ocr_mode_rejects_unknown_values():
    with pytest.raises(SystemExit, match="RICHY_OCR"):
        rv.ocr_mode({"RICHY_OCR": "sometimes"})


@pytest.mark.parametrize("missing, enabled", [([], False), ([3], True)])
def test_decide_ocr_auto_follows_the_text_layer(monkeypatch, tmp_path, missing, enabled):
    monkeypatch.setattr(rv, "pages_without_text", lambda path: missing)
    got = rv.decide_ocr(tmp_path / "p.pdf", "auto")
    assert got["enabled"] is enabled and got["mode"] == "auto"
    assert ("[3]" in got["reason"]) is enabled


def test_decide_ocr_forced_modes_skip_the_check(monkeypatch, tmp_path):
    def boom(path):
        raise AssertionError("text layer checked although the mode is forced")

    monkeypatch.setattr(rv, "pages_without_text", boom)
    assert rv.decide_ocr(tmp_path / "p.pdf", "on")["enabled"] is True
    assert rv.decide_ocr(tmp_path / "p.pdf", "off")["enabled"] is False


def test_decide_ocr_falls_back_to_ocr_when_the_pdf_cannot_be_read(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    got = rv.decide_ocr(tmp_path / "bad.pdf", "auto")
    assert got["enabled"] is True and "not checked" in got["reason"]


def test_pages_without_text_on_a_generated_pdf(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)  # blank page: no text layer
    pdf.save(str(tmp_path / "blank.pdf"))
    assert rv.pages_without_text(tmp_path / "blank.pdf") == [1]


# ─────────────────────────────────────────────
# OCR quality gate (FYP-46): auto mode converts again with OCR when a table came back without text
# ─────────────────────────────────────────────
def _with_table(cells):
    from tests.fixtures.docs import grid_table

    d = new_doc("gate")
    d.add_table(data=grid_table(cells), prov=prov(1, 10, 90))
    return d


def test_tables_without_text_finds_empty_tables_only():
    assert rv.tables_without_text(make_doc()) == []
    empty = _with_table([["", " "], ["", ""]])
    assert rv.tables_without_text(empty) == [empty.tables[0].self_ref]


@pytest.mark.parametrize(
    ("decision", "first_empty", "calls", "enabled"),
    [
        ({"mode": "auto", "enabled": False, "reason": "every page has a text layer"}, True, [False, True], True),
        ({"mode": "auto", "enabled": False, "reason": "every page has a text layer"}, False, [False], False),
        ({"mode": "off", "enabled": False, "reason": "RICHY_OCR=off"}, True, [False], False),  # forced: no retry
        ({"mode": "on", "enabled": True, "reason": "RICHY_OCR=on"}, True, [True], True),
    ],
)
def test_convert_document_retries_with_ocr_only_in_auto_mode(
    tmp_path, monkeypatch, decision, first_empty, calls, enabled
):
    import parse_cache

    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF fake")
    seen = []

    def fake_convert(path, ocr=True):
        seen.append(ocr)
        empty = first_empty and len(seen) == 1
        return _with_table([["", ""], ["", ""]] if empty else [["Model", "Acc"], ["A", "9.1"]])

    monkeypatch.setattr(rv, "convert_pdf", fake_convert)
    doc, _, ocr = rv.convert_document(pdf, decision, parse_cache.ConversionCache(tmp_path, "off"))
    assert seen == calls and ocr["enabled"] is enabled
    assert ocr.get("retried", False) is (len(calls) == 2)
    if len(calls) == 2:
        assert "1 table(s) without text with OCR off" in ocr["reason"] and rv.tables_without_text(doc) == []


# ── picture boxes ──
BOX = (100.0, 100.0, 300.0, 250.0)  # left, bottom, right, top


@pytest.mark.parametrize(
    ("objects", "expected"),
    [
        ([(98.0, 90.0, 303.0, 255.0)], (98.0, 90.0, 303.0, 255.0)),  # the figure goes on below the box
        ([(120.0, 110.0, 280.0, 240.0)], BOX),  # inside the box: nothing to add
        ([(0.0, 0.0, 600.0, 800.0)], BOX),  # a page background
        ([(100.0, 100.0, 520.0, 250.0)], BOX),  # one image holding two panels
        ([(100.0, 40.0, 300.0, 140.0)], BOX),  # a neighbour that only overlaps the box
        ([], BOX),
    ],
)
def test_widened_box(objects: list, expected: tuple) -> None:
    assert rv.widened_box(BOX, objects) == expected


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ((100.0, 80.0, 300.0, 95.0), (90.0, 95.0, 310.0, 260.0)),  # below: stop at its top
        ((100.0, 255.0, 300.0, 270.0), (90.0, 90.0, 310.0, 255.0)),  # above: stop at its bottom
        ((100.0, 80.0, 300.0, 103.0), (90.0, 100.0, 310.0, 260.0)),  # already touching: that side stays
        ((400.0, 80.0, 500.0, 95.0), (90.0, 90.0, 310.0, 260.0)),  # another column's caption
    ],
)
def test_widened_box_stops_at_a_caption(caption: tuple, expected: tuple) -> None:
    assert rv.widened_box(BOX, [(90.0, 90.0, 310.0, 260.0)], [caption]) == expected


def test_widen_pictures_does_not_crop_into_the_caption() -> None:
    d, pic = picture_doc(caption="Figure 1: Results.")
    with_page_images(d)
    old = pic.prov[0].bbox.to_bottom_left_origin(H)
    rv.widen_pictures(d, lambda page_no: [(old.l, old.b - 20, old.r, old.t)])
    assert pic.prov[0].bbox.to_bottom_left_origin(H).b == pytest.approx(old.b - 1)  # the caption starts 1 pt below


def test_widen_pictures_crops_the_whole_figure_again() -> None:
    d, pic = picture_doc()
    with_page_images(d)
    old = pic.prov[0].bbox.to_bottom_left_origin(H)
    whole = (old.l, old.b - 20, old.r, old.t)
    widened = rv.widen_pictures(d, lambda page_no: [whole])
    new = pic.prov[0].bbox.to_bottom_left_origin(H)
    assert [w["ref"] for w in widened] == [pic.self_ref] and new.b == pytest.approx(old.b - 20)
    assert pic.get_image(d).height == pytest.approx((new.t - new.b), abs=2)  # re-cropped from the 72 dpi page


def test_widen_pictures_leaves_a_picture_without_a_page_image_alone() -> None:
    d, pic = picture_doc()
    old = pic.prov[0].bbox.model_copy()
    assert rv.widen_pictures(d, lambda page_no: [(0.0, 0.0, 600.0, 800.0)]) == []
    box = old.to_bottom_left_origin(H)
    assert rv.widen_pictures(d, lambda page_no: [(box.l, box.b - 20, box.r, box.t)]) == []
    assert pic.prov[0].bbox == old
