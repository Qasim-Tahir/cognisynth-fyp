"""
kg_v2 chunking (stage 2 input): size and overlap limits, chunk metadata, empty documents,
tables, image-only pages, deterministic ids, extraction windows, document loading.

Chunking is kg_v2's own section-scoped paragraph packing (CHUNK_TARGET / CHUNK_MIN, one
sentence of overlap inside long paragraphs), not Docling's HybridChunker.
"""

from __future__ import annotations

import json
from itertools import pairwise
from types import SimpleNamespace

import pytest
from docling_core.types.doc import DocItemLabel

import kg_v2
from tests.fixtures.docs import describe, grid_table, image_only_doc, new_doc, prepared_doc, prov, text_doc


def sentence(i: int, words: int = 12) -> str:
    return f"Sentence {i} " + " ".join(f"w{i}x{j}" for j in range(words)) + "."


# ─────────────────────────────────────────────
# Size and overlap limits (_pack_paragraphs)
# ─────────────────────────────────────────────
def test_short_paragraphs_are_packed_up_to_the_target():
    paras = [(f"Paragraph {i} " + "x" * 280, f"#/texts/{i}", 1) for i in range(10)]
    out = kg_v2._pack_paragraphs(paras)
    assert len(out) > 1
    assert all(len(text) <= kg_v2.CHUNK_TARGET for text, _, _ in out)
    # every paragraph lands in exactly one chunk, in order
    assert [r for _, refs, _ in out for r in refs] == [f"#/texts/{i}" for i in range(10)]


def test_small_chunk_absorbs_the_next_paragraph_even_past_the_target():
    # A chunk is closed only once it holds CHUNK_MIN characters, so a short paragraph
    # followed by a long one becomes one chunk of up to CHUNK_MIN + CHUNK_TARGET.
    paras = [("short intro.", "#/texts/0", 1), ("y" * kg_v2.CHUNK_TARGET, "#/texts/1", 1)]
    out = kg_v2._pack_paragraphs(paras)
    assert len(out) == 1
    assert len(out[0][0]) <= kg_v2.CHUNK_MIN + kg_v2.CHUNK_TARGET + 2


def test_long_paragraph_is_split_into_sentence_windows_with_one_sentence_overlap():
    para = " ".join(sentence(i) for i in range(40))
    assert len(para) > kg_v2.CHUNK_TARGET
    pieces = kg_v2._pack_paragraphs([(para, "#/texts/0", 2)])
    assert len(pieces) >= 2
    for (a, _, _), (b, _, _) in pairwise(pieces):
        last = kg_v2.split_sentences(a)[-1]
        assert b.startswith(last)  # exactly the last sentence repeats
        assert not b.startswith(" ".join(kg_v2.split_sentences(a)[-2:]))
    assert all(len(t) <= kg_v2.CHUNK_TARGET for t, _, _ in pieces)
    assert all(refs == ["#/texts/0"] and pages == [2] for _, refs, pages in pieces)


def test_no_overlap_when_the_last_sentence_is_long():
    long_sent = "Long " + "z" * 320 + "."
    para = " ".join([sentence(0), long_sent] * 6)
    pieces = [t for t, _, _ in kg_v2._pack_paragraphs([(para, "#/texts/0", 1)])]
    for a, b in pairwise(pieces):
        if kg_v2.split_sentences(a)[-1] == long_sent:
            assert not b.startswith(long_sent)


def test_single_sentence_longer_than_the_target_is_kept_whole():
    # Edge case: there is no hard split inside a sentence, so one huge sentence (a
    # LaTeX-heavy line, a URL list) produces a chunk above CHUNK_TARGET. No text is lost.
    huge = "Huge " + "q" * (2 * kg_v2.CHUNK_TARGET) + "."
    out = kg_v2._pack_paragraphs([(huge, "#/texts/0", 1)])
    assert [t for t, _, _ in out] == [huge]


def test_pack_of_nothing_is_nothing():
    assert kg_v2._pack_paragraphs([]) == []


def test_chunk_pages_are_unique_and_none_pages_are_dropped():
    out = kg_v2._pack_paragraphs([("a" * 100, "r1", 3), ("b" * 100, "r2", None), ("c" * 100, "r3", 3)])
    assert out == [("\n\n".join(["a" * 100, "b" * 100, "c" * 100]), ["r1", "r2", "r3"], [3])]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "We use ViT, e.g. ViT-B. Results in Fig. 3 are strong. Next.",
            ["We use ViT, e.g. ViT-B.", "Results in Fig. 3 are strong.", "Next."],
        ),
        ("As Smith et al. show, it works. Yes.", ["As Smith et al. show, it works.", "Yes."]),
        ("Accuracy is 97.3% on Fox. It is high!", ["Accuracy is 97.3% on Fox.", "It is high!"]),
        ("no terminal punctuation", ["no terminal punctuation"]),
        ("", []),
    ],
)
def test_split_sentences(text, expected):
    assert kg_v2.split_sentences(text) == expected


# ─────────────────────────────────────────────
# Chunk metadata
# ─────────────────────────────────────────────
def test_chunk_metadata_section_page_role_and_refs():
    chunks, sections, _ = kg_v2.build_chunks(prepared_doc())
    sec_ids = {s.id for s in sections}
    for c in chunks:
        assert c.section_id in sec_ids
        assert c.section_path[-1] == c.section or c.section == "Front Matter"
        assert c.pages and all(isinstance(p, int) for p in c.pages)
        assert c.page == c.pages[0]
        assert c.refs and all(r.startswith("#/") for r in c.refs)
        assert c.type in ("text", "table", "picture")
    intro = next(c for c in chunks if c.section == "1 Introduction")
    assert intro.role == "introduction" and intro.pages == [1]
    assert intro.section_path == ["1 Introduction"]


def test_picture_chunks_carry_the_image_reference_and_figure_type():
    chunks, _, _ = kg_v2.build_chunks(prepared_doc())
    pic = next(c for c in chunks if c.type == "picture")
    assert pic.refs == ["#/pictures/0"]
    assert pic.figure_type == "ARCHITECTURE_DIAGRAM"
    assert pic.text.startswith("[ARCHITECTURE_DIAGRAM] FooNet feeds")
    assert pic.section_path == ["2 Method", "2.1 Encoder"] and pic.pages == [2]


def test_table_chunks_carry_table_ref_rows_and_header():
    chunks, _, views = kg_v2.build_chunks(prepared_doc())
    tables = [c for c in chunks if c.type == "table"]
    assert {c.table_ref for c in tables} == set(views)
    merged = next(c for c in tables if "Precision" in c.text)
    assert merged.pages == [3, 4]  # multi-page table keeps both pages
    assert merged.table_rows == [0, 4] and merged.refs == [merged.table_ref]
    assert "Columns: Model | Precision" in merged.text


def test_large_table_is_split_into_chunks_that_all_repeat_the_header():
    d = new_doc("big-table")
    d.add_heading(text="4 Results", prov=prov(1, 10, 20))
    rows = [["Model", "Score"]] + [[f"Baseline model number {i}", f"{50 + i / 10:.1f}"] for i in range(200)]
    d.add_table(data=grid_table(rows), prov=prov(1, 30, 700))
    chunks, _, _ = kg_v2.build_chunks(d)
    assert len(chunks) > 1 and all(c.type == "table" for c in chunks)
    assert all("Columns: Model | Score" in c.text for c in chunks)
    assert all(len(c.text) <= kg_v2.TABLE_CHUNK + 60 for c in chunks)
    spans = [c.table_rows for c in chunks]
    assert spans[0][0] == 0 and spans[-1][1] == 200
    assert all(a[1] == b[0] for a, b in pairwise(spans))


def test_chunks_never_cross_a_section_boundary():
    doc = text_doc(
        {"1 Introduction": ["Intro text one.", "Intro text two."], "2 Method": ["Method text one.", "Method text two."]}
    )
    chunks, _, _ = kg_v2.build_chunks(doc)
    assert [c.section for c in chunks] == ["1 Introduction", "2 Method"]
    assert "Method" not in chunks[0].text and "Intro" not in chunks[1].text


def test_references_acknowledgments_and_captions_are_not_chunked():
    doc = new_doc("back-matter")
    doc.add_heading(text="1 Introduction", prov=prov(1, 10, 20))
    doc.add_text(label=DocItemLabel.TEXT, text="Real content here.", prov=prov(1, 30, 40))
    cap = doc.add_text(label=DocItemLabel.CAPTION, text="Table 1: Accuracy of A.", prov=prov(1, 50, 60))
    t = doc.add_table(data=grid_table([["Model", "Acc"], ["A", "1.0"]]), prov=prov(1, 70, 200))
    t.captions.append(cap.get_ref())
    doc.add_heading(text="Acknowledgments", prov=prov(1, 300, 310))
    doc.add_text(label=DocItemLabel.TEXT, text="We thank the GPUs.", prov=prov(1, 320, 330))
    doc.add_heading(text="References", prov=prov(1, 400, 410))
    doc.add_text(label=DocItemLabel.TEXT, text="[1] Someone. 2020.", prov=prov(1, 420, 430))
    chunks, _, _ = kg_v2.build_chunks(doc)
    texts = " ".join(c.text for c in chunks)
    assert "We thank" not in texts and "Someone" not in texts
    assert sum(c.text.count("Table 1: Accuracy of A.") for c in chunks) == 1  # once, in the table chunk
    assert next(c for c in chunks if c.type == "table").text.startswith("Table 1: Table 1: Accuracy of A.")


def _floated_table_doc(own_cite: bool, caption_in_grid: bool = False, glued_cite: bool = False):
    # Docling places a float where it lands in reading order: here Table 1 sits in
    # "5.5 SEAM" although "5.4 Ensemble" is the section that discusses it.
    doc = new_doc("floated", pages=2)
    doc.add_heading(text="5.4 Ensemble results", prov=prov(1, 10, 20))
    doc.add_text(label=DocItemLabel.TEXT, text="Table 1 lists the ensemble IoU on TGS.", prov=prov(1, 30, 40))
    doc.add_heading(text="5.5 Results on SEAM", prov=prov(1, 50, 60))
    doc.add_text(
        label=DocItemLabel.TEXT, text="See Table 1 for TGS." if own_cite else "SEAM is harder.", prov=prov(1, 70, 80)
    )
    if glued_cite:  # Docling glued the citing paragraph onto the end of a figure caption
        fig = doc.add_picture(prov=prov(1, 82, 90))
        fcap = doc.add_text(
            label=DocItemLabel.CAPTION,
            text="Figure 7: Samples. To evaluate this, see Table 1, where the IoU is higher.",
            prov=prov(1, 91, 99),
        )
        fig.captions.append(fcap.get_ref())
    rows = [["Model", "IoU"], ["Ensemble", "0.889"]]
    if caption_in_grid:  # TableFormer read the caption as a spanning first row
        doc.add_table(data=grid_table([["Table 1 IoU of the ensemble"] * 2, *rows]), prov=prov(2, 10, 200))
    else:
        cap = doc.add_text(label=DocItemLabel.CAPTION, text="Table 1: IoU of the ensemble.", prov=prov(2, 10, 20))
        t = doc.add_table(data=grid_table(rows), prov=prov(2, 30, 200))
        t.captions.append(cap.get_ref())
    doc.add_heading(text="References", prov=prov(2, 300, 310))
    doc.add_text(label=DocItemLabel.TEXT, text="[1] Table 1 of someone. 2020.", prov=prov(2, 320, 330))
    return doc


@pytest.mark.parametrize("caption_in_grid", [False, True])
def test_a_table_is_filed_under_the_section_that_cites_it(caption_in_grid):
    chunks, _, _ = kg_v2.build_chunks(_floated_table_doc(own_cite=False, caption_in_grid=caption_in_grid))
    table = next(c for c in chunks if c.type == "table")
    assert table.section == "5.4 Ensemble results"
    assert [c.id for c in chunks] == [f"chunk_{i:05d}" for i in range(len(chunks))]  # order unchanged


def test_a_table_cited_where_it_is_placed_stays_there():
    chunks, _, _ = kg_v2.build_chunks(_floated_table_doc(own_cite=True))
    assert next(c for c in chunks if c.type == "table").section == "5.5 Results on SEAM"


def test_a_citation_glued_onto_a_figure_caption_still_counts():
    # paper2video's ablation section cites its table only inside such a glued caption.
    chunks, _, _ = kg_v2.build_chunks(_floated_table_doc(own_cite=False, glued_cite=True))
    assert next(c for c in chunks if c.type == "table").section == "5.5 Results on SEAM"


def test_formulas_are_wrapped_and_trivial_items_skipped():
    doc = text_doc({"2 Method": ["We minimise the loss below."]})
    doc.add_text(label=DocItemLabel.FORMULA, text="L = -\\sum y \\log p", prov=prov(1, 300, 320))
    doc.add_text(label=DocItemLabel.FORMULA, text="x", prov=prov(1, 330, 340))  # ≤ 3 chars
    doc.add_text(label=DocItemLabel.TEXT, text="ok", prov=prov(1, 350, 360))  # < 3 chars
    chunks, _, _ = kg_v2.build_chunks(doc)
    text = chunks[0].text
    assert "$$L = -\\sum y \\log p$$" in text and "$$x$$" not in text and "\n\nok" not in text


def test_title_and_real_headings_are_not_body_text_but_pseudo_headings_are():
    chunks, _, _ = kg_v2.build_chunks(prepared_doc())
    texts = "\n".join(c.text for c in chunks)
    assert "FooNet: Mixture-of-Experts Document Parsing" not in texts
    assert "2.1 Encoder" not in texts
    assert "Result" in texts  # demoted pseudo-heading kept as text


# ─────────────────────────────────────────────
# Empty documents and image-only pages
# ─────────────────────────────────────────────
def test_empty_document_has_no_chunks_and_no_windows():
    chunks, sections, views = kg_v2.build_chunks(new_doc("empty"))
    assert chunks == [] and views == {} and len(sections) == 1
    assert kg_v2.build_windows([]) == []


def test_build_knowledge_graph_refuses_an_empty_document(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(new_doc("empty").export_to_dict()))
    args = SimpleNamespace(
        out_dir=str(tmp_path),
        pdf=None,
        doc_json=str(path),
        max_windows=None,
        no_gliner=True,
        dry_run=True,
        skip_embeddings=True,
        no_clear=False,
    )
    with pytest.raises(SystemExit, match="No chunks produced"):
        kg_v2.build_knowledge_graph(args)


def test_image_only_document_yields_only_described_figures():
    doc = image_only_doc(
        [
            "[RESULT_CHART]\nFooNet beats Marker.\n[KV: FooNet|accuracy=97.3]",
            None,  # never described
            "[OTHER]\nA logo.",
            "[OTHER]\nSmall decorative image, logo, or publisher banner.",
        ]
    )
    chunks, _, _ = kg_v2.build_chunks(doc)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.type == "picture" and c.figure_type == "RESULT_CHART" and c.pages == [1]
    assert "[KV:" not in c.text and c.text == "[RESULT_CHART] FooNet beats Marker."


def test_picture_caption_is_prefixed_to_its_chunk():
    doc = image_only_doc(["[RESULT_CHART]\nBars."])
    cap = doc.add_text(label=DocItemLabel.CAPTION, text="Figure 2: Accuracy.", prov=prov(1, 701, 710))
    doc.pictures[0].captions.append(cap.get_ref())
    chunks, _, _ = kg_v2.build_chunks(doc)
    assert [c.text for c in chunks] == ["Figure 2: Accuracy.\n[RESULT_CHART] Bars."]


# ─────────────────────────────────────────────
# Deterministic ids and windows
# ─────────────────────────────────────────────
def test_chunk_ids_are_sequential_and_deterministic():
    a, _, _ = kg_v2.build_chunks(prepared_doc())
    b, _, _ = kg_v2.build_chunks(prepared_doc())
    assert [c.id for c in a] == [f"chunk_{i:05d}" for i in range(len(a))]
    assert [(c.id, c.text, c.pages, c.refs) for c in a] == [(c.id, c.text, c.pages, c.refs) for c in b]
    assert [c.order for c in a] == list(range(len(a)))


def test_window_ids_are_content_hashes_that_change_with_the_prompt_version(monkeypatch):
    chunks, _, _ = kg_v2.build_chunks(prepared_doc())
    w1 = kg_v2.build_windows(chunks)
    assert [w.id for w in w1] == [w.id for w in kg_v2.build_windows(chunks)]
    assert all(len(w.id) == 16 for w in w1) and len({w.id for w in w1}) == len(w1)
    monkeypatch.setattr(kg_v2, "PROMPT_VERSION", "kg_v2.test")
    assert not {w.id for w in w1} & {w.id for w in kg_v2.build_windows(chunks)}  # cache invalidated


def test_windows_group_by_role_respect_size_and_isolate_tables():
    paras = {f"{i} Section {i}": [" ".join(sentence(k) for k in range(12))] for i in range(1, 4)}
    chunks, _, _ = kg_v2.build_chunks(text_doc(paras))
    windows = kg_v2.build_windows(chunks)
    for w in windows:
        assert w.kind == "text"
        members = [c for c in chunks if c.id in w.chunk_ids]
        assert len({c.role for c in members}) == 1
        assert sum(len(c.text) for c in members) <= kg_v2.NER_WINDOW or len(members) == 1
        assert all(f"[{cid}]" in w.text for cid in w.chunk_ids)  # chunk ids are cited inline
    tables = [w for w in kg_v2.build_windows(kg_v2.build_chunks(prepared_doc())[0]) if w.kind == "table"]
    assert tables and all(w.table_ref for w in tables)


# ─────────────────────────────────────────────
# Loading richy_v2 output
# ─────────────────────────────────────────────
def test_load_document_round_trips_the_docling_json(tmp_path):
    path = tmp_path / "paper.json"
    path.write_text(json.dumps(prepared_doc().export_to_dict()))
    doc = kg_v2.load_document(path)
    assert [c.text for c in kg_v2.build_chunks(doc)[0]] == [c.text for c in kg_v2.build_chunks(prepared_doc())[0]]


def test_resolve_doc_json_paths(tmp_path):
    (tmp_path / "abc123.json").write_text("{}")
    assert kg_v2.resolve_doc_json("uploads/abc123", None, tmp_path) == tmp_path / "abc123.json"
    assert kg_v2.resolve_doc_json(None, "x/y.json", tmp_path).as_posix() == "x/y.json"
    with pytest.raises(SystemExit, match=r"run `python richy_v2\.py"):
        kg_v2.resolve_doc_json("data/missing.pdf", None, tmp_path)
    with pytest.raises(SystemExit, match="No richy_v2 output"):
        kg_v2.resolve_doc_json(None, None, tmp_path)
    (tmp_path / "latest.json").write_text(json.dumps({"doc_json": "scratch/v2/zzz.json"}))
    assert kg_v2.resolve_doc_json(None, None, tmp_path).as_posix() == "scratch/v2/zzz.json"


def test_describe_helper_used_by_fixtures_matches_richy_format():
    # The fixtures write descriptions the way richy_v2._set_description does.
    d = new_doc("x")
    pic = d.add_picture(prov=prov(1, 10, 100))
    describe(pic, "[EXAMPLE_OUTPUT]\ntext")
    assert pic.meta.description.text.startswith("[EXAMPLE_OUTPUT]\n")
