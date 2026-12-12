"""
Offline regression tests for the v2 pipeline (no Neo4j, no model downloads, no API calls).

    uv run pytest tests/unit/test_v2_offline.py
    .venv/bin/python tests/unit/test_v2_offline.py     # plain runner, no pytest needed

The synthetic document (tests/fixtures/docs.py: make_doc) reproduces the failure modes
seen in the DeepSeek-OCR run of v1 (enriched_output.md): a two-level header whose top
spanner was lost, two columns merged into one cell ("0.258 0.35"), full-width group
rows, a table split over two pages, a table-of-contents parsed as a table, and OCR
text from figures labelled as section headers ("Result", "<image>…").
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # repo root, for the plain runner

from docling_core.types.doc import DocItemLabel, DoclingDocument, Size

import doc_utils as du
import kg_v2
import summarize_v2 as sv2
from llm_client import _parse_duration, parse_json_into, strict_json_schema
from tests.fixtures.docs import H, grid_table, make_doc, prov


# ─────────────────────────────────────────────
# doc_utils
# ─────────────────────────────────────────────
def test_heading_parsing_and_roles():
    assert du.parse_heading("3.2.1 Architecture of X") == ("3.2.1", "Architecture of X", 3)
    assert du.parse_heading("A Study of Things")[0] is None          # not appendix "A"
    assert du.parse_heading("A.1 Details")[0] == "A.1"
    assert du.classify_section("6 References") == "references"
    assert du.classify_section("REFERENCES") == "references"
    assert du.classify_section("4.1 Vision-text Compression Study") == "results"
    assert du.classify_section("3.5 Training Pipelines") == "training"
    assert du.classify_section("Limitations and Broader Impact") == "limitations"


def test_section_index_demotes_pseudo_headings():
    doc = make_doc()
    sections, item_section, pseudo = du.build_section_index(doc)
    titles = [s.title for s in sections]
    assert "Result" not in titles and not any("<image>" in t for t in titles)
    assert len(pseudo) == 2
    enc = next(s for s in sections if s.title == "2.1 Encoder")
    assert enc.path == ["2 Method", "2.1 Encoder"] and enc.role == "method"
    assert next(s for s in sections if s.title == "5 References").role == "references"


def test_toc_removed_and_multipage_merge():
    doc = make_doc()
    assert du.remove_toc_tables(doc) == 1
    merges = du.merge_multipage_tables(doc)
    assert len(merges) == 1 and merges[0]["dropped_header_rows"] == 1
    assert len(doc.tables) == 2
    view = du.build_table_view(doc.tables[1], doc)
    assert [r[0] for r in view.rows] == ["FooNet", "Nougat", "Marker", "Mathpix"]
    assert view.pages == [3, 4] and view.columns == ["Model", "Precision"]


def test_nested_header_groups_and_flags():
    doc = make_doc()
    du.remove_toc_tables(doc)
    view = du.build_table_view(doc.tables[0], doc)
    assert view.columns[4] == "Chinese / text"
    assert view.columns[2] == "text"                       # spanner lost upstream → flagged below
    assert view.row_groups == ["Pipeline Models", "Pipeline Models", "End-to-end Models"]
    assert [r[0] for r in view.rows] == ["Marker [1]", "Mathpix [2]", "FooNet"]
    assert "merged_cells" in view.quality_flags and "missing_spanner" in view.quality_flags
    assert "Marker (group: Pipeline Models)" in du.linearize_row(view, 0)
    assert du.is_numeric_cell("10.5 ×") and du.is_numeric_cell("96.5 %") and du.is_numeric_cell("1,234")
    assert not du.is_numeric_cell("0.609 0.116") and not du.is_numeric_cell("512 64 resize")


def test_table_rebuild_roundtrip_and_number_agreement():
    paths = [["Model"], ["Tokens"], ["English", "text"], ["English", "table"], ["English", "order"],
             ["Chinese", "text"], ["Chinese", "table"], ["Chinese", "order"]]
    rows = [["Marker [1]", "-", "0.085", "0.609", "0.116", "0.293", "0.678", "0.329"],
            ["FooNet", "100", "0.054", "0.120", "0.090", "0.200", "0.180", "0.150"]]
    data = du.table_data_from_paths(paths, rows, ["Pipeline Models", "End-to-end Models"])
    d = DoclingDocument(name="t")
    d.add_page(page_no=1, size=Size(width=600, height=H))
    t = d.add_table(data=data, prov=prov(1, 100, 300))
    view = du.build_table_view(t, d)
    assert view.columns[3] == "English / table" and view.columns[7] == "Chinese / order"
    assert view.row_groups == ["Pipeline Models", "End-to-end Models"]
    assert not view.quality_flags
    original = "0.085 0.609 0.116 0.293 0.678 0.329"
    assert du.number_agreement(original, "0.085 0.609 0.116") == 1.0
    assert du.number_agreement(original, "0.085 0.999") == 0.5


def test_markdown_keeps_server_figure_format():
    doc = make_doc()
    du.remove_toc_tables(doc)
    _, _, pseudo = du.build_section_index(doc)
    md = du.render_markdown(doc, {}, pseudo)
    # server.js /api/figures regex
    assert re.search(r"\[([A-Z_]{4,})\]\n([\s\S]*?)\n<!-- image -->", md)
    assert "## Result" not in md and "| Group |" in md and "Chinese / text" in md


# ─────────────────────────────────────────────
# kg_v2
# ─────────────────────────────────────────────
def _prepared():
    doc = make_doc()
    du.remove_toc_tables(doc)
    du.merge_multipage_tables(doc)
    return doc


def test_chunks_skip_references_and_keep_table_headers():
    chunks, sections, views = kg_v2.build_chunks(_prepared())
    assert not any(c.role == "references" for c in chunks)
    tables = [c for c in chunks if c.type == "table"]
    assert tables and all("Columns:" in c.text for c in tables)
    assert any(c.type == "picture" and c.figure_type == "ARCHITECTURE_DIAGRAM" for c in chunks)
    # demoted pseudo-heading text stays in the method section instead of starting a new one
    assert all(c.section != "Result" for c in chunks)
    windows = kg_v2.build_windows(chunks)
    assert sum(w.kind == "table" for w in windows) == 2


def test_sentence_split_respects_abbreviations():
    s = kg_v2.split_sentences("We use ViT, e.g. ViT-B. Results in Fig. 3 are strong. Next sentence.")
    assert s == ["We use ViT, e.g. ViT-B.", "Results in Fig. 3 are strong.", "Next sentence."]


def test_normalisation_and_acronyms():
    assert kg_v2.norm_key("DeepSeek-OCR model", "MODEL") == kg_v2.norm_key("DeepSeek OCR", "MODEL")
    assert kg_v2.norm_key("GPT-3") != kg_v2.norm_key("GPT-4")
    assert kg_v2.clean_surface("Marker [1]") == "Marker"
    assert kg_v2.clean_surface("Vision Transformer (ViT) encoder") == "Vision Transformer encoder"
    assert kg_v2.clean_surface("Llama (7B)") == "Llama (7B)"
    acr = kg_v2.mine_acronyms("a Mixture-of-Experts (MoE) parser and a Vision Transformer (ViT) encoder")
    assert acr["MoE"] == "Mixture-of-Experts"
    assert acr["ViT"] == "Vision Transformer"
    assert kg_v2.is_noise("Figure 3") and kg_v2.is_noise("model") and not kg_v2.is_noise("FooNet")


def test_assemble_with_fake_extractions():
    doc = _prepared()
    chunks, _, views = kg_v2.build_chunks(doc)
    windows = kg_v2.build_windows(chunks)
    ex = {}
    for w in windows:
        if w.kind == "text":
            ex[w.id] = {"kind": "text", "entities": [
                {"name": "FooNet", "type": "MODEL"}, {"name": "Mixture-of-Experts", "type": "TECHNIQUE"},
                {"name": "MoE", "type": "TECHNIQUE"}, {"name": "OmniDocBench", "type": "DATASET"},
                {"name": "precision", "type": "METRIC"}, {"name": "DocBank", "type": "DATASET"},
                {"name": "HallucinatedNet", "type": "MODEL"},
            ], "relations": [
                {"source": "FooNet", "relation": "SCORED_ON", "target": "precision", "value": "97.3%",
                 "dataset": "OmniDocBench", "setting": "", "chunk": w.chunk_ids[0]},
                {"source": "FooNet", "relation": "SCORED_ON", "target": "precision", "value": "99.9%",
                 "dataset": "OmniDocBench", "setting": "", "chunk": w.chunk_ids[0]},     # not in text
                {"source": "FooNet", "relation": "TRAINED_ON", "target": "DocBank", "value": "",
                 "dataset": "", "setting": "", "chunk": w.chunk_ids[0]},
                {"source": "DocBank", "relation": "USES", "target": "FooNet", "value": "",
                 "dataset": "", "setting": "", "chunk": w.chunk_ids[0]},                  # bad signature
            ]}
        else:
            view = views[w.table_ref]
            if len(view.columns) == 2:
                ex[w.id] = {"kind": "table", "row_kind": "model", "subject_model": "", "entities": [],
                            "columns": [{"index": 0, "role": "label", "metric": "", "dataset": "",
                                         "setting": "", "higher_is_better": "unknown"},
                                        {"index": 1, "role": "metric", "metric": "precision",
                                         "dataset": "OmniDocBench", "setting": "", "higher_is_better": "yes"}]}
    ents, rels, rejected = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    names = {e["name"] for e in ents.values()}
    assert "FooNet" in names and "HallucinatedNet" not in names
    assert rejected["ungrounded"] >= 1 and rejected["scored_on_ungrounded_value"] >= 1
    assert rejected["rel_signature"] >= 1
    moe = [e for e in ents.values() if e["name"] in ("MoE", "Mixture-of-Experts")]
    assert len(moe) == 1                                                  # acronym merged
    assert "HallucinatedNet" in rejected["_samples"]["ungrounded"]
    scored = [r for r in rels if r["type"] == "SCORED_ON"]
    by_model = {r["src"]: r["value"] for r in scored}
    assert by_model["Mathpix"] == "90.2%" and by_model["FooNet"] == "97.3%"
    # The text states FooNet's OmniDocBench score; the caption-less precision table names no
    # dataset, so its rows get none (the LLM's "OmniDocBench" is grounded only elsewhere).
    assert any(r["src"] == "FooNet" and r["dataset"] == "OmniDocBench" for r in scored)
    assert all(r["dataset"] == "" for r in scored if r["src"] in ("Mathpix", "Marker", "Nougat"))
    assert not any(r["type"] == "EVALUATED_ON" and r["src"] == "Marker" for r in rels)
    assert next(e for e in ents.values() if e["name"] == "Marker")["type"] == "MODEL"


def test_orphan_table_caption_and_table_local_metric_grounding():
    # DeepSeek-OCR p.12: Docling labelled "Table 4 | Edit distances …" as plain text, the
    # table lost its caption, and kg_v2 typed its edit distances as "compression ratio"
    # (a phrase used elsewhere in the paper, so whole-paper grounding let it through).
    d = DoclingDocument(name="orphan-caption")
    d.add_page(page_no=1, size=Size(width=600, height=H))
    d.add_title(text="FooNet: Optical Compression", prov=prov(1, 20, 30))
    d.add_heading(text="4 Evaluation", prov=prov(1, 40, 50))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 60, 90),
               text="FooNet reaches a compression ratio of 10x on Fox while keeping precision high.")
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 100, 120),
               text="Table 4 | Edit distances of FooNet for different document categories.")
    d.add_table(data=grid_table([["Mode", "Slides", "Newspaper"], ["Tiny", "0.116", "0.940"],
                                 ["Base", "0.080", "0.645"]]), prov=prov(1, 130, 300))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 310, 340),
               text="As shown in Table 4, slides need very few tokens while newspapers need many.")
    fixes = du.attach_orphan_captions(d)
    assert len(fixes) == 1 and du.attach_orphan_captions(d) == []          # idempotent
    view = du.build_table_view(d.tables[0], d)
    assert view.label == "Table 4" and view.caption.startswith("Table 4 | Edit distances")
    prose = " ".join(t.text for t in d.texts if t.label == DocItemLabel.TEXT)
    assert du.table_mentions(view, prose) == [
        "As shown in Table 4, slides need very few tokens while newspapers need many."]
    md = du.render_markdown(d, {d.tables[0].self_ref: view}, set())
    assert md.count("Table 4 | Edit distances") == 1                               # not duplicated

    chunks, _, views = kg_v2.build_chunks(d)
    windows = kg_v2.build_windows(chunks)
    col = lambda i, metric: {"index": i, "role": "metric", "metric": metric, "dataset": "",
                             "setting": "", "higher_is_better": "no"}
    ex = {w.id: {"kind": "table", "row_kind": "setting", "subject_model": "FooNet", "table_dataset": "",
                 "entities": [], "columns": [
                     {"index": 0, "role": "label", "metric": "", "dataset": "", "setting": "",
                      "higher_is_better": "unknown"},
                     col(1, "compression ratio"), col(2, "edit distance")]}
          for w in windows if w.kind == "table"}
    _, rels, _ = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    metrics = {r["tgt"] for r in rels if r["type"] == "SCORED_ON"}
    assert "edit distance" in metrics and "compression ratio" not in metrics


def test_split_caption_inside_grid_and_figure_captions():
    # Springer layout: "Table 6" / "Performance on" / "F3 dataset" as three text items with
    # the journal logo between them and the table; a side caption parsed into the grid's
    # first column; a correctly labelled "Fig. 1 …" caption that docling left unattached.
    d = DoclingDocument(name="journal-captions")
    d.add_page(page_no=1, size=Size(width=600, height=H))
    d.add_title(text="Salt segmentation", prov=prov(1, 10, 20))
    d.add_picture(prov=prov(1, 25, 60))
    d.add_text(label=DocItemLabel.CAPTION, text="Fig. 1 Encoder-Decoder during transfer learning",
               prov=prov(1, 62, 70))
    for i, t in enumerate(["Table 6", "Performance on", "F3 dataset"]):
        d.add_text(label=DocItemLabel.TEXT, text=t, prov=prov(1, 80 + 10 * i, 88 + 10 * i))
    d.add_picture(prov=prov(1, 112, 118))                                # logo
    d.add_table(data=grid_table([["Model", "IoU"], ["Ours", "0.931"], ["U-Net", "0.912"]]),
                prov=prov(1, 120, 200))
    d.add_table(data=grid_table([["Table 9 Performance of U-Net", "Optimizer", "IoU"],
                                 ["with schedulers", "Adam", "0.818"], ["", "SGD", "0.851"]]),
                prov=prov(1, 300, 400))
    fixes = du.attach_orphan_captions(d)
    assert {f.get("table") or f.get("picture") for f in fixes} == {d.tables[0].self_ref, d.pictures[0].self_ref}
    assert du.attach_orphan_captions(d) == []                                 # idempotent
    v6 = du.build_table_view(d.tables[0], d)
    assert v6.label == "Table 6" and v6.caption == "Table 6 Performance on F3 dataset"
    assert du.caption_of(d.pictures[0], d).startswith("Fig. 1 Encoder")
    v9 = du.build_table_view(d.tables[1], d)
    assert v9.label == "Table 9" and v9.caption == "Table 9 Performance of U-Net with schedulers"
    assert v9.header_paths == [["Optimizer"], ["IoU"]] and v9.rows == [["Adam", "0.818"], ["SGD", "0.851"]]
    md = du.render_markdown(d, {t.self_ref: du.build_table_view(t, d) for t in d.tables}, set())
    assert md.count("Performance on") == 1 and "Fig. 1 Encoder" in md
    # Paper2Video Table 4: caption spread over the cells of the first row
    d.add_table(data=grid_table([["Table 4: Ablation study", "on cursor."], ["Method", "Accuracy"],
                                 ["Ours (w/o Cursor)", "0.084"], ["Ours", "0.633"]]), prov=prov(1, 500, 600))
    v4 = du.build_table_view(d.tables[2], d)
    assert v4.label == "Table 4" and v4.caption == "Table 4: Ablation study on cursor."
    assert v4.header_paths == [["Method"], ["Accuracy"]] and len(v4.rows) == 2


def test_springer_titled_cut_off_and_previous_page_table_captions():
    # Ensemble p.19: "Table 10 Comparison of ..." has no separator; p.15: "Table 5 Performance on" with
    # the next paragraph glued to "SEAM dataset"; dual p.12/13: the caption ends the page, the table
    # starts the next one.
    d = DoclingDocument(name="springer-captions")
    for n in (1, 2):
        d.add_page(page_no=n, size=Size(width=600, height=H))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 10, 20),
               text="Table 10 Comparison of Encoder Performance Across U-Net and LinkNet Decoders (TGS dataset)")
    d.add_table(data=grid_table([["Encoder", "IoU"], ["EfficientNetB7", "0.883"]]), prov=prov(1, 30, 80))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 100, 110), text="Table 5 Performance on")
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 112, 160),
               text="SEAM dataset the best balance between metrics, achieving a precision of 0.8026, recall of "
                    "0.7927 and an IoU of 0.927 on the F3 data.")
    d.add_table(data=grid_table([["Model", "IoU"], ["U-Net + EfficientNetB7", "0.942"]]), prov=prov(1, 170, 220))
    d.add_text(label=DocItemLabel.CAPTION, prov=prov(1, 560, 580),
               text="Table 6. Performance Parameters of DDM Model Vs Pre-trained Classifiers")
    d.add_table(data=grid_table([["Algorithm", "Accuracy"], ["DDM", "97.45"]]), prov=prov(2, 10, 60))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(2, 70, 80),          # a sentence, not a caption
               text="Table 12 shows that the decoders perform alike on every encoder we tried.")
    d.add_table(data=grid_table([["Model", "IoU"], ["U-Net", "0.9"]]), prov=prov(2, 90, 140))
    fixes = du.attach_orphan_captions(d)
    assert [f["caption"] for f in fixes] == [
        "Table 10 Comparison of Encoder Performance Across U-Net and LinkNet Decoders (TGS dataset)",
        "Table 5 Performance on",
        "Table 6. Performance Parameters of DDM Model Vs Pre-trained Classifiers"]  # fmt: skip
    assert [du.build_table_view(t, d).label for t in d.tables] == ["Table 10", "Table 5", "Table 6", ""]
    assert du.attach_orphan_captions(d) == []                                 # idempotent


def test_table_dataset_grounded_in_table_and_mean_std_multikey_rows():
    # A caption-less table typed "TGS" because TGS is named elsewhere in the paper: the
    # dataset must come from the table's own caption/headers/rows/mentions, else none.
    # PAC-Bayes tables: "21.45 ± 0.07" cells, rows keyed by Dataset | Attribute | Method.
    assert du.is_numeric_cell("21.45 ± 0.07") and du.is_numeric_cell("85.3±0.2")
    assert du.is_numeric_cell("0.91 (± 0.01)") and not du.is_numeric_cell("0.609 0.116")
    d = DoclingDocument(name="grounding")
    d.add_page(page_no=1, size=Size(width=600, height=H))
    d.add_title(text="SaltNet", prov=prov(1, 10, 20))
    d.add_heading(text="5 Results", prov=prov(1, 25, 35))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 40, 60),
               text="SaltNet is first trained on the TGS dataset and then transferred to F3.")
    d.add_table(data=grid_table([["Model", "IoU"], ["SaltNet", "0.931"], ["U-Net", "0.912"]]),
                prov=prov(1, 70, 150))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 160, 170), text="Table 5: Fairness bounds.")
    d.add_table(data=grid_table([["Dataset", "Attribute", "Method", "Bound"],
                                 ["ADULT", "GENDER", "SaltNet", "21.45 ± 0.07"],
                                 ["", "", "U-Net", "43.91 ± 0.18"],
                                 ["", "RACE", "SaltNet", "20.10 ± 0.05"]]), prov=prov(1, 175, 260))
    du.attach_orphan_captions(d)
    chunks, _, views = kg_v2.build_chunks(d)
    windows = [w for w in kg_v2.build_windows(chunks) if w.kind == "table"]
    blank = {"metric": "", "dataset": "", "setting": "", "higher_is_better": "unknown"}
    ex = {
        windows[0].id: {"kind": "table", "row_kind": "model", "subject_model": "", "table_dataset": "TGS",
                        "entities": [], "columns": [{"index": 0, "role": "label", **blank},
                                                    {"index": 1, "role": "metric", **blank, "metric": "IoU",
                                                     "dataset": "TGS"}]},
        windows[1].id: {"kind": "table", "row_kind": "model", "subject_model": "", "table_dataset": "",
                        "entities": [], "columns": [{"index": 0, "role": "dataset_key", **blank},
                                                    {"index": 1, "role": "setting_key", **blank},
                                                    {"index": 2, "role": "label", **blank},
                                                    {"index": 3, "role": "metric", **blank, "metric": "Bound"}]},
    }
    full = "\n".join(c.text for c in chunks)
    _, rels, _ = kg_v2.assemble(chunks, windows, ex, views, {}, full)
    scored = {(r["src"], r["value"], r["dataset"], r["setting"]) for r in rels if r["type"] == "SCORED_ON"}
    assert ("SaltNet", "0.931", "", "") in scored                     # not "TGS"
    assert ("SaltNet", "21.45 ± 0.07", "ADULT", "GENDER") in scored
    assert ("U-Net", "43.91 ± 0.18", "ADULT", "GENDER") in scored        # blanks repeat the block's keys
    assert ("SaltNet", "20.10 ± 0.05", "ADULT", "RACE") in scored

    # Ablation table (Attention Is All You Need, Table 3): blank cells mean "as in the
    # base row", and variant rows have no label — they are identified by what they change.
    view = du.TableView(ref="#/tables/9", label="Table 3", caption="Table 3: Variations on FooNet.",
                        pages=[1], header_paths=[[], ["h"], ["d_k"], ["BLEU"]],
                        rows=[["base", "8", "64", "25.8"], ["(A)", "1", "512", "24.9"], ["", "4", "", "25.5"]],
                        row_groups=["", "", ""])
    schema = {"row_kind": "setting", "subject_model": "FooNet", "table_dataset": "",
              "columns": [{"index": 0, "role": "label", **blank}, {"index": 1, "role": "setting_key", **blank},
                          {"index": 2, "role": "setting_key", **blank},
                          {"index": 3, "role": "metric", **blank, "metric": "BLEU"}]}
    rels = kg_v2.table_relations(schema, view, [])
    assert [(r["value"], r["setting"]) for r in rels] == [
        ("25.8", "base; h=8; d_k=64"), ("24.9", "(A); h=1; d_k=512"), ("25.5", "h=4")]


def test_appendix_roles_and_section_anchored_retrieval():
    d = DoclingDocument(name="appendix")
    d.add_page(page_no=1, size=Size(width=600, height=H))
    for i, h in enumerate(["1 Introduction", "6 Results", "7 Conclusion", "References",
                           "A Detailed discussion of the results", "B Proofs of the main results",
                           "B.1 Proof of Lemma 4.4"]):
        d.add_heading(text=h, prov=prov(1, 20 + 60 * i, 30 + 60 * i))
        d.add_text(label=DocItemLabel.TEXT, text=f"Body of {h}.", prov=prov(1, 35 + 60 * i, 70 + 60 * i))
    sections, _, _ = du.build_section_index(d)
    roles = {s.title: s.role for s in sections}
    assert roles["6 Results"] == "results" and roles["7 Conclusion"] == "conclusion"
    assert roles["B Proofs of the main results"] == "appendix" and roles["B.1 Proof of Lemma 4.4"] == "appendix"
    assert roles["A Detailed discussion of the results"] == "appendix"

    p = du.rerank_passage("We bound $$\\sum_i x_i \\le 1$$ tightly. [KV: a=b]", "B.1 Proof")
    assert p == "B.1 Proof: We bound [equation] tightly."

    # The reranker prefers appendix proofs (as it did on the PAC-Bayes paper); the
    # conclusion chunk must still be in the conclusion field's evidence, first.
    mk = lambda i, role, text, sec: sv2.ChunkRec(id=f"c{i}", order=i, text=text, section=sec,
                                                 section_path=sec, role=role, type="text", pages=[1],
                                                 figure_type="")
    chunks = [mk(0, "introduction", "We study fairness bounds.", "1 Introduction")]
    chunks += [mk(i, "appendix", f"$$proof step {i}$$ hence the bound holds {i}", "B Proofs")
               for i in range(1, 9)]
    chunks.append(mk(9, "conclusion", "In this paper we introduce fairness bounds.", "7 Conclusion"))
    corpus = sv2.Corpus(title="t", chunks=chunks, by_id={c.id: c for c in chunks})
    corpus.bm25 = sv2.BM25([c.text for c in chunks])

    class FakeRerank:
        def predict(self, pairs, batch_size=4):
            return [0.9 if "Proofs" in t else 0.01 for _, t in pairs]

    class FakeModels:
        encoder, reranker = None, FakeRerank()

    got = sv2.retrieve("conclusion", sv2.SUMMARY_SCHEMA["conclusion"], corpus, FakeModels())
    assert got and got[-1]["id"] == "c9"           # kept (document order puts it last)
    got = sv2.retrieve("training", sv2.SUMMARY_SCHEMA["training"], corpus, FakeModels())
    assert any(g["section"] == "B Proofs" for g in got)       # appendix allowed for training


# ─────────────────────────────────────────────
# summarize_v2 + llm_client
# ─────────────────────────────────────────────
def test_bm25_rrf_and_number_verification():
    bm = sv2.BM25(["FooNet precision 97.3 OmniDocBench", "limitations future work", "training data"])
    assert int(bm.scores("FooNet precision").argmax()) == 0
    assert sv2.rrf([[0, 1], [1, 2]])[0][0] == 1
    ev = "FooNet reaches 97.3% precision; Nougat 88.1%."
    assert sv2.unsupported_numbers("FooNet gets 97.30% vs 88.1 [E1].", ev) == []
    assert sv2.unsupported_numbers("FooNet gets 98.2% using 3 stages [E1][G2].", ev) == ["98.2"]
    assert sv2._CITE.sub("", "It works [E1][G2]. Done [E3].") == "It works. Done."
    assert sv2._normalise_citations("Fine【E1】 and 【E2†L3】.") == "Fine[E1] and [E2]."
    assert sv2.unsupported_numbers("precision falls for 1200–1300 tokens [E1]", "1200-1300 tokens") == []
    assert du.numeric_tokens("1200-1300, -0.5 and 10.5 ×") == ["1200", "1300", "-0.5", "10.5"]
    assert du.is_numeric_cell("10.5\x15") and du._clean("10.5\x15 ") == "10.5"   # PDF glyph → control code


def test_row_check_traces_numbers_to_cells_and_repairs_wrong_rows():
    # DeepSeek-OCR summary: "using only 100 vision tokens yields 0.138" — 100 is the Small
    # row's token count, 0.138 the Large row's edit distance. The number check passed it
    # (both numbers are in the evidence); the row check must not.
    from llm_client import LLMResult
    view = du.TableView(ref="#/tables/2", label="Table 3", caption="Table 3: Edit distances on OmniDocBench.",
                        pages=[9], header_paths=[["Model"], ["Tokens"], ["English", "overall"]],
                        rows=[["Small", "100", "0.221"], ["Large", "400(285)", "0.138"],
                              ["OCRFlux-3B", "3949", "0.238"], ["MinerU2.0", "6790", "0.133"]],
                        row_groups=["DeepSeek-OCR", "DeepSeek-OCR", "End-to-end", "End-to-end"])
    text = du.table_text_chunks(view)[0][0]
    ev, _ = sv2.build_evidence([{"id": "chunk_1", "text": text, "section": "4 Results", "page": "p.9",
                                 "type": "table"}], [],
                               ["FooNet — edit distance on OmniDocBench [Large]: 0.138 (p.9)"])
    cells = sv2.evidence_cells(ev)
    assert any(c.table == "Table 3" and c.row.startswith("Large") and c.column == "English / overall"
               and c.value == "0.138" for c in cells)
    assert any(c.table == "graph" and c.value == "0.138" for c in cells)

    wrong = "With only 100 vision tokens it yields 0.138 overall [E1]."
    prov = sv2.number_provenance(wrong, ev)
    assert set(prov[0]["numbers"]) == {"100", "0.138"} and prov[0]["definite"]
    ok = "The Large mode (400 tokens) reaches 0.138 [E1][G1]."
    assert not sv2.number_provenance(ok, ev)[0]["definite"]
    contrast = "It needs far fewer tokens than OCRFlux\u20113B (3949 tokens) or MinerU2.0 (6790 tokens) [E1]."
    assert not sv2.number_provenance(contrast, ev)[0]["definite"]        # names both rows
    one = "It beats OCRFlux-3B (3949 tokens) using only 100 vision tokens [E1]."
    assert not sv2.number_provenance(one, ev)[0]["definite"]             # names one row: LLM decides
    for contrast in ("Its modes range from 100 to 3949 tokens [E1].", "It uses 100 tokens instead of 3949 [E1]."):
        assert not sv2.number_provenance(contrast, ev)[0]["definite"], contrast
    assert sv2.number_provenance("BLEU rises to 28\u202f.\u202f4 [E2].", "") == []
    assert sv2.prose_numbers("[E1] (Intro) Batch size 640 and 100M images.\n\n[E2] table (x) Table 1: t\nA — b: 7.5") \
        == {"640", "100"}
    bad, n = sv2.row_check(wrong, ev, None)                               # deterministic part only
    assert n == 2 and bad and bad[0]["number"] == "0.138"

    class Stub:
        def __init__(self, answers):
            self.answers, self.prompts = list(answers), []

        def generate(self, prompt, *, system=None, images=None, schema=None, max_tokens=0, temperature=0.0, keep=0):
            self.prompts.append(prompt)
            if schema is not None:          # the checker: nothing beyond the deterministic conflict
                p = sv2.RowVerdicts(verdicts=[])
                return LLMResult(text=p.model_dump_json(), model="stub:check", parsed=p)
            return LLMResult(text=self.answers.pop(0), model="stub:sum")

    writer, checker = Stub([wrong, ok]), Stub([])
    answer, info = sv2.answer_field("results", "q", "FooNet", "FooNet", ev, writer, verify=True, checker=checker)
    assert answer == ok and info["row_repaired"] and info["row_check"]["after_repair"] == []
    assert "different rows of Table 3" in writer.prompts[1]


def test_llm_helpers():
    sch = strict_json_schema(kg_v2.XResult)
    rel = sch["properties"]["relations"]["items"]
    assert rel["additionalProperties"] is False and set(rel["required"]) == set(rel["properties"])
    assert "$defs" not in sch
    parsed = parse_json_into('```json\n{"entities": [], "relations": []}\n```', kg_v2.XResult)
    assert parsed.entities == []
    assert abs(_parse_duration("1m26.4s") - 86.4) < 1e-6 and _parse_duration("922ms") == 0.922


# ─────────────────────────────────────────────
# qa_engine_v2 (stub LLM, no Neo4j / models)
# ─────────────────────────────────────────────
def test_qa_citations():
    import qa_engine_v2 as qa
    raw = "FooNet reaches 96.5% on Fox【C1†L3】. It uses a ViT, e.g. ViT-B [C2, C3].\n- Trained on BarSet. [C9]"
    a = qa.normalise_citations(raw)
    assert "【" not in a and "[C1]" in a
    claims = qa.cited_claims(a)
    assert claims == [("FooNet reaches 96.5% on Fox.", ["C1"]),
                      ("It uses a ViT, e.g. ViT-B.", ["C2", "C3"]),
                      ("Trained on BarSet.", ["C9"])]
    out = qa.render_citations(a, {"C1": "chunk_00004", "C2": "chunk_00010", "C3": "chunk_00011"})
    assert out == ("FooNet reaches 96.5% on Fox [Ref: chunk_00004]. It uses a ViT, e.g. ViT-B "
                   "[Ref: chunk_00010] [Ref: chunk_00011].\n- Trained on BarSet.")


def test_qa_claim_excerpt_keeps_the_matching_row():
    import qa_engine_v2 as qa
    rows = "\n".join(f"Baseline{i} | {20 + i}.1 | {30 + i}.2" for i in range(60))
    chunk = "Table 2: BLEU on newstest2014.\nColumns: Model | EN-DE | EN-FR\n" + rows + "\nTransformer (big) | 28.4 | 41.8"
    ex = qa.claim_excerpt(chunk, "The big Transformer reaches 28.4 BLEU on EN-DE and 41.8 on EN-FR.", 300)
    assert ex.startswith("Table 2: BLEU") and "28.4 | 41.8" in ex and len(ex) <= 300
    assert qa.claim_excerpt("short chunk", "anything", 300) == "short chunk"
    assert qa.cited_claims("FooNet wins on Fox [C1].\n[C2]") == [("FooNet wins on Fox", ["C1"])]


def test_qa_engine_pipeline_with_stubs():
    import qa_engine_v2 as qa
    from llm_client import LLMResult

    class QAStub:
        def __init__(self):
            self.calls = []
            self.usage = {}

        def generate(self, prompt, *, system=None, images=None, schema=None, max_tokens=0, temperature=0.0, keep=0):
            name = schema.__name__ if schema else "answer"
            self.calls.append(name)
            if name == "QueryPlan":
                p = qa.QueryPlan(entities=["FooNet", "x"], hypothetical_answer="FooNet scores high on Fox.")
            elif name == "Verdicts":
                assert "CLAIM: FooNet scores 0.054 on Fox." in prompt and "SOURCE: FooNet gets 0.054" in prompt
                p = qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="ok"),
                                          qa.ClaimVerdict(id=1, verdict="UNSUPPORTED", reason="not stated")])
            else:
                assert "[C1] (Results, p.4) FooNet gets 0.054" in prompt and "FooNet -[SCORED_ON]-> Fox" in prompt
                return LLMResult(text="FooNet scores 0.054 on Fox【C1】. It is the best model [C2].", model="stub:m")
            return LLMResult(text=p.model_dump_json(), model="stub:m", parsed=p)

        def usage_report(self):
            return "stub usage"

    hits = {
        "hyde": [{"id": "chunk_00007", "text": "FooNet gets 0.054 edit distance on Fox.", "section": "Results",
                  "page": 4, "type": "text", "score": 0.8}],
        "raw": [{"id": "chunk_00007", "text": "FooNet gets 0.054 edit distance on Fox.", "section": "Results",
                 "page": 4, "type": "text", "score": 0.7},
                {"id": "chunk_00002", "text": "BarNet is a baseline.", "section": "Intro",
                 "page": 1, "type": "text", "score": 0.6}],
    }
    eng = qa.QAEngine.__new__(qa.QAEngine)
    eng.llm, eng.reranker, eng.driver = QAStub(), None, None
    eng.embed = lambda text: "hyde" if text.startswith("FooNet scores") else "raw"
    eng.vector_search_with_vector = lambda vec, top_k=20: [dict(h) for h in hits[vec]]
    seen = []
    eng.get_graph_neighborhood = lambda ents: seen.extend(ents) or ["FooNet -[SCORED_ON]-> Fox (value=0.054)"]

    r = eng.answer_question("How does FooNet do on Fox?", return_full=True)
    assert eng.llm.calls == ["QueryPlan", "answer", "Verdicts"]
    assert seen == ["FooNet"]                                  # 1-char entity dropped
    assert r["answer"] == ("FooNet scores 0.054 on Fox [Ref: chunk_00007]. "
                           "It is the best model [Ref: chunk_00002].")
    assert r["verified"] is False and r["flags"][0]["chunk_id"] == "chunk_00002"
    assert r["retrieval_meta"]["chunks_fetched"] == 2 and r["retrieval_meta"]["hyde_used"] is True


def test_llm_output_caps_otpm_and_learned_limits():
    import llm_client as lc
    from llm_client import LLM, LLMResult, _Retry
    lc._LIMITERS.clear()
    lc._LEARNED_OUTPUT_CAP.clear()
    seen = []

    def fake(model, prof, limiter, *, max_tokens, **_):
        seen.append((model, max_tokens))
        if model == "learns-cap" and len(seen) == 1:
            raise _Retry(0.0, "groq OTPM limit 700", token_cap=700)
        if model == "always-truncates":
            raise _Retry(0.0, "truncated JSON", more_tokens=True)
        return LLMResult(text="ok", model=f"groq:{model}", prompt_tokens=10, completion_tokens=5)

    orig = dict(lc._CALLERS)
    lc._CALLERS["groq"] = lc._CALLERS["gemini"] = fake
    try:
        # qwen3.8-27b: Groq rejects max_tokens > OTPM (1000) outright → clamp, don't 429
        LLM("t", chain="groq:qwen/qwen3.8-27b").generate("x", max_tokens=3000)
        LLM("t", chain="groq:qwen/qwen3.8-27b").generate("x", max_tokens=3000)   # no 60 s OTPM wait
        assert seen == [("qwen/qwen3.8-27b", 1000)] * 2
        assert lc._limiter_for("groq:qwen/qwen3.8-27b").out[-1][1] == 5          # real output recorded
        # a cap reported by the provider is learned and reused
        seen.clear()
        LLM("t", chain="groq:learns-cap").generate("x", max_tokens=2000)
        LLM("t", chain="groq:learns-cap").generate("x", max_tokens=2000)
        assert [t for _, t in seen] == [2000, 700, 700]
        # output that cannot fit under the cap falls through to the next model
        lc._LEARNED_OUTPUT_CAP["groq:always-truncates"] = 500
        seen.clear()
        res = LLM("t", chain="groq:always-truncates,gemini:next").generate("x", max_tokens=500)
        assert res.model == "groq:next" and seen == [("always-truncates", 500), ("next", 500)]
    finally:
        lc._CALLERS.update(orig)
        lc._LIMITERS.clear()
        lc._LEARNED_OUTPUT_CAP.clear()


# ─────────────────────────────────────────────
# richy_v2 post-conversion steps (stub LLM, synthetic page images)
# ─────────────────────────────────────────────
class StubLLM:
    """Stands in for llm_client.LLM: returns canned structured outputs by schema."""

    def __init__(self, responses):
        self.responses, self.calls, self.usage = responses, [], {}

    def max_images(self):
        return 8

    def generate(self, prompt, *, system=None, images=None, schema=None, max_tokens=0, temperature=0.0, keep=0):
        from llm_client import LLMResult
        self.calls.append((schema.__name__ if schema else None, len(images or [])))
        out = self.responses[schema.__name__]
        parsed = out(images) if callable(out) else out
        return LLMResult(text=parsed.model_dump_json(), model="stub:model", parsed=parsed)


def _doc_with_page_images():
    from docling_core.types.doc import ImageRef
    from PIL import Image
    doc = make_doc()
    for p in doc.pages.values():
        p.image = ImageRef.from_pil(Image.new("RGB", (600, int(H)), "white"), dpi=72)
    return doc


def test_richy_table_repair_accepts_only_grounded_numbers():
    import richy_v2 as rv
    good = rv.RepairedTable(readable=True, columns=[rv.HeaderPath(path=p) for p in (
        ["Model"], ["Tokens"], ["English", "text"], ["English", "table"], ["English", "order"],
        ["Chinese", "text"], ["Chinese", "table"], ["Chinese", "order"])], rows=[
        rv.RepairedRow(group="Pipeline Models", cells=["Marker [1]", "-", "0.085", "0.609", "0.116", "0.293", "0.678", "0.329"]),
        rv.RepairedRow(group="Pipeline Models", cells=["Mathpix [2]", "-", "0.105", "0.243", "0.108", "0.381", "0.32", "0.30"]),
        rv.RepairedRow(group="End-to-end Models", cells=["FooNet", "100", "0.054", "0.120", "", "0.200", "0.180", ""])])
    doc = _doc_with_page_images()
    views, report = rv.process_tables(doc, StubLLM({"RepairedTable": good}), repair=True)
    assert report["toc_removed"] == 1 and len(report["multipage_merges"]) == 1
    acc = [r for r in report["repairs"] if r["accepted"]]
    assert len(acc) == 1
    merged = doc.tables[1]                       # spans pages 3-4 → one crop per page
    crops = rv._table_images(merged, doc)
    assert len(crops) == 2 and crops[0].size != crops[1].size
    v = views[doc.tables[0].self_ref]
    assert v.columns[2] == "English / text" and v.columns[7] == "Chinese / order" and not v.quality_flags
    # a repair that invents numbers is rejected and the TableFormer version is kept
    bad = good.model_copy(deep=True)
    bad.rows[0].cells[2] = "0.999"
    bad.rows[1].cells[2] = "0.777"
    doc2 = _doc_with_page_images()
    _, report2 = rv.process_tables(doc2, StubLLM({"RepairedTable": bad}), repair=True)
    assert not any(r["accepted"] for r in report2["repairs"])


def test_richy_table_repair_retries_after_ragged_rows():
    import richy_v2 as rv
    cols = [rv.HeaderPath(path=p) for p in (["Model"], ["Tokens"], ["English", "text"], ["English", "table"],
                                            ["English", "order"], ["Chinese", "text"], ["Chinese", "table"],
                                            ["Chinese", "order"])]
    rows = [["Marker [1]", "-", "0.085", "0.609", "0.116", "0.293", "0.678", "0.329"],
            ["Mathpix [2]", "-", "0.105", "0.243", "0.108", "0.381", "0.32", "0.30"],
            ["FooNet", "100", "0.054", "0.120", "", "0.200", "0.180", ""]]
    good = rv.RepairedTable(readable=True, columns=cols, rows=[rv.RepairedRow(group="", cells=r) for r in rows])
    ragged = good.model_copy(deep=True)
    ragged.rows[2].cells = ragged.rows[2].cells[:6]                       # one row lost two cells
    answers = iter([ragged, good])
    doc = _doc_with_page_images()
    _, report = rv.process_tables(doc, StubLLM({"RepairedTable": lambda imgs: next(answers)}), repair=True)
    rep = next(r for r in report["repairs"] if r["ref"] == doc.tables[0].self_ref)
    assert rep["accepted"] and rep["attempts"] == 2


def test_richy_figures_and_formulas():
    from docling_core.types.doc import ImageRef
    from PIL import Image

    import richy_v2 as rv
    doc = _doc_with_page_images()
    pic = doc.pictures[0]
    pic.meta = None
    pic.image = ImageRef.from_pil(Image.new("RGB", (900, 500), "gray"), dpi=72)
    twin = doc.add_picture(prov=prov(4, 400, 700))
    twin.image = ImageRef.from_pil(Image.new("RGB", (900, 500), "gray"), dpi=72)   # identical image
    fa = rv.FigureAnalysis(image_readable=True, figure_type="RESULT_CHART",
                           description="FooNet beats Marker on OmniDocBench.",
                           data_points=[rv.DataPoint(entity="FooNet", metric="edit distance",
                                                     dataset="OmniDocBench", value="0.054")])
    stub = StubLLM({"FigureAnalysis": fa})
    records, stats = rv.process_figures(doc, stub, "FooNet", None)
    assert stats["described"] == 1 and stats["duplicates"] == 1 and len(stub.calls) == 1
    text = pic.meta.description.text
    assert text.startswith("[RESULT_CHART]\n") and "Values shown: FooNet" in text
    assert "[KV: FooNet|edit distance|OmniDocBench=0.054]" in text

    for i in range(3):
        doc.add_text(label=DocItemLabel.FORMULA, text="garbled", prov=prov(2, 520 + i * 40, 550 + i * 40))
    batch = lambda imgs: rv.FormulaBatch(formulas=[rv.FormulaLatex(index=i, latex=f"x_{i}") for i in range(len(imgs))])
    stub2 = StubLLM({"FormulaBatch": batch})
    rep = rv.process_formulas(doc, stub2)
    assert rep["transcribed"] == 3 and stub2.calls == [("FormulaBatch", 3)]


if __name__ == "__main__":
    import sys
    import traceback
    failed = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


def _cross_page_paragraph(d, text: str, split_at: int):
    """A paragraph docling merged across pages 1-2: two provs with charspans, as docling writes them."""
    p1, p2 = prov(1, 700, 760), prov(2, 40, 90)
    p1.charspan, p2.charspan = (0, split_at - 1), (split_at, len(text))
    item = d.add_text(label=DocItemLabel.TEXT, text=text, prov=p1)
    item.prov.append(p2)
    return item


def test_split_glued_captions_restores_a_caption_merged_across_a_page_break():
    # DeepSeek-OCR p.8-9 without OCR: the paragraph ending page 8 and the Figure 6 caption opening
    # page 9 became one text item, so the figure lost its caption (FYP-46).
    d = DoclingDocument(name="glued-caption")
    for n in (1, 2):
        d.add_page(page_no=n, size=Size(width=600, height=H))
    head = "For chart data, following OneChart, we use pyecharts and matplotlib"
    cap = "Figure 6 | For charts, we use HTML table format as labels."
    item = _cross_page_paragraph(d, f"{head} {cap}", len(head) + 1)
    d.add_picture(prov=prov(2, 100, 300))

    fixes = du.split_glued_captions(d)
    assert fixes == [{"text": item.self_ref, "caption": cap}]
    assert du.split_glued_captions(d) == []                                  # idempotent
    assert item.text == head and [p.page_no for p in item.prov] == [1]
    new = d.texts[1]
    assert new.text == cap and new.prov[0].page_no == 2 and new.prov[0].charspan == (0, len(cap))
    du.attach_orphan_captions(d)
    assert du.caption_of(d.pictures[0], d) == cap


def test_split_glued_captions_leaves_in_sentence_mentions_and_single_page_text():
    d = DoclingDocument(name="no-split")
    for n in (1, 2):
        d.add_page(page_no=n, size=Size(width=600, height=H))
    head = "The model is trained in two stages, as"
    tail = "shown in Figure 6 | the left panel, and then fine-tuned."   # page 2 does not START with a caption
    _cross_page_paragraph(d, f"{head} {tail}", len(head) + 1)
    d.add_text(label=DocItemLabel.TEXT, text="We use matplotlib Figure 7 | Charts.", prov=prov(1, 100, 120))
    assert du.split_glued_captions(d) == []
    assert len(d.texts) == 2


def _transposed_table_graph(metric):
    # ViT Table 2: datasets as rows, models as columns, the metric only in the caption ("the accuracies")
    d = DoclingDocument(name="transposed")
    d.add_page(page_no=1, size=Size(width=600, height=H))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 40, 60), text="FooNet reaches a high accuracy on ImageNet.")
    d.add_text(label=DocItemLabel.TEXT, prov=prov(1, 100, 120),
               text="Table 2: Comparison on image benchmarks. We report the accuracies of each model.")
    d.add_table(data=grid_table([["", "Ours (FooNet-H)", "BiT-L (ResNet152x4)"], ["ImageNet", "88.55", "87.54"],
                                 ["CIFAR-10", "99.50", "99.37"]]), prov=prov(1, 130, 300))
    du.attach_orphan_captions(d)
    chunks, _, views = kg_v2.build_chunks(d)
    windows = kg_v2.build_windows(chunks)
    view = next(iter(views.values()))
    col = lambda i: {"index": i, "role": "metric", "metric": metric, "dataset": "",
                     "setting": " ".join(view.header_paths[i]), "higher_is_better": "yes"}
    ex = {w.id: {"kind": "table", "row_kind": "dataset", "subject_model": "FooNet", "table_dataset": "",
                 "entities": [], "columns": [{"index": 0, "role": "label", "metric": "", "dataset": "", "setting": "",
                                              "higher_is_better": "unknown"}, col(1), col(2)]}
          for w in windows if w.kind == "table"}
    ex.update({w.id: {"kind": "text", "entities": [{"name": "accuracy", "type": "METRIC"}], "relations": []}
               for w in windows if w.kind == "text"})
    _, rels, _ = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    return [r for r in rels if r["type"] == "SCORED_ON"]


def test_a_metric_named_in_the_other_number_of_its_word_is_grounded():
    scored = _transposed_table_graph("accuracy")  # the caption says "accuracies"
    assert {r["tgt"] for r in scored} == {"accuracy"} and len(scored) == 4
    resolver = kg_v2.EntityResolver("")
    assert kg_v2.metric_grounded(resolver, "accuracy", "the accuracies")
    assert kg_v2.metric_grounded(resolver, "F1 scores", "an F1 score of")
    assert kg_v2.metric_grounded(resolver, "BLEU", "BLEUs")
    assert not kg_v2.metric_grounded(resolver, "recall", "precision only")
