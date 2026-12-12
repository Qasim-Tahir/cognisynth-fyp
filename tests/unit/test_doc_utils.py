"""doc_utils: section parsing, table views and serialisation, markdown contract (stage 1 helpers)."""

from __future__ import annotations

import re

import pytest
from docling_core.types.doc import DocItemLabel

import doc_utils as du
from tests.fixtures.docs import describe, grid_table, make_doc, new_doc, prov


# ─────────────────────────────────────────────
# Sections
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("text", "in_appendix", "expected"),
    [
        ("3 Method", False, ("3", "Method", 1)),
        ("3.2 Encoder", False, ("3.2", "Encoder", 2)),
        ("3.2.1. Window attention", False, ("3.2.1", "Window attention", 3)),
        ("12 Conclusion", False, ("12", "Conclusion", 1)),
        ("A.1 Proofs", False, ("A.1", "Proofs", 2)),
        ("B Extra results", True, ("B", "Extra results", 1)),
        ("A Study of Things", False, (None, "A Study of Things", None)),  # not appendix "A"
        ("100 Days of Code", False, (None, "100 Days of Code", None)),  # 3-digit numbers are not headings
        ("Introduction", False, (None, "Introduction", None)),
        ("", False, (None, "", None)),
    ],
)
def test_parse_heading(text, in_appendix, expected):
    assert du.parse_heading(text, in_appendix) == expected


@pytest.mark.parametrize(
    ("title", "role"),
    [
        ("6 References", "references"),
        ("Bibliography", "references"),
        ("Acknowledgements", "acknowledgments"),
        ("Table of Contents", "contents"),
        ("Appendix A", "appendix"),
        ("Abstract", "abstract"),
        ("1 Introduction", "introduction"),
        ("2 Related Work", "related_work"),
        ("7 Limitations", "limitations"),
        ("8 Conclusion and Future Work", "conclusion"),
        ("5 Discussion", "discussion"),
        ("4 Experimental Setup", "experiments"),
        ("4.3 Ablation Study", "results"),
        ("3.4 Training Details", "training"),
        ("3.1 Dataset Construction", "data"),
        ("3 Proposed Architecture", "method"),
        ("Hello World", None),
    ],
)
def test_classify_section(title, role):
    assert du.classify_section(title) == role


@pytest.mark.parametrize(
    ("text", "ratio", "inside", "pseudo"),
    [
        ("", 0.0, False, True),
        ("3 Method", 0.9, True, True),  # inside a picture's box
        ("x" * 151, 0.0, False, True),  # implausibly long
        ("<image> grounding", 0.0, False, True),
        ("see https://example.org", 0.0, False, True),
        ("Result", 0.9, False, True),  # unnumbered in a numbered paper
        ("References", 0.9, False, False),  # standard unnumbered heading
        ("Result", 0.2, False, False),  # paper does not number headings
        ("3 Method", 0.9, False, False),
    ],
)
def test_is_pseudo_heading(text, ratio, inside, pseudo):
    assert du.is_pseudo_heading(text, ratio, inside) is pseudo


def test_section_index_hierarchy_and_item_mapping():
    doc = make_doc()
    sections, item_section, pseudo = du.build_section_index(doc)
    assert sections[0].id == "sec_000" and sections[0].title == "Front Matter"
    ids = [s.id for s in sections]
    assert ids == [f"sec_{i:03d}" for i in range(len(sections))]  # deterministic ids
    by_title = {s.title: s for s in sections}
    assert by_title["2.1 Encoder"].parent_id == by_title["2 Method"].id
    assert by_title["3 Experiments"].parent_id is None
    # every body item is mapped to a section, pseudo-headings to the enclosing one
    assert all(ref in item_section for ref in pseudo)
    assert {item_section[r] for r in pseudo} == {by_title["2.1 Encoder"].id}


def test_subsections_of_results_and_conclusion_keep_the_parent_role():
    # "5.2 EfficientNetB7 with fine-tuned U-Net decoder" reports results although "fine-tuned"
    # reads as training; "4.1 Exploration of training with noisy data" is future work.
    d = new_doc("roles")
    for i, title in enumerate(
        [
            "3 Experiments",
            "3.1 Training procedure",
            "5 Results",
            "5.2 EfficientNetB7 with fine-tuned U-Net decoder",
            "5.3 Model Variations",
            "6 Future Directions",
            "6.1 Exploration of training with noisy data",
            "6.2 Use of ensemble methods",
            "References",
        ]
    ):
        d.add_heading(text=title, prov=prov(1, 10 + 20 * i, 20 + 20 * i))
    roles = {s.title: s.role for s in du.build_section_index(d)[0]}
    assert roles["3.1 Training procedure"] == "training"  # an experiments parent does not override
    assert roles["5.2 EfficientNetB7 with fine-tuned U-Net decoder"] == "results"
    assert roles["5.3 Model Variations"] == "results"
    assert roles["6.1 Exploration of training with noisy data"] == "conclusion"
    assert roles["6.2 Use of ensemble methods"] == "conclusion"
    assert roles["References"] == "references"


def test_section_index_of_empty_document_has_only_front_matter():
    sections, item_section, pseudo = du.build_section_index(new_doc("empty"))
    assert [s.title for s in sections] == ["Front Matter"]
    assert item_section == {} and pseudo == set()


def test_detect_title_prefers_title_then_heading_then_fallback():
    assert du.detect_title(make_doc()).startswith("FooNet")
    d = new_doc("x")
    d.add_heading(text="1 Only a Heading", prov=prov(1, 10, 20))
    assert du.detect_title(d) == "1 Only a Heading"
    assert du.detect_title(new_doc("stem-name"), fallback="fb") == "fb"
    assert du.detect_title(new_doc("stem-name")) == "stem-name"


def test_detect_title_skips_a_front_matter_label_above_the_title():
    # Springer prints "ORIGINAL PAPER" and Elsevier "Highlights" above the title; Docling
    # labels both as headings. The title is the tallest heading before the abstract.
    for label in ("ORIGINAL PAPER", "Highlights"):
        d = new_doc("x", pages=2)
        d.add_heading(text=label, prov=prov(1, 20, 30))
        d.add_heading(text="Weighted ensembles for salt segmentation", prov=prov(1, 40, 80))
        d.add_heading(text="Abstract", prov=prov(1, 90, 100))
        d.add_heading(text="A Much Taller Figure Heading Later", prov=prov(2, 10, 200))
        assert du.detect_title(d) == "Weighted ensembles for salt segmentation"


# ─────────────────────────────────────────────
# Cells and numbers
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("text", "numeric"),
    [
        ("96.5%", True),
        ("10.5 ×", True),
        ("1,234", True),
        ("-0.5", True),
        ("(12.3)", True),
        ("21.45 ± 0.07", True),
        ("71.2 +/- 1.3", True),
        ("0.91 (± 0.01)", True),
        ("10.5\x15", True),  # PDF glyph mapped to a control code
        ("", False),
        ("-", False),
        ("N/A", False),
        ("0.609 0.116", False),
        ("512 64 resize", False),
        # Scientific notation is not a result cell: learning-rate columns never become SCORED_ON edges.
        ("1e-4", False),
    ],
)
def test_is_numeric_cell(text, numeric):
    assert du.is_numeric_cell(text) is numeric


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("1200-1300 tokens", ["1200", "1300"]),  # a range, not a negative number
        ("-0.5 and −2", ["-0.5", "-2"]),
        ("1,234,567 pages", ["1234567"]),
        ("no numbers here", []),
        ("", []),
        (None, []),
    ],
)
def test_numeric_tokens(text, tokens):
    assert du.numeric_tokens(text) == tokens


@pytest.mark.parametrize(
    ("text", "joined"),
    [
        ("1\u202f853 tokens", "1853 tokens"),  # narrow no-break space (gpt-oss)
        ("1\u2009853 and 1\u00a0853", "1853 and 1853"),  # thin, no-break
        ("1 853 tokens", "1853 tokens"),  # plain space before exactly three digits
        ("1 234 567 pages", "1234567 pages"),
        ("a 1\u202f000\u2011word document", "a 1000\u2011word document"),
        ("64 25 tokens", "64 25 tokens"),  # not three digits
        ("1234 567", "1234 567"),  # the first group is too long
        ("0.258 100", "0.258 100"),  # a decimal is not a group
        ("12 3456", "12 3456"),  # four digits follow
    ],
)
def test_join_digit_groups(text, joined):
    assert du.join_digit_groups(text) == joined


def test_join_digit_groups_can_leave_plain_spaces():
    assert du.join_digit_groups("1\u202f853 and 1 853", plain=False) == "1853 and 1 853"
    assert du.join_digit_groups("1\u202f234\u202f567 x", plain=False, sep=",") == "1,234,567 x"  # same length


@pytest.mark.parametrize(
    ("orig", "new", "agreement"),
    [
        ("0.085 0.609 0.116", "0.085 0.609", 1.0),
        ("0.085 0.609", "0.085 0.999", 0.5),
        ("97.30", "97.3", 1.0),  # trailing zeros are equivalent
        ("1 2 3", "", 0.0),  # nothing to compare → 0, never a division error
        ("", "4 5", 0.0),
    ],
)
def test_number_agreement(orig, new, agreement):
    assert du.number_agreement(orig, new) == pytest.approx(agreement)


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        ("GPT-4 [12] is strong", "GPT-4 is strong"),
        ("BERT [3, 5–7].", "BERT."),
        ("no citation", "no citation"),
        (None, ""),
    ],
)
def test_strip_citations(text, clean):
    assert du.strip_citations(text) == clean


def test_rerank_passage_collapses_math_and_caps_length():
    p = du.rerank_passage("Bound $$\\sum_i x_i$$ holds. [KV: a=b]", "B.1 Proof")
    assert p == "B.1 Proof: Bound [equation] holds."
    assert len(du.rerank_passage("word " * 1000, max_chars=200)) == 200
    assert du.rerank_passage(None) == ""


# ─────────────────────────────────────────────
# Table views
# ─────────────────────────────────────────────
def _table_doc(rows, header_rows=1, caption: str | None = None):
    d = new_doc("t")
    if caption:
        d.add_text(label=DocItemLabel.TEXT, text=caption, prov=prov(1, 40, 50))
    t = d.add_table(data=grid_table(rows, header_rows=header_rows), prov=prov(1, 60, 300))
    return d, t


def test_table_view_basic_columns_rows_and_label_column():
    d, t = _table_doc([["Model", "BLEU", "Params"], ["Transformer", "28.4", "213M"], ["ConvS2S", "26.4", "-"]])
    v = du.build_table_view(t, d)
    assert v.columns == ["Model", "BLEU", "Params"]
    assert v.rows == [["Transformer", "28.4", "213M"], ["ConvS2S", "26.4", "-"]]
    assert v.label_col == 0 and v.row_groups == ["", ""] and v.pages == [1]
    assert not v.is_toc and v.quality_flags == []


def test_table_view_without_header_is_flagged():
    d, t = _table_doc([["1.0", "2.0", "3.0"], ["4.0", "5.0", "6.0"]], header_rows=0)
    v = du.build_table_view(t, d)
    assert v.columns == ["col1", "col2", "col3"]
    assert "no_header" in v.quality_flags


def test_single_row_table_has_no_header_rows():
    d, t = _table_doc([["only", "row"]], header_rows=0)
    assert du._header_row_count(t.data.grid) == 0
    assert du.build_table_view(t, d).rows == [["only", "row"]]


def test_toc_table_detected_by_dot_leaders():
    d, t = _table_doc([["1 Intro . . . . . .", "3"], ["2 Method . . . . .", "5"]], header_rows=0)
    assert du.build_table_view(t, d).is_toc
    assert du.remove_toc_tables(d) == 1 and d.tables == []


LORA_T4_HEADER = ["Model&Method", "# Trainable Parameters", "WikiSQL Acc. (%)", "MNLI-m Acc. (%)", "SAMSum R1/R2/RL"]
# LoRA Table 4 as TableFormer read it: the FT/BitFit boundary drawn too low, BitFit's 91.0 stacked above.
LORA_T4_DRIFT = [
    ["GPT-3 (FT) GPT-3", "175,255.8M", "73.8", "89.5 91.0", "52.0/28.0/44.5"],
    ["(BitFit)", "14.2M", "71.3", "", "51.3/27.4/43.5"],
    ["GPT-3 (PreEmbed)", "3.2M", "63.1", "88.6", "48.3/24.2/40.5"],
]


def test_table_view_splits_rows_stacked_by_a_low_boundary():
    d, t = _table_doc([LORA_T4_HEADER, *LORA_T4_DRIFT])
    v = du.build_table_view(t, d)
    assert v.rows == [
        ["GPT-3 (FT)", "175,255.8M", "73.8", "89.5", "52.0/28.0/44.5"],
        ["GPT-3 (BitFit)", "14.2M", "71.3", "91.0", "51.3/27.4/43.5"],
        ["GPT-3 (PreEmbed)", "3.2M", "63.1", "88.6", "48.3/24.2/40.5"],
    ]
    assert "merged_cells" not in v.quality_flags


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].__setitem__(0, "GPT-3 (FT)"),  # no label drift
        lambda rows: rows[1].__setitem__(0, "GPT-3 (BitFit)"),  # lower label is not a fragment
        lambda rows: rows[1].__setitem__(3, "90.0"),  # the cell below is filled
        lambda rows: rows[1].__setitem__(2, ""),  # the row below misses another value too
        lambda rows: rows[0].__setitem__(3, "89.5 91.0 92.0"),  # three numbers
        lambda rows: rows[2].__setitem__(3, "88.6 87.1"),  # the column holds merged pairs elsewhere
    ],
    ids=["no-drift", "full-lower-label", "lower-filled", "lower-incomplete", "three-numbers", "column-merge"],
)
def test_split_stacked_rows_needs_every_sign(change):
    rows = [list(r) for r in LORA_T4_DRIFT]
    change(rows)
    before = [list(r) for r in rows]
    assert du.split_stacked_rows(rows, 0) == 0
    assert rows == before


def test_split_stacked_rows_stays_inside_a_row_group():
    rows = [list(r) for r in LORA_T4_DRIFT]
    assert du.split_stacked_rows(rows, 0, ["A", "B", "B"]) == 0
    assert du.split_stacked_rows(rows, 0, ["A", "A", "A"]) == 1
    assert rows[1][:4] == ["GPT-3 (BitFit)", "14.2M", "71.3", "91.0"]


def test_sparse_rows_flag():
    # fewer than half of the 5 columns filled in every body row → TableFormer misaligned the cells
    rows = [["Model", "a", "b", "c", "d"]] + [[f"m{i}", "1.0", "", "", ""] for i in range(5)]
    d, t = _table_doc(rows)
    assert "sparse_rows" in du.build_table_view(t, d).quality_flags


def test_linearize_row_and_table_chunks_repeat_header():
    view = du.TableView(
        ref="#/tables/0",
        label="Table 2",
        caption="Table 2: BLEU scores.",
        pages=[3],
        header_paths=[["Model"], ["EN-DE"], ["EN-FR"]],
        rows=[[f"Model{i} [{i}]", f"{20 + i}.1", ""] for i in range(40)],
        row_groups=["Baselines"] * 40,
    )
    assert du.linearize_row(view, 0) == "Model0 (group: Baselines) — EN-DE: 20.1"  # empty cell skipped
    chunks = du.table_text_chunks(view, max_chars=400)
    assert len(chunks) > 1
    for text, _first, _last in chunks:
        assert text.startswith("Table 2: Table 2: BLEU scores.\nColumns: Model | EN-DE | EN-FR")
        assert len(text) <= 400 + 100  # one row may overflow the budget, not more
    # row ranges are contiguous and cover every row exactly once
    assert chunks[0][1] == 0 and chunks[-1][2] == 40
    assert all(chunks[i][2] == chunks[i + 1][1] for i in range(len(chunks) - 1))


def test_table_chunks_of_an_empty_table_still_carry_the_header():
    view = du.TableView(
        ref="#/tables/0", label="", caption="", pages=[], header_paths=[["A"], ["B"]], rows=[], row_groups=[]
    )
    assert du.table_text_chunks(view) == [("Columns: A | B", 0, 0)]


def test_render_table_markdown_escapes_pipes_and_adds_group_column():
    view = du.TableView(
        ref="r",
        label="",
        caption="Table 1: x",
        pages=[1],
        header_paths=[["a|b"], ["c"]],
        rows=[["v|1", "2"]],
        row_groups=["G"],
        footnotes=["* note"],
    )
    md = du.render_table_markdown(view)
    assert md.splitlines()[0] == "Table 1: x"
    assert "| Group | a\\|b | c |" in md and "| G | v\\|1 | 2 |" in md and md.endswith("* note")


def test_table_data_round_trip_preserves_paths_and_groups():
    paths = [["Model"], ["EN", "text"], ["EN", "table"]]
    rows = [["A", "0.1", "0.2"], ["B", "0.3", "0.4"]]
    d = new_doc("rt")
    t = d.add_table(data=du.table_data_from_paths(paths, rows, ["G1", "G2"]), prov=prov(1, 50, 300))
    v = du.build_table_view(t, d)
    assert v.header_paths == paths and v.rows == rows and v.row_groups == ["G1", "G2"]


def test_table_mentions_skip_the_caption_itself():
    view = du.TableView(ref="r", label="Table 4", caption="", pages=[], header_paths=[], rows=[], row_groups=[])
    text = "Table 4: Edit distances. As shown in Table 4, slides are easy. Table 40 is unrelated."
    assert du.table_mentions(view, text) == ["As shown in Table 4, slides are easy."]
    no_label = du.TableView(ref="r", label="", caption="", pages=[], header_paths=[], rows=[], row_groups=[])
    assert du.table_mentions(no_label, text) == []


# ─────────────────────────────────────────────
# Markdown (server.js /api/figures contract)
# ─────────────────────────────────────────────
def test_markdown_figure_block_matches_server_regex_and_order():
    d = new_doc("figs")
    for i, desc in enumerate(["[RESULT_CHART]\nBars.", None, "[ARCHITECTURE_DIAGRAM]\nBoxes."]):
        pic = d.add_picture(prov=prov(1, 50 + 100 * i, 120 + 100 * i))
        if desc:
            describe(pic, desc)
    md = du.render_markdown(d, {}, set())
    tags = re.findall(r"\[([A-Z_]{4,})\]\n([\s\S]*?)\n<!-- image -->", md)
    assert [t for t, _ in tags] == ["RESULT_CHART", "ARCHITECTURE_DIAGRAM"]
    assert md.count("<!-- image -->") == 3  # undescribed pictures keep their marker


def test_markdown_demotes_pseudo_headings_and_renders_formulas_and_lists():
    d = new_doc("md")
    d.add_heading(text="2 Method", prov=prov(1, 10, 20))
    h = d.add_heading(text="Result", prov=prov(1, 30, 40))
    d.add_text(label=DocItemLabel.FORMULA, text="E = mc^2", prov=prov(1, 50, 60))
    d.add_text(label=DocItemLabel.LIST_ITEM, text="first", prov=prov(1, 70, 80))
    md = du.render_markdown(d, {}, {h.self_ref})
    assert "## 2 Method" in md and "\nResult\n" in md and "## Result" not in md
    assert "$$\nE = mc^2\n$$" in md and "- first" in md


def test_picture_description_of_undescribed_picture_is_empty():
    d = new_doc("p")
    assert du.picture_description(d.add_picture(prov=prov(1, 10, 100))) == ""


def test_detect_title_skips_front_matter_headings_such_as_highlights():
    d = new_doc("stem-name")
    d.add_heading(text="Highlights", prov=prov(1, 10, 20))
    d.add_heading(text="A Comprehensive Review of Foo", prov=prov(1, 30, 40))
    assert du.detect_title(d) == "A Comprehensive Review of Foo"
    only = new_doc("stem-name")
    only.add_heading(text="Abstract", prov=prov(1, 10, 20))
    assert du.detect_title(only, fallback="fb") == "fb"
