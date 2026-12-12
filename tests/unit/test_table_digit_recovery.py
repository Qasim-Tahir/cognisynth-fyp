"""Table digit recovery needs independent row evidence and preserves trusted values."""

import pytest
from PIL import Image

import doc_utils as du
import richy_v2 as rv
from tests.fixtures.docs import new_doc, prov
from tests.fixtures.fakes import StubLLM


def table_case(rows):
    doc = new_doc("recovery")
    table = doc.add_table(data=du.table_data_from_paths([["Model"], ["Accuracy"]], rows), prov=prov(1, 50, 300))
    view = du.TableView(table.self_ref, "", "", [1], [["Model"], ["Accuracy"]], rows, [""] * len(rows))
    view.quality_flags = ["sparse_rows"]
    return doc, table, view


def reply(rows):
    return rv.RepairedTable(
        readable=True,
        columns=[rv.HeaderPath(path=["Model"]), rv.HeaderPath(path=["Accuracy"])],
        rows=[rv.RepairedRow(group="", cells=row) for row in rows],
    )


def repair(monkeypatch, before, after, ocr_lines):
    doc, table, view = table_case(before)
    original = table.data
    monkeypatch.setattr(rv, "_table_images", lambda *args: [Image.new("RGB", (600, 200), "white")])
    calls = []

    def ocr(images):
        calls.append(len(images))
        return ocr_lines

    monkeypatch.setattr(rv, "_ocr_table_lines", ocr)
    llm = StubLLM({"RepairedTable": reply(after)})
    result = rv.repair_table(table, view, doc, llm)
    assert len(calls) <= 1
    assert len(llm.calls) <= 2
    return result, table, original


def test_empty_digits_can_be_recovered_from_independent_image_evidence(monkeypatch):
    out, table, original = repair(monkeypatch, [["FooNet", ""]], [["FooNet", "97.3"]], ["FooNet 97.3"])
    assert out["accepted"] and table.data is not original
    assert out["validation"]["mode"] == "digit_recovery"
    assert out["validation"]["rows"][0]["status"] == "ocr_corroborated"


def test_corrupt_digit_recovery_preserves_other_trusted_rows(monkeypatch):
    out, _, _ = repair(
        monkeypatch,
        [["FooNet", "9?.3"], ["BarNet", "88.1"]],
        [["FooNet", "97.3"], ["BarNet", "88.1"]],
        ["FooNet 97.3", "BarNet 88.1"],
    )
    assert out["accepted"]
    assert out["validation"]["rows"][1]["status"] == "preserved"


@pytest.mark.parametrize(
    "before,after,ocr",
    [
        ([["FooNet", ""]], [["FooNet", "99.9"]], ["FooNet 97.3"]),
        ([["FooNet", "97.3"], ["BarNet", "88.1"]], [["FooNet", "97.3"]], ["FooNet 97.3"]),
        ([["FooNet", "97.3"]], [["FooNet", "99.9"]], ["FooNet 99.9"]),
    ],
)
def test_invented_values_missing_rows_and_trusted_digit_changes_are_rejected(monkeypatch, before, after, ocr):
    out, table, original = repair(monkeypatch, before, after, ocr)
    assert not out["accepted"] and table.data is original
    assert out["validation"]["uncertain_cells"] or out["validation"]["missing_rows"]


def test_repeated_values_keep_row_identity_and_multiplicity():
    view = du.TableView(
        "t", "", "", [1], [["Model"], ["A"], ["B"]], [["FooNet", "7", "7"], ["BarNet", "8", "9"]], ["", ""]
    )
    out = du.validate_table_repair(view, [["FooNet", "7", "8"], ["BarNet", "7", "9"]])
    assert not out["accepted"]
    assert out["rows"][0]["original_numbers"] == ["7", "7"]
    assert out["rows"][0]["proposed_numbers"] == ["7", "8"]


def test_uncorroborated_recovery_records_cell_reason(monkeypatch):
    out, _, _ = repair(monkeypatch, [["FooNet", ""]], [["FooNet", "97.3"]], [])
    assert not out["accepted"]
    cell = out["validation"]["uncertain_cells"][0]
    assert cell["row"] == 0 and cell["column"] == 1
    assert "OCR" in cell["reason"]


def test_independent_local_ocr_pass_is_bounded_and_receives_image_bytes(monkeypatch):
    import types

    calls = []
    monkeypatch.setattr(rv.shutil, "which", lambda name: "/local/tesseract")

    def run(args, **kwargs):
        assert args == ["/local/tesseract", "stdin", "stdout", "--psm", "6"]
        assert kwargs["input"].startswith(b"\x89PNG")
        assert kwargs["timeout"] == 10
        calls.append(args)
        return types.SimpleNamespace(stdout=b"Model Accuracy\nFooNet 97.3\n")

    monkeypatch.setattr(rv.subprocess, "run", run)
    lines = rv._ocr_table_lines([Image.new("RGB", (600, 200), "white")] * 8)
    assert any(line == "FooNet 97.3" for line in lines)
    assert len(calls) == 4


def test_swapped_numeric_metric_cells_are_rejected_even_when_multiset_matches():
    view = du.TableView("t", "", "", [1], [["Model"], ["Precision"], ["Recall"]], [["FooNet", "97.3", "88.1"]], [""])
    out = du.validate_table_repair(view, [["FooNet", "88.1", "97.3"]])
    assert not out["accepted"]
    assert out["uncertain_cells"]


def test_numeric_cell_cannot_move_to_a_different_empty_metric_column():
    view = du.TableView("t", "", "", [1], [["Model"], ["Precision"], ["Recall"]], [["FooNet", "97.3", ""]], [""])
    out = du.validate_table_repair(view, [["FooNet", "", "97.3"]])
    assert not out["accepted"]
    assert out["cell_alignment"][0]["original_column"] == 1


def test_ocr_line_without_unit_cannot_corroborate_percentage_recovery(monkeypatch):
    out, _, _ = repair(monkeypatch, [["FooNet", ""]], [["FooNet", "97.3%"]], ["FooNet 97.3"])
    assert not out["accepted"]


def test_empty_result_column_triggers_recovery_in_the_normal_table_stage(monkeypatch):
    doc, _, _ = table_case([["FooNet", ""]])
    monkeypatch.setattr(rv, "_table_images", lambda *args: [Image.new("RGB", (600, 200), "white")])
    monkeypatch.setattr(rv, "_ocr_table_lines", lambda images: ["FooNet 97.3"])
    views, report = rv.process_tables(doc, StubLLM({"RepairedTable": reply([["FooNet", "97.3"]])}), repair=True)
    assert report["repairs"][0]["accepted"]
    assert next(iter(views.values())).rows == [["FooNet", "97.3"]]


# ── Flattened powers (2026-11-15: Attention Table 2, "3.3 · 1018" for 3.3 × 10^18) ──────────────────
def test_latex_and_control_code_multiplication_signs_become_plain_scientific_cells():
    assert du.normalise_repaired_cell("2.3 \\cdot 10^{19}") == "2.3 × 10^19"
    assert du.normalise_repaired_cell("$1.0 \\times 10^{20}$") == "1.0 × 10^20"
    assert du.normalise_repaired_cell("9.6 \x14 10^{18}") == "9.6 × 10^18"
    assert du.normalise_repaired_cell("27.3") == "27.3"
    assert du.parse_result_quantity(du.normalise_repaired_cell("3.3 \\cdot 10^{18}")).scientific


def test_a_power_is_restored_only_with_the_text_layers_own_digits():
    assert du.restores_exponent("3.3 · 1018", "3.3 × 10^18")
    assert not du.restores_exponent("3.3 · 1018", "3.3 × 10^19")  # a changed digit is new, not restored
    assert not du.restores_exponent("3.3 · 1018", "33 × 10^17")  # same digits, but no longer a power of ten read
    assert not du.restores_exponent("27.3", "2.73 × 10^1")  # nothing was flattened


def flops_view():
    paths = [["Model"], ["BLEU"], ["Training Cost (FLOPs)"]]
    rows = [["BaseNet", "27.3", "3.3 · 1018"], ["BigNet", "28.4", "2.3 · 1019"]]
    return du.TableView("t", "", "", [1], paths, rows, ["", ""])


def test_restored_powers_validate_as_preserved_cells_without_ocr():
    out = du.validate_table_repair(
        flops_view(), [["BaseNet", "27.3", "3.3 × 10^18"], ["BigNet", "28.4", "2.3 × 10^19"]]
    )
    assert out["accepted"] and out["mode"] == "structural" and not out["needs_ocr"]
    assert [c["value"] for c in out["restored_exponents"]] == ["3.3 × 10^18", "2.3 × 10^19"]
    changed = du.validate_table_repair(
        flops_view(), [["BaseNet", "27.3", "3.3 × 10^18"], ["BigNet", "28.4", "2.4 × 10^19"]]
    )
    assert not changed["accepted"] and len(changed["restored_exponents"]) == 1


def test_repair_with_latex_powers_is_accepted_and_written(monkeypatch):
    paths = [["Model"], ["BLEU"], ["Training Cost (FLOPs)"]]
    before = [["BaseNet", "27.3", "3.3 · 1018"], ["BigNet", "28.4", "2.3 · 1019"]]
    doc = new_doc("flops")
    table = doc.add_table(data=du.table_data_from_paths(paths, before), prov=prov(1, 50, 300))
    view = du.TableView(table.self_ref, "", "", [1], paths, before, ["", ""])
    view.quality_flags = ["ambiguous_exponent"]
    monkeypatch.setattr(rv, "_table_images", lambda *args: [Image.new("RGB", (600, 200), "white")])
    monkeypatch.setattr(rv, "_ocr_table_lines", lambda images: [])
    latex = rv.RepairedTable(
        readable=True,
        columns=[rv.HeaderPath(path=p) for p in paths],
        rows=[
            rv.RepairedRow(group="", cells=["BaseNet", "27.3", "3.3 \\cdot 10^{18}"]),
            rv.RepairedRow(group="", cells=["BigNet", "28.4", "2.3 \\cdot 10^{19}"]),
        ],
    )
    llm = StubLLM({"RepairedTable": latex})
    out = rv.repair_table(table, view, doc, llm)
    assert out["accepted"] and len(llm.calls) == 1 and out["number_agreement"] == 1.0
    cells = {c.text for c in table.data.table_cells}
    assert {"3.3 × 10^18", "2.3 × 10^19"} <= cells


# ── Spanning cells (2026-11-18: Attention Table 2, one Transformer cost centred under EN-DE and EN-FR) ────
# Docling's grid repeats a spanning cell in every column it covers; the repair once kept one copy.
SPAN_PATHS = [["Model"], ["BLEU", "EN-DE"], ["Cost", "EN-DE"], ["Cost", "EN-FR"]]
SPAN_BEFORE = [["BaseNet", "27.3", "3.3 · 1018", "3.3 · 1018"], ["OtherNet", "24.6", "2.3 · 1019", "1.4 · 1020"]]


def span_view():
    return du.TableView("t", "", "", [1], SPAN_PATHS, [list(r) for r in SPAN_BEFORE], ["", ""])


def test_a_filled_cell_that_the_repair_empties_is_uncertain():
    out = du.validate_table_repair(
        span_view(),
        [["BaseNet", "27.3", "", "3.3 × 10^18"], ["OtherNet", "24.6", "2.3 × 10^19", "1.4 × 10^20"]],
    )
    assert not out["accepted"]
    assert [(c["row"], c["column"]) for c in out["uncertain_cells"] if not c["value"]] == [(0, 2)]


def test_a_dropped_copy_of_a_spanning_value_is_restored_from_the_kept_copy():
    rows = [["BaseNet", "27.3", "", "3.3 × 10^18"], ["OtherNet", "24.6", "2.3 × 10^19", "1.4 × 10^20"]]
    filled, fills = du.restore_spanned_copies(span_view(), rows, SPAN_PATHS)
    assert filled[0] == ["BaseNet", "27.3", "3.3 × 10^18", "3.3 × 10^18"]
    assert filled[1] == rows[1]
    assert fills == [{"row": 0, "column": 2, "from_column": 3, "value": "3.3 × 10^18"}]
    assert du.validate_table_repair(span_view(), filled, header_paths=SPAN_PATHS)["accepted"]


@pytest.mark.parametrize(
    "rows",
    [
        # the kept copy changed its digits: nothing to copy from
        [["BaseNet", "27.3", "", "3.4 × 10^18"], ["OtherNet", "24.6", "2.3 × 10^19", "1.4 × 10^20"]],
        # different originals in the two columns: a value moved, it was not a span
        [["BaseNet", "27.3", "3.3 × 10^18", "3.3 × 10^18"], ["OtherNet", "24.6", "", "1.4 × 10^20"]],
    ],
)
def test_only_a_duplicated_original_value_is_copied(rows):
    filled, fills = du.restore_spanned_copies(span_view(), rows, SPAN_PATHS)
    assert filled == rows and fills == []


def test_repair_that_keeps_one_copy_of_a_spanning_value_writes_both(monkeypatch):
    doc = new_doc("span")
    table = doc.add_table(data=du.table_data_from_paths(SPAN_PATHS, SPAN_BEFORE), prov=prov(1, 50, 300))
    view = span_view()
    view.ref = table.self_ref
    view.quality_flags = ["ambiguous_exponent"]
    monkeypatch.setattr(rv, "_table_images", lambda *args: [Image.new("RGB", (600, 200), "white")])
    monkeypatch.setattr(rv, "_ocr_table_lines", lambda images: [])
    one_copy = rv.RepairedTable(
        readable=True,
        columns=[rv.HeaderPath(path=p) for p in SPAN_PATHS],
        rows=[
            rv.RepairedRow(group="", cells=["BaseNet", "27.3", "", "3.3 \\cdot 10^{18}"]),
            rv.RepairedRow(group="", cells=["OtherNet", "24.6", "2.3 \\cdot 10^{19}", "1.4 \\cdot 10^{20}"]),
        ],
    )
    llm = StubLLM({"RepairedTable": one_copy})
    out = rv.repair_table(table, view, doc, llm)
    assert out["accepted"] and len(llm.calls) == 1
    assert out["spanned_copies"] == [{"row": 0, "column": 2, "from_column": 3, "value": "3.3 × 10^18"}]
    rebuilt = du.build_table_view(table, doc)
    assert rebuilt.rows[0][2:] == ["3.3 × 10^18", "3.3 × 10^18"]


def test_table_prompt_repeats_a_spanning_value_instead_of_choosing_a_column():
    assert "exactly one cell" not in rv.TABLE_PROMPT
    assert "centred" in rv.TABLE_PROMPT


# Freehand Table 2: Benchmark │ Model │ Harness name a row; the outer two are printed once per block, the
# benchmark over two lines, and Docling merged two rows of the second block ("Codex OpenCode").
KEYED_PATHS = [["Benchmark"], ["Model"], ["Harness"], ["Score"], ["Cost"]]
KEYED_BEFORE = [
    ["Terminal-Bench 4", "GPT-6-astra", "Codex", "54.6", "5.88"],
    ["(63 tasks, 5 rounds)", "", "OpenCode", "54.3", "5.33"],
    ["", "Claude Opus 5.5", "Pi", "57.1", "5.23"],
    ["OSWorld 2.1", "GPT-6-astra", "Codex OpenCode", "68.3 70.9", "14.94 12.34"],
    ["", "", "Pi", "72.0", "8.17"],
]
KEYED_AFTER = [
    ["Terminal-Bench 4 (63 tasks, 5 rounds)", "GPT-6-astra", "Codex", "54.6", "5.88"],
    ["", "", "OpenCode", "54.3", "5.33"],
    ["", "Claude Opus 5.5", "Pi", "57.1", "5.23"],
    ["OSWorld 2.1", "GPT-6-astra", "Codex", "68.3", "14.94"],
    ["", "", "OpenCode", "70.9", "12.34"],
    ["", "", "Pi", "72.0", "8.17"],
]
KEYED_OCR = [
    "Benchmark Model Harness Score Cost",
    "Terminal-Bench 4 GPT-6-astra Codex 54.6 5.88",
    "(63 tasks, 5 rounds) OpenCode 54.3 5.33",
    "Claude Opus 5.5 Pi 57.1 5.23",
    "OSWorld 2.1 GPT-6-astra Codex 68.3 14.94",
    "OpenCode 70.9 12.34",
    "Pi 72.0 8.17",
]


def keyed_view(rows=KEYED_BEFORE):
    return du.TableView("t", "", "", [1], KEYED_PATHS, [list(r) for r in rows], [""] * len(rows))


def test_key_columns_are_the_leading_text_columns_of_a_table_named_by_several():
    assert du.key_columns(keyed_view()) == [0, 1, 2]
    single = du.TableView("t", "", "", [1], [["Model"], ["Accuracy"]], [["FooNet", "97.3"]], [""])
    assert du.key_columns(single) == []


def test_a_keyed_table_is_accepted_row_by_row_from_ocr_of_each_rows_innermost_key():
    out = du.validate_table_repair(keyed_view(), KEYED_AFTER, KEYED_OCR, KEYED_PATHS)
    assert out["accepted"] and out["mode"] == "digit_recovery" and out["missing_rows"] == []
    assert [r["status"] for r in out["rows"]] == ["ocr_corroborated"] * 6
    assert [r["ocr_key"] for r in out["rows"]] == ["Codex", "OpenCode", "Pi", "Codex", "OpenCode", "Pi"]
    assert out["lost_numbers"] == []


def test_an_ocr_letter_read_for_a_leading_digit_still_corroborates_the_row():
    ocr = [line.replace("57.1", "S7.1") for line in KEYED_OCR]
    assert du.validate_table_repair(keyed_view(), KEYED_AFTER, ocr, KEYED_PATHS)["accepted"]
    assert du._ocr_digits("Pi A7.4 EfficientNetB7 O5") == "Pi 47.4 EfficientNetB7 05"


@pytest.mark.parametrize(
    "after,ocr",
    [
        # values moved between the two rows Docling merged: OCR prints them the other way round
        (
            [
                *KEYED_AFTER[:3],
                [*KEYED_AFTER[3][:3], "70.9", "14.94"],
                [*KEYED_AFTER[4][:3], "68.3", "12.34"],
                KEYED_AFTER[5],
            ],
            KEYED_OCR,
        ),
        (KEYED_AFTER[:5], KEYED_OCR[:6]),  # a printed row dropped: its numbers are lost
        (KEYED_AFTER, KEYED_OCR[:6]),  # the last row has no OCR line of its own
        ([*KEYED_AFTER[:5], [*KEYED_AFTER[5][:3], "72.0", "8.71"]], KEYED_OCR),  # an invented value
    ],
)
def test_a_keyed_repair_that_moves_drops_or_invents_values_is_rejected(after, ocr):
    out = du.validate_table_repair(keyed_view(), after, ocr, KEYED_PATHS)
    assert not out["accepted"]
    assert out["uncertain_cells"] or out["missing_rows"]


def test_one_ocr_line_corroborates_one_row_only():
    twice = [*KEYED_AFTER, ["", "", "Pi", "72.0", "8.17"]]
    out = du.validate_table_repair(keyed_view([*KEYED_BEFORE, ["", "", "Pi", "72.0", "8.17"]]), twice,
                                   KEYED_OCR, KEYED_PATHS)  # fmt: skip
    assert not out["accepted"] and out["rows"][-1]["status"] == "uncertain"


def test_a_value_ocr_cannot_read_is_placed_by_its_columns_text_layer_order():
    ocr = [line.replace("57.1 5.23", "ATA 5.23") for line in KEYED_OCR]  # "ATA": no digit left to compare
    out = du.validate_table_repair(keyed_view(), KEYED_AFTER, ocr, KEYED_PATHS)
    assert out["accepted"] and out["columns_in_text_order"] == [3, 4]
    assert out["rows"][2]["status"] == "ocr_corroborated"


def test_an_unreadable_value_in_a_column_out_of_text_layer_order_is_not_placed():
    # the repair writes Score in a different order from the text layer (68.3 and 70.9 swapped across rows),
    # so the Score column no longer vouches for a value OCR could not read
    after = [*KEYED_AFTER[:3], [*KEYED_AFTER[3][:3], "70.9", "14.94"], [*KEYED_AFTER[4][:3], "68.3", "12.34"],
             KEYED_AFTER[5]]  # fmt: skip
    ocr = [*KEYED_OCR[:4], "OSWorld 2.1 GPT-6-astra Codex ATA 14.94", "OpenCode ATA 12.34", KEYED_OCR[6]]
    out = du.validate_table_repair(keyed_view(), after, ocr, KEYED_PATHS)
    assert 3 not in out["columns_in_text_order"]
    assert not out["accepted"] and out["rows"][3]["status"] == out["rows"][4]["status"] == "uncertain"


def test_a_header_level_repeated_below_itself_is_the_same_column():
    assert du._path_key(["Model", "Model"]) == du._path_key(["Model"]) == "model"
    assert du._path_key(["EN-DE", "BLEU"]) == "en-de / bleu"


# LoRA Table 9: Docling stacked each method's hyperparameters into one cell per dataset ("16 30 5E-04").
STACKED_PATHS = [["Method"], ["Dataset"], ["MNLI"], ["SST-2"], ["CoLA"]]
STACKED_BEFORE = [
    ["RoBERTa base LoRA", "Batch Size # Epochs Learning Rate LoRA α", "16 30 5E-04", "16 60 5E-04", "32 80 4E-04 8"],
    ["RoBERTa large LoRA", "Batch Size # Epochs Learning Rate LoRA α", "4 10 3E-04", "4 10 4E-04", "4 20 2E-04 16"],
]
STACKED_AFTER = [
    ["RoBERTa base LoRA", "Batch Size", "16", "16", "32"],
    ["RoBERTa base LoRA", "# Epochs", "30", "60", "80"],
    ["RoBERTa base LoRA", "Learning Rate", "5E-04", "5E-04", "4E-04"],
    ["RoBERTa base LoRA", "LoRA α", "", "", "8"],
    ["RoBERTa large LoRA", "Batch Size", "4", "4", "4"],
    ["RoBERTa large LoRA", "# Epochs", "10", "10", "20"],
    ["RoBERTa large LoRA", "Learning Rate", "3E-04", "4E-04", "2E-04"],
    ["RoBERTa large LoRA", "LoRA α", "", "", "16"],
]
STACKED_OCR = [
    "Method Dataset | MNLI SST-2 CoLA",
    "Batch Size 16 16 32",
    "RoBERTa base # Epochs 30 60 80",
    "LoRA Learning Rate | 5E-O4 45-04 4E-04",  # two misreads: "5E-O4" reads clean, "45-04" does not
    "LoRA a 8",  # OCR reads α as "a"
    "Batch Size 4",  # a span printed once
    "RoBERTa large # Epochs 10 10 20",
    "Learning Rate | 3E-04 4E-04 2E-04",
    "LoRA a 16",
]
STACKED_HEADER = [["Method"], ["Dataset"], ["MNLI"], ["SST-2"], ["CoLA"]]


def stacked_view():
    return du.TableView("t", "", "", [1], STACKED_PATHS, [list(r) for r in STACKED_BEFORE], [""] * 2)


def test_cells_stacking_numbers_in_e_notation_are_flagged_and_end_the_key_columns():
    view = stacked_view()
    assert du.stacks_numbers(view) and du._is_multi_number_cell("16 30 5E-04", scientific=True)
    assert not du._is_multi_number_cell("16 30 5E-04")  # the default token rule is unchanged
    assert "merged_cells" in du.table_quality_flags(view, [], 0)
    assert du.key_columns(view) == [0, 1]  # not every column: no cell reads as one result
    assert not du.stacks_numbers(keyed_view(KEYED_AFTER))


def test_a_stacked_table_is_accepted_row_by_row_with_span_copies_greek_keys_and_ocr_misreads():
    out = du.validate_table_repair(stacked_view(), STACKED_AFTER, STACKED_OCR, STACKED_HEADER)
    assert out["accepted"] and out["missing_rows"] == [] and out["lost_numbers"] == []
    assert [r["status"] for r in out["rows"]] == ["ocr_corroborated"] * 8


@pytest.mark.parametrize(
    "line,accepted",
    [
        ("Learning Rate | 3E-04 4E-04 2E-04", True),
        ("Learning Rate | 3E-04 45-04 2E-04", True),  # one misread, its value printed in that column
        ("Learning Rate | 3E-04 2E-04 4E-04", False),  # a clean reading of another value: values swapped
        ("Learning Rate | 35-04 45-04 2E-04", False),  # fewer than half read exactly
        ("Learning Rate | 3E-04 4E-04", False),  # a value missing
    ],
)
def test_an_ocr_misread_passes_only_as_a_minority_of_unreadable_tokens(line, accepted):
    ocr = [line if text.startswith("Learning Rate") else text for text in STACKED_OCR]
    assert du.validate_table_repair(stacked_view(), STACKED_AFTER, ocr, STACKED_HEADER)["accepted"] is accepted


def test_a_stacked_repair_that_writes_a_digit_the_column_never_printed_is_rejected():
    after = [list(r) for r in STACKED_AFTER]
    after[6][3] = "6E-04"  # SST-2 printed 4E-04; OCR "65-04" is unreadable, so only the text layer can say
    ocr = [t.replace("Learning Rate | 3E-04 4E-04", "Learning Rate | 3E-04 65-04") for t in STACKED_OCR]
    assert not du.validate_table_repair(stacked_view(), after, ocr, STACKED_HEADER)["accepted"]


def test_a_labels_spacing_is_not_a_missing_row():
    view = du.TableView("t", "", "", [1], [["Method"], ["Score"]], [["Adpt P (3M)", "1.5"]], [""])
    out = du.validate_table_repair(view, [["AdptP (3M)", "1.5"]], [], [["Method"], ["Score"]])
    assert out["missing_rows"] == []


# ViT Table 2: Docling put the body numbers in the header and split two dataset names over two rows.
VIT_PATHS = [["ImageNet ImageNet ReaL CIFAR-10 Oxford-IIIT"],
             ["Ours-JFT (ViT-H/14)", "88.55±0.04 90.72±0.05 99.50±0.06"],
             ["BiT-L (ResNet152x4)", "87.54±0.02 90.54 99.37±0.06 96.62±0.23"]]  # fmt: skip
VIT_BEFORE = [["Pets", "97.56±0.03", ""], ["TPUv3-core-days", "2.5k", "9.9k"]]
VIT_HEADER = [[""], ["Ours-JFT (ViT-H/14)"], ["BiT-L (ResNet152x4)"]]
VIT_AFTER = [
    ["ImageNet", "88.55 \\pm 0.04", "87.54 \\pm 0.02"],
    ["ImageNet ReaL", "90.72 \\pm 0.05", "90.54"],
    ["CIFAR-10", "99.50 \\pm 0.06", "99.37 \\pm 0.06"],
    ["Oxford-IIIT Pets", "97.56 \\pm 0.03", "96.62 \\pm 0.23"],
    ["TPUv3-core-days", "2.5k", "9.9k"],
]
VIT_OCR = [
    "Ours-JFT BiT-L",
    "(ViT-H/14) (ResNet152x4)",
    "ImageNet 88.55+0.04 87.54 + 0.02",
    "ImageNet ReaL 90.72+0.05 90.54",
    "CIFAR-10 99.50+0.06 99.37 + 0.06",
    "Oxford-IIIT Pets 97.56+40.03 96.62 + 0.23",  # "40.03": a misread printed nowhere in the table
    "TPUv3-core-days 2.5k 9.9k",
]


def vit_view():
    return du.TableView("t", "", "", [1], VIT_PATHS, [list(r) for r in VIT_BEFORE], [""] * 2)


def test_a_repair_of_a_header_holding_body_numbers_is_checked_as_a_new_table_against_ocr():
    out = du.validate_table_repair(vit_view(), VIT_AFTER, VIT_OCR, VIT_HEADER)
    assert out["accepted"] and out["missing_rows"] == []  # "Pets" is part of "Oxford-IIIT Pets"
    assert out["lost_numbers"] == [] and out["new_numbers"] == []
    assert [r["status"] for r in out["rows"]] == ["ocr_corroborated"] * 5


@pytest.mark.parametrize(
    "change",
    [
        lambda rows, paths, ocr: rows[0].__setitem__(1, "87.54 \\pm 0.02") or rows[0].__setitem__(2, "88.55 \\pm 0.04"),
        lambda rows, paths, ocr: rows[2].__setitem__(1, "99.51 \\pm 0.06"),  # invented
        lambda rows, paths, ocr: paths.reverse(),  # columns relabelled
        lambda rows, paths, ocr: rows.pop(1),  # a row dropped: its numbers are lost
        lambda rows, paths, ocr: ocr.pop(4),  # a row without OCR
        lambda rows, paths, ocr: ocr.__setitem__(5, "Oxford-IIIT Pets 97.56+0.03 90.54 + 0.23"),  # clean other value
    ],
)
def test_a_restructured_repair_that_moves_invents_or_drops_values_is_rejected(change):
    rows, paths, ocr = [list(r) for r in VIT_AFTER], [list(p) for p in VIT_HEADER], list(VIT_OCR)
    change(rows, paths, ocr)
    assert not du.validate_table_repair(vit_view(), rows, ocr, paths)["accepted"]


def test_the_repair_budget_counts_the_values_a_stacked_cell_holds(monkeypatch):
    # LoRA Table 9: 80 grid cells held 300 words; a 1,720-token answer came back as truncated JSON.
    monkeypatch.setattr(rv, "_table_images", lambda *args: [Image.new("RGB", (600, 200), "white")])
    monkeypatch.setattr(rv, "_ocr_table_lines", lambda images: list(STACKED_OCR))
    reply = rv.RepairedTable(readable=True, columns=[rv.HeaderPath(path=p) for p in STACKED_HEADER],
                             rows=[rv.RepairedRow(group="", cells=r) for r in STACKED_AFTER])  # fmt: skip
    budgets = []
    for name, rows in (("stacked", STACKED_BEFORE), ("plain", STACKED_AFTER)):
        doc = new_doc(name)
        table = doc.add_table(data=du.table_data_from_paths(STACKED_PATHS, rows), prov=prov(1, 50, 300))
        view = du.TableView(table.self_ref, "", "", [1], STACKED_PATHS, [list(r) for r in rows], [""] * len(rows))
        view.quality_flags = ["merged_cells"]
        llm = StubLLM({"RepairedTable": [reply]})
        out = rv.repair_table(table, view, doc, llm)
        budgets.append(llm.calls[0]["max_tokens"])
        if name == "stacked":
            assert out["accepted"]
    words = len(" ".join(c for r in STACKED_BEFORE for c in r).split()) + len(STACKED_PATHS)
    assert budgets == [600 + 14 * words, 600 + 14 * len(STACKED_PATHS) * (len(STACKED_AFTER) + 1)]


def test_a_token_that_is_no_number_is_compared_as_printed():
    assert du._number_key("0.50") == "0.5" and du._number_key("1.2.3") == "1.2.3"
    ocr = [t.replace("Batch Size 16 16 32", "Batch Size 16 1.2.3 32") for t in STACKED_OCR]
    # no crash: "1.2.3" reads as no clean number, so it is one misread among three values
    assert du.validate_table_repair(stacked_view(), STACKED_AFTER, ocr, STACKED_HEADER)["accepted"]


@pytest.mark.parametrize(
    "cell,plain",
    [
        ("88.55 \\pm 0.04", "88.55 ± 0.04"),  # ViT Table 2: read as a header row while the ± stayed LaTeX
        ("88.4 / 88.5^{*}", "88.4 / 88.5*"),
        ("x^{\\dagger}", "x†"),
        ("$2.3 \\cdot 10^{19}$", "2.3 × 10^19"),
        ("\\pmb x", "\\pmb x"),
        ("a^{2}", "a^{2}"),
    ],
)
def test_a_repaired_cells_latex_signs_and_footnote_marks_become_plain_text(cell, plain):
    assert du.normalise_repaired_cell(cell) == plain
    assert du.is_numeric_cell(du.normalise_repaired_cell("88.55 \\pm 0.04"))
