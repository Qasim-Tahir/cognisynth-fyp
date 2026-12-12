"""
kg_v2 ontology and graph assembly: extraction parsing, schema validation (entity and
relation types outside the ontology are rejected), entity resolution (dedup / merge),
deterministic table relations.
"""

from __future__ import annotations

from collections import Counter

import pytest
from pydantic import ValidationError

import kg_v2
from llm_client import parse_json_into
from tests.fixtures.docs import prepared_doc
from tests.fixtures.fakes import StubLLM

BLANK = {"metric": "", "dataset": "", "setting": "", "higher_is_better": "unknown"}


# ─────────────────────────────────────────────
# Ontology definition
# ─────────────────────────────────────────────
def test_relation_signatures_cover_exactly_the_relation_types():
    assert set(kg_v2.RELATION_SIGNATURES) == set(kg_v2.RELATION_TYPES)
    for dom, rng in kg_v2.RELATION_SIGNATURES.values():
        assert dom <= set(kg_v2.ENTITY_TYPES) and rng <= set(kg_v2.ENTITY_TYPES)
    for (rel, _end), etype in kg_v2._IMPLIED_TYPE.items():
        assert rel in kg_v2.RELATION_TYPES and etype in kg_v2.ENTITY_TYPES


def test_pydantic_literals_match_the_ontology_tuples():
    assert set(kg_v2.EntityType.__args__) == set(kg_v2.ENTITY_TYPES)
    assert set(kg_v2.RelationType.__args__) == set(kg_v2.RELATION_TYPES)
    assert set(kg_v2.GLINER_LABELS.values()) == set(kg_v2.ENTITY_TYPES)


# ─────────────────────────────────────────────
# Extraction parsing
# ─────────────────────────────────────────────
VALID = (
    '{"entities": [{"name": "FooNet", "type": "MODEL"}], "relations": [{"source": "FooNet", '
    '"relation": "TRAINED_ON", "target": "DocBank", "value": "", "dataset": "", "setting": "", '
    '"chunk": "chunk_00001"}]}'
)


@pytest.mark.parametrize(
    "raw",
    [
        VALID,
        f"```json\n{VALID}\n```",
        f"Here is the extraction:\n{VALID}\nHope this helps.",
    ],
)
def test_extraction_json_is_parsed_from_plain_fenced_or_wrapped_output(raw):
    res = parse_json_into(raw, kg_v2.XResult)
    assert res.entities[0].type == "MODEL" and res.relations[0].relation == "TRAINED_ON"


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ('{"entities": [{"name": "Alan Turing", "type": "PERSON"}], "relations": []}', ValidationError),
        (
            '{"entities": [], "relations": [{"source": "A", "relation": "OUTPERFORMS", "target": "B", '
            '"value": "", "dataset": "", "setting": "", "chunk": ""}]}',
            ValidationError,
        ),
        ('{"entities": []}', ValidationError),  # relations missing
        ("I could not find any entities.", ValueError),  # no JSON at all
        ('{"entities": [', ValueError),  # truncated
    ],
)
def test_extraction_outside_the_ontology_or_malformed_is_rejected(raw, error):
    with pytest.raises(error):
        parse_json_into(raw, kg_v2.XResult)


def test_table_schema_rejects_unknown_column_roles():
    bad = {
        "row_kind": "model",
        "subject_model": "",
        "table_dataset": "",
        "entities": [],
        "columns": [{"index": 0, "role": "score", **BLANK}],
    }
    with pytest.raises(ValidationError):
        kg_v2.XTableSchema.model_validate(bad)


def test_extract_text_window_builds_the_prompt_and_returns_the_parsed_result():
    chunks, _, _ = kg_v2.build_chunks(prepared_doc())
    w = kg_v2.build_windows(chunks)[0]
    reply = kg_v2.XResult(entities=[kg_v2.XEntity(name="FooNet", type="MODEL")], relations=[])
    llm = StubLLM({"XResult": reply})
    out = kg_v2.extract_text_window(w, llm, "FooNet paper", Counter({"MoE": 3, "once": 1}))
    assert out == {
        "kind": "text",
        "model": "stub:model",
        "entities": [{"name": "FooNet", "type": "MODEL"}],
        "relations": [],
    }
    call = llm.calls[0]
    assert call["system"] == kg_v2.NER_SYSTEM and call["max_tokens"] == 3000
    assert "Paper: FooNet paper" in call["prompt"] and w.text in call["prompt"]
    assert "MoE" in call["prompt"] and "once" not in call["prompt"]  # known entities need ≥ 2 mentions


def test_extract_table_window_lists_columns_rows_and_mentions():
    chunks, _, views = kg_v2.build_chunks(prepared_doc())
    w = next(w for w in kg_v2.build_windows(chunks) if w.kind == "table" and len(views[w.table_ref].columns) == 2)
    reply = kg_v2.XTableSchema(
        row_kind="model",
        subject_model="",
        table_dataset="",
        entities=[],
        columns=[kg_v2.XColumn(index=0, role="label", **BLANK)],
    )
    llm = StubLLM({"XTableSchema": reply})
    out = kg_v2.extract_table_window(w, views[w.table_ref], llm, "t", Counter(), full_text="")
    assert out["kind"] == "table" and out["row_kind"] == "model"
    prompt = llm.calls[0]["prompt"]
    assert "0: Model\n1: Precision" in prompt and "Row labels: FooNet; Nougat; Marker; Mathpix" in prompt
    assert "Caption: (none)" in prompt and "(none)" in prompt.split("refer to this table:")[1]


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        (Counter(), "(none yet)"),
        (Counter({"a": 1}), "(none yet)"),
        (Counter({"a": 2, "b": 5}), "b, a"),
    ],
)
def test_known_entities_block(counts, expected):
    assert kg_v2._known_block(counts) == expected


# ─────────────────────────────────────────────
# Surface cleaning and noise
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Marker [1]", "Marker"),
        ("the Transformer", "Transformer"),
        ("BERT's", "BERT"),
        ("Vision Transformer (ViT) encoder", "Vision Transformer encoder"),
        ("Llama (7B)", "Llama (7B)"),
        ("Low-Rank Adaptation (LoRA)", "Low-Rank Adaptation"),
        # a bracket that does not spell the words before it names a different row (LoRA Table 2)
        ("RoBlarge (LoRA)", "RoBlarge (LoRA)"),
        ("RoBlarge (FT)", "RoBlarge (FT)"),
        ("U-Net + EfficientNetB7 (Ours)", "U-Net + EfficientNetB7"),  # the authors' own-row tag
        ("Ensemble w/ Weighted Averaging (proposed)", "Ensemble w/ Weighted Averaging"),
        ("ResNet (He et al., 2016)", "ResNet"),
        ('"quoted".', "quoted"),
        (None, ""),
    ],
)
def test_clean_surface(raw, clean):
    assert kg_v2.clean_surface(raw) == clean


@pytest.mark.parametrize(
    ("name", "noise"),
    [
        ("model", True),
        ("Figure 3", True),
        ("Table 2a", True),
        ("97.3%", True),
        ("x", True),
        ("https://github.com/x", True),
        ("arXiv:2510.18234", True),
        ("A100", True),
        ("the model", True),
        ("FooNet", False),
        ("GPT-4", False),
        ("ImageNet", False),
        ("jane.doe@cs.example.edu", True),
        ("@janedoe", True),
        ("Recall@1", False),  # @k metrics were dropped as e-mail noise (STAIR Table 4 lost every row)
        ("nDCG@10", False),
        ("pass@1", False),
        ("mAP@0.5", False),
    ],
)
def test_is_noise(name, noise):
    assert kg_v2.is_noise(name) is noise


@pytest.mark.parametrize(
    ("a", "b", "etype", "same"),
    [
        ("DeepSeek-OCR model", "DeepSeek OCR", "MODEL", True),
        ("GPT-3", "GPT-4", "", False),
        ("Transformers", "transformer", "TECHNIQUE", True),  # plural folded for techniques
        ("Transformers", "transformer", "MODEL", False),  # but not for models
        ("process", "proces", "TECHNIQUE", False),  # "-ss" endings are not plurals
        # a trailing footnote marker is a different row (Paper2Video Table 2, LoRA Table 2)
        ("PaperTalkGPT4.1 ∗", "PaperTalkGPT4.1", "MODEL", False),
        ("RoBlarge (LoRA)†", "RoBlarge (LoRA)", "MODEL", False),
        ("RoBlarge*", "RoBlarge ∗", "MODEL", True),  # the two asterisks are one marker
        ("RoBlarge (LoRA)", "RoBlarge (FT)", "MODEL", False),
    ],
)
def test_norm_key(a, b, etype, same):
    assert (kg_v2.norm_key(a, etype) == kg_v2.norm_key(b, etype)) is same


@pytest.mark.parametrize(
    ("text", "short", "long"),
    [
        ("a Mixture-of-Experts (MoE) decoder", "MoE", "Mixture-of-Experts"),
        ("the Vision Transformer (ViT) encoder", "ViT", "Vision Transformer"),
        ("large language models (LLMs) are", "LLM", "large language models"),
    ],
)
def test_mine_acronyms(text, short, long):
    assert kg_v2.mine_acronyms(text)[short] == long


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "Bug: kg_v2._STOP has no 'from', so 'Reinforcement Learning from Human Feedback (RLHF)' is "
        "never mined and RLHF / its long form stay two separate entities."
    ),
)
def test_mine_acronyms_with_from_in_the_long_form():
    text = "Reinforcement Learning from Human Feedback (RLHF)"
    assert kg_v2.mine_acronyms(text)["RLHF"] == "Reinforcement Learning from Human Feedback"


def test_mine_acronyms_ignores_non_matching_parentheses():
    assert kg_v2.mine_acronyms("the result (Table 3) shows") == {}


# ─────────────────────────────────────────────
# Entity resolution (dedup / merge)
# ─────────────────────────────────────────────
TEXT = (
    "FooNet uses a Mixture-of-Experts (MoE) decoder. FooNet beats GPT-3 and GPT-4. "
    "DeepSeek-OCR and DeepSeek OCR are the same. FooNet is trained on ImageNet."
)


def test_resolver_rejects_noise_bad_types_and_ungrounded_names():
    r = kg_v2.EntityResolver(TEXT)
    assert r.add("model", "MODEL", 1, ["c1"], "llm", TEXT) is None
    assert r.add("FooNet", "PERSON", 1, ["c1"], "llm", TEXT) is None
    assert r.add("BarNet", "MODEL", 1, ["c1"], "llm", TEXT) is None  # not in the source text
    assert r.rejected == Counter({"noise": 1, "bad_type": 1, "ungrounded": 1})
    assert r.rejected_samples["ungrounded"] == ["BarNet"]
    assert r.records == {}


def test_resolver_merges_surface_variants_and_acronyms():
    r = kg_v2.EntityResolver(TEXT)
    for name, et in (
        ("FooNet", "MODEL"),
        ("FooNet", "MODEL"),
        ("Mixture-of-Experts", "TECHNIQUE"),
        ("MoE", "TECHNIQUE"),
        ("DeepSeek-OCR", "MODEL"),
        ("DeepSeek OCR", "MODEL"),
    ):
        r.add(name, et, 1, ["c1"], "llm", TEXT)
    r.resolve()
    ents = r.finalize()
    names = {e["name"] for e in ents.values()}
    assert len(ents) == 3 and "FooNet" in names  # six mentions → three entities
    assert len(names & {"DeepSeek-OCR", "DeepSeek OCR"}) == 1
    moe = next(e for e in ents.values() if e["name"] in ("MoE", "Mixture-of-Experts"))
    assert set(moe["aliases"]) | {moe["name"]} == {"MoE", "Mixture-of-Experts"}


def test_resolver_keeps_versions_apart():
    r = kg_v2.EntityResolver(TEXT)
    r.add("GPT-3", "MODEL", 1, ["c1"], "llm", TEXT)
    r.add("GPT-4", "MODEL", 1, ["c2"], "llm", TEXT)
    r.resolve()
    assert sorted(e["name"] for e in r.finalize().values()) == ["GPT-3", "GPT-4"]


def test_fuzzy_merge_never_joins_two_rows_of_one_table():
    # Ensemble Table 2 prints ResNet50 and ResNeXt50 as two encoders (fuzzy ratio 94 >= 93).
    text = "Encoders ResNet50 and ResNeXt50 were compared; ResNet-50 is the baseline."
    r = kg_v2.EntityResolver(text)
    r.note_table_rows(["ResNet50", "ResNeXt50", ""])
    for name in ("ResNet50", "ResNeXt50", "ResNet-50"):
        r.add(name, "MODEL", 1, ["c"], "llm", text)
    r.resolve()
    ents = sorted((e["name"], *e["aliases"]) for e in r.finalize().values())
    assert ents == [("ResNeXt50",), ("ResNet-50", "ResNet50")]  # the spelling variant still joins
    assert r.printed_apart(kg_v2.norm_key("ResNet50", "MODEL"), kg_v2.norm_key("ResNeXt50", "MODEL"))
    alone = kg_v2.EntityResolver(text)  # without the table, the old fuzzy merge still joins them
    for name in ("ResNet50", "ResNeXt50"):
        alone.add(name, "MODEL", 1, ["c"], "llm", text)
    alone.resolve()
    assert len(alone.finalize()) == 1


def test_fuzzy_merge_needs_same_type_and_digits():
    text = "SegmentAnything and Segment-Anythin are typos; SuperModel12 vs SuperModel13."
    r = kg_v2.EntityResolver(text)
    r.add("SegmentAnything", "MODEL", 1, ["c"], "llm", text)
    r.add("Segment-Anythin", "MODEL", 1, ["c"], "llm", text)
    r.add("SuperModel12", "MODEL", 1, ["c"], "llm", text)
    r.add("SuperModel13", "MODEL", 1, ["c"], "llm", text)
    r.resolve()
    names = sorted(e["name"] for e in r.finalize().values())
    assert len(names) == 3 and "SuperModel12" in names and "SuperModel13" in names


def test_type_votes_and_priors_decide_the_type():
    text = "We report accuracy on ImageNet. ImageNet is large."
    r = kg_v2.EntityResolver(text)
    r.add("ImageNet", "MODEL", 1, ["c"], "llm", text)  # wrong vote, outvoted by the prior (+3)
    r.add("accuracy", "TECHNIQUE", 1, ["c"], "llm", text)
    ents = r.finalize()
    assert {e["name"]: e["type"] for e in ents.values()} == {"ImageNet": "DATASET", "accuracy": "METRIC"}


def test_gliner_only_singletons_are_dropped():
    text = "OnceNet appears once. TwiceNet and TwiceNet appear twice."
    r = kg_v2.EntityResolver(text)
    r.add("OnceNet", "MODEL", 0.5, ["c"], "gliner", text)
    r.add("TwiceNet", "MODEL", 0.5, ["c"], "gliner", text)
    names = {e["name"] for e in r.finalize().values()}
    assert names == {"TwiceNet"} and r.rejected["gliner_singleton"] == 1


def test_display_name_is_the_form_the_paper_uses_most():
    text = "BERT is used. BERT again. Bert once."
    r = kg_v2.EntityResolver(text)
    r.add("Bert", "MODEL", 1, ["c"], "llm", text)
    r.add("BERT", "MODEL", 1, ["c"], "llm", text)
    (e,) = r.finalize().values()
    assert e["name"] == "BERT" and e["aliases"] == ["Bert"]


def test_lookup_finds_type_specific_keys():
    r = kg_v2.EntityResolver("DeepSeek-OCR model rules.")
    r.add("DeepSeek-OCR model", "MODEL", 1, ["c"], "llm", "DeepSeek-OCR model rules.")
    assert r.lookup("DeepSeek-OCR") == kg_v2.norm_key("DeepSeek-OCR", "MODEL")
    assert r.lookup("unknown thing") is None


# ─────────────────────────────────────────────
# Assembly: signature checks, flips, SCORED_ON grounding
# ─────────────────────────────────────────────
def _text_window_extraction(relations, entities):
    chunks, _, views = kg_v2.build_chunks(prepared_doc())
    windows = kg_v2.build_windows(chunks)
    text_windows = [w for w in windows if w.kind == "text"]
    ex = {
        w.id: {
            "kind": "text",
            "entities": entities,
            "relations": [{"value": "", "dataset": "", "setting": "", "chunk": w.chunk_ids[0], **r} for r in relations],
        }
        for w in text_windows
    }
    return chunks, windows, ex, views


ENTS = [
    {"name": "FooNet", "type": "MODEL"},
    {"name": "DocBank", "type": "DATASET"},
    {"name": "precision", "type": "METRIC"},
    {"name": "OmniDocBench", "type": "DATASET"},
]


def test_reversed_relation_is_flipped_but_scored_on_is_not():
    chunks, windows, ex, views = _text_window_extraction(
        [
            {"source": "DocBank", "relation": "TRAINED_ON", "target": "FooNet"},
            {"source": "precision", "relation": "SCORED_ON", "target": "FooNet", "value": "97.3%"},
        ],
        ENTS,
    )
    _, rels, rejected = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    assert any(r["type"] == "TRAINED_ON" and r["src"] == "FooNet" and r["tgt"] == "DocBank" for r in rels)
    assert not any(r["type"] == "SCORED_ON" and r["src"] == "precision" for r in rels)
    assert rejected["rel_signature"] >= 1


def test_scored_on_merges_per_dataset_and_setting_and_implies_evaluated_on():
    chunks, windows, ex, views = _text_window_extraction(
        [
            {
                "source": "FooNet",
                "relation": "SCORED_ON",
                "target": "precision",
                "value": "97.3%",
                "dataset": "OmniDocBench",
            }
        ],
        ENTS,
    )
    _, rels, _ = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    scored = [r for r in rels if r["type"] == "SCORED_ON" and r["src"] == "FooNet" and r["value"] == "97.3%"]
    assert len(scored) == 1 and scored[0]["dataset"] == "OmniDocBench"
    assert scored[0]["evidence"] == len(scored[0]["source_chunks"]) >= 1
    ev = [r for r in rels if r["type"] == "EVALUATED_ON" and r["src"] == "FooNet" and r["tgt"] == "OmniDocBench"]
    assert ev and "derived" in ev[0]["source_kind"]


def test_relation_with_an_unresolvable_endpoint_is_rejected():
    chunks, windows, ex, views = _text_window_extraction(
        [{"source": "FooNet", "relation": "TRAINED_ON", "target": "NoSuchSet"}], ENTS
    )
    _, _, rejected = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    assert rejected["rel_unresolved"] >= 1
    assert "FooNet TRAINED_ON NoSuchSet" in rejected["_samples"]["rel_unresolved"]


def test_missing_extraction_windows_are_skipped():
    chunks, _, views = kg_v2.build_chunks(prepared_doc())
    windows = kg_v2.build_windows(chunks)
    ents, rels, _ = kg_v2.assemble(chunks, windows, {}, views, {}, "")
    assert ents == {} and rels == []


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "Bug: assemble() indexes RELATION_SIGNATURES[rel] without checking the type, so a relation "
        "outside the ontology in a cached extraction (scratch/v2/<stem>.extractions.json) crashes the "
        "graph build with KeyError instead of being rejected like an unknown entity type."
    ),
)
def test_unknown_relation_type_in_cached_extraction_is_rejected_not_fatal():
    chunks, windows, ex, views = _text_window_extraction(
        [{"source": "FooNet", "relation": "OUTPERFORMS", "target": "DocBank"}], ENTS
    )
    _, rels, _ = kg_v2.assemble(chunks, windows, ex, views, {}, "\n".join(c.text for c in chunks))
    assert not any(r["type"] == "OUTPERFORMS" for r in rels)


def test_gliner_hits_add_entities_from_their_chunk():
    chunks, windows, ex, views = _text_window_extraction([], [])
    cid = next(c.id for c in chunks if "Marker and Nougat" in c.text)
    ents, _, _ = kg_v2.assemble(
        chunks, windows, ex, views, {cid: [("Nougat", "MODEL"), ("Nougat", "MODEL")]}, "\n".join(c.text for c in chunks)
    )
    assert {e["name"] for e in ents.values()} == {"Nougat"}


def test_link_mentions_counts_alias_occurrences_per_chunk():
    chunks, _, _ = kg_v2.build_chunks(prepared_doc())
    ents = {
        "k": {"name": "FooNet", "aliases": ["Foo-Net"], "chunks": [], "type": "MODEL"},
        "v": {"name": "ViT", "aliases": [], "chunks": [], "type": "ARCHITECTURE_COMPONENT"},
    }
    mentions = kg_v2.link_mentions(ents, chunks)
    foo = [m for m in mentions if m["name"] == "FooNet"]
    assert foo and all(m["count"] >= 1 for m in foo)
    assert ents["k"]["mention_count"] == sum(m["count"] for m in foo)
    # names of 3 characters or fewer match case-sensitively ("vit" would hit "VITal")
    assert all(m["name"] in ("FooNet", "ViT") for m in mentions)


# ─────────────────────────────────────────────
# Table relations (values copied by code, never generated)
# ─────────────────────────────────────────────
def _view(rows, paths=None, groups=None, label="Table 1"):
    from doc_utils import TableView

    paths = paths or [["Model"], ["Acc"]]
    return TableView(
        ref="#/tables/0",
        label=label,
        caption="",
        pages=[1],
        header_paths=paths,
        rows=rows,
        row_groups=groups or [""] * len(rows),
    )


def _schema(kind="model", subject="", cols=None, table_dataset=""):
    return {
        "row_kind": kind,
        "subject_model": subject,
        "table_dataset": table_dataset,
        "columns": cols
        or [
            {"index": 0, "role": "label", **BLANK},
            {"index": 1, "role": "metric", **BLANK, "metric": "accuracy", "higher_is_better": "yes"},
        ],
    }


def test_table_relations_copy_values_and_skip_non_numeric_cells():
    rels = kg_v2.table_relations(_schema(), _view([["A [1]", "91.2"], ["B", "-"], ["C", "0.1 0.2"], ["", "5"]]), [])
    assert [(r["source"], r["value"]) for r in rels] == [("A", "91.2")]
    assert rels[0]["higher_is_better"] == "yes" and rels[0]["table"] == "Table 1"


def test_table_relations_take_each_rows_metric_from_a_metric_name_column():
    # Salt review Table 8: "Method | Evaluation Metric | Score"; one study reports IoU/mAP, another accuracy.
    cols = [
        {"index": 0, "role": "label", **BLANK},
        {"index": 1, "role": "other", **BLANK, "setting": "Evaluation Metric"},
        {"index": 2, "role": "metric", **BLANK, "metric": "IoU", "higher_is_better": "yes"},
    ]
    rows = [["U-net + PPM", "IoU/mAP", "91.59"], ["MultiResU-Net", "Accuracy", "95%"],
            ["Mask-RCNN", "Precision, Recall, F1, Ac- curacy", "0.92, 0.95, 0.93, 0.93"],
            ["DeepLabV3+", "IoU, Dice", "0.8993"], ["SegNet", "Pixel error", "0.04"]]  # fmt: skip
    view = _view(rows, paths=[["Method"], ["Evaluation Metric"], ["Score"]])
    rels = [r for r in kg_v2.table_relations(_schema(cols=cols), view, []) if r["relation"] == "SCORED_ON"]
    assert [(r["source"], r["target"], r["value"]) for r in rels] == [
        ("U-net + PPM", "IoU/mAP", "91.59"), ("MultiResU-Net", "Accuracy", "95%"),
        ("Mask-RCNN", "Precision", "0.92"), ("Mask-RCNN", "Recall", "0.95"), ("Mask-RCNN", "F1", "0.93"),
        ("Mask-RCNN", "Accuracy", "0.93"), ("SegNet", "Pixel error", "0.04")]  # fmt: skip
    assert [r["higher_is_better"] for r in rels][-2:] == ["yes", "no"]  # an error is lower-is-better
    # two score columns: no row-metric column, the headers stay the metrics
    two = [*cols, {"index": 3, "role": "metric", **BLANK, "metric": "Dice", "higher_is_better": "yes"}]
    assert kg_v2.metric_name_column({c["index"]: c for c in two}, view, 0) is None
    assert kg_v2.row_metric_scores("IoU, Dice", "0.8993") == [] and kg_v2.row_metric_scores("IoU", "n/a") == []


def test_a_setting_tables_outer_keys_left_of_the_label_carry_down_but_inner_keys_do_not():
    # freehand Table 2: Benchmark │ Model │ Harness, the outer two printed once per block. Before, the
    # Claude Opus rows took no Model and met the GPT-6-astra rows of the same harness on one edge.
    cols = [
        {"index": 0, "role": "dataset_key", **BLANK},
        {"index": 1, "role": "setting_key", **BLANK},
        {"index": 2, "role": "label", **BLANK},
        {"index": 3, "role": "metric", **BLANK, "metric": "score", "higher_is_better": "yes"},
        {"index": 4, "role": "setting_key", **BLANK},
    ]
    rows = [["OSWorld 2.1", "GPT-6-astra", "Pi", "72.0", "low"], ["", "", "Codex", "68.3", ""],
            ["", "Claude Opus 5.5", "Claude Code", "74.9", ""], ["", "", "Pi", "72.9", ""]]  # fmt: skip
    view = _view(rows, paths=[["Benchmark"], ["Model"], ["Harness"], ["Score"], ["Effort"]])
    # The subject (a harness study's own "Freehand") is not a value of the Model column: setting rows.
    rels = [r for r in kg_v2.table_relations(_schema("setting", "Freehand", cols), view, [])
            if r["relation"] == "SCORED_ON"]  # fmt: skip
    assert [(r["setting"], r["dataset"], r["value"]) for r in rels] == [
        ("Harness Pi; Model=GPT-6-astra; Effort=low", "OSWorld 2.1", "72.0"),
        ("Harness Codex; Model=GPT-6-astra", "OSWorld 2.1", "68.3"),  # Effort is not carried: base-row rule
        ("Harness Claude Code; Model=Claude Opus 5.5", "OSWorld 2.1", "74.9"),
        ("Harness Pi; Model=Claude Opus 5.5", "OSWorld 2.1", "72.9"),
    ]
    assert len({(r["source"], r["setting"], r["dataset"]) for r in rels}) == 4  # no two rows share an edge
    assert {r["source"] for r in rels} == {"Freehand"}


def test_a_setting_table_whose_subject_is_one_value_of_an_outer_key_compares_its_labels():
    # freehand Table 2 typed "settings of GPT-6-astra", though its Model column also names Claude Opus 5.5:
    # every row sat on GPT-6-astra's node, Claude rows included, and no ranking of harnesses formed.
    cols = [
        {"index": 0, "role": "dataset_key", **BLANK},
        {"index": 1, "role": "setting_key", **BLANK},
        {"index": 2, "role": "label", **BLANK},
        {"index": 3, "role": "metric", **BLANK, "metric": "Time", "higher_is_better": "no"},
    ]
    rows = [["TB-Science", "GPT-6-astra", "Codex", "35.3"], ["", "", "FREEHAND (Ours)", "58.9"],
            ["", "Claude Opus 5.5", "DeepSeek Harness", "110.3"], ["", "", "FREEHAND (Ours)", "129.7"]]  # fmt: skip
    view = _view(rows, paths=[["Benchmark"], ["Model"], ["Harness"], ["Time (min)"]])
    rels = [r for r in kg_v2.table_relations(_schema("setting", "GPT-6-astra", cols), view, [])
            if r["relation"] == "SCORED_ON"]  # fmt: skip
    assert [(r["source"], r["setting"], r["value"]) for r in rels] == [
        ("Codex", "GPT-6-astra", "35.3"), ("FREEHAND (Ours)", "GPT-6-astra", "58.9"),
        ("DeepSeek Harness", "Claude Opus 5.5", "110.3"), ("FREEHAND (Ours)", "Claude Opus 5.5", "129.7"),
    ]  # fmt: skip
    assert kg_v2.subject_in_key("GPT-6-astra", view, [1]) and not kg_v2.subject_in_key("GPT-6-astra", view, [2])
    assert not kg_v2.subject_in_key("", view, [1])
    # a key holding the subject alone, or the subject only in an inner key (no label right of it): unchanged
    one = _view([["TB", "GPT-6-astra", "Codex", "35.3"], ["", "", "Pi", "47.4"]], paths=view.header_paths)
    assert not kg_v2.subject_in_key("GPT-6-astra", one, [1])
    unlabelled = [{**c, "role": "setting_key"} if c["role"] == "label" else c for c in cols]
    rels = [r for r in kg_v2.table_relations(_schema("setting", "Codex", unlabelled), view, [])
            if r["relation"] == "SCORED_ON"]  # fmt: skip
    assert {r["source"] for r in rels} == {"Codex"}


def test_table_relations_split_a_cell_packed_per_metric():
    # STAIR Table 4: one column per domain, each cell "R@1/R@3/nDCG@3" (the caption names the order)
    cols = [
        {"index": 0, "role": "label", **BLANK},
        {
            "index": 1,
            "role": "metric",
            **BLANK,
            "metric": "Recall@1 / Recall@3 / nDCG@3",
            "setting": "Avg",
            "higher_is_better": "yes",
        },
    ]
    rels = kg_v2.table_relations(
        _schema(cols=cols), _view([["STAIR", "82.6/90.8/87.5"], ["DSI", "76.9 / 85.3 / 81.9"]]), []
    )
    scored = [(r["source"], r["target"], r["value"], r["setting"]) for r in rels if r["relation"] == "SCORED_ON"]
    assert scored == [
        ("STAIR", "Recall@1", "82.6", "Avg"),
        ("STAIR", "Recall@3", "90.8", "Avg"),
        ("STAIR", "nDCG@3", "87.5", "Avg"),
        ("DSI", "Recall@1", "76.9", "Avg"),
        ("DSI", "Recall@3", "85.3", "Avg"),
        ("DSI", "nDCG@3", "81.9", "Avg"),
    ]
    assert all(r["higher_is_better"] == "yes" for r in rels)


def test_split_packed_cell_needs_one_number_per_metric():
    assert kg_v2.split_packed_cell("R@1 / R@3", "1.0/2.0") == [("R@1", "1.0"), ("R@3", "2.0")]
    assert kg_v2.split_packed_cell("R@1 / R@3", "1.0/2.0/3.0") == []  # count differs
    assert kg_v2.split_packed_cell("accuracy", "1.0/2.0") == []  # not a packed metric
    assert kg_v2.split_packed_cell("tokens/s", "1/2") == []  # a unit, not two metrics
    assert kg_v2.packed_metrics("W/T/L tasks") == [] and kg_v2.packed_metrics("Acc") == []
    assert kg_v2.split_packed_cell("R@1 / R@3", "1.0/-") == []  # one part is no number
    assert kg_v2.split_packed_cell("R@1 / R@3", "1.0 2.0/3.0") == []  # a part holds two numbers


def test_table_relations_other_kind_or_no_metric_columns_yield_nothing():
    assert kg_v2.table_relations(_schema(kind="other"), _view([["A", "1.0"]]), []) == []
    cols = [{"index": 0, "role": "label", **BLANK}, {"index": 1, "role": "other", **BLANK}]
    assert kg_v2.table_relations(_schema(cols=cols), _view([["A", "1.0"]]), []) == []


def test_table_relations_ignore_out_of_range_column_indexes():
    cols = [{"index": 0, "role": "label", **BLANK}, {"index": 7, "role": "metric", **BLANK, "metric": "x"}]
    assert kg_v2.table_relations(_schema(cols=cols), _view([["A", "1.0"]]), []) == []


def test_dataset_rows_use_the_subject_model():
    rels = kg_v2.table_relations(_schema(kind="dataset", subject="FooNet"), _view([["Fox", "96.5"]]), [])
    assert rels[0]["source"] == "FooNet" and rels[0]["dataset"] == "Fox"
    assert rels[1]["relation"] == "EVALUATED_ON" and rels[1]["target"] == "Fox"


def test_setting_rows_without_subject_are_dropped():
    assert kg_v2.table_relations(_schema(kind="setting", subject=""), _view([["Tiny", "0.1"]]), []) == []


def test_table_relations_point_each_row_at_its_own_chunk():
    chunks = [
        kg_v2.Chunk(
            id="c0",
            order=0,
            text="",
            section_id="s",
            section="",
            section_path=[],
            role="results",
            type="table",
            pages=[1],
            refs=[],
            table_rows=[0, 2],
        ),
        kg_v2.Chunk(
            id="c1",
            order=1,
            text="",
            section_id="s",
            section="",
            section_path=[],
            role="results",
            type="table",
            pages=[1],
            refs=[],
            table_rows=[2, 3],
        ),
    ]
    rels = kg_v2.table_relations(_schema(), _view([["A", "1.0"], ["B", "2.0"], ["C", "3.0"]]), chunks)
    assert [r["chunk"] for r in rels] == ["c0", "c0", "c1"]


@pytest.mark.parametrize(
    "cell, value",
    [
        ("48.1 (6×)", "48.1"),  # Paper2Video Table 3: a time and its speed-up
        ("48.1 (6x faster)", "48.1"),
        ("12 (×3)", "12"),
        ("82.6 (+5.7)", "82.6"),
        ("76.2 (-1.2%)", "76.2"),
        ("3.2 (↑0.4)", "3.2"),
        ("0.633 (best)", "0.633"),
        ("25.86 ± 0.58 (ours)", "25.86 ± 0.58"),
        ("12.3 (4.5)", ""),  # an unsigned number may be a spread or a second result
        ("256(182)", ""),
        ("71.2 (2nd)", ""),
        ("10 (n=5)", ""),
        ("(6×)", ""),
        ("62", ""),  # a plain value is not a noted cell
        ("A (best)", ""),
    ],
)
def test_noted_cell_value_keeps_the_value_of_an_annotated_cell(cell, value):
    assert kg_v2.noted_cell_value(cell) == value


def test_table_relations_keep_the_value_of_a_noted_cell():
    cols = [{"index": 0, "role": "label", **BLANK},
            {"index": 1, "role": "metric", **BLANK, "metric": "time", "higher_is_better": "no"}]  # fmt: skip
    view = _view([["PaperTalker", "48.1 (6×)"], ["w/o Par.", "287.2"], ["Other", "12.3 (4.5)"]])
    rels = kg_v2.table_relations(_schema(cols=cols), view, [])
    assert [(r["source"], r["value"]) for r in rels if r["relation"] == "SCORED_ON"] == [
        ("PaperTalker", "48.1"),
        ("w/o Par.", "287.2"),
    ]


@pytest.mark.parametrize(
    ("header", "unit"),
    [
        ("Time (min.)↓", "min."),
        ("Token (K) ↓", "K"),
        ("Avg. Duration(s)", "s"),
        ("Speed (tokens/s)", "tokens/s"),
        ("Cost ($)↓", "$"),
        ("Top-1 (%)", "%"),
        ("Acc (val)", ""),  # not a unit
        ("MNLI(m)-100", ""),  # a split name: the bracket does not close the header
        ("Time (min.) / Total", "min."),
        ("RoBlarge (FT)", ""),
        ("Accuracy", ""),
        ("", ""),
    ],
)
def test_header_unit(header, unit):
    assert kg_v2.header_unit(header) == unit


def test_table_relations_carry_the_header_unit_and_the_caption():
    # Paper2Video Table 3: "Time (min.)" — the answer said "seconds" when the unit was lost
    view = _view([["PaperTalker", "48.1"]], paths=[["Method"], ["Time (min.)↓"]])
    view.caption = "Table 3: Generation cost for each method."
    rels = kg_v2.table_relations(_schema(), view, [])
    assert rels[0]["unit"] == "min." and rels[0]["caption"] == "Table 3: Generation cost for each method."
    assert kg_v2.table_relations(_schema(), _view([["A", "1"]]), [])[0]["unit"] == ""


def test_an_epochs_column_keeps_same_named_rows_apart():
    # ViT Table 6: "ViT-L/16" trained for 7 and for 14 epochs are two rows, not one disputed cell
    cols = [
        {"index": 0, "role": "label", **BLANK},
        {"index": 1, "role": "other", **BLANK},
        {"index": 2, "role": "metric", **BLANK, "metric": "accuracy", "dataset": "Pets", "higher_is_better": "yes"},
    ]
    view = _view([["ViT-L/16", "7", "96.81"], ["ViT-L/16", "14", "97.11"]], paths=[["name"], ["Epochs"], ["Pets"]])
    rels = kg_v2.table_relations(_schema(cols=cols), view, [])
    scored = [(r["setting"], r["value"]) for r in rels if r["relation"] == "SCORED_ON"]
    assert scored == [("Epochs=7", "96.81"), ("Epochs=14", "97.11")]


@pytest.mark.parametrize(
    ("name", "text", "found"),
    [
        # RAG Table 6 prints only "NQ TQA WQ CT"; the schema names the datasets in full
        ("Natural Questions", "Model NQ TQA WQ CT Exact Match", True),
        ("TriviaQA", "Model NQ TQA WQ CT Exact Match", True),
        ("WebQuestions", "Model NQ TQA WQ CT", True),
        ("CuratedTrec", "Model NQ TQA WQ CT", True),
        ("Penn Treebank", "Model NQ TQA WQ CT", False),
        ("ImageNet", "IN-1k ImageNet-21k", False),  # one word: no abbreviation to check
        ("Natural Questions", "the NQ-open split", False),  # part of a longer token
    ],
)
def test_abbreviated_in(name, text, found):
    assert kg_v2.abbreviated_in(name, text) is found
