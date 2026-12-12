"""
FYP-131: the required-fact plan (`fact_plan.build_plan`) and its coverage check. The plan lists the
supported facts a training / architecture answer should keep, each with its evidence id, stage,
subject and quantities; the check says which of them an answer kept, lost to the length cap or never
wrote, keeping subject, stage, quantity, unit and provenance together. No LLM: StubLLM only.
"""

from __future__ import annotations

import fact_plan as fp
import summarize_v2 as sv2
from tests.fixtures.fakes import StubLLM

EVIDENCE = (
    "[E1] (2. Related Work, p.2) Earlier encoders use 7B parameters and 32 layers.\n\n"
    "[E2] (3. Method > 3.1. Architecture, p.3) The encoder has about 400M parameters, made of a 100M Alpha-net "
    "and a 300M Beta-net connected in series. The decoder has 24 layers.\n\n"
    "[E3] (3. Method > 3.3. Training > 3.3.1. Encoder Pretraining, p.4) Training runs in two stages. "
    "In this stage we use 20M pages of PDF data. We train for 3 epochs with a batch size of 512 and a learning "
    "rate of 1e-4.\n\n"
    "[E4] (3. Method > 3.3. Training > 3.3.2. Joint Tuning, p.4) We use 16 nodes (each with 8 H100 GPUs) and a "
    "learning rate of 2e-5. The training speed is 50B tokens/day.\n\n"
    "[E5] figure (p.5) Figure 2 shows 900M sampled images."
)


def q(text: str) -> list[tuple[str, str, str]]:
    return [(x.value, x.scale, x.unit) for x, _ in fp.quantities(text)]


def by_eid(plan: list[fp.PlannedFact], eid: str) -> list[fp.PlannedFact]:
    return [f for f in plan if f.eid == eid]


# ─────────────────────────────────────────────
# Quantities: value, scale and unit
# ─────────────────────────────────────────────
def test_quantities_keep_scale_unit_and_named_settings():
    assert q("We collect 30M pages and 600 K data samples, about 2 million images.") == [
        ("30", "M", "page"),
        ("600", "K", "item"),
        ("2", "M", "item"),
    ]
    assert q("Trained for 2 epochs with a batch size of 1280 and a learning rate of 5e-5.") == [
        ("2", "", "epoch"),
        ("1280", "", "batch size"),
        ("5e-5", "", "learning rate"),
    ]
    assert q("data parallelism (DP) of 40, 20 nodes (each with 8 A100-40G GPUs)") == [
        ("40", "", "data parallelism"),
        ("20", "", "node"),
        ("8", "", "gpu"),
    ]
    assert q("a 2-layer module performs 16× downsampling of a 1024×1024 image; 20% of the data") == [
        ("2", "", "layer"),
        ("16", "", "x"),
        ("1024x1024", "", "resolution"),
        ("20", "", "%"),
    ]
    assert q("90 B tokens/day") == [("90", "B", "token/day")]


def test_bare_numbers_versions_and_citations_are_not_quantities():
    assert q("As shown in Figure 3 and Section 3.4 [17], OCR 1.0 and 2.0 data are used [19, 20].") == []
    assert q("one of the two encoders") == []  # a number word needs a unit
    assert q("it is trained in two stages") == [("2", "", "stage")]
    assert q("gpt-oss writes 5e‑5 and 30 M pages") == [("30", "M", "page")]  # no unit for 5e-5
    assert q("a learning rate of 5e‑5") == [("5e-5", "", "learning rate")]
    assert q("trained on 1\u202f853 pages") == [("1853", "", "page")]  # FYP-130: a thin gap joins groups


def test_same_quantity_needs_the_same_setting_and_compatible_units():
    (lr,) = [x for x, _ in fp.quantities("a learning rate of 3e-5")]
    (bs,) = [x for x, _ in fp.quantities("batch size 3e-5")]
    (pages,) = [x for x, _ in fp.quantities("30M pages")]
    (bare,) = [x for x, _ in fp.quantities("approximately 30M.")]
    (tokens,) = [x for x, _ in fp.quantities("30M tokens")]
    assert not fp.same_quantity(lr, bs)
    assert fp.same_quantity(pages, bare) and fp.same_quantity(bare, pages)
    assert not fp.same_quantity(pages, tokens)


# ─────────────────────────────────────────────
# The plan
# ─────────────────────────────────────────────
def test_training_plan_orders_requirements_and_keeps_throughput_optional():
    plan = fp.build_plan("training", EVIDENCE)
    assert [(f.id, f.eid, f.requirement, f.priority) for f in plan] == [
        ("F1", "E3", "stages", "required"),
        ("F2", "E3", "data", "required"),
        ("F3", "E3", "implementation", "required"),
        ("F4", "E4", "implementation", "required"),
        ("F5", "E4", "throughput", "optional"),
    ]
    f3, f4 = plan[2], plan[3]
    assert f3.stage == "Encoder Pretraining" and f4.stage == "Joint Tuning"
    assert f3.section == "3. Method > 3.3. Training > 3.3.1. Encoder Pretraining"
    assert [(x.value, x.unit) for x in f4.quantities] == [("16", "node"), ("8", "gpu"), ("2e-5", "learning rate")]
    # related work (E1), architecture sections (E2) and figure descriptions (E5) are not training facts
    assert not by_eid(plan, "E1") and not by_eid(plan, "E2") and not by_eid(plan, "E5")


def test_architecture_plan_binds_unitless_sizes_to_their_component():
    plan = [f for f in fp.build_plan("architecture", EVIDENCE) if f.quantities]
    assert [f.eid for f in plan] == ["E2", "E2"]  # training sections are not architecture
    sizes = plan[0].quantities
    assert [(x.text, x.unit, x.subject) for x in sizes] == [
        ("400M parameters", "parameter", ""),
        ("100M", "", "Alpha-net"),
        ("300M", "", "Beta-net"),
    ]
    assert plan[1].quantities[0].text == "24 layers"


def test_plan_caps_required_facts_and_skips_repeats():
    items = "\n\n".join(
        f"[E{i}] (3. Data, p.{i}) We collect {i}M pages of data. We collect {i}M pages of data again."
        for i in range(1, 16)
    )
    plan = fp.build_plan("training", items)
    required = [f for f in plan if f.priority == "required"]
    assert len(required) == fp.PLAN_MAX_REQUIRED and len(plan) == fp.PLAN_MAX_REQUIRED + 3
    assert [f.eid for f in plan] == [f"E{i}" for i in range(1, 16)]  # one fact per item: the repeat is skipped
    assert fp.build_plan("results", EVIDENCE) == [] and fp.build_plan("training", "") == []


def test_worked_examples_are_optional():
    ev = (
        "[E1] (3. Method > 3.2. Encoder, p.3) The encoder has 12 layers. Assuming a 1024×1024 input, "
        "it yields 1024/16×1024/16=4096 tokens."
    )
    plan = fp.build_plan("architecture", ev)
    assert [(f.priority, f.quantities[0].text) for f in plan] == [("required", "12 layers"), ("optional", "1024×1024")]


def test_plan_prompt_lists_required_then_optional_facts():
    text = fp.plan_prompt(fp.build_plan("training", EVIDENCE))
    assert text.startswith("FACT PLAN") and text.index("Required:") < text.index("Optional, only if words remain:")
    assert "- F3 [E3] implementation, Encoder Pretraining: 3 epochs; batch size of 512; learning rate of 1e-4" in text
    assert "- F5 [E4] throughput, Joint Tuning: 50B tokens/day" in text
    assert "each number with its unit" in text and fp.plan_prompt([]) == ""


# ─────────────────────────────────────────────
# Coverage: subject, stage, quantity, unit, provenance
# ─────────────────────────────────────────────
PLAN = fp.build_plan("training", EVIDENCE, claims=False)  # built at import, before conftest pins the modes
F3, F4 = PLAN[2], PLAN[3]


def test_a_fact_is_written_only_with_its_own_evidence_id():
    ok = fp.check_fact(F3, ["Stage one trains for 3 epochs, batch size 512, learning rate 1e-4 [E3]."])
    assert (ok.status, ok.matched, ok.issues) == ("written", [0, 1, 2], [])
    partial = fp.check_fact(F3, ["It trains for 3 epochs [E3]."])
    assert (partial.status, partial.matched) == ("partial", [0])
    wrong = fp.check_fact(F3, ["It trains for 3 epochs with batch size 512 and learning rate 1e-4 [E4]."])
    assert wrong.status == "misattributed" and wrong.issues[0] == "provenance: 3 epochs cites E4, not E3"
    assert fp.check_fact(F3, ["No numbers here [E3]."]).status == "missing"


def test_a_stage_bound_setting_named_under_a_sibling_stage_is_misattributed():
    stages = fp.plan_stages(PLAN)
    swapped = fp.check_fact(
        F4, ["During encoder pretraining, 16 nodes with 8 GPUs used learning rate 2e-5 [E4]."], stages
    )
    assert swapped.status == "partial" and swapped.matched == [0, 1]
    assert swapped.issues == ["stage: names Encoder, Pretraining, not Joint, Tuning"]
    right = fp.check_fact(F4, ["Joint tuning uses 16 nodes, 8 H100 GPUs and learning rate 2e-5 [E4]."], stages)
    assert right.status == "written"
    # the GPU model is a part of the hardware fact: "8 GPUs" alone does not state it
    no_model = fp.check_fact(F4, ["Joint tuning uses 16 nodes, 8 GPUs and learning rate 2e-5 [E4]."], stages)
    assert no_model.status == "partial" and no_model.matched == [0, 1, 2]


def test_a_unitless_size_needs_its_component():
    sizes = fp.build_plan("architecture", EVIDENCE)[0]
    swapped = fp.check_fact(sizes, ["The 400M-parameter encoder pairs a 100M Beta-net with a 300M Alpha-net [E2]."])
    assert swapped.status == "partial" and "subject: 100M without Alpha-net" in swapped.issues
    right = fp.check_fact(sizes, ["The encoder (400M parameters) is a 100M Alpha-net plus a 300M Beta-net [E2]."])
    assert right.status == "written"


def test_coverage_report_separates_kept_trimmed_never_written_and_optional():
    draft = [
        "Training runs in two stages [E3].",
        "Stage one uses 20M pages of PDF data, 3 epochs, batch size 512 and learning rate 1e-4 [E3].",
        "Joint tuning uses 16 nodes with 8 H100 GPUs [E4].",
        "Throughput is 50B tokens/day [E4].",
    ]
    fitted = draft[:2]
    rep = fp.coverage_report(PLAN, draft, fitted, fitted)
    assert rep["schema"] == fp.COVERAGE_SCHEMA and rep["plan_schema"] == fp.PLAN_SCHEMA
    assert rep["required"] == {
        "kept": ["F1", "F2", "F3"],
        "partial": [],
        "trimmed": ["F4"],
        "misattributed": [],
        "never_written": [],
    }
    assert rep["optional"]["trimmed"] == ["F5"]
    assert rep["facts"]["F4"] == {
        "status": "trimmed",
        "draft": "partial",
        "final": "missing",
        "missing": ["16 nodes", "8 H100 GPUs", "learning rate of 2e-5", "H100 GPUs"],
        "trimmed": ["16 nodes", "8 H100 GPUs", "H100 GPUs"],
    }
    never = fp.coverage_report(PLAN, fitted, fitted, fitted)
    assert never["required"]["never_written"] == ["F4"] and never["optional"]["never_written"] == ["F5"]
    assert fp.required_written(PLAN, draft) == 3


def test_citations_lost_after_the_trim_count_as_misattributed():
    sent = ["Stage one uses 20M pages of PDF data [E3]."]
    rep = fp.coverage_report(PLAN, sent, sent, ["Stage one uses 20M pages of PDF data."])
    assert rep["facts"]["F2"]["status"] == "misattributed"


# ─────────────────────────────────────────────
# answer_field: the plan reaches the prompt, the coverage reaches the debug info
# ─────────────────────────────────────────────
ANSWER = (
    "Training runs in two stages [E3]. Stage one uses 20M pages of PDF data for 3 epochs with batch size 512 "
    "and learning rate 1e-4 [E3]."
)


def test_answer_field_puts_the_plan_in_the_prompt_and_records_coverage():
    llm = StubLLM({"text": ANSWER})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False, fact_rewrite=False)
    assert "\n\nFACT PLAN (" in llm.calls[0]["prompt"] and "- F4 [E4] implementation" in llm.calls[0]["prompt"]
    assert [f["id"] for f in info["fact_plan"]] == ["F1", "F2", "F3", "F4", "F5"]
    assert info["fact_coverage"]["required"]["kept"] == ["F1", "F2", "F3"]
    assert info["fact_coverage"]["required"]["never_written"] == ["F4"]
    assert info["drafts"] == [{"call": "initial", "text": ANSWER, "trimmed_sentences": 0}]


def test_answer_field_repair_prompt_keeps_the_plan_and_drafts_record_each_call():
    llm = StubLLM({"text": [ANSWER.replace("512", "777"), ANSWER]})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=True, fact_rewrite=False)
    assert len(llm.calls) == 2 and "FACT PLAN" in llm.calls[1]["prompt"]
    assert [d["call"] for d in info["drafts"]] == ["initial", "number_repair"]
    assert info["fact_coverage"]["required"]["kept"] == ["F1", "F2", "F3"]


def test_no_plan_when_disabled_or_for_fields_without_requirements():
    llm = StubLLM({"text": ANSWER})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False, fact_plan=False)
    assert "FACT PLAN" not in llm.calls[0]["prompt"] and "fact_plan" not in info and "fact_coverage" not in info
    llm = StubLLM({"text": ANSWER})
    _, info = sv2.answer_field("results", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert "FACT PLAN" not in llm.calls[0]["prompt"] and "fact_coverage" not in info


# ─────────────────────────────────────────────
# Review cases (FYP-131 review, 2026-10-16)
# ─────────────────────────────────────────────
def test_overlapping_chunks_share_the_provenance():
    ev = (
        "[E1] (3. Method > 3.3. Training, p.4) We train for 2 epochs with a batch size of 1280.\n\n"
        "[E2] (3. Method > 3.3. Training, p.5) We train for 2 epochs with a batch size of 1280. Then we stop."
    )
    (fact,) = fp.build_plan("training", ev)
    assert fact.eids == ("E1", "E2") and fact.as_dict()["also"] == ("E2",)
    assert fp.check_fact(fact, ["Training takes 2 epochs with batch size 1280 [E2]."]).status == "written"


def test_a_size_glued_to_parameter_keeps_its_component():
    sizes = fp.build_plan("architecture", EVIDENCE)[0]
    glued = "The encoder (400M parameters) is an 100M-parameter Alpha-net and a 300M-parameter Beta-net [E2]."
    assert fp.check_fact(sizes, [glued]).status == "written"
    before = "The encoder (400M parameters) pairs Alpha-net with 100M, Beta-net with 300M [E2]."
    assert fp.check_fact(sizes, [before]).status == "written"


def test_capitalised_words_and_abbreviations_do_not_change_quantities():
    assert q("Using 160 GPUs, we train") == [("160", "", "gpu")]
    assert q("The 2 GPUs and ViT-L 24 layers") == [("2", "", "gpu"), ("24", "", "layer")]
    assert q("12 BERT layers, 6 MLP blocks, 100 MB") == [("12", "", "layer"), ("6", "", "block")]
    assert q("Figure 5 images") == []


def test_a_heading_with_parentheses_and_a_setting_range():
    ev = "[E1] (3. Method > 3.5. Training (Stage 2), p.4) We decay the learning rate from 5e-5 to 3e-5."
    (fact,) = fp.build_plan("training", ev)
    assert fact.stage == "Training (Stage 2)" and fact.text.startswith("We decay")
    assert [(x.value, x.unit) for x in fact.quantities] == [("5e-5", "learning rate"), ("3e-5", "learning rate")]


def test_exponents_are_not_subject_terms():
    assert [t for t, _ in fp.subject_terms("a learning rate of 5e-5 on a 1024x1024 image with SAM-base")] == [
        "SAM-base"
    ]


# ─────────────────────────────────────────────
# Second review (PR #96, 2026-10-17)
# ─────────────────────────────────────────────
def test_a_setting_range_does_not_swallow_the_next_quantity():
    assert q("a batch size of 512 and 2 epochs") == [("512", "", "batch size"), ("2", "", "epoch")]
    assert q("a learning rate of 5e-5 and 8 A100 GPUs") == [("5e-5", "", "learning rate"), ("8", "", "gpu")]
    assert q("a sequence length of 4096 and 8192 tokens") == [("4096", "", "sequence length"), ("8192", "", "token")]
    assert q("a batch size between 32 and 64") == [("32", "", "batch size"), ("64", "", "batch size")]


def test_subjects_bind_on_one_side_and_ignore_citations():
    for sentence in (
        "SAM-base [17] has 80M and CLIP-large [18] has 300M, connected in series.",
        "SAM-base (80M) and CLIP-large (300M) are connected in series.",
        "It is composed of an 80M SAM-base [17] and a 300M CLIP-large [29].",
    ):
        ev = f"[E1] (3. Method > 3.1. Architecture, p.3) The encoder has 380M parameters. {sentence}"
        fact = [f for f in fp.build_plan("architecture", ev) if f.quantities][-1]
        assert [(x.text, x.subject) for x in fact.quantities] == [("80M", "SAM-base"), ("300M", "CLIP-large")], sentence
        assert fp.check_fact(fact, ["SAM-base has 80M and CLIP-large has 300M [E1]."]).status == "written"
        assert fp.check_fact(fact, ["CLIP-large has 80M and SAM-base has 300M [E1]."]).status == "misattributed"


def test_metadata_without_a_page_and_a_stage_repeated_in_another_section():
    ev = (
        "[E1] (3.2 Training (Stage 2)) We train for 2 epochs.\n\n"
        "[E2] (Training) As in Smith et al., p.12 (see Table 3), we use 30M pages of data.\n\n"
        "[E4] (3.3 Stage 3) We train for 2 epochs."
    )
    plan = fp.build_plan("training", ev)
    assert sorted((f.eid, f.stage) for f in plan) == [
        ("E1", "Training (Stage 2)"),
        ("E2", "Training"),
        ("E4", "Stage 3"),
    ]
    assert next(f for f in plan if f.eid == "E2").text.startswith("As in Smith")


# ─────────────────────────────────────────────
# FYP-133: facts without a number (connections, component roles)
# ─────────────────────────────────────────────
# Two paper shapes, neither tuned to a real paper: a pipeline of named parts, and an encoder-decoder.
PIPELINE = (
    "[E1] (3. Method > 3.1. Overview, p.3) Specifically, Alpha-net and Beta-net run in parallel and their "
    "outputs are merged. The compressor reduces the number of vision tokens before the decoder.\n\n"
    "[E2] (3. Method > 3.2. Heads, p.4) The reranker selects the most relevant passages for each query. "
    "The projector compresses the 4096 patch tokens by 16×."
)
ENCDEC = (
    "[E1] (3. Model Architecture > 3.1. Stacks, p.3) The encoder is composed of a stack of N = 6 identical "
    "layers. The Transformer feeds the output of the encoder into the decoder.\n\n"
    "[E2] (3. Model Architecture > 3.2. Attention, p.4) Multi-head attention allows the model to jointly "
    "attend to information from different representation subspaces."
)


def arch(evidence: str) -> dict[str, fp.PlannedFact]:
    return {f.requirement + str(i): f for i, f in enumerate(fp.build_plan("architecture", evidence))}


def test_quantity_less_sentences_become_connection_and_role_facts():
    plan = fp.build_plan("architecture", PIPELINE)
    assert sorted((f.requirement, f.parts, f.priority) for f in plan) == [
        ("connections", ("Alpha-net + Beta-net (parallel)",), "required"),
        ("roles", ("compressor: number vision tokens decoder",), "required"),
        ("roles", ("reranker: relevant passages query",), "required"),
        ("sizes", ("4096 patch tokens", "16×"), "required"),
    ]
    by_req = {f.requirement: f for f in plan if f.claim}
    conn = by_req["connections"]
    assert conn.quantities == () and conn.claim.kind == "connection"
    # "Specifically" opens the sentence: not a named part; the sentence's own parts are
    assert conn.claim.anchors == ("Alpha-net", "Beta-net") and conn.claim.cue == "parallel"
    roles = [f for f in plan if f.requirement == "roles"]
    assert sorted(f.claim.anchors[0] for f in roles) == ["compressor", "reranker"]
    # a number makes it a size, not a role ("The projector compresses the 4096 patch tokens by 16×")
    assert [f.requirement for f in plan if f.eid == "E2" and f.quantities] == ["sizes"]
    # A default configuration assignment is no longer demoted as a worked example.
    config_plan = fp.build_plan("architecture", ENCDEC)
    assert config_plan[0].requirement == "sizes" and config_plan[0].priority == "required"
    assert any(f.requirement == "connections" and f.priority == "required" for f in config_plan)
    assert {f.claim.cue for f in fp.build_plan("architecture", ENCDEC) if f.claim and f.claim.kind == "connection"} == {
        "sequence"
    }


def test_a_connection_needs_its_parts_and_a_cue_of_the_same_class():
    (conn,) = [f for f in fp.build_plan("architecture", ENCDEC) if f.requirement == "connections"]
    assert conn.claim.anchors == ("Transformer", "encoder", "decoder")
    for text in (
        "The Transformer passes the encoder output to the decoder [E1].",
        "In the Transformer the decoder follows the encoder: the encoder is followed by the decoder [E1].",
        "The Transformer feeds the encoder into the decoder [E1].",
    ):
        assert fp.check_fact(conn, [text]).status == "written", text
    for text, why in (
        ("The Transformer has an encoder and a decoder [E1].", "no connection cue"),
        ("The Transformer runs the encoder and the decoder in parallel [E1].", "another class"),
        ("The encoder feeds the decoder [E1].", "a part missing"),
    ):
        assert fp.check_fact(conn, [text]).status == "missing", why
    wrong = fp.check_fact(conn, ["The Transformer feeds the encoder into the decoder [E2]."])
    assert wrong.status == "misattributed" and wrong.issues[0].startswith("provenance: Transformer + encoder")


def test_a_plain_link_accepts_any_cue_and_a_sequence_does_not_accept_a_plain_link():
    link = fp.Claim("connection", ("Alpha-net", "Beta-net"), "link")
    seq = fp.Claim("connection", ("Alpha-net", "Beta-net"), "sequence")
    for text in ("Alpha-net and Beta-net are connected.", "Alpha-net is followed by Beta-net."):
        assert fp.claim_hits(link, text) == [0], text
    assert fp.claim_hits(seq, "Alpha-net and Beta-net are connected.") == []
    assert fp.claim_hits(seq, "Alpha-net then Beta-net.") == [0]
    assert fp.cue_classes("connected in series") == {"sequence", "link"}


def test_a_role_needs_its_component_and_half_of_its_words():
    by_name = {f.claim.anchors[0]: f for f in fp.build_plan("architecture", PIPELINE) if f.requirement == "roles"}
    reranker, compressor = by_name["reranker"], by_name["compressor"]
    assert reranker.claim.keywords == ("relevant", "passages", "query") and reranker.claim.need == 2
    assert fp.check_fact(reranker, ["The reranker picks the relevant passages per query [E2]."]).status == "written"
    assert fp.check_fact(reranker, ["The reranker is a model [E2]."]).status == "missing"
    assert fp.check_fact(reranker, ["The relevant passages for a query are chosen [E2]."]).status == "missing"
    assert fp.check_fact(reranker, ["The reranker picks the relevant passages per query [E1]."]).status == (
        "misattributed"
    )
    assert fp.check_fact(compressor, ["The compressor cuts how many vision tokens reach it [E1]."]).status == "written"
    # a compressor named inside "compress..." is the component, not the role verb
    assert compressor.claim.anchors == ("compressor",)


def test_a_role_in_the_attention_shape_and_sentence_openers_are_not_components():
    plan = {f.requirement: f for f in fp.build_plan("architecture", ENCDEC) if f.claim}
    role = plan["roles"]
    assert role.claim.anchors == ("Multi-head",)
    assert [t for t, _ in fp.anchor_terms("Specifically, Alpha-net uses the encoder.")] == ["Alpha-net", "encoder"]
    assert [t for t, _ in fp.anchor_terms("Alpha-net and Alpha-Net use encoders and the encoder.")] == [
        "Alpha-net",
        "encoder",
    ]
    # an architecture sentence with a size and no cue stays a quantity fact; "N = 6" is a worked-example-like
    assert [f.requirement for f in fp.build_plan("architecture", ENCDEC) if f.quantities] == ["sizes"]


def test_a_sentence_with_numbers_also_states_its_connection():
    """ "... 400M parameters, made of a 100M Alpha-net and a 300M Beta-net connected in series": the sizes and
    the way the parts connect are two facts, each checked on its own."""
    plan = fp.build_plan("architecture", EVIDENCE)
    sizes = next(f for f in plan if f.quantities and f.eid == "E2" and f.quantities[0].text == "400M parameters")
    (conn,) = [f for f in plan if f.claim and f.claim.kind == "connection"]
    assert (
        conn.eid == "E2" and conn.claim.anchors == ("encoder", "Alpha-net", "Beta-net") and conn.claim.cue == "sequence"
    )
    only_numbers = ["The encoder has 400M parameters: a 100M Alpha-net and a 300M Beta-net [E2]."]
    assert fp.check_fact(sizes, only_numbers).status == "written"
    assert fp.check_fact(conn, only_numbers).status == "missing"  # the numbers say nothing of the connection
    both = ["In the encoder, Alpha-net (100M) feeds Beta-net (300M) [E2]."]
    assert fp.check_fact(conn, both).status == "written"


def test_claim_facts_repeat_across_overlapping_chunks_like_quantity_facts():
    ev = (
        "[E1] (3. Method > 3.1. Overview, p.3) Alpha-net and Beta-net run in parallel.\n\n"
        "[E2] (3. Method > 3.1. Overview, p.4) Alpha-net and Beta-net run in parallel. Gamma-net runs after them."
    )
    (fact,) = fp.build_plan("architecture", ev)
    assert fact.eids == ("E1", "E2")
    assert fp.check_fact(fact, ["Alpha-net and Beta-net run in parallel [E2]."]).status == "written"


def test_the_prompt_lists_claim_facts_and_says_how_to_state_them():
    text = fp.plan_prompt(fp.build_plan("architecture", PIPELINE))
    assert "- F2 [E1] connections, Overview: Alpha-net + Beta-net (parallel)" in text
    assert "A fact without a number lists the terms to name" in text
    assert "A fact without a number" not in fp.plan_prompt(fp.build_plan("training", EVIDENCE))


# ─────────────────────────────────────────────
# FYP-133: evaluation requirements
# ─────────────────────────────────────────────
EVAL = (
    "[E1] (4. Experiments > 4.1. Setup, p.5) We evaluate on the Alpha-Bench and Beta-Eval benchmarks. "
    "Quality is measured by edit distance and BLEU.\n\n"
    "[E2] (4. Experiments > 4.2. Analysis, p.6) We break down the scores by document category and by language. "
    "A qualitative study of generated slides is shown in Figure 5. Human raters scored 40 videos.\n\n"
    "[E3] (4. Experiments > 4.3. Training details, p.6) We evaluate every 500 steps on the Delta-Set benchmark.\n\n"
    "[E4] (5. Related Work, p.8) Prior work uses the Epsilon-Set benchmark.\n\n"
    "[E5] table (p.7) Alpha-Bench | edit distance | 0.12"
)


def test_evaluation_plan_lists_benchmarks_metrics_breakdowns_and_qualitative_studies():
    plan = fp.build_plan("evaluation", EVAL)
    assert [(f.id, f.requirement, f.eid, f.parts) for f in plan] == [
        ("F1", "benchmarks", "E1", ("Alpha-Bench", "Beta-Eval")),
        ("F2", "metrics", "E1", ("edit distance", "BLEU")),
        ("F3", "breakdowns", "E2", ("breakdowns: scores document category language",)),
        ("F4", "qualitative", "E2", ("qualitative: study generated slides shown",)),
    ]
    assert all(f.priority == "required" and f.quantities == () for f in plan)
    # training details (E3), related work (E4) and table rows (E5) are not evaluation facts
    assert {f.eid for f in plan} == {"E1", "E2"}


def test_results_numbers_in_an_evaluation_sentence_are_not_planned_as_quantities():
    ev = "[E1] (4. Experiments > 4.3. Results, p.6) Gamma-Net reaches 91.2% accuracy on the Alpha-Bench benchmark."
    (fact,) = fp.build_plan("evaluation", ev)
    assert fact.quantities == () and "91.2%" not in " ".join(fact.parts)
    assert fp.check_fact(fact, ["It is scored on Alpha-Bench with Gamma-Net and accuracy [E1]."]).status == "written"


def test_a_benchmark_fact_is_partial_until_every_name_is_stated():
    benchmarks, metrics, *_ = fp.build_plan("evaluation", EVAL)
    one = fp.check_fact(benchmarks, ["It is evaluated on Alpha-Bench [E1]."])
    assert (one.status, one.matched) == ("partial", [0])
    both = fp.check_fact(benchmarks, ["It is evaluated on Alpha-Bench and Beta-Eval [E1]."])
    assert both.status == "written"
    assert fp.check_fact(benchmarks, ["It is evaluated on Alpha-Bench and Beta-Eval [E3]."]).status == "misattributed"
    assert fp.check_fact(metrics, ["Quality is edit distance and BLEU [E1]."]).status == "written"
    assert fp.check_fact(metrics, ["Quality is scored by accuracy [E1]."]).status == "missing"


def test_breakdown_and_qualitative_facts_need_the_topic_and_a_word_of_its_clause():
    _, _, breakdown, qualitative = fp.build_plan("evaluation", EVAL)
    assert fp.check_fact(breakdown, ["Scores are reported per category and per language [E2]."]).status == "written"
    assert fp.check_fact(breakdown, ["Scores are reported overall [E2]."]).status == "missing"
    assert fp.check_fact(breakdown, ["The breakdown covers other things [E2]."]).status == "missing"
    assert fp.check_fact(qualitative, ["A qualitative study shows the generated slides [E2]."]).status == "written"
    assert fp.check_fact(qualitative, ["Results are good [E2]."]).status == "missing"
    assert fp.check_fact(qualitative, ["A qualitative study shows the generated slides [E5]."]).status == (
        "misattributed"
    )


def test_evaluation_coverage_separates_kept_and_never_written_with_no_cap():
    plan = fp.build_plan("evaluation", EVAL)
    answer = ["It is evaluated on Alpha-Bench and Beta-Eval [E1].", "A qualitative study shows the slides [E2]."]
    rep = fp.coverage_report(plan, answer, answer, answer)
    assert rep["required"]["kept"] == ["F1", "F4"]
    assert rep["required"]["never_written"] == ["F2", "F3"] and not rep["required"]["trimmed"]
    assert rep["facts"]["F2"]["missing"] == ["edit distance", "BLEU"]
    assert fp.required_written(plan, answer) == 2


def test_evaluation_prompt_and_debug_record_reach_answer_field():
    llm = StubLLM({"text": "It is evaluated on Alpha-Bench and Beta-Eval [E1]."})
    _, info = sv2.answer_field("evaluation", "q", "t", "p", EVAL, llm, verify=False)
    assert "- F1 [E1] benchmarks, Setup: Alpha-Bench; Beta-Eval" in llm.calls[0]["prompt"]
    assert [f["requirement"] for f in info["fact_plan"]] == ["benchmarks", "metrics", "breakdowns", "qualitative"]
    assert info["fact_plan"][0]["claim"]["anchors"] == ("Alpha-Bench", "Beta-Eval")
    assert info["fact_coverage"]["required"]["kept"] == ["F1"]
    # the evaluation contract's word cap (2026-11-12) gives it the one bounded fact rewrite of the other fields
    assert len(llm.calls) == 2 and info["fact_rewrite"]["never_written"] == ["F2", "F3", "F4"]


# The 2026-11-12 ensemble run: the plan held six benchmark-name and six metric-name facts, so the
# flip-averaged validation predictions and the train / test slice split were never asked for.
PROTOCOL = (
    "[E1] (4. Experiments > 4.1. Setup, p.5) We evaluate on the Alpha-Bench benchmark. "
    "Predictions for horizontally flipped images are flipped back and averaged with the original predictions. "
    "The model is trained on slices 10 and 12 and evaluated on slice 11.\n\n"
    "[E2] (4. Experiments > 4.2. Analysis, p.6) Results use 5-fold cross-validation over the Beta-Set images.\n\n"
    "[E3] (4. Experiments > 4.3. Training details, p.6) Checkpoints are averaged after training."
)


def test_evaluation_plan_asks_for_the_protocol():
    plan = fp.build_plan("evaluation", PROTOCOL)
    assert [(f.requirement, f.eid) for f in plan] == [
        ("benchmarks", "E1"),
        ("protocol", "E1"),
        ("protocol", "E1"),
        ("protocol", "E2"),
    ]
    assert all(f.priority == "required" for f in plan)  # training details (E3) stay out
    flip, split, folds = plan[1:]
    assert fp.check_fact(flip, ["Flipped predictions are averaged with the original predictions [E1]."]).status == (
        "written"
    )
    assert fp.check_fact(flip, ["The model is evaluated on Alpha-Bench [E1]."]).status == "missing"
    assert fp.check_fact(split, ["It is trained on slices 10 and 12 and evaluated on slice 11 [E1]."]).status == (
        "written"
    )
    assert fp.check_fact(folds, ["Scores use 5-fold cross-validation on the Beta-Set images [E2]."]).status == (
        "written"
    )


def test_a_test_set_named_as_a_benchmark_stays_a_benchmark_fact():
    ev = "[E1] (4. Experiments > 4.1. Setup, p.5) We report scores on the Alpha-Bench test set."
    assert [f.requirement for f in fp.build_plan("evaluation", ev)] == ["benchmarks"]


# ─────────────────────────────────────────────
# The 2026-10-20 same-model comparison: a unit carried by a setting, named training methods, and
# implementation facts per stage (outputs/model_compare_2026-10-20, training)
# ─────────────────────────────────────────────
def test_a_setting_that_carries_its_unit_matches_that_unit():
    # the DeepSeek pair: the answer named the setting, the evidence only the unit, so the cap's loss of
    # "8192 tokens" was scored partial instead of trimmed and the rewrite never ran
    (setting,) = [x for x, _ in fp.quantities("processed to a sequence length of 8192 tokens [E4].")]
    (tokens,) = [x for x, _ in fp.quantities("with all data processed to a length of 8192 tokens")]
    assert (setting.unit, setting.text, fp.carried_unit(setting)) == (
        "sequence length",
        "sequence length of 8192 tokens",
        "token",
    )
    assert fp.same_quantity(tokens, setting) and fp.same_quantity(setting, tokens)
    # the two named units must still agree, a setting without a unit stays a setting, a bare number names neither
    (images,) = [x for x, _ in fp.quantities("8192 images")]
    (plain,) = [x for x, _ in fp.quantities("a sequence length of 8192.")]
    (bare,) = [x for x, _ in fp.quantities("about 8192 tokens")[:1]]
    assert not fp.same_quantity(images, setting) and not fp.same_quantity(setting, images)
    assert not fp.same_quantity(tokens, plain) and fp.carried_unit(plain) == ""
    assert fp.same_quantity(bare, setting)
    (lr,) = [x for x, _ in fp.quantities("a learning rate of 8192 tokens")]
    assert not fp.same_quantity(lr, setting)  # two settings must be the same setting
    assert q("a batch size of 512 and 2 epochs") == [("512", "", "batch size"), ("2", "", "epoch")]


def test_a_trimmed_setting_named_in_the_answer_counts_as_trimmed():
    evidence = (
        "[E1] (3. Training > 3.2 Text data, p.4) We add 10% text-only data, all processed to a length of 8192 tokens."
    )
    plan = fp.build_plan("training", evidence)
    draft = ["Text data is 10% of the mix [E1].", "It is processed to a sequence length of 8192 tokens [E1]."]
    rep = fp.coverage_report(plan, draft, draft[:1], draft[:1])
    assert rep["required"]["trimmed"] == ["F1"] and rep["facts"]["F1"]["trimmed"] == ["8192 tokens"]


def test_training_methods_are_named_by_kind_and_key():
    assert fp.training_methods(
        "using the AdamW [23] optimizer with cosine annealing scheduler [22] and a learning rate of 5e-5"
    ) == [("optimizer", "adamw", "AdamW optimizer"), ("scheduler", "cosine", "cosine annealing scheduler")]
    assert fp.training_methods("We use the AdamW optimizer with a step-based scheduler.") == [
        ("optimizer", "adamw", "AdamW optimizer"),
        ("scheduler", "step", "step-based scheduler"),
    ]
    assert fp.training_methods("pipeline parallelism (PP), FSDP and a multi-step learning rate schedule") == [
        ("parallelism", "pipeline", "pipeline parallelism"),
        ("parallelism", "fsdp", "FSDP"),
        ("scheduler", "multistep", "multi-step learning rate schedule"),
    ]
    # a named term before "optimizer" is one; a function word, a lower-case animal and a bare "cosine" are not
    assert fp.training_methods("The optimizer is the Foo-2 optimizer.") == [("optimizer", "foo-2", "Foo-2 optimizer")]
    assert fp.training_methods("a lion and the cosine similarity") == []


METHODS = (
    "[E1] (3. Training > 3.1 Stage One, p.4) We train for 2 epochs using the AdamW [7] optimizer with a cosine "
    "annealing scheduler and a learning rate of 5e-5.\n\n"
    "[E2] (3. Training > 3.2 Stage Two, p.4) The model uses pipeline parallelism (PP) over 4 parts, with a data "
    "parallelism (DP) of 16. Optimization uses the Adafactor optimizer.\n\n"
    "[E3] (3. Training > 3.2 Stage Two, p.5) Optimization uses the Adafactor optimizer."
)


def test_an_implementation_fact_lists_its_methods_after_its_quantities():
    plan = fp.build_plan("training", METHODS)
    one, pp, ada = plan
    assert one.parts == ("2 epochs", "learning rate of 5e-5", "AdamW optimizer", "cosine annealing scheduler")
    assert one.claim.kind == "methods" and one.claim.keywords == ("optimizer:adamw", "scheduler:cosine")
    # "data parallelism (DP) of 16" is a setting of the fact, not a method of its own
    assert pp.parts == ("4 parts", "data parallelism (DP) of 16", "pipeline parallelism")
    # a sentence with no number is a fact when it names a method; its repeat in the next chunk joins it
    assert (ada.quantities, ada.parts, ada.eids) == ((), ("Adafactor optimizer",), ("E2", "E3"))
    prompt = fp.plan_prompt(plan)
    assert "2 epochs; learning rate of 5e-5; AdamW optimizer; cosine annealing scheduler" in prompt
    assert "Name every training method a fact lists" in prompt and "A fact without a number" not in prompt


def test_coverage_notices_a_dropped_optimizer_and_schedule():
    one = fp.build_plan("training", METHODS)[0]
    dropped = fp.check_fact(one, ["Stage one trains for 2 epochs at a learning rate of 5e-5 [E1]."])
    assert (dropped.status, dropped.matched) == ("partial", [0, 1])
    adam = fp.check_fact(one, ["Stage one uses Adam, a cosine schedule, 2 epochs and lr 5e-5 [E1]."])
    assert adam.matched == [0, 1, 3]  # Adam is not AdamW
    full = ["Stage one uses AdamW with cosine annealing, 2 epochs and a learning rate of 5e-5 [E1]."]
    assert fp.check_fact(one, full).status == "written"
    wrong = fp.check_fact(one, ["Stage one uses the AdamW optimizer [E2]."])
    assert wrong.status == "misattributed" and wrong.issues == ["provenance: AdamW optimizer cites E2, not E1"]
    rep = fp.coverage_report([one], full, ["Stage one runs 2 epochs at a learning rate of 5e-5 [E1]."], [])
    assert rep["facts"]["F1"]["trimmed"] == ["AdamW optimizer", "cosine annealing scheduler"]


def test_each_stage_keeps_its_implementation_facts_before_further_data_counts():
    data = " ".join(f"We collect {n}M pages of data." for n in range(11, 19))
    evidence = (
        f"[E1] (3. Method > 3.1 Data, p.3) {data}\n\n"
        "[E2] (3. Method > 3.2 Training > 3.2.1 Stage One, p.4) Training runs in two stages. We train for 2 epochs. "
        "The batch size is 256. The sequence length is 2048. We use 4 nodes.\n\n"
        "[E3] (3. Method > 3.2 Training > 3.2.2 Stage Two, p.4) We use 8 nodes with 8 GPUs each. The model uses "
        "pipeline parallelism over 4 parts. We use the AdamW optimizer with a cosine scheduler and a learning rate "
        "of 1e-5."
    )
    plan = fp.build_plan("training", evidence)
    required = [f for f in plan if f.priority == "required"]
    assert len(required) == fp.PLAN_MAX_REQUIRED
    impl = [(f.stage, f.parts[0]) for f in required if f.requirement == "implementation"]
    # in evidence order, the old interleave filled the cap with the four stage-one settings and "8 nodes";
    # now each stage takes a slot in turn until implementation holds PLAN_STAGE_SLOTS, then the interleave
    # goes on as before
    assert impl == [
        ("Stage One", "2 epochs"),
        ("Stage One", "batch size is 256"),
        ("Stage One", "sequence length is 2048"),
        ("Stage One", "4 nodes"),
        ("Stage Two", "8 nodes"),
        ("Stage Two", "4 parts"),
        ("Stage Two", "learning rate of 1e-5"),
    ]
    stage_two = [f for f in required if f.stage == "Stage Two"]
    assert stage_two[-1].parts == ("learning rate of 1e-5", "AdamW optimizer", "cosine scheduler")
    # what makes room: the later counts of one dataset
    optional = [f.parts[0] for f in plan if f.priority == "optional"]
    assert optional == ["15M pages", "16M pages", "17M pages", "18M pages"]


# ─────────────────────────────────────────────
# writer_underwrite_review.md fixes B2, B3, B5 and C: check false negatives, the rewrite's name guard,
# and the plan's closing rule
# ─────────────────────────────────────────────
def test_a_dash_between_letters_does_not_hide_a_name():
    # Paper2Video architecture F1: the heading's "Talkinghead" against the draft's "talking-head"
    assert fp.names_term("parallel talking-head generation [E2]", "Talkinghead")
    assert fp.names_term("the Talkinghead module [E2]", "talking-head")
    assert fp.names_term("GPT-4.1 writes the script", "GPT-4.1")
    assert not fp.names_term("the talking heads", "Talkinghead")  # a space still separates two words
    assert not fp.names_term("pre-train then fine-tune", "pretrained")


def test_a_lower_case_word_glued_to_a_name_is_cut_from_the_anchor():
    # Paper2Video evaluation F2: "metrics-Meta Similarity" from the parse; no writer writes "metrics-Meta"
    terms = [t for t, _ in fp.anchor_terms("We propose metrics-Meta Similarity and PresentArena.", nouns=False)]
    assert terms == ["Meta", "Similarity", "PresentArena"]
    assert [t for t, _ in fp.anchor_terms("We use k-NN and the non-English split.", nouns=False)][:1] == ["k-NN"]


def test_model_names_skip_plain_capitalised_words_and_citations():
    text = (
        "The Talk builder integrates talking-head models (such as Hallo2 and FantasyTalking) [E3]. "
        "Table 2 reports BLEU for GPT-4.1 [E5][G2]."
    )
    assert fp.model_names(text) == ["Hallo2", "FantasyTalking", "BLEU", "GPT-4.1"]


def test_a_rewrite_that_drops_a_kept_name_joins_the_kept_answer_instead():
    # P2V fix7 (gt-027): the rewrite stated more required facts, was accepted whole and dropped the draft's
    # "Hallo2 and FantasyTalking" sentence, which no plan part held
    draft = "It is evaluated on Alpha-Bench and Beta-Eval [E1]. Prior work uses the Epsilon-Set benchmark [E4]."
    rewrite = "It is evaluated on Alpha-Bench and Beta-Eval [E1]. Quality is measured by edit distance and BLEU [E1]."
    llm = StubLLM({"text": [draft, rewrite]})
    answer, info = sv2.answer_field("evaluation", "q", "t", "p", EVAL, llm, verify=False)
    assert len(llm.calls) == 2
    assert "Epsilon-Set" in answer and "BLEU" in answer
    assert info["fact_rewrite"].get("extended") and info["fact_rewrite"]["accepted"]


def test_the_values_rule_makes_the_required_facts_a_floor():
    plan = fp.build_plan("training", EVIDENCE)
    prompt = fp.plan_prompt(plan)
    assert fp.VALUES_RULE in prompt and fp.FLOOR_RULE in prompt
    assert "one dense clause" not in prompt and "leave out optional facts" not in prompt
