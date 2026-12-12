"""
results_settings: the quantity parser over the setting strings the round-4 graphs actually store
(DeepSeek-OCR, Attention, Paper2Video), the comparator words a chat question uses, unit
compatibility, and the edges of every comparator. Pure functions, no fakes needed.
"""

from __future__ import annotations

import pytest

import results_settings as rs
from results_settings import Quantity as Q


def described(text):
    return [q.describe() for q in rs.parse_quantities(text)]


# ── stored settings, as kg_v2 wrote them in outputs/v2_round4_* ──────────────
@pytest.mark.parametrize(
    ("setting", "quantities"),
    [
        # DeepSeek-OCR, Table 2 (column header + row label) and sentences
        ("Vision Tokens=64; Text Tokens 600-700", ["64 visiontokens", "600-700 texttokens"]),
        ("Vision Tokens=100; Text Tokens 1200-1300", ["100 visiontokens", "1200-1300 texttokens"]),
        ("Vision Tokens =64", ["64 visiontokens"]),
        # FYP-37: Table 3's per-row budget, and the bracketed valid count the caption defines
        ("English / overall; Tokens=256; Valid Tokens=182; Mode=Base", ["256 tokens", "182 validtokens"]),
        ("Chinese / overall; Tokens=400; Valid Vision Tokens=285", ["400 tokens", "285 validvisiontokens"]),
        ("100 vision tokens", ["100 visiontokens"]),
        ("64 vision tokens", ["64 visiontokens"]),
        ("10 times that of vision tokens", ["10 times"]),  # a ratio, not 10 vision tokens
        ("compression ratio of 20", ["20 compressionratio"]),
        ("retains 60% accuracy", ["60 percent"]),
        # DeepSeek-OCR, Tables 3 and 4: no number in the setting
        ("English / overall", []),
        ("Chinese / formula", []),
        ("Overall; Mode / Type Tiny", []),
        ("Book; Mode / Type Guandam-M", []),
        ("near-lossless OCR compression", []),
        # Attention, Table 3 (variants) and Table 2
        (
            r"dev; base; N=6; d_model=512; d_{ff_ff}=2048; h=8; d_k=64; d_v=64; P_{drop_drop}=0.1; "
            r"\epsilon_{ls_ls}=0.1; train steps=100K",
            [
                "6 n",
                "512 dmodel",
                "2048 dff",
                "8 h",
                "64 dk",
                "64 dv",
                "0.1 pdrop",
                "0.1 epsilonls",
                "100000 trainsteps",
            ],
        ),
        ("dev; h=4; d_k=128; d_v=128", ["4 h", "128 dk", "128 dv"]),
        ("dev; N=positional embedding instead of sinusoids", []),
        ("Section 23", ["23"]),  # a name with a number, not a unit: "section" is no head word
        ("English-to-German", []),
        ("single-model", []),
        # Paper2Video
        ("Under.", []),
        ("Avg. Duration", []),
        ("Method PaperTalker (w/o Cursor)", []),
        ("", []),
        # forms the ticket names that the round-4 graphs do not store
        ("Tiny (64 tokens)", ["64 tokens"]),
        ("1024×1024", ["1024-1024 resolution"]),
        ("512 × 640 px", ["512-640 resolution"]),
        ("5-shot", ["5 shot"]),
        ("Tokens: 256(182)", ["256 tokens", "182"]),
    ],
)
def test_stored_settings(setting, quantities):
    assert described(setting) == quantities


# ── slot terms from the plan call ────────────────────────────────────────────
@pytest.mark.parametrize(
    ("term", "quantities"),
    [
        ("<100 tokens", ["<= 100 tokens"]),
        ("under 100 tokens", ["<= 100 tokens"]),
        ("under 100 vision tokens", ["<= 100 visiontokens"]),
        ("below 100 visual tokens", ["<= 100 visiontokens"]),
        ("fewer than 100 vision tokens", ["<= 100 visiontokens"]),
        ("at most 100 tokens", ["<= 100 tokens"]),
        ("up to 100 tokens", ["<= 100 tokens"]),
        ("100 tokens or fewer", ["<= 100 tokens"]),
        ("≤ 400", ["<= 400"]),
        ("<=400 tokens", ["<= 400 tokens"]),
        ("strictly under 100 tokens", ["< 100 tokens"]),
        ("strictly less than 100 tokens", ["< 100 tokens"]),
        ("at least 400 tokens", [">= 400 tokens"]),
        ("≥ 400 tokens", [">= 400 tokens"]),
        ("400 tokens or more", [">= 400 tokens"]),
        ("no less than 400 tokens", [">= 400 tokens"]),
        ("more than 64 tokens", ["> 64 tokens"]),
        ("over 64 tokens", ["> 64 tokens"]),
        (">64 tokens", ["> 64 tokens"]),
        ("no more than 100 tokens", ["<= 100 tokens"]),  # not "more than"
        ("exactly 100 tokens", ["100 tokens"]),
        ("Vision Tokens=100", ["100 visiontokens"]),
        ("64 tokens", ["64 tokens"]),
        ("64", ["64"]),
        ("1,024 tokens", ["1024 tokens"]),
        ("at least 200K train steps", [">= 200000 trainsteps"]),
        ("at most 1280 px", ["<= 1280 resolution"]),
        ("a 100-token budget", ["100 tokens"]),
    ],
)
def test_slot_terms(term, quantities):
    assert [q.describe() for q in rs.quantity_term(term)] == quantities


@pytest.mark.parametrize(
    "term",
    ["Tiny (64 tokens)", "5-shot CoT", "GPT-4o", "LLaMA-7B", "Section 23", "top-1", "dev", "English / overall",
     "w/o MoE", "", "Under.", "tokens"],
)  # fmt: skip
def test_terms_that_name_something_else_keep_the_substring_path(term):
    assert rs.quantity_term(term) is None


def test_a_name_before_a_number_is_a_unit_after_a_separator_a_comparator_or_a_head_word():
    assert described("d_k <= 64") == ["<= 64 dk"]
    assert described("Vision Tokens 64") == ["64 visiontokens"]
    assert described("LLaMA-7B") == ["7e+09"]  # "llama" stays a word, so the term keeps substring matching


def test_unicode_and_latex_artefacts():
    assert described("Vision Tokens − 64") == ["64 visiontokens"]
    assert described("d_{ff_ff}=1024") == ["1024 dff"]
    assert described("$h$ = 16") == ["16 h"]


# ── units ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("query", "stored", "ok"),
    [
        ("tokens", "visiontokens", True),
        ("visiontokens", "tokens", True),
        ("visiontokens", "visiontokens", True),
        ("tokens", "texttokens", False),  # a text length is not a token budget
        ("texttokens", "tokens", False),
        ("texttokens", "texttokens", True),
        ("visiontokens", "texttokens", False),
        ("tokens", "validtokens", False),  # FYP-37: a valid count is not a budget
        ("tokens", "validvisiontokens", False),
        ("validtokens", "validtokens", True),
        ("validtokens", "tokens", False),
        ("resolution", "nativeresolution", True),
        ("k", "dk", False),  # short units match only exactly
        ("n", "section", False),
        (None, "visiontokens", True),
        (None, None, True),
        ("tokens", None, False),
    ],
)
def test_units_compatible(query, stored, ok):
    assert rs.units_compatible(query, stored) is ok


@pytest.mark.parametrize(
    ("words", "unit"),
    [(["Vision", "Tokens"], "visiontokens"), (["token"], "tokens"), (["px"], "resolution"), (["d_model"], "dmodel"),
     (["%"], "percent"), ([], None), (["shots"], "shot")],
)  # fmt: skip
def test_canonical_unit(words, unit):
    assert rs.canonical_unit(words) == unit


# ── comparators and their edges ──────────────────────────────────────────────
def tokens(n, upper=None):
    return Q("visiontokens", n, "=", upper)


@pytest.mark.parametrize(
    ("term", "stored", "ok"),
    [
        ("under 100 tokens", 100, True),  # upper bounds are budgets: the bound is kept
        ("under 100 tokens", 64, True),
        ("under 100 tokens", 101, False),
        ("<100 tokens", 100, True),  # the plan's "<" is the question's "under"
        ("<100 tokens", 100.5, False),
        ("strictly under 100 tokens", 100, False),
        ("strictly under 100 tokens", 99.9, True),
        ("at most 100 tokens", 100, True),
        ("at least 100 tokens", 100, True),
        ("at least 100 tokens", 99, False),
        ("more than 100 tokens", 100, False),  # lower bounds by "more than" are strict
        ("more than 100 tokens", 101, True),
        (">100 tokens", 100, False),
        ("100 tokens", 100, True),
        ("100 tokens", 100.0000000001, True),  # float noise
        ("100 tokens", 64, False),
        ("≤ 400", 400, True),
    ],
)
def test_comparator_edges(term, stored, ok):
    (q,) = rs.quantity_term(term)
    assert rs.satisfies(q, tokens(stored)) is ok


@pytest.mark.parametrize(
    ("term", "ok"),
    [
        ("Text Tokens 600-700", True),  # a range equals itself
        ("650 text tokens", True),  # a number inside the stored range
        ("at most 700 text tokens", True),  # both ends meet the bound
        ("at most 650 text tokens", False),
        ("at least 600 text tokens", True),
        ("more than 600 text tokens", False),
        ("Text Tokens 500-800", True),  # the stored range lies inside the queried one
        ("Text Tokens 650-800", False),
    ],
)
def test_ranges_meet_a_bound_with_both_ends(term, ok):
    stored = Q("texttokens", 600, "=", 700)
    assert all(rs.satisfies(q, stored) for q in rs.quantity_term(term)) is ok


def test_an_unknown_comparator_never_matches():
    assert not rs.satisfies(Q("tokens", 1, "~"), tokens(1))


def test_resolution_compares_both_sides():
    (square,) = rs.parse_quantities("1024×1024")
    (wide,) = rs.parse_quantities("1024×768")
    (le,) = rs.quantity_term("at most 1024 px")
    (ge,) = rs.quantity_term("at least 800 px")
    assert rs.satisfies(le, square) and rs.satisfies(le, wide)
    assert rs.satisfies(ge, square) and not rs.satisfies(ge, wide)
    assert rs.satisfies(rs.quantity_term("1024x1024")[0], square)


def test_setting_matches_needs_every_query_quantity():
    setting = "Vision Tokens=64; Text Tokens 600-700"
    assert rs.setting_matches(setting, rs.quantity_term("<100 tokens"))
    assert rs.setting_matches(setting, rs.quantity_term("under 100 vision tokens; text tokens 600-700"))
    assert not rs.setting_matches(setting, rs.quantity_term("under 100 vision tokens; text tokens 700-800"))
    assert not rs.setting_matches(setting, rs.quantity_term("more than 64 tokens"))  # text tokens do not count
    assert not rs.setting_matches("English / overall", rs.quantity_term("<100 tokens"))
    assert not rs.setting_matches(setting, [])


def test_a_query_without_a_unit_meets_any_quantity():
    assert rs.setting_matches("dev; h=8; d_k=64", rs.quantity_term("≤ 8"))
    assert rs.setting_matches("Vision Tokens=64; Text Tokens 600-700", rs.quantity_term("64"))
    assert rs.setting_matches("Vision Tokens=64; Text Tokens 600-700", rs.quantity_term("650"))  # inside 600-700
    assert not rs.setting_matches("Vision Tokens=64; Text Tokens 600-700", rs.quantity_term("800"))


def test_split_by_condition_separates_what_met_the_query():
    hits, others = rs.split_by_condition("Vision Tokens=64; Text Tokens 600-700", rs.quantity_term("<100 tokens"))
    assert hits == [Q("visiontokens", 64.0)] and others == [Q("texttokens", 600.0, "=", 700.0)]
    assert rs.split_by_condition("English / overall", rs.quantity_term("<100 tokens")) == ([], [])


def test_describe():
    assert Q("tokens", 100, "<=").describe() == "<= 100 tokens"
    assert Q(None, 0.5).describe() == "0.5"
    assert Q("texttokens", 600, "=", 700).describe() == "600-700 texttokens"
