"""paper_kind.py: tell a literature review from a method paper, offline and without a model call."""

from __future__ import annotations

import paper_kind as pk
import summarize_v2 as sv2

REVIEW_FRONT = (
    "Highlights\n- This review explores deep learning methods for detecting salt bodies in seismic images.\n"
    "- The review examines datasets, augmentation and metrics.\n"
    "Abstract\nThis paper provides a comprehensive review of segmentation methods. The review identifies gaps."
)
METHOD_FRONT = (
    "Abstract\nWe propose FooNet, a novel framework for image tagging. Our method outperforms the baselines. "
    "We introduce a new loss and the proposed model reaches 97.3% accuracy."
)
HYBRID_FRONT = "Abstract\nWe review earlier tagging work. We propose FooNet and we present a new loss. Our method wins."


def test_a_review_front_matter_is_a_review():
    kind = pk.detect("A Comprehensive Review of Segmentation", REVIEW_FRONT)
    assert kind.review and kind.title_cue and len(kind.review_cues) >= 2


def test_a_method_paper_is_not_a_review():
    kind = pk.detect("FooNet: Image Tagging", METHOD_FRONT)
    assert not kind.review and kind.review_cues == []


def test_a_paper_that_proposes_more_than_it_reviews_stays_a_method_paper():
    assert not pk.detect("FooNet", HYBRID_FRONT).review


def test_the_wrong_title_does_not_hide_a_review():
    assert pk.detect("Highlights", REVIEW_FRONT).review


def test_empty_front_matter_defaults_to_method():
    assert not pk.detect("", "").review


def test_one_weak_mention_is_not_enough():
    assert not pk.detect("Tagging", "Abstract\nWe build on a survey of the field and propose FooNet.").review


def test_front_matter_skips_references_and_is_capped():
    class C:
        def __init__(self, role, text):
            self.role, self.text = role, text

    chunks = [C("abstract", "A" * 3000), C("references", "this review " * 50), C("introduction", "B" * 3000)]
    front = pk.front_matter(chunks)
    assert "this review" not in front and len(front) <= pk.FRONT_CHARS


def test_resolve_honours_an_explicit_override():
    auto = pk.detect("FooNet", METHOD_FRONT)
    assert pk.resolve("review", auto).review
    assert not pk.resolve("method", pk.detect("Review", REVIEW_FRONT)).review
    assert pk.resolve("", auto) is auto and pk.resolve("auto", auto) is auto


def test_review_questions_cover_every_field_and_name_no_proposed_method():
    assert set(pk.REVIEW_QUESTIONS) == set(sv2.SUMMARY_SCHEMA)
    assert all("proposed method" not in q.lower() for q in pk.REVIEW_QUESTIONS.values())


def test_review_rules_demand_attribution_to_the_cited_study():
    rules = pk.REVIEW_RULES.lower()
    assert "cited study" in rules and "never" in rules and "proposes no model" in rules
