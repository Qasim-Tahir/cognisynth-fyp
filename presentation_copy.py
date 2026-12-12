"""Conservative, replayable edits of saved source wording for presenter copy.

These rules never paraphrase freely. A proposed display string must be reproducible
from its intact original by this module, including any context used to resolve it.
"""

from __future__ import annotations

import re

_CITATIONS = re.compile(r"\[[\s\u200b]*[EG]\d+[^\]]*\]|\([EG]\d+\)|【[EG]\d+】|\[\d+(?:[ ,–-]+\d+)*\]")
_DEPENDENT = re.compile(
    r"^(?:(?:however|nevertheless|nonetheless|instead|consequently)[,;]?\s+)?"
    r"(?:it|its|this|these|they|their|such|between the two|for the two)\b",
    re.I,
)


def clean_copy(text: str) -> str:
    """Remove citation labels and normalize whitespace, leaving all factual words."""
    return re.sub(r"\s+([,.;:])", r"\1", " ".join(_CITATIONS.sub("", text).split()))


def _plain(text: str, *, legacy: bool = False) -> str:
    if not legacy:
        text = re.sub(r"\s+as in\s+\[\d+(?:[ ,–-]+\d+)*\]", "", text)
    text = clean_copy(text)
    if not legacy:
        text = re.sub(
            r"^\[(?:RESULT_CHART|ARCHITECTURE_DIAGRAM|EXAMPLE_OUTPUT|METHODOLOGY_FIGURE|DATASET_SAMPLE|OTHER)\]\s*",
            "",
            text,
        )
        text = re.sub(r"^In this (?:work|paper|technical report),?\s+", "", text, flags=re.I)
        text = re.sub(
            r", shown in the (?:left and right|upper and lower) halves of Figure \d+, respectively\.$",
            ".",
            text,
            flags=re.I,
        )
        text = re.sub(r"-We\b", ": We", text)
    text = re.sub(r"^(?:First|Second|Third|Fourth|Finally|Therefore|Accordingly|Of course),\s*", "", text, flags=re.I)
    text = re.sub(r"^For both research and application purposes, we\b", "The authors", text)
    text = re.sub(r"^As shown in (?:Figure|Table) \d+,\s*", "", text, flags=re.I)
    text = re.sub(r"^Figure \d+\s*[|:]\s*", "", text)
    text = re.sub(r"^(?:Table \d+:\s*)?Table \d+\s*[|:]\s*", "", text)
    text = re.sub(r"^we\b", "The authors", text, flags=re.I)
    own_subjects = "method|work|model" if legacy else "method|work|model|contribution|framework|system"
    text = re.sub(rf"^our ({own_subjects})\b", r"The \1", text, flags=re.I)
    text = re.sub(r"\bwe\b", "the authors", text, flags=re.I)
    text = re.sub(r"\bour\b", "their", text, flags=re.I)
    text = re.sub(r"\bourselves\b", "themselves", text)
    text = re.sub(r", which is a very promising result\.$", ".", text)
    return text[:1].upper() + text[1:]


def display_candidates(text: str, *, legacy: bool = False) -> list[tuple[str, str]]:
    """Return intact-original/display pairs from a small, deterministic edit grammar.

    Conditions, negation, units, values and uncertainty are retained. Dependent
    pronouns are rejected unless a specific encoder type is named in the same
    source. No arbitrary substring, number replacement or free rewrite is allowed.
    """
    from presentation_plan import sentence_spans

    dependent = (
        re.compile(r"^(?:it|this|these|they|such|between the two|for the two|however, this)\b", re.I)
        if legacy
        else _DEPENDENT
    )
    candidates = []
    for sentence in sentence_spans(text):
        display = _plain(sentence, legacy=legacy)
        if not legacy and (
            re.search(r"\b(?:sequencealigned|short-termmemory|audiencefriendly)\b", display)
            or re.search(r"\[[A-Z][A-Z_]+\]", display)
            or re.search(r"\band only \d+(?:\.\d+)?[MK]\s*[,.;]", display)
        ):
            # These joins were observed in the frozen audit corpus. Keep the
            # original evidence; do not guess a scientific spelling correction.
            continue
        if "[unverified]" in sentence or re.search(r"Error:|Columns:|<image>|\$\$|\s[—|]\s", display):
            continue
        if not legacy and re.search(r":\s*(?:[a-z]|\d+)\.?$", display, re.I):
            continue
        if display.endswith((":", "and")) or re.search(
            r"\b(?:all these conditions|the following paragraphs|aforementioned|in this stage)\b", display, re.I
        ):
            continue
        if re.search(r"\bthis approach\b|\d\.[A-Z]", display):
            continue
        # A paper can explicitly restate a long condition as an equivalent i.e.
        # clause. Keep that complete condition and the entire outcome.
        match = re.fullmatch(r"Experiments show that when .+? \(i\.e\., (a [^)]+)\), (.+)", display, re.I)
        if match:
            display = f"At {match[1]}, {match[2]}"
        if (
            not dependent.search(display)
            and not re.match(r"^(?:In the following)", display)
            and 5 <= len(display.split()) <= 42
            and not re.search(r"[{}]|\\(?:text|math|frac)", display)
        ):
            candidates.append((sentence, display))
    # Resolve an approach-specific limitation only when its type is explicit in
    # this very source. The subject and limitation are retained verbatim.
    kinds = list(re.finditer(r"The (?:first|second|third) type is (.+?), which\b", text))
    if kinds:
        for sentence in sentence_spans(text):
            match = re.fullmatch(
                r"Although capable of [^,]+, this approach has notable limitations due to its (.+)", sentence
            )
            if match:
                preceding = [kind for kind in kinds if kind.start() < text.index(sentence)]
                if not preceding:
                    continue
                display = clean_copy(preceding[-1][1] + ": " + match[1])
                display = display[:1].upper() + display[1:]
                if len(display.split()) <= 42:
                    candidates.append((text, display))
    return list(dict.fromkeys(candidates))


def scientific_source(source) -> bool:
    """Use retained source context to keep attribution blocks out of science copy.

    This filters selection only. The original source and its locations stay in
    the evidence package for attribution and auditing.
    """
    sections = " / ".join(location.section for location in source.locations)
    if re.search(
        r"\b(?:front matter|author contributions?|acknowledg(?:e)?ments?|affiliations?|"
        r"copyright|licen[cs]e|bibliography|references)\b",
        sections,
        re.I,
    ):
        return False
    # Equal-contribution footnotes are sometimes incorrectly tagged Abstract.
    return not re.search(r"\bequal contribution\b|\blisting order is random\b", source.text, re.I)


def scientific_sentence(text: str) -> bool:
    """Reject explicit licensing/personnel notices without a paper/name blacklist."""
    return not re.search(
        r"\b(?:grants? permission|permission to reproduce|all rights reserved|"
        r"equal contribution|listing order is random|work performed while at|acknowledg(?:e)?ments?|we are grateful)\b",
        text,
        re.I,
    )


def display_excerpt(excerpt) -> str:
    """Audience wording; the intact original remains in the saved plan."""
    return excerpt.display_text if excerpt.display_text is not None else clean_copy(excerpt.text)
