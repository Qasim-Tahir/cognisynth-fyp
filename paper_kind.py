"""Literature review or method paper? Decides how the summary writer treats the paper's numbers (no LLM).

The summary questions (`summarize_v2.SUMMARY_SCHEMA`) assume a paper that proposes a method. On a review the
writer then reads a cited study's model and results as the paper's own (FYP-138 follow-up: the salt-dome
review's summary reported a cited CNN's 96.09% as "the paper's CNN"). `detect` reads the title and the front
matter for the review's own words ("this review", "we survey"), and `summarize_v2` then drops the "main
system", asks review-shaped questions and adds `REVIEW_RULES`. Generic: no paper terms. Design:
docs/design/paper_kind.md. `PAPER_KIND=review|method` overrides the detection.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

FRONT_CHARS = 5000  # of title-page text read (abstract and the start of the introduction)
SKIP_ROLES = {"references", "acknowledgments", "contents"}

_ADJ = (
    r"(?:comprehensive |systematic |critical |brief |narrative |focused |"
    r"detailed |in-depth |extensive |literature )*"
)
_SELF = r"(?:paper|article|work|study|chapter)"
_PROVIDES = r"(?:provides |presents |offers |gives )?(?:a |an )?"
_VERB = r"(?:explores|examines|discusses|covers|focuses|highlights|identifies|analy[sz]es|presents)"
# The review's own words about itself.
REVIEW_CUES = [
    re.compile(p, re.I)
    for p in (
        rf"\bthis {_SELF}\s+{_PROVIDES}{_ADJ}(?:review|survey|overview)\b",
        r"\bthis (?:review|survey)\b",
        r"\bwe (?:review|survey)\b",
        r"\b(?:review|survey|overview) of (?:the )?(?:recent|existing|current|state)",
        rf"\bthe (?:review|survey) {_VERB}\b",
        r"\bsystematic (?:literature )?review\b",
    )
]
# A paper that builds something of its own.
_THING = r"(?:method|model|approach|framework|architecture|network|algorithm|system)"
METHOD_CUES = [
    re.compile(p, re.I)
    for p in (
        r"\bwe (?:propose|introduce|present|develop|design|devise|build|show that)\b",
        rf"\b(?:our|the proposed|the presented) {_THING}\b",
        rf"\bnovel {_THING}\b",
    )
]
_TITLE_CUE = re.compile(r"\b(?:review|survey|overview)\b", re.I)


class _Chunk(Protocol):
    role: str
    text: str


@dataclass(frozen=True)
class PaperKind:
    kind: str  # "review" | "method"
    review_cues: list[str] = field(default_factory=list)  # the matched phrases
    method_cues: int = 0
    title_cue: bool = False

    @property
    def review(self) -> bool:
        return self.kind == "review"


def front_matter(chunks: Iterable[_Chunk]) -> str:
    """The first FRONT_CHARS of body text in reading order (references and the like skipped)."""
    out: list[str] = []
    size = 0
    for c in chunks:
        if c.role in SKIP_ROLES or not c.text:
            continue
        out.append(c.text)
        size += len(c.text)
        if size >= FRONT_CHARS:
            break
    return "\n".join(out)[:FRONT_CHARS]


def detect(title: str, front: str) -> PaperKind:
    """A review when it calls itself one at least twice (once, with a review word in the title) and says
    "we propose" / "our method" no more often than it says "this review" / "we survey"."""
    text = f"{title}\n{front}"
    hits = [m.group(0) for p in REVIEW_CUES for m in p.finditer(text)]
    method = sum(len(p.findall(text)) for p in METHOD_CUES)
    title_cue = bool(_TITLE_CUE.search(title or "")) or bool(_TITLE_CUE.search(front[:300]))
    review = (len(hits) >= 2 or (title_cue and len(hits) >= 1)) and method <= len(hits)
    return PaperKind("review" if review else "method", hits, method, title_cue)


def resolve(override: str, detected: PaperKind) -> PaperKind:
    """`PAPER_KIND` (review | method) wins over the detection; anything else (auto, empty) keeps it."""
    choice = (override or "").strip().lower()
    if choice in ("review", "method"):
        return PaperKind(choice, detected.review_cues, detected.method_cues, detected.title_cue)
    return detected


# Review-shaped questions, used in the writer prompt only: retrieval keeps the v1 questions.
REVIEW_QUESTIONS = {
    "abstract": (
        "Provide a concise overview of this review: its scope, how the literature is organised, "
        "the main findings it reports and the conclusions it draws."
    ),
    "problem": (
        "What problem or research gap does this review address? Why does the topic matter, and why is a review needed?"
    ),
    "approach": (
        "How is the review organised: its scope, its taxonomy, the categories of methods it covers? "
        "The review proposes no method of its own."
    ),
    "architecture": (
        "Which families of methods or architectures does the review cover, and what does it say "
        "about how each works? Attribute each to the cited studies."
    ),
    "training": (
        "What does the review say about the datasets, augmentation and training practices of the "
        "literature it surveys? Attribute details to the cited studies."
    ),
    "evaluation": (
        "Which datasets, benchmarks and metrics does the review cover, and what does it say "
        "about how studies are evaluated?"
    ),
    "results": (
        "What results of the surveyed studies does the review report? Attribute each number to its "
        "study; the review ran no experiments of its own unless it says so."
    ),
    "comparisons": (
        "How does the review compare the surveyed approaches, and what caveats does it give about comparing them?"
    ),
    "contributions": (
        "What does the review claim as its contributions, and what gap in earlier reviews does it say it fills?"
    ),
    "implications": ("What limitations of the field, future directions and open problems does the review identify?"),
    "conclusion": "What are the review's own conclusions?",
}

# Appended to the field system prompt (FIELD_SYSTEM) for a review.
REVIEW_RULES = "\n".join(
    (
        "- This paper is a literature REVIEW. It proposes no model of its own and runs no experiments unless the "
        "evidence says so.",
        "- Every method, dataset result and number in the evidence belongs to a cited study. Attribute each to that "
        'study (authors and year as the evidence gives them), never to "the paper", "the authors\' model", '
        '"the proposed method" or a model\'s bare name.',
        "- State what the review itself says (its scope, taxonomy, conclusions, statistics it gives about the "
        "literature) as the review's, and say whose a result is.",
        '- Never compare a value with itself, and never repeat a "best" or "outperforms" claim without saying '
        "whose claim it is.",
        "- If the question asks for something the review does not have (a proposed method, its own training or "
        "results), say what the review covers instead.",
    )
)

# Appended to the At a Glance system prompt for a review.
REVIEW_SYNTHESIS_RULES = (
    "- This paper is a literature review with no model or experiments of its own: the Core Claim is what the "
    "review concludes, the Key Method is how the review is organised, the Best Result is the review's main "
    'finding, and every cited study\'s number is attributed to that study (never to "the paper").'
)
