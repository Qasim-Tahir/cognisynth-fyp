"""Local summary allocations; throughput allowances are separate from context estimates.

The UTF-8 bytes/2 estimate deliberately budgets more than the old chars/4 estimate for English
prose and equations. It is an estimate, not a provider tokenizer. No discovery or API calls.
"""

import logging
import math
import os
from dataclasses import asdict, dataclass

_log = logging.getLogger("summary_policy")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8")) / 2)


@dataclass(frozen=True)
class EvidencePolicy:
    name: str
    models: tuple[str, ...]
    total_tokens: int
    chunk_chars: int
    max_chunks: int
    expansion_cap: int
    repair_reserve: int = 3000
    scope: str = "ranked"  # "body": every body passage when the body fits `body_chars`
    body_chars: int = 0
    version: str = "evidence/2"  # recorded with every field's allocation: which budgets a run was packed with

    def check(self, prompt: str, system: str, output: int) -> dict:
        estimated = estimate_tokens(prompt + system) + 128  # message framing reserve
        if estimated + output > self.total_tokens:
            raise ValueError(f"summary prompt allocation exceeded: {estimated}+{output}>{self.total_tokens}")
        return {
            **asdict(self),
            "estimated_prompt_tokens": estimated,
            "output_reserve": output,
            "estimate": "utf8-bytes/2+128",
            "remaining_tokens": self.total_tokens - estimated - output,
        }


# FYP-206. `evidence/1` (every run to 2026-11-21): 14 passages, passage text up to total x 7/12 characters, 24,000
# tokens. `evidence/2`: 28 passages, total x 7/8 characters, 32,000 tokens (28,000 characters at the default), the
# same reranker pool (summarize_v2.RERANK_POOL 20). Measured offline on four papers (173 page-cited reference
# facts, level `full`): 152 -> 165 pages reached, 13 gained and 0 lost (sign test p = 0.0002), numbers 0.813 ->
# 0.937, all 18 appendix-only facts reached (11 before); the cap alone, with the 14,000-character budget, gains
# nothing (docs/design/summary_recall.md -> Evidence budgets). The body scope keeps its own 48,000 / 7/12 / 14.
# V2_EVIDENCE_BUDGETS picks the version (default evidence/2); the pinned comparison sets evidence/1 so it keeps the
# budgets it was agreed on. version: (default total tokens, (chars numerator, denominator) of the total, passages).
BUDGET_VERSIONS = {"evidence/1": (24000, (7, 12), 14), "evidence/2": (32000, (7, 8), 28)}
EVIDENCE_POLICY_VERSION = "evidence/2"
# The 7-passage cap, not the character budget, ended packing in 75 of 77 fields on seven papers and left a
# median 13% of the budget unused. 10 fills it (no field under 75%) and every field keeps its 7-cap
# passages; 9, 10 and 12 found the same reference facts (docs/design/coverage_retrieval.md).
LEGACY_FILL_CHUNKS = 10
# Whole-body evidence (V2_EVIDENCE_SCOPE=body, docs/design/fact_inventory.md). The reserve is what a writer
# prompt holds besides its passages, in this module's estimate: figures, graph facts, the row checklist and
# fact plan, the instructions, the answer and the repair room. The largest saved prompt used 9,000 of it.
# `budget_field` still checks the rendered prompt against the allocation.
SCOPES = ("ranked", "body")
BODY_RESERVE_TOKENS = 12000
BODY_DEFAULT_TOKENS = 48000


def evidence_policy(models: list[str], budgets: str | None = None) -> EvidencePolicy:
    mode = os.getenv("V2_EVIDENCE_POLICY", "auto")
    if mode not in ("auto", "legacy"):
        raise ValueError("V2_EVIDENCE_POLICY must be auto or legacy")
    known = {"gemini:gemini-3.5-flash-lite", "gemini:gemini-3.8-flash"}
    expanded = mode != "legacy" and bool(models) and all(m in known or m.startswith("claude:") for m in models)
    budgets = budgets or os.getenv("V2_EVIDENCE_BUDGETS") or EVIDENCE_POLICY_VERSION
    if budgets not in BUDGET_VERSIONS:
        raise ValueError(f"V2_EVIDENCE_BUDGETS must be one of {', '.join(BUDGET_VERSIONS)}")
    scope = os.getenv("V2_EVIDENCE_SCOPE") or "ranked"
    if scope not in SCOPES:
        raise ValueError(f"V2_EVIDENCE_SCOPE must be one of {', '.join(SCOPES)}")
    if expanded:
        ranked_tokens, (share_num, share_den), ranked_chunks = BUDGET_VERSIONS[budgets]
        default = BODY_DEFAULT_TOKENS if scope == "body" else ranked_tokens
        total = int(os.getenv("V2_SUMMARY_PROMPT_TOKENS") or default)
        if not 8000 <= total <= 64000:
            raise ValueError("V2_SUMMARY_PROMPT_TOKENS must be between 8000 and 64000")
        # The ranked scope packs by the selected BUDGET_VERSIONS entry: evidence/2 is 28 passages and total x 7/8
        # characters (28,000 at the 32,000 default), measured against evidence/1 (14 / 14,000 at 24,000) in
        # docs/design/summary_recall.md. A larger cap alone
        # changes nothing: the character budget ends packing first. `budget_field` still trims a prompt that
        # does not fit the allocation, largest passage first. The body scope keeps 14 passages, total x 7/12.
        body = max(0, total - BODY_RESERVE_TOKENS) * 2 if scope == "body" else 0
        if scope == "body":
            chars, chunks = total * 7 // 12, 14
        else:
            chars, chunks = total * share_num // share_den, ranked_chunks
        policy_name = "claude" if all(m.startswith("claude:") for m in models) else "gemini"
        return EvidencePolicy(
            policy_name,
            tuple(models),
            total,
            chars,
            chunks,
            12,
            scope=scope,
            body_chars=body,
            version=budgets,
        )
    if scope == "body":
        _log.warning(
            "V2_EVIDENCE_SCOPE=body is ignored: the writer chain has a model outside the expanded allocation, "
            "so the ranked scope and the legacy budgets apply"
        )
    # A mixed chain is packed for its narrowest member: the legacy character budgets (the token ceiling of
    # an 8K-TPM writer). A named chain may fill that budget with up to LEGACY_FILL_CHUNKS short passages;
    # V2_EVIDENCE_POLICY=legacy and callers that name no chain keep the historical 7 for replay.
    fill = mode != "legacy" and bool(models)
    return EvidencePolicy(
        "legacy", tuple(models), 16000, 7000, LEGACY_FILL_CHUNKS if fill else 7, 0, version="legacy/1"
    )
