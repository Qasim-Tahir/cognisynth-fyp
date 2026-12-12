"""One optional chat repair round. Search is injected; failed repairs are removed."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from llm_client import LLMUnavailable
from summarize_v2 import length_record

_log = logging.getLogger("qa_repair")
REFUSAL = "I could not find sufficient supporting evidence."
MAX_REPAIR_CLAIMS = 8  # at most one existing verifier batch on the rewritten sentences
REPAIR_MAX_TOKENS = 1600


class SentenceRepair(BaseModel):
    id: int
    text: str  # one cited sentence, or empty to drop it


class SentenceRepairs(BaseModel):
    sentences: list[SentenceRepair]


def _spans(answer: str, claims: list[tuple[str, list[str]]], cite_pattern: re.Pattern) -> list[tuple[int, int]]:
    """Locate normalized claims without changing untouched prose or markdown."""
    chars: list[str] = []
    offsets: list[int] = []
    skip: set[int] = set()
    for match in cite_pattern.finditer(answer):
        skip.update(range(match.start(), match.end()))
    for i, char in enumerate(answer):
        if i in skip:
            continue
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                offsets.append(i)
        else:
            if char in ".!?,;:" and chars and chars[-1] == " ":
                chars.pop()
                offsets.pop()
            chars.append(char)
            offsets.append(i)
    visible, cursor, spans = "".join(chars), 0, []
    for claim, _ in claims:
        at = visible.find(claim, cursor)
        if at < 0:
            return []
        end = offsets[at + len(claim) - 1] + 1
        # Citations after the terminal punctuation belong to this sentence too.
        while True:
            following = re.match(r"\s*", answer[end:])
            pos = end + (following.end() if following else 0)
            cite = cite_pattern.match(answer, pos)
            if cite is None:
                break
            end = cite.end()
        spans.append((offsets[at], end))
        cursor = at + len(claim)
    return spans


def repair_answer(
    answer: str,
    verification: dict,
    llm,
    *,
    claims_fn: Callable,
    normalize: Callable,
    cite_pattern: re.Pattern,
    search: Callable,
    verify: Callable,
    evidence: dict[str, str],
) -> tuple[str, dict, dict]:
    """Search once per targeted sentence, rewrite once, check once; never retry this round."""
    claims = claims_fn(answer)
    flagged = {f["claim"] for f in verification["flags"]}
    uncited = {u["claim"] for u in verification["unchecked"] if u["reason"] == "no citation"}
    targets = [i for i, (claim, _) in enumerate(claims) if claim in flagged | uncited]
    audit: dict[str, Any] = {
        "enabled": True,
        "attempted": bool(targets),
        "targeted": len(targets),
        "rewritten": 0,
        "dropped": [],
        "searches": [],
        "rewrite_calls": 0,
        "recheck_calls": 0,
    }
    audit["initial_checks"] = verification["checks"]
    audit["initial_flags"] = verification["flags"]
    if not targets:
        return answer, verification, audit
    allowed: dict[int, set[str]] = {}
    prompts = []
    prompt_evidence: dict[str, str] = {}
    for i in targets[:MAX_REPAIR_CLAIMS]:
        claim, old_labels = claims[i]
        labels = [lab for lab in old_labels if lab in evidence]
        try:
            found, kind = search(claim)
            labels = list(found) + [lab for lab in labels if lab not in found]
            evidence.update(found)
            audit["searches"].append({"id": i, "kind": kind, "sources": list(found)})
        except Exception as error:
            _log.warning("Targeted chat retrieval failed: %s", type(error).__name__)
            audit["searches"].append({"id": i, "kind": "unavailable", "sources": []})
        if labels:
            labels = labels[:3]
            allowed[i] = set(labels)
            prompt_evidence.update({lab: evidence[lab][:350] for lab in labels})
            source = "\n".join(f"[{lab}] {prompt_evidence[lab]}" for lab in labels)
            prompts.append(f"ID {i}\nSENTENCE: {claim[:500]}\nEVIDENCE:\n{source}")
    audit["prompt_evidence"] = prompt_evidence
    proposed: dict[int, str] = {}
    if prompts:
        audit["rewrite_calls"] = 1
        try:
            reply = llm.generate(
                "Repair only the listed sentences. Return one cited factual sentence per original id, "
                "using only that id’s evidence labels. Preserve the claim’s subject and conditions. "
                "Do not add other claims. Use empty text if evidence is insufficient.\n\n" + "\n\n".join(prompts),
                schema=SentenceRepairs,
                max_tokens=REPAIR_MAX_TOKENS,
                temperature=0.0,
            )
            reason = reply.finish_reason or ""
            stopped = reason.lower().split(".")[-1] in ("stop", "end_turn", "eos_token")
            audit["rewrite_completion"] = {
                "complete": False if reply.truncated else (True if stopped else None),
                "producer": "qa_repair",
                "model": reply.model,
                "finish_reason": reason,
                "retried": reply.length_retry,
                "truncated": reply.truncated,
                "truncation": length_record(reply, "qa_repair"),
            }
            counts = Counter(s.id for s in reply.parsed.sentences)
            for item in reply.parsed.sentences:
                if counts[item.id] != 1 or item.id not in allowed:
                    continue
                text = normalize(item.text).strip()
                parsed = claims_fn(text)
                if len(parsed) != 1 or not parsed[0][1] or not set(parsed[0][1]) <= allowed[item.id]:
                    continue
                proposed[item.id] = parsed[0][0] + " " + "".join(f"[{lab}]" for lab in parsed[0][1])
        except LLMUnavailable:
            _log.warning("Chat sentence rewrite unavailable; unsupported sentences will be dropped.")
    kept: dict[int, str] = {}
    if proposed:
        audit["recheck_calls"] = 1
        checked = verify("\n".join(proposed.values()), {**evidence, **prompt_evidence})
        unsupported = {f["claim"] for f in checked["flags"]} | {u["claim"] for u in checked["unchecked"]}
        for i, text in proposed.items():
            if claims_fn(text)[0][0] not in unsupported:
                kept[i] = text
    audit["rewritten"] = len(kept)
    if kept:
        audit["retained_completion"] = dict(audit["rewrite_completion"])
    audit["dropped"] = [claims[i][0] for i in targets if i not in kept]
    spans = _spans(answer, claims, cite_pattern)
    if spans:
        final = answer
        for i in reversed(targets):
            start, end = spans[i]
            final = final[:start] + kept.get(i, "") + final[end:]
        final = final.strip()
    else:
        # Conservative fallback for unusual formatting: keep only recognized retained claims.
        final = "\n".join(
            kept.get(i, "") if i in targets else claim + "".join(f"[{lab}]" for lab in labels)
            for i, (claim, labels) in enumerate(claims)
        ).strip()
        audit["format_rebuilt"] = True
    retained = claims_fn(final)
    if not retained:
        return (
            REFUSAL,
            {
                "verified": None,
                "flags": [],
                "unchecked": [],
                "checks": {"claims": 0, "supported": 0, "flagged": 0, "unchecked": 0},
            },
            audit,
        )
    old_unchecked = {u["claim"]: u["reason"] for u in verification["unchecked"] if u["claim"] not in uncited}
    unchecked = [{"claim": claim, "reason": old_unchecked[claim]} for claim, _ in retained if claim in old_unchecked]
    checks = {
        "claims": len(retained),
        "supported": len(retained) - len(unchecked),
        "flagged": 0,
        "unchecked": len(unchecked),
    }
    if checks["supported"] == 0:
        return (
            REFUSAL,
            {
                "verified": None,
                "flags": [],
                "unchecked": [],
                "checks": {"claims": 0, "supported": 0, "flagged": 0, "unchecked": 0},
            },
            audit,
        )
    return (
        final,
        {"verified": None if unchecked else True, "flags": [], "unchecked": unchecked, "checks": checks},
        audit,
    )
