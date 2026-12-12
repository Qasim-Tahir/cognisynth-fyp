"""Bounded one-hop passage expansion from document hierarchy, entities and source provenance.

All inputs belong to one saved paper/corpus. No model, planner, benchmark reference, or paper rules.
"""

import re
from collections import defaultdict

SUBTOPICS = {
    "training": {
        "data": r"\b(?:data|dataset|corpus|corpora|mixture|samples|pairs|tokens)\b",
        "optimization": r"\b(?:optim\w+|AdamW?|SGD|learning.rate|batch|warmup|warm-up|schedule)\b",
        # a count, not an ordinal ("second") or a pipeline "step"
        "hardware": r"\b(?:GPUs?|TPUs?|hardware|accelerators?)\b|\b\d[\d,.]*\s*(?:steps|epochs|iterations)\b"
        r"|\btrain\w*\b[^.]{0,80}?\b\d[\d,.]*\s*(?:hours|days)\b",
        "regularization": r"\b(?:dropout|label.smoothing|regulariz\w+|weight.decay)\b",
        "procedure": r"\b(?:stages?|phases?|frozen|freeze|fine.tun\w+|pre.train\w+|trained)\b",
    },
    "architecture": {
        "components": r"\b(?:encoder|decoder|attention|components?|layers?|heads?|dimensions?|parameters?)\b",
        "flow": r"\b(?:input|output|connect\w+|feed\w*|embed\w*|residual|normalization)\b",
    },
    "evaluation": {
        "benchmarks": r"\b(?:benchmark|dataset|test.set|evaluat\w+)\b",
        "metrics": r"\b(?:metrics?|BLEU|accuracy|precision|recall|F1|perplexity)\b",
        "studies": r"\b(?:ablat\w+|human|qualitative|breakdown)\b",
    },
    "results": {
        "scores": r"\b(?:results?|scores?|BLEU|accuracy|perplexity)\b",
        "studies": r"\b(?:ablat\w+|human|qualitative|efficien\w+)\b",
    },
    "comparisons": {
        "baselines": r"\b(?:baseline|compar\w+|outperform\w*|trade.off|cost|speed)\b",
    },
}
RELATIONS = {"TRAINED_ON", "EVALUATED_ON", "SCORED_ON", "USES", "HAS_COMPONENT", "PERFORMS", "DERIVED_FROM"}


def passage_topics(field: str, text: str) -> list[str]:
    cues = SUBTOPICS.get(field, {field: rf"\b{re.escape(field)}\w*\b"})
    return [name for name, pattern in cues.items() if re.search(pattern, text, re.I)]


def expand_passages(
    field: str,
    seeds: list[str],
    chunks: list[dict],
    mentions: list[dict] = (),
    relations: list[dict] = (),
    sources: list[str] = (),
    cap: int = 12,
) -> list[dict]:
    by_id = {c["id"]: c for c in chunks}
    seeds = [s for s in seeds[:6] if s in by_id]
    entities: dict[str, set[str]] = defaultdict(set)
    entity_chunks: dict[str, set[str]] = defaultdict(set)
    for m in mentions:
        if m["chunk"] in by_id:
            entities[m["chunk"]].add(m["name"])
            entity_chunks[m["name"]].add(m["chunk"])
    origins: dict[str, list[dict]] = defaultdict(list)

    def add(cid, seed, path):
        if cid in by_id and cid not in seeds:
            origins[cid].append({"seed": seed, "path": path})

    for seed in seeds:
        src = by_id[seed]
        section = src.get("section", "")
        root = section.split(" > ")[0]
        position = next(i for i, c in enumerate(chunks) if c["id"] == seed)
        for c in chunks[max(0, position - 1) : position + 2]:
            if c.get("section") == section:
                add(c["id"], seed, "Chunk/NEXT")
        for c in chunks:
            target = c.get("section", "")
            if section and (
                section == target
                or (" > " in section and target.startswith(root + " > "))
                or target.startswith(section + " > ")
            ):
                add(c["id"], seed, "Section/CONTAINS" if section == target else "Section/HAS_SUBSECTION/CONTAINS")
        # Ignore corpus-wide main-model hubs; they are not selective passage connections.
        for entity in sorted(entities[seed]):
            if len(entity_chunks[entity]) <= max(4, min(8, len(chunks) // 2)):
                for cid in sorted(entity_chunks[entity]):
                    add(cid, seed, f"MENTIONS/{entity}/MENTIONS")
        for rel in relations:
            if rel.get("type") not in RELATIONS or seed not in rel.get("source_chunks", []):
                continue
            if not ({rel.get("src"), rel.get("tgt")} & entities[seed]):
                continue
            for cid in rel.get("source_chunks", []):
                add(cid, seed, f"MENTIONS/{rel['type']}/source_chunks")
            for entity in (rel.get("src"), rel.get("tgt")):
                if len(entity_chunks[entity]) <= 8:
                    for cid in sorted(entity_chunks[entity]):
                        add(cid, seed, f"MENTIONS/{rel['type']}/MENTIONS")
        for cid in sources:
            add(cid, seed, "GraphFact/source_chunks")
    result = []
    kept = 0
    for cid, paths in origins.items():
        c = by_id[cid]
        topics = passage_topics(field, c.get("text", ""))
        seed = paths[0]["seed"]
        different_paper = c.get("paper", "") != by_id[seed].get("paper", "")
        reason = (
            "other_paper"
            if different_paper
            else "field_irrelevant"
            if not topics or c.get("type") == "picture" or c.get("role") in {"references", "acknowledgments"}
            else "expansion_cap"
            if kept >= cap
            else "complementary"
        )
        admitted = reason == "complementary"
        kept += admitted
        result.append(
            {
                "id": cid,
                **paths[0],
                "origins": paths,
                "subtopics": topics,
                "status": "admitted" if admitted else "dropped",
                "reason": reason,
            }
        )
    return result
