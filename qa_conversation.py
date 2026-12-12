"""Independent validation of bounded run-scoped context for the JSON-lines worker."""

from __future__ import annotations


def validate_conversation(value, run_id: str | None) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, dict) or not run_id or value.get("run_id") != run_id:
        raise ValueError("Conversation must belong to the selected run")
    turns = value.get("turns")
    if not isinstance(turns, list) or len(turns) > 8 or len(turns) % 2:
        raise ValueError("Conversation requires at most four complete question/answer pairs")
    total, out = 0, []
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict) or turn.get("role") != ("assistant" if index % 2 else "user"):
            raise ValueError("Conversation roles must alternate user and assistant")
        text = turn.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Conversation content must be nonempty text")
        total += len(text)
        if len(text) > 2000 or total > 8000:
            raise ValueError("Conversation exceeds its character bounds")
        out.append({"role": turn["role"], "content": text.strip()})
    return out
