"""
Test doubles for the external services: bge-m3, bge-reranker-v2-m3, the LLM client.

    FakeEmbedder  — SentenceTransformer stand-in: deterministic 1024-d bag-of-words
                    vectors (hashed tokens), so texts that share words are close.
    FakeReranker  — CrossEncoder stand-in: scores by query/passage word overlap,
                    or by a fixed {passage substring: score} table.
    StubLLM       — llm_client.LLM stand-in: canned replies by schema name, records calls.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from llm_client import LLMResult, LLMUnavailable

_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.calls: list[list[str]] = []

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in _WORD.findall(text.lower()):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
            v[idx] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(
        self, texts, normalize_embeddings: bool = True, batch_size: int = 16, show_progress_bar: bool = False, **_: Any
    ):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        self.calls.append(batch)
        vecs = np.stack([self._vec(t) for t in batch]) if batch else np.zeros((0, self.dim), np.float32)
        return vecs[0] if single else vecs

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


class FakeReranker:
    def __init__(self, table: dict[str, float] | None = None):
        self.table = table or {}
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs, batch_size: int = 4, **_: Any):
        pairs = list(pairs)
        self.calls.append(pairs)
        out = []
        for q, passage in pairs:
            hit = next((s for key, s in self.table.items() if key in passage), None)
            if hit is None:
                qw, pw = set(_WORD.findall(q.lower())), set(_WORD.findall(passage.lower()))
                hit = len(qw & pw) / max(1, len(qw))
            out.append(float(hit))
        return np.asarray(out, dtype=np.float32)


class FakeModels:
    """summarize_v2.Models stand-in."""

    def __init__(self, encoder: FakeEmbedder | None = None, reranker: FakeReranker | None = None):
        self.encoder, self.reranker = encoder, reranker

    def embed(self, texts: list[str]):
        if self.encoder is None:
            return None
        return np.asarray(self.encoder.encode(texts, normalize_embeddings=True), dtype=np.float32)


Reply = Any  # a pydantic instance, a str, an LLMResult, an Exception, or a callable(prompt, images) -> one of those


class StubLLM:
    """
    replies: {schema name or "text": reply or [reply, reply, ...]} — a list is consumed
    in order (the last entry repeats). An Exception instance is raised.
    """

    def __init__(self, replies: dict[str, Reply], model: str = "stub:model", max_images: int = 8):
        self.replies = {k: (list(v) if isinstance(v, list) else [v]) for k, v in replies.items()}
        self.model, self._max_images = model, max_images
        self.calls: list[dict] = []
        self.usage: dict = {}

    def max_images(self) -> int:
        return self._max_images

    def usage_report(self) -> str:
        return f"stub: {len(self.calls)} calls"

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: list | None = None,
        schema=None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        keep: int = 0,
    ) -> LLMResult:
        key = schema.__name__ if schema is not None else "text"
        self.calls.append(
            {
                "key": key,
                "prompt": prompt,
                "system": system,
                "images": len(images or []),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "keep": keep,
            }
        )
        queue = self.replies.get(key)
        if not queue:
            raise LLMUnavailable(f"StubLLM has no reply for {key}")
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(reply):
            reply = reply(prompt, images)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, LLMResult):  # e.g. a cut-off answer (finish_reason="length")
            return reply
        if isinstance(reply, str):
            return LLMResult(text=reply, model=self.model, prompt_tokens=10, completion_tokens=5)
        return LLMResult(
            text=reply.model_dump_json(), model=self.model, parsed=reply, prompt_tokens=10, completion_tokens=5
        )

    def prompts(self, key: str) -> list[str]:
        return [c["prompt"] for c in self.calls if c["key"] == key]


def neo4j_mock(rows_by_query: Callable[[str, dict], list[dict]] | None = None):
    """
    (driver, session) MagicMocks shaped like the neo4j driver: `with driver.session() as s`
    yields `session`; session.run(q, **params).data() returns rows_by_query(q, params).
    """
    from unittest.mock import MagicMock

    driver = MagicMock(name="neo4j.Driver")
    session = MagicMock(name="neo4j.Session")
    driver.session.return_value.__enter__.return_value = session
    driver.session.return_value.__exit__.return_value = False

    def run(query, parameters=None, **params):
        rows = rows_by_query(query, {**(parameters or {}), **params}) if rows_by_query else []
        result = MagicMock(name="neo4j.Result")
        result.data.return_value = rows
        result.single.return_value = rows[0] if rows else None
        return result

    session.run.side_effect = run
    return driver, session


def cypher_calls(session) -> list[tuple[str, dict]]:
    """[(query with whitespace collapsed, params)] for every session.run call."""
    out = []
    for call in session.run.call_args_list:
        query = call.args[0]
        params = dict(call.args[1]) if len(call.args) > 1 and call.args[1] else {}
        params.update(call.kwargs)
        out.append((" ".join(query.split()), params))
    return out
