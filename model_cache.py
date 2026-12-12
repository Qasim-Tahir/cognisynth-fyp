"""
model_cache.py — disk caches for the local models' outputs (bge-m3 chunk vectors, bge-reranker scores).

The two CPU models cost most of a rerun: ~1 s per chunk to embed and ~1 s per (question, passage) pair to
rerank on this project's laptop, for inputs that rarely change between runs of the same paper. Both are
run at batch size 1, so a value depends only on its own input, never on what else was in the batch: the
cached value is exactly the value the model returns.

One directory (V2_MODEL_CACHE_DIR, default scratch/cache/models):

  embed/<key[:2]>/<key>.npy   one float32 vector. Key: the model identity, the exact text.
  rerank/<query key>.json     {passage key: score} for one question. Key: the model identity, the
                              max length, the question; the passage key is the exact passage text.

The model identity is its name, the Hugging Face snapshot it was loaded from and the versions of
torch / transformers / sentence-transformers, so new weights or libraries simply miss.

V2_MODEL_CACHE: on (default) reads and writes; refresh ignores existing entries but writes new ones; off
neither reads nor writes (a cold run, e.g. for timing or for checking the models themselves).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from parse_cache import write_atomic

_log = logging.getLogger("model_cache")

CACHE_ENV = "V2_MODEL_CACHE"
CACHE_DIR_ENV = "V2_MODEL_CACHE_DIR"
CACHE_MODES = ("on", "refresh", "off")
CACHE_DIR_DEFAULT = Path("scratch/cache/models")
# Bump when the entry layout or the meaning of a key changes; old entries then simply miss.
FORMAT = 1
LIBRARIES = ("torch", "transformers", "sentence-transformers")


def cache_mode(env: Mapping[str, str] | None = None) -> str:
    raw = ((os.environ if env is None else env).get(CACHE_ENV) or "on").strip().lower()
    if raw not in CACHE_MODES:
        raise SystemExit(f"❌ {CACHE_ENV} must be one of {', '.join(CACHE_MODES)}, got {raw!r}")
    return raw


def cache_dir(env: Mapping[str, str] | None = None) -> Path:
    raw = (os.environ if env is None else env).get(CACHE_DIR_ENV) or ""
    return Path(raw) if raw.strip() else CACHE_DIR_DEFAULT


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def _versions() -> dict[str, str]:
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def model_identity(name: str, model: Any = None) -> str:
    """`name`, plus the Hugging Face snapshot (commit) a loaded SentenceTransformer / CrossEncoder came from."""
    path = ""
    for get in (
        lambda m: m[0].auto_model.config._name_or_path,  # SentenceTransformer
        lambda m: m.model.config._name_or_path,  # CrossEncoder
        lambda m: m.config._name_or_path,
    ):
        try:
            path = str(get(model))
            break
        except Exception:
            continue
    parts = Path(path).parts
    snapshot = parts[parts.index("snapshots") + 1] if "snapshots" in parts[:-1] else ""
    return f"{name}@{snapshot}" if snapshot else name


class ModelCache:
    """Thread-safe: the summary prepares one field while another is written, chat reranks during its plan call."""

    def __init__(self, root: Path | None = None, mode: str | None = None):
        self.root = Path(root) if root is not None else cache_dir()
        self.mode = mode or cache_mode()
        self.versions = _versions()
        self.stats = {"embed_hits": 0, "embed_misses": 0, "rerank_hits": 0, "rerank_misses": 0}
        self._lock = threading.Lock()
        self._scores: dict[str, dict[str, float]] = {}  # query key -> {passage key: score}, this process

    def report(self) -> str:
        s = self.stats
        return (
            f"model cache ({self.mode}): embeddings {s['embed_hits']} hits, {s['embed_misses']} computed; "
            f"rerank {s['rerank_hits']} hits, {s['rerank_misses']} computed"
        )

    # -- embeddings ------------------------------------------------------------------------------
    def _embed_path(self, identity: str, text: str) -> Path:
        key = _sha({"format": FORMAT, "model": identity, "versions": self.versions, "text": text})
        return self.root / "embed" / key[:2] / f"{key}.npy"

    def embed(self, identity: str, texts: Sequence[str], compute: Callable[[list[str]], Any]) -> np.ndarray:
        """Vectors for `texts`, in order; `compute(texts)` (batch size 1) runs only on the misses."""
        texts = list(texts)
        out: list[np.ndarray | None] = [None] * len(texts)
        paths = [self._embed_path(identity, t) for t in texts]
        if self.mode == "on":
            for i, p in enumerate(paths):
                if p.exists():
                    try:
                        out[i] = np.load(p, allow_pickle=False)
                    except Exception as e:  # a damaged entry is a miss
                        _log.warning(f"🗑  embedding cache entry {p.name} unreadable ({str(e)[:80]}); recomputing")
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            vecs = np.asarray(compute([texts[i] for i in todo]), dtype=np.float32)
            for i, v in zip(todo, vecs, strict=True):
                out[i] = v
                if self.mode != "off":
                    buf = io.BytesIO()
                    np.save(buf, v, allow_pickle=False)
                    write_atomic(paths[i], buf.getvalue())
        with self._lock:
            self.stats["embed_hits"] += len(texts) - len(todo)
            self.stats["embed_misses"] += len(todo)
        arrays = [v for v in out if v is not None]
        return np.stack(arrays) if arrays else np.zeros((0, 0), dtype=np.float32)

    # -- reranker scores ----------------------------------------------------------------------------
    def _query_key(self, identity: str, max_length: int, query: str) -> str:
        return _sha(
            {"format": FORMAT, "model": identity, "versions": self.versions, "max_length": max_length, "query": query}
        )

    def _load_scores(self, qkey: str) -> dict[str, float]:
        path = self.root / "rerank" / f"{qkey}.json"
        if self.mode != "on" or not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("format") != FORMAT or data.get("key") != qkey:
                raise ValueError("format or key mismatch")
            return {k: float(v) for k, v in data["scores"].items()}
        except Exception as e:
            _log.warning(f"🗑  rerank cache entry {path.name} unreadable ({str(e)[:80]}); recomputing")
            return {}

    def scores(
        self,
        identity: str,
        max_length: int,
        query: str,
        passages: Sequence[str],
        compute: Callable[[list[str]], Sequence[float]],
    ) -> list[float]:
        """Cross-encoder scores of (`query`, passage) for each passage, in order; `compute(passages)`
        (batch size 1) runs only on the passages not scored before."""
        passages = list(passages)
        qkey = self._query_key(identity, max_length, query)
        pkeys = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in passages]
        with self._lock:
            if qkey not in self._scores:
                self._scores[qkey] = self._load_scores(qkey)
            known = dict(self._scores[qkey])
        todo = list(dict.fromkeys(k for k in pkeys if k not in known))
        if todo:
            text = dict(zip(pkeys, passages, strict=True))
            fresh = dict(zip(todo, (float(s) for s in compute([text[k] for k in todo])), strict=True))
            known.update(fresh)
            with self._lock:
                self._scores[qkey].update(fresh)
                merged = dict(self._scores[qkey])
            if self.mode != "off":
                path = self.root / "rerank" / f"{qkey}.json"
                on_disk = self._load_scores(qkey) if self.mode == "on" else {}
                write_atomic(
                    path, json.dumps({"format": FORMAT, "key": qkey, "scores": {**on_disk, **merged}}).encode("utf-8")
                )
        with self._lock:
            self.stats["rerank_hits"] += len(passages) - len(todo)
            self.stats["rerank_misses"] += len(todo)
        return [known[k] for k in pkeys]
