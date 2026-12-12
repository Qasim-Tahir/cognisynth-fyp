"""
parse_cache.py — versioned, content-addressed caches for stage 1 (richy_v2.py, FYP-46).

Two caches, one directory (RICHY_CACHE_DIR, default scratch/cache/parse):

  docling/<key>.json.gz   the raw Docling conversion, before any enrichment, with every page,
                          picture and table image embedded (the crops enrichment needs). Key: the
                          PDF's SHA-256, the Docling package versions and the conversion options.
  vlm/<key>.json          one vision-LLM answer. Key: the prompt (which carries the caption and the
                          surrounding text), the system prompt, each image's SHA-256, the schema's
                          JSON schema, max_tokens, temperature and the model chain. Changing a
                          prompt, a schema, the context or the chain therefore misses.

Entries are written to a temporary file and renamed into place, so a reader never sees half an
entry. An entry that fails to load or validate is deleted and treated as a miss.

RICHY_CACHE: on (default) reads and writes; refresh ignores existing entries but writes new ones;
off neither reads nor writes (a cold run, e.g. for timing).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import tempfile
import threading
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

from llm_client import LLMResult

_log = logging.getLogger("parse_cache")

CACHE_ENV = "RICHY_CACHE"
CACHE_DIR_ENV = "RICHY_CACHE_DIR"
CACHE_MODES = ("on", "refresh", "off")
CACHE_DIR_DEFAULT = Path("scratch/cache/parse")
# Bump when the entry layout or the meaning of a key changes; old entries then simply miss.
FORMAT = 1
# Packages whose version can change what Docling produces (models, layout, OCR engine).
# mkstemp creates files 0600; written files get the usual umask-based mode instead.
_UMASK = os.umask(0)
os.umask(_UMASK)
DOCLING_PACKAGES = ("docling", "docling-core", "docling-ibm-models", "docling-parse", "rapidocr", "easyocr")


def cache_mode(env: Mapping[str, str] | None = None) -> str:
    raw = ((os.environ if env is None else env).get(CACHE_ENV) or "on").strip().lower()
    if raw not in CACHE_MODES:
        raise SystemExit(f"❌ {CACHE_ENV} must be one of {', '.join(CACHE_MODES)}, got {raw!r}")
    return raw


def cache_dir(env: Mapping[str, str] | None = None) -> Path:
    raw = (os.environ if env is None else env).get(CACHE_DIR_ENV) or ""
    return Path(raw) if raw.strip() else CACHE_DIR_DEFAULT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_versions(names: tuple[str, ...] = DOCLING_PACKAGES) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def conversion_key(pdf_sha256: str, options: Mapping[str, Any], versions: Mapping[str, str]) -> str:
    return _digest({"format": FORMAT, "pdf": pdf_sha256, "options": dict(options), "versions": dict(versions)})


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o666 & ~_UMASK)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _drop(path: Path, why: str) -> None:
    _log.warning(f"🗑  Cache entry {path.name} rejected ({why}); treating it as a miss")
    path.unlink(missing_ok=True)


# ─────────────────────────────────────────────
# DOCLING CONVERSION
# ─────────────────────────────────────────────
class ConversionCache:
    """Raw DoclingDocuments by conversion key. `load` returns None on a miss or a bad entry."""

    def __init__(self, root: Path, mode: str = "on"):
        self.dir = Path(root) / "docling"
        self.mode = mode

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.json.gz"

    def load(self, key: str):
        if self.mode != "on":
            return None
        path = self.path(key)
        if not path.exists():
            return None
        from docling_core.types.doc import DoclingDocument

        try:
            entry = json.loads(gzip.decompress(path.read_bytes()))
            if entry.get("format") != FORMAT or entry.get("key") != key:
                raise ValueError("format or key mismatch")
            doc = DoclingDocument.model_validate(entry["doc"])
            meta = entry["meta"]
            if len(doc.pages) != meta["pages"]:
                raise ValueError(f"{len(doc.pages)} pages, expected {meta['pages']}")
            if meta.get("page_images") and any(p.image is None for p in doc.pages.values()):
                raise ValueError("a page image is missing")
        except Exception as e:  # truncated gzip, bad JSON, schema drift, incomplete document
            _drop(path, str(e)[:120])
            return None
        return doc

    def store(self, key: str, doc, meta: Mapping[str, Any] | None = None) -> Path | None:
        """Call before enrichment mutates `doc`. Returns the entry path, or None when not writing."""
        if self.mode == "off":
            return None
        entry = {
            "format": FORMAT,
            "key": key,
            "meta": {
                **(meta or {}),
                "pages": len(doc.pages),
                "page_images": bool(doc.pages) and all(p.image is not None for p in doc.pages.values()),
            },
            "doc": doc.export_to_dict(),
        }
        path = self.path(key)
        # PNGs are already compressed; level 1 only claws back most of the base64 overhead, quickly.
        write_atomic(path, gzip.compress(json.dumps(entry).encode(), compresslevel=1))
        return path


# ─────────────────────────────────────────────
# VISION-LLM ENRICHMENT
# ─────────────────────────────────────────────
class CachedLLM:
    """
    Wraps an `llm_client.LLM` (or a test fake) and caches successful `generate` answers.
    Failures (LLMUnavailable) are never cached. `identity` names the model configuration; it
    defaults to the wrapped LLM's chain.
    """

    def __init__(self, llm, root: Path, mode: str = "on", identity: list[str] | None = None):
        self.llm = llm
        self.dir = Path(root) / "vlm"
        self.mode = mode
        self.identity = list(identity if identity is not None else getattr(llm, "chain", None) or [type(llm).__name__])
        self.stats = {"hits": 0, "misses": 0, "rejected": 0}
        self._lock = threading.Lock()  # richy_v2 calls generate from several threads

    def _count(self, what: str) -> None:
        with self._lock:
            self.stats[what] += 1

    # The rest of the LLM interface richy_v2 uses.
    @property
    def usage(self) -> dict:
        return self.llm.usage

    def max_images(self) -> int:
        return self.llm.max_images()

    def usage_report(self) -> str:
        s = self.stats
        return f"{self.llm.usage_report()} | VLM cache: {s['hits']} hits, {s['misses']} misses"

    def key(
        self, prompt: str, *, system: str | None, images: list[bytes], schema, max_tokens: int, temperature: float
    ) -> str:
        return _digest(
            {
                "format": FORMAT,
                "models": self.identity,
                "system": system,
                "prompt": prompt,
                "images": [hashlib.sha256(b).hexdigest() for b in images],
                "schema": None if schema is None else [schema.__name__, schema.model_json_schema()],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )

    def _load(self, path: Path, key: str, schema) -> LLMResult | None:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if entry.get("format") != FORMAT or entry.get("key") != key:
                raise ValueError("format or key mismatch")
            parsed = None if schema is None else schema.model_validate(entry["parsed"])
            return LLMResult(text=entry["text"], model=entry["model"], parsed=parsed)
        except Exception as e:
            self._count("rejected")
            _drop(path, str(e)[:120])
            return None

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: list[bytes] | None = None,
        schema=None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResult:
        images = images or []
        if self.mode == "off":
            return self.llm.generate(
                prompt, system=system, images=images, schema=schema, max_tokens=max_tokens, temperature=temperature
            )
        key = self.key(
            prompt, system=system, images=images, schema=schema, max_tokens=max_tokens, temperature=temperature
        )
        path = self.dir / f"{key}.json"
        if self.mode == "on" and path.exists():
            hit = self._load(path, key, schema)
            if hit is not None:
                self._count("hits")
                return hit
        self._count("misses")
        res = self.llm.generate(
            prompt, system=system, images=images, schema=schema, max_tokens=max_tokens, temperature=temperature
        )
        parsed = res.parsed.model_dump() if schema is not None and res.parsed is not None else None
        if schema is None or parsed is not None:
            entry = {"format": FORMAT, "key": key, "model": res.model, "text": res.text, "parsed": parsed}
            write_atomic(path, json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        return res
