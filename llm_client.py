"""
llm_client.py — provider-agnostic LLM access for the v2 pipeline
(richy_v2.py, kg_v2.py, summarize_v2.py).

Why this exists
---------------
v1 hard-coded `meta-llama/llama-4-scout-17b-16e-instruct` in three places, each
with its own copy-pasted rate limiter. When Groq retired the model, every stage
broke at once. v2 routes every call through one client that:

  * takes an ordered *fallback chain* of "provider:model" specs per purpose
    (vision / extract / summarize), overridable from .env;
  * paces requests per model (RPM + rolling TPM window), and on Groq syncs that
    pacing with the x-ratelimit-* response headers instead of guessing;
  * recognises *daily* quota exhaustion (Groq TPD/RPD, Gemini PerDay quotas),
    persists it to scratch/llm_state.json so the next pipeline stage (a separate
    process spawned by server.js) skips that model immediately, and falls back;
  * does structured JSON output natively (Groq json_schema strict mode, Gemini
    response_schema) and validates everything with Pydantic.

Usage
-----
    from llm_client import LLM
    llm = LLM("extract")
    res = llm.generate(prompt, system=SYS, schema=MyPydanticModel, max_tokens=2048)
    res.parsed   # MyPydanticModel instance
    res.text     # raw text
    res.model    # "gemini:gemini-3.5-flash-lite"

Chains can be overridden with env vars, e.g.
    V2_EXTRACT_MODELS="groq:qwen/qwen3.8-27b,gemini:gemini-3.5-flash-lite"
"""

from __future__ import annotations

import base64
import fcntl
import json
import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Type
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

import progress

load_dotenv()
_log = logging.getLogger("llm_client")

# ─────────────────────────────────────────────
# DEFAULT MODEL CHAINS (first = primary, rest = fallbacks)
# See decisions.md §1 for the reasoning behind each choice.
# ─────────────────────────────────────────────
DEFAULT_CHAINS: dict[str, str] = {
    # Figures, formulas, table repair. Gemini bills an image at ~1.1K tokens and
    # has no tight TPM cap; Groq bills ~2K/image against an 8K TPM cap.
    "vision": "gemini:gemini-3.5-flash-lite,gemini:gemini-3.1-flash-lite,groq:qwen/qwen3.8-27b",
    # Entity/relation extraction + table schema typing (text only, ~30-60 calls/paper).
    "extract": "gemini:gemini-3.5-flash-lite,groq:qwen/qwen3.8-27b,gemini:gemini-3.1-flash-lite",
    # Field answers + synthesis (~12-20 calls/paper). Gemini only, so summary_policy.evidence_policy gives
    # the writer the expanded evidence budget (a Groq model in the chain packs every field for its 8K TPM).
    # Flash-Lite first: 3.8 Flash has 20 requests a day, fewer than one paper needs.
    "summarize": "gemini:gemini-3.5-flash-lite,gemini:gemini-3.8-flash",
    # qa_engine_v2 (plan, answer, verification). The chain the chat was validated on, and a Groq quota
    # bucket that paper runs do not spend.
    "chat": "groq:openai/gpt-oss-120b,groq:qwen/qwen3.8-27b,gemini:gemini-3.5-flash-lite",
    # summarize_v2's row check (is each number attached to its own table row?). It shares Flash-Lite's
    # requests per minute and per day with the default "summarize" chain.
    "check": "gemini:gemini-3.5-flash-lite,gemini:gemini-3.1-flash-lite,groq:qwen/qwen3.8-27b",
}
ENV_FOR_PURPOSE = {
    "vision": "V2_VISION_MODELS",
    "extract": "V2_EXTRACT_MODELS",
    "summarize": "V2_SUMMARY_MODELS",
    "chat": "V2_CHAT_MODELS",
    "check": "V2_CHECK_MODELS",
}
INHERITS_CHAIN: dict[str, str] = {}


# ─────────────────────────────────────────────
# MODEL PROFILES — free-tier limits + call quirks
# Groq numbers verified 2026-10-01 from response headers
# (x-ratelimit-limit-requests=1000/day, x-ratelimit-limit-tokens=8000/min).
# Groq also enforces an OUTPUT-tokens-per-minute cap (OTPM) on some free-tier models.
# qwen3.8-27b has OTPM=1000: a request whose max_tokens exceeds it is rejected
# instantly with a 429 ("Request too large … (OTPM): Limit 1000, Requested 2000"),
# while back-to-back requests with max_tokens=1000 are fine — within the minute Groq
# counts the tokens actually generated (both verified 2026-10-03).
# Gemini free-tier limits are no longer published per model (only visible in
# AI Studio), so Gemini RPMs below are conservative; raise them with
# V2_MODEL_LIMITS='{"gemini:gemini-3.5-flash-lite": {"rpm": 30}}'.
# The flash-lite and gemma profiles state the free-tier limit (15 RPM) and use
# safety=0.8, so the limiter paces them at 12 requests per rolling minute. Google counts
# per calendar minute at arrival time and the default safety (0.9 = 13) overshot it:
# a run showed 19/15 and 21/15 in AI Studio (FYP-27).
# ─────────────────────────────────────────────
@dataclass
class Profile:
    rpm: int = 10
    tpm: Optional[int] = None          # tokens per minute (None = not binding)
    max_images: int = 0                # 0 = no vision
    image_tokens: int = 1100           # rough per-image prompt cost (for pacing)
    max_output: Optional[int] = None   # hard cap on max_tokens per request
    otpm: Optional[int] = None         # output tokens per minute (tokens actually generated)
    safety: Optional[float] = None     # fraction of rpm / tpm / otpm to use (None = _Limiter.SAFETY)
    extra: dict = field(default_factory=dict)   # provider-specific kwargs


PROFILES: dict[str, Profile] = {
    "groq:qwen/qwen3.8-27b": Profile(
        rpm=30, tpm=8_000, max_images=3, image_tokens=2048, max_output=1_000, otpm=1_000,
        extra={"reasoning_effort": "none"},   # thinking off: extraction, not reasoning
    ),
    "groq:openai/gpt-oss-120b": Profile(
        rpm=30, tpm=8_000, extra={"reasoning_effort": "low", "include_reasoning": False},
    ),
    "groq:openai/gpt-oss-20b": Profile(
        rpm=30, tpm=8_000, extra={"reasoning_effort": "low", "include_reasoning": False},
    ),
    "gemini:gemini-3.5-flash-lite": Profile(rpm=15, tpm=250_000, max_images=16, safety=0.8),
    "gemini:gemini-3.1-flash-lite": Profile(rpm=15, tpm=250_000, max_images=16, safety=0.8),
    "gemini:gemini-3.5-flash": Profile(
        rpm=10, tpm=250_000, max_images=16, extra={"thinking_level": "low"},
    ),
    # Reconciled from FYP-153 / 1b8e68c; user-reported 5 RPM / 20 RPD.
    "gemini:gemini-3.8-flash": Profile(
        rpm=5, tpm=250_000, max_images=16, safety=0.8, extra={"thinking_level": "low"},
    ),
    "gemini:gemma-4-31b-it": Profile(rpm=15, tpm=15_000, max_images=8, safety=0.8),
}
_PROVIDER_DEFAULTS = {
    "groq": Profile(rpm=30, tpm=6_000),
    "gemini": Profile(rpm=10, tpm=250_000, max_images=16),
}


def _profile_for(key: str) -> Profile:
    base = PROFILES.get(key) or _PROVIDER_DEFAULTS.get(key.split(":", 1)[0], Profile())
    overrides = {}
    raw = os.getenv("V2_MODEL_LIMITS")
    if raw:
        try:
            overrides = json.loads(raw).get(key, {})
        except json.JSONDecodeError:
            _log.warning("V2_MODEL_LIMITS is not valid JSON — ignored")
    if not overrides:
        return base
    return Profile(
        rpm=overrides.get("rpm", base.rpm),
        tpm=overrides.get("tpm", base.tpm),
        max_images=overrides.get("max_images", base.max_images),
        image_tokens=overrides.get("image_tokens", base.image_tokens),
        max_output=overrides.get("max_output", base.max_output),
        otpm=overrides.get("otpm", base.otpm),
        safety=overrides.get("safety", base.safety),
        extra={**base.extra, **overrides.get("extra", {})},
    )


# ─────────────────────────────────────────────
# PERSISTED STATE — daily-quota exhaustion shared across processes
# ─────────────────────────────────────────────
STATE_FILE = Path(os.getenv("V2_LLM_STATE_FILE", "scratch/llm_state.json"))


def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def _mark_exhausted(key: str, until_ts: float, reason: str) -> None:
    state = _load_state()
    state.setdefault("exhausted", {})[key] = {
        "until": until_ts,
        "until_iso": datetime.fromtimestamp(until_ts, timezone.utc).isoformat(),
        "reason": reason[:300],
    }
    _save_state(state)
    _log.warning(f"🛑 {key} marked exhausted until "
                 f"{datetime.fromtimestamp(until_ts).strftime('%Y-%m-%d %H:%M')} ({reason[:120]})")


def _is_exhausted(key: str) -> bool:
    entry = _load_state().get("exhausted", {}).get(key)
    return bool(entry) and time.time() < entry.get("until", 0)


def _next_pacific_midnight() -> float:
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return tomorrow.timestamp()


# ─────────────────────────────────────────────
# RATE LIMITER (one per model, per process)
# ─────────────────────────────────────────────
_DURATION_RE = re.compile(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?")


def _parse_duration(s: str | None) -> float:
    """Parse Groq-style durations: '16.29s', '1m26.4s', '922ms', '2h3m'."""
    if not s:
        return 0.0
    m = _DURATION_RE.fullmatch(s.strip())
    if not m:
        try:
            return float(s)
        except ValueError:
            return 0.0
    h, mnt, sec, ms = m.groups()
    return (int(h or 0) * 3600 + int(mnt or 0) * 60
            + float(sec or 0) + float(ms or 0) / 1000.0)


class _Limiter:
    """Per-model pacing: RPM, TPM and OTPM over a rolling 60 s window, plus provider back-off.

    Thread-safe: all state is read and changed under `_lock`, and nobody sleeps while holding
    it. A waiter wakes up, takes the lock and re-checks, so two threads can never both take
    the last slot of the window.
    """

    SAFETY = 0.9           # default fraction of a limit to use; Profile.safety overrides it

    def __init__(self, profile: Profile, name: str = ""):
        self.p = profile
        self.name = name                         # provider:model, for progress events
        self.calls: deque[float] = deque()
        self.tokens: deque[tuple[float, int]] = deque()
        self.out: deque[list] = deque()          # [time, output tokens] for OTPM
        self.block_until = 0.0
        self._lock = threading.Lock()

    @property
    def safety(self) -> float:
        return self.p.safety if self.p.safety is not None else self.SAFETY

    @property
    def rpm_cap(self) -> int:
        """Requests allowed in any rolling 60 s window."""
        return max(1, int(self.p.rpm * self.safety + 1e-9))

    def _prune(self, now: float) -> None:
        while self.calls and self.calls[0] < now - 60:
            self.calls.popleft()
        while self.tokens and self.tokens[0][0] < now - 60:
            self.tokens.popleft()
        while self.out and self.out[0][0] < now - 60:
            self.out.popleft()

    def _wait_needed(self, now: float, est_tokens: int, out_tokens: int) -> Optional[tuple[float, float, str, str]]:
        """None when a request may go now, else (seconds to wait, shortest sleep, why, log line).
        The caller holds the lock."""
        if now < self.block_until:
            return self.block_until - now, 0.0, "provider asked to back off", ""
        self._prune(now)
        if len(self.calls) >= self.rpm_cap:
            wait = self.calls[0] + 60 - now + 0.2
            return wait, 0.2, "requests-per-minute limit", f"   ⏳ RPM pacing — {wait:.1f}s"
        if self.p.tpm and self.tokens:
            used = sum(t for _, t in self.tokens)
            if used + est_tokens > self.p.tpm * self.safety:
                wait = self.tokens[0][0] + 60 - now + 0.5
                return (wait, 0.5, "tokens-per-minute limit",
                        f"   ⏳ TPM pacing — {used}/{self.p.tpm} used, waiting {wait:.1f}s")
        if self.p.otpm and self.out:
            used = sum(t for _, t in self.out)
            expect = min(out_tokens, self.p.otpm // 4)     # typical answer, not the cap
            if used + expect > self.p.otpm * self.safety:
                wait = self.out[0][0] + 60 - now + 0.5
                return (wait, 0.5, "output-tokens-per-minute limit",
                        f"   ⏳ OTPM pacing — {used}/{self.p.otpm} output tokens used, waiting {wait:.1f}s")
        return None

    def acquire(self, est_tokens: int, out_tokens: int = 0) -> None:
        """Block until one more request fits every limit, then count it."""
        while True:
            with self._lock:
                now = time.time()
                pause = self._wait_needed(now, est_tokens, out_tokens)
                if pause is None:
                    self.calls.append(now)
                    return
            wait, floor, why, line = pause          # sleep outside the lock
            if line:
                _log.info(line)
            progress.wait(wait, why, self.name)
            time.sleep(max(floor, wait))

    def record_output(self, tokens: int) -> None:
        if self.p.otpm and tokens:
            with self._lock:
                self.out.append([time.time(), tokens])

    def record(self, tokens: int) -> None:
        with self._lock:
            self.tokens.append((time.time(), tokens))

    def sync_groq_headers(self, headers: Any) -> None:
        """Use Groq's own view of the TPM window rather than our estimate."""
        try:
            remaining = int(headers.get("x-ratelimit-remaining-tokens", "-1"))
        except (TypeError, ValueError):
            return
        reset = _parse_duration(headers.get("x-ratelimit-reset-tokens"))
        if 0 <= remaining < 1500 and reset > 0:
            with self._lock:
                self.block_until = max(self.block_until, time.time() + reset + 0.3)


_LIMITERS: dict[str, _Limiter] = {}
_LEARNED_OUTPUT_CAP: dict[str, int] = {}     # max_tokens caps a provider reported at runtime


_LIMITERS_LOCK = threading.Lock()


def _limiter_for(key: str) -> _Limiter:
    """The one limiter of a model in this process: threads must share it, never build their own."""
    with _LIMITERS_LOCK:
        if key not in _LIMITERS:
            _LIMITERS[key] = _Limiter(_profile_for(key), key)
        return _LIMITERS[key]


# ─────────────────────────────────────────────
# RESULT + ERRORS
# ─────────────────────────────────────────────
@dataclass
class LLMResult:
    text: str
    model: str
    parsed: Any = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    # A text answer that hit max_tokens is retried once with a larger budget; True when that retry
    # happened (whether or not it finished). `truncated` says whether this answer is still cut off.
    length_retry: bool = False

    @property
    def truncated(self) -> bool:
        return hit_length_limit(self.finish_reason)


def hit_length_limit(finish_reason: str) -> bool:
    """The answer stopped at max_tokens: Groq says "length", Gemini "MAX_TOKENS" ("FinishReason.MAX_TOKENS")."""
    return finish_reason == "length" or "MAX_TOKENS" in finish_reason


class LLMUnavailable(RuntimeError):
    """Every model in the chain failed or is exhausted."""


class AttemptReserved(LLMUnavailable):
    """An optional call (recovery, repair) would spend attempts kept for the run's planned calls."""


class _Retry(Exception):
    def __init__(self, wait: float, why: str, relax_json: bool = False, more_tokens: bool = False,
                 token_cap: Optional[int] = None):
        super().__init__(why)
        self.wait, self.relax_json, self.more_tokens = wait, relax_json, more_tokens
        self.token_cap = token_cap      # provider said max_tokens may not exceed this


class _Fallback(Exception):
    pass


_ATTEMPT_LOCK = threading.Lock()


def request_allowances() -> dict[str, int]:
    """Explicit safe remaining attempts, not a discovery of the provider's daily quota."""
    limits = json.loads(os.getenv("V2_REQUEST_ALLOWANCES", "{}"))
    if not isinstance(limits, dict) or any(
        not isinstance(k, str) or ":" not in k or type(v) is not int or v < 0
        for k, v in limits.items()
    ):
        raise ValueError("V2_REQUEST_ALLOWANCES must map provider:model to nonnegative integers")
    return limits


def _attempt_state(key: Optional[str] = None, keep: int = 0) -> dict:
    limits = request_allowances()
    if not limits:
        return {}
    path = Path(os.getenv("V2_REQUEST_LEDGER", "scratch/llm_attempts.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    # A separate lock inode survives atomic replacement of the JSON ledger. Reserve before sending;
    # a crash can consume an unused slot but cannot grant an extra provider request on restart.
    with _ATTEMPT_LOCK, path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.exists() else {}
        for model, allowance in limits.items():
            entry = state.setdefault(model, {"allowance": allowance, "attempts": 0})
            if entry["allowance"] != allowance:
                raise ValueError(f"attempt allowance changed for {model}; use a new ledger for a new run")
            if type(entry["attempts"]) is not int or entry["attempts"] < 0:
                raise ValueError("invalid attempt ledger")
        if key in limits:
            if state[key]["attempts"] >= limits[key]:
                raise LLMUnavailable(f"{key}: request attempt allowance exhausted; comparison incomplete")
            if state[key]["attempts"] + keep >= limits[key]:
                raise AttemptReserved(f"{key}: optional call skipped; {keep} attempt(s) kept for planned calls")
            state[key]["attempts"] += 1
            temporary = path.with_suffix(path.suffix + ".tmp")
            with temporary.open("w") as out:
                json.dump(state, out, indent=2)
                out.flush()
                os.fsync(out.fileno())
            temporary.replace(path)
        return {model: {**state[model], "remaining": max(0, limits[model] - state[model]["attempts"])}
                for model in limits}


def reserve_attempt(key: str, keep: int = 0) -> None:
    """Atomically spend one slot shared by all clients/processes using this ledger (Linux/macOS).
    `keep`: slots that must stay unspent afterwards (planned calls still to come); else `AttemptReserved`."""
    _attempt_state(key, keep)


def attempt_report() -> dict:
    """Local run allowance only; external usage before/alongside this run is unknown."""
    return _attempt_state()


# ─────────────────────────────────────────────
# JSON SCHEMA HELPERS
# ─────────────────────────────────────────────
def strict_json_schema(model: Type[BaseModel]) -> dict:
    """
    Convert a Pydantic model to the subset accepted by OpenAI-style strict
    structured outputs (Groq): $refs inlined, every property required,
    additionalProperties=false, no titles/defaults.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return fix(defs[node["$ref"].split("/")[-1]])
            node = {k: fix(v) for k, v in node.items() if k not in ("title", "default")}
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"].keys())
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [fix(x) for x in node]
        return node

    return fix(schema)


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json_into(text: str, schema: Type[BaseModel]) -> BaseModel:
    """Validate model output against a schema, tolerating fences / prose wrap."""
    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        return schema.model_validate_json(cleaned)
    except ValidationError:
        pass
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in model output")
    return schema.model_validate(json.loads(m.group(0)))


# ─────────────────────────────────────────────
# PROVIDER CALLS
# ─────────────────────────────────────────────
_groq_client = None
_gemini_client = None


def _groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise _Fallback("GROQ_API_KEY not set")
        _groq_client = Groq(api_key=key, max_retries=0, timeout=120)
    return _groq_client


def _gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        from google.genai import types
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise _Fallback("GEMINI_API_KEY not set")
        _gemini_client = genai.Client(api_key=key, http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)))
    return _gemini_client


def _call_groq(model: str, prof: Profile, limiter: _Limiter, *, prompt: str,
               system: Optional[str], images: list[bytes], schema: Optional[Type[BaseModel]],
               max_tokens: int, temperature: float, relax_json: bool) -> LLMResult:
    import groq as groq_mod

    user_text = prompt
    response_format = None
    if schema is not None:
        if relax_json:
            response_format = {"type": "json_object"}
            user_text = (f"{prompt}\n\nReturn ONLY a JSON object matching this JSON schema:\n"
                         f"{json.dumps(strict_json_schema(schema))}")
        else:
            response_format = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "schema": strict_json_schema(schema), "strict": True}}

    if images:
        content: Any = [{"type": "text", "text": user_text}] + [
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}
            for b in images
        ]
    else:
        content = user_text
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": content}]

    kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=temperature,
                                  max_tokens=max_tokens, **prof.extra)
    if response_format:
        kwargs["response_format"] = response_format

    try:
        raw = _groq().chat.completions.with_raw_response.create(**kwargs)
    except groq_mod.RateLimitError as e:
        msg = str(e)
        if "request too large" in msg.lower():
            # A per-request limit, not a quota: retrying the same request can never work.
            m = re.search(r"\(OTPM\): Limit (\d+)", msg)
            if m and int(m.group(1)) >= 256:
                raise _Retry(0.5, f"groq OTPM limit {m.group(1)}", token_cap=int(m.group(1)))
            raise _Fallback(f"request too large for {model}: {msg[:200]}")
        m = re.search(r"try again in ([\dhms.]+)", msg)
        wait = _parse_duration(m.group(1)) if m else 0.0
        if not wait:
            wait = _parse_duration(getattr(e, "response", None) and e.response.headers.get("retry-after"))
        daily = "per day" in msg.lower() or "(tpd)" in msg.lower() or "(rpd)" in msg.lower()
        if daily or wait > 120:
            _mark_exhausted(f"groq:{model}", time.time() + max(wait, 600), msg)
            raise _Fallback(msg)
        raise _Retry(wait or 5.0, "groq 429")
    except groq_mod.NotFoundError as e:   # decommissioned / unknown model
        _mark_exhausted(f"groq:{model}", time.time() + 24 * 3600, str(e))
        raise _Fallback(str(e))
    except groq_mod.BadRequestError as e:
        msg = str(e)
        if "decommissioned" in msg or "model_not_found" in msg:
            _mark_exhausted(f"groq:{model}", time.time() + 24 * 3600, msg)
            raise _Fallback(msg)
        if "json_validate_failed" in msg or "response_format" in msg or "schema" in msg.lower():
            raise _Retry(1.0, "groq json validation", relax_json=True)
        raise _Fallback(msg)
    except groq_mod.APIStatusError as e:
        if e.status_code == 413:      # request larger than the model's TPM
            raise _Fallback(f"request too large for {model}: {e}")
        raise _Retry(5.0, f"groq {e.status_code}")
    except (groq_mod.APIConnectionError, groq_mod.APITimeoutError) as e:
        raise _Retry(5.0, f"groq connection: {e}")

    limiter.sync_groq_headers(raw.headers)
    r = raw.parse()
    usage = r.usage
    choice = r.choices[0]
    text = (choice.message.content or "").strip()
    if choice.finish_reason == "length" and schema is not None:
        raise _Retry(0.5, "truncated JSON", more_tokens=True)
    return LLMResult(text=text, model=f"groq:{model}",
                     prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                     completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                     finish_reason=choice.finish_reason or "")


def _call_gemini(model: str, prof: Profile, limiter: _Limiter, *, prompt: str,
                 system: Optional[str], images: list[bytes], schema: Optional[Type[BaseModel]],
                 max_tokens: int, temperature: float, relax_json: bool) -> LLMResult:
    from google.genai import errors as genai_errors
    from google.genai import types

    # Gemma models on the Gemini API reject system instructions — inline them.
    sys_supported = not model.startswith("gemma")
    text_prompt = prompt if (sys_supported or not system) else f"{system}\n\n{prompt}"

    cfg = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens)
    if system and sys_supported:
        cfg.system_instruction = system
    if schema is not None:
        cfg.response_mime_type = "application/json"
        if not relax_json:
            cfg.response_schema = schema
        else:
            text_prompt += ("\n\nReturn ONLY a JSON object matching this JSON schema:\n"
                            + json.dumps(strict_json_schema(schema)))
    if "thinking_level" in prof.extra:
        cfg.thinking_config = types.ThinkingConfig(thinking_level=prof.extra["thinking_level"])

    contents: list[Any] = [types.Part.from_bytes(data=b, mime_type="image/png") for b in images]
    contents.append(text_prompt)

    try:
        resp = _gemini().models.generate_content(model=model, contents=contents, config=cfg)
    except genai_errors.APIError as e:
        code = getattr(e, "code", 0) or 0
        msg = str(e)
        if code == 429:
            if "PerDay" in msg or "per day" in msg.lower() or "daily" in msg.lower():
                _mark_exhausted(f"gemini:{model}", _next_pacific_midnight(), msg)
                raise _Fallback(msg)
            m = re.search(r"retry(?:Delay)?['\"]?\s*[:=]\s*['\"]?([\d.]+)s", msg, re.IGNORECASE)
            wait = float(m.group(1)) if m else 20.0
            if wait > 120:
                raise _Fallback(msg)
            raise _Retry(wait + 1, "gemini 429")
        if code in (500, 502, 503, 504):
            raise _Retry(8.0, f"gemini {code}")
        if code == 404:
            _mark_exhausted(f"gemini:{model}", time.time() + 24 * 3600, msg)
            raise _Fallback(msg)
        if code == 400 and schema is not None and not relax_json:
            raise _Retry(0.5, "gemini schema rejected", relax_json=True)
        raise _Fallback(msg)
    except Exception as e:   # network errors from httpx etc.
        raise _Retry(5.0, f"gemini transport: {e}")

    um = resp.usage_metadata
    finish = ""
    try:
        finish = str(resp.candidates[0].finish_reason or "")
    except (AttributeError, IndexError, TypeError):
        pass
    text = (resp.text or "").strip()
    if schema is not None and "MAX_TOKENS" in finish:
        raise _Retry(0.5, "truncated JSON", more_tokens=True)
    return LLMResult(
        text=text, model=f"gemini:{model}",
        prompt_tokens=(getattr(um, "prompt_token_count", 0) or 0) if um else 0,
        completion_tokens=((getattr(um, "candidates_token_count", 0) or 0)
                           + (getattr(um, "thoughts_token_count", 0) or 0)) if um else 0,
        finish_reason=finish,
    )


_CALLERS = {"groq": _call_groq, "gemini": _call_gemini}


# ─────────────────────────────────────────────
# PUBLIC CLIENT
# ─────────────────────────────────────────────
class LLM:
    MAX_ATTEMPTS_PER_MODEL = 4

    def __init__(self, purpose: str, chain: Optional[str] = None):
        if purpose not in DEFAULT_CHAINS and chain is None:
            raise ValueError(f"unknown purpose {purpose!r}")
        inherited = ENV_FOR_PURPOSE.get(INHERITS_CHAIN.get(purpose, ""), "")
        raw = (chain or os.getenv(ENV_FOR_PURPOSE.get(purpose, ""), "")
               or (os.getenv(inherited, "") if inherited else "") or DEFAULT_CHAINS[purpose])
        self.purpose = purpose
        self.chain = [s.strip() for s in raw.split(",") if s.strip()]
        for s in self.chain:
            if ":" not in s or s.split(":", 1)[0] not in _CALLERS:
                raise ValueError(f"bad model spec {s!r} (expected 'groq:<model>' or 'gemini:<model>')")
        self.usage: dict[str, dict[str, int]] = {}
        self.attempts: dict[str, int] = {}
        self._books = threading.Lock()      # usage / attempts: richy_v2 makes vision calls from several threads
        # (prompt, system, max_tokens) -> raises ValueError when the request is over its allocation;
        # set by a caller that budgets its prompts (summarize_v2's evidence policy), None for the rest
        self.prompt_check: Optional[Callable[[str, str, int], object]] = None
        _log.info(f"🤖 LLM[{purpose}] chain: {' → '.join(self.chain)}")

    # -- capability helpers --------------------------------------------------
    def available_models(self) -> list[str]:
        return [k for k in self.chain if not _is_exhausted(k)]

    def max_images(self) -> int:
        """Images per request supported by the first available vision model."""
        for key in self.available_models():
            n = _profile_for(key).max_images
            if n > 0:
                return n
        return 0

    # -- main entry point ----------------------------------------------------
    def generate(self, prompt: str, *, system: Optional[str] = None,
                 images: Optional[list[bytes]] = None,
                 schema: Optional[Type[BaseModel]] = None,
                 max_tokens: int = 1024, temperature: float = 0.0, keep: int = 0) -> LLMResult:
        """`keep`: attempts of a model's request allowance this call must leave unspent, so an optional
        call (a recovery or repair) and all of its retries cannot use slots planned calls need."""
        images = images or []
        errors: list[str] = []
        length_retry = False
        cut_short: Optional[LLMResult] = None   # a text answer still cut off at max_tokens, kept as a last resort

        for key in self.chain:
            if _is_exhausted(key):
                errors.append(f"{key}: exhausted (cached)")
                continue
            prof = _profile_for(key)
            if images and len(images) > prof.max_images:
                errors.append(f"{key}: needs ≤{prof.max_images} images, got {len(images)}")
                continue

            provider, model = key.split(":", 1)
            limiter = _limiter_for(key)
            cap = _LEARNED_OUTPUT_CAP.get(key) or prof.max_output
            relax_json, tokens = False, min(max_tokens, cap) if cap else max_tokens
            est = int((len(prompt) + len(system or "")) / 3.5) + len(images) * prof.image_tokens \
                + min(tokens, 1024) // 2

            for attempt in range(1, self.MAX_ATTEMPTS_PER_MODEL + 1):
                if self.prompt_check is not None:
                    try:
                        self.prompt_check(prompt, system or "", tokens)
                    except ValueError as e:
                        raise LLMUnavailable(str(e)) from e
                # Every request the provider will see passes here first: the first try, a retry
                # after a 429 / 5xx / transport error, a relaxed-JSON retry, and the first try of
                # each fallback model (each model key has its own limiter).
                limiter.acquire(est, out_tokens=tokens)
                # Outside the retry handlers: exhausted allowances stop the whole call, including
                # fallback and the cut-short last resort. Repairs use this same entry point.
                reserve_attempt(key, keep)
                with self._books:
                    self.attempts[key] = self.attempts.get(key, 0) + 1
                try:
                    res = _CALLERS[provider](model, prof, limiter, prompt=prompt, system=system,
                                             images=images, schema=schema, max_tokens=tokens,
                                             temperature=temperature, relax_json=relax_json)
                except _Retry as r:
                    limiter.record(est // 2)
                    relax_json = relax_json or r.relax_json
                    if r.token_cap:
                        cap = _LEARNED_OUTPUT_CAP[key] = r.token_cap
                        tokens = min(tokens, cap)
                    if r.more_tokens:
                        if cap and tokens >= cap:
                            # Output does not fit this model's per-request output cap.
                            errors.append(f"{key}: output exceeds {cap}-token cap")
                            _log.warning(f"   ⤵ {key} output needs > {cap} tokens — falling back")
                            progress.warning(f"{key}: answer too long for this model, trying the next one")
                            break
                        tokens = min(tokens * 2, 16_000, cap or 16_000)
                    wait = r.wait if r.wait else 2 ** attempt
                    _log.warning(f"   ↻ {key} attempt {attempt}: {r} — retry in {wait:.1f}s")
                    progress.wait(wait, f"retry after: {str(r)[:80]}", key)
                    time.sleep(wait)
                    continue
                except _Fallback as f:
                    errors.append(f"{key}: {str(f)[:200]}")
                    _log.warning(f"   ⤵ {key} unavailable ({str(f)[:140]}) — falling back")
                    progress.warning(f"{key} unavailable ({str(f)[:100]}), falling back to the next model")
                    break

                limiter.record((res.prompt_tokens + res.completion_tokens) or est)
                limiter.record_output(res.completion_tokens)
                with self._books:
                    u = self.usage.setdefault(key, {"calls": 0, "prompt": 0, "completion": 0})
                    u["calls"] += 1
                    u["prompt"] += res.prompt_tokens
                    u["completion"] += res.completion_tokens

                if schema is None and res.truncated:
                    # Text answers are not retried by the callers (structured ones are, via more_tokens):
                    # retry once here with a larger budget, else return the answer flagged as cut off.
                    bigger = min(tokens * 2, 16_000, cap or 16_000)
                    if not length_retry and bigger > tokens:
                        _log.warning(f"   ↻ {key} text answer hit the {tokens}-token limit — retrying with {bigger}")
                        length_retry, cut_short, tokens = True, res, bigger
                        continue
                    _log.warning(f"   ⚠ {key} text answer still cut off at {tokens} tokens ({res.finish_reason})")
                res.length_retry = length_retry
                if schema is not None:
                    try:
                        res.parsed = parse_json_into(res.text, schema)
                    except (ValueError, ValidationError, json.JSONDecodeError) as e:
                        _log.warning(f"   ↻ {key} returned invalid JSON ({str(e)[:120]})")
                        relax_json = True
                        continue
                return res
            else:
                errors.append(f"{key}: {self.MAX_ATTEMPTS_PER_MODEL} attempts failed")

        if cut_short is not None:
            # The larger-budget retry failed everywhere: a cut-off answer beats none, and it says so.
            _log.warning(f"   ⚠ LLM[{self.purpose}] returning the cut-off answer from {cut_short.model}")
            cut_short.length_retry = True
            return cut_short
        raise LLMUnavailable(f"LLM[{self.purpose}] — all models failed: " + " | ".join(errors))

    def usage_report(self) -> str:
        if not self.usage:
            return f"LLM[{self.purpose}]: no calls"
        parts = [f"{k}: {v['calls']} calls, {v['prompt']}+{v['completion']} tok"
                 for k, v in self.usage.items()]
        return f"LLM[{self.purpose}] usage — " + "; ".join(parts)

    def execution_report(self) -> dict:
        """No credentials: configured models, actual attempts, successful calls/tokens and settings."""
        return {key: {"attempts": self.attempts.get(key, 0), **self.usage.get(key, {}),
                      "rpm": _profile_for(key).rpm, "safety": _profile_for(key).safety,
                      "settings": _profile_for(key).extra, "output_cap": _profile_for(key).max_output}
                for key in self.chain}


def png_bytes(image, max_side: int = 1600) -> bytes:
    """Downscale a PIL image so its long side ≤ max_side and encode as PNG."""
    from io import BytesIO
    img = image.convert("RGB") if image.mode not in ("RGB", "L") else image
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
