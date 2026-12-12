"""
llm_client: the one place the pipeline talks to Gemini and Groq. The SDK clients are
replaced by fakes (no network); time.sleep is recorded by the `sleeps` fixture.

Covers fallback chains, retry on rate limits, timeouts and transport errors, daily-quota
persistence, malformed and truncated model output, prompt/request assembly for both
providers, pacing and configuration overrides.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

import llm_client as lc
from llm_client import LLM, LLMResult, LLMUnavailable, _Fallback, _Retry


class Answer(BaseModel):
    value: int


class Nested(BaseModel):
    items: list[Answer]
    note: str = "default"


# ─────────────────────────────────────────────
# Fake provider SDKs
# ─────────────────────────────────────────────
class FakeGroq:
    """groq.Groq stand-in: .chat.completions.with_raw_response.create(**kw)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self._create)))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, BaseException):
            raise out
        text, finish = out if isinstance(out, tuple) else (out, "stop")
        parsed = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        )
        return SimpleNamespace(headers={"x-ratelimit-remaining-tokens": "7000"}, parse=lambda: parsed)


class FakeGemini:
    """google.genai.Client stand-in: .models.generate_content(model, contents, config)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests: list[dict] = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, BaseException):
            raise out
        text, finish = out if isinstance(out, tuple) else (out, "STOP")
        return SimpleNamespace(
            text=text,
            usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=4, thoughts_token_count=2),
            candidates=[SimpleNamespace(finish_reason=finish)],
        )


REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def groq_error(kind: str, message: str = "", status: int = 429, headers=None):
    import groq

    resp = httpx.Response(status, request=REQ, headers=headers or {})
    if kind == "rate":
        return groq.RateLimitError(message, response=resp, body=None)
    if kind == "notfound":
        return groq.NotFoundError(message, response=httpx.Response(404, request=REQ), body=None)
    if kind == "bad":
        return groq.BadRequestError(message, response=httpx.Response(400, request=REQ), body=None)
    if kind == "status":
        return groq.APIStatusError(message, response=resp, body=None)
    if kind == "timeout":
        return groq.APITimeoutError(request=REQ)
    if kind == "connection":
        return groq.APIConnectionError(request=REQ)
    raise ValueError(kind)


def gemini_error(code: int, message: str):
    from google.genai import errors

    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


@pytest.fixture
def fake_groq(monkeypatch):
    def install(*outcomes):
        client = FakeGroq(outcomes)
        monkeypatch.setattr(lc, "_groq_client", client)
        return client

    return install


@pytest.fixture
def fake_gemini(monkeypatch):
    def install(*outcomes):
        client = FakeGemini(outcomes)
        monkeypatch.setattr(lc, "_gemini_client", client)
        return client

    return install


GROQ = "groq:openai/gpt-oss-120b"
GEMINI = "gemini:gemini-3.5-flash-lite"


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
def test_default_chains_and_env_override(monkeypatch):
    assert LLM("summarize").chain[0] == GEMINI
    assert LLM("vision").chain[0] == GEMINI
    monkeypatch.setenv("V2_SUMMARY_MODELS", " gemini:gemini-3.1-flash-lite , ")
    assert LLM("summarize").chain == ["gemini:gemini-3.1-flash-lite"]


def test_chat_has_its_own_chain_and_does_not_follow_the_summary_writer(monkeypatch):
    assert LLM("chat").chain[0] == GROQ
    monkeypatch.setenv("V2_SUMMARY_MODELS", GEMINI)
    assert LLM("chat").chain[0] == GROQ
    monkeypatch.setenv("V2_CHAT_MODELS", GEMINI)
    assert LLM("chat").chain == [GEMINI]


@pytest.mark.parametrize(
    ("purpose", "chain"),
    [
        ("nope", None),  # unknown purpose without a chain
        ("extract", "openai:gpt-4"),  # unknown provider
        ("extract", "gemini-3.5-flash-lite"),  # no provider prefix
    ],
)
def test_bad_configuration_is_rejected(purpose, chain):
    with pytest.raises(ValueError):
        LLM(purpose, chain=chain)


def test_profile_overrides_from_env(monkeypatch):
    monkeypatch.setenv("V2_MODEL_LIMITS", json.dumps({GEMINI: {"rpm": 30, "extra": {"k": 1}}}))
    p = lc._profile_for(GEMINI)
    assert p.rpm == 30 and p.max_images == 16 and p.extra == {"k": 1}
    assert lc._profile_for(GROQ).rpm == 30  # untouched model


def test_invalid_profile_overrides_are_ignored(monkeypatch):
    monkeypatch.setenv("V2_MODEL_LIMITS", "{not json")
    assert lc._profile_for(GEMINI) == lc.PROFILES[GEMINI]


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason=(
        "Bug: V2_MODEL_LIMITS that is valid JSON but not an object (e.g. '[]') crashes every LLM "
        "call with AttributeError ('list' has no .get) instead of being ignored with a warning."
    ),
)
def test_non_object_profile_overrides_are_ignored(monkeypatch):
    monkeypatch.setenv("V2_MODEL_LIMITS", "[]")
    assert lc._profile_for(GEMINI) == lc.PROFILES[GEMINI]


def test_unknown_models_get_provider_defaults():
    assert lc._profile_for("groq:new-model").tpm == 6_000
    assert lc._profile_for("gemini:new-model").max_images == 16
    assert lc._profile_for("other:x") == lc.Profile()


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [
        ("16.29s", 16.29),
        ("1m26.4s", 86.4),
        ("922ms", 0.922),
        ("2h3m", 7380.0),
        ("7", 7.0),
        ("", 0.0),
        (None, 0.0),
        ("soon", 0.0),
    ],
)
def test_parse_duration(raw, seconds):
    assert lc._parse_duration(raw) == pytest.approx(seconds)


def test_strict_json_schema_inlines_refs_and_requires_every_field():
    s = lc.strict_json_schema(Nested)
    assert "$defs" not in s and s["additionalProperties"] is False
    assert set(s["required"]) == {"items", "note"}  # defaults become required
    item = s["properties"]["items"]["items"]
    assert item["required"] == ["value"] and item["additionalProperties"] is False
    assert "title" not in item and "default" not in s["properties"]["note"]


# ─────────────────────────────────────────────
# Malformed output parsing
# ─────────────────────────────────────────────
@pytest.mark.parametrize("raw", ['{"value": 3}', '```json\n{"value": 3}\n```', 'Sure! {"value": 3} done'])
def test_parse_json_into_tolerates_fences_and_prose(raw):
    assert lc.parse_json_into(raw, Answer).value == 3


@pytest.mark.parametrize("raw", ["", "no json", '{"value": "three"}', '{"value": 3', "[1, 2]"])
def test_parse_json_into_rejects_malformed_output(raw):
    with pytest.raises(ValueError):  # JSONDecodeError and ValidationError are ValueErrors
        lc.parse_json_into(raw, Answer)


# ─────────────────────────────────────────────
# Fallback chain, retry, malformed output (fake callers)
# ─────────────────────────────────────────────
def scripted(script: dict[str, list]):
    """A _CALLERS replacement: per model, a list of outcomes (Exception, text or (text, finish_reason))."""
    seen = []

    def call(model, prof, limiter, **kw):
        seen.append((model, kw["max_tokens"], kw["relax_json"]))
        out = script[model].pop(0) if len(script[model]) > 1 else script[model][0]
        if isinstance(out, BaseException):
            raise out
        text, finish = out if isinstance(out, tuple) else (out, "")
        return LLMResult(text=text, model=f"x:{model}", prompt_tokens=3, completion_tokens=2, finish_reason=finish)

    return call, seen


@pytest.fixture
def callers(monkeypatch):
    def install(script):
        call, seen = scripted(script)
        monkeypatch.setitem(lc._CALLERS, "groq", call)
        monkeypatch.setitem(lc._CALLERS, "gemini", call)
        return seen

    return install


def test_success_records_usage(callers):
    callers({"a": ["hi"]})
    llm = LLM("t", chain="groq:a")
    assert llm.generate("p").text == "hi"
    assert llm.usage == {"groq:a": {"calls": 1, "prompt": 3, "completion": 2}}
    assert llm.usage_report() == "LLM[t] usage — groq:a: 1 calls, 3+2 tok"
    assert LLM("t", chain="groq:a").usage_report() == "LLM[t]: no calls"


def test_rate_limit_retry_waits_then_succeeds(callers, sleeps):
    seen = callers({"a": [_Retry(7.5, "groq 429"), "ok"]})
    assert LLM("t", chain="groq:a").generate("p").text == "ok"
    assert len(seen) == 2 and sleeps == [7.5]


def test_retry_without_a_wait_backs_off_exponentially(callers, sleeps):
    callers({"a": [_Retry(0, "x"), _Retry(0, "x"), "ok"]})
    LLM("t", chain="groq:a").generate("p")
    assert sleeps == [2, 4]


def test_persistent_errors_fall_back_after_max_attempts(callers, sleeps):
    seen = callers({"a": [_Retry(5.0, "groq connection: timeout")], "b": ["from b"]})
    res = LLM("t", chain="groq:a,gemini:b").generate("p")
    assert res.text == "from b" and [m for m, *_ in seen] == ["a"] * LLM.MAX_ATTEMPTS_PER_MODEL + ["b"]
    assert sleeps == [5.0] * LLM.MAX_ATTEMPTS_PER_MODEL


def test_fallback_error_skips_to_the_next_model_immediately(callers, sleeps):
    seen = callers({"a": [_Fallback("decommissioned")], "b": ["ok"]})
    assert LLM("t", chain="groq:a,groq:b").generate("p").text == "ok"
    assert [m for m, *_ in seen] == ["a", "b"] and sleeps == []


def test_every_model_failing_raises_llm_unavailable_with_reasons(callers):
    callers({"a": [_Fallback("quota")], "b": [_Fallback("gone")]})
    with pytest.raises(LLMUnavailable, match=r"all models failed: groq:a: quota \| gemini:b: gone"):
        LLM("t", chain="groq:a,gemini:b").generate("p")


def test_invalid_json_retries_with_relaxed_json_mode(callers):
    seen = callers({"a": ["not json at all", '{"value": 5}']})
    res = LLM("t", chain="groq:a").generate("p", schema=Answer)
    assert res.parsed == Answer(value=5)
    assert [relax for *_, relax in seen] == [False, True]


def test_always_malformed_output_ends_in_llm_unavailable(callers):
    callers({"a": ["garbage"]})
    with pytest.raises(LLMUnavailable, match="4 attempts failed"):
        LLM("t", chain="groq:a").generate("p", schema=Answer)


def test_truncated_json_doubles_max_tokens(callers):
    seen = callers({"a": [_Retry(0.5, "truncated JSON", more_tokens=True), '{"value": 1}']})
    LLM("t", chain="gemini:a").generate("p", schema=Answer, max_tokens=900)
    assert [t for _, t, _ in seen] == [900, 1800]


def test_a_cut_off_text_answer_is_retried_once_with_double_the_tokens(callers, sleeps):
    seen = callers({"a": [("The model reaches", "length"), ("The model reaches 97.3%.", "stop")]})
    res = LLM("t", chain="groq:a").generate("p", max_tokens=1200)
    assert res.text == "The model reaches 97.3%." and not res.truncated and res.length_retry
    assert [t for _, t, _ in seen] == [1200, 2400] and sleeps == []


def test_a_text_answer_still_cut_off_after_the_retry_is_returned_flagged(callers):
    seen = callers({"a": [("Half an answ", "FinishReason.MAX_TOKENS")]})
    res = LLM("t", chain="gemini:a").generate("p", max_tokens=600)
    assert res.text == "Half an answ" and res.truncated and res.length_retry
    assert res.finish_reason == "FinishReason.MAX_TOKENS"
    assert [t for _, t, _ in seen] == [600, 1200]  # one retry, not one per attempt


def test_a_cut_off_text_answer_at_the_models_output_cap_is_not_retried(callers, monkeypatch):
    monkeypatch.setitem(lc._LEARNED_OUTPUT_CAP, "groq:a", 1000)
    seen = callers({"a": [("cut", "length")]})
    res = LLM("t", chain="groq:a").generate("p", max_tokens=1200)
    assert res.truncated and not res.length_retry and [t for _, t, _ in seen] == [1000]


def test_a_cut_off_answer_is_returned_when_the_larger_retry_fails_everywhere(callers):
    seen = callers({"a": [("cut", "length"), _Fallback("quota")], "b": [_Fallback("gone")]})
    res = LLM("t", chain="groq:a,groq:b").generate("p", max_tokens=500)
    assert res.text == "cut" and res.truncated and res.length_retry
    assert [(m, t) for m, t, _ in seen] == [("a", 500), ("a", 1000), ("b", 500)]


def test_finishing_normally_is_not_truncated(callers):
    callers({"a": [("done", "stop")]})
    res = LLM("t", chain="groq:a").generate("p")
    assert not res.truncated and not res.length_retry


@pytest.mark.parametrize(
    ("finish", "cut"),
    [
        ("length", True),
        ("FinishReason.MAX_TOKENS", True),
        ("MAX_TOKENS", True),
        ("stop", False),
        ("STOP", False),
        ("", False),
    ],
)
def test_hit_length_limit_reads_both_providers(finish, cut):
    assert lc.hit_length_limit(finish) is cut


def test_exhausted_models_are_skipped_without_a_call(callers, llm_state):
    lc._mark_exhausted("groq:a", time.time() + 3600, "TPD")
    seen = callers({"a": ["never"], "b": ["ok"]})
    llm = LLM("t", chain="groq:a,groq:b")
    assert llm.available_models() == ["groq:b"]
    assert llm.generate("p").text == "ok" and [m for m, *_ in seen] == ["b"]
    assert json.loads(llm_state.read_text())["exhausted"]["groq:a"]["reason"] == "TPD"


def test_expired_exhaustion_is_retried(callers):
    lc._mark_exhausted("groq:a", time.time() - 1, "yesterday")
    callers({"a": ["ok"]})
    assert LLM("t", chain="groq:a").generate("p").text == "ok"


def test_corrupt_state_file_is_treated_as_empty(llm_state):
    llm_state.write_text("{oops")
    assert lc._load_state() == {} and not lc._is_exhausted("groq:a")


def test_requests_with_too_many_images_skip_text_only_models(callers):
    seen = callers({"openai/gpt-oss-120b": ["text-only"], "gemini-3.5-flash-lite": ["vision"]})
    res = LLM("t", chain=f"{GROQ},{GEMINI}").generate("p", images=[b"png"])
    assert res.text == "vision" and [m for m, *_ in seen] == ["gemini-3.5-flash-lite"]


def test_max_images_reports_the_first_available_vision_model():
    assert LLM("t", chain=f"{GROQ},{GEMINI}").max_images() == 16
    assert LLM("t", chain=GROQ).max_images() == 0


# ─────────────────────────────────────────────
# Groq request assembly and error mapping
# ─────────────────────────────────────────────
def test_groq_request_has_system_images_schema_and_profile_extras(fake_groq):
    client = fake_groq('{"value": 2}')
    res = LLM("t", chain=GROQ).generate("question", system="sys", images=[], schema=Answer, max_tokens=50)
    req = client.requests[0]
    assert req["model"] == "openai/gpt-oss-120b" and req["max_tokens"] == 50 and req["temperature"] == 0.0
    assert req["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "question"}]
    assert req["response_format"]["type"] == "json_schema" and req["response_format"]["json_schema"]["strict"]
    assert req["reasoning_effort"] == "low"
    assert res.parsed.value == 2 and res.model == GROQ and (res.prompt_tokens, res.completion_tokens) == (11, 7)


def test_groq_images_are_sent_as_base64_data_urls(fake_groq):
    client = fake_groq("ok")
    LLM("t", chain="groq:qwen/qwen3.8-27b").generate("look", images=[b"\x89PNG"])
    content = client.requests[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64,iVBORw=="


def test_groq_output_tokens_are_clamped_to_the_otpm_cap(fake_groq):
    client = fake_groq("ok")
    LLM("t", chain="groq:qwen/qwen3.8-27b").generate("p", max_tokens=5000)
    assert client.requests[0]["max_tokens"] == 1000


@pytest.mark.parametrize(
    ("error", "kind", "attr"),
    [
        (lambda: groq_error("rate", "Rate limit reached. Please try again in 7.5s"), _Retry, ("wait", 7.5)),
        (lambda: groq_error("rate", "Rate limit", headers={"retry-after": "3"}), _Retry, ("wait", 3.0)),
        (lambda: groq_error("rate", "Rate limit"), _Retry, ("wait", 5.0)),
        (
            lambda: groq_error("rate", "Request too large (OTPM): Limit 1000, Requested 2000"),
            _Retry,
            ("token_cap", 1000),
        ),
        (lambda: groq_error("rate", "Request too large for model (TPM): Limit 8000"), _Fallback, None),
        (lambda: groq_error("bad", "json_validate_failed: output did not match"), _Retry, ("relax_json", True)),
        (lambda: groq_error("bad", "unsupported parameter foo"), _Fallback, None),
        (lambda: groq_error("status", "payload too large", status=413), _Fallback, None),
        (lambda: groq_error("status", "bad gateway", status=502), _Retry, ("wait", 5.0)),
        (lambda: groq_error("timeout"), _Retry, ("wait", 5.0)),
        (lambda: groq_error("connection"), _Retry, ("wait", 5.0)),
    ],
)
def test_groq_errors_map_to_retry_or_fallback(fake_groq, error, kind, attr):
    fake_groq(error())
    prof = lc._profile_for("groq:m")
    with pytest.raises(kind) as exc:
        lc._call_groq(
            "m",
            prof,
            lc._limiter_for("groq:m"),
            prompt="p",
            system=None,
            images=[],
            schema=Answer,
            max_tokens=10,
            temperature=0.0,
            relax_json=False,
        )
    if attr:
        assert getattr(exc.value, attr[0]) == attr[1]


@pytest.mark.parametrize(
    "message", ["Limit reached on tokens per day (TPD)", "requests per day (RPD) exceeded", "Please try again in 2h3m"]
)
def test_groq_daily_quota_marks_the_model_exhausted(fake_groq, llm_state, message):
    fake_groq(groq_error("rate", message))
    with pytest.raises(_Fallback):
        lc._call_groq(
            "m",
            lc._profile_for("groq:m"),
            lc._limiter_for("groq:m"),
            prompt="p",
            system=None,
            images=[],
            schema=None,
            max_tokens=10,
            temperature=0.0,
            relax_json=False,
        )
    assert lc._is_exhausted("groq:m")


def test_groq_decommissioned_model_is_exhausted_for_a_day(fake_groq):
    fake_groq(groq_error("notfound", "model_not_found"))
    with pytest.raises(_Fallback):
        lc._call_groq(
            "gone",
            lc._profile_for("groq:gone"),
            lc._limiter_for("groq:gone"),
            prompt="p",
            system=None,
            images=[],
            schema=None,
            max_tokens=10,
            temperature=0.0,
            relax_json=False,
        )
    until = lc._load_state()["exhausted"]["groq:gone"]["until"]
    assert until > time.time() + 23 * 3600


def test_groq_truncated_structured_output_asks_for_more_tokens(fake_groq):
    fake_groq(('{"value": ', "length"))
    with pytest.raises(_Retry) as exc:
        lc._call_groq(
            "m",
            lc._profile_for("groq:m"),
            lc._limiter_for("groq:m"),
            prompt="p",
            system=None,
            images=[],
            schema=Answer,
            max_tokens=10,
            temperature=0.0,
            relax_json=False,
        )
    assert exc.value.more_tokens


def test_groq_cut_off_text_end_to_end_comes_back_flagged(fake_groq):
    client = fake_groq(("Half", "length"))
    res = LLM("t", chain="groq:m").generate("p", max_tokens=300)
    assert res.text == "Half" and res.truncated and res.finish_reason == "length" and res.length_retry
    assert [r["max_tokens"] for r in client.requests] == [300, 600]


def test_groq_relaxed_json_puts_the_schema_in_the_prompt(fake_groq):
    client = fake_groq('{"value": 1}')
    lc._call_groq(
        "m",
        lc._profile_for("groq:m"),
        lc._limiter_for("groq:m"),
        prompt="p",
        system=None,
        images=[],
        schema=Answer,
        max_tokens=10,
        temperature=0.0,
        relax_json=True,
    )
    req = client.requests[0]
    assert req["response_format"] == {"type": "json_object"}
    assert "Return ONLY a JSON object matching this JSON schema" in req["messages"][0]["content"]


def test_missing_groq_key_falls_back_immediately(callers, sleeps, monkeypatch):
    seen = callers({"b": ["ok"]})
    monkeypatch.setitem(lc._CALLERS, "groq", lc._call_groq)  # groq real (no key), gemini scripted
    res = LLM("t", chain="groq:a,gemini:b").generate("p")
    assert res.text == "ok" and sleeps == [] and seen == [("b", 1024, False)]


# ─────────────────────────────────────────────
# Gemini request assembly and error mapping
# ─────────────────────────────────────────────
def _gemini_call(schema=None, system=None, model="gemini-3.5-flash-lite", relax=False, images=()):
    key = f"gemini:{model}"
    return lc._call_gemini(
        model,
        lc._profile_for(key),
        lc._limiter_for(key),
        prompt="p",
        system=system,
        images=list(images),
        schema=schema,
        max_tokens=64,
        temperature=0.0,
        relax_json=relax,
    )


def test_gemini_request_has_system_instruction_schema_and_images(fake_gemini):
    client = fake_gemini('{"value": 4}')
    res = _gemini_call(schema=Answer, system="sys", images=[b"img"])
    req = client.requests[0]
    cfg = req["config"]
    assert req["model"] == "gemini-3.5-flash-lite" and req["contents"][-1] == "p" and len(req["contents"]) == 2
    assert cfg.system_instruction == "sys" and cfg.max_output_tokens == 64
    assert cfg.response_mime_type == "application/json" and cfg.response_schema is Answer
    assert res.model == "gemini:gemini-3.5-flash-lite" and res.completion_tokens == 6  # output + thoughts


def test_gemma_models_get_the_system_prompt_inlined(fake_gemini):
    client = fake_gemini("ok")
    _gemini_call(system="sys", model="gemma-4-31b-it")
    req = client.requests[0]
    assert req["config"].system_instruction is None and req["contents"][-1] == "sys\n\np"


def test_gemini_thinking_level_comes_from_the_profile(fake_gemini):
    client = fake_gemini("ok")
    _gemini_call(model="gemini-3.5-flash")
    assert client.requests[0]["config"].thinking_config is not None


def test_gemini_relaxed_json_drops_response_schema(fake_gemini):
    client = fake_gemini('{"value": 1}')
    _gemini_call(schema=Answer, relax=True)
    req = client.requests[0]
    assert req["config"].response_schema is None and "JSON schema" in req["contents"][-1]


@pytest.mark.parametrize(
    ("error", "kind", "attr"),
    [
        (lambda: gemini_error(429, "Resource exhausted. retryDelay: '17s'"), _Retry, ("wait", 18.0)),
        (lambda: gemini_error(429, "Resource exhausted"), _Retry, ("wait", 21.0)),
        (lambda: gemini_error(429, "Resource exhausted. retryDelay: '300s'"), _Fallback, None),
        (lambda: gemini_error(503, "overloaded"), _Retry, ("wait", 8.0)),
        (lambda: gemini_error(400, "schema not supported"), _Retry, ("relax_json", True)),
        (lambda: gemini_error(403, "permission denied"), _Fallback, None),
        (lambda: httpx.ReadTimeout("timed out"), _Retry, ("wait", 5.0)),
        (lambda: ConnectionResetError("reset"), _Retry, ("wait", 5.0)),
    ],
)
def test_gemini_errors_map_to_retry_or_fallback(fake_gemini, error, kind, attr):
    fake_gemini(error())
    with pytest.raises(kind) as exc:
        _gemini_call(schema=Answer)
    if attr:
        assert getattr(exc.value, attr[0]) == attr[1]


def test_gemini_daily_quota_is_exhausted_until_pacific_midnight(fake_gemini):
    fake_gemini(gemini_error(429, "Quota exceeded for metric GenerateRequestsPerDayPerProjectPerModel"))
    with pytest.raises(_Fallback):
        _gemini_call()
    until = lc._load_state()["exhausted"]["gemini:gemini-3.5-flash-lite"]["until"]
    assert time.time() < until <= time.time() + 25 * 3600


def test_gemini_unknown_model_is_exhausted(fake_gemini):
    fake_gemini(gemini_error(404, "models/x is not found"))
    with pytest.raises(_Fallback):
        _gemini_call()
    assert lc._is_exhausted("gemini:gemini-3.5-flash-lite")


def test_gemini_truncated_structured_output_asks_for_more_tokens(fake_gemini):
    fake_gemini(('{"value"', "FinishReason.MAX_TOKENS"))
    with pytest.raises(_Retry) as exc:
        _gemini_call(schema=Answer)
    assert exc.value.more_tokens


def test_gemini_cut_off_text_end_to_end_is_retried_with_more_output_tokens(fake_gemini):
    client = fake_gemini(("Thinking used the bud", "FinishReason.MAX_TOKENS"), ("A full answer.", "FinishReason.STOP"))
    res = LLM("t", chain=GEMINI).generate("p", max_tokens=1200)
    assert res.text == "A full answer." and res.length_retry and not res.truncated
    assert [r["config"].max_output_tokens for r in client.requests] == [1200, 2400]


def test_gemini_end_to_end_retry_then_success(fake_gemini, sleeps):
    fake_gemini(gemini_error(503, "overloaded"), '{"value": 9}')
    res = LLM("t", chain=GEMINI).generate("p", schema=Answer)
    assert res.parsed.value == 9 and sleeps == [8.0]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Bug: _call_gemini calls _gemini() inside its try block, and the bare `except Exception` turns "
        "the _Fallback('GEMINI_API_KEY not set') into _Retry(5 s). Without a Gemini key every Gemini model "
        "in a chain costs 4 retries and 20 s of sleep before falling back (40 s per vision call)."
    ),
)
def test_missing_gemini_key_falls_back_immediately(callers, sleeps, monkeypatch):
    seen = callers({"b": ["ok"]})
    monkeypatch.setitem(lc._CALLERS, "gemini", lc._call_gemini)  # gemini real (no key), groq scripted
    res = LLM("t", chain="gemini:a,groq:b").generate("p")
    assert res.text == "ok" and seen == [("b", 1024, False)]
    assert sleeps == []


# ─────────────────────────────────────────────
# Pacing
# ─────────────────────────────────────────────
class Clock:
    def __init__(self):
        self.now = 1_000.0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s


def test_limiter_paces_requests_per_minute(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(lc.time, "time", clock.time)
    monkeypatch.setattr(lc.time, "sleep", clock.sleep)
    lim = lc._Limiter(lc.Profile(rpm=2))  # 2 × 0.9 → 1 call per minute
    lim.acquire(10)
    lim.acquire(10)
    assert clock.now >= 1_060.0


def test_limiter_paces_tokens_per_minute(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(lc.time, "time", clock.time)
    monkeypatch.setattr(lc.time, "sleep", clock.sleep)
    lim = lc._Limiter(lc.Profile(rpm=100, tpm=1000))
    lim.acquire(800)
    lim.record(800)
    lim.acquire(200)  # 800 + 200 > 900 → wait for the window
    assert clock.now >= 1_060.0


def test_groq_headers_block_the_limiter_when_the_window_is_nearly_spent(monkeypatch):
    lim = lc._Limiter(lc.Profile())
    lim.sync_groq_headers({"x-ratelimit-remaining-tokens": "500", "x-ratelimit-reset-tokens": "12.5s"})
    assert lim.block_until > time.time() + 12
    lim2 = lc._Limiter(lc.Profile())
    lim2.sync_groq_headers({"x-ratelimit-remaining-tokens": "not a number"})
    lim2.sync_groq_headers({"x-ratelimit-remaining-tokens": "5000", "x-ratelimit-reset-tokens": "1s"})
    assert lim2.block_until == 0.0


_REAL_SLEEP = time.sleep  # captured at import, before the `sleeps` fixture replaces it


class VirtualClock:
    """A clock for threads: sleep(s) moves time to max(now, the time the sleeper started + s),
    so concurrent sleepers do not add their waits together. Every read yields the CPU briefly,
    which makes an unlocked check-then-append race show up."""

    def __init__(self):
        self.now = 1_000.0
        self._lock = threading.Lock()

    def time(self):
        _REAL_SLEEP(0.0002)
        with self._lock:
            return self.now

    def sleep(self, s):
        with self._lock:
            start = self.now
        _REAL_SLEEP(0.0002)
        with self._lock:
            self.now = max(self.now, start + s)


class RecordingCalls(lc.deque):
    """Limiter.calls that also keeps every timestamp it was ever given. It yields the CPU just
    before appending, between the limiter's check and its update: without a lock, two threads
    both pass the check."""

    def __init__(self):
        super().__init__()
        self.stamps = []

    def append(self, t):
        _REAL_SLEEP(0.0005)
        self.stamps.append(t)
        super().append(t)


def max_in_any_window(stamps, width=60.0):
    stamps = sorted(stamps)
    return max(sum(1 for u in stamps if t <= u < t + width) for t in stamps)


def test_gemini_flash_lite_is_paced_below_the_free_tier_rpm():
    for key in (GEMINI, "gemini:gemini-3.1-flash-lite"):
        assert lc._profile_for(key).rpm == 15  # the real limit stays visible
        assert lc._limiter_for(key).rpm_cap == 12
    assert lc._limiter_for(GROQ).rpm_cap == 27  # a profile without a safety field keeps 0.9


def test_model_limits_override_rpm_and_safety(monkeypatch):
    monkeypatch.setenv("V2_MODEL_LIMITS", json.dumps({GEMINI: {"rpm": 30}}))
    assert lc._Limiter(lc._profile_for(GEMINI)).rpm_cap == 24  # 30 x the profile's 0.8
    monkeypatch.setenv("V2_MODEL_LIMITS", json.dumps({GEMINI: {"rpm": 10, "safety": 1.0}}))
    assert lc._Limiter(lc._profile_for(GEMINI)).rpm_cap == 10


@pytest.mark.parametrize("threads", [2, 4])
def test_threads_sharing_a_model_never_exceed_the_cap_in_any_minute(monkeypatch, threads):
    clock = VirtualClock()
    monkeypatch.setattr(lc.time, "time", clock.time)
    monkeypatch.setattr(lc.time, "sleep", clock.sleep)
    lim = lc._limiter_for(GEMINI)
    lim.calls = RecordingCalls()
    cap = lim.rpm_cap
    errors = []

    def worker():
        try:
            for _ in range(2 * cap):
                lim.acquire(10)
        except BaseException as e:  # surface failures in the main thread
            errors.append(e)

    ts = [threading.Thread(target=worker) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    assert not errors and not any(t.is_alive() for t in ts)
    assert len(lim.calls.stamps) == threads * 2 * cap
    assert max_in_any_window(lim.calls.stamps) <= cap


def test_a_waiting_thread_sleeps_without_holding_the_lock(monkeypatch):
    lim = lc._Limiter(lc.Profile(rpm=1, safety=1.0))
    lim.acquire(1)
    seen = []

    class Stop(Exception):
        pass

    def fake_sleep(s):
        seen.append(lim._lock.locked())
        raise Stop

    monkeypatch.setattr(lc.time, "sleep", fake_sleep)
    with pytest.raises(Stop):  # the second acquire has to wait for the window
        lim.acquire(1)
    assert seen == [False]


def _spy_on_acquire(*keys):
    """Wrap the limiter of each model key; returns the list the keys are appended to per acquire."""
    acquired = []
    for key in keys:
        lim = lc._limiter_for(key)
        real = lim.acquire

        def acquire(*a, _key=key, _real=real, **kw):
            acquired.append(_key)
            return _real(*a, **kw)

        lim.acquire = acquire
    return acquired


def test_retry_after_a_429_acquires_the_limiter_again(callers):
    callers({"a": [_Retry(7.5, "gemini 429"), "ok"]})
    acquired = _spy_on_acquire("gemini:a")
    assert LLM("t", chain="gemini:a").generate("p").text == "ok"
    assert acquired == ["gemini:a"] * 2
    assert len(lc._limiter_for("gemini:a").calls) == 2


def test_every_attempt_and_every_fallback_model_acquires_first(callers):
    callers({"a": [_Retry(1.0, "gemini 503")], "b": ["not json", '{"value": 1}']})
    acquired = _spy_on_acquire("gemini:a", "groq:b")
    res = LLM("t", chain="gemini:a,groq:b").generate("p", schema=Answer)
    assert res.parsed == Answer(value=1)
    # 4 failed tries on a, then b: invalid JSON (retried in relaxed mode), then valid JSON
    assert acquired == ["gemini:a"] * LLM.MAX_ATTEMPTS_PER_MODEL + ["groq:b"] * 2


def test_png_bytes_downscales_and_converts():
    from io import BytesIO

    from PIL import Image

    data = lc.png_bytes(Image.new("RGBA", (4000, 1000), "red"), max_side=1600)
    img = Image.open(BytesIO(data))
    assert img.format == "PNG" and img.size == (1600, 400) and img.mode == "RGB"
