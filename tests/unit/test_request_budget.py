"""Provider attempts, including failed requests, share a durable local allowance."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

import llm_client as lc

MODEL = "gemini:gemini-3.8-flash"


def configure(monkeypatch, tmp_path, limit):
    monkeypatch.setenv("V2_REQUEST_ALLOWANCES", json.dumps({MODEL: limit}))
    monkeypatch.setenv("V2_REQUEST_LEDGER", str(tmp_path / "attempts.json"))


def test_failed_and_length_retry_attempts_share_budget(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path, 2)
    seen = []

    def call(model, *args, **kwargs):
        seen.append(kwargs["max_tokens"])
        if len(seen) == 1:
            raise lc._Retry(0, "transient")
        return lc.LLMResult("cut", MODEL, finish_reason="MAX_TOKENS")

    monkeypatch.setitem(lc._CALLERS, "gemini", call)
    with pytest.raises(lc.LLMUnavailable, match="attempt allowance"):
        lc.LLM("summarize", chain=MODEL).generate("p")
    with pytest.raises(lc.LLMUnavailable, match="attempt allowance"):
        lc.LLM("check", chain=MODEL).generate("repair")
    assert len(seen) == 2
    assert lc.attempt_report()[MODEL]["remaining"] == 0


def test_structured_retries_cannot_fall_back_after_allowance(monkeypatch, tmp_path):
    from pydantic import BaseModel

    class Answer(BaseModel):
        answer: str

    configure(monkeypatch, tmp_path, 1)
    calls = []

    def call(model, *args, **kwargs):
        calls.append(model)
        return lc.LLMResult("bad json", MODEL)

    monkeypatch.setitem(lc._CALLERS, "gemini", call)
    with pytest.raises(lc.LLMUnavailable, match="attempt allowance"):
        lc.LLM("summarize", chain=MODEL + ",gemini:other").generate("p", schema=Answer)
    assert calls == ["gemini-3.8-flash"]


def test_atomic_reservations_across_instances_and_resume(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path, 7)

    def reserve(_):
        try:
            lc.reserve_attempt(MODEL)
            return True
        except lc.LLMUnavailable:
            return False

    with ThreadPoolExecutor(max_workers=10) as pool:
        admitted = list(pool.map(reserve, range(30)))
    assert sum(admitted) == 7
    assert json.loads((tmp_path / "attempts.json").read_text())[MODEL]["attempts"] == 7
    assert lc.attempt_report()[MODEL] == {"allowance": 7, "attempts": 7, "remaining": 0}
    # A restart/reconfiguration cannot silently grant a new allowance to the same ledger.
    monkeypatch.setenv("V2_REQUEST_ALLOWANCES", json.dumps({MODEL: 20}))
    with pytest.raises(ValueError, match="allowance changed"):
        lc.reserve_attempt(MODEL)


def test_budget_config_fails_closed(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path, -1)
    with pytest.raises(ValueError):
        lc.reserve_attempt(MODEL)
    monkeypatch.setenv("V2_REQUEST_ALLOWANCES", "[]")
    with pytest.raises(ValueError):
        lc.reserve_attempt(MODEL)


def test_reconciled_38_profile():
    profile = lc._profile_for(MODEL)
    assert profile.rpm == 5 and profile.safety == 0.8
    assert profile.extra["thinking_level"] == "low"


def test_gemini_sdk_cannot_retry_outside_ledger(monkeypatch):
    from google import genai

    seen = {}
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(genai, "Client", lambda **kwargs: seen.update(kwargs) or object())
    lc._gemini()
    assert seen["http_options"].retry_options.attempts == 1


def test_optional_calls_and_their_retries_leave_planned_attempts_unspent(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path, 4)
    seen = []

    def call(model, *args, **kwargs):
        seen.append(kwargs["max_tokens"])
        raise lc._Retry(0, "transient")

    monkeypatch.setitem(lc._CALLERS, "gemini", call)
    # an optional call that keeps 2 of 4 may make 2 attempts, its retries included
    with pytest.raises(lc.AttemptReserved, match="2 attempt"):
        lc.LLM("summarize", chain=MODEL).generate("repair", keep=2)
    assert len(seen) == 2 and lc.attempt_report()[MODEL]["remaining"] == 2
    monkeypatch.setitem(lc._CALLERS, "gemini", lambda model, *a, **k: lc.LLMResult("ok", MODEL))
    assert lc.LLM("summarize", chain=MODEL).generate("planned").text == "ok"
    assert lc.attempt_report()[MODEL]["remaining"] == 1


def test_a_field_skips_recovery_when_the_allowance_is_kept_for_later_fields(monkeypatch, tmp_path):
    import summarize_v2 as sv
    from tests.unit.test_summary_recall import REGULARIZATION

    configure(monkeypatch, tmp_path, 3)
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    prompts = []

    def call(model, *args, **kwargs):
        prompts.append(kwargs["prompt"])
        return lc.LLMResult("We train the model [E1]. It uses data [E1]. It is trained [E2].", MODEL)

    monkeypatch.setitem(lc._CALLERS, "gemini", call)
    llm = lc.LLM("summarize", chain=MODEL)
    # 3 allowed, 1 spent on the draft, 2 kept for the 2 planned calls still to come: no recovery
    answer, info = sv.answer_field(
        "training", "How is it trained?", "t", "m", REGULARIZATION, llm, verify=False, reserve=2
    )
    assert len(prompts) == 1 and answer.startswith("We train the model")
    assert info["optional_calls_skipped"][0]["call"] == "fact_rewrite"
    assert info["fact_coverage"]["required"]["never_written"]  # the gap stays visible, not hidden
    assert lc.attempt_report()[MODEL]["remaining"] == 2
    # with a spare attempt the same field gets its one recovery call
    _, info = sv.answer_field("training", "How is it trained?", "t", "m", REGULARIZATION, llm, verify=False, reserve=0)
    assert len(prompts) == 3 and "optional_calls_skipped" not in info


def test_only_a_caller_that_budgets_its_prompts_gets_the_allocation_check(monkeypatch, tmp_path):
    from summary_policy import evidence_policy

    configure(monkeypatch, tmp_path, 3)
    monkeypatch.setitem(lc._CALLERS, "gemini", lambda model, *a, **k: lc.LLMResult("ok", MODEL))
    long_prompt = "x" * 60_000
    chat = lc.LLM("summarize", chain=MODEL)  # chat shares the purpose; it never set a check
    assert chat.generate(long_prompt).text == "ok"
    writer = lc.LLM("summarize", chain=MODEL)
    writer.prompt_check = evidence_policy([MODEL]).check
    with pytest.raises(lc.LLMUnavailable, match="prompt allocation"):
        writer.generate(long_prompt, max_tokens=2400)
    # refused before any attempt was reserved
    assert lc.attempt_report()[MODEL]["remaining"] == 2
