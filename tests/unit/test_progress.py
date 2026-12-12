"""
progress: the stderr event protocol server.js reads (GET /api/progress), and the
llm_client hooks that report rate-limit waits and model fallbacks through it.
"""

from __future__ import annotations

import pytest

import llm_client
import progress


@pytest.fixture
def events(monkeypatch, capsys):
    """Turn events on and return a function that parses everything emitted so far."""
    monkeypatch.setenv(progress.ENV_VAR, "1")

    def read() -> list[dict]:
        err = capsys.readouterr().err
        return [e for line in err.splitlines() if (e := progress.parse_line(line))]

    return read


def test_silent_unless_the_server_asks(monkeypatch, capsys):
    monkeypatch.delenv(progress.ENV_VAR, raising=False)
    progress.step("Describing figures", 1, 3)
    progress.warning("x")
    assert capsys.readouterr().err == ""


def test_step_event_round_trips(events):
    progress.step("Describing figures", 2, 29)
    (e,) = events()
    assert e["kind"] == "step"
    assert (e["label"], e["done"], e["total"]) == ("Describing figures", 2, 29)
    assert isinstance(e["t"], float)


def test_none_fields_are_left_out(events):
    progress.step("Reading the PDF")
    (e,) = events()
    assert "done" not in e and "total" not in e


def test_wait_and_warning(events):
    progress.wait(12.345, "requests-per-minute limit", "groq:qwen")
    progress.warning("w" * 500)
    wait, warn = events()
    assert wait == {
        **wait,
        "kind": "wait",
        "seconds": 12.3,
        "reason": "requests-per-minute limit",
        "model": "groq:qwen",
    }
    assert warn["kind"] == "warning" and len(warn["message"]) == 300


def test_emit_never_raises(events, monkeypatch):
    class Broken:
        def write(self, _):
            raise OSError("closed pipe")

    monkeypatch.setattr(progress.sys, "stderr", Broken())
    progress.step("still fine")  # no exception


@pytest.mark.parametrize(
    "line", ["plain log line", "@@progress not json", '@@progress {"no_kind": 1}', "@@progress [1, 2]"]
)
def test_parse_line_rejects_non_events(line):
    assert progress.parse_line(line) is None


def test_rate_limit_pacing_is_reported(events, sleeps):
    lim = llm_client._Limiter(llm_client.Profile(rpm=1, tpm=0), "groq:test-model")
    lim.calls.append(llm_client.time.time())  # the minute's one request is used
    real_sleep = llm_client.time.sleep

    def fake_sleep(s):
        lim.calls.clear()  # the window rolls over
        real_sleep(s)

    llm_client.time.sleep = fake_sleep
    try:
        lim.acquire(10)
    finally:
        llm_client.time.sleep = real_sleep
    (e,) = [x for x in events() if x["kind"] == "wait"]
    assert e["model"] == "groq:test-model" and e["reason"] == "requests-per-minute limit"
    assert e["seconds"] > 50


def test_fallback_is_reported_as_a_warning(events, monkeypatch):
    def unavailable(*a, **k):
        raise llm_client._Fallback("model decommissioned")

    def ok(model, *a, **k):
        return llm_client.LLMResult(text="fine", model=f"gemini:{model}")

    monkeypatch.setitem(llm_client._CALLERS, "groq", unavailable)
    monkeypatch.setitem(llm_client._CALLERS, "gemini", ok)
    res = llm_client.LLM("summarize", chain="groq:a,gemini:b").generate("hi")
    assert res.text == "fine"
    warn = [e for e in events() if e["kind"] == "warning"]
    assert len(warn) == 1 and "groq:a unavailable" in warn[0]["message"]
