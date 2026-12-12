"""
Unit-test isolation: no network, no API keys, no shared llm_client state, no sleeping.

* Every unit test requests pytest-socket's `socket_disabled` fixture, so an unmocked
  call to Neo4j, Gemini, Groq or the Hugging Face hub fails at once with
  SocketBlockedError instead of hanging or spending quota (unix sockets stay allowed
  for asyncio's self-pipe; see --allow-unix-socket in pyproject.toml).
* Credentials and model-chain overrides are removed from the environment.
* llm_client's persisted quota state goes to a temp file; its per-process limiters,
  learned output caps and cached SDK clients are reset around each test.
* llm_client gets a private clock: retry and pacing waits are asserted, not waited.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import llm_client

_SCRUBBED_ENV = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "V2_VISION_MODELS",
    "V2_EXTRACT_MODELS",
    "V2_SUMMARY_MODELS",
    "V2_CHAT_MODELS",
    "V2_CHECK_MODELS",
    "V2_NARRATE_MODELS",
    "V3_CLAIM_MODELS",
    "V3_CLAIM_BATCH_CHARS",
    "V3_CLAIM_CACHE",
    "V3_CLAIM_GLEAN",
    "TTS_BACKEND",
    "TTS_VOICE",
    "TTS_SPEED",
    "TTS_KOKORO_MODEL",
    "TTS_KOKORO_VOICES",
    "FILM_FONT",
    "FILM_FONT_BOLD",
    "V2_MODEL_LIMITS",
    "RAGAS_JUDGE_RPM",
    "V2_LLM_STATE_FILE",
    "QA_SUMMARY_PATH",
    "QA_ROUTING",
    "QA_REPAIR",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
)


@pytest.fixture(autouse=True)
def _no_network(socket_disabled):
    yield


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _SCRUBBED_ENV:
        monkeypatch.delenv(name, raising=False)
    # Step 2.1 (2026-12-06) made the fact inventory, plan/2 and claims/1 the defaults. The stage tests were
    # written for the cue-word plan under plan/1 and write fields from stub replies, so they keep those modes;
    # a test of a default calls delenv (tests/unit/test_summary_defaults.py).
    monkeypatch.setenv("V2_FACT_INVENTORY", "off")
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/1")
    monkeypatch.setenv("V2_FACT_CLAIMS", "off")


@pytest.fixture(autouse=True)
def llm_state(tmp_path, monkeypatch):
    """Fresh llm_client module state; returns the temp quota-state file path."""
    state = tmp_path / "llm_state.json"
    monkeypatch.setattr(llm_client, "STATE_FILE", state)
    llm_client._LIMITERS.clear()
    llm_client._LEARNED_OUTPUT_CAP.clear()
    monkeypatch.setattr(llm_client, "_groq_client", None)
    monkeypatch.setattr(llm_client, "_gemini_client", None)
    yield state
    llm_client._LIMITERS.clear()
    llm_client._LEARNED_OUTPUT_CAP.clear()


@pytest.fixture(autouse=True)
def sleeps(monkeypatch) -> list[float]:
    """Record client sleep calls without changing other modules' clocks or background threads."""
    calls: list[float] = []
    # Replacing time.sleep on the shared stdlib module also affects RAGAS's analytics
    # daemon. That daemon spins and allocates millions of recorded calls while XML
    # parsing releases the GIL. Inject a private clock into the client instead.
    clock = SimpleNamespace(
        time=llm_client.time.time,
        monotonic=llm_client.time.monotonic,
        sleep=lambda s: calls.append(float(s)),
    )
    monkeypatch.setattr(llm_client, "time", clock)
    return calls
