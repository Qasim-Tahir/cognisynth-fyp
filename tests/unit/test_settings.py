"""settings: environment loading, defaults, required variables, and the stage modules using it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import settings
from settings import MissingSetting, Neo4jSettings, gemini_api_key, neo4j_settings, require_env

REPO = Path(__file__).resolve().parents[2]


def test_neo4j_defaults_when_nothing_is_set():
    assert neo4j_settings({}) == Neo4jSettings("bolt://localhost:7687", "neo4j", "password")


def test_neo4j_values_come_from_the_environment():
    env = {"NEO4J_URI": "neo4j+s://x.databases.neo4j.io", "NEO4J_USER": "alice", "NEO4J_PASSWORD": "pw"}
    assert neo4j_settings(env) == ("neo4j+s://x.databases.neo4j.io", "alice", "pw")


@pytest.mark.parametrize(
    ("env", "user"),
    [
        ({"NEO4J_USERNAME": "aura"}, "aura"),  # Aura's variable name
        ({"NEO4J_USER": "u", "NEO4J_USERNAME": "aura"}, "u"),  # NEO4J_USER wins
        ({"NEO4J_USER": "", "NEO4J_USERNAME": "aura"}, "aura"),  # an empty NEO4J_USER counts as unset
    ],
)
def test_neo4j_user_fallback(env, user):
    assert neo4j_settings(env).user == user


def test_neo4j_settings_read_os_environ_by_default(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "bolt://db:7687")
    assert neo4j_settings().uri == "bolt://db:7687"


def test_require_env_returns_stripped_values():
    assert require_env("X", {"X": "  v  "}) == "v"


@pytest.mark.parametrize("env", [{}, {"X": ""}, {"X": "   "}])
def test_require_env_fails_loudly_when_missing(env):
    with pytest.raises(MissingSetting, match=r"X is not set — needed for tests \(see .env.example\)"):
        require_env("X", env, hint="needed for tests")


def test_missing_setting_message_never_contains_other_values():
    with pytest.raises(MissingSetting) as exc:
        require_env("GEMINI_API_KEY", {"GROQ_API_KEY": "gsk_secret"})
    assert "gsk_secret" not in str(exc.value)


@pytest.mark.parametrize(
    ("env", "key"),
    [
        ({"GEMINI_API_KEY": "g"}, "g"),
        ({"GOOGLE_API_KEY": "o"}, "o"),
        ({"GEMINI_API_KEY": " ", "GOOGLE_API_KEY": "o"}, "o"),
        ({"GEMINI_API_KEY": "g", "GOOGLE_API_KEY": "o"}, "g"),
    ],
)
def test_gemini_api_key(env, key):
    assert gemini_api_key(env) == key


def test_gemini_api_key_required():
    with pytest.raises(MissingSetting, match="GEMINI_API_KEY is not set"):
        gemini_api_key({})


def test_missing_setting_is_a_runtime_error():
    assert issubclass(settings.MissingSetting, RuntimeError)


def test_stage_modules_read_neo4j_settings_at_import():
    # A fresh interpreter (no shared module state) imports the three stages with a test env.
    code = (
        "import json, kg_v2, summarize_v2, qa_engine_v2 as qa; "
        "print(json.dumps([[m.NEO4J_URI, m.NEO4J_USER, m.NEO4J_PASSWORD] for m in (kg_v2, summarize_v2, qa)]))"
    )
    env = {
        "PATH": "",
        "NEO4J_URI": "bolt://test:7687",
        "NEO4J_USERNAME": "tester",
        "NEO4J_PASSWORD": "pw",
        "PYTHONPATH": str(REPO),
        "HOME": str(REPO),
        "PYTHON_DOTENV_DISABLED": "1",
    }  # never read .env
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO / "tests",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    assert json.loads(out.splitlines()[-1]) == [["bolt://test:7687", "tester", "pw"]] * 3


def test_env_example_lists_every_variable_the_code_reads():
    documented = {
        line.split("=", 1)[0].strip()
        for line in (REPO / ".env.example").read_text().splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    read = {
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD",
        "V2_VISION_MODELS",
        "V2_EXTRACT_MODELS",
        "V2_SUMMARY_MODELS",
        "V2_CHAT_MODELS",
        "V2_CHECK_MODELS",
        "V2_MODEL_LIMITS",
        "V2_LLM_STATE_FILE",
        "QA_SUMMARY_PATH",
        "QA_ROUTING",
        "PORT",
        "MAX_UPLOAD_MB",
        "COGNISYNTH_PROGRESS",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "NEXT_PUBLIC_API_URL",
    }
    assert read <= documented, sorted(read - documented)
