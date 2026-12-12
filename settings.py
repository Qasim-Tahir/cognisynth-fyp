"""
settings.py — environment configuration shared by the v2 pipeline.

Every value comes from environment variables (`.env` is loaded by each entry-point
script via python-dotenv before these functions run). `.env.example` lists every
variable the code reads.

    from settings import neo4j_settings, require_env
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD = neo4j_settings()
    key = gemini_api_key()            # raises MissingSetting when unset

The functions take an optional `env` mapping so tests can pass a dict instead of
patching os.environ.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import NamedTuple

NEO4J_URI_DEFAULT = "bolt://localhost:7687"
NEO4J_USER_DEFAULT = "neo4j"
NEO4J_PASSWORD_DEFAULT = "password"


class MissingSetting(RuntimeError):
    """A required environment variable is unset or empty."""


class Neo4jSettings(NamedTuple):
    uri: str
    user: str
    password: str


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def require_env(name: str, env: Mapping[str, str] | None = None, hint: str = "") -> str:
    """Return a required variable, or raise MissingSetting naming it (never its value)."""
    value = (_env(env).get(name) or "").strip()
    if not value:
        raise MissingSetting(f"{name} is not set" + (f" — {hint}" if hint else "") + " (see .env.example)")
    return value


def neo4j_settings(env: Mapping[str, str] | None = None) -> Neo4jSettings:
    """
    Neo4j connection settings with the defaults the pipeline has always used.
    NEO4J_USER wins over NEO4J_USERNAME (the name Neo4j Aura's .env files use).
    """
    e = _env(env)
    return Neo4jSettings(
        uri=e.get("NEO4J_URI", NEO4J_URI_DEFAULT),
        user=e.get("NEO4J_USER") or e.get("NEO4J_USERNAME", NEO4J_USER_DEFAULT),
        password=e.get("NEO4J_PASSWORD", NEO4J_PASSWORD_DEFAULT),
    )


def gemini_api_key(env: Mapping[str, str] | None = None) -> str:
    """GEMINI_API_KEY, or GOOGLE_API_KEY as llm_client also accepts. Required."""
    e = _env(env)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = (e.get(name) or "").strip()
        if value:
            return value
    raise MissingSetting("GEMINI_API_KEY is not set (GOOGLE_API_KEY is also accepted; see .env.example)")
