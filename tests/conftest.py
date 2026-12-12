"""
Root test configuration (unit, integration and live tests).

The pipeline modules call python-dotenv's load_dotenv() at import time, and
find_dotenv() walks up from the module's directory — from a git worktree that
reaches the main checkout's .env with real API keys. Tests must never read it, so
load_dotenv is replaced before any pipeline module is imported. Integration and
live tests get their settings from the environment the test runner sets.
"""

from __future__ import annotations

import os

import dotenv

# Subprocesses started by tests inherit this; python-dotenv >= 1.1 honours it.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"


def _no_dotenv(*_args, **_kwargs) -> bool:
    return False


dotenv.load_dotenv = _no_dotenv
