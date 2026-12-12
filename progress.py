"""
progress.py — structured progress events from the pipeline stages to server.js.

server.js runs each stage as a child process and streams what it hears to the
browser (Server-Sent Events, GET /api/progress). The stages report through this
module: one JSON object per line on stderr, prefixed with PREFIX, e.g.

    @@progress {"kind": "step", "label": "Describing figures", "done": 3, "total": 29, "t": ...}

Kinds:
    step     label, done, total   — what the stage is doing now (done/total optional)
    wait     seconds, reason, model — a rate-limit pause in llm_client
    warning  message              — something degraded but the run continues

Events are written only when COGNISYNTH_PROGRESS=1 (server.js sets it), so CLI runs
print nothing extra. Emitting never raises: progress must not break a stage.
Design notes: docs/design/progress.md.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

ENV_VAR = "COGNISYNTH_PROGRESS"
PREFIX = "@@progress "


def enabled() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def emit(kind: str, **fields: Any) -> None:
    if not enabled():
        return
    event = {"kind": kind, **{k: v for k, v in fields.items() if v is not None}, "t": round(time.time(), 3)}
    try:
        sys.stderr.write(PREFIX + json.dumps(event, ensure_ascii=False, default=str) + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def step(label: str, done: int | None = None, total: int | None = None) -> None:
    emit("step", label=label, done=done, total=total)


def wait(seconds: float, reason: str, model: str = "") -> None:
    emit("wait", seconds=round(seconds, 1), reason=reason, model=model or None)


def warning(message: str) -> None:
    emit("warning", message=message[:300])


def parse_line(line: str) -> dict | None:
    """The inverse of emit(), for tests and Python consumers (server.js has its own copy)."""
    if not line.startswith(PREFIX):
        return None
    try:
        event = json.loads(line[len(PREFIX) :])
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) and "kind" in event else None
