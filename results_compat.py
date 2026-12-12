"""Compatibility checks for result cards and explicit comparisons; no arithmetic or I/O."""

from __future__ import annotations

import math
import re

from results_core import ResultRow

_SCALAR = re.compile(
    r"[+\-−]?(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:[eE][+\-−]?\d+|\s*[×·*x]\s*10\s*\^\s*\{?[+\-−]?\d+\}?)?\s*(%|[a-zA-Z][a-zA-Z /_-]*)?"
)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _conditions(setting: str) -> set[str]:
    return {_norm(s) for s in setting.split(";") if s.strip()}


def result_unit(row: ResultRow) -> str | None:
    match = _SCALAR.fullmatch(row.value.strip())
    return _norm(match.group(1) or "") if match else None


def pair_compatibility(a: ResultRow, b: ResultRow, mode: str, changed: str = "") -> tuple[str, str]:
    def reject(reason: str) -> tuple[str, str]:
        return reason, ""

    if not a.metric or _norm(a.metric) != _norm(b.metric) or _norm(a.dataset) != _norm(b.dataset):
        return reject("The metric and dataset must match.")
    if a.conflicts or b.conflicts:
        return reject("Conflicting observations must be resolved before these rows can be compared.")
    if any(r.number is None or not math.isfinite(r.number) or result_unit(r) is None for r in (a, b)):
        return reject("Each row must contain one unambiguous finite value and its unit.")
    if result_unit(a) != result_unit(b):
        return reject("The value units differ. Percentages and fractions are not interchangeable.")
    ca, cb = _conditions(a.setting), _conditions(b.setting)
    model_changed = _norm(a.model) != _norm(b.model)
    condition = ""
    if mode == "comparison":
        if ca != cb:
            return reject("Experimental settings differ. Choose matching settings or an explicit ablation.")
    elif changed == "model" and model_changed and ca == cb:
        condition = f"Model: {a.model} → {b.model}"
    elif changed == "setting" and not model_changed and len(ca - cb) == len(cb - ca) == 1:
        condition = f"Setting: {next(iter(ca - cb))} → {next(iter(cb - ca))}"
    else:
        return reject(
            "An ablation must explicitly change only the model or one setting condition, keeping everything else fixed."
        )
    return "", condition
