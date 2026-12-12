"""Validated chat evidence controls. Read once per answer so workers and eval agree."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass

ENV_FIELDS = {
    "hyde": "QA_HYDE",
    "graph_facts": "QA_GRAPH_FACTS",
    "results_routing": "QA_ROUTING",
    "figure_chunks": "QA_FIGURE_CHUNKS",
    "summary_prefix": "QA_SUMMARY_PREFIX",
}


@dataclass(frozen=True)
class QAConfig:
    hyde: bool = True
    graph_facts: bool = True
    results_routing: bool = True
    figure_chunks: bool = True
    summary_prefix: bool = True

    def __post_init__(self):
        if any(type(value) is not bool for value in self.as_dict().values()):
            raise ValueError("Chat source controls must be booleans")

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping) -> QAConfig:
        unknown = set(values) - set(ENV_FIELDS)
        if unknown:
            raise ValueError(f"Unknown chat source controls: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_env(cls, env: Mapping | None = None) -> QAConfig:
        env = os.environ if env is None else env
        values = {}
        for name, key in ENV_FIELDS.items():
            value = str(env.get(key, "1")).strip().lower()
            if value not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                raise ValueError(f"{key} must be a boolean")
            values[name] = value in ("1", "true", "yes", "on")
        return cls(**values)
