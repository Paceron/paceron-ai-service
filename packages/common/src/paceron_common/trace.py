"""Traza: una conversación completa de un escenario, con su costo y sus chequeos."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Trace:
    id: str
    scenario: str
    harness: str
    model: str
    provider: str
    prompt_version: str
    corpus_hash: str
    messages: list[dict]
    tokens: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    checks: dict[str, bool] = field(default_factory=dict)
    created_at: str = ""

    def to_json(self) -> str:
        """Una sola línea, para guardar en JSONL."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> Trace:
        return cls(**json.loads(s))
