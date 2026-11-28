"""Inference result types, kept free of torch so remote clients can import them cheaply."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    label: str
    score: float


@dataclasses.dataclass(frozen=True)
class InferenceResult:
    spans: list[Span]
    class_probs: dict[str, float]
    predicted_class: str | None
    confidence: float
    n_windows: int
    predicted_improvement: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InferenceResult":
        return cls(
            spans=[Span(**span) for span in data.get("spans", [])],
            class_probs={str(k): float(v) for k, v in data.get("class_probs", {}).items()},
            predicted_class=data.get("predicted_class"),
            confidence=float(data.get("confidence", 0.0)),
            n_windows=int(data.get("n_windows", 0)),
            predicted_improvement=data.get("predicted_improvement"),
        )
