from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StepHyperParams:
    recipe_version: str
    learning_rate: float
    ridge_lambda: float
    max_grad_norm: float

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.ridge_lambda < 0.0:
            raise ValueError("ridge_lambda cannot be negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")


@dataclass(frozen=True)
class CrimpModelState:
    recipe_version: str
    revision: int
    weights: tuple[float, ...]
    bias: float
    cumulative_samples: int
    cumulative_weight: float

    def predict(self, normalized_features: tuple[float, ...]) -> float:
        if len(normalized_features) != len(self.weights):
            raise ValueError("Feature vector dimension mismatch")
        dot = sum(w * x for w, x in zip(self.weights, normalized_features))
        return dot + self.bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "revision": self.revision,
            "weights": list(self.weights),
            "bias": self.bias,
            "cumulative_samples": self.cumulative_samples,
            "cumulative_weight": self.cumulative_weight,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CrimpModelState:
        return cls(
            recipe_version=str(payload["recipe_version"]),
            revision=int(payload["revision"]),
            weights=tuple(float(v) for v in payload["weights"]),
            bias=float(payload["bias"]),
            cumulative_samples=int(payload.get("cumulative_samples", 0)),
            cumulative_weight=float(payload.get("cumulative_weight", 0.0)),
        )


@dataclass(frozen=True)
class GenerationSwitchEvent:
    from_version: str
    to_version: str
    discarded_buffer_samples: int
    discarded_buffer_weight: float
    reason: str


@dataclass(frozen=True)
class GradientStepResult:
    recipe_version: str
    before_state: CrimpModelState
    after_state: CrimpModelState
    raw_grad_weights: tuple[float, ...]
    raw_grad_bias: float
    applied_grad_weights: tuple[float, ...]
    applied_grad_bias: float
    raw_grad_norm: float
    clipped: bool
    pre_step_loss: float
    post_step_loss: float
    batch_samples: int
    batch_weight: float
    micro_batches_accumulated: int
    switch_events: tuple[GenerationSwitchEvent, ...] = field(default_factory=tuple)
