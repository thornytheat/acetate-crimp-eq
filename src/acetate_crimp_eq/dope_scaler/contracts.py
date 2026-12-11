from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SentinelPolicy:
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
    missing_channel_penalty: float = 0.75
    max_missing_channels: int = 2
    sentinel_abs_tol: float = 1e-9

    def __post_init__(self) -> None:
        if not (0.0 < self.missing_channel_penalty <= 1.0):
            raise ValueError("missing_channel_penalty must lie in (0, 1]")
        if self.max_missing_channels < 0:
            raise ValueError("max_missing_channels cannot be negative")


@dataclass(frozen=True)
class RecipeScaleProfile:
    recipe_version: str
    label: str
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    learning_rate: float
    ridge_lambda: float
    max_grad_norm: float
    initial_weights: tuple[float, ...]
    initial_bias: float

    def __post_init__(self) -> None:
        dim = len(self.centers)
        if dim == 0 or len(self.scales) != dim or len(self.initial_weights) != dim:
            raise ValueError("centers, scales, and initial_weights must have identical non-zero length")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.ridge_lambda < 0.0:
            raise ValueError("ridge_lambda cannot be negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")


@dataclass(frozen=True)
class ScaledSpindleVector:
    canonical_key: tuple[str, int, int, int, str]
    shard_id: str
    cabinet_id: str
    spindle_slot: int
    cycle_ts_ms: int
    recipe_version: str
    normalized_features: tuple[float, ...]
    target_elasticity: float
    effective_weight: float
    channel_valid_mask: tuple[bool, ...]
    missing_channel_count: int
    zero_var_channels: tuple[int, ...]
    accepted: bool
    rejection_reason: str = ""


@dataclass(frozen=True)
class ScaleBatchReport:
    vectors: tuple[ScaledSpindleVector, ...]
    accepted_count: int
    rejected_count: int
    sentinel_intercepts: int
    zero_var_protections: int
    extreme_scale_events: int
    versions_seen: tuple[str, ...] = field(default_factory=tuple)
