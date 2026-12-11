from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ResidualReconciliation:
    sample_count: int
    total_weight: float
    pre_weighted_rmse: float
    post_weighted_rmse: float
    pre_weighted_mae: float
    post_weighted_mae: float
    pre_objective_direct: float
    post_objective_direct: float
    step_objective_delta_err: float
    loss_decreased: bool
    reconciled: bool


@dataclass(frozen=True)
class StateExecutionRecord:
    mode_name: str
    weights: tuple[float, ...]
    bias: float
    raw_grad_weights: tuple[float, ...]
    raw_grad_bias: float
    pre_step_loss: float
    post_step_loss: float
    sample_count: int
    stats_digest: str


@dataclass(frozen=True)
class FiveStateParityReport:
    recipe_version: str
    sample_count: int
    tolerance: float
    passed: bool
    max_weight_delta: float
    max_bias_delta: float
    max_grad_delta: float
    max_loss_delta: float
    all_digests_identical: bool
    modes: tuple[StateExecutionRecord, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ParityBenchmarkReport:
    spindles: int
    batch_size: int
    rounds: int
    elapsed_ms: float
    throughput_spindles_per_sec: float
    p95_ms: float
    peak_kb: float
    five_state_passed: bool
    max_weight_delta: float
