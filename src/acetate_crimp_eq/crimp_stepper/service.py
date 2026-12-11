from __future__ import annotations

from decimal import Decimal, localcontext
import math

from acetate_crimp_eq.dope_scaler.contracts import RecipeScaleProfile
from acetate_crimp_eq.stuffer_merge.contracts import ShardStatistics
from acetate_crimp_eq.stuffer_merge.service import merge_shard_statistics

from .contracts import CrimpModelState, GenerationSwitchEvent, GradientStepResult, StepHyperParams

_STEP_PREC = 50


def _d(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def compute_exact_loss_and_gradient(
    state: CrimpModelState, stats: ShardStatistics, ridge_lambda: float
) -> tuple[float, tuple[float, ...], float]:
    """Compute exact weighted ridge loss and gradients from anchor-shifted ShardStatistics."""
    dim = len(state.weights)
    if stats.feature_dim != dim:
        raise ValueError(f"Dimension mismatch: model {dim} vs stats {stats.feature_dim}")
    if stats.recipe_version != state.recipe_version:
        raise ValueError(f"Recipe version mismatch: model {state.recipe_version} vs stats {stats.recipe_version}")
    if stats.sample_count == 0 or stats.total_weight <= 0:
        return 0.0, (0.0,) * dim, 0.0

    with localcontext() as ctx:
        ctx.prec = _STEP_PREC
        w_vec = [_d(v) for v in state.weights]
        b_dec, lam, w_tot, two = _d(state.bias), _d(ridge_lambda), stats.total_weight, Decimal(2)

        c = b_dec - stats.anchor_y + sum((w_vec[i] * stats.anchor_x[i] for i in range(dim)), Decimal(0))
        sum_w_u = -stats.sum_w_dy + sum((w_vec[i] * stats.sum_w_dx[i] for i in range(dim)), Decimal(0))
        row_dots = [sum((stats.sum_w_dxdx[i][j] * w_vec[j] for j in range(dim)), Decimal(0)) for i in range(dim)]
        quad_w = sum((w_vec[i] * row_dots[i] for i in range(dim)), Decimal(0))
        cross_wy = sum((w_vec[i] * stats.sum_w_dxdy[i] for i in range(dim)), Decimal(0))

        sum_w_r2 = max(Decimal(0), w_tot * c * c + two * c * sum_w_u + quad_w - two * cross_wy + stats.sum_w_dydy)
        l2_term = sum((w * w for w in w_vec), Decimal(0))
        loss_dec = sum_w_r2 / (two * w_tot) + (lam * l2_term) / two

        grad_b_dec = c + sum_w_u / w_tot
        grad_w_decs = [
            stats.anchor_x[i] * grad_b_dec
            + (c * stats.sum_w_dx[i] + row_dots[i] - stats.sum_w_dxdy[i]) / w_tot
            + lam * w_vec[i]
            for i in range(dim)
        ]
    return float(loss_dec), tuple(float(g) for g in grad_w_decs), float(grad_b_dec)


class CrimpStepperService:
    """Recipe-locked weighted ridge micro-batch accumulator and gradient stepper."""

    def __init__(
        self,
        profiles: dict[str, RecipeScaleProfile],
        initial_version: str | None = None,
        initial_state: CrimpModelState | None = None,
    ) -> None:
        if not profiles:
            raise ValueError("CrimpStepperService requires at least one RecipeScaleProfile")
        self._profiles = dict(profiles)
        version = initial_version or (initial_state.recipe_version if initial_state is not None else sorted(profiles)[0])
        if version not in self._profiles:
            raise KeyError(f"Unknown recipe_version: {version}")
        profile = self._profiles[version]
        self._state = initial_state or self._make_initial_state(profile)
        self._buffer = ShardStatistics.empty(version, len(profile.initial_weights))
        self._micro_batches_in_buffer = 0
        self._switch_events: list[GenerationSwitchEvent] = []

    def _make_initial_state(self, profile: RecipeScaleProfile, revision: int = 0) -> CrimpModelState:
        return CrimpModelState(profile.recipe_version, revision, profile.initial_weights, profile.initial_bias, 0, 0.0)

    def register_profile(self, profile: RecipeScaleProfile) -> None:
        self._profiles[profile.recipe_version] = profile

    @property
    def state(self) -> CrimpModelState:
        return self._state

    @property
    def buffer(self) -> ShardStatistics:
        return self._buffer

    @property
    def switch_events(self) -> tuple[GenerationSwitchEvent, ...]:
        return tuple(self._switch_events)

    def current_hyperparams(self) -> StepHyperParams:
        p = self._profiles[self._state.recipe_version]
        return StepHyperParams(p.recipe_version, p.learning_rate, p.ridge_lambda, p.max_grad_norm)

    def reset_state(self, new_state: CrimpModelState) -> None:
        if new_state.recipe_version not in self._profiles:
            raise KeyError(f"Unknown recipe_version: {new_state.recipe_version}")
        self._state = new_state
        self._buffer = ShardStatistics.empty(new_state.recipe_version, len(new_state.weights))
        self._micro_batches_in_buffer = 0

    def switch_recipe_version(self, target_version: str, reason: str = "recipe_generation_rollover") -> GenerationSwitchEvent:
        if target_version not in self._profiles:
            raise KeyError(f"Unknown recipe_version: {target_version}")
        event = GenerationSwitchEvent(
            self._state.recipe_version, target_version,
            self._buffer.sample_count, float(self._buffer.total_weight), reason,
        )
        self._switch_events.append(event)
        profile = self._profiles[target_version]
        self._state = self._make_initial_state(profile, revision=self._state.revision)
        self._buffer = ShardStatistics.empty(target_version, len(profile.initial_weights))
        self._micro_batches_in_buffer = 0
        return event

    def accumulate_shard(self, shard_stats: ShardStatistics, auto_switch_on_version_change: bool = True) -> bool:
        if shard_stats.sample_count == 0 or shard_stats.total_weight <= 0:
            return False
        switched = False
        if shard_stats.recipe_version != self._state.recipe_version:
            if not auto_switch_on_version_change:
                raise ValueError(f"Version lock violation: locked to {self._state.recipe_version}, got {shard_stats.recipe_version}")
            self.switch_recipe_version(shard_stats.recipe_version, reason="auto_reset_on_recipe_version_change")
            switched = True
        self._buffer = merge_shard_statistics(self._buffer, shard_stats)
        self._micro_batches_in_buffer += 1
        return switched

    def step(self) -> GradientStepResult:
        hp, before, stats, mb_count = self.current_hyperparams(), self._state, self._buffer, self._micro_batches_in_buffer
        events = tuple(self._switch_events)
        if stats.sample_count == 0 or stats.total_weight <= 0:
            self._buffer = ShardStatistics.empty(before.recipe_version, len(before.weights))
            self._micro_batches_in_buffer = 0
            zeros = (0.0,) * len(before.weights)
            return GradientStepResult(before.recipe_version, before, before, zeros, 0.0, zeros, 0.0, 0.0, False, 0.0, 0.0, 0, 0.0, 0, events)

        pre_loss, raw_gw, raw_gb = compute_exact_loss_and_gradient(before, stats, hp.ridge_lambda)
        grad_norm = math.sqrt(sum(g * g for g in raw_gw) + raw_gb * raw_gb)
        clipped = grad_norm > hp.max_grad_norm
        scale = (hp.max_grad_norm / grad_norm) if (clipped and grad_norm > 0.0) else 1.0
        applied_gw = tuple(g * scale for g in raw_gw)
        applied_gb = raw_gb * scale

        after = CrimpModelState(
            before.recipe_version, before.revision + 1,
            tuple(w - hp.learning_rate * g for w, g in zip(before.weights, applied_gw)),
            before.bias - hp.learning_rate * applied_gb,
            before.cumulative_samples + stats.sample_count,
            before.cumulative_weight + float(stats.total_weight),
        )
        post_loss, _, _ = compute_exact_loss_and_gradient(after, stats, hp.ridge_lambda)
        self._state = after
        self._buffer = ShardStatistics.empty(after.recipe_version, len(after.weights))
        self._micro_batches_in_buffer = 0
        return GradientStepResult(
            after.recipe_version, before, after, raw_gw, raw_gb, applied_gw, applied_gb,
            grad_norm, clipped, pre_loss, post_loss, stats.sample_count, float(stats.total_weight), mb_count, events,
        )
