from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
from typing import Sequence

from acetate_crimp_eq.dope_scaler.contracts import ScaledSpindleVector

from .contracts import CenteredMoments, ShardStatistics, StufferMergeSnapshot

_DECIMAL_PREC = 50


def _to_dec(value: float | int | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else (Decimal.from_float(value) if isinstance(value, float) else Decimal(value))


def _rebase_statistics(
    stats: ShardStatistics,
    target_key: tuple[str, int, int, int, str],
    target_x: tuple[Decimal, ...],
    target_y: Decimal,
) -> ShardStatistics:
    if stats.sample_count == 0 or stats.anchor_key == target_key:
        return stats
    dim = stats.feature_dim
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        w = stats.total_weight
        sx = [stats.anchor_x[i] - target_x[i] for i in range(dim)]
        sy = stats.anchor_y - target_y
        new_dx = tuple(stats.sum_w_dx[i] + w * sx[i] for i in range(dim))
        new_dy = stats.sum_w_dy + w * sy
        new_dxdx = tuple(
            tuple(
                stats.sum_w_dxdx[i][j] + sx[i] * stats.sum_w_dx[j] + sx[j] * stats.sum_w_dx[i] + w * sx[i] * sx[j]
                for j in range(dim)
            )
            for i in range(dim)
        )
        new_dxdy = tuple(
            stats.sum_w_dxdy[i] + sx[i] * stats.sum_w_dy + sy * stats.sum_w_dx[i] + w * sx[i] * sy
            for i in range(dim)
        )
        new_dydy = stats.sum_w_dydy + Decimal(2) * sy * stats.sum_w_dy + w * sy * sy
    return ShardStatistics(
        stats.recipe_version, dim, stats.sample_count, w, target_key, target_x, target_y,
        new_dx, new_dxdx, new_dy, new_dxdy, new_dydy, stats.shard_ids,
    )


def merge_shard_statistics(left: ShardStatistics, right: ShardStatistics) -> ShardStatistics:
    if left.recipe_version != right.recipe_version:
        raise ValueError(f"Cannot merge shards across different recipe versions: {left.recipe_version} vs {right.recipe_version}")
    if left.feature_dim != right.feature_dim:
        raise ValueError(f"Feature dimension mismatch: {left.feature_dim} vs {right.feature_dim}")
    if left.sample_count == 0:
        return right
    if right.sample_count == 0:
        return left

    assert left.anchor_key is not None and right.anchor_key is not None
    tgt_key, tgt_x, tgt_y = (
        (left.anchor_key, left.anchor_x, left.anchor_y)
        if left.anchor_key <= right.anchor_key
        else (right.anchor_key, right.anchor_x, right.anchor_y)
    )
    a = _rebase_statistics(left, tgt_key, tgt_x, tgt_y)
    b = _rebase_statistics(right, tgt_key, tgt_x, tgt_y)
    dim = left.feature_dim
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        total_w = a.total_weight + b.total_weight
        sum_dx = tuple(a.sum_w_dx[i] + b.sum_w_dx[i] for i in range(dim))
        sum_dxdx = tuple(tuple(a.sum_w_dxdx[i][j] + b.sum_w_dxdx[i][j] for j in range(dim)) for i in range(dim))
        sum_dy = a.sum_w_dy + b.sum_w_dy
        sum_dxdy = tuple(a.sum_w_dxdy[i] + b.sum_w_dxdy[i] for i in range(dim))
        sum_dydy = a.sum_w_dydy + b.sum_w_dydy
    return ShardStatistics(
        left.recipe_version, dim, a.sample_count + b.sample_count, total_w, tgt_key, tgt_x, tgt_y,
        sum_dx, sum_dxdx, sum_dy, sum_dxdy, sum_dydy, tuple(sorted(set(a.shard_ids) | set(b.shard_ids))),
    )


def extract_centered_moments(stats: ShardStatistics) -> CenteredMoments:
    dim = stats.feature_dim
    if stats.sample_count == 0 or stats.total_weight <= 0:
        return CenteredMoments(0, 0.0, (0.0,) * dim, (0.0,) * dim, 0.0, 0.0)
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        w = stats.total_weight
        mean_dx = [stats.sum_w_dx[i] / w for i in range(dim)]
        mean_x = tuple(float(stats.anchor_x[i] + mean_dx[i]) for i in range(dim))
        var_x = tuple(max(0.0, float(stats.sum_w_dxdx[i][i] / w - mean_dx[i] * mean_dx[i])) for i in range(dim))
        mean_dy = stats.sum_w_dy / w
        mean_y = float(stats.anchor_y + mean_dy)
        var_y = max(0.0, float(stats.sum_w_dydy / w - mean_dy * mean_dy))
    return CenteredMoments(stats.sample_count, float(w), mean_x, var_x, mean_y, var_y)


def reduce_large_offset_series(values: Sequence[float], weights: Sequence[float] | None = None) -> tuple[float, float]:
    """Compute weighted mean and variance accurately on large-offset series such as 1e9 + delta."""
    if not values:
        return 0.0, 0.0
    w_seq = weights if weights is not None else [1.0] * len(values)
    if len(w_seq) != len(values):
        raise ValueError("values and weights must have identical length")
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        anchor = _to_dec(values[0])
        w_sum = s_d = s_d2 = Decimal(0)
        for val, wt in zip(values, w_seq):
            dw = _to_dec(wt)
            if dw <= 0:
                continue
            diff = _to_dec(val) - anchor
            w_sum += dw
            s_d += dw * diff
            s_d2 += dw * diff * diff
        if w_sum <= 0:
            return 0.0, 0.0
        mean_diff = s_d / w_sum
        return float(anchor + mean_diff), max(0.0, float(s_d2 / w_sum - mean_diff * mean_diff))


class StufferMergeService:
    """Deterministic shifted-anchor high-precision sufficient-statistics reducer for crimper shards."""

    def reduce_vectors(
        self, vectors: Sequence[ScaledSpindleVector], recipe_version: str | None = None, feature_dim: int = 6
    ) -> ShardStatistics:
        valid = sorted((v for v in vectors if v.accepted and v.effective_weight > 0.0), key=lambda x: x.canonical_key)
        if not valid:
            return ShardStatistics.empty(recipe_version or "acet-v2.1", feature_dim)
        target_version = recipe_version or valid[0].recipe_version
        for item in valid:
            if item.recipe_version != target_version:
                raise ValueError(f"Mixed recipe_version in single reduction: {item.recipe_version} != {target_version}")
        dim = len(valid[0].normalized_features)
        first = valid[0]
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            anchor_x = tuple(_to_dec(v) for v in first.normalized_features)
            anchor_y = _to_dec(first.target_elasticity)
            w_tot = sum_dy = sum_dydy = Decimal(0)
            sum_dx = [Decimal(0)] * dim
            sum_dxdx = [[Decimal(0)] * dim for _ in range(dim)]
            sum_dxdy = [Decimal(0)] * dim
            shards: set[str] = set()
            for vec in valid:
                w = _to_dec(vec.effective_weight)
                dx = [_to_dec(vec.normalized_features[i]) - anchor_x[i] for i in range(dim)]
                dy = _to_dec(vec.target_elasticity) - anchor_y
                w_tot += w
                sum_dy += w * dy
                sum_dydy += w * dy * dy
                for i in range(dim):
                    w_dxi = w * dx[i]
                    sum_dx[i] += w_dxi
                    sum_dxdy[i] += w_dxi * dy
                    for j in range(dim):
                        sum_dxdx[i][j] += w_dxi * dx[j]
                shards.add(vec.shard_id)
        return ShardStatistics(
            target_version, dim, len(valid), w_tot, first.canonical_key, anchor_x, anchor_y,
            tuple(sum_dx), tuple(tuple(r) for r in sum_dxdx), sum_dy, tuple(sum_dxdy), sum_dydy, tuple(sorted(shards)),
        )

    def merge_many(
        self, parts: Sequence[ShardStatistics], recipe_version: str | None = None, feature_dim: int = 6
    ) -> StufferMergeSnapshot:
        non_empty = [p for p in parts if p.sample_count > 0]
        if not non_empty:
            empty = ShardStatistics.empty(recipe_version or "acet-v2.1", feature_dim)
            return StufferMergeSnapshot(empty, extract_centered_moments(empty), 0, self.statistics_digest(empty))
        ordered = sorted(non_empty, key=lambda s: s.anchor_key or ("", -1, -1, -1, ""))
        acc = ordered[0]
        for nxt in ordered[1:]:
            acc = merge_shard_statistics(acc, nxt)
        return StufferMergeSnapshot(acc, extract_centered_moments(acc), len(acc.shard_ids), self.statistics_digest(acc))

    def statistics_digest(self, stats: ShardStatistics) -> str:
        with localcontext() as ctx:
            ctx.prec = 30
            canonical = {
                "v": stats.recipe_version, "n": stats.sample_count, "w": f"{stats.total_weight:.18g}",
                "ax": [f"{v:.18g}" for v in stats.anchor_x], "ay": f"{stats.anchor_y:.18g}",
                "dx": [f"{v:.18g}" for v in stats.sum_w_dx], "dy": f"{stats.sum_w_dy:.18g}",
                "dxdy": [f"{v:.18g}" for v in stats.sum_w_dxdy], "dydy": f"{stats.sum_w_dydy:.18g}",
            }
        return hashlib.sha256(json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()
