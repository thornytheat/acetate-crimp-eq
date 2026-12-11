from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
import json
import math
from pathlib import Path
from typing import Any, Sequence

from acetate_crimp_eq.flake_ingest.contracts import CANONICAL_FEATURE_ORDER, SpindleReading

from .contracts import RecipeScaleProfile, ScaleBatchReport, ScaledSpindleVector, SentinelPolicy

_EXTREME_HIGH_THRESHOLD = 1e60
_EXTREME_LOW_THRESHOLD = 1e-60
_ZERO_SCALE_FLOOR = 1e-305


def load_recipe_profiles(config_path: str | Path) -> dict[str, RecipeScaleProfile]:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    names = tuple(raw.get("feature_names") or CANONICAL_FEATURE_ORDER)
    profiles: dict[str, RecipeScaleProfile] = {}
    for version, entry in raw.get("versions", {}).items():
        profiles[version] = RecipeScaleProfile(
            recipe_version=version,
            label=str(entry.get("label", version)),
            centers=tuple(float(entry["center"][n]) for n in names),
            scales=tuple(float(entry["scale"][n]) for n in names),
            learning_rate=float(entry["learning_rate"]),
            ridge_lambda=float(entry["ridge_lambda"]),
            max_grad_norm=float(entry["max_grad_norm"]),
            initial_weights=tuple(float(v) for v in entry["initial_weights"]),
            initial_bias=float(entry["initial_bias"]),
        )
    return profiles


def load_sentinel_policy(bounds_path: str | Path) -> SentinelPolicy:
    raw = json.loads(Path(bounds_path).read_text(encoding="utf-8"))
    return SentinelPolicy(
        sentinel_values=tuple(float(v) for v in raw.get("sentinel_values", (-999.0, -9999.0, 99999.0))),
        missing_channel_penalty=float(raw.get("missing_channel_penalty", 0.75)),
        max_missing_channels=int(raw.get("max_missing_channels", 2)),
    )


def safe_extreme_standardize(
    value: float, center: float, scale: float, clip_z: float = 12.0
) -> tuple[float, bool, bool]:
    """Scale (value - center) / scale safely across 1e120 / 1e-120 ranges and zero-variance channels."""
    abs_scale = abs(scale)
    if not math.isfinite(scale) or abs_scale <= _ZERO_SCALE_FLOOR:
        return 0.0, True, False

    extreme = (
        abs(value) >= _EXTREME_HIGH_THRESHOLD or abs(center) >= _EXTREME_HIGH_THRESHOLD
        or abs_scale >= _EXTREME_HIGH_THRESHOLD or (0.0 < abs_scale <= _EXTREME_LOW_THRESHOLD)
        or (0.0 < abs(value) <= _EXTREME_LOW_THRESHOLD)
    )
    if extreme:
        with localcontext() as ctx:
            ctx.prec = 60
            try:
                z_dec = (Decimal(str(value)) - Decimal(str(center))) / Decimal(str(scale))
                if z_dec > Decimal(str(clip_z)):
                    return clip_z, False, True
                if z_dec < Decimal(str(-clip_z)):
                    return -clip_z, False, True
                z_float = float(z_dec)
                return (z_float if math.isfinite(z_float) else (clip_z if z_dec > 0 else -clip_z)), False, True
            except (InvalidOperation, ZeroDivisionError):
                return 0.0, True, True

    z = (value - center) / scale
    if not math.isfinite(z):
        return 0.0, True, False
    return max(-clip_z, min(clip_z, z)), False, False


class DopeScalerService:
    """Versioned feature scaler for cellulose diacetate spinning dope and crimper metrics."""

    def __init__(
        self,
        profiles: dict[str, RecipeScaleProfile],
        sentinel_policy: SentinelPolicy | None = None,
        clip_z: float = 12.0,
    ) -> None:
        if not profiles:
            raise ValueError("DopeScalerService requires at least one RecipeScaleProfile")
        self._profiles = dict(profiles)
        self._policy = sentinel_policy or SentinelPolicy()
        self._clip_z = float(clip_z)

    def register_profile(self, profile: RecipeScaleProfile) -> None:
        self._profiles[profile.recipe_version] = profile

    def get_profile(self, recipe_version: str) -> RecipeScaleProfile:
        if recipe_version not in self._profiles:
            raise KeyError(f"Unknown recipe_version: {recipe_version}")
        return self._profiles[recipe_version]

    def list_versions(self) -> tuple[str, ...]:
        return tuple(sorted(self._profiles))

    def is_sentinel_or_invalid(self, value: float | None) -> bool:
        if value is None or not math.isfinite(value):
            return True
        return any(abs(value - s) <= self._policy.sentinel_abs_tol for s in self._policy.sentinel_values)

    def _rejected(self, r: SpindleReading, key: tuple[str, int, int, int, str], dim: int, reason: str,
                  norms: tuple[float, ...] | None = None, mask: tuple[bool, ...] | None = None,
                  missing: int | None = None, zero_vars: tuple[int, ...] = ()) -> ScaledSpindleVector:
        return ScaledSpindleVector(
            key, r.shard_id, r.cabinet_id, r.spindle_slot, r.cycle_ts_ms, r.recipe_version,
            norms if norms is not None else (0.0,) * dim,
            float(r.elasticity_target_pct or 0.0) if reason == "too_many_missing_channels" else 0.0,
            0.0, mask if mask is not None else (False,) * dim,
            dim if missing is None else missing, zero_vars, False, reason,
        )

    def scale_reading(self, reading: SpindleReading, weight_multiplier: float = 1.0) -> tuple[ScaledSpindleVector, int, int, int]:
        key = (reading.cabinet_id, reading.spindle_slot, reading.cycle_ts_ms, reading.sample_seq, reading.shard_id)
        if reading.is_padded or not reading.spindle_active or reading.base_weight <= 0.0:
            return self._rejected(reading, key, len(CANONICAL_FEATURE_ORDER), "masked_slot"), 0, 0, 0

        profile = self.get_profile(reading.recipe_version)
        dim = len(profile.centers)
        if self.is_sentinel_or_invalid(reading.elasticity_target_pct):
            return self._rejected(reading, key, dim, "invalid_target_elasticity"), 1, 0, 0

        norm_values: list[float] = []
        valid_mask: list[bool] = []
        zero_var_indices: list[int] = []
        sentinel_hits = extreme_hits = 0

        for idx, raw_val in enumerate(reading.feature_tuple()):
            if self.is_sentinel_or_invalid(raw_val):
                sentinel_hits += 1
                valid_mask.append(False)
                norm_values.append(0.0)
                continue
            assert raw_val is not None
            z_val, was_zero, was_ext = safe_extreme_standardize(
                raw_val, profile.centers[idx], profile.scales[idx], clip_z=self._clip_z
            )
            if was_zero:
                zero_var_indices.append(idx)
            if was_ext:
                extreme_hits += 1
            valid_mask.append(True)
            norm_values.append(z_val)

        missing_count = valid_mask.count(False)
        if missing_count > self._policy.max_missing_channels:
            vec = self._rejected(
                reading, key, dim, "too_many_missing_channels",
                tuple(norm_values), tuple(valid_mask), missing_count, tuple(zero_var_indices),
            )
            return vec, sentinel_hits, len(zero_var_indices), extreme_hits

        eff_weight = max(0.0, float(reading.base_weight) * float(weight_multiplier) * (self._policy.missing_channel_penalty ** missing_count))
        accepted = eff_weight > 0.0
        vec = ScaledSpindleVector(
            key, reading.shard_id, reading.cabinet_id, reading.spindle_slot, reading.cycle_ts_ms,
            reading.recipe_version, tuple(norm_values), float(reading.elasticity_target_pct or 0.0),
            eff_weight, tuple(valid_mask), missing_count, tuple(zero_var_indices),
            accepted, "" if accepted else "zero_effective_weight",
        )
        return vec, sentinel_hits, len(zero_var_indices), extreme_hits

    def scale_batch(
        self, readings: Sequence[SpindleReading], weight_multipliers: dict[tuple[str, int, int, int, str], float] | None = None
    ) -> ScaleBatchReport:
        vectors: list[ScaledSpindleVector] = []
        accepted = rejected = sentinels = zero_vars = extremes = 0
        versions: set[str] = set()
        mults = weight_multipliers or {}
        for reading in readings:
            key = (reading.cabinet_id, reading.spindle_slot, reading.cycle_ts_ms, reading.sample_seq, reading.shard_id)
            vec, s_hit, z_hit, e_hit = self.scale_reading(reading, weight_multiplier=mults.get(key, 1.0))
            vectors.append(vec)
            sentinels += s_hit
            zero_vars += z_hit
            extremes += e_hit
            if vec.accepted:
                accepted += 1
                versions.add(vec.recipe_version)
            else:
                rejected += 1
        return ScaleBatchReport(tuple(vectors), accepted, rejected, sentinels, zero_vars, extremes, tuple(sorted(versions)))

    def build_custom_profile_from_dict(self, payload: dict[str, Any]) -> RecipeScaleProfile:
        return RecipeScaleProfile(
            recipe_version=str(payload["recipe_version"]),
            label=str(payload.get("label", payload["recipe_version"])),
            centers=tuple(float(payload["center"][n]) for n in CANONICAL_FEATURE_ORDER),
            scales=tuple(float(payload["scale"][n]) for n in CANONICAL_FEATURE_ORDER),
            learning_rate=float(payload.get("learning_rate", 0.10)),
            ridge_lambda=float(payload.get("ridge_lambda", 0.04)),
            max_grad_norm=float(payload.get("max_grad_norm", 3.5)),
            initial_weights=tuple(float(v) for v in payload["initial_weights"]),
            initial_bias=float(payload.get("initial_bias", 48.0)),
        )
