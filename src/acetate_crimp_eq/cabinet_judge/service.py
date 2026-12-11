from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from acetate_crimp_eq.flake_ingest.contracts import SpindleReading

from .contracts import (
    CabinetJudgePolicy,
    FineDenierTailPolicy,
    JamDetectionPolicy,
    JudgeBatchOutcome,
    PhysicalLimits,
    SpindleVerdict,
)


def load_judge_policy(bounds_path: str | Path) -> CabinetJudgePolicy:
    raw = json.loads(Path(bounds_path).read_text(encoding="utf-8"))
    limits_map = {k: (float(p[0]), float(p[1])) for k, p in raw.get("physical_limits", {}).items()}
    jr, tr = raw.get("jam_detection", {}), raw.get("fine_denier_tail_policy", {})
    return CabinetJudgePolicy(
        physical_limits=PhysicalLimits(bounds=limits_map),
        jam_policy=JamDetectionPolicy(
            float(jr.get("pressure_spike_kpa", 390.0)), float(jr.get("tension_spike_cn", 58.0)),
            float(jr.get("residual_sigma_cap", 4.5)), float(jr.get("jam_weight_floor", 0.05)),
            float(jr.get("quarantine_pressure_kpa", 520.0)),
        ),
        tail_policy=FineDenierTailPolicy(
            float(tr.get("max_denier_per_filament", 2.1)), float(tr.get("min_crimp_freq_per_cm", 13.5)),
            float(tr.get("max_steam_temp_c", 138.0)), float(tr.get("max_back_pressure_kpa", 360.0)),
            float(tr.get("preserve_min_weight", 0.92)),
        ),
        sentinel_values=tuple(float(v) for v in raw.get("sentinel_values", (-999.0, -9999.0, 99999.0))),
    )


class CabinetJudgeService:
    """Evaluates stuffer-box jam spikes, physical limits, and fine-denier high-crimp tail preservation."""

    def __init__(self, policy: CabinetJudgePolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> CabinetJudgePolicy:
        return self._policy

    def update_policy(self, patch: dict[str, Any]) -> CabinetJudgePolicy:
        jam, tail = self._policy.jam_policy, self._policy.tail_policy
        limits = dict(self._policy.physical_limits.bounds)
        if "jam_detection" in patch:
            jp = patch["jam_detection"]
            jam = JamDetectionPolicy(
                float(jp.get("pressure_spike_kpa", jam.pressure_spike_kpa)),
                float(jp.get("tension_spike_cn", jam.tension_spike_cn)),
                float(jp.get("residual_sigma_cap", jam.residual_sigma_cap)),
                float(jp.get("jam_weight_floor", jam.jam_weight_floor)),
                float(jp.get("quarantine_pressure_kpa", jam.quarantine_pressure_kpa)),
            )
        if "fine_denier_tail_policy" in patch:
            tp = patch["fine_denier_tail_policy"]
            tail = FineDenierTailPolicy(
                float(tp.get("max_denier_per_filament", tail.max_denier_per_filament)),
                float(tp.get("min_crimp_freq_per_cm", tail.min_crimp_freq_per_cm)),
                float(tp.get("max_steam_temp_c", tail.max_steam_temp_c)),
                float(tp.get("max_back_pressure_kpa", tail.max_back_pressure_kpa)),
                float(tp.get("preserve_min_weight", tail.preserve_min_weight)),
            )
        for field_name, pair in patch.get("physical_limits", {}).items():
            limits[field_name] = (float(pair[0]), float(pair[1]))
        self._policy = CabinetJudgePolicy(PhysicalLimits(limits), jam, tail, self._policy.sentinel_values)
        return self._policy

    def _is_sentinel(self, value: float | None) -> bool:
        if value is None or not math.isfinite(value):
            return True
        return any(abs(value - s) <= 1e-9 for s in self._policy.sentinel_values)

    def _is_fine_denier_tail(self, reading: SpindleReading) -> bool:
        tp = self._policy.tail_policy
        denier, crimp = reading.denier_per_filament, reading.crimp_freq_per_cm
        if self._is_sentinel(denier) or self._is_sentinel(crimp):
            return False
        assert denier is not None and crimp is not None
        if denier > tp.max_denier_per_filament or crimp < tp.min_crimp_freq_per_cm:
            return False
        steam, press = reading.steam_chamber_temp_c, reading.stuffer_back_pressure_kpa
        if not self._is_sentinel(steam) and steam is not None and steam > tp.max_steam_temp_c:
            return False
        if not self._is_sentinel(press) and press is not None and press > tp.max_back_pressure_kpa:
            return False
        return True

    def judge_reading(self, reading: SpindleReading) -> SpindleVerdict:
        key = (reading.cabinet_id, reading.spindle_slot, reading.cycle_ts_ms, reading.sample_seq, reading.shard_id)
        if reading.is_padded or not reading.spindle_active:
            return SpindleVerdict(key, reading.shard_id, reading.cabinet_id, "quarantined", 0.0, False, "inactive_or_padded_slot")

        checks = (
            ("dope_viscosity_pa_s", reading.dope_viscosity_pa_s),
            ("stuffer_back_pressure_kpa", reading.stuffer_back_pressure_kpa),
            ("steam_chamber_temp_c", reading.steam_chamber_temp_c),
            ("draw_tension_cn", reading.draw_tension_cn),
            ("denier_per_filament", reading.denier_per_filament),
            ("crimp_freq_per_cm", reading.crimp_freq_per_cm),
            ("elasticity_target_pct", reading.elasticity_target_pct),
        )
        for field_name, val in checks:
            if not self._is_sentinel(val) and not self._policy.physical_limits.is_within(field_name, val):
                return SpindleVerdict(key, reading.shard_id, reading.cabinet_id, "quarantined", 0.0, False, f"physical_limit_breach:{field_name}")

        jam = self._policy.jam_policy
        pressure, tension = reading.stuffer_back_pressure_kpa, reading.draw_tension_cn
        if not self._is_sentinel(pressure) and pressure is not None and pressure >= jam.quarantine_pressure_kpa:
            return SpindleVerdict(key, reading.shard_id, reading.cabinet_id, "quarantined", 0.0, False, "severe_stuffer_box_jam")

        if self._is_fine_denier_tail(reading):
            w_mult = max(self._policy.tail_policy.preserve_min_weight, 1.0)
            return SpindleVerdict(key, reading.shard_id, reading.cabinet_id, "preserved_fine_tail", w_mult, True, "ultra_fine_denier_high_crimp_tail")

        p_exc = 0.0
        if not self._is_sentinel(pressure) and pressure is not None and pressure > jam.pressure_spike_kpa:
            p_exc = min(1.0, (pressure - jam.pressure_spike_kpa) / max(1.0, jam.quarantine_pressure_kpa - jam.pressure_spike_kpa))
        t_exc = 0.0
        if not self._is_sentinel(tension) and tension is not None and tension > jam.tension_spike_cn:
            t_exc = min(1.0, (tension - jam.tension_spike_cn) / max(1.0, jam.tension_spike_cn * 0.5))

        severity = max(p_exc, t_exc)
        if severity > 0.0:
            mult = max(jam.jam_weight_floor, round(1.0 - 0.85 * severity, 6))
            tag = "back_pressure_spike" if p_exc >= t_exc else "draw_tension_spike"
            return SpindleVerdict(key, reading.shard_id, reading.cabinet_id, "downweighted_jam", mult, False, tag)
        return SpindleVerdict(key, reading.shard_id, reading.cabinet_id, "normal", 1.0, False, "nominal_operating_band")

    def judge_batch(self, readings: Sequence[SpindleReading]) -> JudgeBatchOutcome:
        verdicts: list[SpindleVerdict] = []
        multipliers: dict[tuple[str, int, int, int, str], float] = {}
        normal_c = tail_c = jam_c = quar_c = 0
        shard_totals: dict[str, int] = {}
        shard_jams: dict[str, int] = {}
        for reading in readings:
            verdict = self.judge_reading(reading)
            verdicts.append(verdict)
            multipliers[verdict.canonical_key] = verdict.weight_multiplier
            shard_totals[reading.shard_id] = shard_totals.get(reading.shard_id, 0) + 1
            if verdict.status == "normal":
                normal_c += 1
            elif verdict.status == "preserved_fine_tail":
                tail_c += 1
            elif verdict.status == "downweighted_jam":
                jam_c += 1
                shard_jams[reading.shard_id] = shard_jams.get(reading.shard_id, 0) + 1
            else:
                quar_c += 1
                shard_jams[reading.shard_id] = shard_jams.get(reading.shard_id, 0) + 1
        flagged = tuple(sorted(sid for sid, tot in shard_totals.items() if tot > 0 and (shard_jams.get(sid, 0) / tot) >= 0.5))
        return JudgeBatchOutcome(tuple(verdicts), multipliers, normal_c, tail_c, jam_c, quar_c, flagged)
