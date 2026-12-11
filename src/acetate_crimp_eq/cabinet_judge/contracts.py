from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PhysicalLimits:
    bounds: dict[str, tuple[float, float]]

    def is_within(self, field_name: str, value: float | None) -> bool:
        if value is None:
            return True
        pair = self.bounds.get(field_name)
        if pair is None:
            return True
        low, high = pair
        return low <= value <= high


@dataclass(frozen=True)
class JamDetectionPolicy:
    pressure_spike_kpa: float = 390.0
    tension_spike_cn: float = 58.0
    residual_sigma_cap: float = 4.5
    jam_weight_floor: float = 0.05
    quarantine_pressure_kpa: float = 520.0

    def __post_init__(self) -> None:
        if self.quarantine_pressure_kpa <= self.pressure_spike_kpa:
            raise ValueError("quarantine_pressure_kpa must exceed pressure_spike_kpa")
        if not (0.0 <= self.jam_weight_floor <= 1.0):
            raise ValueError("jam_weight_floor must lie in [0, 1]")


@dataclass(frozen=True)
class FineDenierTailPolicy:
    max_denier_per_filament: float = 2.1
    min_crimp_freq_per_cm: float = 13.5
    max_steam_temp_c: float = 138.0
    max_back_pressure_kpa: float = 360.0
    preserve_min_weight: float = 0.92


@dataclass(frozen=True)
class CabinetJudgePolicy:
    physical_limits: PhysicalLimits
    jam_policy: JamDetectionPolicy
    tail_policy: FineDenierTailPolicy
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 99999.0)


@dataclass(frozen=True)
class SpindleVerdict:
    canonical_key: tuple[str, int, int, int, str]
    shard_id: str
    cabinet_id: str
    status: str
    weight_multiplier: float
    is_fine_denier_tail: bool
    reason: str = ""


@dataclass(frozen=True)
class JudgeBatchOutcome:
    verdicts: tuple[SpindleVerdict, ...]
    weight_multipliers: dict[tuple[str, int, int, int, str], float]
    normal_count: int
    preserved_tail_count: int
    downweighted_jam_count: int
    quarantined_count: int
    flagged_shards: tuple[str, ...] = field(default_factory=tuple)
