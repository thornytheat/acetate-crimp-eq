from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CANONICAL_FEATURE_ORDER: tuple[str, ...] = (
    "dope_viscosity_pa_s", "stuffer_back_pressure_kpa", "steam_chamber_temp_c",
    "draw_tension_cn", "denier_per_filament", "crimp_freq_per_cm",
)


@dataclass(frozen=True)
class CycleWindow:
    window_id: str
    start_ms: int
    end_ms: int
    grace_late_ms: int = 0

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"CycleWindow end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})")
        if self.grace_late_ms < 0:
            raise ValueError("grace_late_ms cannot be negative")

    def classify_timestamp(self, ts_ms: int) -> str:
        if ts_ms < self.start_ms:
            if self.grace_late_ms > 0 and ts_ms >= self.start_ms - self.grace_late_ms:
                return "late_grace"
            return "before_window"
        if ts_ms >= self.end_ms:
            return "at_or_after_end"
        return "in_window"


@dataclass(frozen=True)
class SpindleReading:
    shard_id: str
    cabinet_id: str
    spindle_slot: int
    cycle_ts_ms: int
    sample_seq: int
    recipe_version: str
    dope_viscosity_pa_s: float | None
    stuffer_back_pressure_kpa: float | None
    steam_chamber_temp_c: float | None
    draw_tension_cn: float | None
    denier_per_filament: float | None
    crimp_freq_per_cm: float | None
    elasticity_target_pct: float | None
    base_weight: float = 1.0
    is_padded: bool = False
    spindle_active: bool = True

    def feature_tuple(self) -> tuple[float | None, ...]:
        return (
            self.dope_viscosity_pa_s, self.stuffer_back_pressure_kpa, self.steam_chamber_temp_c,
            self.draw_tension_cn, self.denier_per_filament, self.crimp_freq_per_cm,
        )

    def feature_dict(self) -> dict[str, float | None]:
        return dict(zip(CANONICAL_FEATURE_ORDER, self.feature_tuple()))

    def to_payload(self) -> dict[str, Any]:
        out = {
            "shard_id": self.shard_id, "cabinet_id": self.cabinet_id, "spindle_slot": self.spindle_slot,
            "cycle_ts_ms": self.cycle_ts_ms, "sample_seq": self.sample_seq,
            "recipe_version": self.recipe_version, "elasticity_target_pct": self.elasticity_target_pct,
            "base_weight": self.base_weight, "is_padded": self.is_padded, "spindle_active": self.spindle_active,
        }
        out.update(self.feature_dict())
        return out


@dataclass(frozen=True)
class MicroBatchSlice:
    slice_index: int
    total_slices: int
    readings: tuple[SpindleReading, ...]
    active_mask: tuple[bool, ...]


@dataclass(frozen=True)
class CabinetShard:
    shard_id: str
    cabinet_id: str
    readings: tuple[SpindleReading, ...]


@dataclass(frozen=True)
class IngestOutcome:
    window_id: str
    accepted: tuple[SpindleReading, ...]
    masked_padding_count: int
    clipped_before_count: int
    clipped_after_count: int
    late_grace_count: int
    duplicate_key_count: int
    canonical_digest: str
    dropped_reasons: dict[str, int] = field(default_factory=dict)
