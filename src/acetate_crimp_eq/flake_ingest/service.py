from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from .contracts import CabinetShard, CycleWindow, IngestOutcome, MicroBatchSlice, SpindleReading


def canonical_key_of(reading: SpindleReading) -> tuple[str, int, int, int, str]:
    return (reading.cabinet_id, reading.spindle_slot, reading.cycle_ts_ms, reading.sample_seq, reading.shard_id)


def _optional_float(raw: Any) -> float | None:
    if raw is None or raw == "" or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def parse_spindle_reading(payload: dict[str, Any], default_recipe: str = "acet-v2.1") -> SpindleReading:
    base_weight_raw = _optional_float(payload.get("base_weight", 1.0))
    return SpindleReading(
        shard_id=str(payload.get("shard_id") or payload.get("cabinet_id") or "SH-DEFAULT").strip(),
        cabinet_id=str(payload.get("cabinet_id") or "").strip(),
        spindle_slot=int(payload.get("spindle_slot", -1)),
        cycle_ts_ms=int(payload.get("cycle_ts_ms", 0)),
        sample_seq=int(payload.get("sample_seq", 0)),
        recipe_version=str(payload.get("recipe_version") or default_recipe).strip(),
        dope_viscosity_pa_s=_optional_float(payload.get("dope_viscosity_pa_s")),
        stuffer_back_pressure_kpa=_optional_float(payload.get("stuffer_back_pressure_kpa")),
        steam_chamber_temp_c=_optional_float(payload.get("steam_chamber_temp_c")),
        draw_tension_cn=_optional_float(payload.get("draw_tension_cn")),
        denier_per_filament=_optional_float(payload.get("denier_per_filament")),
        crimp_freq_per_cm=_optional_float(payload.get("crimp_freq_per_cm")),
        elasticity_target_pct=_optional_float(payload.get("elasticity_target_pct")),
        base_weight=0.0 if base_weight_raw is None else base_weight_raw,
        is_padded=bool(payload.get("is_padded", False)),
        spindle_active=bool(payload.get("spindle_active", True)),
    )


def _format_num(val: float | None) -> str:
    if val is None:
        return "null"
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    return f"{val:.12g}"


def compute_batch_fingerprint(readings: Sequence[SpindleReading]) -> str:
    rows = [
        [
            item.shard_id, item.cabinet_id, item.spindle_slot, item.cycle_ts_ms, item.sample_seq,
            item.recipe_version, [_format_num(v) for v in item.feature_tuple()],
            _format_num(item.elasticity_target_pct), _format_num(item.base_weight),
        ]
        for item in sorted(readings, key=canonical_key_of)
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


class FlakeIngestService:
    """Ingests cellulose diacetate crimper spindle batches with strict window clipping and slot masking."""

    def __init__(self, default_recipe: str = "acet-v2.1") -> None:
        self._default_recipe = default_recipe

    def is_slot_masked(self, reading: SpindleReading) -> bool:
        if reading.is_padded or not reading.spindle_active or not reading.cabinet_id or reading.spindle_slot < 0:
            return True
        return not math.isfinite(reading.base_weight) or reading.base_weight <= 0.0

    def ingest(
        self,
        raw_items: Iterable[SpindleReading | dict[str, Any]],
        window: CycleWindow | None = None,
        allow_late_grace: bool = False,
    ) -> IngestOutcome:
        accepted_list: list[SpindleReading] = []
        seen_keys: set[tuple[str, int, int, int, str]] = set()
        masked_padding = clipped_before = clipped_after = late_grace = duplicate_keys = 0
        reasons: dict[str, int] = {}

        def _bump(tag: str) -> None:
            reasons[tag] = reasons.get(tag, 0) + 1

        for raw in raw_items:
            reading = raw if isinstance(raw, SpindleReading) else parse_spindle_reading(raw, self._default_recipe)
            if self.is_slot_masked(reading):
                masked_padding += 1
                _bump("masked_empty_or_padded_slot")
                continue

            if window is not None:
                bucket = window.classify_timestamp(reading.cycle_ts_ms)
                if bucket == "before_window":
                    clipped_before += 1
                    _bump("clipped_before_window")
                    continue
                if bucket == "at_or_after_end":
                    clipped_after += 1
                    _bump("clipped_at_or_after_window_end")
                    continue
                if bucket == "late_grace":
                    if not allow_late_grace:
                        clipped_before += 1
                        _bump("clipped_late_outside_strict_window")
                        continue
                    late_grace += 1

            key = canonical_key_of(reading)
            if key in seen_keys:
                duplicate_keys += 1
                _bump("duplicate_canonical_key")
                continue
            seen_keys.add(key)
            accepted_list.append(reading)

        accepted_list.sort(key=canonical_key_of)
        accepted_tuple = tuple(accepted_list)
        return IngestOutcome(
            window_id=window.window_id if window is not None else "unbounded",
            accepted=accepted_tuple,
            masked_padding_count=masked_padding,
            clipped_before_count=clipped_before,
            clipped_after_count=clipped_after,
            late_grace_count=late_grace,
            duplicate_key_count=duplicate_keys,
            canonical_digest=compute_batch_fingerprint(accepted_tuple),
            dropped_reasons=reasons,
        )

    def partition_micro_batches(
        self, readings: Sequence[SpindleReading], batch_size: int, pad_to_multiple: bool = False
    ) -> list[MicroBatchSlice]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        ordered = sorted(readings, key=canonical_key_of)
        if not ordered:
            return []
        slices: list[MicroBatchSlice] = []
        total_slices = (len(ordered) + batch_size - 1) // batch_size
        for idx in range(total_slices):
            chunk = list(ordered[idx * batch_size : (idx + 1) * batch_size])
            mask = [not self.is_slot_masked(item) for item in chunk]
            if pad_to_multiple and len(chunk) < batch_size:
                tpl = chunk[-1]
                for pad_idx in range(batch_size - len(chunk)):
                    chunk.append(SpindleReading(
                        tpl.shard_id, tpl.cabinet_id, -1 - pad_idx, tpl.cycle_ts_ms, tpl.sample_seq,
                        tpl.recipe_version, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False,
                    ))
                    mask.append(False)
            slices.append(MicroBatchSlice(idx, total_slices, tuple(chunk), tuple(mask)))
        return slices

    def split_by_cabinet_shards(self, readings: Sequence[SpindleReading]) -> list[CabinetShard]:
        grouped: dict[tuple[str, str], list[SpindleReading]] = {}
        for item in sorted(readings, key=canonical_key_of):
            if not self.is_slot_masked(item):
                grouped.setdefault((item.shard_id, item.cabinet_id), []).append(item)
        return [
            CabinetShard(shard_id=sid, cabinet_id=cid, readings=tuple(grouped[(sid, cid)]))
            for sid, cid in sorted(grouped)
        ]
