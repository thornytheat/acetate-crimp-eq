from __future__ import annotations

import unittest

from acetate_crimp_eq.flake_ingest import (
    CycleWindow,
    FlakeIngestService,
    SpindleReading,
    canonical_key_of,
    compute_batch_fingerprint,
    parse_spindle_reading,
)


def _sample_reading(
    cabinet_id: str = "CAB-A1",
    spindle_slot: int = 1,
    cycle_ts_ms: int = 1000,
    sample_seq: int = 0,
    shard_id: str = "SH-A1",
    is_padded: bool = False,
    spindle_active: bool = True,
    base_weight: float = 1.0,
) -> SpindleReading:
    return SpindleReading(
        shard_id=shard_id,
        cabinet_id=cabinet_id,
        spindle_slot=spindle_slot,
        cycle_ts_ms=cycle_ts_ms,
        sample_seq=sample_seq,
        recipe_version="acet-v2.1",
        dope_viscosity_pa_s=52.4,
        stuffer_back_pressure_kpa=188.0,
        steam_chamber_temp_c=108.0,
        draw_tension_cn=14.1,
        denier_per_filament=3.0,
        crimp_freq_per_cm=11.5,
        elasticity_target_pct=49.2,
        base_weight=base_weight,
        is_padded=is_padded,
        spindle_active=spindle_active,
    )


class TestFlakeIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FlakeIngestService(default_recipe="acet-v2.1")

    def test_half_open_cycle_window_clipping(self) -> None:
        window = CycleWindow(window_id="win-100", start_ms=1000, end_ms=2000)
        readings = [
            _sample_reading(spindle_slot=1, cycle_ts_ms=999, sample_seq=1),
            _sample_reading(spindle_slot=2, cycle_ts_ms=1000, sample_seq=2),
            _sample_reading(spindle_slot=3, cycle_ts_ms=1999, sample_seq=3),
            _sample_reading(spindle_slot=4, cycle_ts_ms=2000, sample_seq=4),
            _sample_reading(spindle_slot=5, cycle_ts_ms=2500, sample_seq=5),
        ]
        outcome = self.svc.ingest(readings, window=window)
        self.assertEqual(len(outcome.accepted), 2)
        self.assertEqual([r.cycle_ts_ms for r in outcome.accepted], [1000, 1999])
        self.assertEqual(outcome.clipped_before_count, 1)
        self.assertEqual(outcome.clipped_after_count, 2)

    def test_late_grace_boundary_control(self) -> None:
        window = CycleWindow(window_id="win-grace", start_ms=1000, end_ms=2000, grace_late_ms=100)
        readings = [
            _sample_reading(spindle_slot=1, cycle_ts_ms=899, sample_seq=1),
            _sample_reading(spindle_slot=2, cycle_ts_ms=900, sample_seq=2),
            _sample_reading(spindle_slot=3, cycle_ts_ms=1200, sample_seq=3),
        ]
        strict_out = self.svc.ingest(readings, window=window, allow_late_grace=False)
        self.assertEqual(len(strict_out.accepted), 1)
        self.assertEqual(strict_out.late_grace_count, 0)

        grace_out = self.svc.ingest(readings, window=window, allow_late_grace=True)
        self.assertEqual(len(grace_out.accepted), 2)
        self.assertEqual(grace_out.late_grace_count, 1)

    def test_masks_empty_and_padded_spindle_slots(self) -> None:
        readings = [
            _sample_reading(spindle_slot=1, sample_seq=1),
            _sample_reading(spindle_slot=2, sample_seq=2, is_padded=True),
            _sample_reading(spindle_slot=3, sample_seq=3, spindle_active=False),
            _sample_reading(spindle_slot=-1, sample_seq=4),
            _sample_reading(spindle_slot=5, sample_seq=5, base_weight=0.0),
            _sample_reading(cabinet_id="", spindle_slot=6, sample_seq=6),
        ]
        outcome = self.svc.ingest(readings)
        self.assertEqual(len(outcome.accepted), 1)
        self.assertEqual(outcome.masked_padding_count, 5)
        self.assertEqual(outcome.accepted[0].spindle_slot, 1)

    def test_deduplicates_identical_canonical_keys(self) -> None:
        r1 = _sample_reading(cabinet_id="CAB-B1", spindle_slot=4, cycle_ts_ms=1500, sample_seq=9)
        r2 = _sample_reading(cabinet_id="CAB-B1", spindle_slot=4, cycle_ts_ms=1500, sample_seq=9)
        r3 = _sample_reading(cabinet_id="CAB-A1", spindle_slot=2, cycle_ts_ms=1500, sample_seq=1)
        outcome = self.svc.ingest([r1, r2, r3])
        self.assertEqual(len(outcome.accepted), 2)
        self.assertEqual(outcome.duplicate_key_count, 1)
        self.assertLess(canonical_key_of(outcome.accepted[0]), canonical_key_of(outcome.accepted[1]))

    def test_fingerprint_is_order_invariant(self) -> None:
        items = [
            _sample_reading(cabinet_id="CAB-C1", spindle_slot=3, sample_seq=3),
            _sample_reading(cabinet_id="CAB-A1", spindle_slot=1, sample_seq=1),
            _sample_reading(cabinet_id="CAB-B1", spindle_slot=2, sample_seq=2),
        ]
        fp_a = compute_batch_fingerprint(items)
        fp_b = compute_batch_fingerprint(list(reversed(items)))
        self.assertEqual(fp_a, fp_b)

    def test_partition_micro_batches_pads_trailing_slice_cleanly(self) -> None:
        items = [_sample_reading(spindle_slot=i, sample_seq=i) for i in range(1, 6)]
        slices = self.svc.partition_micro_batches(items, batch_size=3, pad_to_multiple=True)
        self.assertEqual(len(slices), 2)
        self.assertEqual(slices[0].active_mask, (True, True, True))
        self.assertEqual(slices[1].active_mask, (True, True, False))
        self.assertTrue(slices[1].readings[-1].is_padded)

    def test_split_by_cabinet_shards_and_dict_parsing(self) -> None:
        raw_dicts = [
            _sample_reading(cabinet_id="CAB-B2", shard_id="SH-B2", spindle_slot=2, sample_seq=2).to_payload(),
            _sample_reading(cabinet_id="CAB-A1", shard_id="SH-A1", spindle_slot=1, sample_seq=1).to_payload(),
        ]
        parsed = [parse_spindle_reading(d) for d in raw_dicts]
        shards = self.svc.split_by_cabinet_shards(parsed)
        self.assertEqual([s.shard_id for s in shards], ["SH-A1", "SH-B2"])
        self.assertEqual(len(shards[0].readings), 1)


if __name__ == "__main__":
    unittest.main()
