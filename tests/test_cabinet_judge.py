from __future__ import annotations

from pathlib import Path
import unittest

from acetate_crimp_eq.cabinet_judge import CabinetJudgeService, load_judge_policy
from acetate_crimp_eq.flake_ingest import SpindleReading

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _spindle(
    shard_id: str = "SH-A1",
    slot: int = 1,
    visc: float = 52.0,
    press: float = 185.0,
    steam: float = 108.5,
    tension: float = 14.2,
    denier: float = 3.0,
    crimp: float = 11.4,
    target: float = 49.0,
) -> SpindleReading:
    return SpindleReading(
        shard_id=shard_id,
        cabinet_id="CAB-A1",
        spindle_slot=slot,
        cycle_ts_ms=1000 + slot,
        sample_seq=slot,
        recipe_version="acet-v2.1",
        dope_viscosity_pa_s=visc,
        stuffer_back_pressure_kpa=press,
        steam_chamber_temp_c=steam,
        draw_tension_cn=tension,
        denier_per_filament=denier,
        crimp_freq_per_cm=crimp,
        elasticity_target_pct=target,
        base_weight=1.0,
        is_padded=False,
        spindle_active=True,
    )


class TestCabinetJudge(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_judge_policy(_CONFIG_DIR / "tow_bounds.json")
        self.judge = CabinetJudgeService(self.policy)

    def test_nominal_operating_spindle_receives_unit_weight(self) -> None:
        verdict = self.judge.judge_reading(_spindle())
        self.assertEqual(verdict.status, "normal")
        self.assertEqual(verdict.weight_multiplier, 1.0)
        self.assertFalse(verdict.is_fine_denier_tail)

    def test_moderate_back_pressure_spike_is_downweighted(self) -> None:
        verdict = self.judge.judge_reading(_spindle(press=455.0))
        self.assertEqual(verdict.status, "downweighted_jam")
        self.assertLess(verdict.weight_multiplier, 0.7)
        self.assertGreaterEqual(verdict.weight_multiplier, self.policy.jam_policy.jam_weight_floor)
        self.assertEqual(verdict.reason, "back_pressure_spike")

    def test_severe_stuffer_box_jam_is_quarantined(self) -> None:
        verdict = self.judge.judge_reading(_spindle(press=560.0))
        self.assertEqual(verdict.status, "quarantined")
        self.assertEqual(verdict.weight_multiplier, 0.0)
        self.assertEqual(verdict.reason, "severe_stuffer_box_jam")

    def test_physical_bound_violation_quarantined(self) -> None:
        verdict = self.judge.judge_reading(_spindle(denier=0.2))
        self.assertEqual(verdict.status, "quarantined")
        self.assertEqual(verdict.weight_multiplier, 0.0)
        self.assertIn("denier_per_filament", verdict.reason)

    def test_preserves_ultra_fine_denier_high_crimp_long_tail(self) -> None:
        tail = _spindle(denier=1.55, crimp=17.2, press=255.0, steam=118.0, target=68.5)
        verdict = self.judge.judge_reading(tail)
        self.assertEqual(verdict.status, "preserved_fine_tail")
        self.assertTrue(verdict.is_fine_denier_tail)
        self.assertGreaterEqual(verdict.weight_multiplier, 1.0)

    def test_batch_flags_majority_jammed_shard_while_preserving_clean_shard(self) -> None:
        batch = [
            _spindle(shard_id="SH-JAM", slot=1, press=460.0),
            _spindle(shard_id="SH-JAM", slot=2, press=540.0),
            _spindle(shard_id="SH-JAM", slot=3, press=190.0),
            _spindle(shard_id="SH-OK", slot=4, denier=1.7, crimp=15.8, press=230.0),
            _spindle(shard_id="SH-OK", slot=5, press=188.0),
        ]
        outcome = self.judge.judge_batch(batch)
        self.assertEqual(outcome.flagged_shards, ("SH-JAM",))
        self.assertEqual(outcome.preserved_tail_count, 1)
        self.assertEqual(outcome.downweighted_jam_count, 1)
        self.assertEqual(outcome.quarantined_count, 1)
        self.assertEqual(outcome.normal_count, 2)

    def test_dynamic_policy_update_modifies_jam_threshold(self) -> None:
        self.judge.update_policy({"jam_detection": {"pressure_spike_kpa": 310.0}})
        verdict = self.judge.judge_reading(_spindle(press=340.0))
        self.assertEqual(verdict.status, "downweighted_jam")


if __name__ == "__main__":
    unittest.main()
