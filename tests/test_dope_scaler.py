from __future__ import annotations

import math
from pathlib import Path
import unittest

from acetate_crimp_eq.dope_scaler import (
    DopeScalerService,
    RecipeScaleProfile,
    SentinelPolicy,
    load_recipe_profiles,
    load_sentinel_policy,
    safe_extreme_standardize,
)
from acetate_crimp_eq.flake_ingest import SpindleReading

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _make_reading(
    recipe_version: str = "acet-v2.1",
    visc: float | None = 52.0,
    press: float | None = 185.0,
    steam: float | None = 108.5,
    tension: float | None = 14.2,
    denier: float | None = 3.0,
    crimp: float | None = 11.4,
    target: float | None = 50.0,
    is_padded: bool = False,
) -> SpindleReading:
    return SpindleReading(
        shard_id="SH-A1",
        cabinet_id="CAB-A1",
        spindle_slot=1,
        cycle_ts_ms=1000,
        sample_seq=1,
        recipe_version=recipe_version,
        dope_viscosity_pa_s=visc,
        stuffer_back_pressure_kpa=press,
        steam_chamber_temp_c=steam,
        draw_tension_cn=tension,
        denier_per_filament=denier,
        crimp_freq_per_cm=crimp,
        elasticity_target_pct=target,
        base_weight=1.0,
        is_padded=is_padded,
        spindle_active=not is_padded,
    )


class TestDopeScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = load_recipe_profiles(_CONFIG_DIR / "crimper_spec.json")
        self.policy = load_sentinel_policy(_CONFIG_DIR / "tow_bounds.json")
        self.scaler = DopeScalerService(self.profiles, sentinel_policy=self.policy)

    def test_versioned_profiles_produce_distinct_normalized_features(self) -> None:
        r_v1 = _make_reading(recipe_version="acet-v2.1", visc=58.0, crimp=14.2)
        r_v2 = _make_reading(recipe_version="acet-v2.2", visc=58.0, crimp=14.2)
        v1, _, _, _ = self.scaler.scale_reading(r_v1)
        v2, _, _, _ = self.scaler.scale_reading(r_v2)
        self.assertTrue(v1.accepted and v2.accepted)
        self.assertGreater(v1.normalized_features[0], 0.5)
        self.assertAlmostEqual(v2.normalized_features[0], 0.0, places=9)
        self.assertAlmostEqual(v2.normalized_features[5], 0.0, places=9)

    def test_sentinel_values_isolated_and_weight_decayed(self) -> None:
        reading = _make_reading(visc=-999.0, steam=float("nan"), target=51.0)
        vec, s_hits, _, _ = self.scaler.scale_reading(reading)
        self.assertTrue(vec.accepted)
        self.assertEqual(s_hits, 2)
        self.assertEqual(vec.missing_channel_count, 2)
        self.assertEqual(vec.normalized_features[0], 0.0)
        self.assertEqual(vec.normalized_features[2], 0.0)
        self.assertFalse(vec.channel_valid_mask[0])
        self.assertFalse(vec.channel_valid_mask[2])
        expected_w = self.policy.missing_channel_penalty ** 2
        self.assertAlmostEqual(vec.effective_weight, expected_w, places=9)

    def test_excessive_missing_channels_or_invalid_target_rejected(self) -> None:
        too_many = _make_reading(visc=-999.0, press=-9999.0, steam=None)
        vec_a, _, _, _ = self.scaler.scale_reading(too_many)
        self.assertFalse(vec_a.accepted)
        self.assertEqual(vec_a.rejection_reason, "too_many_missing_channels")

        bad_target = _make_reading(target=-999.0)
        vec_b, _, _, _ = self.scaler.scale_reading(bad_target)
        self.assertFalse(vec_b.accepted)
        self.assertEqual(vec_b.rejection_reason, "invalid_target_elasticity")

    def test_extreme_scale_1e120_and_1e_neg120_stable(self) -> None:
        z_hi, zero_hi, ext_hi = safe_extreme_standardize(3.0e120, 1.0e120, 2.0e120)
        self.assertFalse(zero_hi)
        self.assertTrue(ext_hi)
        self.assertTrue(math.isfinite(z_hi))
        self.assertAlmostEqual(z_hi, 1.0, places=12)

        z_lo, zero_lo, ext_lo = safe_extreme_standardize(5.0e-120, 2.0e-120, 1.5e-120)
        self.assertFalse(zero_lo)
        self.assertTrue(ext_lo)
        self.assertTrue(math.isfinite(z_lo))
        self.assertAlmostEqual(z_lo, 2.0, places=12)

    def test_zero_variance_channel_protection(self) -> None:
        custom = RecipeScaleProfile(
            recipe_version="acet-zero-var",
            label="Zero Spread Channel Test",
            centers=(50.0, 180.0, 108.0, 14.0, 3.0, 11.0),
            scales=(0.0, 20.0, 0.0, 2.5, 0.5, 1.5),
            learning_rate=0.1,
            ridge_lambda=0.05,
            max_grad_norm=3.0,
            initial_weights=(0.1,) * 6,
            initial_bias=48.0,
        )
        self.scaler.register_profile(custom)
        reading = _make_reading(recipe_version="acet-zero-var", visc=75.0, steam=115.0)
        vec, _, z_hits, _ = self.scaler.scale_reading(reading)
        self.assertTrue(vec.accepted)
        self.assertEqual(z_hits, 2)
        self.assertEqual(vec.zero_var_channels, (0, 2))
        self.assertEqual(vec.normalized_features[0], 0.0)
        self.assertEqual(vec.normalized_features[2], 0.0)

    def test_padded_slot_never_scales_to_active_vector(self) -> None:
        padded = _make_reading(is_padded=True)
        vec, _, _, _ = self.scaler.scale_reading(padded)
        self.assertFalse(vec.accepted)
        self.assertEqual(vec.effective_weight, 0.0)
        self.assertEqual(vec.rejection_reason, "masked_slot")

    def test_scale_batch_tracks_extreme_and_sentinel_counters(self) -> None:
        ext_prof = RecipeScaleProfile(
            recipe_version="acet-ext",
            label="Extreme Scale Profile",
            centers=(1e120, 1e-120, 108.5, 14.2, 3.0, 11.4),
            scales=(1e120, 1e-120, 4.5, 2.8, 0.65, 1.8),
            learning_rate=0.1,
            ridge_lambda=0.04,
            max_grad_norm=3.0,
            initial_weights=(0.1,) * 6,
            initial_bias=50.0,
        )
        self.scaler.register_profile(ext_prof)
        batch = [
            _make_reading(recipe_version="acet-ext", visc=2.5e120, press=3.0e-120),
            _make_reading(recipe_version="acet-v2.1", visc=-999.0),
        ]
        report = self.scaler.scale_batch(batch)
        self.assertEqual(report.accepted_count, 2)
        self.assertEqual(report.extreme_scale_events, 2)
        self.assertEqual(report.sentinel_intercepts, 1)
        self.assertEqual(report.versions_seen, ("acet-ext", "acet-v2.1"))


if __name__ == "__main__":
    unittest.main()
