from __future__ import annotations

import math
from pathlib import Path
import unittest

from acetate_crimp_eq.crimp_stepper import (
    CrimpModelState,
    CrimpStepperService,
    compute_exact_loss_and_gradient,
)
from acetate_crimp_eq.dope_scaler import ScaledSpindleVector, load_recipe_profiles
from acetate_crimp_eq.stuffer_merge import StufferMergeService

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _svec(
    slot: int,
    feats: tuple[float, ...],
    target: float,
    weight: float = 1.0,
    recipe: str = "acet-v2.1",
) -> ScaledSpindleVector:
    return ScaledSpindleVector(
        canonical_key=("CAB-A1", slot, 1000 + slot, slot, "SH-A1"),
        shard_id="SH-A1",
        cabinet_id="CAB-A1",
        spindle_slot=slot,
        cycle_ts_ms=1000 + slot,
        recipe_version=recipe,
        normalized_features=feats,
        target_elasticity=target,
        effective_weight=weight,
        channel_valid_mask=(True,) * len(feats),
        missing_channel_count=0,
        zero_var_channels=(),
        accepted=True,
    )


class TestCrimpStepper(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = load_recipe_profiles(_CONFIG_DIR / "crimper_spec.json")
        self.merger = StufferMergeService()

    def test_exact_gradient_matches_manual_per_sample_formula(self) -> None:
        vectors = [
            _svec(1, (0.5, -0.3, 0.2, 0.8, -0.4, 1.1), 52.4, weight=1.2),
            _svec(2, (-0.7, 0.9, -0.5, 0.1, 0.6, -0.2), 46.8, weight=0.8),
            _svec(3, (0.2, 0.1, 0.4, -0.6, 0.3, 0.5), 50.1, weight=1.5),
        ]
        stats = self.merger.reduce_vectors(vectors, recipe_version="acet-v2.1")
        prof = self.profiles["acet-v2.1"]
        state = CrimpModelState(
            recipe_version="acet-v2.1",
            revision=0,
            weights=prof.initial_weights,
            bias=prof.initial_bias,
            cumulative_samples=0,
            cumulative_weight=0.0,
        )
        loss, grad_w, grad_b = compute_exact_loss_and_gradient(state, stats, prof.ridge_lambda)

        w_tot = sum(v.effective_weight for v in vectors)
        exp_gb = sum(
            v.effective_weight * (state.predict(v.normalized_features) - v.target_elasticity)
            for v in vectors
        ) / w_tot
        exp_gw = []
        for idx in range(6):
            g_i = (
                sum(
                    v.effective_weight
                    * (state.predict(v.normalized_features) - v.target_elasticity)
                    * v.normalized_features[idx]
                    for v in vectors
                )
                / w_tot
                + prof.ridge_lambda * state.weights[idx]
            )
            exp_gw.append(g_i)
        exp_loss = (
            sum(
                v.effective_weight * (state.predict(v.normalized_features) - v.target_elasticity) ** 2
                for v in vectors
            )
            / (2.0 * w_tot)
            + 0.5 * prof.ridge_lambda * sum(w * w for w in state.weights)
        )

        self.assertAlmostEqual(loss, exp_loss, places=12)
        self.assertAlmostEqual(grad_b, exp_gb, places=12)
        for a, b in zip(grad_w, exp_gw):
            self.assertAlmostEqual(a, b, places=12)

    def test_micro_batch_accumulation_equals_single_full_batch_step(self) -> None:
        vectors = [
            _svec(i, (0.1 * i, -0.05 * i, 0.2, -0.1 * i, 0.08 * i, 0.15 * i), 49.0 + 0.4 * i, weight=1.0 + 0.1 * i)
            for i in range(1, 9)
        ]
        full_stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        full_stepper.accumulate_shard(self.merger.reduce_vectors(vectors, recipe_version="acet-v2.1"))
        res_full = full_stepper.step()

        mb_stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        for i in range(0, len(vectors), 2):
            mb_stepper.accumulate_shard(self.merger.reduce_vectors(vectors[i : i + 2], recipe_version="acet-v2.1"))
        res_mb = mb_stepper.step()

        self.assertEqual(res_mb.micro_batches_accumulated, 4)
        self.assertAlmostEqual(res_full.after_state.bias, res_mb.after_state.bias, places=12)
        for wf, wm in zip(res_full.after_state.weights, res_mb.after_state.weights):
            self.assertAlmostEqual(wf, wm, places=12)

    def test_recipe_version_switch_auto_resets_buffer_without_mixing(self) -> None:
        stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        v1_stats = self.merger.reduce_vectors([_svec(1, (0.5,) * 6, 51.0, recipe="acet-v2.1")], recipe_version="acet-v2.1")
        v2_stats = self.merger.reduce_vectors([_svec(2, (-0.3,) * 6, 54.0, recipe="acet-v2.2")], recipe_version="acet-v2.2")

        switched_first = stepper.accumulate_shard(v1_stats)
        self.assertFalse(switched_first)
        self.assertEqual(stepper.buffer.sample_count, 1)

        switched_second = stepper.accumulate_shard(v2_stats, auto_switch_on_version_change=True)
        self.assertTrue(switched_second)
        self.assertEqual(stepper.state.recipe_version, "acet-v2.2")
        self.assertEqual(stepper.buffer.sample_count, 1)
        self.assertEqual(len(stepper.switch_events), 1)
        self.assertEqual(stepper.switch_events[0].discarded_buffer_samples, 1)

        res = stepper.step()
        self.assertEqual(res.batch_samples, 1)
        self.assertEqual(res.recipe_version, "acet-v2.2")

    def test_strict_version_lock_rejects_mismatched_recipe_when_auto_switch_disabled(self) -> None:
        stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        v2_stats = self.merger.reduce_vectors([_svec(1, (0.2,) * 6, 53.0, recipe="acet-v2.2")], recipe_version="acet-v2.2")
        with self.assertRaises(ValueError):
            stepper.accumulate_shard(v2_stats, auto_switch_on_version_change=False)

    def test_gradient_clipping_caps_applied_norm_to_max_grad_norm(self) -> None:
        stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        extreme_vec = _svec(1, (4.0, 4.0, -4.0, 4.0, -4.0, 4.0), 95.0, weight=1.0)
        stepper.accumulate_shard(self.merger.reduce_vectors([extreme_vec], recipe_version="acet-v2.1"))
        res = stepper.step()
        self.assertTrue(res.clipped)
        applied_norm = math.sqrt(sum(g * g for g in res.applied_grad_weights) + res.applied_grad_bias ** 2)
        self.assertAlmostEqual(applied_norm, self.profiles["acet-v2.1"].max_grad_norm, places=9)

    def test_step_decreases_objective_on_well_conditioned_batch(self) -> None:
        stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        vectors = [
            _svec(i, (0.2 * (i - 3), -0.1 * i, 0.05 * i, 0.15, -0.2, 0.3), 51.0 + 0.5 * i)
            for i in range(1, 7)
        ]
        stepper.accumulate_shard(self.merger.reduce_vectors(vectors, recipe_version="acet-v2.1"))
        res = stepper.step()
        self.assertLess(res.post_step_loss, res.pre_step_loss)
        self.assertEqual(res.after_state.revision, 1)

    def test_empty_buffer_step_is_no_op(self) -> None:
        stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        res = stepper.step()
        self.assertEqual(res.batch_samples, 0)
        self.assertEqual(res.after_state, res.before_state)


if __name__ == "__main__":
    unittest.main()
