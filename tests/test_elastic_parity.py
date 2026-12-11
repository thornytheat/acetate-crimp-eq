from __future__ import annotations

from pathlib import Path
import unittest

from acetate_crimp_eq.cabinet_judge import CabinetJudgeService, load_judge_policy
from acetate_crimp_eq.crimp_stepper import CrimpStepperService
from acetate_crimp_eq.dope_scaler import DopeScalerService, load_recipe_profiles, load_sentinel_policy
from acetate_crimp_eq.elastic_parity import ElasticParityService, generate_synthetic_spindle_batch
from acetate_crimp_eq.flake_ingest import FlakeIngestService
from acetate_crimp_eq.stuffer_merge import StufferMergeService

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


class TestElasticParity(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = load_recipe_profiles(_CONFIG_DIR / "crimper_spec.json")
        self.ingest = FlakeIngestService(default_recipe="acet-v2.1")
        self.judge = CabinetJudgeService(load_judge_policy(_CONFIG_DIR / "tow_bounds.json"))
        self.scaler = DopeScalerService(self.profiles, sentinel_policy=load_sentinel_policy(_CONFIG_DIR / "tow_bounds.json"))
        self.merger = StufferMergeService()
        self.parity = ElasticParityService(
            ingest=self.ingest,
            judge=self.judge,
            scaler=self.scaler,
            merger=self.merger,
            profiles=self.profiles,
        )

    def test_five_state_equivalence_passes_within_1e12(self) -> None:
        batch = generate_synthetic_spindle_batch(32, recipe_version="acet-v2.1", seed=1412, include_tail=True, include_jam=True)
        report = self.parity.verify_five_state_equivalence(
            batch, recipe_version="acet-v2.1", micro_batch_size=5, tolerance=1e-12
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_identical)
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertLessEqual(report.max_bias_delta, 1e-12)
        self.assertLessEqual(report.max_grad_delta, 1e-12)
        self.assertLessEqual(report.max_loss_delta, 1e-12)
        self.assertEqual(len(report.modes), 5)

    def test_five_state_equivalence_holds_on_second_recipe_version(self) -> None:
        batch = generate_synthetic_spindle_batch(24, recipe_version="acet-v2.2", seed=88, include_tail=True, include_jam=False)
        report = self.parity.verify_five_state_equivalence(
            batch, recipe_version="acet-v2.2", micro_batch_size=4, tolerance=1e-12
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.recipe_version, "acet-v2.2")

    def test_pre_post_residual_reconciliation_matches_step_objectives(self) -> None:
        batch = generate_synthetic_spindle_batch(28, recipe_version="acet-v2.1", seed=303)
        ing = self.ingest.ingest(batch)
        jdg = self.judge.judge_batch(ing.accepted)
        scl = self.scaler.scale_batch(ing.accepted, jdg.weight_multipliers)
        stats = self.merger.reduce_vectors(scl.vectors, recipe_version="acet-v2.1")

        stepper = CrimpStepperService(self.profiles, initial_version="acet-v2.1")
        stepper.accumulate_shard(stats)
        step_res = stepper.step()

        rec = self.parity.reconcile_step_residuals(
            step_res, scl.vectors, ridge_lambda=self.profiles["acet-v2.1"].ridge_lambda
        )
        self.assertTrue(rec.reconciled)
        self.assertTrue(rec.loss_decreased)
        self.assertLessEqual(rec.step_objective_delta_err, 1e-9)
        self.assertLessEqual(rec.post_weighted_rmse, rec.pre_weighted_rmse + 1e-9)

    def test_benchmark_reports_throughput_p95_and_peak_kb(self) -> None:
        rep = self.parity.run_parity_benchmark(spindles=120, batch_size=12, rounds=3)
        self.assertTrue(rep.five_state_passed)
        self.assertGreater(rep.throughput_spindles_per_sec, 0.0)
        self.assertGreater(rep.p95_ms, 0.0)
        self.assertGreater(rep.peak_kb, 0.0)
        self.assertLessEqual(rep.max_weight_delta, 1e-12)

    def test_synthetic_generator_contains_tail_and_jam_regimes(self) -> None:
        batch = generate_synthetic_spindle_batch(60, include_tail=True, include_jam=True)
        outcome = self.judge.judge_batch(batch)
        self.assertGreater(outcome.preserved_tail_count, 0)
        self.assertGreater(outcome.downweighted_jam_count + outcome.quarantined_count, 0)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.parity.run_parity_benchmark(spindles=0, batch_size=8, rounds=2)


if __name__ == "__main__":
    unittest.main()
