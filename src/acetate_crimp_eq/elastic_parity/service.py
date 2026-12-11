from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from acetate_crimp_eq.cabinet_judge.service import CabinetJudgeService
from acetate_crimp_eq.crimp_stepper.contracts import CrimpModelState, GradientStepResult
from acetate_crimp_eq.crimp_stepper.service import CrimpStepperService
from acetate_crimp_eq.dope_scaler.contracts import RecipeScaleProfile, ScaledSpindleVector
from acetate_crimp_eq.dope_scaler.service import DopeScalerService
from acetate_crimp_eq.flake_ingest.contracts import CycleWindow, SpindleReading
from acetate_crimp_eq.flake_ingest.service import FlakeIngestService
from acetate_crimp_eq.stuffer_merge.service import StufferMergeService

from .contracts import FiveStateParityReport, ParityBenchmarkReport, ResidualReconciliation, StateExecutionRecord


def generate_synthetic_spindle_batch(
    spindle_count: int,
    recipe_version: str = "acet-v2.1",
    seed: int = 1412,
    start_ts_ms: int = 1_700_000_000_000,
    include_tail: bool = True,
    include_jam: bool = False,
) -> list[SpindleReading]:
    rng = random.Random(seed)
    cabinets = ("CAB-A1", "CAB-A2", "CAB-B1", "CAB-B2")
    readings: list[SpindleReading] = []
    for idx in range(spindle_count):
        cab = cabinets[idx % len(cabinets)]
        is_tail = include_tail and (idx % 13 == 0)
        is_jam = include_jam and (idx % 19 == 7)
        if is_tail:
            visc, press, steam = 55.0 + rng.uniform(-2.5, 2.5), 215.0 + rng.uniform(-12.0, 12.0), 112.0 + rng.uniform(-2.0, 2.0)
            tension, denier, crimp = 12.2 + rng.uniform(-1.0, 1.0), 1.65 + rng.uniform(-0.15, 0.25), 15.6 + rng.uniform(-0.8, 1.4)
        elif is_jam:
            visc, press, steam = 54.0 + rng.uniform(-2.0, 2.0), 435.0 + rng.uniform(0.0, 45.0), 110.0 + rng.uniform(-2.0, 2.0)
            tension, denier, crimp = 62.0 + rng.uniform(0.0, 6.0), 3.0 + rng.uniform(-0.2, 0.2), 10.5 + rng.uniform(-0.5, 0.5)
        else:
            visc, press, steam = 52.0 + rng.uniform(-5.5, 5.5), 185.0 + rng.uniform(-18.0, 18.0), 108.5 + rng.uniform(-3.0, 3.0)
            tension, denier, crimp = 14.2 + rng.uniform(-2.2, 2.2), 3.0 + rng.uniform(-0.45, 0.45), 11.4 + rng.uniform(-1.4, 1.4)

        elasticity = (
            48.5 + 0.35 * ((visc - 52.0) / 6.5) + 0.55 * ((press - 185.0) / 24.0) - 0.28 * ((steam - 108.5) / 4.5)
            + 0.42 * ((tension - 14.2) / 2.8) - 0.48 * ((denier - 3.0) / 0.65) + 0.72 * ((crimp - 11.4) / 1.8)
            + rng.uniform(-0.35, 0.35)
        )
        readings.append(SpindleReading(
            f"SH-{cab}-W01", cab, (idx // len(cabinets)) + 1, start_ts_ms + idx * 250, idx, recipe_version,
            round(visc, 4), round(press, 4), round(steam, 4), round(tension, 4), round(denier, 4), round(crimp, 4),
            round(max(20.0, min(95.0, elasticity)), 4), round(rng.uniform(0.85, 1.25), 4), False, True,
        ))
    return readings


class ElasticParityService:
    """Reconciles pre/post elasticity residuals, five-state equivalence, and O(N) latency/memory budgets."""

    def __init__(
        self, ingest: FlakeIngestService, judge: CabinetJudgeService, scaler: DopeScalerService,
        merger: StufferMergeService, profiles: dict[str, RecipeScaleProfile],
    ) -> None:
        self._ingest, self._judge, self._scaler, self._merger = ingest, judge, scaler, merger
        self._profiles = dict(profiles)

    def _direct_metrics(self, state: CrimpModelState, vectors: Sequence[ScaledSpindleVector], ridge_lambda: float) -> tuple[int, float, float, float, float]:
        valid = [v for v in vectors if v.accepted and v.effective_weight > 0.0]
        if not valid:
            return 0, 0.0, 0.0, 0.0, 0.0
        w_sum = w_se = w_ae = 0.0
        for vec in valid:
            err = state.predict(vec.normalized_features) - vec.target_elasticity
            w_sum += vec.effective_weight
            w_se += vec.effective_weight * err * err
            w_ae += vec.effective_weight * abs(err)
        obj = (w_se / (2.0 * w_sum)) + 0.5 * ridge_lambda * sum(w * w for w in state.weights)
        return len(valid), w_sum, math.sqrt(w_se / w_sum), w_ae / w_sum, obj

    def reconcile_step_residuals(
        self, step_result: GradientStepResult, vectors: Sequence[ScaledSpindleVector], ridge_lambda: float, tol: float = 1e-8
    ) -> ResidualReconciliation:
        n_pre, w_pre, pre_rmse, pre_mae, pre_obj = self._direct_metrics(step_result.before_state, vectors, ridge_lambda)
        _, _, post_rmse, post_mae, post_obj = self._direct_metrics(step_result.after_state, vectors, ridge_lambda)
        max_err = max(abs(pre_obj - step_result.pre_step_loss), abs(post_obj - step_result.post_step_loss))
        return ResidualReconciliation(
            n_pre, w_pre, pre_rmse, post_rmse, pre_mae, post_mae, pre_obj, post_obj,
            max_err, post_obj <= pre_obj + tol, (max_err <= tol) and (n_pre == step_result.batch_samples),
        )

    def _run_topology(
        self, mode_name: str, readings: Sequence[SpindleReading], recipe_version: str,
        initial_state: CrimpModelState | None, batch_size: int | None, pad_micro_batch: bool, by_cabinet_shards: bool,
    ) -> StateExecutionRecord:
        stepper = CrimpStepperService(self._profiles, initial_version=recipe_version, initial_state=initial_state)
        ingested = self._ingest.ingest(readings)
        judged = self._judge.judge_batch(ingested.accepted)
        scaled = self._scaler.scale_batch(ingested.accepted, judged.weight_multipliers)

        if by_cabinet_shards:
            shard_stats = []
            for shard in self._ingest.split_by_cabinet_shards(ingested.accepted):
                sh_j = self._judge.judge_batch(shard.readings)
                sh_s = self._scaler.scale_batch(shard.readings, sh_j.weight_multipliers)
                shard_stats.append(self._merger.reduce_vectors(sh_s.vectors, recipe_version=recipe_version))
            snapshot = self._merger.merge_many(shard_stats, recipe_version=recipe_version)
            stepper.accumulate_shard(snapshot.statistics)
            digest = snapshot.canonical_digest
        elif batch_size is not None:
            for slc in self._ingest.partition_micro_batches(ingested.accepted, batch_size=batch_size, pad_to_multiple=pad_micro_batch):
                sl_j = self._judge.judge_batch(slc.readings)
                sl_s = self._scaler.scale_batch(slc.readings, sl_j.weight_multipliers)
                stepper.accumulate_shard(self._merger.reduce_vectors(sl_s.vectors, recipe_version=recipe_version))
            digest = self._merger.statistics_digest(stepper.buffer)
        else:
            st = self._merger.reduce_vectors(scaled.vectors, recipe_version=recipe_version)
            stepper.accumulate_shard(st)
            digest = self._merger.statistics_digest(st)

        res = stepper.step()
        return StateExecutionRecord(
            mode_name, res.after_state.weights, res.after_state.bias, res.raw_grad_weights,
            res.raw_grad_bias, res.pre_step_loss, res.post_step_loss, res.batch_samples, digest,
        )

    def verify_five_state_equivalence(
        self, readings: Sequence[SpindleReading], recipe_version: str = "acet-v2.1",
        micro_batch_size: int = 4, shuffle_seed: int = 2026, tolerance: float = 1e-12,
        initial_state: CrimpModelState | None = None,
    ) -> FiveStateParityReport:
        shuffled = list(readings)
        random.Random(shuffle_seed).shuffle(shuffled)
        modes = (
            self._run_topology("single_stream", readings, recipe_version, initial_state, 1, False, False),
            self._run_topology("micro_batch", readings, recipe_version, initial_state, micro_batch_size, True, False),
            self._run_topology("full_batch", readings, recipe_version, initial_state, None, False, False),
            self._run_topology("shuffled_order", shuffled, recipe_version, initial_state, micro_batch_size, False, False),
            self._run_topology("cabinet_shards", shuffled, recipe_version, initial_state, None, False, True),
        )
        ref = modes[0]
        max_w = max_b = max_g = max_l = 0.0
        for rec in modes[1:]:
            max_w = max(max_w, *(abs(rw - w) for rw, w in zip(ref.weights, rec.weights)))
            max_b = max(max_b, abs(ref.bias - rec.bias))
            max_g = max(max_g, abs(ref.raw_grad_bias - rec.raw_grad_bias), *(abs(rg - g) for rg, g in zip(ref.raw_grad_weights, rec.raw_grad_weights)))
            max_l = max(max_l, abs(ref.pre_step_loss - rec.pre_step_loss), abs(ref.post_step_loss - rec.post_step_loss))
        all_digests = len({m.stats_digest for m in modes}) == 1
        passed = max(max_w, max_b, max_g, max_l) <= tolerance and all_digests
        return FiveStateParityReport(recipe_version, ref.sample_count, tolerance, passed, max_w, max_b, max_g, max_l, all_digests, modes)

    def run_parity_benchmark(
        self, spindles: int = 400, batch_size: int = 16, rounds: int = 5, recipe_version: str = "acet-v2.1"
    ) -> ParityBenchmarkReport:
        if spindles <= 0 or batch_size <= 0 or rounds <= 0:
            raise ValueError("spindles, batch_size, and rounds must be positive")
        sample_batch = generate_synthetic_spindle_batch(spindles, recipe_version, seed=1412, include_tail=True, include_jam=True)
        window = CycleWindow("bench-win", 1_700_000_000_000, 1_700_000_000_000 + spindles * 500 + 1000)

        tracemalloc.start()
        latencies_ms: list[float] = []
        t0 = time.perf_counter()
        for _ in range(rounds):
            r0 = time.perf_counter()
            ing = self._ingest.ingest(sample_batch, window=window)
            jdg = self._judge.judge_batch(ing.accepted)
            stepper = CrimpStepperService(self._profiles, initial_version=recipe_version)
            for slc in self._ingest.partition_micro_batches(ing.accepted, batch_size=batch_size, pad_to_multiple=True):
                scl = self._scaler.scale_batch(slc.readings, jdg.weight_multipliers)
                stepper.accumulate_shard(self._merger.reduce_vectors(scl.vectors, recipe_version=recipe_version))
            stepper.step()
            latencies_ms.append((time.perf_counter() - r0) * 1000.0)
        total_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        parity = self.verify_five_state_equivalence(sample_batch[: min(spindles, 80)], recipe_version, min(batch_size, 8))
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, max(0, int(math.ceil(0.95 * len(latencies_ms))) - 1))
        throughput = (spindles * rounds) / max(1e-6, total_ms / 1000.0)
        return ParityBenchmarkReport(
            spindles, batch_size, rounds, round(total_ms, 3), round(throughput, 2),
            round(latencies_ms[p95_idx], 3), round(peak_bytes / 1024.0, 2), parity.passed, parity.max_weight_delta,
        )
