from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

from acetate_crimp_eq.cabinet_judge.service import CabinetJudgeService, load_judge_policy
from acetate_crimp_eq.crimp_stepper.contracts import CrimpModelState
from acetate_crimp_eq.crimp_stepper.service import CrimpStepperService
from acetate_crimp_eq.dope_scaler.service import DopeScalerService, load_recipe_profiles, load_sentinel_policy
from acetate_crimp_eq.elastic_parity.service import ElasticParityService, generate_synthetic_spindle_batch
from acetate_crimp_eq.flake_ingest.contracts import CycleWindow, SpindleReading
from acetate_crimp_eq.flake_ingest.service import FlakeIngestService
from acetate_crimp_eq.stuffer_merge.contracts import ShardStatistics
from acetate_crimp_eq.stuffer_merge.service import StufferMergeService, reduce_large_offset_series
from acetate_crimp_eq.tow_registry.contracts import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
    RetractionRecord,
)
from acetate_crimp_eq.tow_registry.service import TowRegistryService


def default_config_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parents[2], here.parents[1], Path.cwd()):
        candidate = parent / "config"
        if (candidate / "crimper_spec.json").is_file() and (candidate / "tow_bounds.json").is_file():
            return candidate
    raise FileNotFoundError("Could not locate config/crimper_spec.json and config/tow_bounds.json")


class AcetateCrimpPipeline:
    """End-to-end orchestrator for cellulose diacetate tow crimping micro-batch alignment and audit."""

    def __init__(self, db_path: str | Path = ":memory:", config_dir: str | Path | None = None) -> None:
        cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        self._spec_path, self._bounds_path = cfg_dir / "crimper_spec.json", cfg_dir / "tow_bounds.json"
        self._profiles = load_recipe_profiles(self._spec_path)
        self._sentinel_policy = load_sentinel_policy(self._bounds_path)
        self._judge_policy = load_judge_policy(self._bounds_path)
        raw_spec = json.loads(self._spec_path.read_text(encoding="utf-8"))
        self._default_version = str(raw_spec.get("default_version", sorted(self._profiles)[0]))

        self.ingest = FlakeIngestService(default_recipe=self._default_version)
        self.judge = CabinetJudgeService(self._judge_policy)
        self.scaler = DopeScalerService(self._profiles, sentinel_policy=self._sentinel_policy)
        self.merger = StufferMergeService()
        self.registry = TowRegistryService(db_path=db_path)
        self.parity = ElasticParityService(self.ingest, self.judge, self.scaler, self.merger, self._profiles)
        self._seed_registry()

    def _baseline_state(self, version: str) -> CrimpModelState:
        p = self.scaler.get_profile(version)
        return CrimpModelState(version, 0, p.initial_weights, p.initial_bias, 0, 0.0)

    def _seed_registry(self) -> None:
        for version, p in self._profiles.items():
            self.registry.register_recipe_version(
                version, p.label,
                {"learning_rate": p.learning_rate, "ridge_lambda": p.ridge_lambda, "max_grad_norm": p.max_grad_norm},
                self._baseline_state(version),
            )

    def close(self) -> None:
        self.registry.close()

    def align_and_commit_batch(
        self, batch_id: str, raw_readings: Sequence[SpindleReading | dict[str, Any]],
        recipe_version: str | None = None, window: CycleWindow | None = None,
        micro_batch_size: int = 8, expected_revision: int | None = None, verify_parity: bool = False,
    ) -> dict[str, Any]:
        target_version = recipe_version or self._default_version
        profile = self.scaler.get_profile(target_version)
        ingested = self.ingest.ingest(raw_readings, window=window)
        existing = self.registry.lookup_receipt(batch_id, ingested.canonical_digest)
        if existing is not None:
            return {
                "batch_id": existing.batch_id, "replayed": True, "recipe_version": existing.recipe_version,
                "revision": existing.revision, "payload_digest": existing.payload_digest, "result": existing.result_summary,
            }

        head_state = self.registry.get_head_state(target_version) or self._baseline_state(target_version)
        lock_rev = head_state.revision if expected_revision is None else expected_revision
        judged = self.judge.judge_batch(ingested.accepted)
        scaled = self.scaler.scale_batch(ingested.accepted, judged.weight_multipliers)

        stepper = CrimpStepperService(self._profiles, initial_version=target_version, initial_state=head_state)
        for slc in self.ingest.partition_micro_batches(ingested.accepted, max(1, micro_batch_size), pad_to_multiple=True):
            sl_j = self.judge.judge_batch(slc.readings)
            sl_s = self.scaler.scale_batch(slc.readings, sl_j.weight_multipliers)
            stepper.accumulate_shard(self.merger.reduce_vectors(sl_s.vectors, recipe_version=target_version))

        shard_stats_pairs: list[tuple[str, ShardStatistics]] = []
        for shard in self.ingest.split_by_cabinet_shards(ingested.accepted):
            sh_j = self.judge.judge_batch(shard.readings)
            sh_s = self.scaler.scale_batch(shard.readings, sh_j.weight_multipliers)
            sh_st = self.merger.reduce_vectors(sh_s.vectors, recipe_version=target_version)
            if sh_st.sample_count > 0:
                shard_stats_pairs.append((shard.shard_id, sh_st))

        step_res = stepper.step()
        reconcile = self.parity.reconcile_step_residuals(step_res, scaled.vectors, profile.ridge_lambda)
        parity_summary = None
        if verify_parity and ingested.accepted:
            p_rep = self.parity.verify_five_state_equivalence(
                ingested.accepted, target_version, max(1, micro_batch_size), initial_state=head_state
            )
            parity_summary = {
                "passed": p_rep.passed, "max_weight_delta": p_rep.max_weight_delta,
                "max_grad_delta": p_rep.max_grad_delta, "all_digests_identical": p_rep.all_digests_identical,
            }

        summary = {
            "accepted_samples": step_res.batch_samples, "masked_padding": ingested.masked_padding_count,
            "clipped_before": ingested.clipped_before_count, "clipped_after": ingested.clipped_after_count,
            "preserved_fine_tail": judged.preserved_tail_count, "downweighted_jams": judged.downweighted_jam_count,
            "quarantined_spindles": judged.quarantined_count, "sentinel_intercepts": scaled.sentinel_intercepts,
            "pre_step_loss": round(step_res.pre_step_loss, 10), "post_step_loss": round(step_res.post_step_loss, 10),
            "reconciled": reconcile.reconciled, "loss_decreased": reconcile.loss_decreased,
            "raw_grad_norm": round(step_res.raw_grad_norm, 8), "clipped_gradient": step_res.clipped,
            "weights": [round(w, 8) for w in step_res.after_state.weights], "bias": round(step_res.after_state.bias, 8),
            "shards_committed": [sid for sid, _ in shard_stats_pairs], "five_state_parity": parity_summary,
        }
        receipt = self.registry.commit_batch_update(
            batch_id, ingested.canonical_digest, lock_rev, step_res.after_state, shard_stats_pairs, summary
        )
        return {
            "batch_id": receipt.batch_id, "replayed": receipt.replayed, "recipe_version": receipt.recipe_version,
            "revision": receipt.revision, "payload_digest": receipt.payload_digest, "result": receipt.result_summary,
        }

    def retract_shard_and_rollback(self, shard_id: str, reason: str = "spindle_fault_retraction") -> dict[str, Any]:
        recipe_version, already = self.registry.mark_shard_retracted(shard_id, reason)
        head = self.registry.get_head_state(recipe_version)
        assert head is not None
        prev_rev = head.revision
        active_entries = self.registry.list_active_shards(recipe_version)
        if already:
            rec = RetractionRecord(shard_id, recipe_version, True, len(active_entries), prev_rev, prev_rev, reason)
            return {"retraction": asdict(rec), "head_state": head.to_dict()}

        stepper = CrimpStepperService(self._profiles, initial_version=recipe_version, initial_state=self._baseline_state(recipe_version))
        by_batch: dict[str, list[ShardStatistics]] = {}
        batch_order: list[str] = []
        for entry in active_entries:
            if entry.batch_id not in by_batch:
                by_batch[entry.batch_id] = []
                batch_order.append(entry.batch_id)
            by_batch[entry.batch_id].append(entry.statistics)
        for bid in batch_order:
            snap = self.merger.merge_many(by_batch[bid], recipe_version=recipe_version)
            if snap.statistics.sample_count > 0:
                stepper.accumulate_shard(snap.statistics)
                stepper.step()

        rep = stepper.state
        rolled = CrimpModelState(recipe_version, prev_rev + 1, rep.weights, rep.bias, rep.cumulative_samples, rep.cumulative_weight)
        ckpt = self.registry.commit_rollback_state(prev_rev, rolled, f"retract_shard:{shard_id}:{reason}")
        rec = RetractionRecord(shard_id, recipe_version, False, len(active_entries), prev_rev, ckpt.revision, reason)
        return {"retraction": asdict(rec), "head_state": ckpt.state.to_dict()}

    def update_rules(self, payload: dict[str, Any]) -> dict[str, Any]:
        updated: list[str] = []
        if "recipe_profile" in payload:
            prof = self.scaler.build_custom_profile_from_dict(payload["recipe_profile"])
            self._profiles[prof.recipe_version] = prof
            self.scaler.register_profile(prof)
            self.registry.register_recipe_version(
                prof.recipe_version, prof.label,
                {"learning_rate": prof.learning_rate, "ridge_lambda": prof.ridge_lambda, "max_grad_norm": prof.max_grad_norm},
                self._baseline_state(prof.recipe_version),
            )
            self.parity = ElasticParityService(self.ingest, self.judge, self.scaler, self.merger, self._profiles)
            updated.append(f"recipe_profile:{prof.recipe_version}")
        if any(k in payload for k in ("jam_detection", "fine_denier_tail_policy", "physical_limits")):
            self.judge.update_policy(payload)
            updated.append("cabinet_judge_policy")
        return {
            "updated": updated, "active_recipe_versions": list(self.scaler.list_versions()),
            "jam_pressure_spike_kpa": self.judge.policy.jam_policy.pressure_spike_kpa,
            "fine_tail_max_denier": self.judge.policy.tail_policy.max_denier_per_filament,
        }

    def run_demo(self) -> dict[str, Any]:
        batch = generate_synthetic_spindle_batch(36, self._default_version, seed=1412, include_tail=True, include_jam=True)
        win = CycleWindow("demo-cycle-01", 1_700_000_000_000, 1_700_000_010_000)
        aligned = self.align_and_commit_batch("demo-batch-001", batch, self._default_version, win, 6, verify_parity=True)
        replay = self.align_and_commit_batch("demo-batch-001", batch, self._default_version, win, 6)
        return {
            "demo_alignment": aligned, "idempotent_replay_verified": bool(replay["replayed"]),
            "registry_summary": asdict(self.registry.summary()),
        }

    def run_fault_replay(self) -> dict[str, Any]:
        mean_val, var_val = reduce_large_offset_series([1_000_000_000.0 + (i * 0.125) for i in range(40)])
        batch = generate_synthetic_spindle_batch(24, self._default_version, seed=909, include_tail=True, include_jam=True)
        commit_res = self.align_and_commit_batch("fault-replay-batch-01", batch, self._default_version, micro_batch_size=4, verify_parity=True)

        conflict_caught = lock_conflict_caught = False
        try:
            self.align_and_commit_batch("fault-replay-batch-01", batch[:-1], self._default_version)
        except IdempotencyConflictError:
            conflict_caught = True
        try:
            self.align_and_commit_batch("fault-replay-batch-02", batch[:8], self._default_version, expected_revision=0)
        except OptimisticLockConflictError:
            lock_conflict_caught = True

        target_shard = commit_res["result"]["shards_committed"][0]
        rb = self.retract_shard_and_rollback(target_shard, "simulated_spinneret_blockage")
        return {
            "large_offset_mean": mean_val, "large_offset_variance": round(var_val, 10),
            "five_state_parity": commit_res["result"]["five_state_parity"],
            "idempotency_conflict_blocked": conflict_caught, "optimistic_lock_conflict_blocked": lock_conflict_caught,
            "retracted_shard": target_shard, "rollback_revision": rb["retraction"]["new_revision"],
            "active_shards_after_rollback": rb["retraction"]["active_shards_remaining"],
        }
