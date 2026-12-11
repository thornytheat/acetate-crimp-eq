from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    ShardScopeAmbiguousError,
    ShardTarget,
)
from acetate_crimp_eq.tow_registry.service import TowRegistryService


_SHARD_ID_KEYS = ("shard_id", "shard", "shardId", "shard_no")
_BATCH_ID_KEYS = ("batch_id", "batch", "batchId", "batch_no")
_CABINET_ID_KEYS = (
    "cabinet_id", "cabinet", "cabinetId", "cabinet_code", "cabinet_position",
    "box_id", "box", "box_position",
)


def _first_mapping_value(payload: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None and str(payload[key]).strip() != "":
            return payload[key]
    return None


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def coerce_shard_target(spec: Any) -> ShardTarget:
    """Normalize a retraction target from a :class:`ShardTarget`, bare shard id,
    or mapping using the field aliases accepted by the HTTP/CLI layers."""
    if isinstance(spec, ShardTarget):
        return ShardTarget(
            shard_id=spec.shard_id.strip(),
            batch_id=_optional_text(spec.batch_id),
            cabinet_id=_optional_text(spec.cabinet_id),
        )
    if isinstance(spec, str):
        return ShardTarget(shard_id=spec.strip())
    if isinstance(spec, Mapping):
        shard_id = _optional_text(_first_mapping_value(spec, _SHARD_ID_KEYS))
        if shard_id is None:
            raise ValueError("retraction target requires shard_id")
        return ShardTarget(
            shard_id=shard_id,
            batch_id=_optional_text(_first_mapping_value(spec, _BATCH_ID_KEYS)),
            cabinet_id=_optional_text(_first_mapping_value(spec, _CABINET_ID_KEYS)),
        )
    if isinstance(spec, (tuple, list)):
        # Explicit positional form: (shard_id,) or (shard_id, batch_id, cabinet_id).
        if not spec:
            raise ValueError("retraction target must not be empty")
        shard_id = _optional_text(spec[0])
        if shard_id is None:
            raise ValueError("retraction target requires shard_id")
        batch_id = _optional_text(spec[1]) if len(spec) > 1 else None
        cabinet_id = _optional_text(spec[2]) if len(spec) > 2 else None
        return ShardTarget(shard_id=shard_id, batch_id=batch_id, cabinet_id=cabinet_id)
    raise TypeError(f"Unsupported retraction target specification: {type(spec).__name__}")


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

        shard_stats_pairs: list[tuple[str, str, ShardStatistics]] = []
        shard_committed_detail: list[dict[str, Any]] = []
        for shard in self.ingest.split_by_cabinet_shards(ingested.accepted):
            sh_j = self.judge.judge_batch(shard.readings)
            sh_s = self.scaler.scale_batch(shard.readings, sh_j.weight_multipliers)
            sh_st = self.merger.reduce_vectors(sh_s.vectors, recipe_version=target_version)
            if sh_st.sample_count > 0:
                # Identity is (batch_id, shard_id, cabinet_id): two box positions
                # in the same batch may legitimately report the same shard number.
                shard_stats_pairs.append((shard.shard_id, shard.cabinet_id, sh_st))
                shard_committed_detail.append({
                    "batch_id": batch_id,
                    "shard_id": shard.shard_id,
                    "cabinet_id": shard.cabinet_id,
                    "sample_count": sh_st.sample_count,
                })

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
            "shards_committed": [sid for sid, _cid, _st in shard_stats_pairs],
            "shards_committed_detail": shard_committed_detail,
            "five_state_parity": parity_summary,
        }
        receipt = self.registry.commit_batch_update(
            batch_id, ingested.canonical_digest, lock_rev, step_res.after_state, shard_stats_pairs, summary
        )
        return {
            "batch_id": receipt.batch_id, "replayed": receipt.replayed, "recipe_version": receipt.recipe_version,
            "revision": receipt.revision, "payload_digest": receipt.payload_digest, "result": receipt.result_summary,
        }

    def _rebuild_state_from_active(
        self, recipe_version: str, active_entries: Sequence[Any]
    ) -> CrimpModelState:
        """Deterministic ledger replay from the recipe baseline over active shards.

        Each committed batch originally applied exactly one gradient step over the
        merge of its cabinet/box shard sufficient statistics, so replaying the
        remaining ledger entries in batch commit order reproduces the state of a
        rerun with every retracted box removed.
        """
        stepper = CrimpStepperService(
            self._profiles, initial_version=recipe_version, initial_state=self._baseline_state(recipe_version)
        )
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
        return CrimpModelState(
            recipe_version, 0, rep.weights, rep.bias, rep.cumulative_samples, rep.cumulative_weight
        )

    def retract_shards_and_rollback(
        self, targets: Sequence[Any], reason: str = "bulk_fault_retraction"
    ) -> dict[str, Any]:
        """Atomically retract one or more precisely scoped shards and rebuild weights once.

        All targets must identify ledger locations as ``ShardTarget``, mappings with
        ``shard_id``/``batch_id``/``cabinet_id`` (plus accepted aliases), bare shard
        ids (only when globally unique), or ``(shard_id, batch_id, cabinet_id)`` tuples.
        The ledger marks and the rebuilt elastic head commit as one transaction, and
        concurrent calls serialize so the final weights equal a single rerun with all
        targeted bad boxes removed.
        """
        if not targets:
            raise ValueError("at least one retraction target is required")
        shard_targets = [coerce_shard_target(target) for target in targets]
        result = self.registry.retract_shards_atomic(shard_targets, reason, self._rebuild_state_from_active)
        return {
            "retractions": [asdict(record) for record in result.records],
            "retraction": asdict(result.records[0]),
            "targets": [asdict(t) for t in result.targets],
            "head_state": result.head_state.to_dict(),
            "retraction_count": len(result.records),
            "already_retracted": result.already_retracted,
            "active_shards_remaining": result.active_shards_remaining,
            "previous_revision": result.previous_revision,
            "new_revision": result.new_revision,
        }

    def retract_shard_and_rollback(
        self,
        shard_id: str | Mapping[str, Any] | None = None,
        reason: str = "spindle_fault_retraction",
        batch_id: str | None = None,
        cabinet_id: str | None = None,
        **aliases: Any,
    ) -> dict[str, Any]:
        """Retract the shard at ``(batch_id, shard_id, cabinet_id)`` and atomically roll back.

        Backward compatible with the legacy ``retract_shard_and_rollback("SH-01", reason)``
        call for globally unique shard numbers. Additional keyword aliases
        (``box_id``/``cabinet``/``batch``/``target``) are accepted for HTTP/CLI parity.
        """
        target_spec: Any = aliases.pop("target", None)
        if target_spec is not None:
            target = coerce_shard_target(target_spec)
        elif isinstance(shard_id, Mapping):
            target = coerce_shard_target(shard_id)
        else:
            resolved_batch = (
                batch_id
                or aliases.pop("batch_id", None)
                or aliases.pop("batch", None)
                or aliases.pop("batchId", None)
                or aliases.pop("batch_no", None)
            )
            resolved_cabinet = (
                cabinet_id
                or aliases.pop("cabinet_id", None)
                or aliases.pop("cabinet", None)
                or aliases.pop("cabinetId", None)
                or aliases.pop("cabinet_code", None)
                or aliases.pop("cabinet_position", None)
                or aliases.pop("box_id", None)
                or aliases.pop("box", None)
                or aliases.pop("box_position", None)
            )
            # Accept the common camelCase shard alias as a fallback for the positional name.
            if shard_id is None:
                shard_id = aliases.pop("shard_id", None) or aliases.pop("shard", None) or aliases.pop("shardId", None)
            if shard_id is None or not str(shard_id).strip():
                raise ValueError("shard_id is required")
            target = ShardTarget(
                shard_id=str(shard_id).strip(),
                batch_id=_optional_text(resolved_batch),
                cabinet_id=_optional_text(resolved_cabinet),
            )
        if aliases:
            # Unknown keyword arguments are programming errors rather than silent scope drops.
            raise TypeError(f"retract_shard_and_rollback received unexpected arguments: {sorted(aliases)}")

        bulk = self.retract_shards_and_rollback([target], reason=reason)
        record = RetractionRecord(**bulk["retraction"])
        return {
            "retraction": asdict(record),
            "target": bulk["targets"][0],
            "head_state": bulk["head_state"],
            "atomic_commit": True,
        }

    # Descriptive aliases for callers that prefer the domain vocabulary.
    def retract_shard(self, shard_id: str | Mapping[str, Any] | None = None, reason: str = "spindle_fault_retraction",
                      batch_id: str | None = None, cabinet_id: str | None = None, **aliases: Any) -> dict[str, Any]:
        return self.retract_shard_and_rollback(shard_id, reason, batch_id, cabinet_id, **aliases)

    def retract_many_shards_and_rollback(self, targets: Sequence[Any], reason: str = "bulk_fault_retraction") -> dict[str, Any]:
        return self.retract_shards_and_rollback(targets, reason=reason)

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
            "scoped_retraction_drill": self.run_scoped_retraction_drill(),
        }

    @staticmethod
    def _drill_reading(cabinet: str, shard: str, slot: int, seq: int, target: float) -> dict[str, Any]:
        return {
            "shard_id": shard, "cabinet_id": cabinet, "spindle_slot": slot,
            "cycle_ts_ms": 1_700_000_000_000 + seq * 250, "sample_seq": seq,
            "recipe_version": "acet-v2.1",
            "dope_viscosity_pa_s": 52.0, "stuffer_back_pressure_kpa": 185.0,
            "steam_chamber_temp_c": 108.5, "draw_tension_cn": 14.2,
            "denier_per_filament": 3.0, "crimp_freq_per_cm": 11.4,
            "elasticity_target_pct": target, "base_weight": 1.0,
        }

    def run_scoped_retraction_drill(self) -> dict[str, Any]:
        """Adversarial probe for same-number collisions and concurrent retractions."""
        drill = AcetateCrimpPipeline(db_path=":memory:")
        try:
            batch_a = [
                self._drill_reading("CAB-A1", "DUP-07", 1, 0, 50.0),
                self._drill_reading("CAB-A1", "DUP-07", 2, 1, 51.0),
                self._drill_reading("CAB-A2", "DUP-07", 1, 2, 49.0),
                self._drill_reading("CAB-A2", "DUP-07", 2, 3, 52.0),
                self._drill_reading("CAB-A3", "SH-A3", 1, 4, 50.5),
            ]
            batch_b = [
                self._drill_reading("CAB-B1", "DUP-07", 1, 0, 48.0),
                self._drill_reading("CAB-B1", "DUP-07", 2, 1, 49.5),
                self._drill_reading("CAB-B2", "SH-B2", 1, 2, 53.0),
            ]
            drill.align_and_commit_batch("DRILL-A", batch_a, self._default_version, micro_batch_size=2)
            drill.align_and_commit_batch("DRILL-B", batch_b, self._default_version, micro_batch_size=2)

            ambiguous_refused = False
            try:
                drill.retract_shard_and_rollback("DUP-07", "drill_unscoped")
            except ShardScopeAmbiguousError:
                ambiguous_refused = True

            scoped = drill.retract_shard_and_rollback(
                "DUP-07", "drill_fault", batch_id="DRILL-A", cabinet_id="CAB-A1"
            )
            statuses = {
                (r["batch_id"], r["shard_id"], r["cabinet_id"]): r["status"]
                for r in drill.registry._conn.execute(
                    "SELECT batch_id, shard_id, cabinet_id, status FROM shard_ledger"
                )
            }
            cross_batch_isolated = statuses[("DRILL-B", "DUP-07", "CAB-B1")] == "active"
            sibling_box_kept = statuses[("DRILL-A", "DUP-07", "CAB-A2")] == "active"
            target_retracted = statuses[("DRILL-A", "DUP-07", "CAB-A1")] == "retracted"

            reference = AcetateCrimpPipeline(db_path=":memory:")
            try:
                clean_a = [r for r in batch_a if not (r["cabinet_id"] == "CAB-A1" and r["shard_id"] == "DUP-07")]
                reference.align_and_commit_batch("DRILL-A", clean_a, self._default_version, micro_batch_size=2)
                reference.align_and_commit_batch("DRILL-B", batch_b, self._default_version, micro_batch_size=2)
                ref_head = reference.registry.get_head_state(self._default_version)
                assert ref_head is not None
                single_delta = max(
                    abs(w - rw) for w, rw in zip(scoped["head_state"]["weights"], ref_head.weights)
                )
            finally:
                reference.close()

            # Concurrent retractions on a second colliding topology.
            concurrent_pipe = AcetateCrimpPipeline(db_path=":memory:")
            targets: list[ShardTarget] = []
            try:
                for b in range(4):
                    bid = f"DRILL-C{b}"
                    readings: list[dict[str, Any]] = []
                    for c in range(2):
                        cab = f"CAB-{b}-{c}"
                        sid = f"DUP-C{b}"
                        for slot in range(3):
                            readings.append(
                                self._drill_reading(cab, sid, slot + 1, b * 100 + c * 10 + slot,
                                                     49.0 + b * 0.25 + c * 0.5 + slot * 0.1)
                            )
                    readings.append(self._drill_reading(f"CAB-{b}-X", f"UNIQ-{b}", 1, b * 100 + 99, 52.0))
                    concurrent_pipe.align_and_commit_batch(bid, readings, self._default_version, micro_batch_size=3)
                    targets.append(ShardTarget(shard_id=f"DUP-C{b}", batch_id=bid, cabinet_id=f"CAB-{b}-0"))

                def _worker(target: ShardTarget) -> dict[str, Any]:
                    return concurrent_pipe.retract_shard_and_rollback(
                        target.shard_id, "drill_concurrent", batch_id=target.batch_id, cabinet_id=target.cabinet_id
                    )

                with ThreadPoolExecutor(max_workers=len(targets)) as pool:
                    concurrent_outcomes = list(pool.map(_worker, targets))
                concurrent_head = concurrent_pipe.registry.get_head_state(self._default_version)
                assert concurrent_head is not None

                bulk_ref = AcetateCrimpPipeline(db_path=":memory:")
                try:
                    for b in range(4):
                        bid = f"DRILL-C{b}"
                        readings: list[dict[str, Any]] = []
                        for c in range(2):
                            cab = f"CAB-{b}-{c}"
                            sid = f"DUP-C{b}"
                            for slot in range(3):
                                readings.append(
                                    self._drill_reading(cab, sid, slot + 1, b * 100 + c * 10 + slot,
                                                         49.0 + b * 0.25 + c * 0.5 + slot * 0.1)
                                )
                        readings.append(self._drill_reading(f"CAB-{b}-X", f"UNIQ-{b}", 1, b * 100 + 99, 52.0))
                        bulk_ref.align_and_commit_batch(bid, readings, self._default_version, micro_batch_size=3)
                    bulk = bulk_ref.retract_shards_and_rollback(targets, reason="drill_bulk_reference")
                    concurrent_delta = max(
                        abs(w - rw) for w, rw in zip(concurrent_head.weights, bulk["head_state"]["weights"])
                    )
                finally:
                    bulk_ref.close()
            finally:
                concurrent_pipe.close()

            return {
                "ambiguous_unscoped_retract_refused": ambiguous_refused,
                "cross_batch_same_number_isolated": cross_batch_isolated,
                "same_batch_sibling_box_contribution_kept": sibling_box_kept,
                "named_target_retracted": target_retracted,
                "scoped_rollback_max_weight_delta_vs_clean_rerun": round(single_delta, 12),
                "concurrent_retractions_succeeded": len(concurrent_outcomes) == len(targets),
                "concurrent_vs_bulk_rerun_max_weight_delta": round(concurrent_delta, 12),
                "passed": (
                    ambiguous_refused and cross_batch_isolated and sibling_box_kept and target_retracted
                    and len(concurrent_outcomes) == len(targets)
                    and single_delta < 1e-6 and concurrent_delta < 1e-9
                ),
            }
        finally:
            drill.close()
