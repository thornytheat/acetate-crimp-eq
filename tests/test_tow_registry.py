from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from acetate_crimp_eq.crimp_stepper import CrimpModelState
from acetate_crimp_eq.dope_scaler import ScaledSpindleVector
from acetate_crimp_eq.stuffer_merge import StufferMergeService
from acetate_crimp_eq.tow_registry import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
    ShardNotFoundError,
    TowRegistryService,
)


def _baseline(version: str = "acet-v2.1") -> CrimpModelState:
    return CrimpModelState(
        recipe_version=version,
        revision=0,
        weights=(0.18, 0.32, -0.14, 0.25, -0.22, 0.41),
        bias=48.0,
        cumulative_samples=0,
        cumulative_weight=0.0,
    )


def _stats_for(shard_id: str, slot: int, target: float, version: str = "acet-v2.1"):
    merger = StufferMergeService()
    vec = ScaledSpindleVector(
        canonical_key=("CAB-A1", slot, 1000 + slot, slot, shard_id),
        shard_id=shard_id,
        cabinet_id="CAB-A1",
        spindle_slot=slot,
        cycle_ts_ms=1000 + slot,
        recipe_version=version,
        normalized_features=(0.1, -0.2, 0.3, 0.1, -0.1, 0.2),
        target_elasticity=target,
        effective_weight=1.0,
        channel_valid_mask=(True,) * 6,
        missing_channel_count=0,
        zero_var_channels=(),
        accepted=True,
    )
    return merger.reduce_vectors([vec], recipe_version=version)


class TestTowRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "registry.sqlite"
        self.reg = TowRegistryService(self.db_path)
        self.reg.register_recipe_version("acet-v2.1", "Test 2.1", {"lr": 0.12}, _baseline())

    def tearDown(self) -> None:
        self.reg.close()
        self.tmp_dir.cleanup()

    def test_wal_journal_mode_enabled_for_file_backed_db(self) -> None:
        self.assertEqual(self.reg.journal_mode, "wal")
        head = self.reg.get_head_state("acet-v2.1")
        self.assertIsNotNone(head)
        assert head is not None
        self.assertEqual(head.revision, 0)

    def test_idempotent_batch_replay_returns_cached_receipt(self) -> None:
        st = _stats_for("SH-01", 1, 50.0)
        next_state = CrimpModelState("acet-v2.1", 1, (0.2,) * 6, 48.5, 1, 1.0)
        r1 = self.reg.commit_batch_update("B-100", "digest-abc", 0, next_state, [("SH-01", st)], {"loss": 1.2})
        self.assertFalse(r1.replayed)
        self.assertEqual(r1.revision, 1)

        r2 = self.reg.commit_batch_update("B-100", "digest-abc", 0, next_state, [("SH-01", st)], {"loss": 1.2})
        self.assertTrue(r2.replayed)
        self.assertEqual(r2.revision, 1)
        head = self.reg.get_head_state("acet-v2.1")
        assert head is not None
        self.assertEqual(head.revision, 1)

    def test_conflicting_payload_digest_for_same_batch_id_raises(self) -> None:
        st = _stats_for("SH-01", 1, 50.0)
        next_state = CrimpModelState("acet-v2.1", 1, (0.2,) * 6, 48.5, 1, 1.0)
        self.reg.commit_batch_update("B-101", "digest-aaa", 0, next_state, [("SH-01", st)], {})
        with self.assertRaises(IdempotencyConflictError):
            self.reg.commit_batch_update("B-101", "digest-bbb", 1, next_state, [("SH-01", st)], {})

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        st1 = _stats_for("SH-01", 1, 50.0)
        st2 = _stats_for("SH-02", 2, 51.0)
        s1 = CrimpModelState("acet-v2.1", 1, (0.2,) * 6, 48.5, 1, 1.0)
        s2 = CrimpModelState("acet-v2.1", 2, (0.25,) * 6, 49.0, 2, 2.0)
        self.reg.commit_batch_update("B-201", "d-1", 0, s1, [("SH-01", st1)], {})
        with self.assertRaises(OptimisticLockConflictError):
            self.reg.commit_batch_update("B-202", "d-2", 0, s2, [("SH-02", st2)], {})

    def test_shard_retraction_updates_ledger_and_remains_idempotent(self) -> None:
        st1 = _stats_for("SH-10", 1, 50.0)
        st2 = _stats_for("SH-20", 2, 51.0)
        s1 = CrimpModelState("acet-v2.1", 1, (0.2,) * 6, 48.5, 2, 2.0)
        self.reg.commit_batch_update("B-301", "d-301", 0, s1, [("SH-10", st1), ("SH-20", st2)], {})

        ver, already = self.reg.mark_shard_retracted("SH-10", "broken_spinneret")
        self.assertEqual(ver, "acet-v2.1")
        self.assertFalse(already)
        active = self.reg.list_active_shards("acet-v2.1")
        self.assertEqual([a.shard_id for a in active], ["SH-20"])

        _, already_again = self.reg.mark_shard_retracted("SH-10", "broken_spinneret")
        self.assertTrue(already_again)

    def test_retracting_unknown_shard_raises_not_found(self) -> None:
        with self.assertRaises(ShardNotFoundError):
            self.reg.mark_shard_retracted("SH-MISSING", "unknown")

    def test_rollback_checkpoint_and_summary_counts(self) -> None:
        st1 = _stats_for("SH-30", 1, 50.0)
        s1 = CrimpModelState("acet-v2.1", 1, (0.2,) * 6, 48.5, 1, 1.0)
        self.reg.commit_batch_update("B-401", "d-401", 0, s1, [("SH-30", st1)], {})
        self.reg.mark_shard_retracted("SH-30", "sensor_drift")
        rolled = CrimpModelState("acet-v2.1", 2, _baseline().weights, _baseline().bias, 0, 0.0)
        ckpt = self.reg.commit_rollback_state(expected_revision=1, rolled_back_state=rolled, reason="rollback")
        self.assertEqual(ckpt.revision, 2)

        summary = self.reg.summary()
        self.assertEqual(summary.total_receipts, 1)
        self.assertEqual(summary.active_shard_count, 0)
        self.assertEqual(summary.retracted_shard_count, 1)
        self.assertEqual(len(self.reg.list_checkpoints("acet-v2.1")), 3)


if __name__ == "__main__":
    unittest.main()
