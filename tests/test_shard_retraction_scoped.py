"""Regression tests for box-scoped, atomic, concurrency-safe shard retraction.

Covers the fault report:
* retracting a shard number must never touch same-number shards in other batches;
* two cabinet/box positions in one batch may share a shard number and both stay
  in the ledger/training; retracting one keeps the sibling box contribution;
* ledger mark and elastic-weight rollback commit together;
* concurrent scoped retractions converge to one rerun with bad boxes removed;
* bulk withdrawal time and traced memory stay in the original linear budget.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

from acetate_crimp_eq.cli import main as cli_main
from acetate_crimp_eq.crimp_stepper.contracts import CrimpModelState
from acetate_crimp_eq.dope_scaler import ScaledSpindleVector
from acetate_crimp_eq.http_api import create_server
from acetate_crimp_eq.pipeline import AcetateCrimpPipeline
from acetate_crimp_eq.stuffer_merge import StufferMergeService
from acetate_crimp_eq.tow_registry import (
    ShardNotFoundError,
    ShardScopeAmbiguousError,
    ShardTarget,
    TowRegistryService,
)

VERSION = "acet-v2.1"
BASE_TS = 1_700_000_000_000


def make_reading(cabinet: str, shard: str, slot: int, seq: int, target: float = 50.0, **over) -> dict:
    payload = {
        "shard_id": shard,
        "cabinet_id": cabinet,
        "spindle_slot": slot,
        "cycle_ts_ms": BASE_TS + seq * 250,
        "sample_seq": seq,
        "recipe_version": VERSION,
        "dope_viscosity_pa_s": 52.0,
        "stuffer_back_pressure_kpa": 185.0,
        "steam_chamber_temp_c": 108.5,
        "draw_tension_cn": 14.2,
        "denier_per_filament": 3.0,
        "crimp_freq_per_cm": 11.4,
        "elasticity_target_pct": target,
        "base_weight": 1.0,
    }
    payload.update(over)
    return payload


def collision_batches() -> tuple[list[dict], list[dict]]:
    """Batch A has two boxes sharing shard number DUP-07; batch B reuses DUP-07."""
    batch_a = [
        make_reading("CAB-A1", "DUP-07", 1, 0, 50.0),
        make_reading("CAB-A1", "DUP-07", 2, 1, 51.0),
        make_reading("CAB-A2", "DUP-07", 1, 2, 49.0),
        make_reading("CAB-A2", "DUP-07", 2, 3, 52.0),
        make_reading("CAB-A3", "SH-A3", 1, 4, 50.5),
    ]
    batch_b = [
        make_reading("CAB-B1", "DUP-07", 1, 0, 48.0),
        make_reading("CAB-B1", "DUP-07", 2, 1, 49.5),
        make_reading("CAB-B2", "SH-B2", 1, 2, 53.0),
    ]
    return batch_a, batch_b


def assert_weights_close(testcase: unittest.TestCase, got, expected, places: int = 8) -> None:
    testcase.assertEqual(len(got), len(expected))
    for idx, (g, e) in enumerate(zip(got, expected)):
        testcase.assertAlmostEqual(g, e, places=places, msg=f"weight dim {idx}: {g} != {e}")


def clean_rerun_weights(batch_specs: list[tuple[str, list[dict]]], excluded: set[tuple[str, str]] | None = None):
    """Run fresh pipelines (one shared pipeline) over batches with excluded box keys removed."""
    excluded = excluded or set()
    pipe = AcetateCrimpPipeline(db_path=":memory:")
    try:
        for batch_id, readings in batch_specs:
            kept = [r for r in readings if (r["cabinet_id"], r["shard_id"]) not in excluded]
            pipe.align_and_commit_batch(batch_id, kept, VERSION, micro_batch_size=2)
        head = pipe.registry.get_head_state(VERSION)
        assert head is not None
        return head.weights
    finally:
        pipe.close()


class TestScopedRetractionPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = AcetateCrimpPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipe.close()

    def _status_map(self) -> dict[tuple[str, str, str], str]:
        rows = self.pipe.registry._conn.execute(
            "SELECT batch_id, shard_id, cabinet_id, status FROM shard_ledger"
        ).fetchall()
        return {(r["batch_id"], r["shard_id"], r["cabinet_id"]): r["status"] for r in rows}

    def test_commit_keeps_both_same_number_boxes_as_distinct_ledger_rows(self) -> None:
        batch_a, _ = collision_batches()
        out = self.pipe.align_and_commit_batch("BATCH-A", batch_a, VERSION, micro_batch_size=2)
        detail = out["result"]["shards_committed_detail"]
        dup_detail = [d for d in detail if d["shard_id"] == "DUP-07"]
        self.assertEqual({d["cabinet_id"] for d in dup_detail}, {"CAB-A1", "CAB-A2"})
        self.assertEqual(out["result"]["shards_committed"].count("DUP-07"), 2)
        statuses = self._status_map()
        self.assertEqual(statuses[("BATCH-A", "DUP-07", "CAB-A1")], "active")
        self.assertEqual(statuses[("BATCH-A", "DUP-07", "CAB-A2")], "active")

    def test_scoped_retract_hits_only_named_batch_and_box(self) -> None:
        batch_a, batch_b = collision_batches()
        self.pipe.align_and_commit_batch("BATCH-A", batch_a, VERSION, micro_batch_size=2)
        self.pipe.align_and_commit_batch("BATCH-B", batch_b, VERSION, micro_batch_size=2)

        result = self.pipe.retract_shard_and_rollback(
            "DUP-07", "faulty_spinneret", batch_id="BATCH-A", cabinet_id="CAB-A1"
        )
        rec = result["retraction"]
        self.assertFalse(rec["already_retracted"])
        self.assertEqual(rec["batch_id"], "BATCH-A")
        self.assertEqual(rec["cabinet_id"], "CAB-A1")
        self.assertEqual(rec["new_revision"], rec["previous_revision"] + 1)

        statuses = self._status_map()
        self.assertEqual(statuses[("BATCH-A", "DUP-07", "CAB-A1")], "retracted")
        # Same-batch same-number sibling box is preserved.
        self.assertEqual(statuses[("BATCH-A", "DUP-07", "CAB-A2")], "active")
        # Same-number healthy shard in another batch is untouched.
        self.assertEqual(statuses[("BATCH-B", "DUP-07", "CAB-B1")], "active")
        self.assertEqual(statuses[("BATCH-A", "SH-A3", "CAB-A3")], "active")
        self.assertEqual(statuses[("BATCH-B", "SH-B2", "CAB-B2")], "active")

        active_keys = {(e.batch_id, e.shard_id, e.cabinet_id) for e in self.pipe.registry.list_active_shards(VERSION)}
        self.assertIn(("BATCH-A", "DUP-07", "CAB-A2"), active_keys)
        self.assertIn(("BATCH-B", "DUP-07", "CAB-B1"), active_keys)
        self.assertNotIn(("BATCH-A", "DUP-07", "CAB-A1"), active_keys)

        expected = clean_rerun_weights(
            [("BATCH-A", batch_a), ("BATCH-B", batch_b)],
            excluded={("CAB-A1", "DUP-07")},
        )
        assert_weights_close(self, result["head_state"]["weights"], expected, places=8)

    def test_alias_keywords_and_mapping_target_are_accepted(self) -> None:
        batch_a, _ = collision_batches()
        self.pipe.align_and_commit_batch("BATCH-A", batch_a, VERSION, micro_batch_size=2)
        out = self.pipe.retract_shard_and_rollback(
            shard_id="DUP-07", reason="alias", batch="BATCH-A", box_id="CAB-A2"
        )
        self.assertEqual(out["retraction"]["cabinet_id"], "CAB-A2")
        self.assertEqual(self._status_map()[("BATCH-A", "DUP-07", "CAB-A2")], "retracted")

        out2 = self.pipe.retract_shard_and_rollback(
            target={"shard": "SH-A3", "batchId": "BATCH-A", "cabinet": "CAB-A3"}, reason="mapping"
        )
        self.assertEqual(out2["retraction"]["shard_id"], "SH-A3")
        self.assertEqual(self._status_map()[("BATCH-A", "SH-A3", "CAB-A3")], "retracted")

    def test_bare_ambiguous_shard_id_is_refused_without_mutation(self) -> None:
        batch_a, batch_b = collision_batches()
        self.pipe.align_and_commit_batch("BATCH-A", batch_a, VERSION)
        self.pipe.align_and_commit_batch("BATCH-B", batch_b, VERSION)
        head_before = self.pipe.registry.get_head_state(VERSION)
        assert head_before is not None

        with self.assertRaises(ShardScopeAmbiguousError):
            self.pipe.retract_shard_and_rollback("DUP-07", "unscoped")

        statuses = self._status_map()
        self.assertTrue(all(status == "active" for status in statuses.values()))
        head_after = self.pipe.registry.get_head_state(VERSION)
        assert head_after is not None
        self.assertEqual(head_after.revision, head_before.revision)

    def test_scoped_retract_unknown_target_raises_not_found(self) -> None:
        batch_a, _ = collision_batches()
        self.pipe.align_and_commit_batch("BATCH-A", batch_a, VERSION)
        with self.assertRaises(ShardNotFoundError):
            self.pipe.retract_shard_and_rollback(
                "DUP-07", "x", batch_id="BATCH-A", cabinet_id="CAB-MISSING"
            )

    def test_legacy_unique_bare_shard_retract_matches_clean_rerun(self) -> None:
        from acetate_crimp_eq.elastic_parity import generate_synthetic_spindle_batch

        readings = generate_synthetic_spindle_batch(16, VERSION, seed=105)
        aligned = self.pipe.align_and_commit_batch("http-rb-01", readings)
        retract_id = aligned["result"]["shards_committed"][0]
        out = self.pipe.retract_shard_and_rollback(retract_id, "cal_offset")
        self.assertEqual(out["retraction"]["new_revision"], 2)

        clean_pipe = AcetateCrimpPipeline(db_path=":memory:")
        try:
            clean_readings = [r for r in readings if r.shard_id != retract_id]
            clean_out = clean_pipe.align_and_commit_batch("clean-only", clean_readings)
            assert_weights_close(self, out["head_state"]["weights"], clean_out["result"]["weights"], places=6)
        finally:
            clean_pipe.close()

    def test_repeated_scoped_retract_is_idempotent_no_extra_revision(self) -> None:
        batch_a, _ = collision_batches()
        self.pipe.align_and_commit_batch("BATCH-A", batch_a, VERSION)
        first = self.pipe.retract_shard_and_rollback(
            "DUP-07", "once", batch_id="BATCH-A", cabinet_id="CAB-A1"
        )
        rev_after_first = first["retraction"]["new_revision"]
        second = self.pipe.retract_shard_and_rollback(
            "DUP-07", "once", batch_id="BATCH-A", cabinet_id="CAB-A1"
        )
        self.assertTrue(second["retraction"]["already_retracted"])
        self.assertEqual(second["retraction"]["new_revision"], rev_after_first)
        self.assertEqual(second["retraction"]["previous_revision"], rev_after_first)

    def test_rebuild_failure_rolls_back_ledger_mark_and_head(self) -> None:
        batch_a, _ = collision_batches()
        self.pipe.align_and_commit_batch("ATOM-A", batch_a, VERSION)
        head_before = self.pipe.registry.get_head_state(VERSION)
        assert head_before is not None
        original = self.pipe._rebuild_state_from_active

        def boom(version, entries):  # noqa: ANN001
            raise RuntimeError("simulated rebuild explosion")

        self.pipe._rebuild_state_from_active = boom  # type: ignore[method-assign]
        try:
            with self.assertRaises(RuntimeError):
                self.pipe.retract_shard_and_rollback(
                    "DUP-07", "boom", batch_id="ATOM-A", cabinet_id="CAB-A1"
                )
        finally:
            self.pipe._rebuild_state_from_active = original  # type: ignore[method-assign]

        self.assertEqual(self._status_map()[("ATOM-A", "DUP-07", "CAB-A1")], "active")
        head_after = self.pipe.registry.get_head_state(VERSION)
        assert head_after is not None
        self.assertEqual(head_after.revision, head_before.revision)
        self.assertEqual(head_after.weights, head_before.weights)

        # The operation works again after the fault is cleared.
        out = self.pipe.retract_shard_and_rollback(
            "DUP-07", "recovered", batch_id="ATOM-A", cabinet_id="CAB-A1"
        )
        self.assertFalse(out["retraction"]["already_retracted"])
        self.assertEqual(self._status_map()[("ATOM-A", "DUP-07", "CAB-A1")], "retracted")


class TestConcurrentAndBulkRetraction(unittest.TestCase):
    def _build_identical(self) -> tuple[AcetateCrimpPipeline, list[tuple[str, list[dict]]], list[ShardTarget]]:
        pipe = AcetateCrimpPipeline(db_path=":memory:")
        batches: list[tuple[str, list[dict]]] = []
        targets: list[ShardTarget] = []
        for b in range(4):
            bid = f"CONC-B{b}"
            readings: list[dict] = []
            for c in range(2):
                cab = f"CAB-{b}-{c}"
                sid = f"DUP-C{b}"  # same number on both boxes and across batches
                for slot in range(3):
                    readings.append(
                        make_reading(cab, sid, slot + 1, b * 100 + c * 10 + slot,
                                      target=49.0 + b * 0.25 + c * 0.5 + slot * 0.1)
                    )
            readings.append(make_reading(f"CAB-{b}-X", f"UNIQ-{b}", 1, b * 100 + 99, 52.0))
            pipe.align_and_commit_batch(bid, readings, VERSION, micro_batch_size=3)
            batches.append((bid, readings))
            targets.append(ShardTarget(shard_id=f"DUP-C{b}", batch_id=bid, cabinet_id=f"CAB-{b}-0"))
        return pipe, batches, targets

    def test_concurrent_scoped_retractions_equal_bulk_and_source_rerun(self) -> None:
        pipe, batches, targets = self._build_identical()
        try:
            errors: list[BaseException] = []
            barrier = threading.Barrier(len(targets))

            def worker(target: ShardTarget) -> dict:
                barrier.wait()
                try:
                    return pipe.retract_shard_and_rollback(
                        target.shard_id, "concurrent_fault",
                        batch_id=target.batch_id, cabinet_id=target.cabinet_id,
                    )
                except BaseException as exc:  # pragma: no cover - propagated via futures
                    errors.append(exc)
                    raise

            with ThreadPoolExecutor(max_workers=len(targets)) as pool:
                outcomes = list(pool.map(worker, targets))
            self.assertEqual(errors, [])
            self.assertEqual(len(outcomes), len(targets))

            final_head = pipe.registry.get_head_state(VERSION)
            assert final_head is not None
            statuses = {
                (r["batch_id"], r["shard_id"], r["cabinet_id"]): r["status"]
                for r in pipe.registry._conn.execute(
                    "SELECT batch_id, shard_id, cabinet_id, status FROM shard_ledger"
                )
            }
            for target in targets:
                self.assertEqual(statuses[target.scope_key()], "retracted")
            for b in range(4):
                self.assertEqual(statuses[(f"CONC-B{b}", f"DUP-C{b}", f"CAB-{b}-1")], "active")
                self.assertEqual(statuses[(f"CONC-B{b}", f"UNIQ-{b}", f"CAB-{b}-X")], "active")
            summary = pipe.registry.summary()
            self.assertEqual(summary.retracted_shard_count, 4)
            self.assertEqual(summary.active_shard_count, 8)

            # Reference 1: identical setup, one atomic bulk retraction.
            ref_pipe, _ref_batches, ref_targets = self._build_identical()
            try:
                bulk = ref_pipe.retract_shards_and_rollback(ref_targets, reason="bulk_reference")
                assert_weights_close(self, final_head.weights, bulk["head_state"]["weights"], places=10)
            finally:
                ref_pipe.close()

            # Reference 2: rerun from raw readings with the bad boxes removed.
            expected = clean_rerun_weights(
                batches,
                excluded={(f"CAB-{b}-0", f"DUP-C{b}") for b in range(4)},
            )
            assert_weights_close(self, final_head.weights, expected, places=7)
        finally:
            pipe.close()

    def test_bulk_retract_marks_all_and_replays_once(self) -> None:
        pipe, _batches, targets = self._build_identical()
        try:
            result = pipe.retract_shards_and_rollback(targets, reason="large_bulk")
            self.assertEqual(result["retraction_count"], 4)
            self.assertFalse(result["already_retracted"])
            self.assertEqual(result["new_revision"], result["previous_revision"] + 1)
            self.assertEqual(result["active_shards_remaining"], 8)
            # All four records share the single atomic revision.
            self.assertTrue(all(r["new_revision"] == result["new_revision"] for r in result["retractions"]))

            again = pipe.retract_shards_and_rollback(targets, reason="large_bulk_replay")
            self.assertTrue(again["already_retracted"])
            self.assertEqual(again["new_revision"], again["previous_revision"])
        finally:
            pipe.close()

    def test_large_bulk_retract_linear_budget(self) -> None:
        pipe = AcetateCrimpPipeline(db_path=":memory:")
        try:
            n_batches = 80
            targets: list[ShardTarget] = []
            tracemalloc.start()
            try:
                for bi in range(n_batches):
                    bid = f"PERF-B{bi:04d}"
                    readings = []
                    for ci in range(4):
                        cab = f"CAB-{ci}"
                        sid = f"SH-{ci}"  # same number across every batch/box
                        for slot in range(4):
                            readings.append(
                                make_reading(cab, sid, slot + 1, bi * 20 + ci * 4 + slot,
                                             target=50.0 + (bi % 7) * 0.1 + ci * 0.05)
                            )
                    pipe.align_and_commit_batch(bid, readings, VERSION, micro_batch_size=4)
                    if bi % 2 == 0:
                        targets.append(ShardTarget(shard_id="SH-0", batch_id=bid, cabinet_id="CAB-0"))

                t0 = time.perf_counter()
                result = pipe.retract_shards_and_rollback(targets, reason="perf_bulk")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _current, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertEqual(result["retraction_count"], len(targets))
            self.assertEqual(result["active_shards_remaining"], n_batches * 4 - len(targets))
            # Generous CI budgets: one ledger replay over 320 shard snapshots.
            self.assertLess(elapsed_ms, 5000.0, f"bulk retract took {elapsed_ms:.1f}ms")
            self.assertLess(peak_bytes / 1024 / 1024, 256.0, f"peak {peak_bytes/1024/1024:.1f} MiB")
        finally:
            pipe.close()


class TestRegistryScopedApiAndMigration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "registry.sqlite"
        self.reg = TowRegistryService(self.db_path)
        self.reg.register_recipe_version(
            VERSION, "Test", {},
            CrimpModelState(VERSION, 0, (0.18, 0.32, -0.14, 0.25, -0.22, 0.41), 48.0, 0, 0.0),
        )

    def tearDown(self) -> None:
        self.reg.close()
        self.tmp.cleanup()

    @staticmethod
    def _stats(shard_id: str, cabinet: str, slot: int):
        merger = StufferMergeService()
        vec = ScaledSpindleVector(
            canonical_key=(cabinet, slot, 1000 + slot, slot, shard_id),
            shard_id=shard_id, cabinet_id=cabinet, spindle_slot=slot, cycle_ts_ms=1000 + slot,
            recipe_version=VERSION, normalized_features=(0.1, -0.2, 0.3, 0.1, -0.1, 0.2),
            target_elasticity=50.0, effective_weight=1.0, channel_valid_mask=(True,) * 6,
            missing_channel_count=0, zero_var_channels=(), accepted=True,
        )
        return merger.reduce_vectors([vec], recipe_version=VERSION)

    def test_triple_key_commit_and_scoped_mark(self) -> None:
        st_a1 = self._stats("DUP", "CAB-A1", 1)
        st_a2 = self._stats("DUP", "CAB-A2", 2)
        st_b1 = self._stats("DUP", "CAB-B1", 3)
        state = CrimpModelState(VERSION, 1, (0.2,) * 6, 48.5, 3, 3.0)
        self.reg.commit_batch_update(
            "B-A", "d-a", 0, state,
            [("DUP", "CAB-A1", st_a1), ("DUP", "CAB-A2", st_a2)], {},
        )
        self.reg.commit_batch_update("B-B", "d-b", 1, state, [("DUP", "CAB-B1", st_b1)], {})

        version, already = self.reg.mark_shard_retracted("DUP", "x", batch_id="B-A", cabinet_id="CAB-A1")
        self.assertEqual(version, VERSION)
        self.assertFalse(already)
        active = {(e.batch_id, e.shard_id, e.cabinet_id) for e in self.reg.list_active_shards(VERSION)}
        self.assertEqual(active, {("B-A", "DUP", "CAB-A2"), ("B-B", "DUP", "CAB-B1")})

        _, already_again = self.reg.mark_shard_retracted("DUP", "x", batch_id="B-A", cabinet_id="CAB-A1")
        self.assertTrue(already_again)

    def test_legacy_pair_entries_and_unique_bare_mark_remain_supported(self) -> None:
        st = self._stats("SH-UNIQ", "CAB-1", 1)
        state = CrimpModelState(VERSION, 1, (0.2,) * 6, 48.5, 1, 1.0)
        self.reg.commit_batch_update("B-1", "d-1", 0, state, [("SH-UNIQ", st)], {})
        version, already = self.reg.mark_shard_retracted("SH-UNIQ", "old-style")
        self.assertEqual(version, VERSION)
        self.assertFalse(already)
        self.assertEqual([e.shard_id for e in self.reg.list_active_shards(VERSION)], [])

    def test_legacy_primary_key_schema_is_migrated_to_box_scope(self) -> None:
        import sqlite3

        legacy_path = Path(self.tmp.name) / "legacy.sqlite"
        conn = sqlite3.connect(legacy_path)
        conn.executescript(
            """
            CREATE TABLE recipe_versions (recipe_version TEXT PRIMARY KEY, label TEXT NOT NULL, spec_json TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE model_head (recipe_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, state_json TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE model_checkpoints (id INTEGER PRIMARY KEY AUTOINCREMENT, recipe_version TEXT NOT NULL, revision INTEGER NOT NULL, state_json TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE batch_receipts (batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, recipe_version TEXT NOT NULL, revision INTEGER NOT NULL, sample_count INTEGER NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE shard_ledger (shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, recipe_version TEXT NOT NULL, status TEXT NOT NULL, sample_count INTEGER NOT NULL, stats_json TEXT NOT NULL, retracted_reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, retracted_at TEXT NOT NULL DEFAULT '', PRIMARY KEY (shard_id, batch_id));
            """
        )
        stats = self._stats("OLD-SH", "CAB-OLD", 7)
        conn.execute(
            "INSERT INTO shard_ledger (shard_id, batch_id, recipe_version, status, sample_count, stats_json, created_at) "
            "VALUES (?, ?, ?, 'active', ?, ?, '2026-01-01T00:00:00+00:00')",
            ("OLD-SH", "OLD-B", VERSION, stats.sample_count, json.dumps(stats.to_serializable())),
        )
        conn.commit()
        conn.close()

        migrated = TowRegistryService(legacy_path)
        try:
            columns = {r[1] for r in migrated._conn.execute("PRAGMA table_info(shard_ledger)")}
            self.assertIn("cabinet_id", columns)
            entries = migrated.list_active_shards(VERSION)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].shard_id, "OLD-SH")
            self.assertEqual(entries[0].batch_id, "OLD-B")
            self.assertEqual(entries[0].cabinet_id, "")
            _ver, already = migrated.mark_shard_retracted("OLD-SH", "migration_check")
            self.assertFalse(already)
            self.assertEqual(migrated.summary().retracted_shard_count, 1)
        finally:
            migrated.close()


def _http_json(url: str, method: str = "GET", payload: dict | list | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib_request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib_request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestScopedRetractHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "api_scoped.sqlite")
        self.server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.pipe: AcetateCrimpPipeline = self.server.pipeline
        batch_a, batch_b = collision_batches()
        self.pipe.align_and_commit_batch("HTTP-A", batch_a, VERSION, micro_batch_size=2)
        self.pipe.align_and_commit_batch("HTTP-B", batch_b, VERSION, micro_batch_size=2)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)
        self.tmp_dir.cleanup()

    def test_http_scoped_retract_with_alias_fields(self) -> None:
        code, body = _http_json(
            f"{self.base_url}/acetate/shards/retract",
            method="POST",
            payload={"batch": "HTTP-A", "shard": "DUP-07", "box_id": "CAB-A1", "reason": "http_scope"},
        )
        self.assertEqual(code, 200, body)
        self.assertEqual(body["retraction"]["batch_id"], "HTTP-A")
        self.assertEqual(body["retraction"]["cabinet_id"], "CAB-A1")
        statuses = {
            (r["batch_id"], r["shard_id"], r["cabinet_id"]): r["status"]
            for r in self.pipe.registry._conn.execute("SELECT batch_id, shard_id, cabinet_id, status FROM shard_ledger")
        }
        self.assertEqual(statuses[("HTTP-A", "DUP-07", "CAB-A1")], "retracted")
        self.assertEqual(statuses[("HTTP-A", "DUP-07", "CAB-A2")], "active")
        self.assertEqual(statuses[("HTTP-B", "DUP-07", "CAB-B1")], "active")

        expected = clean_rerun_weights(
            [("HTTP-A", collision_batches()[0]), ("HTTP-B", collision_batches()[1])],
            excluded={("CAB-A1", "DUP-07")},
        )
        assert_weights_close(self, body["head_state"]["weights"], expected, places=8)

    def test_http_unscoped_collision_returns_conflict(self) -> None:
        code, body = _http_json(
            f"{self.base_url}/acetate/shards/retract",
            method="POST",
            payload={"shard_id": "DUP-07"},
        )
        self.assertEqual(code, 409)
        self.assertEqual(body["error"], "shard_scope_ambiguous")

    def test_http_bulk_route_atomic(self) -> None:
        payload = {
            "reason": "http_bulk",
            "targets": [
                {"batch_id": "HTTP-A", "shard_id": "DUP-07", "cabinet_id": "CAB-A2"},
                {"batch_id": "HTTP-B", "shard_id": "DUP-07", "cabinet_id": "CAB-B1"},
            ],
        }
        code, body = _http_json(f"{self.base_url}/acetate/shards/retract-batch", method="POST", payload=payload)
        self.assertEqual(code, 200, body)
        self.assertEqual(body["retraction_count"], 2)
        self.assertEqual(body["new_revision"], body["previous_revision"] + 1)
        statuses = {
            (r["batch_id"], r["shard_id"], r["cabinet_id"]): r["status"]
            for r in self.pipe.registry._conn.execute("SELECT batch_id, shard_id, cabinet_id, status FROM shard_ledger")
        }
        self.assertEqual(statuses[("HTTP-A", "DUP-07", "CAB-A2")], "retracted")
        self.assertEqual(statuses[("HTTP-B", "DUP-07", "CAB-B1")], "retracted")
        # The previously targeted CAB-A1 is still active in this fresh server setup.
        self.assertEqual(statuses[("HTTP-A", "DUP-07", "CAB-A1")], "active")

    def test_http_concurrent_retractions_converge(self) -> None:
        # Add two more colliding batches so four concurrent requests target four boxes.
        for b in range(2):
            bid = f"HTTP-C{b}"
            readings = [
                make_reading(f"CAB-C{b}-0", f"CDUP-{b}", s + 1, b * 10 + s, 50.0 + s) for s in range(3)
            ] + [make_reading(f"CAB-C{b}-1", f"CDUP-{b}", s + 1, b * 10 + 5 + s, 51.0 + s) for s in range(3)]
            self.pipe.align_and_commit_batch(bid, readings, VERSION, micro_batch_size=2)

        targets = [
            ("HTTP-A", "DUP-07", "CAB-A1"),
            ("HTTP-A", "DUP-07", "CAB-A2"),
            ("HTTP-B", "DUP-07", "CAB-B1"),
            ("HTTP-C0", "CDUP-0", "CAB-C0-0"),
            ("HTTP-C1", "CDUP-1", "CAB-C1-0"),
        ]

        def post(target: tuple[str, str, str]):
            batch_id, shard_id, cabinet_id = target
            return _http_json(
                f"{self.base_url}/acetate/shards/retract",
                method="POST",
                payload={"batch_id": batch_id, "shard_id": shard_id, "cabinet_id": cabinet_id},
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            responses = list(pool.map(post, targets))
        self.assertTrue(all(code == 200 for code, _body in responses), responses)

        final_head = self.pipe.registry.get_head_state(VERSION)
        assert final_head is not None
        # Every targeted row is retracted exactly once; no weight refund is lost.
        for batch_id, shard_id, cabinet_id in targets:
            row = self.pipe.registry._conn.execute(
                "SELECT status FROM shard_ledger WHERE batch_id=? AND shard_id=? AND cabinet_id=?",
                (batch_id, shard_id, cabinet_id),
            ).fetchone()
            self.assertEqual(row["status"], "retracted")

        # Reference: fresh pipeline with all five boxes removed at source.
        specs = [
            ("HTTP-A", collision_batches()[0]),
            ("HTTP-B", collision_batches()[1]),
        ]
        for b in range(2):
            readings = [
                make_reading(f"CAB-C{b}-0", f"CDUP-{b}", s + 1, b * 10 + s, 50.0 + s) for s in range(3)
            ] + [make_reading(f"CAB-C{b}-1", f"CDUP-{b}", s + 1, b * 10 + 5 + s, 51.0 + s) for s in range(3)]
            specs.append((f"HTTP-C{b}", readings))
        excluded = {("CAB-A1", "DUP-07"), ("CAB-A2", "DUP-07"), ("CAB-B1", "DUP-07"),
                    ("CAB-C0-0", "CDUP-0"), ("CAB-C1-0", "CDUP-1")}
        expected = clean_rerun_weights(specs, excluded=excluded)
        assert_weights_close(self, final_head.weights, expected, places=6)


class TestCliRetractCommand(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "cli_retract.sqlite")
        pipe = AcetateCrimpPipeline(db_path=self.db_path)
        try:
            readings = collision_batches()[0]
            pipe.align_and_commit_batch("CLI-A", readings, VERSION, micro_batch_size=2)
        finally:
            pipe.close()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(argv)
        return rc, json.loads(buf.getvalue())

    def test_cli_scoped_retract_and_idempotent_replay(self) -> None:
        rc, out = self._run_cli([
            "retract", "--db", self.db_path, "--shard", "DUP-07",
            "--batch-id", "CLI-A", "--box-id", "CAB-A1", "--reason", "cli_test",
        ])
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["retraction"]["batch_id"], "CLI-A")
        self.assertEqual(out["retraction"]["cabinet_id"], "CAB-A1")
        self.assertFalse(out["retraction"]["already_retracted"])
        self.assertEqual(out["retraction"]["new_revision"], 2)

        rc2, out2 = self._run_cli([
            "retract", "--db", self.db_path, "--shard", "DUP-07",
            "--batch", "CLI-A", "--cabinet", "CAB-A1",
        ])
        self.assertEqual(rc2, 0, out2)
        self.assertTrue(out2["retraction"]["already_retracted"])

    def test_cli_unscoped_collision_returns_error_exit_code(self) -> None:
        rc, out = self._run_cli(["retract", "--db", self.db_path, "--shard", "DUP-07"])
        self.assertEqual(rc, 2)
        self.assertEqual(out["error"], "ShardScopeAmbiguousError")

    def test_cli_bulk_targets_json(self) -> None:
        targets = json.dumps([
            {"shard_id": "DUP-07", "batch_id": "CLI-A", "cabinet_id": "CAB-A1"},
            {"shard_id": "DUP-07", "batch_id": "CLI-A", "cabinet_id": "CAB-A2"},
        ])
        rc, out = self._run_cli(["retract", "--db", self.db_path, "--targets-json", targets])
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["retraction_count"], 2)
        self.assertEqual(out["new_revision"], 2)


if __name__ == "__main__":
    unittest.main()
