from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from acetate_crimp_eq.crimp_stepper.contracts import CrimpModelState
from acetate_crimp_eq.stuffer_merge.contracts import ShardStatistics

from .contracts import (
    BatchReceipt,
    CheckpointRecord,
    IdempotencyConflictError,
    OptimisticLockConflictError,
    RegistrySummary,
    ShardLedgerEntry,
    ShardNotFoundError,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS recipe_versions (
    recipe_version TEXT PRIMARY KEY, label TEXT NOT NULL, spec_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_head (
    recipe_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, state_json TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT, recipe_version TEXT NOT NULL, revision INTEGER NOT NULL,
    state_json TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_receipts (
    batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, recipe_version TEXT NOT NULL,
    revision INTEGER NOT NULL, sample_count INTEGER NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shard_ledger (
    shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, recipe_version TEXT NOT NULL, status TEXT NOT NULL,
    sample_count INTEGER NOT NULL, stats_json TEXT NOT NULL, retracted_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, retracted_at TEXT NOT NULL DEFAULT '', PRIMARY KEY (shard_id, batch_id)
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TowRegistryService:
    """SQLite WAL registry managing recipe versions, idempotent receipts, optimistic locks, and shard rollback."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON")
            cur.execute("PRAGMA busy_timeout = 5000")
            mode_row = cur.execute("PRAGMA journal_mode = WAL" if self._db_path != ":memory:" else "PRAGMA journal_mode").fetchone()
            cur.executescript(_SCHEMA_SQL)
            self._conn.commit()
            return str(mode_row[0]).lower() if mode_row else "memory"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def register_recipe_version(
        self, recipe_version: str, label: str, spec_payload: dict[str, Any], initial_state: CrimpModelState
    ) -> None:
        now = _utc_now()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO recipe_versions (recipe_version, label, spec_json, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(recipe_version) DO UPDATE SET label = excluded.label, spec_json = excluded.spec_json",
                (recipe_version, label, json.dumps(spec_payload, ensure_ascii=False), now),
            )
            if cur.execute("SELECT revision FROM model_head WHERE recipe_version = ?", (recipe_version,)).fetchone() is None:
                s_json = json.dumps(initial_state.to_dict(), ensure_ascii=False)
                cur.execute(
                    "INSERT INTO model_head (recipe_version, revision, state_json, updated_at) VALUES (?, ?, ?, ?)",
                    (recipe_version, initial_state.revision, s_json, now),
                )
                cur.execute(
                    "INSERT INTO model_checkpoints (recipe_version, revision, state_json, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                    (recipe_version, initial_state.revision, s_json, "baseline_init", now),
                )
            self._conn.commit()

    def get_head_state(self, recipe_version: str) -> CrimpModelState | None:
        with self._lock:
            row = self._conn.execute("SELECT state_json FROM model_head WHERE recipe_version = ?", (recipe_version,)).fetchone()
            return None if row is None else CrimpModelState.from_dict(json.loads(row["state_json"]))

    def lookup_receipt(self, batch_id: str, payload_digest: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            stored_digest = str(row["payload_digest"])
            if stored_digest != payload_digest:
                raise IdempotencyConflictError(f"Batch {batch_id} already committed with digest {stored_digest[:12]}")
            return BatchReceipt(
                str(row["batch_id"]), stored_digest, str(row["recipe_version"]), int(row["revision"]),
                int(row["sample_count"]), True, json.loads(row["result_json"]), str(row["created_at"]),
            )

    def _update_head_and_checkpoint(
        self, cur: sqlite3.Cursor, expected_rev: int, state: CrimpModelState, reason: str, now: str
    ) -> None:
        s_json = json.dumps(state.to_dict(), ensure_ascii=False)
        cur.execute(
            "UPDATE model_head SET revision = ?, state_json = ?, updated_at = ? WHERE recipe_version = ? AND revision = ?",
            (state.revision, s_json, now, state.recipe_version, expected_rev),
        )
        if cur.rowcount != 1:
            self._conn.rollback()
            actual = self.get_head_state(state.recipe_version)
            raise OptimisticLockConflictError(
                f"Optimistic lock failed for {state.recipe_version}: expected {expected_rev}, actual {actual.revision if actual else -1}"
            )
        cur.execute(
            "INSERT INTO model_checkpoints (recipe_version, revision, state_json, reason, created_at) VALUES (?, ?, ?, ?, ?)",
            (state.recipe_version, state.revision, s_json, reason, now),
        )

    def commit_batch_update(
        self, batch_id: str, payload_digest: str, expected_revision: int, new_state: CrimpModelState,
        shard_entries: Sequence[tuple[str, ShardStatistics]], result_summary: dict[str, Any],
        checkpoint_reason: str = "micro_batch_commit",
    ) -> BatchReceipt:
        now = _utc_now()
        with self._lock:
            existing = self.lookup_receipt(batch_id, payload_digest)
            if existing is not None:
                return existing
            cur = self._conn.cursor()
            self._update_head_and_checkpoint(cur, expected_revision, new_state, checkpoint_reason, now)
            sample_total = sum(st.sample_count for _, st in shard_entries)
            cur.execute(
                "INSERT INTO batch_receipts (batch_id, payload_digest, recipe_version, revision, sample_count, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_id, payload_digest, new_state.recipe_version, new_state.revision, sample_total, json.dumps(result_summary, ensure_ascii=False), now),
            )
            for shard_id, stats in shard_entries:
                cur.execute(
                    "INSERT OR REPLACE INTO shard_ledger (shard_id, batch_id, recipe_version, status, sample_count, "
                    "stats_json, retracted_reason, created_at, retracted_at) VALUES (?, ?, ?, 'active', ?, ?, '', ?, '')",
                    (shard_id, batch_id, new_state.recipe_version, stats.sample_count, json.dumps(stats.to_serializable(), ensure_ascii=False), now),
                )
            self._conn.commit()
            return BatchReceipt(batch_id, payload_digest, new_state.recipe_version, new_state.revision, sample_total, False, result_summary, now)

    def mark_shard_retracted(self, shard_id: str, reason: str) -> tuple[str, bool]:
        now = _utc_now()
        with self._lock:
            rows = self._conn.execute("SELECT shard_id, recipe_version, status FROM shard_ledger WHERE shard_id = ?", (shard_id,)).fetchall()
            if not rows:
                raise ShardNotFoundError(f"Shard {shard_id} not found in ledger")
            already = all(str(r["status"]) == "retracted" for r in rows)
            if not already:
                self._conn.execute(
                    "UPDATE shard_ledger SET status = 'retracted', retracted_reason = ?, retracted_at = ? WHERE shard_id = ? AND status = 'active'",
                    (reason, now, shard_id),
                )
                self._conn.commit()
            return str(rows[0]["recipe_version"]), already

    def list_active_shards(self, recipe_version: str) -> list[ShardLedgerEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT shard_id, batch_id, recipe_version, status, sample_count, stats_json, retracted_reason "
                "FROM shard_ledger WHERE recipe_version = ? AND status = 'active' ORDER BY created_at ASC, batch_id ASC, shard_id ASC",
                (recipe_version,),
            ).fetchall()
            return [
                ShardLedgerEntry(
                    str(r["shard_id"]), str(r["batch_id"]), str(r["recipe_version"]), str(r["status"]),
                    int(r["sample_count"]), ShardStatistics.from_serializable(json.loads(r["stats_json"])), str(r["retracted_reason"]),
                )
                for r in rows
            ]

    def commit_rollback_state(self, expected_revision: int, rolled_back_state: CrimpModelState, reason: str) -> CheckpointRecord:
        now = _utc_now()
        with self._lock:
            self._update_head_and_checkpoint(self._conn.cursor(), expected_revision, rolled_back_state, reason, now)
            self._conn.commit()
            return CheckpointRecord(rolled_back_state.recipe_version, rolled_back_state.revision, rolled_back_state, reason, now)

    def list_checkpoints(self, recipe_version: str) -> list[CheckpointRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT recipe_version, revision, state_json, reason, created_at FROM model_checkpoints WHERE recipe_version = ? ORDER BY id ASC",
                (recipe_version,),
            ).fetchall()
            return [
                CheckpointRecord(str(r["recipe_version"]), int(r["revision"]), CrimpModelState.from_dict(json.loads(r["state_json"])), str(r["reason"]), str(r["created_at"]))
                for r in rows
            ]

    def summary(self, recent_limit: int = 10) -> RegistrySummary:
        with self._lock:
            vers = tuple(str(r["recipe_version"]) for r in self._conn.execute("SELECT recipe_version FROM recipe_versions ORDER BY recipe_version ASC"))
            heads = {str(r["recipe_version"]): {**json.loads(r["state_json"]), "updated_at": str(r["updated_at"])} for r in self._conn.execute("SELECT recipe_version, state_json, updated_at FROM model_head")}
            total_receipts = int(self._conn.execute("SELECT COUNT(*) FROM batch_receipts").fetchone()[0])
            active_shards = int(self._conn.execute("SELECT COUNT(*) FROM shard_ledger WHERE status = 'active'").fetchone()[0])
            retracted_shards = int(self._conn.execute("SELECT COUNT(*) FROM shard_ledger WHERE status = 'retracted'").fetchone()[0])
            recent = [dict(r) for r in self._conn.execute(
                "SELECT batch_id, payload_digest, recipe_version, revision, sample_count, created_at FROM batch_receipts ORDER BY rowid DESC LIMIT ?",
                (recent_limit,),
            )]
            return RegistrySummary(self._db_path, self._journal_mode, vers, heads, total_receipts, active_shards, retracted_shards, recent)
