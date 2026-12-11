from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from collections.abc import Mapping
from typing import Any, Callable, Sequence

from acetate_crimp_eq.crimp_stepper.contracts import CrimpModelState
from acetate_crimp_eq.stuffer_merge.contracts import ShardStatistics

from .contracts import (
    BatchReceipt,
    CheckpointRecord,
    IdempotencyConflictError,
    OptimisticLockConflictError,
    RegistrySummary,
    RetractionBatchResult,
    RetractionRecord,
    ShardLedgerEntry,
    ShardNotFoundError,
    ShardScopeAmbiguousError,
    ShardTarget,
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
    shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, cabinet_id TEXT NOT NULL DEFAULT '',
    recipe_version TEXT NOT NULL, status TEXT NOT NULL,
    sample_count INTEGER NOT NULL, stats_json TEXT NOT NULL, retracted_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, retracted_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (batch_id, shard_id, cabinet_id)
);
"""

_SHARD_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_shard_ledger_shard_id ON shard_ledger(shard_id)",
    "CREATE INDEX IF NOT EXISTS idx_shard_ledger_recipe_status ON shard_ledger(recipe_version, status)",
)

# Rebuild callback: given the recipe version and the remaining active ledger
# entries (post-mark), return the deterministic rebuilt model state (revision
# field is ignored; the registry assigns the next optimistic revision inside the
# same atomic transaction).
RebuildStateFn = Callable[[str, Sequence[ShardLedgerEntry]], CrimpModelState]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class TowRegistryService:
    """SQLite WAL registry managing recipe versions, idempotent receipts, optimistic locks, and scoped shard rollback."""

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
            self._migrate_shard_ledger(cur)
            for index_sql in _SHARD_INDEX_SQL:
                cur.execute(index_sql)
            self._conn.commit()
            return str(mode_row[0]).lower() if mode_row else "memory"

    def _migrate_shard_ledger(self, cur: sqlite3.Cursor) -> None:
        """Upgrade the legacy ``PRIMARY KEY (shard_id, batch_id)`` ledger to the
        box-scoped ``PRIMARY KEY (batch_id, shard_id, cabinet_id)`` identity."""
        columns = {str(row[1]) for row in cur.execute("PRAGMA table_info(shard_ledger)").fetchall()}
        if "cabinet_id" in columns:
            return
        cur.executescript(
            """
            CREATE TABLE shard_ledger_v2 (
                shard_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                cabinet_id TEXT NOT NULL DEFAULT '',
                recipe_version TEXT NOT NULL,
                status TEXT NOT NULL,
                sample_count INTEGER NOT NULL,
                stats_json TEXT NOT NULL,
                retracted_reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                retracted_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (batch_id, shard_id, cabinet_id)
            );
            INSERT INTO shard_ledger_v2 (
                shard_id, batch_id, cabinet_id, recipe_version, status, sample_count,
                stats_json, retracted_reason, created_at, retracted_at
            )
            SELECT shard_id, batch_id, '', recipe_version, status, sample_count,
                   stats_json, retracted_reason, created_at, retracted_at
              FROM shard_ledger;
            DROP TABLE shard_ledger;
            ALTER TABLE shard_ledger_v2 RENAME TO shard_ledger;
            """
        )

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

    @staticmethod
    def _normalize_shard_entry(entry: Any) -> tuple[str, str, ShardStatistics]:
        """Accept legacy ``(shard_id, stats)`` pairs and box-scoped
        ``(shard_id, cabinet_id, stats)`` triples."""
        if isinstance(entry, ShardLedgerEntry):
            return entry.shard_id, entry.cabinet_id, entry.statistics
        if len(entry) == 2 and isinstance(entry[1], ShardStatistics):
            return str(entry[0]), "", entry[1]
        if len(entry) == 3 and isinstance(entry[2], ShardStatistics):
            return str(entry[0]), _blank_to_none(str(entry[1])) or "", entry[2]
        raise TypeError(
            "shard_entries must contain (shard_id, ShardStatistics) or "
            "(shard_id, cabinet_id, ShardStatistics) tuples"
        )

    def commit_batch_update(
        self, batch_id: str, payload_digest: str, expected_revision: int, new_state: CrimpModelState,
        shard_entries: Sequence[tuple[str, ShardStatistics] | tuple[str, str, ShardStatistics]],
        result_summary: dict[str, Any], checkpoint_reason: str = "micro_batch_commit",
    ) -> BatchReceipt:
        now = _utc_now()
        with self._lock:
            existing = self.lookup_receipt(batch_id, payload_digest)
            if existing is not None:
                return existing
            cur = self._conn.cursor()
            self._update_head_and_checkpoint(cur, expected_revision, new_state, checkpoint_reason, now)
            normalized = [self._normalize_shard_entry(entry) for entry in shard_entries]
            sample_total = sum(stats.sample_count for _, _, stats in normalized)
            cur.execute(
                "INSERT INTO batch_receipts (batch_id, payload_digest, recipe_version, revision, sample_count, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_id, payload_digest, new_state.recipe_version, new_state.revision, sample_total, json.dumps(result_summary, ensure_ascii=False), now),
            )
            for shard_id, cabinet_id, stats in normalized:
                cur.execute(
                    "INSERT OR REPLACE INTO shard_ledger (shard_id, batch_id, cabinet_id, recipe_version, status, sample_count, "
                    "stats_json, retracted_reason, created_at, retracted_at) VALUES (?, ?, ?, ?, 'active', ?, ?, '', ?, '')",
                    (shard_id, batch_id, cabinet_id, new_state.recipe_version, stats.sample_count,
                     json.dumps(stats.to_serializable(), ensure_ascii=False), now),
                )
            self._conn.commit()
            return BatchReceipt(batch_id, payload_digest, new_state.recipe_version, new_state.revision, sample_total, False, result_summary, now)

    def _resolve_target_rows(self, cur: sqlite3.Cursor, target: ShardTarget) -> list[sqlite3.Row]:
        """Resolve a scoped target to exactly its ledger row(s).

        A bare ``shard_id`` is accepted only when it identifies a single physical
        location; any collision across batches or cabinet positions raises
        :class:`ShardScopeAmbiguousError` instead of broadening the retraction.
        """
        shard_id = target.shard_id.strip()
        batch_id = _blank_to_none(target.batch_id)
        cabinet_id = _blank_to_none(target.cabinet_id)

        if batch_id is not None and cabinet_id is not None:
            return cur.execute(
                "SELECT rowid AS rowid, * FROM shard_ledger WHERE batch_id = ? AND shard_id = ? AND cabinet_id = ?",
                (batch_id, shard_id, cabinet_id),
            ).fetchall()

        if batch_id is not None:
            rows = cur.execute(
                "SELECT rowid AS rowid, * FROM shard_ledger WHERE batch_id = ? AND shard_id = ?",
                (batch_id, shard_id),
            ).fetchall()
            cabinets = {str(r["cabinet_id"]) for r in rows}
            if len(cabinets) > 1:
                raise ShardScopeAmbiguousError(
                    f"Shard {shard_id!r} in batch {batch_id!r} matches {len(cabinets)} cabinet/box positions "
                    f"{sorted(cabinets)}; pass cabinet_id to retract exactly one box"
                )
            return rows

        if cabinet_id is not None:
            rows = cur.execute(
                "SELECT rowid AS rowid, * FROM shard_ledger WHERE shard_id = ? AND cabinet_id = ?",
                (shard_id, cabinet_id),
            ).fetchall()
            batches = {str(r["batch_id"]) for r in rows}
            if len(batches) > 1:
                raise ShardScopeAmbiguousError(
                    f"Shard {shard_id!r} at cabinet {cabinet_id!r} matches batches {sorted(batches)}; "
                    "pass batch_id to retract exactly one batch"
                )
            return rows

        rows = cur.execute(
            "SELECT rowid AS rowid, * FROM shard_ledger WHERE shard_id = ?", (shard_id,)
        ).fetchall()
        locations = {(str(r["batch_id"]), str(r["cabinet_id"])) for r in rows}
        if len(locations) > 1:
            raise ShardScopeAmbiguousError(
                f"Shard {shard_id!r} matches {len(locations)} ledger locations {sorted(locations)[:8]}; "
                "retraction must be scoped with batch_id and cabinet_id"
            )
        return rows

    @staticmethod
    def _entry_from_row(row: sqlite3.Row) -> ShardLedgerEntry:
        return ShardLedgerEntry(
            str(row["shard_id"]), str(row["batch_id"]), str(row["recipe_version"]), str(row["status"]),
            int(row["sample_count"]), ShardStatistics.from_serializable(json.loads(row["stats_json"])),
            str(row["retracted_reason"]), str(row["cabinet_id"]) if "cabinet_id" in row.keys() else "",
        )

    def _load_active_entries(self, cur: sqlite3.Cursor, recipe_version: str) -> list[ShardLedgerEntry]:
        rows = cur.execute(
            "SELECT shard_id, batch_id, cabinet_id, recipe_version, status, sample_count, stats_json, retracted_reason "
            "FROM shard_ledger WHERE recipe_version = ? AND status = 'active' "
            "ORDER BY created_at ASC, batch_id ASC, shard_id ASC, cabinet_id ASC, rowid ASC",
            (recipe_version,),
        ).fetchall()
        return [self._entry_from_row(r) for r in rows]

    def mark_shard_retracted(
        self, shard_id: str, reason: str, batch_id: str | None = None, cabinet_id: str | None = None
    ) -> tuple[str, bool]:
        """Mark the ledger row(s) of one precise shard target as retracted.

        Legacy two-argument calls keep working for globally unique shard ids.
        Unlike the previous implementation, a scoped/colliding target never
        updates same-number rows belonging to other batches or boxes.
        """
        target = ShardTarget(shard_id=shard_id, batch_id=batch_id, cabinet_id=cabinet_id)
        now = _utc_now()
        with self._lock:
            cur = self._conn.cursor()
            rows = self._resolve_target_rows(cur, target)
            if not rows:
                scope = f" (batch={batch_id!r}, cabinet={cabinet_id!r})" if (batch_id or cabinet_id) else ""
                raise ShardNotFoundError(f"Shard {shard_id} not found in ledger{scope}")
            recipe_version = str(rows[0]["recipe_version"])
            active_rowids = [int(r["rowid"]) for r in rows if str(r["status"]) == "active"]
            already = not active_rowids
            if active_rowids:
                cur.executemany(
                    "UPDATE shard_ledger SET status = 'retracted', retracted_reason = ?, retracted_at = ? "
                    "WHERE rowid = ? AND status = 'active'",
                    [(reason, now, rowid) for rowid in active_rowids],
                )
                self._conn.commit()
            return recipe_version, already

    def list_active_shards(self, recipe_version: str) -> list[ShardLedgerEntry]:
        with self._lock:
            return self._load_active_entries(self._conn.cursor(), recipe_version)

    def retract_shards_atomic(
        self,
        targets: Sequence[ShardTarget],
        reason: str,
        rebuild_state: RebuildStateFn,
    ) -> RetractionBatchResult:
        """Atomically retract scoped targets and apply the rebuilt model head.

        The ledger status transition and the ``model_head`` revision/state update
        (plus its checkpoint) commit in a single SQLite transaction under the
        registry lock. The deterministic rebuild runs against the post-mark active
        snapshot inside the same critical section, so concurrent retractions
        serialize and converge to the state obtained by removing every target and
        rerunning the ledger replay once. A rebuild or CAS failure rolls the whole
        retraction back — the ledger can never show "written off" while the elastic
        weight refund is missing.
        """
        if not targets:
            raise ValueError("at least one retraction target is required")

        normalized: list[ShardTarget] = []
        seen: set[tuple[str, str, str]] = set()
        for raw_target in targets:
            if isinstance(raw_target, ShardTarget):
                target = raw_target
            elif isinstance(raw_target, Mapping):
                target = ShardTarget(
                    shard_id=str(raw_target.get("shard_id") or raw_target.get("shard") or ""),
                    batch_id=_blank_to_none(raw_target.get("batch_id") or raw_target.get("batch")),
                    cabinet_id=_blank_to_none(
                        raw_target.get("cabinet_id") or raw_target.get("cabinet") or raw_target.get("box_id")
                    ),
                )
            else:
                raise TypeError(f"Unsupported retraction target: {type(raw_target).__name__}")
            shard_id = target.shard_id.strip()
            if not shard_id:
                raise ValueError("retraction target shard_id is required")
            key = (target.batch_id or "", shard_id, target.cabinet_id or "")
            if key in seen:
                continue
            seen.add(key)
            normalized.append(ShardTarget(shard_id=shard_id, batch_id=target.batch_id, cabinet_id=target.cabinet_id))

        now = _utc_now()
        with self._lock:
            cur = self._conn.cursor()
            try:
                per_target: list[tuple[ShardTarget, list[sqlite3.Row]]] = []
                all_resolved: list[sqlite3.Row] = []
                for target in normalized:
                    rows = self._resolve_target_rows(cur, target)
                    if not rows:
                        raise ShardNotFoundError(f"Retraction target not found in ledger: {target.describe()}")
                    per_target.append((target, rows))
                    all_resolved.extend(rows)

                recipes = {str(r["recipe_version"]) for r in all_resolved}
                if len(recipes) != 1:
                    raise ValueError(
                        f"All retraction targets must belong to one recipe_version, found {sorted(recipes)}"
                    )
                recipe_version = next(iter(recipes))

                target_already: dict[tuple[str, str, str], bool] = {}
                active_updates: list[tuple[str, str, int]] = []
                for target, rows in per_target:
                    was_active = [r for r in rows if str(r["status"]) == "active"]
                    target_already[target.scope_key()] = not was_active
                    for row in was_active:
                        active_updates.append((reason, now, int(row["rowid"])))

                if active_updates:
                    cur.executemany(
                        "UPDATE shard_ledger SET status = 'retracted', retracted_reason = ?, retracted_at = ? "
                        "WHERE rowid = ? AND status = 'active'",
                        active_updates,
                    )

                active_entries = self._load_active_entries(cur, recipe_version)
                active_remaining = len(active_entries)

                head_row = cur.execute(
                    "SELECT revision, state_json FROM model_head WHERE recipe_version = ?", (recipe_version,)
                ).fetchone()
                if head_row is None:
                    raise RuntimeError(f"model_head for recipe {recipe_version!r} is missing; registry is not seeded")
                previous_revision = int(head_row["revision"])
                current_head = CrimpModelState.from_dict(json.loads(head_row["state_json"]))
                result_revision = previous_revision if not active_updates else previous_revision + 1

                records: list[RetractionRecord] = []
                for target, _rows in per_target:
                    already = target_already[target.scope_key()]
                    records.append(
                        RetractionRecord(
                            shard_id=target.shard_id, recipe_version=recipe_version,
                            already_retracted=already, active_shards_remaining=active_remaining,
                            previous_revision=previous_revision, new_revision=result_revision,
                            reason=reason, batch_id=target.batch_id or "", cabinet_id=target.cabinet_id or "",
                        )
                    )

                if not active_updates:
                    # Every requested target was already retracted: idempotent no-op,
                    # keep the current head and revision untouched.
                    self._conn.commit()
                    return RetractionBatchResult(
                        recipe_version=recipe_version, targets=tuple(normalized), records=tuple(records),
                        already_retracted=True, active_shards_remaining=active_remaining,
                        previous_revision=previous_revision, new_revision=previous_revision,
                        head_state=current_head, applied_at=now,
                    )

                rebuilt = rebuild_state(recipe_version, tuple(active_entries))
                if rebuilt.recipe_version != recipe_version:
                    raise ValueError(
                        f"Rebuilt state recipe {rebuilt.recipe_version!r} does not match ledger recipe {recipe_version!r}"
                    )
                rolled_back = CrimpModelState(
                    recipe_version, previous_revision + 1, rebuilt.weights, rebuilt.bias,
                    rebuilt.cumulative_samples, rebuilt.cumulative_weight,
                )
                checkpoint_reason = (
                    f"retract_shard:{normalized[0].shard_id}:{reason}"
                    if len(normalized) == 1
                    else f"retract_shards:{len(normalized)}:{reason}"
                )
                self._update_head_and_checkpoint(
                    cur, previous_revision, rolled_back, checkpoint_reason, now
                )
                self._conn.commit()
                return RetractionBatchResult(
                    recipe_version=recipe_version, targets=tuple(normalized), records=tuple(records),
                    already_retracted=False, active_shards_remaining=active_remaining,
                    previous_revision=previous_revision, new_revision=rolled_back.revision,
                    head_state=rolled_back, applied_at=now,
                )
            except Exception:
                self._conn.rollback()
                raise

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
