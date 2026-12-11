from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from acetate_crimp_eq.crimp_stepper.contracts import CrimpModelState
from acetate_crimp_eq.stuffer_merge.contracts import ShardStatistics


class IdempotencyConflictError(RuntimeError):
    """Raised when a batch_id is reused with a mismatched canonical payload digest."""


class OptimisticLockConflictError(RuntimeError):
    """Raised when a concurrent writer updated the recipe head revision first."""


class ShardNotFoundError(KeyError):
    """Raised when attempting to retract a shard absent from the ledger."""


class ShardScopeAmbiguousError(RuntimeError):
    """Raised when a bare shard_id matches several batch/box locations.

    Retraction must be scoped to ``(batch_id, shard_id, cabinet_id)`` so that
    same-numbered healthy shards in other batches (or sibling boxes in the same
    batch) are never withdrawn as collateral damage.
    """


@dataclass(frozen=True)
class ShardTarget:
    """Precise physical shard location: a shard number inside a batch's cabinet/box position."""

    shard_id: str
    batch_id: str | None = None
    cabinet_id: str | None = None

    def scope_key(self) -> tuple[str, str, str]:
        return (self.batch_id or "", self.shard_id, self.cabinet_id or "")

    def describe(self) -> str:
        batch = self.batch_id or "*"
        cabinet = self.cabinet_id or "*"
        return f"batch={batch!r} cabinet={cabinet!r} shard={self.shard_id!r}"


@dataclass(frozen=True)
class BatchReceipt:
    batch_id: str
    payload_digest: str
    recipe_version: str
    revision: int
    sample_count: int
    replayed: bool
    result_summary: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class CheckpointRecord:
    recipe_version: str
    revision: int
    state: CrimpModelState
    reason: str
    created_at: str


@dataclass(frozen=True)
class ShardLedgerEntry:
    shard_id: str
    batch_id: str
    recipe_version: str
    status: str
    sample_count: int
    statistics: ShardStatistics
    retracted_reason: str = ""
    cabinet_id: str = ""

    @property
    def box_id(self) -> str:
        """Alias for the physical cabinet/box position (箱位)."""
        return self.cabinet_id


@dataclass(frozen=True)
class RetractionRecord:
    shard_id: str
    recipe_version: str
    already_retracted: bool
    active_shards_remaining: int
    previous_revision: int
    new_revision: int
    reason: str
    batch_id: str = ""
    cabinet_id: str = ""


@dataclass(frozen=True)
class RetractionBatchResult:
    """Atomic outcome of scoped retracting one or more ledger shards."""

    recipe_version: str
    targets: tuple[ShardTarget, ...]
    records: tuple[RetractionRecord, ...]
    already_retracted: bool
    active_shards_remaining: int
    previous_revision: int
    new_revision: int
    head_state: CrimpModelState
    applied_at: str = ""


@dataclass(frozen=True)
class RegistrySummary:
    db_path: str
    journal_mode: str
    recipe_versions: tuple[str, ...]
    heads: dict[str, dict[str, Any]]
    total_receipts: int
    active_shard_count: int
    retracted_shard_count: int
    recent_receipts: list[dict[str, Any]] = field(default_factory=list)
