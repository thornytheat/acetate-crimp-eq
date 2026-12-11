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
    """Raised when attempting to retract a shard_id absent from the ledger."""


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


@dataclass(frozen=True)
class RetractionRecord:
    shard_id: str
    recipe_version: str
    already_retracted: bool
    active_shards_remaining: int
    previous_revision: int
    new_revision: int
    reason: str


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
