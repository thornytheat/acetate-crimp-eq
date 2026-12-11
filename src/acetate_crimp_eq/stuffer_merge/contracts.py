from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class ShardStatistics:
    recipe_version: str
    feature_dim: int
    sample_count: int
    total_weight: Decimal
    anchor_key: tuple[str, int, int, int, str] | None
    anchor_x: tuple[Decimal, ...]
    anchor_y: Decimal
    sum_w_dx: tuple[Decimal, ...]
    sum_w_dxdx: tuple[tuple[Decimal, ...], ...]
    sum_w_dy: Decimal
    sum_w_dxdy: tuple[Decimal, ...]
    sum_w_dydy: Decimal
    shard_ids: tuple[str, ...]

    @classmethod
    def empty(cls, recipe_version: str, feature_dim: int) -> ShardStatistics:
        z = Decimal(0)
        z_vec = (z,) * feature_dim
        return cls(recipe_version, feature_dim, 0, z, None, z_vec, z, z_vec, (z_vec,) * feature_dim, z, z_vec, z, ())

    def to_serializable(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "feature_dim": self.feature_dim,
            "sample_count": self.sample_count, "total_weight": str(self.total_weight),
            "anchor_key": list(self.anchor_key) if self.anchor_key is not None else None,
            "anchor_x": [str(v) for v in self.anchor_x], "anchor_y": str(self.anchor_y),
            "sum_w_dx": [str(v) for v in self.sum_w_dx],
            "sum_w_dxdx": [[str(c) for c in row] for row in self.sum_w_dxdx],
            "sum_w_dy": str(self.sum_w_dy), "sum_w_dxdy": [str(v) for v in self.sum_w_dxdy],
            "sum_w_dydy": str(self.sum_w_dydy), "shard_ids": list(self.shard_ids),
        }

    @classmethod
    def from_serializable(cls, raw: dict[str, Any]) -> ShardStatistics:
        ak = raw.get("anchor_key")
        anchor_key = (str(ak[0]), int(ak[1]), int(ak[2]), int(ak[3]), str(ak[4])) if ak is not None else None
        return cls(
            str(raw["recipe_version"]), int(raw["feature_dim"]), int(raw["sample_count"]),
            Decimal(str(raw["total_weight"])), anchor_key,
            tuple(Decimal(str(v)) for v in raw["anchor_x"]), Decimal(str(raw["anchor_y"])),
            tuple(Decimal(str(v)) for v in raw["sum_w_dx"]),
            tuple(tuple(Decimal(str(c)) for c in row) for row in raw["sum_w_dxdx"]),
            Decimal(str(raw["sum_w_dy"])), tuple(Decimal(str(v)) for v in raw["sum_w_dxdy"]),
            Decimal(str(raw["sum_w_dydy"])), tuple(str(s) for s in raw.get("shard_ids", ())),
        )


@dataclass(frozen=True)
class CenteredMoments:
    sample_count: int
    total_weight: float
    mean_x: tuple[float, ...]
    variance_x: tuple[float, ...]
    mean_y: float
    variance_y: float


@dataclass(frozen=True)
class StufferMergeSnapshot:
    statistics: ShardStatistics
    moments: CenteredMoments
    merged_shard_count: int
    canonical_digest: str
