from __future__ import annotations

import random
import unittest

from acetate_crimp_eq.dope_scaler import ScaledSpindleVector
from acetate_crimp_eq.stuffer_merge import (
    ShardStatistics,
    StufferMergeService,
    extract_centered_moments,
    merge_shard_statistics,
    reduce_large_offset_series,
)


def _vec(
    slot: int,
    feats: tuple[float, ...],
    target: float,
    weight: float = 1.0,
    shard_id: str = "SH-A1",
    recipe: str = "acet-v2.1",
    accepted: bool = True,
) -> ScaledSpindleVector:
    return ScaledSpindleVector(
        canonical_key=("CAB-A1", slot, 1000 + slot, slot, shard_id),
        shard_id=shard_id,
        cabinet_id="CAB-A1",
        spindle_slot=slot,
        cycle_ts_ms=1000 + slot,
        recipe_version=recipe,
        normalized_features=feats,
        target_elasticity=target,
        effective_weight=weight,
        channel_valid_mask=(True,) * len(feats),
        missing_channel_count=0,
        zero_var_channels=(),
        accepted=accepted,
    )


class TestStufferMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.merger = StufferMergeService()

    def test_large_offset_1e9_plus_delta_avoids_cancellation(self) -> None:
        deltas = [0.125, 0.25, 0.375, 0.5, 0.625]
        series = [1_000_000_000.0 + d for d in deltas]
        mean_val, var_val = reduce_large_offset_series(series)
        self.assertAlmostEqual(mean_val, 1_000_000_000.375, places=9)
        expected_var = sum((d - 0.375) ** 2 for d in deltas) / len(deltas)
        self.assertAlmostEqual(var_val, expected_var, places=15)

    def test_single_vs_micro_vs_full_vs_shuffled_merge_exact_parity(self) -> None:
        rng = random.Random(42)
        vectors = [
            _vec(
                slot=i,
                feats=tuple(round(rng.uniform(-2.0, 2.0), 6) for _ in range(6)),
                target=round(48.0 + rng.uniform(-5.0, 5.0), 6),
                weight=round(rng.uniform(0.5, 1.5), 6),
                shard_id=f"SH-{(i % 3) + 1}",
            )
            for i in range(1, 25)
        ]

        full_stats = self.merger.reduce_vectors(vectors)
        shuffled = list(vectors)
        random.Random(99).shuffle(shuffled)
        shuf_stats = self.merger.reduce_vectors(shuffled)

        singles = [self.merger.reduce_vectors([v]) for v in shuffled]
        single_snap = self.merger.merge_many(singles)

        chunks = [self.merger.reduce_vectors(shuffled[i : i + 5]) for i in range(0, len(shuffled), 5)]
        chunk_snap = self.merger.merge_many(chunks)

        d_full = self.merger.statistics_digest(full_stats)
        self.assertEqual(d_full, self.merger.statistics_digest(shuf_stats))
        self.assertEqual(d_full, single_snap.canonical_digest)
        self.assertEqual(d_full, chunk_snap.canonical_digest)

        m_full = extract_centered_moments(full_stats)
        m_single = single_snap.moments
        self.assertAlmostEqual(m_full.mean_y, m_single.mean_y, places=12)
        self.assertAlmostEqual(m_full.variance_y, m_single.variance_y, places=12)

    def test_merge_is_commutative_and_associative_across_anchors(self) -> None:
        a = self.merger.reduce_vectors([_vec(1, (1.0, -0.5, 0.2, 0.0, 0.3, 0.4), 50.0, 1.2, "SH-1")])
        b = self.merger.reduce_vectors([_vec(2, (-0.8, 1.4, -0.3, 0.7, -0.2, 0.9), 54.5, 0.9, "SH-2")])
        c = self.merger.reduce_vectors([_vec(3, (0.4, 0.2, 1.1, -0.6, 0.5, -0.3), 47.2, 1.1, "SH-3")])

        ab_c = merge_shard_statistics(merge_shard_statistics(a, b), c)
        a_bc = merge_shard_statistics(a, merge_shard_statistics(b, c))
        cb_a = merge_shard_statistics(merge_shard_statistics(c, b), a)

        self.assertEqual(self.merger.statistics_digest(ab_c), self.merger.statistics_digest(a_bc))
        self.assertEqual(self.merger.statistics_digest(ab_c), self.merger.statistics_digest(cb_a))

    def test_rejected_or_zero_weight_vectors_contribute_zero(self) -> None:
        v_ok = _vec(1, (0.5, -0.5, 0.1, 0.2, 0.3, -0.1), 52.0, weight=1.5, accepted=True)
        v_pad = _vec(2, (99.0, 99.0, 99.0, 99.0, 99.0, 99.0), 999.0, weight=0.0, accepted=False)
        st_clean = self.merger.reduce_vectors([v_ok])
        st_mixed = self.merger.reduce_vectors([v_ok, v_pad])
        self.assertEqual(st_clean.sample_count, 1)
        self.assertEqual(self.merger.statistics_digest(st_clean), self.merger.statistics_digest(st_mixed))

    def test_cross_version_merge_raises_error(self) -> None:
        s1 = self.merger.reduce_vectors([_vec(1, (0.1,) * 6, 50.0, recipe="acet-v2.1")])
        s2 = self.merger.reduce_vectors([_vec(2, (0.2,) * 6, 52.0, recipe="acet-v2.2")])
        with self.assertRaises(ValueError):
            merge_shard_statistics(s1, s2)

    def test_serialization_roundtrip_preserves_decimal_precision(self) -> None:
        st = self.merger.reduce_vectors(
            [
                _vec(1, (0.123456789, -0.5, 0.3, 0.4, -0.2, 0.8), 1_000_000_000.00125, weight=1.1),
                _vec(2, (-0.987654321, 0.7, -0.1, 0.2, 0.6, -0.4), 1_000_000_000.00375, weight=0.9),
            ]
        )
        restored = ShardStatistics.from_serializable(st.to_serializable())
        self.assertEqual(self.merger.statistics_digest(st), self.merger.statistics_digest(restored))
        self.assertEqual(st.total_weight, restored.total_weight)

    def test_empty_merge_many_returns_zero_moments(self) -> None:
        snap = self.merger.merge_many([], recipe_version="acet-v2.1", feature_dim=6)
        self.assertEqual(snap.statistics.sample_count, 0)
        self.assertEqual(snap.moments.total_weight, 0.0)
        self.assertEqual(snap.merged_shard_count, 0)


if __name__ == "__main__":
    unittest.main()
