from __future__ import annotations

import unittest

import numpy as np

from benchmarks.synthetic_epistasis import (
    GroundTruth,
    InteractionTerm,
    assert_no_combination_leakage,
    assert_no_sequence_leakage,
    extrapolation_split,
    interpolation_split,
    make_dataset,
    make_ground_truth,
    regression_metrics,
    sample_unique_sequences,
    _average_ranks,
    _pearson,
    _spearman,
)


class TestGroundTruthFitness(unittest.TestCase):
    def test_single_additive_term_matches_table_lookup(self):
        table = np.array([1.0, -2.0, 3.0])  # one position, 3 states
        gt = GroundTruth(
            n_positions=1, n_states=3,
            terms=(InteractionTerm((0,), table),), seed=0,
        )
        X = np.array([[0], [1], [2], [1]])
        np.testing.assert_allclose(gt.fitness(X), [1.0, -2.0, 3.0, -2.0])

    def test_pairwise_term_matches_manual_sum(self):
        t1 = InteractionTerm((0,), np.array([0.5, -0.5]))
        pair = np.array([[1.0, -1.0], [2.0, 0.0]])  # 2x2 table on (pos0,pos1)
        t2 = InteractionTerm((0, 1), pair)
        gt = GroundTruth(2, 2, (t1, t2), seed=0)
        X = np.array([[0, 0], [1, 1], [0, 1]])
        expected = [0.5 + 1.0, -0.5 + 0.0, 0.5 + (-1.0)]
        np.testing.assert_allclose(gt.fitness(X), expected)

    def test_order_contributions_sum_to_fitness(self):
        gt = make_ground_truth(
            n_positions=6, n_states=5,
            order_counts={1: 6, 2: 4, 3: 2}, magnitudes={1: 1.0, 2: 0.7, 3: 0.5},
            seed=7,
        )
        rng = np.random.default_rng(1)
        X = rng.integers(0, 5, (50, 6))
        contribs = gt.order_contributions(X)
        total = sum(contribs.values())
        np.testing.assert_allclose(total, gt.fitness(X), atol=1e-9)

    def test_rejects_malformed_or_out_of_range_X(self):
        gt = make_ground_truth(3, 4, {1: 3}, {1: 1.0}, seed=0)
        with self.assertRaises(ValueError):
            gt.fitness(np.zeros((2, 2), dtype=int))     # wrong n_positions
        with self.assertRaises(ValueError):
            gt.fitness(np.array([[0, 0, 4]]))           # state out of range


class TestGroundTruthConstruction(unittest.TestCase):
    def test_reproducible_from_seed(self):
        kw = dict(n_positions=8, n_states=6,
                  order_counts={1: 8, 2: 5, 4: 2},
                  magnitudes={1: 1.0, 2: 0.6, 4: 0.4}, seed=42)
        a = make_ground_truth(**kw)
        b = make_ground_truth(**kw)
        self.assertEqual(a.order_counts, b.order_counts)
        rng = np.random.default_rng(0)
        X = rng.integers(0, 6, (20, 8))
        np.testing.assert_array_equal(a.fitness(X), b.fitness(X))

    def test_requested_orders_are_present(self):
        gt = make_ground_truth(8, 5, {1: 8, 2: 3, 3: 2, 4: 1},
                                {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}, seed=1)
        self.assertEqual(gt.order_counts, {1: 8, 2: 3, 3: 2, 4: 1})
        self.assertEqual(gt.max_order, 4)
        for term in gt.terms:
            self.assertEqual(term.table.shape, (5,) * term.order)

    def test_order_cannot_exceed_positions(self):
        with self.assertRaises(ValueError):
            make_ground_truth(3, 4, {4: 1}, {4: 1.0}, seed=0)

    def test_variance_by_order_is_descriptive(self):
        # Pure additive landscape: order 1 should dominate variance.
        gt = make_ground_truth(6, 5, {1: 6}, {1: 1.0}, seed=3)
        rng = np.random.default_rng(2)
        X = rng.integers(0, 5, (500, 6))
        shares = gt.variance_by_order(X)
        self.assertAlmostEqual(shares[1], 1.0, places=6)


class TestDatasetsAndSplits(unittest.TestCase):
    def setUp(self):
        self.gt = make_ground_truth(
            7, 5, {1: 7, 2: 5, 3: 2}, {1: 1.0, 2: 0.7, 3: 0.5}, seed=11
        )

    def test_sample_unique_sequences_are_unique(self):
        rng = np.random.default_rng(0)
        X = sample_unique_sequences(7, 5, 300, rng)
        keys = {row.tobytes() for row in X}
        self.assertEqual(len(keys), X.shape[0])

    def test_make_dataset_noise_behavior(self):
        clean = make_dataset(self.gt, 200, seed=5, noise_std=0.0)
        np.testing.assert_array_equal(clean.y_obs, clean.y_true)
        noisy = make_dataset(self.gt, 200, seed=5, noise_std=0.5)
        # Same seed+size => same sequences and same exact fitness...
        np.testing.assert_array_equal(noisy.X, clean.X)
        np.testing.assert_allclose(noisy.y_true, clean.y_true)
        # ...but the observed target differs from the exact one.
        self.assertFalse(np.allclose(noisy.y_obs, noisy.y_true))

    def test_interpolation_split_has_no_sequence_leakage(self):
        data = make_dataset(self.gt, 400, seed=9)
        split = interpolation_split(data, seed=0)
        assert_no_sequence_leakage(split)
        self.assertEqual(len(split.train) + len(split.val) + len(split.test), len(data))
        self.assertGreater(len(split.train), 0)
        self.assertGreater(len(split.test), 0)

    def test_extrapolation_split_holds_out_combinations(self):
        data = make_dataset(self.gt, 600, seed=9)
        held = (0, 1)
        split = extrapolation_split(data, held_positions=held, seed=0,
                                    test_combo_fraction=0.3)
        self.assertEqual(split.kind, "extrapolation")
        assert_no_sequence_leakage(split)
        # The defining property: no held-position combination is shared.
        assert_no_combination_leakage(split, held)

    def test_extrapolation_val_combos_subset_of_train(self):
        data = make_dataset(self.gt, 600, seed=9)
        held = (0, 1)
        split = extrapolation_split(data, held_positions=held, seed=1)

        def combos(X):
            return {tuple(int(v) for v in X[i, held]) for i in range(X.shape[0])}

        self.assertTrue(combos(split.val.X).issubset(combos(split.train.X)))
        self.assertTrue(combos(split.test.X).isdisjoint(combos(split.train.X)))

    def test_splits_are_reproducible(self):
        data = make_dataset(self.gt, 300, seed=9)
        s1 = interpolation_split(data, seed=3)
        s2 = interpolation_split(data, seed=3)
        np.testing.assert_array_equal(s1.test.X, s2.test.X)


class TestMetrics(unittest.TestCase):
    def test_matches_scipy(self):
        try:
            from scipy.stats import pearsonr, spearmanr
        except ImportError:
            self.skipTest("scipy not available")
        rng = np.random.default_rng(0)
        a = rng.normal(size=200)
        b = 0.6 * a + 0.4 * rng.normal(size=200)
        m = regression_metrics(a, b)
        self.assertAlmostEqual(m["pearson"], pearsonr(a, b)[0], places=6)
        self.assertAlmostEqual(m["spearman"], spearmanr(a, b)[0], places=6)

    def test_spearman_handles_ties_like_scipy(self):
        try:
            from scipy.stats import spearmanr
        except ImportError:
            self.skipTest("scipy not available")
        a = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0])
        b = np.array([2.0, 2.0, 2.0, 1.0, 5.0, 5.0, 9.0])
        self.assertAlmostEqual(_spearman(a, b), spearmanr(a, b)[0], places=6)

    def test_average_ranks_ties(self):
        np.testing.assert_allclose(_average_ranks([10.0, 10.0, 20.0]), [0.5, 0.5, 2.0])

    def test_rmse_mae_values(self):
        y = np.array([1.0, 2.0, 3.0])
        p = np.array([1.0, 2.0, 5.0])  # one error of 2
        m = regression_metrics(y, p)
        self.assertAlmostEqual(m["mae"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(m["rmse"], (4.0 / 3.0) ** 0.5, places=9)

    def test_degenerate_correlation_is_nan(self):
        import math
        m = regression_metrics([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
        self.assertTrue(math.isnan(m["pearson"]))
        self.assertTrue(math.isnan(m["spearman"]))


if __name__ == "__main__":
    unittest.main()
