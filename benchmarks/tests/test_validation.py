from __future__ import annotations

import math
import unittest

import numpy as np

from benchmarks.synthetic_epistasis import (
    make_ground_truth, make_dataset, interpolation_split, Dataset, Split,
)
from benchmarks.models import PairwiseRegressor, TrainConfig
from benchmarks.compare import ConditionSpec, run_once
from benchmarks.validation import (
    leakage_report,
    class_balance_report,
    overfitting_gap,
    seed_sensitivity,
    reproducibility_report,
    expressivity_invariants,
)

_FAST = TrainConfig(lr=0.05, max_epochs=60, patience=20)


def _small_split(seed=0):
    gt = make_ground_truth(5, 4, {1: 5, 2: 3}, {1: 1.0, 2: 0.8}, seed=seed)
    data = make_dataset(gt, 400, seed=seed)
    return gt, interpolation_split(data, seed=seed)


class TestLeakageAndBalance(unittest.TestCase):
    def test_leakage_report_ok(self):
        _, split = _small_split()
        rep = leakage_report(split)
        self.assertTrue(rep["ok"])

    def test_leakage_report_detects_injected_overlap(self):
        _, split = _small_split()
        # Corrupt: copy a train row into the test set.
        bad_testX = split.test.X.copy()
        bad_testX[0] = split.train.X[0]
        bad_test = Dataset(bad_testX, split.test.y_true.copy(),
                           split.test.y_obs.copy(), split.test.noise_std)
        bad = Split(split.train, split.val, bad_test, kind="interpolation")
        with self.assertRaises(AssertionError):
            leakage_report(bad)

    def test_class_balance_report_fields(self):
        _, split = _small_split()
        rep = class_balance_report(split, n_states=4)
        self.assertLessEqual(rep["min_state_frequency"], rep["max_state_frequency"])
        self.assertIn("balanced", rep)


class TestOverfittingAndSensitivity(unittest.TestCase):
    def test_overfitting_gap_finite(self):
        _, split = _small_split()
        m = PairwiseRegressor(5, 4, _FAST)
        m.fit(split)
        gap = overfitting_gap(m, split)
        self.assertTrue(math.isfinite(gap["pearson_gap"]))
        self.assertTrue(math.isfinite(gap["rmse_ratio"]))
        # Train is usually at least as good as test.
        self.assertGreaterEqual(gap["train_pearson"] + 1e-6, gap["test_pearson"] - 0.2)

    def test_seed_sensitivity_summary(self):
        spec = ConditionSpec("tiny", 5, 4, {1: 5, 2: 3, 3: 2},
                             {1: 1.0, 2: 0.8, 3: 1.0}, n_samples=400,
                             gnn_hidden=8, gnn_layers=2, gnn_top_k=3,
                             mlp_hidden=32, mlp_depth=2)
        results = [run_once(spec, "interpolation", seed=s, train_config=_FAST) for s in (0, 1)]
        rep = seed_sensitivity(results, "pearson")
        self.assertGreaterEqual(rep["max_std"], 0.0)
        self.assertEqual(len(rep["per_key"]), 4)  # 4 models


class TestReproducibilityAndInvariants(unittest.TestCase):
    def test_reproducibility_report(self):
        spec = ConditionSpec("tiny", 5, 4, {1: 5, 2: 3},
                             {1: 1.0, 2: 0.8}, n_samples=400,
                             gnn_hidden=8, gnn_layers=2, gnn_top_k=3,
                             mlp_hidden=32, mlp_depth=2)
        rep = reproducibility_report(run_once, spec, "interpolation", seed=3, train_config=_FAST)
        self.assertTrue(rep["ok"])

    def test_scientific_invariants_hold(self):
        # Enough budget for the MLP to realize its higher-order advantage.
        cfg = TrainConfig(lr=0.03, max_epochs=250, patience=30)
        common = dict(n_positions=6, n_states=4, n_samples=1200)
        specs = [
            ConditionSpec("pairwise_only", order_counts={1: 6, 2: 4},
                          magnitudes={1: 1.0, 2: 0.9}, **common),
            ConditionSpec("third_order", order_counts={1: 6, 2: 4, 3: 3},
                          magnitudes={1: 1.0, 2: 0.8, 3: 1.2}, **common),
        ]
        results = []
        for spec in specs:
            for seed in (0, 1):
                results.append(run_once(spec, "interpolation", seed, cfg))
        inv = expressivity_invariants(results)
        # GNN residual does not beat the pairwise baseline on either condition.
        self.assertTrue(all(inv["gnn_not_better_than_pairwise"].values()),
                        inv["gnn_not_better_than_pairwise"])
        # MLP beats the pairwise baseline on the higher-order condition.
        self.assertTrue(inv["mlp_beats_pairwise_on_higher_order"]["third_order"],
                        inv["mlp_beats_pairwise_on_higher_order"])


if __name__ == "__main__":
    unittest.main()
