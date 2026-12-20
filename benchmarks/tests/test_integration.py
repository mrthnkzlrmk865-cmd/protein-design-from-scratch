from __future__ import annotations

import unittest

import numpy as np

from benchmarks.compare import ConditionSpec, run_once, format_table, make_split
from benchmarks.models import TrainConfig
from benchmarks.validation import leakage_report

_FAST = TrainConfig(lr=0.05, max_epochs=50, patience=15)


def _spec():
    return ConditionSpec(
        "integration", n_positions=6, n_states=4,
        order_counts={1: 6, 2: 4, 3: 2}, magnitudes={1: 1.0, 2: 0.8, 3: 1.0},
        n_samples=500, gnn_hidden=8, gnn_layers=2, gnn_top_k=3,
        mlp_hidden=48, mlp_depth=2,
    )


class TestEndToEnd(unittest.TestCase):
    """Whole pipeline on CPU: generator -> split -> 4 models -> metrics."""

    def test_both_split_kinds_run_cleanly(self):
        spec = _spec()
        for split_kind in ("interpolation", "extrapolation"):
            res = run_once(spec, split_kind, seed=0, train_config=_FAST)
            self.assertEqual(len(res.metrics), 4)
            for mets in res.metrics.values():
                for key in ("pearson", "spearman", "rmse", "mae"):
                    self.assertTrue(np.isfinite(mets[key]), f"{split_kind}:{key}")
            self.assertGreater(res.n_train, 0)
            self.assertGreater(res.n_test, 0)

    def test_variance_decomposition_present(self):
        res = run_once(_spec(), "interpolation", seed=0, train_config=_FAST)
        # Third-order term exists, so order 3 should carry some variance.
        self.assertIn(3, res.variance_by_order)
        self.assertGreater(res.variance_by_order[3], 0.0)

    def test_table_renders(self):
        results = [run_once(_spec(), "interpolation", seed=s, train_config=_FAST) for s in (0, 1)]
        table = format_table(results, "rmse")
        self.assertIn("integration", table)
        self.assertIn("C:mlp", table)

    def test_runs_on_cpu_and_split_has_no_leakage(self):
        # The benchmark must not require a GPU; it runs on whatever device the
        # default tensors use (CPU here), and its splits must be leakage-free.
        spec = _spec()
        split, held = make_split(spec, spec.ground_truth(1), "extrapolation", 1)
        self.assertTrue(leakage_report(split, held)["ok"])
        res = run_once(spec, "interpolation", seed=1, train_config=_FAST)
        self.assertEqual(len(res.metrics), 4)


if __name__ == "__main__":
    unittest.main()
