from __future__ import annotations

import unittest

from benchmarks.compare import (
    ConditionSpec,
    default_conditions,
    run_once,
    aggregate,
    format_table,
    MODEL_ORDER,
)
from benchmarks.models import TrainConfig


def _tiny_spec() -> ConditionSpec:
    return ConditionSpec(
        name="tiny",
        n_positions=5,
        n_states=4,
        order_counts={1: 5, 2: 3, 3: 2},
        magnitudes={1: 1.0, 2: 0.8, 3: 1.0},
        n_samples=400,
        gnn_hidden=8, gnn_layers=2, gnn_top_k=3, mlp_hidden=32, mlp_depth=2,
    )


_FAST = TrainConfig(lr=0.05, max_epochs=40, patience=15)


class TestRunOnce(unittest.TestCase):
    def test_interpolation_run_structure(self):
        res = run_once(_tiny_spec(), "interpolation", seed=0, train_config=_FAST)
        self.assertEqual(res.split_kind, "interpolation")
        self.assertIsNone(res.held_positions)
        self.assertEqual(set(res.metrics), set(MODEL_ORDER))
        for mets in res.metrics.values():
            self.assertEqual(set(mets), {"pearson", "spearman", "rmse", "mae"})
        self.assertEqual(res.n_train + res.n_val + res.n_test,
                         sum(1 for _ in range(res.n_train + res.n_val + res.n_test)))
        # D is matched to B's parameter budget.
        self.assertGreaterEqual(res.params["D:param-matched-mlp"], res.params["B:potts+gnn"])

    def test_extrapolation_run_has_held_positions(self):
        res = run_once(_tiny_spec(), "extrapolation", seed=0, train_config=_FAST)
        self.assertEqual(res.split_kind, "extrapolation")
        self.assertIsNotNone(res.held_positions)
        self.assertGreaterEqual(len(res.held_positions), 2)

    def test_run_is_reproducible(self):
        a = run_once(_tiny_spec(), "interpolation", seed=1, train_config=_FAST)
        b = run_once(_tiny_spec(), "interpolation", seed=1, train_config=_FAST)
        self.assertEqual(a.metrics, b.metrics)
        self.assertEqual(a.variance_by_order, b.variance_by_order)

    def test_different_seeds_differ(self):
        a = run_once(_tiny_spec(), "interpolation", seed=1, train_config=_FAST)
        b = run_once(_tiny_spec(), "interpolation", seed=2, train_config=_FAST)
        # Different ground-truth seed => different landscape => different metrics.
        self.assertNotEqual(a.metrics, b.metrics)


class TestAggregation(unittest.TestCase):
    def test_aggregate_and_table(self):
        spec = _tiny_spec()
        results = [run_once(spec, "interpolation", seed=s, train_config=_FAST) for s in (0, 1)]
        aggs = aggregate(results, "pearson")
        # 4 models x 1 condition x 1 split.
        self.assertEqual(len(aggs), 4)
        for a in aggs:
            self.assertEqual(a.n_seeds, 2)
            self.assertEqual(len(a.values), 2)
        table = format_table(results, "pearson")
        self.assertIn("A:pairwise", table)
        self.assertIn("tiny", table)


class TestDefaultConditions(unittest.TestCase):
    def test_ladder_has_expected_orders(self):
        conds = {c.name: c for c in default_conditions()}
        self.assertEqual(set(conds), {"pairwise_only", "third_order", "fourth_order", "mixed_orders"})
        self.assertEqual(max(conds["fourth_order"].order_counts), 4)
        self.assertNotIn(3, conds["pairwise_only"].order_counts)


if __name__ == "__main__":
    unittest.main()
