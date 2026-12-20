from __future__ import annotations

import unittest

import numpy as np
import torch

from benchmarks.synthetic_epistasis import (
    make_ground_truth,
    make_dataset,
    interpolation_split,
    regression_metrics,
)
from benchmarks.models import (
    PairwiseRegressor,
    PottsGNNResidualRegressor,
    MLPRegressor,
    ParameterMatchedMLP,
    TrainConfig,
    mlp_param_count,
    hidden_for_param_budget,
    _MLP,
)


def _pairwise_landscape(seed=1):
    gt = make_ground_truth(5, 4, {1: 5, 2: 4}, {1: 1.0, 2: 0.9}, seed=seed)
    data = make_dataset(gt, 600, seed=2)
    return gt, interpolation_split(data, seed=0)


def _higher_order_landscape(seed=1):
    gt = make_ground_truth(6, 4, {1: 6, 2: 4, 3: 3, 4: 1},
                           {1: 1.0, 2: 0.8, 3: 1.2, 4: 1.2}, seed=seed)
    data = make_dataset(gt, 1500, seed=2)
    return gt, interpolation_split(data, seed=0)


class TestParamCounting(unittest.TestCase):
    def test_mlp_param_count_matches_module(self):
        for hidden, depth in [(8, 1), (16, 2), (32, 3)]:
            m = _MLP(in_dim=20, hidden=hidden, depth=depth)
            actual = sum(p.numel() for p in m.parameters())
            self.assertEqual(actual, mlp_param_count(20, hidden, depth))

    def test_hidden_for_param_budget_meets_target(self):
        in_dim, depth, target = 24, 2, 5000
        hidden = hidden_for_param_budget(in_dim, depth, target)
        self.assertGreaterEqual(mlp_param_count(in_dim, hidden, depth), target)
        # One smaller width should fall short (minimality).
        self.assertLess(mlp_param_count(in_dim, hidden - 1, depth), target)


class TestModelBasics(unittest.TestCase):
    def setUp(self):
        self.gt, self.split = _pairwise_landscape()
        self.cfg = TrainConfig(lr=0.05, max_epochs=60, patience=20, seed=0)

    def test_all_models_fit_and_predict_shapes(self):
        A = PairwiseRegressor(5, 4, self.cfg)
        A.fit(self.split)
        B = PottsGNNResidualRegressor(A, hidden_dim=8, n_layers=2, top_k=3, config=self.cfg)
        B.fit(self.split)
        C = MLPRegressor(5, 4, hidden_dim=32, depth=2, config=self.cfg)
        C.fit(self.split)
        D = ParameterMatchedMLP(5, 4, target_parameters=B.n_trainable_parameters,
                                depth=2, config=self.cfg)
        D.fit(self.split)
        for m in (A, B, C, D):
            pred = m.predict(self.split.test.X)
            self.assertEqual(pred.shape, (len(self.split.test),))
            self.assertTrue(np.isfinite(pred).all())
        self.assertGreater(A.n_trainable_parameters, 0)
        self.assertGreaterEqual(D.n_trainable_parameters, B.n_trainable_parameters)

    def test_determinism_same_seed(self):
        m1 = MLPRegressor(5, 4, hidden_dim=32, depth=2, config=self.cfg)
        m1.fit(self.split)
        m2 = MLPRegressor(5, 4, hidden_dim=32, depth=2, config=self.cfg)
        m2.fit(self.split)
        np.testing.assert_allclose(m1.predict(self.split.test.X),
                                   m2.predict(self.split.test.X), atol=1e-6)

    def test_gnn_freezes_base(self):
        A = PairwiseRegressor(5, 4, self.cfg)
        A.fit(self.split)
        B = PottsGNNResidualRegressor(A, hidden_dim=8, n_layers=2, top_k=3, config=self.cfg)
        for p in B.base.potts.parameters():
            self.assertFalse(p.requires_grad)
        self.assertFalse(B.base.bias.requires_grad)

    def test_pairwise_model_fits_pairwise_landscape_well(self):
        A = PairwiseRegressor(5, 4, TrainConfig(lr=0.05, max_epochs=300, patience=40, seed=0))
        A.fit(self.split)
        met = regression_metrics(self.split.test.y_true, A.predict(self.split.test.X))
        # A pairwise model should fit a (mostly) pairwise landscape strongly.
        self.assertGreater(met["pearson"], 0.9)


class TestHigherOrderSeparation(unittest.TestCase):
    """The scientific claim: on higher-order landscapes the MLP beats the
    pairwise models, and the GNN residual does not rescue the pairwise base."""

    def test_mlp_beats_pairwise_and_gnn_on_higher_order(self):
        _, split = _higher_order_landscape()
        cfg = TrainConfig(lr=0.03, max_epochs=300, patience=30, seed=0)
        A = PairwiseRegressor(6, 4, cfg); A.fit(split)
        B = PottsGNNResidualRegressor(A, hidden_dim=16, n_layers=3, top_k=4, config=cfg)
        B.fit(split)
        C = MLPRegressor(6, 4, hidden_dim=128, depth=2, config=cfg); C.fit(split)

        rA = regression_metrics(split.test.y_true, A.predict(split.test.X))["rmse"]
        rB = regression_metrics(split.test.y_true, B.predict(split.test.X))["rmse"]
        rC = regression_metrics(split.test.y_true, C.predict(split.test.X))["rmse"]
        # MLP clearly lower error than the pairwise ceiling...
        self.assertLess(rC, 0.85 * rA)
        # ...and the GNN residual does not materially beat its pairwise base
        # (both are pairwise in the scored sequence).
        self.assertGreater(rB, 0.9 * rA)


if __name__ == "__main__":
    unittest.main()
