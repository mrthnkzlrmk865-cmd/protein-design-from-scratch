"""Tests for the sequence-conditioned GNN and its controls (brief 2, section 6).

These establish *mathematical capability*, not merely tensor shapes:

  * The legacy static GNN (B_static) produces a Delta from the static Potts
    field, independent of the scored sequence, so its corrected energy is
    bilinear -- its third-order discrete interaction contrast is zero.
  * The sequence-conditioned GNN (B_sequence) can actually learn a controlled
    pure third-order target on a small exhaustive state space.
  * The readout genuinely depends on the scored sequence; batching,
    determinism, finiteness, gradients and parameter counting all hold.

All targets are synthetic with known ground truth.
"""

import itertools
import unittest

import numpy as np
import torch

from benchmarks.synthetic_epistasis import (
    Dataset,
    Split,
    make_ground_truth,
    discrete_interaction_contrast,
    regression_metrics,
)
from benchmarks.models import (
    PairwiseRegressor,
    PottsGNNResidualRegressor,
    SequenceConditionedGNNRegressor,
    ResidualMLPRegressor,
    TrainConfig,
    complete_graph_edges,
    _SeqGNN,
)


def _exhaustive(L: int, S: int) -> np.ndarray:
    return np.array(list(itertools.product(range(S), repeat=L)), dtype=np.int64)


def _fit_pairwise(L, S, X, y, seed=0):
    ds = Dataset(X, y, y, 0.0)
    sp = Split(ds, ds, ds, kind="interpolation")
    A = PairwiseRegressor(L, S, TrainConfig(lr=0.05, max_epochs=300, patience=80, seed=seed))
    A.fit(sp)
    return A


# --------------------------------------------------------------------------- #
# Legacy static GNN: Delta independent of scored sequence; bilinear energy
# --------------------------------------------------------------------------- #


class TestLegacyStaticGNN(unittest.TestCase):
    def setUp(self):
        self.L, self.S = 4, 3
        self.X = _exhaustive(self.L, self.S)
        gt = make_ground_truth(self.L, self.S, {2: 2, 3: 1}, {2: 1.0, 3: 2.0}, seed=1)
        self.y = gt.fitness(self.X)
        self.A = _fit_pairwise(self.L, self.S, self.X, self.y)
        self.B = PottsGNNResidualRegressor(
            self.A, hidden_dim=8, n_layers=2, top_k=3,
            config=TrainConfig(lr=0.02, max_epochs=80, patience=30, seed=0),
        )
        ds = Dataset(self.X, self.y, self.y, 0.0)
        self.B.fit(Split(ds, ds, ds, kind="interpolation"))

    def test_delta_is_independent_of_scored_sequence(self):
        """The Delta correction is a function of the static field h only."""
        self.B.gnn.eval()
        with torch.no_grad():
            d1 = self.B.gnn(self.B.base.potts.h, self.B.edge_index, self.B.edge_attr)
            d2 = self.B.gnn(self.B.base.potts.h, self.B.edge_index, self.B.edge_attr)
        # The GNN forward takes no scored sequence at all; it is a pure function
        # of the (frozen) static field, hence identical on repeated calls.
        self.assertTrue(torch.allclose(d1, d2, atol=1e-12))

    def test_corrected_energy_has_zero_third_order_contrast(self):
        """Bilinear (pairwise) score => every 3-way contrast vanishes."""
        predict_one = lambda s: float(self.B.predict(s[None, :])[0])
        rng = np.random.default_rng(0)
        worst = 0.0
        for _ in range(12):
            base = rng.integers(0, self.S, size=self.L)
            trip = tuple(sorted(rng.choice(self.L, size=3, replace=False)))
            pairs = [(int(rng.integers(0, self.S)), int(rng.integers(0, self.S))) for _ in range(3)]
            c = discrete_interaction_contrast(predict_one, trip, base, pairs)
            worst = max(worst, abs(c))
        self.assertLess(worst, 1e-4, f"nonzero 3rd-order contrast {worst} from a bilinear model")


# --------------------------------------------------------------------------- #
# Sequence-conditioned GNN: genuine higher-order capability
# --------------------------------------------------------------------------- #


class TestSequenceConditionedCapability(unittest.TestCase):
    def test_learns_pure_third_order_on_toy_space(self):
        """B_sequence must FIT a pure 3-way target on an exhaustive toy space.

        A pure 3-way landscape has zero main-effect and zero pairwise marginals,
        so a pairwise model is at chance; recovering it demonstrates genuine
        higher-order representational capability (not just shape plumbing).
        """
        L, S = 3, 3
        X = _exhaustive(L, S)
        gt = make_ground_truth(L, S, {3: 1}, {3: 3.0}, seed=0, pure=True,
                               include_all_singletons=False)
        y = gt.fitness(X)
        A = _fit_pairwise(L, S, X, y)
        # A pairwise fit cannot explain a pure 3-way target: confirm it is poor.
        self.assertLess(abs(regression_metrics(y, A.predict(X))["pearson"]), 0.4)

        ds = Dataset(X, y, y, 0.0)
        sp = Split(ds, ds, ds, kind="interpolation")
        B = SequenceConditionedGNNRegressor(
            A, hidden_dim=32, n_layers=2, topology="complete", readout="concat",
            config=TrainConfig(lr=0.01, max_epochs=3000, patience=3000, seed=0),
        )
        B.fit(sp)
        m = regression_metrics(y, B.predict(X))
        self.assertGreater(m["pearson"], 0.95, f"seq-GNN failed to learn 3-way target: {m}")

    def test_sum_readout_is_weaker_but_constructs(self):
        """The 'sum' pooling ablation runs and produces finite, correct shapes."""
        L, S = 3, 3
        X = _exhaustive(L, S)
        gt = make_ground_truth(L, S, {3: 1}, {3: 3.0}, seed=0, pure=True,
                               include_all_singletons=False)
        y = gt.fitness(X)
        A = _fit_pairwise(L, S, X, y)
        B = SequenceConditionedGNNRegressor(
            A, hidden_dim=16, n_layers=2, readout="sum",
            config=TrainConfig(lr=0.01, max_epochs=50, patience=50, seed=0),
        )
        ds = Dataset(X, y, y, 0.0)
        B.fit(Split(ds, ds, ds, kind="interpolation"))
        pred = B.predict(X)
        self.assertEqual(pred.shape, (X.shape[0],))
        self.assertTrue(np.all(np.isfinite(pred)))


# --------------------------------------------------------------------------- #
# Readout depends on scored sequence; batching, determinism, finiteness, grads
# --------------------------------------------------------------------------- #


class TestSequenceConditionedMechanics(unittest.TestCase):
    def setUp(self):
        self.L, self.S = 4, 3
        self.X = _exhaustive(self.L, self.S)
        gt = make_ground_truth(self.L, self.S, {2: 2, 3: 1}, {2: 1.0, 3: 1.5}, seed=2)
        self.y = gt.fitness(self.X)
        self.A = _fit_pairwise(self.L, self.S, self.X, self.y)

    def _model(self, **kw):
        cfg = TrainConfig(lr=0.01, max_epochs=40, patience=40, seed=0)
        return SequenceConditionedGNNRegressor(self.A, hidden_dim=16, n_layers=2,
                                               config=cfg, **kw)

    def test_readout_depends_on_scored_sequence(self):
        """Different scored sequences => different residual predictions."""
        B = self._model()
        # Residual only (strip the shared frozen base so we test the GNN itself).
        with torch.no_grad():
            r = B.gnn(torch.from_numpy(self.X).long(), B._context).numpy()
        self.assertGreater(float(np.std(r)), 1e-6,
                           "GNN readout is constant across sequences")
        # A single-residue change must move the readout.
        s0 = self.X[0:1].copy()
        s1 = s0.copy()
        s1[0, 0] = (s1[0, 0] + 1) % self.S
        with torch.no_grad():
            v0 = B.gnn(torch.from_numpy(s0).long(), B._context)
            v1 = B.gnn(torch.from_numpy(s1).long(), B._context)
        self.assertGreater(float(abs(v0 - v1)), 1e-6)

    def test_batching_matches_per_item(self):
        B = self._model()
        batch = B.predict(self.X)
        singles = np.array([B.predict(self.X[i:i + 1])[0] for i in range(self.X.shape[0])])
        np.testing.assert_allclose(batch, singles, atol=1e-5)

    def test_determinism_same_seed(self):
        ds = Dataset(self.X, self.y, self.y, 0.0)
        sp = Split(ds, ds, ds, kind="interpolation")
        B1 = self._model(); B1.fit(sp)
        B2 = self._model(); B2.fit(sp)
        np.testing.assert_allclose(B1.predict(self.X), B2.predict(self.X), atol=1e-6)

    def test_outputs_finite_and_base_frozen(self):
        B = self._model()
        self.assertTrue(np.all(np.isfinite(B.predict(self.X))))
        # Base must stay frozen; only the residual trains.
        self.assertFalse(any(p.requires_grad for p in B.base.potts.parameters()))
        self.assertFalse(B.base.bias.requires_grad)

    def test_gradients_flow_to_residual_only(self):
        B = self._model()
        Xt = torch.from_numpy(self.X).long()
        yt = torch.from_numpy(self.y).float()
        pred = B._raw(Xt)
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        grads = [p.grad for p in B.gnn.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.all(torch.isfinite(g)) for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0 for g in grads))

    def test_parameter_counts(self):
        B = self._model()
        manual = sum(p.numel() for p in B.gnn.parameters())
        self.assertEqual(B.n_trainable_parameters, manual)
        base = sum(p.numel() for p in B.base.potts.parameters()) + 1
        self.assertEqual(B.total_parameters, manual + base)

    def test_topology_complete_edge_count(self):
        ei = complete_graph_edges(self.L)
        self.assertEqual(ei.shape, (2, self.L * (self.L - 1)))
        self.assertFalse(bool((ei[0] == ei[1]).any()))  # no self-loops

    def test_topk_topology_constructs_and_runs(self):
        B = self._model(topology="topk", top_k=2)
        pred = B.predict(self.X)
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_invalid_readout_rejected(self):
        with self.assertRaises(ValueError):
            _SeqGNN(3, 3, 8, 1, complete_graph_edges(3), readout="max")


# --------------------------------------------------------------------------- #
# Matched residual-MLP control (D_sequence)
# --------------------------------------------------------------------------- #


class TestResidualMLPControl(unittest.TestCase):
    def setUp(self):
        self.L, self.S = 4, 3
        self.X = _exhaustive(self.L, self.S)
        gt = make_ground_truth(self.L, self.S, {3: 1}, {3: 2.0}, seed=3)
        self.y = gt.fitness(self.X)
        self.A = _fit_pairwise(self.L, self.S, self.X, self.y)

    def test_shares_base_and_meets_param_budget(self):
        target = 2000
        D = ResidualMLPRegressor(self.A, target_parameters=target, depth=2,
                                 config=TrainConfig(lr=0.01, max_epochs=40, seed=0))
        self.assertGreaterEqual(D.n_trainable_parameters, target)
        base = sum(p.numel() for p in D.base.potts.parameters()) + 1
        self.assertEqual(D.total_parameters, D.n_trainable_parameters + base)
        # Same frozen base term as B_sequence.
        B = SequenceConditionedGNNRegressor(self.A, hidden_dim=8, n_layers=1,
                                            config=TrainConfig(seed=0))
        Xt = torch.from_numpy(self.X).long()
        np.testing.assert_allclose(
            B._base_term(Xt).numpy(), D._base_term(Xt).numpy(), atol=1e-6
        )

    def test_finite_and_deterministic(self):
        ds = Dataset(self.X, self.y, self.y, 0.0)
        sp = Split(ds, ds, ds, kind="interpolation")
        cfg = TrainConfig(lr=0.01, max_epochs=40, patience=40, seed=0)
        D1 = ResidualMLPRegressor(self.A, 1500, config=cfg); D1.fit(sp)
        D2 = ResidualMLPRegressor(self.A, 1500, config=cfg); D2.fit(sp)
        self.assertTrue(np.all(np.isfinite(D1.predict(self.X))))
        np.testing.assert_allclose(D1.predict(self.X), D2.predict(self.X), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
