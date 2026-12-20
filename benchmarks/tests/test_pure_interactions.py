from __future__ import annotations

import itertools
import unittest

import numpy as np

from benchmarks.synthetic_epistasis import (
    make_ground_truth,
    discrete_interaction_contrast,
    _center_all_axes,
)


def _all_sequences(n_positions: int, n_states: int) -> np.ndarray:
    return np.array(list(itertools.product(range(n_states), repeat=n_positions)),
                    dtype=np.int64)


class TestPureInteractionMarginals(unittest.TestCase):
    def test_centering_zeros_every_axis_marginal(self):
        rng = np.random.default_rng(0)
        for order in (1, 2, 3, 4):
            table = rng.normal(size=(5,) * order)
            pure = _center_all_axes(table)
            for axis in range(order):
                marg = pure.sum(axis=axis)
                self.assertLess(np.abs(marg).max(), 1e-10,
                                f"order {order} axis {axis} marginal not zero")

    def test_pure_ground_truth_terms_have_vanishing_marginals(self):
        gt = make_ground_truth(6, 4, {1: 6, 2: 3, 3: 2, 4: 1},
                               {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}, seed=3, pure=True)
        self.assertTrue(gt.pure)
        for term in gt.terms:
            for axis in range(term.order):
                self.assertLess(np.abs(term.table.sum(axis=axis)).max(), 1e-9)

    def test_raw_tables_generally_do_not_vanish(self):
        # The legacy (non-pure) generator leaves lower-order marginals in place.
        gt = make_ground_truth(5, 4, {1: 5, 2: 2, 3: 1}, {1: 1.0, 2: 1.0, 3: 1.0},
                               seed=1, pure=False)
        self.assertFalse(gt.pure)
        higher = [t for t in gt.terms if t.order >= 2]
        worst = max(np.abs(t.table.sum(axis=0)).max() for t in higher)
        self.assertGreater(worst, 1e-3)  # raw tables retain marginal structure


class TestExactPopulationVariance(unittest.TestCase):
    def test_matches_brute_force_full_space(self):
        gt = make_ground_truth(4, 3, {1: 4, 2: 3, 3: 1},
                               {1: 1.0, 2: 0.8, 3: 1.2}, seed=7, pure=True)
        shares = gt.population_variance_by_order()
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)

        # Brute force over the entire uniform product space.
        X = _all_sequences(gt.n_positions, gt.n_states)
        contribs = gt.order_contributions(X)
        total_var = float(np.var(gt.fitness(X)))  # population (ddof=0)
        brute = {o: float(np.var(c)) / total_var for o, c in contribs.items()}
        for order in shares:
            self.assertAlmostEqual(shares[order], brute[order], places=9,
                                   msg=f"order {order}: {shares[order]} vs {brute[order]}")

    def test_raises_for_non_pure(self):
        gt = make_ground_truth(4, 3, {1: 4, 2: 2}, {1: 1.0, 2: 1.0}, seed=0, pure=False)
        with self.assertRaisesRegex(ValueError, "pure"):
            gt.population_variance_by_order()


class TestDiscreteInteractionContrast(unittest.TestCase):
    def test_pairwise_landscape_has_zero_third_order_contrast(self):
        gt = make_ground_truth(5, 4, {1: 5, 2: 4}, {1: 1.0, 2: 1.0}, seed=2, pure=True)
        predict = lambda seq: float(gt.fitness(seq[None, :])[0])
        base = np.zeros(5, dtype=np.int64)
        contrast = discrete_interaction_contrast(
            predict, positions=(0, 1, 2), base_sequence=base,
            state_pairs=[(0, 1), (0, 2), (1, 3)],
        )
        self.assertLess(abs(contrast), 1e-9)

    def test_pure_third_order_term_has_nonzero_third_order_contrast(self):
        # A landscape whose only >1-order structure is one pure 3-way term on (0,1,2).
        gt = make_ground_truth(4, 4, {1: 4, 3: 1}, {1: 1.0, 3: 2.0},
                               seed=5, pure=True, include_all_singletons=True)
        term = next(t for t in gt.terms if t.order == 3)
        positions = term.positions
        predict = lambda seq: float(gt.fitness(seq[None, :])[0])
        base = np.zeros(4, dtype=np.int64)
        # Search state pairs that expose the interaction (some corners may cancel).
        best = 0.0
        for a in range(1, 4):
            for b in range(1, 4):
                for c in range(1, 4):
                    contrast = discrete_interaction_contrast(
                        predict, positions, base,
                        state_pairs=[(0, a), (0, b), (0, c)],
                    )
                    best = max(best, abs(contrast))
        self.assertGreater(best, 1e-6)


if __name__ == "__main__":
    unittest.main()
