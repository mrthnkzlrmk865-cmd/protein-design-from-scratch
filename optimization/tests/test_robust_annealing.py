from __future__ import annotations

import unittest

from optimization.robust_annealing import (
    AnnealingConfig,
    RobustSequenceAnnealer,
    aggregate_robust_energy,
)


class RobustAnnealingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AnnealingConfig(
            initial_temperature=1.0,
            minimum_temperature=0.05,
            cooling_rate=0.80,
            steps_per_temperature=20,
            max_steps=300,
            worst_case_fraction=0.34,
            worst_case_weight=0.60,
            random_seed=17,
        )

    def test_robust_objective_emphasizes_worst_scenario(self) -> None:
        value = aggregate_robust_energy(
            [1.0, 2.0, 3.0, 10.0],
            worst_case_fraction=0.25,
            worst_case_weight=1.0,
        )
        self.assertEqual(value, 10.0)

    def test_search_never_returns_worse_than_its_initial_best(self) -> None:
        targets = ("AAAA", "ACAA", "AACA")

        def scorer(sequence: str) -> list[float]:
            return [
                float(sum(a != b for a, b in zip(sequence, target)))
                for target in targets
            ]

        initial = "CCCC"
        initial_scores = scorer(initial)
        initial_objective = aggregate_robust_energy(
            initial_scores,
            self.config.worst_case_fraction,
            self.config.worst_case_weight,
        )
        result = RobustSequenceAnnealer(scorer, self.config).optimize(initial)

        self.assertLessEqual(result.best_objective, initial_objective)
        self.assertEqual(len(result.best_sequence), len(initial))
        self.assertTrue(set(result.best_sequence).issubset(set("ACDEFGHIKLMNPQRSTVWY")))
        self.assertEqual(len(result.best_variant_energies), len(targets))

    def test_fixed_seed_is_reproducible(self) -> None:
        def scorer(sequence: str) -> list[float]:
            count = sequence.count("A")
            return [float(count), float(len(sequence) - count)]

        first = RobustSequenceAnnealer(scorer, self.config).optimize("CCCC")
        second = RobustSequenceAnnealer(scorer, self.config).optimize("CCCC")
        self.assertEqual(first, second)

    def test_random_start_respects_requested_length(self) -> None:
        result = RobustSequenceAnnealer(
            lambda sequence: [float(sequence.count("A"))], self.config
        ).optimize(sequence_length=13)
        self.assertEqual(len(result.best_sequence), 13)

    def test_rejects_unknown_sequence_symbols(self) -> None:
        annealer = RobustSequenceAnnealer(lambda _: [0.0], self.config)
        with self.assertRaisesRegex(ValueError, "outside alphabet"):
            annealer.optimize("ABX")

    def test_rejects_non_finite_scores(self) -> None:
        annealer = RobustSequenceAnnealer(
            lambda _: [float("nan")], self.config
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            annealer.optimize("AAAA")

    def test_scenario_count_must_remain_constant(self) -> None:
        calls = 0

        def unstable_scorer(_: str) -> list[float]:
            nonlocal calls
            calls += 1
            return [0.0] if calls == 1 else [0.0, 1.0]

        annealer = RobustSequenceAnnealer(unstable_scorer, self.config)
        with self.assertRaisesRegex(ValueError, "same number"):
            annealer.optimize("AAAA")

    def test_requires_start_or_length(self) -> None:
        annealer = RobustSequenceAnnealer(lambda _: [0.0], self.config)
        with self.assertRaisesRegex(ValueError, "initial_sequence"):
            annealer.optimize()


if __name__ == "__main__":
    unittest.main()
