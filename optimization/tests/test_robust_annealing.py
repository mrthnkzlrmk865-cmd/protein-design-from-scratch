from __future__ import annotations

import unittest

from optimization.robust_annealing import (
    AnnealingConfig,
    MultiStartResult,
    RobustSequenceAnnealer,
    TemperatureLevel,
    aggregate_robust_energy,
    anneal_multistart,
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


class RobustAnnealingEnhancementTests(unittest.TestCase):
    """Tests for the section-3 review additions (all backward compatible)."""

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

    # --- opt-in scenario normalization (default leaves the math unchanged) ---

    def test_scenario_scales_none_matches_unnormalized(self) -> None:
        energies = [10.0, 5.0]
        self.assertEqual(
            aggregate_robust_energy(energies, 0.5, 0.7),
            aggregate_robust_energy(energies, 0.5, 0.7, scenario_scales=None),
        )

    def test_scenario_scales_change_ranking_when_scales_differ(self) -> None:
        # Scenario 0 is on a 100x larger scale than scenario 1.
        a = [10.0, 5.0]
        b = [12.0, 0.0]
        scales = [100.0, 1.0]
        # Unnormalized: the 2-unit swing on the big scenario dominates -> A.
        self.assertLess(
            aggregate_robust_energy(a, 0.5, 0.7),
            aggregate_robust_energy(b, 0.5, 0.7),
        )
        # Normalized: the small scenario's 5-unit gain now counts -> B.
        self.assertLess(
            aggregate_robust_energy(b, 0.5, 0.7, scenario_scales=scales),
            aggregate_robust_energy(a, 0.5, 0.7, scenario_scales=scales),
        )

    def test_scenario_scales_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "one positive scale"):
            aggregate_robust_energy([1.0, 2.0], 0.5, 0.5, scenario_scales=[1.0])
        with self.assertRaisesRegex(ValueError, "finite and > 0"):
            aggregate_robust_energy([1.0, 2.0], 0.5, 0.5, scenario_scales=[1.0, 0.0])

    def test_annealer_rejects_mismatched_scenario_scales(self) -> None:
        annealer = RobustSequenceAnnealer(
            lambda _: [0.0, 1.0], self.config, scenario_scales=[1.0]
        )
        with self.assertRaisesRegex(ValueError, "one scale per scenario"):
            annealer.optimize("AAAA")

    # --- diagnostics ---

    def test_diagnostics_are_consistent(self) -> None:
        def scorer(sequence: str) -> list[float]:
            count = sequence.count("A")
            return [float(count), float(len(sequence) - count)]

        result = RobustSequenceAnnealer(scorer, self.config).optimize("CCCC")
        self.assertGreater(len(result.temperature_levels), 0)
        self.assertTrue(all(isinstance(l, TemperatureLevel) for l in result.temperature_levels))
        # Per-level step counts partition the total step count.
        self.assertEqual(
            sum(l.steps for l in result.temperature_levels), result.steps
        )
        self.assertEqual(
            sum(l.accepted for l in result.temperature_levels), result.accepted_steps
        )
        self.assertAlmostEqual(
            result.acceptance_rate, result.accepted_steps / result.steps, places=9
        )
        self.assertTrue(0.0 <= result.acceptance_rate <= 1.0)
        # Temperatures are non-increasing across the cooling schedule.
        temps = [l.temperature for l in result.temperature_levels]
        self.assertEqual(temps, sorted(temps, reverse=True))

    # --- multi-start restarts ---

    def test_multistart_is_best_over_restarts_and_reproducible(self) -> None:
        def scorer(sequence: str) -> list[float]:
            return [float(sequence.count("C")), float(sequence.count("D"))]

        first = anneal_multistart(scorer, self.config, n_restarts=5, initial_sequence="AAAA")
        second = anneal_multistart(scorer, self.config, n_restarts=5, initial_sequence="AAAA")
        self.assertIsInstance(first, MultiStartResult)
        self.assertEqual(first, second)  # fully deterministic
        # The reported best equals the minimum over all restart objectives.
        self.assertEqual(first.best.best_objective, min(first.restart_objectives))
        self.assertEqual(len(first.restart_objectives), 5)
        self.assertEqual(len(first.restarts), 5)
        # Seeds are base_seed + r.
        self.assertEqual(first.restart_seeds, tuple(17 + r for r in range(5)))
        self.assertGreaterEqual(first.objective_spread, 0.0)

    def test_multistart_matches_single_run_for_matching_seed(self) -> None:
        def scorer(sequence: str) -> list[float]:
            return [float(sequence.count("C"))]

        multi = anneal_multistart(scorer, self.config, n_restarts=3, sequence_length=6)
        # Restart 0 uses the base seed, so it must equal a plain single run.
        single = RobustSequenceAnnealer(scorer, self.config).optimize(sequence_length=6)
        self.assertEqual(multi.restarts[0], single)

    def test_multistart_requires_positive_restarts(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_restarts"):
            anneal_multistart(lambda _: [0.0], self.config, n_restarts=0,
                              initial_sequence="AAAA")


if __name__ == "__main__":
    unittest.main()
