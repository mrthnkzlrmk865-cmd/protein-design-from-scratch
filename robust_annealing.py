"""Generic simulated-annealing search over fixed-length amino-acid sequences.

The optimizer deliberately knows nothing about a biological target or a
binding-energy model. A caller supplies a deterministic scorer that returns
one lower-is-better energy for each pre-defined evaluation scenario. This
keeps sequence search separate from the scientific validity of the scorer.

A candidate returned by this module is only an in-silico search result. The
module does not predict folding, solubility, aggregation, specificity, or
experimental binding.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Iterable, Sequence


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
EnergyScorer = Callable[[str], Sequence[float]]


@dataclass(frozen=True)
class AnnealingConfig:
    """Controls the Monte Carlo / simulated-annealing schedule."""

    initial_temperature: float = 2.0
    minimum_temperature: float = 0.02
    cooling_rate: float = 0.92
    steps_per_temperature: int = 100
    max_steps: int = 10_000
    worst_case_fraction: float = 0.10
    worst_case_weight: float = 0.70
    random_seed: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_temperature) or self.initial_temperature <= 0:
            raise ValueError("initial_temperature must be finite and > 0")
        if not math.isfinite(self.minimum_temperature) or self.minimum_temperature <= 0:
            raise ValueError("minimum_temperature must be finite and > 0")
        if self.minimum_temperature >= self.initial_temperature:
            raise ValueError("minimum_temperature must be below initial_temperature")
        if not math.isfinite(self.cooling_rate) or not 0 < self.cooling_rate < 1:
            raise ValueError("cooling_rate must be between 0 and 1")
        if self.steps_per_temperature < 1:
            raise ValueError("steps_per_temperature must be >= 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if not 0 < self.worst_case_fraction <= 1:
            raise ValueError("worst_case_fraction must be in (0, 1]")
        if not 0 <= self.worst_case_weight <= 1:
            raise ValueError("worst_case_weight must be in [0, 1]")


def aggregate_robust_energy(
    variant_energies: Iterable[float],
    worst_case_fraction: float = 0.10,
    worst_case_weight: float = 0.70,
) -> float:
    """Aggregate scenario energies; lower is better.

    The objective blends the mean energy with the mean of the highest-energy
    (worst-performing) fraction of scenarios. This is an upper-tail
    CVaR-style objective: it discourages candidates that score well on average
    but fail badly on a subset of scenarios.
    """

    values = tuple(float(value) for value in variant_energies)
    if not values:
        raise ValueError("the scorer must return at least one scenario energy")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("scenario energies must all be finite")
    if not 0 < worst_case_fraction <= 1:
        raise ValueError("worst_case_fraction must be in (0, 1]")
    if not 0 <= worst_case_weight <= 1:
        raise ValueError("worst_case_weight must be in [0, 1]")

    mean_energy = math.fsum(values) / len(values)
    worst_count = max(1, math.ceil(len(values) * worst_case_fraction))
    worst_tail = sorted(values, reverse=True)[:worst_count]
    worst_mean = math.fsum(worst_tail) / len(worst_tail)
    return (1.0 - worst_case_weight) * mean_energy + worst_case_weight * worst_mean


@dataclass(frozen=True)
class AnnealingResult:
    best_sequence: str
    best_variant_energies: tuple[float, ...]
    best_objective: float
    final_sequence: str
    final_objective: float
    steps: int
    accepted_steps: int
    best_trace: tuple[tuple[int, float], ...]


class RobustSequenceAnnealer:
    """Optimize a sequence against a fixed collection of scorer scenarios.

    scorer(sequence) must return the same number of finite energies on every
    call, one per scenario, with lower values representing better outcomes.
    The optimizer mutates one position at a time and uses the Metropolis
    acceptance rule.

    If initial_sequence is omitted, a random sequence of sequence_length is
    sampled from alphabet. Search is deterministic for a fixed scorer,
    configuration, alphabet, and starting sequence.
    """

    def __init__(
        self,
        scorer: EnergyScorer,
        config: AnnealingConfig | None = None,
        alphabet: str = AA_ALPHABET,
    ) -> None:
        if not callable(scorer):
            raise TypeError("scorer must be callable")
        if len(alphabet) < 2 or len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet must contain at least two unique symbols")
        if any(not symbol.isalpha() or not symbol.isupper() for symbol in alphabet):
            raise ValueError("alphabet symbols must be uppercase letters")

        self.scorer = scorer
        self.config = config or AnnealingConfig()
        self.alphabet = alphabet
        self._rng = random.Random(self.config.random_seed)
        self._score_cache: dict[str, tuple[tuple[float, ...], float]] = {}
        self._scenario_count: int | None = None

    def _evaluate(self, sequence: str) -> tuple[tuple[float, ...], float]:
        cached = self._score_cache.get(sequence)
        if cached is not None:
            return cached

        raw_scores = self.scorer(sequence)
        try:
            scores = tuple(float(value) for value in raw_scores)
        except (TypeError, ValueError) as exc:
            raise ValueError("scorer must return an iterable of numeric energies") from exc

        if not scores:
            raise ValueError("scorer must return at least one scenario energy")
        if any(not math.isfinite(value) for value in scores):
            raise ValueError("scorer returned a non-finite scenario energy")
        if self._scenario_count is None:
            self._scenario_count = len(scores)
        elif len(scores) != self._scenario_count:
            raise ValueError(
                "scorer must return the same number of scenario energies "
                "for every candidate"
            )

        objective = aggregate_robust_energy(
            scores,
            worst_case_fraction=self.config.worst_case_fraction,
            worst_case_weight=self.config.worst_case_weight,
        )
        result = (scores, objective)
        self._score_cache[sequence] = result
        return result

    def _propose(self, sequence: str) -> str:
        position = self._rng.randrange(len(sequence))
        old_symbol = sequence[position]
        alternatives = [symbol for symbol in self.alphabet if symbol != old_symbol]
        new_symbol = self._rng.choice(alternatives)
        return sequence[:position] + new_symbol + sequence[position + 1 :]

    def optimize(
        self,
        initial_sequence: str | None = None,
        sequence_length: int | None = None,
    ) -> AnnealingResult:
        if initial_sequence is None:
            if sequence_length is None or sequence_length < 1:
                raise ValueError(
                    "provide initial_sequence or a positive sequence_length"
                )
            current = "".join(
                self._rng.choice(self.alphabet) for _ in range(sequence_length)
            )
        else:
            current = initial_sequence.upper()
            if not current:
                raise ValueError("initial_sequence must not be empty")
            if sequence_length is not None and sequence_length != len(current):
                raise ValueError("sequence_length does not match initial_sequence")

        invalid_symbols = sorted(set(current) - set(self.alphabet))
        if invalid_symbols:
            raise ValueError(
                "initial_sequence contains symbols outside alphabet: "
                + "".join(invalid_symbols)
            )

        current_scores, current_objective = self._evaluate(current)
        best = current
        best_scores = current_scores
        best_objective = current_objective
        best_trace: list[tuple[int, float]] = [(0, best_objective)]

        temperature = self.config.initial_temperature
        steps = 0
        accepted_steps = 0

        while temperature >= self.config.minimum_temperature and steps < self.config.max_steps:
            for _ in range(self.config.steps_per_temperature):
                if steps >= self.config.max_steps:
                    break

                proposal = self._propose(current)
                proposal_scores, proposal_objective = self._evaluate(proposal)
                delta = proposal_objective - current_objective

                accept = delta <= 0 or self._rng.random() < math.exp(
                    -delta / temperature
                )
                if accept:
                    current = proposal
                    current_scores = proposal_scores
                    current_objective = proposal_objective
                    accepted_steps += 1

                if proposal_objective < best_objective:
                    best = proposal
                    best_scores = proposal_scores
                    best_objective = proposal_objective
                    best_trace.append((steps + 1, best_objective))

                steps += 1

            temperature *= self.config.cooling_rate

        return AnnealingResult(
            best_sequence=best,
            best_variant_energies=best_scores,
            best_objective=best_objective,
            final_sequence=current,
            final_objective=current_objective,
            steps=steps,
            accepted_steps=accepted_steps,
            best_trace=tuple(best_trace),
        )
