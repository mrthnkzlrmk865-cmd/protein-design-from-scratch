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

from dataclasses import dataclass, replace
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
    scenario_scales: Sequence[float] | None = None,
) -> float:
    """Aggregate scenario energies; lower is better.

    The objective blends the mean energy with the mean of the highest-energy
    (worst-performing) fraction of scenarios:

        J = (1 - w) * mean(E) + w * CVaR_upper(E)

    where ``w`` is ``worst_case_weight`` and ``CVaR_upper`` is the mean of the
    worst (highest-energy) ``ceil(n * worst_case_fraction)`` scenarios. This is
    an upper-tail CVaR-style objective: it discourages candidates that score
    well on average but fail badly on a subset of scenarios.

    ``scenario_scales`` is an OPT-IN normalizer. When ``None`` (the default) the
    objective is computed on the raw scorer energies and the mathematical
    definition above is unchanged. When supplied, each scenario energy is
    divided by its positive scale BEFORE aggregation, so scenarios with
    heterogeneous magnitudes contribute comparably rather than letting the
    largest-magnitude scenario dominate the tail term (see
    docs/robust_annealing_review.md, section "Scenario normalization"). The
    scales are supplied explicitly by the caller; this function imposes no
    scaling policy of its own.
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

    if scenario_scales is not None:
        scales = tuple(float(s) for s in scenario_scales)
        if len(scales) != len(values):
            raise ValueError(
                "scenario_scales must have one positive scale per scenario "
                f"(got {len(scales)} scales for {len(values)} scenarios)"
            )
        if any(not math.isfinite(s) or s <= 0 for s in scales):
            raise ValueError("scenario_scales must all be finite and > 0")
        values = tuple(value / scale for value, scale in zip(values, scales))

    mean_energy = math.fsum(values) / len(values)
    worst_count = max(1, math.ceil(len(values) * worst_case_fraction))
    worst_tail = sorted(values, reverse=True)[:worst_count]
    worst_mean = math.fsum(worst_tail) / len(worst_tail)
    return (1.0 - worst_case_weight) * mean_energy + worst_case_weight * worst_mean


@dataclass(frozen=True)
class TemperatureLevel:
    """Diagnostics for one temperature plateau of the cooling schedule."""

    temperature: float
    steps: int
    accepted: int
    best_objective: float

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.steps if self.steps else 0.0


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
    # Diagnostics (section 3 review): overall acceptance rate and the
    # per-temperature cooling trace, so a run can be audited for whether it
    # mixed properly or froze/trapped early.
    acceptance_rate: float = 0.0
    temperature_levels: tuple[TemperatureLevel, ...] = ()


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
        scenario_scales: Sequence[float] | None = None,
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
        # Opt-in per-scenario normalizer (default None => raw energies, the
        # objective's mathematical definition is unchanged). Validated here;
        # the count is cross-checked against the scorer in _evaluate.
        if scenario_scales is None:
            self.scenario_scales: tuple[float, ...] | None = None
        else:
            scales = tuple(float(s) for s in scenario_scales)
            if not scales:
                raise ValueError("scenario_scales must be non-empty when provided")
            if any(not math.isfinite(s) or s <= 0 for s in scales):
                raise ValueError("scenario_scales must all be finite and > 0")
            self.scenario_scales = scales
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
            if (
                self.scenario_scales is not None
                and len(self.scenario_scales) != self._scenario_count
            ):
                raise ValueError(
                    "scenario_scales must have one scale per scenario "
                    f"(got {len(self.scenario_scales)} scales for "
                    f"{self._scenario_count} scenarios)"
                )
        elif len(scores) != self._scenario_count:
            raise ValueError(
                "scorer must return the same number of scenario energies "
                "for every candidate"
            )

        objective = aggregate_robust_energy(
            scores,
            worst_case_fraction=self.config.worst_case_fraction,
            worst_case_weight=self.config.worst_case_weight,
            scenario_scales=self.scenario_scales,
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
        temperature_levels: list[TemperatureLevel] = []

        while temperature >= self.config.minimum_temperature and steps < self.config.max_steps:
            level_steps = 0
            level_accepted = 0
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
                    level_accepted += 1

                if proposal_objective < best_objective:
                    best = proposal
                    best_scores = proposal_scores
                    best_objective = proposal_objective
                    best_trace.append((steps + 1, best_objective))

                steps += 1
                level_steps += 1

            if level_steps:
                temperature_levels.append(
                    TemperatureLevel(
                        temperature=temperature,
                        steps=level_steps,
                        accepted=level_accepted,
                        best_objective=best_objective,
                    )
                )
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
            acceptance_rate=accepted_steps / steps if steps else 0.0,
            temperature_levels=tuple(temperature_levels),
        )


@dataclass(frozen=True)
class MultiStartResult:
    """Outcome of several independent annealing restarts (section 3 review).

    ``best`` is the single lowest-objective AnnealingResult over all restarts.
    ``restart_objectives`` and ``restart_seeds`` are parallel tuples giving the
    best objective reached by each restart and the seed that produced it, so a
    caller can report the spread across seeds (how reproducible the search was)
    rather than trusting one lucky or unlucky run.
    """

    best: AnnealingResult
    best_restart_index: int
    restart_objectives: tuple[float, ...]
    restart_seeds: tuple[int, ...]
    restarts: tuple[AnnealingResult, ...]

    @property
    def objective_spread(self) -> float:
        return max(self.restart_objectives) - min(self.restart_objectives)


def anneal_multistart(
    scorer: EnergyScorer,
    config: AnnealingConfig | None = None,
    n_restarts: int = 8,
    initial_sequence: str | None = None,
    sequence_length: int | None = None,
    alphabet: str = AA_ALPHABET,
    scenario_scales: Sequence[float] | None = None,
) -> MultiStartResult:
    """Run ``n_restarts`` independent anneals and keep the best.

    Restart ``r`` uses ``config.random_seed + r`` as its seed, so the whole
    procedure is deterministic given its arguments and each restart is an
    independent draw of the stochastic search. This addresses the single-seed
    limitation discussed in docs/robust_annealing_review.md: a lone run can get
    trapped under a tight compute budget, and the spread across seeds is itself
    a useful reproducibility diagnostic. Ties are broken by the lowest restart
    index, so the winner is deterministic even when two seeds tie.
    """

    if n_restarts < 1:
        raise ValueError("n_restarts must be >= 1")

    base_config = config or AnnealingConfig()

    restarts: list[AnnealingResult] = []
    seeds: list[int] = []
    for r in range(n_restarts):
        seed = base_config.random_seed + r
        restart_config = replace(base_config, random_seed=seed)
        annealer = RobustSequenceAnnealer(
            scorer, restart_config, alphabet=alphabet, scenario_scales=scenario_scales
        )
        restarts.append(
            annealer.optimize(
                initial_sequence=initial_sequence, sequence_length=sequence_length
            )
        )
        seeds.append(seed)

    best_index = min(
        range(n_restarts), key=lambda i: (restarts[i].best_objective, i)
    )
    return MultiStartResult(
        best=restarts[best_index],
        best_restart_index=best_index,
        restart_objectives=tuple(res.best_objective for res in restarts),
        restart_seeds=tuple(seeds),
        restarts=tuple(restarts),
    )
