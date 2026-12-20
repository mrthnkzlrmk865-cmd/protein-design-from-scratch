# Robust Annealing Engine — Mathematical & Computational Review

Scope: `optimization/robust_annealing.py` and `optimization/tests/test_robust_annealing.py`.

This review verifies the engine component by component, investigates the four
questions raised in the project brief (outlier sensitivity, scenario
normalization, multiple seeds, diagnostics), and documents the changes made.
**The default mathematical definition of the objective was not changed.** The
enhancements described below are additive and backward compatible: with their
new arguments left at their defaults, the engine behaves exactly as before
(verified by `test_scenario_scales_none_matches_unnormalized` and by the
unchanged original test suite).

> Scope disclaimer. A sequence returned by this engine is an *in-silico search
> result* against a caller-supplied scorer. It is not a prediction of folding,
> stability, solubility, aggregation, specificity, or experimental binding, and
> the scorer's "energy" is whatever the caller defines — see
> [Quantities](#quantities-are-not-interchangeable).

---

## 1. What the engine is

A generic, target-agnostic simulated annealer over fixed-length strings drawn
from an alphabet (default the 20 amino acids). The caller supplies a
deterministic `scorer(sequence) -> Sequence[float]` returning one
**lower-is-better** energy per predefined *scenario*. The engine searches for a
sequence that minimizes a robust aggregate of those per-scenario energies. It
knows nothing about biology; that separation is deliberate and correct — the
scientific validity of a run lives entirely in the caller's scorer.

## 2. Component verification

| Component | Verdict | Evidence |
|---|---|---|
| Metropolis acceptance | Correct | `accept = Δ ≤ 0 or U(0,1) < exp(−Δ/T)`; standard rule. |
| Numerical stability | Safe | The `exp` branch runs only when `Δ > 0`, so `−Δ/T < 0` and `exp(·) ∈ (0, 1]`; it underflows to `0.0` (reject) but never overflows. Probe 3. |
| Temperature schedule | Correct | Geometric cooling `T ← ρT`, loop guarded by `T ≥ T_min` **and** `steps < max_steps`. |
| Mutation proposal | Correct | Uniform position, uniform *different* symbol → never a no-op proposal. |
| Score caching | Correct | `dict[sequence] → (scores, objective)`; sound because the scorer is required to be deterministic. Grows unbounded (see Limitations). |
| Reproducibility | Correct | Single `random.Random(seed)`; identical given scorer+config+alphabet+start. `test_fixed_seed_is_reproducible`. |
| Input validation | Thorough | `AnnealingConfig.__post_init__` checks every schedule parameter; `optimize` checks start/length/alphabet; `_evaluate` checks finiteness and a constant scenario count. |

The objective is implemented exactly as the brief specifies:

```
J = (1 − w) · mean(E) + w · CVaR_upper(E)
```

where `w = worst_case_weight ∈ [0, 1]`, and `CVaR_upper(E)` is the mean of the
worst (highest-energy) `k = ceil(n · worst_case_fraction)` scenarios
(`k ≥ 1`). This is the standard mean–CVaR blend; the worst scenarios enter both
the mean and the tail term, which is the intended emphasis, not a double-count
bug.

A note on the estimator: `ceil(n · fraction)` is a discrete, slightly
conservative CVaR estimator (it rounds the tail size up and weights the
boundary scenario fully rather than fractionally). This is a reasonable and
common choice; it is not wrong, but it is worth knowing it is an estimator, not
the exact continuous CVaR.

## 3. Investigations requested by the brief

All four were probed numerically (`/scratch` probe reproduced in the test
suite). Findings:

### 3.1 Is the objective excessively sensitive to outliers?

**It can be — by construction — and the risk is highest when the scenario count
is small.** Because `k = max(1, ceil(n·fraction))`, when `n·fraction ≤ 1` the
tail collapses to a **single** scenario and `J ≈ (1−w)·mean + w·max`, i.e. a
near min–max objective. Probe 1 (`n = 5`, one outlier scenario at 100):

| `worst_case_fraction` | tail size `k` | `J` (w = 0.7) | mean |
|---|---|---|---|
| 0.10 | 1 | 76.6 | 22.0 |
| 0.20 | 1 | 76.6 | 22.0 |
| 0.40 | 2 | 43.0 | 22.0 |
| 1.00 | 5 | 22.0 | 22.0 |

This is the *intended* robustness behaviour, but it means with the default
`worst_case_fraction = 0.10` and only a handful of scenarios the engine is
effectively doing worst-case optimization. **Recommendation (documented, not
silently changed):** keep the default, but callers with few scenarios should
choose `worst_case_fraction` deliberately, knowing it rounds up to at least one
scenario. A future optional `min_scenarios_for_tail` guard or a one-line warning
when `k == 1` could make this explicit; not implemented yet to avoid changing
behaviour without a decision.

### 3.2 Is scenario normalization necessary?

**Only when scenarios differ in scale — but then, yes.** Without normalization,
the tail term is dominated by whichever scenario has the largest magnitude,
regardless of *relative* performance. Probe 2: candidate A `[10, 5]` vs B
`[12, 0]`, where scenario 0 is on a ~100× larger scale:

- Unnormalized (`fraction=0.5, w=0.7`): `J(A)=9.25 < J(B)=10.20` → picks **A**,
  because B's 2-unit regression on the big scenario outweighs its 5-unit gain on
  the small one.
- Normalized by `scales=[100, 1]`: the ranking flips to **B**, which is the
  right call if the two scenarios are meant to matter equally.

**Change made:** an **opt-in** `scenario_scales` argument on
`aggregate_robust_energy` and `RobustSequenceAnnealer`. When `None` (default)
nothing changes. When supplied, each energy is divided by its positive scale
before aggregation. Scales are supplied **explicitly by the caller** — the
engine imposes no scaling policy of its own, so it cannot silently manufacture a
different objective. Tests: `test_scenario_scales_change_ranking_when_scales_differ`,
`test_scenario_scales_validation`, `test_annealer_rejects_mismatched_scenario_scales`.

### 3.3 Should multiple independent seeds be supported?

**Yes, as a safeguard — but its value is budget/landscape dependent, and this is
reported honestly rather than oversold.** Probe 4, 12 seeds on a rugged
4-conflicting-target objective:

- **Generous budget** (T₀=3, ρ=0.92, 60 steps/level, max 5000): all 12 seeds
  reach the *same* best objective (spread **0.00**) — the search converges
  reliably, and multi-seed buys nothing here.
- **Tight budget** (T₀=1, ρ=0.5, 5 steps/level, max 60): best objectives range
  8.9–9.7 (spread **0.80**) — the search gets trapped and the outcome depends on
  the seed.

So multi-restart is a guard for the *tight-budget / rugged* regime; it is not a
blanket improvement, and the spread across seeds is itself the diagnostic that
tells you which regime you are in.

**Change made:** `anneal_multistart(...)` runs `n_restarts` independent anneals
with seeds `base_seed + r`, returns the best plus a `MultiStartResult` carrying
every restart's objective, its seed, and an `objective_spread` property.
Deterministic; restart 0 reproduces a plain single run
(`test_multistart_matches_single_run_for_matching_seed`).

### 3.4 Are optimization diagnostics sufficient?

**Previously thin** — only `best_trace` and an accepted-step count. A run that
froze early (acceptance → 0 while still far from good) looked the same as a
healthy one.

**Change made:** `AnnealingResult` now also carries `acceptance_rate` and a
`temperature_levels` tuple of `TemperatureLevel(temperature, steps, accepted,
best_objective)` with an `acceptance_rate` per plateau — enough to see whether
the schedule mixed properly or froze. The per-level step/accept counts partition
the totals exactly (`test_diagnostics_are_consistent`).

## 4. Runtime complexity

Per evaluated (uncached) candidate: one `scorer` call (caller-dependent cost)
plus `O(n log n)` for the tail sort over `n` scenarios (`n` is small in
practice). String construction in `_propose` is `O(L)`. Caching makes revisited
sequences `O(1)`. Overall `O(unique_candidates × (scorer + n log n))`.

## 5. Limitations / proposed future work

- **Unbounded score cache.** Fine for research runs; a very long search over
  many distinct sequences grows memory without bound. A bounded/LRU cache is a
  possible future option.
- **Single-position moves only.** No block moves or crossover; adequate for a
  baseline, limiting on highly epistatic landscapes.
- **No integration with the Potts/GNN energies yet.** The engine is intentionally
  decoupled; wiring a Potts/GNN-derived scorer (with an explicit statement of
  *which* energy it is) is a separate, deliberate step.
- **CVaR tail-size guard (§3.1)** and **bounded cache** are documented but not
  implemented, pending a decision.

## Quantities are not interchangeable

This engine optimizes a **caller-defined aggregate energy**. Keep these distinct
and never present one as another:

- **Statistical sequence energy** — the Potts/GNN model's score; an
  evolutionary plausibility proxy, *not* a physical binding energy.
- **Synthetic fitness** — a value from a controlled generator with known
  ground truth; used only to test modelling machinery.
- **Predicted binding energy** — would require a binding model this project
  does not contain.
- **Experimental binding measurement** — a wet-lab quantity; none is produced
  here.

A robust-annealing result is a search result over whichever of these the caller
plugged in, and nothing more.
