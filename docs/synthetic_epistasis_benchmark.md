# Synthetic Higher-Order Epistasis Benchmark

This benchmark tests one hypothesis cleanly: **does the Potts + GNN residual
architecture become useful when the fitness landscape contains genuine
higher-order (3-way, 4-way) epistasis?** The GB1 benchmark could not answer this
— its real epistasis is concentrated in four positions and a pairwise Potts
model already fits it well, leaving little higher-order signal. Here the
interaction structure is *synthetic and known exactly*, so a model's success or
failure has a cause we can point to instead of a story we tell afterwards.

> **Quantities.** The target here is **synthetic fitness**: a deterministic
> function of a random ground truth. It is not statistical sequence energy, not
> predicted binding energy, and not an experimental measurement. The benchmark
> validates *modelling machinery*, not biology.

## Design (`benchmarks/`)

- **Ground truth** (`synthetic_epistasis.py`): fitness is an exact sum of
  interaction terms, each an arbitrary `n_states ** order` table over a position
  subset. An order-`k` term is a genuine `k`-way interaction that no sum of
  lower orders can reproduce. Interaction **order (1–4), term counts, and
  magnitudes are configurable**, and the exact terms are retained so we can
  decompose variance by order.
- **Conditions** (`compare.py`): a ladder holding additive + pairwise fixed and
  adding higher orders — `pairwise_only`, `third_order`, `fourth_order`,
  `mixed_orders`.
- **Splits**: **interpolation** (random held-out sequences) is kept distinct
  from **extrapolation** (whole joint state-combinations at the highest-order
  interacting positions are held out, so test combinations are never seen in
  training). Leakage is asserted, not assumed
  (`assert_no_sequence_leakage`, `assert_no_combination_leakage`).
- **Metrics**: Pearson, Spearman, RMSE, MAE (from scratch, validated against
  scipy in the tests).
- **Seeds**: every number below is the mean ± std over 5 seeds; each run is fully
  reproducible from its seed, and the raw per-seed results are in
  `benchmarks/results/synthetic_main.json`.

## Models (`benchmarks/models.py`) — all from-scratch torch

| | Model | Expressivity in the scored sequence |
|---|---|---|
| A | Pairwise (Potts functional form), fit supervised | additive + pairwise (the pairwise ceiling) |
| B | Potts + **EpistasisGNN residual** (the repo's architecture, wired as in `run_gb1_benchmark`) | **pairwise** — see below |
| C | MLP on the full one-hot (universal approximator) | arbitrary order |
| D | MLP with parameter count **matched to B** | arbitrary order |

All four train full-batch with Adam + MSE and early stopping on the identical
validation split; A is trained and frozen, and B is A plus the residual, so
A vs B isolates exactly what the residual adds.

### The architectural fact that drives the result

In the repo's wiring the GNN computes its correction tensor `Delta` from the
**static** Potts field, so the corrected energy is

```
E(x) = E_potts(x) − ½ · onehot(x)ᵀ Delta onehot(x),
```

which is **bilinear — i.e. pairwise — in the scored sequence `x`** (verified
numerically to 1e-7; see `benchmarks/models.py`). Model B therefore has pairwise
expressivity only. It is a *more flexible pairwise model* than A, **not** a
higher-order one, and cannot represent 3rd/4th-order epistasis however it is
trained. This is the mechanism behind the GB1 negative result, reproduced here
under controlled conditions.

## Results — Pearson (mean ± std, 5 seeds)

| condition | split | A pairwise | B Potts+GNN | C MLP | D param-matched MLP |
|---|---|---|---|---|---|
| pairwise_only | interpolation | 1.000±0.000 | 0.999±0.001 | 1.000±0.000 | 1.000±0.000 |
| pairwise_only | extrapolation | 0.909±0.067 | 0.900±0.077 | 0.905±0.077 | 0.907±0.081 |
| third_order | interpolation | 0.906±0.025 | 0.904±0.027 | **0.996±0.002** | **0.996±0.002** |
| third_order | extrapolation | 0.710±0.102 | 0.711±0.104 | **0.809±0.093** | 0.788±0.091 |
| fourth_order | interpolation | 0.844±0.031 | 0.842±0.031 | **0.922±0.029** | **0.920±0.025** |
| fourth_order | extrapolation | 0.760±0.096 | 0.762±0.095 | 0.743±0.107 | 0.740±0.100 |
| mixed_orders | interpolation | 0.889±0.031 | 0.888±0.031 | **0.978±0.009** | 0.972±0.012 |
| mixed_orders | extrapolation | 0.828±0.048 | 0.827±0.049 | **0.883±0.036** | 0.865±0.027 |

(Spearman tracks Pearson closely; RMSE/MAE are in the JSON. Parameter counts for
the default config: A ≈ 400, B ≈ 7.5k, C ≈ 20k, D ≈ 7.6k — D matched to B.)

## What the numbers say

1. **The GNN residual never beats the pairwise baseline.** A ≈ B in every
   condition and both splits (e.g. third-order interpolation 0.906 vs 0.904).
   This is expected, not a tuning failure: B is pairwise in the scored sequence.
   We did not manufacture a GNN win, and the review explains mathematically why
   there isn't one.

2. **Higher-order signal is real and a plain MLP captures it.** On interpolation,
   C/D jump far above the pairwise ceiling exactly where higher-order variance
   exists (third-order 0.996 vs 0.906; fourth-order 0.922 vs 0.844). On the
   `pairwise_only` control every model reaches ~1.0, confirming the gap is about
   interaction order, not optimisation.

3. **Capacity, not graph structure, is the active ingredient.** D is an MLP with
   the *same parameter budget as B* and no graph structure, yet it matches C and
   far exceeds B (mixed-orders interpolation: D 0.972 vs B 0.888). If B's graph
   structure were what mattered, D could not do this.

4. **Interpolation ≠ extrapolation, and this matters.** The MLP's advantage
   largely survives extrapolation for third-order and mixed landscapes
   (third-order 0.809 vs 0.710) but **disappears for fourth-order
   extrapolation** (C/D 0.74 ≈ A/B 0.76): a model can learn a 4-way interaction
   well enough to interpolate yet fail to extrapolate it to unseen combinations.
   Reporting only interpolation would have overstated the MLP's generalization.

## Ablations / validation built in

- **Variance-by-order** (`GroundTruth.variance_by_order`) attributes each
  condition's difficulty to specific interaction orders (stored per run).
- **Parameter-matched control (D)** separates capacity from architecture.
- **`pairwise_only` condition** is a positive control: all models succeed, so a
  failure elsewhere is about order, not plumbing.
- **Leakage guards** run inside every split; extrapolation holds out whole
  combinations.
- **Multi-seed** mean ± std; raw per-seed values retained for traceability.

## Reproduce

```bash
pip install -r requirements.txt
python -m unittest discover -s benchmarks/tests -v         # 32 tests
python scripts/run_synthetic_benchmark.py --seeds 0 1 2 3 4 # writes benchmarks/results/*.json
```

## Limitations

- Synthetic landscapes are random tables; real epistasis is structured
  differently, so these results bound *representational* capability, not
  biological accuracy.
- Model B tests the GNN **as the repository wires it**. A GNN whose node inputs
  encode the scored sequence (rather than the static field) could in principle
  be genuinely higher-order; building and testing such a variant is the natural
  next step (see the recommended next phase in the README).
- Single-MLP capacity and a fixed training budget; no exhaustive
  hyperparameter search (held identical across models for fairness).
