# Sequence-Conditioned GNN Benchmark (Synthetic, Higher-Order)

**Scope.** Everything here is a **synthetic** regression benchmark with known
ground truth. The targets are *not* statistical sequence energies, binding
energies, experimental affinities, or biological functions, and nothing here
supports any therapeutic, clinical, pathogen-targeted, or binding claim.

This is a **separately versioned** benchmark. It does not alter the legacy
A/B/C/D study in [`synthetic_epistasis_benchmark.md`](synthetic_epistasis_benchmark.md);
the legacy result file `benchmarks/results/synthetic_main.json` is preserved
byte-for-byte, and the new results live in
`benchmarks/results/sequence_conditioned.json`.

## Motivation

The legacy benchmark showed that the repository's `EpistasisGNN` residual is, as
wired, **bilinear (pairwise) in the scored sequence**: its correction tensor
`Delta` is a function of the *static* Potts field only, so it cannot represent
3rd/4th-order epistasis however it is trained. A plain MLP of the same parameter
budget captured the higher-order signal, which is why the legacy conclusion was
"capacity, not graph structure, is the active ingredient."

The obvious question the legacy doc flagged as the next step: *if the GNN's node
inputs encode the scored sequence instead of the static field, is message
passing then a competitive way to represent higher-order interactions?* This
benchmark builds that model and tests it fairly against a same-size generic
residual.

## Models compared (identical splits, targets, preprocessing, seeds)

| | Model | Trainable component | Expressivity in scored sequence |
|---|---|---|---|
| A | `PairwiseRegressor` | fields + pairwise couplings | additive + pairwise (ceiling) |
| B_static | `PottsGNNResidualRegressor` (legacy control) | `EpistasisGNN` on static field | **pairwise** (bilinear) |
| **B_sequence** | `SequenceConditionedGNNRegressor` | message passing over scored-sequence node features, on frozen A | **arbitrary order** |
| C | `MLPRegressor` | MLP on full one-hot | arbitrary order |
| D_sequence | `ResidualMLPRegressor` | MLP residual on the **same frozen A**, params matched to B_sequence | arbitrary order |

A, B_static, B_sequence and D_sequence all share the **same frozen pairwise base
A** (B_static trains its own identically-fit copy). B_sequence vs D_sequence is
therefore a clean *graph-structured message passing* vs *generic residual of
equal trainable size* comparison; A vs B_sequence isolates exactly what the
sequence-conditioned residual adds on top of the pairwise ceiling.

## B_sequence architecture (`benchmarks/models.py`)

For a scored sequence `x = (x_1 … x_L)` with `x_i ∈ {0 … S−1}`:

**Node features.** Each position `i` is a node with input feature

```
v_i = [ onehot_S(x_i) ‖ onehot_L(i) ‖ (optional static-Potts context c_i) ]
```

the one-hot of the *scored residue*, concatenated with a positional identity
one-hot, and optionally a static Potts field vector `c_i` as **context only**
(it never replaces the sequence-dependent part). An initial linear embed maps
`v_i → g_i^0 ∈ ℝ^H`.

**Message passing** over a fixed directed graph `E` (see topology below), for
`ℓ = 0 … n_layers−1`, batched over candidate sequences:

```
m_{j→i} = MLP_msg^ℓ([ g_i^ℓ ‖ g_j^ℓ ])          for (j→i) ∈ E
a_i     = Σ_{j:(j→i)∈E} m_{j→i}                  (sum aggregation, index_add_)
g_i^{ℓ+1} = g_i^ℓ + MLP_upd^ℓ([ g_i^ℓ ‖ a_i ])   (residual update)
```

**Readout.** The default `concat` readout concatenates the per-position
embeddings in position order and maps them to one scalar:

```
r(x) = MLP_out( [ g_1^{L} ‖ g_2^{L} ‖ … ‖ g_L^{L} ] ) ∈ ℝ          (readout = "concat")
```

A permutation-invariant `sum` readout (`r(x) = MLP_out(Σ_i g_i^{L})`) is kept as
an **ablation**. `concat` is valid here because the graph is fixed-size and
position-identified; empirically it is what lets the model fit localized k-way
targets (see *Readout ablation*). The final score is the frozen pairwise base
plus the residual:

```
ŷ(x) = A(x)  [frozen]  +  r(x).
```

Because every node feature depends on the scored residue, `r(x)` is a genuine
nonlinear function of the whole sequence and **can** represent higher-order
interactions — unlike B_static, whose `Delta` never sees `x`.

### Graph topology

- **Primary: complete graph** — all `L·(L−1)` directed edges. Does not
  presuppose which positions interact.
- **Ablation: sparse top-k** — the Potts-derived top-k coupling graph
  (`build_topk_graph`), the same construction B_static uses.

## Ground-truth generator (pure interactions)

Conditions use the **pure (ANOVA / Möbius-centered)** generator
(`make_ground_truth(..., pure=True)`), where each order-`k` term's table is
centered along every axis (`_center_all_axes`) so that summing over any one of
its positions gives zero. A pure order-`k` term therefore has **no lower-order
marginal contribution**: "order k" means a *genuine* k-way interaction, not
"a term indexed by k positions." On distinct position subsets these pure
components are pairwise orthogonal under the uniform product measure, so
`population_variance_by_order()` is an **exact** population variance
decomposition (this is the only variance statement we call exact; the
sample-based `variance_by_order` remains a descriptive diagnostic). The raw
non-pure generator is retained for backward compatibility and is clearly
distinguished in code and tests.

## Configuration

| | value |
|---|---|
| positions `L`, states `S` | 6, 4 |
| samples per condition | 1200 unique sequences |
| conditions | `pure_pairwise` (control), `pure_third_order`, `pure_fourth_order`, `pure_mixed_order` |
| splits | interpolation (random over unique sequences) **and** extrapolation (hold out whole joint combinations at held positions), kept separate |
| extrapolation held subsets | up to 2 distinct highest-order position subsets per condition (pure_mixed_order has a single order-4 term, so one subset there; documented per row) |
| seeds | 0,1,2,3,4 (≥5), deterministic |
| B_sequence | H=32, 2 layers, complete graph, `concat` readout, Adam lr 0.012, up to 1100 epochs, early-stopping disabled (best-val checkpoint restored) |
| B_static | H=16, 3 layers, top-k=4, Adam lr 0.01, up to 800 epochs |
| C / D_sequence | MLP depth 2, SiLU; C hidden 128; D_sequence width chosen so trainable params ≥ B_sequence |
| metrics | Pearson, Spearman, RMSE, MAE on the test split (train metrics also recorded for overfitting) |

**Why early-stopping is disabled for B_sequence.** Its residual's validation
loss can *rise before it falls*: with an aggressive patience the run stops near
epoch 0 and collapses to the frozen pairwise base (train Pearson ≈ the pairwise
ceiling, e.g. 0.75, best epoch ≈ 3). Given a generous budget it instead fits the
training set (train Pearson ≈ 1.0). Since the trainer always restores the
best-validation checkpoint, a long budget cannot overfit the reported number; it
only ensures the architecture gets a fair chance to fit before we draw any
structure-vs-capacity conclusion (brief section 8). This optimization fragility
is itself a reported finding, not something hidden by tuning.

Every run records: interaction-order config, exact population variance share per
order, train/val/test sizes, trainable **and** total (incl. frozen base)
parameter counts per model, graph topology, per-seed metrics, and the
leakage-check flag. The result file also records Python / PyTorch / NumPy
versions, device, timestamp, and the Git revision.

## Results

Test-set **Pearson** (mean over 5 seeds), from
`benchmarks/results/sequence_conditioned.json`. `held` = positions held out for
extrapolation (whole joint combinations unseen in training).

| condition | split | held | A pairwise | B_static | **B_sequence** | C MLP | D_sequence (matched) |
|---|---|---|---|---|---|---|---|
| pure_pairwise | interpolation | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pure_pairwise | extrapolation | 0,4 | 0.965 | 0.965 | 0.965 | 0.963 | 0.965 |
| pure_pairwise | extrapolation | 1,2 | 0.931 | 0.931 | 0.931 | 0.920 | 0.931 |
| pure_third_order | interpolation | – | 0.698 | 0.700 | **0.830** | 0.951 | **0.969** |
| pure_third_order | extrapolation | 0,2,5 | 0.612 | 0.613 | 0.618 | 0.821 | 0.831 |
| pure_third_order | extrapolation | 2,3,5 | 0.601 | 0.608 | 0.652 | 0.748 | 0.765 |
| pure_fourth_order | interpolation | – | 0.802 | 0.804 | 0.802 | 0.790 | 0.802 |
| pure_fourth_order | extrapolation | 0,1,4,5 | 0.772 | 0.775 | 0.771 | 0.758 | 0.732 |
| pure_fourth_order | extrapolation | 1,3,4,5 | 0.774 | 0.784 | 0.774 | 0.786 | 0.713 |
| pure_mixed_order | interpolation | – | 0.800 | 0.800 | 0.809 | 0.864 | 0.867 |
| pure_mixed_order | extrapolation | 0,1,2,4 | 0.783 | 0.780 | 0.799 | 0.809 | 0.820 |

Spearman tracks Pearson. RMSE/MAE are in the JSON; e.g. third-order
interpolation RMSE: A 1.748, B_static 1.735, **B_sequence 1.399**, C 0.752,
D_sequence 0.600 (lower is better). Train/val/test sizes: 780 / 180 / 240
(interpolation). Exact population variance shares per order (pure ground truth):
pairwise {1:0.55, 2:0.45}; third {1:0.43, 2:0.10, 3:0.47}; fourth {1:0.54,
2:0.12, 4:0.34}; mixed {1:0.57, 2:0.13, 3:0.15, 4:0.15}.

**Parameter counts** (trainable; total incl. frozen base in parentheses):
A 406 (406), B_static 7 537 (7 943), **B_sequence 19 105 (19 511)**,
C 19 841 (19 841), D_sequence 19 279 (19 685). B_sequence and D_sequence are
matched to **174 trainable parameters** (D_sequence is 0.9 % larger); they are
*not* called perfectly matched.

### What the numbers say (candid)

1. **B_sequence is genuinely higher-order capable.** On pure third-order
   interpolation it reaches 0.830 vs the pairwise ceiling 0.698 (A) / 0.700
   (B_static) — a real gain the legacy static GNN cannot produce. The exhaustive
   toy test (`test_learns_pure_third_order_on_toy_space`) confirms it can fit a
   pure 3-way target exactly. So replacing static-field inputs with
   scored-sequence inputs removes the pairwise ceiling, as intended.

2. **But it is consistently beaten by a same-size generic residual.** The
   parameter-matched MLP residual D_sequence (0.969) and the plain MLP C (0.951)
   far exceed B_sequence (0.830) on third-order interpolation, and lead on the
   mixed landscape too. Graph-structured message passing is **not** the active
   ingredient here; capacity is — the same conclusion the legacy benchmark drew
   for the static GNN, now shown for a sequence-conditioned one.

3. **Fourth-order: no model gains much, and B_sequence gains nothing.**
   B_sequence ≈ A ≈ B_static ≈ 0.80 on pure fourth-order interpolation, and the
   MLPs do not beat pairwise either (C 0.790). A landscape being higher-order
   does not guarantee any of these models captures it at this capacity and
   training budget; representational capability (proven on the toy) is necessary
   but not sufficient.

4. **Interpolation ≫ extrapolation.** B_sequence's third-order gain (0.830
   interp) collapses toward the pairwise ceiling under extrapolation (0.62–0.65),
   and on fourth-order extrapolation the matched residual D_sequence actually
   *underperforms* plain pairwise A (0.713–0.732 vs 0.772–0.774): a flexible
   residual can overfit the seen combinations and hurt unseen ones. Reporting
   interpolation alone would have overstated every non-pairwise model.

5. **Optimization fragility is real.** B_sequence only reaches these numbers
   with a generous budget and early-stopping disabled; with aggressive patience
   its residual collapses to the frozen pairwise base. This is a property of the
   architecture worth stating, not a result to hide.

Net: the sequence-conditioned GNN does what it was built to do (break the
pairwise ceiling) but offers no advantage over a parameter-matched generic
residual, and no universal superiority across orders or splits.

### Readout ablation (capability check)

On a small **exhaustive** toy space (`L=3, S=3`, pure 3-way target, all 27
sequences), the `sum` readout fails to fit the 3-way target while the `concat`
readout fits it to **Pearson = 1.0 (RMSE 0.0)** given enough epochs. This
establishes that the architecture is *representationally* higher-order capable;
the `sum`→`concat` change is about which readout exposes the localized signal,
not about raw capacity. (Test: `test_learns_pure_third_order_on_toy_space`.)

### Topology ablation

Complete graph vs sparse Potts-derived top-k graph for B_sequence on
`pure_third_order` interpolation (3 seeds):

| topology | Pearson (mean ± std) |
|---|---|
| complete (primary) | 0.824 ± 0.064 |
| top-k (sparse) | 0.836 ± 0.026 |

The two are statistically indistinguishable; if anything the sparse graph is
slightly steadier. Graph *topology* is not the lever — consistent with (2)
above, where graph structure in general is not the active ingredient.

## Tests (`benchmarks/tests/test_sequence_conditioned_gnn.py`)

These establish **mathematical capability**, not just tensor shapes:

- **Legacy static `Delta` is independent of the scored sequence** — the GNN
  forward takes only the static field; repeated calls are identical.
- **Legacy corrected energy has zero third-order discrete-interaction contrast**
  — the 2³ alternating-sign mixed difference of B_static's score is `< 1e-4`
  over many random position triples and base sequences (bilinearity).
- **B_sequence fits a pure third-order target on an exhaustive 3³ toy space**
  (Pearson > 0.95) while a pairwise fit is at chance (|Pearson| < 0.4).
- **Readout depends on the scored sequence** — the residual varies across
  sequences and responds to a single-residue change.
- **Mechanics** — batched prediction matches per-item; determinism under a fixed
  seed; finite outputs; gradients flow to the residual only (base stays frozen);
  trainable vs total parameter counting; complete-graph edge count
  `L·(L−1)` with no self-loops; top-k topology constructs and runs; invalid
  readout rejected.
- **D_sequence control** — shares B_sequence's exact frozen base term, meets the
  parameter budget, and is finite and deterministic.

**Exact counts (clean run, this environment).** The new file
`benchmarks/tests/test_sequence_conditioned_gnn.py` has **15** tests, all
passing; the pure-interaction generator file
`benchmarks/tests/test_pure_interactions.py` has **7**. The full repository
suite is **133** tests, **0 failures / 0 errors**:

| package | tests |
|---|---|
| benchmarks/tests (incl. 15 seq-GNN + 7 pure-interaction) | 65 |
| gnn_residual/tests | 18 |
| optimization/tests | 16 |
| potts_core/tests | 34 |
| **total** | **133** |

Run per file as scripts (the `tests/` directories are not import packages):

```bash
for f in $(find . -name 'test_*.py' -not -path '*/.*'); do PYTHONPATH=. python "$f"; done
```

Environment: Python 3.13.18, torch 2.16.0+cu132 (CPU), NumPy 2.5.5, Linux,
device cpu. These ran locally in the development container; this repository has
no GitHub Actions workflow, so no CI run is claimed.

## Limitations

- **Synthetic only.** Ground-truth tables are random (pure-centered) tensors.
  Results bound *representational and optimization* behavior on controlled
  interactions, not biological accuracy. Synthetic fitness is not a statistical
  sequence energy, a binding energy, an experimental affinity, or a biological
  function.
- **Fixed, modest capacity and a fixed optimizer budget**, held as comparable as
  practical across models rather than separately tuned per model. Parameter
  counts are matched to the nearest achievable width and the exact difference is
  reported, not called "perfectly matched."
- **One architecture family.** B_sequence is one reasonable sequence-conditioned
  GNN (sum-aggregation message passing, concat readout). A negative or positive
  result here is about *this* design at *this* scale, not message passing in
  general.
- **Small `L`, `S`** so that exhaustive/near-exhaustive reasoning and multiple
  seeds stay cheap; extrapolation uses up to two held-out highest-order subsets,
  not an exhaustive sweep of subsets.

## Reproduce

```bash
pip install -r requirements.txt
# New seq-conditioned + legacy generator tests:
python -m unittest discover -s benchmarks/tests -v
# Full new benchmark (writes benchmarks/results/sequence_conditioned.json):
python -m benchmarks.compare_seq --seeds 0 1 2 3 4
# Quick smoke (1 condition, 2 seeds):
python -m benchmarks.compare_seq --quick
```
