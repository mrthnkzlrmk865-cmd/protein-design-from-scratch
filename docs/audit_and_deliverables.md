# Audit & Deliverables — Robust Optimization & Higher-Order Epistasis

This document records the repository audit and the work done on the
`feat/robust-annealing-engine` branch, with commit hashes, a reproducibility
assessment, limitations, and the recommended next research phase. It is the
written counterpart to the two topic docs:
[`robust_annealing_review.md`](robust_annealing_review.md) and
[`synthetic_epistasis_benchmark.md`](synthetic_epistasis_benchmark.md).

## 1. Repository audit (starting state)

The branch's starting point looked complete but **could not run**:

- **Layout vs. imports mismatch (fatal).** Every module, script and test was
  written for a package layout (`potts_core/`, `gnn_residual/`, `figures/`,
  `scripts/`, `data/`, `docs/`), but the "Add files via upload" commit
  (`c588dee`) landed everything flat in the root because a GitHub web upload
  strips directories. Consequence, verified: all five torch test modules failed
  with `ModuleNotFoundError: No module named 'potts_core'`; every run script
  failed the same way, and additionally `_PROJECT_ROOT = parent.parent` resolved
  above the repo and `data/...` paths pointed nowhere; the README run commands
  could not work. **0 of 60 tests were runnable.** Only `robust_annealing`
  (flat imports) ran — 8/8 passed.
- The code itself was sound: imported directly, all six modules worked, and once
  the intended layout was restored the full suite passed.
- Import-style inconsistency: the new annealing files used flat imports, unlike
  everything else.
- Clean environment had no torch/numpy/scipy/matplotlib; `requirements.txt` is
  adequate. The default PyPI `torch` wheel on Linux is a CUDA build; CPU
  execution works and is all this project needs.
- Data present but mislocated; Potts checkpoints are git-ignored and absent
  (so `train_gnn_residual.py` would fail loading a missing checkpoint;
  `run_gb1_benchmark.py` has a retrain fallback).

## 2. What changed (by commit)

| Commit | Summary |
|---|---|
| `2c68c89` | Restore the intended package layout (pure `git mv`; no data/result bytes changed). All 60 original tests runnable again; scripts import. |
| `6f96dbd` | Robust annealing engine review + **additive, opt-in** enhancements (scenario normalization, diagnostics, multi-start). Default objective math unchanged. |
| `ba4eaa4` | Synthetic higher-order epistasis generator, interpolation/extrapolation splits, leakage guards, from-scratch metrics. |
| `b2c5daa` | A/B/C/D model comparison harness + seeded experiment runner + committed 5-seed results + benchmark write-up. |
| `9752bef` | Automated validation harness (leakage, reproducibility, seed sensitivity, overfitting, scientific invariants) + integration tests. |

Scientific-correctness guardrails honored throughout: `main` untouched, no
force-push, no research data or original GB1/Pfam results deleted or
overwritten (only renamed), and no established mathematical definition silently
changed (the annealing objective's default behaviour is identical; all additions
are opt-in).

### Headline scientific result (section 4/5)

On controlled synthetic landscapes with known higher-order structure, over 5
seeds, interpolation and extrapolation kept distinct:

- **The Potts + GNN residual never beats the pairwise baseline** (A ≈ B in every
  condition and split). Mechanism, verified to 1e-7: as the repo wires it, the
  GNN's correction is computed from the static Potts field, so the corrected
  energy is **bilinear (pairwise) in the scored sequence** and cannot represent
  3rd/4th-order epistasis. This is the same effect behind the GB1 negative
  result, now reproduced under controlled conditions.
- **A plain MLP captures the higher-order signal** the pairwise models cannot
  (third-order interpolation Pearson 0.996 vs 0.906); on the `pairwise_only`
  control every model reaches ~1.0.
- **A parameter-matched MLP (D) matches the MLP and far exceeds the GNN** at the
  GNN's own parameter budget → the active ingredient is capacity/nonlinearity,
  not graph structure.
- **Interpolation ≠ extrapolation**: the MLP's edge holds for third-order/mixed
  extrapolation but vanishes for fourth-order extrapolation.

This is a negative result for the GNN, reported in full and explained, not tuned
away.

## 3. Test results

Run under a clean venv (Python 3.13, torch 2.16.0, numpy 2.5.5, scipy,
matplotlib):

| Suite | Tests | Result |
|---|---|---|
| `potts_core/tests` | 34 | OK |
| `gnn_residual/tests` | 18 | OK |
| `optimization/tests` | 16 | OK |
| `benchmarks/tests` | 43 | OK |
| **Total** | **111** | **all pass** |

```bash
python -m unittest discover -s potts_core/tests
python -m unittest discover -s gnn_residual/tests
python -m unittest discover -s optimization/tests
python -m unittest discover -s benchmarks/tests
```

Not executed here (require network and/or heavy compute, unchanged from the
original author's runs): `scripts/run_pfam_test.py` (downloads a PDB/MSA) and
`scripts/run_gb1_benchmark.py` (trains Potts on 149k variants). The GB1/Pfam
numbers in the README are the original author's and were preserved untouched.

## 4. Reproducibility assessment

- **Unit/benchmark determinism:** every model and run is seeded; `run_once` is
  reproducible (asserted by `reproducibility_report` and a unit test), and the
  annealer is reproducible given scorer+config+seed.
- **Traceability:** `benchmarks/results/synthetic_main.json` stores the full
  config and every per-seed run, so each reported number maps to a config+seed.
- **Multi-seed:** all benchmark headline numbers are mean ± std over 5 seeds;
  seed sensitivity is itself reported (`seed_sensitivity`).
- **Environment caveat:** results are CPU float32; exact last-decimal values can
  differ across BLAS/torch builds, but rankings and conclusions are stable
  across seeds. Determinism is within a fixed environment.

## 5. Remaining limitations

- Synthetic landscapes are random interaction tables; they bound
  *representational* capability, not biological accuracy.
- Model B tests the GNN **as the repository wires it** (static-field node
  inputs → pairwise correction). A GNN whose node inputs encode the scored
  sequence could in principle be genuinely higher-order; untested here.
- The robust annealer is not yet wired to any Potts/GNN scorer; it optimizes a
  caller-supplied objective only.
- Training budget and capacity are held fixed and identical across models for
  fairness, not hyperparameter-tuned per model.
- Annealing score cache is unbounded; single-position moves only.
- `py3Dmol` (3D visualization only) is in `requirements.txt` but not needed for
  the models, tests, or the synthetic benchmark.

## 6. Recommended next research phase

1. **Make the GNN genuinely higher-order, then re-run this exact benchmark.**
   Feed the scored sequence into the GNN's node features (not the static field)
   so its correction can depend on 3+ positions jointly, and measure whether B
   then closes the gap to the MLP on third/fourth-order conditions. This is the
   direct, pre-registered test of the project's original hypothesis, with the
   harness already in place.
2. **Separate "can represent" from "can generalize."** Fourth-order
   extrapolation failed for every model; study data requirements and
   regularization for extrapolating higher-order structure to unseen
   combinations.
3. **Couple the robust annealer to a Potts/GNN scorer** with an explicit
   statement of which energy is being optimized, and use the scenario set to
   model real perturbations — keeping the quantity distinctions below.

## Quantities are not interchangeable

**Statistical sequence energy** (Potts/GNN score; an evolutionary plausibility
proxy), **synthetic fitness** (known-ground-truth value for testing modelling
machinery), **predicted binding energy** (not modelled in this repo) and
**experimental binding measurement** (wet-lab; not produced here) are different
quantities and are kept distinct throughout this work. No therapeutic, clinical,
pathogen-targeted, or experimental-binding claim is made.
