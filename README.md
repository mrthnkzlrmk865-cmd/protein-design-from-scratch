# Protein Design From Scratch

I'm a high school student, and this is my attempt to understand protein design at the level of the actual math and code, not just by calling someone else's library.

Everything in this repository — the statistical model that learns which amino acids "like" to co-occur, the graph neural network that sits on top of it, the sequence alignment algorithm, even the PDB file parser — is implemented from scratch in PyTorch and plain Python. No `pydca`, no `plmc`, no `torch_geometric`, no `Biopython.PDB`. The only exception is PyMOL, used purely for rendering 3D images, not for any of the science.

## What this project actually does

Proteins evolve as a family, and the positions in a protein that physically touch each other in 3D tend to mutate *together* — if one residue changes, a nearby one often changes to compensate. This is called **coevolution**, and it turns out you can detect it purely from a large alignment of a protein family's sequences, without ever looking at a 3D structure. That coevolution signal is a genuine, usable proxy for which residues are in contact, and for how a mutation is likely to affect a protein's fitness.

This repo builds that idea up in three stages:

1. **A Potts model**, trained with Pseudo-Likelihood Maximization (PLM), that learns pairwise coupling strengths $J_{ij}$ between every pair of positions in a protein family, directly from a multiple sequence alignment.
2. **A graph neural network residual layer** on top of the frozen Potts model, meant to catch higher-order epistasis (three-or-more-way interactions) that a purely pairwise model can't represent.
3. **Real biological validation** at every step — real Pfam families, real PDB structures, and a real experimental deep mutational scanning dataset — rather than trusting the model's numbers on faith.

## Results, honestly reported

### Coevolution recovers real 3D contacts

Trained on PF02826 (a NAD-binding enzyme domain, 2030 real sequences) and checked against the real crystal structure 2NAD:

| Metric | Value |
|---|---|
| Top-L/5 contact precision | **0.343** |
| Top-L/10 contact precision | 0.294 |

![Coupling heatmap vs real PDB contacts](figures/coupling_heatmap.png)

The green lines below are coupling predictions that turned out to be real 3D contacts; red lines are predictions that weren't. Notice the green ones cluster together in one region of the structure — that's not a coincidence, it's what a working model should look like, since real contacts are spatially clustered by definition.

![3D coupling map on PF02826/2NAD](figures/pymol_mapping_PF02826_L5.png)

The same pipeline was re-run on a second, independent protein family (PF00018, an SH3 domain) against PDB 1SHG, with no code changes beyond pointing it at new data — Top-L/5 precision came out to 0.500 there, which is a real cross-family check, not a cherry-picked number.

![3D coupling map on PF00018/1SHG](figures/pymol_mapping_PF00018_L5.png)

### A real experimental benchmark: GB1

The best test of any fitness-prediction model is real experimental data. I used Wu et al. 2016's GB1 dataset — 149,361 real, experimentally measured fitness values for combinations of mutations at four positions of the protein G B1 domain — checked against the real structure 1PGB.

| Model | Spearman | Pearson |
|---|---|---|
| Potts model alone | **0.440** | **0.374** |
| Potts + GNN residual | 0.317 | 0.264 |

![GB1 predicted vs experimental fitness](figures/gb1_prediction_scatter.png)

**The honest result: adding the GNN made predictions *worse*, not better.** I didn't hide this. I dug into why, and the most likely explanation is that GB1's real epistasis is concentrated in just four positions, which the pairwise Potts model already fits well from 149k real examples — there isn't much higher-order signal left over for a 54,000-parameter GNN to usefully learn from only 5,000 training examples, so it ends up fitting noise instead. The heatmap below shows the smoking gun: the GNN's learned corrections are huge for any pair touching one specific position, even though the real 3D structure gives no reason for that position to be special.

![GB1 epistatic quartet structure vs learned coupling](figures/gb1_epistatic_quartet_heatmap.png)

I think a negative result you understand is more valuable than a positive result you can't explain, so it's reported here in full rather than tuned away. The full investigation — including a gauge-invariance argument for *why* this happens mathematically — is in `docs/math_derivation.md`.

## Research direction: robust design and higher-order epistasis

The GB1 result left an open question: *would* the GNN residual help on a
landscape that actually contains rich higher-order epistasis? GB1 can't answer
that (its signal is concentrated in four positions a pairwise model already
fits). So this repo now adds a **controlled synthetic benchmark** whose
interaction order (1–4), sparsity and magnitude are configurable and whose
ground-truth structure is known exactly, and compares four models —
pairwise (A), Potts + GNN residual (B), an MLP (C), and a parameter-matched
MLP (D) — on identical splits across seeds, separating interpolation from
extrapolation.

The honest finding, across all conditions and seeds: **the GNN residual never
beats the pairwise baseline (A ≈ B), a plain MLP captures the higher-order
signal that the pairwise models cannot, and a parameter-matched MLP matches the
MLP while far exceeding the GNN.** The reason is architectural — as the repo
wires it, the GNN's correction is computed from the *static* Potts field, so the
corrected energy is still **pairwise in the scored sequence** and provably cannot
represent 3rd/4th-order interactions. So the active ingredient is model capacity,
not the graph structure. Full tables, mechanism and limitations:
[`docs/synthetic_epistasis_benchmark.md`](docs/synthetic_epistasis_benchmark.md).

That raised the obvious follow-up: a GNN whose node inputs encode the *scored
sequence* (not the static field) is no longer pairwise-bounded — is message
passing then competitive? A separately versioned benchmark builds that model
(`B_sequence`) and compares it to the legacy static GNN (`B_static`), the
pairwise ceiling, a plain MLP, and a **parameter-matched** MLP residual on the
same frozen base, over pure (ANOVA-centered) third/fourth/mixed-order
landscapes. The candid finding: `B_sequence` **is** genuinely higher-order
capable (pure third-order interpolation 0.83 vs the pairwise ceiling 0.70, and
it fits a pure 3-way toy target exactly), but a same-size generic MLP residual
still beats it (0.97), it gains nothing on fourth-order, its advantage collapses
under extrapolation, and complete-vs-sparse graph topology is indistinguishable
— so again capacity, not graph structure, is the active ingredient. Tables,
equations, ablations and limitations:
[`docs/sequence_conditioned_gnn_benchmark.md`](docs/sequence_conditioned_gnn_benchmark.md).

Separately, an **objective-agnostic robust sequence optimizer** (simulated
annealing with a mean/CVaR robust objective, `J = (1−λ)·mean(E) + λ·CVaR_upper(E)`)
searches for sequences that stay good across a set of evaluation scenarios rather
than on average alone. It is deliberately decoupled from any specific energy
model — a candidate it returns is an in-silico search result, not a prediction of
folding, stability, or binding. Review and investigations:
[`docs/robust_annealing_review.md`](docs/robust_annealing_review.md).

> **A note on quantities.** This project is careful never to conflate
> **statistical sequence energy** (the Potts/GNN score, an evolutionary
> plausibility proxy), **synthetic fitness** (a known-ground-truth value used to
> test modelling machinery), **predicted binding energy** (not modelled here) and
> **experimental binding measurements** (wet-lab data, not produced here). They
> are different things and are kept distinct throughout.

## Repository structure

```
potts_core/          the Potts/PLM model itself: parameters, loss, training
  plm_optimizer.py      PottsPLMOptimizer — pseudo-likelihood, from scratch
  msa_preprocessing.py  FASTA/A3M parsing, insert-column detection, encoding
  reweighting.py        sequence reweighting (memory-safe for large families)
  tests/                gradient checks and unit tests

gnn_residual/         the graph neural network residual layer
  graph_construction.py sparse top-K graph built from the Potts couplings
  epistasis_gnn.py      message-passing network, symmetric by construction
  energy.py              corrected energy function, synthetic recovery tests
  tests/                 gradient checks and unit tests

optimization/         stochastic sequence search
  robust_annealing.py   robust simulated annealing + mean/CVaR objective
  tests/                 annealing and objective unit tests

benchmarks/           controlled synthetic benchmarks (known ground truth)
  synthetic_epistasis.py  configurable higher-order landscape, splits, metrics
  models.py               A/B/C/D regressors (pairwise, Potts+GNN, MLP, matched)
  compare.py              identical-split A/B/C/D comparison harness
  results/                committed result JSON (traceable to config + seed)
  tests/                  generator, model, and comparison unit tests

figures/              structure download, alignment, visualization
  structure_overlay.py  PDB parsing, Needleman-Wunsch alignment, precision
  coupling_heatmap.py    2D coupling-vs-contact heatmaps
  pymol_mapping.py       generates PyMOL scripts for 3D coupling visualization
  gb1_visualization.py   GB1 benchmark plots

scripts/
  run_pfam_test.py          end-to-end run on a Pfam family + PDB structure
  train_gnn_residual.py     two-stage GNN training (synthetic validation)
  run_gb1_benchmark.py      the real experimental GB1 benchmark
  run_synthetic_benchmark.py the synthetic higher-order epistasis benchmark
  run_sequence_conditioned_benchmark.py sequence-conditioned GNN vs matched MLP

docs/
  math_derivation.md              Potts/PLM math, derived by hand
  robust_annealing_review.md      annealing engine review + investigations
  synthetic_epistasis_benchmark.md benchmark design, A/B/C/D results, mechanism
  sequence_conditioned_gnn_benchmark.md seq-conditioned GNN vs matched MLP residual
  audit_and_deliverables.md       audit, commit log, reproducibility, next phase

data/                  real MSAs, real PDB structures, real experimental data
```

## Running it

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s potts_core/tests -v
python -m unittest discover -s gnn_residual/tests -v
python -m unittest discover -s optimization/tests -v
python -m unittest discover -s benchmarks/tests -v

python scripts/run_pfam_test.py --lambda-J 0.1 --lambda-h 0.05 --seed 0
python scripts/run_gb1_benchmark.py --seed 0
python scripts/run_synthetic_benchmark.py --seeds 0 1 2 3 4
```

Everything runs with a fixed `--seed` for a reason: every number in the docs is reproducible exactly, on any machine, by running these commands. (The experimental PDB/MSA downloads in `run_pfam_test.py` need network access; the synthetic benchmark and the unit tests do not.)

## Why "from scratch"

It would have been much faster to import `pydca` for the Potts model or `torch_geometric` for the graph network. I didn't, on purpose — the goal of this project was to actually understand pseudo-likelihood maximization, message passing, and sequence alignment well enough to derive and debug them myself, not just to produce a number. Every non-trivial mathematical claim in `docs/math_derivation.md` is checked in code with `torch.autograd.gradcheck` against finite differences, not just asserted.
