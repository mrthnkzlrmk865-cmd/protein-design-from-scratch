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

figures/              structure download, alignment, visualization
  structure_overlay.py  PDB parsing, Needleman-Wunsch alignment, precision
  coupling_heatmap.py    2D coupling-vs-contact heatmaps
  pymol_mapping.py       generates PyMOL scripts for 3D coupling visualization
  gb1_visualization.py   GB1 benchmark plots

scripts/
  run_pfam_test.py        end-to-end run on a Pfam family + PDB structure
  train_gnn_residual.py   two-stage GNN training (synthetic validation)
  run_gb1_benchmark.py    the real experimental GB1 benchmark

docs/
  math_derivation.md    every equation used, derived by hand, plus the
                         gauge-invariance discussion behind the GB1 result

data/                  real MSAs, real PDB structures, real experimental data
```

## Running it

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s potts_core/tests -v
python -m unittest discover -s gnn_residual/tests -v

python scripts/run_pfam_test.py --lambda-J 0.1 --lambda-h 0.05 --seed 0
python scripts/run_gb1_benchmark.py --seed 0
```

Everything runs with `--seed 0` for a reason: every number in this README is reproducible exactly, on any machine, by running these commands.

## Why "from scratch"

It would have been much faster to import `pydca` for the Potts model or `torch_geometric` for the graph network. I didn't, on purpose — the goal of this project was to actually understand pseudo-likelihood maximization, message passing, and sequence alignment well enough to derive and debug them myself, not just to produce a number. Every non-trivial mathematical claim in `docs/math_derivation.md` is checked in code with `torch.autograd.gradcheck` against finite differences, not just asserted.
