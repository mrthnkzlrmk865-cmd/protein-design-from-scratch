#!/usr/bin/env python3
"""Minimal research-prototype demonstration entry point.

Runs from the repository root or from any other working directory. It brings
together the project's existing presentation evidence WITHOUT integrating the
biological models (Potts/GNN) with the sequence optimizer.

Three sections:
  A. Check that existing research artifacts (figures, structure view) from
     EARLIER experiments are present (not outputs of the current/new model).
  B. Demonstrate the existing RobustSequenceAnnealer on a strictly abstract,
     non-biological symbolic toy objective (alphabet "ABCD").
  C. Print an honest capability summary.

This script creates no files, downloads nothing, regenerates no figures,
retrains no models, and generates NO biological sequences.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Resolve the repository root from this file's location so the script works
# regardless of the current working directory, then make the project importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from optimization.robust_annealing import (
        RobustSequenceAnnealer,
        AnnealingConfig,
        aggregate_robust_energy,
        anneal_multistart,
    )
except ImportError as exc:  # pragma: no cover - defensive, exercised only if broken
    sys.exit(
        "ERROR: could not import the optimizer from "
        f"'optimization.robust_annealing' (repo root: {REPO_ROOT}).\n"
        f"Reason: {exc}\n"
        "Run this script from within the protein-design-from-scratch checkout."
    )


# --------------------------------------------------------------------------- #
# Section A — existing research artifacts
# --------------------------------------------------------------------------- #
# (label, repo-relative path) — the actual filenames found in the repository.
ARTIFACTS = [
    ("GB1 structure explorer (HTML, earlier experiment)", "outputs/structure_views/gb1_1PGB_chainA.html"),
    ("Pfam contact visualization (PNG, earlier experiment)", "figures/pymol_mapping_PF02826_L5.png"),
    ("GB1 prediction scatter plot (PNG, earlier experiment)", "figures/gb1_prediction_scatter.png"),
    ("GB1 epistasis heatmap (PNG, earlier experiment)", "figures/gb1_epistatic_quartet_heatmap.png"),
]


def section_a() -> None:
    print("=" * 72)
    print("SECTION A — existing research artifacts (from EARLIER experiments)")
    print("=" * 72)
    print("  The GB1/Pfam figures and the structure viewer below are existing")
    print("  artifacts from earlier research experiments -- NOT outputs generated")
    print("  by the current/new model. Nothing here regenerates them.")
    print()
    for label, rel in ARTIFACTS:
        path = REPO_ROOT / rel
        status = "FOUND  " if path.exists() else "MISSING"
        print(f"  [{status}] {label}")
        print(f"            {path}")
    print()
    print("  NOTE: the current/new model does NOT yet have its own dedicated 2D")
    print("  contact map or 3D protein-structure visualization. The assets above")
    print("  belong to earlier Potts/PLM, GNN, and structural experiments.")
    print()


# --------------------------------------------------------------------------- #
# Section B — robust optimizer demonstration (abstract, non-biological)
# --------------------------------------------------------------------------- #
ALPHABET = "ABCD"          # symbolic alphabet; NOT amino acids
LENGTH = 5
SEED = 7
START = "DDDDD"
# Three deterministic toy scenarios: Hamming distance to abstract targets that
# agree on positions 0-3 and disagree on the last position, so the robust
# (worst-case-aware) objective is meaningful. No protein, no fitness, no binding.
TARGETS = ("ABCDA", "ABCDB", "ABCDA")

# Regression expectations from the Phase 5C.2 smoke test (verified, not printed blindly).
EXPECTED = {
    "start": "DDDDD",
    "best": "ABCDA",
    "initial_objective": 4.0,
    "final_objective": 0.8,
    "restarts": 6,
    "spread": 0.0,
}


def toy_scorer(seq: str) -> list[float]:
    """Return one energy per scenario (lower is better). Purely symbolic."""
    return [float(sum(a != b for a, b in zip(seq, t))) for t in TARGETS]


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def section_b() -> dict:
    print("=" * 72)
    print("SECTION B — robust optimizer demo (abstract 'ABCD' toy objective)")
    print("=" * 72)
    cfg = AnnealingConfig(random_seed=SEED, steps_per_temperature=50, max_steps=4000)
    print(f"  alphabet={ALPHABET!r}  length={LENGTH}  scenarios={len(TARGETS)}  seed={SEED}")

    # 1-3: single run, initial vs final objective, length preservation.
    run = RobustSequenceAnnealer(toy_scorer, cfg, alphabet=ALPHABET).optimize(START)
    initial_obj = aggregate_robust_energy(
        toy_scorer(START),
        worst_case_fraction=cfg.worst_case_fraction,
        worst_case_weight=cfg.worst_case_weight,
    )
    print(f"  initial sequence : {START}  energies={toy_scorer(START)}  objective={initial_obj:.4f}")
    print(f"  best    sequence : {run.best_sequence}  energies={list(run.best_variant_energies)}  objective={run.best_objective:.4f}")
    length_ok = len(run.best_sequence) == LENGTH
    print(f"  length preserved : {length_ok} (len={len(run.best_sequence)})")

    # 4: repeated-run determinism (same seed/start -> identical).
    run_again = RobustSequenceAnnealer(toy_scorer, cfg, alphabet=ALPHABET).optimize(START)
    deterministic = (
        run.best_sequence == run_again.best_sequence
        and _close(run.best_objective, run_again.best_objective)
    )
    print(f"  repeated-run deterministic : {deterministic}")

    # 5: multi-start consistency.
    ms = anneal_multistart(
        toy_scorer, cfg, n_restarts=EXPECTED["restarts"],
        sequence_length=LENGTH, alphabet=ALPHABET,
    )
    print(f"  multi-start ({EXPECTED['restarts']}) objectives : {[round(o, 4) for o in ms.restart_objectives]}")
    print(f"  multi-start best           : {ms.best.best_sequence}  objective={ms.best.best_objective:.4f}")
    print(f"  multi-start spread         : {ms.objective_spread:.4f} (0 => all restarts agreed)")

    # Verify against the recorded regression expectations; explain any drift.
    checks = {
        "start": START == EXPECTED["start"],
        "best_sequence": run.best_sequence == EXPECTED["best"],
        "initial_objective": _close(initial_obj, EXPECTED["initial_objective"]),
        "final_objective": _close(run.best_objective, EXPECTED["final_objective"]),
        "length_preserved": length_ok,
        "deterministic": deterministic,
        "multistart_spread": _close(ms.objective_spread, EXPECTED["spread"]),
    }
    all_ok = all(checks.values())
    print()
    if all_ok:
        print("  REGRESSION: all expectations met (matches Phase 5C.2 smoke test).")
    else:
        failed = [k for k, v in checks.items() if not v]
        print(f"  REGRESSION DRIFT in: {', '.join(failed)}")
        print("  The current implementation produced a different result than the")
        print("  recorded Phase 5C.2 expectation above. Investigate the optimizer")
        print("  change rather than treating the expected values as ground truth.")
    print()
    return {"all_ok": all_ok, "checks": checks}


# --------------------------------------------------------------------------- #
# Section C — honest capability summary
# --------------------------------------------------------------------------- #
CAPABILITIES = [
    ("Potts/PLM", "implemented and historically tested"),
    ("GNN residual", "implemented and historically tested"),
    ("Structural contact analysis", "existing results and visualizations available"),
    ("GB1 retrospective benchmark", "reported results; not independently reproduced in this phase"),
    ("Robust annealing", "current unit tests and symbolic smoke test (this script)"),
    ("Potts/GNN-to-annealer integration", "NOT implemented"),
    ("Current/new model's own 2D map / 3D protein visualization", "NOT yet generated"),
    ("Biological function validation", "NOT established"),
]

DISCLAIMER = (
    "This demonstration verifies separate computational research components. "
    "It does not demonstrate an integrated or experimentally validated "
    "de novo protein-design system."
)


def section_c() -> None:
    print("=" * 72)
    print("SECTION C — honest capability summary")
    print("=" * 72)
    for name, state in CAPABILITIES:
        print(f"  - {name}: {state}")
    print()
    print("  " + DISCLAIMER)
    print()


def presentation_guide() -> None:
    print("=" * 72)
    print("THREE-STEP PRESENTATION GUIDE")
    print("=" * 72)
    print("  1. Open the existing structural visualization")
    print("     (outputs/structure_views/gb1_1PGB_chainA.html).")
    print("  2. Show the existing GB1 benchmark plot")
    print("     (figures/gb1_prediction_scatter.png) and explain the HONEST")
    print("     negative result: adding the GNN residual lowered correlation.")
    print("  3. Run this abstract optimizer demonstration and explain the")
    print("     objective-agnostic design (it scores a caller-supplied objective).")
    print()
    print("  Note: these are three SEPARATE components. They do NOT form an")
    print("  integrated biological pipeline.")
    print()


def main() -> int:
    print()
    print("Protein Design From Scratch — minimal research-prototype demo")
    print(f"(repository root: {REPO_ROOT})")
    print()
    section_a()
    result = section_b()
    section_c()
    presentation_guide()
    # Non-zero exit if the optimizer regression drifted, so the demo is a check too.
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
