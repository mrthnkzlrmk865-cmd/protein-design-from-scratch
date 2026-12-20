"""Automated scientific-validation checks for the synthetic benchmark.

These turn the brief's section-5 requirements into reusable, testable functions
rather than prose promises: leakage, reproducibility, seed sensitivity,
overfitting, dataset balance, parameter counts, and the benchmark's headline
scientific claims as explicit invariants. Each returns a small report dict (and,
where it is a hard guarantee, raises on violation) so the test suite and the
experiment runner can both call them.
"""

from __future__ import annotations

import statistics

import numpy as np

from benchmarks.synthetic_epistasis import (
    Split,
    assert_no_sequence_leakage,
    assert_no_combination_leakage,
    regression_metrics,
)
from benchmarks.compare import RunResult, aggregate


def leakage_report(split: Split, held_positions: tuple[int, ...] | None = None) -> dict:
    """Hard leakage guarantees. Raises AssertionError on any violation."""
    assert_no_sequence_leakage(split)
    if held_positions is not None:
        assert_no_combination_leakage(split, held_positions)
    return {
        "ok": True,
        "n_train": len(split.train),
        "n_val": len(split.val),
        "n_test": len(split.test),
        "held_positions": list(held_positions) if held_positions else None,
    }


def class_balance_report(split: Split, n_states: int) -> dict:
    """Per-position state-frequency spread in the training set.

    A hugely imbalanced training set (some states barely observed at a position)
    makes those states' effects unidentifiable. This reports the max/min state
    frequency so imbalance is visible rather than silent.
    """
    X = split.train.X
    L = X.shape[1]
    min_freq = 1.0
    max_freq = 0.0
    for pos in range(L):
        counts = np.bincount(X[:, pos], minlength=n_states).astype(float)
        freq = counts / counts.sum()
        min_freq = min(min_freq, float(freq.min()))
        max_freq = max(max_freq, float(freq.max()))
    return {"min_state_frequency": min_freq, "max_state_frequency": max_freq,
            "balanced": max_freq <= 3.0 / n_states}  # heuristic flag


def overfitting_gap(model, split: Split) -> dict:
    """Train-vs-test generalization gap for a fitted model (on exact fitness)."""
    tr = regression_metrics(split.train.y_true, model.predict(split.train.X))
    te = regression_metrics(split.test.y_true, model.predict(split.test.X))
    return {
        "train_pearson": tr["pearson"], "test_pearson": te["pearson"],
        "pearson_gap": tr["pearson"] - te["pearson"],
        "train_rmse": tr["rmse"], "test_rmse": te["rmse"],
        "rmse_ratio": (te["rmse"] / tr["rmse"]) if tr["rmse"] > 0 else float("inf"),
    }


def seed_sensitivity(results: list[RunResult], metric: str = "pearson") -> dict:
    """Std of a metric across seeds, per (condition, split, model)."""
    aggs = aggregate(results, metric)
    per_key = {
        f"{a.condition}|{a.split_kind}|{a.model}": {"mean": a.mean, "std": a.std, "n": a.n_seeds}
        for a in aggs
    }
    stds = [a.std for a in aggs if a.std == a.std]
    return {
        "metric": metric,
        "max_std": max(stds) if stds else float("nan"),
        "mean_std": statistics.fmean(stds) if stds else float("nan"),
        "per_key": per_key,
    }


def reproducibility_report(run_fn, *args, **kwargs) -> dict:
    """Run a zero-arg-after-binding callable twice; confirm identical metrics.

    ``run_fn`` must return a RunResult. Raises AssertionError if the two runs
    disagree, so a loss of determinism fails loudly.
    """
    a = run_fn(*args, **kwargs)
    b = run_fn(*args, **kwargs)
    if a.metrics != b.metrics:
        raise AssertionError("non-reproducible run: metrics differ across identical calls")
    return {"ok": True, "metrics": a.metrics}


def expressivity_invariants(
    results: list[RunResult],
    metric: str = "pearson",
    ab_tol: float = 0.03,
    mlp_margin: float = 0.03,
) -> dict:
    """Encode the benchmark's scientific claims as checkable invariants.

    On interpolation:
      (1) A ~ B: the GNN residual does not beat the pairwise baseline by more
          than ab_tol (it is pairwise in the scored sequence).
      (2) On higher-order conditions, the MLP (C) beats the pairwise baseline
          (A) by at least mlp_margin (capacity captures higher-order signal).
    Returns per-condition booleans; does not raise (claims are empirical).
    """
    aggs = {(a.condition, a.split_kind, a.model): a.mean for a in aggregate(results, metric)}
    conditions = sorted({a.condition for a in aggregate(results, metric)})
    higher_order = {"third_order", "fourth_order", "mixed_orders"}

    ab_close = {}
    mlp_beats_pairwise = {}
    for cond in conditions:
        key = lambda m: aggs.get((cond, "interpolation", m))
        a, b, c = key("A:pairwise"), key("B:potts+gnn"), key("C:mlp")
        if a is not None and b is not None:
            ab_close[cond] = abs(a - b) <= ab_tol
        if cond in higher_order and a is not None and c is not None:
            mlp_beats_pairwise[cond] = (c - a) >= mlp_margin
    return {
        "metric": metric,
        "gnn_not_better_than_pairwise": ab_close,
        "mlp_beats_pairwise_on_higher_order": mlp_beats_pairwise,
        "all_invariants_hold": all(ab_close.values()) and all(mlp_beats_pairwise.values()),
    }
