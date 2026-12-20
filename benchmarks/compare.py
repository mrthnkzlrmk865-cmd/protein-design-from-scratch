"""Controlled A/B/C/D comparison on the synthetic epistasis benchmark.

One run fixes a *condition* (a ground-truth interaction profile), a *split kind*
(interpolation or extrapolation), and a *seed*, builds the four models on the
identical split, and records every metric together with the exact configuration
and seed that produced it. All four models see the same train/val/test data, so
differences are attributable to the models, not the data (brief section 5:
baseline fairness, identical splits, traceability).

Models (see benchmarks/models.py): A pairwise (Potts form), B Potts+GNN residual
(the repo architecture, pairwise in the scored sequence), C MLP, D MLP with
parameter count matched to B.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import statistics

import numpy as np

from benchmarks.synthetic_epistasis import (
    GroundTruth,
    Split,
    make_ground_truth,
    make_dataset,
    interpolation_split,
    extrapolation_split,
    assert_no_sequence_leakage,
    assert_no_combination_leakage,
    regression_metrics,
)
from benchmarks.models import (
    PairwiseRegressor,
    PottsGNNResidualRegressor,
    MLPRegressor,
    ParameterMatchedMLP,
    TrainConfig,
)

MODEL_ORDER = ["A:pairwise", "B:potts+gnn", "C:mlp", "D:param-matched-mlp"]


@dataclass(frozen=True)
class ConditionSpec:
    """A named synthetic landscape and its sampling settings."""

    name: str
    n_positions: int
    n_states: int
    order_counts: dict[int, int]
    magnitudes: dict[int, float]
    n_samples: int = 2000
    noise_std: float = 0.0
    # GNN / MLP capacity knobs (kept modest and shared across conditions).
    gnn_hidden: int = 16
    gnn_layers: int = 3
    gnn_top_k: int = 4
    mlp_hidden: int = 128
    mlp_depth: int = 2

    def ground_truth(self, seed: int) -> GroundTruth:
        return make_ground_truth(
            self.n_positions, self.n_states, self.order_counts, self.magnitudes, seed=seed
        )


def default_conditions(n_positions: int = 6, n_states: int = 4, n_samples: int = 2000) -> list[ConditionSpec]:
    """A ladder of interaction orders, holding additive+pairwise fixed."""
    base_singletons = n_positions
    common = dict(n_positions=n_positions, n_states=n_states, n_samples=n_samples)
    return [
        ConditionSpec(
            name="pairwise_only",
            order_counts={1: base_singletons, 2: 4},
            magnitudes={1: 1.0, 2: 0.9}, **common,
        ),
        ConditionSpec(
            name="third_order",
            order_counts={1: base_singletons, 2: 4, 3: 3},
            magnitudes={1: 1.0, 2: 0.8, 3: 1.2}, **common,
        ),
        ConditionSpec(
            name="fourth_order",
            order_counts={1: base_singletons, 2: 4, 4: 2},
            magnitudes={1: 1.0, 2: 0.8, 4: 1.2}, **common,
        ),
        ConditionSpec(
            name="mixed_orders",
            order_counts={1: base_singletons, 2: 4, 3: 3, 4: 1},
            magnitudes={1: 1.0, 2: 0.8, 3: 1.0, 4: 1.0}, **common,
        ),
    ]


def _highest_order_positions(gt: GroundTruth) -> tuple[int, ...]:
    """Positions of a highest-order term, to stress extrapolation there."""
    top = max(gt.terms, key=lambda t: t.order)
    return top.positions


def make_split(spec: ConditionSpec, gt: GroundTruth, split_kind: str, seed: int) -> tuple[Split, tuple[int, ...] | None]:
    data = make_dataset(gt, spec.n_samples, seed=seed, noise_std=spec.noise_std)
    if split_kind == "interpolation":
        split = interpolation_split(data, seed=seed)
        assert_no_sequence_leakage(split)
        return split, None
    if split_kind == "extrapolation":
        held = _highest_order_positions(gt)
        # Extrapolation needs >= 2 held positions to be a meaningful
        # combination hold-out; fall back to the first two positions otherwise.
        if len(held) < 2:
            held = tuple(range(min(2, spec.n_positions)))
        split = extrapolation_split(data, held_positions=held, seed=seed)
        assert_no_sequence_leakage(split)
        assert_no_combination_leakage(split, held)
        return split, held
    raise ValueError(f"unknown split_kind: {split_kind}")


@dataclass
class RunResult:
    condition: str
    split_kind: str
    seed: int
    held_positions: tuple[int, ...] | None
    variance_by_order: dict[int, float]
    n_train: int
    n_val: int
    n_test: int
    params: dict[str, int]
    metrics: dict[str, dict[str, float]]  # model -> metric -> value (on test)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["held_positions"] = list(self.held_positions) if self.held_positions else None
        return d


def run_once(spec: ConditionSpec, split_kind: str, seed: int, train_config: TrainConfig | None = None) -> RunResult:
    """Train and evaluate all four models for one (condition, split, seed)."""
    cfg = train_config or TrainConfig(seed=seed)
    cfg = TrainConfig(lr=cfg.lr, max_epochs=cfg.max_epochs, patience=cfg.patience,
                      weight_decay=cfg.weight_decay, seed=seed)

    gt = spec.ground_truth(seed=seed)
    split, held = make_split(spec, gt, split_kind, seed)

    A = PairwiseRegressor(spec.n_positions, spec.n_states, cfg)
    A.fit(split)
    B = PottsGNNResidualRegressor(A, hidden_dim=spec.gnn_hidden, n_layers=spec.gnn_layers,
                                  top_k=spec.gnn_top_k, config=cfg)
    B.fit(split)
    C = MLPRegressor(spec.n_positions, spec.n_states, hidden_dim=spec.mlp_hidden,
                     depth=spec.mlp_depth, config=cfg)
    C.fit(split)
    D = ParameterMatchedMLP(spec.n_positions, spec.n_states,
                            target_parameters=B.n_trainable_parameters,
                            depth=spec.mlp_depth, config=cfg)
    D.fit(split)

    models = {m.name: m for m in (A, B, C, D)}
    metrics = {
        name: regression_metrics(split.test.y_true, model.predict(split.test.X))
        for name, model in models.items()
    }
    params = {name: model.n_trainable_parameters for name, model in models.items()}

    return RunResult(
        condition=spec.name,
        split_kind=split_kind,
        seed=seed,
        held_positions=held,
        variance_by_order=gt.variance_by_order(split.test.X),
        n_train=len(split.train), n_val=len(split.val), n_test=len(split.test),
        params=params,
        metrics=metrics,
    )


@dataclass
class Aggregate:
    condition: str
    split_kind: str
    model: str
    metric: str
    mean: float
    std: float
    n_seeds: int
    values: list[float]


def aggregate(results: list[RunResult], metric: str = "pearson") -> list[Aggregate]:
    """Mean/std of one metric across seeds, per (condition, split, model)."""
    buckets: dict[tuple[str, str, str], list[float]] = {}
    for r in results:
        for model, mets in r.metrics.items():
            buckets.setdefault((r.condition, r.split_kind, model), []).append(mets[metric])
    out: list[Aggregate] = []
    for (cond, split_kind, model), vals in buckets.items():
        clean = [v for v in vals if v == v]  # drop NaN
        mean = statistics.fmean(clean) if clean else float("nan")
        std = statistics.pstdev(clean) if len(clean) > 1 else 0.0
        out.append(Aggregate(cond, split_kind, model, metric, mean, std, len(vals), vals))
    return out


def format_table(results: list[RunResult], metric: str = "pearson") -> str:
    """A compact text table of mean+/-std per condition/split/model."""
    aggs = aggregate(results, metric)
    conditions = sorted({a.condition for a in aggs})
    splits = sorted({a.split_kind for a in aggs})
    lookup = {(a.condition, a.split_kind, a.model): a for a in aggs}

    lines = [f"metric = {metric} (mean +/- std over seeds)"]
    header = f"{'condition':<16}{'split':<15}" + "".join(f"{m:>22}" for m in MODEL_ORDER)
    lines.append(header)
    lines.append("-" * len(header))
    for cond in conditions:
        for split_kind in splits:
            cells = []
            for model in MODEL_ORDER:
                a = lookup.get((cond, split_kind, model))
                cells.append(f"{a.mean:.3f}+/-{a.std:.3f}" if a else "n/a")
            lines.append(f"{cond:<16}{split_kind:<15}" + "".join(f"{c:>22}" for c in cells))
    return "\n".join(lines)
