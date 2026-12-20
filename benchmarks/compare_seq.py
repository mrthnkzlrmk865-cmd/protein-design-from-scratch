"""Sequence-conditioned GNN comparison (brief 2, sections 4-8).

A separately versioned benchmark that does NOT touch the legacy A/B/C/D results
(benchmarks/results/synthetic_main.json). It compares five models on identical
splits:

    A           PairwiseRegressor            -- pairwise (Potts) ceiling
    B_static    PottsGNNResidualRegressor    -- legacy static-field GNN (control);
                                                bilinear in the scored sequence
    B_sequence  SequenceConditionedGNNRegressor -- new: message passing over node
                                                features = one-hot(scored seq) +
                                                positional identity (+ optional
                                                static Potts context), on frozen A
    C           MLPRegressor                 -- one-hot MLP (universal)
    D_sequence  ResidualMLPRegressor         -- MLP residual on the SAME frozen A,
                                                trainable params matched to
                                                B_sequence

Conditions use the PURE (ANOVA-centered) generator so "order k" means a genuine
k-way interaction with vanishing lower-order marginals, and the per-order
variance share is an exact population decomposition. Interpolation and
extrapolation are kept separate; extrapolation is evaluated on several distinct
held-out position subsets rather than a single one.

Scope: synthetic fitness with known ground truth only. Nothing here is a
statistical sequence energy, a binding energy, an experimental affinity, or a
biological function.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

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
    SequenceConditionedGNNRegressor,
    MLPRegressor,
    ResidualMLPRegressor,
    TrainConfig,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RESULTS = _PROJECT_ROOT / "benchmarks" / "results"

MODEL_ORDER = [
    "A:pairwise",
    "B:potts+gnn",            # B_static (legacy control)
    "B_sequence:seq-gnn",
    "C:mlp",
    "D_sequence:residual-mlp",
]


@dataclass(frozen=True)
class SeqConditionSpec:
    """A named PURE synthetic landscape and shared capacity settings."""

    name: str
    n_positions: int
    n_states: int
    order_counts: dict[int, int]
    magnitudes: dict[int, float]
    n_samples: int = 1800
    noise_std: float = 0.0
    # Legacy static GNN (B_static) capacity (repo defaults).
    gnn_hidden: int = 16
    gnn_layers: int = 3
    gnn_top_k: int = 4
    # Sequence-conditioned GNN (B_sequence) capacity.
    seq_hidden: int = 32
    seq_layers: int = 2
    seq_readout: str = "concat"
    seq_topology: str = "complete"
    seq_top_k: int = 4
    seq_use_context: bool = False
    # MLP capacity (model C).
    mlp_hidden: int = 128
    mlp_depth: int = 2

    def ground_truth(self, seed: int) -> GroundTruth:
        # PURE components: genuine k-way interactions, exact variance shares.
        return make_ground_truth(
            self.n_positions, self.n_states, self.order_counts, self.magnitudes,
            seed=seed, pure=True,
        )


def default_conditions(n_positions: int = 6, n_states: int = 4,
                       n_samples: int = 1200) -> list[SeqConditionSpec]:
    """Pure third-order, pure fourth-order, mixed-order, and a pairwise control."""
    common = dict(n_positions=n_positions, n_states=n_states, n_samples=n_samples)
    return [
        SeqConditionSpec(
            name="pure_pairwise",
            order_counts={1: n_positions, 2: 4},
            magnitudes={1: 1.0, 2: 1.0}, **common,
        ),
        SeqConditionSpec(
            name="pure_third_order",
            order_counts={1: n_positions, 2: 3, 3: 3},
            magnitudes={1: 1.0, 2: 0.7, 3: 1.4}, **common,
        ),
        SeqConditionSpec(
            name="pure_fourth_order",
            order_counts={1: n_positions, 2: 3, 4: 2},
            magnitudes={1: 1.0, 2: 0.7, 4: 1.6}, **common,
        ),
        SeqConditionSpec(
            name="pure_mixed_order",
            order_counts={1: n_positions, 2: 3, 3: 2, 4: 1},
            magnitudes={1: 1.0, 2: 0.7, 3: 1.1, 4: 1.3}, **common,
        ),
    ]


def candidate_held_subsets(gt: GroundTruth, max_subsets: int = 2) -> list[tuple[int, ...]]:
    """Distinct highest-order position subsets to hold out for extrapolation.

    Tests generalization to unseen joint combinations at the positions that
    actually carry the top-order interaction, over MORE THAN ONE such subset so
    the extrapolation conclusion does not hinge on a single choice.
    """
    top = gt.max_order
    subsets = []
    for term in gt.terms:
        if term.order == top and term.positions not in subsets:
            subsets.append(term.positions)
    if not subsets:  # pragma: no cover - defensive
        subsets = [tuple(range(min(2, gt.n_positions)))]
    return subsets[:max_subsets]


@dataclass
class SeqRunResult:
    condition: str
    split_kind: str
    held_positions: tuple[int, ...] | None
    seed: int
    interaction_order_config: dict[int, int]
    population_variance_by_order: dict[int, float]
    n_train: int
    n_val: int
    n_test: int
    seq_topology: str
    trainable_params: dict[str, int]
    total_params: dict[str, int]
    test_metrics: dict[str, dict[str, float]]
    train_metrics: dict[str, dict[str, float]]
    leakage_checked: bool

    def as_dict(self) -> dict:
        d = asdict(self)
        d["held_positions"] = list(self.held_positions) if self.held_positions else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SeqRunResult":
        d = dict(d)
        hp = d.get("held_positions")
        d["held_positions"] = tuple(hp) if hp else None
        # JSON turns dict int-keys into strings; restore ints for order maps.
        for k in ("interaction_order_config", "population_variance_by_order"):
            if isinstance(d.get(k), dict):
                d[k] = {int(kk): vv for kk, vv in d[k].items()}
        return cls(**d)


def _cfg(base: TrainConfig, seed: int, **over) -> TrainConfig:
    kw = dict(lr=base.lr, max_epochs=base.max_epochs, patience=base.patience,
              weight_decay=base.weight_decay, seed=seed)
    kw.update(over)
    return TrainConfig(**kw)


def run_once(
    spec: SeqConditionSpec,
    split_kind: str,
    seed: int,
    held_positions: tuple[int, ...] | None = None,
    pairwise_cfg: TrainConfig | None = None,
    seq_cfg: TrainConfig | None = None,
    static_cfg: TrainConfig | None = None,
    mlp_cfg: TrainConfig | None = None,
) -> SeqRunResult:
    """Train and evaluate all five models for one (condition, split, seed).

    The sequence-conditioned GNN (B_sequence) is given a generous optimization
    budget with early-stopping effectively disabled: its residual's validation
    loss can rise before it falls, so an aggressive patience collapses it to the
    frozen base (a documented finding, see docs). The trainer restores the
    best-validation checkpoint regardless, so a long budget never overfits; it
    only ensures the architecture gets a fair chance to fit before any
    structure-vs-capacity conclusion is drawn (brief section 8).
    """
    pairwise_cfg = pairwise_cfg or TrainConfig(lr=0.05, max_epochs=600, patience=120)
    seq_cfg = seq_cfg or TrainConfig(lr=0.012, max_epochs=1100, patience=1100)
    static_cfg = static_cfg or TrainConfig(lr=0.01, max_epochs=800, patience=800)
    mlp_cfg = mlp_cfg or TrainConfig(lr=0.01, max_epochs=700, patience=120)

    gt = spec.ground_truth(seed=seed)
    data = make_dataset(gt, spec.n_samples, seed=seed, noise_std=spec.noise_std)

    if split_kind == "interpolation":
        split = interpolation_split(data, seed=seed)
        assert_no_sequence_leakage(split)
        held = None
    elif split_kind == "extrapolation":
        held = held_positions
        if held is None:
            held = candidate_held_subsets(gt, 1)[0]
        split = extrapolation_split(data, held_positions=held, seed=seed)
        assert_no_sequence_leakage(split)
        assert_no_combination_leakage(split, held)
    else:
        raise ValueError(f"unknown split_kind: {split_kind}")

    # A: pairwise ceiling (frozen base for the residual models).
    A = PairwiseRegressor(spec.n_positions, spec.n_states, _cfg(pairwise_cfg, seed))
    A.fit(split)
    # B_static: legacy static-field GNN residual on its own frozen base copy.
    A_for_static = PairwiseRegressor(spec.n_positions, spec.n_states, _cfg(pairwise_cfg, seed))
    A_for_static.fit(split)
    B_static = PottsGNNResidualRegressor(
        A_for_static, hidden_dim=spec.gnn_hidden, n_layers=spec.gnn_layers,
        top_k=spec.gnn_top_k, config=_cfg(static_cfg, seed),
    )
    B_static.fit(split)
    # B_sequence: sequence-conditioned GNN residual on frozen A.
    B_seq = SequenceConditionedGNNRegressor(
        A, hidden_dim=spec.seq_hidden, n_layers=spec.seq_layers,
        topology=spec.seq_topology, top_k=spec.seq_top_k,
        use_potts_context=spec.seq_use_context, readout=spec.seq_readout,
        config=_cfg(seq_cfg, seed),
    )
    B_seq.fit(split)
    # C: one-hot MLP.
    C = MLPRegressor(spec.n_positions, spec.n_states, hidden_dim=spec.mlp_hidden,
                     depth=spec.mlp_depth, config=_cfg(mlp_cfg, seed))
    C.fit(split)
    # D_sequence: MLP residual on the SAME frozen A, matched to B_sequence params.
    D_seq = ResidualMLPRegressor(
        A, target_parameters=B_seq.n_trainable_parameters, depth=spec.mlp_depth,
        config=_cfg(mlp_cfg, seed),
    )
    D_seq.fit(split)

    models = {m.name: m for m in (A, B_static, B_seq, C, D_seq)}
    test_metrics = {n: regression_metrics(split.test.y_true, m.predict(split.test.X))
                    for n, m in models.items()}
    train_metrics = {n: regression_metrics(split.train.y_true, m.predict(split.train.X))
                     for n, m in models.items()}
    trainable = {n: m.n_trainable_parameters for n, m in models.items()}
    total = {n: getattr(m, "total_parameters", m.n_trainable_parameters)
             for n, m in models.items()}

    return SeqRunResult(
        condition=spec.name,
        split_kind=split_kind,
        held_positions=held,
        seed=seed,
        interaction_order_config=dict(gt.order_counts),
        population_variance_by_order=gt.population_variance_by_order(),
        n_train=len(split.train), n_val=len(split.val), n_test=len(split.test),
        seq_topology=spec.seq_topology,
        trainable_params=trainable,
        total_params=total,
        test_metrics=test_metrics,
        train_metrics=train_metrics,
        leakage_checked=True,
    )


@dataclass
class SeqAggregate:
    condition: str
    split_kind: str
    held_positions: tuple[int, ...] | None
    model: str
    metric: str
    mean: float
    std: float
    n_seeds: int
    values: list[float]

    def as_dict(self) -> dict:
        d = asdict(self)
        d["held_positions"] = list(self.held_positions) if self.held_positions else None
        return d


def aggregate(results: list[SeqRunResult], metric: str = "pearson") -> list[SeqAggregate]:
    """Mean/std of one TEST metric across seeds, per (condition, split, held, model)."""
    buckets: dict[tuple, list[float]] = {}
    for r in results:
        for model, mets in r.test_metrics.items():
            key = (r.condition, r.split_kind, r.held_positions, model)
            buckets.setdefault(key, []).append(mets[metric])
    out = []
    for (cond, split_kind, held, model), vals in buckets.items():
        clean = [v for v in vals if v == v]
        mean = statistics.fmean(clean) if clean else float("nan")
        std = statistics.pstdev(clean) if len(clean) > 1 else 0.0
        out.append(SeqAggregate(cond, split_kind, held, model, metric, mean, std,
                                len(vals), vals))
    return out


def topology_ablation(
    spec: SeqConditionSpec, seeds: list[int],
    seq_cfg: TrainConfig | None = None, pairwise_cfg: TrainConfig | None = None,
) -> dict:
    """B_sequence complete graph vs sparse Potts-derived top-k (interpolation).

    Lightweight: fits only the shared frozen base A and the two B_sequence
    variants (not the full five-model panel), since only B_sequence's topology
    changes here.
    """
    pairwise_cfg = pairwise_cfg or TrainConfig(lr=0.05, max_epochs=600, patience=120)
    seq_cfg = seq_cfg or TrainConfig(lr=0.012, max_epochs=1100, patience=1100)
    out: dict[str, list[float]] = {"complete": [], "topk": []}
    for seed in seeds:
        gt = spec.ground_truth(seed=seed)
        data = make_dataset(gt, spec.n_samples, seed=seed, noise_std=spec.noise_std)
        split = interpolation_split(data, seed=seed)
        assert_no_sequence_leakage(split)
        A = PairwiseRegressor(spec.n_positions, spec.n_states, _cfg(pairwise_cfg, seed))
        A.fit(split)
        for topo in ("complete", "topk"):
            B = SequenceConditionedGNNRegressor(
                A, hidden_dim=spec.seq_hidden, n_layers=spec.seq_layers,
                topology=topo, top_k=spec.seq_top_k,
                use_potts_context=spec.seq_use_context, readout=spec.seq_readout,
                config=_cfg(seq_cfg, seed),
            )
            B.fit(split)
            out[topo].append(
                regression_metrics(split.test.y_true, B.predict(split.test.X))["pearson"]
            )
    return {
        topo: {"pearson_mean": statistics.fmean(v),
               "pearson_std": statistics.pstdev(v) if len(v) > 1 else 0.0,
               "values": v}
        for topo, v in out.items()
    }


def _init_worker() -> None:
    try:
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    except Exception:
        pass


def _worker_run_once(task):
    """Run one (spec, split, seed, held) in a fresh process and return its dict.

    Each run executes in its own short-lived worker (Pool maxtasksperchild=1).
    This keeps every run in the fast regime: training many full-batch models in
    one long-lived process otherwise slows down several-fold after a handful of
    fits (a torch/CPU-threading accumulation effect), which would make the suite
    take far longer and give uneven, misleading wall times.
    """
    spec, split_kind, seed, held = task
    _init_worker()
    return run_once(spec, split_kind, seed, held_positions=held).as_dict()


def _worker_ablation(task):
    spec, seeds = task
    _init_worker()
    return topology_ablation(spec, seeds)


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:  # pragma: no cover
        return "unknown"


def environment_metadata() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": "cpu",  # all models run on CPU in this environment
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_revision": _git_revision(),
    }


def run_suite(
    conditions: list[SeqConditionSpec] | None = None,
    seeds: list[int] | None = None,
    held_per_condition: int = 2,
    with_topology_ablation: bool = True,
    checkpoint_path: str | Path | None = None,
    isolate_runs: bool = True,
) -> dict:
    import multiprocessing as mp

    conditions = conditions or default_conditions()
    seeds = seeds or [0, 1, 2, 3, 4]
    results: list[SeqRunResult] = []

    # Per-run checkpoint: append each completed run as one JSON line, so an
    # interrupted long run loses at most the run in flight (the aggregates and
    # ablation can be rebuilt from the checkpoint if needed).
    ckpt = Path(checkpoint_path) if checkpoint_path else None
    if ckpt:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text("")

    def _record(r: SeqRunResult) -> None:
        results.append(r)
        if ckpt:
            with ckpt.open("a") as fh:
                fh.write(json.dumps(r.as_dict()) + "\n")

    # Build the full (spec, split, seed, held) task list.
    tasks = []
    for spec in conditions:
        for seed in seeds:
            tasks.append((spec, "interpolation", seed, None))
        gt0 = spec.ground_truth(seed=seeds[0])
        for held in candidate_held_subsets(gt0, held_per_condition):
            for seed in seeds:
                tasks.append((spec, "extrapolation", seed, held))

    if isolate_runs:
        # One fresh forked worker per run (maxtasksperchild=1) avoids the
        # multi-fit slowdown; results stream back in order.
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=1, maxtasksperchild=1) as pool:
            for d in pool.imap(_worker_run_once, tasks):
                _record(SeqRunResult.from_dict(d))
    else:
        for task in tasks:
            spec, split_kind, seed, held = task
            _record(run_once(spec, split_kind, seed, held_positions=held))

    payload = {
        "benchmark": "sequence_conditioned_gnn",
        "schema_version": 1,
        "environment": environment_metadata(),
        "seeds": seeds,
        "model_order": MODEL_ORDER,
        "notes": (
            "Synthetic PURE (ANOVA-centered) ground truth only. Targets are not "
            "statistical sequence energies, binding energies, experimental "
            "affinities, or biological functions. B:potts+gnn is the legacy "
            "static-field control (bilinear in the scored sequence)."
        ),
        "conditions": [asdict(s) for s in conditions],
        "runs": [r.as_dict() for r in results],
        "aggregate": {
            m: [a.as_dict() for a in aggregate(results, m)]
            for m in ("pearson", "spearman", "rmse", "mae")
        },
    }
    if with_topology_ablation:
        abl_spec = next(s for s in conditions if s.name == "pure_third_order")
        abl_seeds = seeds[:3]
        if isolate_runs:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=1, maxtasksperchild=1) as pool:
                abl_result = pool.apply(_worker_ablation, ((abl_spec, abl_seeds),))
        else:
            abl_result = topology_ablation(abl_spec, abl_seeds)
        payload["topology_ablation"] = {
            "condition": abl_spec.name,
            "split_kind": "interpolation",
            "seeds": abl_seeds,
            "result": abl_result,
        }
    return payload


def format_table(results_payload: dict, metric: str = "pearson") -> str:
    aggs = results_payload["aggregate"][metric]
    lines = [f"metric = {metric} (test, mean +/- std over seeds)"]
    header = (f"{'condition':<18}{'split':<14}{'held':<12}"
              + "".join(f"{m.split(':')[0]:>14}" for m in MODEL_ORDER))
    lines.append(header)
    lines.append("-" * len(header))
    # group by (condition, split, held)
    groups: dict[tuple, dict[str, SeqAggregate]] = {}
    for a in aggs:
        held = tuple(a["held_positions"]) if a["held_positions"] else None
        groups.setdefault((a["condition"], a["split_kind"], held), {})[a["model"]] = a
    for (cond, split_kind, held), by_model in groups.items():
        cells = []
        for m in MODEL_ORDER:
            a = by_model.get(m)
            cells.append(f"{a['mean']:.3f}" if a else "n/a")
        held_s = ",".join(str(p) for p in held) if held else "-"
        lines.append(f"{cond:<18}{split_kind:<14}{held_s:<12}"
                     + "".join(f"{c:>14}" for c in cells))
    return "\n".join(lines)


def main() -> None:
    # Use all available cores; torch otherwise sometimes runs single-threaded
    # here, which makes the many full-batch fits several times slower.
    try:
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    except Exception:
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(_RESULTS / "sequence_conditioned.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--held-per-condition", type=int, default=2)
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="tiny smoke run (1 condition, 2 seeds)")
    args = parser.parse_args()

    if args.quick:
        conds = [default_conditions()[1]]  # pure_third_order only
        seeds = args.seeds[:2]
    else:
        conds = default_conditions()
        seeds = args.seeds

    ckpt = str(Path(args.out).with_suffix(".runs.jsonl"))
    t0 = time.time()
    payload = run_suite(conds, seeds, args.held_per_condition, not args.no_ablation,
                        checkpoint_path=ckpt)
    payload["wall_time_seconds"] = round(time.time() - t0, 1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(format_table(payload, "pearson"))
    print(f"\nwrote {out}  ({payload['wall_time_seconds']}s)")


if __name__ == "__main__":
    main()
