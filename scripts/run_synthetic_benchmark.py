"""Run the synthetic higher-order epistasis benchmark (brief section 4).

Trains models A/B/C/D on a ladder of interaction-order conditions, on both
interpolation and extrapolation splits, across several seeds, and reports
Pearson/Spearman/RMSE tables plus a JSON with the full configuration and every
per-seed result so each number is traceable to its config and seed.

Example:
    python scripts/run_synthetic_benchmark.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarks.compare import (
    default_conditions,
    run_once,
    format_table,
)
from benchmarks.models import TrainConfig

RESULTS_DIR = _PROJECT_ROOT / "benchmarks" / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-positions", type=int, default=6)
    parser.add_argument("--n-states", type=int, default=4)
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--splits", nargs="+", default=["interpolation", "extrapolation"])
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None,
                        help="JSON output path (default: benchmarks/results/synthetic_<ts>.json)")
    args = parser.parse_args()

    conditions = default_conditions(args.n_positions, args.n_states, args.n_samples)
    base_cfg = TrainConfig(lr=args.lr, max_epochs=args.max_epochs, patience=args.patience)

    results = []
    for spec in conditions:
        for split_kind in args.splits:
            for seed in args.seeds:
                print(f"[run] condition={spec.name:<14} split={split_kind:<14} seed={seed} ...",
                      flush=True)
                res = run_once(spec, split_kind, seed, base_cfg)
                results.append(res)

    print()
    for metric in ("pearson", "spearman", "rmse"):
        print(format_table(results, metric))
        print()

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seeds": args.seeds,
            "n_positions": args.n_positions,
            "n_states": args.n_states,
            "n_samples": args.n_samples,
            "splits": args.splits,
            "train": {"lr": args.lr, "max_epochs": args.max_epochs, "patience": args.patience},
        },
        "conditions": {
            s.name: {
                "order_counts": s.order_counts, "magnitudes": s.magnitudes,
                "gnn": {"hidden": s.gnn_hidden, "layers": s.gnn_layers, "top_k": s.gnn_top_k},
                "mlp": {"hidden": s.mlp_hidden, "depth": s.mlp_depth},
            }
            for s in conditions
        },
        "runs": [r.as_dict() for r in results],
    }
    out = args.out or (RESULTS_DIR / f"synthetic_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"[out] wrote {len(results)} runs to {out}")


if __name__ == "__main__":
    main()
