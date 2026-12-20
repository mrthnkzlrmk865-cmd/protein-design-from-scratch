"""Run the sequence-conditioned GNN benchmark (brief 2, sections 4-8).

Thin wrapper around ``benchmarks.compare_seq`` so the runner is discoverable
alongside the other scripts. Compares A / B_static / B_sequence / C /
D_sequence on pure (ANOVA-centered) synthetic landscapes, over interpolation
and extrapolation, across >=5 seeds, and writes a fully-specified JSON. Does
NOT touch the legacy benchmarks/results/synthetic_main.json.

Example:
    python scripts/run_sequence_conditioned_benchmark.py --seeds 0 1 2 3 4
    python scripts/run_sequence_conditioned_benchmark.py --quick      # smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarks.compare_seq import main

if __name__ == "__main__":
    main()
