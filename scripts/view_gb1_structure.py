#!/usr/bin/env python3
"""Render an interactive 3D view of a protein structure (GB1 by default).

This is a *visualization* utility. It loads an experimental structure, maps a
reference sequence onto the observed residues, highlights selected positions,
and writes a standalone, self-contained HTML file you can open in any browser.

A correct 3D visualization does NOT validate folding, stability, binding
affinity, or biological function. Do not draw structural or functional
conclusions from the appearance of a rendered structure.

Default reference target
-------------------------
The repository ships the experimental X-ray structure ``data/pdb_cache/1PGB.pdb``
(PDB 1PGB), the B1 immunoglobulin-binding domain of streptococcal protein G
("GB1"). Chain A is the single polymer chain, modeled as 56 contiguous residues
numbered 1-56 with no gaps, insertion codes, or alternate locations. This is a
verified non-pathogen reference used elsewhere in the project's GB1 benchmark.

The default highlighted positions are the four variable positions of the Wu et
al. (2016) GB1 deep-mutational-scanning quartet, which here fall at residue
numbers 39/40/41/54 (V/D/G/V in the wild-type sequence).

Usage examples
--------------
    # Default GB1 view (1PGB, chain A, quartet highlighted) -> outputs/
    python scripts/view_gb1_structure.py

    # A different structure, choosing a chain and highlight set
    python scripts/view_gb1_structure.py --structure path/to/file.cif \\
        --chain B --highlight 10 12 --no-sequence

    # Custom output path
    python scripts/view_gb1_structure.py --out /tmp/gb1.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from visualization import (
    ResidueId,
    StructureParseError,
    ViewerError,
    visualize_structure,
)

# --- Verified GB1 reference constants -------------------------------------
# These mirror scripts/run_gb1_benchmark.py (GB1_WT_SEQUENCE,
# GB1_VARIABLE_POSITIONS_1INDEXED), which is the canonical source of truth for
# the project's GB1 reference. A test (test_cli_gb1_constants_match_benchmark)
# asserts they stay in sync, so this file does not import the heavy benchmark
# module (torch/scipy) just to read two literals.
GB1_WT_SEQUENCE = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
GB1_VARIABLE_POSITIONS_1INDEXED = [39, 40, 41, 54]

_DEFAULT_STRUCTURE = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
_DEFAULT_CHAIN = "A"
_DEFAULT_OUT = _PROJECT_ROOT / "outputs" / "structure_views" / "gb1_1PGB_chainA.html"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="view_gb1_structure.py",
        description=(
            "Render an interactive 3D view of a protein structure to a "
            "standalone HTML file. Defaults to the repository's verified GB1 "
            "reference (PDB 1PGB, chain A)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "A correct 3D visualization does not validate folding, stability, "
            "binding affinity, or biological function."
        ),
    )
    p.add_argument(
        "--structure",
        type=Path,
        default=_DEFAULT_STRUCTURE,
        help="Path to a PDB (.pdb/.ent) or mmCIF (.cif/.mmcif) file. "
        "Default: the repository's GB1 reference (1PGB).",
    )
    p.add_argument(
        "--format",
        choices=["pdb", "mmcif"],
        default=None,
        help="Override structure format detection (default: infer from "
        "extension/content).",
    )
    p.add_argument(
        "--chain",
        default=None,
        help="Chain ID to focus/colour. Default: chain A when using the GB1 "
        "reference, otherwise all chains are shown.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output HTML path. Default: {_DEFAULT_OUT.relative_to(_PROJECT_ROOT)}",
    )
    p.add_argument(
        "--highlight",
        type=int,
        nargs="*",
        default=None,
        metavar="POS",
        help="1-indexed sequence positions to highlight. Default: the GB1 "
        "quartet (39 40 41 54) when using the GB1 reference; otherwise none. "
        "Pass with no values to disable the default highlight.",
    )
    p.add_argument(
        "--no-sequence",
        action="store_true",
        help="Do not map a reference sequence; interpret --highlight as raw "
        "structure residue numbers in the selected chain instead.",
    )
    p.add_argument(
        "--sequence",
        default=None,
        help="Reference one-letter sequence to map onto the structure. "
        "Default: the GB1 wild-type sequence when using the GB1 reference.",
    )
    p.add_argument(
        "--representation",
        choices=["cartoon", "ribbon"],
        default="cartoon",
        help="Base representation style (default: cartoon).",
    )
    p.add_argument(
        "--background",
        default="white",
        help="Viewer background colour (default: white).",
    )
    p.add_argument("--width", type=int, default=900, help="Viewer width in px (default: 900).")
    p.add_argument("--height", type=int, default=650, help="Viewer height in px (default: 650).")
    p.add_argument(
        "--no-labels",
        action="store_true",
        help="Do not draw residue labels on highlighted residues.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    structure_path = args.structure
    is_gb1_default = structure_path.resolve() == _DEFAULT_STRUCTURE.resolve()

    # Chain default: A only when using the GB1 reference.
    chain = args.chain
    if chain is None and is_gb1_default:
        chain = _DEFAULT_CHAIN

    # Sequence + highlight semantics.
    sequence = args.sequence
    highlight_positions = None
    highlight_residues = None

    if args.no_sequence:
        # Treat --highlight as raw structure residue numbers in `chain`.
        sequence = None
        if args.highlight:
            if chain is None:
                print(
                    "error: --no-sequence with --highlight requires --chain so "
                    "residue numbers are unambiguous.",
                    file=sys.stderr,
                )
                return 2
            highlight_residues = [ResidueId(chain, pos) for pos in args.highlight]
    else:
        if sequence is None and is_gb1_default:
            sequence = GB1_WT_SEQUENCE
        # Highlight positions: explicit list, else GB1 quartet default.
        if args.highlight is not None:
            highlight_positions = list(args.highlight)  # may be [] => disable
        elif is_gb1_default:
            highlight_positions = list(GB1_VARIABLE_POSITIONS_1INDEXED)

        if highlight_positions and sequence is None:
            print(
                "error: --highlight (sequence positions) needs a reference "
                "sequence; pass --sequence, or use --no-sequence to highlight "
                "raw residue numbers.",
                file=sys.stderr,
            )
            return 2

    out_path = args.out if args.out is not None else _DEFAULT_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        report = visualize_structure(
            path=structure_path,
            out_html=out_path,
            chain=chain,
            sequence=sequence,
            highlight_positions=highlight_positions,
            highlight_residues=highlight_residues,
            representation=args.representation,
            background=args.background,
            width=args.width,
            height=args.height,
            label_highlights=not args.no_labels,
        )
    except (StructureParseError, ViewerError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Human-readable report.
    print(f"Loaded structure : {report['structure_path']}")
    print(f"  format         : {report['format']}")
    print(f"  chains in file : {', '.join(report['chains_in_file'])}")
    print(f"  chain shown    : {report['chain_shown']}")
    m = report.get("mapping")
    if m is not None:
        print(
            f"Sequence mapping : {m['n_mapped']}/{m['n_positions']} positions "
            f"mapped (coverage {m['coverage']:.3f})"
        )
        if m["unmapped"]:
            print(f"  unmapped pos.  : {m['unmapped']}")
        if m["mismatches"]:
            print(f"  mismatched pos.: {m['mismatches']}")
        if m.get("n_ambiguous"):
            print(f"  ambiguous pos. : {m['ambiguous_positions']} "
                  f"(not uniquely placed across equally optimal alignments)")
            if m.get("ambiguous_gap_positions"):
                print(f"    of which map-or-unmapped: "
                      f"{m['ambiguous_gap_positions']}")
            for p, alts in m.get("alternative_residues_by_position", {}).items():
                print(f"    position {p} could be: {alts}")
    if report["highlighted_residues"]:
        print(f"Highlighted      : {report['highlighted_residues']}")
    if report["unmapped_highlight_positions"]:
        print(
            f"  WARNING: requested highlight positions not mapped: "
            f"{report['unmapped_highlight_positions']}"
        )
    out_file = Path(report["output_html"])
    print(f"Wrote HTML       : {out_file} ({out_file.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
