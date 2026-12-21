#!/usr/bin/env python3
"""Geometry-aware 3D view + 2D Cα contact-map SVG for a structure (GB1 default).

Reuses the Phase 4A geometry engine and the Phase 3 viewer. Produces one
interactive 3D HTML file (target residues and their Cα neighborhoods highlighted,
with Cα sphere markers) and one standalone 2D contact-map SVG.

A Cα distance or contact map represents spatial distance thresholds in the
supplied structure. It does NOT establish binding, affinity, molecular
recognition, stability, folding, function, or therapeutic relevance. Positions
are 1-based polymer-residue indices, not raw PDB residue numbers.

Example:
    python scripts/view_gb1_geometry.py            # 1PGB chain A -> outputs/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from visualization import load_structure, StructureParseError
from visualization.structure_geometry import (
    GeometryError,
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
    DEFAULT_CONTACT_CUTOFF,
    DEFAULT_MIN_SEPARATION,
    DEFAULT_NEIGHBORHOOD_CUTOFF,
    DEFAULT_TARGET_POSITIONS,
)
from visualization.geometry_visualization import (
    visualize_geometry,
    render_contact_map_svg,
    GeometryVisualizationError,
)
from visualization.py3dmol_viewer import ViewerError

_DEFAULT_STRUCTURE = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
_DEFAULT_OUTDIR = _PROJECT_ROOT / "outputs" / "geometry_view"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="view_gb1_geometry.py",
        description=(
            "Geometry-aware 3D view (HTML) and 2D Cα contact-map (SVG). "
            "Defaults to the GB1 reference (PDB 1PGB, chain A)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "A Cα contact is a geometric distance threshold only; it does not "
            "establish binding, stability, function, or therapeutic relevance."
        ),
    )
    p.add_argument("--structure", type=Path, default=_DEFAULT_STRUCTURE,
                   help="PDB/mmCIF path (default: GB1 reference 1PGB).")
    p.add_argument("--chain", default="A", help="Chain ID (default: A).")
    p.add_argument("--positions", type=int, nargs="*",
                   default=list(DEFAULT_TARGET_POSITIONS), metavar="POS",
                   help="1-based polymer target positions (default: "
                        f"{' '.join(map(str, DEFAULT_TARGET_POSITIONS))}).")
    p.add_argument("--neighborhood-cutoff", type=float,
                   default=DEFAULT_NEIGHBORHOOD_CUTOFF,
                   help=f"Neighborhood cutoff in Å (default: "
                        f"{DEFAULT_NEIGHBORHOOD_CUTOFF}).")
    p.add_argument("--contact-cutoff", type=float, default=DEFAULT_CONTACT_CUTOFF,
                   help=f"Contact-map cutoff in Å (default: "
                        f"{DEFAULT_CONTACT_CUTOFF}).")
    p.add_argument("--min-separation", type=int, default=DEFAULT_MIN_SEPARATION,
                   help=f"Minimum polymer sequence separation (default: "
                        f"{DEFAULT_MIN_SEPARATION}).")
    p.add_argument("--out-dir", type=Path, default=_DEFAULT_OUTDIR,
                   help=f"Output directory (default: "
                        f"{_DEFAULT_OUTDIR.relative_to(_PROJECT_ROOT)}, git-ignored).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    out_dir = args.out_dir
    html_path = out_dir / "gb1_geometry_view.html"
    svg_path = out_dir / "ca_contact_map.svg"

    # Validate every input BEFORE creating the output directory or writing any
    # file, so invalid input leaves no directory and no partial HTML/SVG.
    try:
        # 1. Load the structure and select the chain (validates the chain).
        structure = load_structure(args.structure)
        chain = structure.get_chain(args.chain)
        # 2. Validate contact-map inputs (contact cutoff, min separation) and
        #    build the distance matrix + contact map.
        dm = compute_ca_distance_matrix(chain)
        cm = compute_ca_contact_map(dm, cutoff=args.contact_cutoff,
                                    min_separation=args.min_separation)
        # 3. Validate target positions and neighborhood parameters, reusing the
        #    already-computed distance matrix (no extra geometry calculation):
        #    an invalid neighborhood cutoff, min separation, or out-of-range
        #    target raises here, before any output is created.
        ca_neighborhoods(dm, args.positions,
                         cutoff=args.neighborhood_cutoff,
                         min_separation=args.min_separation)
    except (StructureParseError, GeometryError, ViewerError,
            GeometryVisualizationError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # 4. All inputs are valid -> create the output directory and generate.
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        report = visualize_geometry(
            structure, out_html=html_path, chain=args.chain,
            positions=args.positions,
            neighborhood_cutoff=args.neighborhood_cutoff,
            min_separation=args.min_separation,
        )
        render_contact_map_svg(cm, svg_path, target_positions=args.positions)
    except (StructureParseError, GeometryError, ViewerError,
            GeometryVisualizationError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Chain                 : {report['chain_id']}")
    print(f"Polymer length        : {report['polymer_length']} residues")
    print(f"Target positions      : {report['target_positions']}")
    print(f"Target residue IDs    : {report['target_residue_ids']}")
    print(f"Contact cutoff        : {cm.cutoff} Å   min separation: "
          f"{cm.min_separation}")
    print(f"Unique contacts       : {cm.n_contacts}")
    print(f"Neighborhood cutoff   : {report['neighborhood_cutoff']} Å")
    for pos in report["target_positions"]:
        nbrs = report["neighbors"][pos]
        print(f"  position {pos}: {len(nbrs)} neighbor(s)")
    missing = report["missing_ca_positions"] or "none"
    print(f"Missing Cα positions  : {missing}")
    print(f"3D view (HTML)        : {report['output_html']}")
    print(f"Contact map (SVG)     : {svg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
