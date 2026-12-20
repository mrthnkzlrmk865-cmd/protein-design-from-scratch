#!/usr/bin/env python3
"""Cα structural geometry analysis of a protein structure (GB1 by default).

Loads an experimental structure, extracts Cα coordinates for a chosen chain, and
writes deterministic CSV files: per-residue Cα coordinates, a pairwise Cα
distance matrix (Å), a Cα contact map, and local Cα neighborhoods around
selected polymer positions. A compact summary is printed.

This is a geometric measurement utility. A Cα distance or contact describes
spatial geometry in the supplied structure; it does NOT establish binding,
affinity, molecular recognition, stability, folding, function, or therapeutic
relevance. Positions are 1-based indices into the polymer-residue order, not raw
PDB residue numbers.

Example:
    python scripts/analyze_gb1_geometry.py          # 1PGB chain A -> outputs/
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from visualization import load_structure, StructureParseError
from visualization.structure_geometry import (
    GeometryError,
    extract_ca_coordinates,
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
    DEFAULT_CONTACT_CUTOFF,
    DEFAULT_MIN_SEPARATION,
    DEFAULT_NEIGHBORHOOD_CUTOFF,
    DEFAULT_TARGET_POSITIONS,
)

_DEFAULT_STRUCTURE = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
_DEFAULT_OUTDIR = _PROJECT_ROOT / "outputs" / "geometry"

# Exported-distance precision (decimal places, Å). Presentation only: the
# underlying matrix values are never rounded.
_DIST_DP = 3
_NA = "NA"


def _fmt_dist(value: float | None) -> str:
    return _NA if value is None else f"{value:.{_DIST_DP}f}"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="analyze_gb1_geometry.py",
        description=(
            "Cα structural geometry analysis (distance matrix, contact map, "
            "neighborhoods) exported as deterministic CSV. Defaults to the "
            "repository's GB1 reference (PDB 1PGB, chain A)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "A Cα distance or contact describes spatial geometry only; it does "
            "not establish binding, stability, function, or therapeutic "
            "relevance."
        ),
    )
    p.add_argument("--structure", type=Path, default=_DEFAULT_STRUCTURE,
                   help="PDB/mmCIF path (default: the GB1 reference 1PGB).")
    p.add_argument("--chain", default="A",
                   help="Chain ID to analyze (default: A).")
    p.add_argument("--contact-cutoff", type=float, default=DEFAULT_CONTACT_CUTOFF,
                   help=f"Cα contact distance cutoff in Å (default: "
                        f"{DEFAULT_CONTACT_CUTOFF}).")
    p.add_argument("--min-separation", type=int, default=DEFAULT_MIN_SEPARATION,
                   help=f"Minimum polymer sequence separation for a contact "
                        f"(default: {DEFAULT_MIN_SEPARATION}).")
    p.add_argument("--neighborhood-cutoff", type=float,
                   default=DEFAULT_NEIGHBORHOOD_CUTOFF,
                   help=f"Neighborhood distance cutoff in Å (default: "
                        f"{DEFAULT_NEIGHBORHOOD_CUTOFF}).")
    p.add_argument("--positions", type=int, nargs="*",
                   default=list(DEFAULT_TARGET_POSITIONS), metavar="POS",
                   help="1-based polymer positions for neighborhood queries "
                        f"(default: {' '.join(map(str, DEFAULT_TARGET_POSITIONS))}).")
    p.add_argument("--out-dir", type=Path, default=_DEFAULT_OUTDIR,
                   help=f"Output directory (default: "
                        f"{_DEFAULT_OUTDIR.relative_to(_PROJECT_ROOT)}, git-ignored).")
    return p


def _write_coordinates(path: Path, residues) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence_position", "residue_id", "amino_acid",
                    "x_angstrom", "y_angstrom", "z_angstrom"])
        for r in residues:
            if r.coordinates is None:
                x = y = z = _NA
            else:
                x, y, z = (f"{v:.{_DIST_DP}f}" for v in r.coordinates)
            w.writerow([r.sequence_position, str(r.residue_id), r.amino_acid,
                        x, y, z])


def _write_distance_matrix(path: Path, dm) -> None:
    positions = [r.sequence_position for r in dm.residues]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        # Header: labels then one column per position. Distances are in Å.
        w.writerow(["sequence_position", "residue_id"] + [str(p) for p in positions])
        for i, r in enumerate(dm.residues):
            row = [_fmt_dist(v) for v in dm.values[i]]
            w.writerow([r.sequence_position, str(r.residue_id)] + row)


def _write_contact_map(path: Path, cm) -> None:
    positions = [r.sequence_position for r in cm.residues]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence_position", "residue_id"] + [str(p) for p in positions])
        for i, r in enumerate(cm.residues):
            cells = []
            for v in cm.values[i]:
                cells.append(_NA if v is None else ("1" if v else "0"))
            w.writerow([r.sequence_position, str(r.residue_id)] + cells)


def _write_neighborhoods(path: Path, neighborhoods) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target_position", "target_residue_id", "target_amino_acid",
                    "status", "neighbor_position", "neighbor_residue_id",
                    "neighbor_amino_acid", "distance_angstrom"])
        for nr in neighborhoods:
            if nr.target_ca_missing:
                w.writerow([nr.target_position, str(nr.target_residue_id),
                            nr.target_amino_acid, "target_ca_missing",
                            _NA, _NA, _NA, _NA])
            elif not nr.neighbors:
                w.writerow([nr.target_position, str(nr.target_residue_id),
                            nr.target_amino_acid, "no_neighbors",
                            _NA, _NA, _NA, _NA])
            else:
                for nb in nr.neighbors:
                    w.writerow([nr.target_position, str(nr.target_residue_id),
                                nr.target_amino_acid, "ok",
                                nb.sequence_position, str(nb.residue_id),
                                nb.amino_acid, f"{nb.distance:.{_DIST_DP}f}"])


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        structure = load_structure(args.structure)
        chain = structure.get_chain(args.chain)
        dm = compute_ca_distance_matrix(chain)
        cm = compute_ca_contact_map(dm, cutoff=args.contact_cutoff,
                                    min_separation=args.min_separation)
        neighborhoods = ca_neighborhoods(
            dm, args.positions, cutoff=args.neighborhood_cutoff,
            min_separation=args.min_separation)
    except (StructureParseError, GeometryError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "coordinates": out_dir / "ca_coordinates.csv",
        "distance_matrix": out_dir / "ca_distance_matrix.csv",
        "contact_map": out_dir / "ca_contact_map.csv",
        "neighborhoods": out_dir / "ca_neighborhoods.csv",
    }
    _write_coordinates(paths["coordinates"], dm.residues)
    _write_distance_matrix(paths["distance_matrix"], dm)
    _write_contact_map(paths["contact_map"], cm)
    _write_neighborhoods(paths["neighborhoods"], neighborhoods)

    n_with_ca = sum(1 for r in dm.residues if r.has_ca)
    print(f"Chain                 : {chain.chain_id}")
    print(f"Polymer length        : {dm.n_positions} residues")
    print(f"Residues with Cα      : {n_with_ca}")
    print(f"Missing Cα positions  : {dm.missing_ca_positions or 'none'}")
    print(f"Distance matrix       : {dm.n_positions} x {dm.n_positions} (Å)")
    print(f"Contact cutoff        : {cm.cutoff} Å   min separation: "
          f"{cm.min_separation}")
    print(f"Unique contacts       : {cm.n_contacts}")
    print(f"Neighborhood cutoff   : {args.neighborhood_cutoff} Å")
    for nr in neighborhoods:
        if nr.target_ca_missing:
            print(f"  position {nr.target_position} "
                  f"({nr.target_amino_acid}, {nr.target_residue_id}): "
                  f"Cα missing")
            continue
        print(f"  position {nr.target_position} "
              f"({nr.target_amino_acid}, {nr.target_residue_id}): "
              f"{len(nr.neighbors)} neighbor(s)")
        for nb in nr.neighbors:
            print(f"      {nb.sequence_position:>4} {nb.residue_id} "
                  f"{nb.amino_acid}  {nb.distance:.{_DIST_DP}f} Å")
    print("Output files:")
    for key in ("coordinates", "distance_matrix", "contact_map", "neighborhoods"):
        print(f"  {paths[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
