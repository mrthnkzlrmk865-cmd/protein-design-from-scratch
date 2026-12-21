"""Geometry-aware 3D viewer and 2D contact-map rendering (phase 4B).

Consumes the Phase 4A geometry engine (:mod:`visualization.structure_geometry`)
and renders it. It does **not** recompute distances, contacts, or neighborhoods
-- the geometry engine is the single source of truth for positions, distances,
contacts, and neighborhoods.

Two outputs:

* :func:`visualize_geometry` -- an interactive 3D view (via the existing
  :class:`~visualization.py3dmol_viewer.StructureViewer`) that highlights target
  residues and the union of their Cα neighborhoods, with Cα sphere markers.
* :func:`render_contact_map_svg` -- a standalone, dependency-free 2D SVG of a
  :class:`~visualization.structure_geometry.CAContactMap`.

Scope: visualization only (stdlib + the existing py3Dmol viewer; SVG is written
by hand). A Cα distance or contact map represents a spatial distance threshold
in the supplied structure. It does **not** establish a chemical interaction,
binding, affinity, molecular recognition, stability, folding, function, or
therapeutic relevance. This is not a protein-design or binding-prediction
system.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape

from .structure_loader import Structure, ResidueId, load_structure, structure_to_pdb
from .py3dmol_viewer import StructureViewer, ViewerError
from .structure_geometry import (
    CAContactMap,
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
    DEFAULT_CONTACT_CUTOFF,
    DEFAULT_MIN_SEPARATION,
    DEFAULT_NEIGHBORHOOD_CUTOFF,
    DEFAULT_TARGET_POSITIONS,
)


class GeometryVisualizationError(ValueError):
    """Raised for an invalid geometry-visualization request: a non-positive-
    integer SVG dimension or tick interval, a target position that is not an
    in-range integer, or a contact map whose stored dimensions are inconsistent.
    It is a ``ValueError`` subclass, so existing ``ValueError`` handling (e.g. in
    the CLI) still catches it."""

# Distinct, accessible colors for targets vs neighbors (not relied on alone --
# targets are also labeled and drawn with larger spheres).
_TARGET_COLOR = "#D6604D"      # warm red
_NEIGHBOR_COLOR = "#4393C3"    # cool blue
_TARGET_RADIUS = 1.1
_NEIGHBOR_RADIUS = 0.7


# --------------------------------------------------------------------------- #
# 3D geometry visualization
# --------------------------------------------------------------------------- #


def neighbor_union(neighborhoods) -> list[ResidueId]:
    """De-duplicated union of neighbor ``ResidueId``s across ``neighborhoods``,
    excluding any residue that is itself a target (targets keep their target
    styling even when they neighbor another target). Order is deterministic:
    first appearance across the neighborhoods, each neighbor sorted by distance.
    """
    target_id_set = {nr.target_residue_id for nr in neighborhoods}
    seen: set[ResidueId] = set()
    out: list[ResidueId] = []
    for nr in neighborhoods:
        for nb in nr.neighbors:
            if nb.residue_id in target_id_set or nb.residue_id in seen:
                continue
            seen.add(nb.residue_id)
            out.append(nb.residue_id)
    return out


def _build_geometry_view(
    structure: Structure,
    chain: str,
    distance_matrix,
    neighborhoods,
    representation: str = "cartoon",
    background: str = "white",
    width: int = 900,
    height: int = 650,
) -> tuple[StructureViewer, list[ResidueId]]:
    """Construct the phase-4B geometry ``StructureViewer`` from *already-computed*
    geometry results. No distances, contacts, or neighborhoods are recomputed
    here -- the caller supplies ``distance_matrix`` and ``neighborhoods``.

    Returns the configured viewer (camera set, not yet exported) and the
    de-duplicated neighbor union. Styling matches phase 4B: targets in warm red
    with labels and larger Cα spheres, the neighbor union in cool blue with
    smaller spheres; a target whose Cα is missing keeps its highlight but gets
    no sphere.
    """
    target_ids = [nr.target_residue_id for nr in neighborhoods]
    neighbor_ids = neighbor_union(neighborhoods)

    viewer = StructureViewer(
        structure, structure_to_pdb(structure), "pdb",
        width=width, height=height, background=background,
    )
    viewer.set_base_style(chain=chain, representation=representation)

    if neighbor_ids:
        viewer.highlight_residues(neighbor_ids, color=_NEIGHBOR_COLOR,
                                  add_sticks=True, label=False)
        viewer.add_ca_spheres(neighbor_ids, radius=_NEIGHBOR_RADIUS,
                              color=_NEIGHBOR_COLOR, opacity=0.9)
    viewer.highlight_residues(target_ids, color=_TARGET_COLOR,
                              add_sticks=True, label=True)
    target_ids_with_ca = [nr.target_residue_id for nr in neighborhoods
                          if not nr.target_ca_missing]
    if target_ids_with_ca:
        viewer.add_ca_spheres(target_ids_with_ca, radius=_TARGET_RADIUS,
                              color=_TARGET_COLOR, opacity=1.0)
    viewer.set_initial_orientation()
    return viewer, neighbor_ids


def visualize_geometry(
    structure: Union[str, Path, Structure],
    out_html: Union[str, Path],
    chain: str = "A",
    positions=DEFAULT_TARGET_POSITIONS,
    neighborhood_cutoff: float = DEFAULT_NEIGHBORHOOD_CUTOFF,
    min_separation: int = DEFAULT_MIN_SEPARATION,
    representation: str = "cartoon",
    background: str = "white",
    width: int = 900,
    height: int = 650,
    fullpage: bool = True,
) -> dict:
    """Render a geometry-aware 3D view and return a compact report.

    Target residues (``positions``, 1-based polymer indices) are highlighted in
    one color with labels and larger Cα spheres; the de-duplicated union of
    their Cα neighborhoods (within ``neighborhood_cutoff`` Å, respecting
    ``min_separation``) is highlighted in a second color with smaller Cα
    spheres. A residue that is itself a target is never styled as a neighbor.
    All residue identities come from the Phase 4A ``ResidueCoordinate`` /
    ``Neighbor`` objects -- polymer positions are never assumed to equal raw PDB
    residue numbers.

    Geometry (the distance matrix and the neighborhoods) is computed exactly
    once here and handed to :func:`_build_geometry_view`; the viewer layer never
    recomputes it.
    """
    if isinstance(structure, Structure):
        struct = structure
        source = struct.source_path
    else:
        source = str(structure)
        struct = load_structure(structure)

    sel_chain = struct.get_chain(chain)  # explicit chain; validates existence
    dm = compute_ca_distance_matrix(sel_chain)
    neighborhoods = ca_neighborhoods(
        dm, positions, cutoff=neighborhood_cutoff, min_separation=min_separation)

    viewer, neighbor_ids = _build_geometry_view(
        struct, chain, dm, neighborhoods,
        representation=representation, background=background,
        width=width, height=height,
    )
    out = viewer.to_html(out_html, fullpage=fullpage)

    report = {
        "source": source,
        "chain_id": sel_chain.chain_id,
        "polymer_length": dm.n_positions,
        "target_positions": [nr.target_position for nr in neighborhoods],
        "target_residue_ids": [str(nr.target_residue_id) for nr in neighborhoods],
        "neighborhood_cutoff": neighborhood_cutoff,
        "min_separation": min_separation,
        "missing_ca_positions": list(dm.missing_ca_positions),
        "missing_ca_targets": [nr.target_position for nr in neighborhoods
                               if nr.target_ca_missing],
        "neighbors": {
            nr.target_position: [
                {"position": nb.sequence_position,
                 "residue_id": str(nb.residue_id),
                 "amino_acid": nb.amino_acid,
                 "distance": nb.distance}
                for nb in nr.neighbors
            ]
            for nr in neighborhoods
        },
        "n_neighbor_union": len(neighbor_ids),
        "output_html": str(out),
        "note": ("Cα markers/highlights are a geometric neighborhood view; "
                 "not evidence of binding, interaction, or function."),
    }
    return report


# --------------------------------------------------------------------------- #
# 2D contact-map SVG
# --------------------------------------------------------------------------- #

# Accessible palette (each also has a legend entry + label; not color-alone).
_SVG_CONTACT = "#2166AC"        # blue
_SVG_NONCONTACT = "#FFFFFF"     # white
_SVG_MISSING = "#E08214"        # orange
_SVG_EXCLUDED = "#D9D9D9"       # light gray (near-diagonal separation band)
_SVG_GRID = "#CCCCCC"
_SVG_TARGET = "#D6604D"         # target guide/marker


def _cell_class(cm: CAContactMap, i: int, j: int) -> str:
    """Classify cell (i, j) for rendering: 'missing' | 'excluded' | 'contact'
    | 'noncontact'. The contact map stores False for both the near-diagonal
    separation band and valid non-contacts, so the band is recovered here from
    the stored ``min_separation``."""
    v = cm.values[i][j]
    if v is None:
        return "missing"
    if abs(i - j) < cm.min_separation:
        return "excluded"
    return "contact" if v else "noncontact"


_CLASS_FILL = {
    "contact": _SVG_CONTACT,
    "noncontact": _SVG_NONCONTACT,
    "missing": _SVG_MISSING,
    "excluded": _SVG_EXCLUDED,
}


def _require_positive_int(value, name: str) -> int:
    """Return ``value`` if it is a positive ``int`` (not ``bool``); else raise.

    Rejects booleans, floats, strings, zero, and negatives -- so a tick interval
    can never be zero (which would cause a modulo-by-zero) and a cell size can
    never be a non-integer or non-positive value.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise GeometryVisualizationError(
            f"{name} must be a positive integer, got {value!r}")
    if value <= 0:
        raise GeometryVisualizationError(
            f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_target_positions(target_positions, n: int) -> list[int]:
    """Validate and de-duplicate 1-based target positions.

    Each target must be an actual ``int`` (booleans and floats are rejected --
    ``2.8`` is never truncated to ``2``) within ``1..n``; an out-of-range target
    is an error, never silently dropped. Repeated valid targets are de-duplicated
    and returned in a deterministic (ascending) order, so each unique position is
    marked once per axis.
    """
    seen: set[int] = set()
    unique: list[int] = []
    for t in target_positions:
        if isinstance(t, bool) or not isinstance(t, int):
            raise GeometryVisualizationError(
                f"target position must be an integer, got {t!r}")
        if t < 1 or t > n:
            raise GeometryVisualizationError(
                f"target position {t} is outside the valid 1-based range "
                f"1..{n}")
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return sorted(unique)


def _validate_contact_map_shape(contact_map: CAContactMap) -> None:
    """Validate the stored shape of a :class:`CAContactMap` before rendering.

    ``len(residues)`` must equal ``n_positions``, there must be exactly
    ``n_positions`` rows, and every row must have exactly ``n_positions`` cells.
    A clear error is raised for any inconsistency rather than leaking an
    ``IndexError`` from the render loop. Contacts/distances are not recomputed.
    """
    n = contact_map.n_positions
    if len(contact_map.residues) != n:
        raise GeometryVisualizationError(
            f"inconsistent contact map: n_positions={n} but "
            f"len(residues)={len(contact_map.residues)}")
    if len(contact_map.values) != n:
        raise GeometryVisualizationError(
            f"inconsistent contact map: n_positions={n} but there are "
            f"{len(contact_map.values)} rows")
    for i, row in enumerate(contact_map.values):
        if len(row) != n:
            raise GeometryVisualizationError(
                f"inconsistent contact map: row {i} has {len(row)} cells, "
                f"expected {n}")


def render_contact_map_svg(
    contact_map: CAContactMap,
    output_path: Union[str, Path],
    target_positions=(),
    cell: int = 10,
    tick_interval: Optional[int] = None,
) -> Path:
    """Render a :class:`CAContactMap` to a standalone 2D SVG file.

    Axis orientation: both axes are 1-based polymer sequence positions; position
    1 is at the top-left. Rows increase downward, columns increase rightward, so
    the map is visually symmetric about the main (top-left to bottom-right)
    diagonal. The SVG is self-contained (no JavaScript, no external assets) and
    is valid XML. Cell classes -- contact / valid non-contact / missing Cα /
    excluded near-diagonal band -- are shown by color *and* named in the legend.

    Input validation (all checked before any file is written):
    ``cell`` and, when given, ``tick_interval`` must be positive integers
    (booleans, floats, strings, zero, and negatives are rejected). Each entry of
    ``target_positions`` must be an integer in ``1..n_positions`` (never silently
    truncated or dropped); repeated targets are de-duplicated deterministically.
    The ``contact_map`` must be internally consistent (``n_positions`` residues
    and an ``n_positions`` x ``n_positions`` value grid). A violation raises
    :class:`GeometryVisualizationError`; no output directory or file is created.
    """
    # Validate every input before computing geometry or touching the filesystem,
    # so an invalid call never creates a directory or a partial file.
    _validate_contact_map_shape(contact_map)
    n = contact_map.n_positions
    _require_positive_int(cell, "cell")
    if tick_interval is not None:
        _require_positive_int(tick_interval, "tick_interval")
    targets = _validate_target_positions(target_positions, n)
    if tick_interval is None:
        tick_interval = 5 if n <= 60 else 10

    margin_left = 56
    margin_top = 64
    margin_right = 24
    legend_h = 118
    matrix = n * cell
    width = margin_left + matrix + margin_right
    height = margin_top + matrix + legend_h

    x0, y0 = margin_left, margin_top

    def X(col_idx: int) -> int:   # left edge of column col_idx (0-based)
        return x0 + col_idx * cell

    def Y(row_idx: int) -> int:
        return y0 + row_idx * cell

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="sans-serif">'
    )
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" '
                 f'fill="white"/>')

    title = (f"Cα contact map — chain {contact_map.chain_id} — "
             f"cutoff {contact_map.cutoff} Å, min separation "
             f"{contact_map.min_separation}")
    parts.append(f'<text x="{x0}" y="24" font-size="13" '
                 f'font-weight="bold">{escape(title)}</text>')
    subtitle = ("Positions are 1-based polymer-sequence indices "
                "(position 1 at top-left).")
    parts.append(f'<text x="{x0}" y="42" font-size="10" fill="#444">'
                 f'{escape(subtitle)}</text>')

    # Cells.
    for i in range(n):
        for j in range(n):
            cls = _cell_class(contact_map, i, j)
            fill = _CLASS_FILL[cls]
            parts.append(
                f'<rect x="{X(j)}" y="{Y(i)}" width="{cell}" height="{cell}" '
                f'fill="{fill}" stroke="{_SVG_GRID}" stroke-width="0.25"/>'
            )

    # Matrix border.
    parts.append(f'<rect x="{x0}" y="{y0}" width="{matrix}" height="{matrix}" '
                 f'fill="none" stroke="#888" stroke-width="1"/>')

    # Axis ticks + labels.
    label_positions = {1, n}
    for p in range(1, n + 1):
        if p % tick_interval == 0:
            label_positions.add(p)
    for p in sorted(label_positions):
        idx = p - 1
        cx = X(idx) + cell / 2
        cy = Y(idx) + cell / 2
        # x axis (top)
        parts.append(f'<line x1="{cx:.1f}" y1="{y0 - 4}" x2="{cx:.1f}" '
                     f'y2="{y0}" stroke="#888" stroke-width="0.6"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y0 - 6}" font-size="8" '
                     f'text-anchor="middle" fill="#333">{p}</text>')
        # y axis (left)
        parts.append(f'<line x1="{x0 - 4}" y1="{cy:.1f}" x2="{x0}" '
                     f'y2="{cy:.1f}" stroke="#888" stroke-width="0.6"/>')
        parts.append(f'<text x="{x0 - 6}" y="{cy + 3:.1f}" font-size="8" '
                     f'text-anchor="end" fill="#333">{p}</text>')

    # Target guide lines + markers on both axes.
    for t in targets:
        if t < 1 or t > n:
            continue
        idx = t - 1
        cx = X(idx) + cell / 2
        cy = Y(idx) + cell / 2
        parts.append(f'<line x1="{cx:.1f}" y1="{y0}" x2="{cx:.1f}" '
                     f'y2="{y0 + matrix}" stroke="{_SVG_TARGET}" '
                     f'stroke-width="0.8" opacity="0.30"/>')
        parts.append(f'<line x1="{x0}" y1="{cy:.1f}" x2="{x0 + matrix}" '
                     f'y2="{cy:.1f}" stroke="{_SVG_TARGET}" '
                     f'stroke-width="0.8" opacity="0.30"/>')
        # markers: triangle above the column, triangle left of the row
        parts.append(f'<polygon points="{cx:.1f},{y0 - 1} '
                     f'{cx - 3:.1f},{y0 - 7} {cx + 3:.1f},{y0 - 7}" '
                     f'fill="{_SVG_TARGET}"/>')
        parts.append(f'<polygon points="{x0 - 1},{cy:.1f} '
                     f'{x0 - 7},{cy - 3:.1f} {x0 - 7},{cy + 3:.1f}" '
                     f'fill="{_SVG_TARGET}"/>')

    # Legend.
    ly = y0 + matrix + 24
    parts.append(f'<text x="{x0}" y="{ly - 6}" font-size="11" '
                 f'font-weight="bold">{escape("Legend")}</text>')
    legend_items = [
        ("contact", f"Contact (Cα ≤ {contact_map.cutoff} Å)"),
        ("noncontact", "Valid non-contact"),
        ("missing", "Missing Cα (no measurement)"),
        ("excluded", f"Excluded: |i−j| < {contact_map.min_separation}"),
    ]
    lx = x0
    for k, (cls, text) in enumerate(legend_items):
        yy = ly + k * 16
        parts.append(f'<rect x="{lx}" y="{yy}" width="12" height="12" '
                     f'fill="{_CLASS_FILL[cls]}" stroke="{_SVG_GRID}" '
                     f'stroke-width="0.5"/>')
        parts.append(f'<text x="{lx + 18}" y="{yy + 10}" font-size="10" '
                     f'fill="#222">{escape(text)}</text>')
    # target legend entry
    ty = ly + len(legend_items) * 16
    parts.append(f'<polygon points="{lx + 6},{ty} {lx},{ty + 12} '
                 f'{lx + 12},{ty + 12}" fill="{_SVG_TARGET}"/>')
    tgt_txt = ("Target positions: " +
               (", ".join(str(t) for t in targets) if targets else "none"))
    parts.append(f'<text x="{lx + 18}" y="{ty + 10}" font-size="10" '
                 f'fill="#222">{escape(tgt_txt)}</text>')

    note = ("Note: a Cα contact is a geometric distance-threshold "
            "classification only — not evidence of a chemical interaction or "
            "biological binding.")
    parts.append(f'<text x="{x0}" y="{height - 8}" font-size="9" '
                 f'fill="#666">{escape(note)}</text>')

    parts.append('</svg>')
    svg = "\n".join(parts) + "\n"

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out
