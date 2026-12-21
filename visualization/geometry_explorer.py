"""Interactive GB1 geometry explorer (phase 4C).

One self-contained HTML document with two synchronized panels built from the
*already-computed* Phase 4A geometry results (a :class:`CADistanceMatrix`, a
:class:`CAContactMap`, and the target :class:`NeighborhoodResult` objects):

* a left 3D structure panel driven by the documented 3Dmol.js client API,
  loaded from the same CDN the Phase 3/4B viewer uses, fed the parser's
  normalized PDB (:func:`structure_to_pdb`);
* a right interactive 2D Cα contact map (inline SVG);
* a pair-detail panel.

Selecting a cell ``(i, j)`` in the 2D map highlights the two residues in the 3D
view (a third, distinct color) and shows their identifiers and Cα distance. All
geometry is computed in Python and passed in as data; **no distances or contacts
are recomputed in JavaScript**, and residue identity always comes from the
supplied ``ResidueCoordinate`` objects (polymer position is never assumed to
equal the raw PDB residue number).

Scope: visualization and data inspection only. Selecting two nearby Cα atoms
shows only their spatial geometry in the supplied reference structure. It does
not establish a chemical interaction, binding, affinity, molecular recognition,
stability, folding, function, or therapeutic relevance. This is not a
protein-design or binding-prediction system.

The generated page requires the 3Dmol.js CDN to render the 3D panel, so it is
self-contained in data but not fully offline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape

from .structure_loader import (
    Structure,
    ResidueId,
    StructureParseError,
    structure_to_pdb,
)
from .structure_geometry import (
    CADistanceMatrix,
    CAContactMap,
    ResidueCoordinate,
    NeighborhoodResult,
    Neighbor,
    DEFAULT_CONTACT_CUTOFF,
    DEFAULT_MIN_SEPARATION,
    DEFAULT_TARGET_POSITIONS,
)
from .geometry_visualization import (
    GeometryVisualizationError,
    neighbor_union,
    _require_positive_int,
    _validate_target_positions,
    _validate_contact_map_shape,
    _cell_class,
    _CLASS_FILL,
    _SVG_GRID,
    _SVG_TARGET,
    _TARGET_COLOR,
    _NEIGHBOR_COLOR,
)

# 3Dmol.js client library, same CDN/version the py3Dmol viewer emits. The page
# is self-contained in data but needs this CDN to render the 3D panel.
_THREEDMOL_CDN = "https://cdn.jsdelivr.net/npm/3dmol@3.0.0/build/3Dmol-min.js"

# A clearly distinct color for the user-selected pair (green), separate from the
# warm-red targets and cool-blue neighborhood.
_SELECTED_COLOR = "#2CA02C"

_VIEWER_DIV_ID = "gb1-viewer3d"
_DATA_SCRIPT_ID = "gb1-geometry-data"
_PDB_SCRIPT_ID = "gb1-pdb-model"


# --------------------------------------------------------------------------- #
# Consistency validation (Fix A) -- no geometry is recomputed here
# --------------------------------------------------------------------------- #


def _is_real_int(value) -> bool:
    """True only for a genuine ``int`` (booleans are rejected)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value) -> bool:
    """True only for a genuine ``int``/``float`` (booleans rejected)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_real_number(value) -> bool:
    """True only for a genuine real number that is finite and representable.

    Booleans are never numbers. A Python ``float`` must pass ``math.isfinite``
    (so NaN and ±inf are rejected). A Python ``int`` is arbitrary precision and
    can never be NaN/inf, but one too large to convert to a ``float`` raises
    ``OverflowError`` during that conversion (e.g. ``math.isfinite(10**400)``);
    such a non-representable integer is treated as *not* a valid finite number
    and rejected deterministically rather than letting the ``OverflowError``
    escape. The policy is identical for every numeric field (cutoffs, distances,
    coordinates): real, non-boolean, finite, and float-representable.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        try:
            float(value)
        except OverflowError:
            return False
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _require_finite_positive_number(value, name: str) -> None:
    # ``_is_finite_real_number`` short-circuits before the ``<= 0`` comparison,
    # so an over-large integer is rejected without an OverflowError.
    if not _is_finite_real_number(value) or value <= 0:
        raise GeometryVisualizationError(
            f"{name} must be a finite positive number, got {value!r}")


def _require_finite_nonnegative_number(value, name: str) -> None:
    if not _is_finite_real_number(value) or value < 0:
        raise GeometryVisualizationError(
            f"{name} must be a finite, non-negative number, got {value!r}")


def _require_sequence(value, name: str) -> None:
    """A *supported sequence container* is a ``list`` or ``tuple`` -- not a
    ``str``/``bytes`` (iterable but not a valid record container), and not a
    ``dict``, ``None``, generator, or other object."""
    if not isinstance(value, (list, tuple)):
        raise GeometryVisualizationError(
            f"{name} must be a list or tuple, got {type(value).__name__}")


def _validate_residue_id(rid, name: str) -> None:
    """Validate a :class:`ResidueId`'s internal fields.

    Passing the ``isinstance`` class check is not enough: a ResidueId built with
    a ``None`` insertion code or a non-integer ``seq_num`` would later crash in
    ``icode_clean``/``__str__`` (``None.strip()``) or during PDB serialization
    (``TypeError`` on the number). The fields are validated here so a malformed
    caller-supplied identifier raises :class:`GeometryVisualizationError`
    instead. Strings, floats, booleans, and ``None`` are never coerced into a
    valid identifier.
    """
    if not isinstance(rid.chain_id, str):
        raise GeometryVisualizationError(
            f"{name}.chain_id must be a string, got "
            f"{type(rid.chain_id).__name__}")
    _require_real_int(rid.seq_num, f"{name}.seq_num")
    if not isinstance(rid.insertion_code, str):
        raise GeometryVisualizationError(
            f"{name}.insertion_code must be a string, got "
            f"{type(rid.insertion_code).__name__}")
    # One-character PDB insertion-code field (a single column; " " means none).
    if len(rid.insertion_code) > 1:
        raise GeometryVisualizationError(
            f"{name}.insertion_code {rid.insertion_code!r} is not a valid "
            f"one-character PDB insertion code")


def _validate_residue_coordinate(rc, name: str) -> None:
    """Validate one :class:`ResidueCoordinate` record's types and fields before
    any attribute is trusted downstream."""
    if not isinstance(rc, ResidueCoordinate):
        raise GeometryVisualizationError(
            f"{name} must be a ResidueCoordinate, got {type(rc).__name__}")
    _require_real_int(rc.sequence_position, f"{name}.sequence_position")
    if not isinstance(rc.residue_id, ResidueId):
        raise GeometryVisualizationError(
            f"{name}.residue_id must be a ResidueId, got "
            f"{type(rc.residue_id).__name__}")
    _validate_residue_id(rc.residue_id, f"{name}.residue_id")
    if not (isinstance(rc.amino_acid, str) and len(rc.amino_acid) == 1
            and rc.amino_acid.isalpha()):
        raise GeometryVisualizationError(
            f"{name}.amino_acid must be a one-letter code, got "
            f"{rc.amino_acid!r}")
    coords = rc.coordinates
    if coords is not None:
        if not isinstance(coords, (list, tuple)) or len(coords) != 3:
            raise GeometryVisualizationError(
                f"{name}.coordinates must be None or a length-3 sequence, got "
                f"{coords!r}")
        for c in coords:
            if not _is_finite_real_number(c):
                raise GeometryVisualizationError(
                    f"{name}.coordinates contains a non-finite value {c!r}")


def _validate_matrix_container(residues, values, missing, label: str) -> int:
    """Validate the nested containers of a distance matrix / contact map before
    any indexing: ``residues`` a sequence of :class:`ResidueCoordinate`, ``values``
    an N×N sequence of row sequences, ``missing`` a sequence. Returns ``N``."""
    _require_sequence(residues, f"{label}.residues")
    for i, rc in enumerate(residues):
        _validate_residue_coordinate(rc, f"{label}.residues[{i}]")
    n = len(residues)
    _require_sequence(values, f"{label}.values")
    if len(values) != n:
        raise GeometryVisualizationError(
            f"{label}.values has {len(values)} rows, expected {n}")
    for i, row in enumerate(values):
        _require_sequence(row, f"{label}.values[{i}]")
        if len(row) != n:
            raise GeometryVisualizationError(
                f"{label}.values[{i}] has {len(row)} entries, expected {n}")
    _require_sequence(missing, f"{label}.missing_ca_positions")
    return n


def _require_positive_int_strict(value, name: str) -> None:
    if not _is_real_int(value) or value <= 0:
        raise GeometryVisualizationError(
            f"{name} must be a positive integer, got {value!r}")


def _require_bool(value, name: str) -> None:
    if not isinstance(value, bool):
        raise GeometryVisualizationError(
            f"{name} must be a boolean, got {value!r}")


def _require_real_int(value, name: str) -> None:
    if not _is_real_int(value):
        raise GeometryVisualizationError(
            f"{name} must be an integer, got {value!r}")


def _validate_missing_list(positions, expected: set, label: str) -> None:
    """``positions`` must be a list of genuine ints, without duplicates, equal as
    a set to ``expected`` (the positions whose Cα coordinate is None)."""
    if not isinstance(positions, (list, tuple)):
        raise GeometryVisualizationError(
            f"{label} must be a list, got {type(positions).__name__}")
    for p in positions:
        if not _is_real_int(p):
            raise GeometryVisualizationError(
                f"{label} contains a non-integer entry {p!r}")
    if len(positions) != len(set(positions)):
        raise GeometryVisualizationError(f"{label} contains duplicate positions")
    if set(positions) != expected:
        raise GeometryVisualizationError(
            f"{label} {sorted(positions)} disagrees with the residue coordinate "
            f"records {sorted(expected)}")


def _validate_geometry_consistency(
    structure: Structure,
    chain: str,
    distance_matrix: CADistanceMatrix,
    contact_map: CAContactMap,
    neighborhoods,
    targets,
) -> None:
    """Fail with :class:`GeometryVisualizationError` if the supplied geometry
    objects do not all describe the same chain of the same structure.

    This is a pure consistency check: it compares identities, coordinates, and
    the already-stored classifications, and it re-derives contact *booleans*
    from the supplied distances to confirm they agree. It never recomputes a
    Euclidean distance and never calls a geometry-engine calculation function.
    Residue identity always comes from the supplied ``ResidueCoordinate`` /
    ``ResidueId`` objects, never from arithmetic on raw PDB numbers.
    """
    # The nested containers/records (residues, values rows, missing lists) are
    # validated by ``render_geometry_explorer`` *before* this function runs
    # (step 3), so every ``len()`` / indexing below is on a validated sequence.

    # --- Structure <-> distance matrix ------------------------------------- #
    # Normalize a missing-chain parse failure to the public error type, keeping
    # the original StructureParseError as the cause (no broad except).
    try:
        sel_chain = structure.get_chain(chain)
    except StructureParseError as exc:
        raise GeometryVisualizationError(
            f"structure has no chain {chain!r}: {exc}") from exc
    polymer = sel_chain.polymer_residues()
    dm_res = distance_matrix.residues
    if len(polymer) != len(dm_res):
        raise GeometryVisualizationError(
            f"structure chain {chain!r} has {len(polymer)} polymer residues but "
            f"the distance matrix describes {len(dm_res)}")
    if distance_matrix.chain_id != chain:
        raise GeometryVisualizationError(
            f"distance matrix chain {distance_matrix.chain_id!r} != requested "
            f"chain {chain!r}")

    for idx, (residue, rc) in enumerate(zip(polymer, dm_res), start=1):
        if rc.sequence_position != idx:
            raise GeometryVisualizationError(
                f"distance-matrix residue at index {idx} reports polymer "
                f"position {rc.sequence_position}; residue order is inconsistent")
        if residue.res_id != rc.residue_id:
            raise GeometryVisualizationError(
                f"position {idx}: structure residue {residue.res_id} != "
                f"distance-matrix residue {rc.residue_id}")
        if residue.one_letter != rc.amino_acid:
            raise GeometryVisualizationError(
                f"position {idx} ({rc.residue_id}): amino acid "
                f"{residue.one_letter!r} != distance-matrix {rc.amino_acid!r}")
        ca = residue.atom("CA")
        if (ca is None) != (rc.coordinates is None):
            raise GeometryVisualizationError(
                f"position {idx} ({rc.residue_id}): Cα presence disagrees "
                f"(structure {'has' if ca else 'lacks'} Cα, record "
                f"{'has' if rc.coordinates else 'lacks'} coordinates)")
        if ca is not None and rc.coordinates is not None:
            if (ca.x, ca.y, ca.z) != tuple(rc.coordinates):
                raise GeometryVisualizationError(
                    f"position {idx} ({rc.residue_id}): Cα coordinates "
                    f"{(ca.x, ca.y, ca.z)} != record {tuple(rc.coordinates)}")

    # --- Distance matrix internal validity --------------------------------- #
    n = len(dm_res)
    values = distance_matrix.values
    if len(values) != n or any(len(row) != n for row in values):
        raise GeometryVisualizationError(
            f"distance matrix is not {n}×{n}")
    expected_missing = {rc.sequence_position for rc in dm_res
                        if rc.coordinates is None}
    _validate_missing_list(distance_matrix.missing_ca_positions,
                           expected_missing,
                           "distance_matrix.missing_ca_positions")
    has_ca = [rc.coordinates is not None for rc in dm_res]
    for i in range(n):
        for j in range(n):
            v = values[i][j]
            both = has_ca[i] and has_ca[j]
            if not both:
                if v is not None:
                    raise GeometryVisualizationError(
                        f"distance[{i + 1}][{j + 1}] is {v!r} but a Cα is "
                        f"missing; expected None")
                continue
            if v is None:
                raise GeometryVisualizationError(
                    f"distance[{i + 1}][{j + 1}] is None but both Cα are present")
            _require_finite_nonnegative_number(
                v, f"distance[{i + 1}][{j + 1}]")
            if values[j][i] != v:
                raise GeometryVisualizationError(
                    f"distance matrix is not symmetric at ({i + 1}, {j + 1})")
        if has_ca[i] and values[i][i] != 0.0:
            raise GeometryVisualizationError(
                f"distance[{i + 1}][{i + 1}] = {values[i][i]!r}, expected 0.0")

    # --- Contact map <-> distance matrix ----------------------------------- #
    if contact_map.chain_id != chain:
        raise GeometryVisualizationError(
            f"contact map chain {contact_map.chain_id!r} != requested "
            f"chain {chain!r}")
    if contact_map.n_positions != n:
        raise GeometryVisualizationError(
            f"contact map has {contact_map.n_positions} positions, distance "
            f"matrix has {n}")
    cm_res = contact_map.residues
    for idx in range(n):
        if (cm_res[idx].residue_id != dm_res[idx].residue_id
                or cm_res[idx].amino_acid != dm_res[idx].amino_acid
                or cm_res[idx].sequence_position != dm_res[idx].sequence_position):
            raise GeometryVisualizationError(
                f"contact-map residue at position {idx + 1} "
                f"({cm_res[idx].residue_id}) disagrees with the distance matrix "
                f"({dm_res[idx].residue_id})")
    _validate_missing_list(contact_map.missing_ca_positions, expected_missing,
                           "contact_map.missing_ca_positions")
    # Strict contact-map parameter types.
    _require_finite_positive_number(contact_map.cutoff, "contact_map.cutoff")
    _require_positive_int_strict(contact_map.min_separation,
                                 "contact_map.min_separation")
    cutoff = contact_map.cutoff
    min_sep = contact_map.min_separation
    cvals = contact_map.values
    if len(cvals) != n or any(len(row) != n for row in cvals):
        raise GeometryVisualizationError(f"contact map is not {n}×{n}")
    for i in range(n):
        for j in range(n):
            d = values[i][j]
            c = cvals[i][j]
            # Cells must be exactly True / False / None -- integer 0/1 are not
            # accepted as boolean substitutes (identity, not equality).
            if c is not True and c is not False and c is not None:
                raise GeometryVisualizationError(
                    f"contact[{i + 1}][{j + 1}] = {c!r} is not exactly True, "
                    f"False, or None")
            if d is None:
                expected = None
            elif abs(i - j) < min_sep:
                expected = False
            else:
                expected = d <= cutoff
            if c is not expected:
                raise GeometryVisualizationError(
                    f"contact[{i + 1}][{j + 1}] = {c!r} disagrees with the "
                    f"distance ({d!r}), cutoff {cutoff}, and min separation "
                    f"{min_sep} (expected {expected!r})")

    # --- Neighborhoods <-> distance matrix --------------------------------- #
    # Object types and scalar parameters are validated before any attribute is
    # read or any matrix cell is indexed, so a malformed record raises a clear
    # GeometryVisualizationError rather than a leaked TypeError/IndexError. The
    # expected neighbor set is derived from the supplied matrix only (no
    # recomputation), so both missing and unexpected neighbors are rejected.
    seen_targets: list[int] = []
    cutoffs_seen: set = set()
    seps_seen: set = set()
    for nr in neighborhoods:
        if not isinstance(nr, NeighborhoodResult):
            raise GeometryVisualizationError(
                f"neighborhood result must be a NeighborhoodResult, got "
                f"{type(nr).__name__}")
        p = nr.target_position
        _require_real_int(p, "neighborhood target_position")
        if p < 1 or p > n:
            raise GeometryVisualizationError(
                f"neighborhood target position {p} is outside 1..{n}")
        if p in seen_targets:
            raise GeometryVisualizationError(
                f"duplicate neighborhood result for target position {p}")
        seen_targets.append(p)
        _require_finite_positive_number(nr.cutoff, f"neighborhood({p}).cutoff")
        _require_positive_int_strict(nr.min_separation,
                                     f"neighborhood({p}).min_separation")
        _require_bool(nr.target_ca_missing,
                      f"neighborhood({p}).target_ca_missing")
        cutoffs_seen.add(nr.cutoff)
        seps_seen.add(nr.min_separation)

        trec = dm_res[p - 1]
        if nr.target_residue_id != trec.residue_id:
            raise GeometryVisualizationError(
                f"neighborhood target {p}: residue {nr.target_residue_id} != "
                f"distance-matrix {trec.residue_id}")
        if nr.target_amino_acid != trec.amino_acid:
            raise GeometryVisualizationError(
                f"neighborhood target {p}: amino acid {nr.target_amino_acid!r} "
                f"!= distance-matrix {trec.amino_acid!r}")
        if nr.target_ca_missing != (trec.coordinates is None):
            raise GeometryVisualizationError(
                f"neighborhood target {p}: target_ca_missing disagrees with the "
                f"distance-matrix coordinate record")
        n_cutoff = nr.cutoff
        n_sep = nr.min_separation

        # The neighbor collection itself must be a real sequence container --
        # None, a string, a dict, or an unrelated object is rejected rather than
        # silently treated as an empty list.
        _require_sequence(nr.neighbors, f"neighborhood({p}).neighbors")
        supplied_positions: list[int] = []
        for nb in nr.neighbors:
            if not isinstance(nb, Neighbor):
                raise GeometryVisualizationError(
                    f"neighbor of target {p} must be a Neighbor, got "
                    f"{type(nb).__name__}")
            q = nb.sequence_position
            _require_real_int(q, f"neighbor sequence_position (target {p})")
            if q < 1 or q > n:
                raise GeometryVisualizationError(
                    f"neighbor position {q} of target {p} is outside 1..{n}")
            if q in supplied_positions:
                raise GeometryVisualizationError(
                    f"duplicate neighbor position {q} for target {p}")
            supplied_positions.append(q)
            qrec = dm_res[q - 1]
            if nb.residue_id != qrec.residue_id:
                raise GeometryVisualizationError(
                    f"neighbor {q} of target {p}: residue {nb.residue_id} != "
                    f"distance-matrix {qrec.residue_id}")
            if nb.amino_acid != qrec.amino_acid:
                raise GeometryVisualizationError(
                    f"neighbor {q} of target {p}: amino acid {nb.amino_acid!r} "
                    f"!= distance-matrix {qrec.amino_acid!r}")
            _require_finite_nonnegative_number(
                nb.distance, f"neighbor {q} of target {p}: distance")
            d = values[p - 1][q - 1]
            if d is None or nb.distance != d:
                raise GeometryVisualizationError(
                    f"neighbor {q} of target {p}: reported distance "
                    f"{nb.distance!r} != distance-matrix value {d!r}")
            if abs(p - q) < n_sep:
                raise GeometryVisualizationError(
                    f"neighbor {q} of target {p} violates min separation "
                    f"{n_sep}")
            if d > n_cutoff:
                raise GeometryVisualizationError(
                    f"neighbor {q} of target {p} has distance {d} beyond its "
                    f"cutoff {n_cutoff}")

        # Completeness: every eligible neighbor must be present and no extra one.
        expected_neighbors: set = set()
        if not nr.target_ca_missing:
            for q in range(1, n + 1):
                if q == p or abs(p - q) < n_sep:
                    continue
                dq = values[p - 1][q - 1]
                if dq is not None and dq <= n_cutoff:
                    expected_neighbors.add(q)
        supplied_set = set(supplied_positions)
        if supplied_set != expected_neighbors:
            missing = sorted(expected_neighbors - supplied_set)
            extra = sorted(supplied_set - expected_neighbors)
            raise GeometryVisualizationError(
                f"neighborhood for target {p} is incomplete or has unexpected "
                f"entries: missing {missing}, unexpected {extra}")

    # Every result in one request must use the same cutoff / min separation.
    if len(cutoffs_seen) > 1:
        raise GeometryVisualizationError(
            f"neighborhood results use inconsistent cutoffs "
            f"{sorted(cutoffs_seen)}")
    if len(seps_seen) > 1:
        raise GeometryVisualizationError(
            f"neighborhood results use inconsistent minimum separations "
            f"{sorted(seps_seen)}")
    # Targets must match the requested positions exactly (unique set).
    if sorted(seen_targets) != sorted(set(targets)):
        raise GeometryVisualizationError(
            f"neighborhood targets {sorted(seen_targets)} do not match the "
            f"requested target positions {sorted(set(targets))}")


# --------------------------------------------------------------------------- #
# Safe serialization
# --------------------------------------------------------------------------- #


def _json_for_script(obj) -> str:
    """Serialize ``obj`` as JSON safe to embed inside an HTML ``<script>`` block.

    Uses ``json.dumps`` and neutralizes the characters that could end the script
    element or confuse the HTML parser (``<``, ``>``, ``&``) plus the JS line
    separators U+2028/U+2029, via ``\\uXXXX`` escapes that ``JSON.parse`` decodes
    back to the original characters. Deterministic for identical input.
    """
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return (raw.replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _text_for_script(text: str) -> str:
    """Make arbitrary text safe inside a non-executed ``<script type=text/plain>``
    block: only ``<`` and ``&`` can matter there (a stray ``</script>``)."""
    return text.replace("&", "&amp;").replace("<", "&lt;")


# --------------------------------------------------------------------------- #
# Geometry -> serializable data
# --------------------------------------------------------------------------- #


def _build_geometry_data(
    distance_matrix: CADistanceMatrix,
    contact_map: CAContactMap,
    neighborhoods,
    targets: list[int],
    chain_id: str,
    source: str,
) -> dict:
    """Assemble the plain-data structure handed to the page's JavaScript.

    Every residue carries its actual ``ResidueId`` fields (chain/resi/icode) and
    its parser-selected Cα coordinates (or ``None``); distances are the
    unrounded engine values; per-cell classes come from the existing
    :func:`_cell_class`. Nothing is recomputed here.
    """
    residues = []
    for rc in distance_matrix.residues:
        rid = rc.residue_id
        coords = rc.coordinates
        residues.append({
            "p": rc.sequence_position,
            "rid": str(rid),
            "aa": rc.amino_acid,
            "chain": rid.chain_id,
            "resi": rid.seq_num,
            "icode": rid.icode_clean,
            "hasCa": coords is not None,
            "x": coords[0] if coords else None,
            "y": coords[1] if coords else None,
            "z": coords[2] if coords else None,
        })

    n = distance_matrix.n_positions
    dist = [[distance_matrix.values[i][j] for j in range(n)] for i in range(n)]
    cls = [[_cell_class(contact_map, i, j) for j in range(n)] for i in range(n)]

    neighbor_ids = neighbor_union(neighborhoods)
    neighbor_id_set = {str(r) for r in neighbor_ids}
    neighbor_positions = [rc.sequence_position for rc in distance_matrix.residues
                          if str(rc.residue_id) in neighbor_id_set]

    return {
        "chainId": chain_id,
        "source": source,
        "polymerLength": n,
        "cutoff": contact_map.cutoff,
        "minSeparation": contact_map.min_separation,
        "targets": list(targets),
        "neighborPositions": neighbor_positions,
        "residues": residues,
        "dist": dist,
        "cls": cls,
        "colors": {
            "target": _TARGET_COLOR,
            "neighbor": _NEIGHBOR_COLOR,
            "selected": _SELECTED_COLOR,
        },
    }


# --------------------------------------------------------------------------- #
# Interactive 2D contact-map SVG (inline, event-delegated)
# --------------------------------------------------------------------------- #


def _interactive_matrix_svg(
    contact_map: CAContactMap,
    targets: list[int],
    cell: int,
    tick_interval: int,
) -> str:
    """Inline, interactive SVG for the contact map.

    Reuses the Phase 4B cell semantics/palette (:func:`_cell_class`,
    ``_CLASS_FILL``). Each cell carries ``data-i``/``data-j`` (1-based) so the
    page's delegated handlers can drive selection; the matrix is keyboard
    reachable. Axis orientation matches the standalone SVG: position 1 at the
    top-left, symmetric about the main diagonal.
    """
    n = contact_map.n_positions
    margin_left = 42
    margin_top = 30
    margin_right = 12
    matrix = n * cell
    width = margin_left + matrix + margin_right
    height = margin_top + matrix + 12
    x0, y0 = margin_left, margin_top

    def X(c):
        return x0 + c * cell

    def Y(r):
        return y0 + r * cell

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="gb1-matrix-svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="grid" aria-rowcount="{n}" aria-colcount="{n}" '
        f'aria-label="C-alpha contact map; select a cell to '
        f'inspect a residue pair" font-family="sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
    ]
    # Cells (interactive) are grouped into ARIA rows. Event handling is delegated
    # to the <svg> container in JS (events bubble through the row <g>), so the row
    # grouping does not break mouse or keyboard handlers and no executable strings
    # are interpolated.
    for i in range(n):
        parts.append(f'<g role="row" aria-rowindex="{i + 1}">')
        for j in range(n):
            cls = _cell_class(contact_map, i, j)
            fill = _CLASS_FILL[cls]
            # Roving tabindex: exactly one cell (the first) is in the tab order;
            # the rest are reachable only via arrow keys (tabindex -1).
            tabindex = 0 if (i == 0 and j == 0) else -1
            parts.append(
                f'<rect class="cmcell cm-{cls}" data-i="{i + 1}" '
                f'data-j="{j + 1}" x="{X(j)}" y="{Y(i)}" width="{cell}" '
                f'height="{cell}" fill="{fill}" stroke="{_SVG_GRID}" '
                f'stroke-width="0.25" tabindex="{tabindex}" role="gridcell" '
                f'aria-colindex="{j + 1}" aria-selected="false" '
                f'aria-label="positions {i + 1} and {j + 1}"></rect>'
            )
        parts.append('</g>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{matrix}" height="{matrix}" '
                 f'fill="none" stroke="#888" stroke-width="1" '
                 f'pointer-events="none"/>')

    # Axis ticks/labels (non-interactive).
    label_positions = {1, n}
    for p in range(1, n + 1):
        if p % tick_interval == 0:
            label_positions.add(p)
    for p in sorted(label_positions):
        idx = p - 1
        cx = X(idx) + cell / 2
        cy = Y(idx) + cell / 2
        parts.append(f'<text x="{cx:.1f}" y="{y0 - 3}" font-size="7" '
                     f'text-anchor="middle" fill="#333" '
                     f'pointer-events="none">{p}</text>')
        parts.append(f'<text x="{x0 - 4}" y="{cy + 2.5:.1f}" font-size="7" '
                     f'text-anchor="end" fill="#333" '
                     f'pointer-events="none">{p}</text>')

    # Target guide markers on both axes.
    for t in sorted(set(targets)):
        if t < 1 or t > n:
            continue
        idx = t - 1
        cx = X(idx) + cell / 2
        cy = Y(idx) + cell / 2
        parts.append(f'<polygon points="{cx:.1f},{y0 - 1} {cx - 3:.1f},{y0 - 6} '
                     f'{cx + 3:.1f},{y0 - 6}" fill="{_SVG_TARGET}" '
                     f'pointer-events="none"/>')
        parts.append(f'<polygon points="{x0 - 1},{cy:.1f} {x0 - 6},{cy - 3:.1f} '
                     f'{x0 - 6},{cy + 3:.1f}" fill="{_SVG_TARGET}" '
                     f'pointer-events="none"/>')

    parts.append('</svg>')
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Page JS/CSS (static; all dynamic data arrives via the JSON script block)
# --------------------------------------------------------------------------- #

_PAGE_CSS = """
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, sans-serif; color: #1a1a1a;
       background: #fafafa; }
header { padding: 10px 16px; background: #fff; border-bottom: 1px solid #ddd; }
header h1 { font-size: 16px; margin: 0 0 2px; }
header p { font-size: 11px; margin: 0; color: #555; }
.layout { display: flex; flex-wrap: wrap; gap: 12px; padding: 12px; }
.panel { background: #fff; border: 1px solid #ddd; border-radius: 6px;
         padding: 8px; }
#panel3d { flex: 1 1 420px; min-width: 320px; }
#panel2d { flex: 1 1 420px; min-width: 320px; overflow: auto; }
#gb1-viewer3d { position: relative; width: 100%; height: 460px; }
.panel h2 { font-size: 13px; margin: 0 0 6px; }
#detail { flex: 1 1 100%; }
#detail table { border-collapse: collapse; font-size: 12px; }
#detail th, #detail td { text-align: left; padding: 2px 10px 2px 0;
                         vertical-align: top; }
#detail th { color: #555; font-weight: 600; white-space: nowrap; }
.controls { margin-bottom: 6px; }
button { font-size: 12px; padding: 4px 10px; cursor: pointer;
         border: 1px solid #bbb; border-radius: 4px; background: #f3f3f3; }
button:focus-visible, .cmcell:focus-visible { outline: 2px solid #000;
         outline-offset: 1px; }
.cmcell { cursor: pointer; }
.cmcell:hover { stroke: #000; stroke-width: 0.8; }
.cmcell.sel, .cmcell[aria-selected="true"] { stroke: #000; stroke-width: 1.4; }
#gb1-viewer3d.unavailable { display: flex; align-items: center;
           justify-content: center; text-align: center; padding: 12px;
           color: #8a1f11; background: #fff4f2; border: 1px dashed #d6604d;
           font-size: 12px; }
.visually-hidden { position: absolute; width: 1px; height: 1px; margin: -1px;
           padding: 0; overflow: hidden; clip: rect(0 0 0 0); border: 0; }
#tooltip { position: fixed; pointer-events: none; background: #222;
           color: #fff; font-size: 11px; padding: 4px 7px; border-radius: 4px;
           max-width: 240px; display: none; z-index: 10; white-space: pre-line; }
.legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px;
          margin-top: 6px; color: #333; }
.legend span { display: inline-flex; align-items: center; gap: 4px; }
.sw { width: 11px; height: 11px; display: inline-block; border: 1px solid #ccc; }
.note { font-size: 10px; color: #777; padding: 0 12px 12px; }
"""

# The interaction logic. It reads precomputed data from the JSON block and never
# computes geometry. DOM updates use textContent (no innerHTML of dynamic data).
_PAGE_JS = r"""
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("gb1-geometry-data").textContent);
  var PDB = document.getElementById("gb1-pdb-model").textContent;
  var C = DATA.colors;
  var N = DATA.polymerLength;
  var selected = null; // {i, j}

  // ----- shared helpers (independent of 3Dmol) --------------------------- //
  function setText(id, value) {
    document.getElementById(id).textContent = value;
  }
  function classLabel(cls) {
    if (cls === "contact") { return "Contact (Ca <= cutoff)"; }
    if (cls === "noncontact") { return "Valid non-contact"; }
    if (cls === "missing") { return "Missing Ca (distance unavailable)"; }
    if (cls === "excluded") {
      return "Excluded by minimum sequence separation";
    }
    return cls;
  }
  function distText(d) {
    return (d === null || d === undefined) ? "N/A"
           : (Math.round(d * 1000) / 1000).toFixed(3) + " A";
  }
  function pairSummary(i, j) {
    var ri = DATA.residues[i - 1], rj = DATA.residues[j - 1];
    var d = DATA.dist[i - 1][j - 1];
    var cls = DATA.cls[i - 1][j - 1];
    return "Positions " + i + " and " + j +
      (i === j ? " (same residue)" : "") + ". " +
      ri.rid + " " + ri.aa + " and " + rj.rid + " " + rj.aa + ". " +
      "Distance " + distText(d) + ". " + classLabel(cls) + ".";
  }

  // ----- live region (accessible feedback) ------------------------------- //
  var live = document.getElementById("gb1-live");
  function announce(msg) { if (live) { live.textContent = msg; } }

  // ----- 2D cell index + selection state (always available) -------------- //
  var svg = document.getElementById("gb1-matrix-svg");
  var cellIndex = {};
  function cellKey(i, j) { return i + ":" + j; }
  var allCells = svg.querySelectorAll(".cmcell");
  for (var c = 0; c < allCells.length; c++) {
    var ce = allCells[c];
    cellIndex[cellKey(+ce.getAttribute("data-i"),
                      +ce.getAttribute("data-j"))] = ce;
  }
  function cellAt(i, j) { return cellIndex[cellKey(i, j)] || null; }

  function clearCells() {
    var els = svg.querySelectorAll('.cmcell[aria-selected="true"]');
    for (var k = 0; k < els.length; k++) {
      els[k].classList.remove("sel");
      els[k].setAttribute("aria-selected", "false");
    }
  }
  function markCells(i, j) {
    clearCells();
    [cellAt(i, j), cellAt(j, i)].forEach(function (el) {
      if (el) { el.classList.add("sel"); el.setAttribute("aria-selected", "true"); }
    });
  }

  function updateDetail(i, j) {
    var ri = DATA.residues[i - 1], rj = DATA.residues[j - 1];
    var d = DATA.dist[i - 1][j - 1];
    var cls = DATA.cls[i - 1][j - 1];
    var excluded = Math.abs(i - j) < DATA.minSeparation;
    var missing = !ri.hasCa || !rj.hasCa;
    setText("d-pos", i + ", " + j + (i === j ? " (same residue)" : ""));
    setText("d-rid", ri.rid + "  /  " + rj.rid);
    setText("d-aa", ri.aa + "  /  " + rj.aa);
    setText("d-dist", distText(d));
    setText("d-cls", classLabel(cls));
    setText("d-excluded", excluded ? "yes (|i-j| < " + DATA.minSeparation + ")"
                                   : "no");
    var missTxt = "no";
    if (missing) {
      var which = [];
      if (!ri.hasCa) { which.push(ri.rid); }
      if (!rj.hasCa) { which.push(rj.rid); }
      missTxt = "yes (" + which.join(", ") + ")";
    }
    setText("d-missing", missTxt);
  }
  function clearDetail() {
    ["d-pos", "d-rid", "d-aa", "d-dist", "d-cls", "d-excluded",
      "d-missing"].forEach(function (id) { setText(id, "-"); });
  }

  // ----- 3D viewer handle (may be null in fallback mode) ----------------- //
  var viewer = null;

  function resSel(p) {
    var r = DATA.residues[p - 1];
    var s = { chain: r.chain, resi: r.resi };
    if (r.icode) { s.icode = r.icode; }
    return s;
  }
  function applyBaseStyles() {
    viewer.setStyle({ chain: DATA.chainId }, { cartoon: { color: "spectrum" } });
    DATA.neighborPositions.forEach(function (p) {
      viewer.addStyle(resSel(p), { cartoon: { color: C.neighbor } });
      viewer.addStyle(resSel(p), { stick: { color: C.neighbor } });
    });
    DATA.targets.forEach(function (p) {
      viewer.addStyle(resSel(p), { cartoon: { color: C.target } });
      viewer.addStyle(resSel(p), { stick: { color: C.target } });
    });
  }
  function drawBaseMarkers() {
    viewer.removeAllShapes();
    viewer.removeAllLabels();
    DATA.neighborPositions.forEach(function (p) {
      var r = DATA.residues[p - 1];
      if (r.hasCa) {
        viewer.addSphere({ center: { x: r.x, y: r.y, z: r.z },
          radius: 0.7, color: C.neighbor, opacity: 0.9 });
      }
    });
    DATA.targets.forEach(function (p) {
      var r = DATA.residues[p - 1];
      if (r.hasCa) {
        viewer.addSphere({ center: { x: r.x, y: r.y, z: r.z },
          radius: 1.1, color: C.target, opacity: 1.0 });
        viewer.addLabel(r.rid, { position: { x: r.x, y: r.y, z: r.z },
          fontSize: 11, backgroundColor: C.target, fontColor: "white" });
      }
    });
  }
  function draw3DSelection(i, j) {
    drawBaseMarkers();
    var seen = {};
    [i, j].forEach(function (p) {
      if (seen[p]) { return; } // same-residue diagonal: one marker only
      seen[p] = true;
      var r = DATA.residues[p - 1];
      if (r.hasCa) {
        viewer.addSphere({ center: { x: r.x, y: r.y, z: r.z },
          radius: 1.4, color: C.selected, opacity: 1.0 });
      }
    });
    viewer.render();
  }

  // ----- selection / reset (work with or without 3Dmol) ------------------ //
  function selectPair(i, j) {
    selected = { i: i, j: j };
    updateDetail(i, j);
    markCells(i, j);
    announce("Selected. " + pairSummary(i, j));
    if (viewer) { draw3DSelection(i, j); }
  }
  function resetSelection() {
    selected = null;
    clearDetail();
    clearCells();
    announce("Selection reset.");
    if (viewer) { drawBaseMarkers(); viewer.render(); }
  }

  // ----- roving tabindex + arrow-key navigation -------------------------- //
  var focusI = 1, focusJ = 1;
  function setRovingFocus(i, j, moveFocus) {
    i = Math.min(Math.max(i, 1), N);
    j = Math.min(Math.max(j, 1), N);
    var prev = cellAt(focusI, focusJ);
    if (prev) { prev.setAttribute("tabindex", "-1"); }
    focusI = i; focusJ = j;
    var el = cellAt(i, j);
    if (el) {
      el.setAttribute("tabindex", "0");
      if (moveFocus) { el.focus(); }
      announce(pairSummary(i, j));
    }
  }

  // ----- mouse tooltip (supplementary; keyboard uses the live region) ---- //
  var tooltip = document.getElementById("tooltip");
  function showTooltip(evt, i, j) {
    var ri = DATA.residues[i - 1], rj = DATA.residues[j - 1];
    tooltip.textContent =
      "(" + i + ", " + j + ")\n" +
      ri.rid + " " + ri.aa + "  /  " + rj.rid + " " + rj.aa + "\n" +
      "distance: " + distText(DATA.dist[i - 1][j - 1]) + "\n" +
      classLabel(DATA.cls[i - 1][j - 1]);
    tooltip.style.display = "block";
    tooltip.style.left = (evt.clientX + 12) + "px";
    tooltip.style.top = (evt.clientY + 12) + "px";
  }
  function hideTooltip() { tooltip.style.display = "none"; }

  function cellFrom(target) {
    if (!target || !target.getAttribute) { return null; }
    var di = target.getAttribute("data-i");
    var dj = target.getAttribute("data-j");
    if (di === null || dj === null) { return null; }
    return { i: +di, j: +dj };
  }

  // ----- wire 2D interactions FIRST (before any 3Dmol init) -------------- //
  svg.addEventListener("click", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { setRovingFocus(c.i, c.j, false); selectPair(c.i, c.j); }
  });
  svg.addEventListener("focusin", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { setRovingFocus(c.i, c.j, false); }
  });
  svg.addEventListener("keydown", function (evt) {
    var c = cellFrom(evt.target);
    if (!c) { return; }
    var key = evt.key;
    if (key === "Enter" || key === " " || key === "Spacebar") {
      evt.preventDefault(); selectPair(c.i, c.j); return;
    }
    var di = 0, dj = 0;
    if (key === "ArrowUp") { di = -1; }
    else if (key === "ArrowDown") { di = 1; }
    else if (key === "ArrowLeft") { dj = -1; }
    else if (key === "ArrowRight") { dj = 1; }
    else if (key === "Home") {
      evt.preventDefault();
      if (evt.ctrlKey) { setRovingFocus(1, 1, true); }      // grid start
      else { setRovingFocus(c.i, 1, true); }                 // row start
      return;
    }
    else if (key === "End") {
      evt.preventDefault();
      if (evt.ctrlKey) { setRovingFocus(N, N, true); }       // grid end
      else { setRovingFocus(c.i, N, true); }                 // row end
      return;
    }
    else { return; }
    evt.preventDefault();
    setRovingFocus(c.i + di, c.j + dj, true);
  });
  svg.addEventListener("mouseover", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { showTooltip(evt, c.i, c.j); }
  });
  svg.addEventListener("mousemove", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { showTooltip(evt, c.i, c.j); }
  });
  svg.addEventListener("mouseout", hideTooltip);
  document.getElementById("reset-btn").addEventListener("click", resetSelection);
  clearDetail();

  // ----- publish the public handle BEFORE 3Dmol (so 2D API is live) ------ //
  window.gb1Explorer = {
    viewer: null,
    data: DATA,
    selectPair: selectPair,
    resetSelection: resetSelection,
    viewerAvailable: false
  };

  // ----- 3Dmol init, isolated so a CDN failure cannot break 2D ----------- //
  function show3DUnavailable(reason) {
    var el = document.getElementById("gb1-viewer3d");
    el.classList.add("unavailable");
    el.textContent = "3D viewer unavailable (" + reason + "). The 2D contact " +
      "map and pair details remain fully interactive.";
    announce("3D viewer unavailable. The 2D contact map remains interactive.");
  }
  try {
    if (typeof $3Dmol === "undefined" || !$3Dmol.createViewer) {
      throw new Error("3Dmol.js library did not load");
    }
    viewer = $3Dmol.createViewer(
      document.getElementById("gb1-viewer3d"), { backgroundColor: "white" });
    viewer.addModel(PDB, "pdb");
    applyBaseStyles();
    drawBaseMarkers();
    viewer.zoomTo({ chain: DATA.chainId });
    viewer.render();
    window.gb1Explorer.viewer = viewer;
    window.gb1Explorer.viewerAvailable = true;
  } catch (err) {
    viewer = null;
    window.gb1Explorer.viewer = null;
    window.gb1Explorer.viewerAvailable = false;
    show3DUnavailable((err && err.message) ? err.message : "load error");
  }
})();
"""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def render_geometry_explorer(
    structure: Structure,
    chain: str,
    distance_matrix: CADistanceMatrix,
    contact_map: CAContactMap,
    neighborhoods,
    target_positions=DEFAULT_TARGET_POSITIONS,
    output_path: Union[str, Path] = "outputs/geometry_explorer/gb1_explorer.html",
    cell: int = 11,
    tick_interval: Optional[int] = None,
    title: Optional[str] = None,
) -> dict:
    """Render the combined interactive explorer HTML from precomputed geometry.

    All geometry (``distance_matrix``, ``contact_map``, ``neighborhoods``) is
    supplied already computed; this function performs **no** geometry
    recomputation. It validates its inputs (reusing the Phase 4B.1 rules) before
    writing anything, assembles a safely serialized data block, and writes one
    self-contained HTML document with a 3D panel (3Dmol.js client API), an
    interactive 2D contact map, and a pair-detail panel.

    Returns a report dict. Raises :class:`GeometryVisualizationError` on invalid
    input; no output directory or file is created in that case.
    """
    # --- validation (before any filesystem work) --------------------------- #
    # The order below is deliberate: top-level object types first, then the chain
    # argument, then the nested containers/dimensions, then the neighborhoods
    # iterable, then target positions, then the deep consistency check. Nothing
    # reads an attribute, iterates, or indexes a caller object before that object
    # has been type-checked, so malformed input always raises
    # GeometryVisualizationError -- never a leaked AttributeError/TypeError/
    # IndexError/KeyError -- and no output directory or file is written.

    # 1. Top-level public-API object types.
    if not isinstance(structure, Structure):
        raise GeometryVisualizationError(
            "structure must be a parsed Structure instance")
    if not isinstance(distance_matrix, CADistanceMatrix):
        raise GeometryVisualizationError(
            f"distance_matrix must be a CADistanceMatrix, got "
            f"{type(distance_matrix).__name__}")
    if not isinstance(contact_map, CAContactMap):
        raise GeometryVisualizationError(
            f"contact_map must be a CAContactMap, got "
            f"{type(contact_map).__name__}")

    # 2. Chain argument.
    if not isinstance(chain, str) or not chain:
        raise GeometryVisualizationError(
            f"chain must be a non-empty string, got {chain!r}")

    # 3. Nested geometry containers and dimensions (before any indexing).
    _validate_matrix_container(distance_matrix.residues, distance_matrix.values,
                               distance_matrix.missing_ca_positions,
                               "distance_matrix")
    _validate_matrix_container(contact_map.residues, contact_map.values,
                               contact_map.missing_ca_positions, "contact_map")
    _validate_contact_map_shape(contact_map)
    _require_positive_int(cell, "cell")
    if tick_interval is not None:
        _require_positive_int(tick_interval, "tick_interval")

    n = contact_map.n_positions
    if distance_matrix.n_positions != n:
        raise GeometryVisualizationError(
            f"distance matrix has {distance_matrix.n_positions} positions but "
            f"contact map has {n}")
    if contact_map.chain_id != chain or distance_matrix.chain_id != chain:
        raise GeometryVisualizationError(
            f"chain mismatch: requested {chain!r}, distance matrix is "
            f"{distance_matrix.chain_id!r}, contact map is "
            f"{contact_map.chain_id!r}")

    # 4. Materialize the neighborhoods iterable ONCE. A generator is a valid
    #    iterable and is consumed a single time; None, a non-iterable, a string,
    #    or bytes is rejected. The same materialized objects are reused for
    #    validation, data assembly, and the report.
    if neighborhoods is None or isinstance(neighborhoods, (str, bytes)):
        raise GeometryVisualizationError(
            "neighborhoods must be an iterable of NeighborhoodResult objects")
    try:
        neighborhoods = list(neighborhoods)
    except TypeError as exc:
        raise GeometryVisualizationError(
            "neighborhoods must be an iterable of NeighborhoodResult objects"
        ) from exc

    # 5. Target positions: materialize the iterable ONCE (generators allowed),
    #    rejecting None, a non-iterable, a string, or bytes, then hand the
    #    materialized sequence to the existing per-entry validator (which rejects
    #    booleans/floats/out-of-range entries, de-duplicates, and sorts).
    if target_positions is None or isinstance(target_positions, (str, bytes)):
        raise GeometryVisualizationError(
            "target_positions must be an iterable of integer positions")
    try:
        target_positions = list(target_positions)
    except TypeError as exc:
        raise GeometryVisualizationError(
            "target_positions must be an iterable of integer positions"
        ) from exc
    targets = _validate_target_positions(target_positions, n)

    # 6. Deep consistency check: the Structure, distance matrix, contact map, and
    # neighborhoods must all describe the same chain of the same structure, with
    # strict scalar/object-type validation and neighbor completeness. Pure
    # comparison -- no geometry is recomputed (single-calculation invariant).
    _validate_geometry_consistency(structure, chain, distance_matrix,
                                   contact_map, neighborhoods, targets)

    if tick_interval is None:
        tick_interval = 5 if n <= 60 else 10

    source = structure.source_path
    data = _build_geometry_data(distance_matrix, contact_map, neighborhoods,
                                targets, chain, source)
    matrix_svg = _interactive_matrix_svg(contact_map, targets, cell,
                                         tick_interval)
    pdb_text = structure_to_pdb(structure)

    page_title = title or (f"GB1 geometry explorer — chain {chain} — "
                           f"cutoff {contact_map.cutoff} Å, min separation "
                           f"{contact_map.min_separation}")
    html = _assemble_html(page_title, matrix_svg, data, pdb_text, contact_map)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")

    return {
        "source": source,
        "chain_id": chain,
        "polymer_length": n,
        "target_positions": targets,
        "target_residue_ids": [str(nr.target_residue_id)
                               for nr in neighborhoods],
        "contact_cutoff": contact_map.cutoff,
        "min_separation": contact_map.min_separation,
        "n_contacts": contact_map.n_contacts,
        "neighbor_positions": data["neighborPositions"],
        "output_html": str(out),
        "note": ("Selecting a residue pair shows only Cα spatial geometry in "
                 "the supplied structure; it is not evidence of interaction, "
                 "binding, or function."),
    }


def _assemble_html(page_title: str, matrix_svg: str, data: dict,
                   pdb_text: str, contact_map: CAContactMap) -> str:
    """Assemble the one-document explorer. Dynamic data lives only in the JSON /
    text ``<script>`` blocks; nothing dynamic is interpolated into executable JS
    or into element markup beyond XML-escaped static labels."""
    legend = [
        (_CLASS_FILL["contact"], f"Contact (Cα ≤ {contact_map.cutoff} Å)"),
        (_CLASS_FILL["noncontact"], "Valid non-contact"),
        (_CLASS_FILL["missing"], "Missing Cα"),
        (_CLASS_FILL["excluded"],
         f"Excluded (|i−j| < {contact_map.min_separation})"),
        (_SELECTED_COLOR, "Selected pair"),
    ]
    legend_html = "".join(
        f'<span><span class="sw" style="background:{escape(c)}"></span>'
        f'{escape(t)}</span>' for c, t in legend
    )
    detail_rows = [
        ("Positions (i, j)", "d-pos"),
        ("Residue IDs", "d-rid"),
        ("Amino acids", "d-aa"),
        ("Cα distance", "d-dist"),
        ("Classification", "d-cls"),
        ("Excluded by min separation", "d-excluded"),
        ("Missing Cα", "d-missing"),
    ]
    detail_html = "".join(
        f'<tr><th>{escape(label)}</th><td id="{rid}">-</td></tr>'
        for label, rid in detail_rows
    )

    data_json = _json_for_script(data)
    pdb_safe = _text_for_script(pdb_text)

    disclaimer = ("Selecting two nearby Cα atoms shows only their spatial "
                  "geometry in the supplied reference structure. It does not "
                  "establish a chemical interaction, binding, affinity, "
                  "molecular recognition, stability, folding, function, or "
                  "therapeutic relevance.")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(page_title)}</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<header>
<h1>{escape(page_title)}</h1>
<p>{escape(disclaimer)}</p>
</header>
<div class="layout">
  <section class="panel" id="panel3d">
    <h2>3D structure (chain {escape(data['chainId'])})</h2>
    <div class="controls">
      <button id="reset-btn" type="button">Reset pair selection</button>
    </div>
    <div id="{_VIEWER_DIV_ID}"></div>
  </section>
  <section class="panel" id="panel2d">
    <h2>Cα contact map</h2>
    {matrix_svg}
    <div class="legend">{legend_html}</div>
  </section>
  <section class="panel" id="detail">
    <h2>Selected pair</h2>
    <table><tbody>{detail_html}</tbody></table>
  </section>
</div>
<div id="tooltip" aria-hidden="true"></div>
<div id="gb1-live" class="visually-hidden" role="status" aria-live="polite"></div>
<p class="note">{escape(disclaimer)} Geometry is computed in Python; the 3D
panel renders via the 3Dmol.js CDN and is not fully offline.</p>
<script type="application/json" id="{_DATA_SCRIPT_ID}">{data_json}</script>
<script type="text/plain" id="{_PDB_SCRIPT_ID}">{pdb_safe}</script>
<script src="{_THREEDMOL_CDN}"></script>
<script>{_PAGE_JS}</script>
</body>
</html>
"""
