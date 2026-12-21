"""Cα structural geometry for a parsed protein structure (phase 4A).

A small, dependency-free layer on top of the from-scratch structure parser
(:mod:`visualization.structure_loader`). It measures Cα geometry of an existing
reference structure: per-residue Cα coordinates, a pairwise Cα distance matrix,
a Cα contact map, and local Cα neighborhoods around selected positions.

Scope and interpretation
------------------------
This module performs **geometric measurement only**. A Cα distance or a Cα
contact is a spatial threshold classification in the supplied coordinates. It
does **not** establish binding, affinity, molecular recognition, stability,
folding, function, or therapeutic relevance, and nothing here predicts folding
or binding. It performs no protein engineering, docking, or mutation analysis.

Sequence-position semantics
---------------------------
Every reported position is a **1-based index into ``chain.polymer_residues()``
order**, NOT a raw PDB residue sequence number. PDB numbering may have gaps,
insertion codes, or author identifiers that are not contiguous, so the polymer
index and the actual :class:`~visualization.structure_loader.ResidueId` are kept
as separate pieces of information on every result.

Only the Python standard library is used (``math``); the module does not import
py3Dmol or any third-party package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .structure_loader import Chain, Residue, ResidueId

_CA = "CA"

# Defaults for the GB1 reference analysis.
DEFAULT_CONTACT_CUTOFF = 8.0      # Å
DEFAULT_MIN_SEPARATION = 4        # polymer sequence positions
DEFAULT_NEIGHBORHOOD_CUTOFF = 8.0  # Å
DEFAULT_TARGET_POSITIONS = (39, 40, 41, 54)


class GeometryError(ValueError):
    """Raised for invalid geometry input (non-finite coordinates, bad
    parameters, out-of-range target positions, ...)."""


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ResidueCoordinate:
    """A polymer residue's Cα position.

    ``sequence_position`` is 1-based in polymer order; ``residue_id`` is the
    actual structure identifier (chain/author-number/icode); ``amino_acid`` is
    the one-letter code; ``coordinates`` is ``(x, y, z)`` in Å, or ``None`` when
    the residue has no Cα atom.
    """

    sequence_position: int
    residue_id: ResidueId
    amino_acid: str
    coordinates: Optional[tuple[float, float, float]]

    @property
    def has_ca(self) -> bool:
        return self.coordinates is not None


@dataclass(frozen=True)
class Neighbor:
    """A Cα neighbor of a target position."""

    sequence_position: int
    residue_id: ResidueId
    amino_acid: str
    distance: float               # Å


@dataclass
class NeighborhoodResult:
    """Cα neighbors around one target polymer position."""

    target_position: int
    target_residue_id: ResidueId
    target_amino_acid: str
    target_ca_missing: bool
    cutoff: float
    min_separation: int
    neighbors: list[Neighbor] = field(default_factory=list)


@dataclass
class CADistanceMatrix:
    """Pairwise Cα Euclidean distances (Å) over the full polymer sequence.

    ``residues`` lists every polymer residue in order (missing Cα included).
    ``values`` is an N×N list of lists where ``values[i][j]`` is the Å distance
    between polymer positions ``i+1`` and ``j+1``, or ``None`` if either Cα is
    missing. The diagonal is ``0.0`` for residues with a Cα. Values are NOT
    rounded. ``missing_ca_positions`` lists the 1-based positions lacking a Cα.
    """

    chain_id: str
    residues: list[ResidueCoordinate]
    values: list[list[Optional[float]]]
    missing_ca_positions: list[int]

    @property
    def n_positions(self) -> int:
        return len(self.residues)


@dataclass
class CAContactMap:
    """Cα contact classification derived from a distance matrix.

    ``values[i][j]`` is ``True`` (contact), ``False`` (a valid pair excluded by
    the diagonal / minimum-separation rule or beyond the cutoff), or ``None``
    (either Cα missing). A contact is a geometric threshold only -- not evidence
    of a chemical interaction or biological binding.
    """

    chain_id: str
    residues: list[ResidueCoordinate]
    values: list[list[Optional[bool]]]
    cutoff: float
    min_separation: int
    missing_ca_positions: list[int]

    @property
    def n_positions(self) -> int:
        return len(self.residues)

    def contact_pairs(self) -> list[tuple[int, int]]:
        """Unordered contact pairs as 1-based (i, j) with i < j, sorted."""
        pairs: list[tuple[int, int]] = []
        n = self.n_positions
        for i in range(n):
            row = self.values[i]
            for j in range(i + 1, n):
                if row[j] is True:
                    pairs.append((i + 1, j + 1))
        return pairs

    @property
    def n_contacts(self) -> int:
        return len(self.contact_pairs())


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _validate_cutoff(cutoff: float) -> None:
    if not isinstance(cutoff, (int, float)) or isinstance(cutoff, bool):
        raise GeometryError(f"distance cutoff must be a number, got {cutoff!r}")
    if not math.isfinite(cutoff):
        raise GeometryError(f"distance cutoff must be finite, got {cutoff!r}")
    if cutoff <= 0:
        raise GeometryError(f"distance cutoff must be positive, got {cutoff!r}")


def _validate_min_separation(min_separation: int) -> None:
    if isinstance(min_separation, bool) or not isinstance(min_separation, int):
        raise GeometryError(
            f"minimum sequence separation must be an integer, got "
            f"{min_separation!r}"
        )
    if min_separation < 1:
        raise GeometryError(
            f"minimum sequence separation must be >= 1, got {min_separation!r}"
        )


# --------------------------------------------------------------------------- #
# Cα coordinate extraction
# --------------------------------------------------------------------------- #


def extract_ca_coordinates(chain: Chain) -> list[ResidueCoordinate]:
    """Cα coordinates for every polymer residue of ``chain``, in parser order.

    Residues without a Cα atom are kept with ``coordinates=None`` (never
    dropped, never fabricated). A non-finite Cα coordinate is rejected with a
    :class:`GeometryError` naming the chain, polymer position and residue.

    ``chain`` must be an explicitly selected
    :class:`~visualization.structure_loader.Chain`.
    """
    if not isinstance(chain, Chain):
        raise GeometryError(
            "a Chain must be explicitly selected (got "
            f"{type(chain).__name__}); use structure.get_chain(chain_id)"
        )
    coords: list[ResidueCoordinate] = []
    for pos, residue in enumerate(chain.polymer_residues(), start=1):
        ca = residue.atom(_CA)
        xyz: Optional[tuple[float, float, float]]
        if ca is None:
            xyz = None
        else:
            for axis, value in (("x", ca.x), ("y", ca.y), ("z", ca.z)):
                if not math.isfinite(value):
                    raise GeometryError(
                        f"non-finite Cα {axis} coordinate {value!r} for chain "
                        f"{chain.chain_id} polymer position {pos} "
                        f"(residue {residue.res_id}, {residue.one_letter})"
                    )
            xyz = (float(ca.x), float(ca.y), float(ca.z))
        coords.append(ResidueCoordinate(
            sequence_position=pos,
            residue_id=residue.res_id,
            amino_acid=residue.one_letter,
            coordinates=xyz,
        ))
    return coords


def missing_ca_positions(residues: list[ResidueCoordinate]) -> list[int]:
    """1-based polymer positions whose Cα is missing (sorted)."""
    return [r.sequence_position for r in residues if not r.has_ca]


# --------------------------------------------------------------------------- #
# Distance matrix
# --------------------------------------------------------------------------- #


def _euclidean(a: tuple[float, float, float],
               b: tuple[float, float, float]) -> float:
    """Euclidean distance, computed with ``math.dist`` for numerical
    robustness (it avoids intermediate overflow that squaring large but finite
    coordinates could cause). The result is returned unrounded; finiteness is
    checked by the caller, which holds the residue context for the error."""
    return math.dist(a, b)


def compute_ca_distance_matrix(chain: Chain) -> CADistanceMatrix:
    """Full-sequence pairwise Cα distance matrix (Å) for ``chain``.

    Rows/columns follow 1-based polymer order and include positions with a
    missing Cα (those rows/columns are ``None``). The diagonal is ``0.0`` for
    residues with a Cα. Distances are not rounded.
    """
    residues = extract_ca_coordinates(chain)
    n = len(residues)
    values: list[list[Optional[float]]] = [[None] * n for _ in range(n)]
    for i in range(n):
        ci = residues[i].coordinates
        if ci is None:
            continue
        values[i][i] = 0.0
        for j in range(i + 1, n):
            cj = residues[j].coordinates
            if cj is None:
                continue
            d = _euclidean(ci, cj)
            if not math.isfinite(d):
                ri, rj = residues[i], residues[j]
                raise GeometryError(
                    f"non-finite Cα distance between chain {chain.chain_id} "
                    f"polymer position {ri.sequence_position} "
                    f"(residue {ri.residue_id}) and position "
                    f"{rj.sequence_position} (residue {rj.residue_id}); the "
                    f"coordinates are finite but their separation is not "
                    f"representable as a finite float"
                )
            values[i][j] = d
            values[j][i] = d
    return CADistanceMatrix(
        chain_id=chain.chain_id,
        residues=residues,
        values=values,
        missing_ca_positions=missing_ca_positions(residues),
    )


# --------------------------------------------------------------------------- #
# Contact map
# --------------------------------------------------------------------------- #


def compute_ca_contact_map(
    distance_matrix: CADistanceMatrix,
    cutoff: float = DEFAULT_CONTACT_CUTOFF,
    min_separation: int = DEFAULT_MIN_SEPARATION,
) -> CAContactMap:
    """Classify Cα contacts from a distance matrix.

    A pair (i, j) is a contact (``True``) iff both Cα coordinates are available,
    ``|i - j| >= min_separation`` (1-based polymer positions), and the Cα
    distance is ``<= cutoff``. Pairs with a missing Cα are ``None``; valid pairs
    excluded by the diagonal/separation rule or beyond the cutoff are ``False``.

    A Cα contact is a geometric threshold classification, not proof of a
    chemical interaction or biological binding.
    """
    _validate_cutoff(cutoff)
    _validate_min_separation(min_separation)

    n = distance_matrix.n_positions
    dvals = distance_matrix.values
    values: list[list[Optional[bool]]] = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            d = dvals[i][j]
            if d is None:           # either Cα missing
                values[i][j] = None
            elif abs(i - j) < min_separation:   # diagonal + near neighbors
                values[i][j] = False
            else:
                values[i][j] = d <= cutoff
    return CAContactMap(
        chain_id=distance_matrix.chain_id,
        residues=distance_matrix.residues,
        values=values,
        cutoff=cutoff,
        min_separation=min_separation,
        missing_ca_positions=list(distance_matrix.missing_ca_positions),
    )


# --------------------------------------------------------------------------- #
# Neighborhoods
# --------------------------------------------------------------------------- #


def ca_neighborhoods(
    distance_matrix: CADistanceMatrix,
    positions: "list[int] | tuple[int, ...]" = DEFAULT_TARGET_POSITIONS,
    cutoff: float = DEFAULT_NEIGHBORHOOD_CUTOFF,
    min_separation: int = DEFAULT_MIN_SEPARATION,
) -> list[NeighborhoodResult]:
    """Cα neighbors within ``cutoff`` Å of each target polymer position.

    ``positions`` are 1-based polymer indices. For each target the result
    excludes the target itself and any residue within ``min_separation`` of it
    (consistent with the contact-map rule), and lists neighbors sorted by
    (distance, sequence position). A target with a missing Cα is reported with
    ``target_ca_missing=True`` and no neighbors. A target position outside the
    polymer range raises :class:`GeometryError`.
    """
    _validate_cutoff(cutoff)
    _validate_min_separation(min_separation)

    n = distance_matrix.n_positions
    residues = distance_matrix.residues
    dvals = distance_matrix.values

    results: list[NeighborhoodResult] = []
    for p in positions:
        if isinstance(p, bool) or not isinstance(p, int):
            raise GeometryError(f"target position must be an integer, got {p!r}")
        if p < 1 or p > n:
            raise GeometryError(
                f"target position {p} is outside the polymer sequence range "
                f"1..{n} for chain {distance_matrix.chain_id}"
            )
        target = residues[p - 1]
        res = NeighborhoodResult(
            target_position=p,
            target_residue_id=target.residue_id,
            target_amino_acid=target.amino_acid,
            target_ca_missing=not target.has_ca,
            cutoff=cutoff,
            min_separation=min_separation,
        )
        if target.has_ca:
            neighbors: list[Neighbor] = []
            for q in range(1, n + 1):
                if q == p or abs(q - p) < min_separation:
                    continue
                d = dvals[p - 1][q - 1]
                if d is None:
                    continue
                if d <= cutoff:
                    other = residues[q - 1]
                    neighbors.append(Neighbor(
                        sequence_position=q,
                        residue_id=other.residue_id,
                        amino_acid=other.amino_acid,
                        distance=d,
                    ))
            neighbors.sort(key=lambda nb: (nb.distance, nb.sequence_position))
            res.neighbors = neighbors
        results.append(res)
    return results
