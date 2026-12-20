"""Explicit sequence-index -> structure-residue mapping.

Maps 1-based positions of a reference sequence onto the residues actually
present in a chosen chain of a structure. The mapping is computed by a global
(Needleman-Wunsch) alignment of the reference sequence against the chain's
observed one-letter sequence, so it is correct regardless of:

  * numbering conventions (author numbers need not start at 1, and PDB residue 1
    need not be sequence position 1 -- the DBREF offset or a cloning tag);
  * missing residues (disordered regions absent from the coordinates);
  * insertion codes;
  * chain selection;
  * sequence/structure mismatches (point differences, engineered mutations).

Positions that align to a gap (no coordinates) or -- unless explicitly allowed
-- to a mismatched residue are reported as UNMAPPED rather than silently
shifted onto the wrong residue. The result also records which structure
residues the sequence did not cover.

This module performs no biological interpretation; it only aligns characters
and reports coordinates-to-index correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .structure_loader import Chain, Residue, ResidueId


@dataclass
class MappingResult:
    chain_id: str
    target_sequence: str
    structure_sequence: str
    # 1-based sequence position -> structure ResidueId (mapped positions only)
    pairs: dict[int, ResidueId] = field(default_factory=dict)
    # 1-based sequence positions with no (or mismatched, if disallowed) residue
    unmapped: list[int] = field(default_factory=list)
    # positions whose aligned residue differs from the sequence char
    mismatches: list[int] = field(default_factory=list)
    # structure residues not covered by any sequence position
    structure_only: list[ResidueId] = field(default_factory=list)
    # --- alignment ambiguity (phase 3.2) ----------------------------------- #
    # 1-based positions that are NOT uniquely placed: across the set of equally
    # optimal alignments they could align to more than one structure residue,
    # and/or to a residue in some alignments but to a gap (unmapped) in others.
    # The deterministic entries above (pairs/unmapped/mismatches) remain the
    # single primary mapping; these fields only expose that it is not unique.
    ambiguous_positions: list[int] = field(default_factory=list)
    # for each ambiguous position, the distinct structure residues it could be
    # assigned to under some optimal alignment (sorted; may be a single residue
    # if the only other option is a gap).
    alternative_residues_by_position: dict[int, list[ResidueId]] = \
        field(default_factory=dict)
    # ambiguous positions that could additionally be a gap (unmapped) in some
    # optimal alignment -- i.e. "mapped in one optimal path, unmapped in another".
    ambiguous_gap_positions: list[int] = field(default_factory=list)

    @property
    def n_mapped(self) -> int:
        return len(self.pairs)

    @property
    def n_ambiguous(self) -> int:
        return len(self.ambiguous_positions)

    def is_ambiguous(self, position: int) -> bool:
        """Whether a 1-based position has more than one optimal assignment."""
        return position in self.ambiguous_positions

    @property
    def coverage(self) -> float:
        if not self.target_sequence:
            return 0.0
        return len(self.pairs) / len(self.target_sequence)

    def residue_for_position(self, position: int) -> ResidueId:
        """ResidueId for a 1-based sequence position, or raise if unmapped."""
        if position not in self.pairs:
            raise KeyError(
                f"sequence position {position} is not mapped to a structure "
                f"residue (unmapped or out of range)"
            )
        return self.pairs[position]

    def summary(self) -> str:
        return (
            f"chain {self.chain_id}: mapped {self.n_mapped}/"
            f"{len(self.target_sequence)} positions "
            f"(coverage {self.coverage:.3f}); "
            f"{len(self.unmapped)} unmapped, {len(self.mismatches)} mismatched, "
            f"{self.n_ambiguous} ambiguous, "
            f"{len(self.structure_only)} structure residues uncovered"
        )


# --------------------------------------------------------------------------- #
# Minimal global alignment (identity scoring), self-contained
# --------------------------------------------------------------------------- #


def _needleman_wunsch(a: str, b: str, match: int = 2, mismatch: int = -1,
                      gap: int = -2) -> list[tuple[int | None, int | None]]:
    """Global alignment of a vs b; returns aligned index pairs.

    Each pair is (i, j) with i an index into ``a`` or None (gap), and j an index
    into ``b`` or None. Deterministic tie-breaking (diagonal > up > left).
    """
    na, nb = len(a), len(b)
    # Score and traceback matrices.
    score = [[0] * (nb + 1) for _ in range(na + 1)]
    trace = [[0] * (nb + 1) for _ in range(na + 1)]  # 0 diag, 1 up, 2 left
    for i in range(1, na + 1):
        score[i][0] = i * gap
        trace[i][0] = 1
    for j in range(1, nb + 1):
        score[0][j] = j * gap
        trace[0][j] = 2
    for i in range(1, na + 1):
        ai = a[i - 1]
        for j in range(1, nb + 1):
            diag = score[i - 1][j - 1] + (match if ai == b[j - 1] else mismatch)
            up = score[i - 1][j] + gap
            left = score[i][j - 1] + gap
            best, d = diag, 0
            if up > best:
                best, d = up, 1
            if left > best:
                best, d = left, 2
            score[i][j] = best
            trace[i][j] = d
    # Traceback.
    pairs: list[tuple[int | None, int | None]] = []
    i, j = na, nb
    while i > 0 or j > 0:
        if i > 0 and j > 0 and trace[i][j] == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and (j == 0 or trace[i][j] == 1):
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


# --------------------------------------------------------------------------- #
# Optimal-alignment ambiguity (forward/backward DP, not enumeration)
# --------------------------------------------------------------------------- #


def _optimal_assignments(a: str, b: str, match: int = 2, mismatch: int = -1,
                         gap: int = -2) -> list[set]:
    """For each index i of ``a``, the set of assignments it takes in *some*
    optimal global alignment of ``a`` vs ``b``.

    Returns a list of length ``len(a)``; element i is a set whose members are
    integer indices ``j`` into ``b`` (``a[i]`` aligned to ``b[j]`` in some
    optimal alignment) and/or the string ``"GAP"`` (``a[i]`` aligned to a gap in
    some optimal alignment).

    Method: a standard forward/backward dynamic program. ``F[i][j]`` is the best
    score aligning ``a[:i]`` with ``b[:j]``; ``B[i][j]`` the best score aligning
    ``a[i:]`` with ``b[j:]``. An edge lies on an optimal path iff the prefix
    score, the edge's own contribution, and the suffix score sum to the global
    optimum. This is O(len(a)*len(b)) time and space -- it never enumerates the
    (possibly exponential) set of complete alignments.
    """
    na, nb = len(a), len(b)

    def sub(i: int, j: int) -> int:
        return match if a[i] == b[j] else mismatch

    # Forward.
    F = [[0] * (nb + 1) for _ in range(na + 1)]
    for i in range(1, na + 1):
        F[i][0] = i * gap
    for j in range(1, nb + 1):
        F[0][j] = j * gap
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            F[i][j] = max(
                F[i - 1][j - 1] + sub(i - 1, j - 1),
                F[i - 1][j] + gap,
                F[i][j - 1] + gap,
            )

    # Backward.
    B = [[0] * (nb + 1) for _ in range(na + 1)]
    for i in range(na - 1, -1, -1):
        B[i][nb] = (na - i) * gap
    for j in range(nb - 1, -1, -1):
        B[na][j] = (nb - j) * gap
    for i in range(na - 1, -1, -1):
        for j in range(nb - 1, -1, -1):
            B[i][j] = max(
                B[i + 1][j + 1] + sub(i, j),
                B[i + 1][j] + gap,
                B[i][j + 1] + gap,
            )

    opt = F[na][nb]
    targets: list[set] = [set() for _ in range(na)]
    for i in range(na):
        # a[i] aligned diagonally to b[j]?
        for j in range(nb):
            if F[i][j] + sub(i, j) + B[i + 1][j + 1] == opt:
                targets[i].add(j)
        # a[i] aligned to a gap (an "up" move) for any column j?
        for j in range(nb + 1):
            if F[i][j] + gap + B[i + 1][j] == opt:
                targets[i].add("GAP")
                break
    return targets


# --------------------------------------------------------------------------- #
# Public mapping
# --------------------------------------------------------------------------- #


def map_sequence_to_structure(
    sequence: str,
    chain: Chain,
    allow_mismatch: bool = True,
    standard_only: bool = True,
) -> MappingResult:
    """Map 1-based positions of ``sequence`` onto residues of ``chain``.

    ``allow_mismatch``: if True, a sequence position aligned to a residue of a
    different amino-acid type is still mapped (and recorded in ``mismatches``) --
    useful for engineered/variant positions. If False, such positions are left
    unmapped. Gaps (missing residues) are always unmapped.

    ``standard_only``: align against standard amino-acid residues only (drops
    waters/ligands/heteroatoms from the structure sequence).
    """
    if not sequence:
        raise ValueError("sequence must be non-empty")
    sequence = sequence.upper()

    residues: list[Residue] = (
        chain.polymer_residues() if standard_only else list(chain.residues)
    )
    struct_seq = "".join(r.one_letter for r in residues)

    result = MappingResult(
        chain_id=chain.chain_id,
        target_sequence=sequence,
        structure_sequence=struct_seq,
    )
    if not residues:
        result.unmapped = list(range(1, len(sequence) + 1))
        return result

    alignment = _needleman_wunsch(sequence, struct_seq)
    for si, ri in alignment:
        if si is None:
            # structure residue with no sequence position -> uncovered
            if ri is not None:
                result.structure_only.append(residues[ri].res_id)
            continue
        pos = si + 1  # 1-based
        if ri is None:
            result.unmapped.append(pos)  # missing residue (gap in structure)
            continue
        residue = residues[ri]
        is_match = sequence[si] == residue.one_letter
        if not is_match and not allow_mismatch:
            result.unmapped.append(pos)
            continue
        result.pairs[pos] = residue.res_id
        if not is_match:
            result.mismatches.append(pos)

    result.unmapped.sort()
    result.mismatches.sort()

    # Ambiguity analysis: which positions are not uniquely placed across the set
    # of equally optimal alignments. This does not change the deterministic
    # primary mapping above.
    targets = _optimal_assignments(sequence, struct_seq)
    for i, tgt in enumerate(targets):
        res_js = sorted(t for t in tgt if isinstance(t, int))
        can_gap = "GAP" in tgt
        n_distinct = len(res_js) + (1 if can_gap else 0)
        if n_distinct <= 1:
            continue  # uniquely placed (single residue, or single gap)
        pos = i + 1
        result.ambiguous_positions.append(pos)
        if res_js:
            result.alternative_residues_by_position[pos] = [
                residues[j].res_id for j in res_js
            ]
        if can_gap:
            result.ambiguous_gap_positions.append(pos)
    return result
