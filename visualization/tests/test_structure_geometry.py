"""Tests for the Cα structural geometry engine (phase 4A).

Synthetic chains are used for exact mathematical checks; the GB1 reference
(data/pdb_cache/1PGB.pdb) is used only for the integration test. No test touches
the network.
"""

import csv
import math
import tempfile
import unittest
from pathlib import Path

from visualization.structure_loader import (
    Atom, Residue, ResidueId, Chain, load_structure,
)
from visualization.structure_geometry import (
    GeometryError,
    ResidueCoordinate,
    extract_ca_coordinates,
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
)

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_GB1_PDB = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"

_O2T = {"A": "ALA", "G": "GLY", "S": "SER", "V": "VAL", "K": "LYS",
        "T": "THR", "M": "MET", "Y": "TYR", "L": "LEU", "E": "GLU"}


def _residue(aa, seq, icode=" ", ca=None, chain_id="A", extra_atoms=False):
    """A standard-AA Residue with an optional CA atom at ``ca`` = (x,y,z)."""
    atoms = []
    if extra_atoms:
        atoms.append(Atom("N", "N", " ", 0.0, 0.0, 0.0, 1.0, 0.0, False))
    if ca is not None:
        atoms.append(Atom("CA", "C", " ", ca[0], ca[1], ca[2], 1.0, 0.0, False))
    return Residue(res_id=ResidueId(chain_id, seq, icode),
                   res_name=_O2T[aa], atoms=atoms)


def _chain(residues, chain_id="A"):
    return Chain(chain_id=chain_id, residues=list(residues))


def _chain_from_coords(coords, aa="A", start=1, chain_id="A"):
    """Chain with one residue per entry; entry = (x,y,z) or None (missing CA)."""
    residues = [
        _residue(aa, start + i, ca=c, chain_id=chain_id)
        for i, c in enumerate(coords)
    ]
    return _chain(residues, chain_id=chain_id)


# --------------------------------------------------------------------------- #
# A. Exact Euclidean distance
# --------------------------------------------------------------------------- #


class TestExactEuclidean(unittest.TestCase):
    def setUp(self):
        self.chain = _chain_from_coords([(0, 0, 0), (3, 0, 0), (0, 4, 0)])

    def test_distances_3_4_5(self):
        dm = compute_ca_distance_matrix(self.chain)
        self.assertAlmostEqual(dm.values[0][1], 3.0)
        self.assertAlmostEqual(dm.values[0][2], 4.0)
        self.assertAlmostEqual(dm.values[1][2], 5.0)

    def test_symmetry_and_diagonal(self):
        dm = compute_ca_distance_matrix(self.chain)
        for i in range(3):
            self.assertEqual(dm.values[i][i], 0.0)
            for j in range(3):
                self.assertEqual(dm.values[i][j], dm.values[j][i])


# --------------------------------------------------------------------------- #
# B. Residue indexing
# --------------------------------------------------------------------------- #


class TestResidueIndexing(unittest.TestCase):
    def test_non_contiguous_raw_numbers(self):
        chain = _chain([
            _residue("M", 10, ca=(0, 0, 0)),
            _residue("T", 12, ca=(1, 0, 0)),   # gap: 11 absent
            _residue("Y", 50, ca=(2, 0, 0)),
        ])
        coords = extract_ca_coordinates(chain)
        self.assertEqual([c.sequence_position for c in coords], [1, 2, 3])
        self.assertEqual([c.residue_id.seq_num for c in coords], [10, 12, 50])
        self.assertEqual([c.amino_acid for c in coords], ["M", "T", "Y"])

    def test_insertion_codes_preserved(self):
        chain = _chain([
            _residue("G", 52, ca=(0, 0, 0)),
            _residue("S", 52, icode="A", ca=(1, 0, 0)),
            _residue("A", 53, ca=(2, 0, 0)),
        ])
        coords = extract_ca_coordinates(chain)
        self.assertEqual([c.sequence_position for c in coords], [1, 2, 3])
        self.assertEqual(coords[1].residue_id, ResidueId("A", 52, "A"))
        self.assertEqual(coords[1].residue_id.icode_clean, "A")

    def test_sequence_position_distinct_from_residue_number(self):
        chain = _chain([_residue("A", 100, ca=(0, 0, 0))])
        coords = extract_ca_coordinates(chain)
        self.assertEqual(coords[0].sequence_position, 1)   # NOT 100
        self.assertEqual(coords[0].residue_id.seq_num, 100)


# --------------------------------------------------------------------------- #
# C. Missing Cα
# --------------------------------------------------------------------------- #


class TestMissingCA(unittest.TestCase):
    def setUp(self):
        # position 2 has no CA
        self.chain = _chain([
            _residue("A", 1, ca=(0, 0, 0)),
            _residue("G", 2, ca=None, extra_atoms=True),
            _residue("S", 3, ca=(0, 0, 6)),
        ])

    def test_missing_residue_kept_as_entry(self):
        coords = extract_ca_coordinates(self.chain)
        self.assertEqual(len(coords), 3)
        self.assertFalse(coords[1].has_ca)
        self.assertIsNone(coords[1].coordinates)

    def test_missing_rows_and_cols_are_none(self):
        dm = compute_ca_distance_matrix(self.chain)
        self.assertEqual(dm.missing_ca_positions, [2])
        for k in range(3):
            self.assertIsNone(dm.values[1][k])   # row
            self.assertIsNone(dm.values[k][1])   # col
        # other valid pair still correct
        self.assertAlmostEqual(dm.values[0][2], 6.0)

    def test_missing_not_zero(self):
        dm = compute_ca_distance_matrix(self.chain)
        self.assertIsNone(dm.values[1][1])        # not 0.0


# --------------------------------------------------------------------------- #
# D. Contact map
# --------------------------------------------------------------------------- #


class TestContactMap(unittest.TestCase):
    def _chain5(self, last=(8, 0, 0)):
        # positions 1..5; 1 near 2,3,4; 5 far
        return _chain_from_coords([(0, 0, 0), (1, 0, 0), (2, 0, 0),
                                   (3, 0, 0), last])

    def test_cutoff_boundary_inclusive(self):
        dm = compute_ca_distance_matrix(self._chain5(last=(8, 0, 0)))
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        self.assertEqual(dm.values[0][4], 8.0)
        self.assertTrue(cm.values[0][4])          # exactly at cutoff -> contact

    def test_just_above_cutoff_not_contact(self):
        dm = compute_ca_distance_matrix(self._chain5(last=(8.001, 0, 0)))
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        self.assertFalse(cm.values[0][4])

    def test_diagonal_excluded(self):
        dm = compute_ca_distance_matrix(self._chain5())
        cm = compute_ca_contact_map(dm)
        for i in range(5):
            self.assertFalse(cm.values[i][i])

    def test_min_separation_respected(self):
        dm = compute_ca_distance_matrix(self._chain5())
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        # positions 1 and 4: |1-4|=3 < 4 -> False even though distance 3 < 8
        self.assertFalse(cm.values[0][3])
        # positions 1 and 5: |1-5|=4 -> eligible and within cutoff -> True
        self.assertTrue(cm.values[0][4])

    def test_symmetry(self):
        dm = compute_ca_distance_matrix(self._chain5())
        cm = compute_ca_contact_map(dm)
        for i in range(5):
            for j in range(5):
                self.assertEqual(cm.values[i][j], cm.values[j][i])

    def test_missing_distinct_from_false(self):
        chain = _chain([
            _residue("A", 1, ca=(0, 0, 0)),
            _residue("A", 2, ca=(1, 0, 0)),
            _residue("A", 3, ca=(2, 0, 0)),
            _residue("A", 4, ca=(3, 0, 0)),
            _residue("A", 5, ca=None),          # missing
        ])
        dm = compute_ca_distance_matrix(chain)
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        self.assertIsNone(cm.values[0][4])        # missing -> None
        self.assertFalse(cm.values[0][3])         # valid but excluded -> False
        self.assertIsNot(cm.values[0][4], False)  # None is not False

    def test_invalid_cutoff_rejected(self):
        dm = compute_ca_distance_matrix(self._chain5())
        for bad in (0, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(GeometryError):
                compute_ca_contact_map(dm, cutoff=bad)

    def test_invalid_min_separation_rejected(self):
        dm = compute_ca_distance_matrix(self._chain5())
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(GeometryError):
                compute_ca_contact_map(dm, min_separation=bad)

    def test_contact_count_and_pairs_consistent(self):
        dm = compute_ca_distance_matrix(self._chain5())
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        self.assertEqual(cm.n_contacts, len(cm.contact_pairs()))
        self.assertEqual(cm.contact_pairs(), [(1, 5)])


# --------------------------------------------------------------------------- #
# E. Neighborhoods
# --------------------------------------------------------------------------- #


class TestNeighborhoods(unittest.TestCase):
    def _chain(self):
        # 7 residues on a line, 1 Å apart, raw numbers offset by 20.
        return _chain([
            _residue("A", 20 + i, ca=(float(i), 0.0, 0.0))
            for i in range(7)
        ])

    def test_target_excluded_and_separation_respected(self):
        dm = compute_ca_distance_matrix(self._chain())
        [nr] = ca_neighborhoods(dm, [4], cutoff=8.0, min_separation=4)
        positions = [nb.sequence_position for nb in nr.neighbors]
        self.assertNotIn(4, positions)                 # target excluded
        for p in positions:
            self.assertGreaterEqual(abs(p - 4), 4)     # near neighbors excluded
        # only positions <=0 or >=8 within range remain; here none within range
        # satisfy |p-4|>=4 except... 7 residues -> positions 1..7; |p-4|>=4 => p<=0
        # or p>=8 -> none. So no neighbors.
        self.assertEqual(nr.neighbors, [])

    def test_sorted_by_distance_then_position(self):
        # target 1; residues 5,6 within cutoff (distance 4,5); ensure order.
        dm = compute_ca_distance_matrix(self._chain())
        [nr] = ca_neighborhoods(dm, [1], cutoff=8.0, min_separation=4)
        got = [(nb.distance, nb.sequence_position) for nb in nr.neighbors]
        self.assertEqual(got, sorted(got))
        # positions 5,6,7 are |p-1|>=4 and distance 4,5,6 <=8
        self.assertEqual([nb.sequence_position for nb in nr.neighbors], [5, 6, 7])

    def test_residue_ids_preserved(self):
        dm = compute_ca_distance_matrix(self._chain())
        [nr] = ca_neighborhoods(dm, [1], cutoff=8.0, min_separation=4)
        self.assertEqual(nr.target_residue_id, ResidueId("A", 20, " "))
        self.assertEqual(nr.neighbors[0].residue_id, ResidueId("A", 24, " "))

    def test_out_of_range_target_raises(self):
        dm = compute_ca_distance_matrix(self._chain())
        with self.assertRaises(GeometryError):
            ca_neighborhoods(dm, [0])
        with self.assertRaises(GeometryError):
            ca_neighborhoods(dm, [8])   # only 7 positions

    def test_missing_target_ca_reported(self):
        chain = _chain([
            _residue("A", 1, ca=None),
            _residue("A", 2, ca=(1, 0, 0)),
            _residue("A", 3, ca=(2, 0, 0)),
        ])
        dm = compute_ca_distance_matrix(chain)
        [nr] = ca_neighborhoods(dm, [1], cutoff=8.0, min_separation=1)
        self.assertTrue(nr.target_ca_missing)
        self.assertEqual(nr.neighbors, [])


# --------------------------------------------------------------------------- #
# F. Numerical integrity
# --------------------------------------------------------------------------- #


class TestNumericalIntegrity(unittest.TestCase):
    def test_nonfinite_ca_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            chain = _chain([_residue("A", 1, ca=(bad, 0.0, 0.0))])
            with self.assertRaises(GeometryError):
                extract_ca_coordinates(chain)

    def test_nonfinite_in_any_axis_rejected(self):
        chain = _chain([_residue("A", 1, ca=(0.0, float("inf"), 0.0))])
        with self.assertRaises(GeometryError):
            compute_ca_distance_matrix(chain)

    def test_no_zero_substitution_for_missing(self):
        chain = _chain([
            _residue("A", 1, ca=(0, 0, 0)),
            _residue("A", 2, ca=None),
        ])
        dm = compute_ca_distance_matrix(chain)
        self.assertIsNone(dm.values[0][1])
        self.assertIsNone(dm.values[1][1])

    def test_large_but_finite_distance_representable(self):
        # math.dist avoids the intermediate overflow that squaring large (but
        # finite) coordinates would cause: a single-axis separation of 1e200 is
        # exactly representable, and a three-axis one stays finite where the
        # naive sum-of-squares would overflow.
        chain = _chain([
            _residue("A", 1, ca=(0.0, 0.0, 0.0)),
            _residue("A", 2, ca=(1e200, 0.0, 0.0)),
            _residue("A", 3, ca=(1e200, 1e200, 1e200)),
        ])
        dm = compute_ca_distance_matrix(chain)
        self.assertEqual(dm.values[0][1], 1e200)
        self.assertTrue(math.isfinite(dm.values[0][2]))
        self.assertAlmostEqual(dm.values[0][2], math.sqrt(3.0) * 1e200)

    def test_nonrepresentable_distance_rejected(self):
        # The coordinates are each finite, but their true separation exceeds the
        # largest finite float, so math.dist yields inf. This must raise rather
        # than silently returning inf or substituting zero.
        chain = _chain([
            _residue("A", 1, ca=(0.0, 0.0, 0.0)),
            _residue("A", 2, ca=(1.5e308, 1.5e308, 1.5e308)),
        ])
        with self.assertRaises(GeometryError) as ctx:
            compute_ca_distance_matrix(chain)
        msg = str(ctx.exception)
        self.assertIn("A/1", msg)
        self.assertIn("A/2", msg)
        self.assertIn("finite", msg)

    def test_exact_3_4_5_preserved(self):
        # Preserve the existing exact 3-4-5 geometry result under math.dist.
        chain = _chain_from_coords([(0, 0, 0), (3, 0, 0), (3, 4, 0)])
        dm = compute_ca_distance_matrix(chain)
        self.assertEqual(dm.values[0][1], 3.0)
        self.assertEqual(dm.values[1][2], 4.0)
        self.assertEqual(dm.values[0][2], 5.0)


# --------------------------------------------------------------------------- #
# G. GB1 integration
# --------------------------------------------------------------------------- #


class TestGB1Integration(unittest.TestCase):
    def setUp(self):
        self.chain = load_structure(_GB1_PDB).get_chain("A")
        self.dm = compute_ca_distance_matrix(self.chain)

    def test_polymer_length_and_dims(self):
        self.assertEqual(self.dm.n_positions, 56)
        self.assertEqual(len(self.dm.values), 56)
        self.assertTrue(all(len(row) == 56 for row in self.dm.values))

    def test_symmetric_diagonal_finite_nonneg(self):
        n = self.dm.n_positions
        for i in range(n):
            for j in range(n):
                a, b = self.dm.values[i][j], self.dm.values[j][i]
                self.assertEqual(a, b)
                if a is not None:
                    self.assertTrue(math.isfinite(a))
                    self.assertGreaterEqual(a, 0.0)
        for i in range(n):
            if self.dm.residues[i].has_ca:
                self.assertEqual(self.dm.values[i][i], 0.0)

    def test_missing_reported(self):
        self.assertEqual(self.dm.missing_ca_positions, [])

    def test_contact_count_exact(self):
        cm = compute_ca_contact_map(self.dm, cutoff=8.0, min_separation=4)
        # computed from the reference structure (deterministic integer count)
        self.assertEqual(cm.n_contacts, 116)

    def test_target_positions_neighbor_counts(self):
        nrs = ca_neighborhoods(self.dm, [39, 40, 41, 54],
                               cutoff=8.0, min_separation=4)
        counts = {nr.target_position: len(nr.neighbors) for nr in nrs}
        self.assertEqual(counts, {39: 6, 40: 6, 41: 4, 54: 10})
        # polymer-position indexing: position 39 maps to ResidueId A/39 here
        self.assertEqual(nrs[0].target_residue_id, ResidueId("A", 39, " "))
        self.assertEqual(nrs[0].target_amino_acid, "V")


# --------------------------------------------------------------------------- #
# H. CLI integration
# --------------------------------------------------------------------------- #


class TestCLIIntegration(unittest.TestCase):
    def _run(self, out_dir):
        from scripts.analyze_gb1_geometry import main
        return main(["--structure", str(_GB1_PDB), "--chain", "A",
                     "--out-dir", str(out_dir)])

    def test_cli_generates_four_csvs(self):
        d = Path(tempfile.mkdtemp())
        code = self._run(d)
        self.assertEqual(code, 0)
        for name in ("ca_coordinates.csv", "ca_distance_matrix.csv",
                     "ca_contact_map.csv", "ca_neighborhoods.csv"):
            self.assertTrue((d / name).exists(), name)

    def test_csv_headers_and_dims(self):
        d = Path(tempfile.mkdtemp())
        self._run(d)
        with open(d / "ca_coordinates.csv") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["sequence_position", "residue_id",
                                   "amino_acid", "x_angstrom", "y_angstrom",
                                   "z_angstrom"])
        self.assertEqual(len(rows), 57)   # header + 56
        with open(d / "ca_distance_matrix.csv") as fh:
            mrows = list(csv.reader(fh))
        self.assertEqual(len(mrows), 57)            # header + 56
        self.assertEqual(len(mrows[0]), 58)         # 2 labels + 56 positions
        self.assertEqual(mrows[1][2], "0.000")      # diagonal rounded in export

    def test_deterministic_output(self):
        d1 = Path(tempfile.mkdtemp())
        d2 = Path(tempfile.mkdtemp())
        self._run(d1)
        self._run(d2)
        for name in ("ca_coordinates.csv", "ca_distance_matrix.csv",
                     "ca_contact_map.csv", "ca_neighborhoods.csv"):
            self.assertEqual((d1 / name).read_text(), (d2 / name).read_text())


if __name__ == "__main__":
    unittest.main()
