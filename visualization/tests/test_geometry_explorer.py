"""Tests for the interactive GB1 geometry explorer (phase 4C).

The Phase 4A engine remains the single source of truth; these tests check that
the explorer consumes precomputed geometry faithfully, serializes it safely, and
wires the HTML/JS without recomputing anything. Synthetic chains drive exact
checks; the GB1 reference (data/pdb_cache/1PGB.pdb) drives the integration test.

No browser is launched (the 3Dmol.js CDN is not reachable from the test
sandbox), so no test claims browser-level interaction was exercised; the HTML/JS
wiring is verified by structural inspection and the data block is validated by
parsing it. No test touches the network.
"""

import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree as ET

from visualization.structure_loader import (
    Atom, Residue, ResidueId, Chain, Structure, load_structure,
)
import visualization.structure_geometry as sg
from visualization.structure_geometry import (
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
)
from visualization.geometry_explorer import render_geometry_explorer
from visualization.geometry_visualization import GeometryVisualizationError

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_GB1_PDB = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
_CLI = _PROJECT_ROOT / "scripts" / "open_gb1_explorer.py"

_O2T = {"A": "ALA", "G": "GLY", "S": "SER", "V": "VAL", "K": "LYS",
        "T": "THR", "M": "MET", "Y": "TYR", "L": "LEU", "E": "GLU"}


def _residue(aa, seq, ca=None, icode=" ", chain="A"):
    atoms = []
    if ca is not None:
        atoms.append(Atom("CA", "C", " ", ca[0], ca[1], ca[2], 1.0, 0.0, False))
    return Residue(res_id=ResidueId(chain, seq, icode),
                   res_name=_O2T[aa], atoms=atoms)


def _structure(coords, start=10, icodes=None, chain="A"):
    """Single-chain Structure; ``coords[i]`` = (x,y,z) or None. ``start`` makes
    raw PDB numbering differ from the 1-based polymer position."""
    residues = []
    for i, c in enumerate(coords):
        ic = (icodes[i] if icodes else " ")
        residues.append(_residue("A", start + i, ca=c, icode=ic, chain=chain))
    ch = Chain(chain_id=chain, residues=residues)
    return Structure(chains={chain: ch}, source_path="<synthetic>", fmt="pdb")


def _geometry(structure, chain="A", positions=(1,), contact_cutoff=8.0,
              min_separation=1, nbh_cutoff=8.0):
    ch = structure.get_chain(chain)
    dm = compute_ca_distance_matrix(ch)
    cm = compute_ca_contact_map(dm, cutoff=contact_cutoff,
                                min_separation=min_separation)
    nbh = ca_neighborhoods(dm, positions, cutoff=nbh_cutoff,
                           min_separation=min_separation)
    return dm, cm, nbh


def _render(structure, chain="A", positions=(1,), **geo):
    dm, cm, nbh = _geometry(structure, chain=chain, positions=positions, **geo)
    td = tempfile.mkdtemp()
    out = Path(td) / "explorer.html"
    report = render_geometry_explorer(structure, chain, dm, cm, nbh,
                                      target_positions=list(positions),
                                      output_path=out)
    return report, out.read_text(), dm, cm, nbh


def _data_block(html):
    m = re.search(r'<script type="application/json" '
                  r'id="gb1-geometry-data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def _matrix_svg(html):
    return re.search(r'(<svg[^>]*id="gb1-matrix-svg".*?</svg>)', html, re.S).group(1)


# --------------------------------------------------------------------------- #
# A. Geometry data mapping
# --------------------------------------------------------------------------- #


class TestGeometryDataMapping(unittest.TestCase):
    def test_positions_map_to_actual_residue_ids(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        _, _, dm = _render(st, positions=(1, 3))[0:3]
        data = _data_block(_render(st, positions=(1, 3))[1])
        self.assertEqual(data["residues"][0]["rid"], "A/10")
        self.assertEqual(data["residues"][2]["rid"], "A/12")

    def test_non_contiguous_raw_numbering(self):
        # Raw numbers 100, 105, 110 -> polymer positions 1,2,3.
        residues = [_residue("A", 100, ca=(0.0, 0.0, 0.0)),
                    _residue("A", 105, ca=(1.0, 0.0, 0.0)),
                    _residue("A", 110, ca=(2.0, 0.0, 0.0))]
        st = Structure(chains={"A": Chain("A", residues)},
                       source_path="<s>", fmt="pdb")
        data = _data_block(_render(st, positions=(1,))[1])
        self.assertEqual([r["rid"] for r in data["residues"]],
                         ["A/100", "A/105", "A/110"])
        self.assertEqual([r["p"] for r in data["residues"]], [1, 2, 3])

    def test_insertion_codes_survive_serialization(self):
        st = _structure([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                        start=12, icodes=[" ", "A", "B"])
        data = _data_block(_render(st, positions=(1,))[1])
        self.assertEqual(data["residues"][1]["icode"], "A")
        self.assertEqual(data["residues"][1]["rid"], "A/13A")
        self.assertEqual(data["residues"][2]["rid"], "A/14B")

    def test_ij_and_ji_same_unordered_pair(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)])
        data = _data_block(_render(st, positions=(1,))[1])
        self.assertEqual(data["dist"][1][3], data["dist"][3][1])
        self.assertEqual(data["cls"][1][3], data["cls"][3][1])

    def test_diagonal_distance_zero_for_present_ca(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(4)])
        data = _data_block(_render(st, positions=(1,))[1])
        for i in range(4):
            self.assertEqual(data["dist"][i][i], 0.0)


# --------------------------------------------------------------------------- #
# B. Matrix interaction data
# --------------------------------------------------------------------------- #


class TestMatrixInteractionData(unittest.TestCase):
    def test_classification_classes(self):
        # positions: 0,1,2,3 collinear (unit spacing) + one far + one missing.
        coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                  (3.0, 0.0, 0.0), (100.0, 0.0, 0.0), None]
        st = _structure(coords)
        data = _data_block(_render(st, positions=(1,), contact_cutoff=8.0,
                                   min_separation=2)[1])
        cls = data["cls"]
        self.assertEqual(cls[0][1], "excluded")      # |1-2| < 2
        self.assertEqual(cls[0][2], "contact")        # dist 2 <= 8, sep ok
        self.assertEqual(cls[0][4], "noncontact")     # dist 100 > 8
        self.assertEqual(cls[0][5], "missing")        # residue 6 has no CA
        self.assertEqual(cls[5][0], "missing")

    def test_unrounded_distance_supplied(self):
        st = _structure([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                         (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)])
        report, html, dm, cm, nbh = _render(st, positions=(1,))
        data = _data_block(html)
        for i in range(dm.n_positions):
            for j in range(dm.n_positions):
                self.assertEqual(data["dist"][i][j], dm.values[i][j])

    def test_targets_marked(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(6)])
        data = _data_block(_render(st, positions=(2, 4))[1])
        self.assertEqual(data["targets"], [2, 4])

    def test_selection_metadata_has_rid_and_aa(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(4)])
        data = _data_block(_render(st, positions=(1,))[1])
        for r in data["residues"]:
            self.assertIn("rid", r)
            self.assertIn("aa", r)
            self.assertIn("hasCa", r)

    def test_missing_not_turned_into_noncontact(self):
        st = _structure([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), None])
        data = _data_block(_render(st, positions=(1,), min_separation=1)[1])
        self.assertEqual(data["cls"][0][2], "missing")
        self.assertIsNone(data["dist"][0][2])


# --------------------------------------------------------------------------- #
# C. Synchronized 3D data + JS logic wiring
# --------------------------------------------------------------------------- #


class TestSynchronized3DData(unittest.TestCase):
    def test_selected_residue_coordinates(self):
        coords = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)]
        st = _structure(coords, start=10)
        data = _data_block(_render(st, positions=(1,))[1])
        self.assertEqual((data["residues"][1]["x"], data["residues"][1]["y"],
                          data["residues"][1]["z"]), (4.0, 5.0, 6.0))

    def test_missing_ca_has_null_coords_and_flag(self):
        st = _structure([(0.0, 0.0, 0.0), None])
        data = _data_block(_render(st, positions=(1,), min_separation=1)[1])
        self.assertFalse(data["residues"][1]["hasCa"])
        self.assertIsNone(data["residues"][1]["x"])

    def test_js_guards_missing_ca_before_sphere(self):
        # The JS must only draw a sphere when r.hasCa is true.
        html = _render(_structure([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]),
                       positions=(1,))[1]
        self.assertIn("if (r.hasCa)", html)

    def test_js_has_reset_and_base_marker_logic(self):
        html = _render(_structure([(float(i), 0.0, 0.0) for i in range(4)]),
                       positions=(1,))[1]
        self.assertIn("function resetSelection", html)
        self.assertIn("drawBaseMarkers", html)
        self.assertIn("applyBaseStyles", html)

    def test_js_dedup_same_residue_marker(self):
        html = _render(_structure([(float(i), 0.0, 0.0) for i in range(4)]),
                       positions=(1,))[1]
        # The selection loop skips an already-seen position (diagonal pair).
        self.assertIn("if (seen[p])", html)

    def test_target_and_neighbor_positions_present(self):
        # 0 and 2 close (neighbors at sep>=2 with cutoff); target 1.
        st = _structure([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                         (3.0, 0.0, 0.0)])
        data = _data_block(_render(st, positions=(1,), min_separation=2,
                                   nbh_cutoff=8.0)[1])
        self.assertEqual(data["targets"], [1])
        self.assertTrue(len(data["neighborPositions"]) >= 1)
        self.assertNotIn(1, data["neighborPositions"])  # target not a neighbor


# --------------------------------------------------------------------------- #
# D. HTML integration
# --------------------------------------------------------------------------- #


class TestHtmlIntegration(unittest.TestCase):
    def setUp(self):
        self.html = _render(
            _structure([(float(i), 0.0, 0.0) for i in range(6)]),
            positions=(2, 4))[1]

    def test_single_document_both_panels(self):
        self.assertIn('id="gb1-viewer3d"', self.html)
        self.assertIn('id="gb1-matrix-svg"', self.html)
        self.assertIn('id="panel3d"', self.html)
        self.assertIn('id="panel2d"', self.html)

    def test_stable_js_viewer_api(self):
        self.assertIn("window.gb1Explorer", self.html)
        self.assertIn("$3Dmol.createViewer", self.html)

    def test_cells_carry_position_metadata(self):
        self.assertIn('data-i="2"', self.html)
        self.assertIn('data-j="4"', self.html)

    def test_event_handlers_invoke_selection(self):
        self.assertIn('svg.addEventListener("click"', self.html)
        self.assertIn('svg.addEventListener("keydown"', self.html)
        self.assertIn("selectPair(c.i, c.j)", self.html)

    def test_reset_control_wired(self):
        self.assertIn('id="reset-btn"', self.html)
        self.assertIn('getElementById("reset-btn").addEventListener'
                      '("click", resetSelection)', self.html)

    def test_detail_panel_present(self):
        for rid in ("d-pos", "d-rid", "d-aa", "d-dist", "d-cls",
                    "d-excluded", "d-missing"):
            self.assertIn(f'id="{rid}"', self.html)
        self.assertIn("updateDetail", self.html)

    def test_no_unsafe_injection(self):
        self.assertNotIn("innerHTML", self.html)
        # The JSON data block must not contain a raw tag that could break out.
        data_block = re.search(
            r'<script type="application/json" id="gb1-geometry-data">'
            r'(.*?)</script>', self.html, re.S).group(1)
        self.assertNotIn("<", data_block)   # all '<' escaped to \u003c

    def test_deterministic(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(6)])
        a = _render(st, positions=(2, 4))[1]
        b = _render(st, positions=(4, 2, 4))[1]  # reordered + duplicate target
        self.assertEqual(a, b)

    def test_cdn_documented(self):
        self.assertIn("cdn.jsdelivr.net/npm/3dmol@3.0.0", self.html)

    def test_matrix_svg_valid_xml(self):
        root = ET.fromstring(_matrix_svg(self.html))
        self.assertTrue(root.tag.endswith("svg"))


# --------------------------------------------------------------------------- #
# E. GB1 integration
# --------------------------------------------------------------------------- #


class TestGB1Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure = load_structure(_GB1_PDB)
        cls.dm = compute_ca_distance_matrix(cls.structure.get_chain("A"))
        cls.cm = compute_ca_contact_map(cls.dm, cutoff=8.0, min_separation=4)
        cls.nbh = ca_neighborhoods(cls.dm, [39, 40, 41, 54], cutoff=8.0,
                                   min_separation=4)

    def _render(self):
        td = tempfile.mkdtemp()
        out = Path(td) / "gb1_explorer.html"
        report = render_geometry_explorer(
            self.structure, "A", self.dm, self.cm, self.nbh,
            target_positions=[39, 40, 41, 54], output_path=out)
        return report, out.read_text()

    def test_polymer_length(self):
        self.assertEqual(self.dm.n_positions, 56)

    def test_targets_resolve(self):
        report, _ = self._render()
        self.assertEqual(report["target_residue_ids"],
                         ["A/39", "A/40", "A/41", "A/54"])

    def test_contact_count(self):
        self.assertEqual(self.cm.n_contacts, 116)

    def test_neighbor_counts(self):
        counts = {nr.target_position: len(nr.neighbors) for nr in self.nbh}
        self.assertEqual(counts, {39: 6, 40: 6, 41: 4, 54: 10})

    def test_pair_39_54_exact_distance_and_ids(self):
        _, html = self._render()
        data = _data_block(html)
        # 1-based (39,54) -> indices 38, 53.
        self.assertEqual(data["dist"][38][53], self.dm.values[38][53])
        self.assertEqual(data["residues"][38]["rid"], "A/39")
        self.assertEqual(data["residues"][53]["rid"], "A/54")

    def test_html_generated_with_target_and_neighbor_data(self):
        report, html = self._render()
        self.assertTrue(Path(report["output_html"]).exists())
        data = _data_block(html)
        self.assertEqual(data["targets"], [39, 40, 41, 54])
        self.assertTrue(len(data["neighborPositions"]) > 0)


# --------------------------------------------------------------------------- #
# F. CLI integration
# --------------------------------------------------------------------------- #


class TestCLI(unittest.TestCase):
    def _run(self, args, cwd=None):
        return subprocess.run(
            [sys.executable, str(_CLI), *args],
            cwd=str(_PROJECT_ROOT), capture_output=True, text=True)

    def test_default_exit_zero_creates_html(self):
        with tempfile.TemporaryDirectory() as td:
            r = self._run(["--out-dir", td])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(td) / "gb1_explorer.html").exists())
            self.assertIn("A/39", r.stdout)

    def test_custom_out_dir(self):
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "nested" / "explorer"
            r = self._run(["--out-dir", str(sub)])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((sub / "gb1_explorer.html").exists())

    def _expect_fail_no_output(self, args):
        base = tempfile.mkdtemp()
        out_dir = Path(base) / "should_not_exist"
        r = self._run(["--out-dir", str(out_dir), *args])
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue(r.stderr.strip())
        self.assertFalse(out_dir.exists())
        self.assertEqual(list(Path(base).rglob("*")), [])

    def test_invalid_chain(self):
        self._expect_fail_no_output(["--chain", "Z"])

    def test_invalid_target(self):
        self._expect_fail_no_output(["--positions", "9999"])

    def test_invalid_contact_cutoff(self):
        self._expect_fail_no_output(["--contact-cutoff", "0"])

    def test_invalid_neighborhood_cutoff(self):
        self._expect_fail_no_output(["--neighborhood-cutoff", "-1"])

    def test_invalid_min_separation(self):
        self._expect_fail_no_output(["--min-separation", "0"])


# --------------------------------------------------------------------------- #
# G. Single-calculation regression
# --------------------------------------------------------------------------- #


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("open_gb1_explorer_mod", _CLI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSingleCalculation(unittest.TestCase):
    def test_cli_computes_each_geometry_once(self):
        mod = _load_cli_module()
        counts = {"dm": 0, "cm": 0, "nbh": 0}
        o_dm = mod.compute_ca_distance_matrix
        o_cm = mod.compute_ca_contact_map
        o_nbh = mod.ca_neighborhoods

        def wdm(*a, **k):
            counts["dm"] += 1
            return o_dm(*a, **k)

        def wcm(*a, **k):
            counts["cm"] += 1
            return o_cm(*a, **k)

        def wnbh(*a, **k):
            counts["nbh"] += 1
            return o_nbh(*a, **k)

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mod, "compute_ca_distance_matrix", wdm), \
                mock.patch.object(mod, "compute_ca_contact_map", wcm), \
                mock.patch.object(mod, "ca_neighborhoods", wnbh), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = mod.main(["--out-dir", td])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(td) / "gb1_explorer.html").exists())
        self.assertEqual(counts, {"dm": 1, "cm": 1, "nbh": 1})

    def test_render_does_not_recompute_geometry(self):
        # Precompute, then forbid any engine recomputation during rendering.
        st = load_structure(_GB1_PDB)
        dm = compute_ca_distance_matrix(st.get_chain("A"))
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        nbh = ca_neighborhoods(dm, [39, 40, 41, 54], cutoff=8.0,
                               min_separation=4)

        def boom(*a, **k):
            raise AssertionError("geometry recomputed during rendering")

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(sg, "compute_ca_distance_matrix", boom), \
                mock.patch.object(sg, "compute_ca_contact_map", boom), \
                mock.patch.object(sg, "ca_neighborhoods", boom):
            report = render_geometry_explorer(
                st, "A", dm, cm, nbh, target_positions=[39, 40, 41, 54],
                output_path=Path(td) / "e.html")
        self.assertEqual(report["n_contacts"], 116)


# --------------------------------------------------------------------------- #
# Validation parity with Phase 4B.1 (not weakened)
# --------------------------------------------------------------------------- #


class TestValidationParity(unittest.TestCase):
    def _geo(self, n=5):
        st = _structure([(float(i), 0.0, 0.0) for i in range(n)])
        return st, _geometry(st, positions=(1,), min_separation=2)

    def test_bad_cell_rejected_no_file(self):
        st, (dm, cm, nbh) = self._geo()
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=[1], output_path=out,
                                     cell=0)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    def test_out_of_range_target_rejected(self):
        st, (dm, cm, nbh) = self._geo()
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=[1],
                                     output_path=Path(tempfile.mkdtemp()) / "e",
                                     tick_interval=0)


if __name__ == "__main__":
    unittest.main()
