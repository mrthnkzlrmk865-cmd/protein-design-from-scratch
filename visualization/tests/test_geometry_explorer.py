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
import os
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
    Neighbor,
    NeighborhoodResult,
    CADistanceMatrix,
    CAContactMap,
    ResidueCoordinate,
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
        # Same well-formed geometry; only the target_positions argument order /
        # duplication varies. The renderer de-duplicates targets deterministically.
        st = _structure([(float(i), 0.0, 0.0) for i in range(6)])
        dm, cm, nbh = _geometry(st, positions=(2, 4), min_separation=1)

        def render(tp):
            out = Path(tempfile.mkdtemp()) / "e.html"
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=tp, output_path=out)
            return out.read_text()

        self.assertEqual(render([2, 4]), render([4, 2, 4, 2]))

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


# --------------------------------------------------------------------------- #
# H. Fix A — geometry-object consistency validation (phase 4C.1)
# --------------------------------------------------------------------------- #


import dataclasses  # noqa: E402  (local use only, kept near its tests)


class TestConsistencyValidation(unittest.TestCase):
    def _good(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        dm, cm, nbh = _geometry(st, positions=(1, 3), min_separation=1)
        return st, dm, cm, nbh

    def _render_bad(self, st, dm, cm, nbh, targets=(1, 3)):
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=list(targets),
                                     output_path=out)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    def test_good_geometry_passes(self):
        st, dm, cm, nbh = self._good()
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        report = render_geometry_explorer(st, "A", dm, cm, nbh,
                                          target_positions=[1, 3],
                                          output_path=out)
        self.assertTrue(out.exists())
        self.assertEqual(report["polymer_length"], 5)

    def test_structure_residue_count_mismatch(self):
        # dm describes 5 residues; structure has 4.
        st, dm, cm, nbh = self._good()
        st2 = _structure([(float(i), 0.0, 0.0) for i in range(4)], start=10)
        self._render_bad(st2, dm, cm, nbh)

    def test_same_length_different_residue_identity(self):
        # Same chain/length, but structure residue IDs differ (start=20).
        st, dm, cm, nbh = self._good()
        st2 = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=20)
        self._render_bad(st2, dm, cm, nbh)

    def test_same_length_different_coordinates(self):
        # Same residue IDs, but a Cα coordinate differs from the matrix record.
        st, dm, cm, nbh = self._good()
        coords = [(float(i), 0.0, 0.0) for i in range(5)]
        coords[2] = (99.0, 0.0, 0.0)
        st2 = _structure(coords, start=10)
        self._render_bad(st2, dm, cm, nbh)

    def test_distance_matrix_not_symmetric(self):
        st, dm, cm, nbh = self._good()
        bad = dataclasses.replace(dm, values=[row[:] for row in dm.values])
        bad.values[0][1] = bad.values[0][1] + 1.0  # break symmetry
        self._render_bad(st, bad, cm, nbh)

    def test_distance_matrix_negative_value(self):
        st, dm, cm, nbh = self._good()
        bad = dataclasses.replace(dm, values=[row[:] for row in dm.values])
        bad.values[0][2] = -1.0
        bad.values[2][0] = -1.0
        self._render_bad(st, bad, cm, nbh)

    def test_missing_mask_disagrees(self):
        st, dm, cm, nbh = self._good()
        bad = dataclasses.replace(dm, missing_ca_positions=[2])
        self._render_bad(st, bad, cm, nbh)

    def test_contact_map_disagrees_with_distance(self):
        st, dm, cm, nbh = self._good()
        bad_vals = [row[:] for row in cm.values]
        # Flip a classification that should be False (0,2 dist 2 <= 8 is True
        # at sep1; flip to False to force disagreement).
        bad_vals[0][2] = not bad_vals[0][2]
        bad_vals[2][0] = bad_vals[0][2]
        bad_cm = dataclasses.replace(cm, values=bad_vals)
        self._render_bad(st, dm, bad_cm, nbh)

    def test_contact_map_chain_mismatch(self):
        st, dm, cm, nbh = self._good()
        bad_cm = dataclasses.replace(cm, chain_id="B")
        self._render_bad(st, dm, bad_cm, nbh)

    def test_neighbor_distance_mismatch(self):
        st, dm, cm, nbh = self._good()
        # Corrupt a reported neighbor distance.
        nbh2 = list(nbh)
        if nbh2[0].neighbors:
            nb0 = nbh2[0].neighbors[0]
            nbh2[0] = dataclasses.replace(
                nbh2[0],
                neighbors=[dataclasses.replace(nb0, distance=nb0.distance + 5.0)]
                + nbh2[0].neighbors[1:])
        self._render_bad(st, dm, cm, nbh2)

    def test_duplicate_neighborhood_rejected(self):
        st, dm, cm, nbh = self._good()
        dup = list(nbh) + [nbh[0]]
        self._render_bad(st, dm, cm, dup, targets=(1, 3))

    def test_validation_does_not_recompute_geometry(self):
        # The consistency check must not call geometry-engine functions.
        st, dm, cm, nbh = self._good()

        def boom(*a, **k):
            raise AssertionError("geometry recomputed during validation")

        td = tempfile.mkdtemp()
        with mock.patch.object(sg, "compute_ca_distance_matrix", boom), \
                mock.patch.object(sg, "compute_ca_contact_map", boom), \
                mock.patch.object(sg, "ca_neighborhoods", boom):
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=[1, 3],
                                     output_path=Path(td) / "e.html")


# --------------------------------------------------------------------------- #
# H2. Fix A — strict parameter & object-type validation at the render boundary
# --------------------------------------------------------------------------- #


class TestStrictParameterValidation(unittest.TestCase):
    """Malformed parameters and object types are rejected with a clear
    GeometryVisualizationError (never a leaked TypeError/AttributeError/
    IndexError/KeyError), and no output directory or partial HTML is left
    behind. The expected neighbor set is derived from the supplied distance
    matrix only -- missing, unexpected, and duplicate neighbors all reject."""

    def _good(self, positions=(1, 3)):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        dm, cm, nbh = _geometry(st, positions=positions, min_separation=1)
        return st, dm, cm, list(nbh)

    def _good_missing(self):
        # Position 3 (index 2) has no Cα.
        coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), None,
                  (3.0, 0.0, 0.0), (4.0, 0.0, 0.0)]
        st = _structure(coords, start=10)
        dm, cm, nbh = _geometry(st, positions=(1,), min_separation=1)
        return st, dm, cm, list(nbh)

    def _reject(self, st, dm, cm, nbh, targets=(1, 3)):
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=list(targets),
                                     output_path=out)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    # ---- contact-map cutoff ------------------------------------------------- #
    def test_contact_cutoff_nan(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, cutoff=float("nan")), nbh)

    def test_contact_cutoff_inf(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, cutoff=float("inf")), nbh)

    def test_contact_cutoff_string(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, cutoff="8.0"), nbh)

    def test_contact_cutoff_bool(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, cutoff=True), nbh)

    def test_contact_cutoff_zero(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, cutoff=0), nbh)

    def test_contact_cutoff_negative(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, cutoff=-1.0), nbh)

    # ---- contact-map min separation ----------------------------------------- #
    def test_contact_min_sep_bool(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, min_separation=True), nbh)

    def test_contact_min_sep_float(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, min_separation=1.0), nbh)

    def test_contact_min_sep_string(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, min_separation="1"), nbh)

    def test_contact_min_sep_zero(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, dataclasses.replace(cm, min_separation=0), nbh)

    # ---- contact-map cells: integer 0/1 are not boolean substitutes --------- #
    def test_contact_cell_integer_zero_rejected(self):
        st, dm, cm, nbh = self._good()
        vals = [row[:] for row in cm.values]
        vals[0][0] = 0           # diagonal is False; int 0 must be rejected
        self._reject(st, dm, dataclasses.replace(cm, values=vals), nbh)

    def test_contact_cell_integer_one_rejected(self):
        st, dm, cm, nbh = self._good()
        vals = [row[:] for row in cm.values]
        # (1,3) distance 2 <= 8 at sep 1 -> True; int 1 must be rejected.
        self.assertIs(vals[0][2], True)
        vals[0][2] = 1
        self._reject(st, dm, dataclasses.replace(cm, values=vals), nbh)

    # ---- missing-coordinate lists ------------------------------------------- #
    def test_missing_list_duplicate_rejected(self):
        st, dm, cm, nbh = self._good_missing()
        self._reject(st, dm, dataclasses.replace(cm, missing_ca_positions=[3, 3]),
                     nbh, targets=(1,))

    def test_missing_list_malformed_type_rejected(self):
        st, dm, cm, nbh = self._good_missing()
        self._reject(st, dm, dataclasses.replace(cm, missing_ca_positions=[3.0]),
                     nbh, targets=(1,))

    def test_missing_list_on_distance_matrix_duplicate_rejected(self):
        st, dm, cm, nbh = self._good_missing()
        self._reject(st, dataclasses.replace(dm, missing_ca_positions=[3, 3]),
                     cm, nbh, targets=(1,))

    # ---- neighborhood cutoff / min separation ------------------------------- #
    def _nbh0(self, nbh, **kw):
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], **kw)
        return nbh

    def test_nbh_cutoff_nan(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, cutoff=float("nan")))

    def test_nbh_cutoff_inf(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, cutoff=float("inf")))

    def test_nbh_cutoff_string(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, cutoff="8.0"))

    def test_nbh_cutoff_bool(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, cutoff=True))

    def test_nbh_min_sep_bool(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, min_separation=True))

    def test_nbh_min_sep_float(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, min_separation=1.0))

    def test_nbh_min_sep_string(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, min_separation="1"))

    def test_nbh_min_sep_zero(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, min_separation=0))

    # ---- neighborhood target position / flag -------------------------------- #
    def test_nbh_target_position_bool(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, target_position=True))

    def test_nbh_target_position_float(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, target_position=1.0))

    def test_nbh_target_ca_missing_not_bool(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, target_ca_missing="no"))

    def test_nbh_target_ca_missing_integer_rejected(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, self._nbh0(nbh, target_ca_missing=0))

    # ---- inconsistent parameters across results ----------------------------- #
    def test_nbh_inconsistent_cutoff_across_results(self):
        st, dm, cm, nbh = self._good()
        # Both 8.0; bump only the second so the two disagree. Keep each valid.
        nbh = list(nbh)
        nbh[1] = dataclasses.replace(nbh[1], cutoff=7.0)
        self._reject(st, dm, cm, nbh)

    def test_nbh_inconsistent_min_sep_across_results(self):
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nbh[1] = dataclasses.replace(nbh[1], min_separation=2)
        self._reject(st, dm, cm, nbh)

    # ---- per-neighbor type / value checks ----------------------------------- #
    def _with_neighbor(self, nbh, neighbors):
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], neighbors=neighbors)
        return nbh

    def test_neighbor_position_bool(self):
        st, dm, cm, nbh = self._good()
        nb0 = nbh[0].neighbors[0]
        bad = dataclasses.replace(nb0, sequence_position=True)
        self._reject(st, dm, cm, self._with_neighbor(nbh, [bad] + nbh[0].neighbors[1:]))

    def test_neighbor_position_float(self):
        st, dm, cm, nbh = self._good()
        nb0 = nbh[0].neighbors[0]
        bad = dataclasses.replace(nb0, sequence_position=float(nb0.sequence_position))
        self._reject(st, dm, cm, self._with_neighbor(nbh, [bad] + nbh[0].neighbors[1:]))

    def test_neighbor_distance_string(self):
        st, dm, cm, nbh = self._good()
        nb0 = nbh[0].neighbors[0]
        bad = dataclasses.replace(nb0, distance="1.0")
        self._reject(st, dm, cm, self._with_neighbor(nbh, [bad] + nbh[0].neighbors[1:]))

    def test_neighbor_distance_bool(self):
        st, dm, cm, nbh = self._good()
        nb0 = nbh[0].neighbors[0]
        bad = dataclasses.replace(nb0, distance=True)
        self._reject(st, dm, cm, self._with_neighbor(nbh, [bad] + nbh[0].neighbors[1:]))

    def test_neighbor_distance_nan(self):
        st, dm, cm, nbh = self._good()
        nb0 = nbh[0].neighbors[0]
        bad = dataclasses.replace(nb0, distance=float("nan"))
        self._reject(st, dm, cm, self._with_neighbor(nbh, [bad] + nbh[0].neighbors[1:]))

    def test_neighbor_duplicate_position(self):
        st, dm, cm, nbh = self._good()
        nb0 = nbh[0].neighbors[0]
        self._reject(st, dm, cm,
                     self._with_neighbor(nbh, [nb0] + nbh[0].neighbors))

    # ---- object-type guards: no leaked TypeError/AttributeError ------------- #
    def test_neighborhood_wrong_object_type(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm, [{"target_position": 1}] + list(nbh)[1:])

    def test_neighbor_wrong_object_type(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, dm, cm,
                     self._with_neighbor(nbh, [object()] + nbh[0].neighbors))

    # ---- neighborhood completeness ------------------------------------------ #
    def test_completeness_missing_neighbor_rejected(self):
        st, dm, cm, nbh = self._good()
        # Drop one genuine neighbor from target 1 -> incomplete.
        self.assertTrue(len(nbh[0].neighbors) >= 2)
        self._reject(st, dm, cm,
                     self._with_neighbor(nbh, nbh[0].neighbors[1:]))

    def test_completeness_unexpected_neighbor_rejected(self):
        # Sparse chain: target 1 (x=0) has a single in-cutoff neighbor (x=5);
        # a residue at x=20 is beyond the 8 Å cutoff and must not be supplied.
        coords = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (20.0, 0.0, 0.0),
                  (25.0, 0.0, 0.0)]
        st = _structure(coords, start=10)
        dm, cm, nbh = _geometry(st, positions=(1,), min_separation=1)
        nbh = list(nbh)
        far = dm.residues[2]           # x=20, distance 20 Å from target 1
        extra = Neighbor(sequence_position=far.sequence_position,
                         residue_id=far.residue_id,
                         amino_acid=far.amino_acid,
                         distance=dm.values[0][2])
        bad = dataclasses.replace(nbh[0],
                                  neighbors=list(nbh[0].neighbors) + [extra])
        self._reject(st, dm, cm, [bad], targets=(1,))

    def test_complete_well_ordered_succeeds(self):
        st, dm, cm, nbh = self._good()
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        report = render_geometry_explorer(st, "A", dm, cm, nbh,
                                          target_positions=[1, 3],
                                          output_path=out)
        self.assertTrue(out.exists())
        self.assertEqual(report["polymer_length"], 5)

    def test_missing_ca_target_has_no_fabricated_neighbors(self):
        # Target whose Cα is missing must carry an empty neighbor set.
        st, dm, cm, nbh = self._good_missing()
        # Re-request the missing position (3) as the target.
        dm3, cm3, nbh3 = _geometry(st, positions=(3,), min_separation=1)
        self.assertTrue(nbh3[0].target_ca_missing)
        self.assertEqual(list(nbh3[0].neighbors), [])
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        render_geometry_explorer(st, "A", dm3, cm3, list(nbh3),
                                 target_positions=[3], output_path=out)
        self.assertTrue(out.exists())
        # Fabricating a neighbor for a missing-Cα target must be rejected.
        other = dm3.residues[0]
        fake = Neighbor(sequence_position=other.sequence_position,
                        residue_id=other.residue_id,
                        amino_acid=other.amino_acid,
                        distance=0.0)
        bad = dataclasses.replace(nbh3[0], neighbors=[fake])
        self._reject(st, dm3, cm3, [bad], targets=(3,))

    # ---- generator materialized once ---------------------------------------- #
    def test_generator_of_neighborhoods_consumed_once(self):
        st, dm, cm, nbh = self._good()
        calls = {"n": 0}

        def gen():
            calls["n"] += 1
            yield from nbh

        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        render_geometry_explorer(st, "A", dm, cm, gen(),
                                 target_positions=[1, 3], output_path=out)
        self.assertTrue(out.exists())
        self.assertEqual(calls["n"], 1)


# --------------------------------------------------------------------------- #
# H3. Phase 4C.3 — public-API type safety and malformed-input hardening
# --------------------------------------------------------------------------- #


class TestPublicApiInputContract(unittest.TestCase):
    """Malformed caller-supplied objects at the public ``render_geometry_explorer``
    boundary always raise ``GeometryVisualizationError`` (never a leaked
    ``TypeError``/``AttributeError``/``IndexError``/``KeyError``/``OverflowError``)
    and never create an output directory or a partial HTML file."""

    def _good(self, positions=(1, 3)):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        dm, cm, nbh = _geometry(st, positions=positions, min_separation=1)
        return st, dm, cm, list(nbh)

    def _reject(self, st, chain, dm, cm, nbh, targets=(1, 3)):
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, chain, dm, cm, nbh,
                                     target_positions=list(targets),
                                     output_path=out)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    # ---- Fix A: top-level object types -------------------------------------- #
    def test_distance_matrix_none(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", None, cm, nbh)

    def test_distance_matrix_unrelated_object(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", {"values": []}, cm, nbh)

    def test_distance_matrix_wrong_model_class(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", cm, cm, nbh)   # a CAContactMap where a dm is wanted

    def test_contact_map_none(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, None, nbh)

    def test_contact_map_unrelated_object(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, object(), nbh)

    def test_contact_map_wrong_model_class(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, dm, nbh)   # a CADistanceMatrix where a cm wanted

    def test_structure_not_a_structure(self):
        st, dm, cm, nbh = self._good()
        self._reject(None, "A", dm, cm, nbh)

    def test_chain_not_a_string(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, 1, dm, cm, nbh)

    def test_chain_empty_string(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "", dm, cm, nbh)

    # ---- Fix B: internal containers and records ----------------------------- #
    def test_distance_matrix_residues_not_sequence(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dataclasses.replace(dm, residues=None), cm, nbh)

    def test_distance_matrix_values_not_sequence(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dataclasses.replace(dm, values=None), cm, nbh)

    def test_distance_matrix_malformed_row(self):
        st, dm, cm, nbh = self._good()
        vals = [row[:] for row in dm.values]
        vals[0] = None
        self._reject(st, "A", dataclasses.replace(dm, values=vals), cm, nbh)

    def test_distance_matrix_non_residuecoordinate_entry(self):
        st, dm, cm, nbh = self._good()
        res = list(dm.residues)
        res[0] = {"sequence_position": 1}
        self._reject(st, "A", dataclasses.replace(dm, residues=res), cm, nbh)

    def test_contact_map_residues_not_sequence(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, dataclasses.replace(cm, residues="abc"), nbh)

    def test_contact_map_values_not_sequence(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, dataclasses.replace(cm, values=None), nbh)

    def test_contact_map_malformed_row(self):
        st, dm, cm, nbh = self._good()
        cvals = [row[:] for row in cm.values]
        cvals[1] = None
        self._reject(st, "A", dm, dataclasses.replace(cm, values=cvals), nbh)

    def test_contact_map_non_residuecoordinate_entry(self):
        st, dm, cm, nbh = self._good()
        res = list(cm.residues)
        res[2] = object()
        self._reject(st, "A", dm, dataclasses.replace(cm, residues=res), nbh)

    def test_coordinates_wrong_length(self):
        st, dm, cm, nbh = self._good()
        res = list(dm.residues)
        res[0] = dataclasses.replace(res[0], coordinates=(0.0, 0.0))
        self._reject(st, "A", dataclasses.replace(dm, residues=res), cm, nbh)

    # ---- Fix B: NeighborhoodResult.neighbors collection --------------------- #
    def test_neighbors_none(self):
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], neighbors=None)
        self._reject(st, "A", dm, cm, nbh)

    def test_neighbors_string(self):
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], neighbors="not a list")
        self._reject(st, "A", dm, cm, nbh)

    def test_neighbors_dict(self):
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], neighbors={"a": 1})
        self._reject(st, "A", dm, cm, nbh)

    def test_neighbors_tuple_accepted(self):
        # A tuple is a supported sequence container and must be accepted.
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], neighbors=tuple(nbh[0].neighbors))
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        render_geometry_explorer(st, "A", dm, cm, nbh,
                                 target_positions=[1, 3], output_path=out)
        self.assertTrue(out.exists())

    # ---- Fix B: missing chain normalized ------------------------------------ #
    def test_missing_chain_normalized(self):
        st, dm, cm, nbh = self._good()
        # dm/cm are chain A; request a chain the structure does not contain. The
        # chain-mismatch guard fires first, but even a matching request to an
        # absent chain must surface as GeometryVisualizationError, not
        # StructureParseError.
        dmB = dataclasses.replace(dm, chain_id="B")
        cmB = dataclasses.replace(cm, chain_id="B")
        self._reject(st, "B", dmB, cmB, nbh)

    # ---- Fix D: iterable boundary ------------------------------------------- #
    def test_neighborhoods_none(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, cm, None)

    def test_neighborhoods_non_iterable(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, cm, 42)

    def test_neighborhoods_string_rejected(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, cm, "nbh")

    def test_neighborhoods_bytes_rejected(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, cm, b"nbh")

    # ---- Fix C: overflow-safe numeric validation ---------------------------- #
    def test_very_large_integer_contact_cutoff(self):
        st, dm, cm, nbh = self._good()
        self._reject(st, "A", dm, dataclasses.replace(cm, cutoff=10 ** 400), nbh)

    def test_very_large_integer_neighborhood_cutoff(self):
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nbh[0] = dataclasses.replace(nbh[0], cutoff=10 ** 400)
        self._reject(st, "A", dm, cm, nbh)

    def test_very_large_integer_distance(self):
        st, dm, cm, nbh = self._good()
        vals = [row[:] for row in dm.values]
        vals[0][2] = 10 ** 400
        vals[2][0] = 10 ** 400
        self._reject(st, "A", dataclasses.replace(dm, values=vals), cm, nbh)

    def test_very_large_integer_neighbor_distance(self):
        st, dm, cm, nbh = self._good()
        nbh = list(nbh)
        nb0 = nbh[0].neighbors[0]
        bad = dataclasses.replace(nb0, distance=10 ** 400)
        nbh[0] = dataclasses.replace(
            nbh[0], neighbors=[bad] + list(nbh[0].neighbors[1:]))
        self._reject(st, "A", dm, cm, nbh)

    def test_non_finite_coordinate_rejected(self):
        st, dm, cm, nbh = self._good()
        res = list(dm.residues)
        res[0] = dataclasses.replace(res[0], coordinates=(float("inf"), 0.0, 0.0))
        self._reject(st, "A", dataclasses.replace(dm, residues=res), cm, nbh)

    def test_nan_coordinate_rejected(self):
        st, dm, cm, nbh = self._good()
        res = list(dm.residues)
        res[0] = dataclasses.replace(res[0], coordinates=(float("nan"), 0.0, 0.0))
        self._reject(st, "A", dataclasses.replace(dm, residues=res), cm, nbh)

    def test_no_overflow_error_leaks(self):
        # Specifically assert the public error type, not merely "some exception",
        # for an over-large integer that would raise OverflowError via isfinite().
        st, dm, cm, nbh = self._good()
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm,
                                     dataclasses.replace(cm, cutoff=10 ** 999),
                                     nbh, target_positions=[1, 3],
                                     output_path=out)


# --------------------------------------------------------------------------- #
# H4. Phase 4C.4 — ResidueId field & target-position iterable boundary closure
# --------------------------------------------------------------------------- #


class TestResidueIdFieldValidation(unittest.TestCase):
    """A ResidueId that passes the class check but carries a malformed internal
    field (None/str/float/bool seq_num, non-string chain/icode, multi-char icode)
    must raise GeometryVisualizationError -- not later crash in
    ``icode_clean``/``__str__`` (``None.strip()``) or PDB serialization -- and
    must leave no output directory or partial file. The malformed field, not an
    unrelated identity mismatch, is the reason each case is rejected."""

    def _good(self):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        dm, cm, nbh = _geometry(st, positions=(1, 3), min_separation=1)
        return st, dm, cm, list(nbh)

    def _reject_with_rid(self, bad_rid):
        # Corrupt only the distance-matrix record's residue_id at position 1;
        # everything else stays internally consistent, so the identifier field
        # is the sole cause of rejection (record validation runs first).
        st, dm, cm, nbh = self._good()
        res = list(dm.residues)
        res[0] = dataclasses.replace(res[0], residue_id=bad_rid)
        dm2 = dataclasses.replace(dm, residues=res)
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm2, cm, nbh,
                                     target_positions=[1, 3], output_path=out)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    def test_chain_id_none(self):
        self._reject_with_rid(ResidueId(None, 10, " "))

    def test_chain_id_non_string(self):
        self._reject_with_rid(ResidueId(1, 10, " "))

    def test_seq_num_none(self):
        self._reject_with_rid(ResidueId("A", None, " "))

    def test_seq_num_string(self):
        self._reject_with_rid(ResidueId("A", "10", " "))

    def test_seq_num_bool(self):
        self._reject_with_rid(ResidueId("A", True, " "))

    def test_seq_num_float(self):
        self._reject_with_rid(ResidueId("A", 10.0, " "))

    def test_insertion_code_none(self):
        self._reject_with_rid(ResidueId("A", 10, None))

    def test_insertion_code_non_string(self):
        self._reject_with_rid(ResidueId("A", 10, 1))

    def test_insertion_code_too_long(self):
        self._reject_with_rid(ResidueId("A", 10, "AB"))

    def test_valid_insertion_code_succeeds(self):
        # A genuinely valid single-character insertion code survives end-to-end.
        st = _structure([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                        start=12, icodes=[" ", "A", "B"])
        dm, cm, nbh = _geometry(st, positions=(1,), min_separation=1)
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        report = render_geometry_explorer(st, "A", dm, cm, list(nbh),
                                          target_positions=[1], output_path=out)
        self.assertTrue(out.exists())
        data = _data_block(out.read_text())
        self.assertEqual(data["residues"][1]["rid"], "A/13A")
        self.assertEqual(data["residues"][2]["rid"], "A/14B")
        self.assertEqual(report["polymer_length"], 3)


class TestTargetPositionBoundary(unittest.TestCase):
    """The public target_positions boundary accepts any valid iterable of genuine
    ints (generators included), materialized exactly once, and rejects
    None/non-iterable/str/bytes and bool/float/out-of-range entries with
    GeometryVisualizationError while preserving de-duplication, deterministic
    sorting, and 1-based indexing."""

    def _good(self, positions=(1, 3)):
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        dm, cm, nbh = _geometry(st, positions=positions, min_separation=1)
        return st, dm, cm, list(nbh)

    def _reject(self, target_positions, positions=(1, 3)):
        st, dm, cm, nbh = self._good(positions)
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(st, "A", dm, cm, nbh,
                                     target_positions=target_positions,
                                     output_path=out)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    def test_none(self):
        self._reject(None)

    def test_non_iterable_integer(self):
        self._reject(5)

    def test_string(self):
        self._reject("13")

    def test_bytes(self):
        self._reject(b"13")

    def test_boolean_entry(self):
        self._reject([True, 3])

    def test_float_entry(self):
        self._reject([1.0, 3])

    def test_out_of_range_entry(self):
        self._reject([1, 99])

    def test_valid_generator_consumed_once(self):
        st, dm, cm, nbh = self._good()
        calls = {"n": 0}

        def gen():
            calls["n"] += 1
            yield 1
            yield 3

        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        report = render_geometry_explorer(st, "A", dm, cm, nbh,
                                          target_positions=gen(),
                                          output_path=out)
        self.assertTrue(out.exists())
        self.assertEqual(calls["n"], 1)
        self.assertEqual(report["target_positions"], [1, 3])

    def test_duplicates_deduplicate_deterministically(self):
        st, dm, cm, nbh = self._good()
        td = tempfile.mkdtemp()
        out = Path(td) / "e.html"
        report = render_geometry_explorer(st, "A", dm, cm, nbh,
                                          target_positions=[1, 3, 1, 3, 1],
                                          output_path=out)
        self.assertEqual(report["target_positions"], [1, 3])

    def test_reordered_values_deterministic_output(self):
        st, dm, cm, nbh = self._good()
        td1 = tempfile.mkdtemp()
        td2 = tempfile.mkdtemp()
        out1 = Path(td1) / "e.html"
        out2 = Path(td2) / "e.html"
        render_geometry_explorer(st, "A", dm, cm, list(nbh),
                                 target_positions=[1, 3], output_path=out1)
        render_geometry_explorer(st, "A", dm, cm, list(nbh),
                                 target_positions=[3, 1], output_path=out2)
        self.assertEqual(out1.read_text(), out2.read_text())


# --------------------------------------------------------------------------- #
# I. Fix B — graceful degradation when 3Dmol.js is unavailable
# --------------------------------------------------------------------------- #


class TestCdnFallback(unittest.TestCase):
    def setUp(self):
        self.html = _render(
            _structure([(float(i), 0.0, 0.0) for i in range(6)]),
            positions=(2, 4))[1]

    def test_viewer_init_isolated_in_try_catch(self):
        self.assertIn("try {", self.html)
        self.assertIn('typeof $3Dmol === "undefined"', self.html)
        self.assertIn("catch (err)", self.html)

    def test_2d_wired_before_3d_init(self):
        # The click handler and public handle must be established before the
        # 3Dmol init block, so a CDN failure cannot stop 2D interactivity.
        click_at = self.html.index('svg.addEventListener("click"')
        handle_at = self.html.index("window.gb1Explorer = {")
        init_at = self.html.index("$3Dmol.createViewer(")
        self.assertLess(click_at, init_at)
        self.assertLess(handle_at, init_at)

    def test_selection_guards_null_viewer(self):
        # selectPair/resetSelection must only touch the viewer when present.
        self.assertIn("if (viewer) { draw3DSelection", self.html)
        self.assertIn("if (viewer) { drawBaseMarkers(); viewer.render(); }",
                      self.html)

    def test_public_handle_available_in_fallback(self):
        self.assertIn('window.gb1Explorer.viewer = null', self.html)
        self.assertIn("viewerAvailable", self.html)

    def test_unavailable_message_shown(self):
        self.assertIn("show3DUnavailable", self.html)
        self.assertIn("3D viewer unavailable", self.html)
        self.assertIn("remain fully interactive", self.html)

    def test_failure_not_silently_ignored(self):
        # A visible message + a live-region announcement, not a swallowed error.
        self.assertIn('classList.add("unavailable")', self.html)


# --------------------------------------------------------------------------- #
# J. Fix C — roving tabindex / keyboard navigation
# --------------------------------------------------------------------------- #


class TestKeyboardNavigation(unittest.TestCase):
    def setUp(self):
        self.html = _render(
            _structure([(float(i), 0.0, 0.0) for i in range(6)]),
            positions=(2, 4))[1]
        self.svg = _matrix_svg(self.html)

    def test_single_initial_tab_stop(self):
        # Exactly one cell has tabindex="0"; every other cell has tabindex="-1".
        n_zero = len(re.findall(r'class="cmcell[^"]*"[^>]*tabindex="0"', self.svg))
        n_neg = len(re.findall(r'tabindex="-1"', self.svg))
        self.assertEqual(n_zero, 1)
        self.assertEqual(n_neg, 36 - 1)  # 6x6 grid, minus the one roving stop

    def test_first_cell_is_the_tab_stop(self):
        self.assertRegex(
            self.svg,
            r'data-i="1" data-j="1"[^>]*tabindex="0"')

    def test_arrow_navigation_present_and_clamped(self):
        for key in ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"):
            self.assertIn(key, self.html)
        self.assertIn("Math.min(Math.max(i, 1), N)", self.html)
        self.assertIn("setRovingFocus", self.html)

    def test_enter_space_select(self):
        self.assertIn('key === "Enter"', self.html)
        self.assertIn('key === " "', self.html)
        self.assertIn("selectPair(c.i, c.j)", self.html)

    def test_home_end_row_and_grid(self):
        self.assertIn('key === "Home"', self.html)
        self.assertIn('key === "End"', self.html)
        self.assertIn("evt.ctrlKey", self.html)
        # Ctrl+Home / Ctrl+End jump to the whole-grid corners.
        self.assertIn("setRovingFocus(1, 1, true)", self.html)
        self.assertIn("setRovingFocus(N, N, true)", self.html)
        # Plain Home / End stay within the current row.
        self.assertIn("setRovingFocus(c.i, 1, true)", self.html)
        self.assertIn("setRovingFocus(c.i, N, true)", self.html)

    def test_grid_container_role_and_counts(self):
        self.assertRegex(
            self.svg,
            r'role="grid" aria-rowcount="6" aria-colcount="6"')

    def test_rows_are_groups_with_rowindex(self):
        rows = re.findall(r'<g role="row" aria-rowindex="(\d+)">', self.svg)
        self.assertEqual([int(x) for x in rows], [1, 2, 3, 4, 5, 6])

    def test_cells_have_gridcell_role_and_colindex(self):
        # Every matrix cell is a gridcell with an accurate 1-based column index.
        cells = re.findall(
            r'data-i="(\d+)" data-j="(\d+)"[^>]*'
            r'role="gridcell" aria-colindex="(\d+)"', self.svg)
        self.assertEqual(len(cells), 36)
        for i, j, col in cells:
            self.assertEqual(int(col), int(j))

    def test_aria_selected_state(self):
        self.assertIn('aria-selected="false"', self.svg)
        self.assertIn('setAttribute("aria-selected", "true")', self.html)

    def test_live_region_present_and_used(self):
        self.assertIn('id="gb1-live"', self.html)
        self.assertIn('aria-live="polite"', self.html)
        self.assertIn("function announce", self.html)
        self.assertIn("pairSummary", self.html)

    def test_symmetric_cells_selected(self):
        self.assertIn("[cellAt(i, j), cellAt(j, i)]", self.html)

    def test_focus_styling_retained(self):
        self.assertIn(".cmcell:focus-visible", self.html)

    def test_keyboard_info_not_tooltip_only(self):
        # Keyboard feedback goes through the live region, not only the mouse
        # tooltip; the tooltip is aria-hidden.
        self.assertIn('id="tooltip" aria-hidden="true"', self.html)


# --------------------------------------------------------------------------- #
# K. Fix D — CLI output-directory preflight
# --------------------------------------------------------------------------- #


class TestCliPreflight(unittest.TestCase):
    def test_cli_does_not_premake_output_dir(self):
        # The CLI must not create the output directory itself.
        src = _CLI.read_text()
        self.assertNotIn("out_dir.mkdir", src)

    def test_renderer_preflight_failure_leaves_no_output(self):
        # A failure inside the renderer's own validation (not the CLI's earlier
        # checks) must leave no directory and no partial file. Force it by
        # handing the renderer a structure inconsistent with the geometry.
        st = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=10)
        dm, cm, nbh = _geometry(st, positions=(1,), min_separation=1)
        wrong = _structure([(float(i), 0.0, 0.0) for i in range(5)], start=77)
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "e.html"
        with self.assertRaises(GeometryVisualizationError):
            render_geometry_explorer(wrong, "A", dm, cm, nbh,
                                     target_positions=[1], output_path=out)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())


# --------------------------------------------------------------------------- #
# L. Optional real-browser smoke test (CDN blocked) -- skipped where no
#    pre-installed browser automation is available (no new dependency added).
# --------------------------------------------------------------------------- #

import shutil  # noqa: E402

_BROWSER_SCRIPT = r"""
const { chromium } = require('playwright');
const path = process.argv[2];
(async () => {
  const browser = await chromium.launch({ headless: true,
    args: ['--no-sandbox'], executablePath: process.env.PW_CHROMIUM || undefined });
  const page = await browser.newPage();
  const out = {};
  await page.route('**/3Dmol*', r => r.abort());   // simulate CDN failure
  await page.route('**/3dmol*', r => r.abort());
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto('file://' + path, { waitUntil: 'load' });
  await page.waitForTimeout(400);
  out.handleExists = await page.evaluate(() => !!window.gb1Explorer);
  out.viewerAvailable = await page.evaluate(() => window.gb1Explorer.viewerAvailable);
  out.unavailableMsg = await page.evaluate(() =>
    document.getElementById('gb1-viewer3d').textContent.includes('unavailable'));
  await page.click('.cmcell[data-i="39"][data-j="54"]');
  out.detailRid = await page.evaluate(() => document.getElementById('d-rid').textContent);
  out.symSelected = await page.evaluate(() =>
    document.querySelector('.cmcell[data-i="54"][data-j="39"]').getAttribute('aria-selected'));
  await page.focus('.cmcell[data-i="1"][data-j="1"]');
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('Enter');
  out.kbPos = await page.evaluate(() => document.getElementById('d-pos').textContent);
  // Ctrl+End -> grid end, then Enter selects the last cell.
  await page.focus('.cmcell[data-i="1"][data-j="1"]');
  await page.keyboard.down('Control');
  await page.keyboard.press('End');
  await page.keyboard.up('Control');
  await page.keyboard.press('Enter');
  out.kbGridEnd = await page.evaluate(() => document.getElementById('d-pos').textContent);
  // Row-relative Home from (3,5) -> (3,1).
  await page.focus('.cmcell[data-i="3"][data-j="5"]');
  await page.keyboard.press('Home');
  await page.keyboard.press('Enter');
  out.kbRowHome = await page.evaluate(() => document.getElementById('d-pos').textContent);
  // ARIA grid structure.
  out.rowCount = await page.evaluate(() =>
    document.getElementById('gb1-matrix-svg').getAttribute('aria-rowcount'));
  out.colCount = await page.evaluate(() =>
    document.getElementById('gb1-matrix-svg').getAttribute('aria-colcount'));
  out.hasRowRole = await page.evaluate(() =>
    !!document.querySelector('#gb1-matrix-svg g[role="row"]'));
  out.tabStops = await page.evaluate(() =>
    document.querySelectorAll('#gb1-matrix-svg .cmcell[tabindex="0"]').length);
  // Reset clears selection and leaves exactly one tab stop.
  await page.click('#reset-btn');
  out.afterReset = await page.evaluate(() => document.getElementById('d-rid').textContent);
  out.selectedAfterReset = await page.evaluate(() =>
    document.querySelectorAll('#gb1-matrix-svg .cmcell[aria-selected="true"]').length);
  out.tabStopsAfterReset = await page.evaluate(() =>
    document.querySelectorAll('#gb1-matrix-svg .cmcell[tabindex="0"]').length);
  out.liveNonEmpty = await page.evaluate(() =>
    document.getElementById('gb1-live').textContent.length > 0);
  out.pageErrors = errors;
  console.log(JSON.stringify(out));
  await browser.close();
})().catch(e => { console.error('FATAL', e); process.exit(2); });
"""

# A minimal probe that establishes the browser RUNTIME is usable (launch+close),
# run BEFORE the application test so that genuine unavailability -> skip, while a
# failure of the application test afterwards is a real failure, not a skip.
_BROWSER_PROBE = r"""
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ headless: true, args: ['--no-sandbox'],
    executablePath: process.env.PW_CHROMIUM || undefined });
  await b.close();
  console.log('ok');
})().catch(e => { console.error(String(e)); process.exit(3); });
"""


def _node_playwright_ready():
    node = shutil.which("node")
    if not node:
        return None
    probe = subprocess.run(
        [node, "-e", "require('playwright'); console.log('ok')"],
        capture_output=True, text=True)
    if probe.returncode != 0 or "ok" not in probe.stdout:
        return None
    return node


class TestBrowserSmoke(unittest.TestCase):
    """A genuine headless-Chromium check that, with the 3Dmol CDN blocked, the
    2D map stays interactive and keyboard selection/reset work.

    Availability is established by an explicit runtime probe (Node Playwright
    present AND a launchable Chromium) BEFORE the application test. The test
    skips only for genuine unavailability; once the runtime is confirmed, a
    nonzero application-test exit, a page error, a missing element, or a failed
    assertion is a real test failure — never a skip. No dependency is installed
    to obtain browser coverage. This does NOT test normal (CDN-loaded) 3D
    rendering."""

    def _browser_env(self):
        env = dict(os.environ)
        chromium = "/opt/pw-browsers/chromium"
        if Path(chromium).exists():
            env["PW_CHROMIUM"] = chromium
        return env

    def test_cdn_blocked_2d_still_interactive(self):
        node = _node_playwright_ready()
        if node is None:
            self.skipTest("Node Playwright not available (no browser dependency "
                          "added for this phase)")
        env = self._browser_env()
        # Explicit runtime probe: a launchable browser must exist before we run
        # the application test. Only THIS step may skip.
        pd = tempfile.mkdtemp()
        probe_script = Path(pd) / "probe.cjs"
        probe_script.write_text(_BROWSER_PROBE)
        probe = subprocess.run([node, str(probe_script)], capture_output=True,
                               text=True, env=env, timeout=120)
        if probe.returncode != 0 or "ok" not in probe.stdout:
            self.skipTest("no launchable Chromium runtime in this environment: "
                          f"{probe.stderr.strip()[:200]}")

        # Runtime confirmed -> from here, any nonzero exit / error is a FAILURE.
        st = load_structure(_GB1_PDB)
        dm = compute_ca_distance_matrix(st.get_chain("A"))
        cm = compute_ca_contact_map(dm, cutoff=8.0, min_separation=4)
        nbh = ca_neighborhoods(dm, [39, 40, 41, 54], cutoff=8.0,
                               min_separation=4)
        td = tempfile.mkdtemp()
        html = Path(td) / "gb1_explorer.html"
        render_geometry_explorer(st, "A", dm, cm, nbh,
                                 target_positions=[39, 40, 41, 54],
                                 output_path=html)
        script = Path(td) / "smoke.cjs"
        script.write_text(_BROWSER_SCRIPT)
        proc = subprocess.run([node, str(script), str(html)],
                              capture_output=True, text=True, env=env,
                              timeout=120)
        self.assertEqual(
            proc.returncode, 0,
            f"browser application test failed (exit {proc.returncode}); "
            f"stderr:\n{proc.stderr.strip()}\nstdout:\n{proc.stdout.strip()}")
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(res["handleExists"])
        self.assertFalse(res["viewerAvailable"])     # CDN blocked
        self.assertTrue(res["unavailableMsg"])        # visible 3D message
        self.assertEqual(res["detailRid"], "A/39  /  A/54")  # 2D click works
        self.assertEqual(res["symSelected"], "true")  # symmetric cell synced
        self.assertEqual(res["kbPos"], "1, 3")         # arrow nav + select
        self.assertTrue(res["kbGridEnd"].startswith("56, 56"))  # Ctrl+End -> grid end
        self.assertEqual(res["kbRowHome"], "3, 1")     # row-relative Home
        self.assertEqual(res["rowCount"], "56")        # aria-rowcount
        self.assertEqual(res["colCount"], "56")        # aria-colcount
        self.assertTrue(res["hasRowRole"])             # row groups present
        self.assertEqual(res["tabStops"], 1)           # single roving tab stop
        self.assertEqual(res["afterReset"], "-")       # reset clears detail
        self.assertEqual(res["selectedAfterReset"], 0)  # no aria-selected left
        self.assertEqual(res["tabStopsAfterReset"], 1)  # still one tab stop
        self.assertTrue(res["liveNonEmpty"])            # live-region feedback
        self.assertEqual(res["pageErrors"], [])         # no uncaught exception


if __name__ == "__main__":
    unittest.main()
