"""Tests for the geometry-aware 3D viewer and 2D contact-map SVG (phase 4B).

The geometry engine (phase 4A) is the single source of truth for positions,
distances, contacts, and neighborhoods; these tests check that the viz layer
consumes it faithfully and renders it. Synthetic chains are used for exact
checks; the GB1 reference (data/pdb_cache/1PGB.pdb) drives one integration test.
Rendering a real py3Dmol export is smoke-tested, but no test claims the HTML was
visually rendered in a browser. No test touches the network.
"""

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from visualization.structure_loader import (
    Atom, Residue, ResidueId, Chain, Structure, load_structure,
)
from visualization.structure_geometry import (
    ResidueCoordinate,
    CAContactMap,
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
)
from visualization.py3dmol_viewer import StructureViewer, ViewerError
from visualization.geometry_visualization import (
    visualize_geometry,
    render_contact_map_svg,
    GeometryVisualizationError,
)

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_GB1_PDB = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
_CLI = _PROJECT_ROOT / "scripts" / "view_gb1_geometry.py"

_O2T = {"A": "ALA", "G": "GLY", "S": "SER", "V": "VAL", "K": "LYS",
        "T": "THR", "M": "MET", "Y": "TYR", "L": "LEU", "E": "GLU"}
_SVG_NS = "{http://www.w3.org/2000/svg}"


def _residue(aa, seq, ca=None, icode=" ", chain_id="A"):
    atoms = []
    if ca is not None:
        atoms.append(Atom("CA", "C", " ", ca[0], ca[1], ca[2], 1.0, 0.0, False))
    return Residue(res_id=ResidueId(chain_id, seq, icode),
                   res_name=_O2T[aa], atoms=atoms)


def _structure_from_coords(coords, aa="A", start=10, chain_id="A"):
    """A single-chain Structure; entry = (x,y,z) or None. ``start`` makes the raw
    PDB numbering deliberately differ from the 1-based polymer position."""
    residues = [_residue(aa, start + i, ca=c, chain_id=chain_id)
                for i, c in enumerate(coords)]
    chain = Chain(chain_id=chain_id, residues=residues)
    return Structure(chains={chain_id: chain}, source_path="<synthetic>",
                     fmt="pdb")


# --------------------------------------------------------------------------- #
# A. Residue / position mapping
# --------------------------------------------------------------------------- #


class TestResidueMapping(unittest.TestCase):
    def test_targets_resolve_through_actual_residue_ids(self):
        # Raw PDB numbering starts at 10, so polymer position 1 == residue A/10.
        struct = _structure_from_coords([(float(i), 0.0, 0.0) for i in range(6)],
                                        start=10)
        with tempfile.TemporaryDirectory() as td:
            report = visualize_geometry(
                struct, Path(td) / "v.html", chain="A",
                positions=[1, 3], neighborhood_cutoff=10.0, min_separation=1,
            )
        # Position != raw number: targets map to A/10 and A/12, not A/1 / A/3.
        self.assertEqual(report["target_positions"], [1, 3])
        self.assertEqual(report["target_residue_ids"], ["A/10", "A/12"])

    def test_report_has_required_fields(self):
        struct = _structure_from_coords([(float(i), 0.0, 0.0) for i in range(6)])
        with tempfile.TemporaryDirectory() as td:
            report = visualize_geometry(
                struct, Path(td) / "v.html", chain="A",
                positions=[2], neighborhood_cutoff=10.0, min_separation=1,
            )
        for key in ("chain_id", "polymer_length", "target_positions",
                    "target_residue_ids", "neighborhood_cutoff",
                    "min_separation", "missing_ca_positions", "neighbors",
                    "output_html", "note"):
            self.assertIn(key, report)
        self.assertEqual(report["polymer_length"], 6)


# --------------------------------------------------------------------------- #
# B. 3D markers (add_ca_spheres on StructureViewer)
# --------------------------------------------------------------------------- #


class TestCaSpheres(unittest.TestCase):
    def _viewer(self, coords, start=10):
        struct = _structure_from_coords(coords, start=start)
        from visualization.structure_loader import structure_to_pdb
        v = StructureViewer(struct, structure_to_pdb(struct), "pdb")
        return struct, v

    def test_sphere_at_actual_ca_coords(self):
        _, v = self._viewer([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], start=10)
        v.add_ca_spheres([ResidueId("A", 11)], radius=0.8, color="#D6604D")
        html = _to_html(v)
        # The second residue's CA is at (4,5,6); a sphere center must reference it.
        self.assertIn('"x": 4.0', html)
        self.assertIn('"y": 5.0', html)
        self.assertIn('"z": 6.0', html)

    def test_distinct_target_vs_neighbor_appearance(self):
        _, v = self._viewer([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
        v.add_ca_spheres([ResidueId("A", 10)], radius=1.1, color="#D6604D")
        v.add_ca_spheres([ResidueId("A", 11)], radius=0.7, color="#4393C3")
        html = _to_html(v)
        self.assertIn('"radius": 1.1', html)
        self.assertIn('"radius": 0.7', html)
        self.assertIn("#D6604D", html)
        self.assertIn("#4393C3", html)

    def test_missing_ca_raises_no_sphere(self):
        _, v = self._viewer([(0.0, 0.0, 0.0), None])
        with self.assertRaises(ViewerError):
            v.add_ca_spheres([ResidueId("A", 11)])

    def test_missing_residue_raises(self):
        _, v = self._viewer([(0.0, 0.0, 0.0)])
        with self.assertRaises(ViewerError):
            v.add_ca_spheres([ResidueId("A", 999)])

    def test_invalid_params_rejected(self):
        _, v = self._viewer([(0.0, 0.0, 0.0)])
        rid = [ResidueId("A", 10)]
        for bad_radius in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ViewerError):
                v.add_ca_spheres(rid, radius=bad_radius)
        for bad_opacity in (-0.1, 1.1, float("inf"), float("nan")):
            with self.assertRaises(ViewerError):
                v.add_ca_spheres(rid, opacity=bad_opacity)
        for bad_color in ("", None, 5):
            with self.assertRaises(ViewerError):
                v.add_ca_spheres(rid, color=bad_color)

    def test_targets_keep_styling_when_also_a_neighbor(self):
        # Two targets close together: each is within the other's neighborhood,
        # but neither should appear in the neighbor union (targets win).
        coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                  (20.0, 0.0, 0.0)]
        struct = _structure_from_coords(coords, start=10)
        with tempfile.TemporaryDirectory() as td:
            report = visualize_geometry(
                struct, Path(td) / "v.html", chain="A",
                positions=[1, 3], neighborhood_cutoff=10.0, min_separation=1,
            )
        self.assertEqual(report["n_neighbor_union"], 1)  # only position 2

    def test_real_py3dmol_export_smoke(self):
        # A genuine py3Dmol export must succeed and produce non-trivial HTML.
        # This does NOT assert the page renders in a browser.
        _, v = self._viewer([(0.0, 0.0, 0.0), (3.0, 0.0, 0.0)])
        v.add_ca_spheres([ResidueId("A", 10)], radius=1.0, color="#D6604D")
        with tempfile.TemporaryDirectory() as td:
            out = v.to_html(Path(td) / "smoke.html")
            text = out.read_text()
        self.assertTrue(len(text) > 500)
        self.assertIn("3Dmol", text)


# --------------------------------------------------------------------------- #
# C. 2D contact-map SVG
# --------------------------------------------------------------------------- #


def _contact_map(coords, cutoff=8.0, min_separation=2):
    chain = Chain(chain_id="A",
                  residues=[_residue("A", 10 + i, ca=c)
                            for i, c in enumerate(coords)])
    dm = compute_ca_distance_matrix(chain)
    return compute_ca_contact_map(dm, cutoff=cutoff, min_separation=min_separation)


class TestContactMapSvg(unittest.TestCase):
    def _render(self, cm, targets=(), **kw):
        td = tempfile.mkdtemp()
        out = render_contact_map_svg(cm, Path(td) / "cm.svg",
                                     target_positions=targets, **kw)
        return out, out.read_text()

    def test_valid_xml_and_root(self):
        cm = _contact_map([(float(i), 0.0, 0.0) for i in range(5)])
        out, _ = self._render(cm)
        root = ET.parse(out).getroot()
        self.assertEqual(root.tag, f"{_SVG_NS}svg")

    def test_cell_count_matches_matrix(self):
        n = 5
        cm = _contact_map([(float(i), 0.0, 0.0) for i in range(n)])
        out, _ = self._render(cm)
        root = ET.parse(out).getroot()
        rects = root.findall(f".//{_SVG_NS}rect")
        # n*n cells + background + matrix border + 4 legend swatches.
        self.assertEqual(len(rects), n * n + 1 + 1 + 4)

    def test_distinguishable_cell_classes(self):
        # Build a map with contact, non-contact, missing, and excluded cells.
        coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                  (3.0, 0.0, 0.0), (100.0, 0.0, 0.0), None]
        cm = _contact_map(coords, cutoff=8.0, min_separation=2)
        _, svg = self._render(cm)
        from visualization.geometry_visualization import (
            _SVG_CONTACT, _SVG_NONCONTACT, _SVG_MISSING, _SVG_EXCLUDED)
        for color in (_SVG_CONTACT, _SVG_NONCONTACT, _SVG_MISSING, _SVG_EXCLUDED):
            self.assertIn(color, svg)

    def test_symmetric_rendering(self):
        cm = _contact_map([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                           (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
                          cutoff=8.0, min_separation=2)
        # The underlying matrix is symmetric; the renderer draws values[i][j].
        for i in range(cm.n_positions):
            for j in range(cm.n_positions):
                self.assertEqual(cm.values[i][j], cm.values[j][i])

    def test_title_has_cutoff_and_min_sep(self):
        cm = _contact_map([(float(i), 0.0, 0.0) for i in range(4)],
                          cutoff=8.0, min_separation=2)
        out, _ = self._render(cm)
        texts = " ".join(t.text or "" for t in
                         ET.parse(out).getroot().iter(f"{_SVG_NS}text"))
        self.assertIn("8.0", texts)
        self.assertIn("min separation 2", texts)
        self.assertIn("chain A", texts)

    def test_target_markers_both_axes(self):
        n = 6
        cm = _contact_map([(float(i), 0.0, 0.0) for i in range(n)])
        out, _ = self._render(cm, targets=[2, 5])
        root = ET.parse(out).getroot()
        polys = root.findall(f".//{_SVG_NS}polygon")
        # 2 triangles per target (x axis + y axis) + 1 legend triangle.
        self.assertEqual(len(polys), 2 * 2 + 1)
        texts = " ".join(t.text or "" for t in root.iter(f"{_SVG_NS}text"))
        self.assertIn("Target positions", texts)

    def test_no_external_assets(self):
        cm = _contact_map([(float(i), 0.0, 0.0) for i in range(4)])
        _, svg = self._render(cm)
        self.assertNotIn("<script", svg.lower())
        self.assertNotIn("http://", svg.replace("http://www.w3.org/2000/svg", ""))
        self.assertNotIn("https://", svg)

    def test_deterministic(self):
        cm = _contact_map([(float(i), 0.0, 0.0) for i in range(5)])
        _, a = self._render(cm, targets=[2])
        _, b = self._render(cm, targets=[2])
        self.assertEqual(a, b)

    def test_missing_not_turned_into_noncontact(self):
        cm = _contact_map([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                           (2.0, 0.0, 0.0), None], min_separation=1)
        from visualization.geometry_visualization import _cell_class
        # The None row/col must classify as 'missing', never 'noncontact'.
        self.assertEqual(_cell_class(cm, 0, 3), "missing")
        self.assertEqual(_cell_class(cm, 3, 3), "missing")


# --------------------------------------------------------------------------- #
# D. GB1 integration
# --------------------------------------------------------------------------- #


class TestGB1Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure = load_structure(_GB1_PDB)
        cls.chain = cls.structure.get_chain("A")
        cls.dm = compute_ca_distance_matrix(cls.chain)
        cls.cm = compute_ca_contact_map(cls.dm, cutoff=8.0, min_separation=4)

    def test_polymer_length(self):
        self.assertEqual(self.dm.n_positions, 56)

    def test_target_residue_ids(self):
        with tempfile.TemporaryDirectory() as td:
            report = visualize_geometry(
                self.structure, Path(td) / "gb1.html", chain="A",
                positions=[39, 40, 41, 54],
                neighborhood_cutoff=8.0, min_separation=4,
            )
            self.assertTrue((Path(td) / "gb1.html").exists())
        self.assertEqual(report["target_residue_ids"],
                         ["A/39", "A/40", "A/41", "A/54"])

    def test_contact_count(self):
        self.assertEqual(self.cm.n_contacts, 116)

    def test_neighbor_counts(self):
        nbh = ca_neighborhoods(self.dm, positions=[39, 40, 41, 54],
                               cutoff=8.0, min_separation=4)
        counts = {nr.target_position: len(nr.neighbors) for nr in nbh}
        self.assertEqual(counts, {39: 6, 40: 6, 41: 4, 54: 10})

    def test_both_outputs_created_and_valid(self):
        with tempfile.TemporaryDirectory() as td:
            html = Path(td) / "gb1.html"
            svg = Path(td) / "gb1.svg"
            visualize_geometry(self.structure, html, chain="A",
                               positions=[39, 40, 41, 54],
                               neighborhood_cutoff=8.0, min_separation=4)
            render_contact_map_svg(self.cm, svg,
                                   target_positions=[39, 40, 41, 54])
            self.assertTrue(html.exists() and html.stat().st_size > 500)
            root = ET.parse(svg).getroot()
        self.assertEqual(root.tag, f"{_SVG_NS}svg")

    def test_html_export_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            report = visualize_geometry(self.structure, Path(td) / "g.html",
                                        chain="A", positions=[39, 40, 41, 54],
                                        neighborhood_cutoff=8.0, min_separation=4)
            text = Path(report["output_html"]).read_text()
        self.assertIn("3Dmol", text)
        self.assertIn("addSphere", text)


# --------------------------------------------------------------------------- #
# E. CLI
# --------------------------------------------------------------------------- #


class TestCLI(unittest.TestCase):
    def _run(self, args):
        return subprocess.run(
            [sys.executable, str(_CLI), *args],
            cwd=str(_PROJECT_ROOT), capture_output=True, text=True,
        )

    def test_default_run_exit_zero_and_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            r = self._run(["--out-dir", td])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(td) / "gb1_geometry_view.html").exists())
            self.assertTrue((Path(td) / "ca_contact_map.svg").exists())
            self.assertIn("A/39", r.stdout)

    def test_custom_out_dir(self):
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "nested" / "out"
            r = self._run(["--out-dir", str(sub)])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((sub / "gb1_geometry_view.html").exists())

    def test_invalid_chain_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            r = self._run(["--chain", "Z", "--out-dir", td])
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue(r.stderr.strip())

    def test_invalid_target_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            r = self._run(["--positions", "9999", "--out-dir", td])
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue(r.stderr.strip())

    def test_invalid_cutoff_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            r = self._run(["--contact-cutoff", "-1", "--out-dir", td])
        self.assertNotEqual(r.returncode, 0)

    def test_invalid_separation_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            r = self._run(["--min-separation", "0", "--out-dir", td])
        self.assertNotEqual(r.returncode, 0)


# --------------------------------------------------------------------------- #
# F. SVG renderer input validation (phase 4B.1)
# --------------------------------------------------------------------------- #


class TestSvgRendererValidation(unittest.TestCase):
    def _cm(self, n=5):
        return _contact_map([(float(i), 0.0, 0.0) for i in range(n)],
                            cutoff=8.0, min_separation=2)

    def _render_expect_error(self, cm, **kw):
        """Render into a fresh, non-existent nested path; assert the call raises
        and leaves neither the file nor its directory behind."""
        td = tempfile.mkdtemp()
        out = Path(td) / "nested" / "cm.svg"
        with self.assertRaises(GeometryVisualizationError):
            render_contact_map_svg(cm, out, **kw)
        self.assertFalse(out.exists())
        self.assertFalse(out.parent.exists())

    def test_cell_zero(self):
        self._render_expect_error(self._cm(), cell=0)

    def test_cell_negative(self):
        self._render_expect_error(self._cm(), cell=-4)

    def test_cell_float(self):
        self._render_expect_error(self._cm(), cell=10.0)

    def test_cell_bool(self):
        self._render_expect_error(self._cm(), cell=True)

    def test_tick_interval_zero(self):
        # Must not reach a modulo-by-zero inside the renderer.
        self._render_expect_error(self._cm(), tick_interval=0)

    def test_tick_interval_negative(self):
        self._render_expect_error(self._cm(), tick_interval=-2)

    def test_tick_interval_float(self):
        self._render_expect_error(self._cm(), tick_interval=5.0)

    def test_tick_interval_bool(self):
        self._render_expect_error(self._cm(), tick_interval=True)

    def test_tick_interval_none_preserved(self):
        # The automatic default still applies when tick_interval is None.
        td = tempfile.mkdtemp()
        out = render_contact_map_svg(self._cm(), Path(td) / "cm.svg",
                                     tick_interval=None)
        self.assertTrue(out.exists())

    def test_target_float_rejected(self):
        self._render_expect_error(self._cm(), target_positions=[2.8])

    def test_target_bool_rejected(self):
        self._render_expect_error(self._cm(), target_positions=[True])

    def test_target_zero_rejected(self):
        self._render_expect_error(self._cm(), target_positions=[0])

    def test_target_out_of_range_rejected(self):
        self._render_expect_error(self._cm(n=5), target_positions=[6])

    def test_target_not_silently_truncated(self):
        # 2.8 must NOT be accepted as 2.
        self._render_expect_error(self._cm(), target_positions=[2.8])

    def test_duplicate_targets_rendered_once(self):
        # Duplicates collapse to unique positions: 2 unique -> 2 triangles per
        # axis (4) + 1 legend triangle = 5 polygons total.
        td = tempfile.mkdtemp()
        out = render_contact_map_svg(self._cm(n=6), Path(td) / "cm.svg",
                                     target_positions=[2, 2, 5, 5, 2])
        root = ET.parse(out).getroot()
        polys = root.findall(f".//{_SVG_NS}polygon")
        self.assertEqual(len(polys), 2 * 2 + 1)

    def test_inconsistent_matrix_rows_rejected(self):
        # A CAContactMap with the wrong number of rows must be rejected cleanly,
        # not leak an IndexError from the render loop.
        res = [ResidueCoordinate(i + 1, ResidueId("A", 10 + i), "A",
                                 (float(i), 0.0, 0.0)) for i in range(3)]
        bad = CAContactMap(chain_id="A", residues=res,
                           values=[[False, False]],  # only 1 row, 2 cells
                           cutoff=8.0, min_separation=2,
                           missing_ca_positions=[])
        self._render_expect_error(bad)

    def test_inconsistent_residue_count_rejected(self):
        res = [ResidueCoordinate(i + 1, ResidueId("A", 10 + i), "A",
                                 (float(i), 0.0, 0.0)) for i in range(2)]
        # values is 3x3 but only 2 residues -> n_positions (2) != rows (3).
        bad = CAContactMap(chain_id="A", residues=res,
                           values=[[False] * 3 for _ in range(3)],
                           cutoff=8.0, min_separation=2,
                           missing_ca_positions=[])
        self._render_expect_error(bad)


# --------------------------------------------------------------------------- #
# G. CLI invalid input leaves no output directory (phase 4B.1)
# --------------------------------------------------------------------------- #


class TestCLINoOutputOnInvalid(unittest.TestCase):
    def _run_expect_fail(self, args):
        """Run the CLI with a fresh, non-existent out-dir; assert nonzero exit,
        error text, and that no output directory or file was created."""
        base = tempfile.mkdtemp()
        out_dir = Path(base) / "should_not_exist"
        r = subprocess.run(
            [sys.executable, str(_CLI), "--out-dir", str(out_dir), *args],
            cwd=str(_PROJECT_ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue(r.stderr.strip(), "expected a useful error message")
        self.assertFalse(out_dir.exists(), "output directory must not be created")
        self.assertEqual(list(Path(base).rglob("*")), [],
                         "no HTML/SVG files should be written")

    def test_invalid_neighborhood_cutoff(self):
        self._run_expect_fail(["--neighborhood-cutoff", "0"])

    def test_invalid_contact_cutoff(self):
        self._run_expect_fail(["--contact-cutoff", "-1"])

    def test_invalid_target_position(self):
        self._run_expect_fail(["--positions", "9999"])

    def test_invalid_chain(self):
        self._run_expect_fail(["--chain", "Z"])


# Helper: export a viewer to HTML text in a temp dir (phase 4B markers).
def _to_html(viewer: StructureViewer) -> str:
    with tempfile.TemporaryDirectory() as td:
        out = viewer.to_html(Path(td) / "h.html")
        return out.read_text()


if __name__ == "__main__":
    unittest.main()
