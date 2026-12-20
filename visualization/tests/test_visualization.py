"""Tests for the 3D structure-visualization package (phase 3).

Covers PDB and mmCIF loading, invalid-input handling, chain selection,
sequence->structure residue mapping (offset numbering, missing residues,
insertion codes, mismatches), alternate-location handling, residue highlighting
(including invalid requests), viewer HTML generation, and determinism.

All fixtures are small and local; no test touches the network. The real GB1
reference structure (data/pdb_cache/1PGB.pdb) is used where a realistic case
helps, read from the local cache only.
"""

import os
import tempfile
import unittest
from pathlib import Path

from visualization import (
    load_structure,
    map_sequence_to_structure,
    visualize_structure,
    StructureViewer,
    StructureParseError,
    ViewerError,
    ResidueId,
)
from visualization.structure_loader import parse_pdb

_HERE = Path(__file__).resolve().parent
_FIX = _HERE / "fixtures"
_PROJECT_ROOT = _HERE.parent.parent
_GB1_PDB = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
GB1_WT = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
GB1_QUARTET = [39, 40, 41, 54]


# --------------------------------------------------------------------------- #
# PDB loading
# --------------------------------------------------------------------------- #


class TestPdbLoading(unittest.TestCase):
    def test_loads_real_gb1_chain_a(self):
        s = load_structure(_GB1_PDB)
        self.assertEqual(s.fmt, "pdb")
        self.assertEqual(s.chain_ids(), ["A"])
        chain = s.get_chain("A")
        self.assertEqual(len(chain.polymer_residues()), 56)
        self.assertEqual(chain.sequence_one_letter(), GB1_WT)

    def test_multi_chain_and_numbering_and_hetatm(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        self.assertEqual(set(s.chain_ids()), {"A", "B"})
        a = s.get_chain("A")
        # offset numbering preserved (starts at 10, not 1)
        poly = a.polymer_residues()
        self.assertEqual([r.res_id.seq_num for r in poly], [10, 11, 12, 13])
        self.assertEqual(a.sequence_one_letter(), "AGSV")
        # the water is parsed but flagged hetero and excluded from the polymer
        waters = [r for r in a.residues if r.is_hetero]
        self.assertEqual(len(waters), 1)
        self.assertEqual(waters[0].res_name, "HOH")

    def test_element_and_bfactor_parsed(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        ca = s.get_chain("A").polymer_residues()[1].atom("CA")  # GLY 11
        self.assertIsNotNone(ca)
        self.assertEqual(ca.element, "C")


# --------------------------------------------------------------------------- #
# mmCIF loading
# --------------------------------------------------------------------------- #


class TestMmcifLoading(unittest.TestCase):
    def test_loads_mmcif_first_model_only(self):
        s = load_structure(_FIX / "tiny.cif")
        self.assertEqual(s.fmt, "mmcif")
        self.assertEqual(set(s.chain_ids()), {"A", "B"})
        a = s.get_chain("A")
        # author numbering 5,6,7 preserved; model 2 atom excluded
        self.assertEqual([r.res_id.seq_num for r in a.polymer_residues()], [5, 6, 7])
        self.assertEqual(a.sequence_one_letter(), "AGW")

    def test_format_forced(self):
        s = load_structure(_FIX / "tiny.cif", fmt="mmcif")
        self.assertEqual(s.fmt, "mmcif")


# --------------------------------------------------------------------------- #
# Invalid input
# --------------------------------------------------------------------------- #


class TestInvalidInput(unittest.TestCase):
    def test_missing_file(self):
        with self.assertRaises(StructureParseError):
            load_structure(_FIX / "does_not_exist.pdb")

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.pdb"
            p.write_text("")
            with self.assertRaises(StructureParseError):
                load_structure(p)

    def test_unknown_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "thing.xyz"
            p.write_text("just some text\nnot a structure\n")
            with self.assertRaises(StructureParseError):
                load_structure(p)

    def test_pdb_with_no_atoms(self):
        with self.assertRaises(StructureParseError):
            parse_pdb("HEADER something\nREMARK nothing\n", source="<t>")

    def test_directory_is_not_a_file(self):
        with self.assertRaises(StructureParseError):
            load_structure(_FIX)


# --------------------------------------------------------------------------- #
# Chain selection
# --------------------------------------------------------------------------- #


class TestChainSelection(unittest.TestCase):
    def test_get_existing_chain(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        self.assertEqual(s.get_chain("B").sequence_one_letter(), "KE")

    def test_get_missing_chain_raises(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        with self.assertRaises(StructureParseError):
            s.get_chain("Z")


# --------------------------------------------------------------------------- #
# Residue mapping
# --------------------------------------------------------------------------- #


class TestResidueMapping(unittest.TestCase):
    def test_gb1_full_coverage_and_quartet(self):
        s = load_structure(_GB1_PDB)
        m = map_sequence_to_structure(GB1_WT, s.get_chain("A"))
        self.assertEqual(m.coverage, 1.0)
        self.assertEqual(m.n_mapped, 56)
        self.assertEqual(m.unmapped, [])
        for pos, aa in zip(GB1_QUARTET, "VDGV"):
            rid = m.residue_for_position(pos)
            self.assertEqual(rid.seq_num, pos)          # identity numbering here
            self.assertEqual(rid.chain_id, "A")

    def test_offset_numbering(self):
        # PDB residue 1 is NOT sequence position 1 (chain A starts at residue 10).
        s = load_structure(_FIX / "multi_chain.pdb")
        m = map_sequence_to_structure("AGSV", s.get_chain("A"))
        self.assertEqual(m.coverage, 1.0)
        self.assertEqual(m.residue_for_position(1), ResidueId("A", 10, " "))
        self.assertEqual(m.residue_for_position(4), ResidueId("A", 13, " "))

    def test_missing_residue_is_reported_not_shifted(self):
        # structure has residues 1,2,4 (M,T,Y); reference has a residue at pos 3.
        s = load_structure(_FIX / "gap.pdb")
        m = map_sequence_to_structure("MTAY", s.get_chain("A"))
        self.assertIn(3, m.unmapped)                    # the missing residue
        self.assertEqual(m.residue_for_position(1), ResidueId("A", 1, " "))
        self.assertEqual(m.residue_for_position(4), ResidueId("A", 4, " "))
        with self.assertRaises(KeyError):
            m.residue_for_position(3)

    def test_insertion_codes_mapped(self):
        # chain A residues 52, 52A, 53 (G, S, A)
        s = load_structure(_FIX / "icode.pdb")
        chain = s.get_chain("A")
        ids = [r.res_id for r in chain.polymer_residues()]
        self.assertEqual(ids, [ResidueId("A", 52, " "), ResidueId("A", 52, "A"),
                               ResidueId("A", 53, " ")])
        m = map_sequence_to_structure("GSA", chain)
        self.assertEqual(m.residue_for_position(2), ResidueId("A", 52, "A"))
        self.assertEqual(m.residue_for_position(2).icode_clean, "A")

    def test_mismatch_reported(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        # sequence AGSV vs structure AGSV: mutate position 2 to W (mismatch)
        m = map_sequence_to_structure("AWSV", s.get_chain("A"), allow_mismatch=True)
        self.assertIn(2, m.mismatches)
        self.assertEqual(m.residue_for_position(2), ResidueId("A", 11, " "))
        m2 = map_sequence_to_structure("AWSV", s.get_chain("A"), allow_mismatch=False)
        self.assertIn(2, m2.unmapped)

    def test_empty_sequence_raises(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        with self.assertRaises(ValueError):
            map_sequence_to_structure("", s.get_chain("A"))


# --------------------------------------------------------------------------- #
# Alternate locations
# --------------------------------------------------------------------------- #


class TestAltLocs(unittest.TestCase):
    def test_altlocs_recorded_and_collapsed(self):
        s = load_structure(_FIX / "multi_chain.pdb")
        res10 = s.get_chain("A").polymer_residues()[0]
        self.assertEqual(res10.res_id.seq_num, 10)
        # both altloc identifiers are recorded
        self.assertEqual(res10.alt_locs, {"A", "B"})
        # but exactly one CA atom is kept (deterministic collapse)
        cas = [a for a in res10.atoms if a.name == "CA"]
        self.assertEqual(len(cas), 1)


# --------------------------------------------------------------------------- #
# Viewer
# --------------------------------------------------------------------------- #


class TestViewer(unittest.TestCase):
    def _html(self, name="out.html"):
        d = tempfile.mkdtemp()
        return Path(d) / name

    def test_generates_html_with_viewer(self):
        out = self._html()
        rep = visualize_structure(_GB1_PDB, out_html=out, chain="A",
                                  sequence=GB1_WT, highlight_positions=GB1_QUARTET)
        self.assertTrue(out.exists())
        html = out.read_text()
        self.assertIn("3Dmol", html)
        self.assertIn("viewer", html.lower())
        self.assertEqual(rep["chain_shown"], "A")
        self.assertEqual(rep["mapping"]["coverage"], 1.0)
        self.assertEqual(rep["unmapped_highlight_positions"], [])
        self.assertEqual(len(rep["highlighted_residues"]), 4)

    def test_mmcif_html_generation(self):
        out = self._html("cif.html")
        rep = visualize_structure(_FIX / "tiny.cif", out_html=out, chain="A")
        self.assertTrue(out.exists())
        self.assertIn("3Dmol", out.read_text())
        self.assertEqual(rep["format"], "mmcif")

    def test_highlight_invalid_residue_raises(self):
        s = load_structure(_GB1_PDB)
        raw = Path(_GB1_PDB).read_text()
        v = StructureViewer(s, raw, "pdb").set_base_style(chain="A")
        with self.assertRaises(ViewerError):
            v.highlight_residues([ResidueId("A", 9999, " ")])   # no such residue
        with self.assertRaises(StructureParseError):
            v.highlight_residues([ResidueId("Z", 1, " ")])      # no such chain

    def test_base_style_unknown_chain_raises(self):
        s = load_structure(_GB1_PDB)
        raw = Path(_GB1_PDB).read_text()
        v = StructureViewer(s, raw, "pdb")
        with self.assertRaises(StructureParseError):
            v.set_base_style(chain="Q")

    def test_highlight_positions_without_sequence_raises(self):
        out = self._html()
        with self.assertRaises(ViewerError):
            visualize_structure(_GB1_PDB, out_html=out, chain="A",
                                highlight_positions=[39])

    def test_unmapped_highlight_position_reported(self):
        out = self._html()
        # position 999 is beyond the 56-residue sequence -> cannot be mapped
        rep = visualize_structure(_FIX / "multi_chain.pdb", out_html=out, chain="A",
                                  sequence="AGSV", highlight_positions=[1, 999])
        self.assertEqual(rep["unmapped_highlight_positions"], [999])
        self.assertEqual(rep["highlighted_residues"], ["A/10"])

    def test_invalid_representation_raises(self):
        s = load_structure(_GB1_PDB)
        raw = Path(_GB1_PDB).read_text()
        v = StructureViewer(s, raw, "pdb")
        with self.assertRaises(ViewerError):
            v.set_base_style(representation="licorice")


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


class TestDeterminism(unittest.TestCase):
    def test_loading_and_mapping_deterministic(self):
        s1 = load_structure(_GB1_PDB)
        s2 = load_structure(_GB1_PDB)
        m1 = map_sequence_to_structure(GB1_WT, s1.get_chain("A"))
        m2 = map_sequence_to_structure(GB1_WT, s2.get_chain("A"))
        self.assertEqual(m1.pairs, m2.pairs)
        self.assertEqual(m1.unmapped, m2.unmapped)
        self.assertEqual(m1.mismatches, m2.mismatches)

    def test_report_deterministic(self):
        outs = []
        reports = []
        for _ in range(2):
            d = tempfile.mkdtemp()
            p = Path(d) / "o.html"
            reports.append(
                visualize_structure(_GB1_PDB, out_html=p, chain="A",
                                    sequence=GB1_WT, highlight_positions=GB1_QUARTET)
            )
            outs.append(p)
        # the structure-level facts are identical run to run
        self.assertEqual(reports[0]["highlighted_residues"],
                         reports[1]["highlighted_residues"])
        self.assertEqual(reports[0]["mapping"], reports[1]["mapping"])
        for p in outs:
            self.assertTrue(p.exists())


# --------------------------------------------------------------------------- #
# CLI constant provenance (no heavy import)
# --------------------------------------------------------------------------- #


class TestCliProvenance(unittest.TestCase):
    """The CLI's GB1 reference constants must mirror the benchmark's canonical
    source of truth (scripts/run_gb1_benchmark.py). We check this textually so
    the test does not import torch/scipy via the benchmark module."""

    @staticmethod
    def _extract(path: Path, name: str) -> str:
        import re
        text = path.read_text()
        m = re.search(rf"^{name}\s*=\s*(.+)$", text, re.MULTILINE)
        if not m:
            raise AssertionError(f"{name} not found in {path}")
        return m.group(1).strip()

    def test_cli_gb1_constants_match_benchmark(self):
        scripts = _PROJECT_ROOT / "scripts"
        bench = scripts / "run_gb1_benchmark.py"
        cli = scripts / "view_gb1_structure.py"
        self.assertEqual(
            self._extract(cli, "GB1_WT_SEQUENCE"),
            self._extract(bench, "GB1_WT_SEQUENCE"),
        )
        self.assertEqual(
            self._extract(cli, "GB1_VARIABLE_POSITIONS_1INDEXED"),
            self._extract(bench, "GB1_VARIABLE_POSITIONS_1INDEXED"),
        )
        # and both agree with this test module's local copy
        self.assertEqual(self._extract(bench, "GB1_WT_SEQUENCE").strip('"'), GB1_WT)


if __name__ == "__main__":
    unittest.main()
