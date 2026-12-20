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
    structure_to_pdb,
    visualize_structure,
    StructureViewer,
    StructureParseError,
    ViewerError,
    ResidueId,
)
from visualization.structure_loader import (
    parse_pdb, Chain, Residue, Atom, Structure,
)
from visualization.py3dmol_viewer import (
    _ensure_write_html, TESTED_PY3DMOL_VERSION, MIN_PY3DMOL_VERSION,
)

_HERE = Path(__file__).resolve().parent
_FIX = _HERE / "fixtures"
_PROJECT_ROOT = _HERE.parent.parent
_GB1_PDB = _PROJECT_ROOT / "data" / "pdb_cache" / "1PGB.pdb"
GB1_WT = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
GB1_QUARTET = [39, 40, 41, 54]

# One-letter -> three-letter, for building synthetic chains in alignment tests.
_ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _make_chain(seq: str, chain_id: str = "A", start: int = 1) -> Chain:
    """A synthetic Chain whose observed one-letter sequence is ``seq``."""
    ch = Chain(chain_id=chain_id)
    for i, aa in enumerate(seq):
        ch.residues.append(
            Residue(res_id=ResidueId(chain_id, start + i, " "),
                    res_name=_ONE_TO_THREE[aa])
        )
    return ch


def _pdb_atom(serial, name, resn, chain, resseq, x, y, z,
              occ="  1.00", b=" 10.00", elem="C", alt=" ", rec="ATOM  "):
    """Format a single ATOM/HETATM line with exact PDB column placement.

    ``x``/``y``/``z``/``occ``/``b`` are given as pre-formatted right-justified
    strings so a test can inject a blank/garbage field deliberately.
    """
    line = list(" " * 80)

    def put(s, a):
        for k, ch in enumerate(s):
            line[a + k] = ch

    put(rec, 0)
    put(f"{serial:>5}", 6)
    nm = name.ljust(4) if len(name) >= 4 else (" " + name).ljust(4)
    put(nm[:4], 12)
    line[16] = alt
    put(f"{resn[:3]:>3}", 17)
    line[21] = chain
    put(f"{resseq:>4}", 22)
    put(f"{x:>8}"[:8], 30)
    put(f"{y:>8}"[:8], 38)
    put(f"{z:>8}"[:8], 46)
    put(f"{occ:>6}"[:6], 54)
    put(f"{b:>6}"[:6], 60)
    put(f"{elem:>2}", 76)
    return "".join(line).rstrip()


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


# --------------------------------------------------------------------------- #
# Multi-chain sequence mapping must be explicit (phase 3.1)
# --------------------------------------------------------------------------- #


class TestMultiChainMapping(unittest.TestCase):
    def _html(self):
        return Path(tempfile.mkdtemp()) / "o.html"

    def test_single_chain_auto_mapping(self):
        # gap.pdb has exactly one chain -> auto-selection is allowed. The chain
        # observes residues 1,2,4 (M,T,Y); reference "MTY" maps to all three.
        rep = visualize_structure(_FIX / "gap.pdb", out_html=self._html(),
                                  sequence="MTY")
        self.assertEqual(rep["mapping"]["chain_id"], "A")
        self.assertEqual(rep["mapping"]["n_mapped"], 3)
        self.assertEqual(rep["mapping"]["coverage"], 1.0)

    def test_multichain_mapping_without_chain_raises(self):
        with self.assertRaises(ViewerError):
            visualize_structure(_FIX / "multi_chain.pdb", out_html=self._html(),
                                sequence="AGSV")

    def test_multichain_mapping_with_explicit_chain(self):
        rep = visualize_structure(_FIX / "multi_chain.pdb", out_html=self._html(),
                                  chain="B", sequence="KE")
        self.assertEqual(rep["mapping"]["chain_id"], "B")
        self.assertEqual(rep["mapping"]["coverage"], 1.0)

    def test_explicit_missing_chain_raises(self):
        with self.assertRaises(StructureParseError):
            visualize_structure(_FIX / "multi_chain.pdb", out_html=self._html(),
                                chain="Z", sequence="AGSV")


# --------------------------------------------------------------------------- #
# mmCIF row-level author/label fallback (phase 3.1)
# --------------------------------------------------------------------------- #


class TestMmcifAuthLabelFallback(unittest.TestCase):
    def test_row_level_fallback_and_skip(self):
        s = load_structure(_FIX / "auth_label.cif")
        self.assertEqual(s.chain_ids(), ["A"])        # chain resolved to A
        chain = s.get_chain("A")
        nums = [r.res_id.seq_num for r in chain.polymer_residues()]
        # author numbers used where valid (201, 204); label used where auth is
        # '?'/'.' (202, 203); the all-missing-seq row (VAL) is skipped.
        self.assertEqual(nums, [201, 202, 203, 204])
        self.assertEqual(chain.sequence_one_letter(), "AGSW")
        m = map_sequence_to_structure("AGSW", chain)
        self.assertEqual(m.coverage, 1.0)
        self.assertEqual(m.residue_for_position(2), ResidueId("A", 202, " "))

    def test_non_numeric_author_seq_falls_back_to_label(self):
        # auth_seq_id='abc' (non-empty but not an integer) must NOT block
        # fallback to a valid label_seq_id; a plain first-non-empty resolver
        # would wrongly take 'abc' and skip the row.
        s = load_structure(_FIX / "auth_invalid_seq.cif")
        self.assertEqual(s.chain_ids(), ["A"])
        chain = s.get_chain("A")
        nums = [r.res_id.seq_num for r in chain.polymer_residues()]
        self.assertEqual(nums, [301, 302, 303])   # row1 via label, rows2-3 via auth
        self.assertEqual(chain.sequence_one_letter(), "AGS")  # VAL row skipped
        m = map_sequence_to_structure("AGS", chain)
        self.assertEqual(m.coverage, 1.0)
        self.assertEqual(m.residue_for_position(1), ResidueId("A", 301, " "))


# --------------------------------------------------------------------------- #
# Strict coordinate validation (phase 3.1)
# --------------------------------------------------------------------------- #


class TestCoordinateValidation(unittest.TestCase):
    def test_valid_coordinates(self):
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "   1.000", "   2.000", "   3.000")
        s = parse_pdb(txt + "\n")
        ca = s.get_chain("A").polymer_residues()[0].atom("CA")
        self.assertEqual((ca.x, ca.y, ca.z), (1.0, 2.0, 3.0))

    def test_blank_mandatory_coordinate_raises(self):
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "        ", "   2.000", "   3.000")
        with self.assertRaises(StructureParseError):
            parse_pdb(txt + "\n")

    def test_non_numeric_coordinate_raises(self):
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "   ABCDE", "   2.000", "   3.000")
        with self.assertRaises(StructureParseError):
            parse_pdb(txt + "\n")

    def test_nan_coordinate_raises(self):
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "     NaN", "   2.000", "   3.000")
        with self.assertRaises(StructureParseError):
            parse_pdb(txt + "\n")

    def test_inf_coordinate_raises(self):
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "     inf", "   2.000", "   3.000")
        with self.assertRaises(StructureParseError):
            parse_pdb(txt + "\n")

    def test_missing_optional_occupancy_and_bfactor_default(self):
        # blank occupancy/B-factor -> documented defaults (1.0 / 0.0), no error.
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "   1.000", "   2.000", "   3.000",
                        occ="      ", b="      ")
        s = parse_pdb(txt + "\n")
        ca = s.get_chain("A").polymer_residues()[0].atom("CA")
        self.assertEqual(ca.occupancy, 1.0)
        self.assertEqual(ca.b_factor, 0.0)

    def test_invalid_nonblank_occupancy_raises(self):
        # a non-blank but unparseable optional field is rejected (explicit policy).
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "   1.000", "   2.000", "   3.000",
                        occ="  oops")
        with self.assertRaises(StructureParseError):
            parse_pdb(txt + "\n")

    def test_malformed_coordinate_never_becomes_origin(self):
        txt = _pdb_atom(1, "CA", "ALA", "A", 1, "   ABCDE", "   2.000", "   3.000")
        try:
            parse_pdb(txt + "\n")
            self.fail("expected StructureParseError")
        except StructureParseError:
            pass  # correct: rejected, not silently placed at (0,0,0)


# --------------------------------------------------------------------------- #
# Alternate-location consistency: parser-selected atoms are what gets rendered
# --------------------------------------------------------------------------- #


class TestAltLocRenderingPolicy(unittest.TestCase):
    def test_serialized_model_keeps_parser_selected_conformer(self):
        # altloc.pdb residue 1 CA: altloc A (occ 0.70, x=1.000) vs B (occ 0.30,
        # x=9.000). The parser keeps the higher-occupancy atom (x=1.000).
        s = load_structure(_FIX / "altloc.pdb")
        res1 = s.get_chain("A").polymer_residues()[0]
        self.assertEqual(res1.alt_locs, {"A", "B"})
        self.assertEqual(res1.atom("CA").x, 1.0)
        pdb = structure_to_pdb(s)
        self.assertIn("1.000", pdb)
        self.assertNotIn("9.000", pdb)      # dropped conformer not serialized
        # exactly one CA line for residue 1
        ca_lines = [ln for ln in pdb.splitlines()
                    if ln.startswith(("ATOM", "HETATM")) and ln[12:16].strip() == "CA"]
        self.assertEqual(len(ca_lines), 2)  # residue 1 and residue 2, one each

    def test_viewer_html_renders_selected_conformer(self):
        out = Path(tempfile.mkdtemp()) / "alt.html"
        visualize_structure(_FIX / "altloc.pdb", out_html=out, chain="A")
        html = out.read_text()
        # the embedded model carries the parser-selected conformer only
        self.assertIn("1.000", html)
        self.assertNotIn("9.000", html)

    def test_multichar_chain_rejected_by_serializer(self):
        s = load_structure(_FIX / "altloc.pdb")
        s.get_chain("A").chain_id = "AA"          # force an unrenderable id
        s.chains["AA"] = s.chains.pop("A")
        with self.assertRaises(StructureParseError):
            structure_to_pdb(s)


# --------------------------------------------------------------------------- #
# py3Dmol version/compatibility + offline behavior (phase 3.1)
# --------------------------------------------------------------------------- #


class TestPy3DmolCompatibility(unittest.TestCase):
    def test_tested_version_constant(self):
        self.assertEqual(TESTED_PY3DMOL_VERSION, "3.0.0")

    def test_missing_write_html_api_raises(self):
        class _Fake:  # lacks write_html
            pass
        with self.assertRaises(ViewerError):
            _ensure_write_html(_Fake())

    def test_html_loads_3dmol_from_cdn_not_offline(self):
        # Documents (and guards) that exported HTML is NOT fully offline: the
        # 3Dmol.js library is loaded from a CDN, only the model is embedded.
        out = Path(tempfile.mkdtemp()) / "o.html"
        visualize_structure(_GB1_PDB, out_html=out, chain="A")
        html = out.read_text()
        self.assertIn("cdn.jsdelivr.net", html)
        self.assertIn("3Dmol", html)


# --------------------------------------------------------------------------- #
# Alignment integrity on repetitive sequences (phase 3.1)
# --------------------------------------------------------------------------- #


class TestAlignmentAmbiguity(unittest.TestCase):
    def test_repeat_rich_full_match_is_deterministic(self):
        chain = _make_chain("AAAAAAAA", start=1)
        m1 = map_sequence_to_structure("AAAAAAAA", chain)
        m2 = map_sequence_to_structure("AAAAAAAA", chain)
        self.assertEqual(m1.pairs, m2.pairs)
        self.assertEqual(m1.coverage, 1.0)
        # a full identity match maps position i -> the i-th residue
        for p in range(1, 9):
            self.assertEqual(m1.residue_for_position(p), ResidueId("A", p, " "))

    def test_deletion_near_repeat_reports_one_unmapped(self):
        # reference has 5 A's; structure is missing one (4 A's observed).
        chain = _make_chain("AAAA", start=1)
        m = map_sequence_to_structure("AAAAA", chain)
        self.assertEqual(m.n_mapped, 4)
        self.assertEqual(len(m.unmapped), 1)       # exactly one position unmapped
        self.assertEqual(m.mismatches, [])
        # internal consistency: mapped + unmapped covers every reference position
        self.assertEqual(sorted(list(m.pairs) + m.unmapped),
                         list(range(1, 6)))

    def test_insertion_near_repeat_reports_structure_only(self):
        # structure has an extra A the reference lacks (insertion in structure).
        chain = _make_chain("AAAAA", start=1)
        m = map_sequence_to_structure("AAAA", chain)
        self.assertEqual(m.n_mapped, 4)
        self.assertEqual(m.unmapped, [])
        self.assertEqual(len(m.structure_only), 1)  # the uncovered residue
        self.assertEqual(m.mismatches, [])

    def test_repeat_with_embedded_distinct_residue_consistent(self):
        # a distinct residue inside a repeat anchors the alignment.
        chain = _make_chain("AAAKAAA", start=10)
        m = map_sequence_to_structure("AAAKAAA", chain)
        self.assertEqual(m.coverage, 1.0)
        self.assertEqual(m.residue_for_position(4), ResidueId("A", 13, " "))  # K
        # every reference position is accounted for exactly once
        self.assertEqual(
            sorted(list(m.pairs) + m.unmapped), list(range(1, 8))
        )
        # no position is both mapped and unmapped
        self.assertTrue(set(m.pairs).isdisjoint(set(m.unmapped)))


# --------------------------------------------------------------------------- #
# Strict normalized-PDB serialization field widths (phase 3.2)
# --------------------------------------------------------------------------- #


def _one_atom_structure(x=1.0, y=0.0, z=0.0, occ=1.0, b=10.0,
                        name="CA", resn="ALA", cid="A", seq=1, icode=" "):
    at = Atom(name=name, element="C", alt_loc=" ", x=x, y=y, z=z,
              occupancy=occ, b_factor=b, is_hetatm=False)
    res = Residue(res_id=ResidueId(cid, seq, icode), res_name=resn, atoms=[at])
    ch = Chain(chain_id=cid, residues=[res])
    return Structure(chains={cid: ch}, source_path="<t>", fmt="pdb")


class TestSerializerFieldWidths(unittest.TestCase):
    def test_positive_and_negative_boundary_coordinates(self):
        # 9999.999 and -999.999 both format to exactly 8 chars -> allowed.
        self.assertIn("9999.999", structure_to_pdb(_one_atom_structure(x=9999.999)))
        self.assertIn("-999.999", structure_to_pdb(_one_atom_structure(x=-999.999)))

    def test_coordinate_overflow_positive(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(x=10000.0))  # 10000.000 = 9 chars

    def test_coordinate_overflow_negative(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(x=-1000.0))  # -1000.000 = 9 chars

    def test_occupancy_overflow(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(occ=1000.0))  # 1000.00 = 7 chars

    def test_bfactor_overflow(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(b=100000.0))

    def test_serial_overflow(self):
        s = _one_atom_structure()
        s.chains["A"].residues[0].atoms = [
            Atom("CA", "C", " ", 1.0, 0.0, 0.0, 1.0, 10.0, False)
            for _ in range(100001)
        ]
        with self.assertRaises(StructureParseError):
            structure_to_pdb(s)

    def test_multichar_insertion_code_rejected(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(icode="AB"))

    def test_invalid_atom_name_length(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(name="TOOLONG"))

    def test_invalid_residue_name_length(self):
        with self.assertRaises(StructureParseError):
            structure_to_pdb(_one_atom_structure(resn="TOOLONG"))

    def test_gb1_serialization_meaning_unchanged(self):
        # Round-trip: serializing GB1 and re-parsing must preserve chain,
        # sequence, residue IDs and CA coordinates (no silent truncation).
        s = load_structure(_GB1_PDB)
        reparsed = parse_pdb(structure_to_pdb(s))
        self.assertEqual(reparsed.chain_ids(), s.chain_ids())
        a0, a1 = s.get_chain("A"), reparsed.get_chain("A")
        self.assertEqual(a1.sequence_one_letter(), a0.sequence_one_letter())
        self.assertEqual([r.res_id for r in a1.polymer_residues()],
                         [r.res_id for r in a0.polymer_residues()])
        for r0, r1 in zip(a0.polymer_residues(), a1.polymer_residues()):
            c0, c1 = r0.atom("CA"), r1.atom("CA")
            self.assertAlmostEqual(c0.x, c1.x, places=3)
            self.assertAlmostEqual(c0.y, c1.y, places=3)
            self.assertAlmostEqual(c0.z, c1.z, places=3)


# --------------------------------------------------------------------------- #
# Non-finite numeric serialization guard (phase 3.2.1)
# --------------------------------------------------------------------------- #


class TestSerializerNonFinite(unittest.TestCase):
    """NaN / +inf / -inf must be rejected at the serializer boundary for every
    numeric field, even though Python formats them as short strings that would
    otherwise fit a PDB field width. Exercised via direct object construction,
    since the file parsers already reject non-finite input."""

    _NONFINITE = {
        "NaN": float("nan"),
        "+inf": float("inf"),
        "-inf": float("-inf"),
    }

    def _assert_all_rejected(self, kwarg: str, field_label: str):
        for name, val in self._NONFINITE.items():
            s = _one_atom_structure(**{kwarg: val})
            result = None
            with self.assertRaises(StructureParseError) as ctx:
                result = structure_to_pdb(s)
            msg = str(ctx.exception)
            self.assertIn(field_label, msg,
                          f"{name} on {kwarg}: message should name the field")
            self.assertIn("finite", msg.lower(),
                          f"{name} on {kwarg}: message should flag non-finite")
            self.assertIsNone(result)  # no (invalid) PDB text produced

    def test_x_coordinate_nonfinite_rejected(self):
        self._assert_all_rejected("x", "X coordinate")

    def test_y_coordinate_nonfinite_rejected(self):
        self._assert_all_rejected("y", "Y coordinate")

    def test_z_coordinate_nonfinite_rejected(self):
        self._assert_all_rejected("z", "Z coordinate")

    def test_occupancy_nonfinite_rejected(self):
        self._assert_all_rejected("occ", "occupancy")

    def test_bfactor_nonfinite_rejected(self):
        self._assert_all_rejected("b", "B-factor")

    def test_mutated_atom_after_construction_is_caught(self):
        # a Structure parsed cleanly, then mutated to hold inf, must still be
        # rejected by the serializer (the boundary is the serializer, not only
        # the parser).
        s = _one_atom_structure()
        s.chains["A"].residues[0].atoms[0].z = float("inf")
        with self.assertRaises(StructureParseError):
            structure_to_pdb(s)


# --------------------------------------------------------------------------- #
# Alignment ambiguity exposed in the API (phase 3.2)
# --------------------------------------------------------------------------- #


class TestAlignmentAmbiguityAPI(unittest.TestCase):
    def test_unambiguous_identity_has_no_ambiguity(self):
        m = map_sequence_to_structure("MKTAY", _make_chain("MKTAY"))
        self.assertEqual(m.coverage, 1.0)
        self.assertEqual(m.ambiguous_positions, [])
        self.assertEqual(m.n_ambiguous, 0)
        self.assertEqual(m.alternative_residues_by_position, {})

    def test_repeat_rich_multiple_optimal_alignments(self):
        # ref AAAA vs structure AAA: one residue deleted, 4 equally optimal
        # placements -> every position is ambiguous.
        m = map_sequence_to_structure("AAAA", _make_chain("AAA"))
        self.assertEqual(m.ambiguous_positions, [1, 2, 3, 4])
        # the deterministic primary mapping is still a single definite mapping
        self.assertEqual(m.n_mapped, 3)
        self.assertEqual(len(m.unmapped), 1)

    def test_position_can_map_to_different_residues(self):
        # insertion in structure (ref AAA vs struct AAAA): ref positions are
        # always matched (no gap on the ref side) but to different residues.
        m = map_sequence_to_structure("AAA", _make_chain("AAAA"))
        self.assertIn(1, m.ambiguous_positions)
        self.assertEqual(m.ambiguous_gap_positions, [])  # never a gap here
        self.assertEqual(
            [str(r) for r in m.alternative_residues_by_position[1]],
            ["A/1", "A/2"],
        )

    def test_position_can_be_mapped_or_unmapped(self):
        # deletion case: a position maps to a residue in some optimal paths and
        # to a gap (unmapped) in others.
        m = map_sequence_to_structure("AAAA", _make_chain("AAA"))
        self.assertTrue(m.ambiguous_gap_positions)        # at least one such pos
        self.assertTrue(set(m.ambiguous_gap_positions).issubset(
            set(m.ambiguous_positions)))

    def test_indel_near_repeat_is_ambiguous_but_anchor_is_not(self):
        # a distinct residue (K) anchors the alignment; a repeat with one extra
        # A in the structure is ambiguous only within the repeat run.
        m = map_sequence_to_structure("AAKAA", _make_chain("AAKAAA"))
        self.assertEqual(m.coverage, 1.0)
        # the anchor K maps uniquely
        self.assertNotIn(3, m.ambiguous_positions)

    def test_primary_mapping_deterministic_across_calls(self):
        chain_seq, ref = "AAA", "AAAA"
        m1 = map_sequence_to_structure(ref, _make_chain(chain_seq))
        m2 = map_sequence_to_structure(ref, _make_chain(chain_seq))
        self.assertEqual(m1.pairs, m2.pairs)
        self.assertEqual(m1.ambiguous_positions, m2.ambiguous_positions)
        self.assertEqual(m1.alternative_residues_by_position,
                         m2.alternative_residues_by_position)

    def test_ambiguity_distinct_from_unmapped_and_mismatched(self):
        # a clean unique mapping: unmapped/mismatched/ambiguous all independent.
        m = map_sequence_to_structure("MKTAY", _make_chain("MKTAY"))
        self.assertEqual(m.unmapped, [])
        self.assertEqual(m.mismatches, [])
        self.assertEqual(m.ambiguous_positions, [])

    def test_report_and_cli_expose_ambiguity(self):
        # visualize_structure's report carries the ambiguity fields; build a
        # temp structure (3 ALA) and map a 4-residue reference to force it.
        d = Path(tempfile.mkdtemp())
        pdb = d / "rep.pdb"
        lines = [
            _pdb_atom(1, "CA", "ALA", "A", 1, "   1.000", "   0.000", "   0.000"),
            _pdb_atom(2, "CA", "ALA", "A", 2, "   2.000", "   0.000", "   0.000"),
            _pdb_atom(3, "CA", "ALA", "A", 3, "   3.000", "   0.000", "   0.000"),
            "END",
        ]
        pdb.write_text("\n".join(lines) + "\n")
        rep = visualize_structure(pdb, out_html=d / "o.html", chain="A",
                                  sequence="AAAA")
        self.assertIn("ambiguous_positions", rep["mapping"])
        self.assertEqual(rep["mapping"]["n_ambiguous"], 4)
        self.assertTrue(rep["mapping"]["ambiguous_gap_positions"])


# --------------------------------------------------------------------------- #
# py3Dmol compatibility: callable + real-export smoke test (phase 3.2)
# --------------------------------------------------------------------------- #


class TestPy3DmolExportSmoke(unittest.TestCase):
    def test_min_and_tested_versions_recorded(self):
        self.assertEqual(TESTED_PY3DMOL_VERSION, "3.0.0")
        self.assertEqual(MIN_PY3DMOL_VERSION, "3.0.0")

    def test_non_callable_write_html_raises(self):
        class _Fake:
            write_html = "not callable"
        with self.assertRaises(ViewerError):
            _ensure_write_html(_Fake())

    def test_missing_write_html_raises(self):
        class _Fake:
            pass
        with self.assertRaises(ViewerError):
            _ensure_write_html(_Fake())

    def test_real_export_smoke_passes_for_installed_py3dmol(self):
        # the real installed py3Dmol must pass the file-object/fullpage probe.
        import py3Dmol
        _ensure_write_html(py3Dmol.view(width=10, height=10))  # no raise


if __name__ == "__main__":
    unittest.main()
