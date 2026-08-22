
import tempfile
import unittest
from pathlib import Path

import torch

from potts_core.msa_preprocessing import (
    ALPHABET,
    CHAR_TO_IDX,
    GAP_CHAR,
    N_STATES,
    encode_msa,
    encode_sequence,
    identify_insert_columns,
    load_and_encode_msa,
    read_fasta,
    remove_insert_columns,
)


class TestAlphabet(unittest.TestCase):
    def test_alphabet_size_is_21(self):
        self.assertEqual(N_STATES, 21)
        self.assertEqual(len(ALPHABET), 21)

    def test_gap_is_index_zero(self):
        self.assertEqual(CHAR_TO_IDX[GAP_CHAR], 0)

    def test_all_20_amino_acids_present(self):
        standard_aas = set("ACDEFGHIKLMNPQRSTVWY")
        alphabet_aas = set(ALPHABET) - {GAP_CHAR}
        self.assertEqual(standard_aas, alphabet_aas)


class TestReadFasta(unittest.TestCase):
    def test_simple_fasta(self):
        content = ">seq1\nACDEFG\n>seq2\nAC-EFG\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fa", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            headers, seqs = read_fasta(path)
            self.assertEqual(headers, ["seq1", "seq2"])
            self.assertEqual(seqs, ["ACDEFG", "AC-EFG"])
        finally:
            Path(path).unlink()

    def test_multiline_sequence_body(self):
        content = ">seq1\nACDE\nFGHI\n>seq2\nACDEFGHI\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fa", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            headers, seqs = read_fasta(path)
            self.assertEqual(seqs[0], "ACDEFGHI")
            self.assertEqual(seqs[0], seqs[1])
        finally:
            Path(path).unlink()

    def test_blank_lines_ignored(self):
        content = ">seq1\nACDE\n\n\n>seq2\nFGHI\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fa", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            headers, seqs = read_fasta(path)
            self.assertEqual(len(headers), 2)
            self.assertEqual(seqs, ["ACDE", "FGHI"])
        finally:
            Path(path).unlink()


class TestInsertColumnHandling(unittest.TestCase):
    def test_global_lowercase_detection(self):
        seqs = [
            "AbCDE",
            "A-CDE",
            "AbCDE",
        ]
        mask = identify_insert_columns(seqs)
        self.assertEqual(mask, [False, True, False, False, False])

    def test_remove_insert_columns_strips_and_uppercases(self):
        seqs = ["AbCDE", "A-CDE", "AbCDE"]
        mask = identify_insert_columns(seqs)
        cleaned = remove_insert_columns(seqs, mask)
        self.assertEqual(cleaned, ["ACDE", "ACDE", "ACDE"])
        for s in cleaned:
            self.assertEqual(s, s.upper())

    def test_no_lowercase_means_no_columns_removed(self):
        seqs = ["ACDE", "A-DE", "ACDE"]
        mask = identify_insert_columns(seqs)
        self.assertFalse(any(mask))

    def test_mismatched_length_raises(self):
        seqs = ["ACDE", "ACD"]
        with self.assertRaises(ValueError):
            identify_insert_columns(seqs)


class TestEncoding(unittest.TestCase):
    def test_encode_sequence_known_chars(self):
        idx = encode_sequence("A-C")
        self.assertEqual(idx[1], CHAR_TO_IDX[GAP_CHAR])
        self.assertEqual(len(idx), 3)

    def test_unknown_char_maps_to_gap(self):
        idx = encode_sequence("AXC")
        self.assertEqual(idx[1], CHAR_TO_IDX[GAP_CHAR])

    def test_encode_msa_shape_and_dtype(self):
        seqs = ["ACDE", "FGHI", "KLMN"]
        tensor = encode_msa(seqs)
        self.assertEqual(tensor.shape, (3, 4))
        self.assertEqual(tensor.dtype, torch.long)

    def test_round_trip_indices_in_valid_range(self):
        seqs = ["ACDEFGHIKLMNPQRSTVWY", "-" * 20]
        tensor = encode_msa(seqs)
        self.assertTrue((tensor >= 0).all())
        self.assertTrue((tensor < N_STATES).all())


class TestLoadAndEncodeEndToEnd(unittest.TestCase):
    def test_load_and_encode_with_inserts(self):
        content = (
            ">s1\nAbCDE\n"
            ">s2\nA-CDE\n"
            ">s3\nAbCDE\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fa", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            msa = load_and_encode_msa(path, remove_inserts=True)
            self.assertEqual(msa.N, 3)
            self.assertEqual(msa.L, 4)
            self.assertEqual(msa.n_insert_columns_removed, 1)
            self.assertEqual(msa.indices.shape, (3, 4))
        finally:
            Path(path).unlink()

    def test_load_without_removing_inserts_requires_equal_length(self):
        content = ">s1\nACDE\n>s2\nACDE\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fa", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            msa = load_and_encode_msa(path, remove_inserts=False)
            self.assertEqual(msa.n_insert_columns_removed, 0)
            self.assertEqual(msa.L, 4)
        finally:
            Path(path).unlink()


if __name__ == "__main__":
    unittest.main()
