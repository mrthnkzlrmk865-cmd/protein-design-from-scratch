
import unittest

import torch

from potts_core.reweighting import (
    calculate_sequence_weights,
    compute_identity_matrix,
    effective_sequence_count,
)


class TestIdentityMatrix(unittest.TestCase):
    def test_identical_sequences_have_identity_one(self):
        msa = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
        identity = compute_identity_matrix(msa, n_states=5)
        self.assertAlmostEqual(identity[0, 1].item(), 1.0, places=5)

    def test_completely_different_sequences_have_identity_zero(self):
        msa = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]])
        identity = compute_identity_matrix(msa, n_states=5)
        self.assertAlmostEqual(identity[0, 1].item(), 0.0, places=5)

    def test_diagonal_is_always_one(self):
        torch.manual_seed(3)
        msa = torch.randint(0, 21, (10, 15))
        identity = compute_identity_matrix(msa, n_states=21)
        self.assertTrue(torch.allclose(identity.diag(), torch.ones(10)))

    def test_matrix_is_symmetric(self):
        torch.manual_seed(4)
        msa = torch.randint(0, 21, (10, 15))
        identity = compute_identity_matrix(msa, n_states=21)
        self.assertTrue(torch.allclose(identity, identity.T, atol=1e-5))

    def test_brute_force_agreement(self):
        torch.manual_seed(5)
        N, L, q = 12, 8, 6
        msa = torch.randint(0, q, (N, L))
        identity_vec = compute_identity_matrix(msa, n_states=q)

        identity_brute = torch.zeros(N, N)
        for i in range(N):
            for j in range(N):
                identity_brute[i, j] = (msa[i] == msa[j]).float().mean()

        self.assertTrue(torch.allclose(identity_vec, identity_brute, atol=1e-5))

    def test_chunked_matches_full_computation(self):
        torch.manual_seed(6)
        msa = torch.randint(0, 21, (37, 20))
        identity_full = compute_identity_matrix(msa, n_states=21)
        identity_chunked = compute_identity_matrix(msa, n_states=21, chunk_size=9)
        self.assertTrue(torch.allclose(identity_full, identity_chunked, atol=1e-6))


class TestSequenceWeights(unittest.TestCase):
    def test_all_unique_sequences_get_weight_one(self):
        msa = torch.tensor([
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [3, 3, 3, 3],
        ])
        weights = calculate_sequence_weights(msa, n_states=5, theta=0.8)
        self.assertTrue(torch.allclose(weights, torch.ones(4)))

    def test_duplicate_sequences_get_reduced_weight(self):
        msa = torch.tensor([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ])
        weights = calculate_sequence_weights(msa, n_states=5, theta=0.8)
        self.assertAlmostEqual(weights[0].item(), 1 / 3, places=5)
        self.assertAlmostEqual(weights[1].item(), 1 / 3, places=5)
        self.assertAlmostEqual(weights[2].item(), 1 / 3, places=5)
        self.assertAlmostEqual(weights[3].item(), 1.0, places=5)

    def test_weights_are_bounded_between_zero_and_one(self):
        torch.manual_seed(8)
        msa = torch.randint(0, 21, (50, 30))
        weights = calculate_sequence_weights(msa, n_states=21, theta=0.8)
        self.assertTrue((weights > 0).all())
        self.assertTrue((weights <= 1.0).all())

    def test_invalid_theta_raises(self):
        msa = torch.randint(0, 21, (5, 5))
        with self.assertRaises(ValueError):
            calculate_sequence_weights(msa, theta=0.0)
        with self.assertRaises(ValueError):
            calculate_sequence_weights(msa, theta=1.5)

    def test_effective_sequence_count_bounded_by_raw_count(self):
        torch.manual_seed(9)
        N = 40
        msa = torch.randint(0, 21, (N, 25))
        weights = calculate_sequence_weights(msa, n_states=21, theta=0.8)
        n_eff = effective_sequence_count(weights)
        self.assertGreater(n_eff, 0.0)
        self.assertLessEqual(n_eff, N + 1e-4)

    def test_chunked_weights_match_full(self):
        torch.manual_seed(10)
        msa = torch.randint(0, 21, (23, 12))
        w_full = calculate_sequence_weights(msa, n_states=21, theta=0.8)
        w_chunked = calculate_sequence_weights(msa, n_states=21, theta=0.8, chunk_size=5)
        self.assertTrue(torch.allclose(w_full, w_chunked, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
