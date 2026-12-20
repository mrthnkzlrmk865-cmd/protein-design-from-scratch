
import unittest

import torch

from potts_core.plm_optimizer import PottsPLMOptimizer


class TestPottsGradcheck(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.L = 5
        self.n_states = 4
        self.batch = 3

        self.model = PottsPLMOptimizer(
            L=self.L, n_states=self.n_states, lambda_J=0.05, lambda_h=0.02
        ).double()

        self.msa_indices = torch.randint(
            0, self.n_states, (self.batch, self.L), dtype=torch.long
        )
        self.weights = torch.rand(self.batch, dtype=torch.float64) + 0.1

    def test_gradcheck_h_and_J(self):

        def loss_fn(h_param, j_param):
            return self.model.loss(self.msa_indices, self.weights, h=h_param, J_raw=j_param)

        h0 = self.model.h.detach().clone().requires_grad_(True)
        J0 = self.model.J_raw.detach().clone().requires_grad_(True)

        passed = torch.autograd.gradcheck(
            loss_fn, (h0, J0), eps=1e-6, atol=1e-4, rtol=1e-3
        )
        self.assertTrue(passed, "gradcheck basarisiz: analitik/otomatik gradyan "
                                 "sonlu-fark yaklasimindan sapiyor")

    def test_gradcheck_regularization_only(self):

        def reg_fn(h_param, j_param):
            return self.model.regularization(h=h_param, J_raw=j_param)

        h0 = self.model.h.detach().clone().requires_grad_(True)
        J0 = self.model.J_raw.detach().clone().requires_grad_(True)

        passed = torch.autograd.gradcheck(reg_fn, (h0, J0), eps=1e-6, atol=1e-4)
        self.assertTrue(passed)

    def test_gradcheck_pseudo_likelihood_only(self):

        def pll_fn(h_param, j_param):
            return self.model.pseudo_log_likelihood(
                self.msa_indices, self.weights, h=h_param, J_raw=j_param
            )

        h0 = self.model.h.detach().clone().requires_grad_(True)
        J0 = self.model.J_raw.detach().clone().requires_grad_(True)

        passed = torch.autograd.gradcheck(pll_fn, (h0, J0), eps=1e-6, atol=1e-4, rtol=1e-3)
        self.assertTrue(passed)


class TestPottsSymmetryAndDiagonal(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.L = 6
        self.n_states = 5
        self.model = PottsPLMOptimizer(L=self.L, n_states=self.n_states)
        with torch.no_grad():
            self.model.J_raw.copy_(torch.randn_like(self.model.J_raw))
            self.model.h.copy_(torch.randn_like(self.model.h))

    def test_symmetry(self):
        J_full = self.model.get_symmetric_J()
        for i in range(self.L):
            for j in range(self.L):
                if i == j:
                    continue
                torch.testing.assert_close(J_full[i, j], J_full[j, i].transpose(-1, -2))

    def test_diagonal_is_zero(self):
        J_full = self.model.get_symmetric_J()
        for i in range(self.L):
            self.assertTrue(torch.allclose(J_full[i, i], torch.zeros_like(J_full[i, i])))

    def test_local_field_excludes_self_interaction(self):
        batch = 2
        msa_indices = torch.randint(0, self.n_states, (batch, self.L))
        msa_onehot = torch.nn.functional.one_hot(
            msa_indices, num_classes=self.n_states
        ).float()

        eps_before = self.model.local_field(msa_onehot)

        msa_onehot_modified = msa_onehot.clone()
        msa_onehot_modified[:, 0, :] = 0
        new_state = (msa_indices[:, 0] + 1) % self.n_states
        msa_onehot_modified[torch.arange(batch), 0, new_state] = 1.0

        eps_after = self.model.local_field(msa_onehot_modified)

        torch.testing.assert_close(eps_before[:, 0, :], eps_after[:, 0, :])

        diff = (eps_before[:, 1:, :] - eps_after[:, 1:, :]).abs().sum()
        self.assertGreater(diff.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
