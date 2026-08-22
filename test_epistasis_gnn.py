
import unittest

import torch

from gnn_residual.epistasis_gnn import EpistasisGNN
from gnn_residual.graph_construction import build_topk_graph


def _make_synthetic_graph(L=6, n_states=5, top_k=2, seed=0):
    torch.manual_seed(seed)
    J_raw = torch.randn(L, L, n_states, n_states)
    J_full = (J_raw + J_raw.transpose(0, 1).transpose(-1, -2)) / 2
    for i in range(L):
        J_full[i, i] = 0
    edge_index, edge_attr = build_topk_graph(J_full, top_k=top_k, min_sequence_separation=1)
    return J_full, edge_index, edge_attr


class TestEpistasisGNNGradcheck(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.L = 6
        self.n_states = 5
        self.hidden_dim = 4
        self.J_full, self.edge_index, self.edge_attr = _make_synthetic_graph(
            L=self.L, n_states=self.n_states, top_k=2
        )
        self.node_input = torch.randn(self.L, self.n_states, dtype=torch.float64)
        self.edge_attr = self.edge_attr.double()

        self.gnn = EpistasisGNN(
            node_in_dim=self.n_states,
            edge_in_dim=(self.n_states - 1) ** 2,
            hidden_dim=self.hidden_dim,
            n_layers=2,
            n_states=self.n_states,
        ).double()

    def test_gradcheck_forward(self):
        from torch.func import functional_call

        param_names = [name for name, _ in self.gnn.named_parameters()]
        params = tuple(
            p.detach().clone().requires_grad_(True) for _, p in self.gnn.named_parameters()
        )

        def forward_fn(*flat_params):
            param_dict = dict(zip(param_names, flat_params))
            Delta = functional_call(
                self.gnn, param_dict, (self.node_input, self.edge_index, self.edge_attr)
            )
            return Delta.sum()

        passed = torch.autograd.gradcheck(
            forward_fn, params, eps=1e-6, atol=1e-4, rtol=1e-3
        )
        self.assertTrue(passed)

    def test_output_requires_grad(self):
        node_input = torch.randn(self.L, self.n_states, dtype=torch.float64)
        Delta = self.gnn(node_input, self.edge_index, self.edge_attr)
        self.assertTrue(Delta.requires_grad)
        loss = Delta.sum()
        loss.backward()
        for p in self.gnn.parameters():
            self.assertIsNotNone(p.grad)


class TestEpistasisGNNStructuralConstraints(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.L = 10
        self.n_states = 21
        self.J_full, self.edge_index, self.edge_attr = _make_synthetic_graph(
            L=self.L, n_states=self.n_states, top_k=3
        )
        self.node_input = torch.randn(self.L, self.n_states)
        self.gnn = EpistasisGNN(
            node_in_dim=self.n_states,
            edge_in_dim=(self.n_states - 1) ** 2,
            hidden_dim=16,
            n_layers=3,
            n_states=self.n_states,
        )

    def test_output_shape(self):
        Delta = self.gnn(self.node_input, self.edge_index, self.edge_attr)
        self.assertEqual(Delta.shape, (self.L, self.L, self.n_states - 1, self.n_states - 1))

    def test_symmetry_constraint(self):
        Delta = self.gnn(self.node_input, self.edge_index, self.edge_attr)
        self.assertTrue(
            torch.allclose(Delta, Delta.transpose(0, 1).transpose(-1, -2), atol=1e-6)
        )

    def test_diagonal_is_zero(self):
        Delta = self.gnn(self.node_input, self.edge_index, self.edge_attr)
        diag = Delta[torch.arange(self.L), torch.arange(self.L)]
        self.assertTrue(torch.allclose(diag, torch.zeros_like(diag)))

    def test_non_edge_pairs_are_zero(self):
        Delta = self.gnn(self.node_input, self.edge_index, self.edge_attr)
        edge_set = set(zip(self.edge_index[0].tolist(), self.edge_index[1].tolist()))
        found_non_edge = False
        for i in range(self.L):
            for j in range(i + 1, self.L):
                if (i, j) not in edge_set:
                    found_non_edge = True
                    self.assertTrue(torch.allclose(Delta[i, j], torch.zeros(
                        self.n_states - 1, self.n_states - 1
                    )))
        self.assertTrue(found_non_edge, "Test grafinde kenar-olmayan cift bulunamadi")

    def test_frozen_potts_parameters_do_not_receive_gradient(self):
        h = torch.randn(self.L, self.n_states, requires_grad=False)
        Delta = self.gnn(h, self.edge_index, self.edge_attr)
        loss = Delta.sum()
        loss.backward()
        self.assertIsNone(h.grad)


if __name__ == "__main__":
    unittest.main()
