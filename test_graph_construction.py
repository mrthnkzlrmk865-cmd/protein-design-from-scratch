
import unittest

import torch

from gnn_residual.graph_construction import (
    build_topk_graph,
    compute_edge_scores,
    graph_summary,
)


def _make_random_symmetric_J(L, n_states, seed=0):
    torch.manual_seed(seed)
    J_raw = torch.randn(L, L, n_states, n_states)
    J_full = (J_raw + J_raw.transpose(0, 1).transpose(-1, -2)) / 2
    for i in range(L):
        J_full[i, i] = 0
    return J_full


class TestComputeEdgeScores(unittest.TestCase):
    def test_scores_are_symmetric(self):
        J_full = _make_random_symmetric_J(8, 5)
        scores = compute_edge_scores(J_full)
        self.assertTrue(torch.allclose(scores, scores.T, atol=1e-6))

    def test_diagonal_is_zero(self):
        J_full = _make_random_symmetric_J(8, 5)
        scores = compute_edge_scores(J_full)
        self.assertTrue(torch.allclose(scores.diag(), torch.zeros(8)))

    def test_scores_are_nonnegative(self):
        J_full = _make_random_symmetric_J(8, 5)
        scores = compute_edge_scores(J_full)
        self.assertTrue((scores >= 0).all())


class TestBuildTopkGraph(unittest.TestCase):
    def setUp(self):
        self.L = 20
        self.n_states = 21
        self.J_full = _make_random_symmetric_J(self.L, self.n_states, seed=3)

    def test_graph_is_symmetric(self):
        edge_index, _ = build_topk_graph(self.J_full, top_k=3, min_sequence_separation=1)
        edge_set = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
        for i, j in edge_set:
            self.assertIn((j, i), edge_set)

    def test_min_degree_at_least_top_k(self):
        top_k = 3
        edge_index, _ = build_topk_graph(self.J_full, top_k=top_k, min_sequence_separation=1)
        degree = torch.zeros(self.L, dtype=torch.long)
        for i in edge_index[0].tolist():
            degree[i] += 1
        self.assertTrue((degree >= top_k).all())

    def test_edge_attr_shape_matches_edge_count(self):
        edge_index, edge_attr = build_topk_graph(self.J_full, top_k=3, min_sequence_separation=1)
        n_edges = edge_index.shape[1]
        self.assertEqual(edge_attr.shape, (n_edges, self.n_states - 1, self.n_states - 1))

    def test_edge_attr_matches_J_full(self):
        edge_index, edge_attr = build_topk_graph(self.J_full, top_k=3, min_sequence_separation=1)
        for k in range(min(10, edge_index.shape[1])):
            i, j = edge_index[0, k].item(), edge_index[1, k].item()
            expected = self.J_full[i, j, 1:, 1:]
            self.assertTrue(torch.allclose(edge_attr[k], expected))

    def test_min_sequence_separation_excludes_close_pairs(self):
        edge_index, _ = build_topk_graph(
            self.J_full, top_k=5, min_sequence_separation=4
        )
        for k in range(edge_index.shape[1]):
            i, j = edge_index[0, k].item(), edge_index[1, k].item()
            self.assertGreaterEqual(abs(i - j), 4)

    def test_invalid_top_k_raises(self):
        with self.assertRaises(ValueError):
            build_topk_graph(self.J_full, top_k=0)

    def test_no_self_loops(self):
        edge_index, _ = build_topk_graph(self.J_full, top_k=3, min_sequence_separation=1)
        for k in range(edge_index.shape[1]):
            self.assertNotEqual(edge_index[0, k].item(), edge_index[1, k].item())


class TestGraphSummary(unittest.TestCase):
    def test_summary_fields_consistent(self):
        L = 15
        J_full = _make_random_symmetric_J(L, 21, seed=5)
        edge_index, _ = build_topk_graph(J_full, top_k=4, min_sequence_separation=1)
        summary = graph_summary(edge_index, L=L)

        self.assertEqual(summary["n_nodes"], L)
        self.assertEqual(summary["n_edges_directed"], edge_index.shape[1])
        self.assertEqual(summary["n_edges_undirected"], edge_index.shape[1] // 2)
        self.assertGreaterEqual(summary["min_degree"], 4)
        self.assertLessEqual(summary["max_degree"], L - 1)
        self.assertGreater(summary["density"], 0.0)
        self.assertLessEqual(summary["density"], 1.0)


if __name__ == "__main__":
    unittest.main()
