
from __future__ import annotations

import torch


def compute_edge_scores(J_full: torch.Tensor) -> torch.Tensor:
    L = J_full.shape[0]
    J_no_gap = J_full[:, :, 1:, 1:]
    scores = torch.sqrt((J_no_gap ** 2).sum(dim=(-1, -2)))
    scores = scores.clone()
    scores.fill_diagonal_(0.0)
    return scores


def build_topk_graph(
    J_full: torch.Tensor,
    top_k: int,
    min_sequence_separation: int = 1,
) -> tuple[torch.LongTensor, torch.Tensor]:
    L = J_full.shape[0]
    if top_k < 1:
        raise ValueError(f"top_k >= 1 olmali, verilen: {top_k}")

    scores = compute_edge_scores(J_full)

    sequence_distance = torch.abs(
        torch.arange(L).unsqueeze(0) - torch.arange(L).unsqueeze(1)
    )
    trivial_mask = sequence_distance < min_sequence_separation
    masked_scores = scores.masked_fill(trivial_mask, float("-inf"))

    effective_k = min(top_k, L - 1)
    _, topk_indices = torch.topk(masked_scores, k=effective_k, dim=1)

    edge_set: set[tuple[int, int]] = set()
    for i in range(L):
        for j in topk_indices[i].tolist():
            if masked_scores[i, j] == float("-inf"):
                continue
            edge_set.add((i, j))
            edge_set.add((j, i))

    if not edge_set:
        raise ValueError(
            "Hicbir kenar olusturulamadi -- top_k veya min_sequence_separation "
            "degerlerini kontrol edin."
        )

    edge_list = sorted(edge_set)
    src = torch.tensor([e[0] for e in edge_list], dtype=torch.long)
    dst = torch.tensor([e[1] for e in edge_list], dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    edge_attr = J_full[src, dst, 1:, 1:].clone()

    return edge_index, edge_attr


def graph_summary(edge_index: torch.LongTensor, L: int) -> dict:
    n_edges_directed = edge_index.shape[1]
    n_edges_undirected = n_edges_directed // 2
    max_possible_edges = L * (L - 1) // 2
    density = n_edges_undirected / max_possible_edges if max_possible_edges > 0 else 0.0

    degree = torch.zeros(L, dtype=torch.long)
    for i in edge_index[0].tolist():
        degree[i] += 1

    return {
        "n_nodes": L,
        "n_edges_undirected": n_edges_undirected,
        "n_edges_directed": n_edges_directed,
        "max_possible_edges": max_possible_edges,
        "density": density,
        "min_degree": int(degree.min().item()),
        "max_degree": int(degree.max().item()),
        "mean_degree": float(degree.float().mean().item()),
    }
