
from __future__ import annotations

import torch
import torch.nn.functional as F


def _onehot_flat(msa_indices: torch.LongTensor, n_states: int) -> torch.Tensor:
    N, L = msa_indices.shape
    onehot = F.one_hot(msa_indices, num_classes=n_states).to(torch.float32)
    return onehot.reshape(N, L * n_states)


def compute_identity_matrix(
    msa_indices: torch.LongTensor,
    n_states: int = 21,
    chunk_size: int | None = None,
) -> torch.Tensor:
    N, L = msa_indices.shape
    flat = _onehot_flat(msa_indices, n_states)

    if chunk_size is None or chunk_size >= N:
        identity = (flat @ flat.T) / L
        return identity

    identity = torch.empty(N, N, dtype=torch.float32)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        identity[start:end] = (flat[start:end] @ flat.T) / L
    return identity


def calculate_sequence_weights(
    msa_indices: torch.LongTensor,
    n_states: int = 21,
    theta: float = 0.8,
    chunk_size: int | None = None,
) -> torch.Tensor:
    if not (0.0 < theta <= 1.0):
        raise ValueError(f"theta (0, 1] araliginda olmali, verilen: {theta}")

    N, L = msa_indices.shape

    if chunk_size is None or chunk_size >= N:
        identity = compute_identity_matrix(msa_indices, n_states, chunk_size=None)
        similar_mask = (identity > theta).to(torch.float32)
        counts = similar_mask.sum(dim=1)
    else:
        flat = _onehot_flat(msa_indices, n_states)
        counts = torch.zeros(N, dtype=torch.float32)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            identity_chunk = (flat[start:end] @ flat.T) / L
            counts[start:end] = (identity_chunk > theta).to(torch.float32).sum(dim=1)

    counts = counts.clamp(min=1.0)
    weights = 1.0 / counts
    return weights


def effective_sequence_count(weights: torch.Tensor) -> float:
    return weights.sum().item()
