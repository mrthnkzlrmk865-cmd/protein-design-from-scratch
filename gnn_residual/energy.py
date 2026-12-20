
from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_corrected_sequence_energy(
    seq_indices: torch.LongTensor,
    potts_model,
    Delta_full: torch.Tensor,
) -> torch.Tensor:
    potts_energy = potts_model.sequence_energy(seq_indices)

    n_states = potts_model.n_states
    onehot = F.one_hot(seq_indices, num_classes=n_states).to(Delta_full.dtype)
    onehot_no_gap = onehot[:, :, 1:]

    pairwise_correction = torch.einsum(
        'bik,ijkl,bjl->b', onehot_no_gap, Delta_full, onehot_no_gap
    ) / 2.0

    return potts_energy - pairwise_correction


def generate_hidden_coupling_tensor(
    L: int,
    n_states: int,
    edge_index: torch.LongTensor,
    magnitude: float = 1.0,
    rank: int = 1,
    seed: int = 123,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    hidden_J = torch.zeros(L, L, n_states - 1, n_states - 1)

    src, dst = edge_index[0], edge_index[1]
    visited = set()
    for k in range(edge_index.shape[1]):
        i, j = int(src[k]), int(dst[k])
        if (i, j) in visited or (j, i) in visited:
            continue
        if rank is None:
            block = magnitude * torch.randn(n_states - 1, n_states - 1, generator=generator)
            block = (block + block.T) / 2.0
        else:
            u = torch.randn(n_states - 1, rank, generator=generator)
            block = magnitude * (u @ u.T) / rank
        hidden_J[i, j] = block
        hidden_J[j, i] = block.T
        visited.add((i, j))
        visited.add((j, i))

    return hidden_J


def hidden_coupling_energy(
    seq_indices: torch.LongTensor,
    hidden_J: torch.Tensor,
    n_states: int,
) -> torch.Tensor:
    onehot = F.one_hot(seq_indices, num_classes=n_states).to(hidden_J.dtype)
    onehot_no_gap = onehot[:, :, 1:]
    return torch.einsum('bik,ijkl,bjl->b', onehot_no_gap, hidden_J, onehot_no_gap) / 2.0


def synthetic_fitness(
    seq_indices: torch.LongTensor,
    potts_model,
    hidden_J: torch.Tensor,
) -> torch.Tensor:
    potts_energy = potts_model.sequence_energy(seq_indices)
    hidden_energy = hidden_coupling_energy(seq_indices, hidden_J, potts_model.n_states)
    return -(potts_energy + hidden_energy)


def sample_random_mutants(
    wt_sequence: torch.LongTensor,
    edge_index: torch.LongTensor,
    n_mutants: int,
    n_states: int,
    n_mutations_per_sequence: int = 2,
    seed: int = 42,
) -> torch.LongTensor:
    generator = torch.Generator().manual_seed(seed)
    L = wt_sequence.shape[0]
    graph_positions = torch.unique(edge_index[0])

    mutants = wt_sequence.unsqueeze(0).repeat(n_mutants, 1).clone()
    for n in range(n_mutants):
        n_mut = max(1, n_mutations_per_sequence)
        chosen_positions = graph_positions[
            torch.randint(0, len(graph_positions), (n_mut,), generator=generator)
        ]
        for pos in chosen_positions.tolist():
            new_state = torch.randint(1, n_states, (1,), generator=generator).item()
            mutants[n, pos] = new_state

    return mutants
