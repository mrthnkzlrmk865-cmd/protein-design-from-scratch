
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PottsPLMOptimizer(nn.Module):

    def __init__(
        self,
        L: int,
        n_states: int = 21,
        lambda_J: float = 0.01,
        lambda_h: float = 0.01,
    ):
        super().__init__()
        if L < 2:
            raise ValueError("L en az 2 olmalidir (en az bir (i,j) cifti icin).")

        self.L = L
        self.n_states = n_states
        self.lambda_J = lambda_J
        self.lambda_h = lambda_h

        self.h = nn.Parameter(torch.zeros(L, n_states))

        n_pairs = L * (L - 1) // 2
        self.J_raw = nn.Parameter(torch.zeros(n_pairs, n_states, n_states))

        pair_idx = torch.triu_indices(L, L, offset=1)
        self.register_buffer("pair_i", pair_idx[0])
        self.register_buffer("pair_j", pair_idx[1])

    def get_symmetric_J(self, J_raw: torch.Tensor | None = None) -> torch.Tensor:
        if J_raw is None:
            J_raw = self.J_raw

        J_full = torch.zeros(
            self.L, self.L, self.n_states, self.n_states,
            dtype=J_raw.dtype, device=J_raw.device,
        )
        J_full[self.pair_i, self.pair_j] = J_raw
        J_full[self.pair_j, self.pair_i] = J_raw.transpose(-1, -2)
        return J_full

    def local_field(
        self,
        msa_onehot: torch.Tensor,
        h: torch.Tensor | None = None,
        J_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if h is None:
            h = self.h

        J_full = self.get_symmetric_J(J_raw)

        coupling_term = torch.einsum('bjl,ijkl->bik', msa_onehot, J_full)


        epsilon = h.unsqueeze(0) + coupling_term
        return epsilon

    def pseudo_log_likelihood(
        self,
        msa_indices: torch.Tensor,
        weights: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
        J_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if h is None:
            h = self.h

        if weights is None:
            weights = torch.ones(
                msa_indices.shape[0], dtype=h.dtype, device=h.device
            )

        msa_onehot = F.one_hot(msa_indices, num_classes=self.n_states).to(h.dtype)
        epsilon = self.local_field(msa_onehot, h=h, J_raw=J_raw)

        log_probs = F.log_softmax(epsilon, dim=-1)

        nll_per_position = F.nll_loss(
            log_probs.reshape(-1, self.n_states),
            msa_indices.reshape(-1),
            reduction='none',
        ).reshape(msa_indices.shape)

        per_sequence_nll = nll_per_position.sum(dim=1)
        weighted_nll = (per_sequence_nll * weights).sum() / weights.sum()
        return weighted_nll

    def regularization(
        self,
        h: torch.Tensor | None = None,
        J_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if h is None:
            h = self.h
        if J_raw is None:
            J_raw = self.J_raw
        reg_J = self.lambda_J * (J_raw ** 2).sum()
        reg_h = self.lambda_h * (h ** 2).sum()
        return reg_J + reg_h

    def loss(
        self,
        msa_indices: torch.Tensor,
        weights: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
        J_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.pseudo_log_likelihood(
            msa_indices, weights, h=h, J_raw=J_raw
        ) + self.regularization(h=h, J_raw=J_raw)

    def sequence_energy(self, seq_indices: torch.Tensor) -> torch.Tensor:
        msa_onehot = F.one_hot(seq_indices, num_classes=self.n_states).to(self.h.dtype)
        J_full = self.get_symmetric_J()

        h_term = torch.einsum('bik,ik->b', msa_onehot, self.h)

        pairwise = torch.einsum('bik,ijkl,bjl->b', msa_onehot, J_full, msa_onehot) / 2.0

        energy = -(h_term + pairwise)
        return energy
