
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EpistasisGNN(nn.Module):

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 32,
        n_layers: int = 3,
        n_states: int = 21,
    ):
        super().__init__()
        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_states = n_states

        self.node_embed = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_embed = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.message_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim + hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(n_layers)
        ])
        self.update_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(n_layers)
        ])

        readout_out_dim = (n_states - 1) * (n_states - 1)
        self.readout_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, readout_out_dim),
        )

    def _message_passing_layers(
        self,
        node_features: torch.Tensor,
        edge_index: torch.LongTensor,
        edge_embed: torch.Tensor,
    ) -> torch.Tensor:
        L = node_features.shape[0]
        src, dst = edge_index[0], edge_index[1]

        g = node_features
        for layer_idx in range(self.n_layers):
            g_src = g[src]
            g_dst = g[dst]
            message_input = torch.cat([g_src, g_dst, edge_embed], dim=-1)
            messages = self.message_mlps[layer_idx](message_input)

            aggregated = torch.zeros(L, self.hidden_dim, dtype=g.dtype, device=g.device)
            aggregated.index_add_(0, dst, messages)

            update_input = torch.cat([g, aggregated], dim=-1)
            g = g + self.update_mlps[layer_idx](update_input)

        return g

    def forward(
        self,
        node_input: torch.Tensor,
        edge_index: torch.LongTensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        L = node_input.shape[0]
        E = edge_index.shape[1]

        edge_attr_flat = edge_attr.reshape(E, -1)
        edge_embed = self.edge_embed(edge_attr_flat)

        node_features = self.node_embed(node_input)
        g_final = self._message_passing_layers(node_features, edge_index, edge_embed)

        src, dst = edge_index[0], edge_index[1]
        readout_input = torch.cat([g_final[src], g_final[dst], edge_embed], dim=-1)
        raw_flat = self.readout_mlp(readout_input)
        raw = raw_flat.reshape(E, self.n_states - 1, self.n_states - 1)

        reverse_perm = self._build_reverse_edge_permutation(edge_index)
        raw_reversed = raw[reverse_perm]
        raw_symmetric = (raw + raw_reversed.transpose(-1, -2)) / 2.0

        Delta_full = torch.zeros(
            L, L, self.n_states - 1, self.n_states - 1,
            dtype=raw.dtype, device=raw.device,
        )
        Delta_full[src, dst] = raw_symmetric

        return Delta_full

    @staticmethod
    def _build_reverse_edge_permutation(edge_index: torch.LongTensor) -> torch.LongTensor:
        src, dst = edge_index[0].tolist(), edge_index[1].tolist()
        edge_position = {(i, j): k for k, (i, j) in enumerate(zip(src, dst))}
        reverse_perm = [edge_position[(j, i)] for i, j in zip(src, dst)]
        return torch.tensor(reverse_perm, dtype=torch.long, device=edge_index.device)
