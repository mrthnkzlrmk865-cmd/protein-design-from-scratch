"""Supervised fitness regressors for the synthetic epistasis benchmark.

Four models are compared on identical data splits, chosen so that any
difference is attributable to a concrete cause (brief section 4, A--D):

    A. PairwiseRegressor          -- Potts functional form (fields + pairwise
                                     couplings), the exact pairwise ceiling.
    B. PottsGNNResidualRegressor  -- the repo's Potts + EpistasisGNN residual,
                                     wired exactly as scripts/run_gb1_benchmark.
    C. MLPRegressor               -- a from-scratch MLP on the full one-hot; a
                                     universal approximator, so it CAN represent
                                     higher-order interactions.
    D. ParameterMatchedMLP        -- an MLP whose trainable parameter count is
                                     matched to model B, to separate "graph
                                     structure" from raw capacity.

Key architectural fact (verified): in the repo's wiring the GNN produces a
Delta tensor from the STATIC Potts field, so the corrected energy is
    E(x) = E_potts(x) - 1/2 * onehot(x)' Delta onehot(x),
which is bilinear -- i.e. PAIRWISE -- in the scored sequence x. Model B
therefore has pairwise expressivity only and cannot represent genuine 3rd/4th
-order epistasis; it is a more flexible pairwise model than A, not a
higher-order one. This is exactly the hypothesis the benchmark tests, so B uses
the real EpistasisGNN rather than a reimplementation.

All models train full-batch with Adam + MSE and early stopping on the
validation split, and are deterministic given their seed. Everything is
from-scratch torch -- no scikit-learn, no torch_geometric.

Scope: the target is SYNTHETIC fitness with known ground truth, not statistical
sequence energy, predicted binding, or experimental measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from potts_core.plm_optimizer import PottsPLMOptimizer
from gnn_residual.graph_construction import build_topk_graph
from gnn_residual.epistasis_gnn import EpistasisGNN
from gnn_residual.energy import compute_corrected_sequence_energy

from benchmarks.synthetic_epistasis import Split


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 0.02
    max_epochs: int = 400
    patience: int = 40          # early-stopping patience on val MSE
    weight_decay: float = 0.0
    seed: int = 0


def _train_full_batch(
    trainable: list[nn.Parameter],
    predict: "callable",
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xva: torch.Tensor,
    yva: torch.Tensor,
    owner: nn.Module,
    config: TrainConfig,
) -> dict:
    """Generic full-batch Adam/MSE trainer with early stopping.

    ``predict`` maps an int sequence tensor to a (N,) prediction using
    ``trainable`` (and any frozen state captured in the closure). Returns a
    small history dict. Restores the parameters that achieved the best val MSE.
    """
    opt = torch.optim.Adam(trainable, lr=config.lr, weight_decay=config.weight_decay)
    best_val = float("inf")
    best_state = copy.deepcopy(owner.state_dict())
    best_epoch = -1
    since_improve = 0
    has_val = Xva.shape[0] > 0

    for epoch in range(config.max_epochs):
        owner.train()
        opt.zero_grad()
        pred = predict(Xtr)
        loss = F.mse_loss(pred, ytr)
        loss.backward()
        opt.step()

        owner.eval()
        with torch.no_grad():
            if has_val:
                val = float(F.mse_loss(predict(Xva), yva))
            else:
                val = float(loss)
        if val < best_val - 1e-9:
            best_val = val
            best_state = copy.deepcopy(owner.state_dict())
            best_epoch = epoch
            since_improve = 0
        else:
            since_improve += 1
            if since_improve >= config.patience:
                break

    owner.load_state_dict(best_state)
    return {"best_val_mse": best_val, "best_epoch": best_epoch, "epochs_ran": epoch + 1}


def _to_long(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(X)).long()


def _to_float(y: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(y)).to(torch.float32)


class FitnessModel:
    """Common interface: fit(split) -> history, predict(X) -> np.ndarray."""

    name = "base"

    def fit(self, split: Split) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @property
    def n_trainable_parameters(self) -> int:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# A. Pairwise (Potts functional form), fit supervised
# --------------------------------------------------------------------------- #


class PairwiseRegressor(FitnessModel):
    """Fields + pairwise couplings; the exact additive+pairwise ceiling.

    Reuses PottsPLMOptimizer purely for its (symmetric, diagonal-free) pairwise
    energy functional, but fits h and J by MSE to fitness (not by
    pseudo-likelihood). An intercept is added because fitness has a nonzero
    mean. Synthetic states in [0, S) are shifted to [1, S] so index 0 is the
    unused "gap" the Potts/GNN code expects.
    """

    name = "A:pairwise"

    def __init__(self, n_positions: int, n_states: int, config: TrainConfig | None = None):
        self.L = n_positions
        self.S = n_states
        self.Q = n_states + 1  # reserve index 0 as the never-used gap
        self.config = config or TrainConfig()
        torch.manual_seed(self.config.seed)
        self.potts = PottsPLMOptimizer(L=self.L, n_states=self.Q)
        self.bias = nn.Parameter(torch.zeros(1))

    def _raw(self, Xshift: torch.Tensor) -> torch.Tensor:
        # higher fitness <-> lower energy; -energy + bias is a full pairwise
        # regressor with intercept.
        return -self.potts.sequence_energy(Xshift) + self.bias

    def fit(self, split: Split) -> dict:
        torch.manual_seed(self.config.seed)
        Xtr = _to_long(split.train.X) + 1
        Xva = _to_long(split.val.X) + 1
        ytr = _to_float(split.train.y_obs)
        yva = _to_float(split.val.y_obs)
        owner = nn.Module()
        owner.potts = self.potts
        owner.register_parameter("bias", self.bias)
        trainable = list(self.potts.parameters()) + [self.bias]
        return _train_full_batch(trainable, self._raw, Xtr, ytr, Xva, yva, owner, self.config)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.potts.eval()
        with torch.no_grad():
            return self._raw(_to_long(X) + 1).numpy()

    @property
    def n_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.potts.parameters()) + 1


# --------------------------------------------------------------------------- #
# B. Potts + EpistasisGNN residual (the repo architecture, faithfully)
# --------------------------------------------------------------------------- #


class PottsGNNResidualRegressor(FitnessModel):
    """A frozen pairwise base plus the repo's EpistasisGNN residual.

    Mirrors scripts/run_gb1_benchmark: a pairwise base is trained and frozen,
    a top-k graph is built from its couplings, and the GNN emits a fixed Delta
    correction added through compute_corrected_sequence_energy. As established
    above, the resulting score is pairwise in the scored sequence.
    """

    name = "B:potts+gnn"

    def __init__(
        self,
        base: PairwiseRegressor,
        hidden_dim: int = 16,
        n_layers: int = 3,
        top_k: int = 4,
        config: TrainConfig | None = None,
    ):
        self.base = base
        self.L = base.L
        self.Q = base.Q
        self.config = config or TrainConfig()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.top_k = top_k

        # Freeze the trained base; the residual learns on top of it.
        for p in self.base.potts.parameters():
            p.requires_grad = False
        self.base.bias.requires_grad = False

        J_full = self.base.potts.get_symmetric_J()
        self.edge_index, self.edge_attr = build_topk_graph(
            J_full, top_k=min(top_k, self.L - 1), min_sequence_separation=1
        )
        torch.manual_seed(self.config.seed)
        self.gnn = EpistasisGNN(
            node_in_dim=self.Q, edge_in_dim=(self.Q - 1) ** 2,
            hidden_dim=hidden_dim, n_layers=n_layers, n_states=self.Q,
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def _raw(self, Xshift: torch.Tensor) -> torch.Tensor:
        Delta = self.gnn(self.base.potts.h, self.edge_index, self.edge_attr)
        corrected = compute_corrected_sequence_energy(Xshift, self.base.potts, Delta)
        return -corrected + self.bias

    def fit(self, split: Split) -> dict:
        torch.manual_seed(self.config.seed)
        Xtr = _to_long(split.train.X) + 1
        Xva = _to_long(split.val.X) + 1
        ytr = _to_float(split.train.y_obs)
        yva = _to_float(split.val.y_obs)
        owner = nn.Module()
        owner.gnn = self.gnn
        owner.register_parameter("bias", self.bias)
        trainable = list(self.gnn.parameters()) + [self.bias]
        return _train_full_batch(trainable, self._raw, Xtr, ytr, Xva, yva, owner, self.config)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.gnn.eval()
        with torch.no_grad():
            return self._raw(_to_long(X) + 1).numpy()

    @property
    def n_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.gnn.parameters()) + 1


# --------------------------------------------------------------------------- #
# C / D. MLP on one-hot (universal approximator) and a param-matched control
# --------------------------------------------------------------------------- #


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def mlp_param_count(in_dim: int, hidden: int, depth: int) -> int:
    """Trainable parameter count of _MLP(in_dim, hidden, depth)."""
    if depth == 0:
        return (in_dim + 1)
    total = (in_dim + 1) * hidden                  # first layer
    total += (depth - 1) * (hidden + 1) * hidden   # remaining hidden layers
    total += (hidden + 1)                          # output layer
    return total


def hidden_for_param_budget(in_dim: int, depth: int, target: int, max_hidden: int = 4096) -> int:
    """Smallest hidden width whose MLP param count is >= target (>=1)."""
    for hidden in range(1, max_hidden + 1):
        if mlp_param_count(in_dim, hidden, depth) >= target:
            return hidden
    return max_hidden


class MLPRegressor(FitnessModel):
    """From-scratch MLP on the flattened one-hot sequence (model C)."""

    name = "C:mlp"

    def __init__(
        self,
        n_positions: int,
        n_states: int,
        hidden_dim: int = 128,
        depth: int = 2,
        config: TrainConfig | None = None,
    ):
        self.L = n_positions
        self.S = n_states
        self.config = config or TrainConfig()
        self.in_dim = n_positions * n_states
        torch.manual_seed(self.config.seed)
        self.net = _MLP(self.in_dim, hidden_dim, depth)

    def _onehot(self, X: torch.Tensor) -> torch.Tensor:
        return F.one_hot(X, num_classes=self.S).reshape(X.shape[0], -1).to(torch.float32)

    def _raw(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(self._onehot(X))

    def fit(self, split: Split) -> dict:
        torch.manual_seed(self.config.seed)
        Xtr = _to_long(split.train.X)
        Xva = _to_long(split.val.X)
        ytr = _to_float(split.train.y_obs)
        yva = _to_float(split.val.y_obs)
        return _train_full_batch(
            list(self.net.parameters()), self._raw, Xtr, ytr, Xva, yva, self.net, self.config
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self._raw(_to_long(X)).numpy()

    @property
    def n_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


class ParameterMatchedMLP(MLPRegressor):
    """MLP (model D) whose parameter count is matched to a target (model B).

    Picks the hidden width so the MLP's trainable parameter count is the
    smallest value >= ``target_parameters``. Used to separate the GNN's graph
    structure from raw capacity: if D (no structure, same budget) matches or
    beats B, B's structure is not what helps.
    """

    name = "D:param-matched-mlp"

    def __init__(
        self,
        n_positions: int,
        n_states: int,
        target_parameters: int,
        depth: int = 2,
        config: TrainConfig | None = None,
    ):
        in_dim = n_positions * n_states
        hidden = hidden_for_param_budget(in_dim, depth, target_parameters)
        super().__init__(n_positions, n_states, hidden_dim=hidden, depth=depth, config=config)
        self.target_parameters = target_parameters
