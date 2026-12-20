
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from potts_core.msa_preprocessing import encode_msa
from potts_core.plm_optimizer import PottsPLMOptimizer
from gnn_residual.graph_construction import build_topk_graph
from gnn_residual.epistasis_gnn import EpistasisGNN
from figures.structure_overlay import parse_pdb_ca_coordinates, compute_distance_matrix
from scripts.run_gb1_benchmark import (
    load_gb1_csv,
    build_full_length_sequences,
    transform_fitness,
    potts_only_prediction,
    gnn_augmented_prediction,
    train_gnn_stage_b,
    GB1_CSV_PATH,
    GB1_PDB_PATH,
    GB1_WT_SEQUENCE,
    GB1_VARIABLE_POSITIONS_1INDEXED,
    CHECKPOINT_DIR,
)

OUTPUT_DIR = _PROJECT_ROOT / "figures"


def plot_prediction_scatter(
    potts_pred: np.ndarray,
    gnn_pred: np.ndarray,
    observed: np.ndarray,
    output_path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, pred, title in zip(
        axes, [potts_pred, gnn_pred], ["Potts-only", "Potts + GNN Residual"]
    ):
        rho, _ = spearmanr(pred, observed)
        r, _ = pearsonr(pred, observed)
        ax.scatter(observed, pred, s=6, alpha=0.25, color="#1f77b4", edgecolors="none")
        ax.set_xlabel("Experimental log1p(Fitness)")
        ax.set_ylabel("Predicted -delta_E (model)")
        ax.set_title(f"{title}\nSpearman={rho:.3f}  Pearson={r:.3f}")

        z = np.polyfit(observed, pred, 1)
        x_line = np.linspace(observed.min(), observed.max(), 100)
        ax.plot(x_line, np.polyval(z, x_line), color="#d62728", linewidth=1.5,
                 label="linear fit")
        ax.legend(fontsize=8)

    fig.suptitle("GB1 Held-Out Validation: Predicted vs Experimental Fitness "
                  "(Wu et al. 2016, N=2000)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_loss_curves(stage_b_train_losses: list[float], output_path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(range(1, len(stage_b_train_losses) + 1), stage_b_train_losses,
            color="#2ca02c", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE Loss (log1p-fitness scale)")
    ax.set_title("Stage B: EpistasisGNN Training Loss Curve (GB1)")
    ax.grid(alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_epistatic_quartet_heatmap(
    J_full: torch.Tensor,
    Delta_full: torch.Tensor,
    output_path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    positions = GB1_VARIABLE_POSITIONS_1INDEXED
    positions_0idx = [p - 1 for p in positions]
    n = len(positions)

    chain = parse_pdb_ca_coordinates(GB1_PDB_PATH, chain_id="A")
    D = compute_distance_matrix(chain.coordinates)
    resnum_to_idx = {r: i for i, r in enumerate(chain.residue_numbers)}

    J_strength = np.zeros((n, n))
    Delta_strength = np.zeros((n, n))
    dist_matrix = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            i0, j0 = positions_0idx[a], positions_0idx[b]
            J_strength[a, b] = torch.sqrt((J_full[i0, j0, 1:, 1:] ** 2).sum()).item()
            Delta_strength[a, b] = torch.sqrt((Delta_full[i0, j0] ** 2).sum()).item()
            dist_matrix[a, b] = D[resnum_to_idx[positions[a]], resnum_to_idx[positions[b]]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = [str(p) for p in positions]

    for ax, matrix, title, cmap in zip(
        axes,
        [dist_matrix, J_strength, Delta_strength],
        ["3D Ca-Ca Distance (A)", "Frozen Potts |J_ij|_F", "Learned GNN |Delta_ij|_F"],
        ["viridis_r", "Reds", "Reds"],
    ):
        im = ax.imshow(matrix, cmap=cmap)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_title(title, fontsize=10)
        for a in range(n):
            for b in range(n):
                if a != b:
                    ax.text(b, a, f"{matrix[a,b]:.2f}", ha="center", va="center",
                             fontsize=8, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle("GB1 Epistatic Quartet (V39, D40, G41, V54): "
                  "Structure vs Learned Coupling", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    print("[setup] loading frozen Potts GB1 checkpoint")
    potts_model = PottsPLMOptimizer(L=56, n_states=21, lambda_J=0.1, lambda_h=0.05)
    checkpoint_path = CHECKPOINT_DIR / "potts_plm_GB1_L56_lambdaJ0p1.pt"
    potts_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    for p in potts_model.parameters():
        p.requires_grad = False

    J_full = potts_model.get_symmetric_J()
    edge_index, edge_attr = build_topk_graph(J_full, top_k=3, min_sequence_separation=1)

    wt_indices = encode_msa([GB1_WT_SEQUENCE])[0]
    variants, fitness, count_input, count_selected = load_gb1_csv(GB1_CSV_PATH)
    sequences = build_full_length_sequences(variants)

    torch.manual_seed(0)
    np.random.seed(0)
    valid_mask = count_input > 0
    valid_indices = np.where(valid_mask)[0]
    rng = np.random.default_rng(0)
    rng.shuffle(valid_indices)
    n_train, n_val = 5000, 2000
    train_idx = valid_indices[:n_train]
    val_idx = valid_indices[n_train:n_train + n_val]

    train_mutants = encode_msa([sequences[i] for i in train_idx])
    val_mutants = encode_msa([sequences[i] for i in val_idx])
    train_fitness = transform_fitness(torch.tensor(fitness[train_idx], dtype=torch.float32))
    val_fitness = transform_fitness(torch.tensor(fitness[val_idx], dtype=torch.float32))

    print("[setup] training EpistasisGNN (reproducing run_gb1_benchmark.py Stage B)")
    gnn = EpistasisGNN(node_in_dim=21, edge_in_dim=400, hidden_dim=32, n_layers=3, n_states=21)
    stage_b_losses = train_gnn_stage_b(
        gnn, potts_model, edge_index, edge_attr, wt_indices,
        train_mutants, train_fitness, val_mutants, val_fitness,
        epochs=100, lr=1e-3, weight_decay=1e-4,
    )

    potts_pred = potts_only_prediction(potts_model, wt_indices, val_mutants).numpy()
    gnn_pred, Delta_full = gnn_augmented_prediction(
        gnn, potts_model, edge_index, edge_attr, wt_indices, val_mutants
    )
    gnn_pred = gnn_pred.detach().numpy()
    observed = val_fitness.numpy()

    print("\n[visualization] generating prediction scatter plot")
    scatter_path = plot_prediction_scatter(
        potts_pred, gnn_pred, observed, OUTPUT_DIR / "gb1_prediction_scatter.png"
    )
    print(f"[visualization] saved: {scatter_path}")

    print("[visualization] generating loss curve plot")
    loss_path = plot_loss_curves(stage_b_losses, OUTPUT_DIR / "gb1_loss_curve.png")
    print(f"[visualization] saved: {loss_path}")

    print("[visualization] generating epistatic quartet heatmap")
    heatmap_path = plot_epistatic_quartet_heatmap(
        J_full, Delta_full, OUTPUT_DIR / "gb1_epistatic_quartet_heatmap.png"
    )
    print(f"[visualization] saved: {heatmap_path}")


if __name__ == "__main__":
    main()
