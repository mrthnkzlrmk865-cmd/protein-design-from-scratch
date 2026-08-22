
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from scipy.stats import spearmanr

from potts_core.msa_preprocessing import load_and_encode_msa
from potts_core.plm_optimizer import PottsPLMOptimizer
from gnn_residual.graph_construction import build_topk_graph, graph_summary
from gnn_residual.epistasis_gnn import EpistasisGNN
from gnn_residual.energy import (
    compute_corrected_sequence_energy,
    generate_hidden_coupling_tensor,
    sample_random_mutants,
    synthetic_fitness,
)

DATA_DIR = _PROJECT_ROOT / "data"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
MSA_PATH = DATA_DIR / "PF02826.faa"


def load_frozen_potts_model(checkpoint_path: Path, L: int, n_states: int,
                              lambda_J: float, lambda_h: float) -> PottsPLMOptimizer:
    model = PottsPLMOptimizer(L=L, n_states=n_states, lambda_J=lambda_J, lambda_h=lambda_h)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


def load_dms_csv(csv_path: Path, wt_sequence: torch.LongTensor, char_to_idx: dict) -> tuple[torch.LongTensor, torch.Tensor]:
    import csv as csv_module

    mutant_seqs = []
    fitness_values = []

    with open(csv_path, "r") as f:
        reader = csv_module.DictReader(f)
        for row in reader:
            seq = wt_sequence.clone()
            for token in row["mutant"].split(":"):
                token = token.strip()
                wt_aa, pos_str, mut_aa = token[0], token[1:-1], token[-1]
                pos = int(pos_str) - 1
                seq[pos] = char_to_idx.get(mut_aa, 0)
            mutant_seqs.append(seq)
            fitness_values.append(float(row["fitness"]))

    return torch.stack(mutant_seqs), torch.tensor(fitness_values, dtype=torch.float32)


def build_synthetic_training_data(
    wt_sequence: torch.LongTensor,
    edge_index: torch.LongTensor,
    potts_model: PottsPLMOptimizer,
    n_train: int,
    n_val: int,
    hidden_magnitude: float,
    hidden_rank: int,
    seed: int,
) -> tuple[torch.LongTensor, torch.Tensor, torch.LongTensor, torch.Tensor, torch.Tensor]:
    hidden_J = generate_hidden_coupling_tensor(
        L=wt_sequence.shape[0], n_states=potts_model.n_states,
        edge_index=edge_index, magnitude=hidden_magnitude, rank=hidden_rank, seed=123,
    )

    all_mutants = sample_random_mutants(
        wt_sequence, edge_index, n_mutants=n_train + n_val,
        n_states=potts_model.n_states, n_mutations_per_sequence=2, seed=seed,
    )
    train_mutants = all_mutants[:n_train]
    val_mutants = all_mutants[n_train:]

    fitness_wt = synthetic_fitness(wt_sequence.unsqueeze(0), potts_model, hidden_J)

    fitness_train = synthetic_fitness(train_mutants, potts_model, hidden_J) - fitness_wt
    fitness_val = synthetic_fitness(val_mutants, potts_model, hidden_J) - fitness_wt

    return train_mutants, fitness_train, val_mutants, fitness_val, hidden_J


def train_gnn(
    gnn: EpistasisGNN,
    potts_model: PottsPLMOptimizer,
    edge_index: torch.LongTensor,
    edge_attr: torch.Tensor,
    wt_sequence: torch.LongTensor,
    train_mutants: torch.LongTensor,
    train_targets: torch.Tensor,
    val_mutants: torch.LongTensor,
    val_targets: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> list[float]:
    optimizer = torch.optim.Adam(gnn.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        Delta_full = gnn(potts_model.h, edge_index, edge_attr)

        E_wt = compute_corrected_sequence_energy(wt_sequence.unsqueeze(0), potts_model, Delta_full)
        E_mut = compute_corrected_sequence_energy(train_mutants, potts_model, Delta_full)
        predicted_delta_E = E_mut - E_wt

        loss = torch.nn.functional.mse_loss(-predicted_delta_E, train_targets)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 10 == 0 or epoch == 0:
            with torch.no_grad():
                E_val = compute_corrected_sequence_energy(val_mutants, potts_model, Delta_full)
                predicted_val = E_val - E_wt
                val_loss = torch.nn.functional.mse_loss(-predicted_val, val_targets).item()
            print(f"[training] epoch {epoch + 1:3d}/{epochs} train_loss {loss.item():.4f} "
                  f"val_loss {val_loss:.4f}")

    return losses


def evaluate_gnn(
    gnn: EpistasisGNN,
    potts_model: PottsPLMOptimizer,
    edge_index: torch.LongTensor,
    edge_attr: torch.Tensor,
    wt_sequence: torch.LongTensor,
    val_mutants: torch.LongTensor,
    val_targets: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        Delta_full = gnn(potts_model.h, edge_index, edge_attr)
        E_wt = compute_corrected_sequence_energy(wt_sequence.unsqueeze(0), potts_model, Delta_full)
        E_val = compute_corrected_sequence_energy(val_mutants, potts_model, Delta_full)
        predicted_delta_E = E_val - E_wt

    rho, _ = spearmanr((-predicted_delta_E).numpy(), val_targets.numpy())
    return rho, Delta_full


def compare_learned_vs_hidden_coupling(
    Delta_full: torch.Tensor,
    hidden_J: torch.Tensor,
    edge_index: torch.LongTensor,
) -> float:
    src, dst = edge_index[0], edge_index[1]
    learned_values = Delta_full[src, dst].flatten().detach().numpy()
    hidden_values = hidden_J[src, dst].flatten().numpy()
    correlation = np.corrcoef(learned_values, hidden_values)[0, 1]
    return float(correlation)


def main():
    parser = argparse.ArgumentParser(
        description="Faz 3: EpistasisGNN residual katmani icin iki-asamali egitim"
    )
    parser.add_argument("--potts-checkpoint", type=Path,
                         default=CHECKPOINT_DIR / "potts_plm_PF02826_L178_lambdaJ0p1_lambdaH0p05.pt")
    parser.add_argument("--msa-path", type=Path, default=MSA_PATH)
    parser.add_argument("--lambda-J", type=float, default=0.1, dest="lambda_J")
    parser.add_argument("--lambda-h", type=float, default=0.05, dest="lambda_h")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-sequence-separation", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4, dest="weight_decay")
    parser.add_argument("--dms-csv", type=Path, default=None)
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-val", type=int, default=300)
    parser.add_argument("--hidden-magnitude", type=float, default=2.0)
    parser.add_argument("--hidden-rank", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-checkpoint", type=Path,
                         default=CHECKPOINT_DIR / "epistasis_gnn_PF02826.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    print(f"[preprocessing] loading MSA from {args.msa_path}")
    msa = load_and_encode_msa(args.msa_path, remove_inserts=True)
    print(f"[preprocessing] N={msa.N}, L={msa.L}")

    print(f"[stage-a] loading frozen Potts checkpoint from {args.potts_checkpoint}")
    potts_model = load_frozen_potts_model(
        args.potts_checkpoint, msa.L, 21, args.lambda_J, args.lambda_h
    )
    n_frozen = sum(1 for p in potts_model.parameters() if not p.requires_grad)
    n_total = sum(1 for p in potts_model.parameters())
    print(f"[stage-a] {n_frozen}/{n_total} Potts parameter tensors frozen (requires_grad=False)")

    J_full = potts_model.get_symmetric_J()
    edge_index, edge_attr = build_topk_graph(
        J_full, top_k=args.top_k, min_sequence_separation=args.min_sequence_separation
    )
    summary = graph_summary(edge_index, L=msa.L)
    print(f"[graph] {summary['n_nodes']} nodes, {summary['n_edges_undirected']} undirected edges "
          f"(density={summary['density']:.3f}, degree {summary['min_degree']}-{summary['max_degree']})")

    print(f"[stage-b] building EpistasisGNN (hidden_dim={args.hidden_dim}, n_layers={args.n_layers})")
    gnn = EpistasisGNN(
        node_in_dim=21, edge_in_dim=20 * 20,
        hidden_dim=args.hidden_dim, n_layers=args.n_layers, n_states=21,
    )
    n_gnn_params = sum(p.numel() for p in gnn.parameters())
    print(f"[stage-b] GNN parameter count: {n_gnn_params:,}")

    wt_sequence = msa.indices[0]

    if args.dms_csv is not None:
        from potts_core.msa_preprocessing import CHAR_TO_IDX
        print(f"[data] loading real DMS data from {args.dms_csv}")
        all_mutants, all_fitness = load_dms_csv(args.dms_csv, wt_sequence, CHAR_TO_IDX)
        n_train = min(args.n_train, len(all_mutants) - args.n_val)
        train_mutants, train_targets = all_mutants[:n_train], all_fitness[:n_train]
        val_mutants, val_targets = all_mutants[n_train:n_train + args.n_val], all_fitness[n_train:n_train + args.n_val]
        hidden_J = None
        print(f"[data] {len(train_mutants)} train / {len(val_mutants)} val real mutants loaded")
    else:
        print("[data] no --dms-csv provided -- using SYNTHETIC hidden-coupling recovery task")
        print("[data] this validates pipeline correctness, NOT real biological fitness")
        train_mutants, train_targets, val_mutants, val_targets, hidden_J = build_synthetic_training_data(
            wt_sequence, edge_index, potts_model,
            n_train=args.n_train, n_val=args.n_val,
            hidden_magnitude=args.hidden_magnitude, hidden_rank=args.hidden_rank, seed=args.seed,
        )
        print(f"[data] {len(train_mutants)} train / {len(val_mutants)} val synthetic mutants generated")

    print(f"\n[training] starting {args.epochs}-epoch supervised training")
    losses = train_gnn(
        gnn, potts_model, edge_index, edge_attr, wt_sequence,
        train_mutants, train_targets, val_mutants, val_targets,
        args.epochs, args.lr, args.weight_decay,
    )
    print(f"[training] loss: {losses[0]:.4f} -> {losses[-1]:.4f}")

    val_rho, Delta_full = evaluate_gnn(
        gnn, potts_model, edge_index, edge_attr, wt_sequence, val_mutants, val_targets
    )
    print(f"\n[evaluation] validation Spearman correlation (predicted vs target fitness): {val_rho:.4f}")

    if hidden_J is not None:
        recovery_corr = compare_learned_vs_hidden_coupling(Delta_full, hidden_J, edge_index)
        print(f"[evaluation] learned Delta_ij vs injected hidden_J correlation "
              f"(signal recovery check): {recovery_corr:.4f}")

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(gnn.state_dict(), args.output_checkpoint)
    print(f"\n[checkpoint] GNN weights saved to {args.output_checkpoint}")


if __name__ == "__main__":
    main()
