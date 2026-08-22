
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from potts_core.msa_preprocessing import CHAR_TO_IDX, encode_msa
from potts_core.plm_optimizer import PottsPLMOptimizer
from gnn_residual.graph_construction import build_topk_graph, graph_summary
from gnn_residual.epistasis_gnn import EpistasisGNN
from gnn_residual.energy import compute_corrected_sequence_energy
from figures.structure_overlay import parse_pdb_ca_coordinates, compute_distance_matrix

DATA_DIR = _PROJECT_ROOT / "data"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
GB1_CSV_PATH = DATA_DIR / "GB1_Wu2016.csv"
GB1_PDB_PATH = DATA_DIR / "pdb_cache" / "1PGB.pdb"

GB1_WT_SEQUENCE = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
GB1_VARIABLE_POSITIONS_1INDEXED = [39, 40, 41, 54]
GB1_L = len(GB1_WT_SEQUENCE)


def load_gb1_csv(csv_path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    variants, fitness, count_input, count_selected = [], [], [], []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                fit = float(row["Fitness"])
            except (ValueError, KeyError):
                continue
            variants.append(row["Variants"])
            fitness.append(fit)
            count_input.append(float(row["Count input"]))
            count_selected.append(float(row["Count selected"]))

    return variants, np.array(fitness), np.array(count_input), np.array(count_selected)


def build_full_length_sequences(variants: list[str]) -> list[str]:
    positions_0indexed = [p - 1 for p in GB1_VARIABLE_POSITIONS_1INDEXED]
    sequences = []
    for variant in variants:
        seq_chars = list(GB1_WT_SEQUENCE)
        for pos, aa in zip(positions_0indexed, variant):
            seq_chars[pos] = aa
        sequences.append("".join(seq_chars))
    return sequences


def subsample_for_stage_a(
    sequences: list[str],
    count_selected: np.ndarray,
    n_samples: int,
    seed: int,
) -> tuple[list[str], torch.Tensor]:
    rng = np.random.default_rng(seed)
    valid_mask = count_selected > 0
    valid_indices = np.where(valid_mask)[0]

    probs = count_selected[valid_indices] / count_selected[valid_indices].sum()
    n_samples = min(n_samples, len(valid_indices))
    chosen = rng.choice(valid_indices, size=n_samples, replace=True, p=probs)

    chosen_sequences = [sequences[i] for i in chosen]
    chosen_weights = torch.tensor(count_selected[chosen], dtype=torch.float32)
    return chosen_sequences, chosen_weights


def train_potts_stage_a(
    sequences: list[str],
    weights: torch.Tensor,
    lambda_J: float,
    lambda_h: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> PottsPLMOptimizer:
    torch.manual_seed(seed)
    msa_indices = encode_msa(sequences)
    N = msa_indices.shape[0]

    model = PottsPLMOptimizer(L=GB1_L, n_states=21, lambda_J=lambda_J, lambda_h=lambda_h)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        perm = torch.randperm(N)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = model.loss(msa_indices[idx], weights[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        print(f"[stage-a] epoch {epoch + 1:3d}/{epochs} loss {epoch_loss / n_batches:.4f}")

    return model


def potts_only_prediction(
    potts_model: PottsPLMOptimizer,
    wt_indices: torch.LongTensor,
    mutant_indices: torch.LongTensor,
) -> torch.Tensor:
    with torch.no_grad():
        E_wt = potts_model.sequence_energy(wt_indices.unsqueeze(0))
        E_mut = potts_model.sequence_energy(mutant_indices)
    return -(E_mut - E_wt)


def gnn_augmented_prediction(
    gnn: EpistasisGNN,
    potts_model: PottsPLMOptimizer,
    edge_index: torch.LongTensor,
    edge_attr: torch.Tensor,
    wt_indices: torch.LongTensor,
    mutant_indices: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    Delta_full = gnn(potts_model.h, edge_index, edge_attr)
    E_wt = compute_corrected_sequence_energy(wt_indices.unsqueeze(0), potts_model, Delta_full)
    E_mut = compute_corrected_sequence_energy(mutant_indices, potts_model, Delta_full)
    return -(E_mut - E_wt), Delta_full


def train_gnn_stage_b(
    gnn: EpistasisGNN,
    potts_model: PottsPLMOptimizer,
    edge_index: torch.LongTensor,
    edge_attr: torch.Tensor,
    wt_indices: torch.LongTensor,
    train_mutants: torch.LongTensor,
    train_fitness: torch.Tensor,
    val_mutants: torch.LongTensor,
    val_fitness: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> list[float]:
    optimizer = torch.optim.Adam(gnn.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        predicted, _ = gnn_augmented_prediction(
            gnn, potts_model, edge_index, edge_attr, wt_indices, train_mutants
        )
        loss = torch.nn.functional.mse_loss(predicted, train_fitness)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gnn.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 10 == 0 or epoch == 0:
            with torch.no_grad():
                val_pred, _ = gnn_augmented_prediction(
                    gnn, potts_model, edge_index, edge_attr, wt_indices, val_mutants
                )
                val_loss = torch.nn.functional.mse_loss(val_pred, val_fitness).item()
            print(f"[stage-b] epoch {epoch + 1:3d}/{epochs} train_loss {loss.item():.4f} "
                  f"val_loss {val_loss:.4f}")

    return losses


def transform_fitness(fitness: torch.Tensor) -> torch.Tensor:
    return torch.log1p(torch.clamp(fitness, min=0.0))


def report_correlation(name: str, predicted: torch.Tensor, observed: torch.Tensor) -> tuple[float, float]:
    pred_np = predicted.detach().numpy()
    obs_np = observed.detach().numpy() if torch.is_tensor(observed) else observed
    rho, _ = spearmanr(pred_np, obs_np)
    r, _ = pearsonr(pred_np, obs_np)
    print(f"[benchmark] {name}: Spearman={rho:.4f}  Pearson={r:.4f}")
    return rho, r


def structural_overlap_report(J_full: torch.Tensor) -> None:
    chain = parse_pdb_ca_coordinates(GB1_PDB_PATH, chain_id="A")
    D = compute_distance_matrix(chain.coordinates)
    resnum_to_idx = {r: i for i, r in enumerate(chain.residue_numbers)}

    print("\n[structure] GB1 epistatic quartet (39,40,41,54): "
          "3D distance vs learned |J_ij| coupling strength")
    print(f"{'pair':>10} {'dist(A)':>10} {'<8A contact':>12} {'|J_ij|_F':>12}")
    positions_0idx = [p - 1 for p in GB1_VARIABLE_POSITIONS_1INDEXED]
    for a in range(len(GB1_VARIABLE_POSITIONS_1INDEXED)):
        for b in range(a + 1, len(GB1_VARIABLE_POSITIONS_1INDEXED)):
            pi, pj = GB1_VARIABLE_POSITIONS_1INDEXED[a], GB1_VARIABLE_POSITIONS_1INDEXED[b]
            i0, j0 = positions_0idx[a], positions_0idx[b]
            dist = D[resnum_to_idx[pi], resnum_to_idx[pj]]
            is_contact = dist < 8.0
            coupling_strength = torch.sqrt((J_full[i0, j0, 1:, 1:] ** 2).sum()).item()
            print(f"{pi:>4}-{pj:<5} {dist:>10.2f} {str(is_contact):>12} {coupling_strength:>12.4f}")


def main():
    parser = argparse.ArgumentParser(description="GB1 ProteinGym-style real DMS benchmark")
    parser.add_argument("--lambda-J", type=float, default=0.1, dest="lambda_J")
    parser.add_argument("--lambda-h", type=float, default=0.05, dest="lambda_h")
    parser.add_argument("--stage-a-epochs", type=int, default=15)
    parser.add_argument("--stage-a-batch-size", type=int, default=512)
    parser.add_argument("--stage-a-lr", type=float, default=0.05)
    parser.add_argument("--stage-a-n-samples", type=int, default=20000)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-sequence-separation", type=int, default=1)
    parser.add_argument("--gnn-hidden-dim", type=int, default=32)
    parser.add_argument("--gnn-n-layers", type=int, default=3)
    parser.add_argument("--stage-b-epochs", type=int, default=100)
    parser.add_argument("--stage-b-lr", type=float, default=1e-2)
    parser.add_argument("--stage-b-weight-decay", type=float, default=1e-4)
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-retrain-potts", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[data] loading real GB1 DMS data from {GB1_CSV_PATH}")
    variants, fitness, count_input, count_selected = load_gb1_csv(GB1_CSV_PATH)
    print(f"[data] {len(variants)} real experimental variants loaded (Wu et al. 2016)")

    sequences = build_full_length_sequences(variants)
    wt_indices = encode_msa([GB1_WT_SEQUENCE])[0]

    checkpoint_path = CHECKPOINT_DIR / f"potts_plm_GB1_L{GB1_L}_lambdaJ{str(args.lambda_J).replace('.', 'p')}.pt"

    if checkpoint_path.exists() and not args.force_retrain_potts:
        print(f"[stage-a] loading cached checkpoint from {checkpoint_path}")
        potts_model = PottsPLMOptimizer(L=GB1_L, n_states=21, lambda_J=args.lambda_J, lambda_h=args.lambda_h)
        potts_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    else:
        print(f"[stage-a] subsampling {args.stage_a_n_samples} sequences (weighted by Count selected)")
        stage_a_sequences, stage_a_weights = subsample_for_stage_a(
            sequences, count_selected, args.stage_a_n_samples, args.seed
        )
        potts_model = train_potts_stage_a(
            stage_a_sequences, stage_a_weights,
            args.lambda_J, args.lambda_h,
            args.stage_a_epochs, args.stage_a_batch_size, args.stage_a_lr, args.seed,
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(potts_model.state_dict(), checkpoint_path)
        print(f"[stage-a] checkpoint saved to {checkpoint_path}")

    for p in potts_model.parameters():
        p.requires_grad = False

    J_full = potts_model.get_symmetric_J()
    structural_overlap_report(J_full)

    edge_index, edge_attr = build_topk_graph(
        J_full, top_k=args.top_k, min_sequence_separation=args.min_sequence_separation
    )
    summary = graph_summary(edge_index, L=GB1_L)
    print(f"\n[graph] {summary['n_nodes']} nodes, {summary['n_edges_undirected']} undirected edges "
          f"(density={summary['density']:.3f})")

    print(f"\n[data] selecting real held-out train/val split (n_train={args.n_train}, n_val={args.n_val})")
    valid_mask = count_input > 0
    valid_indices = np.where(valid_mask)[0]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(valid_indices)
    train_idx = valid_indices[:args.n_train]
    val_idx = valid_indices[args.n_train:args.n_train + args.n_val]

    train_mutants = encode_msa([sequences[i] for i in train_idx])
    val_mutants = encode_msa([sequences[i] for i in val_idx])
    train_fitness = transform_fitness(torch.tensor(fitness[train_idx], dtype=torch.float32))
    val_fitness = transform_fitness(torch.tensor(fitness[val_idx], dtype=torch.float32))
    print(f"[data] target scale: log1p(fitness) (see transform_fitness docstring for rationale)")

    print(f"\n[benchmark] === BASELINE: Potts-only (frozen, no GNN) ===")
    potts_val_pred = potts_only_prediction(potts_model, wt_indices, val_mutants)
    potts_rho, potts_r = report_correlation("Potts-only (val)", potts_val_pred, val_fitness)

    print(f"\n[stage-b] training EpistasisGNN on real experimental fitness")
    gnn = EpistasisGNN(
        node_in_dim=21, edge_in_dim=400,
        hidden_dim=args.gnn_hidden_dim, n_layers=args.gnn_n_layers, n_states=21,
    )
    train_gnn_stage_b(
        gnn, potts_model, edge_index, edge_attr, wt_indices,
        train_mutants, train_fitness, val_mutants, val_fitness,
        args.stage_b_epochs, args.stage_b_lr, args.stage_b_weight_decay,
    )

    print(f"\n[benchmark] === ABLATION: Potts + GNN residual ===")
    gnn_val_pred, Delta_full_final = gnn_augmented_prediction(
        gnn, potts_model, edge_index, edge_attr, wt_indices, val_mutants
    )
    gnn_rho, gnn_r = report_correlation("Potts+GNN (val)", gnn_val_pred, val_fitness)

    print(f"\n[benchmark] === SUMMARY ===")
    print(f"{'Model':<20} {'Spearman':>10} {'Pearson':>10}")
    print(f"{'Potts-only':<20} {potts_rho:>10.4f} {potts_r:>10.4f}")
    print(f"{'Potts+GNN':<20} {gnn_rho:>10.4f} {gnn_r:>10.4f}")
    print(f"{'Delta (GNN gain)':<20} {gnn_rho - potts_rho:>10.4f} {gnn_r - potts_r:>10.4f}")


if __name__ == "__main__":
    main()
