from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

_PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT_FOR_IMPORTS))

import numpy as np
import torch

from potts_core.msa_preprocessing import load_and_encode_msa
from potts_core.plm_optimizer import PottsPLMOptimizer
from potts_core.reweighting import calculate_sequence_weights
from figures.structure_overlay import (
    fetch_pdb_structure,
    parse_pdb_ca_coordinates,
    compute_distance_matrix,
    map_msa_columns_to_pdb_residues,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MSA_PATH = DATA_DIR / "PF02826.faa"
MSA_URL = (
    "https://raw.githubusercontent.com/KIT-MBS/pydca/master/"
    "tests/tests_input/PF02826.faa"
)
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
PDB_ID = "2NAD"
PDB_CHAIN = "A"
CONTACT_THRESHOLD_ANGSTROM = 8.0
MIN_SEQUENCE_SEPARATION = 4
LAMBDA_J_DEFAULT = 0.1
LAMBDA_H_DEFAULT = 0.05
EPISTATIC_REGION_START_RESIDUE = 85
EPISTATIC_REGION_END_RESIDUE = 145


def download_msa_if_missing(url: str = MSA_URL, dest: Path = MSA_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    urllib.request.urlretrieve(url, dest)
    return dest


def build_checkpoint_path(L: int, lambda_J: float, lambda_h: float) -> Path:
    lambda_J_tag = str(lambda_J).replace(".", "p")
    lambda_h_tag = str(lambda_h).replace(".", "p")
    filename = f"potts_plm_L{L}_lambdaJ{lambda_J_tag}_lambdaH{lambda_h_tag}.pt"
    return CHECKPOINT_DIR / filename


def train_potts_model(
    msa_indices: torch.LongTensor,
    weights: torch.Tensor,
    L: int,
    n_states: int,
    lambda_J: float,
    lambda_h: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> PottsPLMOptimizer:
    torch.manual_seed(seed)
    model = PottsPLMOptimizer(L=L, n_states=n_states, lambda_J=lambda_J, lambda_h=lambda_h)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    N = msa_indices.shape[0]

    for epoch in range(epochs):
        permutation = torch.randperm(N)
        for start in range(0, N, batch_size):
            batch_idx = permutation[start:start + batch_size]
            optimizer.zero_grad()
            loss = model.loss(msa_indices[batch_idx], weights[batch_idx])
            loss.backward()
            optimizer.step()
        print(f"[training] epoch {epoch + 1}/{epochs} loss {loss.item():.4f}")

    return model


def load_or_train_potts_model(
    msa_indices: torch.LongTensor,
    weights: torch.Tensor,
    L: int,
    n_states: int,
    lambda_J: float,
    lambda_h: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    force_retrain: bool,
) -> PottsPLMOptimizer:
    checkpoint_path = build_checkpoint_path(L, lambda_J, lambda_h)
    model = PottsPLMOptimizer(L=L, n_states=n_states, lambda_J=lambda_J, lambda_h=lambda_h)

    if checkpoint_path.exists() and not force_retrain:
        print(f"[model] loading cached checkpoint from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model

    print("[model] no valid checkpoint found, training from scratch")
    model = train_potts_model(
        msa_indices, weights, L, n_states, lambda_J, lambda_h, epochs, batch_size, lr, seed
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"[model] checkpoint saved to {checkpoint_path}")
    return model


def compute_apc_corrected_frobenius_scores(J_full: torch.Tensor) -> np.ndarray:
    L = J_full.shape[0]
    J_no_gap = J_full[:, :, 1:, 1:]
    frobenius_norm = torch.sqrt((J_no_gap ** 2).sum(dim=(-1, -2)))
    frobenius_norm.fill_diagonal_(0.0)

    row_mean = frobenius_norm.sum(dim=1) / (L - 1)
    overall_mean = frobenius_norm.sum() / (L * (L - 1))
    average_product_correction = torch.outer(row_mean, row_mean) / overall_mean

    corrected_norm = frobenius_norm - average_product_correction
    corrected_norm.fill_diagonal_(0.0)
    return corrected_norm.detach().numpy()


def normalize_score_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix_min = matrix.min()
    matrix_max = matrix.max()
    if matrix_max - matrix_min < 1e-12:
        return np.zeros_like(matrix)
    return (matrix - matrix_min) / (matrix_max - matrix_min)


def build_binary_contact_matrix(distance_matrix: np.ndarray, threshold: float) -> np.ndarray:
    return (distance_matrix < threshold).astype(np.float64)


def extract_mapped_submatrices(
    CN_scores: np.ndarray,
    col_to_pdbresnum: dict[int, int],
    pdb_distance_matrix: np.ndarray,
    pdb_residue_numbers: list[int],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    resnum_to_pdbidx = {resnum: idx for idx, resnum in enumerate(pdb_residue_numbers)}
    sorted_columns = sorted(col_to_pdbresnum.keys())
    ordered_pdb_residues = [col_to_pdbresnum[c] for c in sorted_columns]

    n = len(ordered_pdb_residues)
    if n == 0:
        raise ValueError("No MSA columns could be mapped to PDB residues.")

    predicted_submatrix = np.zeros((n, n), dtype=np.float64)
    distance_submatrix = np.zeros((n, n), dtype=np.float64)

    for a in range(n):
        col_a = sorted_columns[a]
        pdb_a = ordered_pdb_residues[a]
        idx_a = resnum_to_pdbidx[pdb_a]
        for b in range(n):
            col_b = sorted_columns[b]
            pdb_b = ordered_pdb_residues[b]
            idx_b = resnum_to_pdbidx[pdb_b]
            predicted_submatrix[a, b] = CN_scores[col_a, col_b]
            distance_submatrix[a, b] = pdb_distance_matrix[idx_a, idx_b]

    return predicted_submatrix, distance_submatrix, ordered_pdb_residues


def find_epistatic_region_bounds(
    ordered_pdb_residues: list[int],
    region_start: int,
    region_end: int,
) -> tuple[int, int] | None:
    indices_in_region = [
        idx for idx, resnum in enumerate(ordered_pdb_residues)
        if region_start <= resnum <= region_end
    ]
    if not indices_in_region:
        return None
    return min(indices_in_region), max(indices_in_region)


def plot_split_heatmap(
    predicted_submatrix: np.ndarray,
    distance_submatrix: np.ndarray,
    ordered_pdb_residues: list[int],
    contact_threshold: float,
    min_sequence_separation: int,
    region_start: int,
    region_end: int,
    output_path: Path,
) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    n = len(ordered_pdb_residues)
    normalized_predicted = normalize_score_matrix(predicted_submatrix)
    binary_contacts = build_binary_contact_matrix(distance_submatrix, contact_threshold)

    residue_i_grid, residue_j_grid = np.meshgrid(
        np.arange(n), np.arange(n), indexing="ij"
    )
    sequence_separation = np.abs(
        np.subtract.outer(ordered_pdb_residues, ordered_pdb_residues)
    )
    trivial_neighbor_mask = sequence_separation < min_sequence_separation

    upper_triangle_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    lower_triangle_mask = np.tril(np.ones((n, n), dtype=bool), k=-1)

    predicted_display = np.ma.masked_where(
        ~upper_triangle_mask | trivial_neighbor_mask, normalized_predicted
    )
    contact_display = np.ma.masked_where(
        ~lower_triangle_mask | trivial_neighbor_mask, binary_contacts
    )

    predicted_masked_values = predicted_display.compressed()
    if predicted_masked_values.size > 0:
        display_vmax = float(np.percentile(predicted_masked_values, 98))
        display_vmax = max(display_vmax, 1e-6)
    else:
        display_vmax = 1.0

    fig, ax = plt.subplots(figsize=(11, 10))

    predicted_image = ax.imshow(
        predicted_display, cmap="viridis", vmin=0.0, vmax=display_vmax, origin="upper"
    )
    contact_image = ax.imshow(
        contact_display, cmap="Greys", vmin=0.0, vmax=1.0, origin="upper"
    )

    ax.plot([0, n - 1], [0, n - 1], color="black", linewidth=1.0)

    region_bounds = find_epistatic_region_bounds(
        ordered_pdb_residues, region_start, region_end
    )
    if region_bounds is not None:
        lo, hi = region_bounds
        width = hi - lo + 1
        rectangle = patches.Rectangle(
            (lo - 0.5, lo - 0.5), width, width,
            fill=False, edgecolor="orange", linewidth=2.0, linestyle="dashed",
        )
        ax.add_patch(rectangle)
        ax.text(
            lo, hi + 2, f"Epistatic Region ({region_start}-{region_end})",
            color="orange", fontsize=9, fontweight="bold",
        )

    tick_step = max(1, n // 12)
    tick_positions = list(range(0, n, tick_step))
    tick_labels = [str(ordered_pdb_residues[i]) for i in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=90)
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels)

    ax.set_xlabel("PDB Residue Number")
    ax.set_ylabel("PDB Residue Number")
    ax.set_title(
        f"Coupling Score vs Experimental Contact Split Heatmap\n"
        f"Upper Triangle: Normalized APC-Corrected Coupling Score "
        f"(display clipped at 98th percentile)\n"
        f"Lower Triangle: Experimental Contact (< {contact_threshold} A)",
        fontsize=11,
    )

    predicted_colorbar = fig.colorbar(predicted_image, ax=ax, fraction=0.045, pad=0.04)
    predicted_colorbar.set_label("Normalized Coupling Score")

    contact_colorbar = fig.colorbar(contact_image, ax=ax, fraction=0.045, pad=0.12)
    contact_colorbar.set_label("Experimental Contact (Binary)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.12, right=0.86, top=0.86, bottom=0.12)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Compute APC-corrected Potts coupling scores and render a split heatmap "
                    "against experimental PDB contacts."
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lambda-J", type=float, default=LAMBDA_J_DEFAULT, dest="lambda_J")
    parser.add_argument("--lambda-h", type=float, default=LAMBDA_H_DEFAULT, dest="lambda_h")
    parser.add_argument("--theta", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pdb-id", type=str, default=PDB_ID)
    parser.add_argument("--pdb-chain", type=str, default=PDB_CHAIN)
    parser.add_argument("--contact-threshold", type=float, default=CONTACT_THRESHOLD_ANGSTROM)
    parser.add_argument("--min-sequence-separation", type=int, default=MIN_SEQUENCE_SEPARATION)
    parser.add_argument("--region-start", type=int, default=EPISTATIC_REGION_START_RESIDUE)
    parser.add_argument("--region-end", type=int, default=EPISTATIC_REGION_END_RESIDUE)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "figures" / "coupling_heatmap.png",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    msa_path = download_msa_if_missing()
    print(f"[preprocessing] loading MSA from {msa_path}")
    msa = load_and_encode_msa(msa_path, remove_inserts=True)
    print(f"[preprocessing] N={msa.N} sequences, L={msa.L} match-state columns")

    weights = calculate_sequence_weights(msa.indices, n_states=21, theta=args.theta)
    print(f"[reweighting] N_eff={weights.sum().item():.1f}")

    model = load_or_train_potts_model(
        msa.indices, weights, msa.L, 21,
        args.lambda_J, args.lambda_h,
        args.epochs, args.batch_size, args.lr, args.seed,
        args.force_retrain,
    )

    J_full = model.get_symmetric_J()
    CN_scores = compute_apc_corrected_frobenius_scores(J_full)
    print("[analysis] APC-corrected Frobenius norm coupling scores computed")

    pdb_path = fetch_pdb_structure(args.pdb_id, cache_dir=DATA_DIR / "pdb_cache")
    pdb_chain = parse_pdb_ca_coordinates(pdb_path, chain_id=args.pdb_chain)
    print(f"[structure] {len(pdb_chain.residue_numbers)} CA atoms loaded from {args.pdb_id} chain {args.pdb_chain}")

    pdb_distance_matrix = compute_distance_matrix(pdb_chain.coordinates)
    col_to_pdbresnum = map_msa_columns_to_pdb_residues(msa.sequences[0], pdb_chain)
    print(f"[structure] {len(col_to_pdbresnum)}/{msa.L} MSA columns mapped to PDB residues")

    predicted_submatrix, distance_submatrix, ordered_pdb_residues = extract_mapped_submatrices(
        CN_scores, col_to_pdbresnum, pdb_distance_matrix, pdb_chain.residue_numbers
    )

    output_path = plot_split_heatmap(
        predicted_submatrix, distance_submatrix, ordered_pdb_residues,
        args.contact_threshold, args.min_sequence_separation,
        args.region_start, args.region_end,
        args.output,
    )
    print(f"[visualization] split heatmap saved to {output_path}")


if __name__ == "__main__":
    main()
