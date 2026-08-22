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
MIN_SEQUENCE_SEPARATION_FOR_TOP_PAIRS = 3
LAMBDA_J_DEFAULT = 0.1
LAMBDA_H_DEFAULT = 0.05
TRUE_CONTACT_COLOR = "green"
FALSE_CONTACT_COLOR = "red"
CARTOON_COLOR = "grey80"


def download_msa_if_missing(url: str = MSA_URL, dest: Path = MSA_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    urllib.request.urlretrieve(url, dest)
    return dest


def build_checkpoint_path(L: int, lambda_J: float, lambda_h: float, family_tag: str) -> Path:
    lambda_J_tag = str(lambda_J).replace(".", "p")
    lambda_h_tag = str(lambda_h).replace(".", "p")
    filename = f"potts_plm_{family_tag}_L{L}_lambdaJ{lambda_J_tag}_lambdaH{lambda_h_tag}.pt"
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
    family_tag: str,
) -> PottsPLMOptimizer:
    checkpoint_path = build_checkpoint_path(L, lambda_J, lambda_h, family_tag)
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


def extract_top_fraction_pairs(
    CN_scores: np.ndarray,
    col_to_pdbresnum: dict[int, int],
    min_sequence_separation: int,
    fraction: int,
) -> list[tuple[int, int, float]]:
    mapped_columns = sorted(col_to_pdbresnum.keys())
    L = len(mapped_columns)
    if L == 0:
        raise ValueError("No MSA columns could be mapped to PDB residues.")

    candidates: list[tuple[float, int, int]] = []
    for a in range(len(mapped_columns)):
        for b in range(a + 1, len(mapped_columns)):
            col_i, col_j = mapped_columns[a], mapped_columns[b]
            if abs(col_j - col_i) < min_sequence_separation:
                continue
            candidates.append((CN_scores[col_i, col_j], col_i, col_j))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top_n = max(1, L // fraction)
    selected = candidates[:top_n]

    pairs_with_pdb_residues = []
    for score, col_i, col_j in selected:
        pdb_i = col_to_pdbresnum[col_i]
        pdb_j = col_to_pdbresnum[col_j]
        pairs_with_pdb_residues.append((pdb_i, pdb_j, float(score)))

    return pairs_with_pdb_residues


def evaluate_pair_is_true_contact(
    pdb_i: int,
    pdb_j: int,
    pdb_distance_matrix: np.ndarray,
    pdb_residue_numbers: list[int],
    contact_threshold: float,
) -> bool:
    resnum_to_pdbidx = {resnum: idx for idx, resnum in enumerate(pdb_residue_numbers)}
    idx_i = resnum_to_pdbidx[pdb_i]
    idx_j = resnum_to_pdbidx[pdb_j]
    distance = pdb_distance_matrix[idx_i, idx_j]
    return bool(distance < contact_threshold)


def build_pairs_with_evaluation(
    pairs_with_pdb_residues: list[tuple[int, int, float]],
    pdb_distance_matrix: np.ndarray,
    pdb_residue_numbers: list[int],
    contact_threshold: float,
) -> list[tuple[int, int, float, bool]]:
    evaluated_pairs = []
    for pdb_i, pdb_j, score in pairs_with_pdb_residues:
        is_true_contact = evaluate_pair_is_true_contact(
            pdb_i, pdb_j, pdb_distance_matrix, pdb_residue_numbers, contact_threshold
        )
        evaluated_pairs.append((pdb_i, pdb_j, score, is_true_contact))
    return evaluated_pairs


def write_pymol_script(
    pdb_local_path: Path,
    chain_id: str,
    evaluated_pairs: list[tuple[int, int, float, bool]],
    output_pml_path: Path,
    output_png_path: Path,
) -> Path:
    lines = []
    lines.append(f'load {pdb_local_path.as_posix()}, potts_target')
    lines.append('bg_color white')
    lines.append('hide everything')
    lines.append(f'show cartoon, chain {chain_id}')
    lines.append(f'color {CARTOON_COLOR}, chain {chain_id}')
    lines.append('set cartoon_transparency, 0.1')
    lines.append('set dash_gap, 0.3')
    lines.append('set dash_radius, 0.15')
    lines.append('set dash_length, 0.4')

    for index, (pdb_i, pdb_j, score, is_true_contact) in enumerate(evaluated_pairs, start=1):
        object_name = f"coupling_pair_{index:03d}"
        color = TRUE_CONTACT_COLOR if is_true_contact else FALSE_CONTACT_COLOR
        selection_i = f"chain {chain_id} and resi {pdb_i} and name CA"
        selection_j = f"chain {chain_id} and resi {pdb_j} and name CA"
        lines.append(f'distance {object_name}, {selection_i}, {selection_j}')
        lines.append(f'color {color}, {object_name}')

    lines.append('hide labels')
    lines.append(f'zoom chain {chain_id}')
    lines.append('set ray_opaque_background, 1')
    lines.append(f'png {output_png_path.as_posix()}, width=1600, height=1200, dpi=150, ray=1')

    output_pml_path.parent.mkdir(parents=True, exist_ok=True)
    output_pml_path.write_text("\n".join(lines) + "\n")
    return output_pml_path


def main():
    parser = argparse.ArgumentParser(
        description="Extract top-L/fraction Potts coupling residue pairs and generate a "
                    "PyMOL distance pseudobond visualization script."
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
    parser.add_argument(
        "--min-sequence-separation",
        type=int,
        default=MIN_SEQUENCE_SEPARATION_FOR_TOP_PAIRS,
    )
    parser.add_argument("--top-fraction", type=int, default=5, dest="top_fraction")
    parser.add_argument("--msa-path", type=Path, default=MSA_PATH, dest="msa_path")
    parser.add_argument("--msa-url", type=str, default=MSA_URL, dest="msa_url")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument(
        "--output-pml",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    msa_path = download_msa_if_missing(url=args.msa_url, dest=args.msa_path)
    family_tag = msa_path.stem
    print(f"[preprocessing] loading MSA from {msa_path}")
    msa = load_and_encode_msa(msa_path, remove_inserts=True)
    print(f"[preprocessing] N={msa.N} sequences, L={msa.L} match-state columns")

    reweighting_chunk_size = 2000 if msa.N > 10000 else None
    weights = calculate_sequence_weights(
        msa.indices, n_states=21, theta=args.theta, chunk_size=reweighting_chunk_size
    )
    print(f"[reweighting] N_eff={weights.sum().item():.1f}")

    model = load_or_train_potts_model(
        msa.indices, weights, msa.L, 21,
        args.lambda_J, args.lambda_h,
        args.epochs, args.batch_size, args.lr, args.seed,
        args.force_retrain, family_tag,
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

    pairs_with_pdb_residues = extract_top_fraction_pairs(
        CN_scores, col_to_pdbresnum, args.min_sequence_separation, args.top_fraction
    )
    print(f"[analysis] extracted {len(pairs_with_pdb_residues)} top-L/{args.top_fraction} coupling pairs")

    evaluated_pairs = build_pairs_with_evaluation(
        pairs_with_pdb_residues, pdb_distance_matrix, pdb_chain.residue_numbers,
        args.contact_threshold,
    )
    n_true_contacts = sum(1 for _, _, _, is_true in evaluated_pairs if is_true)
    precision = n_true_contacts / len(evaluated_pairs) if evaluated_pairs else float("nan")
    print(f"[analysis] {n_true_contacts}/{len(evaluated_pairs)} pairs are true experimental "
          f"contacts (precision={precision:.3f})")

    output_pml_path = args.output_pml
    output_png_path = args.output_png
    if output_pml_path is None:
        output_pml_path = PROJECT_ROOT / "figures" / f"pymol_mapping_{family_tag}_L{args.top_fraction}.pml"
    if output_png_path is None:
        output_png_path = PROJECT_ROOT / "figures" / f"pymol_mapping_{family_tag}_L{args.top_fraction}.png"

    output_pml_path = write_pymol_script(
        pdb_path, args.pdb_chain, evaluated_pairs, output_pml_path, output_png_path
    )
    print(f"[visualization] PyMOL script saved to {output_pml_path}")
    print(f"[visualization] run with: pymol {output_pml_path}")


if __name__ == "__main__":
    main()
