
from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np


RCSB_DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"


def fetch_pdb_structure(pdb_id: str, cache_dir: str | Path = "data/pdb_cache") -> Path:
    pdb_id = pdb_id.upper()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{pdb_id}.pdb"

    if dest.exists():
        return dest

    url = RCSB_DOWNLOAD_URL.format(pdb_id=pdb_id)
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:
        raise ConnectionError(
            f"{pdb_id} icin PDB dosyasi {url} adresinden indirilemedi. "
            f"Ag erisimini kontrol edin veya dosyayi elle indirip "
            f"'{dest}' konumuna yerlestirin. Orijinal hata: {e}"
        ) from e

    return dest


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}


@dataclass
class ChainCA:
    chain_id: str
    residue_numbers: list[int]
    residue_names: list[str]
    coordinates: np.ndarray


def parse_pdb_ca_coordinates(pdb_path: str | Path, chain_id: str = "A") -> ChainCA:
    residue_numbers: list[int] = []
    residue_names: list[str] = []
    coords: list[list[float]] = []

    seen_residues: set[int] = set()

    with open(pdb_path, "r") as f:
        for line in f:
            record_type = line[0:6].strip()
            if record_type not in ("ATOM", "HETATM"):
                continue
            if record_type == "HETATM":
                continue

            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue

            alt_loc = line[16]
            if alt_loc not in (" ", "A"):
                continue

            this_chain = line[21].strip()
            if this_chain != chain_id:
                continue

            res_name = line[17:20].strip()
            if res_name not in THREE_TO_ONE:
                continue

            try:
                res_seq = int(line[22:26])
            except ValueError:
                continue

            if res_seq in seen_residues:
                continue
            seen_residues.add(res_seq)

            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])

            residue_numbers.append(res_seq)
            residue_names.append(THREE_TO_ONE[res_name])
            coords.append([x, y, z])

    if not residue_numbers:
        raise ValueError(
            f"'{pdb_path}' dosyasinda zincir '{chain_id}' icin hic Ca atomu "
            f"bulunamadi. Zincir kimligini kontrol edin."
        )

    order = np.argsort(residue_numbers)
    residue_numbers = [residue_numbers[i] for i in order]
    residue_names = [residue_names[i] for i in order]
    coords_arr = np.array(coords, dtype=np.float64)[order]

    return ChainCA(
        chain_id=chain_id,
        residue_numbers=residue_numbers,
        residue_names=residue_names,
        coordinates=coords_arr,
    )


def compute_distance_matrix(coordinates: np.ndarray) -> np.ndarray:
    diff = coordinates[:, None, :] - coordinates[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    return dist


_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0],
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3],
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3],
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2],
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2],
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3],
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1],
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2],
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2],
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1],
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4],
]
BLOSUM62 = {
    a: {b: _BLOSUM62_ROWS[i][j] for j, b in enumerate(_BLOSUM62_ORDER)}
    for i, a in enumerate(_BLOSUM62_ORDER)
}
_BLOSUM62_MIN = min(min(row) for row in _BLOSUM62_ROWS)


def _blosum_score(a: str, b: str) -> int:
    if a in BLOSUM62 and b in BLOSUM62[a]:
        return BLOSUM62[a][b]
    return _BLOSUM62_MIN


def needleman_wunsch_align(
    seq1: str, seq2: str, gap_penalty: int = -8
) -> tuple[str, str, int]:
    n, m = len(seq1), len(seq2)
    F = np.zeros((n + 1, m + 1), dtype=np.int64)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)

    for i in range(1, n + 1):
        F[i, 0] = F[i - 1, 0] + gap_penalty
        trace[i, 0] = 1
    for j in range(1, m + 1):
        F[0, j] = F[0, j - 1] + gap_penalty
        trace[0, j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match_score = F[i - 1, j - 1] + _blosum_score(seq1[i - 1], seq2[j - 1])
            up_score = F[i - 1, j] + gap_penalty
            left_score = F[i, j - 1] + gap_penalty

            best = match_score
            direction = 0
            if up_score > best:
                best = up_score
                direction = 1
            if left_score > best:
                best = left_score
                direction = 2

            F[i, j] = best
            trace[i, j] = direction

    aligned1_chars = []
    aligned2_chars = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and trace[i, j] == 0:
            aligned1_chars.append(seq1[i - 1])
            aligned2_chars.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or trace[i, j] == 1):
            aligned1_chars.append(seq1[i - 1])
            aligned2_chars.append("-")
            i -= 1
        else:
            aligned1_chars.append("-")
            aligned2_chars.append(seq2[j - 1])
            j -= 1

    aligned1 = "".join(reversed(aligned1_chars))
    aligned2 = "".join(reversed(aligned2_chars))
    return aligned1, aligned2, int(F[n, m])


def map_msa_columns_to_pdb_residues(
    msa_reference_row: str,
    pdb_chain: ChainCA,
    gap_penalty: int = -8,
) -> dict[int, int]:
    col_to_refpos: dict[int, int] = {}
    ref_pos = 0
    ref_ungapped_chars = []
    for col_idx, ch in enumerate(msa_reference_row):
        if ch == "-":
            continue
        col_to_refpos[col_idx] = ref_pos
        ref_ungapped_chars.append(ch)
        ref_pos += 1
    ref_ungapped_seq = "".join(ref_ungapped_chars)

    pdb_seq = "".join(pdb_chain.residue_names)
    aligned_ref, aligned_pdb, score = needleman_wunsch_align(
        ref_ungapped_seq, pdb_seq, gap_penalty=gap_penalty
    )

    refpos_to_pdbresnum: dict[int, int] = {}
    ref_cursor = 0
    pdb_cursor = 0
    for a, b in zip(aligned_ref, aligned_pdb):
        ref_has_residue = a != "-"
        pdb_has_residue = b != "-"
        if ref_has_residue and pdb_has_residue:
            refpos_to_pdbresnum[ref_cursor] = pdb_chain.residue_numbers[pdb_cursor]
        if ref_has_residue:
            ref_cursor += 1
        if pdb_has_residue:
            pdb_cursor += 1

    col_to_pdbresnum: dict[int, int] = {}
    for col_idx, refpos in col_to_refpos.items():
        if refpos in refpos_to_pdbresnum:
            col_to_pdbresnum[col_idx] = refpos_to_pdbresnum[refpos]

    return col_to_pdbresnum


@dataclass
class ContactEvaluationResult:
    n_mapped_positions: int
    n_evaluable_pairs: int
    top_l_precision: float
    top_l5_precision: float
    top_l_hits: list[tuple[int, int, float, bool]]
    fraction_precisions: dict[int, float]
    fraction_hits: dict[int, list[tuple[int, int, float, bool]]]


def evaluate_contact_precision(
    CN_scores: np.ndarray,
    col_to_pdbresnum: dict[int, int],
    pdb_distance_matrix: np.ndarray,
    pdb_residue_numbers: list[int],
    contact_threshold_angstrom: float = 8.0,
    min_seq_separation: int = 4,
    fractions: tuple[int, ...] = (5,),
) -> ContactEvaluationResult:
    resnum_to_pdbidx = {r: i for i, r in enumerate(pdb_residue_numbers)}
    mapped_cols = sorted(col_to_pdbresnum.keys())
    L = len(mapped_cols)

    candidates: list[tuple[float, int, int]] = []
    for a_idx in range(len(mapped_cols)):
        for b_idx in range(a_idx + 1, len(mapped_cols)):
            i, j = mapped_cols[a_idx], mapped_cols[b_idx]
            if (j - i) < min_seq_separation:
                continue
            candidates.append((CN_scores[i, j], i, j))

    candidates.sort(key=lambda x: x[0], reverse=True)

    def _precision_at(n_top: int) -> tuple[float, list[tuple[int, int, float, bool]]]:
        chosen = candidates[:n_top]
        hits = []
        n_true = 0
        for score, i, j in chosen:
            pdb_i = col_to_pdbresnum[i]
            pdb_j = col_to_pdbresnum[j]
            dist = pdb_distance_matrix[resnum_to_pdbidx[pdb_i], resnum_to_pdbidx[pdb_j]]
            is_contact = bool(dist < contact_threshold_angstrom)
            n_true += int(is_contact)
            hits.append((pdb_i, pdb_j, float(score), is_contact))
        precision = n_true / len(chosen) if chosen else float("nan")
        return precision, hits

    top_l_precision, top_l_hits = _precision_at(L)

    fraction_precisions: dict[int, float] = {}
    fraction_hits: dict[int, list[tuple[int, int, float, bool]]] = {}
    for fraction in fractions:
        precision, hits = _precision_at(max(1, L // fraction))
        fraction_precisions[fraction] = precision
        fraction_hits[fraction] = hits

    if 5 in fraction_precisions:
        top_l5_precision = fraction_precisions[5]
    else:
        top_l5_precision, _ = _precision_at(max(1, L // 5))

    return ContactEvaluationResult(
        n_mapped_positions=L,
        n_evaluable_pairs=len(candidates),
        top_l_precision=top_l_precision,
        top_l5_precision=top_l5_precision,
        top_l_hits=top_l_hits,
        fraction_precisions=fraction_precisions,
        fraction_hits=fraction_hits,
    )


def plot_contact_map(
    CN_scores: np.ndarray,
    col_to_pdbresnum: dict[int, int],
    pdb_distance_matrix: np.ndarray,
    pdb_residue_numbers: list[int],
    contact_threshold_angstrom: float = 8.0,
    min_seq_separation: int = 4,
    top_n: int | None = None,
    output_path: str | Path = "figures/contact_map.png",
) -> Path:
    import matplotlib.pyplot as plt

    resnum_to_pdbidx = {r: i for i, r in enumerate(pdb_residue_numbers)}
    mapped_cols = sorted(col_to_pdbresnum.keys())
    L = len(mapped_cols)
    col_to_local = {c: k for k, c in enumerate(mapped_cols)}

    grid = np.zeros((L, L))

    for a in range(L):
        for b in range(a + 1, L):
            i, j = mapped_cols[a], mapped_cols[b]
            if (j - i) < min_seq_separation:
                continue
            pdb_i, pdb_j = col_to_pdbresnum[i], col_to_pdbresnum[j]
            dist = pdb_distance_matrix[resnum_to_pdbidx[pdb_i], resnum_to_pdbidx[pdb_j]]
            if dist < contact_threshold_angstrom:
                grid[a, b] = 1

    if top_n is None:
        top_n = L
    candidates = []
    for a in range(L):
        for b in range(a + 1, L):
            i, j = mapped_cols[a], mapped_cols[b]
            if (j - i) < min_seq_separation:
                continue
            candidates.append((CN_scores[i, j], a, b))
    candidates.sort(key=lambda x: x[0], reverse=True)

    for score, a, b in candidates[:top_n]:
        i, j = mapped_cols[a], mapped_cols[b]
        pdb_i, pdb_j = col_to_pdbresnum[i], col_to_pdbresnum[j]
        dist = pdb_distance_matrix[resnum_to_pdbidx[pdb_i], resnum_to_pdbidx[pdb_j]]
        is_tp = dist < contact_threshold_angstrom
        grid[b, a] = 2 if is_tp else 3

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.matplotlib.colors.ListedColormap(
        ["white", "#4a4a4a", "#2ca02c", "#d62728"]
    )
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, origin="lower")

    ax.set_xlabel("MSA match-state kolon indeksi")
    ax.set_ylabel("MSA match-state kolon indeksi")
    ax.set_title(
        f"Kontak Haritasi -- Ust ucgen: gercek PDB temaslari (<{contact_threshold_angstrom}A)\n"
        f"Alt ucgen: top-{top_n} Potts tahmini (yesil=dogru, kirmizi=yanlis)"
    )

    legend_elements = [
        plt.matplotlib.patches.Patch(facecolor="#4a4a4a", label="Gercek PDB temasi"),
        plt.matplotlib.patches.Patch(facecolor="#2ca02c", label="Dogru tahmin (TP)"),
        plt.matplotlib.patches.Patch(facecolor="#d62728", label="Yanlis tahmin (FP)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _extract_single_chain_pdb_block(pdb_text: str, chain_id: str) -> str:
    kept_lines = []
    for line in pdb_text.splitlines():
        record_type = line[0:6].strip() if len(line) >= 6 else ""
        if record_type == "ATOM":
            this_chain = line[21].strip() if len(line) >= 22 else ""
            if this_chain == chain_id:
                kept_lines.append(line)
        elif record_type in ("TER", "END"):
            kept_lines.append(line)
    return "\n".join(kept_lines) + "\n"


def render_3d_contact_view(
    pdb_path: str | Path,
    chain_id: str,
    top_pairs: list[tuple[int, int, float, bool]],
    output_html_path: str | Path = "figures/contact_3d_view.html",
    max_pairs_to_draw: int = 20,
) -> Path:
    import py3Dmol

    with open(pdb_path, "r") as f:
        raw_pdb_text = f.read()

    pdb_block = _extract_single_chain_pdb_block(raw_pdb_text, chain_id)
    if not pdb_block.strip():
        raise ValueError(
            f"Zincir '{chain_id}' icin filtrelenmis PDB blogu bos -- zincir "
            f"kimligini kontrol edin."
        )

    view = py3Dmol.view(width=800, height=600)
    view.addModel(pdb_block, "pdb")
    view.setStyle({}, {"cartoon": {"color": "spectrum"}})

    drawn = sorted(top_pairs, key=lambda x: x[2], reverse=True)[:max_pairs_to_draw]
    for pdb_i, pdb_j, score, is_correct in drawn:
        color = "green" if is_correct else "red"
        view.addCylinder({
            "start": {"chain": chain_id, "resi": str(pdb_i), "atom": "CA"},
            "end": {"chain": chain_id, "resi": str(pdb_j), "atom": "CA"},
            "radius": 0.15,
            "color": color,
            "dashed": True,
        })

    view.zoomTo({"chain": chain_id})

    output_html_path = Path(output_html_path)
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    html = view._make_html()
    output_html_path.write_text(html)
    return output_html_path
