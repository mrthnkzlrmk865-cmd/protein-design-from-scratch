
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

GAP_CHAR = "-"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
ALPHABET = GAP_CHAR + AMINO_ACIDS
N_STATES = len(ALPHABET)

CHAR_TO_IDX = {ch: i for i, ch in enumerate(ALPHABET)}

_UNKNOWN_FALLBACK_IDX = CHAR_TO_IDX[GAP_CHAR]


@dataclass
class MSAData:
    headers: list[str]
    sequences: list[str]
    indices: torch.LongTensor
    L: int
    N: int
    n_insert_columns_removed: int


def read_fasta(path: str | Path) -> tuple[list[str], list[str]]:
    path = Path(path)
    headers: list[str] = []
    sequences: list[str] = []
    current_seq_chunks: list[str] = []

    with open(path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_seq_chunks:
                    sequences.append("".join(current_seq_chunks))
                    current_seq_chunks = []
                headers.append(line[1:].strip())
            else:
                current_seq_chunks.append(line)

    if current_seq_chunks:
        sequences.append("".join(current_seq_chunks))

    if len(headers) != len(sequences):
        raise ValueError(
            f"Ayristirma tutarsizligi: {len(headers)} baslik, "
            f"{len(sequences)} dizi bulundu. Dosya formatini kontrol edin: {path}"
        )

    return headers, sequences


def identify_insert_columns(sequences: list[str]) -> list[bool]:
    if not sequences:
        raise ValueError("Bos dizi listesi -- insert kolonlari belirlenemez.")

    L = len(sequences[0])
    for i, s in enumerate(sequences):
        if len(s) != L:
            raise ValueError(
                f"Dizi {i} uzunlugu ({len(s)}) ilk diziden ({L}) farkli. "
                "MSA sabit-genislikli olmalidir; a3m dosyasi onceden hizalanmamis "
                "olabilir (bkz. modul docstring'i: gercek a3m'de bu adim insert "
                "karakterlerinin dogrudan silinmesiyle de yapilabilir)."
            )

    insert_mask = [False] * L
    for s in sequences:
        for col, ch in enumerate(s):
            if ch.islower():
                insert_mask[col] = True

    return insert_mask


def remove_insert_columns(
    sequences: list[str], insert_mask: list[bool]
) -> list[str]:
    keep_indices = [i for i, is_insert in enumerate(insert_mask) if not is_insert]
    cleaned = []
    for s in sequences:
        cleaned.append("".join(s[i] for i in keep_indices).upper())
    return cleaned


def encode_sequence(sequence: str) -> list[int]:
    return [CHAR_TO_IDX.get(ch, _UNKNOWN_FALLBACK_IDX) for ch in sequence]


def encode_msa(sequences: list[str]) -> torch.LongTensor:
    if not sequences:
        raise ValueError("Bos dizi listesi kodlanamaz.")
    L = len(sequences[0])
    encoded = [encode_sequence(s) for s in sequences]
    return torch.tensor(encoded, dtype=torch.long).reshape(len(sequences), L)


def load_and_encode_msa(
    path: str | Path,
    remove_inserts: bool = True,
) -> MSAData:
    headers, raw_sequences = read_fasta(path)

    if remove_inserts:
        insert_mask = identify_insert_columns(raw_sequences)
        cleaned_sequences = remove_insert_columns(raw_sequences, insert_mask)
        n_removed = sum(insert_mask)
    else:
        lengths = {len(s) for s in raw_sequences}
        if len(lengths) != 1:
            raise ValueError(
                f"remove_inserts=False iken tum diziler ayni uzunlukta olmali, "
                f"ama {len(lengths)} farkli uzunluk bulundu: {lengths}"
            )
        cleaned_sequences = [s.upper() for s in raw_sequences]
        n_removed = 0

    indices = encode_msa(cleaned_sequences)
    N, L = indices.shape

    return MSAData(
        headers=headers,
        sequences=cleaned_sequences,
        indices=indices,
        L=L,
        N=N,
        n_insert_columns_removed=n_removed,
    )
