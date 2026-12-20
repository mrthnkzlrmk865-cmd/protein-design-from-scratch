
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from potts_core.msa_preprocessing import load_and_encode_msa
from potts_core.plm_optimizer import PottsPLMOptimizer
from potts_core.reweighting import calculate_sequence_weights, effective_sequence_count
from figures.structure_overlay import (
    fetch_pdb_structure,
    parse_pdb_ca_coordinates,
    compute_distance_matrix,
    map_msa_columns_to_pdb_residues,
    evaluate_contact_precision,
    plot_contact_map,
    render_3d_contact_view,
)

MSA_URL = (
    "https://raw.githubusercontent.com/KIT-MBS/pydca/master/"
    "tests/tests_input/PF02826.faa"
)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MSA_PATH = DATA_DIR / "PF02826.faa"

REPRESENTATIVE_PDB_ID = "2NAD"
REPRESENTATIVE_PDB_CHAIN = "A"


def download_msa_if_missing(url: str = MSA_URL, dest: Path = MSA_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[veri] {dest} zaten mevcut, indirme atlaniyor.")
        return dest

    print(f"[veri] Indiriliyor: {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[veri] Kaydedildi: {dest}")
    return dest


def train(
    model: PottsPLMOptimizer,
    msa_indices: torch.LongTensor,
    weights: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    N = msa_indices.shape[0]
    losses = []

    for epoch in range(epochs):
        perm = torch.randperm(N)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            batch_msa = msa_indices[idx]
            batch_w = weights[idx]

            optimizer.zero_grad()
            loss = model.loss(batch_msa, batch_w)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)
        print(f"[egitim] epoch {epoch+1:3d}/{epochs} | ortalama minibatch loss = {avg_loss:.4f}")

    return losses


def compute_apc_corrected_scores(J_full: torch.Tensor) -> torch.Tensor:
    L = J_full.shape[0]
    J_no_gap = J_full[:, :, 1:, 1:]
    FN = torch.sqrt((J_no_gap ** 2).sum(dim=(-1, -2)))
    FN.fill_diagonal_(0.0)

    row_mean = FN.sum(dim=1) / (L - 1)
    overall_mean = FN.sum() / (L * (L - 1))

    APC = torch.outer(row_mean, row_mean) / overall_mean
    CN = FN - APC
    CN.fill_diagonal_(0.0)
    return CN


def print_top_pairs(CN: torch.Tensor, top_k: int, min_seq_separation: int = 4) -> None:
    L = CN.shape[0]
    pairs = []
    for i in range(L):
        for j in range(i + 1, L):
            if (j - i) < min_seq_separation:
                continue
            pairs.append((CN[i, j].item(), i, j))

    pairs.sort(key=lambda x: x[0], reverse=True)

    print(f"\n[sonuc] En yuksek {top_k} APC-duzeltilmis coupling skoru "
          f"(match-state kolon indeksleri, 0-tabanli, |i-j| >= {min_seq_separation}):")
    print(f"{'sira':>4} {'poz_i':>6} {'poz_j':>6} {'|i-j|':>6} {'CN_ij':>10}")
    for rank, (score, i, j) in enumerate(pairs[:top_k], start=1):
        print(f"{rank:>4} {i:>6} {j:>6} {j-i:>6} {score:>10.4f}")


def main():
    parser = argparse.ArgumentParser(description="PottsPLMOptimizer uctan uca Pfam dogrulama scripti")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lambda-J", type=float, default=0.1, dest="lambda_J",
                         help="J_ij Frobenius regularization katsayisi. Varsayilan 0.1, "
                              "PF02826 uzerinde ampirik olarak bulunan Top-L/5 precision "
                              "tepe noktasidir (bkz. docs/math_derivation.md Bolum 3.2).")
    parser.add_argument("--lambda-h", type=float, default=0.05, dest="lambda_h",
                         help="h_i L2 regularization katsayisi. Varsayilan lambda_J/2 orani.")
    parser.add_argument("--theta", type=float, default=0.8, help="reweighting dizi ozdesligi esigi")
    parser.add_argument("--top-k", type=int, default=20, dest="top_k")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    msa_path = download_msa_if_missing()

    print("\n[on-isleme] MSA okunuyor ve insert-kolonlari cikariliyor...")
    t0 = time.time()
    msa = load_and_encode_msa(msa_path, remove_inserts=True)
    print(f"[on-isleme] N={msa.N} dizi, L={msa.L} match-state kolon "
          f"({msa.n_insert_columns_removed} insert-kolonu cikarildi) "
          f"[{time.time()-t0:.2f}s]")

    print(f"\n[reweighting] theta={args.theta} ile dizi agirliklari hesaplaniyor...")
    t0 = time.time()
    weights = calculate_sequence_weights(msa.indices, n_states=21, theta=args.theta)
    n_eff = effective_sequence_count(weights)
    print(f"[reweighting] N_raw={msa.N}, N_eff={n_eff:.1f} "
          f"(redundansi orani: {1 - n_eff/msa.N:.1%}) [{time.time()-t0:.2f}s]")

    print(f"\n[model] PottsPLMOptimizer(L={msa.L}, n_states=21) olusturuluyor...")
    model = PottsPLMOptimizer(
        L=msa.L, n_states=21, lambda_J=args.lambda_J, lambda_h=args.lambda_h
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] toplam parametre sayisi: {n_params:,}")

    print(f"\n[egitim] {args.epochs} epoch, batch_size={args.batch_size}, lr={args.lr}")
    t0 = time.time()
    losses = train(model, msa.indices, weights, args.epochs, args.batch_size, args.lr)
    print(f"[egitim] tamamlandi [{time.time()-t0:.1f}s toplam]")
    print(f"[egitim] ilk epoch loss: {losses[0]:.4f} -> son epoch loss: {losses[-1]:.4f} "
          f"(azalma: {losses[0]-losses[-1]:.4f})")

    if losses[-1] >= losses[0]:
        print("[UYARI] Loss egitim boyunca azalmadi -- lr veya epoch sayisini "
              "artirmayi deneyin.")

    J_full = model.get_symmetric_J()
    sym_ok = torch.allclose(J_full, J_full.transpose(0, 1).transpose(-1, -2), atol=1e-5)
    diag_ok = torch.allclose(
        torch.stack([J_full[i, i] for i in range(msa.L)]),
        torch.zeros(msa.L, 21, 21),
    )
    print(f"\n[dogrulama] simetri (J_ij = J_ji^T) korunuyor mu: {sym_ok}")
    print(f"[dogrulama] diagonal (self-interaction) sifir mi: {diag_ok}")
    assert sym_ok and diag_ok, "Yapisal kisitlar egitim sonrasi bozulmus -- kod hatasi!"

    print("\n[analiz] APC-duzeltilmis Frobenius-norm coupling skorlari hesaplaniyor...")
    CN = compute_apc_corrected_scores(J_full)
    print_top_pairs(CN, top_k=args.top_k)

    print("\n[not] Yukaridaki pozisyonlar, insert-kolonlari cikarilmis "
          "match-state hizalamasina (0-tabanli) gore indekslenmistir; "
          "orijinal UniProt numaralandirmasina esleme icin referans "
          "diziyle (data/ref_seq_PF02826.faa) hizalama ofseti hesaplanmalidir "
          "-- bu, Faz 2'nin sonraki bir adimi olarak ele alinabilir.")
    print("[not] Bu script Frobenius-norm + APC skorunu (Ekeberg 2013 / Dunn "
          "2008 konvansiyonu) raporlar; tam mutual-information tabanli 'Direct "
          "Information' (DI) skoru iki-site marjinal rekonstruksiyonu "
          "gerektirir ve kapsam disidir -- README'de acikca belirtilmelidir.")

    print(f"\n[yapisal dogrulama] PDB {REPRESENTATIVE_PDB_ID} zincir "
          f"{REPRESENTATIVE_PDB_CHAIN} indiriliyor (files.rcsb.org)...")
    try:
        pdb_path = fetch_pdb_structure(REPRESENTATIVE_PDB_ID, cache_dir=DATA_DIR / "pdb_cache")
        pdb_chain = parse_pdb_ca_coordinates(pdb_path, chain_id=REPRESENTATIVE_PDB_CHAIN)
        print(f"[yapisal dogrulama] {len(pdb_chain.residue_numbers)} Ca atomu "
              f"okundu (kalinti {pdb_chain.residue_numbers[0]}-{pdb_chain.residue_numbers[-1]})")

        pdb_dist_matrix = compute_distance_matrix(pdb_chain.coordinates)

        print("[yapisal dogrulama] MSA referans dizisi PDB zincirine "
              "Needleman-Wunsch (BLOSUM62) ile hizalaniyor...")
        col_to_pdbresnum = map_msa_columns_to_pdb_residues(msa.sequences[0], pdb_chain)
        print(f"[yapisal dogrulama] {len(col_to_pdbresnum)}/{msa.L} MSA kolonu "
              f"PDB kalintisina eslendi")

        if len(col_to_pdbresnum) < 20:
            print("[UYARI] Cok az sayida pozisyon eslendi -- hizalama kalitesi "
                  "dusuk olabilir (farkli aile uyeleri arasindaki dizi ozdesligi "
                  "yetersiz). Sonuclari temkinli yorumlayin.")

        result = evaluate_contact_precision(
            CN_scores=CN.detach().numpy(),
            col_to_pdbresnum=col_to_pdbresnum,
            pdb_distance_matrix=pdb_dist_matrix,
            pdb_residue_numbers=pdb_chain.residue_numbers,
            contact_threshold_angstrom=8.0,
            min_seq_separation=4,
            fractions=(5, 10),
        )
        print(f"\n[yapisal dogrulama] Eslenen pozisyon sayisi (L): {result.n_mapped_positions}")
        print(f"[yapisal dogrulama] Degerlendirilebilir cift sayisi: {result.n_evaluable_pairs}")
        print(f"[yapisal dogrulama] Top-L precision (<8A temas): {result.top_l_precision:.3f}")
        for fraction in sorted(result.fraction_precisions.keys()):
            n_top = max(1, result.n_mapped_positions // fraction)
            precision = result.fraction_precisions[fraction]
            n_true = sum(1 for *_, is_true in result.fraction_hits[fraction] if is_true)
            print(f"[yapisal dogrulama] Top-L/{fraction} precision (<8A temas): "
                  f"{precision:.3f} ({n_true}/{n_top})")

        print("\n[gorsellestirme] 2D kontak haritasi olusturuluyor...")
        contact_map_path = plot_contact_map(
            CN_scores=CN.detach().numpy(),
            col_to_pdbresnum=col_to_pdbresnum,
            pdb_distance_matrix=pdb_dist_matrix,
            pdb_residue_numbers=pdb_chain.residue_numbers,
            contact_threshold_angstrom=8.0,
            min_seq_separation=4,
            top_n=result.n_mapped_positions,
            output_path=Path(__file__).resolve().parent.parent / "figures" / "contact_map.png",
        )
        print(f"[gorsellestirme] Kaydedildi: {contact_map_path}")

        print("[gorsellestirme] 3D interaktif yapi + kontak gorunumu olusturuluyor...")
        html_path = render_3d_contact_view(
            pdb_path=pdb_path,
            chain_id=REPRESENTATIVE_PDB_CHAIN,
            top_pairs=result.top_l_hits,
            output_html_path=Path(__file__).resolve().parent.parent / "figures" / "contact_3d_view.html",
            max_pairs_to_draw=20,
        )
        print(f"[gorsellestirme] Kaydedildi: {html_path} (tarayicida acilabilir)")

    except ConnectionError as e:
        print(f"\n[yapisal dogrulama ATLANDI] PDB indirilemedi: {e}")
        print("[not] Bu adim standart internet erisimi (files.rcsb.org) "
              "gerektirir. Kisitli/korumali bir ag ortamindaysaniz, PDB "
              "dosyasini elle indirip 'data/pdb_cache/2NAD.pdb' konumuna "
              "yerlestirip scripti tekrar calistirabilirsiniz.")


if __name__ == "__main__":
    main()
