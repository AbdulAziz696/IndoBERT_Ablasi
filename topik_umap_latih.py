"""Jalur paralel BERTopic UMAP + HDBSCAN + c-TF-IDF (aditif, tidak mengubah topik_latih.py).

Seluruh keluaran agregat disimpan di hasil/bertopic_umap/ tanpa teks ulasan mentah.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import re
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

from data_dev import HASIL
from layanan_aspek import deteksi
from topik_data import baca
from topik_latih import N_KATA, SEED, kosakata, npmi, simpan
from topik_prediksi import istilah

PUBLIK_UMAP = HASIL / "bertopic_umap"
PUBLIK_PCA = HASIL / "bertopic"

# Tujuh aspek bisnis Tabel 3.15 dan padanan kodenya di layanan_aspek.py
ASPEK_TABEL_315 = [
    ("Rasa & Kualitas Produk", "produk", ("bagus", "hasil", "enak", "kualitas", "makanan", "minuman", "rasa", "menu", "porsi", "produk", "barang", "bahan", "baju", "jahitan", "cuci", "setrika", "servis", "dokter", "gigi", "perawat", "obat", "kopi", "roti", "bakso", "ayam", "nasi")),
    ("Harga", "harga", ("harga", "murah", "biaya", "mahal", "tarif", "bayar", "promo", "diskon", "terjangkau", "ongkir")),
    ("Pelayanan", "staf", ("ramah", "jutek", "sopan", "komunikasi", "pelayanan", "layanan", "staf", "karyawan", "kasir", "pelayan", "admin", "chat", "dokter", "perawat", "teknisi", "montir", "kapster", "baik")),
    ("Kecepatan Layanan", "waktu", ("cepat", "lama", "lelet", "tertahan", "antre", "antri", "antrean", "antrian", "nunggu", "menunggu", "jam", "proses", "kurir", "pengiriman", "respon")),
    ("Kebersihan", "bersih", ("bersih", "kotor", "higienis", "kinclong", "rapi", "wangi", "toilet", "jorok", "bau", "debu", "sanitasi")),
    ("Suasana", "nyaman", ("nyaman", "suasana", "tempat", "ramai", "adem", "sejuk", "luas", "sempit", "panas", "berisik", "ruang", "ac", "santai")),
    ("Parkir & Akses", "akses", ("parkir", "parkiran", "jalan", "lokasi", "akses", "strategis", "masuk", "difabel", "jauh", "dekat")),
]
KODE_TO_NAMA_315 = {kode: nama for nama, kode, _ in ASPEK_TABEL_315}

UMAP_PARAMS = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
HDBSCAN_PARAMS = dict(min_cluster_size=50, metric="euclidean", cluster_selection_method="eom", prediction_data=True)


def sarankan_aspek_315(kata_list: list[str]) -> tuple[str, str, str]:
    """Sarankan aspek Tabel 3.15 berdasarkan kecocokan kata kunci c-TF-IDF."""
    kata_set = {k.casefold() for k in kata_list}
    terbaik = ("Perlu telaah manual", "", "")
    skor_maks = 0
    for nama, kode, acuan in ASPEK_TABEL_315:
        cocok = [w for w in kata_list if w.casefold() in acuan]
        if len(cocok) > skor_maks:
            skor_maks = len(cocok)
            terbaik = (nama, kode, ", ".join(cocok))
    if skor_maks == 0 and kata_set:
        return ("Perlu telaah manual", "umum", "")
    return terbaik


def buat_model(vocab: list[str], seed: int) -> BERTopic:
    umap_model = UMAP(**UMAP_PARAMS, random_state=seed)
    hdbscan_model = HDBSCAN(**HDBSCAN_PARAMS)
    vectorizer = CountVectorizer(vocabulary=vocab, tokenizer=istilah, token_pattern=None, lowercase=False)
    return BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        ctfidf_model=ClassTfidfTransformer(),
        top_n_words=10,
        calculate_probabilities=False,
        verbose=False,
    )


def diversitas_kata(words: list[list[str]]) -> float:
    if not words:
        return 0.0
    semua = [w for row in words for w in row]
    return float(len(set(semua)) / len(semua)) if semua else 0.0


def main() -> None:
    mulai = time.perf_counter()
    PUBLIK_UMAP.mkdir(parents=True, exist_ok=True)

    d, x, meta = baca()
    d = d.copy()
    d["tokens_topik"] = [set(istilah(teks)) for teks in d.dok]
    vocab = kosakata(d)
    print(f"Data: {len(d)} ulasan, {d.id_tempat.nunique()} tempat, kosakata: {len(vocab)}", flush=True)

    # 1. Fit utama UMAP + HDBSCAN + c-TF-IDF
    tema = buat_model(vocab, SEED)
    labels, _ = tema.fit_transform(d.dok.tolist(), embeddings=x)
    y = np.asarray(labels, dtype=int)

    topik_ids = sorted(int(t) for t in np.unique(y) if t >= 0)
    k_topik = len(topik_ids)
    n_outlier = int((y == -1).sum())
    cakupan = float((y >= 0).mean())
    print(f"UMAP+HDBSCAN selesai: {k_topik} topik, outlier {n_outlier} ({1 - cakupan:.1%})", flush=True)

    # 2. Kata kunci c-TF-IDF & metrik koherensi/keragaman
    words_top5: list[list[str]] = []
    baris_topik = []
    baris_peta = []
    for tid in topik_ids + ([-1] if n_outlier > 0 else []):
        mask = y == tid
        sub = d.iloc[np.flatnonzero(mask)]
        neg = int(sub.y.eq(0).sum())
        net = int(sub.y.eq(1).sum())
        pos = int(sub.y.eq(2).sum())
        tempat_n = int(sub.id_tempat.nunique())
        prop_terbesar = float(sub.id_tempat.value_counts().iloc[0] / len(sub)) if len(sub) else 0.0

        if tid >= 0:
            raw_words = [w for w, _ in (tema.get_topic(tid) or [])[:8]]
            top5 = raw_words[:N_KATA]
            if len(top5) >= 2:
                words_top5.append(top5)
            kata_str = ", ".join(raw_words)
            aspek_nama, aspek_kode, cocok_str = sarankan_aspek_315(raw_words)
            nama_tampil = f"T{tid} · {', '.join(raw_words[:3])}" if raw_words else f"Topik {tid}"
            baris_peta.append({
                "id_topik": tid,
                "kata_kunci_ctfidf": kata_str,
                "n_ulasan": int(mask.sum()),
                "aspek_bisnis_315_saran": aspek_nama,
                "kode_aspek_layanan": aspek_kode,
                "kata_cocok": cocok_str,
                "aspek_manual_final": "",  # Isi manual bila ingin override sesuai Tabel 3.15
                "catatan_penelaah": "",
            })
        else:
            kata_str = ""
            aspek_nama, aspek_kode = "Outlier (dipetakan hybrid)", "hybrid"
            nama_tampil = "Outlier (HDBSCAN -1)"

        baris_topik.append({
            "topik": tid,
            "nama": nama_tampil,
            "kata": kata_str,
            "n": int(mask.sum()),
            "tempat": tempat_n,
            "negatif": neg,
            "netral": net,
            "positif": pos,
            "proporsi_tempat_terbesar": prop_terbesar,
            "aspek_bisnis_saran": aspek_nama,
            "kode_aspek": aspek_kode,
        })

    npmi_val, dukungan_val = npmi(words_top5, d.tokens_topik) if words_top5 else (0.0, 0.0)
    div_val = diversitas_kata(words_top5)

    # 3. Uji stabilitas ARI dengan dua seed UMAP berbeda pada data yang sama
    ari_list = []
    for seed_ulang in (77, 109):
        tema_u = buat_model(vocab, seed_ulang)
        y_u = np.asarray(tema_u.fit_transform(d.dok.tolist(), embeddings=x)[0], dtype=int)
        ari_list.append(float(adjusted_rand_score(y, y_u)))
    ari_mean = float(np.mean(ari_list))

    # 4. Pemetaan hybrid ke kamus aspek layanan_aspek.py (termasuk outlier -1)
    aspek_per_dok = d.dok.map(deteksi)
    peta_aspek_stats: dict[str, dict[str, int]] = {}
    tercakup_semua = 0
    outlier_tercakup = 0
    for i, found in enumerate(aspek_per_dok):
        is_out = y[i] == -1
        if found:
            tercakup_semua += 1
            if is_out:
                outlier_tercakup += 1
        for kode, (masalah, baik) in found.items():
            st = peta_aspek_stats.setdefault(kode, {"total": 0, "dalam_topik": 0, "outlier": 0, "masalah": 0, "apresiasi": 0})
            st["total"] += 1
            if is_out:
                st["outlier"] += 1
            else:
                st["dalam_topik"] += 1
            if masalah:
                st["masalah"] += 1
            if baik:
                st["apresiasi"] += 1

    baris_hybrid = [
        {"kode_aspek": kode, "aspek_tabel_315": KODE_TO_NAMA_315.get(kode, f"Tambahan ({kode})"), **vals}
        for kode, vals in sorted(peta_aspek_stats.items(), key=lambda kv: -kv[1]["total"])
    ]

    # 5. Simpan seluruh tabel agregat
    pd.DataFrame(baris_topik).to_csv(PUBLIK_UMAP / "topik.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(baris_peta).to_csv(PUBLIK_UMAP / "pemetaan_aspek_tabel315.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(baris_hybrid).to_csv(PUBLIK_UMAP / "hybrid_aspek.csv", index=False, encoding="utf-8-sig")

    ringkas_umap = {
        "metode": "UMAP + HDBSCAN + c-TF-IDF",
        "n": int(len(d)),
        "tempat": int(d.id_tempat.nunique()),
        "k_topik": k_topik,
        "n_outlier": n_outlier,
        "persen_outlier": float(n_outlier / len(d)),
        "cakupan": cakupan,
        "npmi": float(npmi_val),
        "dukungan": float(dukungan_val),
        "diversitas": div_val,
        "ari": ari_mean,
        "ari_seed77": ari_list[0],
        "ari_seed109": ari_list[1],
        "hybrid_tercakup_semua": tercakup_semua,
        "hybrid_persen_semua": float(tercakup_semua / len(d)),
        "hybrid_outlier_tercakup": outlier_tercakup,
        "hybrid_persen_outlier_tercakup": float(outlier_tercakup / n_outlier) if n_outlier else 0.0,
        "umap_params": UMAP_PARAMS,
        "hdbscan_params": HDBSCAN_PARAMS,
        "seed": SEED,
        "durasi_detik": round(time.perf_counter() - mulai, 2),
        "model": meta["model"],
        "revisi": meta["revisi"],
        "paket": {p: version(p) for p in ("bertopic", "umap-learn", "hdbscan", "scikit-learn", "numpy")},
    }
    simpan(PUBLIK_UMAP / "ringkasan.json", ringkas_umap)

    # 6. Tabel perbandingan paralel terhadap PCA + KMeans + c-TF-IDF
    pca_json = PUBLIK_PCA / "ringkasan.json"
    perbandingan = []
    if pca_json.is_file():
        rp = json.loads(pca_json.read_text(encoding="utf-8"))
        cak_pca = float(rp.get("cakupan_gabungan", rp.get("cakupan_luar", 0.0)))
        perbandingan.append({
            "metode": "PCA + KMeans + c-TF-IDF",
            "jumlah_topik": int(rp["k_final"]),
            "n_outlier": int(rp.get("review_final", 0)),
            "persen_outlier": round(1.0 - cak_pca, 4),
            "cakupan": round(cak_pca, 4),
            "npmi": round(float(rp.get("npmi_luar", 0.0)), 4),
            "ari": round(float(rp.get("ari_luar", 0.0)), 4),
            "diversitas": round(float(rp.get("diversitas", 0.0)), 4),
            "catatan": "Deterministik, ringan untuk cloud (5-fold lintas tempat)",
        })
    perbandingan.append({
        "metode": "UMAP + HDBSCAN + c-TF-IDF",
        "jumlah_topik": k_topik,
        "n_outlier": n_outlier,
        "persen_outlier": round(float(n_outlier / len(d)), 4),
        "cakupan": round(cakupan, 4),
        "npmi": round(float(npmi_val), 4),
        "ari": round(ari_mean, 4),
        "diversitas": round(div_val, 4),
        "catatan": "Sesuai dokumen III-23; outlier otomatis -1 (full dev, ARI 2 seed UMAP)",
    })
    pd.DataFrame(perbandingan).to_csv(PUBLIK_UMAP / "perbandingan_metode.csv", index=False, encoding="utf-8-sig")

    print(json.dumps({k: v for k, v in ringkas_umap.items() if k not in ("paket", "umap_params", "hdbscan_params")}, indent=2), flush=True)
    print(pd.DataFrame(perbandingan).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
