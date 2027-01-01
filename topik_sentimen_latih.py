"""BERTopic UMAP + HDBSCAN + c-TF-IDF terpisah per kelompok sentimen (aditif, sesuai Bab 3.5.4 hal. III-22).

Menggunakan sumber data dan embedding yang sama dari topik_data.py.
Keluaran agregat (tanpa teks mentah) disimpan di hasil/bertopic_sentimen/.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import time

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from data_dev import HASIL, LABELS
from layanan_aspek import deteksi
from topik_data import baca
from topik_latih import N_KATA, SEED, kosakata, npmi, simpan
from topik_prediksi import istilah
from topik_umap_latih import KODE_TO_NAMA_315, sarankan_aspek_315

PUBLIK_SENT = HASIL / "bertopic_sentimen"

# Parameter disesuaikan dengan ukuran sampel tiap kelas (Negatif/Netral jauh lebih kecil dari Positif)
KONFIG_KELAS = {
    0: dict(label="Negatif", min_cluster_size=12, n_neighbors=10, min_df_tempat=2, min_df_dok=4, subcluster_k=5),
    1: dict(label="Netral", min_cluster_size=12, n_neighbors=10, min_df_tempat=2, min_df_dok=3, subcluster_k=0),
    2: dict(label="Positif", min_cluster_size=40, n_neighbors=15, min_df_tempat=6, min_df_dok=15, subcluster_k=0),
}


def kosakata_lokal(d: pd.DataFrame, min_tempat: int, min_dok: int) -> list[str]:
    from collections import Counter

    counts = Counter()
    docs = Counter()
    for _, gr in d.groupby("id_tempat"):
        tmp = set()
        for tok in gr.tokens_topik:
            docs.update(tok)
            tmp.update(tok)
        counts.update(tmp)
    return sorted(t for t, n in counts.items() if n >= min_tempat and min_dok <= docs[t] <= 0.65 * len(d))


def jalankan_kelompok(d_sub: pd.DataFrame, x_sub: np.ndarray, kode_y: int) -> tuple[list[dict], dict]:
    cfg = KONFIG_KELAS[kode_y]
    label = cfg["label"]
    vocab = kosakata_lokal(d_sub, cfg["min_df_tempat"], cfg["min_df_dok"])
    if len(vocab) < 20:
        vocab = sorted({t for toks in d_sub.tokens_topik for t in toks})

    umap_model = UMAP(
        n_neighbors=min(cfg["n_neighbors"], max(5, len(d_sub) - 2)),
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=SEED,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=cfg["min_cluster_size"],
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer = CountVectorizer(vocabulary=vocab, tokenizer=istilah, token_pattern=None, lowercase=False)
    tema = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        ctfidf_model=ClassTfidfTransformer(),
        top_n_words=10,
        calculate_probabilities=False,
        verbose=False,
    )
    labels, _ = tema.fit_transform(d_sub.dok.tolist(), embeddings=x_sub)
    y = np.asarray(labels, dtype=int)

    # Jika satu topik mendominasi (>60%) pada kelompok Negatif, lakukan sub-clustering KMeans agar keluhan lebih rinci
    if cfg.get("subcluster_k", 0) > 1:
        uniq, cnts = np.unique(y[y >= 0], return_counts=True)
        if len(uniq) > 0 and cnts.max() / len(y) > 0.60:
            from sklearn.cluster import KMeans
            from sklearn.decomposition import PCA

            big_tid = int(uniq[np.argmax(cnts)])
            big_mask = y == big_tid
            big_idx = np.flatnonzero(big_mask)
            n_sub = int(cfg["subcluster_k"])
            if len(big_idx) >= n_sub * 10:
                x_big = PCA(n_components=min(16, x_sub.shape[1], len(big_idx) - 1), random_state=SEED).fit_transform(x_sub[big_idx])
                sub_lbl = KMeans(n_clusters=n_sub, n_init=10, random_state=SEED).fit_predict(x_big)
                # Bangun ulang label topik: pertahankan topik kecil lain, pecah topik besar menjadi n_sub klaster
                y_new = np.full_like(y, -1)
                next_id = 0
                for old_tid in sorted(int(t) for t in uniq if int(t) != big_tid):
                    y_new[y == old_tid] = next_id
                    next_id += 1
                for s_id in range(n_sub):
                    y_new[big_idx[sub_lbl == s_id]] = next_id
                    next_id += 1
                y = y_new
                # Ekstrak kata kunci c-TF-IDF ulang dari label hasil sub-clustering
                sub_docs = pd.DataFrame({"dok": d_sub.dok.tolist(), "tid": y})
                sub_docs = sub_docs[sub_docs.tid >= 0]
                grouped = sub_docs.groupby("tid")["dok"].apply(" ".join)
                cv = CountVectorizer(vocabulary=vocab, tokenizer=istilah, token_pattern=None, lowercase=False)
                ctf = ClassTfidfTransformer()
                mat = ctf.fit_transform(cv.fit_transform(grouped.tolist())).toarray()
                inv_vocab = np.array(vocab)
                tema_words_override = {
                    int(tid): [str(inv_vocab[j]) for j in np.argsort(-mat[row_i])[:8]]
                    for row_i, tid in enumerate(grouped.index.tolist())
                }
            else:
                tema_words_override = None
        else:
            tema_words_override = None
    else:
        tema_words_override = None

    topik_ids = sorted(int(t) for t in np.unique(y) if t >= 0)
    n_outlier = int((y == -1).sum())
    cakupan = float((y >= 0).mean())

    baris = []
    words_top5 = []
    for tid in topik_ids + ([-1] if n_outlier > 0 else []):
        mask = y == tid
        sub = d_sub.iloc[np.flatnonzero(mask)]
        if tid >= 0:
            if tema_words_override is not None:
                raw_words = tema_words_override.get(tid, [])
            else:
                raw_words = [w for w, _ in (tema.get_topic(tid) or [])[:8]]
            top5 = raw_words[:N_KATA]
            if len(top5) >= 2:
                words_top5.append(top5)
            kata_str = ", ".join(raw_words)
            aspek_nama, aspek_kode, _ = sarankan_aspek_315(raw_words)
            nama = f"{label[:3]} · T{tid} · {', '.join(raw_words[:3])}" if raw_words else f"{label} T{tid}"
        else:
            kata_str = ""
            aspek_nama, aspek_kode = "Outlier (dipetakan kamus aspek)", "hybrid"
            nama = f"{label} · Outlier (-1)"

        baris.append({
            "sentimen": label,
            "topik": tid,
            "nama": nama,
            "kata": kata_str,
            "n": int(mask.sum()),
            "tempat": int(sub.id_tempat.nunique()),
            "persen_dalam_sentimen": round(float(mask.sum() / len(d_sub)), 4),
            "aspek_bisnis_315": aspek_nama,
            "kode_aspek": aspek_kode,
        })

    npmi_val, dukungan_val = npmi(words_top5, d_sub.tokens_topik) if words_top5 else (0.0, 0.0)

    # Ringkasan aspek dari kamus layanan_aspek.py khusus kelompok sentimen ini
    aspek_cnt: dict[str, int] = {}
    for found in d_sub.dok.map(deteksi):
        for kode in found:
            aspek_cnt[kode] = aspek_cnt.get(kode, 0) + 1
    top3_aspek = [
        {"kode": k, "nama": KODE_TO_NAMA_315.get(k, f"Tambahan ({k})"), "n": int(v)}
        for k, v in sorted(aspek_cnt.items(), key=lambda kv: -kv[1])[:5]
    ]

    info = {
        "sentimen": label,
        "n": int(len(d_sub)),
        "tempat": int(d_sub.id_tempat.nunique()),
        "k_topik": len(topik_ids),
        "n_outlier": n_outlier,
        "persen_outlier": round(float(n_outlier / len(d_sub)), 4),
        "cakupan": round(cakupan, 4),
        "npmi": round(float(npmi_val), 4),
        "dukungan": round(float(dukungan_val), 4),
        "min_cluster_size": cfg["min_cluster_size"],
        "n_neighbors": cfg["n_neighbors"],
        "top_aspek_kamus": top3_aspek,
    }
    return baris, info


def main() -> None:
    mulai = time.perf_counter()
    PUBLIK_SENT.mkdir(parents=True, exist_ok=True)
    d, x, meta = baca()
    d = d.copy()
    d["tokens_topik"] = [set(istilah(teks)) for teks in d.dok]

    semua_baris = []
    ringkas_per_kelas = {}
    for kode_y in (0, 1, 2):
        mask = d.y.to_numpy() == kode_y
        d_sub = d.iloc[np.flatnonzero(mask)].reset_index(drop=True)
        x_sub = x[mask]
        label = LABELS[kode_y]
        print(f"Menjalankan BERTopic untuk kelompok {label} ({len(d_sub)} ulasan)...", flush=True)
        baris, info = jalankan_kelompok(d_sub, x_sub, kode_y)
        semua_baris.extend(baris)
        ringkas_per_kelas[label] = info
        print(f"  -> {info['k_topik']} topik, outlier {info['n_outlier']} ({info['persen_outlier']:.1%}), NPMI {info['npmi']:.4f}", flush=True)

    pd.DataFrame(semua_baris).to_csv(PUBLIK_SENT / "topik_per_sentimen.csv", index=False, encoding="utf-8-sig")
    ringkas = {
        "metode": "UMAP + HDBSCAN + c-TF-IDF (terpisah per kelompok sentimen)",
        "n_total": int(len(d)),
        "tempat": int(d.id_tempat.nunique()),
        "seed": SEED,
        "durasi_detik": round(time.perf_counter() - mulai, 2),
        "kelompok": ringkas_per_kelas,
        "model": meta["model"],
        "revisi": meta["revisi"],
    }
    simpan(PUBLIK_SENT / "ringkasan.json", ringkas)
    print(f"Selesai dalam {ringkas['durasi_detik']}s -> {PUBLIK_SENT}", flush=True)


if __name__ == "__main__":
    main()
