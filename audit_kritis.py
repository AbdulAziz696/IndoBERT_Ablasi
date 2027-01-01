"""Audit kritis independen (poin 2, 3, 4, 6): domain/place skew, kalibrasi OOF, dan stabilitas UMAP lintas tempat.

Tidak mengubah model atau bobot yang sudah ada. Hanya menyimpan tabel agregat (tanpa teks mentah) di hasil/audit_kritis/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, adjusted_rand_score
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from data_dev import HASIL, LOKAL, bagian, muat
from topik_data import baca as baca_topik
from topik_latih import SEED, kosakata
from topik_prediksi import istilah

OUT = HASIL / "audit_kritis"


def load_oof(paths: list, ref: pd.DataFrame) -> np.ndarray:
    x = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "p_negatif" in x.columns:
        x = x.rename(columns={"p_negatif": "p0", "p_netral": "p1", "p_positif": "p2"})
    m = ref.merge(
        x[["id_ulasan", "id_tempat", "fold", "y", "p0", "p1", "p2"]],
        on=["id_ulasan", "id_tempat", "fold", "y"],
        validate="1:1",
    )
    p = m[["p0", "p1", "p2"]].to_numpy(float)
    return p / p.sum(1, keepdims=True)


def cek_skew_per_tempat(ref: pd.DataFrame, models: dict[str, np.ndarray]) -> dict:
    """Evaluasi ketimpangan performa antar ukuran tempat (kecil/sedang/besar)."""
    ukuran = ref.groupby("id_tempat").size().rename("n_ulasan")
    tmp = ref.join(ukuran, on="id_tempat")
    tmp["bucket"] = pd.cut(
        tmp["n_ulasan"],
        bins=[0, 10, 50, 100000],
        labels=["Kecil (1-10)", "Sedang (11-50)", "Besar (>50)"],
    )

    baris = []
    for mname, probs in models.items():
        pred = probs.argmax(1)
        tmp["pred"] = pred
        tmp["benar"] = (tmp["pred"] == tmp["y"]).astype(int)
        # Rata-rata akurasi per tempat (bobot sama tiap UMKM, tidak didominasi toko raksasa)
        acc_macro_tempat = float(tmp.groupby("id_tempat")["benar"].mean().mean())
        for bkt, gr in tmp.groupby("bucket", observed=True):
            baris.append({
                "model": mname,
                "kelompok_ukuran": str(bkt),
                "n_tempat": int(gr["id_tempat"].nunique()),
                "n_ulasan": int(len(gr)),
                "akurasi": round(float(accuracy_score(gr["y"], gr["pred"])), 4),
                "f1_macro": round(float(f1_score(gr["y"], gr["pred"], labels=[0, 1, 2], average="macro", zero_division=0)), 4),
                "acc_macro_per_tempat": round(acc_macro_tempat, 4),
                "nll": round(float(log_loss(gr["y"], probs[gr.index], labels=[0, 1, 2])), 4),
            })

    df_out = pd.DataFrame(baris)
    df_out.to_csv(OUT / "per_ukuran_tempat.csv", index=False, encoding="utf-8-sig")

    # Ringkas distribusi ulasan per tempat
    q = ukuran.quantile([0.25, 0.5, 0.75, 0.90, 0.99]).to_dict()
    return {
        "n_tempat": int(len(ukuran)),
        "median_ulasan_per_tempat": float(ukuran.median()),
        "top_10_persen_porsi_ulasan": round(float(ukuran.nlargest(max(1, int(len(ukuran) * 0.1))).sum() / len(ref)), 4),
        "kuantil_ukuran_tempat": {str(k): float(v) for k, v in q.items()},
    }


def cek_kalibrasi_oof(ref: pd.DataFrame, models: dict[str, np.ndarray]) -> pd.DataFrame:
    """Cek apakah suhu optimal (nested per fold: fit di 4 fold, evaluasi di 1 fold) memperbaiki NLL."""
    y = ref.y.to_numpy()
    folds = ref.fold.to_numpy()
    rows = []
    for name, p in models.items():
        z = np.log(np.clip(p, 1e-9, 1.0))
        p_cal = np.zeros_like(p)
        suhu_list = []
        for f in range(1, 6):
            tr = folds != f
            te = folds == f

            def obj(t):
                lp = log_softmax(z[tr] / t, axis=1)
                return float(-lp[np.arange(tr.sum()), y[tr]].mean())

            res = minimize_scalar(obj, bounds=(0.5, 3.0), method="bounded")
            t_opt = float(res.x)
            suhu_list.append(t_opt)
            p_cal[te] = np.exp(log_softmax(z[te] / t_opt, axis=1))

        nll_asli = float(log_loss(y, p, labels=[0, 1, 2]))
        nll_cal = float(log_loss(y, p_cal, labels=[0, 1, 2]))
        f1_asli = float(f1_score(y, p.argmax(1), labels=[0, 1, 2], average="macro"))
        f1_cal = float(f1_score(y, p_cal.argmax(1), labels=[0, 1, 2], average="macro"))
        rows.append({
            "model": name,
            "nll_asli": round(nll_asli, 4),
            "nll_temp_cal": round(nll_cal, 4),
            "delta_nll": round(nll_cal - nll_asli, 4),
            "suhu_rata2": round(float(np.mean(suhu_list)), 4),
            "f1_macro_asli": round(f1_asli, 4),
            "f1_macro_cal": round(f1_cal, 4),
            "membaik_nll": nll_cal < nll_asli,
        })
    df_c = pd.DataFrame(rows)
    df_c.to_csv(OUT / "kalibrasi_nested.csv", index=False, encoding="utf-8-sig")
    return df_c


def cek_umap_lintas_tempat() -> pd.DataFrame:
    """Uji stabilitas lintas tempat UMAP+HDBSCAN (5 fold: fit 80% tempat, evaluasi konsistensi pada 20% tempat)."""
    from hdbscan import HDBSCAN, approximate_predict
    from umap import UMAP

    d, x, _ = baca_topik()
    # Hitung label acuan full-dev cepat dengan UMAP+HDBSCAN
    u_ref = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    z_ref = u_ref.fit_transform(x)
    h_ref = HDBSCAN(min_cluster_size=50, metric="euclidean", cluster_selection_method="eom", prediction_data=True).fit(z_ref)
    y_ref = np.asarray(h_ref.labels_, dtype=int)

    rows = []
    for f in range(1, 6):
        roles = bagian(d, f)
        ix_tr = np.concatenate([roles["train"], roles["val"]])
        ix_te = roles["outer"]
        u = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED + f)
        z_tr = u.fit_transform(x[ix_tr])
        h = HDBSCAN(min_cluster_size=50, metric="euclidean", cluster_selection_method="eom", prediction_data=True).fit(z_tr)
        z_te = u.transform(x[ix_te])
        y_te_pred, _ = approximate_predict(h, z_te)
        y_te_pred = np.asarray(y_te_pred, dtype=int)

        ari_all = float(adjusted_rand_score(y_ref[ix_te], y_te_pred))
        cakupan_tr = float((np.asarray(h.labels_) >= 0).mean())
        cakupan_te = float((y_te_pred >= 0).mean())
        rows.append({
            "fold": f,
            "k_topik_tr": int(len([t for t in np.unique(h.labels_) if t >= 0])),
            "cakupan_latih": round(cakupan_tr, 4),
            "cakupan_luar": round(cakupan_te, 4),
            "gap_cakupan": round(abs(cakupan_tr - cakupan_te), 4),
            "ari_vs_full": round(ari_all, 4),
        })
    df_u = pd.DataFrame(rows)
    df_u.to_csv(OUT / "umap_lintas_tempat.csv", index=False, encoding="utf-8-sig")
    return df_u


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = muat()
    cols = [f"fold_{f}" for f in range(1, 6)]
    ref = df[["id_ulasan", "id_tempat", "y"]].copy()
    ref["fold"] = np.argmax(df[cols].eq("outer").to_numpy(), axis=1) + 1
    ref = ref.sort_values("id_ulasan").reset_index(drop=True)

    p0 = load_oof([LOKAL / "kalibrasi" / "oof_P0_raw.csv"], ref)
    v2_dir = LOKAL.parents[1] / "IndoBERT_Eksperimen_v2" / "lokal" / "model"
    bal_dir = LOKAL / "balancing"

    b1 = load_oof([bal_dir / "B1_oversample_ce" / f"fold_{f}" / "outer.csv" for f in range(1, 6)], ref)
    b4 = load_oof([bal_dir / "B4_soft_over_reg" / f"fold_{f}" / "outer.csv" for f in range(1, 6)], ref)
    b5 = load_oof([bal_dir / "B5_soft_over_ord" / f"fold_{f}" / "outer.csv" for f in range(1, 6)], ref)
    e7 = load_oof([v2_dir / "E7_f8_ord_lr3" / f"fold_{f}" / "outer.csv" for f in range(1, 6)], ref)

    ens_b145 = (b1 + b4 + b5) / 3.0
    ens_b145 = ens_b145 / ens_b145.sum(1, keepdims=True)

    models = {
        "P0_raw": p0,
        "E7_f8_ord_lr3": e7,
        "B4_soft_over_reg": b4,
        "Ens(B1+B4+B5)": ens_b145,
    }

    print("=== 1. DOMAIN / PLACE SKEW ===")
    info_skew = cek_skew_per_tempat(ref, models)
    print(json.dumps(info_skew, indent=2))
    print(pd.read_csv(OUT / "per_ukuran_tempat.csv").to_string(index=False))

    print("\n=== 2. NESTED TEMPERATURE CALIBRATION (5-FOLD) ===")
    df_cal = cek_kalibrasi_oof(ref, models)
    print(df_cal.to_string(index=False))

    print("\n=== 3. UMAP+HDBSCAN 5-FOLD LINTAS TEMPAT ===")
    df_u = cek_umap_lintas_tempat()
    print(df_u.to_string(index=False))
    print(f"Mean gap_cakupan={df_u['gap_cakupan'].mean():.4f}, Mean ARI_vs_full={df_u['ari_vs_full'].mean():.4f}")

    ringkas = {
        "place_skew": info_skew,
        "umap_5fold_mean_gap_cakupan": round(float(df_u["gap_cakupan"].mean()), 4),
        "umap_5fold_mean_ari_vs_full": round(float(df_u["ari_vs_full"].mean()), 4),
        "umap_5fold_mean_k": round(float(df_u["k_topik_tr"].mean()), 2),
    }
    (OUT / "ringkasan.json").write_text(json.dumps(ringkas, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
