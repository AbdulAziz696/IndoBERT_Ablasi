"""Modul Spasial (Bab 3.4 & 4.2) dan Integrasi Skor Peluang S(a,k) (Bab 3.6–3.7 & 4.4).

- Proyeksi WGS 84 -> UTM Zona 48S (meter: Easting X, Northing Y)
- Clustering K-Means++ dan DBSCAN (radius configurable)
- Evaluasi internal: Silhouette Coefficient dan Davies-Bouldin Index (DBI)
- Zonasi persaingan radius 250 m berdasarkan persentil P25 & P75 (gabungan vs terpisah per kelurahan)
- Skor peluang S(a,k) = w1 * (1 - D(a,k)) + w2 * N(a,k) dari prediksi IndoBERT OOF + syarat keberhasilan aspek

Keluaran publik (tanpa nama_usaha/alamat) disimpan di hasil/spasial/ agar aman untuk GitHub & Streamlit Cloud.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import BallTree

from data_dev import DATA, HASIL, LOKAL, OOF_REF, muat
from layanan_aspek import KAMUS, deteksi

LOKASI_PATH = DATA / "umkm_lokasi_raw.parquet"
OUT_SPASIAL = HASIL / "spasial"
RADIUS_M = 250.0
DBSCAN_EPS_M = 300.0
DBSCAN_MIN_SAMPLES = 5
K_KMEANS = 3
W1_DEFAULT = 0.6
W2_DEFAULT = 0.4


def latlon_ke_utm48s(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Konversi WGS 84 (derajat) ke UTM Zona 48S (meter), sesuai persamaan (9) & (10) laporan."""
    a = 6378137.0
    e2 = 0.00669438
    ep2 = 0.0067395
    k0 = 0.9996
    lon0 = math.radians(105.0)
    e0 = 500000.0
    n0 = 10000000.0

    phi = np.radians(lat)
    lam = np.radians(lon)
    n_val = a / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    t_val = np.tan(phi) ** 2
    c_val = ep2 * np.cos(phi) ** 2
    aa = (lam - lon0) * np.cos(phi)

    m_val = a * (
        (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
        + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
        - (35 * e2 ** 3 / 3072) * np.sin(6 * phi)
    )
    easting = e0 + k0 * n_val * (
        aa + (1 - t_val + c_val) * aa ** 3 / 6
        + (5 - 18 * t_val + t_val ** 2 + 72 * c_val - 58 * ep2) * aa ** 5 / 120
    )
    northing = n0 + k0 * (
        m_val + n_val * np.tan(phi) * (
            aa ** 2 / 2 + (5 - t_val + 9 * c_val + 4 * c_val ** 2) * aa ** 4 / 24
            + (61 - 58 * t_val + t_val ** 2 + 600 * c_val - 330 * ep2) * aa ** 6 / 720
        )
    )
    return easting, northing


def tentukan_zona(nilai: np.ndarray, p25: float, p75: float) -> np.ndarray:
    return np.where(nilai >= p75, "Merah", np.where(nilai >= p25, "Kuning", "Hijau"))


def hitung_tetangga_radius(xy: np.ndarray, radius: float = RADIUS_M) -> np.ndarray:
    tree = BallTree(xy, metric="euclidean")
    counts = tree.query_radius(xy, r=radius, count_only=True)
    return np.maximum(counts - 1, 0)


def main() -> None:
    OUT_SPASIAL.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(LOKASI_PATH).copy()
    df = df.dropna(subset=["latitude", "longitude"]).drop_duplicates(subset=["id_tempat"]).reset_index(drop=True)

    # Gunakan utm_x/utm_y jika valid, selainnya hitung dengan rumus WGS84 -> UTM 48S
    if {"utm_x", "utm_y"}.issubset(df.columns) and df[["utm_x", "utm_y"]].notna().all().all():
        x_utm = df["utm_x"].to_numpy(float)
        y_utm = df["utm_y"].to_numpy(float)
    else:
        x_utm, y_utm = latlon_ke_utm48s(df["latitude"].to_numpy(float), df["longitude"].to_numpy(float))
        df["utm_x"] = x_utm
        df["utm_y"] = y_utm
    xy = np.column_stack([x_utm, y_utm])

    # 1. Clustering spasial K-Means++ dan DBSCAN
    km = KMeans(n_clusters=K_KMEANS, init="k-means++", n_init=20, random_state=42)
    lbl_km = km.fit_predict(xy)
    sil_km = float(silhouette_score(xy, lbl_km))
    dbi_km = float(davies_bouldin_score(xy, lbl_km))

    db = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES, metric="euclidean")
    lbl_db = db.fit_predict(xy)
    mask_db = lbl_db >= 0
    k_db = int(len(set(lbl_db[mask_db])))
    sil_db = float(silhouette_score(xy[mask_db], lbl_db[mask_db])) if k_db >= 2 else None
    dbi_db = float(davies_bouldin_score(xy[mask_db], lbl_db[mask_db])) if k_db >= 2 else None

    # 2. Kepadatan tetangga radius 250 m & zonasi (gabungan vs terpisah per kelurahan)
    tetangga = hitung_tetangga_radius(xy, RADIUS_M)
    p25_gab, p75_gab = np.quantile(tetangga, [0.25, 0.75])
    zona_gab = tentukan_zona(tetangga, float(p25_gab), float(p75_gab))

    zona_terpisah = np.empty(len(df), dtype=object)
    ambang_kelurahan = {}
    for kel, idx in df.groupby("kelurahan").groups.items():
        ix = np.asarray(list(idx))
        t_kel = tetangga[ix]
        q25, q75 = np.quantile(t_kel, [0.25, 0.75])
        zona_terpisah[ix] = tentukan_zona(t_kel, float(q25), float(q75))
        ambang_kelurahan[str(kel)] = {"p25": float(q25), "p75": float(q75), "n": int(len(ix))}

    # Simpan titik anonim (tanpa nama_usaha & alamat) untuk visualisasi peta/scatter cloud
    titik = pd.DataFrame({
        "id_anon": [f"U{i+1:04d}" for i in range(len(df))],
        "kelurahan": df["kelurahan"].astype(str),
        "kategori": df["kategori"].astype(str),
        "latitude": np.round(df["latitude"].to_numpy(float), 6),
        "longitude": np.round(df["longitude"].to_numpy(float), 6),
        "utm_x": np.round(x_utm, 2),
        "utm_y": np.round(y_utm, 2),
        "rating_rata": df["rating_rata"].astype(float),
        "jumlah_ulasan": df["jumlah_ulasan"].fillna(0).astype(int),
        "klaster_kmeans": lbl_km.astype(int),
        "klaster_dbscan": lbl_db.astype(int),
        "tetangga_250m": tetangga.astype(int),
        "zona_gabungan": zona_gab,
        "zona_terpisah": zona_terpisah,
    })
    titik.to_csv(OUT_SPASIAL / "titik_zonasi.csv", index=False, encoding="utf-8-sig")

    # 3. Integrasi dengan prediksi IndoBERT OOF untuk Skor Peluang S(a,k)
    df_rev = muat()
    oof_p0 = pd.read_csv(OOF_REF)[["id_ulasan", "id_tempat", "pred"]]
    rev = df_rev.merge(oof_p0, on=["id_ulasan", "id_tempat"], how="inner")
    rev = rev.merge(df[["id_tempat", "kelurahan", "kategori"]], on="id_tempat", how="inner")
    rev["aspek_dict"] = rev["teks"].map(deteksi)

    def rangkum_aspek(sub: pd.DataFrame) -> tuple[str, str]:
        if sub.empty:
            return "-", "-"
        masalah_cnt: dict[str, int] = {}
        baik_cnt: dict[str, int] = {}
        for d_asp in sub["aspek_dict"]:
            for k, (is_bad, is_good) in d_asp.items():
                if is_bad:
                    masalah_cnt[k] = masalah_cnt.get(k, 0) + 1
                if is_good:
                    baik_cnt[k] = baik_cnt.get(k, 0) + 1
        top_bad = ", ".join(KAMUS[k].nama for k, _ in sorted(masalah_cnt.items(), key=lambda kv: -kv[1])[:3]) or "-"
        top_good = ", ".join(KAMUS[k].nama for k, _ in sorted(baik_cnt.items(), key=lambda kv: -kv[1])[:3]) or "-"
        return top_bad, top_good

    # Normalisasi D(a,k) = jumlah usaha (area, kategori) / maks usaha pada area yang sama
    lok_counts = df.groupby(["kelurahan", "kategori"]).size().rename("n_usaha").reset_index()
    max_per_kel = lok_counts.groupby("kelurahan")["n_usaha"].transform("max")
    lok_counts["d_norm"] = lok_counts["n_usaha"] / max_per_kel

    baris_peluang = []
    for _, row in lok_counts.iterrows():
        kel, kat = str(row["kelurahan"]), str(row["kategori"])
        sub = rev[(rev["kelurahan"] == kel) & (rev["kategori"] == kat)]
        sumber_ulasan = "area+kategori"
        if len(sub) < 5:
            # Fallback ke tingkat kelurahan bila ulasan kategori terlalu sedikit
            sub_fb = rev[rev["kelurahan"] == kel]
            if len(sub) == 0:
                sub = sub_fb
                sumber_ulasan = "fallback_kelurahan"
            else:
                sumber_ulasan = "sampel_kecil"

        n_ul = int(len(sub))
        n_neg = int((sub["pred"] == 0).sum()) if n_ul else 0
        n_net = int((sub["pred"] == 1).sum()) if n_ul else 0
        n_pos = int((sub["pred"] == 2).sum()) if n_ul else 0
        prop_neg = float(n_neg / n_ul) if n_ul else 0.0
        d_val = float(row["d_norm"])
        skor_s = W1_DEFAULT * (1.0 - d_val) + W2_DEFAULT * prop_neg
        top_bad, top_good = rangkum_aspek(sub)
        syarat = top_bad if (n_neg > 0 and top_bad != "-") else top_good

        baris_peluang.append({
            "kelurahan": kel,
            "kategori": kat,
            "n_usaha": int(row["n_usaha"]),
            "d_norm": round(d_val, 4),
            "n_ulasan_oof": n_ul,
            "n_negatif": n_neg,
            "n_netral": n_net,
            "n_positif": n_pos,
            "prop_negatif": round(prop_neg, 4),
            "skor_peluang": round(skor_s, 4),
            "sumber_sentimen": sumber_ulasan,
            "keluhan_teratas": top_bad,
            "apresiasi_teratas": top_good,
            "syarat_keberhasilan": syarat,
        })

    df_pel = pd.DataFrame(baris_peluang).sort_values("skor_peluang", ascending=False)
    df_pel.to_csv(OUT_SPASIAL / "peluang_kategori.csv", index=False, encoding="utf-8-sig")

    # Ringkasan perbandingan zona gabungan vs terpisah
    beda_zona = int((zona_gab != zona_terpisah).sum())
    ringkasan = {
        "n_umkm": int(len(df)),
        "per_kelurahan": {str(k): int(v) for k, v in df["kelurahan"].value_counts().items()},
        "n_kategori": int(df["kategori"].nunique()),
        "radius_m": RADIUS_M,
        "ambang_gabungan": {"p25": float(p25_gab), "p75": float(p75_gab)},
        "ambang_terpisah": ambang_kelurahan,
        "beda_zona_gab_vs_terpisah": beda_zona,
        "distribusi_zona_gabungan": {str(k): int(v) for k, v in pd.Series(zona_gab).value_counts().items()},
        "distribusi_zona_terpisah": {str(k): int(v) for k, v in pd.Series(zona_terpisah).value_counts().items()},
        "kmeans": {"k": K_KMEANS, "silhouette": round(sil_km, 4), "dbi": round(dbi_km, 4)},
        "dbscan": {
            "eps_m": DBSCAN_EPS_M,
            "min_samples": DBSCAN_MIN_SAMPLES,
            "k_klaster": k_db,
            "n_noise": int((lbl_db == -1).sum()),
            "silhouette": round(sil_db, 4) if sil_db is not None else None,
            "dbi": round(dbi_db, 4) if dbi_db is not None else None,
        },
        "bobot_default": {"w1": W1_DEFAULT, "w2": W2_DEFAULT},
    }
    (OUT_SPASIAL / "ringkasan.json").write_text(
        json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(ringkasan, indent=2, ensure_ascii=False))
    print("\nTop 10 peluang S(a,k):")
    print(df_pel[["kelurahan", "kategori", "n_usaha", "d_norm", "prop_negatif", "skor_peluang", "syarat_keberhasilan"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
