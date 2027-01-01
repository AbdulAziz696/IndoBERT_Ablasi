"""Tampilan interaktif Spasial (UTM 48S, Zonasi) & Rekomendasi Skor Peluang S(a,k)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

SUMBER_SPASIAL = Path(__file__).resolve().parent / "hasil" / "spasial"
WARNA_ZONA = {
    "Merah": "#dc2626",
    "Kuning": "#d97706",
    "Hijau": "#16a34a",
}


@st.cache_data(max_entries=2, show_spinner=False)
def baca_spasial(versi: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    titik = pd.read_csv(SUMBER_SPASIAL / "titik_zonasi.csv")
    peluang = pd.read_csv(SUMBER_SPASIAL / "peluang_kategori.csv")
    info = json.loads((SUMBER_SPASIAL / "ringkasan.json").read_text(encoding="utf-8"))
    return titik, peluang, info


def tampilkan_spasial() -> None:
    st.header("Peta zonasi & rekomendasi peluang UMKM", anchor=False)
    st.caption(
        "Implementasi Bab 3.4, 3.6–3.7, dan 4.2/4.4: proyeksi koordinat **UTM Zona 48S (meter)**, "
        "clustering spasial **K-Means++ / DBSCAN**, zonasi persaingan radius **250 m** (`P25`/`P75`), "
        "dan integrasi skor peluang **`S(a,k) = w1·(1 − D(a,k)) + w2·N(a,k)`**."
    )

    berkas = ["titik_zonasi.csv", "peluang_kategori.csv", "ringkasan.json"]
    if not all((SUMBER_SPASIAL / f).is_file() for f in berkas):
        st.info("Data spasial belum tersedia. Jalankan `spasial.py` terlebih dahulu.")
        return

    versi = tuple((SUMBER_SPASIAL / f).stat().st_mtime_ns for f in berkas)
    titik, peluang, info = baca_spasial(versi)

    # KPI ringkas
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total UMKM", f"{info['n_umkm']:,}".replace(",", "."), f"{info['n_kategori']} kategori", delta_color="off", border=True)
    c2.metric("Sarijadi / Sukarasa", f"{info['per_kelurahan'].get('Sarijadi', 0):,}".replace(",", "."), f"Sukarasa: {info['per_kelurahan'].get('Sukarasa', 0):,}".replace(",", "."), delta_color="off", border=True)
    c3.metric("K-Means++ (k=3)", f"Sil {info['kmeans']['silhouette']:.3f}", f"DBI {info['kmeans']['dbi']:.3f}", delta_color="off", border=True)
    c4.metric("Beda zona (gab vs pisah)", f"{info['beda_zona_gab_vs_terpisah']:,}".replace(",", "."), "UMKM bergeser zona", delta_color="off", border=True)

    tab_peta, tab_peluang = st.tabs(
        [":material/map: Peta zonasi (UTM 48S)", ":material/trending_up: Skor peluang S(a,k)"],
        on_change="ignore",
    )

    with tab_peta:
        f1, f2, f3 = st.columns(3)
        kel_opsi = ["Semua"] + sorted(titik["kelurahan"].unique().tolist())
        pilih_kel = f1.selectbox("Kelurahan", kel_opsi, key="sp_kel")
        kat_opsi = ["Semua"] + sorted(titik["kategori"].unique().tolist())
        pilih_kat = f2.selectbox("Kategori usaha", kat_opsi, key="sp_kat")
        mode_zona = f3.segmented_control(
            "Ambang persentil zona",
            options=["Gabungan", "Terpisah per kelurahan"],
            default="Gabungan",
            key="sp_mode_zona",
        ) or "Gabungan"

        kol_zona = "zona_gabungan" if mode_zona == "Gabungan" else "zona_terpisah"
        sub = titik.copy()
        if pilih_kel != "Semua":
            sub = sub[sub["kelurahan"] == pilih_kel]
        if pilih_kat != "Semua":
            sub = sub[sub["kategori"] == pilih_kat]

        if sub.empty:
            st.warning("Tidak ada titik UMKM untuk filter ini.")
        else:
            fig = px.scatter(
                sub,
                x="utm_x",
                y="utm_y",
                color=kol_zona,
                symbol="kelurahan",
                color_discrete_map=WARNA_ZONA,
                hover_data=["id_anon", "kategori", "tetangga_250m", "rating_rata", "jumlah_ulasan", "klaster_kmeans"],
                labels={"utm_x": "UTM Easting X (meter)", "utm_y": "UTM Northing Y (meter)", kol_zona: "Zona"},
            )
            fig.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption(
                f"Menampilkan **{len(sub):,}** titik UMKM anonim (tanpa nama/alamat). "
                f"Ambang gabungan `250 m`: `P25 = {info['ambang_gabungan']['p25']:.0f}`, "
                f"`P75 = {info['ambang_gabungan']['p75']:.0f}` tetangga. "
                f"Sebanyak **{info['beda_zona_gab_vs_terpisah']:,}** usaha berubah zona bila ambang dipisah per kelurahan."
            )

        vc = sub[kol_zona].value_counts().reindex(["Merah", "Kuning", "Hijau"], fill_value=0).reset_index()
        vc.columns = ["Zona", "Jumlah UMKM"]
        st.dataframe(vc, hide_index=True)

    with tab_peluang:
        st.caption(
            "Menghitung ulang **`S(a,k) = w1 · (1 − D(a,k)) + w2 · N(a,k)`** secara instan sesuai bobot pilihanmu "
            "(analisis sensitivitas, `w1 + w2 = 1`). Keluhan teratas menjadi **syarat keberhasilan**."
        )
        s1, s2 = st.columns([1.2, 1])
        w1 = s1.slider("Bobot ruang/kepadatan (`w1`)", 0.0, 1.0, float(info["bobot_default"]["w1"]), 0.05, key="sp_w1")
        w2 = round(1.0 - w1, 2)
        s2.metric("Bobot sentimen negatif (`w2 = 1 − w1`)", f"{w2:.2f}", border=True)

        kel_pel = st.segmented_control(
            "Filter kelurahan peluang",
            options=["Semua", "Sarijadi", "Sukarasa"],
            default="Semua",
            key="sp_pel_kel",
        ) or "Semua"

        df_p = peluang.copy()
        df_p["skor_peluang"] = (w1 * (1.0 - df_p["d_norm"]) + w2 * df_p["prop_negatif"]).round(4)
        if kel_pel != "Semua":
            df_p = df_p[df_p["kelurahan"] == kel_pel]
        df_p = df_p.sort_values("skor_peluang", ascending=False).reset_index(drop=True)

        fig_p = px.bar(
            df_p.head(12),
            x="skor_peluang",
            y="kategori",
            color="kelurahan",
            orientation="h",
            barmode="group",
            text_auto=".3f",
            labels={"skor_peluang": "Skor peluang S(a,k)", "kategori": "Kategori"},
        )
        fig_p.update_layout(height=360, margin=dict(l=10, r=15, t=10, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_p, width="stretch")

        st.dataframe(
            df_p[[
                "kelurahan", "kategori", "n_usaha", "d_norm", "n_ulasan_oof",
                "prop_negatif", "skor_peluang", "sumber_sentimen", "syarat_keberhasilan"
            ]],
            hide_index=True,
            column_config={
                "kelurahan": "Kelurahan",
                "kategori": "Kategori",
                "n_usaha": st.column_config.NumberColumn("Usaha", format="%d"),
                "d_norm": st.column_config.NumberColumn("D(a,k)", format="%.3f"),
                "n_ulasan_oof": st.column_config.NumberColumn("Ulasan", format="%d"),
                "prop_negatif": st.column_config.NumberColumn("N(a,k)", format="%.1%"),
                "skor_peluang": st.column_config.NumberColumn("S(a,k)", format="%.4f"),
                "sumber_sentimen": "Sumber",
                "syarat_keberhasilan": "Syarat keberhasilan",
            },
        )
        st.download_button(
            "Unduh tabel peluang S(a,k) (CSV)",
            df_p.to_csv(index=False).encode("utf-8-sig"),
            file_name="peluang_umkm_sak.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
            key="sp_unduh",
        )
