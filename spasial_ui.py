"""Tampilan interaktif Spasial (Peta Leaflet, UTM 48S, Zonasi) & Rekomendasi Skor Peluang S(a,k)."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import folium
    from folium.plugins import Fullscreen, HeatMap, MarkerCluster, MiniMap
    from streamlit_folium import st_folium

    _FOLIUM_TERSEDIA = True
except ImportError:
    _FOLIUM_TERSEDIA = False

SUMBER_SPASIAL = Path(__file__).resolve().parent / "hasil" / "spasial"
WARNA_ZONA = {
    "Merah": "#dc2626",
    "Kuning": "#d97706",
    "Hijau": "#16a34a",
}
LABEL_ZONA = {
    "Merah": "Tinggi (kompetisi padat, ≥ P75)",
    "Kuning": "Sedang (P25 – < P75)",
    "Hijau": "Rendah (peluang ruang, < P25)",
}

# Titik acuan kampus terverifikasi di dalam & perbatasan langsung Kel. Sarijadi & Sukarasa
KAMPUS_ACUAN: list[dict] = [
    {
        "nama": "ULBI (Poltekpos & STIMLOG)",
        "singkat": "ULBI",
        "status": "Dalam Kel. Sarijadi",
        "alamat": "Jl. Sariasih No. 54, Kel. Sarijadi, Kec. Sukasari",
        "latitude": -6.874714,
        "longitude": 107.575622,
        "dalam_kelurahan": True,
    },
    {
        "nama": "Politeknik Negeri Bandung (POLBAN)",
        "singkat": "POLBAN",
        "status": "Perbatasan utara Sarijadi",
        "alamat": "Jl. Gegerkalong Hilir, Ciwaruga (berbatasan langsung dengan Sarijadi)",
        "latitude": -6.872290,
        "longitude": 107.574600,
        "dalam_kelurahan": False,
    },
    {
        "nama": "Universitas Pasundan (Unpas) Setiabudhi",
        "singkat": "Unpas IV",
        "status": "Perbatasan timur Sukarasa",
        "alamat": "Jl. Dr. Setiabudhi No. 193, Kel. Gegerkalong, Kec. Sukasari",
        "latitude": -6.866502,
        "longitude": 107.593245,
        "dalam_kelurahan": False,
    },
    {
        "nama": "Poltekpar NHI Bandung",
        "singkat": "Poltekpar NHI",
        "status": "Perbatasan timur Sukarasa",
        "alamat": "Jl. Dr. Setiabudhi No. 186, Hegarmanah, Kec. Cidadap",
        "latitude": -6.868400,
        "longitude": 107.594700,
        "dalam_kelurahan": False,
    },
    {
        "nama": "Universitas Pendidikan Indonesia (UPI)",
        "singkat": "UPI",
        "status": "Perbatasan timur laut Sukarasa",
        "alamat": "Jl. Dr. Setiabudhi No. 229, Kel. Isola, Kec. Sukasari",
        "latitude": -6.861100,
        "longitude": 107.594300,
        "dalam_kelurahan": False,
    },
]
RADIUS_KAMPUS_M = 500.0


def _jarak_haversine_m(lat1: float, lon1: float, lat2_arr, lon2_arr):
    """Jarak geodesik (meter) antara satu titik acuan dan array titik lat/lon."""
    import numpy as np

    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2_arr)
    dp = np.radians(lat2_arr - lat1)
    dl = np.radians(lon2_arr - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def ringkas_umkm_sekitar_kampus(sub: pd.DataFrame, kol_zona: str, radius_m: float = RADIUS_KAMPUS_M) -> pd.DataFrame:
    """Hitung jumlah UMKM terfilter dalam radius tertentu dari setiap kampus acuan."""
    lats = sub["latitude"].to_numpy(float)
    lons = sub["longitude"].to_numpy(float)
    baris = []
    for k in KAMPUS_ACUAN:
        if len(sub) == 0:
            n_rad = n_hijau = n_merah = 0
            terdekat = None
        else:
            d = _jarak_haversine_m(k["latitude"], k["longitude"], lats, lons)
            mask = d <= radius_m
            n_rad = int(mask.sum())
            z_rad = sub.loc[mask, kol_zona]
            n_hijau = int((z_rad == "Hijau").sum())
            n_merah = int((z_rad == "Merah").sum())
            terdekat = round(float(d.min()), 0)
        baris.append({
            "Kampus": k["singkat"],
            "Status lokasi": k["status"],
            f"UMKM ≤ {int(radius_m)} m": n_rad,
            "Zona Hijau": n_hijau,
            "Zona Merah": n_merah,
            "Jarak terdekat (m)": terdekat,
        })
    return pd.DataFrame(baris)


def buat_peta_leaflet(
    sub: pd.DataFrame,
    kol_zona: str,
    pakai_heatmap: bool = False,
    pakai_klaster: bool = False,
    pakai_kampus: bool = True,
    pakai_radius_kampus: bool = False,
) -> "folium.Map":
    """Bangun peta interaktif Leaflet (open-source, gratis, tanpa API key)."""
    lat_mean = float(sub["latitude"].mean())
    lon_mean = float(sub["longitude"].mean())

    peta = folium.Map(
        location=[lat_mean, lon_mean],
        zoom_start=15,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )

    # Pilihan basemap 100% open-source & gratis tanpa API key
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap (Jalan)",
        overlay=False,
        control=True,
        show=True,
    ).add_to(peta)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, DeLorme, NAVTEQ, USGS",
        name="Esri Street Map (Bersih)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(peta)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Esri Satelit (Realistis)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(peta)
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="Map data: &copy; OpenStreetMap contributors, SRTM | Map style: &copy; OpenTopoMap (CC-BY-SA)",
        name="OpenTopoMap (Topografi)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(peta)

    Fullscreen(position="topleft").add_to(peta)
    MiniMap(toggle_display=True, position="bottomright", minimized=True).add_to(peta)

    if pakai_heatmap:
        t_max = max(float(sub["tetangga_250m"].max()), 1.0)
        heat_data = [
            [float(r.latitude), float(r.longitude), max(float(r.tetangga_250m) / t_max, 0.1)]
            for r in sub.itertuples(index=False)
        ]
        HeatMap(
            heat_data,
            name="Heatmap kepadatan (250 m)",
            radius=18,
            blur=22,
            min_opacity=0.25,
            gradient={0.2: "#16a34a", 0.55: "#f59e0b", 1.0: "#dc2626"},
            show=True,
        ).add_to(peta)

    wadah: folium.FeatureGroup | MarkerCluster
    if pakai_klaster:
        wadah = MarkerCluster(name="Titik UMKM (Klaster)", show=True)
    else:
        wadah = folium.FeatureGroup(name="Titik UMKM (Anonim)", show=True)

    for r in sub.itertuples(index=False):
        zona = str(getattr(r, kol_zona))
        warna = WARNA_ZONA.get(zona, "#64748b")
        id_anon = html.escape(str(r.id_anon))
        kel = html.escape(str(r.kelurahan))
        kat = html.escape(str(r.kategori))
        popup_html = (
            f"<div style='font-family:system-ui,sans-serif;font-size:12px;line-height:1.45;min-width:190px;'>"
            f"<b style='font-size:13px;'>{id_anon}</b> · <span style='color:{warna};font-weight:700;'>Zona {zona}</span><br>"
            f"<b>Kelurahan:</b> {kel}<br>"
            f"<b>Kategori:</b> {kat}<br>"
            f"<b>Tetangga (250 m):</b> {int(r.tetangga_250m)} usaha<br>"
            f"<b>Rating rata-rata:</b> {float(r.rating_rata):.2f} ({int(r.jumlah_ulasan)} ulasan)<br>"
            f"<b>Klaster K-Means++:</b> {int(r.klaster_kmeans)}<br>"
            f"<span style='color:#64748b;font-size:11px;'>{float(r.latitude):.5f}, {float(r.longitude):.5f}</span>"
            f"</div>"
        )
        tooltip_txt = f"{id_anon} | {r.kategori} | Zona {zona} ({int(r.tetangga_250m)} tetangga)"
        folium.CircleMarker(
            location=[float(r.latitude), float(r.longitude)],
            radius=5,
            color="#ffffff" if not pakai_klaster else warna,
            weight=1,
            fill=True,
            fill_color=warna,
            fill_opacity=0.82,
            tooltip=tooltip_txt,
            popup=folium.Popup(popup_html, max_width=260),
        ).add_to(wadah)

    wadah.add_to(peta)

    if pakai_kampus:
        fg_kampus = folium.FeatureGroup(name="Titik kampus acuan", show=True)
        for k in KAMPUS_ACUAN:
            warna_pin = "darkblue" if k["dalam_kelurahan"] else "cadetblue"
            warna_lingkar = "#1d4ed8" if k["dalam_kelurahan"] else "#0284c7"
            if pakai_radius_kampus:
                folium.Circle(
                    location=[k["latitude"], k["longitude"]],
                    radius=RADIUS_KAMPUS_M,
                    color=warna_lingkar,
                    weight=1.5,
                    dash_array="5 5",
                    fill=True,
                    fill_color=warna_lingkar,
                    fill_opacity=0.08,
                    tooltip=f"Radius {int(RADIUS_KAMPUS_M)} m — {k['singkat']}",
                ).add_to(fg_kampus)

            popup_k = (
                f"<div style='font-family:system-ui,sans-serif;font-size:12px;line-height:1.45;min-width:200px;'>"
                f"<b style='font-size:13px;color:{warna_lingkar};'>{html.escape(k['nama'])}</b><br>"
                f"<b>Status:</b> {html.escape(k['status'])}<br>"
                f"<b>Alamat:</b> {html.escape(k['alamat'])}<br>"
                f"<span style='color:#64748b;font-size:11px;'>{k['latitude']:.6f}, {k['longitude']:.6f}</span>"
                f"</div>"
            )
            folium.Marker(
                location=[k["latitude"], k["longitude"]],
                tooltip=f"🎓 {k['singkat']} ({k['status']})",
                popup=folium.Popup(popup_k, max_width=270),
                icon=folium.Icon(color=warna_pin, icon="graduation-cap", prefix="fa"),
            ).add_to(fg_kampus)
        fg_kampus.add_to(peta)

    folium.LayerControl(position="topright", collapsed=True).add_to(peta)

    if len(sub) > 1:
        lat_min, lat_max = float(sub["latitude"].min()), float(sub["latitude"].max())
        lon_min, lon_max = float(sub["longitude"].min()), float(sub["longitude"].max())
        if pakai_kampus:
            lat_min = min(lat_min, min(k["latitude"] for k in KAMPUS_ACUAN))
            lat_max = max(lat_max, max(k["latitude"] for k in KAMPUS_ACUAN))
            lon_min = min(lon_min, min(k["longitude"] for k in KAMPUS_ACUAN))
            lon_max = max(lon_max, max(k["longitude"] for k in KAMPUS_ACUAN))
        peta.fit_bounds([[lat_min, lon_min], [lat_max, lon_max]], padding=(22, 22))
    return peta


@st.cache_data(max_entries=2, show_spinner=False)
def baca_spasial(versi: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    titik = pd.read_csv(SUMBER_SPASIAL / "titik_zonasi.csv")
    peluang = pd.read_csv(SUMBER_SPASIAL / "peluang_kategori.csv")
    info = json.loads((SUMBER_SPASIAL / "ringkasan.json").read_text(encoding="utf-8"))
    return titik, peluang, info


def tampilkan_spasial() -> None:
    st.header("Peta zonasi & rekomendasi peluang UMKM", anchor=False)
    st.caption(
        "Implementasi Bab 3.4, 3.6–3.7, dan 4.2/4.4: peta interaktif **Leaflet/OpenStreetMap** (`lat`/`lon` anonim), "
        "proyeksi **UTM Zona 48S (meter)**, clustering **K-Means++ / DBSCAN**, zonasi persaingan radius **250 m** (`P25`/`P75`), "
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
        [":material/map: Peta sebaran & zonasi", ":material/trending_up: Skor peluang S(a,k)"],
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

        g1, g2, g3 = st.columns([1, 1.3, 1.1])
        pilih_zona = g1.pills(
            "Filter zona persaingan",
            options=["Merah", "Kuning", "Hijau"],
            selection_mode="multi",
            default=["Merah", "Kuning", "Hijau"],
            key="sp_zona_filter",
        )
        punya_latlon = {"latitude", "longitude"}.issubset(titik.columns) and _FOLIUM_TERSEDIA
        opsi_mode = ["Peta interaktif (Leaflet)", "Plot UTM 48S (meter)"] if punya_latlon else ["Plot UTM 48S (meter)"]
        mode_peta = g2.segmented_control(
            "Tampilan peta",
            options=opsi_mode,
            default=opsi_mode[0],
            key="sp_mode_peta",
        ) or opsi_mode[0]
        lapisan = []
        if mode_peta == "Peta interaktif (Leaflet)":
            lapisan = g3.pills(
                "Lapisan tambahan",
                options=["Kampus acuan", "Radius 500 m kampus", "Heatmap kepadatan", "Klaster marker"],
                selection_mode="multi",
                default=["Kampus acuan"],
                key="sp_lapisan",
            ) or []

        kol_zona = "zona_gabungan" if mode_zona == "Gabungan" else "zona_terpisah"
        sub = titik.copy()
        if pilih_kel != "Semua":
            sub = sub[sub["kelurahan"] == pilih_kel]
        if pilih_kat != "Semua":
            sub = sub[sub["kategori"] == pilih_kat]
        if pilih_zona:
            sub = sub[sub[kol_zona].isin(pilih_zona)]
        else:
            sub = sub.iloc[0:0]

        if sub.empty:
            st.warning("Tidak ada titik UMKM untuk filter ini. Pilih minimal satu zona atau ubah filter kelurahan/kategori.")
        elif mode_peta == "Peta interaktif (Leaflet)":
            pakai_radius = "Radius 500 m kampus" in lapisan
            pakai_kampus = ("Kampus acuan" in lapisan) or pakai_radius
            peta = buat_peta_leaflet(
                sub,
                kol_zona=kol_zona,
                pakai_heatmap="Heatmap kepadatan" in lapisan,
                pakai_klaster="Klaster marker" in lapisan,
                pakai_kampus=pakai_kampus,
                pakai_radius_kampus=pakai_radius,
            )
            st_folium(peta, width=None, height=520, returned_objects=[], key="sp_folium_map")
            st.caption(
                f"Peta open-source **Leaflet** (OpenStreetMap, Esri Street Map, Esri Satelit, OpenTopoMap — ganti layer lewat ikon kanan atas). "
                f"Menampilkan **{len(sub):,}** titik UMKM **anonim** (tanpa nama/alamat) di Sarijadi–Sukarasa, Bandung. "
                f"Pin biru menandai **kampus acuan mahasiswa** (biru tua = di dalam Kel. Sarijadi, biru muda = perbatasan langsung)."
            )
            st.caption(
                "Legenda zona: "
                ":red[**● Merah**] padat (≥ P75) · "
                ":orange[**● Kuning**] sedang (P25–<P75) · "
                ":green[**● Hijau**] renggang / peluang ruang (< P25) · "
                ":blue[**▲ Kampus acuan**] (ULBI, POLBAN, Unpas IV, Poltekpar NHI, UPI)"
            )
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

        if not _FOLIUM_TERSEDIA:
            st.info("Paket `folium` / `streamlit-folium` belum terpasang; menampilkan plot UTM 48S.")

        vc = sub[kol_zona].value_counts().reindex(["Merah", "Kuning", "Hijau"], fill_value=0).reset_index()
        vc.columns = ["Zona", "Jumlah UMKM"]
        vc["Arti zona"] = vc["Zona"].map(LABEL_ZONA)
        st.dataframe(vc, hide_index=True)

        if punya_latlon and not sub.empty:
            st.subheader("Jangkauan UMKM dari kampus acuan (radius 500 m)", anchor=False)
            df_k = ringkas_umkm_sekitar_kampus(sub, kol_zona=kol_zona, radius_m=RADIUS_KAMPUS_M)
            st.dataframe(
                df_k,
                hide_index=True,
                column_config={
                    f"UMKM ≤ {int(RADIUS_KAMPUS_M)} m": st.column_config.NumberColumn(format="%d"),
                    "Zona Hijau": st.column_config.NumberColumn(format="%d"),
                    "Zona Merah": st.column_config.NumberColumn(format="%d"),
                    "Jarak terdekat (m)": st.column_config.NumberColumn(format="%.0f m"),
                },
            )
            st.caption(
                "Dihitung menggunakan jarak geodesik (Haversine) dari titik kampus ke UMKM terfilter di atas. "
                "Catatan administratif: dari 5 kampus acuan mahasiswa tersebut, **ULBI** berada tepat di dalam **Kel. Sarijadi**, "
                "sedangkan **POLBAN**, **Unpas IV**, **Poltekpar NHI**, dan **UPI** berada di perbatasan langsung Sarijadi–Sukarasa."
            )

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
