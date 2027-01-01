"""Eksplorasi agregat BERTopic. Muat penyandi lokal hanya saat ada permintaan."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

SUMBER = Path(__file__).resolve().parent / "hasil" / "bertopic"
SUMBER_UMAP = Path(__file__).resolve().parent / "hasil" / "bertopic_umap"
SUMBER_SENT = Path(__file__).resolve().parent / "hasil" / "bertopic_sentimen"
BINTANG = {"Semua": "n", "1–2 bintang": "negatif", "3 bintang": "netral", "4–5 bintang": "positif"}
KOLOM = ["topik", "nama", "kata", "n", "tempat", "negatif", "netral", "positif"]
UKURAN = {
    "fold": "Fold", "k": "Topik", "n_latih": "Latih", "n_val": "Validasi",
    "n_luar": "Luar", "npmi_latih": "NPMI latih", "npmi_val": "NPMI validasi",
    "npmi_luar": "NPMI luar", "gap_npmi": "Selisih absolut", "cakupan_luar": "Cakupan luar",
    "ari_luar": "ARI luar", "diversitas": "Keragaman",
}


def jumlah(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def persen(x: float) -> str:
    return f"{x:.1%}".replace(".", ",")


def skor(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


@st.cache_data(max_entries=2, show_spinner=False)
def baca_agregat(versi: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Waktu modifikasi ikut menjadi kunci cache agar hasil pelatihan baru terbaca."""
    topik = pd.read_csv(SUMBER / "topik.csv", usecols=KOLOM, keep_default_na=False)[KOLOM]
    fold = pd.read_csv(SUMBER / "evaluasi.csv", usecols=list(UKURAN))[list(UKURAN)]
    ringkas = json.loads((SUMBER / "ringkasan.json").read_text(encoding="utf-8"))
    if (not topik.topik.is_unique or not topik.topik.ge(0).any()
            or topik.topik.ge(0).sum() != int(ringkas["k_final"])
            or int(topik.n.sum()) != int(ringkas["n"])
            or int(fold.n_luar.sum()) != int(ringkas["n"])
            or not topik[["negatif", "netral", "positif"]].sum(axis=1).eq(topik.n).all()
            or set(fold.fold) != {1, 2, 3, 4, 5} or len(fold) != 5):
        raise ValueError("Cakupan data BERTopic tidak konsisten.")
    return topik, fold, ringkas


@st.fragment
def jelajah(topik: pd.DataFrame) -> None:
    opsi = st.segmented_control(
        "Kelompok bintang pada ulasan", list(BINTANG), default="Semua",
        required=True, key="bt_bintang",
    )
    hitung = BINTANG[str(opsi or "Semua")]
    total = int(topik[hitung].sum())
    if total == 0:
        st.info("Tidak ada ulasan pada kelompok bintang ini.")
        return
    data = topik[topik.topik.ge(0)].sort_values([hitung, "topik"], ascending=[False, True])
    tertunda = int(topik.loc[topik.topik.eq(-1), hitung].sum())
    st.caption(
        f"Dari {jumlah(total)} ulasan, {persen((total - tertunda) / total)} mendapat topik. "
        "Filter memakai bintang yang diberikan pengulas. Pilihan model sentimen di panel samping "
        "tidak mengubah hasil BERTopic."
    )
    if total == tertunda:
        st.info("Seluruh ulasan dalam kelompok ini perlu tinjauan.")
        return
    kiri, kanan = st.columns([1.55, 1], gap="medium")
    with kiri.container(border=True, height="stretch"):
        st.subheader("Topik yang paling sering dibahas", anchor=False)
        sumber = data[["nama", hitung]].rename(columns={"nama": "Topik", hitung: "Ulasan"})
        pertama = sumber.iloc[0]
        st.echarts_chart(
            {
                "dataset": {"source": sumber},
                "grid": {"top": 6, "bottom": 8, "left": 0, "right": 58},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "xAxis": {"type": "value", "minInterval": 1},
                "yAxis": {"type": "category", "inverse": True,
                          "axisLabel": {"interval": 0, "width": 150, "overflow": "truncate"}},
                "series": [{"type": "bar", "name": "Ulasan", "barMaxWidth": 20,
                            "encode": {"x": "Ulasan", "y": "Topik"},
                            "label": {"show": True, "position": "right", "formatter": "{@Ulasan}"}}],
            },
            height=max(300, 50 + 31 * len(data)), key="bt_volume",
            alt=f"Topik teratas adalah {pertama.Topik} dengan {jumlah(pertama.Ulasan)} ulasan.",
        )
        with st.grid(2, min_column_width=130):
            st.metric("Mendapat topik", jumlah(total - tertunda))
            st.metric("Perlu tinjauan", jumlah(tertunda))
        st.caption("Grafik hanya menghitung ulasan yang memenuhi ambang kemiripan topiknya.")
    with kanan.container(border=True, height="stretch"):
        st.subheader("Rincian topik", anchor=False)
        pilih = data.set_index("topik")
        kode = st.selectbox(
            "Pilih topik", pilih.index.tolist(), format_func=lambda i: str(pilih.at[i, "nama"]),
            key="bt_pilihan", required=True,
        )
        baris = pilih.loc[kode]
        st.metric("Ulasan dalam kelompok terpilih", jumlah(baris[hitung]))
        st.caption(f"{persen(baris[hitung] / total)} dari {jumlah(total)} ulasan dalam kelompok bintang ini.")
        st.markdown("**Kata kunci**")
        st.text(str(baris.kata))
        st.markdown("**Semua bintang untuk topik ini**")
        st.caption(f"{jumlah(baris.n)} ulasan dari {jumlah(baris.tempat)} tempat.")
        st.table(
            pd.DataFrame([
                {"Bintang": judul.split()[0], "Ulasan": jumlah(baris[kolom]),
                 "Proporsi": persen(baris[kolom] / baris.n) if baris.n else "–"}
                for judul, kolom in BINTANG.items() if kolom != "n"
            ]),
            hide_index=True, border="horizontal",
            alt=f"Jumlah dan proporsi ulasan berdasarkan bintang untuk topik {baris.nama}.",
        )


def evaluasi(fold: pd.DataFrame, info: dict) -> None:
    with st.container(border=True):
        st.subheader("Generalisasi pada tempat lain", anchor=False)
        st.markdown(f"**{info['status']}**")
        for alasan in info["alasan"]:
            istilah = {"gap_npmi": "Selisih NPMI", "ari_luar": "Stabilitas ARI",
                       "npmi_luar": "NPMI luar", "cakupan_luar": "Cakupan luar",
                       "gap_cos": "Selisih kemiripan", "konsentrasi_luar": "Konsentrasi topik terbesar",
                       "dukungan_luar": "Dukungan kata kunci luar", "diversitas": "Keragaman kata kunci"}
            k, _, detail = str(alasan).partition(" ")
            st.caption(f"{istilah.get(k, k)} {detail}")
        with st.grid(4, min_column_width=150):
            for label, k in [
                ("NPMI luar", "npmi_luar"), ("Selisih NPMI", "gap_npmi"),
                ("Stabilitas ARI", "ari_luar"), ("Cakupan luar", "cakupan_luar"),
            ]:
                x = float(info[k])
                st.metric(label, persen(x) if k == "cakupan_luar" else skor(x))
        st.caption(
            f"NPMI luar berkisar antara {skor(fold.npmi_luar.min())} dan {skor(fold.npmi_luar.max())} "
            "pada lima fold. Rerata dapat menyamarkan kelemahan pada sebagian tempat."
        )
        st.caption(
            "Setiap fold memisahkan tempat untuk pelatihan, validasi internal, dan evaluasi luar. "
            "Peta topik memakai model akhir "
            "yang dilatih pada seluruh data pengembangan."
        )
        with st.expander("Lihat lima fold dan arti metrik", icon=":material/query_stats:"):
            st.dataframe(
                fold.rename(columns=UKURAN).round(4), hide_index=True,
                alt=f"Selisih NPMI terbesar dari lima fold mencapai {skor(fold.gap_npmi.max())}.",
            )
            if "npmi_awal" in info and "gap_awal" in info:
                st.markdown(
                    f"Sebagai pembanding, kata kunci asli BERTopic menghasilkan NPMI luar rata-rata "
                    f"**{skor(info['npmi_awal'])}** dengan selisih latih–luar **{skor(info['gap_awal'])}**. "
                    "Pemilihan kata kunci pada tiap fold hanya memakai data latih dan validasi internal."
                )
            st.markdown(
                "NPMI mengukur seberapa sering kata kunci muncul bersama dibandingkan dengan peluangnya "
                "jika setiap kata muncul secara independen. Selisih NPMI adalah rerata selisih absolut "
                "antara bagian latih dan luar. Selisih kecil saja belum cukup untuk menyingkirkan "
                "risiko overfitting. ARI mengukur kesamaan pengelompokan sebelum penyaringan, setelah "
                "memperhitungkan kecocokan acak. Dua pelatihan ulang menggunakan inisialisasi KMeans "
                "berbeda dan masing-masing 90% tempat latih. Cakupan adalah proporsi ulasan yang mendapat topik. "
                f"Keragaman kata kunci mencapai {persen(info['diversitas'])}."
            )
            st.caption(
                "Batas penerimaan ditetapkan oleh proyek. Pemetaan standar di ISO_BERTOPIC.md "
                "tidak menyatakan sertifikasi ISO/IEC. Verifikasi makna topik tetap memerlukan telaah manusia."
            )


@st.fragment
def coba(topik: pd.DataFrame) -> None:
    with st.container(border=True):
        st.subheader("Cari topik ulasan baru", anchor=False)
        st.caption("Model membaca hingga 128 token. Bagian ulasan yang melebihi batas ini dipotong.")
        teks = st.text_input(
            "Teks ulasan tanpa informasi pribadi", key="bt_teks", max_chars=2000,
            placeholder="Makanannya enak, tetapi pesanan lama datang.", live=True, autocomplete="off",
        )
        kirim = st.button("Cari topik", type="primary", icon=":material/search:", key="bt_cari")
    if not kirim:
        return
    if not teks or not teks.strip():
        st.warning("Masukkan teks ulasan terlebih dahulu.")
        return
    try:
        from topik_prediksi import prediksi

        with st.spinner("Mencocokkan ulasan dengan topik lokal…"):
            hasil = prediksi(teks)
        kode = int(hasil["topik"])
        if kode == -1:
            st.warning("Kecocokan belum memadai. Tinjau ulasan ini secara manual.")
        else:
            baris = topik.set_index("topik").loc[kode]
            st.markdown(f"**{baris.nama}**")
            st.text(str(baris.kata))
        angka = f"Kemiripan {skor(hasil['kemiripan'])} · Ambang {skor(hasil['ambang'])}"
        st.caption(angka + " · Skor ini mengukur kedekatan teks dengan topik.")
    except (FileNotFoundError, ImportError):
        st.info(
            "Prediksi memerlukan penyandi dan model topik lokal. Gunakan paket lengkap dengan "
            "dependensi terpasang. Grafik dan tabel tetap tersedia tanpa bobot model."
        )
    except ValueError:
        st.warning(
            "Gunakan teks yang berisi kata bermakna. Jika masalah berlanjut, periksa ketersediaan "
            "dan versi penyandi di lokal/bertopic/encoder."
        )
    except (OSError, RuntimeError, KeyError, TypeError):
        st.error("Prediksi tidak dapat dijalankan. Periksa berkas model dan versi hasil BERTopic.")


def tampilkan_topik() -> None:
    st.header("Peta topik ulasan", anchor=False)
    try:
        berkas = ["topik.csv", "evaluasi.csv", "ringkasan.json"]
        versi = tuple((SUMBER / f).stat().st_mtime_ns for f in berkas)
        topik, fold, info = baca_agregat(versi)
    except FileNotFoundError:
        st.info("Hasil BERTopic belum lengkap. Siapkan topik.csv, evaluasi.csv dan ringkasan.json di hasil/bertopic.")
        return
    except (ValueError, KeyError, TypeError, OSError):
        st.error("Periksa kelengkapan dan kesesuaian hasil pelatihan BERTopic di hasil/bertopic.")
        return
    st.caption(
        f"Setelah deduplikasi, {jumlah(info['n'])} ulasan dari {jumlah(info['tempat'])} tempat · "
        f"{jumlah(info['k_final'])} topik. Ulasan dengan kecocokan rendah dipisahkan untuk ditinjau."
    )
    jelajah(topik)
    evaluasi(fold, info)
    with st.container(horizontal=True):
        for label, frame, nama in [
            ("Unduh semua topik", topik, "topik"), ("Unduh evaluasi per fold", fold, "evaluasi"),
        ]:
            st.download_button(
                label, frame.to_csv(index=False).encode("utf-8-sig"), file_name=f"bertopic_{nama}.csv",
                mime="text/csv", icon=":material/download:", on_click="ignore", key=f"bt_unduh_{nama}",
            )
    coba(topik)
    tampilkan_umap_perbandingan()
    tampilkan_per_sentimen()


@st.cache_data(max_entries=2, show_spinner=False)
def baca_umap(versi: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    topik_u = pd.read_csv(SUMBER_UMAP / "topik.csv", keep_default_na=False)
    peta_u = pd.read_csv(SUMBER_UMAP / "pemetaan_aspek_tabel315.csv", keep_default_na=False)
    hybrid_u = pd.read_csv(SUMBER_UMAP / "hybrid_aspek.csv", keep_default_na=False)
    banding_u = pd.read_csv(SUMBER_UMAP / "perbandingan_metode.csv", keep_default_na=False)
    info_u = json.loads((SUMBER_UMAP / "ringkasan.json").read_text(encoding="utf-8"))
    return topik_u, peta_u, hybrid_u, banding_u, info_u


def tampilkan_umap_perbandingan() -> None:
    berkas = ["topik.csv", "pemetaan_aspek_tabel315.csv", "hybrid_aspek.csv", "perbandingan_metode.csv", "ringkasan.json"]
    if not all((SUMBER_UMAP / f).is_file() for f in berkas):
        return
    versi = tuple((SUMBER_UMAP / f).stat().st_mtime_ns for f in berkas)
    topik_u, peta_u, hybrid_u, banding_u, info_u = baca_umap(versi)

    with st.container(border=True):
        st.subheader("Pembanding paralel: UMAP + HDBSCAN + c-TF-IDF", anchor=False)
        st.caption(
            "Jalur aditif sesuai Bab 3.5.4 (hal. III-22–23) yang berjalan berdampingan dengan PCA + KMeans. "
            "Model sentimen IndoBERT dan hasil utama di atas tidak berubah."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Topik ditemukan", jumlah(info_u["k_topik"]), border=True)
        c2.metric("Outlier (-1)", f"{persen(info_u['persen_outlier'])}", f"{jumlah(info_u['n_outlier'])} ulasan", delta_color="off", border=True)
        c3.metric("NPMI / ARI", skor(info_u["npmi"]), f"ARI {skor(info_u['ari'])}", delta_color="off", border=True)
        c4.metric("Cakupan hybrid", persen(info_u["hybrid_persen_outlier_tercakup"]), "pada outlier (-1)", delta_color="off", border=True)

        st.markdown("**Perbandingan PCA + KMeans vs UMAP + HDBSCAN**")
        st.dataframe(
            banding_u,
            hide_index=True,
            column_config={
                "metode": "Metode",
                "jumlah_topik": st.column_config.NumberColumn("Topik", format="%d"),
                "n_outlier": st.column_config.NumberColumn("Outlier", format="%d"),
                "persen_outlier": st.column_config.NumberColumn("% Outlier", format="percent"),
                "cakupan": st.column_config.NumberColumn("Cakupan", format="percent"),
                "npmi": st.column_config.NumberColumn("NPMI", format="%.4f"),
                "ari": st.column_config.NumberColumn("ARI", format="%.4f"),
                "diversitas": st.column_config.NumberColumn("Diversitas", format="%.4f"),
                "catatan": "Catatan",
            },
        )

        tab_t, tab_p, tab_h = st.tabs(
            ["Topik & kata kunci c-TF-IDF", "Pemetaan 7 aspek (Tabel 3.15)", "Cakupan hybrid (termasuk outlier)"],
            on_change="ignore",
        )
        with tab_t:
            st.dataframe(
                topik_u[["topik", "nama", "kata", "n", "tempat", "aspek_bisnis_saran"]],
                hide_index=True,
                column_config={
                    "topik": "ID",
                    "nama": "Nama topik",
                    "kata": "Kata kunci c-TF-IDF",
                    "n": st.column_config.NumberColumn("Ulasan", format="%d"),
                    "tempat": st.column_config.NumberColumn("Tempat", format="%d"),
                    "aspek_bisnis_saran": "Saran aspek (3.15)",
                },
            )
        with tab_p:
            st.caption(
                "Kolom `aspek_manual_final` disediakan agar dapat diisi manual sesuai Tabel 3.15 tanpa mengubah data asli."
            )
            st.dataframe(peta_u, hide_index=True)
        with tab_h:
            st.caption(
                f"Dari {jumlah(info_u['n_outlier'])} ulasan outlier HDBSCAN (-1), sebanyak "
                f"{jumlah(info_u['hybrid_outlier_tercakup'])} ulasan tetap terpetakan oleh kamus aspek `layanan_aspek.py`."
            )
            st.dataframe(
                hybrid_u,
                hide_index=True,
                column_config={
                    "kode_aspek": "Kode",
                    "aspek_tabel_315": "Aspek (Tabel 3.15)",
                    "total": st.column_config.NumberColumn("Total", format="%d"),
                    "dalam_topik": st.column_config.NumberColumn("Dalam topik", format="%d"),
                    "outlier": st.column_config.NumberColumn("Outlier", format="%d"),
                    "masalah": st.column_config.NumberColumn("Masalah", format="%d"),
                    "apresiasi": st.column_config.NumberColumn("Apresiasi", format="%d"),
                },
            )

        with st.container(horizontal=True):
            for label, frame, nama in [
                ("Unduh perbandingan", banding_u, "perbandingan_metode"),
                ("Unduh topik UMAP", topik_u, "umap_topik"),
                ("Unduh pemetaan Tabel 3.15", peta_u, "pemetaan_tabel315"),
            ]:
                st.download_button(
                    label, frame.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{nama}.csv", mime="text/csv", icon=":material/download:",
                    on_click="ignore", key=f"bt_umap_{nama}",
                )


@st.cache_data(max_entries=2, show_spinner=False)
def baca_sentimen(versi: tuple[int, ...]) -> tuple[pd.DataFrame, dict]:
    df_s = pd.read_csv(SUMBER_SENT / "topik_per_sentimen.csv", keep_default_na=False)
    info_s = json.loads((SUMBER_SENT / "ringkasan.json").read_text(encoding="utf-8"))
    return df_s, info_s


def tampilkan_per_sentimen() -> None:
    berkas = ["topik_per_sentimen.csv", "ringkasan.json"]
    if not all((SUMBER_SENT / f).is_file() for f in berkas):
        return
    versi = tuple((SUMBER_SENT / f).stat().st_mtime_ns for f in berkas)
    df_s, info_s = baca_sentimen(versi)

    with st.container(border=True):
        st.subheader("BERTopic terpisah per kelompok sentimen (Positif / Negatif / Netral)", anchor=False)
        st.caption(
            "Sesuai Bab 3.5.4 (hal. III-22): memisahkan keluhan murni (Negatif), pujian murni (Positif), "
            "dan ulasan Netral menggunakan UMAP + HDBSCAN + c-TF-IDF secara terpisah."
        )
        kel = info_s.get("kelompok", {})
        c1, c2, c3 = st.columns(3)
        for col, lbl in zip((c1, c2, c3), ("Negatif", "Netral", "Positif")):
            if lbl in kel:
                m = kel[lbl]
                col.metric(
                    f"{lbl} ({jumlah(m['n'])} ulasan)",
                    f"{m['k_topik']} topik",
                    f"Cakupan {persen(m['cakupan'])} · NPMI {skor(m['npmi'])}",
                    delta_color="off",
                    border=True,
                )

        t_neg, t_pos, t_net = st.tabs(["Negatif (keluhan rinci)", "Positif (apresiasi)", "Netral"], on_change="ignore")
        for tab, lbl in ((t_neg, "Negatif"), (t_pos, "Positif"), (t_net, "Netral")):
            with tab:
                sub = df_s[df_s["sentimen"] == lbl].copy()
                if lbl == "Negatif":
                    st.caption(
                        "Dilakukan **sub-clustering** pada tema keluhan agar terpecah lebih rinci "
                        "(makanan, pelayanan, waktu tunggu, pengiriman, harga, parkir, laundry, dll.)."
                    )
                elif lbl == "Netral":
                    st.caption(
                        "Catatan: sampel kelas Netral kecil (266 ulasan) sehingga hasil HDBSCAN dilengkapi "
                        "oleh ringkasan kamus aspek `layanan_aspek.py`."
                    )
                st.dataframe(
                    sub[["topik", "nama", "kata", "n", "tempat", "persen_dalam_sentimen", "aspek_bisnis_315"]],
                    hide_index=True,
                    column_config={
                        "topik": "ID",
                        "nama": "Nama topik",
                        "kata": "Kata kunci c-TF-IDF",
                        "n": st.column_config.NumberColumn("Ulasan", format="%d"),
                        "tempat": st.column_config.NumberColumn("Tempat", format="%d"),
                        "persen_dalam_sentimen": st.column_config.NumberColumn("Porsi", format="percent"),
                        "aspek_bisnis_315": "Aspek (Tabel 3.15)",
                    },
                )
                if lbl in kel and kel[lbl].get("top_aspek_kamus"):
                    top_a = pd.DataFrame(kel[lbl]["top_aspek_kamus"])
                    st.caption(
                        f"Top aspek kamus pada kelompok **{lbl}**: "
                        + ", ".join(f"{r['nama']} ({jumlah(r['n'])})" for _, r in top_a.iterrows())
                    )

        st.download_button(
            "Unduh topik per sentimen (CSV)",
            df_s.to_csv(index=False).encode("utf-8-sig"),
            file_name="bertopic_per_sentimen.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
            key="bt_sent_unduh",
        )
