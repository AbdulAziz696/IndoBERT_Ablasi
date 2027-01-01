"""Evaluasi deskriptif layanan UMKM dari agregat terverifikasi tanpa membaca ulasan."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from layanan_aspek import KAMUS, deteksi
from layanan_ringkas import baca, baca_excel

SUMBER = Path(__file__).resolve().parent / "hasil" / "layanan"
INDIKATOR = {"Indikasi keluhan": "sinyal", "Apresiasi": "apresiasi", "Penyebutan": "n"}
KOLOM = {
    "nama": "Aspek", "n": "Ulasan", "tempat": "Tempat", "sinyal": "Indikasi keluhan",
    "apresiasi": "Apresiasi", "selaras": "Tiga tanda selaras",
    "b12": "1–2 bintang", "b3": "3 bintang", "b45": "4–5 bintang",
    "negatif": "OOF negatif", "netral": "OOF netral", "positif": "OOF positif",
}


def jumlah(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def proporsi(n: int, dasar: int) -> str:
    return f"{n / dasar:.2%}".replace(".", ",") if dasar else "–"


def gambarkan(aspek: list[dict]) -> None:
    st.subheader("Perbandingan aspek", anchor=False)
    opsi = st.segmented_control(
        "Ulasan yang dihitung", list(INDIKATOR), default="Indikasi keluhan",
        key="layanan_indikator", required=True,
    )
    judul = str(opsi or "Indikasi keluhan")
    kolom = INDIKATOR[judul]
    data = pd.DataFrame(aspek)[["nama", kolom]].sort_values(kolom, ascending=False, kind="stable")
    urutan = data.rename(columns={"nama": "Aspek", kolom: "Ulasan"})
    awal = urutan.iloc[0]
    if not awal.Ulasan:
        st.info("Tidak ada ulasan yang memenuhi indikator ini.")
        return
    st.echarts_chart(
        {
            "dataset": {"source": urutan},
            "grid": {"top": 4, "bottom": 6, "left": 0, "right": 48},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "xAxis": {"type": "value", "minInterval": 1},
            "yAxis": {"type": "category", "inverse": True,
                      "axisLabel": {"interval": 0, "width": 153, "overflow": "truncate"}},
            "series": [{"type": "bar", "name": judul, "barMaxWidth": 18,
                        "encode": {"x": "Ulasan", "y": "Aspek"},
                        "label": {"show": True, "position": "right", "formatter": "{@Ulasan}"}}],
        },
        key="layanan_grafik", height=56 + 31 * len(urutan),
        alt=f"{judul} paling banyak pada aspek {awal.Aspek} dengan {jumlah(awal.Ulasan)} ulasan.",
    )
    st.caption(
        "Grafik mengurutkan jumlah ulasan. Aspek yang sering disebut lebih berpeluang muncul "
        "di urutan atas. Periksa juga proporsinya pada rincian aspek."
    )


def rincian(aspek: list[dict]) -> dict:
    st.subheader("Tindak lanjut usaha", anchor=False)
    pilihan = {x["nama"]: x for x in aspek}
    nama = st.selectbox(
        "Aspek yang akan ditinjau", list(pilihan), required=True, key="layanan_aspek",
        help="Urutan awal mengikuti jumlah indikasi keluhan, terlepas dari pilihan pada grafik.",
    )
    baris = pilihan[nama or aspek[0]["nama"]]
    n = baris["n"]
    if not n:
        st.info("Aspek ini belum teramati dalam ulasan. Kumpulkan masukan tambahan.")
        return baris
    st.markdown(f"**{jumlah(n)} ulasan** dari **{jumlah(baris['tempat'])} tempat** menyebut aspek ini.")
    st.table(
        pd.DataFrame([
            {"Temuan": label, "Ulasan": jumlah(baris[k]), "Proporsi": proporsi(baris[k], n)}
            for k, label in (("sinyal", "Indikasi keluhan"), ("apresiasi", "Apresiasi"),
                             ("b12", "1–2 bintang"), ("negatif", "Prediksi negatif"),
                             ("selaras", "Tiga tanda selaras"))
        ]),
        hide_index=True, border="horizontal",
        alt=f"Jumlah dan proporsi ulasan yang menyebut aspek {nama} menurut jenis temuan.",
    )
    st.caption(
        "Tiga tanda selaras bila sebuah ulasan memuat indikasi keluhan terkait aspek ini, "
        "mendapat 1–2 bintang dan diprediksi negatif. Baris dapat beririsan."
    )
    st.markdown("**Pemeriksaan yang disarankan**")
    st.text(baris["aksi"])
    st.markdown("**Indikator yang perlu diukur di lapangan**")
    st.text(baris["ukur"])
    return baris


@st.fragment
def jelajahi(d: dict) -> None:
    aspek = sorted(d["aspek"], key=lambda x: -x["sinyal"])
    with st.grid(2, min_column_width=415, gap="medium"):
        with st.container(border=True, height="stretch"):
            gambarkan(aspek)
        with st.container(border=True, height="stretch"):
            pilih = rincian(aspek)
    with st.expander(f"Topik BERTopic yang memuat aspek {pilih['nama']}", icon=":material/topic:"):
        st.caption(
            "Setiap ulasan mendapat satu topik utama atau masuk kelompok yang perlu ditinjau. "
            "Kolom terakhir hanya menghitung indikasi keluhan terkait aspek terpilih."
        )
        silang = {x["topik"]: x for x in d["silang"] if x["kode"] == pilih["kode"]}
        st.table(
            pd.DataFrame([
                {"Topik": t["nama"], "Seluruh ulasan": jumlah(t["n"]),
                 "Menyebut aspek": jumlah(silang[t["nama"]]["n"]),
                 "Indikasi keluhan": jumlah(silang[t["nama"]]["sinyal"])}
                for t in d["topik"]
            ]),
            hide_index=True, border="horizontal",
            alt=f"Sebaran penyebutan dan indikasi keluhan terkait {pilih['nama']} di tiap topik.",
        )


@st.fragment
def contoh() -> None:
    with st.expander("Periksa aspek pada ulasan baru", icon=":material/search:"):
        st.caption(
            "Gunakan contoh tanpa identitas pribadi. Aplikasi memeriksa kata dan frasa di server "
            "Streamlit tanpa menjalankan IndoBERT, menyimpan contoh ke berkas, atau mengubah ringkasan."
        )
        with st.form("layanan_uji", clear_on_submit=True, border=False):
            ulasan = st.text_input(
                "Contoh ulasan", placeholder="Staf ramah, tetapi pesanan lama datang.",
                max_chars=2000, key="layanan_contoh", autocomplete="off",
            )
            kirim = st.form_submit_button("Periksa aspek", key="layanan_periksa")
        if not kirim:
            return
        from topik_data import bersih

        hasil = deteksi(bersih(ulasan or ""))
        if not hasil:
            st.info("Tidak ada aspek yang dikenali. Periksa ejaan dan konteks ulasan.")
            return
        label = {
            (False, False): "Penyebutan saja", (True, False): "Indikasi keluhan",
            (False, True): "Apresiasi", (True, True): "Indikasi keluhan dan apresiasi",
        }
        st.table(
            pd.DataFrame([{"Aspek": KAMUS[kode].nama, "Hasil aturan": label[tanda]}
                          for kode, tanda in hasil.items()]),
            hide_index=True, border="horizontal", alt="Aspek dan jenis ungkapan pada contoh ulasan.",
        )
        st.caption("Penyebutan saja berarti pola keluhan dan apresiasi belum terdeteksi. Maknanya perlu ditinjau.")


def bukti(d: dict) -> None:
    audit = d["audit"]
    with st.expander("Cakupan ulasan dan pemeriksaan per fold", icon=":material/query_stats:"):
        st.markdown(
            f"Dari {jumlah(audit['n_awal'])} ulasan pengembangan, penyaringan BERTopic mengeluarkan "
            f"{jumlah(audit['duplikat'])} duplikat dan {jumlah(audit['kosong'])} teks kosong. "
            f"Analisis aspek tetap menyertakan {jumlah(audit['perlu_tinjauan'])} ulasan yang belum "
            f"mendapat topik. Kamus belum mengenali aspek pada {jumlah(audit['tanpa_aspek'])} ulasan."
        )
        st.table(
            pd.DataFrame(d["fold"])[["fold", "n", "tempat", "tercakup", "sinyal_unik", "selaras_unik"]]
            .rename(columns={"fold": "Fold", "n": "Ulasan", "tempat": "Tempat", "tercakup": "Dengan aspek",
                             "sinyal_unik": "Indikasi keluhan", "selaras_unik": "Tiga tanda selaras"}),
            hide_index=True, border="horizontal", alt="Jumlah ulasan unik dan cakupan aspek per fold.",
        )
        st.caption(
            "Tabel menunjukkan sebaran ulasan unik. Pengujian akurasi aturan masih memerlukan "
            "penilaian manusia. Jumlah pengulas dan pengalaman seluruh pelanggan tidak diketahui."
        )
        st.markdown(
            f"Pada **{jumlah(audit['prediksi_berbeda'])} ulasan**, prediksi sentimen berbeda dari "
            "kelompok bintang. Pembandingan menggunakan 1–2 bintang untuk negatif, 3 untuk netral, "
            "dan 4–5 untuk positif. Perbedaan ini perlu ditinjau sebelum disimpulkan sebagai kesalahan."
        )
    with st.expander("Acuan ISO dan batas penafsiran", icon=":material/menu_book:"):
        st.markdown(
            "Tim penelitian menetapkan aspek dan aturan hitung. Indikator ini membantu memilih "
            "hal yang perlu diperiksa. Hasilnya tidak menetapkan kepatuhan atau sertifikasi ISO."
        )
        st.table(
            pd.DataFrame([{"Acuan": f"[{a['nama']}]({a['url']})", "Penggunaan": a["tujuan"]}
                          for a in d["acuan"]]),
            hide_index=True, border="horizontal", alt="Acuan dan penerapannya dalam analisis layanan.",
        )
        st.caption(
            "Data ini tidak memverifikasi keaslian setiap ulasan, durasi layanan, "
            "penyelesaian keluhan, atau dampak perbaikan."
        )


def unduhan(d: dict) -> None:
    aspek = pd.DataFrame(d["aspek"])[list(KOLOM)].rename(columns=KOLOM)
    with st.expander("Seluruh aspek, bintang, dan prediksi sentimen", icon=":material/table_chart:"):
        st.dataframe(aspek, hide_index=True, alt="Bintang dan prediksi sentimen untuk setiap aspek layanan.")
        st.caption("Satu ulasan dapat masuk ke beberapa aspek. Hindari menjumlahkan baris antaraspek.")
    try:
        buku = baca_excel(SUMBER)
    except (OSError, ValueError):
        buku = None
    with st.container(horizontal=True):
        st.download_button(
            "Unduh seluruh aspek (CSV)", aspek.to_csv(index=False).encode("utf-8-sig"),
            file_name="aspek_layanan.csv", mime="text/csv", icon=":material/download:",
            on_click="ignore", key="layanan_csv",
        )
        if buku:
            st.download_button(
                "Unduh analisis (Excel)", buku, file_name="Layanan_UMKM.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:", on_click="ignore", key="layanan_excel",
            )
    if not buku:
        st.caption("Unduhan Excel tersedia jika berkas lokal cocok dengan ringkasan yang ditampilkan.")


def tampilkan_layanan() -> None:
    st.header("Layanan UMKM dalam ulasan pelanggan", anchor=False)
    try:
        d = baca(SUMBER)
    except FileNotFoundError:
        st.info("Siapkan ringkasan layanan di hasil/layanan untuk menampilkan analisis.")
        return
    except (OSError, ValueError):
        st.error("Ringkasan layanan tidak dapat diverifikasi. Periksa data dan jalankan ulang analisis layanan.")
        return
    audit, total = d["audit"], d["total"]
    st.caption(
        f"Analisis {jumlah(total['n'])} ulasan pengembangan dari {jumlah(total['tempat'])} tempat. "
        f"Prediksi {d['model']} menggunakan metode out-of-fold (OOF). Setiap ulasan dinilai oleh "
        "model yang dilatih pada tempat lain. "
        "Pilihan model di panel samping tidak mengubah ringkasan ini."
    )
    with st.grid(4, min_column_width=175):
        for label, n in (("Menyebut aspek", d["tercakup"]), ("Lebih dari satu aspek", d["multi"]),
                         ("Indikasi keluhan", audit["sinyal_unik"]),
                         ("Tiga tanda selaras", audit["selaras_unik"])):
            st.metric(label, jumlah(n), border=True, height="stretch")
    st.markdown(
        "Setiap angka menghitung **ulasan unik**. Aturan kata dan frasa menandai indikasi keluhan "
        "serta apresiasi yang dapat muncul bersamaan. Periksa konteks sebelum menindaklanjuti keluhan "
        "atau memilih praktik baik untuk dipertahankan."
    )
    st.caption(
        "Bintang dari pengulas dan prediksi sentimen berlaku untuk keseluruhan ulasan. "
        "Keduanya dapat berbeda dari pendapat tentang satu aspek."
    )
    jelajahi(d)
    contoh()
    bukti(d)
    unduhan(d)
