"""Tabel hasil agregat. Jalankan sesudah banding.py dan grafik.py."""
import pandas as pd
from data_dev import ROOT, HASIL, LOKAL, perlu
from grafik import NAMA


def fmt(x,d=4):
    return f"{x:.{d}f}".replace(".",",")


def buat():
    a=pd.read_csv(HASIL/"perbandingan.csv")
    b=pd.read_csv(HASIL/"per_fold.csv")
    c=pd.read_csv(HASIL/"semua_epoch.csv")
    per=pd.read_csv(HASIL/"per_kelas.csv")
    p3=pd.read_csv(LOKAL/"kalibrasi/oof_P3_temperature_neutral.csv")
    margin=pd.read_csv(HASIL/"kalibrasi/selektif.csv").set_index("name").loc["P3_temperature_neutral","margin_cut"]
    auto=p3.loc[~p3.needs_review]
    neu=auto.loc[auto.y.eq(1)]
    perlu(len(a)==14 and a.name.is_unique and len(b)==70 and
          (b.groupby("name").size()==5).all(),"Belum lengkap")
    top=a.loc[a.f1_macro.idxmax()]
    original=a[a.name.eq("P0_raw")].iloc[0]
    best_neu=a.loc[a.f1_neu.idxmax()]
    ok=a[a.lolos_pengembangan].sort_values(["f1_macro","f1_neu","loss"],ascending=[False,False,True])
    keputusan=(f"Kandidat pertama yang lolos penyaringan pengembangan adalah **{ok.iloc[0]['name']}**."
               if len(ok) else "Belum ada varian yang memenuhi seluruh kriteria pengembangan.")
    lines=[
        "# Generalisasi IndoBERT pada ulasan UMKM",
        "",
        f"**Model terdahulu dipertahankan.** {keputusan} Konfirmasi dengan data baru belum dilakukan. "
        "F1 makro uji historis 0,6462 berasal dari kelompok berbeda sehingga tidak dapat dibandingkan langsung dengan F1 OOF.",
        "",
        f"Pada 11.251 ulasan dari 475 tempat, **{top['name']}** mencapai F1 makro gabungan tertinggi "
        f"sebesar **{fmt(top.f1_macro)}** dari 14 varian yang dibandingkan. F1 netral tertinggi sebesar "
        f"{fmt(best_neu.f1_neu)} diperoleh {best_neu['name']}.",
        "",
        f"Varian dengan F1 makro tertinggi melampaui P0 pada {top.fold_naik} dari 5 fold. Perbedaan F1 gabungan "
        f"sebesar {fmt(top.delta)} memiliki interval bootstrap 95% dari {fmt(top.ci_low)} hingga {fmt(top.ci_high)}. "
        f"Rerata selisih absolut F1 latih–validasi berubah dari {fmt(original.gap_abs)} pada P0 menjadi "
        f"{fmt(top.gap_abs)} pada varian tersebut. Nilai ini perlu dipertimbangkan bersama ketepatan deteksi netral.",
        "",
        "Eksplorasi lama dengan pengali netral minimal satu menghasilkan F1 makro 0,6839 pada data yang sama. "
        "Pencarian dua arah kali ini mengizinkan pengali di bawah satu dan memilihnya pada fold 4 serta 5. "
        "Hasil tersebut memperlihatkan sensitivitas pemilihan ambang terhadap ruang pencarian. "
        "P3 tetap tersedia di workbook sebagai contoh alur peninjauan. Hasilnya tidak mengubah model utama.",
        "",
        "## Apakah model awal masih overfitting?",
        "",
        "Ada tanda overfitting yang berbeda antarfold. F1 makro latih rata-rata 0,7380 dan validasi 0,6457. "
        "Entropi silang latih 0,1107 dan validasi 0,1573. Pada fold 3, selisih F1 latih dan validasi mencapai 0,1843. "
        "Fold 1 dan 2 memiliki selisih sekitar 0,023. Tidak ada ambang universal yang menetapkan tingkat keparahannya.",
        "",
        "Netral merupakan kelas paling jarang, dengan 266 dari 11.251 ulasan. Hanya 32 terdeteksi pada P0. "
        "Keterbatasan keterwakilan kelas dan perbedaan antara rating dengan sentimen teks membuat kesalahan netral sulit dijelaskan oleh overfitting saja.",
        "",
        "## Perbandingan pada data pengembangan",
        "",
        f"Empat aturan pascaproses memakai checkpoint lama tanpa pelatihan ulang. Sepuluh varian baru menghasilkan {len(c)} catatan epoch "
        f"dari 50 pelatihan fold. Sebanyak {int(b.epochs_run.lt(3).sum())} pelatihan selesai sebelum batas tiga epoch.",
        "",
        "| Varian | F1 negatif | F1 netral | F1 positif | F1 makro OOF | F1 latih | F1 validasi | Selisih | F1 luar ± SD | NLL OOF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for z in a.itertuples():
        code=z.name[:2]
        txt=" | ".join(fmt(v) for v in (z.f1_neg,z.f1_neu,z.f1_pos,z.f1_macro,z.train_f1,z.val_f1,z.gap))
        lines.append(f"| {code} · {NAMA[code]} | {txt} | {fmt(z.outer_mean)} ± {fmt(z.outer_sd)} | {fmt(z.loss)} |")
    lines.extend(["",
        "F1 per kelas dan F1 makro OOF menggunakan gabungan prediksi luar. F1 latih, validasi dan luar merupakan rerata dari lima fold. "
        "Selisih adalah F1 latih dikurangi F1 validasi. Selisih dapat mengecil akibat penurunan kemampuan belajar. "
        "Angka terpisah untuk selisih absolut tersedia di tabel berikut. NLL adalah entropi silang tiga kelas saat evaluasi, semakin kecil semakin baik.",
        "",
        "![Perbandingan seluruh eksperimen](hasil/ablasi.png)",
        "",
        "## Kestabilan hasil terhadap P0",
        "",
        "| Kode | Selisih F1 OOF | Interval bootstrap 95% | Fold naik | Rerata selisih absolut | Belum memenuhi |",
        "|---|---:|---:|---:|---:|---|"])
    for z in a.iloc[1:].itertuples():
        why=z.belum_memenuhi if pd.notna(z.belum_memenuhi) else "Lolos penyaringan"
        lines.append(f"| {z.name[:2]} | {fmt(z.delta)} | {fmt(z.ci_low)} hingga {fmt(z.ci_high)} | "
                     f"{z.fold_naik}/5 | {fmt(z.gap_abs)} | {why} |")
    lines.extend(["",
        "Bootstrap berpasangan mengambil ulang kelompok tempat sebanyak 2.000 kali. Interval bersyarat pada prediksi yang tersedia. "
        "Hasil ini bersifat eksploratif karena beberapa metode diperiksa pada data pengembangan yang sama. "
        "Lihat [kriteria lengkap](KRITERIA.md) untuk arti setiap syarat dan tahap konfirmasi.",
        "",
        "## Penilaian kelas netral",
        "",
        "| Kode | Presisi | Recall | F1 | Benar dari 266 |",
        "|---|---:|---:|---:|---:|"])
    for z in per.loc[per.kelas.eq("Netral")].itertuples():
        lines.append(f"| {z.name[:2]} | {fmt(z.precision)} | {fmt(z.recall)} | {fmt(z.f1)} | {round(z.recall*z.n)} |")
    lines.extend(["",
        "Untuk menilai efek pembobotan, bandingkan L1 dengan L0. Untuk efek fungsi objektif, penambangan contoh, "
        "regularisasi dan pooling, bandingkan setiap baris L2–L5 dan R1–R4 dengan L1. P0 memakai protokol lama. "
        "P1–P3 hanya mengubah skor atau aturan keputusan. Perbaikan selisih F1 setelah pascaproses tidak membuktikan bahwa bobot model lebih tahan overfitting.",
        "",
        "## Peninjauan manusia",
        "",
        f"Pada P3 dengan ambang {fmt(margin,2)} terdapat {p3.needs_review.sum()} ulasan yang perlu ditinjau. "
        f"Dari {format(len(auto),',').replace(',','.')} keputusan otomatis, "
        f"{auto.y.ne(auto.pred).sum()} berbeda dari label proksi. Di antara {len(neu)} ulasan netral yang diproses otomatis, "
        f"{neu.y.ne(neu.pred).sum()} salah. "
        "Tinjau juga sampel berlabel tiga bintang di luar antrean margin tipis. Jangan menganggap keputusan otomatis selalu andal untuk kelas netral.",
        "",
        "Pada 234 kesalahan netral P0 ditemukan 29 indikasi potensi ketidaksesuaian rating dan satu indikasi ironi. "
        "Pemeriksaan tidak menemukan duplikat lintas fold pada kesalahan ini menurut kriteria yang digunakan. "
        "Keempat puluh contoh untuk telaah dan workbook disimpan lokal. Tidak ada label yang diubah berdasarkan penanda otomatis.",
        "",
        "[Metode dan cara menjalankan](README.md) · [Diagnostik](METODE_DIAGNOSTIK.md) · [Kalibrasi](METODE_KALIBRASI.md) · "
        "[Penambangan](METODE_MINING.md) · [Matriks kesalahan](hasil/matriks.csv) · [Semua epoch](hasil/semua_epoch.csv)"])
    (ROOT/"HASIL.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    buat()
