# Generalisasi IndoBERT pada ulasan UMKM

**Model terdahulu dipertahankan.** Belum ada varian yang memenuhi seluruh kriteria pengembangan. Konfirmasi dengan data baru belum dilakukan. F1 makro uji historis 0,6462 berasal dari kelompok berbeda sehingga tidak dapat dibandingkan langsung dengan F1 OOF.

Pada 11.251 ulasan dari 475 tempat, **R3_freeze8** mencapai F1 makro gabungan tertinggi sebesar **0,6822** dari 14 varian yang dibandingkan. F1 netral tertinggi sebesar 0,2549 diperoleh R3_freeze8.

Varian dengan F1 makro tertinggi melampaui P0 pada 3 dari 5 fold. Perbedaan F1 gabungan sebesar 0,0262 memiliki interval bootstrap 95% dari -0,0039 hingga 0,0591. Rerata selisih absolut F1 latih–validasi berubah dari 0,0922 pada P0 menjadi 0,1082 pada varian tersebut. Nilai ini perlu dipertimbangkan bersama ketepatan deteksi netral.

Eksplorasi lama dengan pengali netral minimal satu menghasilkan F1 makro 0,6839 pada data yang sama. Pencarian dua arah kali ini mengizinkan pengali di bawah satu dan memilihnya pada fold 4 serta 5. Hasil tersebut memperlihatkan sensitivitas pemilihan ambang terhadap ruang pencarian. P3 tetap tersedia di workbook sebagai contoh alur peninjauan. Hasilnya tidak mengubah model utama.

## Apakah model awal masih overfitting?

Ada tanda overfitting yang berbeda antarfold. F1 makro latih rata-rata 0,7380 dan validasi 0,6457. Entropi silang latih 0,1107 dan validasi 0,1573. Pada fold 3, selisih F1 latih dan validasi mencapai 0,1843. Fold 1 dan 2 memiliki selisih sekitar 0,023. Tidak ada ambang universal yang menetapkan tingkat keparahannya.

Netral merupakan kelas paling jarang, dengan 266 dari 11.251 ulasan. Hanya 32 terdeteksi pada P0. Keterbatasan keterwakilan kelas dan perbedaan antara rating dengan sentimen teks membuat kesalahan netral sulit dijelaskan oleh overfitting saja.

## Perbandingan pada data pengembangan

Empat aturan pascaproses memakai checkpoint lama tanpa pelatihan ulang. Sepuluh varian baru menghasilkan 146 catatan epoch dari 50 pelatihan fold. Sebanyak 4 pelatihan selesai sebelum batas tiga epoch.

| Varian | F1 negatif | F1 netral | F1 positif | F1 makro OOF | F1 latih | F1 validasi | Selisih | F1 luar ± SD | NLL OOF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 · Checkpoint lama | 0,8121 | 0,1763 | 0,9796 | 0,6560 | 0,7380 | 0,6457 | 0,0922 | 0,6498 ± 0,0428 | 0,1597 |
| P1 · Suhu | 0,8121 | 0,1763 | 0,9796 | 0,6560 | 0,7380 | 0,6457 | 0,0922 | 0,6498 ± 0,0428 | 0,1596 |
| P2 · Pergeseran netral | 0,8135 | 0,2222 | 0,9788 | 0,6715 | 0,7486 | 0,6839 | 0,0647 | 0,6665 ± 0,0291 | 0,1683 |
| P3 · Suhu + pergeseran | 0,8129 | 0,2262 | 0,9788 | 0,6726 | 0,7504 | 0,6829 | 0,0675 | 0,6681 ± 0,0261 | 0,1686 |
| L0 · Entropi silang | 0,8106 | 0,0495 | 0,9796 | 0,6133 | 0,6552 | 0,6107 | 0,0445 | 0,6134 ± 0,0096 | 0,1517 |
| L1 · Bobot kelas | 0,8045 | 0,1976 | 0,9783 | 0,6601 | 0,7286 | 0,6569 | 0,0718 | 0,6584 ± 0,0288 | 0,1607 |
| L2 · Focal loss | 0,7941 | 0,1239 | 0,9780 | 0,6320 | 0,6760 | 0,6353 | 0,0408 | 0,6279 ± 0,0258 | 0,1959 |
| L3 · Ordinal | 0,8119 | 0,1985 | 0,9771 | 0,6625 | 0,7237 | 0,6500 | 0,0737 | 0,6623 ± 0,0165 | 0,1691 |
| L4 · Kontras terawasi | 0,8061 | 0,1970 | 0,9788 | 0,6606 | 0,7208 | 0,6465 | 0,0742 | 0,6582 ± 0,0323 | 0,1604 |
| L5 · Contoh sulit | 0,8037 | 0,1932 | 0,9783 | 0,6584 | 0,7281 | 0,6569 | 0,0713 | 0,6569 ± 0,0276 | 0,1607 |
| R1 · Penghalusan label | 0,8029 | 0,1714 | 0,9783 | 0,6509 | 0,7051 | 0,6452 | 0,0599 | 0,6447 ± 0,0457 | 0,1627 |
| R2 · Dropout 0,30 | 0,8018 | 0,1855 | 0,9784 | 0,6552 | 0,7168 | 0,6523 | 0,0645 | 0,6533 ± 0,0293 | 0,1619 |
| R3 · 8 blok beku | 0,8126 | 0,2549 | 0,9791 | 0,6822 | 0,7776 | 0,6726 | 0,1050 | 0,6776 ± 0,0340 | 0,1575 |
| R4 · Mean + max | 0,7998 | 0,1405 | 0,9777 | 0,6394 | 0,7103 | 0,6360 | 0,0743 | 0,6348 ± 0,0415 | 0,1602 |

F1 per kelas dan F1 makro OOF menggunakan gabungan prediksi luar. F1 latih, validasi dan luar merupakan rerata dari lima fold. Selisih adalah F1 latih dikurangi F1 validasi. Selisih dapat mengecil akibat penurunan kemampuan belajar. Angka terpisah untuk selisih absolut tersedia di tabel berikut. NLL adalah entropi silang tiga kelas saat evaluasi, semakin kecil semakin baik.

![Perbandingan seluruh eksperimen](hasil/ablasi.png)

## Kestabilan hasil terhadap P0

| Kode | Selisih F1 OOF | Interval bootstrap 95% | Fold naik | Rerata selisih absolut | Belum memenuhi |
|---|---:|---:|---:|---:|---|
| P1 | 0,0000 | 0,0000 hingga 0,0000 | 0/5 | 0,0922 | makro, netral, konsisten, gap, interval |
| P2 | 0,0155 | -0,0029 hingga 0,0365 | 3/5 | 0,0647 | konsisten, interval |
| P3 | 0,0166 | -0,0014 hingga 0,0381 | 3/5 | 0,0675 | konsisten, interval |
| L0 | -0,0427 | -0,0700 hingga -0,0195 | 2/5 | 0,0445 | makro, netral, konsisten, interval |
| L1 | 0,0042 | -0,0244 hingga 0,0302 | 2/5 | 0,0768 | makro, netral, konsisten, interval |
| L2 | -0,0240 | -0,0459 hingga -0,0024 | 1/5 | 0,0577 | makro, netral, konsisten, negatif, interval, nll |
| L3 | 0,0065 | -0,0231 hingga 0,0368 | 2/5 | 0,0737 | makro, netral, konsisten, interval |
| L4 | 0,0046 | -0,0246 hingga 0,0334 | 2/5 | 0,0752 | makro, netral, konsisten, interval |
| L5 | 0,0024 | -0,0258 hingga 0,0288 | 2/5 | 0,0775 | makro, netral, konsisten, interval |
| R1 | -0,0051 | -0,0237 hingga 0,0159 | 1/5 | 0,0637 | makro, netral, konsisten, interval |
| R2 | -0,0008 | -0,0281 hingga 0,0251 | 2/5 | 0,0761 | makro, netral, konsisten, negatif, interval |
| R3 | 0,0262 | -0,0039 hingga 0,0591 | 3/5 | 0,1082 | konsisten, gap, interval |
| R4 | -0,0166 | -0,0387 hingga 0,0075 | 1/5 | 0,0743 | makro, netral, konsisten, negatif, interval |

Bootstrap berpasangan mengambil ulang kelompok tempat sebanyak 2.000 kali. Interval bersyarat pada prediksi yang tersedia. Hasil ini bersifat eksploratif karena beberapa metode diperiksa pada data pengembangan yang sama. Lihat [kriteria lengkap](KRITERIA.md) untuk arti setiap syarat dan tahap konfirmasi.

## Penilaian kelas netral

| Kode | Presisi | Recall | F1 | Benar dari 266 |
|---|---:|---:|---:|---:|
| P0 | 0,3299 | 0,1203 | 0,1763 | 32 |
| P1 | 0,3299 | 0,1203 | 0,1763 | 32 |
| P2 | 0,2800 | 0,1842 | 0,2222 | 49 |
| P3 | 0,2841 | 0,1880 | 0,2262 | 50 |
| L0 | 0,4118 | 0,0263 | 0,0495 | 7 |
| L1 | 0,2752 | 0,1541 | 0,1976 | 41 |
| L2 | 0,2877 | 0,0789 | 0,1239 | 21 |
| L3 | 0,1978 | 0,1992 | 0,1985 | 53 |
| L4 | 0,3000 | 0,1466 | 0,1970 | 39 |
| L5 | 0,2703 | 0,1504 | 0,1932 | 40 |
| R1 | 0,2773 | 0,1241 | 0,1714 | 33 |
| R2 | 0,2782 | 0,1391 | 0,1855 | 37 |
| R3 | 0,2995 | 0,2218 | 0,2549 | 59 |
| R4 | 0,2500 | 0,0977 | 0,1405 | 26 |

Untuk menilai efek pembobotan, bandingkan L1 dengan L0. Untuk efek fungsi objektif, penambangan contoh, regularisasi dan pooling, bandingkan setiap baris L2–L5 dan R1–R4 dengan L1. P0 memakai protokol lama. P1–P3 hanya mengubah skor atau aturan keputusan. Perbaikan selisih F1 setelah pascaproses tidak membuktikan bahwa bobot model lebih tahan overfitting.

## Peninjauan manusia

Pada P3 dengan ambang 0,15 terdapat 163 ulasan yang perlu ditinjau. Dari 11.088 keputusan otomatis, 473 berbeda dari label proksi. Di antara 239 ulasan netral yang diproses otomatis, 203 salah. Tinjau juga sampel berlabel tiga bintang di luar antrean margin tipis. Jangan menganggap keputusan otomatis selalu andal untuk kelas netral.

Pada 234 kesalahan netral P0 ditemukan 29 indikasi potensi ketidaksesuaian rating dan satu indikasi ironi. Pemeriksaan tidak menemukan duplikat lintas fold pada kesalahan ini menurut kriteria yang digunakan. Keempat puluh contoh untuk telaah dan workbook disimpan lokal. Tidak ada label yang diubah berdasarkan penanda otomatis.

[Metode dan cara menjalankan](README.md) · [Diagnostik](METODE_DIAGNOSTIK.md) · [Kalibrasi](METODE_KALIBRASI.md) · [Penambangan](METODE_MINING.md) · [Matriks kesalahan](hasil/matriks.csv) · [Semua epoch](hasil/semua_epoch.csv)
