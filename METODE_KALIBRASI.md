# Tahap 1 · Kalibrasi dan keputusan selektif

Kelima checkpoint lama tetap utuh. Eksperimen ini hanya memproses logit untuk 11.251 ulasan pengembangan dari 475 tempat. Seluruh hasil di bawah menggunakan prediksi luar (*out-of-fold*, OOF). Data uji akhir tidak dilibatkan.

## Cara menjalankan

Dari direktori `IndoBERT_Ablasi`, jalankan perintah berikut setelah ekstraksi logit selesai.

```powershell
$py = '..\..\.venv\Scripts\python.exe'
& $py -B -X utf8 kalibrasi.py --margin 0.15
```

[Program kalibrasi](kalibrasi.py) memerlukan `lokal/lama/fold_1` sampai `lokal/lama/fold_5`. Setiap direktori memuat `train.csv`, `val.csv` dan `outer.csv` dengan kolom `id_ulasan`, `id_tempat`, `y`, `fold`, `z0`, `z1`, `z2`. Urutan logit ialah negatif, netral dan positif. Proses berjalan pada CPU dan mengecek konsistensi ID, kelas, tempat dan cakupan semua fold. Tidak ada pembaruan parameter IndoBERT.

## Pemisahan dan kalibrasi

- **Lapisan luar.** Setiap tempat memiliki satu fold luar. Setiap ulasan menyumbang satu prediksi OOF. Data latih hanya dipakai untuk melaporkan kinerja latih checkpoint yang telah tersimpan.
- **Lapisan dalam.** Setiap fold luar menggunakan satu validasi internal berkelompok sesuai pembagian pelatihan sebelumnya. Model lama telah menggunakan bagian validasi ini untuk pemilihan checkpoint. Kalibrasi juga memanfaatkan validasi itu sehingga skor validasi dapat optimistis. Penilaian generalisasi menggunakan fold luar. Kode menyelesaikan pemilihan parameter untuk kelima fold sebelum membuka berkas prediksi luar.
- **Suhu.** Untuk setiap fold, optimasi skalar berbatas mencari nilai positif *T* di rentang 0,25–4,00 yang meminimalkan rata-rata *negative log-likelihood* (NLL) validasi. Nilai 1 dan kedua batas rentang juga diperiksa. Pembagian semua logit dengan *T* mempertahankan urutan kelas.
- **Keputusan netral.** Setelah pembagian logit dengan *T*, program menambahkan `ln(k)` pada logit netral, lalu menghitung *softmax*. Nilai *k* dipilih dari 1, 0,8, 1,25, 2/3, 1,5, 0,5, 2, 2,5 dan 3 untuk memaksimalkan F1 makro validasi. Jika seri, program mengutamakan pergeseran logit terkecil dalam nilai absolut, lalu urutan daftar. Dalam skala peluang, faktor ini mengalikan rasio peluang netral terhadap setiap kelas lain. Penyesuaian untuk F1 dapat memperburuk kalibrasi.

Empat ablasi menggunakan pembagian data yang identik. P0 mempertahankan *T* = 1 dan *k* = 1. P1 hanya mengestimasi *T*. P2 hanya memilih *k*. P3 mengestimasi *T* terlebih dahulu, lalu memilih *k* dengan *T* tetap. Ini merupakan validasi silang bertingkat dengan satu pemisahan validasi internal per fold luar. Penggunaan ulang data pengembangan untuk eksplorasi membatasi kekuatan kesimpulan.

| Fold | T pada P1/P3 | k pada P2 | k pada P3 | F1 luar P0 | F1 luar P3 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,0366 | 2,50 | 2,50 | 0,6028 | 0,6434 |
| 2 | 1,0356 | 3,00 | 3,00 | 0,6101 | 0,6967 |
| 3 | 0,9600 | 2,50 | 2,50 | 0,6592 | 0,6691 |
| 4 | 0,9778 | 0,667 | 0,667 | 0,7036 | 0,6909 |
| 5 | 0,9891 | 0,667 | 0,667 | 0,6733 | 0,6403 |

## Perbandingan hasil

| Varian | F1 negatif | F1 netral | F1 positif | F1 makro OOF | F1 luar, rerata ± SD | Selisih F1 latih–validasi |
|---|---:|---:|---:|---:|---:|---:|
| P0 · awal | 0,8121 | 0,1763 | 0,9796 | 0,6560 | 0,6498 ± 0,0428 | 0,0922 |
| P1 · suhu | 0,8121 | 0,1763 | 0,9796 | 0,6560 | 0,6498 ± 0,0428 | 0,0922 |
| P2 · pergeseran netral | 0,8135 | 0,2222 | 0,9788 | 0,6715 | 0,6665 ± 0,0291 | 0,0647 |
| P3 · suhu dan pergeseran | 0,8129 | 0,2262 | 0,9788 | 0,6726 | 0,6681 ± 0,0261 | 0,0675 |

F1 per kelas dan F1 makro OOF memakai seluruh prediksi luar yang digabung. Rerata fold memberi bobot sama pada setiap fold. Selisih merujuk pada rerata F1 makro latih dikurangi rerata F1 makro validasi internal. Selisih yang mengecil setelah penyesuaian keputusan belum membuktikan berkurangnya overfitting representasi karena bobot model sama dan parameter keputusan dipilih pada validasi tersebut.

**Kelas netral.** P3 mengenali 50 dari 266 ulasan netral, dibandingkan dengan 32 pada P0. Recall netral naik dari 12,03% ke 18,80%, sedangkan presisi netral turun dari 32,99% ke 28,41%. P3 meningkatkan F1 makro pada tiga dari lima fold. Pada fold 4 dan 5, validasi memilih pengali di bawah satu dan F1 luar turun. Perubahan arah pengali menunjukkan ketidakstabilan batas keputusan.

Eksplorasi terdahulu membatasi *k* pada nilai minimal satu. Membatasi tabel kandidat P2 yang sama ke `factor >= 1` dan memilih F1 validasi tertinggi per fold menghasilkan kembali pengali 2,5, 3, 2,5, 1,25 dan 3 serta F1 makro OOF 0,6839. Perbedaan tersebut berasal dari ruang pencarian. Hasil historis itu bukan pengujian independen.

| Varian | NLL ↓ | ECE ↓ | ECE netral ↓ | Brier ↓ | Akurasi |
|---|---:|---:|---:|---:|---:|
| P0 | 0,15973 | 0,00678 | 0,00755 | 0,07604 | 95,18% |
| P1 | 0,15955 | 0,00704 | 0,00770 | 0,07599 | 95,18% |
| P2 | 0,16827 | 0,01184 | 0,01771 | 0,07916 | 94,95% |
| P3 | 0,16858 | 0,01168 | 0,01800 | 0,07911 | 94,95% |

*Expected calibration error* (ECE) mengukur rerata tertimbang selisih absolut keyakinan dan frekuensi aktual pada sepuluh interval tetap. ECE netral menggunakan peluang netral dan indikator kelas netral. Skor Brier menghitung rerata jumlah kuadrat galat tiga probabilitas terhadap target kelas. P1 sedikit memperbaiki NLL dan Brier, tetapi ECE naik. Pada P2 dan P3, nilai hasil *softmax* lebih tepat diperlakukan sebagai skor keputusan yang dinormalisasi. Keuntungan F1 tidak disertai perbaikan NLL.

## Peninjauan di laporan dan Excel

Program menyimpan CSV UTF-8 dengan BOM di `lokal/kalibrasi/oof_<nama>.csv`. Contoh hasil gabungan tersedia di `lokal/kalibrasi/oof_P3_temperature_neutral.csv`. Pada Excel, impor sebagai CSV dengan pemisah koma, titik desimal dan tipe teks untuk kolom ID. Berkas per baris mengandung pengenal internal dan perlu disimpan secara lokal.

Kolom `margin` adalah selisih dua skor kelas tertinggi. Jika nilainya di bawah 0,15, kolom `needs_review` bernilai benar dan `hasil_laporan` berisi `needs_review`. Kolom `prediksi` tetap berisi kelas awal hasil aturan terkait. Opsi `--margin 0` menonaktifkan penandaan. Untuk membandingkan batas lain tanpa menimpa keluaran utama, berikan juga `--hasil` dan `--lokal` dengan direktori baru. Batas 0,15 ditetapkan sebagai contoh kebijakan pelaporan, tanpa optimasi pada fold luar.

| Varian | Perlu tinjauan | Cakupan otomatis | Risiko kesalahan pada sisanya | Cakupan aktual netral |
|---|---:|---:|---:|---:|
| P0 | 130 | 98,84% | 4,21% | 89,85% |
| P1 | 130 | 98,84% | 4,20% | 89,85% |
| P2 | 163 | 98,55% | 4,27% | 89,85% |
| P3 | 163 | 98,55% | 4,27% | 89,85% |

Untuk P3, 95 dari 163 baris yang ditandai memiliki keputusan berbeda dari label proksi. Seluruh skor utama tetap mencakup 11.251 baris. Evaluasi selektif dilaporkan terpisah agar penundaan keputusan sulit tidak menaikkan skor utama secara semu.

## Berkas agregat

[Ringkasan](hasil/kalibrasi/ringkas.csv) · [Metrik per fold](hasil/kalibrasi/per_fold.csv) · [Pencarian pengali](hasil/kalibrasi/grid_validasi.csv) · [Metrik kelas](hasil/kalibrasi/per_kelas.csv) · [Matriks kesalahan](hasil/kalibrasi/matriks.csv) · [Kalibrasi](hasil/kalibrasi/kalibrasi.csv) · [Distribusi interval](hasil/kalibrasi/bin.csv) · [Cakupan dan risiko](hasil/kalibrasi/selektif.csv)

