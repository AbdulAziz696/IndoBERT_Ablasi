# Diagnostik awal kelas netral

[Jalankan diagnosa.py](diagnosa.py) dengan Python dari lingkungan proyek. Skrip membaca prediksi luar `../IndoBERT_CV/hasil/oof.csv` dan memilih hanya ID pengembangan tersebut dari kolom ID dan teks di Parquet. Setiap ID ulasan muncul sekali. Setiap tempat terdapat pada satu fold luar. Seluruh penghitungan menggunakan prediksi yang tersimpan tanpa pelatihan ulang, tanpa membaca berkas uji, dan tanpa mengubah label.

## Hasil sebelum kalibrasi

| Aktual menurut bintang | Prediksi negatif | Prediksi netral | Prediksi positif | Presisi | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Negatif | 806 | 18 | 110 | 0,7669 | 0,8630 | 0,8121 |
| Netral | 112 | 32 | 122 | 0,3299 | 0,1203 | 0,1763 |
| Positif | 133 | 47 | 9.871 | 0,9770 | 0,9821 | 0,9796 |

Sebanyak 234 dari 266 ulasan netral luput. Dari 97 prediksi netral, hanya 32 cocok dengan label bintang tiga. Rendahnya recall disertai presisi terbatas. Evaluasi setiap perubahan aturan keputusan perlu melaporkan keduanya.

[Matriks lengkap](hasil/diagnostik/matriks.csv) dan [metrik per kelas](hasil/diagnostik/per_kelas.csv) memuat nilai gabungan OOF dan lima fold secara terpisah. [Ringkasan audit](hasil/diagnostik/audit.json) mencatat jumlah temuan.

## Cara menelaah 40 kesalahan

Berkas privat `lokal/diagnostik/kesalahan_netral_40.csv` berisi 20 kesalahan ke kelas negatif dan 20 ke positif. Jumlah sampel per fold adalah 9, 9, 7, 7, dan 8. Alokasi menggunakan proporsi kesalahan untuk tiap kombinasi fold dan kelas prediksi, dibulatkan dengan metode sisa terbesar. Dalam setiap kelompok, skor diurutkan berdasarkan selisih dua probabilitas tertinggi. Titik tengah kuantil dipilih agar mencakup keputusan ragu dan yakin. Satu kasus berindikasi ironi menggantikan sampel terdekat dalam kelompok yang sama. Sampel bertujuan membantu telaah kualitatif. Gunakan hitungan atas seluruh 234 kasus untuk menggambarkan frekuensi penanda.

| Petunjuk otomatis | Seluruh 234 | Sampel 40 | Cara membaca |
|---|---:|---:|---|
| Potensi ketidakselarasan label | 29 | 2 | Teks mengandung pujian atau keluhan searah prediksi tanpa penanda kontras, pembatas atau ironi yang dikenali. |
| Potensi sarkasme | 1 | 1 | Ada penanda ironi eksplisit atau gabungan pujian, keluhan dan penanda tawa atau penekanan. |
| Duplikat eksak lintas fold | 0 | 0 | Kunci teks bersih sama dengan ulasan pada fold luar lain. |
| Kemiripan tinggi lintas fold | 0 | 0 | Kedua teks memiliki sedikitnya 30 karakter, rasio panjang minimal 0,85 dan kosinus trigram karakter biner minimal 0,90. |

Pemeriksaan membandingkan masing-masing dari 234 kesalahan netral dengan ulasan pengembangan pada fold luar lainnya. Kemiripan di bawah batas, parafrasa, dan ironi implisit masih mungkin terlewat. Penanda leksikal terbatas oleh kosakata serta bahasa informal. Bintang tiga dapat mewakili sentimen campuran. Penanda ini tidak membuktikan adanya kesalahan label atau sarkasme. Sampel tidak digunakan untuk penambangan contoh sulit atau penyesuaian model.

Teks dalam CSV diberi awalan aman untuk Excel dan dibatasi hingga 320 karakter. Kontak, sejumlah identitas dan konteks sensitif disamarkan. Dua cuplikan disembunyikan sepenuhnya. Tetap perlakukan CSV sebagai data internal. Salin berkas sebelum mengisi `label_penelaah` dan `catatan_penelaah`. Jika teks terlalu pendek atau disamarkan, tandai `tidak cukup informasi`. Dalam telaah formal, minta dua penelaah menilai teks secara independen dengan kolom prediksi dan penanda disembunyikan, lalu selesaikan perbedaan melalui adjudikasi.
