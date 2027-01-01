# Evaluasi layanan UMKM berdasarkan ulasan pelanggan

[Hasil Excel](outputs/layanan_iso/Layanan_UMKM.xlsx) · [Aspek](hasil/layanan/aspek.csv) · [Topik](hasil/layanan/topik.csv) · [Tabulasi silang](hasil/layanan/silang.csv) · [Cakupan per fold](hasil/layanan/fold.csv) · [Pemetaan 12 acuan dan pustaka](ISO_BERTOPIC.md)

## Ringkasan temuan

**Waktu tunggu menjadi prioritas pemeriksaan.** Dari 828 ulasan yang menyebut aspek tersebut pada 104 tempat, 182 memuat indikasi masalah (21,98%). Sebanyak 125 dari 182 ulasan itu juga memiliki rating 1–2 bintang dan prediksi sentimen negatif. Pemeriksaan awal yang disarankan adalah mencatat waktu masuk antrean dan waktu mulai dilayani, terutama pada jam sibuk. Durasi aktual belum tersedia dalam data ulasan.

Dari 11.250 ulasan pengembangan pada 475 tempat, aturan mendeteksi sedikitnya satu aspek pada 9.301 ulasan (82,68%) dan lebih dari satu aspek pada 5.044 ulasan (44,84%). Sebanyak 1.949 ulasan belum dikenali. Sebanyak 770 ulasan unik memuat sedikitnya satu indikasi masalah dan 409 di antaranya didukung kedua petunjuk lain. Angka ini menggambarkan kumpulan ulasan yang tersedia. Satu pelanggan dapat menulis lebih dari satu ulasan dan setiap tempat menyumbang jumlah ulasan yang berbeda.

## Tabel 1. Hasil menurut aspek

Urutan mengikuti jumlah indikasi masalah agar tim dapat memilih materi pemeriksaan. Kolom proporsi menggunakan seluruh ulasan yang menyebut aspek pada baris yang sama. Setiap ulasan dapat memuat apresiasi dan kritik sekaligus.

| Aspek | Ulasan | Tempat | Indikasi masalah | Proporsi | Tiga tanda selaras | Apresiasi |
|---|---:|---:|---:|---:|---:|---:|
| Waktu tunggu | 828 | 104 | 182 | 21,98% | 125 | 385 |
| Kepuasan keseluruhan | 2.512 | 289 | 152 | 6,05% | 119 | 2.244 |
| Keramahan staf | 2.943 | 214 | 145 | 4,93% | 106 | 2.539 |
| Kualitas produk | 4.550 | 237 | 105 | 2,31% | 55 | 3.497 |
| Kenyamanan tempat | 2.470 | 168 | 103 | 4,17% | 11 | 2.027 |
| Kewajaran harga | 1.800 | 235 | 81 | 4,50% | 35 | 994 |
| Kebersihan | 1.217 | 170 | 61 | 5,01% | 28 | 1.091 |
| Aksesibilitas | 482 | 114 | 42 | 8,71% | 2 | 150 |
| Keandalan layanan | 171 | 62 | 17 | 9,94% | 13 | 104 |
| Penanganan keluhan | 57 | 27 | 8 | 14,04% | 7 | 0 |

**Batas interpretasi.** Volume indikasi dipengaruhi jumlah ulasan. Proporsi pada penanganan keluhan hanya didasarkan pada 57 penyebutan. Nol apresiasi berarti pola positif yang disusun untuk aspek ini belum ditemukan. Hanya dua dari 42 indikasi aksesibilitas selaras dengan rating rendah dan prediksi negatif. Penelaah perlu memeriksa konteks campuran, misalnya apresiasi terhadap produk yang disertai catatan tentang kesulitan parkir. Hindari menyimpulkan mutu setiap tempat dari angka gabungan.

## Metode dan keterlacakan

1. **Sumber.** [Pembaca data](data_dev.py) hanya memuat ID pengembangan yang diizinkan. Satu dari 11.251 masukan dikeluarkan setelah deduplikasi tambahan untuk penyandi topik. Sebanyak 2.819 ulasan uji historis tetap terpisah. Sidik sumber, embedding, encoder, ID, label rating, peran setiap tempat dan keanggotaan fold diperiksa kembali. Asal transaksi serta moderasi platform tidak dapat dibuktikan dengan tabel ini.
2. **Topik.** [BERTopic](BERTOPIC.md) menemukan enam tema. Pada pemodelan akhir, setiap ulasan memiliki satu topik utama atau masuk kelompok perlu tinjauan. Seluruh 670 ulasan pada kelompok tersebut tetap masuk pemeriksaan aspek. Kode mencocokkan hasil proyeksi tersimpan dengan peta lokal sebelum penggabungan. Peta akhir dibentuk dari seluruh data pengembangan. Nomor topik antarfold tidak digabung.
3. **Aspek.** [Kamus versi 1](layanan_aspek.py) menggunakan teks bersih, bentuk kata, variasi ejaan, tanda baca dan pola negasi lokal. Aturan tidak membaca rating, identitas, topik atau keluaran IndoBERT. Sebuah pasangan ulasan dan aspek hanya dihitung sekali per indikator. Contoh buatan “Makanannya enak, tetapi menunggu lama” menghasilkan apresiasi untuk kualitas produk dan indikasi masalah waktu tunggu. Sepuluh aspek disusun untuk proyek ini. Aturan belum divalidasi oleh penelaah independen dan dapat salah menangkap sarkasme, negasi panjang atau kata bermakna ganda.
4. **Sentimen.** [Analisis](layanan.py) menggabungkan prediksi IndoBERT P0 yang tersedia pada kedua paket dengan kunci ID ulasan, tempat dan kelompok bintang. Setiap tempat diprediksi pada fold luar yang mengecualikan tempat itu dari pelatihan. Probabilitas harus valid dan kelas harus sesuai probabilitas tertinggi. Hasil merujuk pada ulasan utuh. Prediksi per aspek secara khusus belum dilatih. Pemilihan model interaktif di panel samping tidak mengubah ringkasan.
5. **Generalisasi.** Penghitungan ini tidak melatih ulang model atau menggunakan hasil uji akhir untuk memilih aturan. [Evaluasi BERTopic](hasil/bertopic/ringkasan.json) mencatat selisih absolut rata-rata NPMI latih–luar sebesar 0,0220 dan keragaman istilah di bawah batas proyek pada fold pertama. [Evaluasi P0](hasil/perbandingan.csv) pada 11.251 ulasan mencatat selisih F1 makro latih–validasi sebesar 0,0922 dan F1 netral sebesar 0,1763. Kedua keterbatasan tetap berlaku. Tabel di bawah mengukur jangkauan aturan. Akurasi pengenalan aspek memerlukan penilaian independen.

## Tabel 2. Cakupan pada kelompok tempat yang terpisah

| Fold | Tempat | Ulasan | Dengan aspek | Cakupan | Indikasi unik | Tiga tanda selaras |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 94 | 2.250 | 1.801 | 80,04% | 154 | 85 |
| 2 | 91 | 2.251 | 1.883 | 83,65% | 141 | 73 |
| 3 | 94 | 2.249 | 1.888 | 83,95% | 155 | 80 |
| 4 | 97 | 2.250 | 1.895 | 84,22% | 163 | 94 |
| 5 | 99 | 2.250 | 1.834 | 81,51% | 157 | 77 |
| **Gabungan** | **475** | **11.250** | **9.301** | **82,68%** | **770** | **409** |

## Definisi indikator

- **Cakupan** dihitung dengan membagi jumlah ulasan yang memuat sedikitnya satu aspek dengan jumlah seluruh ulasan. Proporsi gabungan menggunakan jumlah pembilang dan penyebut lintas fold.
- **Indikasi masalah** berarti terdapat ungkapan negatif terkait aspek menurut aturan. Sebuah penyebutan tanpa ungkapan yang sesuai tetap masuk penyebut. Tidak adanya sinyal dapat disebabkan keterbatasan kamus.
- **Tiga tanda selaras** menghitung irisan indikasi masalah, rating 1–2 bintang dan sentimen negatif P0. P0 dilatih dengan label proksi bintang sehingga petunjuk tersebut saling berkaitan. Keselarasan ketiganya belum mengonfirmasi keluhan resmi.
- **Rating dan prediksi** dilaporkan terpisah. Sebanyak 934 ulasan mendapat 1–2 bintang dan 1.051 diprediksi negatif. Kelas prediksi berbeda dari kelompok bintang pada 542 ulasan. Rating 3 dipetakan ke netral, sedangkan 4–5 ke positif.
- **Tabulasi silang** menghitung ulasan yang menyebut aspek dalam setiap tema. Dari 1.306 ulasan pada tema waktu tunggu dan layanan, 265 memenuhi pola penyebutan waktu tunggu dan 114 mengandung indikasi masalah waktu tunggu. Dari 182 indikasi di seluruh data, 68 berada di luar tema itu, termasuk 9 pada kelompok perlu tinjauan. Mengandalkan nama topik saja dapat melewatkan masalah pada ulasan yang membahas beberapa hal.
- **Apresiasi** dihitung ketika pola positif muncul pada aspek terkait. Misalnya, 2.539 ulasan memuat apresiasi terkait keramahan staf. Wawancara dengan pelanggan dan petugas dapat membantu mengenali praktik yang perlu dipertahankan.

## Tindak lanjut yang dapat diuji

Pengelola dapat memulai dengan memeriksa sampel ulasan terkait antrean, lalu mencatat waktu datang dan waktu awal pelayanan per transaksi. Pisahkan jam sibuk dan periode biasa. Uji satu perubahan, misalnya pemberitahuan estimasi waktu tunggu, pada lingkup terbatas. Bandingkan median menit, volume transaksi dan umpan balik pelanggan pada hari dan jam yang sebanding. Catat perubahan lain yang berpotensi memengaruhi hasil. Untuk pengaduan yang terkonfirmasi, tetapkan penanggung jawab, simpan waktu respons dan dokumentasikan penyelesaian bersama pengadu. Lembar **Tindakan** memuat usulan terpisah untuk setiap aspek. Semua indikator lapangan masih perlu dikumpulkan.

## Penggunaan dan reproduksi

Untuk melihat hasil dari kedua folder atau dari salinan GitHub, gunakan lingkungan proyek yang sudah memiliki dependensi pada `requirements.txt`.

```powershell
python layanan_uji.py
python -m streamlit run app.py
```

Pilih **Layanan UMKM**. Beralih antara indikasi keluhan, apresiasi dan penyebutan. Pilih aspek, buka tabulasi silang dengan BERTopic atau coba kalimat tanpa identitas pribadi. Grafik dan tabel membaca [ringkasan terverifikasi](hasil/layanan/ringkasan.json). Unduhan Excel hanya aktif bila sidik buku kerja dan ringkasan sesuai. Buku kerja dapat dibuka tanpa VBA. Lembar **Ringkasan** menghitung urutan dan proporsi. Lembar **Aspek**, **Topik**, **Cakupan**, **Silang** dan **Kelompok** menyediakan sumber serta pemeriksaan konsistensi.

Untuk mereproduksi dari data lokal gunakan paket lengkap dengan `data/`, `lokal/bertopic/` serta encoder yang sesuai. Perintah berikut memperbarui tabel layanan dan membangun ulang buku kerja. Node.js dengan `@oai/artifact-tool` di `node_modules` atau `lokal/excel/node_modules` hanya diperlukan untuk dua perintah Node. Pembuat Excel versi ini menggunakan enam tema, satu kelompok tinjauan dan sepuluh aspek. Tinjau rancangan tabel jika jumlahnya berubah.

```powershell
python layanan.py
python layanan_uji.py
node layanan_excel.mjs
node layanan_excel.mjs --cek
```

### Telaah independen

[Prosedur pengambilan sampel](layanan.py) menyiapkan 298 pasangan ulasan dan aspek di `lokal/layanan/93e04a1f3439/` untuk versi data ini. Setiap aspek memiliki maksimal sepuluh contoh dari masing-masing strata indikasi masalah, penyebutan tanpa indikasi dan tanpa penyebutan terdeteksi. Nomor contoh merujuk pada pasangan sehingga satu ulasan dapat muncul beberapa kali. Sampel tidak mewakili proporsi alami ketiga strata.

1. Koordinator menyimpan `kunci.jsonl` terpisah dari kedua penilai. Berikan kepada setiap penilai hanya akses privat ke `baca.jsonl` dan lembar `penilai_A.csv` atau `penilai_B.csv` masing-masing. Teks telah melalui penyaringan pola kontak tetapi mungkin masih memuat informasi pribadi.
2. Beri nilai 1 pada `disebut` bila aspek tersebut dibahas dan 0 jika tidak. Beri nilai 1 pada `masalah` bila ada kritik tentang aspek itu dan 0 jika tidak. Sel kosong berarti belum dinilai. Hindari menjadikan kritik atas aspek lain sebagai dasar keputusan.
3. Setelah kedua penilaian selesai, jalankan `python layanan_telaah.py 93e04a1f3439` untuk menghitung persetujuan dan kappa Cohen pada sampel serta menemukan nomor yang perlu dibahas. Skrip menolak isian kosong, pasangan tidak sah dan kunci yang berubah. Kappa tidak terdefinisi bila peluang sepakat sama dengan satu. Nilai tersebut mengukur konsistensi penelaah.
4. Dokumentasikan perbedaan dan putuskan label akhir bersama penelaah. Jika aturan diubah setelah telaah, bekukan versi baru dan gunakan sampel independen dari tempat atau periode lain untuk mengukur presisi, sensitivitas dan F1 per aspek. Gunakan probabilitas pemilihan yang sesuai jika mengambil sampel berstrata. Validasi manusia belum selesai sehingga klaim akurasi per aspek dan penilaian kepatuhan usaha belum dapat dibuat.

Tujuh acuan layanan dan lima acuan teknis beserta tautan resmi, keterbatasan dan bukti penerapannya tersedia di [ISO_BERTOPIC.md](ISO_BERTOPIC.md).
