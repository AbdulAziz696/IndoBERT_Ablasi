# BERTopic untuk ulasan UMKM

**Temuan utama.** Keenam tema memberi gambaran awal yang cukup stabil pada tempat lain. Prosedur pemilihan model memenuhi delapan kriteria internal secara rata-rata. Selisih absolut koherensi antara data latih dan fold luar sebesar 0,0220. Hasil ini mendukung eksplorasi tema. Penilaian manusia dan pengujian pada periode atau tempat baru tetap diperlukan untuk mengonfirmasi makna dan generalisasi model akhir.

[Pemetaan ISO/IEC dan risiko](ISO_BERTOPIC.md) · [Tema dan frekuensi](hasil/bertopic/topik.csv) · [Evaluasi lima fold](hasil/bertopic/evaluasi.csv) · [Seluruh kandidat](hasil/bertopic/seleksi.csv) · [Ringkasan](hasil/bertopic/ringkasan.json) · [Cakupan per rating](hasil/bertopic/cakupan.csv)

## Menggunakan aplikasi

Tab **Layanan UMKM** menyajikan [analisis sepuluh aspek layanan](LAYANAN_UMKM.md). Pemetaan memanfaatkan hasil akhir BERTopic dan dilakukan setelah pelatihan. Kamus aspek tidak mengubah pemilihan jumlah kelompok, keanggotaan topik atau ambang penolakan. Sebanyak 114 dari 182 indikasi masalah waktu tunggu berada dalam topik *Waktu tunggu dan layanan*. Sisanya tersebar pada tema lain dan pada ulasan yang belum mendapat topik.

Buka folder ini, pasang dependensi satu kali bila diperlukan dan jalankan aplikasi.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Pilih **Topik BERTopic**. Gunakan kelompok bintang untuk membaca frekuensi, pilih tema untuk melihat kata kunci, lalu buka rincian evaluasi untuk membandingkan lima fold. Tabel topik dan evaluasi tersedia untuk diunduh. Kolom bintang memakai rating asli sebagai proksi setelah pemodelan. Filter tersebut tidak mengubah bobot IndoBERT atau melatih ulang topik.

- **Versi GitHub.** Grafik, filter dan evaluasi memakai data agregat. Git tidak menyertakan sumber ulasan, embedding, encoder atau parameter lokal. Untuk mengaktifkan prediksi teks baru, tempatkan `lokal/bertopic/proyeksi.npz` dan folder `lokal/bertopic/encoder` dari paket lokal yang sesuai di struktur yang sama. Data per ulasan tidak diperlukan untuk inferensi.
- **Versi komputer proyek.** Folder utama mengambil encoder dari cache Hugging Face lokal bila tidak ada salinan di bawah `lokal/bertopic`. Dari folder ini, interpreter yang diuji ada di `..\..\.venv\Scripts\python.exe`. Paket `IndoBERT_Ablasi_GDrive` menyimpan encoder di dalam foldernya. Versi GDrive di sini adalah salinan lokal.
- **Ulasan baru.** Gunakan kalimat tanpa informasi pribadi. Model memakai maksimal 128 token termasuk token khusus. Hasil merupakan satu topik terdekat atau tanda perlu tinjauan. Skor kosinus mengukur kemiripan, tanpa interpretasi sebagai peluang kebenaran. Ulasan singkat, campuran, atau di luar domain dapat salah dipetakan meskipun lolos ambang.

## Data dan pemisahan

Data awal memuat 14.070 ulasan setelah deduplikasi proyek sentimen. Kode hanya memilih 11.251 ID pengembangan melalui [data_dev.py](data_dev.py). Sebanyak 2.819 ulasan kelompok uji historis tetap dikesampingkan. Setelah normalisasi teks dan pemeriksaan token MiniLM, satu masukan tambahan duplikat dikeluarkan berdasarkan urutan ID tetap. Tersisa **11.250 ulasan unik dari 475 tempat**. Kode memeriksa URL, pola kontak, rating eksplisit, teks kosong, keunikan masukan serta perlintasan tempat. Parafrasa dan nama yang tidak terdeteksi masih mungkin ada.

Pembagian mengikuti lima fold luar lama berdasarkan ID tempat. Setiap iterasi memiliki latih, satu holdout validasi internal dan evaluasi luar yang terpisah. Setiap ulasan dievaluasi pada satu fold luar. Pola bintang ikut membentuk stratifikasi data lama. Rating, sentimen hasil prediksi, nama usaha dan ID tempat tidak menjadi fitur vektor. Identitas tempat dipakai untuk pemisahan, audit, dan dukungan istilah lintas tempat.

## Pemodelan dan pencegahan overfitting

1. **Representasi.** [MiniLM multibahasa](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) versi `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` menyandikan tiap teks secara independen menjadi 384 komponen ternormalisasi. Bobotnya tetap. Penyandian dapat dilakukan sekali tanpa menyesuaikan parameter pada data luar.
2. **Pengelompokan.** [BERTopic](https://arxiv.org/abs/2203.05794) memadukan [PCA](https://maartengr.github.io/BERTopic/getting_started/dim_reduction/dim_reduction.html) 32 komponen dan [KMeans](https://maartengr.github.io/BERTopic/getting_started/clustering/clustering.html) dengan sepuluh inisialisasi, seed 42. Keduanya dipelajari dari data latih masing-masing fold. Pendekatan modular ini memungkinkan transformasi konsisten untuk ulasan baru. BERTopic mengurutkan istilah dengan c-TF-IDF. Nomor topik antarhasil pelatihan dapat berbeda.
3. **Kosakata.** Kata harus terdapat pada sedikitnya 15 ulasan dan enam tempat latih, serta paling banyak 60% ulasan latih. Normalisasi istilah dan daftar kata umum hanya digunakan untuk deskripsi. Syarat kemunculan lintas tempat mengurangi risiko munculnya nama usaha sebagai tema. Tema khusus yang hanya ditemukan pada sedikit tempat bisa tersisih.
4. **Seleksi.** Kandidat terdiri atas 6, 9 dan 12 topik dengan dua metode penyusunan kata kunci. Metode asli mengambil lima kata c-TF-IDF teratas. Metode lintas tempat mempertahankan dua kata pertama dan memilih tiga dari delapan sisanya dengan menjumlahkan skor peringkat linier dan dukungan kemunculan bersama terendah terhadap kata terpilih, dibatasi pada enam tempat. Evaluasi memakai lima kata, sedangkan tabel pengguna juga menampilkan tiga kata pelengkap. Tiga puluh baris seleksi mencakup enam kandidat per fold.
5. **Skor internal.** Maksimalkan `NPMI_val + 0,20 × ARI_val + 0,10 × keragaman + 0,10 × cakupan_val − 0,50 × |NPMI_latih − NPMI_val| − 0,20 × maks(0, konsentrasi_val − 0,45)`. Jika seri, utamakan jumlah topik lebih kecil dan metode asli. Koefisien merupakan keputusan proyek. Pengukuran luar dilakukan sesudah pemilihan.
6. **Penolakan.** KMeans memberikan kelompok terdekat kepada semua teks. Model membandingkan kemiripan kosinus setiap ulasan dengan pusat semantik kelompok di ruang asli. Ambang setiap kelompok adalah nilai lebih besar antara 0,35 dan persentil kelima skor latih kelompok. Ulasan di bawah ambang dicatat sebagai −1. Penolakan ini merupakan tambahan aplikasi di luar pengelompokan KMeans.
7. **Stabilitas.** Dua pengulangan dengan seed 77 dan 109 mengambil 90% tempat latih tanpa pengembalian. PCA dan KMeans diestimasi ulang. Adjusted Rand Index (ARI) membandingkan keanggotaan kelompok pada ulasan yang sama sebelum penolakan. Nilai mendekati satu menunjukkan kesesuaian kelompok. ARI tidak menguji apakah nama topiknya benar.

## Hasil generalisasi

| Fold | Kata kunci | NPMI latih | Validasi | Luar | Selisih absolut latih–luar | ARI luar | Cakupan luar |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Lintas tempat | 0,1283 | 0,1158 | 0,1347 | 0,0064 | 0,9623 | 94,53% |
| 2 | Lintas tempat | 0,1822 | 0,1153 | 0,1563 | 0,0259 | 0,8954 | 93,96% |
| 3 | Lintas tempat | 0,1655 | 0,0215 | 0,1451 | 0,0204 | 0,8649 | 92,49% |
| 4 | Asli | 0,1857 | 0,1769 | 0,1784 | 0,0072 | 0,7813 | 92,80% |
| 5 | Lintas tempat | 0,1902 | 0,1552 | 0,1398 | 0,0504 | 0,9413 | 92,44% |
| **Rerata** | | **0,1704** | **0,1170** | **0,1509** | **0,0220** | **0,8891** | **93,24%** |

NPMI menilai asosiasi pasangan kata dalam seluruh ulasan di bagian terkait. Satu ulasan menjadi satu jendela, tanpa membatasi perhitungan ke anggota topik. Pasangan tanpa kemunculan bersama mendapat −1. Lima kata menyumbang sepuluh pasangan per topik. Rerata NPMI luar sebesar 0,1509 dengan simpangan baku 0,0174. Ketika jumlah ulasan latih disamakan dengan ukuran fold luar melalui 100 sampel acak tanpa pengembalian, selisih absolut rata-rata menjadi 0,0209. Ini merupakan pemeriksaan deskriptif terhadap ukuran sampel.

| Indikator | Batas internal untuk rerata | Hasil |
|---|---:|---:|
| NPMI luar | ≥ 0,05 | 0,1509 |
| Selisih absolut NPMI latih–luar | ≤ 0,10 | 0,0220 |
| Cakupan luar | ≥ 85% | 93,24% |
| ARI luar | ≥ 0,60 | 0,8891 |
| Keragaman kata kunci | ≥ 0,65 | 0,7067 |
| Pasangan kata dengan dukungan luar | ≥ 70% | 99,67% |
| Porsi kelompok terbesar sebelum penolakan | ≤ 50% | 27,01% |
| Selisih absolut rata-rata kemiripan latih–luar | ≤ 0,05 | 0,0093 |

**Batas kesimpulan.** Dengan urutan c-TF-IDF asli, NPMI luar rata-rata 0,1002, selisih absolut 0,0787, dan keragaman 0,7533. Pemilihan ulang istilah lintas tempat meningkatkan koherensi dan menurunkan keragaman. Pengelompokan enam topik tetap sama. Metode lintas tempat dirancang setelah meninjau eksperimen awal. Oleh karena itu, perbandingan pada lima fold yang sama bersifat eksploratif. Melihat hasil ini sebagai konfirmasi independen akan terlalu optimistis.

Keragaman fold 1 mencapai 0,6333, di bawah batas rerata 0,65. NPMI validasi fold 3 hanya 0,0215 dan satu pengulangan ARI pada fold 4 bernilai 0,5898. Hal tersebut menunjukkan variasi antarwilayah atau kelompok tempat yang memerlukan pemeriksaan. Batas penelitian ini bukan batas ISO/IEC. Skor F1 dan akurasi klasifikasi sentimen tidak mengukur mutu topik tanpa label.

**Cakupan per kelompok rating.** Dari prediksi luar terdapat 10.490 ulasan terpetakan dan 760 perlu ditinjau. Cakupan mencapai 91,33% untuk rating 1–2, 90,23% untuk rating 3, dan 93,50% untuk rating 4–5. Angka ini mengukur keterpetaan. Validitas semantik memerlukan penilaian isi ulasan.

## Peta deskriptif akhir

Semua fold memilih enam topik. Empat dari lima memilih metode lintas tempat. Konfigurasi yang paling sering terpilih dilatih kembali pada seluruh data pengembangan. Karena cakupannya dihitung pada data yang sudah digunakan untuk pelatihan, pisahkan hasil ini dari skor generalisasi.

| Tema sementara | Ulasan | Tempat |
|---|---:|---:|
| Menu dan cita rasa | 2.578 | 187 |
| Pujian singkat | 1.829 | 231 |
| Kenyamanan tempat | 1.749 | 250 |
| Layanan kesehatan | 1.716 | 28 |
| Waktu tunggu dan layanan | 1.306 | 197 |
| Keramahan staf | 1.402 | 127 |
| Perlu tinjauan | 670 | 200 |

Sebanyak 10.580 ulasan atau 94,04% mendapat topik pada pemodelan akhir. Satu tempat dapat muncul di beberapa baris. Tema layanan kesehatan hanya berasal dari 28 tempat dan 23,72% ulasannya berasal dari satu tempat. Tema waktu tunggu dan layanan mencakup 623 rating positif, 104 netral dan 579 negatif. Menyebut semuanya sebagai keluhan akan menyesatkan. Nama tema disusun dari kata-kata dominan setelah pelatihan dan belum disahkan oleh penelaah independen.

## Reproduksi dan audit

Jalankan langkah berikut hanya pada salinan kerja dengan sumber yang sah. Pelatihan memperbarui tabel dan parameter di folder aktif. Perintah pertama menggunakan `data/umkm_reviews_clean.parquet`, `data/oof.csv`, `data/partisi.csv` dan encoder lokal. Variabel lingkungan `BERTOPIC_ENCODER` dapat menunjuk direktori encoder revisi yang sama. Sidik berkas diperiksa sebelum inferensi.

```powershell
python topik_data.py
python topik_latih.py
python topik_uji.py
```

Pada versi GitHub tanpa data privat, jalankan hanya `python topik_uji.py` untuk pemeriksaan agregat. Uji data dan inferensi dilewati bila prasyarat lokal tidak tersedia. Proyeksi PCA, pusat kelompok, ambang dan identitas encoder disimpan di `lokal/bertopic/proyeksi.npz` menggunakan array numerik tanpa pickle. Inferensi lokal mereproduksi keputusan model sebelum dan sesudah penolakan. Materi lokal harus tetap privat.

Untuk validasi berikutnya, bekukan konfigurasi dan nama topik, ambil sampel dari tempat atau periode baru, kemudian minta dua penelaah independen memeriksa tema dan kasus tertolak. Laporkan kesepakatan penelaah serta ketepatan tema per kelompok sebelum memakainya untuk penilaian UMKM.
