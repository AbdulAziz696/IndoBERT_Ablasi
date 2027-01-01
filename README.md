# IndoBERT untuk ulasan UMKM · Eksperimen ablasi

## Aplikasi dan analisis topik

Tab **Layanan UMKM** menghubungkan enam topik dengan sepuluh aspek layanan, rating pelanggan dan sentimen keseluruhan dari IndoBERT P0. Pilih aspek untuk melihat indikasi keluhan, apresiasi, tindakan yang diusulkan serta ukuran yang masih perlu dikumpulkan. Unduh [Excel berformula](outputs/layanan_iso/Layanan_UMKM.xlsx) atau baca [analisis layanan dan prosedur telaah](LAYANAN_UMKM.md). Ketujuh acuan layanan melengkapi lima acuan mutu data dan AI dalam [pemetaan ISO](ISO_BERTOPIC.md). Jalankan `python layanan_uji.py` untuk memeriksa keluaran. Paket agregat dapat digunakan tanpa melatih model.

Jalankan `python -m streamlit run app.py` dari folder proyek. Tab **Topik BERTopic** memuat enam tema, penyaringan menurut rating, pengukuran generalisasi untuk lima fold dan pemeriksaan ulasan baru. [Panduan dan hasil BERTopic](BERTOPIC.md) menjelaskan sumber data lokal, kebutuhan encoder dan batas hasil. [Pemetaan ISO/IEC](ISO_BERTOPIC.md) mencatat pengendalian mutu dan risiko. Repositori hanya menyertakan hasil agregat untuk fitur ini.

Buka [laporan hasil](HASIL.md), [grafik](hasil/ablasi.png) atau [tabel perbandingan](hasil/perbandingan.csv) untuk melihat hasil. Kode di folder ini berdiri terpisah dari `IndoBERT_CV`. Data uji akhir tidak digunakan. Seluruh hasil merujuk pada 11.251 ulasan pengembangan dari 475 tempat, dengan label proksi berdasarkan bintang.

## Berkas yang perlu disimpan

| Lokasi | Isi dan penggunaan |
|---|---|
| `*.py`, `requirements.txt`, `.gitignore`, `*.md` | Kode Python, versi dependensi, aturan Git, prosedur dan dokumentasi. |
| `excel.mjs` | Pembuat workbook lokal. Membutuhkan Node.js dan `@oai/artifact-tool` hanya jika workbook perlu dibuat ulang. |
| `layanan_*.py`, `layanan.py`, `layanan_excel.mjs` | Kamus aspek, pemeriksaan data, analisis, telaah, tab aplikasi, pengujian dan pembuat Excel layanan. |
| `hasil/layanan/`, `outputs/layanan_iso/` | Hasil agregat, Excel dan sidik berkas. Sampel untuk penelaah hanya ada di `lokal/layanan/` pada komputer yang menjalankan analisis. |
| `hasil/` | Tabel agregat, grafik, log per epoch dan konfigurasi keputusan. Dapat disimpan bersama kode. |
| `lokal/model/` | Checkpoint parameter terlatih tiap varian dan fold. Diperlukan untuk inferensi varian baru tanpa pelatihan ulang. |
| `lokal/diagnostik/`, `lokal/mining/`, `lokal/kalibrasi/` | Cuplikan ulasan, pasangan audit dan skor per ID. Simpan privat. |
| `lokal/Tinjau_IndoBERT.xlsx` | Workbook formula untuk memeriksa hasil P3 pada data pengembangan. Memuat ID internal. |
| `lokal/lama/`, `lokal/excel/`, `lokal/kemajuan/`, log terminal | Artefak yang dapat dibuat ulang, termasuk logit checkpoint terdahulu, pratinjau dan perbandingan sementara. |
| `lokal/sumber.json` | Sidik berkas dasar, data pengembangan dan versi pustaka untuk pemeriksaan sebelum melanjutkan. |

Folder `lokal/` dikecualikan seluruhnya oleh [aturan Git](.gitignore). Berkas ZIP ringan hanya berisi daftar kode, dokumentasi dan hasil agregat yang diizinkan. ZIP tidak menyertakan bobot atau data proyek. Jangan menggabungkan folder hasil eksperimen berbeda. Untuk pelatihan baru, gunakan salinan kode dengan folder `lokal/` dan `hasil/` kosong. Berkas terdahulu tidak perlu dihapus.

## Menjalankan pada komputer proyek

```powershell
Set-Location -LiteralPath 'D:\posindo\cs 2\Revisi_Capstone_2\IndoBERT_Ablasi'
$py = '..\..\.venv\Scripts\python.exe'
& $py -B -X utf8 pengujian.py
& $py -B -X utf8 prediksi.py --varian P3_temperature_neutral --margin 0.15 "Pelayanan ramah." "Menunggu terlalu lama."
```

Untuk masukan privat, gunakan `--stdin` dengan satu ulasan per baris. Akhiri dengan Ctrl+Z lalu Enter di Windows. Opsi `--csv lokal/ulasan_baru.csv` menulis berkas baru tanpa teks mentah. Secara bawaan `prediksi.py` memakai P0. Prediksi ulasan baru menghitung rata-rata skor kelima model setelah menerapkan aturan masing-masing. Angka OOF dalam laporan mengukur satu prediksi per ulasan oleh checkpoint yang mengecualikan tempat tersebut. Angka itu tidak mengukur ansambel pada data baru.

Pada komputer lain, siapkan Python, PyTorch untuk CPU atau CUDA yang sesuai, lalu jalankan `python -m pip install -r requirements.txt` di lingkungan terpisah. Versi pengujian adalah Python 3.14.5, PyTorch 2.14.1+cu130, Transformers 5.27.1 dan NVIDIA GeForce RTX 5070 Laptop. Kode berjalan luring setelah dependensi, data, tokenizer dan bobot tersedia. CPU lebih lambat dan dapat menghasilkan sedikit perbedaan numerik. Excel yang sudah dibuat tidak perlu Python, Node.js atau VBA untuk dibuka.

### Sumber lokal yang dibutuhkan

1. `../../data/clean/umkm_reviews_clean.parquet` memuat teks dan label. Pembacaan menggunakan filter daftar ID pengembangan dari `../IndoBERT_CV/hasil/oof.csv`. Data uji tidak ikut dimuat ke tabel analisis.
2. `../IndoBERT_CV/hasil/partisi.csv` menyediakan pembagian lama. Kode memilih hanya ID pengembangan. Keunikan ID, teks ternormalisasi dan token yang dipotong pada 160 posisi diperiksa ulang sebelum pembentukan bagian latih, validasi internal dan luar. Kode berhenti jika ada duplikasi atau perlintasan tempat.
3. `../IndoBERT_CV/hasil/fold_1` hingga `fold_5` memuat kelima checkpoint, tokenizer dan `selesai.json` untuk verifikasi hasil lama. Folder ini hanya dibaca oleh tahap ekstraksi dan inferensi terkait.
4. Pelatihan baru menggunakan bobot dasar `indobenchmark/indobert-base-p1` di cache Hugging Face. Lokasi dua revisinya tercantum di `mesin.py`. Jika perlu, gunakan `--model 'D:\model\indobert-base-p1'` pada pelatihan dan inferensi L/R dengan folder Hugging Face berisi `config.json`, tokenizer dan `model.safetensors` dasar. Pesan mengenai dua parameter classifier yang diinisialisasi ulang memang diharapkan ketika memuat model dasar.

### Reproduksi secara bertahap

Jalankan dari folder eksperimen dengan variabel `$py` di atas. Keluaran menggunakan nama tetap. Cadangkan perubahan manual pada CSV sebelum menjalankan kembali pembuatnya.

```powershell
# 1. Diagnostik dan kalibrasi tanpa memperbarui bobot
& $py -B -X utf8 diagnosa.py
& $py -B -X utf8 ekstrak.py
& $py -B -X utf8 kalibrasi.py --margin 0.15

# 2. Audit data latih, pembanding dan perubahan fungsi objektif
& $py -B -X utf8 mining.py
& $py -B -u -X utf8 latih.py --varian L0_ce L1_weight
& $py -B -u -X utf8 latih.py --varian L2_focal L3_ordinal L4_supcon L5_mining

# 3. Empat perubahan terpisah terhadap L1
& $py -B -u -X utf8 latih.py --varian R1_smoothing R2_dropout R3_freeze8 R4_meanmax

# 4. Audit hasil dan reproduksi grafik
& $py -B -X utf8 banding.py
& $py -B -X utf8 grafik.py
& $py -B -X utf8 laporan.py
& $py -B -X utf8 pengujian.py
```

`latih.py` tanpa argumen menjalankan urutan L0 sampai R4. Setiap eksperimen dan fold mengembalikan seluruh parameter yang dapat dilatih ke bobot awal yang identik. Optimizer, penjadwalan, seed dan penghitung penghentian dini diatur ulang. Tidak ada pemindahan hasil pelatihan antarvarian. Berkas lengkap dilewati saat dijalankan kembali, sedangkan fold yang terputus dilatih lagi. Gunakan `--tanpa-cache` untuk komputasi penuh dan `--device cpu` jika tidak tersedia GPU. Jalankan `banding.py --bertahap` untuk menyimpan kemajuan sementara di `lokal/kemajuan` setelah kalibrasi selesai.

[Data](data_dev.py) · [Fungsi objektif](objektif.py) · [IndoBERT dan optimizer](mesin.py) · [Pelatihan](latih.py) · [Evaluasi](banding.py) · [Aturan keputusan](KRITERIA.md)

## Protokol penelitian

Setiap iterasi memakai StratifiedGroupKFold luar yang terkunci berdasarkan tempat. Di bagian sisanya terdapat satu pemisahan internal terstratifikasi dan berkelompok. Validasi internal dipakai untuk pemilihan checkpoint atau aturan pascaproses. Fold luar hanya untuk pengukuran. Tidak ada pencarian parameter pada uji akhir. Karena satu validasi internal digunakan kembali oleh checkpoint lama dan kalibrasi, nilai validasi dapat optimistis. Prosedur ini menggunakan satu holdout internal per fold luar, tanpa menjalankan 25 kombinasi fold.

Semua varian baru memakai batch 32, AdamW, laju puncak `3e-5`, warmup 10%, penurunan linear, weight decay 0,01 kecuali bias dan parameter normalisasi, pemotongan norma gradien 1,0 dan maksimum tiga epoch. Proses berhenti ketika satu epoch tidak memperbaiki pasangan terurut loss validasi dan negatif F1 makro. Prioritasnya loss terendah, lalu F1 lebih tinggi jika seri. Setiap checkpoint terpilih dimuat ulang dan metrik validasinya diperiksa sebelum evaluasi luar.

| Kode | Perubahan terhadap pembanding |
|---|---|
| P0–P3 | Model lama, suhu saja, pergeseran logit netral saja, lalu suhu dan pergeseran bersama. [Protokol kalibrasi](METODE_KALIBRASI.md). |
| L0 | Cross-entropy standar, embedding serta 10 blok beku, dropout internal 0,20 dan kepala 0,30, pooling CLS, tanpa penghalusan. |
| L1 | L0 dengan bobot per kelas akar kuadrat `N / (3 × n_kelas)` yang dihitung dari data latih fold terkait. |
| L2 | L1 dengan focal loss dan gamma 1,5. |
| L3 | L1 dengan dua target kumulatif `y > 0` dan `y > 1`. Softplus menjaga urutan logit. Probabilitas kelas berasal dari selisih peluang kumulatif. |
| L4 | L1 dengan tambahan SupCon berbobot 0,05 dan suhu 0,10 pada representasi sebelum dropout kepala. Jangkar tanpa pasangan sekelas dalam batch tidak menyumbang loss kontras. Ini dapat membatasi manfaatnya bagi kelas langka. |
| L5 | L1 dengan pengali 1,25 hanya untuk contoh sulit nonnetral yang ditambang di bagian latih. [Metode penambangan](METODE_MINING.md). |
| R1 | L1 dengan label smoothing 0,02. |
| R2 | L1 dengan dropout internal dan perhatian dinaikkan menjadi 0,30. |
| R3 | L1 dengan delapan blok beku. Empat blok teratas diperbarui. |
| R4 | L1 dengan rata-rata berbobot sama antara mean dan maksimum dimensi token, termasuk token khusus dan mengabaikan padding, sebelum pooler. |

Tahap R memakai pembekuan lapisan dan pooling sebagai alternatif yang diuji. LoRA, klasifikasi dua tahap dan checkpoint pralatih lain tidak termasuk dalam rangkaian ini. P0 menggunakan prosedur terdahulu dengan pengaturan yang berbeda. Untuk menafsirkan efek satu faktor pelatihan, bandingkan L1 dengan L0, lalu L2–L5 dan R1–R4 dengan L1.

Label negatif, netral dan positif berasal dari bintang 1–2, 3, dan 4–5. Angka bintang eksplisit dan URL dibersihkan dari teks. [Diagnostik](METODE_DIAGNOSTIK.md) menjelaskan ketidakpastian label dan pemeriksaan duplikat. Skor terhadap label ini tidak menggantikan penilaian sentimen teks oleh manusia.

### Membaca hasil dan log

- [Semua epoch](hasil/semua_epoch.csv) memuat `objective` selama pembaruan parameter dan `train_loss` serta `val_loss` dalam mode evaluasi. Perbandingan antarvarian menggunakan entropi silang tiga kelas tanpa pembobotan atau penghalusan pada tahap evaluasi. Fungsi objektif pelatihan berbeda antarvarian.
- Representasi blok beku disimpan tanpa label dan tanpa fitting saat memori GPU memadai. Sampel logit dibandingkan dengan jalur model penuh sebelum caching digunakan. Cache dinonaktifkan bila deviasi melampaui 0,005. Validasi dan fold luar selalu memakai jalur penuh. Pengukuran latih dapat memakai cache.
- [Per fold](hasil/per_fold.csv) memuat pilihan akhir dan selisih bertanda. [Perbandingan](hasil/perbandingan.csv) membedakan `gap` dari `gap_abs`, yaitu rerata selisih absolut per fold. F1 per kelas dan F1 makro gabungan menggunakan seluruh OOF. `outer_mean` dan `outer_sd` merupakan rerata dan simpangan baku lima F1 luar.
- Checkpoint baru berformat `delta.safetensors`. Isinya nilai parameter terlatih untuk menggantikan parameter terkait pada IndoBERT dasar, tanpa menyimpan ulang bagian beku. [prediksi.py](prediksi.py) melakukan rekonstruksi.
- Hasil uji historis 0,6462 hanya menjadi acuan untuk aturan penggantian. Tidak ada evaluasi ulang pada kelompok uji tersebut.

## Workbook untuk peninjauan

Buka `lokal/Tinjau_IndoBERT.xlsx` dan ubah `Ringkasan!C5` antara 0 dan 1. Nilai awal 0,15. Pada tab Prediksi, filter kolom Hasil laporan untuk `needs_review`. Nilai 0 menonaktifkan penandaan. Tanda ini hanya mengatur pelaporan, sehingga label prediksi dasar dan penghitungan F1 utama tetap utuh.

Untuk membuat ulang workbook dengan runtime Codex, jalankan `node excel.mjs` dan `node excel.mjs --cek` dengan paket `@oai/artifact-tool` yang tersedia melalui `lokal/excel/node_modules` atau `node_modules` pada direktori induk. Sediakan keempat CSV kalibrasi dan margin bawaan 0,15 saat membuat ulang. Selanjutnya ambang dapat diganti di workbook.
