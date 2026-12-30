# Audit ambiguitas dan penambangan contoh sulit

## Tujuan

Ablasi ini menguji apakah penambahan bobot pada contoh negatif atau positif yang sangat mirip dengan ulasan netral membantu membedakan ketiga kelas. Istilah *hard negative* mengacu pada contoh di luar kelas netral yang menyerupai anggota kelas tersebut. Contoh ini dapat berlabel negatif maupun positif.

## Prosedur per fold

1. Gunakan hanya baris dengan peran `train` pada fold yang sedang diproses. Bentuk kosakata dan hitung IDF ulang dari awal untuk setiap fold. Baris validasi, evaluasi luar dan uji akhir tidak ikut membentuk bobot.
2. Representasikan teks bersih dengan TF-IDF unigram dan bigram kata, frekuensi sublinear, dan normalisasi L2. Gunakan kemiripan kosinus. Pertahankan kata negasi.
3. Untuk setiap ulasan netral, cari satu ulasan nonnetral terdekat dari tempat berbeda. Jika ada skor yang seri, pilih ID ulasan pertama menurut urutan leksikografis. Skor nol dianggap tidak cocok.
4. Jika kemiripan sedikitnya 0,80 dengan ulasan netral mana pun dari tempat berbeda, tandai pasangan untuk audit ambiguitas dan pertahankan bobot contoh nonnetral sebesar 1,00. Simpan semua pasangan yang melewati ambang ini.
5. Beri pengali 1,25 kepada tetangga nonnetral terpilih dengan skor sedikitnya 0,35 yang lolos dari pengecualian pada langkah 4. Hitung setiap ID paling banyak sekali walaupun beberapa ulasan netral menunjuk tetangga yang sama. Contoh lain tetap berbobot 1,00. Semua label dipertahankan.
6. Prioritaskan pula sepuluh pasangan dengan kemiripan tertinggi untuk pembacaan manual. Penanda ini tidak mengubah bobot. Periksa kemungkinan negasi, perbedaan aspek yang dinilai, penggunaan ironi, dan ketidaksesuaian rating dengan isi teks sebelum mengusulkan perbaikan anotasi.

Ambang dan pengali adalah pilihan eksploratif tetap. Kemiripan kata mengukur kedekatan leksikal. Bukti kesalahan anotasi tetap memerlukan penilaian manusia. Label proksi berbasis bintang dapat menyamarkan ulasan campuran atau ironis.

## Hasil audit data latih

| Fold | Data latih | Netral | Pasangan sulit | Negatif unik | Positif unik | Total berbobot 1,25 | Kosinus tertinggi |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.201 | 170 | 15 | 4 | 8 | 12 | 0,7697 |
| 2 | 7.200 | 170 | 15 | 5 | 7 | 12 | 0,7410 |
| 3 | 7.201 | 170 | 12 | 4 | 5 | 9 | 0,6821 |
| 4 | 7.200 | 170 | 15 | 7 | 8 | 15 | 0,7804 |
| 5 | 7.201 | 170 | 9 | 5 | 4 | 9 | 0,6994 |

Tidak ada pasangan lintas tempat dan label yang mencapai ambang 0,80. Setiap fold tetap memiliki sepuluh pasangan prioritas untuk tinjauan manusia. Pengali hanya berlaku pada sekitar 0,12–0,21% contoh latih. Efeknya mungkin kecil. Data latih antar-fold saling tumpang tindih sehingga menjumlahkan hitungan lima fold tidak menghasilkan jumlah ulasan unik.

## Reproduksi dan keluaran

Jalankan `python -B -X utf8 mining.py` dari direktori proyek ablasi dengan lingkungan Python proyek. Untuk integrasi, gunakan `bobot_sulit(df.iloc[roles["train"]], f)` dari [mining.py](mining.py). Vektor NumPy bertipe `float32` mengikuti urutan baris subset latih yang diberikan, terlepas dari indeks aslinya.

- `hasil/mining/fold_<f>.json` memuat hitungan agregat dan parameter untuk fold ke-f.
- `lokal/mining/fold_<f>.csv` memuat pasangan ID internal, skor, label nonnetral, dan penanda audit tanpa isi teks. Simpan secara lokal. Kelas 0 mewakili negatif dan kelas 2 mewakili positif. Kolom `usulan_sulit` mengacu pada pasangan terkait, sedangkan `bobot_nonnetral` menunjukkan pengali akhir untuk ID bersangkutan.

Pengujian pada lima bagian latih memastikan setiap pasangan berasal dari tempat berbeda, label netral tetap berbobot 1,00 dan pengacakan urutan baris mempertahankan bobot per ID. Contoh sintetis menguji pengecualian pasangan yang terlalu mirip dan penolakan peran selain `train`.
