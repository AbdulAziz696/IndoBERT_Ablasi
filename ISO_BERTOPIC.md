# Mutu dan risiko BERTopic untuk ulasan UMKM

**Tujuan penggunaan.** BERTopic membantu peneliti menemukan tema yang berulang dalam ulasan dan memeriksa apakah tema itu juga muncul di tempat lain. Topik menunjukkan apa yang dibicarakan. Sentimen menunjukkan sikap yang disampaikan. Keluhan tentang harga dan pujian terhadap harga dapat masuk ke topik yang sama.

Dokumen ini memetakan rancangan proyek ke ruang lingkup yang dipublikasikan ISO. Tautan pada tabel mengarah ke halaman resmi setiap edisi. Pemetaan terbatas pada ringkasan publik. Penilaian kesesuaian terhadap seluruh persyaratan standar dan sertifikasi berada di luar cakupan eksperimen ini. Tim proyek menentukan sendiri metrik, ambang, serta tindakan korektif sesuai tujuan analisis.

## Pemetaan standar ke pekerjaan penelitian

| Acuan dan ruang lingkup | Penerapan pada ulasan UMKM | Bukti yang perlu diperiksa |
|---|---|---|
| [ISO/IEC 5259-2:2024](https://www.iso.org/standard/81860.html) mencakup pengukuran mutu data untuk analitik dan pembelajaran mesin, termasuk teks tak terstruktur. | Periksa kelengkapan teks, keunikan ulasan setelah normalisasi, kesesuaian ID dan keterwakilan tempat. Bedakan teks kosong dari teks yang sah tetapi tidak mendapat topik. | Cocokkan jumlah ulasan dan tempat sebelum pemodelan dengan manifest pengembangan. Catat jumlah serta alasan pengeluaran baris bila ada penyaringan tambahan. |
| [ISO/IEC 5259-3:2024](https://www.iso.org/standard/81092.html) membahas pengelolaan mutu data sepanjang siklus hidupnya. | Tetapkan penanggung jawab sumber data, pemodelan, dan telaah hasil. Catat perubahan pembersihan teks, versi model bahasa, konfigurasi, dan pembagian data. | Periksa riwayat versi, dependensi, konfigurasi terpilih dan catatan keputusan. Perubahan korpus atau aturan pembersihan memerlukan evaluasi ulang. |
| [ISO/IEC 5259-4:2024](https://www.iso.org/standard/81093.html) menyediakan kerangka proses mutu data yang juga mencakup pembelajaran tanpa pengawasan. | Pisahkan tempat antara pelatihan, validasi internal, dan evaluasi luar. Pelajari transformasi yang bergantung pada korpus hanya dari bagian latih untuk setiap kandidat. | Periksa keanggotaan tempat, cakupan kelima fold luar, serta sumber data yang dipakai untuk memilih konfigurasi. Tolak pengukuran jika tempat yang sama muncul dalam dua peran pada satu iterasi. |
| [ISO/IEC 25059:2023](https://www.iso.org/standard/80655.html) menyediakan model mutu sistem AI untuk merumuskan dan mengevaluasi kebutuhan kualitas. | Nilai kegunaan tema melalui koherensi pada tempat di luar pelatihan, keragaman istilah, cakupan ulasan dan kestabilan pengelompokan. Lengkapi ukuran otomatis dengan telaah makna oleh manusia. | Periksa hasil per fold beserta kata kunci dan ukuran topik. Pastikan ringkasan mudah dipahami serta tidak menyembunyikan ulasan yang tidak terpetakan. |
| [ISO/IEC 23894:2023](https://www.iso.org/standard/77304.html) memandu pengelolaan risiko AI sesuai konteks penggunaan. | Identifikasi risiko pengungkapan identitas, dominasi tempat bervolume tinggi, tema minoritas yang terlewat dan penafsiran keliru atas kelompok teks. | Tinjau keluaran sebelum dibagikan. Catat masalah, dampak, penanggung jawab, tindakan dan hasil pemeriksaan ulang. |

## Pemeriksaan generalisasi

1. **Tetapkan populasi.** Fungsi `muat()` dalam [data_dev.py](data_dev.py) menggunakan daftar izin 11.251 ulasan pengembangan dari 475 tempat. Setiap ulasan memiliki satu peran evaluasi luar di antara lima fold. Kelompok uji akhir klasifikasi sentimen tetap terpisah. Distribusi bintang dapat membantu mendeskripsikan kelompok, tetapi rating tidak menyediakan label kebenaran untuk topik.
2. **Pisahkan pemilihan dan pengukuran.** Gunakan validasi internal untuk memilih kandidat. Representasi teks dari penyandi multibahasa yang bobotnya tetap dapat dihitung lebih dahulu per ulasan. Reduksi dimensi, pengelompokan, pemilihan kosakata dan pembobotan istilah yang belajar dari korpus harus mengikuti batas bagian latih. Evaluasi luar mengukur hasil prosedur pemilihan tersebut.
3. **Tafsirkan metrik secara bersama.** NPMI mengukur asosiasi kata kunci berdasarkan kemunculan bersama dalam dokumen. Pasangan langka lebih mudah kehilangan dukungan pada sampel kecil. Periksa selisih antarbagian bersama ukuran sampel dan dukungan pasangan kata. Selisih kecil juga dapat muncul ketika kedua skor sama-sama rendah.
4. **Periksa kegunaan kelompok.** Keragaman istilah tinggi belum menjamin tema bermakna. Cakupan tinggi dapat timbul karena banyak ulasan masuk ke satu kelompok besar. Saat menilai stabilitas antarhasil pelatihan, gunakan kesamaan isi atau keanggotaan yang tidak bergantung pada nomor topik. Nomor topik hanya bermakna dalam model yang menghasilkannya.
5. **Batasi kesimpulan.** Laporkan variasi hasil antarfold dan semua temuan yang tidak memenuhi kriteria internal. Model yang kemudian dilatih pada seluruh data pengembangan menghasilkan peta deskriptif. Untuk mengonfirmasi kinerja versi tersebut, bekukan konfigurasinya dan gunakan ulasan dari tempat atau periode baru. Metrik F1 IndoBERT mengukur tugas sentimen secara terpisah.

## Pengendalian risiko sebelum penggunaan

| Risiko | Pemeriksaan dan tindakan yang disarankan |
|---|---|
| Topik hanya mengenali nama satu usaha atau lokasi | Periksa konsentrasi ulasan per tempat dan daftar istilah teratas. Jika suatu kelompok didominasi satu tempat, beri catatan keterbatasan dan hindari generalisasi ke seluruh UMKM. |
| Keluhan jarang atau bahasa informal tersisih | Tinjau sampel dari topik kecil dan ulasan yang tidak mendapat topik. Periksa pula kelompok rating yang jarang muncul. Laporkan penyebut cakupan secara eksplisit. |
| Tema terdengar masuk akal tetapi bercampur | Minta dua penelaah membaca sampel tersamarkan secara independen, memberi nama tema dan menandai ulasan yang menyimpang. Dokumentasikan perbedaan penilaian sebelum menetapkan label publik. |
| Identitas pelanggan atau usaha muncul pada hasil | Simpan artefak per ulasan dan model yang berpotensi memuat teks di `lokal/bertopic/`. Tinjau kata kunci pada `hasil/bertopic/` sebelum membagikannya. Hapus atau samarkan kontak dan pengenal yang masih muncul. |
| Bahasa atau pola ulasan berubah | Bandingkan cakupan, komposisi tema dan sampel istilah pada periode berikutnya. Jika terjadi perubahan substansial, periksa penyebabnya dan ulangi evaluasi sebelum mengganti model. |

**Keputusan penggunaan.** Gunakan topik sebagai petunjuk eksplorasi bagi peneliti. Tunda keputusan yang memengaruhi peringkat atau perlakuan terhadap suatu UMKM sampai ada verifikasi manusia, bukti representativitas dan pengujian independen yang sesuai. Daftar pemeriksaan ini membedakan kontrol teknis dari pekerjaan penelaah yang masih memerlukan bukti pelaksanaan.
