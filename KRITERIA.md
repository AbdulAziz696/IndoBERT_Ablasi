# Aturan evaluasi dan penggantian model

Angka berikut adalah usulan operasional untuk eksperimen ini. Ambang ditentukan setelah diagnostik P0–P3 tersedia, saat pelatihan pembanding baru mulai berjalan. Karena data pengembangan telah dipakai untuk eksplorasi berulang, seluruh hasil pada data ini berstatus eksploratif.

## A. Penyaringan kandidat pada pengembangan

Pembanding langsung P0 memakai 11.251 ulasan luar yang sama. Semua kondisi berikut harus terpenuhi sekaligus.

1. F1 makro gabungan melampaui P0 sedikitnya 0,0100 dan F1 netral mencapai 0,2000. Peningkatan harus tampak pada sedikitnya empat dari lima fold luar.
2. F1 negatif dan F1 positif gabungan masing-masing boleh turun paling banyak 0,0100 dari P0. Aturan ini membatasi kerugian pada dua kelas lain.
3. Rerata nilai absolut selisih F1 latih dan validasi paling tinggi 0,0800. Rerata selisih bertanda dilaporkan terpisah supaya arah perbedaannya tetap terlihat.
4. Batas bawah interval persentil 95% selisih F1 makro terhadap P0 harus positif pada bootstrap berpasangan 2.000 kali per tempat. Pengambilan ulang mengikuti 475 kelompok tempat dengan seed 42. Ini merupakan pemeriksaan kestabilan deskriptif untuk prediksi tetap. Prosedur ini tidak memperhitungkan pelatihan ulang atau koreksi pengujian banyak kandidat.
5. Nilai NLL gabungan tidak boleh lebih besar dari P0 ditambah 0,0100. Skor sesudah pergeseran logit untuk kepentingan keputusan belum tentu terkalibrasi. Periksa NLL dan reliabilitasnya sebelum menggunakan skor sebagai probabilitas.

Pilih satu kandidat yang memenuhi syarat berdasarkan F1 makro OOF tertinggi, lalu F1 netral lebih tinggi dan NLL lebih rendah bila seri. Seluruh penyaringan memakai prediksi otomatis lengkap sebelum penandaan untuk tinjauan manusia.

## B. Konfirmasi independen sebelum penggantian

Nilai 0,6462 adalah F1 makro uji historis. Kelompok dan prosedur estimasinya berbeda dari OOF. Melebihi angka itu di data pengembangan saja tidak memenuhi persyaratan penggantian.

Bekukan satu konfigurasi, kalibrasi dan aturan keputusan. Bandingkan kandidat dengan model terdahulu pada kumpulan baru dari tempat yang tidak ikut pengembangan, dengan definisi label dan unit evaluasi sama. Prasyarat yang diusulkan mencakup F1 makro calon minimal 0,6562, peningkatan minimal 0,0100 terhadap pembanding pada sampel yang sama, batas bawah bootstrap berpasangan positif, peningkatan F1 netral, dan penurunan kedua kelas lain maksimal 0,0100 per kelas. Catat hasil anotasi sentimen teks oleh penilai manusia secara terpisah dari proksi rating.

Belum ada data konfirmasi baru dalam eksperimen ini. Tidak ada jalur dalam kode untuk melatih, menguji, atau mengganti model produksi berdasarkan data uji historis. Keputusan saat ini tetap mempertahankan model dan berkas terdahulu.
