# Audit Kritis & Keterbatasan Penelitian (IndoBERT & BERTopic)

Dokumen ini merangkum hasil audit independen ([audit_kritis.py](audit_kritis.py), keluaran di `hasil/audit_kritis/`) sebagai bahan jujur untuk **Bab IV (Pembahasan)** dan **Bab V (Keterbatasan & Saran)** tanpa mengubah bobot model maupun menyentuh data uji akhir.

## 1. Ketimpangan Ukuran Tempat (*Domain / Place Skew*)

Dari `475` tempat pengembangan (`11.251` ulasan):
- Median jumlah ulasan hanya **`2` ulasan/tempat** (`P25 = 1`, `P75 = 10,5`, `P90 = 41,6`).
- **10% tempat terbesar (`41` tempat, `>50` ulasan) menyumbang `78,0%` (`8.509` ulasan)** dari total data.

Perbandingan performa berdasarkan ukuran UMKM ([per_ukuran_tempat.csv](hasil/audit_kritis/per_ukuran_tempat.csv)):

| Model | Kecil (1–10 ulasan, 356 tempat) | Sedang (11–50, 78 tempat) | Besar (>50, 41 tempat) | Akurasi Rata-rata per Tempat |
|---|---:|---:|---:|---:|
| `P0_raw` | `0,6219` | `0,6732` | `0,6542` | `94,89%` |
| `E7_f8_ord_lr3` | `0,6109` | `0,6931` | `0,6820` | `94,31%` |
| `B4_soft_over_reg` | `0,6251` | **`0,7324`** | `0,6926` | `94,79%` |
| **`Ens(B1+B4+B5)`** | **`0,6480`** | `0,7235` | **`0,6933`** | **`95,10%`** |

**Temuan:** **`Ens(B1+B4+B5)`** menjadi satu-satunya model yang meningkatkan performa di **seluruh ukuran tempat** (termasuk UMKM kecil `1–10` ulasan: `+0,0261` vs `P0_raw`) sekaligus memiliki *macro-average accuracy per tempat* tertinggi (`95,10%`).

## 2. Kalibrasi Suhu *Nested* 5-Fold

Hasil [kalibrasi_nested.csv](hasil/audit_kritis/kalibrasi_nested.csv):
- **`Ens(B1+B4+B5)`** sudah terkalibrasi sangat baik (`NLL 0,1540` → `0,1539`, suhu rata-rata `0,96`).
- **`E7_f8_ord_lr3`** sedikit *overconfident* (suhu optimal `1,13`, NLL membaik dari `0,1680` → **`0,1660`**).
- **`P0_raw`** dan **`B4_soft_over_reg`** praktis tidak membutuhkan perubahan suhu (`ΔNLL ≤ 0,0001`).

## 3. Stabilitas Lintas Tempat 5-Fold: `PCA + KMeans` vs `UMAP + HDBSCAN`

Hasil [umap_lintas_tempat.csv](hasil/audit_kritis/umap_lintas_tempat.csv):

| Fold | Jumlah Topik (`UMAP + HDBSCAN`) | Cakupan Latih | Cakupan Luar | `ARI` vs Full-Dev |
|---|---:|---:|---:|---:|
| Fold 1 | 23 | 76,8% | 76,7% | `0,6050` |
| Fold 2 | 22 | 71,5% | 72,1% | `0,5239` |
| Fold 3 | 16 | 80,8% | 76,4% | `0,2818` |
| Fold 4 | 22 | 73,7% | 78,3% | `0,7231` |
| **Fold 5** | **3** *(kolaps)* | 100,0% | 100,0% | **`0,0558`** |

- Rerata `ARI` lintas tempat **`UMAP + HDBSCAN`** hanya **`0,4379`** (sangat sensitif pada Fold 5).
- Sebagai pembanding, **`PCA + KMeans`** mencapai **`ARI = 0,8891`** dengan `gap_npmi = 0,0220`.
- **Kesimpulan teknis:** keputusan mempertahankan **`PCA + KMeans`** sebagai jalur utama yang stabil dan menempatkan **`UMAP + HDBSCAN`** sebagai jalur eksploratif paralel (sesuai Bab 3.5.4) **terbukti tepat secara empiris**.

## 4. Keterbatasan Lain yang Perlu Dicatat di Laporan

1. **Label proksi bintang (*label noise*):** bintang 1–2 / 3 / 4–5 tidak selalu sama dengan sentimen teks (`29` indikasi noise dari `234` kesalahan Netral `P0_raw`). Anotasi manual ≥2 penilai + *Cohen's Kappa* tetap direkomendasikan sebagai tahap konfirmasi akhir.
2. ***Selection optimism* & `gap_abs`:** banyak varian telah dibandingkan pada data pengembangan yang sama. Model tunggal paling *good fitting* adalah **`E7_f8_ord_lr3`** (`gap_abs = 0,0597`), sedangkan **`B4_soft_over_reg`** memiliki `gap_abs = 0,1245` sehingga paling tepat digunakan di dalam ensemble **`Ens(B1+B4+B5)`** (NLL terbaik `0,1540`, CI 95% `[+0,0110; +0,0699]`).
3. **Kamus aspek berbasis regex (`layanan_aspek.py`):** belum menangani sarkasme dan negasi jarak jauh (`1.568` ulasan / `13,9%` tidak terdeteksi aspek).
4. **Konfirmasi independen:** sesuai `KRITERIA.md` Bagian B, sebelum mengganti model produksi secara resmi diperlukan **1× pengujian konfirmasi** pada tempat baru yang terpisah.
