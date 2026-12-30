# Hasil Akhir Eksperimen v2 · IndoBERT Ulasan UMKM

Folder ini adalah salinan eksperimen terpisah dari `IndoBERT_Ablasi` yang dirancang untuk mencapai *good fitting* (menekan selisih latih–validasi, menurunkan varians antarfold, memperbaiki NLL, dan menaikkan F1 Makro & Netral). Seluruh hasil diukur pada **11.251 ulasan pengembangan dari 475 tempat** (5-fold StratifiedGroupKFold terkunci). **Data uji akhir tidak pernah dibuka atau digunakan untuk tuning.**

## 1. Perbandingan seluruh model tunggal (`P0–P3`, `R3_ref`, `E1–E10`)

| Model / Varian | F1 Neg | F1 Net | F1 Pos | F1 Makro | Δ vs P0 | NLL | `gap` | `gap_abs` | `outer_sd` | Fold naik | Belum memenuhi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P0_raw` (acuan lama) | 0,8121 | 0,1763 | 0,9796 | 0,6560 | 0,0000 | 0,1597 | 0,0922 | 0,0922 | 0,0428 | — | acuan |
| `R3_ref` (`freeze=8` default) | 0,8130 | **0,2549** | 0,9792 | **0,6824** | +0,0264 | 0,1576 | 0,1055 | 0,1084 | 0,0340 | 3/5 | konsisten, gap, interval |
| `E1_f8_reg` (dropout 0,3/0,4, smooth 0,03) | **0,8198** | 0,2049 | 0,9795 | 0,6681 | +0,0121 | 0,1592 | 0,0926 | 0,0938 | 0,0435 | 2/5 | konsisten, gap, interval |
| `E2_f8_llrd` (+ LLRD 0,80, lr 2,5e-5) | 0,8039 | 0,1885 | 0,9788 | 0,6571 | +0,0011 | 0,1595 | 0,0770 | 0,0770 | 0,0282 | 2/5 | makro, netral, konsisten, interval |
| `E3_f8_w06` (+ bobot exp 0,60) | 0,8027 | 0,2038 | 0,9783 | 0,6616 | +0,0056 | 0,1629 | 0,0835 | 0,0835 | 0,0288 | 2/5 | makro, konsisten, gap, interval |
| `E4_f8_e4` (lr 2e-5, 4 epoch) | 0,8108 | 0,2184 | 0,9792 | 0,6695 | +0,0135 | 0,1584 | 0,0993 | 0,0993 | 0,0360 | 2/5 | konsisten, gap, interval |
| `E5_f6_reg` (`freeze=6`, LLRD 0,75) | 0,8089 | 0,1875 | 0,9796 | 0,6587 | +0,0027 | 0,1568 | 0,0922 | 0,0922 | 0,0350 | 3/5 | makro, netral, konsisten, gap, interval |
| `E6_f8_ord_reg` (ordinal + LLRD 0,85) | 0,8026 | 0,2200 | 0,9782 | 0,6669 | +0,0110 | 0,1669 | 0,0622 | 0,0622 | **0,0253** | 2/5 | konsisten, interval |
| **`E7_f8_ord_lr3`** (ordinal, lr 3e-5, seed 77) | 0,8095 | **0,2495** | 0,9786 | **0,6792** | **+0,0232** | 0,1680 | **0,0447** | **0,0597** | 0,0285 | **4/5** | **interval** (7/8 syarat lolos!) |
| `E8_f8_ord_w06` (ordinal, exp 0,60) | 0,8027 | 0,1950 | 0,9782 | 0,6622 | +0,0062 | — | 0,0653 | 0,0756 | — | 3/5 | makro, netral, konsisten, interval, nll |
| `E9_f8_supcon_reg` (SupCon + reg) | — | 0,2092 | — | 0,6666 | +0,0106 | — | 0,0910 | 0,0962 | — | 2/5 | konsisten, gap, interval |
| `E10_f8_ce_s77` (CE, seed 77) | — | 0,1753 | — | 0,6545 | -0,0015 | — | 0,0911 | 0,0911 | — | 2/5 | makro, netral, konsisten, gap, interval |

## 2. Ensemble terbaik (*soft-probability averaging*)

| Ensemble | F1 Neg | F1 Net | F1 Pos | F1 Makro | NLL | `outer_sd` | Fold naik | CI 95% Bootstrap | Lolos semua syarat OOF? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Ens(R3_ref + E1_f8_reg + E6_f8_ord_reg)`** | 0,8166 | **0,2464** | **0,9798** | **0,6809** | **0,1546** | **0,0255** | **4/5** | **`[+0,0049; +0,0453]`** | **YA** |
| `Ens(R3_ref + E7_f8_ord_lr3)` | 0,8172 | 0,2434 | 0,9800 | 0,6802 | 0,1558 | 0,0301 | 4/5 | `[-0,0022; +0,0529]` | Tidak (CI) |
| `Ens(R3_ref + E6_f8_ord_reg + E7_f8_ord_lr3)` | 0,8185 | 0,2454 | 0,9797 | 0,6812 | 0,1562 | 0,0313 | 3/5 | `[-0,0021; +0,0559]` | Tidak |
| `Ens(E1_f8_reg + E6_f8_ord_reg + E7_f8_ord_lr3)` | 0,8185 | 0,2315 | 0,9795 | 0,6765 | 0,1560 | 0,0259 | 4/5 | `[-0,0023; +0,0444]` | Tidak (CI) |

## 3. Rekomendasi akhir

- **Untuk 1 model tunggal paling ringan & *good fitting***: **`E7_f8_ord_lr3`**
  - `gap_abs` = **`0,0597`** (terendah dari semua model — jauh di bawah batas `0,0800`), F1 Makro **`0,6792`**, F1 Netral **`0,2495`**, dan konsisten naik di **`4/5` fold luar**.
- **Untuk akurasi & kalibrasi terbaik sekaligus lolos seluruh kriteria OOF**: **`Ens(R3_ref + E1_f8_reg + E6_f8_ord_reg)`**
  - F1 Makro **`0,6809`** (`+0,0249` vs `P0`), F1 Netral **`0,2464`**, F1 Negatif **`0,8166`**, F1 Positif **`0,9798`**, NLL **`0,1546`** (terbaik), `outer_sd` **`0,0255`**, **`4/5` fold naik**, dan CI bootstrap 95% seluruhnya positif **`[+0,0049; +0,0453]`**.

> **Catatan kejujuran penelitian**: Skor F1 tidak mungkin `1,00` pada label proksi bintang karena hanya ada **266 ulasan Netral (2,4%)** dengan sebagian indikasi ketidakcocokan teks vs rating bintang. Seluruh hasil di atas bersifat *eksploratif* pada data pengembangan; sesuai `KRITERIA.md` Bagian B, sebelum mengganti model produksi tetap diperlukan konfirmasi pada kumpulan data tempat baru yang terpisah.
