"""Diagnosis OOF model awal. Tidak memuat checkpoint, data uji atau status uji."""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import os
import re

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import normalize

from data_dev import INPUT, LAMA, HASIL, LOKAL, LABELS, bersihkan, kunci, perlu

PROB = [f"p_{k.lower()}" for k in LABELS]
KELAS = np.arange(3)
N_SAMPEL = 40

# Daftar pendek untuk prioritas pembacaan. Tidak dipakai untuk mengubah target.
PUJIAN = r"(?:enak|lezat|nikmat|mantap|mantab|suka|ramah|cepat|bersih|bagus|terbaik|puas|memuaskan|nyaman|rekomendasi|recommended|keren|hebat|luar biasa|juara|favorit)"
KELUHAN = r"(?:kecewa|mengecewakan|buruk|parah|jelek|jutek|ketus|kotor|kapok|menyesal|nyesel|jorok|menjijikkan|payah|basi|lambat|kasar|menunggu lama|lama banget|lama sekali|terlalu lama|sangat lama|sangat mahal|kemahalan|mahal banget)"
NEGASI = r"(?:tidak|tak|gak|ga|enggak|nggak|ngga|gk|tdk|kurang|bukan)"
KONTRAS = r"\b(?:namun|tapi|tp|tetapi|sayang(?:nya)?|cuma|hanya|lumayan|cukup|agak|standar|standart|biasa|sedang|b aja|so so|campur|walau(?:pun)?|meski(?:pun)?|kadang|sedikit|mungkin)\b"
IRONI = r"(?:🙃|😏|🤡|/s\b|\bsarkas(?:me)?\b)"
TERTAWA = r"\b(?:wkwk\w*|haha\w*|hehe\w*|hihi\w*)\b|😂|🤣|👏|!!!"
PII = re.compile(
    r"[\w.+%-]+@[\w.-]+\.[a-z]{2,}|@\S+|(?:https?://|www\.)\S+|"
    r"\b\w+\.(?:com|co\.id|id|net|org|me|link|ly|app)\S*|"
    r"(?:(?:\+|0|62)[\d\s()./-]{6,}\d)|\d(?:[\s\-./()]*\d){5,}|"
    r"\b(?:jl\.?|jalan|gang|gg\.?|alamat|whatsapp|telepon|nomor hp|wa|telp|instagram|ig)\s+[^,;\n]{1,90}|"
    r"\b(?:pak|bu|ibu|mbak|mas|bang|kak|bapak|teh|kang|atas nama|bernama|nama saya|nama saya adalah)\s+[^\W\d_]{3,}\b|"
    r"\b(?:di [\w-]+ depan caf[eé]\s+\S+|hcu \w+)\b",
    re.I,
)
SENSITIF = re.compile(r"\b(?:batuk|darah|tbc|catcalling|pelecehan|rawat inap|diagnosis|terapi)\b", re.I)


def tanda(teks: str, label: int) -> tuple[bool, bool, str]:
    """Indikasi manual untuk diperiksa. Tidak ada keputusan otomatis mengenai label."""
    t = kunci(teks)
    dibalik = rf"\b{NEGASI} (?:terlalu |begitu |begitu juga |begitu pun )?{PUJIAN}(?:nya)?\b"
    minus = bool(re.search(dibalik, t))
    sisa = re.sub(dibalik, " ", t)
    sisa = re.sub(rf"\b{NEGASI} {KELUHAN}(?:nya)?\b", " ", sisa)
    plus = bool(re.search(rf"\b{PUJIAN}(?:nya)?\b", sisa))
    minus = minus or bool(re.search(rf"\b{KELUHAN}(?:nya)?\b", sisa))
    campur = bool(re.search(KONTRAS, t))
    ironi = bool(re.search(IRONI, teks, re.I) or (
        plus and minus and re.search(TERTAWA, teks, re.I)))
    beda = not (campur or ironi) and (
        (label == 0 and minus and not plus) or (label == 2 and plus and not minus))
    petunjuk = []
    if plus:
        petunjuk.append("pujian")
    if minus:
        petunjuk.append("keluhan")
    if campur:
        petunjuk.append("pembatas atau kontras")
    if ironi:
        petunjuk.append("petunjuk ironi")
    return beda, ironi, ", ".join(petunjuk) or "periksa konteks"


def potongan(teks: str) -> str:
    """Beri awalan aman saat dibuka di Excel. Batasi kutipan di berkas lokal."""
    if SENSITIF.search(teks):
        return "Teks · [konteks sensitif disamarkan]"
    for nama in re.findall(r"\b(?:[Tt]eam|[Tt]im|[Cc]afe|[Tt]oko)\s+([A-Z]\w+)", teks):
        teks = re.sub(rf"\b{re.escape(nama)}\b", "[disamarkan]", teks, flags=re.I)
    s = " ".join(PII.sub("[disamarkan]", teks).split())
    s = re.sub(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]", "", s)
    return "Teks · " + s[:320] + ("…" if len(s) > 320 else "")


def baca(oof: Path, parquet: Path) -> pd.DataFrame:
    d = pd.read_csv(oof, usecols=["id_ulasan", "id_tempat", "y", "fold", "pred", *PROB])
    perlu(d.id_ulasan.is_unique and not d.isna().any().any(), "OOF hilang atau ganda")
    perlu(d.y.isin(KELAS).all() and d.pred.isin(KELAS).all(), "Kode kelas tidak sesuai")
    perlu(set(d.fold) == set(range(1, 6)) and d.groupby("id_tempat").fold.nunique().max() == 1,
          "Periksa pengelompokan lima fold luar")
    probs = d[PROB].to_numpy()
    perlu((probs >= 0).all() and np.allclose(probs.sum(1), 1., atol=1e-6)
          and np.array_equal(probs.argmax(1), d.pred), "Probabilitas OOF tidak sesuai")
    q = pq.read_table(parquet, columns=["id_ulasan", "teks_minimal"],
                      filters=[("id_ulasan", "in", d.id_ulasan.tolist())]).to_pandas()
    perlu(q.id_ulasan.is_unique and set(d.id_ulasan) == set(q.id_ulasan), "ID sumber berbeda")
    d = d.merge(q, on="id_ulasan", validate="one_to_one").sort_values("id_ulasan").reset_index(drop=True)
    d["teks"] = d.teks_minimal.map(bersihkan)
    d["norm"] = d.teks.map(kunci)
    perlu(d.norm.ne("").all(), "Ulasan kosong setelah dibersihkan")
    p = np.sort(d[PROB].to_numpy(), axis=1)
    d["margin"] = p[:, -1] - p[:, -2]
    return d


def lintas_fold(d: pd.DataFrame, salah: pd.DataFrame) -> pd.DataFrame:
    """Cari pasangan lintas fold tanpa memakai label atau statistik untuk fitting."""
    c = CountVectorizer(analyzer="char", ngram_range=(3, 3), binary=True, lowercase=False)
    x = normalize(c.fit_transform(d.norm).astype(np.float32))
    panjang = d.norm.str.len().to_numpy()
    fold = d.fold.to_numpy()
    ganda = d.groupby("norm").fold.nunique()
    baris = []
    for n in range(0, len(salah), 32):
        ix = salah.index[n:n+32].to_numpy()
        cos = (x[ix] @ x.T).toarray()
        for i, sim in zip(ix, cos, strict=True):
            cocok = ((fold != fold[i]) & (panjang >= 30) &
                     (np.minimum(panjang, panjang[i]) >= .85 * np.maximum(panjang, panjang[i])))
            sim[~cocok] = -1.
            duplikat = ganda.loc[d.at[i, "norm"]] > 1
            j = sim.argmax()
            mirip = (not duplikat and panjang[i] >= 30 and sim[j] >= .90)
            baris.append({"duplikat_eksak_lintas_fold": bool(duplikat),
                          "mirip_lintas_fold": bool(mirip),
                          "fold_mirip": int(fold[j]) if mirip else None,
                          "cosinus_mirip": float(sim[j]) if mirip else None})
    return pd.DataFrame(baris, index=salah.index)


def sampel(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """Alokasi per strata dan kuantil margin, dengan satu tempat bagi sinyal ironi."""
    perlu(len(x) >= n, "Jumlah kesalahan lebih kecil dari ukuran sampel")
    strata = x.groupby(["fold", "pred"], sort=True)
    target = strata.size() * n / len(x)
    jumlah = np.floor(target).astype(int)
    urut = (target-jumlah).sort_values(ascending=False, kind="stable")
    jumlah.loc[urut.index[:n-int(jumlah.sum())]] += 1
    potong = []
    for key, sub in strata:
        k = jumlah.loc[key]
        if k:
            idx = np.floor((np.arange(k)+.5) * len(sub) / k).astype(int)
            ordered = sub.sort_values(["margin", "id_ulasan"])
            ironi = np.flatnonzero(ordered.indikasi_sarkasme)
            if len(ironi) and not ordered.iloc[idx].indikasi_sarkasme.any():
                # Ganti satu titik terdekat agar kasus langka dapat diperiksa, tanpa
                # mengubah jumlah sampel tiap kombinasi fold dan prediksi.
                j = ironi[0]
                idx[np.abs(ordered.margin.to_numpy()[idx] - ordered.margin.iloc[j]).argmin()] = j
            potong.append(ordered.iloc[np.sort(idx)])
    out = pd.concat(potong).copy()
    perlu(out.id_ulasan.is_unique and len(out) == n, "Ukuran sampel tidak sesuai")
    return out


def simpan(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.8f",
              quoting=csv.QUOTE_NONNUMERIC)


def diagnosis(oof: Path, parquet: Path):
    publik, lokal = HASIL/"diagnostik", LOKAL/"diagnostik"
    publik.mkdir(exist_ok=True, parents=True)
    lokal.mkdir(exist_ok=True, parents=True)
    keluaran = lokal/"kesalahan_netral_40.csv"
    if keluaran.exists():
        lama = pd.read_csv(keluaran, keep_default_na=False, dtype=str)
        perlu(lama[["label_penelaah", "catatan_penelaah"]].eq("").all().all(),
              "Ada isian penelaah. Arsipkan hasil anotasi sebelum menjalankan ulang.")
    d = baca(oof, parquet)
    salah = d.loc[(d.y == 1) & (d.pred != 1)].copy()
    salah = salah.join(lintas_fold(d, salah))
    kolom = ["indikasi_label_noise", "indikasi_sarkasme", "petunjuk"]
    salah[kolom] = [tanda(r.teks, r.pred) for r in salah.itertuples()]
    ambil = sampel(salah, N_SAMPEL)
    flag = kolom[:2]+["duplikat_eksak_lintas_fold", "mirip_lintas_fold"]

    def hitung(x):
        return {"jumlah": len(x), "diprediksi_negatif": int((x.pred == 0).sum()),
                "diprediksi_positif": int((x.pred == 2).sum()), **{k: int(x[k].sum()) for k in flag}}

    ringkas = {"ulasan_oof": len(d), "netral": int((d.y == 1).sum()),
               "salah_netral": hitung(salah), "sampel": hitung(ambil)}
    (publik/"audit.json").write_text(json.dumps(ringkas, indent=2, ensure_ascii=False), encoding="utf-8")
    skor, matriks = [], []
    for fold, x in [("OOF", d), *[(str(f), v) for f, v in d.groupby("fold")]]:
        p, r, f1, support = precision_recall_fscore_support(
            x.y, x.pred, labels=KELAS, average=None, zero_division=0)
        cm = confusion_matrix(x.y, x.pred, labels=KELAS)
        for i, s in enumerate(LABELS):
            skor.append(dict(fold=fold, kelas=s, jumlah=int(support[i]),
                             presisi=p[i], recall=r[i], f1=f1[i]))
            matriks.append(dict(fold=fold, aktual=s, **{f"pred_{k.lower()}": cm[i,j]
                                                       for j,k in enumerate(LABELS)}))
    simpan(pd.DataFrame(skor), publik/"per_kelas.csv")
    simpan(pd.DataFrame(matriks), publik/"matriks.csv")
    ambil["kasus"] = [f"N{i:02}" for i in range(1, len(ambil)+1)]
    ambil["cuplikan"] = ambil.teks.map(potongan)
    ambil["prediksi"] = ambil.pred.map(dict(enumerate(LABELS)))
    ambil["aktual"] = "Netral"
    for k in flag:
        ambil[k] = ambil[k].map({True: "ya", False: "tidak terdeteksi"})
    ambil["label_penelaah"] = ""
    ambil["catatan_penelaah"] = ""
    cols = ["kasus","fold","aktual","prediksi",*PROB,"margin",*flag,"fold_mirip",
            "cosinus_mirip","petunjuk","cuplikan","label_penelaah","catatan_penelaah"]
    # Kolom teks bebas selalu berawalan tetap. Identitas tempat dan ID ulasan tidak diekspor.
    simpan(ambil[cols], keluaran)
    print(json.dumps(ringkas, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", type=Path, default=LAMA/"oof.csv")
    ap.add_argument("--data", type=Path, default=INPUT)
    args = ap.parse_args()
    diagnosis(args.oof, args.data)
