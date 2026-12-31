"""Persiapan data proyek, penghapusan sinyal bintang dan pemisahan berdasarkan tempat."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INPUT = DATA / "umkm_reviews_clean.parquet"
OOF_REF = DATA / "oof.csv"
PARTISI_REF = DATA / "partisi.csv"
LOKAL = ROOT / "lokal"
LAMA = LOKAL / "cv_lama"
HASIL = ROOT / "hasil"
LABELS = ("Negatif", "Netral", "Positif")
NILAI = r"(?:[1-5](?:[.,]0)?|satu|dua|tiga|empat|lima)"
BINTANG = re.compile(
    rf"\b(?:rating|bintang|stars?|rate|skor|nilai)\s*(?:nya|-)?\s*[:=]?\s*{NILAI}\b"
    rf"|\b{NILAI}\s*(?:bintang|stars?)\b|\b{NILAI}\s*/\s*5\b|[⭐★🌟☆]+",
    flags=re.IGNORECASE,
)
URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")


def bersihkan(teks: str) -> str:
    """Teks untuk tokenizer. Negasi dan tanda baca tetap ada. Hilangkan angka bintang."""
    t = unicodedata.normalize("NFKC", teks)
    t = URL.sub(" ", t)
    t = BINTANG.sub(" ", t)
    return " ".join(t.split())


def kunci(teks: str) -> str:
    return re.sub(r"[\W_]+", " ", teks.casefold()).strip()


def perlu(syarat: bool, pesan: str):
    if not syarat:
        raise ValueError(pesan)


def muat(tokenizer=None):
    """Daftar izin hanya berisi ID OOF. Jangan membuka prediksi atau label uji akhir."""
    ids = pd.read_csv(OOF_REF, usecols=["id_ulasan"]).id_ulasan
    perlu(ids.is_unique and len(ids) == 11251, "Daftar pengembangan berbeda dari protokol")
    fields = ["id_ulasan", "id_tempat", "rating_bintang", "teks_minimal"]
    d = pq.read_table(INPUT, columns=fields, filters=[("id_ulasan","in",ids.tolist())]).to_pandas()
    cols = [f"fold_{f}" for f in range(1,6)]
    manifest = ds.dataset(str(PARTISI_REF), format="csv").to_table(
        filter=ds.field("id_ulasan").isin(ids.tolist()),
        columns=["id_ulasan","id_tempat","y"]+cols).to_pandas()
    d = d.merge(manifest, on=["id_ulasan", "id_tempat"], validate="1:1")
    perlu(len(d) == len(ids) and set(d.id_ulasan) == set(ids), "ID data tidak cocok")
    perlu(d.rating_bintang.map({1:0,2:0,3:1,4:2,5:2}).eq(d.y).all(), "Label berubah")
    d["teks"] = d.teks_minimal.fillna("").map(bersihkan)
    d["norm"] = d.teks.map(kunci)
    perlu(d.norm.ne("").all() and d.norm.is_unique, "Periksa deduplikasi sebelum split")
    if tokenizer is not None:
        encoded = tokenizer(d.teks.tolist(), truncation=True, max_length=160, padding=False,
                            return_attention_mask=False, return_token_type_ids=False)
        d["tokens"] = [tuple(t) for t in encoded["input_ids"]]
        perlu(d.tokens.is_unique, "Token duplikat sesudah pemotongan")
    perlu(d[cols].isin(["train","val","outer"]).all().all(), "Ada peran di luar pengembangan")
    perlu(d[cols].eq("outer").sum(axis=1).eq(1).all(), "Keanggotaan OOF tidak tunggal")
    perlu(d.groupby("id_tempat")[cols].nunique().eq(1).all().all(), "Tempat melintasi peran")
    for c in cols:
        perlu(pd.crosstab(d[c],d.y).shape == (3,3) and pd.crosstab(d[c],d.y).gt(0).all().all(),
              f"Kelas hilang di {c}")
    return d.drop(columns=["teks_minimal","rating_bintang"])


def bagian(df, fold):
    return {role: np.flatnonzero(df[f"fold_{fold}"].eq(role).to_numpy())
            for role in ("train", "val", "outer")}


