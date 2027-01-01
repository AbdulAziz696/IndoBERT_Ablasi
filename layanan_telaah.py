"""Bandingkan dua penilaian buta atas sampel privat tanpa mengunggah teks."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from data_dev import LOKAL, perlu


def bandingkan(folder: Path) -> tuple[pd.DataFrame, list[int]]:
    berkas = folder/"kunci.jsonl"
    jejak = hashlib.sha256(berkas.read_text(encoding="utf8").encode()).hexdigest()[:12]
    perlu(folder.name == jejak, "Kunci sampel berubah atau tidak sesuai direktori.")
    dasar = pd.read_json(berkas,lines=True)[["nomor","aspek"]]
    perlu(dasar.nomor.is_unique, "Nomor sampel berulang.")
    gabung = dasar
    for orang in ("A","B"):
        v = pd.read_csv(folder/f"penilai_{orang}.csv",usecols=["nomor","aspek","disebut","masalah"])
        perlu(len(v) == len(dasar) and v.nomor.is_unique, f"Jumlah atau nomor salah pada penilai {orang}.")
        perlu(v[["disebut","masalah"]].isin([0,1]).all().all(),
              f"Penilaian {orang} belum lengkap. Isi setiap keputusan dengan 0 atau 1.")
        perlu(v.masalah.le(v.disebut).all(), "Masalah memerlukan penyebutan aspek.")
        v = v.rename(columns={k:f"{k}_{orang}" for k in ("disebut","masalah")})
        gabung = gabung.merge(v,on=["nomor","aspek"],validate="1:1")
        perlu(len(gabung) == len(dasar), "Pasangan nomor dan aspek berubah.")
    hasil = []
    beda = set()
    for target in ("disebut","masalah"):
        a,b = gabung[f"{target}_A"],gabung[f"{target}_B"]
        sepakat = a.eq(b)
        beda.update(gabung.loc[~sepakat,"nomor"].tolist())
        p = sepakat.mean()
        peluang = a.mean()*b.mean()+(1-a.mean())*(1-b.mean())
        hasil.append(dict(keputusan=target, n=len(a), sepakat=int(sepakat.sum()),
                          proporsi=p, kappa=(p-peluang)/(1-peluang) if peluang < 1 else None))
    return pd.DataFrame(hasil),sorted(beda)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampel",help="Kode 12 karakter yang dicetak oleh layanan.py")
    kode = parser.parse_args().sampel
    if len(kode) != 12 or set(kode)-set("abcdef0123456789"):
        parser.error("Kode sampel tidak valid.")
    try:
        nilai, konflik = bandingkan(LOKAL/"layanan"/kode)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print("Kesepakatan pada sampel berstrata. Kappa tidak terdefinisi bila peluang sepakat satu.")
    print(nilai.to_string(index=False,na_rep="—",float_format=lambda p:f"{p:.4f}"))
    print("Nomor yang perlu dibahas",konflik)
