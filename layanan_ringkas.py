"""Baca agregat publik tanpa mengakses ulasan, model, atau pustaka pelatihan."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from layanan_aspek import ACUAN, KAMUS

HITUNG = ("n", "tempat", "b12", "b3", "b45", "negatif", "netral", "positif")


def cek(syarat, pesan="Agregat layanan tidak konsisten."):
    if not syarat:
        raise ValueError(pesan)


def validasi(d: dict, referensi: list[dict]) -> None:
    """Pembilang lokal berbobot ulasan, termasuk topik yang ditolak."""
    cek(d["versi"] == 1 and d["model"] == "IndoBERT P0" and d["acuan"] == ACUAN)
    a, t, f, audit, total = d["aspek"], d["topik"], d["fold"], d["audit"], d["total"]
    cek(len(a) == len(KAMUS) and {x["kode"] for x in a} == set(KAMUS))
    cek(len(t) == len(referensi) == len({x["nama"] for x in t}))
    for x, ref in zip(t, referensi):
        cek(x["nama"] == ref["nama"] and x["id"] == int(ref["topik"])
            and [x[k] for k in HITUNG[:5]] == [int(ref[k]) for k in ("n","tempat","negatif","netral","positif")],
            "Topik berubah. Jalankan ulang layanan.py.")
    for x in [total, *t, *a]:
        cek(all(type(x[k]) is int and 0 <= x[k] <= x["n"] <= total["n"] for k in HITUNG))
        cek(x["n"] == x["negatif"] + x["netral"] + x["positif"] == x["b12"] + x["b3"] + x["b45"])
        cek(x["tempat"] <= total["tempat"])
    for k in HITUNG:
        if k != "tempat":
            cek(sum(x[k] for x in t) == total[k])
    cek(audit["n_awal"] - audit["duplikat"] - audit["kosong"] == total["n"])
    cek(audit["perlu_tinjauan"] == sum(x["n"] for x in t if x["id"] == -1))
    cek(0 <= d["multi"] <= d["tercakup"] <= total["n"])
    cek(audit["tanpa_aspek"] == total["n"] - d["tercakup"])
    cek(0 <= audit["prediksi_berbeda"] <= total["n"])
    cek(d["tercakup"] + d["multi"] <= sum(x["n"] for x in a) <= d["tercakup"] + (len(a)-1)*d["multi"])
    cek(len(f) == 5 and {x["fold"] for x in f} == set(range(1, 6)))
    for x in f:
        cek(0 < x["tempat"] <= x["n"])
        cek(0 <= x["selaras_unik"] <= x["sinyal_unik"] <= x["tercakup"] <= x["n"])
    populasi = {**total, **audit, "tercakup": d["tercakup"]}
    for k in ("n", "tempat", "tercakup", "sinyal_unik", "selaras_unik"):
        cek(sum(x[k] for x in f) == populasi[k])
    cek(len(d["silang"]) == len(a)*len(t))
    batas = {x["nama"]: x["n"] for x in t}
    for x in a:
        kamus = KAMUS[x["kode"]]
        cek((x["nama"],x["aksi"],x["ukur"]) == (kamus.nama,kamus.aksi,kamus.ukur))
        cek(0 <= x["selaras"] <= min(x["sinyal"],x["b12"],x["negatif"]) and x["sinyal"] <= x["n"])
        cek(0 <= x["apresiasi"] <= x["n"] <= d["tercakup"])
        baris = [v for v in d["silang"] if v["kode"] == x["kode"]]
        cek(len(baris) == len(t) and {v["topik"] for v in baris} == set(batas))
        cek(all(0 <= v["sinyal"] <= v["n"] <= batas[v["topik"]] for v in baris))
        cek(all(sum(v[k] for v in baris) == x[k] for k in ("n","sinyal")))


def baca(folder: Path) -> dict:
    try:
        d = json.loads((folder/"ringkasan.json").read_text(encoding="utf8"))
        with (folder.parent/"bertopic"/"topik.csv").open(encoding="utf-8-sig",newline="") as fp:
            validasi(d, list(csv.DictReader(fp)))
        return d
    except (KeyError, TypeError, IndexError, csv.Error) as e:
        raise ValueError("Periksa struktur agregat layanan.") from e


def baca_excel(folder: Path) -> bytes | None:
    """Jangan tawarkan berkas lama bila agregat atau isi workbook berubah."""
    root = folder.parent.parent/"outputs"/"layanan_iso"
    try:
        jejak = json.loads((root/"sidik.json").read_text(encoding="utf8"))
        buku = (root/"Layanan_UMKM.xlsx").read_bytes()
        for kode, isi in (("ringkasan",(folder/"ringkasan.json").read_bytes()),("excel",buku)):
            if hashlib.sha256(isi).hexdigest() != jejak[kode]:
                return None
        return buku
    except (OSError, ValueError, TypeError, KeyError):
        return None
