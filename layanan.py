"""Analisis layanan deskriptif. Tidak melatih, memilih atau mengubah model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_dev import HASIL, LOKAL, OOF_REF, perlu
from layanan_aspek import ACUAN, KAMUS, deteksi
from layanan_ringkas import validasi
from topik_data import PRIVAT, PUBLIK, baca as baca_topik
from topik_prediksi import keputusan

KUNCI = ["id_ulasan", "id_tempat", "y"]
TUJUAN = HASIL / "layanan"


def periksa_prediksi(p: pd.DataFrame) -> None:
    q = p[["p_negatif","p_netral","p_positif"]].to_numpy()
    perlu(p.id_ulasan.is_unique and not p.isna().any().any(), "ID ganda atau prediksi kosong")
    perlu(np.isfinite(q).all() and ((0 <= q) & (q <= 1)).all()
          and np.allclose(q.sum(axis=1), 1, atol=1e-6, rtol=0)
          and np.array_equal(q.argmax(axis=1), p.pred), "Prediksi P0 tidak konsisten")
    perlu(set(p.fold) == set(range(1,6)) and p.groupby("id_tempat").fold.nunique().eq(1).all(),
          "Tempat melintasi fold sentimen")


def sumber():
    # baca_topik membatasi data ke daftar izin pengembangan dan memeriksa
    # sidik korpus, revisi encoder, deduplikasi dan embedding yang telah disimpan.
    d, x, meta = baca_topik()
    p = pd.read_csv(OOF_REF)
    periksa_prediksi(p)
    perlu(len(p) == meta["n_awal"] and len(d) == meta["n"], "Cakupan OOF berubah")
    top = pd.read_csv(PUBLIK/"topik.csv", keep_default_na=False)
    pem = pd.read_csv(PRIVAT/"pemetaan.csv")
    luar = pd.read_csv(PRIVAT/"luar.csv", usecols=KUNCI+["fold"])
    perlu(len(d) == len(pem) == len(luar) and pem.id_ulasan.is_unique and luar.id_ulasan.is_unique,
          "ID topik tidak unik atau jumlahnya berbeda")
    d = d.merge(p,on=KUNCI,validate="1:1").merge(luar,on=KUNCI+["fold"],validate="1:1")
    d = d.merge(pem,on=KUNCI,validate="1:1")
    perlu(len(d) == meta["n"], "Ketidakcocokan pada ID, tempat, bintang atau fold")
    for i in range(1,6):
        perlu(d.fold.eq(i).eq(d[f"fold_{i}"].eq("outer")).all(), "Sentimen bukan dari fold luar")
    # Embedding dalam urutan ID yang dipakai topik_data.masukan().
    d = d.sort_values("id_ulasan").reset_index(drop=True)
    with np.load(PRIVAT/"proyeksi.npz",allow_pickle=False) as model:
        ids, skor, batas = keputusan(x,model)
    perlu(np.array_equal(ids,d.topik) and np.allclose(skor,d.kosinus,atol=1e-5)
          and np.allclose(batas,d.ambang,atol=1e-5), "Peta topik tidak sesuai proyeksi")
    perlu(top.topik.is_unique and top.nama.is_unique and set(d.topik).issubset(set(top.topik)),
          "Nama atau kode topik tidak konsisten")
    return d, top, meta


def statistik(d):
    return dict(n=len(d), tempat=int(d.id_tempat.nunique()),
                b12=int(d.y.eq(0).sum()), b3=int(d.y.eq(1).sum()), b45=int(d.y.eq(2).sum()),
                negatif=int(d.pred.eq(0).sum()), netral=int(d.pred.eq(1).sum()), positif=int(d.pred.eq(2).sum()))


def ringkas(d, top, meta):
    # Deteksi aspek hanya menerima dokumen, tanpa akses ke sentimen dan bintang.
    temuan = d.dok.map(deteksi)
    ada_sinyal = temuan.map(lambda z: any(a for a,_ in z.values()))
    dukung = d.y.eq(0) & d.pred.eq(0)
    baris = pd.DataFrame(dict(fold=d.fold, tempat=d.id_tempat, jumlah=temuan.map(len),
                             sinyal=ada_sinyal, selaras=ada_sinyal & dukung))
    fold = [dict(fold=int(i), n=len(b), tempat=int(b.tempat.nunique()), tercakup=int(b.jumlah.gt(0).sum()),
                 sinyal_unik=int(b.sinyal.sum()),selaras_unik=int(b.selaras.sum()))
            for i,b in baris.groupby("fold")]
    audit = {k: int(meta[k]) for k in ("n_awal","kosong","duplikat")}
    audit.update(perlu_tinjauan=int(d.topik.eq(-1).sum()), sinyal_unik=int(ada_sinyal.sum()),
                 selaras_unik=int(baris.selaras.sum()), tanpa_aspek=int(baris.jumlah.eq(0).sum()),
                 prediksi_berbeda=int(d.y.ne(d.pred).sum()))
    topik = [dict(id=int(t.topik), nama=t.nama, **statistik(d[d.topik.eq(t.topik)]))
             for t in top.itertuples()]
    aspek, silang = [], []
    for kode, a in KAMUS.items():
        # Satu hitungan per pasangan ulasan dan aspek, tanpa menggandakan pengulangan kata.
        mask = temuan.map(lambda z: kode in z)
        masalah = temuan.map(lambda z: z.get(kode,(False,False))[0])
        pujian = temuan.map(lambda z: z.get(kode,(False,False))[1])
        aspek.append(dict(kode=kode, nama=a.nama, **statistik(d[mask]), sinyal=int(masalah.sum()),
                          apresiasi=int(pujian.sum()), selaras=int((masalah & dukung).sum()),
                          aksi=a.aksi, ukur=a.ukur))
        for t in topik:
            anggota = d.topik.eq(t["id"])
            silang.append(dict(kode=kode, topik=t["nama"], n=int((anggota & mask).sum()),
                               sinyal=int((anggota & masalah).sum())))
    data = dict(versi=1, model="IndoBERT P0", total=statistik(d), tercakup=int(baris.jumlah.gt(0).sum()),
                multi=int(baris.jumlah.ge(2).sum()), aspek=aspek, topik=topik, acuan=ACUAN,
                audit=audit, fold=fold, silang=silang)
    validasi(data,top.to_dict("records"))
    return data, temuan


def ekspor(data, folder: Path):
    folder.mkdir(parents=True,exist_ok=True)
    for tabel in ("aspek","silang","fold","topik"):
        pd.DataFrame(data[tabel]).to_csv(folder/f"{tabel}.csv",index=False,lineterminator="\n")
    (folder/"ringkasan.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",
                                         encoding="utf8",newline="\n")


def sampel_privat(d, temuan):
    """Sampel buta untuk dua penilai. Berkas penilaian yang ada tidak ditimpa."""
    folder = LOKAL/"layanan"
    folder.mkdir(parents=True,exist_ok=True)
    # Tiga strata per aspek untuk menyertakan kemungkinan salah positif dan yang terlewat.
    baris = []
    for kode, a in KAMUS.items():
        kelompok = temuan.map(lambda t: "tanpa" if kode not in t else ("sinyal" if t[kode][0] else "sebut"))
        for label in ("sinyal","sebut","tanpa"):
            idx = d.index[kelompok.eq(label)]
            if len(idx):
                s = d.loc[idx].sample(n=min(len(idx),10),random_state=42)
                for r in s.itertuples():
                    baris.append(dict(kode=kode, aspek=a.nama, id_ulasan=r.id_ulasan, teks=r.dok,
                                      strata=label, populasi=len(idx)))
    tabel = pd.DataFrame(baris).sample(frac=1,random_state=17).reset_index(drop=True)
    tabel.insert(0,"nomor",tabel.index+1)
    # JSONL menjaga teks bebas sebagai data, termasuk bila diawali operator formula Excel.
    arsip = tabel.to_json(orient="records",lines=True,force_ascii=False)
    batch = folder/hashlib.sha256(arsip.encode()).hexdigest()[:12]
    batch.mkdir(exist_ok=True)
    (batch/"kunci.jsonl").write_text(arsip,encoding="utf8")
    tabel[["nomor","aspek","teks"]].to_json(batch/"baca.jsonl",orient="records",lines=True,force_ascii=False)
    for penilai in ("A","B"):
        target = batch/f"penilai_{penilai}.csv"
        if not target.exists():
            tabel[["nomor","aspek"]].assign(disebut="",masalah="").to_csv(target,index=False)
    return batch


if __name__ == "__main__":
    d, top, meta = sumber()
    data, temuan = ringkas(d,top,meta)
    ekspor(data,TUJUAN)
    print("Total",data["total"],"Cakupan",data["tercakup"],"Multi",data["multi"],data["audit"])
    print(pd.DataFrame(data["aspek"]).drop(columns=["aksi","ukur"]).to_string(index=False))
    print("Sampel privat",sampel_privat(d,temuan).name)
