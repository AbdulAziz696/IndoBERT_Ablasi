"""Tes BERTopic. Data uji akhir klasifikasi sentimen tidak pernah dibaca."""
from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd
from data_dev import bagian, OOF_REF, PARTISI_REF, INPUT
from topik_data import PRIVAT, PUBLIK, baca, bersih, model_lokal, sidik_encoder, SIDIK_ACUAN
from topik_prediksi import keputusan, prediksi
from topik_latih import npmi, putusan, BATAS, JUMLAH


class TesAgregat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=json.loads((PUBLIK/"ringkasan.json").read_text(encoding="utf8"))
        cls.top=pd.read_csv(PUBLIK/"topik.csv")
        cls.fold=pd.read_csv(PUBLIK/"evaluasi.csv")
        cls.opsi=pd.read_csv(PUBLIK/"seleksi.csv")

    def test_populasi(self):
        r,t,f=self.r,self.top,self.fold
        self.assertEqual(r["n_awal"]-r["duplikat"]-r["kosong"],r["n"])
        self.assertEqual(r["n"],t.n.sum())
        self.assertTrue((f.n_latih+f.n_val+f.n_luar).eq(r["n"]).all())
        self.assertEqual(f.n_luar.sum(),r["n"])
        self.assertEqual(f.tempat_luar.sum(),r["tempat"])
        self.assertEqual(set(t.topik),set(range(-1,r["k_final"])))
        self.assertTrue((t[["negatif","netral","positif"]].sum(axis=1)==t.n).all())
        self.assertEqual(int(t.loc[t.topik<0,"n"].sum()),r["review_final"])

    def test_pemilihan_internal(self):
        self.assertEqual(len(self.opsi),5*2*len(JUMLAH))
        self.assertFalse(any(k.startswith(("npmi_luar","ari_luar","cos_luar","cakupan_luar")) for k in self.opsi))
        for g in self.fold.itertuples():
            a=self.opsi[self.opsi.fold==g.fold]
            self.assertEqual(len(a),6)
            self.assertEqual(a.terpilih.sum(),1)
            score=a.npmi_val+.2*a.ari_val+.1*a.diversitas+.1*a.cakupan_val
            score-=.5*(a.npmi_latih-a.npmi_val).abs()+.2*(a.konsentrasi_val-.45).clip(lower=0)
            np.testing.assert_allclose(score,a.skor)
            self.assertAlmostEqual(score.max(),g.skor)
            self.assertEqual(g.metode,a.loc[a.terpilih,"metode"].item())
            self.assertEqual(g.k,a.loc[a.terpilih,"k"].item())

    def test_metrik(self):
        for k in BATAS:
            self.assertAlmostEqual(self.r[k],self.fold[k].mean())
        np.testing.assert_allclose(self.fold.gap_npmi,(self.fold.npmi_latih-self.fold.npmi_luar).abs())
        self.assertTrue(putusan({**self.r,"gap_npmi":.25}))
        self.assertEqual(npmi([["satu","dua"]],[{"satu"},{"dua"}]),[-1.,0.])
        self.assertEqual(npmi([["satu","dua"]],[{"satu","dua"},set()]),[1.,1.])

    def test_cakupan_dan_privasi(self):
        c=pd.read_csv(PUBLIK/"cakupan.csv")
        self.assertEqual(c.n.sum(),self.r["n"])
        self.assertTrue((c.terpetakan+c.tinjau==c.n).all())
        self.assertAlmostEqual(c.terpetakan.sum()/c.n.sum(),self.r["cakupan_gabungan"])
        for path in PUBLIK.glob("*.csv"):
            fields=set(pd.read_csv(path,nrows=0).columns)
            self.assertFalse(fields&{"id_ulasan","id_tempat","teks","dok","nama_usaha","review"})
        self.assertEqual(bersih("Rating 5 https://contoh.id 081234567890 @akun pelayanan cepat"),"pelayanan cepat")

    def test_penolakan(self):
        model=dict(mean=np.zeros(2),components=np.eye(2),pusat=np.eye(2),
                   semantik=np.eye(2),ambang=np.array([.70,.70]))
        y,_,_=keputusan(np.array([[1.,0.],[-1.,0.],[0.,1.]]),model)
        self.assertEqual(y.tolist(),[0,-1,1])


@unittest.skipUnless(all(p.is_file() for p in (INPUT,OOF_REF,PARTISI_REF,PRIVAT/"embedding.npz")),
                     "Pengujian ini memerlukan data dan embedding lokal")
class TesData(unittest.TestCase):
    def test_akses_dan_transformasi(self):
        d,x,m=baca()
        luar=pd.read_csv(PRIVAT/"luar.csv")
        self.assertEqual(set(d.id_ulasan),set(luar.id_ulasan))
        self.assertTrue(luar.id_ulasan.is_unique)
        for f in range(1,6):
            ix=bagian(d,f)
            self.assertEqual(set(d.iloc[ix["outer"]].id_ulasan),set(luar[luar.fold==f].id_ulasan))
            self.assertTrue(set(d.iloc[ix["train"]].id_tempat).isdisjoint(d.iloc[ix["outer"]].id_tempat))
        hist=pd.read_csv(PRIVAT/"pemetaan.csv")
        with np.load(PRIVAT/"proyeksi.npz",allow_pickle=False) as model:
            self.assertEqual(str(model["sidik"]),m["encoder"])
            y,cosine,lower=keputusan(x,model)
        np.testing.assert_array_equal(y,hist.topik)
        np.testing.assert_allclose(cosine,hist.kosinus,rtol=1e-6)
        np.testing.assert_array_equal(y<0,cosine<lower)


@unittest.skipUnless((model_lokal()/"model.safetensors").is_file() and (PRIVAT/"proyeksi.npz").is_file(),
                     "Pengujian ini memerlukan model lokal")
class TesPrediksi(unittest.TestCase):
    def test_ulasan_baru(self):
        self.assertEqual(sidik_encoder(),SIDIK_ACUAN)
        with self.assertRaises(ValueError):
            prediksi("★★★★★")
        r=prediksi("Pelayanan staf sangat ramah dan cepat.")
        self.assertIn(r["topik"],pd.read_csv(PUBLIK/"topik.csv").topik.tolist())
        self.assertEqual(r["topik"]<0,r["kemiripan"]<r["ambang"])
        self.assertGreaterEqual(r["topik"],0)


if __name__=="__main__":
    unittest.main(verbosity=2)
