"""Tes unit pada CPU dan pemeriksaan artefak lokal yang sudah tersedia."""
from __future__ import annotations

import os
os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import json
import unittest

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch
from torch.nn import functional as F

from data_dev import HASIL, LOKAL, LAMA, bersihkan, kunci, muat
from objektif import VARIAN, objektif, logits_kelas, supcon, kepala
from prediksi import putuskan
from mining import _pasangan
from kalibrasi import Aturan, cek_peran, P1, P3, nll, suhu_optimal
from banding import Bootstrap, lolos


class TesMetode(unittest.TestCase):
    def test_bersih(self):
        self.assertEqual(bersihkan("Rating 1   tidak ramah! https://contoh.id"),"tidak ramah!")
        self.assertEqual(kunci("Biasa... SAJA!"),kunci("biasa saja"))

    def test_tolak_irisan(self):
        a=pd.DataFrame(dict(id_ulasan=["x","y"],id_tempat=["A","B"]))
        b=pd.DataFrame(dict(id_ulasan=["z"],id_tempat=["A"]))
        with self.assertRaisesRegex(ValueError,"id_tempat"):
            cek_peran(dict(train=a,val=b))

    def test_gradien_semua_varian(self):
        for k,v in VARIAN.items():
            with self.subTest(varian=k):
                torch.manual_seed(42)
                z=torch.randn(6,3,requires_grad=True)
                rep=torch.randn(6,12,requires_grad=True)
                y=torch.tensor([0,1,2,2,0,1])
                loss=objektif(z,rep,y,torch.ones(6),v)
                self.assertTrue(torch.isfinite(loss))
                if k=="L0_ce":
                    torch.testing.assert_close(loss,F.cross_entropy(z,y))
                if k=="L2_focal":
                    ce=F.cross_entropy(z,y,reduction="none")
                    pt=z.softmax(1)[torch.arange(len(y)),y]
                    torch.testing.assert_close(loss,((1-pt)**1.5*ce).mean())
                loss.backward()
                self.assertTrue(torch.isfinite(z.grad).all())
                if k=="L4_supcon":
                    self.assertGreater(float(rep.grad.abs().sum()),0)

    def test_ordinal(self):
        z=torch.tensor([[-20.,0.,1.],[2.,10.,0.],[15.,1.,0.]])
        p=logits_kelas(z,VARIAN["L3_ordinal"]).softmax(1)
        self.assertEqual(p.argmax(1).tolist(),[0,1,2])
        self.assertTrue((p>=0).all())
        torch.testing.assert_close(p.sum(1),torch.ones(3))

    def test_supcon_tanpa_pasangan(self):
        for n in [1,2,3]:
            t=torch.ones(n,6,requires_grad=True)
            v=supcon(t,torch.arange(n))
            self.assertEqual(v.item(),0.)
            v.backward()
            self.assertTrue(t.grad.eq(0.).all())

    def test_pooling_padding(self):
        from types import SimpleNamespace
        net=SimpleNamespace(bert=SimpleNamespace(pooler=lambda t:t[:,0]),dropout=lambda x:x,classifier=lambda x:x)
        x=torch.tensor([[[1.,2.],[3.,4.],[100.,100.]]])
        mask=torch.tensor([[True,True,False]])
        _,rep=kepala(net,x,mask,VARIAN["R4_meanmax"])
        torch.testing.assert_close(rep,torch.tensor([[2.5,3.5]]))

    def test_mining_sebatas_train(self):
        d=pd.DataFrame(dict(id_ulasan=["a","b","c"],id_tempat=["A","B","C"],
                            teks=["cukup enak","cukup enak","tidak enak"],
                            y=[1,2,0],fold_1=["train"]*3))
        w,_,log=_pasangan(d,1)
        self.assertTrue((w==1.).all())
        self.assertEqual(log["nonnetral_ambigu_unik"],1)
        d.loc[1,"fold_1"]="outer"
        with self.assertRaisesRegex(ValueError,"train"):
            _pasangan(d,1)

    def test_kalibrasi(self):
        z=np.array([[3.,2.,1.],[4.,1.,2.],[0.,1.,2.]])
        y=np.arange(3)
        a=Aturan(P1).logp(z)
        b=Aturan(P1,suhu=suhu_optimal(z,y)).logp(z)
        self.assertLessEqual(nll(b,y),nll(a,y)+1e-9)
        np.testing.assert_array_equal(a.argmax(1),b.argmax(1))
        c=Aturan(P3,faktor=3.).logp(z)
        np.testing.assert_allclose((c[:,1]-c[:,0])-(a[:,1]-a[:,0]),np.log(3.))

    def test_review_tidak_mengubah_label(self):
        p=np.array([[.5,.375,.125],[.4,.4,.2]])
        a=putuskan(p,0.)
        b=putuskan(p,.125)
        self.assertEqual(b.needs_review.tolist(),[False,True])
        self.assertFalse(a.needs_review.any())
        self.assertEqual(a.prediksi.tolist(),b.prediksi.tolist())

    def test_bootstrap_berpasangan(self):
        df=pd.DataFrame(dict(id_tempat=["A","A","B","C"],y=[0,1,2,0]))
        b=Bootstrap(df)
        self.assertEqual(b.n,3)
        np.testing.assert_array_equal(b.skor(df.y),b.skor(df.y))

    def test_kriteria(self):
        ref=dict(f1_macro=.65,f1_neg=.8,f1_pos=.98,loss=.16)
        contoh=dict(f1_macro=.67,f1_neg=.8,f1_pos=.98,loss=.16,
                    f1_neu=.23,fold_naik=4,ci_low=.001,gap_abs=.05)
        self.assertFalse(lolos(contoh,ref))
        contoh.update(ci_low=-.01,fold_naik=3)
        self.assertEqual(lolos(contoh,ref),"konsisten, interval")


@unittest.skipUnless((LOKAL/"lama/fold_5/outer.csv").exists(),"Butuh logit lokal")
class TesProyek(unittest.TestCase):
    def test_pemisahan(self):
        from transformers import AutoTokenizer
        t=AutoTokenizer.from_pretrained(LAMA/"fold_1",local_files_only=True)
        df=muat(t)
        self.assertEqual((len(df),df.id_tempat.nunique()),(11251,475))
        self.assertTrue(df.tokens.is_unique and df.norm.is_unique)

    def test_p3(self):
        d=pd.read_csv(LOKAL/"kalibrasi"/f"oof_{P3}.csv")
        a=pd.read_csv(HASIL/"kalibrasi/selektif.csv").set_index("name").loc[P3]
        self.assertEqual(len(d),11251)
        self.assertEqual(d.needs_review.sum(),a.n_review)
        self.assertTrue(d.needs_review.eq(d.margin<a.margin_cut).all())
        self.assertAlmostEqual((~d.needs_review).mean(),a.coverage)

    @unittest.skipUnless((HASIL/"semua_epoch.csv").is_file(),"Menunggu semua eksperimen")
    def test_seluruh_checkpoint(self):
        for var,v in VARIAN.items():
            for f in range(1,6):
                out=LOKAL/"model"/var/f"fold_{f}"
                config=json.loads((out/"konfig.json").read_text(encoding="utf8"))
                self.assertEqual(config["variant"]["loss"],v.loss)
                with safe_open(out/"delta.safetensors",framework="pt",device="cpu") as sf:
                    keys=sf.keys()
                    self.assertIn("classifier.weight",keys)
                    self.assertFalse(any(k.startswith("bert.embeddings") for k in keys))
                    layers={int(k.split(".")[3]) for k in keys if k.startswith("bert.encoder.layer.")}
                    self.assertEqual(layers,set(range(v.freeze,12)))
                    for key in keys:
                        self.assertTrue(torch.isfinite(sf.get_tensor(key)).all(),key)


if __name__=="__main__":
    unittest.main(verbosity=2)
