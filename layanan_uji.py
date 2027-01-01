"""Regresi logika aspek, isolasi data, dan konsistensi keluaran layanan."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from layanan import TUJUAN, PRIVAT, OOF_REF, periksa_prediksi, ringkas, sumber, sampel_privat
from layanan_aspek import deteksi
from layanan_ringkas import baca, baca_excel, validasi
from layanan_telaah import bandingkan


class TesKamus(unittest.TestCase):
    def test_kontras_dan_pengulangan(self):
        self.assertEqual(deteksi("Makanannya enak, enak tapi menunggu lama."),
                         {"produk":(False,True),"waktu":(True,False)})
        self.assertEqual(deteksi("Staf ramah namun kasir ketus.")["staf"],(True,True))
        self.assertEqual(deteksi("Di sini."),{})

    def test_negasi(self):
        for teks, kode in [
            ("Tidak perlu menunggu lama","waktu"), ("Tanpa perlu nunggu lama","waktu"),
            ("Tidak harus antre panjang","waktu"), ("Tidak usah menunggu lama","waktu"),
            ("Tidak sampai menunggu lama","waktu"), ("Gak terlalu mahal","harga"),
            ("Tidak kecewa","umum"), ("Nggak kotor","bersih")
        ]:
            with self.subTest(teks=teks):
                self.assertEqual(deteksi(teks)[kode],(False,False))
        for teks, kode in [
            ("Nggak enak","produk"), ("Tidak ada pegawai yang ramah","staf"),
            ("Pelayanan kurang cepat","waktu"), ("Tidak sesuai pesanan","andal"),
            ("Keluhan saya tidak pernah ditanggapi","keluhan"), ("Nunggu berjam-jam","waktu"),
            ("Pesanan datangnya lama","waktu"), ("Gak puas","umum"),
        ]:
            with self.subTest(teks=teks):
                self.assertEqual(deteksi(teks)[kode],(True,False))

    def test_idiom_dan_batas(self):
        self.assertEqual(deteksi("Ramah di kantong"),{"harga":(False,True)})
        self.assertEqual(deteksi("Murah senyum"),{"staf":(False,True)})
        self.assertEqual(deteksi("Parkiran sangat luas"),{"akses":(False,True)})
        self.assertEqual(deteksi("Ruang tunggu sempit"),{"nyaman":(True,False)})
        self.assertEqual(deteksi("Tidak mahal, tetapi kotor")["bersih"],(True,False))

    def test_probabilitas_dan_fold(self):
        p = pd.DataFrame(dict(id_ulasan=range(5),id_tempat=range(5),fold=range(1,6),
                              pred=0,p_negatif=.7,p_netral=.2,p_positif=.1))
        periksa_prediksi(p)
        for kolom,nilai in [("pred",1),("p_positif",.6),("id_ulasan",1),("id_tempat",1)]:
            buruk = p.copy()
            buruk.loc[0,kolom] = nilai
            with self.assertRaises(ValueError):
                periksa_prediksi(buruk)


class TesAgregat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = baca(TUJUAN)
        cls.ref = pd.read_csv(TUJUAN.parent/"bertopic"/"topik.csv").to_dict("records")

    def test_rekonsiliasi(self):
        for tabel in ("aspek","topik","silang","fold"):
            aktual = pd.read_csv(TUJUAN/f"{tabel}.csv")
            pd.testing.assert_frame_equal(pd.DataFrame(self.d[tabel]),aktual)
        for k in ("teks","id_tempat","id_ulasan","dok","nama_usaha"):
            self.assertNotIn(f'"{k}":',json.dumps(self.d))

    def test_tolak_agregat_rusak(self):
        for tabel, k in [("aspek","sinyal"),("silang","n"),("fold","tempat"),("topik","id")]:
            buruk = copy.deepcopy(self.d)
            buruk[tabel][0][k] += 1
            with self.assertRaises(ValueError):
                validasi(buruk,self.ref)
        buruk = copy.deepcopy(self.d)
        buruk["audit"]["tanpa_aspek"] += 1
        with self.assertRaises(ValueError):
            validasi(buruk,self.ref)

    def test_workbook_kedaluwarsa(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"hasil/layanan"
            buku = Path(tmp)/"outputs/layanan_iso"
            folder.mkdir(parents=True)
            buku.mkdir(parents=True)
            self.assertIsNone(baca_excel(folder))
            (folder/"ringkasan.json").write_bytes(b"{}")
            (buku/"Layanan_UMKM.xlsx").write_bytes(b"simulasi")
            (buku/"sidik.json").write_text(json.dumps(dict(ringkasan=hashlib.sha256(b"{}").hexdigest(),
                                                          excel=hashlib.sha256(b"simulasi").hexdigest())))
            self.assertEqual(baca_excel(folder),b"simulasi")
            (folder/"ringkasan.json").write_bytes(b'{"versi":2}')
            self.assertIsNone(baca_excel(folder))

    def test_dua_penilai(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch("layanan.LOKAL",Path(tmp)):
            d = pd.DataFrame(dict(id_ulasan=[1,2,3],dok=["tidak enak","enak","nyaman"]))
            folder = sampel_privat(d,d.dok.map(deteksi))
            with self.assertRaises(ValueError):
                bandingkan(folder)
            for orang in ("A","B"):
                file = folder/f"penilai_{orang}.csv"
                s = pd.read_csv(file)
                s["disebut"],s["masalah"] = s.nomor%2,0
                if orang == "B":
                    s.loc[s.nomor.eq(1),"masalah"] = 1
                s.to_csv(file,index=False)
            sampel_privat(d,d.dok.map(deteksi))
            nilai, beda = bandingkan(folder)
            self.assertEqual(beda,[1])
            self.assertEqual(nilai.kappa.iloc[0],1.)

    @unittest.skipUnless(OOF_REF.exists() and (PRIVAT/"embedding.npz").exists(),"Paket agregat")
    def test_reproduksi_privat(self):
        data, _ = ringkas(*sumber())
        self.assertEqual(self.d,data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
