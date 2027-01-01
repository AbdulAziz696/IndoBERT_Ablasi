"""Inferensi BERTopic lokal dari proyeksi dan pusat hasil fit, tanpa mengeksekusi pickle."""
from __future__ import annotations

from functools import lru_cache
import re

import numpy as np
from topik_data import PRIVAT, bersih, encoder, sidik_encoder, model_lokal
from data_dev import kunci,perlu

STOP = frozenset("""
ada aja aku all also an and apalagi are as at atau bahkan bakal bandung banget bangett
bangettt baru been benar bener best bgt bisa buat but can cuma dalam dan dari deh dengan
dgn di disini ditambah dong emang for get gitu great had hari harus have here how ibu in
ini is it itu jadi jd juga just kak kakak kalau kali kalo kami kang karena karna kasih
kaya kayak ke kesini ku lagi lah love mana mas masih mau mba mbak me memang more much my
nice nya of oke on pada pak pas pernah pertama pun really saat saja sama sampai sana
sangat satu saya sekali selalu semua setelah setiap si sih sini so some sudah tapi teh
terima terimakasih ternyata terus that the there they this to too tp tpi udah udh untuk
very waktu was we when will with ya yah yang yg you
""".split())
ALIAS = {"gak":"tidak","ngga":"tidak","enggak":"tidak",
         "nggak":"tidak","tdk":"tidak","pelayan":"pelayanan","pelayanannya":"pelayanan",
         "service":"pelayanan","staff":"staf","food":"makanan","makan":"makanan",
         "delicious":"enak","price":"harga","place":"tempat","clean":"bersih","friendly":"ramah",
         "recommend":"rekomendasi","recommended":"rekomendasi","nyamann":"nyaman","enakk":"enak",
         "good":"bagus","nice":"bagus","great":"bagus","best":"terbaik","cozy":"nyaman"}


def istilah(teks: str) -> list[str]:
    """Normalisasi hanya untuk kosakata interpretasi, tanpa mengubah makna masukan encoder."""
    out=[]
    for t in re.findall(r"[a-z]{3,}",teks.lower()):
        if t.endswith("nya") and len(t)>=6 and t not in {"punya","hanya","ternyata","sebenarnya"}:
            t=t[:-3]
        t=ALIAS.get(t,t)
        if t not in STOP and len(t)>=3:
            out.append(t)
    return out


def keputusan(x, model):
    """KMeans pada PCA, lalu tolak bila kosinus pada ruang encoder terlalu rendah."""
    z=(x-model["mean"])@model["components"].T
    sq=((z[:,None,:]-model["pusat"][None,:,:])**2).sum(axis=2)
    topic=sq.argmin(1)
    score=np.einsum("ij,ij->i",x,model["semantik"][topic])
    minimum=model["ambang"][topic]
    return np.where(score>=minimum,topic,-1),score,minimum


@lru_cache(maxsize=1)
def _sumber(fingerprint,device):
    if not (model_lokal()/"model.safetensors").is_file():
        raise FileNotFoundError("Encoder multibahasa belum tersedia.")
    if sidik_encoder()!=fingerprint:
        raise ValueError("Revisi encoder berbeda dari hasil pemodelan topik.")
    return encoder(device)


def prediksi(teks: str, device="cpu") -> dict:
    teks=bersih(teks)
    perlu(bool(kunci(teks)),"Ulasan kosong setelah pembersihan.")
    path=PRIVAT/"proyeksi.npz"
    if not path.is_file():
        raise FileNotFoundError("Proyeksi BERTopic belum terpasang.")
    with np.load(path,allow_pickle=False) as model:
        enc=_sumber(str(model["sidik"]),device)
        x=enc.encode([teks],normalize_embeddings=True,show_progress_bar=False)
        ids,score,batas=keputusan(x,model)
    label=int(ids[0])
    return {"topik":label,"kemiripan":float(score[0]),"ambang":float(batas[0]),
            "status":"Perlu tinjauan" if label<0 else "Terpetakan"}
