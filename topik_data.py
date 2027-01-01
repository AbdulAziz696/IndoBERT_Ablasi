"""Sumber pengembangan untuk BERTopic. Encoder beku, luring, tanpa label sebagai fitur."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from data_dev import LOKAL, HASIL, bersihkan, kunci, muat, perlu

PRIVAT = LOKAL / "bertopic"
PUBLIK = HASIL / "bertopic"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISI = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SIDIK_ACUAN = "e675d42e76e3f78dc2ec5a6c8a7e3f51750d5e580f06af46ed7d5cc0d7827e57"
PII = re.compile(r"\S+@\S+|(?<!\w)@\w+|(?:\+?\d[\s().-]*){6,}|https?://\S+|www\.\S+",re.I)


def bersih(teks: str) -> str:
    return " ".join(PII.sub(" ", bersihkan(teks)).split())


def model_lokal():
    if os.environ.get("BERTOPIC_ENCODER"):
        return Path(os.environ["BERTOPIC_ENCODER"]).resolve()
    if (PRIVAT/"encoder/config.json").is_file():
        return PRIVAT/"encoder"
    return Path.home()/".cache/huggingface/hub"/("models--"+MODEL.replace("/","--"))/"snapshots"/REVISI


def encoder(device=None):
    from sentence_transformers import SentenceTransformer
    p = model_lokal()
    if not (p/"model.safetensors").is_file():
        raise FileNotFoundError("Encoder multibahasa belum tersedia di lokal/bertopic/encoder.")
    perlu(sidik_encoder()==SIDIK_ACUAN, "Encoder tidak cocok dengan revisi MiniLM yang digunakan.")
    return SentenceTransformer(str(p),device=device,local_files_only=True,trust_remote_code=False).eval()


def sidik(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sidik_encoder():
    root=model_lokal()
    files=["model.safetensors","config.json","modules.json","tokenizer.json","tokenizer_config.json",
           "special_tokens_map.json","sentence_bert_config.json","1_Pooling/config.json"]
    return hashlib.sha256("".join(sidik(root/name) for name in files if (root/name).is_file()).encode()).hexdigest()


def masukan():
    df=muat().sort_values("id_ulasan").reset_index(drop=True)
    df["dok"]=df.teks.map(bersih)
    return df


def identitas(df):
    return hashlib.sha256(df[["id_ulasan","dok"]].to_csv(index=False,lineterminator="\n").encode()).hexdigest()


def bangun():
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    PRIVAT.mkdir(parents=True,exist_ok=True)
    df=masukan()
    model=encoder()
    tokens=model.tokenizer(df.dok.tolist(),truncation=True,max_length=model.max_seq_length,
                           padding=False,return_attention_mask=False)["input_ids"]
    norm=df.dok.map(kunci)
    unique=~pd.Series([tuple(v) for v in tokens]).duplicated()
    keep=norm.ne("") & ~norm.duplicated() & unique
    pos=np.flatnonzero(keep)
    print("Encoder",model.device,"baris",len(pos),"batas token",model.max_seq_length,flush=True)
    x=model.encode(df.iloc[pos].dok.tolist(),batch_size=64,normalize_embeddings=True,
                   convert_to_numpy=True,show_progress_bar=False)
    perlu(np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4),"Embedding tidak valid")
    np.savez_compressed(PRIVAT/"embedding.npz",x=x,idx=pos)
    meta=dict(n_awal=len(df),n=len(pos),kosong=int(norm.eq("").sum()),duplikat=int((~keep & norm.ne("")).sum()),
              panjang=int(model.max_seq_length),dimensi=int(x.shape[1]),sumber=identitas(df),encoder=sidik_encoder(),
              berkas=sidik(PRIVAT/"embedding.npz"),model=MODEL,revisi=REVISI)
    (PRIVAT/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print({k:v for k,v in meta.items() if k not in ("sumber","encoder","berkas")},flush=True)


def baca():
    df=masukan()
    m=json.loads((PRIVAT/"metadata.json").read_text(encoding="utf8"))
    perlu(identitas(df)==m["sumber"] and sidik(PRIVAT/"embedding.npz")==m["berkas"]
          and sidik_encoder()==m["encoder"],"Sumber atau encoder berubah. Jalankan ulang topik_data.py.")
    with np.load(PRIVAT/"embedding.npz",allow_pickle=False) as a:
        x,ix=a["x"],a["idx"]
    d=df.iloc[ix].reset_index(drop=True)
    perlu(len(d)==len(x)==m["n"] and d.dok.map(kunci).is_unique,"Cakupan embedding berubah")
    return d,x,m


if __name__=="__main__":
    bangun()
