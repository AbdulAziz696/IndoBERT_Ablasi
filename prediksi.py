"""Prediksi lokal ulasan baru. Prediksi kelas tetap disimpan ketika perlu ditinjau."""
from __future__ import annotations

import argparse
import os
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="2",
                  TOKENIZERS_PARALLELISM="false", MKL_NUM_THREADS="2")
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from safetensors.torch import load_file
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_dev import LAMA, HASIL, LOKAL, LABELS, bersihkan, kunci, perlu
from objektif import VARIAN, kepala, logits_kelas
from mesin import Konfigurasi, model_dasar, muat_trainable
from kalibrasi import P0, P1, P2, P3, Aturan


@torch.inference_mode()
def skor_fold(teks, nama, f, device, model=None):
    """Satu checkpoint, tanpa menggabungkan keputusan dari fold lain."""
    if nama in VARIAN:
        folder=LOKAL/"model"/nama/f"fold_{f}"
        config=json.loads((folder/"konfig.json").read_text(encoding="utf8"))
        cfg=Konfigurasi(**config["settings"])
        net,tok=model_dasar(cfg,model,device)
        state=load_file(str(folder/"delta.safetensors"))
        perlu(set(state)=={k for k,p in net.named_parameters() if p.requires_grad},
              "Parameter checkpoint tidak sesuai")
        muat_trainable(net,state)
        del state
        var=VARIAN[nama]
        rule=Aturan(nama)
    else:
        base=LAMA/f"fold_{f}"
        tok=AutoTokenizer.from_pretrained(base, local_files_only=True)
        net=AutoModelForSequenceClassification.from_pretrained(
            base,local_files_only=True,use_safetensors=True,attn_implementation="sdpa").to(device)
        table=pd.read_csv(HASIL/"kalibrasi/per_fold.csv")
        r=table[(table.name==nama)&(table.fold==f)]
        perlu(len(r)==1, "Aturan pascaproses tidak ditemukan")
        rule=Aturan(nama,float(r.temperature.iloc[0]),float(r.factor.iloc[0]))
    net.eval()
    perlu(net.config.id2label==dict(enumerate(LABELS)), "Urutan label tidak sesuai")
    values=[]
    for start in range(0,len(teks),32):
        t=tok(teks[start:start+32],padding=True,truncation=True,max_length=160,
              pad_to_multiple_of=8,return_tensors="pt").to(device)
        with torch.autocast("cuda",dtype=torch.bfloat16,
                            enabled=device.type=="cuda" and torch.cuda.is_bf16_supported()):
            if nama in VARIAN:
                hidden=net.bert(**t).last_hidden_state
                raw,_=kepala(net,hidden,t.attention_mask.bool(),var)
                logits=logits_kelas(raw,var)
            else:
                logits=net(**t).logits.float()
        values.append(np.exp(rule.logp(logits.cpu().numpy().astype(float))))
    return np.concatenate(values)


def putuskan(p,margin):
    perlu(0<=margin<=1 and np.isfinite(p).all() and (p>=0).all()
          and np.allclose(p.sum(1),1.),"Skor kelas atau ambang tidak valid")
    label=np.array(LABELS)[p.argmax(1)]
    s=np.sort(p,axis=1)
    jarak=s[:,-1]-s[:,-2]
    review=jarak<margin
    return pd.DataFrame(dict(nomor=np.arange(1,len(p)+1),prediksi=label,
                             skor_negatif=p[:,0],skor_netral=p[:,1],skor_positif=p[:,2],
                             margin=jarak,needs_review=review,
                             hasil_laporan=np.where(review,"needs_review",label)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("teks",nargs="*")
    ap.add_argument("--stdin",action="store_true",help="Satu ulasan per baris")
    ap.add_argument("--varian",choices=[P0,P1,P2,P3,*VARIAN],default=P0)
    ap.add_argument("--device",choices=["cuda","cpu","auto"],default="auto")
    ap.add_argument("--margin",type=float,default=.15)
    ap.add_argument("--model",type=Path,help="Sumber IndoBERT dasar yang sama seperti saat pelatihan")
    ap.add_argument("--csv",type=Path,help="Berkas CSV baru tanpa teks masukan")
    args=ap.parse_args()
    if args.stdin and args.teks:
        ap.error("Gunakan --stdin atau masukkan teks sebagai argumen.")
    raw=sys.stdin.read().splitlines() if args.stdin else args.teks
    teks=[bersihkan(s) for s in raw]
    if not teks or any(not kunci(t) for t in teks) or not 0<=args.margin<=1:
        ap.error("Ulasan harus berisi teks dan margin harus di antara 0 dan 1.")
    dev=torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                     if args.device=="auto" else args.device)
    p=np.mean([skor_fold(teks,args.varian,f,dev,args.model) for f in range(1,6)],axis=0)
    out=putuskan(p,args.margin)
    print(out.round(5).to_string(index=False))
    if args.csv:
        out.to_csv(args.csv,mode="x",encoding="utf-8-sig",index=False)


if __name__=="__main__":
    main()
