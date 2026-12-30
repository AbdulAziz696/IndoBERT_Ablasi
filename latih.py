"""Latih setiap varian dan fold dari bobot dasar yang identik. Hanya data pengembangan."""
import os
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="2",
                  TOKENIZERS_PARALLELISM="false", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
import argparse
import gc
import json
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file, load_file

from data_dev import LOKAL, HASIL, muat, bagian, perlu
from mesin import (Mesin, Konfigurasi, acak, bobot_kelas, cpu_trainable, muat_trainable,
                   model_dasar, optimizer_baru)
from mining import bobot_sulit
from objektif import VARIAN, objektif
from sumber import cocok

logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)


def catat(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


def satu(m, nama, fold, direktori, laporan):
    cfg, net, var = m.cfg, m.net, VARIAN[nama]
    m.var = var
    roles = bagian(m.df,fold)
    tr, va = roles["train"],roles["val"]
    acak(cfg.seed+fold)
    rng = np.random.default_rng(cfg.seed+fold)
    muat_trainable(net,m.init_state)
    n = math.ceil(len(tr)/cfg.batch)
    opt,sched,params = optimizer_baru(net,cfg,n*cfg.epochs)
    wc = bobot_kelas(m.y[tr], cfg.weight_exponent if var.weight else 0.)
    weights = np.zeros(len(m.y),dtype=np.float32)
    weights[tr] = wc[m.y[tr]]
    if var.mining:
        weights[tr] *= bobot_sulit(m.df.iloc[tr], fold)
    weights = torch.as_tensor(weights,device=m.device)
    key, stale, best, history = (float("inf"),0.),0,{},[]
    checkpoint = direktori/"delta.safetensors"
    for epoch in range(1,cfg.epochs+1):
        start = time.perf_counter()
        net.train()
        net.bert.embeddings.eval()
        for layer in net.bert.encoder.layer[:cfg.freeze]:
            layer.eval()
        order = tr[np.argsort(m.lengths[tr] + rng.uniform(-10,10,len(tr)))]
        batches = [order[i:i+cfg.batch] for i in range(0,len(tr),cfg.batch)]
        rng.shuffle(batches)
        running = torch.zeros((),device=m.device)
        for ix in batches:
            opt.zero_grad(set_to_none=True)
            ids = torch.as_tensor(ix,device=m.device)
            raw, rep = m.representasi(ix)
            loss = objektif(raw, rep, m.labels[ids], weights[ids], var)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            sched.step()
            running += loss.detach()*len(ix)
        tl,tf,_ = m.evaluasi(tr)
        vl,vf,_ = m.evaluasi(va,penuh=True)
        score = (vl,-vf)
        row = dict(name=nama,fold=fold,epoch=epoch,objective=float(running.item()/len(tr)),
                   train_loss=tl,val_loss=vl,train_f1=tf,val_f1=vf,gap=tf-vf,
                   lr=sched.get_last_lr()[0],better=score<key,sec=round(time.perf_counter()-start,2))
        history.append(row)
        pd.DataFrame(history).to_csv(laporan/"epoch.csv",index=False)
        print(f"{nama} F{fold} E{epoch} CE {tl:.4f}/{vl:.4f} F1 {tf:.4f}/{vf:.4f}",flush=True)
        if score < key:
            key,stale,best = score,0,row.copy()
            save_file(cpu_trainable(net),str(checkpoint))
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    muat_trainable(net,load_file(str(checkpoint)))
    check_loss,check_f1,_ = m.evaluasi(va,penuh=True)
    perlu(abs(check_loss-best["val_loss"])<1e-5 and abs(check_f1-best["val_f1"])<1e-5,
          "Checkpoint hasil muat ulang berbeda")
    ix = roles["outer"]
    ol,of,p = m.evaluasi(ix,penuh=True)
    frame = m.df.iloc[ix][["id_ulasan","id_tempat","y"]].copy()
    frame["fold"], frame["pred"] = fold,p.argmax(1)
    frame[["p0","p1","p2"]] = p
    frame.to_csv(direktori/"outer.csv",index=False)
    best.update(outer_f1=of,outer_loss=ol,epochs_run=len(history),class_weights=wc.tolist())
    catat(laporan/"terpilih.json",best)
    print(f"OK {nama} F{fold} E{best['epoch']} F1 luar {of:.5f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--varian",choices=list(VARIAN),nargs="+",default=list(VARIAN))
    parser.add_argument("--model",type=Path,help="Folder IndoBERT dasar lokal")
    parser.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    parser.add_argument("--tanpa-cache",action="store_true")
    args=parser.parse_args()
    cocok(args.model)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                        if args.device=="auto" else args.device)
    prev,m = None,None
    for nama in args.varian:
        var=VARIAN[nama]
        cfg=Konfigurasi(
            seed=var.seed,
            freeze=var.freeze,
            dropout=var.dropout,
            classifier_dropout=var.classifier_dropout,
            smoothing=var.smoothing,
            lr=var.lr,
            weight_decay=var.weight_decay,
            weight_exponent=var.weight_exponent,
            llrd=var.llrd,
            epochs=var.epochs,
            patience=var.patience,
        )
        for f in range(1,6):
            out = LOKAL/"model"/nama/f"fold_{f}"
            rep = HASIL/"latih"/nama/f"fold_{f}"
            for p in [out,rep]:
                p.mkdir(parents=True,exist_ok=True)
            meta = dict(name=nama,fold=f,model=str(args.model or "indobenchmark/indobert-base-p1"),
                        settings=asdict(cfg),variant=asdict(var),device=str(device),
                        torch=str(torch.__version__),cache=not args.tanpa_cache)
            if (out/"konfig.json").exists():
                perlu(json.loads((out/"konfig.json").read_text(encoding="utf8"))==meta,
                      "Konfigurasi berbeda. Gunakan salinan direktori proyek.")
            if all(p.is_file() for p in [out/"konfig.json",out/"outer.csv",out/"delta.safetensors",
                                          rep/"terpilih.json",rep/"epoch.csv"]):
                continue
            if prev!=(var.freeze,var.dropout,var.classifier_dropout):
                del m
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                net,tok=model_dasar(cfg,args.model,device)
                d=muat(tok)
                m=Mesin(net,d,cfg,device,cache=not args.tanpa_cache)
                del net
                prev=(var.freeze,var.dropout,var.classifier_dropout)
            m.cfg=cfg
            catat(out/"konfig.json",meta)
            satu(m,nama,f,out,rep)


if __name__=="__main__":
    main()
