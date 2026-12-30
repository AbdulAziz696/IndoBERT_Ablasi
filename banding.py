"""Audit log, hitung metrik OOF dan terapkan penyaringan kandidat pada pengembangan."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)
from data_dev import HASIL, LOKAL, LABELS, perlu, muat

ID = ["id_ulasan","id_tempat","fold","y"]
P = ["p0","p1","p2"]
K = [0,1,2]


def nll(x):
    # Hilangkan pembulatan float32 dari CSV setelah memeriksa jumlah probabilitas.
    p=x[P].to_numpy(float)
    total=p.sum(axis=1,keepdims=True)
    perlu((p>=0).all() and np.allclose(total,1.,atol=1e-6,rtol=0.),"Probabilitas tidak sah")
    return log_loss(x.y,p/total,labels=K)


def baca_lama(nama):
    path = LOKAL/"kalibrasi"/f"oof_{nama}.csv"
    table = pd.read_csv(path)
    return table.rename(columns=dict(zip(["p_negatif","p_netral","p_positif"],P)))[ID+["pred"]+P]


def baca_varian(nama, df):
    per_fold, prediksi, logs = [],[],[]
    for f in range(1,6):
        rep = HASIL/"latih"/nama/f"fold_{f}"
        out = LOKAL/"model"/nama/f"fold_{f}"
        hist = pd.read_csv(rep/"epoch.csv")
        cfg = json.loads((out/"konfig.json").read_text(encoding="utf8"))
        win = json.loads((rep/"terpilih.json").read_text(encoding="utf8"))
        perlu((out/"delta.safetensors").stat().st_size>1000, "Checkpoint tidak lengkap")
        perlu(win["fold"]==f and win["name"]==nama and hist.fold.eq(f).all() and
              hist.name.eq(nama).all(), "ID log tidak sesuai")
        perlu(hist.epoch.tolist()==list(range(1,len(hist)+1)), "Urutan epoch salah")
        perlu(np.isfinite(hist.select_dtypes("number")).all().all(), "Log tidak hingga")
        params = cfg["settings"]
        best,stale=(np.inf,0.),0
        for e in hist.itertuples():
            perlu(stale<params["patience"] and e.epoch<=params["epochs"], "Batas epoch dilampaui")
            skor=(e.val_loss,-e.val_f1)
            perlu(e.better == (skor<best), "Penanda perbaikan tidak sesuai")
            stale=0 if skor<best else stale+1
            best=min(best,skor)
        perlu(len(hist)==params["epochs"] or stale==params["patience"], "Terhenti terlalu dini")
        h=hist.sort_values(["val_loss","val_f1","epoch"], ascending=[True,False,True]).iloc[0]
        for k in ["epoch","val_loss","train_loss","train_f1","val_f1","gap"]:
            perlu(np.isclose(h[k],win[k]), f"Pilihan {k} salah")
        sub = df[df[f"fold_{f}"]=="train"]
        n = np.bincount(sub.y,minlength=3)
        exp = params["weight_exponent"] if cfg["variant"]["weight"] else 0
        perlu(np.allclose((len(sub)/(3*n))**exp,win["class_weights"]), "Bobot kelas berbeda")
        x = pd.read_csv(out/"outer.csv")
        perlu(x.fold.eq(f).all() and x.id_ulasan.is_unique and
              set(x.id_ulasan)==set(df.loc[df[f"fold_{f}"]=="outer","id_ulasan"]),
              "ID evaluasi luar berbeda")
        perlu(np.isclose(f1_score(x.y,x.pred,average="macro"),win["outer_f1"]) and
              np.isclose(nll(x),win["outer_loss"],atol=2e-6),
              "Skor luar berbeda")
        prediksi.append(x)
        per_fold.append({k:win[k] for k in ["name","fold","epoch","epochs_run","train_loss","val_loss",
                                          "outer_loss","train_f1","val_f1","outer_f1","gap"]})
        logs.append(hist)
    return pd.concat(prediksi,ignore_index=True),pd.DataFrame(per_fold),pd.concat(logs,ignore_index=True)


def selaraskan(x,ref):
    gabung = ref.merge(x,on=ID,how="left",validate="one_to_one")
    perlu(len(gabung)==len(x) and not gabung.isna().any().any(), "Cakupan OOF berbeda")
    probs = gabung[P].to_numpy()
    perlu((probs>=0).all() and np.allclose(probs.sum(1),1.,atol=1e-6)
          and np.array_equal(probs.argmax(1),gabung.pred), "Skor kelas tidak konsisten")
    return gabung


class Bootstrap:
    def __init__(self,ref):
        self.groups = pd.factorize(ref.id_tempat,sort=True)[0]
        self.y = ref.y.to_numpy()
        self.n = int(self.groups.max()+1)
        rng = np.random.default_rng(42)
        self.ix = rng.integers(0,self.n,size=(2000,self.n))

    def skor(self,pred):
        cm=np.zeros((self.n,3,3),dtype=np.int64)
        np.add.at(cm,(self.groups,self.y,pred),1)
        # Jumlahkan per tempat untuk menangkap korelasi antarulasan pada tempat yang sama.
        sample=cm[self.ix].sum(1)
        tp=np.diagonal(sample,axis1=1,axis2=2)
        return (2.*tp/np.maximum(sample.sum(1)+sample.sum(2),1)).mean(1)


def lolos(row, ref):
    aturan = {
        "makro":row["f1_macro"]>=ref["f1_macro"]+.01,
        "netral":row["f1_neu"]>=.20,
        "konsisten":row["fold_naik"]>=4,
        "negatif":row["f1_neg"]>=ref["f1_neg"]-.01,
        "positif":row["f1_pos"]>=ref["f1_pos"]-.01,
        "gap":row["gap_abs"]<=.08,
        "interval":row["ci_low"]>0,
        "nll":row["loss"]<=ref["loss"]+.01,
    }
    return ", ".join(k for k,v in aturan.items() if not v)


def ringkas(bertahap=False):
    from objektif import VARIAN
    df=muat()
    ref=df.loc[:,["id_ulasan","id_tempat","y"]].copy()
    ref["fold"]=np.argmax(df[[f"fold_{i}" for i in range(1,6)]].eq("outer").to_numpy(),axis=1)+1
    ref=ref.sort_values("id_ulasan").reset_index(drop=True)
    bs=Bootstrap(ref)
    lama=pd.read_csv(HASIL/"kalibrasi/per_fold.csv").rename(columns={
        f"{s}_f1_macro":f"{s}_f1" for s in ("train","val","outer")})
    cols=["name","fold","train_loss","val_loss","outer_loss","train_f1","val_f1","outer_f1","gap"]
    data={name:(baca_lama(name),grp[cols].sort_values("fold")) for name,grp in lama.groupby("name")}
    epochs=[]
    for name in VARIAN:
        if bertahap and not all((HASIL/"latih"/name/f"fold_{j}/terpilih.json").exists()
                and (LOKAL/"model"/name/f"fold_{j}/outer.csv").exists() for j in range(1,6)):
            continue
        table,fold,log=baca_varian(name,df)
        data[name]=(table,fold)
        epochs.append(log)
    semua=[]; kelas=[]; matriks=[]; detail=[]
    pembanding=None
    for name,(table,fold) in data.items():
        x=selaraskan(table,ref)
        p,r,f1,n=precision_recall_fscore_support(x.y,x.pred,labels=K,zero_division=0,average=None)
        cm=confusion_matrix(x.y,x.pred,labels=K)
        for i,k in enumerate(LABELS):
            kelas.append(dict(name=name,kelas=k,n=n[i],precision=p[i],recall=r[i],f1=f1[i]))
            matriks.append(dict(name=name,aktual=k,**dict(zip(LABELS,cm[i]))))
        vf=fold.outer_f1.to_numpy()
        independent = [f1_score(s.y,s.pred,average="macro") for _,s in x.groupby("fold")]
        perlu(np.allclose(vf,independent), f"F1 per fold {name} tidak cocok")
        boot=bs.skor(x.pred.to_numpy())
        if name=="P0_raw":
            pembanding=boot
            baseline_folds=vf
        perlu(pembanding is not None, "P0 harus tersedia terlebih dahulu")
        lo,hi=np.quantile(boot-pembanding,[.025,.975])
        row=dict(name=name,f1_neg=f1[0],f1_neu=f1[1],f1_pos=f1[2],f1_macro=f1.mean(),
                 train_f1=fold.train_f1.mean(),val_f1=fold.val_f1.mean(),gap=fold.gap.mean(),
                 gap_abs=fold.gap.abs().mean(),outer_mean=vf.mean(),outer_sd=vf.std(ddof=1),
                 loss=nll(x),accuracy=accuracy_score(x.y,x.pred),
                 fold_naik=int((vf>baseline_folds+1e-10).sum()),ci_low=lo,ci_high=hi,
                 train_loss=fold.train_loss.mean(),val_loss=fold.val_loss.mean())
        row["delta"]=row["f1_macro"]-(semua[0]["f1_macro"] if semua else row["f1_macro"])
        row["belum_memenuhi"]=lolos(row,semua[0]) if semua else "acuan"
        row["lolos_pengembangan"]=not row["belum_memenuhi"]
        semua.append(row)
        detail.append(fold)
    path=LOKAL/"kemajuan" if bertahap else HASIL
    path.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(semua)
    result.to_csv(path/"perbandingan.csv",index=False)
    pd.DataFrame(kelas).to_csv(path/"per_kelas.csv",index=False)
    pd.DataFrame(matriks).to_csv(path/"matriks.csv",index=False)
    pd.concat(detail,ignore_index=True).to_csv(path/"per_fold.csv",index=False)
    if epochs:
        pd.concat(epochs,ignore_index=True).to_csv(path/"semua_epoch.csv",index=False)
    print(result[["name","f1_macro","f1_neu","gap","gap_abs","fold_naik","belum_memenuhi"]].round(4).to_string(index=False))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bertahap",action="store_true",help="Hanya varian yang sudah menyelesaikan 5 fold")
    ringkas(parser.parse_args().bertahap)
