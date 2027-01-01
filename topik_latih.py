"""Evaluasi bertingkat per tempat, pemilihan jumlah topik dan pemodelan deskriptif."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="2"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"

from collections import Counter
from importlib.metadata import version
from itertools import combinations
import json
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from data_dev import bagian, perlu
from topik_data import baca, PRIVAT, PUBLIK
from topik_prediksi import istilah, keputusan

JUMLAH=(6,9,12)
DIM=32
SEED=42
ULANG=(77,109)
N_KATA=5
# Kebijakan penelitian sebelum pengukuran, bukan angka wajib dari ISO/IEC.
BATAS=dict(npmi_luar=.05, gap_npmi=.10, cakupan_luar=.85, ari_luar=.60,
           diversitas=.65, dukungan_luar=.70, konsentrasi_luar=.50, gap_cos=.05)


def simpan(path, isi):
    path.write_text(json.dumps(isi,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8",newline="\n")


def kosakata(d):
    """Cegah kata khas satu toko menjadi nama tema. Hanya gunakan baris fit."""
    counts=Counter()
    docs=Counter()
    for _,gr in d.groupby("id_tempat"):
        tmp=set()
        for tok in gr.tokens_topik:
            docs.update(tok)
            tmp.update(tok)
        counts.update(tmp)
    return sorted(t for t,n in counts.items() if n>=6 and 15<=docs[t]<=.60*len(d))


def npmi(words, token_sets):
    """Jendela satu ulasan. Pasangan yang tidak teramati diberi -1, termasuk kata hilang."""
    lookup={w:np.fromiter((w in doc for doc in token_sets),dtype=bool)
            for w in sorted({t for row in words for t in row})}
    values=[]
    for row in words:
        for a,b in combinations(row,2):
            x,y=lookup[a],lookup[b]
            p=float((x&y).mean())
            s=0. if p==1 else (-1. if p==0 else float(np.log(p/(x.mean()*y.mean()))/-np.log(p)))
            values.append((s,int(p>0)))
    return np.mean(values,axis=0).tolist()


def kata_stabil(d, tema, k):
    """Utamakan pasangan kata yang muncul bersama di banyak tempat latih."""
    result=[]
    for j in range(k):
        daftar=[w for w,_ in tema.get_topic(j)]
        muncul={w:{i for i,t in enumerate(d.tokens_topik) if w in t} for w in daftar}
        lokasi=d.id_tempat.to_numpy()
        dukung={(a,b):len({lokasi[i] for i in muncul[a] & muncul[b]})
                for a in daftar for b in daftar if a!=b}
        chosen=daftar[:2]
        while len(chosen)<N_KATA:
            def bobot(w):
                # Pertahankan urutan c-TF-IDF bila dukungan sama.
                dasar=1.-daftar.index(w)/len(daftar)
                tier=min(min(dukung[(u,w)] for u in chosen)/6.,1.)
                return dasar + tier
            chosen.append(max([w for w in daftar if w not in chosen],key=bobot))
        result.append(chosen)
    return result


def setara(d, words, size, seed):
    """Diagnostik ukuran sampel, bukan penyesuaian model atau pemilihan kata."""
    rng=np.random.default_rng(seed)
    vocab=sorted({w for row in words for w in row})
    pos={w:i for i,w in enumerate(vocab)}
    m=np.array([[w in doc for w in vocab] for doc in d.tokens_topik],dtype=float)
    i,j=np.array([(pos[a],pos[b]) for row in words for a,b in combinations(row,2)]).T
    values=[]
    for _ in range(100):
        xx=m[rng.choice(len(m),size=size,replace=False)]
        p=(xx.T@xx)/size
        marg=np.diag(p)
        a=p[i,j]
        v=np.full_like(a,-1.)
        ok=(a>0)&(a<1)
        v[ok]=np.log(a[ok]/(marg[i[ok]]*marg[j[ok]]))/(-np.log(a[ok]))
        v[a==1]=0.
        values.append(v.mean())
    return float(np.mean(values))


def klaster(k, seed):
    return KMeans(n_clusters=k,n_init=10,random_state=seed,algorithm="lloyd")


def proyeksi():
    return PCA(n_components=DIM,svd_solver="covariance_eigh")


def latih(d,x,k):
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    vocab=kosakata(d)
    perlu(len(vocab)>k*N_KATA,"Kosakata train tidak cukup")
    vectorizer=CountVectorizer(vocabulary=vocab,tokenizer=istilah,token_pattern=None,lowercase=False)
    topic=BERTopic(umap_model=proyeksi(),hdbscan_model=klaster(k,SEED),
                   vectorizer_model=vectorizer,ctfidf_model=ClassTfidfTransformer(),
                   top_n_words=10,calculate_probabilities=False,verbose=False)
    labels,_=topic.fit_transform(d.dok.tolist(),embeddings=x)
    y=np.asarray(labels)
    perlu(np.array_equal(np.unique(y),np.arange(k)),"Jumlah topik aktual tidak sesuai")
    words=[[w for w,_ in topic.get_topic(i)[:N_KATA]] for i in range(k)]
    centers=topic.hdbscan_model.cluster_centers_
    mapping=topic.topic_mapper_.get_mappings(original_topics=True)
    order=np.argsort([mapping[j] for j in range(k)])
    sem=normalize(np.stack([x[y==j].mean(0) for j in range(k)]))
    sim=np.einsum("ij,ij->i",x,sem[y])
    gate=np.array([max(.35,float(np.quantile(sim[y==j],.05))) for j in range(k)])
    pack=dict(mean=topic.umap_model.mean_,components=topic.umap_model.components_,
              pusat=centers[order],semantik=sem,ambang=gate)
    pred,_,_=keputusan(x,pack)
    perlu(np.array_equal(y[pred!=-1],pred[pred!=-1]),"Urutan pusat dan ID topik tidak sinkron")
    return topic,pack,words


def ulangi(d,x,k):
    models=[]
    groups=np.sort(d.id_tempat.unique())
    for seed in ULANG:
        g=np.random.default_rng(seed).choice(groups,size=round(.90*len(groups)),replace=False)
        fit=x[d.id_tempat.isin(g).to_numpy()]
        pc=proyeksi().fit(fit)
        km=klaster(k,seed).fit(pc.transform(fit))
        models.append((pc,km))
    return models


def nilai(d,x,tema,pack,words,rep):
    y=np.asarray(tema.transform(d.dok.tolist(),embeddings=x)[0])
    assigned,score,cut=keputusan(x,pack)
    perlu(np.array_equal(assigned,np.where(score>=cut,y,-1)),"Transformasi BERTopic dan proyeksi berbeda")
    ari=[float(adjusted_rand_score(y,km.predict(pc.transform(x)))) for pc,km in rep]
    koherensi,dukung=npmi(words,d.tokens_topik)
    return dict(npmi=koherensi,dukungan=dukung,cakupan=float((assigned>=0).mean()),
                cos=float(score.mean()),ari=float(np.mean(ari)),ari77=ari[0],ari109=ari[1],
                konsentrasi=float(np.bincount(y).max()/len(y))),assigned


def latih_fold(d,x,f):
    roles=bagian(d,f)
    tr,va,ou=(roles[j] for j in ("train","val","outer"))
    train,val=d.iloc[tr],d.iloc[va]
    groups=[set(d.iloc[ix].id_tempat) for ix in (tr,va,ou)]
    perlu(all(a.isdisjoint(b) for a,b in combinations(groups,2)),"Irisan tempat")
    daftar=[]
    for k in JUMLAH:
        tema,pack,words=latih(train,x[tr],k)
        rep=ulangi(train,x[tr],k)
        fit,_=nilai(train,x[tr],tema,pack,words,rep)
        valid,_=nilai(val,x[va],tema,pack,words,rep)
        for metode,ws in [("asli",words),("lintas_tempat",kata_stabil(train,tema,k))]:
            for sampel,metrics in [(train,fit),(val,valid)]:
                metrics["npmi"],metrics["dukungan"]=npmi(ws,sampel.tokens_topik)
            diversity=len({w for wlist in ws for w in wlist})/(k*N_KATA)
            score=(valid["npmi"]+.20*valid["ari"]+.10*diversity+.10*valid["cakupan"]
                   -.5*abs(fit["npmi"]-valid["npmi"])-.2*max(0.,valid["konsentrasi"]-.45))
            row=dict(fold=f,k=k,metode=metode,n_latih=len(tr),n_val=len(va),n_luar=len(ou),
                     tempat_latih=len(groups[0]),tempat_val=len(groups[1]),tempat_luar=len(groups[2]),
                     diversitas=diversity,skor=score,terpilih=False)
            for role,met in [("latih",fit),("val",valid)]:
                row.update({key+"_"+role:v for key,v in met.items()})
            daftar.append((row,tema,pack,ws,rep))
            print(f"F{f} k={k} {metode} NPMI {fit['npmi']:.3f}/{valid['npmi']:.3f}",flush=True)
    winner=max(daftar,key=lambda item:(item[0]["skor"],-item[0]["k"]))
    winner[0]["terpilih"]=True
    w=winner[0].copy()
    luar,assigned=nilai(d.iloc[ou],x[ou],*winner[1:])
    w.update({key+"_luar":v for key,v in luar.items()})
    w["gap_npmi"]=abs(w["npmi_latih"]-w["npmi_luar"])
    w["gap_cos"]=abs(w["cos_latih"]-w["cos_luar"])
    w["npmi_setara"]=setara(train,winner[3],len(ou),SEED+f)
    w["gap_setara"]=abs(w["npmi_setara"]-w["npmi_luar"])
    awal=max([z for z in daftar if z[0]["metode"]=="asli"],key=lambda z:z[0]["skor"])
    w["k_awal"]=awal[0]["k"]
    w["npmi_awal"]=npmi(awal[3],d.iloc[ou].tokens_topik)[0]
    w["gap_awal"]=abs(awal[0]["npmi_latih"]-w["npmi_awal"])
    oof=d.iloc[ou][["id_ulasan","id_tempat","y"]].copy()
    oof["fold"],oof["topik_fold"]=f,assigned
    print(f"Pilihan {f}, k={w['k']}. NPMI luar {w['npmi_luar']:.3f}, ARI {w['ari_luar']:.3f}",flush=True)
    return w,[z[0] for z in daftar],oof


LABEL={
    ("enak","makanan","ayam"):"Menu dan cita rasa",
    ("enak","mantap","terbaik"):"Pujian singkat",
    ("tempat","nyaman","enak"):"Kenyamanan tempat",
    ("dokter","ramah","baik"):"Layanan kesehatan",
    ("tidak","lama","jam"):"Waktu tunggu dan layanan",
    ("pelayanan","ramah","bagus"):"Keramahan staf",
}


def peta(d,x,k,meta,metode):
    t,pack,words=latih(d,x,k)
    if metode=="lintas_tempat":
        words=kata_stabil(d,t,k)
    assignment,sims,cuts=keputusan(x,pack)
    pack["sidik"]=np.array(meta["encoder"])
    np.savez_compressed(PRIVAT/"proyeksi.npz",**pack)
    secret=d[["id_ulasan","id_tempat","y"]].copy()
    secret["topik"],secret["kosinus"],secret["ambang"]=assignment,sims,cuts
    secret.to_csv(PRIVAT/"pemetaan.csv",index=False,lineterminator="\n")
    rows=[]
    for j in [*range(k),-1]:
        sub=secret[secret.topik==j]
        cnt=np.bincount(sub.y,minlength=3)
        raw=[] if j<0 else [w for w,_ in t.get_topic(j)]
        kata=[] if j<0 else list(dict.fromkeys(words[j]+raw))[:8]
        nama="Perlu tinjauan" if j<0 else LABEL.get(tuple(raw[:3])," · ".join(kata[:3]).capitalize())
        rows.append(dict(topik=j,nama=nama,kata=", ".join(kata),n=len(sub),
                         tempat=sub.id_tempat.nunique(),negatif=cnt[0],netral=cnt[1],positif=cnt[2],
                         proporsi_tempat_terbesar=float(sub.id_tempat.value_counts(normalize=True).max()) if len(sub) else 0.))
    return pd.DataFrame(rows)


def putusan(hasil):
    alasan=[]
    for key,limit in BATAS.items():
        metric=hasil[key]
        if key in {"gap_npmi","gap_cos","konsentrasi_luar"}:
            gagal=metric>limit
        else:
            gagal=metric<limit
        if gagal:
            alasan.append(f"{key} = {metric:.3f} di luar kriteria {limit:.2f}".replace(".",","))
    return alasan


def run():
    start=time.perf_counter()
    d,x,m=baca()
    d["tokens_topik"]=d.dok.map(lambda text:set(istilah(text)))
    PRIVAT.mkdir(exist_ok=True,parents=True)
    PUBLIK.mkdir(exist_ok=True,parents=True)
    rows,grid,out=[],[],[]
    for f in range(1,6):
        w,options,oof=latih_fold(d,x,f)
        rows.append(w)
        grid.extend(options)
        out.append(oof)
    eva=pd.DataFrame(rows)
    oof=pd.concat(out,ignore_index=True)
    perlu(oof.id_ulasan.is_unique and set(oof.id_ulasan)==set(d.id_ulasan),"Cakupan OOF tidak lengkap")
    oof.to_csv(PRIVAT/"luar.csv",index=False,lineterminator="\n")
    cakupan=[]
    for label,nama in enumerate(("1–2 bintang","3 bintang","4–5 bintang")):
        group=oof.loc[oof.y==label]
        cakupan.append(dict(rating=nama,n=len(group),tempat=group.id_tempat.nunique(),
                            terpetakan=int(group.topik_fold.ge(0).sum()),
                            tinjau=int(group.topik_fold.lt(0).sum()),
                            cakupan=float(group.topik_fold.ge(0).mean())))
    pd.DataFrame(cakupan).to_csv(PUBLIK/"cakupan.csv",index=False,lineterminator="\n")
    eva.to_csv(PUBLIK/"evaluasi.csv",index=False,lineterminator="\n")
    pd.DataFrame(grid).to_csv(PUBLIK/"seleksi.csv",index=False,lineterminator="\n")
    k,metode=sorted(Counter(zip(eva.k,eva.metode)).items(),key=lambda x:(-x[1],x[0]))[0][0]
    k=int(k)
    tabel=peta(d,x,k,m,metode)
    tabel.to_csv(PUBLIK/"topik.csv",index=False,lineterminator="\n")
    ring=dict(n=len(d),tempat=d.id_tempat.nunique(),k_final=k,metode=metode,n_awal=m["n_awal"],
              duplikat=m["duplikat"],kosong=m["kosong"],model=m["model"],revisi=m["revisi"],
              panjang=m["panjang"],dimensi=m["dimensi"],pca=DIM,seed=SEED,ulangan=ULANG,
              kandidat=JUMLAH,batas=BATAS,review_final=int(tabel[tabel.topik<0].n.sum()),
              paket={k:version(k) for k in ("bertopic","scikit-learn","sentence-transformers","torch","numpy","scipy")})
    for key in list(BATAS)+["npmi_latih","npmi_val","cos_latih","cos_luar","cakupan_latih","cakupan_val",
                            "npmi_awal","gap_awal","npmi_setara","gap_setara"]:
        ring[key]=float(eva[key].mean())
        ring[key+"_sd"]=float(eva[key].std(ddof=1))
    ring["alasan"]=putusan(ring)
    ring["status"]="Perlu evaluasi lanjutan" if ring["alasan"] else "Rata-rata memenuhi kriteria internal"
    for key,direction,explain in [("gap_npmi","gt","Selisih NPMI melebihi batas"),
                                  ("npmi_luar","lt","Koherensi luar di bawah batas"),
                                  ("diversitas","lt","Keragaman kata kunci di bawah batas")]:
        lemah=eva.loc[getattr(eva[key],direction)(BATAS[key]),"fold"]
        if len(lemah):
            ring["alasan"].append(f"{explain} pada fold "+", ".join(map(str,lemah))+".")
    ring["cakupan_gabungan"]=float(oof.topik_fold.ge(0).mean())
    simpan(PUBLIK/"ringkasan.json",ring)
    print(tabel.to_string(index=False))
    print(ring["status"],ring["alasan"],round(time.perf_counter()-start,1),"detik")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
