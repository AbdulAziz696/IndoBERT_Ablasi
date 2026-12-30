"""Perbandingan deskriptif semua varian pada ulasan pengembangan."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
from data_dev import HASIL

NAMA = {
    'P0':'Checkpoint lama','P1':'Suhu','P2':'Pergeseran netral','P3':'Suhu + pergeseran',
    'L0':'Entropi silang','L1':'Bobot kelas','L2':'Focal loss','L3':'Ordinal',
    'L4':'Kontras terawasi','L5':'Contoh sulit','R1':'Penghalusan label','R2':'Dropout 0,30',
    'R3':'8 blok beku','R4':'Mean + max',
}
INK,GRAY,LINE = "#142F46","#496478","#DAE4EC"
COLOR = {"P":"#006E91","L":"#137961","R":"#874D9D"}


def gambar(folder):
    d=pd.read_csv(folder/"perbandingan.csv")
    ids=d.name.str[:2]
    palette=[COLOR[x[0]] for x in ids]
    tinggi=len(d)*.43+2.75
    fig=plt.figure(figsize=(13,tinggi),facecolor="white")
    def label(x,y,t,s=11,bold=False,color=INK,align="left"):
        fig.text(x/13,1-y/tinggi,t,ha=align,va="center",color=color,
                 fontsize=s,weight="bold" if bold else "normal")
    label(.35,.36,"Kinerja IndoBERT pada tempat di luar pelatihan",21,True)
    label(.35,.85,"11.251 ulasan dari 475 tempat   •   Setiap ulasan dinilai satu kali pada fold luar.",11,False,GRAY)
    label(.35,1.36,"Eksperimen",12,True)
    top=1.61
    b=len(d)*.43
    for i,code in enumerate(ids):
        y=top+.43*(i+.5)
        label(.35,y,code,11,True,palette[i])
        label(.83,y,NAMA[code],10.5)
    for k,(c,title,limit) in enumerate([("f1_macro","F1 makro ↑",d.f1_macro.iloc[0]+.01),
                                         ("f1_neu","F1 netral ↑",.20),
                                         ("gap_abs","Selisih absolut ↓",.08)]):
        x=3.20+k*3.27
        ax=fig.add_axes([x/13,1-(top+b)/tinggi,2.24/13,b/tinggi])
        label(x,1.36,title,12,True)
        v=d[c]
        xmin=min(.59,v.min()-.01) if k==0 else 0.
        xmax=max([.70,.30,.14][k],v.max()+.01)
        ax.set_xlim(xmin,xmax)
        ax.set_ylim(len(v)-.5,-.5)
        ax.axvline(limit,color="#A0521A",lw=1.4,ls="--")
        ax.axvline(v.iloc[0],color=GRAY,lw=1,ls=":")
        for i,val in enumerate(v):
            ax.plot([xmin,xmax],[i,i],color=LINE,lw=.8)
            ax.scatter([val],[i],c=palette[i],s=52,zorder=5,edgecolors="white",linewidth=.6)
            label(x+2.91,top+.43*(i+.5),f"{val:.4f}".replace(".",","),10.3,False,INK,"right")
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:.2f}".replace(".",",")))
        ax.tick_params(axis="x",labelsize=9,length=0,colors=GRAY)
    label(.35,top+b+.52,"Titik-titik abu-abu menandai P0. Garis putus-putus oranye menandai ambang penyaringan tiap metrik.",10,False,GRAY)
    label(.35,top+b+.85,"Selisih absolut adalah rata-rata |F1 latih − F1 validasi internal|. Nilai kecil dapat disertai F1 netral rendah.",10,False,GRAY)
    fig.savefig(folder/"ablasi.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder",type=Path,default=HASIL)
    gambar(ap.parse_args().folder)
