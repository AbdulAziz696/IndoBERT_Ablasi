"""Cegah resume jika sumber, keanggotaan fold atau versi pustaka berganti."""
import hashlib
from importlib.metadata import version
import json
import platform

from data_dev import LOKAL, muat, perlu
from mesin import direktori_model


def identitas(model=None):
    config,bobot=direktori_model(model)
    df=muat()
    columns=["id_ulasan","id_tempat","teks","y"]+[f"fold_{f}" for f in range(1,6)]
    # DataFrame ini hanya memuat 11.251 baris dalam daftar pengembangan.
    h=hashlib.sha256(df[columns].to_csv(index=False,lineterminator="\n").encode())
    files={}
    for path in [bobot/"model.safetensors",config/"config.json",config/"tokenizer.json",
                 config/"tokenizer_config.json",config/"vocab.txt",config/"special_tokens_map.json"]:
        if path.is_file():
            with path.open("rb") as f:
                files[path.name]=hashlib.file_digest(f,"sha256").hexdigest()
    pkgs=["numpy","pandas","pyarrow","scipy","scikit-learn","torch","transformers","safetensors","tokenizers"]
    return dict(n=len(df),tempat=df.id_tempat.nunique(),data_dev=h.hexdigest(),base=files,
                python=platform.python_version(),pustaka={p:version(p) for p in pkgs})


def cocok(model=None):
    path=LOKAL/"sumber.json"
    baru=identitas(model)
    if path.exists():
        lama=json.loads(path.read_text(encoding="utf8"))
        perlu(lama==baru,"Data pengembangan, model atau dependensi berubah. Gunakan salinan kode bersih.")
    else:
        LOKAL.mkdir(exist_ok=True)
        path.write_text(json.dumps(baru,indent=2),encoding="utf8")
    return baru


if __name__=="__main__":
    print(cocok()["n"],"ulasan pengembangan terverifikasi")
