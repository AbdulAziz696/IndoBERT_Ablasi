"""Ambil logit checkpoint lama untuk validasi internal, latih dan evaluasi luar."""
from __future__ import annotations

import os
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="2",
                  TOKENIZERS_PARALLELISM="false", MKL_NUM_THREADS="2")
import json
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from data_dev import LAMA, LOKAL, muat, bagian, perlu
from mesin import Mesin, Konfigurasi, metrik


@torch.inference_mode()
def ekstrak():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(LAMA/"fold_1", local_files_only=True)
    d = muat(tok)
    for f in range(1,6):
        path = LAMA/f"fold_{f}"
        out = LOKAL/"lama"/f"fold_{f}"
        out.mkdir(parents=True, exist_ok=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, attn_implementation="sdpa",
            use_safetensors=True).to(dev).eval().requires_grad_(False)
        m = Mesin(model, d, Konfigurasi(), dev, cache=False)
        ref = json.loads((path/"selesai.json").read_text(encoding="utf8"))
        for role, ix in bagian(d,f).items():
            order = np.argsort(m.lengths[ix])
            z = torch.cat([m.penuh(ix[order[i:i+48]]) for i in range(0,len(ix),48)])
            z = z[torch.as_tensor(np.argsort(order),device=dev)]
            loss,f1 = metrik(z, m.labels[torch.as_tensor(ix,device=dev)])
            print(f,role,len(ix),loss,f1,flush=True)
            if role != "train" and dev.type=="cuda":
                perlu(abs(loss-ref[role+"_loss"])<1e-4 and
                      abs(f1-ref[role+"_f1_macro"])<1e-4, "Hasil checkpoint tidak konsisten")
            frame = d.iloc[ix][["id_ulasan","id_tempat","y"]].copy()
            frame["fold"] = f
            frame[["z0","z1","z2"]] = z.cpu().numpy()
            frame.to_csv(out/f"{role}.csv",index=False)
        del m,model


if __name__ == "__main__":
    ekstrak()
