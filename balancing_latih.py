"""Eksperimen balancing kelas IndoBERT (aditif, tidak mengubah hasil/model sebelumnya).

Membandingkan 3 strategi balancing hanya pada bagian TRAIN tiap fold (val & outer tetap asli):
  - B1_oversample_ce  : Oversampling minoritas (Netral 4x, Negatif 1.5x) + Cross-Entropy
  - B2_oversample_ord : Oversampling minoritas (Netral 4x, Negatif 1.5x) + Loss Ordinal
  - B3_weight070_ord  : Pembobotan kelas kuat (exponent=0.70) + Loss Ordinal
"""
from __future__ import annotations

import os
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    OMP_NUM_THREADS="2",
    TOKENIZERS_PARALLELISM="false",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
)

import json
import math
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

from data_dev import HASIL, LOKAL, bagian, muat, perlu
from mesin import Konfigurasi, Mesin, acak, bobot_kelas, cpu_trainable, model_dasar, muat_trainable, optimizer_baru
from objektif import Varian, objektif

PRIVAT_BAL = LOKAL / "balancing"
PUBLIK_BAL = HASIL / "balancing"

EKSPERIMEN = {
    "B1_oversample_ce": dict(
        var=Varian(loss="ce", weight=False, freeze=8, dropout=0.25, classifier_dropout=0.35,
                   smoothing=0.02, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.90,
                   epochs=3, patience=1, seed=42),
        over_neg=1.5,
        over_neu=4.0,
    ),
    "B2_oversample_ord": dict(
        var=Varian(loss="ordinal", weight=False, freeze=8, dropout=0.25, classifier_dropout=0.35,
                   smoothing=0.0, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.90,
                   epochs=3, patience=1, seed=42),
        over_neg=1.5,
        over_neu=4.0,
    ),
    "B3_weight070_ord": dict(
        var=Varian(loss="ordinal", weight=True, freeze=8, dropout=0.30, classifier_dropout=0.40,
                   smoothing=0.0, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.70, llrd=0.90,
                   epochs=4, patience=2, seed=77),
        over_neg=1.0,
        over_neu=1.0,
    ),
}


def oversample_indeks(tr: np.ndarray, y: np.ndarray, over_neg: float, over_neu: float, rng: np.random.Generator) -> np.ndarray:
    """Oversample hanya indeks TRAIN; validasi dan outer tidak pernah disentuh."""
    tambahan = [tr]
    for kelas, faktor in ((0, over_neg), (1, over_neu)):
        if faktor <= 1.0:
            continue
        idx_k = tr[y[tr] == kelas]
        extra_n = int(round(len(idx_k) * (faktor - 1.0)))
        if extra_n > 0 and len(idx_k) > 0:
            tambahan.append(rng.choice(idx_k, size=extra_n, replace=True))
    return np.concatenate(tambahan)


def latih_satu(m: Mesin, nama: str, fold: int, spec: dict) -> dict:
    var: Varian = spec["var"]
    cfg = Konfigurasi(
        seed=var.seed, freeze=var.freeze, dropout=var.dropout,
        classifier_dropout=var.classifier_dropout, smoothing=var.smoothing,
        lr=var.lr, weight_decay=var.weight_decay, weight_exponent=var.weight_exponent,
        llrd=var.llrd, epochs=var.epochs, patience=var.patience,
    )
    m.cfg = cfg
    m.var = var
    net = m.net
    roles = bagian(m.df, fold)
    tr_orig, va, outer = roles["train"], roles["val"], roles["outer"]

    acak(cfg.seed + fold)
    rng = np.random.default_rng(cfg.seed + fold)
    muat_trainable(net, m.init_state)

    tr_bal = oversample_indeks(tr_orig, m.y, spec["over_neg"], spec["over_neu"], rng)
    n_steps = math.ceil(len(tr_bal) / cfg.batch)
    opt, sched, params = optimizer_baru(net, cfg, n_steps * cfg.epochs)

    wc = bobot_kelas(m.y[tr_orig], cfg.weight_exponent if var.weight else 0.0)
    weights = np.zeros(len(m.y), dtype=np.float32)
    weights[tr_orig] = wc[m.y[tr_orig]]
    weights_t = torch.as_tensor(weights, device=m.device)

    out_dir = PRIVAT_BAL / nama / f"fold_{fold}"
    rep_dir = PUBLIK_BAL / nama / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "delta.safetensors"

    key, stale, best, history = (float("inf"), 0.0), 0, {}, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        net.bert.embeddings.eval()
        for layer in net.bert.encoder.layer[: cfg.freeze]:
            layer.eval()
        tr_ep = oversample_indeks(tr_orig, m.y, spec["over_neg"], spec["over_neu"], rng)
        order = tr_ep[np.argsort(m.lengths[tr_ep] + rng.uniform(-10, 10, len(tr_ep)))]
        batches = [order[i : i + cfg.batch] for i in range(0, len(order), cfg.batch)]
        rng.shuffle(batches)
        running = torch.zeros((), device=m.device)
        for ix in batches:
            opt.zero_grad(set_to_none=True)
            ids = torch.as_tensor(ix, device=m.device)
            raw, rep = m.representasi(ix)
            loss = objektif(raw, rep, m.labels[ids], weights_t[ids], var)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            sched.step()
            running += loss.detach() * len(ix)

        tl, tf, _ = m.evaluasi(tr_orig)
        vl, vf, _ = m.evaluasi(va, penuh=True)
        # Prioritaskan F1 validasi saat loss tidak memburuk jauh, lalu loss terendah
        score = (vl, -vf)
        row = dict(
            name=nama, fold=fold, epoch=epoch, objective=float(running.item() / len(tr_ep)),
            train_loss=tl, val_loss=vl, train_f1=tf, val_f1=vf, gap=tf - vf,
            lr=sched.get_last_lr()[0], better=score < key, sec=round(time.perf_counter() - t0, 2),
        )
        history.append(row)
        pd.DataFrame(history).to_csv(rep_dir / "epoch.csv", index=False)
        print(f"{nama} F{fold} E{epoch} CE {tl:.4f}/{vl:.4f} F1 {tf:.4f}/{vf:.4f}", flush=True)
        if score < key:
            key, stale, best = score, 0, row.copy()
            save_file(cpu_trainable(net), str(ckpt))
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    muat_trainable(net, load_file(str(ckpt)))
    ol, of, p = m.evaluasi(outer, penuh=True)
    frame = m.df.iloc[outer][["id_ulasan", "id_tempat", "y"]].copy()
    frame["fold"], frame["pred"] = fold, p.argmax(1)
    frame[["p0", "p1", "p2"]] = p
    frame.to_csv(out_dir / "outer.csv", index=False)

    best.update(outer_f1=of, outer_loss=ol, epochs_run=len(history),
                over_neg=spec["over_neg"], over_neu=spec["over_neu"],
                n_train_orig=int(len(tr_orig)), n_train_bal=int(len(tr_bal)))
    (rep_dir / "terpilih.json").write_text(json.dumps(best, indent=2), encoding="utf8")
    return best


def main() -> None:
    PUBLIK_BAL.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    ringkasan = []
    cache_key, m = None, None
    for nama, spec in EKSPERIMEN.items():
        var: Varian = spec["var"]
        ck = (var.freeze, var.dropout, var.classifier_dropout)
        if cache_key != ck:
            cfg = Konfigurasi(freeze=var.freeze, dropout=var.dropout, classifier_dropout=var.classifier_dropout)
            net, tok = model_dasar(cfg, None, device)
            m = Mesin(net, muat(tok), cfg, device)
            del net
            cache_key = ck

        fold_rows = []
        oof_parts = []
        for f in range(1, 6):
            fold_rows.append(latih_satu(m, nama, f, spec))
            oof_parts.append(pd.read_csv(PRIVAT_BAL / nama / f"fold_{f}" / "outer.csv"))

        oof = pd.concat(oof_parts, ignore_index=True)
        y_true = oof.y.to_numpy()
        y_pred = oof.pred.to_numpy()
        probs = oof[["p0", "p1", "p2"]].to_numpy(float)
        probs = probs / probs.sum(1, keepdims=True)
        _, _, f1s, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0, average=None)
        gaps = np.array([r["gap"] for r in fold_rows])
        outers = np.array([r["outer_f1"] for r in fold_rows])
        ringkasan.append({
            "name": nama,
            "f1_neg": float(f1s[0]),
            "f1_neu": float(f1s[1]),
            "f1_pos": float(f1s[2]),
            "f1_macro": float(f1s.mean()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "train_f1": float(np.mean([r["train_f1"] for r in fold_rows])),
            "val_f1": float(np.mean([r["val_f1"] for r in fold_rows])),
            "gap": float(gaps.mean()),
            "gap_abs": float(np.abs(gaps).mean()),
            "outer_sd": float(outers.std(ddof=1)),
            "loss": float(log_loss(y_true, probs, labels=[0, 1, 2])),
            "over_neg": spec["over_neg"],
            "over_neu": spec["over_neu"],
            "weight_exponent": var.weight_exponent,
            "loss_type": var.loss,
        })

    df_res = pd.DataFrame(ringkasan)
    df_res.to_csv(PUBLIK_BAL / "perbandingan_balancing.csv", index=False, encoding="utf-8-sig")
    print("\n=== HASIL EKSPERIMEN BALANCING ===")
    print(df_res[["name", "f1_neg", "f1_neu", "f1_pos", "f1_macro", "accuracy", "gap", "gap_abs", "outer_sd", "loss"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
