"""Eksperimen lanjutan balancing halus + ensemble (aditif, tanpa menyentuh data uji akhir)."""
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
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

from balancing_latih import PRIVAT_BAL, PUBLIK_BAL, latih_satu
from banding import Bootstrap
from data_dev import LOKAL, muat
from mesin import Konfigurasi, Mesin, model_dasar
from objektif import Varian

EKSPERIMEN_V2 = {
    "B4_soft_over_reg": dict(
        var=Varian(loss="ce", weight=False, freeze=8, dropout=0.30, classifier_dropout=0.40,
                   smoothing=0.03, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.85,
                   epochs=4, patience=2, seed=42),
        over_neg=1.25,
        over_neu=2.5,
    ),
    "B5_soft_over_ord": dict(
        var=Varian(loss="ordinal", weight=False, freeze=8, dropout=0.30, classifier_dropout=0.40,
                   smoothing=0.0, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.85,
                   epochs=4, patience=2, seed=77),
        over_neg=1.25,
        over_neu=2.5,
    ),
}


def load_oof(path_list: list, ref: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = pd.concat([pd.read_csv(p) for p in path_list], ignore_index=True)
    if "p_negatif" in x.columns:
        x = x.rename(columns={"p_negatif": "p0", "p_netral": "p1", "p_positif": "p2"})
    m = ref.merge(x[["id_ulasan", "id_tempat", "fold", "y", "p0", "p1", "p2"]],
                  on=["id_ulasan", "id_tempat", "fold", "y"], validate="1:1")
    p = m[["p0", "p1", "p2"]].to_numpy(float)
    return p / p.sum(1, keepdims=True), m["fold"].to_numpy()


def main() -> None:
    PUBLIK_BAL.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Latih B4 & B5
    var0 = EKSPERIMEN_V2["B4_soft_over_reg"]["var"]
    cfg0 = Konfigurasi(freeze=var0.freeze, dropout=var0.dropout, classifier_dropout=var0.classifier_dropout)
    net, tok = model_dasar(cfg0, None, device)
    m = Mesin(net, muat(tok), cfg0, device)
    del net

    rows_single = []
    for nama, spec in EKSPERIMEN_V2.items():
        fold_rows = []
        for f in range(1, 6):
            fold_rows.append(latih_satu(m, nama, f, spec))
        oof = pd.concat([pd.read_csv(PRIVAT_BAL / nama / f"fold_{f}" / "outer.csv") for f in range(1, 6)], ignore_index=True)
        yt, yp = oof.y.to_numpy(), oof.pred.to_numpy()
        pr = oof[["p0", "p1", "p2"]].to_numpy(float)
        pr = pr / pr.sum(1, keepdims=True)
        _, _, f1s, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2], zero_division=0, average=None)
        gaps = np.array([r["gap"] for r in fold_rows])
        outers = np.array([r["outer_f1"] for r in fold_rows])
        rows_single.append({
            "name": nama, "loss_type": spec["var"].loss, "over_neg": spec["over_neg"], "over_neu": spec["over_neu"],
            "f1_neg": float(f1s[0]), "f1_neu": float(f1s[1]), "f1_pos": float(f1s[2]), "f1_macro": float(f1s.mean()),
            "accuracy": float(accuracy_score(yt, yp)), "train_f1": float(np.mean([r["train_f1"] for r in fold_rows])),
            "val_f1": float(np.mean([r["val_f1"] for r in fold_rows])), "gap": float(gaps.mean()),
            "gap_abs": float(np.abs(gaps).mean()), "outer_sd": float(outers.std(ddof=1)),
            "loss": float(log_loss(yt, pr, labels=[0, 1, 2])),
        })

    df_s = pd.DataFrame(rows_single)
    df_s.to_csv(PUBLIK_BAL / "perbandingan_balancing_v2.csv", index=False, encoding="utf-8-sig")
    print("\n=== BALANCING HALUS (B4 & B5) ===")
    print(df_s[["name", "f1_neg", "f1_neu", "f1_pos", "f1_macro", "accuracy", "gap_abs", "outer_sd", "loss"]].round(4).to_string(index=False))

    # 2. Evaluasi ensemble dengan P0_raw sebagai acuan bootstrap
    df_dev = muat()
    ref = df_dev[["id_ulasan", "id_tempat", "y"]].copy()
    ref["fold"] = np.argmax(df_dev[[f"fold_{i}" for i in range(1, 6)]].eq("outer").to_numpy(), axis=1) + 1
    ref = ref.sort_values("id_ulasan").reset_index(drop=True)
    y = ref.y.to_numpy()
    bs = Bootstrap(ref)

    p0, folds_arr = load_oof([LOKAL / "kalibrasi" / "oof_P0_raw.csv"], ref)
    pred_p0 = p0.argmax(1)
    boot_p0 = bs.skor(pred_p0)
    f1_p0_folds = np.array([f1_score(y[folds_arr == f], pred_p0[folds_arr == f], average="macro") for f in range(1, 6)])
    _, _, f1_p0, _ = precision_recall_fscore_support(y, pred_p0, labels=[0, 1, 2], zero_division=0, average=None)
    nll_p0 = log_loss(y, p0, labels=[0, 1, 2])

    M = {}
    for n in ("B1_oversample_ce", "B2_oversample_ord", "B4_soft_over_reg", "B5_soft_over_ord"):
        M[n], _ = load_oof([PRIVAT_BAL / n / f"fold_{f}" / "outer.csv" for f in range(1, 6)], ref)
    v2_root = LOKAL.parents[1] / "IndoBERT_Eksperimen_v2" / "lokal" / "model"
    for n in ("R3_ref", "E1_f8_reg", "E6_f8_ord_reg", "E7_f8_ord_lr3"):
        if all((v2_root / n / f"fold_{f}" / "outer.csv").is_file() for f in range(1, 6)):
            M[n], _ = load_oof([v2_root / n / f"fold_{f}" / "outer.csv" for f in range(1, 6)], ref)

    kandidat = {
        "Ens(B1+B4+B5)": ["B1_oversample_ce", "B4_soft_over_reg", "B5_soft_over_ord"],
        "Ens(B1+E6+E7)": ["B1_oversample_ce", "E6_f8_ord_reg", "E7_f8_ord_lr3"],
        "Ens(B1+B4+E7)": ["B1_oversample_ce", "B4_soft_over_reg", "E7_f8_ord_lr3"],
        "Ens(B1+R3+E6)": ["B1_oversample_ce", "R3_ref", "E6_f8_ord_reg"],
        "Ens(B1+R3+E6+E7)": ["B1_oversample_ce", "R3_ref", "E6_f8_ord_reg", "E7_f8_ord_lr3"],
        "Ens(B1+B2+R3+E6)": ["B1_oversample_ce", "B2_oversample_ord", "R3_ref", "E6_f8_ord_reg"],
    }

    rows_ens = []
    for name, members in kandidat.items():
        if not all(k in M for k in members):
            continue
        p = np.mean([M[k] for k in members], axis=0)
        p = p / p.sum(1, keepdims=True)
        pred = p.argmax(1)
        _, _, f1s, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0, average=None)
        folds_f1 = np.array([f1_score(y[folds_arr == f], pred[folds_arr == f], average="macro") for f in range(1, 6)])
        boot = bs.skor(pred)
        lo, hi = np.quantile(boot - boot_p0, [0.025, 0.975])
        nll = float(log_loss(y, p, labels=[0, 1, 2]))
        fn = int((folds_f1 > f1_p0_folds + 1e-10).sum())
        lolos = bool(
            f1s.mean() >= f1_p0.mean() + 0.01
            and f1s[1] >= 0.20
            and fn >= 4
            and f1s[0] >= f1_p0[0] - 0.01
            and f1s[2] >= f1_p0[2] - 0.01
            and lo > 0
            and nll <= nll_p0 + 0.01
        )
        rows_ens.append({
            "name": name, "f1_neg": float(f1s[0]), "f1_neu": float(f1s[1]), "f1_pos": float(f1s[2]),
            "f1_macro": float(f1s.mean()), "delta_vs_p0": float(f1s.mean() - f1_p0.mean()),
            "outer_sd": float(folds_f1.std(ddof=1)), "nll": nll, "fold_naik": fn,
            "ci_low": float(lo), "ci_high": float(hi), "lolos_all": lolos,
        })

    df_e = pd.DataFrame(rows_ens).sort_values("f1_macro", ascending=False)
    df_e.to_csv(PUBLIK_BAL / "ensemble_final.csv", index=False, encoding="utf-8-sig")
    print("\n=== ENSEMBLE BALANCING + GOOD FITTING ===")
    print(df_e.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
