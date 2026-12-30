"""Audit kedekatan label dan penambangan contoh sulit khusus subset latih."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
AMBANG_SULIT = 0.35
AMBANG_AUDIT = 0.80
PENGALI = 1.25
JUMLAH_TINJAU = 10


def _pasangan(train: pd.DataFrame, fold: int) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Pilih paling banyak satu tetangga per jangkar. Semua indeks bersifat lokal."""
    if not isinstance(fold, (int, np.integer)) or fold < 1:
        raise ValueError("Nomor fold harus berupa bilangan bulat positif.")
    if f"fold_{fold}" in train and not train[f"fold_{fold}"].eq("train").fillna(False).all():
        raise ValueError("Mining hanya menerima bagian train untuk fold terkait.")
    cols = ["id_ulasan", "id_tempat", "teks", "y"]
    if train[cols].isna().any().any() or not train.id_ulasan.is_unique:
        raise ValueError("Periksa ID duplikat atau kolom yang kosong.")
    if not train.y.isin([0, 1, 2]).all() or not train.teks.str.strip().ne("").all():
        raise ValueError("Label atau teks train tidak valid.")
    # Indeks asli pada DataFrame bisa tidak berurutan. Urutan ID memecah skor seri.
    order = np.argsort(train.id_ulasan.astype(str).to_numpy(), kind="stable")
    labels, places = train.y.to_numpy(), train.id_tempat.to_numpy()
    anchors = order[labels[order] == 1]
    others = order[labels[order] != 1]
    if not len(anchors) or not len(others):
        raise ValueError("Diperlukan contoh netral dan nonnetral pada train.")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
        lowercase=True, sublinear_tf=True, norm="l2", dtype=np.float32,
    )
    x = vectorizer.fit_transform(train.teks.tolist())
    sim = (x[anchors] @ x[others].T).toarray()
    np.clip(sim, 0., 1., out=sim)
    sim[places[anchors, None] == places[None, others]] = -1.
    near = sim.argmax(axis=1)
    # Keluarkan kandidat yang sangat dekat dengan jangkar mana pun dari pembobotan.
    # Pertahankan seluruh pasangan sangat dekat untuk pemeriksaan manual.
    suspicious = sim >= AMBANG_AUDIT
    blocked = suspicious.any(axis=0)
    selected = np.zeros(len(train), dtype=bool)
    rows = []
    ids = train.id_ulasan.to_numpy()
    for i, anchor in enumerate(anchors):
        j = int(near[i])
        score = float(sim[i, j])
        matched = score > 0
        target = others[j]
        eligible = score >= AMBANG_SULIT and not blocked[j]
        if eligible:
            selected[target] = True
        rows.append({
            "id_netral": ids[anchor],
            "id_nonnetral": ids[target] if matched else None,
            "label_nonnetral": int(labels[target]) if matched else None,
            "cosinus": score if matched else None,
            "terdekat": True if matched else False,
            "indikasi_ambigu": score >= AMBANG_AUDIT,
            "usulan_sulit": eligible,
        })
        for extra in np.flatnonzero(suspicious[i]):
            if extra != j:
                target = others[extra]
                rows.append({
                    "id_netral": ids[anchor], "id_nonnetral": ids[target],
                    "label_nonnetral": int(labels[target]), "cosinus": float(sim[i, extra]),
                    "terdekat": False, "indikasi_ambigu": True, "usulan_sulit": False,
                })

    weights = np.ones(len(train), dtype=np.float32)
    weights[selected] = PENGALI
    audit = pd.DataFrame(rows)
    audit["label_nonnetral"] = audit.label_nonnetral.astype("Int64")
    audit["bobot_nonnetral"] = audit.id_nonnetral.map(dict(zip(ids, weights)))
    # Prioritas baca manual tidak memengaruhi pemilihan contoh atau label latih.
    rank = pd.to_numeric(audit.cosinus).rank(ascending=False, method="first")
    audit["prioritas_manual"] = audit.indikasi_ambigu | rank.le(JUMLAH_TINJAU)
    info = {
        "fold": int(fold), "n_train": len(train), "n_netral": len(anchors),
        "ambang_sulit": AMBANG_SULIT, "ambang_audit": AMBANG_AUDIT, "pengali": PENGALI,
        "jangkar_tanpa_kecocokan": int(audit.id_nonnetral.isna().sum()),
        "pasangan_ambigu": int(suspicious.sum()),
        "nonnetral_ambigu_unik": int(blocked.sum()),
        "pasangan_tinjau_manual": int(audit.prioritas_manual.sum()),
        "pasangan_sulit": int(audit.usulan_sulit.sum()),
        "n_sulit_unik": int(selected.sum()),
        "sulit_negatif": int((selected & (labels == 0)).sum()),
        "sulit_positif": int((selected & (labels == 2)).sum()),
    }
    return weights, audit, info


def bobot_sulit(train: pd.DataFrame, fold: int) -> np.ndarray:
    """Kembalikan bobot contoh sesuai urutan input. Tidak mengubah label maupun baris."""
    weights, audit, info = _pasangan(train, fold)
    private, public = ROOT / "lokal/mining", ROOT / "hasil/mining"
    private.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    audit.to_csv(private / f"fold_{fold}.csv", encoding="utf-8-sig", index=False)
    (public / f"fold_{fold}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return weights


if __name__ == "__main__":
    from data_dev import muat

    df = muat()
    for f in range(1, 6):
        latih = df.loc[df[f"fold_{f}"] == "train"]
        w = bobot_sulit(latih, f)
        print(f"Fold {f} memilih {int((w > 1).sum())} contoh sulit dari {len(w)} baris.")
