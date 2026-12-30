"""Kalibrasi bertingkat dari logit tersimpan. Tidak melatih model atau membaca uji akhir."""
from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
KELAS = np.array(["Negatif", "Netral", "Positif"])
KODE = np.arange(3)
Z = ["z0", "z1", "z2"]
INPUT = ["id_ulasan", "id_tempat", "y", "fold", *Z]
FAKTOR = (1.0, 0.8, 1.25, 2/3, 1.5, 0.5, 2.0, 2.5, 3.0)
N_FOLD = 5
P0, P1, P2, P3 = "P0_raw", "P1_temperature", "P2_neutral", "P3_temperature_neutral"


@dataclass(frozen=True)
class Aturan:
    nama: str
    suhu: float = 1.
    faktor: float = 1.

    def logp(self, z: np.ndarray) -> np.ndarray:
        # T positif mempertahankan argmax jika faktor netral sama dengan satu.
        return log_softmax(z / self.suhu + [0., np.log(self.faktor), 0.], axis=1)


def baca(folder: Path, f: int, peran: str) -> pd.DataFrame:
    if peran not in {"train", "val", "outer"}:
        raise ValueError("Hanya tiga peran pengembangan yang diperbolehkan")
    path = folder/f"fold_{f}"/f"{peran}.csv"
    df = pd.read_csv(path, usecols=INPUT, dtype={"id_ulasan": str, "id_tempat": str})
    if (df.isna().any().any() or not df.id_ulasan.is_unique or not df.fold.eq(f).all()
            or not np.isfinite(df[Z].to_numpy(float)).all() or set(df.y) != set(KODE)):
        raise ValueError(f"Periksa logit, kelas, ID dan nomor fold di {path}")
    return df


def cek_peran(bagian: dict[str, pd.DataFrame]) -> None:
    for k in ("id_ulasan", "id_tempat"):
        muncul = set()
        for peran, df in bagian.items():
            nilai = set(df[k])
            if nilai & muncul:
                raise ValueError(f"Irisan {k} pada {peran}")
            muncul.update(nilai)


def nll(lp: np.ndarray, y: np.ndarray) -> float:
    return float(-lp[np.arange(len(y)), y].mean())


def f1_kelas(y: np.ndarray, pred: np.ndarray):
    return precision_recall_fscore_support(y, pred, labels=KODE, average=None, zero_division=0)


def suhu_optimal(z: np.ndarray, y: np.ndarray) -> float:
    def target(t):
        return nll(Aturan(P1, suhu=t).logp(z), y)
    hasil = minimize_scalar(target, bounds=(.25, 4.), method="bounded", options={"xatol": 1e-7})
    if not hasil.success or not np.isfinite(hasil.fun):
        raise RuntimeError("Optimasi suhu gagal")
    return float(min([1., hasil.x, .25, 4.], key=target))


def pilih_faktor(z: np.ndarray, y: np.ndarray, nama: str, suhu: float, fold: int):
    tabel = []
    for k in FAKTOR:
        a = Aturan(nama, suhu, k)
        pred = a.logp(z).argmax(axis=1)
        f1 = f1_kelas(y, pred)[2]
        tabel.append(dict(fold=fold, name=nama, temperature=suhu, factor=k,
                          logit_shift=np.log(k), val_f1=f1.mean(), val_f1_neu=f1[1]))
    # Daftar dimulai di satu, lalu naik menurut besar absolut pergeseran logit.
    best = max(tabel, key=lambda r: r["val_f1"])
    for r in tabel:
        r["selected"] = (r is best)
    return Aturan(nama, suhu, best["factor"]), tabel


def pasang(val: pd.DataFrame, f: int):
    """Satu-satunya fungsi pemilihan parameter, menerima validasi internal saja."""
    z, y = val[Z].to_numpy(float), val.y.to_numpy(int)
    suhu = suhu_optimal(z, y)
    netral, grid_a = pilih_faktor(z, y, P2, 1., f)
    gabung, grid_b = pilih_faktor(z, y, P3, suhu, f)
    return [Aturan(P0), Aturan(P1, suhu), netral, gabung], grid_a + grid_b


def ukur(y: np.ndarray, lp: np.ndarray):
    pred = lp.argmax(axis=1)
    f1 = f1_kelas(y, pred)[2]
    return dict(f1_neg=f1[0], f1_neu=f1[1], f1_pos=f1[2], f1_macro=f1.mean(),
                loss=nll(lp, y), accuracy=accuracy_score(y, pred))


def keandalan(prob: np.ndarray, benar: np.ndarray, nama: str, target: str):
    """ECE dengan 10 interval tetap. Batas kiri termasuk, nilai 1 ada di bin terakhir."""
    idx = np.minimum((10 * prob).astype(int), 9)
    tabel = []
    ece = 0.
    for i in range(10):
        ix = idx == i
        n = int(ix.sum())
        if not n:
            continue
        conf, hit = prob[ix].mean(), benar[ix].mean()
        ece += abs(conf - hit)*n/len(prob)
        tabel.append(dict(name=nama, target=target, lo=i/10, hi=(i+1)/10, n=n,
                          prob_mean=conf, observed_rate=hit))
    return ece, tabel


def excel_aman(s: str) -> str:
    # Lindungi kolom ID teks dari evaluasi sebagai formula saat CSV dibuka.
    s = str(s)
    return "'" + s if s.startswith(("\n", "\r", "\t")) or s.lstrip().startswith(("=", "+", "-", "@")) else s


def laporan(frame: pd.DataFrame, lp: np.ndarray, nama: str, margin_review: float):
    p, y = np.exp(lp), frame.y.to_numpy(int)
    pred = lp.argmax(axis=1)
    urut = np.sort(p, axis=1)
    margin = urut[:, -1] - urut[:, -2]
    review = margin < margin_review
    ok = ~review
    benar = pred == y
    oof = frame[["id_ulasan", "id_tempat", "fold", "y"]].copy()
    for k in ["id_ulasan", "id_tempat"]:
        oof[k] = oof[k].map(excel_aman)
    oof["aktual"], oof["pred"], oof["prediksi"] = KELAS[y], pred, KELAS[pred]
    for i, kelas in enumerate(KELAS):
        oof["p_"+kelas.lower()] = p[:, i]
    oof["margin"], oof["needs_review"] = margin, review
    oof["hasil_laporan"] = np.where(review, "needs_review", KELAS[pred])
    statistik = dict(name=nama, margin_cut=margin_review, n=len(y), n_review=int(review.sum()),
                     n_retained=int(ok.sum()), coverage=ok.mean(),
                     retained_risk=(~benar[ok]).mean() if ok.any() else np.nan,
                     retained_accuracy=benar[ok].mean() if ok.any() else np.nan,
                     reviewed_error_rate=(~benar[review]).mean() if review.any() else np.nan,
                     coverage_neg=ok[y == 0].mean(), coverage_neu=ok[y == 1].mean(),
                     coverage_pos=ok[y == 2].mean())
    return oof, statistik


def simpan(rows, file: Path):
    pd.DataFrame(rows).to_csv(file, index=False, encoding="utf-8-sig")


def jalankan(sumber: Path, folder: Path, lokal: Path, margin_review: float = .15):
    if not 0. <= margin_review <= 1.:
        raise ValueError("Batas margin harus di antara 0 dan 1")
    folder.mkdir(parents=True, exist_ok=True)
    lokal.mkdir(parents=True, exist_ok=True)
    aturan, grid = {}, []
    # Kunci semua parameter sebelum membaca logit evaluasi luar.
    for f in range(1, N_FOLD + 1):
        aturan[f], tabel = pasang(baca(sumber, f, "val"), f)
        grid.extend(tabel)

    fold_rows, daftar = [], {a.nama: [] for a in aturan[1]}
    ref = None
    semua = []
    for f, kandidat in aturan.items():
        bagian = {r: baca(sumber, f, r) for r in ("train", "val", "outer")}
        cek_peran(bagian)
        identitas = pd.concat(bagian.values())[["id_ulasan", "id_tempat", "y"]].sort_values(
            "id_ulasan").reset_index(drop=True)
        if ref is None:
            ref = identitas
        else:
            pd.testing.assert_frame_equal(identitas, ref)
        semua.append(bagian["outer"][["id_ulasan", "id_tempat", "fold", "y"]])
        for a in kandidat:
            row = dict(name=a.nama, fold=f, temperature=a.suhu, factor=a.faktor,
                       logit_shift=np.log(a.faktor))
            for peran, d in bagian.items():
                lp = a.logp(d[Z].to_numpy(float))
                if peran == "outer":
                    daftar[a.nama].append(lp)
                s = ukur(d.y.to_numpy(int), lp)
                row[f"{peran}_n"] = len(d)
                row.update({f"{peran}_{k}": v for k, v in s.items()})
            row["gap"] = row["train_f1_macro"] - row["val_f1_macro"]
            row["gap_outer"] = row["train_f1_macro"] - row["outer_f1_macro"]
            fold_rows.append(row)

    data = pd.concat(semua, ignore_index=True)
    if (not data.id_ulasan.is_unique or set(data.id_ulasan) != set(ref.id_ulasan)
            or data.groupby("id_tempat").fold.nunique().max() != 1):
        raise ValueError("Setiap ulasan dan tempat harus masuk tepat satu fold luar")
    y = data.y.to_numpy(int)
    per_fold = pd.DataFrame(fold_rows)
    ringkas, kelas, matriks, kalib, bins, selektif = [], [], [], [], [], []
    for nama, blok in daftar.items():
        m = per_fold[per_fold.name == nama]
        lp = np.vstack(blok)
        pred, p = lp.argmax(axis=1), np.exp(lp)
        s = ukur(y, lp)
        ringkas.append(dict(name=nama, f1_neg=s["f1_neg"], f1_neu=s["f1_neu"],
                            f1_pos=s["f1_pos"], f1_macro=s["f1_macro"],
                            train_f1=m.train_f1_macro.mean(), val_f1=m.val_f1_macro.mean(),
                            gap=m.gap.mean(), outer_mean=m.outer_f1_macro.mean(),
                            outer_sd=m.outer_f1_macro.std(ddof=1),
                            loss=s["loss"], accuracy=s["accuracy"]))
        prec, rec, f1, n = f1_kelas(y, pred)
        cm = confusion_matrix(y, pred, labels=KODE)
        for i, label in enumerate(KELAS):
            kelas.append(dict(name=nama, kelas=label, n=n[i], precision=prec[i],
                              recall=rec[i], f1=f1[i]))
            matriks.append(dict(name=nama, aktual=label, **dict(zip(KELAS, cm[i]))))
        ece, bin_a = keandalan(p.max(axis=1), pred == y, nama, "kelas_terpilih")
        ece_netral, bin_b = keandalan(p[:, 1], y == 1, nama, "netral")
        bins.extend(bin_a + bin_b)
        kalib.append(dict(name=nama, n=len(y), nll=s["loss"], ece=ece, ece_neu=ece_netral,
                          brier=np.square(p - np.eye(3)[y]).sum(axis=1).mean()))
        oof, seleksi = laporan(data, lp, nama, margin_review)
        selektif.append(seleksi)
        simpan(oof, lokal/f"oof_{nama}.csv")
    for nama, rows in [("grid_validasi", grid), ("per_fold", per_fold), ("ringkas", ringkas),
                       ("per_kelas", kelas), ("matriks", matriks), ("kalibrasi", kalib),
                       ("bin", bins), ("selektif", selektif)]:
        simpan(rows, folder/f"{nama}.csv")
    print(pd.DataFrame(ringkas).to_string(index=False))
    return pd.DataFrame(ringkas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sumber", type=Path, default=ROOT/"lokal/lama")
    ap.add_argument("--hasil", type=Path, default=ROOT/"hasil/kalibrasi")
    ap.add_argument("--lokal", type=Path, default=ROOT/"lokal/kalibrasi")
    ap.add_argument("--margin", type=float, default=.15,
                    help="Ambang needs_review pada laporan. Pakai 0 untuk menonaktifkan.")
    a = ap.parse_args()
    jalankan(a.sumber, a.hasil, a.lokal, a.margin)

