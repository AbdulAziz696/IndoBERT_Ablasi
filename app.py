"""Antarmuka Streamlit interaktif untuk inferensi dan evaluasi model IndoBERT ulasan UMKM."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from safetensors.torch import load_file
from scipy.special import log_softmax
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from data_dev import HASIL, LABELS, LAMA, LOKAL, bersihkan, kunci
from kalibrasi import P0, P1, P2, P3, Aturan
from mesin import Konfigurasi, model_dasar, muat_trainable
from objektif import VARIAN, Varian, kepala, logits_kelas

# Gabungkan varian v2, balancing, dan alias kompatibilitas v1 (mis. R3_freeze8 di HF Hub)
SEMUA_VARIAN: dict[str, Varian] = {
    **VARIAN,
    "R3_freeze8": Varian(freeze=8),
    "B1_oversample_ce": Varian(loss="ce", weight=False, freeze=8, dropout=0.25, classifier_dropout=0.35, smoothing=0.02, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.90, epochs=3, patience=1, seed=42),
    "B2_oversample_ord": Varian(loss="ordinal", weight=False, freeze=8, dropout=0.25, classifier_dropout=0.35, smoothing=0.0, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.90, epochs=3, patience=1, seed=42),
    "B4_soft_over_reg": Varian(loss="ce", weight=False, freeze=8, dropout=0.30, classifier_dropout=0.40, smoothing=0.03, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.85, epochs=4, patience=2, seed=42),
    "B5_soft_over_ord": Varian(loss="ordinal", weight=False, freeze=8, dropout=0.30, classifier_dropout=0.40, smoothing=0.0, lr=2.5e-5, weight_decay=0.02, weight_exponent=0.0, llrd=0.85, epochs=4, patience=2, seed=77),
}
from prediksi import putuskan

st.set_page_config(
    page_title="Ulasan UMKM · IndoBERT dan BERTopic",
    page_icon=":material/psychology:",
    layout="wide",
)

INFO_VARIAN: dict[str, dict[str, str]] = {
    "P0_raw": {"label": "P0 · Checkpoint lama", "grup": "Pascaproses (P0–P3)"},
    "P1_temperature": {"label": "P1 · Suhu", "grup": "Pascaproses (P0–P3)"},
    "P2_neutral": {"label": "P2 · Pergeseran netral", "grup": "Pascaproses (P0–P3)"},
    "P3_temperature_neutral": {"label": "P3 · Suhu + pergeseran", "grup": "Pascaproses (P0–P3)"},
    # Varian v1 (tetap dikenali untuk kompatibilitas mundur HF / lokal lama)
    "L0_ce": {"label": "L0 · Entropi silang", "grup": "Fungsi objektif (L0–L5)"},
    "L1_weight": {"label": "L1 · Bobot kelas", "grup": "Fungsi objektif (L0–L5)"},
    "L2_focal": {"label": "L2 · Focal loss", "grup": "Fungsi objektif (L0–L5)"},
    "L3_ordinal": {"label": "L3 · Ordinal", "grup": "Fungsi objektif (L0–L5)"},
    "L4_supcon": {"label": "L4 · Kontras terawasi", "grup": "Fungsi objektif (L0–L5)"},
    "L5_mining": {"label": "L5 · Contoh sulit", "grup": "Fungsi objektif (L0–L5)"},
    "R1_smoothing": {"label": "R1 · Penghalusan label", "grup": "Regularisasi & arsitektur (R1–R4)"},
    "R2_dropout": {"label": "R2 · Dropout 0,30", "grup": "Regularisasi & arsitektur (R1–R4)"},
    "R3_freeze8": {"label": "R3 · 8 blok beku (v1)", "grup": "Regularisasi & arsitektur (R1–R4)"},
    "R4_meanmax": {"label": "R4 · Mean + max", "grup": "Regularisasi & arsitektur (R1–R4)"},
    # Varian v2 (good fitting: regularisasi, LLRD, ordinal, SupCon, multi-seed)
    "R3_ref": {"label": "R3_ref · 8 blok beku (kontrol)", "grup": "v2 · Kontrol & CE"},
    "E1_f8_reg": {"label": "E1 · f8 + reg kuat", "grup": "v2 · Regularisasi & LLRD"},
    "E2_f8_llrd": {"label": "E2 · f8 + LLRD 0,80", "grup": "v2 · Regularisasi & LLRD"},
    "E3_f8_w06": {"label": "E3 · f8 + bobot exp 0,60", "grup": "v2 · Regularisasi & LLRD"},
    "E4_f8_e4": {"label": "E4 · f8 + lr 2e-5 (4 ep)", "grup": "v2 · Regularisasi & LLRD"},
    "E5_f6_reg": {"label": "E5 · f6 + LLRD 0,75", "grup": "v2 · Regularisasi & LLRD"},
    "E6_f8_ord_reg": {"label": "E6 · Ordinal + LLRD 0,85", "grup": "v2 · Ordinal"},
    "E7_f8_ord_lr3": {"label": "E7 · Ordinal lr 3e-5 (s77)", "grup": "v2 · Ordinal"},
    "E8_f8_ord_w06": {"label": "E8 · Ordinal exp 0,60", "grup": "v2 · Ordinal"},
    "E9_f8_supcon_reg": {"label": "E9 · SupCon + reg", "grup": "v2 · SupCon & Multi-seed"},
    "E10_f8_ce_s77": {"label": "E10 · CE seed 77", "grup": "v2 · SupCon & Multi-seed"},
    # Varian balancing minoritas (oversampling di train)
    "B1_oversample_ce": {"label": "B1 · Oversample CE (Netral 0,2946)", "grup": "v3 · Balancing"},
    "B2_oversample_ord": {"label": "B2 · Oversample Ordinal", "grup": "v3 · Balancing"},
    "B4_soft_over_reg": {"label": "B4 · Soft Oversample CE (F1 0,6965)", "grup": "v3 · Balancing"},
    "B5_soft_over_ord": {"label": "B5 · Soft Oversample Ordinal", "grup": "v3 · Balancing"},
}

WARNA_KELAS = {
    "Negatif": "#dc2626",
    "Netral": "#d97706",
    "Positif": "#16a34a",
}

CONTOH_ULASAN = {
    "Positif": "Pelayanan sangat ramah, tempatnya bersih dan nyaman, makanannya juga enak. Pasti balik lagi!",
    "Netral": "Tempatnya lumayan oke untuk mampir sebentar, rasa standar sesuai harga, parkir agak sempit.",
    "Negatif": "Menunggu terlalu lama padahal sepi, pesanan salah dan stafnya kurang responsif saat ditegur.",
    "Campuran": "Rasanya enak sih, cuma antreannya panjang banget dan tempat duduknya kurang banyak.",
    "Bintang eksplisit": "Rating 5/5 bintang ⭐⭐⭐⭐⭐ barang sampai cepat, pengemasan rapi, sangat memuaskan!",
}


# ---------------------------------------------------------------------------
# Pemuatan data & model (dengan caching)
# ---------------------------------------------------------------------------
@st.cache_data
def muat_tabel_hasil() -> dict:
    audit_path = HASIL / "diagnostik" / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf8")) if audit_path.is_file() else {}
    ens_path = HASIL / "ens_v2_final.csv"
    ens_df = pd.read_csv(ens_path) if ens_path.is_file() else pd.DataFrame()
    ens_best_path = HASIL / "ens_v2.csv"
    ens_best_df = pd.read_csv(ens_best_path) if ens_best_path.is_file() else pd.DataFrame()
    bal_path = HASIL / "balancing" / "perbandingan_balancing.csv"
    bal_df = pd.read_csv(bal_path) if bal_path.is_file() else pd.DataFrame()
    return {
        "perbandingan": pd.read_csv(HASIL / "perbandingan.csv"),
        "per_kelas": pd.read_csv(HASIL / "per_kelas.csv"),
        "per_fold": pd.read_csv(HASIL / "per_fold.csv"),
        "matriks": pd.read_csv(HASIL / "matriks.csv"),
        "semua_epoch": pd.read_csv(HASIL / "semua_epoch.csv"),
        "kalibrasi_fold": pd.read_csv(HASIL / "kalibrasi" / "per_fold.csv"),
        "kalibrasi_bin": pd.read_csv(HASIL / "kalibrasi" / "bin.csv"),
        "selektif": pd.read_csv(HASIL / "kalibrasi" / "selektif.csv"),
        "ens_final": ens_df,
        "ens_best": ens_best_df,
        "balancing": bal_df,
        "audit": audit,
    }


def ambil_konfig_hf() -> tuple[str | None, str | None, list[str]]:
    """Baca konfigurasi Hugging Face Hub dari st.secrets atau env var jika tersedia."""
    repo_id = os.environ.get("HF_REPO_ID")
    token = os.environ.get("HF_TOKEN")
    raw_varian = os.environ.get("HF_VARIAN", "R3_freeze8")
    try:
        if "HF_REPO_ID" in st.secrets:
            repo_id = str(st.secrets["HF_REPO_ID"]).strip()
        if "HF_TOKEN" in st.secrets:
            token = str(st.secrets["HF_TOKEN"]).strip()
        if "HF_VARIAN" in st.secrets:
            raw_varian = st.secrets["HF_VARIAN"]
    except Exception:
        pass
    if isinstance(raw_varian, str):
        varian_hf = [v.strip() for v in raw_varian.split(",") if v.strip()]
    else:
        varian_hf = [str(v).strip() for v in raw_varian if str(v).strip()]
    return (repo_id or None), (token or None), varian_hf


def varian_tersedia() -> tuple[list[str], str]:
    """Kembalikan (daftar_varian, sumber) dengan sumber 'lokal', 'hf', atau 'none'."""
    daftar = []
    if all((LAMA / f"fold_{f}").is_dir() for f in range(1, 6)):
        daftar.extend([P0, P1, P2, P3])
    for nama in SEMUA_VARIAN:
        if all((LOKAL / "model" / nama / f"fold_{f}" / "delta.safetensors").is_file() for f in range(1, 6)):
            daftar.append(nama)
    if daftar:
        return daftar, "lokal"

    repo_id, _, varian_hf = ambil_konfig_hf()
    if repo_id:
        daftar_hf = [v for v in varian_hf if v in SEMUA_VARIAN]
        if daftar_hf:
            return daftar_hf, "hf"
    return [], "none"


def _muat_dari_hf(kunci_model: str, f: int, device: torch.device, repo_id: str, token: str | None):
    """Unduh delta.safetensors + konfig.json dari HF Hub lalu gabungkan dengan IndoBERT base."""
    from huggingface_hub import hf_hub_download

    konfig_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{kunci_model}/fold_{f}/konfig.json",
        repo_type="model",
        token=token,
    )
    delta_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{kunci_model}/fold_{f}/delta.safetensors",
        repo_type="model",
        token=token,
    )
    config_json = json.loads(Path(konfig_path).read_text(encoding="utf8"))
    cfg = Konfigurasi(**config_json["settings"])

    base_name = "indobenchmark/indobert-base-p1"
    tok = AutoTokenizer.from_pretrained(base_name)
    hf_cfg = AutoConfig.from_pretrained(
        base_name,
        hidden_dropout_prob=cfg.dropout,
        attention_probs_dropout_prob=cfg.dropout,
        classifier_dropout=cfg.classifier_dropout,
    )
    hf_cfg.num_labels = len(LABELS)
    hf_cfg.id2label = dict(enumerate(LABELS))
    hf_cfg.label2id = {s: i for i, s in enumerate(LABELS)}
    if hasattr(hf_cfg, "_num_labels"):
        hf_cfg._num_labels = len(LABELS)

    net = AutoModelForSequenceClassification.from_pretrained(
        base_name, config=hf_cfg, use_safetensors=True, attn_implementation="sdpa"
    )
    net.bert.embeddings.requires_grad_(False)
    for blok in net.bert.encoder.layer[: cfg.freeze]:
        blok.requires_grad_(False)

    net = net.to(device)
    state = load_file(str(delta_path), device=str(device))
    muat_trainable(net, state)
    del state
    net.eval()
    return net, tok, SEMUA_VARIAN[kunci_model]


@st.cache_resource(max_entries=2, show_spinner=False)
def muat_bundle_varian(kunci_model: str, device_str: str, folds: tuple[int, ...], sumber: str = "lokal"):
    device = torch.device(device_str)
    bundle = {}
    if sumber == "hf":
        repo_id, token, _ = ambil_konfig_hf()
        for f in folds:
            bundle[f] = _muat_dari_hf(kunci_model, f, device, str(repo_id), token)
        return bundle

    os.environ["HF_HUB_OFFLINE"] = "1"
    if kunci_model == "__CV_LAMA__":
        for f in folds:
            base = LAMA / f"fold_{f}"
            tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
            net = AutoModelForSequenceClassification.from_pretrained(
                base, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
            ).to(device)
            net.eval()
            bundle[f] = (net, tok, None)
    else:
        var = SEMUA_VARIAN[kunci_model]
        for f in folds:
            folder = LOKAL / "model" / kunci_model / f"fold_{f}"
            config = json.loads((folder / "konfig.json").read_text(encoding="utf8"))
            cfg = Konfigurasi(**config["settings"])
            net, tok = model_dasar(cfg, None, device)
            state = load_file(str(folder / "delta.safetensors"))
            muat_trainable(net, state)
            del state
            net.eval()
            bundle[f] = (net, tok, var)
    return bundle


def ambil_aturan_kalibrasi(nama: str, f: int, kalibrasi_df: pd.DataFrame) -> Aturan:
    if nama in SEMUA_VARIAN:
        return Aturan(nama)
    r = kalibrasi_df[(kalibrasi_df.name == nama) & (kalibrasi_df.fold == f)]
    return Aturan(nama, float(r.temperature.iloc[0]), float(r.factor.iloc[0]))


@torch.inference_mode()
def prediksi_teks(
    teks_bersih: list[str],
    nama: str,
    device_str: str,
    folds: tuple[int, ...],
    kalibrasi_df: pd.DataFrame,
    batch_size: int = 32,
    progress_cb=None,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray], list[str]]:
    """Kembalikan (probs_rata2, probs_per_fold, logits_per_fold, contoh_token_teks_pertama)."""
    kunci_model = nama if nama in SEMUA_VARIAN else "__CV_LAMA__"
    device = torch.device(device_str)
    bundle = muat_bundle_varian(kunci_model, device_str, folds, sumber_model)
    per_fold_probs: dict[int, np.ndarray] = {}
    per_fold_logits: dict[int, np.ndarray] = {}
    sample_tokens: list[str] = []

    total_steps = len(folds) * max(1, (len(teks_bersih) + batch_size - 1) // batch_size)
    step = 0

    for i_f, f in enumerate(folds):
        net, tok, var = bundle[f]
        if i_f == 0 and teks_bersih:
            sample_tokens = tok.tokenize(teks_bersih[0])
        rule = ambil_aturan_kalibrasi(nama, f, kalibrasi_df)
        prob_chunks, logit_chunks = [], []
        for start in range(0, len(teks_bersih), batch_size):
            batch_txt = teks_bersih[start : start + batch_size]
            t = tok(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=160,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                if var is not None:
                    hidden = net.bert(**t).last_hidden_state
                    raw, _ = kepala(net, hidden, t.attention_mask.bool(), var)
                    logits = logits_kelas(raw, var)
                else:
                    logits = net(**t).logits.float()
            z_np = logits.cpu().numpy().astype(float)
            logit_chunks.append(z_np)
            prob_chunks.append(np.exp(rule.logp(z_np)))
            step += 1
            if progress_cb:
                progress_cb(min(1.0, step / total_steps))
        per_fold_logits[f] = np.concatenate(logit_chunks, axis=0)
        per_fold_probs[f] = np.concatenate(prob_chunks, axis=0)

    rata2 = np.mean([per_fold_probs[f] for f in folds], axis=0)
    return rata2, per_fold_probs, per_fold_logits, sample_tokens


def hitung_pengaruh_kata(
    teks_bersih: str,
    base_probs: np.ndarray,
    target_idx: int,
    nama: str,
    device_str: str,
    folds: tuple[int, ...],
    kalibrasi_df: pd.DataFrame,
    max_kata: int = 35,
) -> pd.DataFrame:
    """Leave-One-Word-Out: ukur penurunan probabilitas kelas target saat satu kata dihapus."""
    kata_list = teks_bersih.split()
    if len(kata_list) < 2:
        return pd.DataFrame()
    kata_uji = kata_list[:max_kata]
    varian_teks = []
    for idx in range(len(kata_uji)):
        sisa = kata_list[:idx] + kata_list[idx + 1 :]
        varian_teks.append(" ".join(sisa))

    p_drop, _, _, _ = prediksi_teks(
        varian_teks, nama, device_str, folds, kalibrasi_df, batch_size=32
    )
    delta = float(base_probs[target_idx]) - p_drop[:, target_idx]
    return pd.DataFrame(
        {
            "Posisi": np.arange(1, len(kata_uji) + 1),
            "Kata": kata_uji,
            "Pengaruh": delta,
            "Arah": np.where(delta >= 0, f"Mendorong {LABELS[target_idx]}", f"Menahan {LABELS[target_idx]}"),
        }
    )


def terapkan_what_if(logits_per_fold: dict[int, np.ndarray], suhu: float, faktor_netral: float) -> np.ndarray:
    """Hitung ulang probabilitas ensemble secara instan tanpa menjalankan GPU lagi."""
    ps = []
    shift = np.array([0.0, np.log(max(faktor_netral, 1e-6)), 0.0])
    for z in logits_per_fold.values():
        z_arr = np.asarray(z, dtype=float).reshape(1, 3)
        ps.append(np.exp(log_softmax(z_arr / suhu + shift, axis=1))[0])
    return np.mean(ps, axis=0)


def badge_label(label: str) -> str:
    if label == "Positif":
        return ":green-badge[:material/sentiment_satisfied: Positif]"
    if label == "Netral":
        return ":orange-badge[:material/sentiment_neutral: Netral]"
    return ":red-badge[:material/sentiment_dissatisfied: Negatif]"


def format_opsi_varian(nama: str, f1_map: dict[str, float]) -> str:
    info = INFO_VARIAN.get(nama, {"label": nama})
    f1 = f1_map.get(nama)
    return f"{info['label']} (F1 {f1:.4f})" if f1 is not None else info["label"]


def pilih_device(pilihan: str) -> str:
    if pilihan == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pilihan == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return pilihan


# ---------------------------------------------------------------------------
# Muat data & sidebar global
# ---------------------------------------------------------------------------
data = muat_tabel_hasil()
perbandingan_df = data["perbandingan"]
per_kelas_df = data["per_kelas"]
per_fold_df = data["per_fold"]
matriks_df = data["matriks"]
semua_epoch_df = data["semua_epoch"]
kalibrasi_df = data["kalibrasi_fold"]
kalibrasi_bin_df = data["kalibrasi_bin"]
selektif_df = data["selektif"]
audit_data = data["audit"]

f1_makro_map = dict(zip(perbandingan_df["name"], perbandingan_df["f1_macro"]))
daftar_varian, sumber_model = varian_tersedia()
inferensi_tersedia = len(daftar_varian) > 0
opsi_varian = daftar_varian if inferensi_tersedia else perbandingan_df["name"].tolist()

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []

with st.sidebar:
    st.markdown("### :material/tune: Pengaturan model")

    if not inferensi_tersedia:
        st.info(
            "Mode **analitik & hasil** aktif. Untuk mengaktifkan inferensi di cloud, unggah bobot via `upload_hf.py` "
            "lalu set `HF_REPO_ID` di Streamlit Secrets.",
            icon=":material/cloud:",
        )
    elif sumber_model == "hf":
        repo_id_info, _, _ = ambil_konfig_hf()
        st.caption(f":material/cloud_done: Sumber bobot: **Hugging Face** (`{repo_id_info}`)")

    prioritas_default = ["E7_f8_ord_lr3", "R3_ref", "R3_freeze8"]
    default_idx = next((opsi_varian.index(v) for v in prioritas_default if v in opsi_varian), 0)
    varian_aktif = st.selectbox(
        "Varian model",
        options=opsi_varian,
        index=default_idx,
        format_func=lambda x: format_opsi_varian(x, f1_makro_map),
        help="P0–P3 menggunakan checkpoint lama dengan pascaproses. R3_ref & E1–E10 adalah eksperimen v2 (good fitting).",
    )

    default_mode_fold = "1 fold" if sumber_model == "hf" else "Ensemble 5 fold"
    mode_fold = st.segmented_control(
        "Mode inferensi",
        options=["Ensemble 5 fold", "1 fold"],
        default=default_mode_fold,
    )
    if mode_fold == "1 fold":
        fold_pilihan = st.slider("Nomor fold", min_value=1, max_value=5, value=1)
        folds_aktif = (fold_pilihan,)
    else:
        folds_aktif = (1, 2, 3, 4, 5)

    margin_ambang = st.slider(
        "Ambang margin peninjauan",
        min_value=0.0,
        max_value=1.0,
        value=0.15,
        step=0.01,
        help="Ulasan dengan selisih probabilitas tertinggi dan kedua di bawah nilai ini ditandai needs_review.",
    )

    opsi_dev = ["auto", "cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    dev_pilihan = st.segmented_control("Perangkat", options=opsi_dev, default=opsi_dev[0])
    device_aktif = pilih_device(dev_pilihan or "auto")

    if device_aktif == "cuda":
        st.caption(f":material/memory: GPU aktif: **{torch.cuda.get_device_name(0)}**")
    else:
        st.caption(":material/memory: Berjalan di **CPU**")

    info_v = perbandingan_df[perbandingan_df["name"] == varian_aktif]
    if not info_v.empty:
        row_v = info_v.iloc[0]
        with st.container(border=True):
            st.caption(f"**{INFO_VARIAN[varian_aktif]['label']}**")
            st.markdown(
                f"F1 Makro OOF: **{row_v['f1_macro']:.4f}**  \n"
                f"F1 Netral: **{row_v['f1_neu']:.4f}**"
            )

    st.caption(
        "Data pengembangan IndoBERT · 11.251 ulasan dari 475 tempat. "
        "Ganti mode Terang/Gelap lewat menu **⋮ → Settings**."
    )


# ---------------------------------------------------------------------------
# Header utama
# ---------------------------------------------------------------------------
st.title(":material/psychology: Sentimen dan topik ulasan UMKM")
st.caption(
    "IndoBERT mengklasifikasikan sentimen negatif, netral, dan positif. "
    "BERTopic mengelompokkan hal yang dibahas dalam ulasan."
)

# Navigasi utama dikelompokkan berdasarkan fungsi & bagian
bagian_utama = st.segmented_control(
    "Bagian aplikasi",
    options=["Prediksi", "Evaluasi IndoBERT", "Topik & Layanan", "Spasial & Peluang"],
    default="Prediksi",
    format_func=lambda x: {
        "Prediksi": ":material/play_circle: Prediksi",
        "Evaluasi IndoBERT": ":material/analytics: Evaluasi IndoBERT",
        "Topik & Layanan": ":material/hub: Topik & Layanan",
        "Spasial & Peluang": ":material/map: Spasial & Peluang",
    }[x],
    label_visibility="collapsed",
    key="nav_bagian_utama",
) or "Prediksi"

tab_uji = tab_batch = tab_banding = tab_diag = tab_topik = tab_layanan = tab_spasial = False

if bagian_utama == "Prediksi":
    sub = st.segmented_control(
        "Fitur prediksi",
        options=["Uji ulasan", "Prediksi batch"],
        default="Uji ulasan",
        format_func=lambda x: {
            "Uji ulasan": ":material/chat: Uji ulasan tunggal",
            "Prediksi batch": ":material/upload_file: Prediksi batch (CSV / teks)",
        }[x],
        label_visibility="collapsed",
        key="nav_sub_prediksi",
    ) or "Uji ulasan"
    tab_uji = sub == "Uji ulasan"
    tab_batch = sub == "Prediksi batch"
elif bagian_utama == "Evaluasi IndoBERT":
    sub = st.segmented_control(
        "Fitur evaluasi IndoBERT",
        options=["Perbandingan model", "Diagnostik & kalibrasi"],
        default="Perbandingan model",
        format_func=lambda x: {
            "Perbandingan model": ":material/leaderboard: Perbandingan & balancing",
            "Diagnostik & kalibrasi": ":material/biotech: Diagnostik & kalibrasi",
        }[x],
        label_visibility="collapsed",
        key="nav_sub_eval",
    ) or "Perbandingan model"
    tab_banding = sub == "Perbandingan model"
    tab_diag = sub == "Diagnostik & kalibrasi"
elif bagian_utama == "Topik & Layanan":
    sub = st.segmented_control(
        "Fitur topik dan layanan",
        options=["Topik BERTopic", "Layanan UMKM"],
        default="Topik BERTopic",
        format_func=lambda x: {
            "Topik BERTopic": ":material/topic: Topik BERTopic",
            "Layanan UMKM": ":material/storefront: Layanan UMKM (ISO)",
        }[x],
        label_visibility="collapsed",
        key="nav_sub_topik",
    ) or "Topik BERTopic"
    tab_topik = sub == "Topik BERTopic"
    tab_layanan = sub == "Layanan UMKM"
else:
    tab_spasial = True


# ---------------------------------------------------------------------------
# TAB 1: Uji ulasan tunggal (+ What-If + Pengaruh Kata + Tokenisasi)
# ---------------------------------------------------------------------------
if tab_uji:
    with st.container():
        if not inferensi_tersedia:
            st.warning(
                "Inferensi teks langsung memerlukan bobot lokal di `lokal/model/` atau `lokal/cv_lama/` "
                "(dikecualikan dari GitHub karena ukuran & privasi). Kamu tetap dapat menjelajahi seluruh hasil eksperimen "
                "secara interaktif di tab **Perbandingan model** dan **Diagnostik & kalibrasi**.",
                icon=":material/info:",
            )
        col_input, col_hasil = st.columns([1.05, 1.15], gap="large")

        with col_input:
            with st.container(border=True):
                st.subheader("Masukkan ulasan")
                contoh_pilih = st.pills(
                    "Coba contoh cepat",
                    options=list(CONTOH_ULASAN.keys()),
                    default=None,
                )
                if contoh_pilih and st.session_state.get("_last_preset") != contoh_pilih:
                    st.session_state["input_ulasan"] = CONTOH_ULASAN[contoh_pilih]
                    st.session_state["_last_preset"] = contoh_pilih

                teks_input = st.text_area(
                    "Teks ulasan pelanggan",
                    key="input_ulasan",
                    height=150,
                    placeholder="Contoh: Pelayanan ramah, tempat bersih, tapi antreannya lumayan lama...",
                )

                opsi_pembanding = [v for v in daftar_varian if v != varian_aktif]
                banding_toggle = st.toggle(
                    "Bandingkan dengan varian lain sekaligus",
                    value=False,
                    disabled=len(opsi_pembanding) == 0,
                    help="Menjalankan teks yang sama pada beberapa varian model untuk melihat perbedaan prediksi.",
                )
                if len(opsi_pembanding) == 0:
                    st.caption(":material/info: Di server ini hanya tersedia 1 varian bobot model (`" + varian_aktif + "`). Untuk membandingkan langsung beberapa varian sekaligus, jalankan lokal atau unggah varian lain ke Hugging Face Hub.")
                varian_pembanding = []
                if banding_toggle and opsi_pembanding:
                    default_cmp = [
                        v
                        for v in ["P0_raw", "P3_temperature_neutral", "R3_freeze8"]
                        if v in opsi_pembanding
                    ]
                    varian_pembanding = st.multiselect(
                        "Pilih varian pembanding",
                        options=opsi_pembanding,
                        default=default_cmp[:2],
                        format_func=lambda x: INFO_VARIAN[x]["label"],
                        max_selections=3,
                    )

                jalankan = st.button(
                    "Analisis sentimen",
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=not inferensi_tersedia,
                    width="stretch",
                )

            if teks_input.strip():
                teks_bersih_preview = bersihkan(teks_input)
                if teks_bersih_preview != " ".join(teks_input.split()):
                    with st.container(border=True):
                        st.caption(":material/cleaning_services: **Teks setelah pembersihan** (URL & sinyal bintang dihapus)")
                        st.write(teks_bersih_preview if teks_bersih_preview else "_(kosong setelah dibersihkan)_")

        with col_hasil:
            if jalankan:
                teks_bersih = bersihkan(teks_input or "")
                if not teks_bersih or not kunci(teks_bersih):
                    st.warning("Teks ulasan tidak boleh kosong (atau hanya berisi URL/angka bintang).", icon=":material/warning:")
                else:
                    with st.spinner(f"Memproses dengan {INFO_VARIAN[varian_aktif]['label']} ({len(folds_aktif)} fold)..."):
                        probs, per_fold_p, per_fold_z, sample_toks = prediksi_teks(
                            [teks_bersih], varian_aktif, device_aktif, folds_aktif, kalibrasi_df
                        )
                    df_out = putuskan(probs, margin_ambang)
                    r = df_out.iloc[0]
                    pred_label = str(r["prediksi"])
                    margin_val = float(r["margin"])
                    review_flag = bool(r["needs_review"])

                    st.session_state["last_single"] = {
                        "teks": teks_input.strip(),
                        "teks_bersih": teks_bersih,
                        "varian": varian_aktif,
                        "folds": folds_aktif,
                        "margin_ambang": margin_ambang,
                        "probs": probs[0].tolist(),
                        "per_fold_p": {f: per_fold_p[f][0].tolist() for f in folds_aktif},
                        "per_fold_z": {f: per_fold_z[f][0].tolist() for f in folds_aktif},
                        "tokens": sample_toks,
                        "prediksi": pred_label,
                        "margin": margin_val,
                        "needs_review": review_flag,
                    }
                    st.session_state["last_word_attr"] = None

                    st.session_state.riwayat.insert(
                        0,
                        {
                            "Varian": varian_aktif,
                            "Ulasan": (teks_input.strip()[:80] + "…") if len(teks_input.strip()) > 80 else teks_input.strip(),
                            "Prediksi": pred_label,
                            "Negatif": float(probs[0, 0]),
                            "Netral": float(probs[0, 1]),
                            "Positif": float(probs[0, 2]),
                            "Margin": margin_val,
                            "Status": "needs_review" if review_flag else "Otomatis",
                        },
                    )
                    st.session_state.riwayat = st.session_state.riwayat[:15]

                    if banding_toggle and varian_pembanding:
                        hasil_cmp = [
                            {
                                "Varian": INFO_VARIAN[varian_aktif]["label"],
                                "Prediksi": pred_label,
                                "Negatif": float(probs[0, 0]),
                                "Netral": float(probs[0, 1]),
                                "Positif": float(probs[0, 2]),
                                "Margin": margin_val,
                                "Status": "needs_review" if review_flag else "Otomatis",
                            }
                        ]
                        with st.spinner("Membandingkan dengan varian lain..."):
                            for vp in varian_pembanding:
                                p_vp, _, _, _ = prediksi_teks(
                                    [teks_bersih], vp, device_aktif, folds_aktif, kalibrasi_df
                                )
                                rv = putuskan(p_vp, margin_ambang).iloc[0]
                                hasil_cmp.append(
                                    {
                                        "Varian": INFO_VARIAN[vp]["label"],
                                        "Prediksi": str(rv["prediksi"]),
                                        "Negatif": float(p_vp[0, 0]),
                                        "Netral": float(p_vp[0, 1]),
                                        "Positif": float(p_vp[0, 2]),
                                        "Margin": float(rv["margin"]),
                                        "Status": "needs_review" if bool(rv["needs_review"]) else "Otomatis",
                                    }
                                )
                        st.session_state["last_cmp"] = hasil_cmp
                    else:
                        st.session_state["last_cmp"] = None

            res = st.session_state.get("last_single")
            if res is None:
                with st.container(border=True):
                    st.markdown(":material/lightbulb: **Siap menganalisis**")
                    st.write(
                        "Pilih contoh cepat atau ketik ulasan UMKM di sebelah kiri, lalu klik **Analisis sentimen**. "
                        "Kamu juga bisa menjalankan **analisis pengaruh kata** dan simulasi **kalibrasi what-if** secara instan."
                    )
            else:
                with st.container(border=True):
                    st.subheader("Hasil prediksi")
                    st.caption(
                        "Menampilkan probabilitas tiap kelas sentimen. Jika selisih skor tertinggi dan kedua (`margin`) "
                        "di bawah ambang, ulasan otomatis ditandai `needs_review` agar ditelaah manual."
                    )
                    status_badge = (
                        ":orange-badge[:material/flag: Perlu ditinjau (needs_review)]"
                        if res["needs_review"]
                        else ":green-badge[:material/check_circle: Keputusan otomatis]"
                    )
                    st.markdown(f"{badge_label(res['prediksi'])} &nbsp; {status_badge}")
                    st.caption(
                        f"Model: **{INFO_VARIAN[res['varian']]['label']}** · "
                        f"Mode: **{len(res['folds'])} fold** · "
                        f"Ambang margin: **{res['margin_ambang']:.2f}**"
                    )

                    p_neg, p_net, p_pos = res["probs"]
                    with st.container(horizontal=True):
                        st.metric("Negatif", f"{p_neg:.1%}", border=True)
                        st.metric("Netral", f"{p_net:.1%}", border=True)
                        st.metric("Positif", f"{p_pos:.1%}", border=True)
                        st.metric(
                            "Margin (p1 − p2)",
                            f"{res['margin']:.3f}",
                            delta="Di bawah ambang" if res["needs_review"] else "Aman",
                            delta_color="inverse" if res["needs_review"] else "normal",
                            border=True,
                        )

                    fig_prob = go.Figure(
                        go.Bar(
                            x=[p_neg, p_net, p_pos],
                            y=list(LABELS),
                            orientation="h",
                            marker_color=[WARNA_KELAS[k] for k in LABELS],
                            text=[f"{v:.2%}" for v in (p_neg, p_net, p_pos)],
                            textposition="auto",
                        )
                    )
                    fig_prob.update_layout(
                        height=190,
                        margin=dict(l=10, r=20, t=8, b=8),
                        xaxis=dict(range=[0, 1], tickformat=".0%", title="Probabilitas"),
                        yaxis=dict(title=None, autorange="reversed"),
                    )
                    st.plotly_chart(fig_prob, width="stretch")

                # Fitur "LEBIH" 1: Simulasi What-If Pascaproses (real-time, 0 GPU call!)
                with st.expander("Simulasi kalibrasi what-if (suhu & pengali netral)", icon=":material/science:"):
                    st.caption(
                        "Ubah suhu (`T`) dan faktor pengali kelas **Netral** untuk melihat bagaimana skor dan keputusan "
                        "berubah secara instan dari logit asli model."
                    )
                    c_w1, c_w2 = st.columns(2)
                    suhu_sim = c_w1.slider("Suhu (T)", 0.25, 4.0, 1.0, 0.05, key="whatif_suhu")
                    faktor_sim = c_w2.slider("Faktor pengali Netral", 0.5, 3.5, 1.0, 0.05, key="whatif_faktor")
                    p_sim = terapkan_what_if(res["per_fold_z"], suhu_sim, faktor_sim)
                    lbl_sim = LABELS[int(np.argmax(p_sim))]
                    s_sim = np.sort(p_sim)
                    margin_sim = float(s_sim[-1] - s_sim[-2])

                    st.markdown(
                        f"Hasil simulasi: {badge_label(lbl_sim)} · Margin: **{margin_sim:.3f}** "
                        f"({'`needs_review`' if margin_sim < margin_ambang else 'Otomatis'})"
                    )
                    fig_sim = go.Figure(
                        data=[
                            go.Bar(name="Asli", x=list(LABELS), y=res["probs"], marker_color="#64748b"),
                            go.Bar(name="Simulasi", x=list(LABELS), y=p_sim.tolist(), marker_color="#3b82f6"),
                        ]
                    )
                    fig_sim.update_layout(
                        barmode="group",
                        height=220,
                        margin=dict(l=10, r=10, t=10, b=10),
                        yaxis=dict(range=[0, 1], tickformat=".0%"),
                    )
                    st.plotly_chart(fig_sim, width="stretch")

                # Fitur "LEBIH" 2: Analisis pengaruh kata (Leave-One-Word-Out)
                with st.expander("Analisis pengaruh kata (mengapa model memilih kelas ini?)", icon=":material/troubleshoot:"):
                    st.caption(
                        "Menghapus satu kata pada satu waktu lalu mengukur perubahan probabilitas kelas prediksi "
                        "(maks. 35 kata pertama)."
                    )
                    if st.button("Hitung pengaruh kata", icon=":material/bolt:", key="btn_word_attr"):
                        target_idx = LABELS.index(res["prediksi"])
                        with st.spinner("Menghitung sensitivitas tiap kata..."):
                            df_attr = hitung_pengaruh_kata(
                                res["teks_bersih"],
                                np.array(res["probs"]),
                                target_idx,
                                res["varian"],
                                device_aktif,
                                res["folds"],
                                kalibrasi_df,
                            )
                        st.session_state["last_word_attr"] = {
                            "df": df_attr,
                            "target": res["prediksi"],
                        }

                    word_res = st.session_state.get("last_word_attr")
                    if word_res is not None and not word_res["df"].empty:
                        dfa = word_res["df"].sort_values("Pengaruh", ascending=True)
                        fig_attr = px.bar(
                            dfa,
                            x="Pengaruh",
                            y="Kata",
                            color="Arah",
                            orientation="h",
                            color_discrete_map={
                                f"Mendorong {word_res['target']}": WARNA_KELAS[word_res["target"]],
                                f"Menahan {word_res['target']}": "#64748b",
                            },
                            hover_data=["Posisi"],
                        )
                        fig_attr.add_vline(x=0, line_color="#94a3b8", line_width=1)
                        fig_attr.update_layout(
                            height=max(260, min(520, len(dfa) * 24)),
                            margin=dict(l=10, r=15, t=10, b=10),
                            xaxis_title=f"Δ Probabilitas {word_res['target']} saat kata dihapus",
                            yaxis_title=None,
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                        )
                        st.plotly_chart(fig_attr, width="stretch")

                # Rincian per fold & Tokenisasi
                if len(res["folds"]) > 1:
                    with st.expander("Rincian skor per fold", icon=":material/layers:"):
                        rows_fold = [
                            {
                                "Fold": f"Fold {f}",
                                "Prediksi": LABELS[int(np.argmax(pv))],
                                "Negatif": pv[0],
                                "Netral": pv[1],
                                "Positif": pv[2],
                            }
                            for f, pv in res["per_fold_p"].items()
                        ]
                        st.dataframe(
                            pd.DataFrame(rows_fold),
                            hide_index=True,
                            column_config={
                                "Negatif": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                                "Netral": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                                "Positif": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                            },
                        )

                # Fitur "LEBIH" 3: Inspeksi token IndoBERT
                with st.expander("Inspeksi token IndoBERT", icon=":material/token:"):
                    toks = res.get("tokens", [])
                    n_tok = len(toks)
                    status_tok = ":orange-badge[Dipotong >160]" if n_tok > 158 else ":green-badge[Utuh]"
                    st.markdown(f"Jumlah subword token: **{n_tok}** / 158 efektif (`max_length=160`) &nbsp; {status_tok}")
                    st.code(" | ".join(toks[:158]), language=None)

        last_cmp = st.session_state.get("last_cmp")
        if last_cmp:
            with st.container(border=True):
                st.subheader("Perbandingan lintas varian pada ulasan ini")
                st.dataframe(
                    pd.DataFrame(last_cmp),
                    hide_index=True,
                    column_config={
                        "Negatif": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                        "Netral": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                        "Positif": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                        "Margin": st.column_config.NumberColumn(format="%.3f"),
                    },
                )

        if st.session_state.riwayat:
            with st.container(border=True):
                c_h1, c_h2 = st.columns([4, 1], vertical_alignment="center")
                c_h1.subheader("Riwayat uji sesi ini")
                if c_h2.button("Hapus riwayat", icon=":material/delete:", width="stretch"):
                    st.session_state.riwayat = []
                    st.rerun()
                st.dataframe(
                    pd.DataFrame(st.session_state.riwayat),
                    hide_index=True,
                    column_config={
                        "Negatif": st.column_config.NumberColumn(format="%.3f"),
                        "Netral": st.column_config.NumberColumn(format="%.3f"),
                        "Positif": st.column_config.NumberColumn(format="%.3f"),
                        "Margin": st.column_config.NumberColumn(format="%.3f"),
                    },
                )


# ---------------------------------------------------------------------------
# TAB 2: Prediksi batch
# ---------------------------------------------------------------------------
if tab_batch:
    with st.container():
        st.subheader("Prediksi banyak ulasan sekaligus")
        st.caption(
            "Memproses ratusan ulasan sekaligus menjadi distribusi sentimen, tingkat keyakinan (`margin`), "
            "dan daftar prioritas ulasan yang perlu ditinjau manusia (`needs_review`)."
        )
        if not inferensi_tersedia:
            st.warning(
                "Prediksi batch memerlukan bobot model lokal di `lokal/model/` atau `lokal/cv_lama/`. "
                "Jelajahi seluruh grafik dan evaluasi eksperimen di tab **Perbandingan model** dan **Diagnostik & kalibrasi**.",
                icon=":material/info:",
            )
        sumber_batch = st.segmented_control(
            "Sumber masukan",
            options=["Tempel teks (1 baris per ulasan)", "Unggah file CSV"],
            default="Tempel teks (1 baris per ulasan)",
        )

        raw_list: list[str] = []
        if sumber_batch == "Tempel teks (1 baris per ulasan)":
            teks_batch = st.text_area(
                "Daftar ulasan (satu ulasan per baris)",
                value="\n".join(CONTOH_ULASAN.values()),
                height=180,
            )
            raw_list = [s.strip() for s in teks_batch.splitlines() if s.strip()]
        else:
            unggah = st.file_uploader("Unggah file CSV", type=["csv"])
            if unggah is not None:
                df_up = pd.read_csv(unggah)
                st.caption(f"Berhasil membaca **{len(df_up):,}** baris dan **{len(df_up.columns)}** kolom.")
                kolom_teks = st.selectbox("Pilih kolom yang berisi teks ulasan", options=df_up.columns.tolist())
                raw_list = df_up[kolom_teks].fillna("").astype(str).tolist()

        if raw_list:
            st.caption(f"Jumlah ulasan siap diproses: **{len(raw_list):,}**")

        c_b1, c_b2 = st.columns([1.2, 2], vertical_alignment="center")
        sertakan_teks = c_b2.checkbox("Sertakan teks ulasan pada hasil unduhan CSV", value=True)
        mulai_batch = c_b1.button(
            "Jalankan prediksi batch",
            type="primary",
            icon=":material/play_arrow:",
            disabled=(len(raw_list) == 0) or (not inferensi_tersedia),
            width="stretch",
        )

        if mulai_batch and raw_list:
            bersih_list = [bersihkan(s) for s in raw_list]
            valid_idx = [i for i, t in enumerate(bersih_list) if t and kunci(t)]
            if not valid_idx:
                st.error("Tidak ada teks valid setelah pembersihan.")
            else:
                teks_valid = [bersih_list[i] for i in valid_idx]
                prog = st.progress(0.0, text="Menjalankan inferensi IndoBERT...")
                probs_b, _, _, _ = prediksi_teks(
                    teks_valid,
                    varian_aktif,
                    device_aktif,
                    folds_aktif,
                    kalibrasi_df,
                    batch_size=32,
                    progress_cb=lambda v: prog.progress(v, text=f"Memproses... {int(v * 100)}%"),
                )
                prog.empty()
                df_hasil_b = putuskan(probs_b, margin_ambang)
                df_hasil_b.insert(1, "ulasan", [raw_list[i] for i in valid_idx])
                st.session_state["last_batch"] = {
                    "df": df_hasil_b,
                    "varian": varian_aktif,
                    "margin_ambang": margin_ambang,
                    "dilewati": len(raw_list) - len(valid_idx),
                }

        batch_res = st.session_state.get("last_batch")
        if batch_res is not None:
            dfb = batch_res["df"]
            if batch_res["dilewati"] > 0:
                st.caption(f":material/info: {batch_res['dilewati']} baris kosong/tidak valid dilewati.")

            n_total = len(dfb)
            n_pos = int((dfb["prediksi"] == "Positif").sum())
            n_net = int((dfb["prediksi"] == "Netral").sum())
            n_neg = int((dfb["prediksi"] == "Negatif").sum())
            n_rev = int(dfb["needs_review"].sum())

            with st.container(horizontal=True):
                st.metric("Total ulasan", f"{n_total:,}", border=True)
                st.metric("Positif", f"{n_pos:,}", f"{n_pos/n_total:.1%}", border=True)
                st.metric("Netral", f"{n_net:,}", f"{n_net/n_total:.1%}", border=True)
                st.metric("Negatif", f"{n_neg:,}", f"{n_neg/n_total:.1%}", border=True)
                st.metric("Perlu ditinjau", f"{n_rev:,}", f"{n_rev/n_total:.1%}", delta_color="off", border=True)

            col_g1, col_g2 = st.columns(2)
            with col_g1:
                with st.container(border=True):
                    st.markdown("**Distribusi prediksi**")
                    vc = dfb["prediksi"].value_counts().reindex(LABELS, fill_value=0).reset_index()
                    vc.columns = ["Sentimen", "Jumlah"]
                    fig_dist = px.bar(
                        vc, x="Sentimen", y="Jumlah", color="Sentimen", color_discrete_map=WARNA_KELAS, text="Jumlah"
                    )
                    fig_dist.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fig_dist, width="stretch")

            with col_g2:
                with st.container(border=True):
                    st.markdown("**Sebaran margin keyakinan**")
                    fig_hist = px.histogram(dfb, x="margin", nbins=20, color="hasil_laporan")
                    fig_hist.add_vline(
                        x=batch_res["margin_ambang"],
                        line_dash="dash",
                        line_color="#ef4444",
                        annotation_text=f"Ambang {batch_res['margin_ambang']:.2f}",
                    )
                    fig_hist.update_layout(
                        height=280,
                        margin=dict(l=10, r=10, t=10, b=10),
                        xaxis_title="Margin (p1 − p2)",
                        yaxis_title="Jumlah",
                        legend_title=None,
                    )
                    st.plotly_chart(fig_hist, width="stretch")

            with st.container(border=True):
                filter_batch = st.pills(
                    "Filter hasil",
                    options=["Semua", "Negatif", "Netral", "Positif", "needs_review"],
                    default="Semua",
                )
                dfb_view = dfb.copy()
                if filter_batch == "needs_review":
                    dfb_view = dfb_view[dfb_view["needs_review"]]
                elif filter_batch in LABELS:
                    dfb_view = dfb_view[dfb_view["prediksi"] == filter_batch]

                st.dataframe(
                    dfb_view,
                    hide_index=True,
                    column_config={
                        "skor_negatif": st.column_config.ProgressColumn("Negatif", format="%.3f", min_value=0, max_value=1),
                        "skor_netral": st.column_config.ProgressColumn("Netral", format="%.3f", min_value=0, max_value=1),
                        "skor_positif": st.column_config.ProgressColumn("Positif", format="%.3f", min_value=0, max_value=1),
                        "margin": st.column_config.NumberColumn("Margin", format="%.3f"),
                        "needs_review": st.column_config.CheckboxColumn("Tinjau?"),
                    },
                )

                df_export = dfb if sertakan_teks else dfb.drop(columns=["ulasan"])
                st.download_button(
                    "Unduh hasil CSV",
                    data=df_export.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"prediksi_{batch_res['varian']}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )


# ---------------------------------------------------------------------------
# TAB 3: Perbandingan model (+ Bootstrap 95% CI Forest Plot)
# ---------------------------------------------------------------------------
if tab_banding:
    with st.container():
        best_macro = perbandingan_df.loc[perbandingan_df["f1_macro"].idxmax()]
        best_neu = perbandingan_df.loc[perbandingan_df["f1_neu"].idxmax()]
        p0_row = perbandingan_df[perbandingan_df["name"] == "P0_raw"].iloc[0]

        with st.container(horizontal=True):
            st.metric(
                "F1 Makro OOF tertinggi",
                f"{best_macro['f1_macro']:.4f}",
                f"{best_macro['f1_macro'] - p0_row['f1_macro']:+.4f} vs P0 ({best_macro['name']})",
                border=True,
            )
            st.metric(
                "F1 Netral tertinggi",
                f"{best_neu['f1_neu']:.4f}",
                f"{best_neu['f1_neu'] - p0_row['f1_neu']:+.4f} vs P0 ({best_neu['name']})",
                border=True,
            )
            st.metric("Ulasan pengembangan", "11.251", "475 tempat", delta_color="off", border=True)
            st.metric("Kelas Netral (bintang 3)", "266", "2,4% dari total", delta_color="off", border=True)

        ens_best_df = data.get("ens_best", pd.DataFrame())
        ens_final_df = data.get("ens_final", pd.DataFrame())
        if not ens_best_df.empty:
            eb = ens_best_df.iloc[0]
            st.success(
                f"**Kandidat terbaik v2 (lolos seluruh 8/8 syarat OOF):** `Ens(R3_ref + E1_f8_reg + E6_f8_ord_reg)` — "
                f"F1 Makro **{eb['f1_macro']:.4f}** (`{eb['delta']:+.4f}` vs P0) · "
                f"F1 Netral **{eb['f1_neu']:.4f}** · NLL **{eb['nll']:.4f}** · "
                f"`outer_sd` **{eb['outer_sd']:.4f}** · Fold naik **{int(eb['fold_naik'])}/5** · "
                f"CI 95% **`[{eb['ci_low']:+.4f}; {eb['ci_high']:+.4f}]`**",
                icon=":material/verified:",
            )
            if not ens_final_df.empty:
                with st.expander("Lihat perbandingan kombinasi ensemble v2", icon=":material/hub:"):
                    st.dataframe(
                        ens_final_df,
                        hide_index=True,
                        column_config={
                            "name": "Ensemble",
                            "f1_neg": st.column_config.NumberColumn("F1 Neg", format="%.4f"),
                            "f1_neu": st.column_config.NumberColumn("F1 Net", format="%.4f"),
                            "f1_pos": st.column_config.NumberColumn("F1 Pos", format="%.4f"),
                            "f1_macro": st.column_config.NumberColumn("F1 Makro", format="%.4f"),
                            "outer_sd": st.column_config.NumberColumn("SD", format="%.4f"),
                            "nll": st.column_config.NumberColumn("NLL", format="%.4f"),
                            "fold_naik": st.column_config.NumberColumn("Fold naik", format="%d/5"),
                            "ci_low": st.column_config.NumberColumn("CI Bawah", format="%.4f"),
                            "ci_high": st.column_config.NumberColumn("CI Atas", format="%.4f"),
                        },
                    )

        bal_df = data.get("balancing", pd.DataFrame())
        if not bal_df.empty:
            with st.expander("Eksperimen balancing kelas minoritas (oversampling & pembobotan kuat)", icon=":material/balance:"):
                st.caption(
                    "Oversampling hanya diterapkan pada bagian **train** tiap fold (validasi & outer tetap distribusi asli) "
                    "untuk menguji dampak terhadap F1 Netral, F1 Makro, dan *gap* overfitting."
                )
                st.dataframe(
                    bal_df[["name", "loss_type", "over_neg", "over_neu", "weight_exponent", "f1_neg", "f1_neu", "f1_pos", "f1_macro", "accuracy", "gap_abs", "outer_sd", "loss"]],
                    hide_index=True,
                    column_config={
                        "name": "Varian",
                        "loss_type": "Loss",
                        "over_neg": st.column_config.NumberColumn("Over Neg", format="%.1fx"),
                        "over_neu": st.column_config.NumberColumn("Over Net", format="%.1fx"),
                        "weight_exponent": st.column_config.NumberColumn("Exp bobot", format="%.2f"),
                        "f1_neg": st.column_config.NumberColumn("F1 Neg", format="%.4f"),
                        "f1_neu": st.column_config.NumberColumn("F1 Net", format="%.4f"),
                        "f1_pos": st.column_config.NumberColumn("F1 Pos", format="%.4f"),
                        "f1_macro": st.column_config.NumberColumn("F1 Makro", format="%.4f"),
                        "accuracy": st.column_config.NumberColumn("Akurasi", format="percent"),
                        "gap_abs": st.column_config.NumberColumn("Gap Abs", format="%.4f"),
                        "outer_sd": st.column_config.NumberColumn("SD", format="%.4f"),
                        "loss": st.column_config.NumberColumn("NLL", format="%.4f"),
                    },
                )

        df_p = perbandingan_df.copy()
        df_p["Label"] = df_p["name"].map(lambda n: INFO_VARIAN.get(n, {"label": n})["label"])
        df_p["Grup"] = df_p["name"].map(lambda n: INFO_VARIAN.get(n, {"grup": "Lainnya"})["grup"])
        df_p["Kode"] = df_p["name"].map(lambda n: n.split("_")[0])

        grup_tersedia = sorted(df_p["Grup"].unique().tolist())
        grup_filter = st.multiselect(
            "Filter kelompok eksperimen",
            options=grup_tersedia,
            default=grup_tersedia,
        )
        df_pf = df_p[df_p["Grup"].isin(grup_filter)] if grup_filter else df_p

        col_c1, col_c2 = st.columns([1.1, 1.1])
        with col_c1:
            with st.container(border=True):
                st.markdown("**Perbandingan metrik OOF**")
                metrik_plot = st.segmented_control(
                    "Metrik",
                    options=["F1 Makro OOF", "F1 Netral", "F1 Negatif", "NLL OOF"],
                    default="F1 Makro OOF",
                    label_visibility="collapsed",
                )
                kol_map = {
                    "F1 Makro OOF": "f1_macro",
                    "F1 Netral": "f1_neu",
                    "F1 Negatif": "f1_neg",
                    "NLL OOF": "loss",
                }
                kol_y = kol_map[metrik_plot or "F1 Makro OOF"]
                df_sort = df_pf.sort_values(kol_y, ascending=(kol_y == "loss"))
                fig_bar = px.bar(df_sort, x=kol_y, y="Label", color="Grup", orientation="h", text_auto=".4f")
                fig_bar.update_layout(
                    height=430,
                    margin=dict(l=10, r=20, t=10, b=10),
                    xaxis_title=metrik_plot,
                    yaxis_title=None,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_bar, width="stretch")

        with col_c2:
            with st.container(border=True):
                st.markdown(f"**Matriks kebingungan · {INFO_VARIAN[varian_aktif]['label']}**")
                mode_cm = st.segmented_control(
                    "Tampilan matriks",
                    options=["Jumlah", "Persentase per baris"],
                    default="Jumlah",
                    label_visibility="collapsed",
                )
                cm_sub = matriks_df[matriks_df["name"] == varian_aktif].set_index("aktual")[list(LABELS)].reindex(LABELS)
                if mode_cm == "Persentase per baris":
                    z_vals = cm_sub.div(cm_sub.sum(axis=1), axis=0).to_numpy() * 100
                    text_vals = np.vectorize(lambda v: f"{v:.1f}%")(z_vals)
                    title_cbar = "%"
                else:
                    z_vals = cm_sub.to_numpy()
                    text_vals = z_vals.astype(str)
                    title_cbar = "Jumlah"

                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=z_vals,
                        x=list(LABELS),
                        y=list(LABELS),
                        text=text_vals,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        colorbar=dict(thickness=14, title=dict(text=title_cbar, side="top")),
                    )
                )
                fig_cm.update_layout(
                    height=310,
                    margin=dict(l=10, r=30, t=24, b=10),
                    xaxis_title="Prediksi",
                    yaxis_title="Aktual (bintang)",
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig_cm, width="stretch")

                pk_sub = per_kelas_df[per_kelas_df["name"] == varian_aktif][["kelas", "n", "precision", "recall", "f1"]]
                st.dataframe(
                    pk_sub,
                    hide_index=True,
                    column_config={
                        "kelas": "Kelas",
                        "n": st.column_config.NumberColumn("N", format="%d"),
                        "precision": st.column_config.NumberColumn("Presisi", format="%.4f"),
                        "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                        "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    },
                )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            with st.container(border=True):
                st.markdown("**Trade-off F1 Makro OOF vs selisih latih–validasi**")
                st.caption(
                    "Makin ke **atas** = performa makin bagus (`F1 Makro` tinggi). Makin ke **kiri** = makin *good fitting* "
                    "(selisih latih–validasi `gap` kecil, risiko overfitting rendah)."
                )
                fig_sc = px.scatter(
                    df_pf,
                    x="gap",
                    y="f1_macro",
                    color="Grup",
                    size="f1_neu",
                    hover_name="Label",
                    text="Kode",
                    labels={
                        "gap": "Selisih F1 (latih − validasi)",
                        "f1_macro": "F1 Makro OOF",
                        "f1_neu": "F1 Netral",
                    },
                )
                fig_sc.update_traces(textposition="top center", textfont_size=11)
                fig_sc.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_sc, width="stretch")

        with col_s2:
            # Fitur "LEBIH" 4: Forest Plot Bootstrap 95% CI vs P0
            with st.container(border=True):
                st.markdown("**Interval bootstrap 95% selisih F1 Makro vs P0**")
                st.caption(
                    "Menunjukkan kestabilan peningkatan terhadap `P0_raw` pada 475 tempat (2.000 kali bootstrap). "
                    "Jika seluruh garis berada di kanan **0**, peningkatan dianggap konsisten positif."
                )
                df_ci = df_pf[df_pf["name"] != "P0_raw"].sort_values("delta", ascending=True).copy()
                fig_ci = go.Figure()
                for grup, gdf in df_ci.groupby("Grup"):
                    fig_ci.add_trace(
                        go.Scatter(
                            x=gdf["delta"],
                            y=gdf["Label"],
                            mode="markers",
                            name=grup,
                            marker=dict(size=9),
                            error_x=dict(
                                type="data",
                                symmetric=False,
                                array=(gdf["ci_high"] - gdf["delta"]).tolist(),
                                arrayminus=(gdf["delta"] - gdf["ci_low"]).tolist(),
                                thickness=1.8,
                            ),
                        )
                    )
                fig_ci.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
                fig_ci.update_layout(
                    height=360,
                    margin=dict(l=10, r=15, t=10, b=10),
                    xaxis_title="Δ F1 Makro OOF terhadap P0",
                    yaxis_title=None,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                )
                st.plotly_chart(fig_ci, width="stretch")

        with st.container(border=True):
            st.markdown("**Tabel lengkap perbandingan model (v2 vs P0–P3)**")
            tampil_cols = [
                "Label",
                "f1_neg",
                "f1_neu",
                "f1_pos",
                "f1_macro",
                "train_f1",
                "val_f1",
                "gap",
                "loss",
                "fold_naik",
                "belum_memenuhi",
            ]
            st.dataframe(
                df_pf[tampil_cols].sort_values("f1_macro", ascending=False),
                hide_index=True,
                column_config={
                    "Label": "Varian",
                    "f1_neg": st.column_config.NumberColumn("F1 Neg", format="%.4f"),
                    "f1_neu": st.column_config.NumberColumn("F1 Net", format="%.4f"),
                    "f1_pos": st.column_config.NumberColumn("F1 Pos", format="%.4f"),
                    "f1_macro": st.column_config.NumberColumn("F1 Makro", format="%.4f"),
                    "train_f1": st.column_config.NumberColumn("F1 Latih", format="%.4f"),
                    "val_f1": st.column_config.NumberColumn("F1 Val", format="%.4f"),
                    "gap": st.column_config.NumberColumn("Selisih", format="%.4f"),
                    "loss": st.column_config.NumberColumn("NLL OOF", format="%.4f"),
                    "fold_naik": st.column_config.NumberColumn("Fold naik", format="%d/5"),
                    "belum_memenuhi": "Belum memenuhi",
                },
            )


# ---------------------------------------------------------------------------
# TAB 4: Diagnostik, Kalibrasi & Kurva Latih
# ---------------------------------------------------------------------------
if tab_diag:
    with st.container():
        # Ringkasan diagnostik kesalahan kelas Netral (P0)
        if audit_data:
            sn = audit_data.get("salah_netral", {})
            st.subheader("Diagnostik kesalahan kelas Netral (P0)")
            st.caption(
                "Menjelaskan mengapa kelas Netral (bintang 3) sulit diprediksi: jumlah sampelnya sangat sedikit (2,4%), "
                "serta sebagian teksnya tidak cocok dengan bintang 3 (*label noise*) atau mengandung sarkasme."
            )
            with st.container(horizontal=True):
                st.metric("Total kelas Netral", f"{audit_data.get('netral', 0)}", "dari 11.251 ulasan", delta_color="off", border=True)
                st.metric("Salah prediksi (P0)", f"{sn.get('jumlah', 0)}", f"{sn.get('diprediksi_negatif', 0)} → Neg · {sn.get('diprediksi_positif', 0)} → Pos", delta_color="off", border=True)
                st.metric("Indikasi noise rating", f"{sn.get('indikasi_label_noise', 0)}", "teks ≠ bintang 3", delta_color="off", border=True)
                st.metric("Indikasi sarkasme/ironi", f"{sn.get('indikasi_sarkasme', 0)}", border=True)
                st.metric("Duplikat lintas fold", f"{sn.get('duplikat_eksak_lintas_fold', 0)}", "bersih dari kebocoran", delta_color="off", border=True)

        # Fitur "LEBIH" 5: Diagram reliabilitas kalibrasi & selektivitas needs_review
        col_k1, col_k2 = st.columns(2)
        with col_k1:
            with st.container(border=True):
                st.markdown("**Diagram reliabilitas kalibrasi (P0–P3)**")
                st.caption(
                    "Garis putus-putus diagonal berarti kalibrasi sempurna: skor 70% benar-benar tepat 70% kali. "
                    "Kurva di bawah garis menandakan model terlalu percaya diri (*overconfident*)."
                )
                target_bin = st.segmented_control(
                    "Target",
                    options=["kelas_terpilih", "netral"],
                    default="kelas_terpilih",
                    format_func=lambda x: "Kelas terpilih" if x == "kelas_terpilih" else "Kelas Netral",
                    label_visibility="collapsed",
                )
                df_b = kalibrasi_bin_df[kalibrasi_bin_df["target"] == (target_bin or "kelas_terpilih")]
                fig_rel = px.line(
                    df_b,
                    x="prob_mean",
                    y="observed_rate",
                    color="name",
                    markers=True,
                    hover_data=["n"],
                    labels={
                        "prob_mean": "Rata-rata probabilitas prediksi",
                        "observed_rate": "Tingkat aktual teramati",
                        "name": "Varian",
                    },
                )
                fig_rel.add_shape(
                    type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#94a3b8")
                )
                fig_rel.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_rel, width="stretch")

        with col_k2:
            with st.container(border=True):
                st.markdown("**Kinerja peninjauan selektif (`margin < 0.15`)**")
                sel_view = selektif_df[
                    ["name", "n_review", "coverage", "retained_accuracy", "reviewed_error_rate", "coverage_neu"]
                ].copy()
                st.dataframe(
                    sel_view,
                    hide_index=True,
                    column_config={
                        "name": "Varian",
                        "n_review": st.column_config.NumberColumn("Ditinjau", format="%d"),
                        "coverage": st.column_config.NumberColumn("Cakupan", format="percent"),
                        "retained_accuracy": st.column_config.NumberColumn("Akurasi otomatis", format="%.4f"),
                        "reviewed_error_rate": st.column_config.NumberColumn("Error di antrean", format="%.4f"),
                        "coverage_neu": st.column_config.NumberColumn("Cakupan Netral", format="%.4f"),
                    },
                )
                st.caption(
                    "Semakin tinggi **Error di antrean**, semakin efektif ambang margin menyaring prediksi yang meragukan "
                    "untuk ditinjau manusia."
                )

                kal_view = kalibrasi_df[["name", "fold", "temperature", "factor", "val_f1_macro", "outer_f1_macro"]].copy()
                with st.expander("Parameter suhu & faktor netral per fold (P0–P3)", icon=":material/table_chart:"):
                    st.dataframe(
                        kal_view,
                        hide_index=True,
                        column_config={
                            "name": "Varian",
                            "fold": "Fold",
                            "temperature": st.column_config.NumberColumn("Suhu (T)", format="%.4f"),
                            "factor": st.column_config.NumberColumn("Faktor", format="%.3f"),
                            "val_f1_macro": st.column_config.NumberColumn("F1 Val", format="%.4f"),
                            "outer_f1_macro": st.column_config.NumberColumn("F1 Luar", format="%.4f"),
                        },
                    )

        st.subheader("Kurva pelatihan per epoch (Eksperimen v2)")
        st.caption(
            "Menunjukkan proses belajar model dari epoch ke epoch. Jika *train loss* terus turun tetapi *val loss* "
            "mulai naik, itu tanda awal overfitting sehingga pelatihan dihentikan di titik terbaik."
        )
        varian_latih = sorted(semua_epoch_df["name"].unique().tolist())
        idx_def = varian_latih.index(varian_aktif) if varian_aktif in varian_latih else 0
        pilih_ep = st.selectbox(
            "Pilih varian terlatih",
            options=varian_latih,
            index=idx_def,
            format_func=lambda x: INFO_VARIAN.get(x, {"label": x})["label"],
        )

        df_ep = semua_epoch_df[semua_epoch_df["name"] == pilih_ep].copy()
        df_ep["Fold"] = df_ep["fold"].map(lambda f: f"Fold {f}")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            with st.container(border=True):
                st.markdown("**Loss evaluasi (entropi silang 3 kelas)**")
                df_loss = df_ep.melt(
                    id_vars=["Fold", "epoch"],
                    value_vars=["train_loss", "val_loss"],
                    var_name="Bagian",
                    value_name="Loss",
                )
                df_loss["Bagian"] = df_loss["Bagian"].map({"train_loss": "Latih", "val_loss": "Validasi"})
                fig_l = px.line(df_loss, x="epoch", y="Loss", color="Fold", line_dash="Bagian", markers=True)
                fig_l.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(dtick=1))
                st.plotly_chart(fig_l, width="stretch")

        with col_e2:
            with st.container(border=True):
                st.markdown("**F1 Makro per epoch**")
                df_f1 = df_ep.melt(
                    id_vars=["Fold", "epoch"],
                    value_vars=["train_f1", "val_f1"],
                    var_name="Bagian",
                    value_name="F1 Makro",
                )
                df_f1["Bagian"] = df_f1["Bagian"].map({"train_f1": "Latih", "val_f1": "Validasi"})
                fig_f = px.line(df_f1, x="epoch", y="F1 Makro", color="Fold", line_dash="Bagian", markers=True)
                fig_f.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(dtick=1))
                st.plotly_chart(fig_f, width="stretch")

        with st.container(border=True):
            st.markdown("**Sebaran F1 luar per fold (seluruh varian)**")
            st.caption(
                "Kotak yang makin tinggi dan makin pendek menandakan performa tinggi sekaligus stabil "
                "di kelima kelompok tempat uji luar."
            )
            pf_plot = per_fold_df.copy()
            pf_plot["Grup"] = pf_plot["name"].map(lambda n: INFO_VARIAN.get(n, {"grup": "Lainnya"})["grup"])
            pf_plot["Kode"] = pf_plot["name"].map(lambda n: n.split("_")[0])
            fig_box = px.box(
                pf_plot,
                x="Kode",
                y="outer_f1",
                color="Grup",
                points="all",
                hover_data=["name"],
                labels={"Kode": "Varian", "outer_f1": "F1 Makro luar"},
            )
            fig_box.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_box, width="stretch")


if tab_topik:
    with st.container():
        from topik_ui import tampilkan_topik

        tampilkan_topik()


if tab_layanan:
    with st.container():
        from layanan_ui import tampilkan_layanan

        tampilkan_layanan()


if tab_spasial:
    with st.container():
        from spasial_ui import tampilkan_spasial

        tampilkan_spasial()
