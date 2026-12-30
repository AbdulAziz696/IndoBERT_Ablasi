"""Eksperimen v2: kombinasi freeze lebih dalam dengan regularisasi kuat & LLRD untuk good fitting."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Varian:
    loss: str = "ce"
    weight: bool = True
    mining: bool = False
    smoothing: float = 0.0
    freeze: int = 10
    dropout: float = 0.20
    classifier_dropout: float = 0.30
    pool: str = "cls"
    lr: float = 3e-5
    weight_decay: float = 0.01
    weight_exponent: float = 0.50
    llrd: float = 1.0
    epochs: int = 3
    patience: int = 1
    seed: int = 42


VARIAN = {
    # Baseline kontrol: konfigurasi R3_freeze8 sebelumnya
    "R3_ref": Varian(freeze=8),
    # E1: freeze=8 + regularisasi kuat (label smoothing + dropout lebih tinggi)
    "E1_f8_reg": Varian(
        freeze=8, dropout=0.30, classifier_dropout=0.40, smoothing=0.03, weight_decay=0.02
    ),
    # E2: E1 + LLRD 0.80 + LR lebih rendah (2.5e-5)
    "E2_f8_llrd": Varian(
        freeze=8, dropout=0.30, classifier_dropout=0.40, smoothing=0.03,
        weight_decay=0.02, lr=2.5e-5, llrd=0.80
    ),
    # E3: E2 + sedikit penguatan bobot kelas minoritas (exponent 0.60)
    "E3_f8_w06": Varian(
        freeze=8, dropout=0.30, classifier_dropout=0.40, smoothing=0.03,
        weight_decay=0.02, lr=2.5e-5, llrd=0.85, weight_exponent=0.60
    ),
    # E4: konvergensi lebih halus & lambat (lr 2e-5, maks 4 epoch, patience 2)
    "E4_f8_e4": Varian(
        freeze=8, dropout=0.30, classifier_dropout=0.40, smoothing=0.03,
        weight_decay=0.02, lr=2.0e-5, llrd=0.85, epochs=4, patience=2
    ),
    # E5: freeze=6 (6 blok teratas dilatih) + regularisasi kuat + LLRD 0.75
    "E5_f6_reg": Varian(
        freeze=6, dropout=0.30, classifier_dropout=0.40, smoothing=0.03,
        weight_decay=0.03, lr=2.0e-5, llrd=0.75, epochs=4, patience=2
    ),
    # E6: loss ordinal kumulatif (Negatif < Netral < Positif) + freeze=8 + regularisasi
    "E6_f8_ord_reg": Varian(
        loss="ordinal", freeze=8, dropout=0.30, classifier_dropout=0.40,
        weight_decay=0.02, lr=2.5e-5, llrd=0.85, epochs=4, patience=2
    ),
    # E7: loss ordinal + freeze=8 + lr sedikit lebih tinggi & dropout seimbang
    "E7_f8_ord_lr3": Varian(
        loss="ordinal", freeze=8, dropout=0.25, classifier_dropout=0.35,
        weight_decay=0.02, lr=3.0e-5, llrd=0.90, epochs=4, patience=2, seed=77
    ),
    # E8: loss ordinal + penguatan bobot kelas minoritas (exponent 0.60)
    "E8_f8_ord_w06": Varian(
        loss="ordinal", freeze=8, dropout=0.30, classifier_dropout=0.40,
        weight_decay=0.02, lr=2.5e-5, llrd=0.85, weight_exponent=0.60,
        epochs=4, patience=2, seed=123
    ),
    # E9: freeze=8 + SupCon contrastive loss + regularisasi
    "E9_f8_supcon_reg": Varian(
        loss="supcon", freeze=8, dropout=0.30, classifier_dropout=0.40,
        smoothing=0.02, weight_decay=0.02, lr=2.5e-5, llrd=0.85,
        epochs=4, patience=2, seed=42
    ),
    # E10: freeze=8 + seed berbeda (bagging diversity) dengan dropout 0.25
    "E10_f8_ce_s77": Varian(
        freeze=8, dropout=0.25, classifier_dropout=0.35,
        weight_decay=0.02, lr=3.0e-5, llrd=0.95, epochs=3, patience=1, seed=77
    ),
}


def kumulatif(raw):
    # P(Y>0) >= P(Y>1) karena softplus selalu nonnegatif.
    atas = raw[:, 0] - raw[:, 2]
    return torch.stack([atas, atas - F.softplus(raw[:, 1])], dim=1)


def logits_kelas(raw, var):
    if var.loss != "ordinal":
        return raw
    a, b = kumulatif(raw).sigmoid().unbind(dim=1)
    return torch.stack([1 - a, a - b, b], dim=1).clamp_min(1e-9).log()


def supcon(emb, y, suhu=0.1):
    """Kontras terawasi dalam batch, abaikan jangkar tanpa pasangan positif."""
    rep = F.normalize(emb.float(), dim=-1)
    logit = rep @ rep.T / suhu
    diri = torch.eye(len(y), dtype=torch.bool, device=y.device)
    pos = y[:, None].eq(y[None, :]) & ~diri
    lp = F.log_softmax(logit.masked_fill(diri, -1e6), dim=1)
    n = pos.sum(1)
    per = -(lp * pos).sum(1) / n.clamp_min(1)
    return per.sum() / n.gt(0).sum().clamp_min(1)


def objektif(raw, rep, y, w, var):
    if var.loss == "ordinal":
        target = y[:, None] > torch.arange(2, device=y.device)
        each = F.binary_cross_entropy_with_logits(
            kumulatif(raw), target.float(), reduction="none"
        ).mean(1)
    else:
        each = F.cross_entropy(raw, y, reduction="none", label_smoothing=var.smoothing)
        if var.loss == "focal":
            each = each * (1 - (-each).exp()).pow(1.5)
    loss = (each * w).sum() / w.sum()
    if var.loss == "supcon":
        loss = loss + 0.05 * supcon(rep, y)
    return loss


def kepala(net, h, mask, var):
    if var.pool == "meanmax":
        valid = mask.unsqueeze(-1)
        mean = h.masked_fill(~valid, 0.0).sum(1) / valid.sum(1).clamp_min(1)
        mx = h.masked_fill(~valid, torch.finfo(h.dtype).min).amax(1)
        h = ((mean + mx) * 0.5).unsqueeze(1)
    rep = net.bert.pooler(h)
    return net.classifier(net.dropout(rep)).float(), rep
