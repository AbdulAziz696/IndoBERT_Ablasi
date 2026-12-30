"""Ablasi satu faktor. Semua model selain CE memakai bobot kelas yang sama."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Varian:
    loss: str = "ce"
    weight: bool = True
    mining: bool = False
    smoothing: float = 0.
    freeze: int = 10
    dropout: float = .2
    pool: str = "cls"


VARIAN = {
    "L0_ce": Varian(weight=False),
    "L1_weight": Varian(),
    "L2_focal": Varian(loss="focal"),
    "L3_ordinal": Varian(loss="ordinal"),
    "L4_supcon": Varian(loss="supcon"),
    "L5_mining": Varian(mining=True),
    "R1_smoothing": Varian(smoothing=.02),
    "R2_dropout": Varian(dropout=.3),
    "R3_freeze8": Varian(freeze=8),
    "R4_meanmax": Varian(pool="meanmax"),
}


def kumulatif(raw):
    # P(Y>0) >= P(Y>1) karena softplus selalu nonnegatif.
    atas = raw[:,0] - raw[:,2]
    return torch.stack([atas, atas - F.softplus(raw[:,1])], dim=1)


def logits_kelas(raw, var):
    if var.loss != "ordinal":
        return raw
    a,b = kumulatif(raw).sigmoid().unbind(dim=1)
    return torch.stack([1-a, a-b, b], dim=1).clamp_min(1e-9).log()


def supcon(emb, y, suhu=.1):
    """Kontras terawasi dalam batch, abaikan jangkar tanpa pasangan positif."""
    rep = F.normalize(emb.float(), dim=-1)
    logit = rep @ rep.T / suhu
    diri = torch.eye(len(y), dtype=torch.bool, device=y.device)
    pos = y[:,None].eq(y[None,:]) & ~diri
    lp = F.log_softmax(logit.masked_fill(diri,-1e6), dim=1)
    n = pos.sum(1)
    per = -(lp*pos).sum(1) / n.clamp_min(1)
    return per.sum() / n.gt(0).sum().clamp_min(1)


def objektif(raw, rep, y, w, var):
    if var.loss == "ordinal":
        target = y[:,None] > torch.arange(2, device=y.device)
        each = F.binary_cross_entropy_with_logits(
            kumulatif(raw), target.float(), reduction="none").mean(1)
    else:
        each = F.cross_entropy(raw, y, reduction="none", label_smoothing=var.smoothing)
        if var.loss == "focal":
            each = each * (1-(-each).exp()).pow(1.5)
    loss = (each*w).sum()/w.sum()
    if var.loss == "supcon":
        loss = loss + .05 * supcon(rep, y)
    return loss


def kepala(net, h, mask, var):
    if var.pool == "meanmax":
        # Gabung mean dan max berbobot sama tanpa parameter baru. Abaikan padding.
        valid = mask.unsqueeze(-1)
        mean = h.masked_fill(~valid, 0.).sum(1) / valid.sum(1).clamp_min(1)
        mx = h.masked_fill(~valid, torch.finfo(h.dtype).min).amax(1)
        h = ((mean+mx)*.5).unsqueeze(1)
    rep = net.bert.pooler(h)
    return net.classifier(net.dropout(rep)).float(), rep
