"""Fine-tuning IndoBERT. Entropi silang evaluasi sama untuk latih, validasi dan fold luar."""
from __future__ import annotations

import contextlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from objektif import Varian, kepala, logits_kelas
from data_dev import LABELS, perlu


@dataclass(frozen=True)
class Konfigurasi:
    seed: int = 42
    folds: int = 5
    batch: int = 32
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup: float = 0.10
    max_grad_norm: float = 1.0
    epochs: int = 3
    patience: int = 1
    dropout: float = 0.20
    classifier_dropout: float = 0.30
    freeze: int = 10
    smoothing: float = 0.
    weight_exponent: float = 0.5
    llrd: float = 1.0
    max_length: int = 160
    eval_batch: int = 48


def acak(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def direktori_model(model: Path | None):
    """Dukung direktori HF mandiri atau konfigurasi dan safetensors di cache proyek."""
    if model is not None:
        config = bobot = model.resolve()
    else:
        cache = Path.home()/".cache/huggingface/hub/models--indobenchmark--indobert-base-p1/snapshots"
        config = cache / "c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2"
        bobot = cache / "586591854cf699c0458277be22d0749c7476e3eb"
    perlu((config/"config.json").is_file() and (bobot/"model.safetensors").is_file(),
          "Bobot dasar tidak ditemukan. Isi --model dengan direktori HF IndoBERT base-p1 lokal.")
    return config, bobot


def model_dasar(cfg: Konfigurasi, model, device):
    acak(cfg.seed)
    sumber, bobot = direktori_model(model)
    tokenizer = AutoTokenizer.from_pretrained(sumber, local_files_only=True)
    config = AutoConfig.from_pretrained(
        sumber, local_files_only=True,
        hidden_dropout_prob=cfg.dropout, attention_probs_dropout_prob=cfg.dropout,
        classifier_dropout=cfg.classifier_dropout,
    )
    config.num_labels = len(LABELS)
    config.id2label = dict(enumerate(LABELS))
    config.label2id = {s: i for i, s in enumerate(LABELS)}
    perlu(config.model_type == "bert" and 0 <= cfg.freeze < config.num_hidden_layers,
          "Diperlukan BERT dengan setidaknya satu blok yang dilatih.")
    if hasattr(config, "_num_labels"):
        config._num_labels = len(LABELS)
    net, info = AutoModelForSequenceClassification.from_pretrained(
        bobot, config=config, local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa", output_loading_info=True,
    )
    # Tolak model yang sudah memiliki kepala klasifikasi terlatih.
    hilang = set(info["missing_keys"])
    perlu(hilang == {"classifier.weight", "classifier.bias"},
          f"Gunakan bobot BERT dasar, periksa missing_keys = {hilang}")
    net.bert.embeddings.requires_grad_(False)
    for blok in net.bert.encoder.layer[:cfg.freeze]:
        blok.requires_grad_(False)
    return net.to(device), tokenizer


def bobot_kelas(y, exponent):
    count = np.bincount(y, minlength=3)
    perlu((count > 0).all(), "Ada kelas kosong di data latih")
    return (len(y) / (len(count) * count)) ** exponent


def cpu_trainable(net):
    return {k: p.detach().cpu().clone() for k, p in net.named_parameters() if p.requires_grad}


def muat_trainable(net, state):
    """Salin hanya parameter terlatih. Parameter beku tidak pernah berubah."""
    with torch.no_grad():
        for k, p in net.named_parameters():
            if p.requires_grad:
                p.copy_(state[k])


def optimizer_baru(net, cfg, langkah):
    """AdamW dengan dukungan LLRD (layer-wise learning rate decay) dan tanpa decay pada bias/LayerNorm."""
    params = []
    kelompok = []

    def tambah(named_params, lr_val):
        decay, no_decay = [], []
        for _, p in named_params:
            if not p.requires_grad:
                continue
            params.append(p)
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)
        if decay:
            kelompok.append({"params": decay, "lr": lr_val, "weight_decay": cfg.weight_decay})
        if no_decay:
            kelompok.append({"params": no_decay, "lr": lr_val, "weight_decay": 0.0})

    # Kepala klasifikasi + pooler selalu memakai LR penuh
    tambah(list(net.bert.pooler.named_parameters()) + list(net.classifier.named_parameters()), cfg.lr)

    # Layer transformer teratas ke bawah mendapat decay LR = cfg.llrd ** depth
    n_layers = len(net.bert.encoder.layer)
    for idx in range(n_layers - 1, cfg.freeze - 1, -1):
        depth = (n_layers - 1) - idx
        lr_layer = cfg.lr * (cfg.llrd ** (depth + 1)) if cfg.llrd < 1.0 else cfg.lr
        tambah(net.bert.encoder.layer[idx].named_parameters(), lr_layer)

    opt = torch.optim.AdamW(kelompok, lr=cfg.lr, fused=params[0].is_cuda)
    sched = get_linear_schedule_with_warmup(opt, round(cfg.warmup * langkah), langkah)
    return opt, sched, params


def metrik(logits, y):
    loss = F.cross_entropy(logits.float(), y).item()
    pred = logits.argmax(1).cpu().numpy()
    f1 = f1_score(y.cpu().numpy(), pred, labels=[0, 1, 2], average="macro", zero_division=0)
    perlu(np.isfinite(loss), "Loss tidak terbatas. Pelatihan dihentikan.")
    return loss, float(f1)


class Mesin:
    def __init__(self, net, df, cfg, device, cache=True):
        self.var = Varian(freeze=cfg.freeze, dropout=cfg.dropout)
        self.df = df
        self.net, self.cfg, self.device = net, cfg, device
        self.y = df.y.to_numpy(copy=True)
        self.labels = torch.as_tensor(self.y, device=device)
        self.lengths = np.array([len(t) for t in df.tokens])
        ids = np.full((len(df), cfg.max_length), net.config.pad_token_id, dtype=np.int64)
        for i, t in enumerate(df.tokens):
            ids[i, :len(t)] = t
        self.ids = torch.as_tensor(ids, device=device)
        self.valid = torch.as_tensor(
            np.arange(cfg.max_length)[None, :] < self.lengths[:, None], device=device)
        self.bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.cache = None
        self.init_state = cpu_trainable(net)
        if cache and cfg.freeze > 0 and device.type == "cuda":
            self.buat_cache(np.arange(len(df)))

    def amp(self):
        if self.bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def potong(self, ix):
        lebar = min(self.cfg.max_length, 8 * math.ceil(self.lengths[ix].max() / 8))
        return torch.as_tensor(ix, device=self.device), lebar

    def representasi(self, ix, penuh=False):
        ids, w = self.potong(ix)
        mask = self.valid[ids, :w]
        with self.amp():
            if penuh or self.cache is None:
                h = self.net.bert(input_ids=self.ids[ids, :w], attention_mask=mask).last_hidden_state
            else:
                h = self.cache[self.pos[ids, :w]]
                for blok in self.net.bert.encoder.layer[self.cfg.freeze:]:
                    h = blok(h, attention_mask=mask[:, None, None, :])
                    if isinstance(h, tuple):
                        h = h[0]
            return kepala(self.net, h, mask, self.var)

    def penuh(self, ix):
        return logits_kelas(self.representasi(ix, True)[0], self.var)

    def maju(self, ix):
        return logits_kelas(self.representasi(ix)[0], self.var)

    @torch.no_grad()
    def buat_cache(self, dev):
        """Cache hanya representasi pralatih statis. Tidak ada fitting, label atau data uji."""
        self.net.eval()
        need = int(self.lengths[dev].sum()) * self.net.config.hidden_size * 4
        if torch.cuda.mem_get_info()[0] < need + 2_500_000_000:
            print("VRAM terbatas, gunakan jalur HF biasa.", flush=True)
            return
        self.pos = torch.zeros_like(self.ids)
        self.cache = torch.zeros((int(self.lengths[dev].sum()) + 1, self.net.config.hidden_size),
                                 device=self.device, dtype=torch.float32)
        order = dev[np.argsort(self.lengths[dev])]
        start = 1
        for i in range(0, len(order), self.cfg.eval_batch):
            ix = order[i:i+self.cfg.eval_batch]
            ids, w = self.potong(ix)
            mask = self.valid[ids, :w]
            with self.amp():
                out = self.net.bert(input_ids=self.ids[ids, :w], attention_mask=mask,
                                    output_hidden_states=True)
                h = out.hidden_states[self.cfg.freeze].float()
            n = int(self.lengths[ix].sum())
            self.cache[start:start+n] = h[mask]
            pos = torch.zeros_like(self.ids[ids, :w])
            pos[mask] = torch.arange(start, start+n, device=self.device)
            self.pos[ids, :w] = pos
            start += n
            del h, out
        # Bila backend tidak ekuivalen, gunakan forward HF biasa.
        probe = order[::max(1, len(order)//16)]
        err = (self.maju(probe) - self.penuh(probe)).abs().max().item()
        print(f"Pemeriksaan jalur beku, deviasi logit maksimum {err:.7f}", flush=True)
        if err > .005 or not math.isfinite(err):
            self.cache = None
            print("Cache dinonaktifkan karena perbedaan numerik.", flush=True)

    @torch.no_grad()
    def evaluasi(self, idx, penuh=False):
        self.net.eval()
        order = np.argsort(self.lengths[idx])
        maju = self.penuh if penuh else self.maju
        n = self.cfg.eval_batch
        z = torch.cat([maju(idx[order[i:i+n]]) for i in range(0, len(idx), n)])
        z = z[torch.as_tensor(np.argsort(order), device=self.device)]
        loss, f1 = metrik(z, self.labels[torch.as_tensor(idx, device=self.device)])
        return loss, f1, z.softmax(1).cpu().numpy()

