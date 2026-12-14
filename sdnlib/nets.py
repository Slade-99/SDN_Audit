"""Neural models (MLP, 1D-CNN, CNN-BiLSTM, base hybrid, extended hybrid and its ablation variants),
the wide-stream GMM features, and one training loop shared by all of them.

Training: AdamW (weight decay 1e-4), cosine schedule, batch `nn_batch`, class-weighted cross-entropy
(weights (n / (K n_c))^0.5), early stopping on validation macro-F1. The seed sets torch/numpy RNGs
(initialisation, batch order) and the GMM initialisation. Everything estimated is fitted on training rows only."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from tqdm.auto import tqdm

from .metrics import macro_f1


# ----------------------------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d, K, wdim=0, width=1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 128 * width), nn.ReLU(), nn.Dropout(0.1),
                               nn.Linear(128 * width, 64), nn.ReLU())
        self.out = nn.Linear(64, K)

    def forward(self, x, w=None):
        h = self.f(x)
        return self.out(h), h


class CNN1D(nn.Module):
    def __init__(self, d, K, wdim=0, width=1):
        super().__init__()
        c = 32 * width
        self.c = nn.Sequential(nn.Conv1d(1, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
                               nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(), nn.AdaptiveAvgPool1d(8))
        self.fc = nn.Sequential(nn.Linear(8 * c, 64), nn.ReLU())
        self.out = nn.Linear(64, K)

    def forward(self, x, w=None):
        h = self.fc(self.c(x.unsqueeze(1)).flatten(1))
        return self.out(h), h


class CNNBiLSTM(nn.Module):
    def __init__(self, d, K, wdim=0, width=1):
        super().__init__()
        c = 32 * width
        self.c = nn.Sequential(nn.Conv1d(1, c, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.l = nn.LSTM(c, c, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(2 * c, 64), nn.ReLU())
        self.out = nn.Linear(64, K)

    def forward(self, x, w=None):
        o, _ = self.l(self.c(x.unsqueeze(1)).transpose(1, 2))
        h = self.fc(o.mean(1))
        return self.out(h), h


class BaseHybrid(nn.Module):
    """Conv1D(64) -> 4-head self-attention (key dim 32) with residual + LayerNorm -> average pooling;
    wide stream: posteriors of a 10-component full-covariance input GMM -> FC 32; fusion FC 128, dropout 0.3."""

    def __init__(self, d, K, wdim=10, width=1, heads=4, kd=32):
        super().__init__()
        c = 64 * width
        self.h, self.kd = heads, kd
        self.conv = nn.Conv1d(1, c, 3, padding=1)
        self.q, self.k, self.v = (nn.Linear(c, heads * kd) for _ in range(3))
        self.o = nn.Linear(heads * kd, c)
        self.ln = nn.LayerNorm(c)
        self.wide = nn.Sequential(nn.Linear(wdim, 32), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(c + 32, 128), nn.ReLU())
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128, K)

    def forward(self, x, w=None):
        c = F.relu(self.conv(x.unsqueeze(1))).transpose(1, 2)
        B, L, _ = c.shape
        sp = lambda t: t.view(B, L, self.h, self.kd).transpose(1, 2)
        a = F.scaled_dot_product_attention(sp(self.q(c)), sp(self.k(c)), sp(self.v(c)))
        z = self.ln(c + self.o(a.transpose(1, 2).reshape(B, L, -1))).mean(1)
        h = self.fc(torch.cat([z, self.wide(w)], 1))
        return self.out(self.drop(h)), h


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c)
        self.c2, self.b2 = nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


class ExtHybrid(nn.Module):
    """Deep stream: conv stem + 2 residual blocks + positional embedding + 4-head self-attention, mean||max pooling.
    Wide stream: standardised per-class GMM log-likelihoods on a PCA-16 projection (FC 32). Fusion FC 64 = embedding h.
    Flags switch components off for the equal-budget ablation."""

    def __init__(self, d, K, wdim=0, width=1, attn=True, res=True, cnn=True, wide=True, wide_only=False):
        super().__init__()
        c = 32 * width
        self.cfg = dict(attn=attn, res=res, cnn=cnn, wide=wide, wide_only=wide_only)
        parts = 0
        if not wide_only:
            if cnn:
                self.stem = nn.Sequential(nn.Conv1d(1, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU())
                self.res = nn.Sequential(ResBlock(c), ResBlock(c)) if res else nn.Sequential(
                    nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
                    nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU())
                if attn:
                    self.pos = nn.Parameter(torch.zeros(1, d, c))
                    self.mha = nn.MultiheadAttention(c, 4, batch_first=True, dropout=0.1)
                    self.ln = nn.LayerNorm(c)
                self.deep = nn.Sequential(nn.Linear(2 * c, 64), nn.ReLU())
            else:
                self.deep = nn.Sequential(nn.Linear(d, 128 * width), nn.ReLU(), nn.Linear(128 * width, 64), nn.ReLU())
            parts += 64
        if wide or wide_only:
            self.widefc = nn.Sequential(nn.Linear(wdim, 32), nn.ReLU())
            parts += 32
        self.fuse = nn.Sequential(nn.Linear(parts, 64), nn.ReLU())
        self.out = nn.Linear(64, K)

    def forward(self, x, w=None):
        z = []
        f = self.cfg
        if not f["wide_only"]:
            if f["cnn"]:
                t = self.res(self.stem(x.unsqueeze(1))).transpose(1, 2)
                if f["attn"]:
                    t = t + self.pos
                    a, _ = self.mha(t, t, t, need_weights=False)
                    t = self.ln(t + a)
                z.append(self.deep(torch.cat([t.mean(1), t.amax(1)], 1)))
            else:
                z.append(self.deep(x))
        if f["wide"] or f["wide_only"]:
            z.append(self.widefc(w))
        h = self.fuse(torch.cat(z, 1))
        return self.out(h), h


VARIANTS = {"ext": {}, "ext:no_attn": {"attn": False}, "ext:no_res": {"res": False}, "ext:no_cnn": {"cnn": False},
            "ext:no_wide": {"wide": False}, "ext:uncond_wide": {}, "ext:wide_only": {"wide_only": True}}


def wide_kind(name):
    if name == "base":
        return "base"
    if name == "ext:uncond_wide":
        return "uncond"
    if name == "ext:no_wide" or not name.startswith("ext"):
        return None
    return "cc"


def build(name, d, K, wdim, hp):
    w = int(hp.get("width", 1))
    if name == "mlp":
        return MLP(d, K, wdim, w)
    if name == "cnn":
        return CNN1D(d, K, wdim, w)
    if name == "bilstm":
        return CNNBiLSTM(d, K, wdim, w)
    if name == "base":
        return BaseHybrid(d, K, wdim, w)
    if name in VARIANTS:
        return ExtHybrid(d, K, wdim, w, **VARIANTS[name])
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------
def _diag_logpdf(Z, gm):
    """Per-component weighted log densities (n, m) of a diagonal sklearn GaussianMixture."""
    var = gm.covariances_
    out = np.empty((len(Z), len(gm.weights_)))
    for j in range(len(gm.weights_)):
        out[:, j] = (np.log(gm.weights_[j]) - 0.5 * (np.log(2 * np.pi * var[j]).sum()
                                                    + (((Z - gm.means_[j]) ** 2) / var[j]).sum(1)))
    return out


class Wide:
    """Wide-stream features. kind: 'base' (posteriors of a 10-comp full-cov input GMM; its NLL is the gatekeeper),
    'cc' (per-class diagonal GMM log-likelihoods on PCA-16, standardised), 'uncond' (one diagonal GMM with the same
    total number of components, per-component weighted log densities, standardised). GMMs are fitted on at most
    `fit_max` training flows (per class for 'cc'); PCA on all training flows."""

    def __init__(self, kind, X, y, K, seed, fit_max, ncomp=4, pca_dim=16):
        rng = np.random.RandomState(seed)
        sub = lambda ii: ii if len(ii) <= fit_max else rng.choice(ii, fit_max, replace=False)
        self.kind = kind
        allidx = np.arange(len(X))
        if kind == "base":
            self.g = GaussianMixture(10, covariance_type="full", reg_covar=1e-3, max_iter=200,
                                     random_state=seed).fit(X[sub(allidx)])
            self.dim = 10
            return
        self.pca = PCA(min(pca_dim, X.shape[1]), random_state=seed).fit(X[sub(allidx)] if len(X) > 2_000_000 else X)
        Z = self.pca.transform(X)
        if kind == "cc":
            self.gs = []
            for c in range(K):
                ii = np.where(y == c)[0]
                if len(ii) < 2:                  # a GMM needs >= 2 flows; such a class gets the floor value
                    self.gs.append(None)
                    continue
                ii = sub(ii)
                m = max(1, min(ncomp, len(ii) // 20))
                self.gs.append(GaussianMixture(m, covariance_type="diag", reg_covar=1e-3,
                                               random_state=seed).fit(Z[ii]))
            self.dim = K
        else:
            ii = sub(allidx)
            self.g = GaussianMixture(ncomp * K, covariance_type="diag", reg_covar=1e-3,
                                     random_state=seed).fit(Z[ii])
            self.dim = ncomp * K
        L = self._raw_Z(Z)
        self.mu, self.sd = L.mean(0), L.std(0) + 1e-6

    def _raw_Z(self, Z):
        if self.kind == "cc":
            return np.stack([np.clip(g.score_samples(Z), -500, 50) if g is not None else np.full(len(Z), -500.0)
                             for g in self.gs], 1)
        return np.clip(_diag_logpdf(Z, self.g), -500, 50)

    def __call__(self, X, chunk=200_000):
        out = np.empty((len(X), self.dim), np.float32)
        for i in range(0, len(X), chunk):
            A = X[i:i + chunk]
            if self.kind == "base":
                out[i:i + chunk] = self.g.predict_proba(A)
            else:
                out[i:i + chunk] = np.clip((self._raw_Z(self.pca.transform(A)) - self.mu) / self.sd, -10, 10)
        return out

    def gate(self, X, chunk=200_000):
        """Input-GMM negative log-likelihood (base kind only)."""
        return np.concatenate([-self.g.score_samples(X[i:i + chunk]) for i in range(0, len(X), chunk)])


# ----------------------------------------------------------------------------------------------
class FittedNN:
    """A trained network plus its wide features and the train-class index map."""

    def __init__(self, net, wide, classes, device, batch):
        self.net, self.wide, self.classes, self.device, self.batch = net, wide, classes, device, batch
        self.history = {}

    @torch.no_grad()
    def forward(self, X, want_h=False, bs=8192):
        self.net.eval()
        W = self.wide(X) if self.wide is not None else None
        L, H = [], []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(self.device)
            wb = torch.from_numpy(W[i:i + bs]).to(self.device) if W is not None else None
            lo, h = self.net(xb, wb)
            L.append(lo.float().cpu().numpy())
            if want_h:
                H.append(h.float().cpu().numpy())
        L = np.concatenate(L) if L else np.zeros((0, len(self.classes)), np.float32)
        return (L, np.concatenate(H)) if want_h else L

    def predict(self, X):
        return self.classes[self.forward(X).argmax(1)]


def fit_nn(ctx, name, hp, P, seed, max_epochs, patience, desc="", fixed_epochs=False, Xtr=None, ytr=None,
           Xva=None, yva=None):
    """Train network `name`. Labels are remapped to the classes present in training."""
    dev, E = ctx.device, ctx.E
    Xtr = P.Xtr if Xtr is None else Xtr
    ytr = P.ytr if ytr is None else ytr
    Xva = P.Xva if Xva is None else Xva
    yva = P.yva if yva is None else yva
    torch.manual_seed(seed)
    np.random.seed(seed)
    classes = np.unique(ytr)
    g2l = np.full(int(max(ytr.max(), yva.max() if len(yva) else 0)) + 1, -1)
    g2l[classes] = np.arange(len(classes))
    K = len(classes)
    yl = g2l[ytr]
    vm = np.isin(yva, classes)
    Xv, yv = Xva[vm], g2l[yva[vm]]
    kind = wide_kind(name)
    t0 = time.time()
    wide = Wide(kind, Xtr, yl, K, seed, E["gmm_fit_max"]) if kind else None
    wfit = round(time.time() - t0, 1)
    net = build(name, Xtr.shape[1], K, wide.dim if wide else 0, hp).to(dev)
    fn = FittedNN(net, wide, classes, dev, E["nn_batch"])
    Wtr = wide(Xtr) if wide else None
    cnt = np.bincount(yl, minlength=K).astype(float)
    cw = torch.tensor((cnt.sum() / (K * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32, device=dev)
    nbytes = Xtr.nbytes + (Wtr.nbytes if Wtr is not None else 0)
    on_dev = dev.type == "cuda" and nbytes < ctx.gpu_bytes
    tX = torch.from_numpy(Xtr)
    tY = torch.from_numpy(yl.astype(np.int64))
    tW = torch.from_numpy(Wtr) if Wtr is not None else None
    if on_dev:
        tX, tY = tX.to(dev), tY.to(dev)
        tW = tW.to(dev) if tW is not None else None
    bs = E["nn_batch"]
    n = len(tX)
    steps = (n + bs - 1) // bs
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs * steps)
    gen = torch.Generator(device=tX.device).manual_seed(seed)
    best, best_ep, best_state, bad, curve = -1.0, 0, None, 0, []
    eb = tqdm(range(max_epochs), desc=f"{desc} {name}".strip(), leave=False, position=1)
    t1 = time.time()
    for ep in eb:
        net.train()
        perm = torch.randperm(n, device=tX.device, generator=gen)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            xb, yb = tX[b].to(dev, non_blocking=True), tY[b].to(dev, non_blocking=True)
            wb = tW[b].to(dev, non_blocking=True) if tW is not None else None
            logits, _ = net(xb, wb)
            loss = F.cross_entropy(logits, yb, weight=cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        pv = fn.forward(Xv).argmax(1) if len(Xv) else np.zeros(0, int)
        f = macro_f1(yv, pv, K, sorted(set(np.unique(yv).tolist()))) if len(Xv) else 0.0
        curve.append(round(float(f), 5))
        eb.set_postfix(val_f1=f"{f:.4f}")
        if f > best + 1e-4:
            best, best_ep, bad = f, ep + 1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            bad += 1
            if not fixed_epochs and bad >= patience:
                break
    eb.close()
    net.load_state_dict(best_state)
    fn.history = {"epochs_run": len(curve), "best_epoch": best_ep, "val_macro_f1": float(best), "val_curve": curve,
                  "train_s": round(time.time() - t1, 1), "wide_fit_s": wfit, "data_on_gpu": on_dev,
                  "params": int(sum(p.numel() for p in net.parameters()))}
    return fn