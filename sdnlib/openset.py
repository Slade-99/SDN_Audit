"""Unknown-attack (open-set) scores and metrics. Higher score = more likely unknown.
The threshold tau is the 95th percentile of the score on KNOWN VALIDATION flows (target 5% false alarms)."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture

from .metrics import confusion, f1_vector


def msp(logits):
    return 1.0 - softmax(logits, axis=1).max(1)


def energy(logits):
    return -logsumexp(logits, axis=1)


class Mahalanobis:
    """Class means and a shared covariance of training embeddings; score = min squared distance."""

    def __init__(self, H, y):
        cs = np.unique(y)
        self.mu = np.stack([H[y == c].mean(0) for c in cs])
        R = H - self.mu[np.searchsorted(cs, y)]
        cov = np.cov(R, rowvar=False) + 1e-6 * np.eye(H.shape[1])
        self.P = np.linalg.pinv(cov)

    def __call__(self, H, chunk=100_000):
        out = np.empty(len(H))
        for i in range(0, len(H), chunk):
            A = H[i:i + chunk]
            d = np.stack([np.einsum("ij,jk,ik->i", A - m, self.P, A - m) for m in self.mu], 1)
            out[i:i + chunk] = d.min(1)
        return out


class ClassGMM:
    """Per-class diagonal GMMs (<= 4 components) on training embeddings; score = -max_c log p(h | c)  (Eq. 1)."""

    def __init__(self, H, y, seed, fit_max, ncomp=4):
        rng = np.random.RandomState(seed)
        self.g = []
        for c in np.unique(y):
            ii = np.where(y == c)[0]
            if len(ii) > fit_max:
                ii = rng.choice(ii, fit_max, replace=False)
            self.g.append(GaussianMixture(max(1, min(ncomp, len(ii) // 20)), covariance_type="diag",
                                          reg_covar=1e-3, random_state=seed).fit(H[ii]))

    def __call__(self, H):
        return -np.max(np.stack([g.score_samples(H) for g in self.g], 1), 1)


class UncondGMM:
    def __init__(self, H, y, seed, fit_max, ncomp=4):
        rng = np.random.RandomState(seed)
        ii = np.arange(len(H)) if len(H) <= fit_max else rng.choice(len(H), fit_max, replace=False)
        self.g = GaussianMixture(ncomp * len(np.unique(y)), covariance_type="diag", reg_covar=1e-3,
                                 random_state=seed).fit(H[ii])

    def __call__(self, H):
        return -self.g.score_samples(H)


def percentile_rank(ref, s):
    ref = np.sort(ref)
    return np.searchsorted(ref, s, side="right") / max(len(ref), 1)


def fuse(*pairs):
    """Rank fusion: each score -> its percentile among known validation scores; take the maximum."""
    v = [percentile_rank(sv, s) for sv, s in pairs]
    return np.max(np.stack(v, 0), 0)


def oscr(s_k, correct_k, s_u):
    """Area under the correct-classification rate vs false-acceptance rate curve (Dhamija et al.)."""
    thr = np.unique(np.concatenate([s_k, s_u]))
    sk_sorted = np.sort(s_k)
    corr_sorted = np.sort(s_k[correct_k])
    su_sorted = np.sort(s_u)
    ccr = np.searchsorted(corr_sorted, thr, side="right") / max(len(s_k), 1)
    fpr = np.searchsorted(su_sorted, thr, side="right") / max(len(s_u), 1)
    o = np.argsort(fpr, kind="stable")
    fpr, ccr = np.concatenate([[0], fpr[o]]), np.concatenate([[0], ccr[o]])
    return float(np.trapezoid(ccr, fpr) if hasattr(np, "trapezoid") else np.trapz(ccr, fpr))


def evaluate(s_val, s_k, s_u, y_k, pred_k, pred_u, K, benign):
    """Metrics for one score. y_k/pred_k: true/closed-set predicted labels of known test flows (0..K-1 in the
    known-class space); pred_u: closed-set predictions for unknown flows."""
    y = np.r_[np.zeros(len(s_k)), np.ones(len(s_u))]
    s = np.r_[s_k, s_u]
    tau = float(np.quantile(s_val, 0.95))
    thr95 = np.quantile(s_u, 0.05)
    rej_k, rej_u = s_k > tau, s_u > tau
    # open-set macro-F1: known classes + 'unknown' (index K)
    pk = np.where(rej_k, K, pred_k)
    pu = np.where(rej_u, K, pred_u)
    cm = confusion(np.r_[y_k, np.full(len(s_u), K)].astype(np.int64), np.r_[pk, pu].astype(np.int64), K + 1)
    f1 = f1_vector(cm)[2]
    present = sorted(set(np.unique(y_k).tolist())) + [K]
    return {"auroc": float(roc_auc_score(y, s)), "aupr": float(average_precision_score(y, s)),
            "fpr95": float((s_k >= thr95).mean()), "tpr_at_tau": float(rej_u.mean()),
            "fa_at_tau": float(rej_k.mean()), "open_macro_f1": float(f1[present].mean()),
            "oscr": oscr(s_k, pred_k == y_k, s_u),
            "caught": float((rej_u | (pred_u != benign)).mean()) if benign is not None else None,
            "n_known": int(len(s_k)), "n_unknown": int(len(s_u))}
