"""Closed-set metrics, cluster bootstrap, paired tests and Holm correction.

Definitions (used in every result file)
  seen classes      : classes with training flows AND test flows
  macro_f1_seen     : macro-F1 over seen classes, computed on test flows whose true class is seen
  supported classes : seen classes with at least `min_support` test flows
  macro_f1_supported: macro-F1 over supported classes (the headline metric)
  unseen classes    : test classes without training flows (P4); reported separately (share flagged as any attack)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def confusion(y, p, K, w=None):
    return np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)


def f1_vector(cm):
    tp = np.diag(cm).astype(float)
    row, col = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(col > 0, tp / col, 0.0)
        rec = np.where(row > 0, tp / row, 0.0)
        f1 = np.where(row + col > 0, 2 * tp / (row + col), 0.0)
    return prec, rec, f1


def class_sets(y, train_classes, K, min_support):
    sup = np.bincount(y, minlength=K)
    tc = set(int(c) for c in train_classes)
    seen = [c for c in range(K) if c in tc and sup[c] > 0]
    supported = [c for c in seen if sup[c] >= min_support]
    unseen = [c for c in range(K) if sup[c] > 0 and c not in tc]
    return seen, supported, unseen, sup


def macro_f1(y, p, K, classes):
    if not classes:
        return None
    m = np.isin(y, classes)
    _, _, f1 = f1_vector(confusion(y[m], p[m], K))
    return float(np.mean(f1[classes]))


def report(y, p, K, train_classes, min_support, names, benign):
    y, p = np.asarray(y, np.int64), np.asarray(p, np.int64)
    seen, supported, unseen, sup = class_sets(y, train_classes, K, min_support)
    m = np.isin(y, seen)
    cm = confusion(y[m], p[m], K)
    prec, rec, f1 = f1_vector(cm)
    R = {"n_test": int(len(y)), "seen_classes": [names[c] for c in seen],
         "supported_classes": [names[c] for c in supported], "unseen_classes": [names[c] for c in unseen],
         "macro_f1_seen": float(np.mean(f1[seen])) if seen else None,
         "macro_f1_supported": float(np.mean(f1[supported])) if supported else None,
         "accuracy_seen": float((y[m] == p[m]).mean()) if m.any() else None,
         "balanced_accuracy_seen": float(np.mean(rec[seen])) if seen else None,
         "per_class": {names[c]: {"support": int(sup[c]), "f1": float(f1[c]), "precision": float(prec[c]),
                                  "recall": float(rec[c]), "in_train": c in set(int(t) for t in train_classes)}
                       for c in range(K) if sup[c] > 0}}
    if benign in set(int(t) for t in train_classes):
        att, patt = y != benign, p != benign
        R["binary"] = {"detection_rate": float(patt[att].mean()) if att.any() else None,
                       "false_alarm_rate": float(patt[~att].mean()) if (~att).any() else None}
    if unseen:
        u = np.isin(y, unseen)
        R["unseen"] = {"test_share": float(u.mean()), "flagged_as_attack": float((p[u] != benign).mean())}
    return R


# ----------------------------------------------------------------------------------------------
def _aggregate(cl, *arrs):
    df = pd.DataFrame({"c": cl, **{f"a{i}": a for i, a in enumerate(arrs)}})
    g = df.groupby(list(df.columns), sort=False).size().reset_index(name="n")
    codes, _ = pd.factorize(g["c"])
    return codes, [g[f"a{i}"].to_numpy() for i in range(len(arrs))], g["n"].to_numpy().astype(float)


def cluster_boot_f1(y, p, cl, K, classes, n_boot, seed=0, p2=None):
    """Poisson cluster bootstrap of macro-F1 over `classes` (or of the paired difference p - p2)."""
    if not classes:
        return None
    m = np.isin(y, classes)
    y, p, cl = y[m], p[m], cl[m]
    rng = np.random.RandomState(seed)
    if p2 is None:
        codes, (yy, pp), n = _aggregate(cl, y, p)
    else:
        codes, (yy, pp, qq), n = _aggregate(cl, y, p, p2[m])
    nc = codes.max() + 1
    out = np.empty(n_boot)
    for b in range(n_boot):
        w = rng.poisson(1.0, nc)[codes] * n
        f = f1_vector(confusion(yy, pp, K, w))[2][classes].mean()
        if p2 is not None:
            f -= f1_vector(confusion(yy, qq, K, w))[2][classes].mean()
        out[b] = f
    return out


def ci(a, level=0.95):
    if a is None or len(a) == 0:
        return None
    lo, hi = np.percentile(a, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return [float(lo), float(hi)]


def boot_p(diffs):
    """Two-sided bootstrap p-value for H0: difference = 0."""
    if diffs is None:
        return None
    d = np.asarray(diffs)
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d)))


def mcnemar(y, p1, p2):
    a, b = p1 == y, p2 == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "p": 1.0}
    return {"n01": n01, "n10": n10, "p": float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)}


def t_ci(v, level=0.95):
    v = np.asarray([x for x in v if x is not None], float)
    if len(v) == 0:
        return {"n": 0, "mean": None, "ci": None, "sd": None}
    if len(v) == 1:
        return {"n": 1, "mean": float(v[0]), "ci": None, "sd": None}
    h = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"n": int(len(v)), "mean": float(v.mean()), "ci": [float(v.mean() - h), float(v.mean() + h)],
            "sd": float(v.std(ddof=1))}


def paired_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a - b, (a - b)[0]):
        return None
    return float(stats.ttest_rel(a, b).pvalue)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (None entries are passed through)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    out = list(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    m, run = len(order), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        out[i] = run
    return out
