"""Stage crossdata: train on one CICFlowMeter dataset, test on another (the enabled ones among InSDN,
ASEADOS-SDN-IoT and CIC-IDS2017;
LAN-SDN-NIDS, SDN-DDoS Traffic and SDNFlow use different feature extractors and are not included).
Shared features: same CICFlowMeter quantity in all three releases (CIC names mapped), not constant in any.
Tasks: binary (benign vs attack) and the five shared classes (Benign, DoS, DDoS, Probe/PortScan, Bot).
Source: random 60/10/30 of its deduplicated flows (seed). Target: ALL its deduplicated flows of the shared classes
(diagonal = source test split). Controls (RF only, use unlabelled target data, marked as such): KS-based feature
selection and per-domain standardisation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.stats import ks_2samp
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

from . import data as Dm
from .cic_map import CIC2IN
from .exp_audit import feat_col, load_raw
from .metrics import report
from .models import fit_predict
from .runner import Unit

CROSS_ALL = ["insdn", "aseados", "cic2017"]


def members(ctx):
    """CICFlowMeter datasets enabled in config.toml (at least two are needed)."""
    return [d for d in CROSS_ALL if ctx.cfg["datasets"].get(d, {}).get("enabled", False)]
SHARED = ["Benign", "DoS", "DDoS", "Probe", "Bot"]
TO_SHARED = {"insdn": {"Normal": "Benign", "DoS": "DoS", "DDoS": "DDoS", "Probe": "Probe", "BOTNET": "Bot"},
             "aseados": {"Benign": "Benign", "Dos": "DoS", "DDoS": "DDoS", "Prob": "Probe", "Bot": "Bot"},
             "cic2017": {"Benign": "Benign", "DoS": "DoS", "DDoS": "DDoS", "PortScan": "Probe", "Bot": "Bot"}}
_CACHE = {}


def shared(ctx):
    CROSS = members(ctx)
    key = ("quick" if ctx.quick else "full") + "_" + "-".join(CROSS)
    if key in _CACHE:
        return _CACHE[key]
    p = ctx.cache / "crossdata" / f"shared_{key}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        out = {"features": [str(x) for x in z["features"]]}
        for ds in CROSS:
            out[ds] = (z[f"X_{ds}"], z[f"y_{ds}"])
        _CACHE[key] = out
        return out
    frames, names = {}, {}
    for ds in CROSS:
        D = ctx.data(ds)
        df = load_raw(ctx, ds, kept_only=True, columns=list(D.cols["all_candidates"]) + ["label"])
        cols = D.cols["all_candidates"]
        m = {c: (CIC2IN.get(c) if ds == "cic2017" else c) for c in cols}
        names[ds] = {v: c for c, v in m.items() if v}
        frames[ds] = df
    common = sorted(set.intersection(*[set(n) for n in names.values()]))
    keep = []
    for f in common:
        ok = True
        for ds in CROSS:
            v = frames[ds][feat_col(frames[ds], names[ds][f])].to_numpy()
            ok &= bool(np.nanmax(v) > np.nanmin(v))
        if ok:
            keep.append(f)
    out = {"features": keep}
    arrs = {"features": np.array(keep)}
    for ds in CROSS:
        df = frames[ds]
        lab = df["label"].astype(str).map(TO_SHARED[ds])
        m = lab.notna().to_numpy()
        X = np.stack([df[feat_col(df, names[ds][f])].to_numpy(np.float32)[m] for f in keep], 1)
        y = lab[m].map({c: i for i, c in enumerate(SHARED)}).to_numpy().astype(np.int64)
        out[ds] = (X, y)
        arrs[f"X_{ds}"], arrs[f"y_{ds}"] = X, y
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **arrs)
    _CACHE[key] = out
    return out


def unit_cross(ctx, src, tgt, model, seed, task, control):
    Z = shared(ctx)
    E = ctx.E
    Xs, ys = Z[src]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ys))
    tr, va, te = perm[: int(.6 * len(ys))], perm[int(.6 * len(ys)): int(.7 * len(ys))], perm[int(.7 * len(ys)):]
    Xt, yt = (Xs[te], ys[te]) if src == tgt else Z[tgt]
    if task == "binary":
        ys, yt = (ys != 0).astype(np.int64), (yt != 0).astype(np.int64)
        names = ["Benign", "Attack"]
    else:
        names = SHARED
    tf = Dm.LogZ(Xs, tr)
    A_tr, A_va = tf(Xs, tr), tf(Xs, va)
    A_te = (Dm.LogZ(Xt, np.arange(len(Xt))) if control == "domain_std" else tf)(Xt)
    feats = list(range(A_tr.shape[1]))
    ks = None
    if control == "ks_select":
        a = A_tr[rng.choice(len(A_tr), min(50_000, len(A_tr)), replace=False)]
        b = A_te[rng.choice(len(A_te), min(50_000, len(A_te)), replace=False)]
        ks = [float(ks_2samp(a[:, j], b[:, j]).statistic) for j in range(a.shape[1])]
        feats = [j for j, v in enumerate(ks) if v < 0.3] or feats
    P = SimpleNamespace(Xtr=A_tr[:, feats], ytr=ys[tr], Xva=A_va[:, feats], yva=ys[va], Xte=A_te[:, feats], yte=yt,
                        K=len(names))
    hp, src_hp = ctx.tuned(src, model)
    pte, _, info, fitted = fit_predict(ctx, model, hp, P, seed, keep=True, desc=f"x {src}>{tgt}")
    rep = report(yt, pte, len(names), np.unique(P.ytr), E["min_support"], names, 0)
    if task == "binary":
        if model == "rf":
            pa = fitted.predict_proba(P.Xte)[:, list(fitted.classes_).index(1)]
        else:
            pa = softmax(fitted.forward(P.Xte), 1)[:, list(fitted.classes).index(1)]
        rep["auroc"] = float(roc_auc_score(yt, pa)) if len(np.unique(yt)) == 2 else None
    return {"source": src, "target": tgt, "model": model, "seed": seed, "task": task, "control": control,
            "uses_unlabelled_target": control in ("ks_select", "domain_std"), "hp": hp, "hp_source": src_hp,
            "n_shared_features": len(Z["features"]), "features_used": [Z["features"][j] for j in feats],
            "ks": ks, "n_train": int(len(tr)), "n_test": int(len(yt)), "metrics": rep, "fit": info}


def unit_benign_gmm(ctx, src, tgt):
    Z = shared(ctx)
    Xs, ys = Z[src]
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(ys))
    tr, te = perm[: int(.6 * len(ys))], perm[int(.7 * len(ys)):]
    Xt, yt = (Xs[te], ys[te]) if src == tgt else Z[tgt]
    tf = Dm.LogZ(Xs, tr)
    b = tr[ys[tr] == 0]
    b = b if len(b) <= ctx.E["gmm_fit_max"] else rng.choice(b, ctx.E["gmm_fit_max"], replace=False)
    g = GaussianMixture(8, covariance_type="diag", reg_covar=1e-3, random_state=0).fit(tf(Xs, b))
    s = -g.score_samples(tf(Xt))
    return {"source": src, "target": tgt, "score": "negative log-likelihood of an 8-component GMM on source benign flows",
            "auroc_attack_vs_benign": float(roc_auc_score((yt != 0).astype(int), s))}


def plan_cross(ctx, datasets):
    CROSS = members(ctx)
    if len(CROSS) < 2 or not all(d in datasets for d in CROSS):
        return []
    U = []
    for src in CROSS:
        n = ctx.n_rows(src)
        for tgt in CROSS:
            for task in ("binary", "multi5"):
                for s in ctx.seeds:
                    U.append(Unit("crossdata", src, f"{tgt}|rf|{task}|none|s{s}", 3, unit_cross,
                                  dict(src=src, tgt=tgt, model="rf", seed=s, task=task, control="none")))
                if src != tgt:
                    for control in ("ks_select", "domain_std"):
                        for s in ctx.seeds:
                            U.append(Unit("crossdata", src, f"{tgt}|rf|{task}|{control}|s{s}", 3, unit_cross,
                                          dict(src=src, tgt=tgt, model="rf", seed=s, task=task, control=control)))
                for m in ("mlp", "ext"):
                    for s in ctx.nn_seeds(src):
                        U.append(Unit("crossdata", src, f"{tgt}|{m}|{task}|none|s{s}",
                                      1 + (0.6 * n / 1e5) * (0.05 if m == "mlp" else 0.7) * 10, unit_cross,
                                      dict(src=src, tgt=tgt, model=m, seed=s, task=task, control="none")))
            U.append(Unit("crossdata", src, f"{tgt}|benign_gmm", 2, unit_benign_gmm, dict(src=src, tgt=tgt)))
    return U