"""Stages openset (leave-one-attack-out; known traffic split by P2 and by the strict protocols) and adaptive
(threshold policies replayed over the time-ordered strict test traffic).

Unknown flows: P2 -> every flow of the held-out attack; strict splits -> only its flows in the test portion
(later in time / unseen host pairs / held-out topology); attacks with fewer than `min_unknown` such flows are
skipped. The transform, models, GMMs and thresholds use known training/validation flows only."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
from sklearn.ensemble import IsolationForest

from . import data as Dm
from . import openset as O
from .metrics import report
from .models import make_sk, nn_search
from .runner import Unit

SAVE_FOR_ADAPTIVE = ["rf_unc", "gate", "ext_mahalanobis", "mlp_energy"]


def openset_splits(ds):
    extra = ["P5"] if ds in ("insdn", "aseados") else []
    return ["P2"] + Dm.strict_protocols(ds) + extra


def unit_openset(ctx, ds, split, seed, u):
    from . import nets                       # PyTorch is loaded only inside workers that need it
    D, E = ctx.data(ds), ctx.E
    ui = D.classes.index(u)
    tr, va, te, info = ctx.split(ds, split, seed)
    y = D.y
    trK, vaK, teK = tr[y[tr] != ui], va[y[va] != ui], te[y[te] != ui]
    teU = np.where(y == ui)[0] if split == "P2" else te[y[te] == ui]
    if len(teU) < E["min_unknown"] and not ctx.quick:
        return {"skipped": f"{len(teU)} unknown flows in the test portion (< {E['min_unknown']})",
                "dataset": ds, "split": split, "seed": seed, "held_out": u}
    tf = Dm.LogZ(D.X, trK)
    Xtr, Xva, Xk, Xu = tf(D.X, trK), tf(D.X, vaK), tf(D.X, teK), tf(D.X, teU)
    ytr, yva, yk = y[trK], y[vaK], y[teK]
    known = np.unique(ytr)
    g2l = np.full(D.K, -1)
    g2l[known] = np.arange(len(known))
    Kk = len(known)
    ben = int(g2l[D.benign]) if D.benign in known else None
    P = SimpleNamespace(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xk, yte=yk, K=D.K)
    S, PRED, CLOSED = {}, {}, {}
    # --- random forest and model-free scores
    hp_rf, _ = ctx.tuned(ds, "rf")
    rf = make_sk("rf", hp_rf, seed, E, ctx.n_jobs, len(ytr)).fit(Xtr, ytr)
    pr = {k: rf.predict_proba(X) for k, X in (("va", Xva), ("k", Xk), ("u", Xu))}
    S["rf_unc"] = tuple(1 - pr[k].max(1) for k in ("va", "k", "u"))
    PRED["rf"] = (rf.classes_[pr["k"].argmax(1)], rf.classes_[pr["u"].argmax(1)])
    kk = int(E["knn_score_k"])
    S["knn_dist"] = tuple(nn_search(Xtr, X, kk, ctx, "euclid", f"os kNN {ds}")[0][:, -1] for X in (Xva, Xk, Xu))
    gate = nets.Wide("base", Xtr, g2l[ytr], Kk, seed, E["gmm_fit_max"])
    S["gate"] = tuple(gate.gate(X) for X in (Xva, Xk, Xu))
    ifo = IsolationForest(n_estimators=200, random_state=seed, n_jobs=ctx.n_jobs).fit(Xtr)
    S["iforest"] = tuple(-ifo.score_samples(X) for X in (Xva, Xk, Xu))
    # --- neural backbones
    for name in ("mlp", "ext"):
        hp, _ = ctx.tuned(ds, name)
        fn = nets.fit_nn(ctx, name, hp, P, seed, E["nn_max_epochs"], E["nn_patience"], desc=f"os {ds} {u}")
        out = {k: fn.forward(X, want_h=True) for k, X in (("tr", Xtr), ("va", Xva), ("k", Xk), ("u", Xu))}
        PRED[name] = (fn.classes[out["k"][0].argmax(1)], fn.classes[out["u"][0].argmax(1)])
        S[f"{name}_msp"] = tuple(O.msp(out[k][0]) for k in ("va", "k", "u"))
        S[f"{name}_energy"] = tuple(O.energy(out[k][0]) for k in ("va", "k", "u"))
        mh = O.Mahalanobis(out["tr"][1], g2l[ytr])
        S[f"{name}_mahalanobis"] = tuple(mh(out[k][1]) for k in ("va", "k", "u"))
        if name == "ext":
            cg = O.ClassGMM(out["tr"][1], g2l[ytr], seed, E["gmm_fit_max"])
            S["ext_ccgmm"] = tuple(cg(out[k][1]) for k in ("va", "k", "u"))
        CLOSED[name] = fn.history
    for a, b in (("gate", "ext_mahalanobis"), ("gate", "rf_unc")):
        S[f"fuse_{a}+{b}"] = tuple(O.fuse((S[a][0], S[a][i]), (S[b][0], S[b][i])) for i in range(3))
    src = lambda s: "mlp" if s.startswith("mlp") else ("ext" if s.startswith("ext") else "rf")
    res = {}
    for s, (sv, sk, su) in S.items():
        pk, pu = PRED[src(s)]
        res[s] = O.evaluate(sv, sk, su, g2l[yk], g2l[pk], g2l[pu], Kk, ben)
    closed = {m: report(yk, PRED[m][0], D.K, known, E["min_support"], D.classes, D.benign)["macro_f1_supported"]
              for m in PRED}
    if split != "P2":
        arr = {f"{s}_{k}": S[s][i].astype(np.float32) for s in SAVE_FOR_ADAPTIVE for i, k in enumerate(("va", "k", "u"))}
        ctx.save_arrays(f"openset/{ds}/{split.replace(':', '_').replace('>', '-')}/{u}_s{seed}.npz",
                        pos_k=teK, pos_u=teU, **arr)
    return {"dataset": ds, "split": split, "seed": seed, "held_out": u, "n_unknown": int(len(teU)),
            "n_known_test": int(len(teK)), "known_classes": [D.classes[c] for c in known],
            "unknown_definition": "all flows of the class" if split == "P2" else "flows of the class in the test portion",
            "threshold": "95th percentile of known validation scores", "scores": res,
            "closed_set_macro_f1_supported_known": closed, "nn_history": CLOSED}


def attack_classes(ctx, ds):
    p = ctx.cfg["paths"]["out_dir"] / "02_preprocess" / f"{ds}.json"
    R = json.loads(p.read_text(encoding="utf-8"))
    kept = R["class_counts"]["kept"]
    ben = R["classes"][0]
    return [c for c in R["classes"] if c != ben and kept.get(c, 0) >= ctx.E["min_unknown"]]


def plan_openset(ctx, datasets):
    U = []
    for ds in [d for d in datasets if d in ("insdn", "lan", "aseados", "cic2017")]:
        n = ctx.n_rows(ds)
        w = 3 + (0.6 * n / 1e5) * (0.75 * 10 + 0.05 * 10 + 0.4)
        for split in openset_splits(ds):
            seeds = [0] if split.startswith("LOTO") else ctx.seeds[: int(ctx.E["openset_seeds"])]
            for s in seeds:
                for u in attack_classes(ctx, ds):
                    U.append(Unit("openset", ds, f"{split}|{u}|s{s}", w, unit_openset,
                                  {"ds": ds, "split": split, "seed": s, "u": u}))
    return U


# ----------------------------------------------------------------------------------------------
POLICIES = ["fixed", "feedback", "smoothed", "cumulative", "unlabelled_quantile", "median_mad"]


def _policy_thresholds(policy, s_val, windows, s, unk, alpha=0.5):
    q = lambda a: float(np.quantile(a, 0.95)) if len(a) else np.nan
    t0 = q(s_val)
    med, mad = np.median(s_val), np.median(np.abs(s_val - np.median(s_val))) + 1e-12
    kmad = (t0 - med) / mad
    th, prev = [], t0
    for w, idx in enumerate(windows):
        if w == 0 or policy == "fixed":
            t = t0
        else:
            last = windows[w - 1]
            kn_last = s[last][~unk[last]]
            if policy == "feedback":
                t = q(kn_last) if len(kn_last) else prev
            elif policy == "smoothed":
                t = alpha * prev + (1 - alpha) * (q(kn_last) if len(kn_last) else prev)
            elif policy == "cumulative":
                allk = np.concatenate([s[x][~unk[x]] for x in windows[:w]])
                t = q(allk) if len(allk) else prev
            elif policy == "unlabelled_quantile":
                t = q(s[last])
            else:
                a = s[last]
                t = np.median(a) + kmad * (np.median(np.abs(a - np.median(a))) + 1e-12)
        th.append(t)
        prev = t
    return np.array(th)


def unit_adaptive(ctx, ds, split):
    E = ctx.E
    base = ctx.pred_dir / "openset" / ds / split.replace(":", "_").replace(">", "-")
    files = sorted(base.glob("*.npz")) if base.exists() else []
    if not files:
        return {"skipped": "no strict open-set score files", "dataset": ds, "split": split}
    out = {}
    for score in SAVE_FOR_ADAPTIVE:
        runs = []
        for f in files:
            z = np.load(f)
            pos = np.r_[z["pos_k"], z["pos_u"]]
            s = np.r_[z[f"{score}_k"], z[f"{score}_u"]].astype(np.float64)
            unk = np.r_[np.zeros(len(z["pos_k"]), bool), np.ones(len(z["pos_u"]), bool)]
            o = np.argsort(pos, kind="stable")
            s, unk = s[o], unk[o]
            sv = z[f"{score}_va"].astype(np.float64)
            windows = np.array_split(np.arange(len(s)), int(E["adaptive_windows"]))
            r = {"file": f.name}
            for pol in POLICIES:
                th = _policy_thresholds(pol, sv, windows, s, unk)
                flag = np.zeros(len(s), bool)
                wfa = []
                for idx, t in zip(windows, th):
                    flag[idx] = s[idx] > t
                    kn = ~unk[idx]
                    if kn.any():
                        wfa.append(float(flag[idx][kn].mean()))
                fa, dr = float(flag[~unk].mean()), float(flag[unk].mean())
                tstar = np.quantile(s[~unk], 1 - fa) if 0 < fa < 1 else (np.inf if fa == 0 else -np.inf)
                dr_star = float((s[unk] > tstar).mean())
                wfa = np.array(wfa)
                r[pol] = {"fa": fa, "dr": dr, "gain_vs_matched_fixed": dr - dr_star,
                          "mean_abs_dev_from_5pct": float(np.abs(wfa - 0.05).mean()) if len(wfa) else None,
                          "windows_fa_2.5_to_10pct": float(((wfa >= 0.025) & (wfa <= 0.10)).mean()) if len(wfa) else None,
                          "worst_window_fa": float(wfa.max()) if len(wfa) else None}
            ideal = [np.mean(sv <= np.quantile(s[idx][~unk[idx]], 0.95)) * 100 for idx in windows if (~unk[idx]).sum() > 20]
            r["ideal_threshold_as_val_percentile"] = {"median": float(np.median(ideal)) if ideal else None,
                                                      "min": float(np.min(ideal)) if ideal else None,
                                                      "max": float(np.max(ideal)) if ideal else None}
            runs.append(r)
        summ = {}
        for pol in POLICIES:
            summ[pol] = {k: float(np.mean([r[pol][k] for r in runs if r[pol][k] is not None]))
                         for k in runs[0][pol] if any(r[pol][k] is not None for r in runs)}
        out[score] = {"mean_over_runs": summ, "runs": runs}
    return {"dataset": ds, "split": split, "n_runs": len(files), "windows": int(E["adaptive_windows"]),
            "target_fa": 0.05, "policies": POLICIES, "scores": out,
            "note": "thresholds for window w use only windows < w; label feedback assumes analyst labels of known "
                    "flows arrive one window late"}


def plan_adaptive(ctx, datasets):
    U = []
    for ds in [d for d in datasets if d in ("insdn", "aseados", "cic2017")]:
        for split in [x for x in openset_splits(ds) if x in ("P3", "P5")]:
            U.append(Unit("adaptive", ds, split, 1, unit_adaptive, {"ds": ds, "split": split}))
    return U