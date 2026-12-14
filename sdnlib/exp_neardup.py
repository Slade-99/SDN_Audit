"""Stages neardup (primary) and purge (secondary).

neardup: for every test flow, its exact nearest training flow (RMS Euclidean on the model's transformed
features, full training set). Reported per split: share of test flows with a neighbour within each radius,
label agreement, whether the neighbour comes from the SAME session (host pair / capture group / date / day /
topology / switch group) or another one, and RF / 1-NN performance on test flows with and without a near
neighbour, stratified by same vs other session. Leakage = high random-split scores carried by
same-session neighbours. Manhattan and cosine sweeps use a random sample of test flows against the full
training set.

purge (secondary, with caveat): retrain after removing training flows near any test flow vs removing the same
number of random training flows. Purging removes the densest, most typical training data, so it lowers
scores even on a clean dataset; it is not a leakage test on its own."""
from __future__ import annotations

import numpy as np

from . import data as Dm
from .metrics import macro_f1, report
from .models import make_sk, nn_search
from .runner import Unit

PURGE_CAVEAT = ("Secondary analysis. Purging removes the training flows closest to test flows, i.e. the densest "
                "and most typical ones; a drop larger than the random-removal control is expected on any dataset "
                "and does not by itself show leakage. Read together with the same-session analysis.")


def _subset_scores(y, p, ytr_classes, K, mask, min_n=20):
    if mask.sum() == 0:
        return {"n": 0}
    yy, pp = y[mask], p[mask]
    cls = [c for c in np.unique(yy) if (yy == c).sum() >= min_n and c in ytr_classes]
    return {"n": int(mask.sum()), "accuracy": float((yy == pp).mean()),
            "macro_f1_classes_ge_20": macro_f1(yy, pp, K, [int(c) for c in cls]), "classes": len(cls)}


def unit_neardup(ctx, ds, proto):
    D = ctx.data(ds)
    E = ctx.E
    P = ctx.prepared(ds, proto, 0)
    dim = P.Xtr.shape[1]
    d, I = nn_search(P.Xtr, P.Xte, 1, ctx, "euclid", f"near {ds} {proto}")
    rms = d[:, 0] / np.sqrt(dim)
    nng = P.tr[I[:, 0]]
    te, y = P.te, P.yte
    ynn = D.y[nng]
    keys = [k for k in Dm.SESSION_KEYS[ds] if D.key(k) is not None]
    same = {}
    for k in keys:
        v = D.key(k)
        ok = np.array([x is not None and x == x for x in v[te]]) if v.dtype == object else np.ones(len(te), bool)
        same[k] = (v[te] == v[nng]) & ok
    primary = keys[0] if keys else None
    trc = set(np.unique(P.ytr).tolist())
    R = {"dataset": ds, "protocol": proto, "seed": 0, "metric": "RMS Euclidean on signed-log z-scored features",
         "n_train": int(len(P.tr)), "n_test": int(len(te)), "session_keys": keys, "primary_session_key": primary,
         "radii": {}}
    for r in E["near_radii"]:
        near = rms <= r
        e = {"near_share": float(near.mean()),
             "label_agreement_near": float((ynn[near] == y[near]).mean()) if near.any() else None,
             "per_class_near_share": {D.classes[c]: float(near[y == c].mean()) for c in np.unique(y)}}
        for k in keys:
            e[f"same_{k}_share_of_near"] = float(same[k][near].mean()) if near.any() else None
        R["radii"][str(r)] = e
    for k in keys:
        R[f"same_{k}_share_all"] = float(same[k].mean())
    R["nn_distance_quantiles"] = {q: float(np.quantile(rms, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    # 1-NN lookup and RF on near/far, same/other session
    rf = ctx.load_arrays(f"closed/{ds}/{proto.replace(':', '_').replace('>', '-')}/rf_s0_full.npz")
    r0 = E["purge_radius"]
    near = rms <= r0
    groups = {"all": np.ones(len(te), bool), "near": near, "far": ~near}
    if primary:
        groups.update({"near_same_session": near & same[primary], "near_other_session": near & ~same[primary],
                       "far_same_session": ~near & same[primary], "far_other_session": ~near & ~same[primary]})
    R["groups_at_radius"] = r0
    R["one_nn"] = {g: _subset_scores(y, ynn, trc, D.K, m) for g, m in groups.items()}
    R["one_nn"]["report"] = report(y, ynn, D.K, np.unique(P.ytr), E["min_support"], D.classes, D.benign)
    if rf is not None:
        R["rf_seed0"] = {g: _subset_scores(y, rf["pred"].astype(np.int64), trc, D.K, m) for g, m in groups.items()}
    else:
        R["rf_seed0"] = "closed-stage RF predictions not found"
    # other distances on a sample of test flows (full training set)
    rng = np.random.RandomState(0)
    qs = rng.choice(len(te), min(len(te), int(E["near_query_sample"])), replace=False)
    dm, Im = nn_search(P.Xtr, P.Xte[qs], 1, ctx, "manhattan", f"near L1 {ds} {proto}")
    dc, Ic = nn_search(P.Xtr, P.Xte[qs], 1, ctx, "cosine", f"near cos {ds} {proto}")
    mad = dm[:, 0] / dim
    R["sample_other_metrics"] = {
        "n_queries": int(len(qs)),
        "euclid_rms_same_sample": {str(r): float((rms[qs] <= r).mean()) for r in E["near_radii"]},
        "manhattan_mean_abs": {str(r): float((mad <= r).mean()) for r in E["near_radii"]},
        "cosine": {str(r): float((dc[:, 0] <= r).mean()) for r in E["cosine_radii"]},
        "manhattan_label_agreement_at_r0": float((D.y[P.tr[Im[:, 0]]] == y[qs])[mad <= r0].mean()) if (mad <= r0).any() else None}
    if primary:
        v = D.key(primary)
        R["sample_other_metrics"]["manhattan_same_session_share_at_r0"] = float(
            (v[te[qs]] == v[P.tr[Im[:, 0]]])[mad <= r0].mean()) if (mad <= r0).any() else None
    ctx.save_arrays(f"neardup/{ds}/{proto.replace(':', '_').replace('>', '-')}.npz",
                    rms=rms.astype(np.float32), nn=nng.astype(np.int64), te=te.astype(np.int64))
    return R


def unit_purge(ctx, ds, proto, seed):
    D = ctx.data(ds)
    E = ctx.E
    P = ctx.prepared(ds, proto, seed)
    hp, hp_src = ctx.tuned(ds, "rf")
    d, _ = nn_search(P.Xte, P.Xtr, 1, ctx, "euclid", f"purge {ds} {proto}")
    rm = d[:, 0] / np.sqrt(P.Xtr.shape[1]) <= E["purge_radius"]
    rng = np.random.RandomState(seed)
    rnd = np.zeros(len(rm), bool)
    rnd[rng.choice(len(rm), int(rm.sum()), replace=False)] = True
    out = {}
    for name, keep in [("full", np.ones(len(rm), bool)), ("purged", ~rm), ("random_removed", ~rnd)]:
        if keep.sum() == 0:
            out[name] = None
            continue
        m = make_sk("rf", hp, seed, E, ctx.n_jobs, int(keep.sum())).fit(P.Xtr[keep], P.ytr[keep])
        out[name] = report(P.yte, m.predict(P.Xte), D.K, np.unique(P.ytr), E["min_support"], D.classes, D.benign)
        out[name]["n_train"] = int(keep.sum())
        out[name]["classes_in_train"] = [D.classes[c] for c in np.unique(P.ytr[keep])]
    f = lambda k: out[k]["macro_f1_supported"] if out.get(k) else None
    delta = lambda a: None if f(a) is None or f("full") is None else f(a) - f("full")
    return {"dataset": ds, "protocol": proto, "seed": seed, "radius": E["purge_radius"], "hp": hp,
            "removed_share": float(rm.mean()), "results": out, "delta_purge": delta("purged"),
            "delta_random": delta("random_removed"), "caveat": PURGE_CAVEAT}


def plan_neardup(ctx, datasets):
    U = []
    for ds in datasets:
        n = ctx.n_rows(ds)
        for proto in Dm.protocols(ds):
            U.append(Unit("neardup", ds, proto, 1 + 0.08 * (0.6 * n / 1e5) * (0.3 * n / 1e5), unit_neardup,
                          {"ds": ds, "proto": proto}))
    return U


def plan_purge(ctx, datasets):
    U = []
    for ds in [d for d in datasets if d in ("insdn", "lan")]:
        n = ctx.n_rows(ds)
        for proto in ["P2", Dm.strict_protocols(ds)[0]]:
            for s in ctx.seeds[:2]:
                U.append(Unit("purge", ds, f"{proto}|s{s}", 5 + 0.05 * (n / 1e5) ** 2, unit_purge,
                              {"ds": ds, "proto": proto, "seed": s}))
    return U
