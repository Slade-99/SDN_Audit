"""Stage ablation: every component of the extended hybrid under ONE protocol and ONE budget
(InSDN P3, same optimiser / lr / width / batch / number of epochs for every variant, epoch picked on validation).
Closed-set macro-F1 and, in strict leave-one-attack-out (P3), the rejection scores computed from each variant."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import data as Dm
from . import openset as O
from .metrics import report
from .runner import Unit

VARIANTS = ["ext", "ext:no_attn", "ext:no_res", "ext:no_cnn", "ext:no_wide", "ext:uncond_wide", "ext:wide_only"]
ABL_DS, ABL_PROTO = "insdn", "P3"


def unit_ablation_closed(ctx, variant, seed):
    from . import nets
    D, E = ctx.data(ABL_DS), ctx.E
    P = ctx.prepared(ABL_DS, ABL_PROTO, seed)
    hp, src = ctx.tuned(ABL_DS, "ext")
    fn = nets.fit_nn(ctx, variant, hp, P, seed, E["ablation_epochs"], patience=10**6, desc=f"abl {variant}",
                     fixed_epochs=True)
    pte = fn.predict(P.Xte)
    rep = report(P.yte, pte, D.K, np.unique(P.ytr), E["min_support"], D.classes, D.benign)
    rel = f"ablation/{variant.replace(':', '_')}_s{seed}.npz"
    ctx.save_arrays(rel, pred=pte.astype(np.int16))
    return {"dataset": ABL_DS, "protocol": ABL_PROTO, "variant": variant, "seed": seed, "hp": hp, "hp_source": src,
            "budget": {"epochs": E["ablation_epochs"], "batch": E["nn_batch"], "optimizer": "AdamW+cosine",
                       "epoch_selection": "best validation macro-F1"},
            "metrics": rep, "history": fn.history, "pred_file": rel}


def unit_ablation_open(ctx, variant, seed, u):
    from . import nets
    D, E = ctx.data(ABL_DS), ctx.E
    ui = D.classes.index(u)
    tr, va, te, _ = ctx.split(ABL_DS, ABL_PROTO, seed)
    y = D.y
    trK, vaK, teK = tr[y[tr] != ui], va[y[va] != ui], te[y[te] != ui]
    teU = te[y[te] == ui]
    if len(teU) < E["min_unknown"] and not ctx.quick:
        return {"skipped": f"{len(teU)} unknown test flows", "variant": variant, "seed": seed, "held_out": u}
    tf = Dm.LogZ(D.X, trK)
    Xtr, Xva, Xk, Xu = (tf(D.X, i) for i in (trK, vaK, teK, teU))
    ytr, yva, yk = y[trK], y[vaK], y[teK]
    known = np.unique(ytr)
    g2l = np.full(D.K, -1)
    g2l[known] = np.arange(len(known))
    P = SimpleNamespace(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    hp, _ = ctx.tuned(ABL_DS, "ext")
    fn = nets.fit_nn(ctx, variant, hp, P, seed, E["ablation_epochs"], patience=10**6, desc=f"abl-os {variant}",
                     fixed_epochs=True)
    out = {k: fn.forward(X, want_h=True) for k, X in (("tr", Xtr), ("va", Xva), ("k", Xk), ("u", Xu))}
    H = {k: v[1] for k, v in out.items()}
    gate = nets.Wide("base", Xtr, g2l[ytr], len(known), seed, E["gmm_fit_max"])
    S = {"msp": tuple(O.msp(out[k][0]) for k in ("va", "k", "u")),
         "energy": tuple(O.energy(out[k][0]) for k in ("va", "k", "u"))}
    mh = O.Mahalanobis(H["tr"], g2l[ytr])
    S["mahalanobis"] = tuple(mh(H[k]) for k in ("va", "k", "u"))
    cg = O.ClassGMM(H["tr"], g2l[ytr], seed, E["gmm_fit_max"])
    S["cc_gmm"] = tuple(cg(H[k]) for k in ("va", "k", "u"))
    ug = O.UncondGMM(H["tr"], g2l[ytr], seed, E["gmm_fit_max"])
    S["u_gmm"] = tuple(ug(H[k]) for k in ("va", "k", "u"))
    S["gate"] = tuple(gate.gate(X) for X in (Xva, Xk, Xu))
    S["fuse_gate+cc_gmm"] = tuple(O.fuse((S["gate"][0], S["gate"][i]), (S["cc_gmm"][0], S["cc_gmm"][i])) for i in range(3))
    pk, pu = fn.classes[out["k"][0].argmax(1)], fn.classes[out["u"][0].argmax(1)]
    ben = int(g2l[D.benign]) if D.benign in known else None
    res = {s: O.evaluate(a, b, c, g2l[yk], g2l[pk], g2l[pu], len(known), ben) for s, (a, b, c) in S.items()}
    return {"dataset": ABL_DS, "protocol": ABL_PROTO, "variant": variant, "seed": seed, "held_out": u,
            "n_unknown": int(len(teU)), "scores": res}


def plan_ablation(ctx, datasets):
    if ABL_DS not in datasets:
        return []
    U = []
    n = ctx.n_rows(ABL_DS)
    w = 1 + 0.6 * (0.6 * n / 1e5) * ctx.E["ablation_epochs"]
    for v in VARIANTS:
        for s in ctx.seeds:
            U.append(Unit("ablation", ABL_DS, f"closed|{v}|s{s}", w, unit_ablation_closed, {"variant": v, "seed": s}))
    for v in VARIANTS:
        for s in ctx.seeds[: int(ctx.E["openset_seeds"])]:
            for u in ["DoS", "DDoS", "Probe", "BFA"]:
                U.append(Unit("ablation", ABL_DS, f"open|{v}|{u}|s{s}", w, unit_ablation_open,
                              {"variant": v, "seed": s, "u": u}))
    return U