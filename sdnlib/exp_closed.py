"""Stages: tune (equal budget, every model), closed (all protocols, full data), cap (explicit cap sensitivity)."""
from __future__ import annotations

import numpy as np

from . import data as Dm
from .metrics import macro_f1, report
from .models import ALL_MODELS, DETERMINISTIC, GRIDS, NN_MODELS, SK_MODELS, fit_predict
from .runner import Unit

NN_EPOCH_COST = {"mlp": 0.05, "cnn": 0.25, "bilstm": 0.6, "base": 0.6, "ext": 0.7}
EXPECTED_EPOCHS = 10


def cost(model, n_train, n_test=None, epochs=EXPECTED_EPOCHS):
    m = n_train / 1e5
    if model == "lr":
        return 0.3 * m + 0.2
    if model == "svm":
        return 0.6 * m + 0.2
    if model == "knn":
        return 0.02 * m * ((n_test or n_train * 0.5) / 1e5) + 0.2
    if model == "rf":
        return 1.5 + 0.1 * m
    if model == "hgb":
        return 0.8 * m + 0.3
    base = model.split(":")[0]
    return NN_EPOCH_COST.get(base, 0.7) * m * epochs + 0.3


SEED_TEXT = {True: "split (random), model initialisation / bootstrap",
             False: "model initialisation / bootstrap only (split is deterministic)"}


def tune_protocol(ds):
    return Dm.strict_protocols(ds)[0]


# ----------------------------------------------------------------------------------------------
def unit_tune(ctx, ds, model):
    proto = tune_protocol(ds)
    P = ctx.prepared(ds, proto, 0)
    D = ctx.data(ds)
    rows = []
    for hp in GRIDS[model]:
        _, pva, info = fit_predict(ctx, model, hp, P, 0, want_val=True, want_test=False,
                                   epochs=ctx.E["tune_epochs"], desc=f"tune {ds}")
        cls = sorted(set(np.unique(P.yva).tolist()) & set(np.unique(P.ytr).tolist()))
        rows.append({"hp": hp, "val_macro_f1": macro_f1(P.yva, pva, D.K, cls), "fit": info})
    best = max(rows, key=lambda r: (r["val_macro_f1"] if r["val_macro_f1"] is not None else -1))
    return {"dataset": ds, "model": model, "protocol": proto, "seed": 0, "grid": rows, "best": best["hp"],
            "selection": "validation macro-F1 over classes present in training and validation; same budget "
                         f"(4 configurations, neural max {ctx.E['tune_epochs']} epochs) for every model"}


def unit_closed(ctx, ds, proto, model, seed, cap=None, stage="closed"):
    D = ctx.data(ds)
    P = ctx.prepared(ds, proto, seed, cap=cap)
    hp, hp_src = ctx.tuned(ds, model)
    pte, _, info = fit_predict(ctx, model, hp, P, seed, desc=f"{ds} {proto} s{seed}")
    rep = report(P.yte, pte, D.K, np.unique(P.ytr), ctx.E["min_support"], D.classes, D.benign)
    tag = f"cap{cap}" if cap else "full"
    rel = f"{stage}/{ds}/{proto.replace(':', '_').replace('>', '-')}/{model}_s{seed}_{tag}.npz"
    ctx.save_arrays(rel, pred=pte.astype(np.int16))
    return {"dataset": ds, "protocol": proto, "model": model, "seed": seed, "training_cap_per_class": cap,
            "hp": hp, "hp_source": hp_src, "seed_controls": SEED_TEXT[Dm.is_random(proto)],
            "n_train_used": int(len(P.ytr)), "split": P.info, "metrics": rep, "fit": info, "pred_file": rel}


# ----------------------------------------------------------------------------------------------
def plan_tune(ctx, datasets):
    U = []
    for ds in datasets:
        n = ctx.n_rows(ds)
        for m in ALL_MODELS:
            w = 4 * cost(m, 0.6 * n, 0.1 * n, epochs=ctx.E["tune_epochs"])
            U.append(Unit("tune", ds, m, w, unit_tune, {"ds": ds, "model": m}))
    return U


def plan_closed(ctx, datasets):
    U = []
    for ds in datasets:
        n = ctx.n_rows(ds)
        for proto in Dm.protocols(ds):
            rnd = Dm.is_random(proto)
            for m in SK_MODELS:
                seeds = ctx.seeds if (rnd or m not in DETERMINISTIC) else [0]
                for s in seeds:
                    U.append(Unit("closed", ds, f"{proto}|{m}|s{s}", cost(m, 0.6 * n, 0.3 * n), unit_closed,
                                  {"ds": ds, "proto": proto, "model": m, "seed": s}))
            if proto in Dm.nn_protocols(ds):
                seeds = [0] if proto.startswith("LOTO") and not ctx.quick else ctx.nn_seeds(ds)
                for m in NN_MODELS:
                    for s in seeds:
                        U.append(Unit("closed", ds, f"{proto}|{m}|s{s}", cost(m, 0.6 * n), unit_closed,
                                      {"ds": ds, "proto": proto, "model": m, "seed": s}))
    return U


def plan_cap(ctx, datasets):
    """Explicit sensitivity experiment: the v1 training cap (per class) vs full data, RF and MLP."""
    U = []
    cap = int(ctx.E["cap_sensitivity"])
    for ds in datasets:
        n = ctx.n_rows(ds)
        for proto in ["P2", Dm.strict_protocols(ds)[0]]:
            for s in ctx.seeds:
                U.append(Unit("cap", ds, f"{proto}|rf|s{s}|cap{cap}", cost("rf", cap * 5), unit_closed,
                              {"ds": ds, "proto": proto, "model": "rf", "seed": s, "cap": cap, "stage": "cap"}))
            for s in ctx.nn_seeds(ds):
                U.append(Unit("cap", ds, f"{proto}|mlp|s{s}|cap{cap}", cost("mlp", cap * 5), unit_closed,
                              {"ds": ds, "proto": proto, "model": "mlp", "seed": s, "cap": cap, "stage": "cap"}))
    return U
