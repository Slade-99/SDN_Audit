"""Aggregate every result file into summary tables (CSV) and summary.json:
mean +/- 95% t-interval over seeds, seed-0 cluster-bootstrap intervals, paired tests against the random forest
(paired t over seeds, paired cluster bootstrap and McNemar on seed 0), Holm-corrected within each
dataset x protocol family, and per-class test support for every split."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

import common as C
from . import data as Dm
from . import metrics as Mt
from .runner import safe


def _load(ctx, stage):
    d = ctx.res_dir / stage
    out = []
    if not d.exists():
        return out
    for p in sorted(d.rglob("*.json")):
        if p.name.endswith(".failed.json"):
            continue
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _g(m, k):
    return None if m is None else m.get(k)


def closed_tables(ctx, log):
    R = _load(ctx, "closed")
    if not R:
        return {}
    rows = []
    for r in R:
        m = r["metrics"]
        rows.append({"dataset": r["dataset"], "protocol": r["protocol"], "model": r["model"], "seed": r["seed"],
                     "macro_f1_supported": m["macro_f1_supported"], "macro_f1_seen": m["macro_f1_seen"],
                     "accuracy_seen": m["accuracy_seen"], "balanced_accuracy_seen": m["balanced_accuracy_seen"],
                     "detection_rate": _g(m.get("binary"), "detection_rate"),
                     "false_alarm_rate": _g(m.get("binary"), "false_alarm_rate"),
                     "unseen_flagged": _g(m.get("unseen"), "flagged_as_attack"),
                     "n_supported": len(m["supported_classes"]), "n_seen": len(m["seen_classes"]),
                     "hp": json.dumps(r["hp"]), "hp_source": r["hp_source"]})
    df = pd.DataFrame(rows)
    out_dir = ctx.res_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "closed_runs.csv", index=False)
    summ = []
    for (ds, pr, mo), g in df.groupby(["dataset", "protocol", "model"]):
        e = {"dataset": ds, "protocol": pr, "model": mo, "n_runs": len(g)}
        for k in ("macro_f1_supported", "macro_f1_seen", "accuracy_seen", "detection_rate", "false_alarm_rate"):
            t = Mt.t_ci(g[k].tolist())
            e[f"{k}_mean"], e[f"{k}_ci_lo"], e[f"{k}_ci_hi"] = t["mean"], *(t["ci"] or [None, None])
        summ.append(e)
    S = pd.DataFrame(summ)
    # per-class support (seed 0 split)
    sup = []
    seen = set()
    for r in R:
        key = (r["dataset"], r["protocol"], r["split"]["seed"])
        if key in seen:
            continue
        seen.add(key)
        for c, v in r["split"]["per_class"].items():
            sup.append({"dataset": r["dataset"], "protocol": r["protocol"], "split_seed": r["split"]["seed"], "class": c, **v})
    pd.DataFrame(sup).to_csv(out_dir / "per_class_support.csv", index=False)
    # tests vs RF
    tests = []
    for (ds, pr), g in df.groupby(["dataset", "protocol"]):
        D = None
        rf = g[g.model == "rf"].set_index("seed")["macro_f1_supported"]
        fam = []
        for mo in sorted(set(g.model) - {"rf"}):
            gm = g[g.model == mo].set_index("seed")["macro_f1_supported"]
            common = sorted(set(rf.index) & set(gm.index))
            e = {"dataset": ds, "protocol": pr, "model": mo, "reference": "rf", "n_paired_seeds": len(common),
                 "mean_diff": float(np.mean([gm[s] - rf[s] for s in common])) if common and None not in
                 [gm[s] for s in common] + [rf[s] for s in common] else None,
                 "p_paired_t": Mt.paired_t([gm[s] for s in common], [rf[s] for s in common]) if len(common) >= 2 else None}
            if 0 in rf.index and 0 in gm.index:
                try:
                    if D is None:
                        D = ctx.data(ds)
                        tr, va, te, _ = ctx.split(ds, pr, 0)
                        yte, cl = D.y[te], D.clusters(te, ctx.E["block_size"])
                        tag = pr.replace(":", "_").replace(">", "-")
                        prf = ctx.load_arrays(f"closed/{ds}/{tag}/rf_s0_full.npz")["pred"].astype(np.int64)
                        sup_cls = [D.classes.index(c) for c in
                                   next(x for x in R if x["dataset"] == ds and x["protocol"] == pr and x["model"] == "rf"
                                        and x["seed"] == 0)["metrics"]["supported_classes"]]
                    pm = ctx.load_arrays(f"closed/{ds}/{tag}/{mo}_s0_full.npz")["pred"].astype(np.int64)
                    bd = Mt.cluster_boot_f1(yte, pm, cl, D.K, sup_cls, ctx.E["n_boot"], 0, p2=prf)
                    e.update(seed0_diff_ci=Mt.ci(bd), p_cluster_boot=Mt.boot_p(bd),
                             p_mcnemar=Mt.mcnemar(yte, pm, prf)["p"])
                except Exception as ex:
                    e["seed0_tests_error"] = str(ex)
            fam.append(e)
        for k in ("p_paired_t", "p_cluster_boot", "p_mcnemar"):
            adj = Mt.holm([f.get(k) for f in fam])
            for f, a in zip(fam, adj):
                f[f"{k}_holm"] = a
        tests += fam
    T = pd.DataFrame(tests)
    T.to_csv(out_dir / "closed_tests_vs_rf.csv", index=False)
    # seed-0 cluster CI of each model's macro-F1
    cis = []
    for (ds, pr), g in S.groupby(["dataset", "protocol"]):
        try:
            D = ctx.data(ds)
            tr, va, te, _ = ctx.split(ds, pr, 0)
            yte, cl = D.y[te], D.clusters(te, ctx.E["block_size"])
            tag = pr.replace(":", "_").replace(">", "-")
            for mo in g.model:
                a = ctx.load_arrays(f"closed/{ds}/{tag}/{mo}_s0_full.npz")
                r0 = next((x for x in R if x["dataset"] == ds and x["protocol"] == pr and x["model"] == mo and x["seed"] == 0), None)
                if a is None or r0 is None:
                    continue
                sup_cls = [D.classes.index(c) for c in r0["metrics"]["supported_classes"]]
                b = Mt.cluster_boot_f1(yte, a["pred"].astype(np.int64), cl, D.K, sup_cls, ctx.E["n_boot"], 0)
                flow = Mt.cluster_boot_f1(yte, a["pred"].astype(np.int64), np.arange(len(yte)), D.K, sup_cls,
                                          max(100, ctx.E["n_boot"] // 5), 0)
                cis.append({"dataset": ds, "protocol": pr, "model": mo, "cluster": Dm.CLUSTER[ds],
                            "seed0_macro_f1_supported": r0["metrics"]["macro_f1_supported"],
                            "cluster_ci": Mt.ci(b), "flow_ci": Mt.ci(flow)})
        except Exception as ex:
            log(f"  cluster CI failed for {ds}/{pr}: {ex}")
    C_ = pd.DataFrame(cis)
    if len(C_):
        S = S.merge(C_[["dataset", "protocol", "model", "cluster", "cluster_ci", "flow_ci"]], how="left",
                    on=["dataset", "protocol", "model"])
    S.to_csv(out_dir / "closed_summary.csv", index=False)
    return {"n_runs": len(df)}


def generic_table(ctx, stage, fields, name):
    R = [r for r in _load(ctx, stage) if "skipped" not in r]
    if not R:
        return None
    rows = [fields(r) for r in R]
    rows = [x for row in rows for x in (row if isinstance(row, list) else [row])]
    df = pd.DataFrame(rows)
    df.to_csv(ctx.res_dir / "summary" / f"{name}.csv", index=False)
    return df


def summarise_mean(df, by, cols):
    out = []
    for k, g in df.groupby(by):
        e = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        e["n"] = len(g)
        for c in cols:
            t = Mt.t_ci(g[c].tolist())
            e[f"{c}_mean"], e[f"{c}_ci"] = t["mean"], t["ci"]
        out.append(e)
    return pd.DataFrame(out)


def run(ctx, log):
    out_dir = ctx.res_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    J = {"generated": C.run_meta("aggregate", ctx.cfg)["utc"], "mode": "quick" if ctx.quick else "full"}
    log("aggregate: closed-set tables and tests")
    J["closed"] = closed_tables(ctx, log)

    cap = generic_table(ctx, "cap", lambda r: {"dataset": r["dataset"], "protocol": r["protocol"], "model": r["model"],
                                                "seed": r["seed"], "cap": r["training_cap_per_class"],
                                                "macro_f1_supported": r["metrics"]["macro_f1_supported"]}, "cap_runs")
    if cap is not None:
        summarise_mean(cap, ["dataset", "protocol", "model"], ["macro_f1_supported"]).to_csv(out_dir / "cap_summary.csv", index=False)

    lad = generic_table(ctx, "audit", lambda r: [] if "variant" not in r else
                        {"dataset": r["dataset"], "variant": r["variant"], "seed": r["seed"],
                         "macro_f1_supported": r["metrics"]["macro_f1_supported"],
                         "accuracy_seen": r["metrics"]["accuracy_seen"]}, "audit_ladder_runs")
    if lad is not None:
        summarise_mean(lad, ["dataset", "variant"], ["macro_f1_supported", "accuracy_seen"]).to_csv(out_dir / "audit_ladder_summary.csv", index=False)
    probes = []
    for r in _load(ctx, "audit"):
        if "splits" in r:
            for sp, v in r["splits"].items():
                for c, e in v["columns"].items():
                    probes.append({"dataset": r["dataset"], "split": sp, "column": c, **e})
    if probes:
        pd.DataFrame(probes).to_csv(out_dir / "audit_probes.csv", index=False)

    nd = generic_table(ctx, "neardup", lambda r: [{"dataset": r["dataset"], "protocol": r["protocol"], "radius": rad,
                                                    **{k: v for k, v in e.items() if not isinstance(v, dict)}}
                                                   for rad, e in r["radii"].items()], "neardup_radii")
    ndg = generic_table(ctx, "neardup", lambda r: [{"dataset": r["dataset"], "protocol": r["protocol"], "model": mo,
                                                     "group": g, **e} for mo in ("one_nn", "rf_seed0")
                                                    if isinstance(r.get(mo), dict)
                                                    for g, e in r[mo].items() if g != "report"], "neardup_groups")
    pur = generic_table(ctx, "purge", lambda r: {"dataset": r["dataset"], "protocol": r["protocol"], "seed": r["seed"],
                                                  "removed_share": r["removed_share"], "delta_purge": r["delta_purge"],
                                                  "delta_random": r["delta_random"]}, "purge_secondary")

    os_ = generic_table(ctx, "openset", lambda r: [{"dataset": r["dataset"], "split": r["split"], "seed": r["seed"],
                                                     "held_out": r["held_out"], "score": s, **e}
                                                    for s, e in r["scores"].items()], "openset_runs")
    if os_ is not None:
        per_seed = os_.groupby(["dataset", "split", "score", "seed"]).mean(numeric_only=True).reset_index()
        summarise_mean(per_seed, ["dataset", "split", "score"],
                       ["auroc", "aupr", "fpr95", "tpr_at_tau", "fa_at_tau", "open_macro_f1", "oscr"]).to_csv(
            out_dir / "openset_summary.csv", index=False)
        J["openset_cluster_auroc"] = openset_cluster_auroc(ctx, log)

    ab = generic_table(ctx, "ablation", lambda r: [] if "scores" in r or "skipped" in r else
                       {"variant": r["variant"], "seed": r["seed"], "macro_f1_supported": r["metrics"]["macro_f1_supported"],
                        "macro_f1_seen": r["metrics"]["macro_f1_seen"]}, "ablation_closed_runs")
    if ab is not None and len(ab):
        full = ab[ab.variant == "ext"].set_index("seed")
        rows = []
        for v, g in ab.groupby("variant"):
            g = g.set_index("seed")
            cs = sorted(set(g.index) & set(full.index))
            t = Mt.t_ci(g["macro_f1_supported"].tolist())
            rows.append({"variant": v, "n": len(g), "mean": t["mean"], "ci": t["ci"],
                         "diff_vs_full": float(np.mean([g.loc[s, "macro_f1_supported"] - full.loc[s, "macro_f1_supported"] for s in cs])) if cs else None,
                         "p_paired_t": None if v == "ext" else Mt.paired_t(g.loc[cs, "macro_f1_supported"], full.loc[cs, "macro_f1_supported"])})
        adj = Mt.holm([r["p_paired_t"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm"] = a
        pd.DataFrame(rows).to_csv(out_dir / "ablation_closed_summary.csv", index=False)
    abo = generic_table(ctx, "ablation", lambda r: [] if "scores" not in r else
                        [{"variant": r["variant"], "seed": r["seed"], "held_out": r["held_out"], "score": s,
                          "auroc": e["auroc"], "tpr_at_tau": e["tpr_at_tau"]} for s, e in r["scores"].items()],
                        "ablation_open_runs")
    if abo is not None and len(abo):
        abo.pivot_table(index="variant", columns="score", values="auroc", aggfunc="mean").to_csv(out_dir / "ablation_open_auroc.csv")

    cr = generic_table(ctx, "crossdata", lambda r: {"source": r["source"], "target": r["target"], "model": r.get("model", "benign_gmm"),
                                                     "task": r.get("task"), "control": r.get("control"), "seed": r.get("seed", 0),
                                                     "macro_f1_seen": _g(r.get("metrics"), "macro_f1_seen"),
                                                     "auroc": (r.get("metrics") or {}).get("auroc", r.get("auroc_attack_vs_benign")),
                                                     "detection_rate": _g(_g(r.get("metrics"), "binary"), "detection_rate"),
                                                     "false_alarm_rate": _g(_g(r.get("metrics"), "binary"), "false_alarm_rate"),
                                                     "n_shared_features": r.get("n_shared_features")}, "crossdata_runs")
    if cr is not None:
        summarise_mean(cr.fillna({"task": "-", "control": "-"}), ["source", "target", "model", "task", "control"],
                       ["macro_f1_seen", "auroc", "detection_rate", "false_alarm_rate"]).to_csv(out_dir / "crossdata_summary.csv", index=False)

    ad = generic_table(ctx, "adaptive", lambda r: [{"dataset": r["dataset"], "split": r["split"], "score": s, "policy": p, **v}
                                                    for s, e in r["scores"].items() for p, v in e["mean_over_runs"].items()],
                       "adaptive_summary")
    tim = _load(ctx, "timing")
    if tim:
        pd.DataFrame([{"model": m, **v} for m, v in tim[0]["models"].items()]).to_csv(out_dir / "timing.csv", index=False)
        J["timing_units"] = tim[0]["units"]
        J["flow_rates"] = tim[0]["flow_rates"]
        J["score_us_per_flow"] = tim[0]["score_us_per_flow"]
    failed = [str(p.relative_to(ctx.res_dir)) for p in ctx.res_dir.rglob("*.failed.json")]
    J["failed_units"] = failed
    C.write_json(out_dir / "summary.json", J)
    log(f"aggregate: wrote {out_dir} ({len(failed)} failed units)")


def openset_cluster_auroc(ctx, log):
    """Seed-0 cluster-bootstrap AUROC intervals for the strict-split screens (saved score files)."""
    from sklearn.metrics import roc_auc_score
    rows = []
    base = ctx.pred_dir / "openset"
    if not base.exists():
        return 0
    for f in sorted(base.rglob("*_s0.npz")):
        ds, split = f.parts[-3], f.parts[-2]
        try:
            D = ctx.data(ds)
        except Exception:
            continue
        z = np.load(f)
        pos = np.r_[z["pos_k"], z["pos_u"]]
        cl = D.clusters(pos, ctx.E["block_size"])
        codes, _ = pd.factorize(cl)
        lab = np.r_[np.zeros(len(z["pos_k"])), np.ones(len(z["pos_u"]))]
        rng = np.random.RandomState(0)
        for s in ("rf_unc", "gate", "ext_mahalanobis"):
            sc = np.r_[z[f"{s}_k"], z[f"{s}_u"]]
            bs = []
            for _ in range(int(ctx.E["n_boot_auroc"])):
                w = rng.poisson(1.0, codes.max() + 1)[codes]
                if (w[lab == 1].sum() == 0) or (w[lab == 0].sum() == 0):
                    continue
                bs.append(roc_auc_score(lab, sc, sample_weight=w))
            rows.append({"dataset": ds, "split": split, "file": f.name, "score": s,
                         "auroc": float(roc_auc_score(lab, sc)), "cluster_ci": Mt.ci(np.array(bs)) if bs else None})
    pd.DataFrame(rows).to_csv(ctx.res_dir / "summary" / "openset_cluster_auroc.csv", index=False)
    return len(rows)
