"""Build the manuscript tables (CSV + LaTeX) and figures (PDF + PNG) from the finished results.

Usage:  python make_paper_outputs.py [--quick]
Reads:  outputs/results/<mode>/{closed,audit,crossdata,timing}/... and outputs/02_preprocess/
Writes: outputs/paper/  (tables/*.csv, tables/*.tex, figures/*.pdf, figures/*.png, INDEX.md)

Metric used in the paper tables: macro-F1 over the classes that have >= min_support test flows in EVERY run
of a protocol (seeds / folds), so every run of a protocol is averaged over the same classes ("common
supported classes"). The v11-comparable "seen-class" macro-F1 is reported next to it.
Only read-only work: safe to run any time."""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import common as C

NAMES = {"insdn": "InSDN", "lan": "LAN-SDN-NIDS", "aseados": "ASEADOS-SDN-IoT", "sdnddos": "SDN-DDoS Traffic",
         "sdnflow": "SDNFlow", "cic2017": "CIC-IDS2017"}
SHORT = {"insdn": "InSDN", "lan": "LAN", "aseados": "ASEADOS", "sdnddos": "SDN-DDoS", "sdnflow": "SDNFlow"}
PROTO = {"P2": "Random", "P3": "Time-ordered", "P3g": "Time-ordered per capture", "P4": "Global time cut",
         "P5": "Host-pair disjoint", "P3P5": "Time + host-pair disjoint", "XCAP:OVS>META": "Capture OVS→Metasploitable",
         "XCAP:META>OVS": "Capture Metasploitable→OVS", "LOTO": "Leave-one-topology-out", "SW": "Held-out switches"}
ORDER = {"insdn": ["P2", "P3g", "P3", "P5", "P3P5", "XCAP:OVS>META", "XCAP:META>OVS"],
         "aseados": ["P2", "P3", "P5", "P3P5"], "lan": ["P2", "LOTO"], "sdnddos": ["P2", "SW"], "sdnflow": ["P2", "P5"]}
STRICT = {"insdn": "P3", "aseados": "P3", "lan": "LOTO", "sdnddos": "SW", "sdnflow": "P5"}
MODELS = ["lr", "svm", "knn", "rf", "hgb", "mlp", "cnn", "bilstm", "base", "ext"]
MNAME = {"lr": "Logistic regression", "svm": "Linear SVM", "knn": "kNN", "rf": "Random forest",
         "hgb": "Hist. gradient boosting", "mlp": "MLP", "cnn": "1D-CNN", "bilstm": "CNN-BiLSTM",
         "base": "Base hybrid", "ext": "Extended hybrid"}
V11_RF = {("insdn", "P2"): 0.915, ("insdn", "P3"): 0.696, ("insdn", "P5"): 0.572, ("insdn", "XCAP:OVS>META"): 0.332,
          ("insdn", "XCAP:META>OVS"): 0.432, ("lan", "P2"): 0.899, ("lan", "LOTO"): 0.882, ("aseados", "P2"): 0.630,
          ("aseados", "P3"): 0.638, ("aseados", "P5"): 0.547, ("sdnddos", "P2"): 0.500, ("sdnddos", "SW"): 0.500}
# reference palette (dataviz skill, light mode); sequential = blue ramp
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def fam(p):
    return "LOTO" if p.startswith("LOTO") else ("SW" if p.startswith("SW") else p)


def tci(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return np.nan, np.nan, 0
    if len(v) == 1:
        return v[0], np.nan, 1
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)), len(v)


def fmt(m, h, n=None, d=3):
    if not np.isfinite(m):
        return "–"
    s = f"{m:.{d}f}"
    if np.isfinite(h):
        s += f" ± {h:.{d}f}"
    return s


def load(base, stage):
    out = []
    for p in glob.glob(str(base / stage / "**" / "*.json"), recursive=True):
        if p.endswith(".failed.json"):
            continue
        try:
            out.append(json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception:
            pass
    return out


def to_tex(df, path, caption, label):
    cols = "l" * len(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\footnotesize", r"\begin{tabular}{" + cols + "}", r"\hline",
             " & ".join(str(c) for c in df.columns) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(x).replace("±", r"$\pm$").replace("→", r"$\rightarrow$").replace("%", r"\%")
                                .replace("_", r"\_") for x in r.values) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------------------------------------
def closed_frame(base, datasets, min_support):
    rows = []
    for r in load(base, "closed"):
        if r["dataset"] not in datasets:
            continue
        m = r["metrics"]
        rows.append({"dataset": r["dataset"], "protocol": r["protocol"], "family": fam(r["protocol"]),
                     "model": r["model"], "seed": r["seed"], "seen": m["macro_f1_seen"],
                     "supported": m["macro_f1_supported"], "acc": m["accuracy_seen"],
                     "per_class": m["per_class"], "dr": (m.get("binary") or {}).get("detection_rate"),
                     "fa": (m.get("binary") or {}).get("false_alarm_rate")})
    df = pd.DataFrame(rows)
    # common supported classes per (dataset, family): >= min_support test flows and in training, in every run
    common = {}
    for (ds, f), g in df.groupby(["dataset", "family"]):
        sets = [{c for c, v in pc.items() if v["support"] >= min_support and v["in_train"]} for pc in g["per_class"]]
        common[(ds, f)] = sorted(set.intersection(*sets)) if sets else []
    df["common"] = [np.mean([pc[c]["f1"] for c in common[(d, f)]]) if common[(d, f)] else np.nan
                    for d, f, pc in zip(df["dataset"], df["family"], df["per_class"])]
    return df, common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = C.load_config()
    base = C.out_dir(cfg, "results", "quick" if a.quick else "full")
    out = C.out_dir(cfg, "paper" + ("_quick" if a.quick else ""))
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(exist_ok=True)
    fdir.mkdir(exist_ok=True)
    datasets = [d for d in ["insdn", "lan", "aseados", "sdnddos", "sdnflow"] if d in C.enabled(cfg)]
    ms = int(cfg["experiment"]["min_support"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    index = ["# Manuscript outputs\n", f"Source: `{base}`. Paper metric: macro-F1 over the classes supported "
             f"(>= {ms} test flows, present in training) in every run of a protocol; mean ± 95% t-interval over runs.\n"]

    def save(fig, name, what):
        fig.savefig(fdir / f"{name}.pdf")
        fig.savefig(fdir / f"{name}.png", dpi=300)
        plt.close(fig)
        index.append(f"- **figures/{name}.pdf** — {what}")

    def table(df, name, caption, what):
        df.to_csv(tdir / f"{name}.csv", index=False)
        to_tex(df, tdir / f"{name}.tex", caption, f"tab:{name}")
        index.append(f"- **tables/{name}.csv / .tex** — {what}")

    df, common = closed_frame(base, datasets, ms)
    agg = df.groupby(["dataset", "family", "model"]).agg(list).reset_index()

    def stat(ds, f, mo, col):
        g = agg[(agg.dataset == ds) & (agg.family == f) & (agg.model == mo)]
        return tci(g.iloc[0][col]) if len(g) else (np.nan, np.nan, 0)

    # ---------------- Table 1: datasets and audit
    man = json.loads((Path(cfg["paths"]["out_dir"]) / "02_preprocess" / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    audit = load(base, "audit")
    probes = {r["dataset"]: r for r in audit if "splits" in r}
    lad = defaultdict(list)
    for r in audit:
        if "variant" in r:
            lad[(r["dataset"], r["variant"])].append(r["metrics"]["macro_f1_seen"])
    t1 = []
    for ds in datasets:
        c = man[ds]["counts"]
        pr = probes.get(ds, {}).get("splits", {}).get("P1_random_raw", {})
        ids = {k: v for k, v in pr.get("columns", {}).items() if v["kind"] == "identifier"}
        bi = max(ids.items(), key=lambda kv: kv[1]["macro_f1_seen"] or 0) if ids else (None, {"macro_f1_seen": np.nan})
        bb = pr.get("best_behavioural", {})
        t1.append({"Dataset": NAMES[ds], "Flows (raw)": f"{c['file_rows']:,}", "Kept after dedup": f"{c['kept']:,}",
                   "Duplicate share (%)": f"{100 * c['duplicate_share']:.1f}", "Conflicting rows": f"{c['conflicting_rows']:,}",
                   "Features": man[ds]["n_features"], "Classes": len(man[ds]["classes"]),
                   "Best identifier (alone)": (f"{bi[0].replace('id:', '')} {bi[1]['macro_f1_seen']:.2f}" if bi[0] else "–"),
                   "Best flow feature (alone)": (f"{bb.get('column', '–')} {bb.get('macro_f1_seen', np.nan):.2f}" if bb else "–"),
                   "RF raw + identifiers": fmt(*tci(lad[(ds, 'P1_ident')]), d=3),
                   "RF raw, no identifiers": fmt(*tci(lad[(ds, 'P1_noident')]), d=3),
                   "RF dedup random": fmt(*stat(ds, "P2", "rf", "seen")[:2]),
                   "RF strict": fmt(*stat(ds, STRICT[ds], "rf", "seen")[:2]) + f" ({PROTO[STRICT[ds]]})"})
    table(pd.DataFrame(t1), "table1_dataset_audit",
          "Datasets after cleaning, single-column probes (macro-F1, random split of the raw table) and the random-forest "
          "ladder (macro-F1 over seen classes, mean $\\pm$ 95\\% CI).",
          "dataset sizes, duplicates/conflicts, best identifier vs best flow feature alone, RF ladder (Table 1 of the paper)")

    # ---------------- Table 2: every protocol, RF (+ best other model)
    t2 = []
    for ds in datasets:
        for f in ORDER[ds]:
            m, h, n = stat(ds, f, "rf", "common")
            ms_, hs, _ = stat(ds, f, "rf", "seen")
            cands = [(stat(ds, f, mo, "common")[0], mo) for mo in MODELS if mo != "rf"]
            cands = [x for x in cands if np.isfinite(x[0])]
            bo = max(cands) if cands else (np.nan, None)
            t2.append({"Dataset": NAMES[ds], "Protocol": PROTO[f], "Runs": n,
                       "Classes scored": ", ".join(common.get((ds, f), [])) or "–",
                       "RF macro-F1": fmt(m, h), "RF macro-F1 (all seen classes)": fmt(ms_, hs),
                       "v11 RF (seen)": V11_RF.get((ds, f), ""),
                       "Best other model": f"{MNAME[bo[1]]} {bo[0]:.3f}" if bo[1] else "–"})
    table(pd.DataFrame(t2), "table2_protocols",
          "Random forest under every evaluation protocol each dataset allows (macro-F1 over the classes scored, "
          "mean $\\pm$ 95\\% CI over runs), the v11 value, and the best other model.",
          "THE MAIN RESULT: score under random vs strict splits for every dataset")

    # ---------------- Table 3: all models, random vs strict
    t3 = []
    tests = pd.read_csv(base / "summary" / "closed_tests_vs_rf.csv") if (base / "summary" / "closed_tests_vs_rf.csv").exists() else None
    for mo in MODELS:
        row = {"Model": MNAME[mo]}
        for ds in datasets:
            for f in ("P2", STRICT[ds]):
                m, h, n = stat(ds, f, mo, "common")
                mark = ""
                if tests is not None and mo != "rf":
                    tt = tests[(tests.dataset == ds) & (tests.model == mo) & (tests.protocol.map(fam) == f)]
                    if len(tt) and (tt["p_cluster_boot_holm"] < 0.05).all():
                        mark = "*"
                row[f"{NAMES[ds]} {'random' if f == 'P2' else 'strict'}"] = (f"{m:.3f}{mark}" if np.isfinite(m) else "–")
        t3.append(row)
    table(pd.DataFrame(t3), "table3_models",
          "All ten models under the random split and the dataset's strict split (macro-F1 over the classes scored, "
          "mean over runs). * differs from the random forest in every run family tested (paired cluster bootstrap, "
          "Holm-adjusted p < 0.05, seed 0).",
          "model comparison (random vs strict), significance vs RF")

    # ---------------- Table 4 (+A3, fig 6): cross-dataset, from the aggregated summary
    summ = base / "summary"
    cs = summ / "crossdata_summary.csv"
    xd = None
    if cs.exists():
        xd = pd.read_csv(cs)
        xd = xd[xd.source.isin(datasets) & xd.target.isin(datasets)]

        def xget(s, t, mo, task, ctl, col):
            g = xd[(xd.source == s) & (xd.target == t) & (xd.model == mo) & (xd.task == task) & (xd.control == ctl)]
            return float(g.iloc[0][col]) if len(g) and pd.notna(g.iloc[0][col]) else np.nan

        def xci(s, t, mo, task, ctl, col):
            m = xget(s, t, mo, task, ctl, f"{col}_mean")
            g = xd[(xd.source == s) & (xd.target == t) & (xd.model == mo) & (xd.task == task) & (xd.control == ctl)]
            try:
                lo, hi = json.loads(str(g.iloc[0][f"{col}_ci"]).replace("nan", "NaN"))
                return fmt(m, (hi - lo) / 2)
            except Exception:
                return fmt(m, np.nan)

        pairs = [(s, t) for s in ("insdn", "aseados") for t in ("insdn", "aseados") if s in datasets and t in datasets]
        f3 = lambda v: f"{v:.3f}" if np.isfinite(v) else "–"
        t4, ta3 = [], []
        for s, t in pairs:
            t4.append({"Train": NAMES[s], "Test": NAMES[t] + (" (same dataset)" if s == t else ""),
                       "RF binary macro-F1": xci(s, t, "rf", "binary", "none", "macro_f1_seen"),
                       "RF AUROC": xci(s, t, "rf", "binary", "none", "auroc"),
                       "RF detection rate": f3(xget(s, t, "rf", "binary", "none", "detection_rate_mean")),
                       "RF false-alarm rate": f3(xget(s, t, "rf", "binary", "none", "false_alarm_rate_mean")),
                       "RF 5-class macro-F1": xci(s, t, "rf", "multi5", "none", "macro_f1_seen"),
                       "MLP binary macro-F1": f3(xget(s, t, "mlp", "binary", "none", "macro_f1_seen_mean")),
                       "Ext. hybrid binary macro-F1": f3(xget(s, t, "ext", "binary", "none", "macro_f1_seen_mean")),
                       "Benign-only GMM AUROC": f3(xget(s, t, "benign_gmm", "-", "-", "auroc_mean"))})
            if s != t:
                for ctl, lab in [("none", "None"), ("ks_select", "Drop shifted features (KS test)"),
                                 ("domain_std", "Standardise on target")]:
                    ta3.append({"Train → Test": f"{NAMES[s]} → {NAMES[t]}", "Adaptation (uses unlabelled target)": lab,
                                "Binary macro-F1": xci(s, t, "rf", "binary", ctl, "macro_f1_seen"),
                                "AUROC": xci(s, t, "rf", "binary", ctl, "auroc"),
                                "False-alarm rate": f3(xget(s, t, "rf", "binary", ctl, "false_alarm_rate_mean")),
                                "5-class macro-F1": xci(s, t, "rf", "multi5", ctl, "macro_f1_seen")})
        table(pd.DataFrame(t4), "table4_crossdataset",
              "Cross-dataset transfer on the features InSDN and ASEADOS-SDN-IoT share (mean $\\pm$ 95\\% CI over seeds). "
              "Same-dataset rows use a random split of that dataset with the same shared features and classes.",
              "cross-dataset transfer InSDN <-> ASEADOS (binary and 5-class)")
        if ta3:
            table(pd.DataFrame(ta3), "tableA3_crossdataset_adaptation",
                  "Random forest across datasets with two simple adaptations that use unlabelled target flows.",
                  "cross-dataset with simple adaptation controls; appendix")

    # ---------------- Table 5: timing, from the aggregated summary
    ts = summ / "timing.csv"
    if ts.exists():
        tm = pd.read_csv(ts)
        rates = {}
        sj = summ / "summary.json"
        if sj.exists():
            rates = json.loads(sj.read_text(encoding="utf-8")).get("flow_rates", {})
        peak = ((rates.get("insdn") or {}).get("per_second_bins_on_second_resolution_rows") or {}).get("max")
        thr_n = [c for c in tm.columns if c.startswith("throughput_") and c.endswith("threads")]
        t5 = []
        for _, r in tm.iterrows():
            row = {"Model": MNAME.get(r["model"], r["model"]),
                   "Latency median (ms/flow)": f"{r['latency_ms_median']:.3f}",
                   "Latency p99 (ms/flow)": f"{r['latency_ms_p99']:.3f}",
                   "Throughput, 1 thread (flows/s)": f"{r['throughput_1thread']:,.0f}"}
            for c in thr_n:
                row[f"Throughput, {c.split('_')[1].replace('threads', '')} threads (flows/s)"] = f"{r[c]:,.0f}"
            row["Throughput, GPU (flows/s)"] = f"{r['throughput_gpu']:,.0f}" if pd.notna(r.get("throughput_gpu")) else "–"
            row["Size (kB)"] = f"{r['size_kb']:,.0f}"
            row["Parameters"] = f"{int(r['params']):,}" if pd.notna(r.get("params")) else "–"
            if peak:
                row[f"Peak / 1-thread throughput"] = f"{peak / r['throughput_1thread']:.3f}"
            t5.append(row)
        cap = ("Inference cost on InSDN, raw features to label. Latency: one flow per call, CPU, 1 thread. Throughput: "
               "batches of 4096.")
        if peak:
            cap += (f" Last column: InSDN's busiest second ({peak:,.0f} flows/s) divided by single-thread throughput; "
                    "above 1 means one thread cannot keep up.")
        table(pd.DataFrame(t5), "table5_timing", cap, "latency / throughput / size per model, against InSDN's peak flow rate")
    # ---------------- Appendix table: SDNFlow host-aggregate features
    if "sdnflow" in datasets:
        ta = []
        for v, lab in [("P1_ident", "Raw rows + identifiers"), ("P1_noident", "Raw rows, no identifiers"),
                       ("P2_noagg", "Dedup random, no per-host totals"), ("P5_noagg", "Host-pair disjoint, no per-host totals")]:
            ta.append({"Variant": lab, "RF macro-F1": fmt(*tci(lad[("sdnflow", v)])[:2])})
        ta.insert(2, {"Variant": "Dedup random, all flow features", "RF macro-F1": fmt(*stat("sdnflow", "P2", "rf", "seen")[:2])})
        ta.insert(4, {"Variant": "Host-pair disjoint, all flow features", "RF macro-F1": fmt(*stat("sdnflow", "P5", "rf", "seen")[:2])})
        table(pd.DataFrame(ta), "tableA1_sdnflow_aggregates",
              "SDNFlow: effect of identifiers and of the per-host total features (Tn*) on the random forest.",
              "SDNFlow shortcut through per-host totals")
    sup = base / "summary" / "per_class_support.csv"
    if sup.exists():
        s = pd.read_csv(sup)
        s = s[s.dataset.isin(datasets) & (s.split_seed == 0)]
        s.to_csv(tdir / "tableA2_per_class_support.csv", index=False)
        index.append("- **tables/tableA2_per_class_support.csv** — per-class train/val/test counts and test clusters for every split (seed 0); appendix")

    # ---------------- Figure 1: RF across protocols (small multiples)
    fig, axs = plt.subplots(1, len(datasets), figsize=(7.16, 2.3), sharey=True,
                            gridspec_kw={"width_ratios": [len(ORDER[d]) + 0.6 for d in datasets]})
    for ax, ds in zip(np.atleast_1d(axs), datasets):
        xs, ys, es = [], [], []
        for i, f in enumerate(ORDER[ds]):
            m, h, n = stat(ds, f, "rf", "common")
            xs.append(i); ys.append(m); es.append(0 if not np.isfinite(h) else h)
        ax.errorbar(xs, ys, yerr=es, fmt="o", color=S1, ms=4.5, elinewidth=1.2, capsize=2)
        ax.plot(xs, ys, color=S1, lw=1.0, alpha=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([PROTO[f].replace("Capture ", "").replace("Metasploitable", "M2").replace(" disjoint", "")
                            .replace("Leave-one-topology-out", "LOTO") for f in ORDER[ds]], rotation=55, ha="right", fontsize=6.5)
        ax.set_title(NAMES[ds], fontsize=8, color=INK)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axs)[0].set_ylabel("Random-forest macro-F1")
    save(fig, "fig1_protocols", "random-forest macro-F1 under each protocol, per dataset (the paper's central figure)")

    # ---------------- Figure 2: probes (best identifier vs best flow feature)
    labs, idv, bev = [], [], []
    for ds in datasets:
        pr = probes.get(ds, {}).get("splits", {}).get("P1_random_raw")
        if not pr:
            continue
        ids = [v["macro_f1_seen"] or 0 for v in pr["columns"].values() if v["kind"] == "identifier"]
        labs.append(NAMES[ds]); idv.append(max(ids) if ids else 0); bev.append(pr["best_behavioural"]["macro_f1_seen"])
    if labs:
        fig, ax = plt.subplots(figsize=(3.5, 2.3))
        y = np.arange(len(labs))
        ax.barh(y - 0.19, idv, 0.36, color=S1, label="Best identifier column")
        ax.barh(y + 0.19, bev, 0.36, color=S2, label="Best flow feature")
        for yy, v in zip(y, idv):
            ax.text(v + 0.01, yy - 0.19, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
        for yy, v in zip(y, bev):
            ax.text(v + 0.01, yy + 0.19, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(labs); ax.invert_yaxis()
        ax.set_xlim(0, 1.12); ax.set_xlabel("Macro-F1 of a one-column decision tree (random split)")
        ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, fontsize=6.5, loc="lower right")
        save(fig, "fig2_probes", "one column alone: best identifier vs best behavioural feature per dataset")

    # ---------------- Figure 3: ladder
    rungs = [("Raw +\nidentifiers", lambda ds: tci(lad[(ds, "P1_ident")])[0]),
             ("Raw, no\nidentifiers", lambda ds: tci(lad[(ds, "P1_noident")])[0]),
             ("Dedup\nrandom", lambda ds: stat(ds, "P2", "rf", "seen")[0]),
             ("Strict\nsplit", lambda ds: stat(ds, STRICT[ds], "rf", "seen")[0])]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    cols = [S1, S2, S3, S4, S5]
    ends = []
    for ds, c in zip(datasets, cols):
        ys = [f(ds) for _, f in rungs]
        ax.plot(range(4), ys, "-o", color=c, lw=2, ms=4.5)
        ends.append([ys[-1] if np.isfinite(ys[-1]) else 0.3, SHORT[ds]])
    ends.sort()
    for i in range(1, len(ends)):                       # keep end labels at least 0.045 apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y_, lab in ends:
        ax.text(3.12, y_, lab, va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([r for r, _ in rungs], fontsize=6.5)
    ax.set_ylim(0.3, 1.03); ax.set_xlim(-0.2, 3.9); ax.set_ylabel("Random-forest macro-F1 (seen classes)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig3_ladder", "how the score falls as identifiers, duplicates and random splitting are removed")

    # ---------------- Figure 4: model heatmap
    colsH = [(ds, f) for ds in datasets for f in ("P2", STRICT[ds])]
    M = np.array([[stat(ds, f, mo, "common")[0] for ds, f in colsH] for mo in MODELS])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    im = ax.imshow(M, cmap=cmap, vmin=0.3, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 0.72 else INK)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([MNAME[m] for m in MODELS])
    ax.set_xticks(range(len(colsH)))
    ax.set_xticklabels([f"{SHORT[d]}\n{'random' if f == 'P2' else 'strict'}" for d, f in colsH], fontsize=6.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Macro-F1", fontsize=7)
    save(fig, "fig4_models", "all ten models, random vs strict split, every dataset (heatmap)")

    # ---------------- Figure 5: LAN per held-out topology
    if "lan" in datasets:
        topo = sorted({p.split(":")[1] for p in df[df.dataset == "lan"].protocol if p.startswith("LOTO")})
        fig, ax = plt.subplots(figsize=(3.5, 2.3))
        w = 0.26
        allv = []
        for k, (mo, c) in enumerate([("rf", S1), ("hgb", S2), ("ext", S3)]):
            vals = []
            for t in topo:
                g = df[(df.dataset == "lan") & (df.protocol == f"LOTO:{t}") & (df.model == mo)]["common"]
                vals.append(g.mean() if len(g) else np.nan)
            ax.bar(np.arange(len(topo)) + (k - 1) * w, vals, w * 0.92, color=c, label=MNAME[mo])
            allv += [v for v in vals if np.isfinite(v)]
        p2 = stat("lan", "P2", "rf", "common")[0]
        lo = min(allv + [p2]) if allv else 0.6
        ax.axhline(p2, color=INK2, lw=1, ls="--")
        ax.text(len(topo) - 0.5, p2 + 0.005, "RF, random split", fontsize=6.5, color=INK2, ha="right", va="bottom")
        ax.set_xticks(range(len(topo))); ax.set_xticklabels(topo)
        ax.set_ylim(max(0.0, np.floor((lo - 0.05) * 20) / 20), 1.0)
        ax.set_ylabel("Macro-F1"); ax.set_xlabel("Held-out topology")
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        save(fig, "fig5_lan_topologies", "LAN-SDN-NIDS: score on each topology never seen in training")

    # ---------------- Figure 6: cross-dataset matrices (train rows x test columns)
    if xd is not None and len(xd):
        dd = [d for d in ("insdn", "aseados") if d in datasets]
        from matplotlib.colors import LinearSegmentedColormap
        cmap6 = LinearSegmentedColormap.from_list("blue6", BLUE_RAMP)
        fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.2), sharey=True)
        for ax, (task, ttl) in zip(axs, [("binary", "Attack vs normal"), ("multi5", "5 shared classes")]):
            M6 = np.array([[xget(s, t, "rf", task, "none", "macro_f1_seen_mean") for t in dd] for s in dd])
            ax.imshow(M6, cmap=cmap6, vmin=0.2, vmax=1.0)
            for i in range(len(dd)):
                for j in range(len(dd)):
                    v = M6[i, j]
                    ax.text(j, i, f"{v:.2f}" if np.isfinite(v) else "–", ha="center", va="center", fontsize=8,
                            color="white" if np.isfinite(v) and v > 0.72 else INK)
            ax.set_xticks(range(len(dd))); ax.set_xticklabels([SHORT[d] for d in dd])
            ax.set_yticks(range(len(dd))); ax.set_yticklabels([SHORT[d] for d in dd])
            ax.tick_params(axis="y", labelleft=(task == "binary"))
            ax.set_xlabel("Tested on"); ax.set_title(ttl, fontsize=8, color=INK)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axs[0].set_ylabel("Trained on")
        save(fig, "fig6_crossdata", "random-forest macro-F1 within and across InSDN / ASEADOS (diagonal = same dataset)")

    index += ["", "## What to send the supervisor first",
              "1. figures/fig1_protocols + tables/table2_protocols (the central result)",
              "2. figures/fig2_probes + figures/fig3_ladder + tables/table1_dataset_audit (why the scores are inflated)",
              "3. figures/fig4_models + tables/table3_models (no model escapes the drop; hybrids are not better than RF)",
              "4. figures/fig6_crossdata + tables/table4_crossdataset, tables/table5_timing, figures/fig5_lan_topologies, appendix tables"]
    (out / "INDEX.md").write_text("\n".join(index), encoding="utf-8")
    print("\n".join(index))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()