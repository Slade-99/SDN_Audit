"""Interim look at the results produced so far, compared with the v11 (capped) results and the paper's claims.

Safe to run WHILE run_all.py is running: it only reads finished result files (written atomically), loads no
dataset and never touches the GPU. Re-run it any time; numbers change as more units finish.

Usage:  python peek_results.py [--quick]
Writes: outputs/results/<mode>/peek_report.md (and prints the same)

Note: v11 reported macro-F1 "over the classes present in training and test" -> compare with macro_f1_seen here.
The new headline metric is macro_f1_supported (classes with >= min_support test flows)."""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy import stats

import common as C

# v11 reference values (Tables IX, XIV, XIX, XX of the manuscript; capped training, see handoff issue 1)
V11 = {
    ("insdn", "P2", "rf"): 0.915, ("insdn", "P3", "rf"): 0.696, ("insdn", "P5", "rf"): 0.572,
    ("insdn", "XCAP:OVS>META", "rf"): 0.332, ("insdn", "XCAP:META>OVS", "rf"): 0.432,
    ("insdn", "P2", "hgb"): 0.917, ("insdn", "P3", "hgb"): 0.617, ("insdn", "P5", "hgb"): 0.568,
    ("lan", "P2", "rf"): 0.899, ("lan", "LOTO", "rf"): 0.882, ("lan", "P2", "hgb"): 0.902, ("lan", "LOTO", "hgb"): 0.887,
    ("lan", "P2", "ext"): 0.899, ("lan", "LOTO", "ext"): 0.893,
    ("aseados", "P2", "rf"): 0.630, ("aseados", "P3", "rf"): 0.638, ("aseados", "P5", "rf"): 0.547,
    ("cic2017", "P2", "rf"): 0.859, ("cic2017", "P3", "rf"): 0.547,
    ("sdnddos", "P2", "rf"): 0.500, ("sdnddos", "SW", "rf"): 0.500,
    ("insdn", "P3", "ext"): 0.583, ("insdn", "P2", "ext"): 0.891,
}
V11_LADDER_INSDN = {"P1_ident": 0.935, "P1_noident": 0.902, "P2": 0.933, "P3_ident": 0.769, "P3": 0.686}


def load(base, stage):
    d = base / stage
    out = []
    if d.exists():
        for p in d.rglob("*.json"):
            if not p.name.endswith(".failed.json"):
                try:
                    out.append(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    pass
    return out


def ci(v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) == 0:
        return None, None, 0
    if len(v) == 1:
        return v[0], None, 1
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)), len(v)


def fmt(m, h, n):
    if m is None:
        return "–"
    return f"{m:.3f}" + (f" ± {h:.3f}" if h is not None else "") + f" (n={n})"


def proto_group(p):
    return "LOTO" if p.startswith("LOTO") else ("SW" if p.startswith("SW") else p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = C.load_config()
    base = C.out_dir(cfg, "results", "quick" if a.quick else "full")
    L = []
    out = lambda s="": L.append(s)

    # ---------------- progress
    plan = json.loads((base / "plan.json").read_text(encoding="utf-8"))["units"] if (base / "plan.json").exists() else []
    from sdnlib.runner import safe
    prog = defaultdict(lambda: [0, 0, 0])
    for u in plan:
        p = base / u["stage"] / u["dataset"] / f"{safe(u['key'])}.json"
        prog[u["stage"]][1] += 1
        prog[u["stage"]][0] += p.exists()
        prog[u["stage"]][2] += p.with_name(p.stem + ".failed.json").exists() and not p.exists()
    out("# Interim results\n")
    out("## Progress\n")
    out("| stage | done | planned | failed (pending retry) |")
    out("|---|---|---|---|")
    for s, (d, n, f) in prog.items():
        out(f"| {s} | {d} | {n} | {f} |")

    # ---------------- closed-set
    R = load(base, "closed")
    agg = defaultdict(lambda: defaultdict(list))
    for r in R:
        k = (r["dataset"], proto_group(r["protocol"]), r["model"])
        agg[k]["sup"].append(r["metrics"]["macro_f1_supported"])
        agg[k]["seen"].append(r["metrics"]["macro_f1_seen"])
        agg[k]["acc"].append(r["metrics"]["accuracy_seen"])
        agg[k]["nsup"].append(len(r["metrics"]["supported_classes"]))
        agg[k]["nseen"].append(len(r["metrics"]["seen_classes"]))
        agg[k]["seeds"].append(r["seed"])
    out("\n## Closed-set results so far (full data)\n")
    out("macro-F1 'supported' = classes with >= min_support test flows (new headline); 'seen' = all classes in train "
        "and test (comparable with v11). LOTO/SW pooled over folds. ± = 95% t-interval over runs.\n")
    out("| dataset | protocol | model | macro-F1 supported | macro-F1 seen | accuracy | classes sup/seen | v11 |")
    out("|---|---|---|---|---|---|---|---|")
    for k in sorted(agg):
        g = agg[k]
        v = V11.get(k)
        out(f"| {k[0]} | {k[1]} | {k[2]} | {fmt(*ci(g['sup']))} | {fmt(*ci(g['seen']))} | "
            f"{(np.nanmean([x for x in g['acc'] if x is not None]) if any(x is not None for x in g['acc']) else float('nan')):.4f} | "
            f"{int(np.min(g['nsup']))}/{int(np.max(g['nseen']))} | {v if v is not None else ''} |")

    def m(ds, pr, mo, key="seen"):
        g = agg.get((ds, pr, mo))
        v = ci(g[key])[0] if g else None
        return None if v is None else round(float(v), 3)

    # ---------------- claims
    out("\n## Do the v11 claims hold so far?\n")
    out("Automatic first reading only (thresholds are rules of thumb); check the numbers above.\n")

    def claim(title, cond, detail):
        verdict = "not enough results yet" if cond is None else ("consistent with v11" if cond else "DIFFERS from v11")
        out(f"- **{title}**: {verdict}. {detail}")

    p2, p3, p5 = m("insdn", "P2", "rf"), m("insdn", "P3", "rf"), m("insdn", "P5", "rf")
    x1, x2 = m("insdn", "XCAP:OVS>META", "rf"), m("insdn", "XCAP:META>OVS", "rf")
    claim("InSDN is inflated under the random split (RF P2 >> P3, P5, cross-capture)",
          None if p2 is None or p3 is None else (p2 - p3 > 0.1),
          f"RF seen-class macro-F1: P2 {p2}, P3 {p3}, P5 {p5}, OVS>META {x1}, META>OVS {x2} "
          f"(v11: 0.915 / 0.696 / 0.572 / 0.332 / 0.432).")
    lp2, llo = m("lan", "P2", "rf"), m("lan", "LOTO", "rf")
    claim("LAN-SDN-NIDS holds up (RF P2 ≈ leave-one-topology-out)",
          None if lp2 is None or llo is None else (abs(lp2 - llo) < 0.05),
          f"RF: P2 {lp2}, LOTO {llo} (v11: 0.899 / 0.882).")
    cp2, cp3 = m("cic2017", "P2", "rf"), m("cic2017", "P3", "rf")
    claim("CIC-IDS2017 falls under time order (RF P2 >> P3)",
          None if cp2 is None or cp3 is None else (cp2 - cp3 > 0.1),
          f"RF: P2 {cp2}, P3 {cp3} (v11: 0.859 / 0.547).")
    sp2, ssw = m("sdnddos", "P2", "rf"), m("sdnddos", "SW", "rf")
    claim("SDN-DDoS Traffic is at chance",
          None if sp2 is None else (abs(sp2 - 0.5) < 0.03 and (ssw is None or abs(ssw - 0.5) < 0.03)),
          f"RF: P2 {sp2}, held-out switches {ssw} (v11: 0.500 / 0.500).")
    ap2, ap3, ap5 = m("aseados", "P2", "rf"), m("aseados", "P3", "rf"), m("aseados", "P5", "rf")
    claim("ASEADOS-SDN-IoT: moderate behavioural scores (identifiers do the work)",
          None if ap2 is None else (ap2 < 0.8),
          f"RF: P2 {ap2}, P3 {ap3}, P5 {ap5} (v11: 0.630 / 0.638 / 0.547); see the identifier probes below.")
    fp2, fp5 = m("sdnflow", "P2", "rf"), m("sdnflow", "P5", "rf")
    claim("SDNFlow (new dataset): random vs host-pair-disjoint", None if fp2 is None or fp5 is None else True,
          f"RF: P2 {fp2}, P5 {fp5}. No v11 reference; a large gap would put it with InSDN, a small one with LAN.")
    # hybrid vs RF, paired by seed
    rows = []
    for (ds, pr, mo), g in agg.items():
        if mo != "ext" or (ds, pr, "rf") not in agg:
            continue
        rf = dict(zip(agg[(ds, pr, "rf")]["seeds"], agg[(ds, pr, "rf")]["sup"]))
        ex = dict(zip(g["seeds"], g["sup"]))
        common = [s for s in ex if s in rf and ex[s] is not None and rf[s] is not None]
        if common:
            d = [ex[s] - rf[s] for s in common]
            rows.append((ds, pr, np.mean(d), len(common)))
    if rows:
        better = [r for r in rows if r[2] > 0.01]
        claim("The proposed (extended) hybrid does not beat the random forest", len(better) <= len(rows) // 3,
              "ext − RF (supported macro-F1, paired seeds): " + "; ".join(f"{ds} {pr} {d:+.3f} (n={n})" for ds, pr, d, n in rows))
    else:
        claim("The proposed (extended) hybrid does not beat the random forest", None, "no paired results yet.")

    # ---------------- audit
    A = load(base, "audit")
    probes = [r for r in A if "splits" in r]
    if probes:
        out("\n## Identifier probes (one-column decision tree, macro-F1 over seen classes)\n")
        out("| dataset | split | best identifier | its F1 | best behavioural | its F1 |")
        out("|---|---|---|---|---|---|")
        for r in sorted(probes, key=lambda r: r["dataset"]):
            for sp, v in r["splits"].items():
                ids = {c: e for c, e in v["columns"].items() if e["kind"] == "identifier"}
                bi = max(ids.items(), key=lambda kv: kv[1]["macro_f1_seen"] or 0) if ids else ("–", {"macro_f1_seen": None})
                out(f"| {r['dataset']} | {sp} | {bi[0]} | {bi[1]['macro_f1_seen']} | {v['best_behavioural']['column']} | "
                    f"{v['best_behavioural']['macro_f1_seen']:.3f} |")
    lad = [r for r in A if "variant" in r]
    if lad:
        out("\n## Random-forest ladder (identifiers / duplicates), macro-F1 seen\n")
        g = defaultdict(list)
        for r in lad:
            g[(r["dataset"], r["variant"])].append(r["metrics"]["macro_f1_seen"])
        out("| dataset | variant | macro-F1 seen | v11 (InSDN) |")
        out("|---|---|---|---|")
        for k in sorted(g):
            out(f"| {k[0]} | {k[1]} | {fmt(*ci(g[k]))} | {V11_LADDER_INSDN.get(k[1], '') if k[0] == 'insdn' else ''} |")

    # ---------------- cap sensitivity
    cap = load(base, "cap")
    if cap:
        out("\n## Training cap (v11 style) vs full data, macro-F1 supported\n")
        out("| dataset | protocol | model | capped | full |")
        out("|---|---|---|---|---|")
        g = defaultdict(list)
        for r in cap:
            g[(r["dataset"], proto_group(r["protocol"]), r["model"])].append(r["metrics"]["macro_f1_supported"])
        for k in sorted(g):
            full = agg.get(k, {}).get("sup")
            out(f"| {k[0]} | {k[1]} | {k[2]} | {fmt(*ci(g[k]))} | {fmt(*ci(full)) if full else '–'} |")

    # ---------------- near-duplicates
    nd = load(base, "neardup")
    if nd:
        out("\n## Near-duplicates and sessions (radius 0.05, RMS Euclidean)\n")
        out("| dataset | protocol | test flows with a near neighbour | same session (of near) | RF F1 near | RF F1 far |")
        out("|---|---|---|---|---|---|")
        for r in sorted(nd, key=lambda r: (r["dataset"], r["protocol"])):
            e = r["radii"].get("0.05", {})
            k = r.get("primary_session_key")
            rf = r.get("rf_seed0") if isinstance(r.get("rf_seed0"), dict) else {}
            out(f"| {r['dataset']} | {r['protocol']} | {e.get('near_share', 0):.3f} | "
                f"{e.get(f'same_{k}_share_of_near') if k else '–'} | {rf.get('near', {}).get('macro_f1_classes_ge_20')} | "
                f"{rf.get('far', {}).get('macro_f1_classes_ge_20')} |")

    # ---------------- open set
    os_ = [r for r in load(base, "openset") if "scores" in r]
    if os_:
        out("\n## Unknown attacks (mean AUROC over held-out classes and seeds)\n")
        g = defaultdict(list)
        for r in os_:
            for s, e in r["scores"].items():
                g[(r["dataset"], proto_group(r["split"]), s)].append(e["auroc"])
        best = defaultdict(lambda: ("", 0))
        for (ds, sp, s), v in g.items():
            if np.mean(v) > best[(ds, sp)][1]:
                best[(ds, sp)] = (s, np.mean(v))
        out("| dataset | split | best score | mean AUROC | runs |")
        out("|---|---|---|---|---|")
        for (ds, sp), (s, v) in sorted(best.items()):
            out(f"| {ds} | {sp} | {s} | {v:.3f} | {len(g[(ds, sp, s)])} |")

    txt = "\n".join(L)
    (base / "peek_report.md").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\n(saved to {base / 'peek_report.md'})")


if __name__ == "__main__":
    main()