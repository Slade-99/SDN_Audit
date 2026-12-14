"""01 - Profile: per-dataset schema, dtypes, column roles, NaN/inf, non-numeric strings, constant columns,
label counts, identifier columns (expected and suspected), timestamp parsing (both InSDN formats),
group keys (capture group, host pairs, day, topology, switch) and SDN-DDoS physical checks.
Nothing is removed or written to the cache here.

Usage:  python 01_profile.py [--config config.toml] [--only insdn,cic2017]
Writes: outputs/01_profile/<dataset>.json and outputs/01_profile/01_profile.log (the summary to share)
"""
import argparse
import re

import numpy as np
import pandas as pd

import common as C



def load_all(cfg, ds):
    sp = C.spec(cfg, ds)
    parts, finfo = [], []
    for fi, p in enumerate(C.files(cfg, ds)):
        if not p.exists():
            return None, None
        df, enc = C.read_csv(p, sp["encoding"])
        finfo.append({"file": p.name, "rows": len(df), "cols": df.shape[1], "encoding": enc,
                      "columns": list(df.columns)})
        df["_file"] = fi
        df["_row"] = np.arange(len(df), dtype=np.int64)
        parts.append(df)
    sets = [set(c for c in d.columns if not c.startswith("_")) for d in parts]
    union, inter = set.union(*sets), set.intersection(*sets)
    align = {"same_columns_in_all_files": union == inter,
             "only_in_some_files": sorted(union - inter)}
    df = pd.concat(parts, ignore_index=True)
    return df, {"files": finfo, "alignment": align}


def tokens(name):
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def col_stats(df, cols):
    out = {}
    n = len(df)
    for c in cols:
        x = df[c]
        if pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
            v = x.to_numpy(dtype=np.float64, na_value=np.nan)
            fin = np.isfinite(v)
            fv = v[fin]
            out[c] = {"dtype": str(x.dtype), "n_nan": int(np.isnan(v).sum()), "n_posinf": int(np.isposinf(v).sum()),
                      "n_neginf": int(np.isneginf(v).sum()), "n_neg": int((fv < 0).sum()), "n_zero": int((fv == 0).sum()),
                      "min": float(fv.min()) if len(fv) else None, "max": float(fv.max()) if len(fv) else None,
                      "mean": float(fv.mean()) if len(fv) else None, "n_unique": int(x.nunique(dropna=True))}
            if out[c]["n_unique"] == n and n > 1:
                out[c]["all_values_distinct"] = True
            if len(fv) == n and np.all(np.diff(v) == 1):
                out[c]["looks_like_row_index"] = True
        else:
            s = x.astype(str).str.strip()
            num = pd.to_numeric(s, errors="coerce")
            low = s.str.lower()
            vc = s.value_counts()
            out[c] = {"dtype": str(x.dtype), "n_missing": int(x.isna().sum()), "n_unique": int(len(vc)),
                      "top": {k: int(v) for k, v in vc.head(5).items()},
                      "n_numeric_parsable": int(num.notna().sum()),
                      "n_inf_strings": int(low.isin(list(C.INF_STR)).sum())}
    return out


def roles(df, sp, cols):
    r = {}
    for c in cols:
        if c == sp.get("label"):
            r[c] = "label"
        elif c in sp["ident"]:
            r[c] = "identifier"
        elif c in sp["drop"]:
            r[c] = "drop"
        elif c in sp["cat"]:
            r[c] = "categorical(one-hot)"
        elif c in sp["keys"]:
            r[c] = "group key (not a feature)"
        elif c.lower().startswith("unnamed"):
            r[c] = "index column (auto-dropped)"
        else:
            r[c] = "feature"
    return r


def suspected_identifiers(df, role, stats):
    """Feature columns that look like identifiers: name hint, non-numeric, or all values distinct."""
    out = {}
    for c, rl in role.items():
        if rl != "feature":
            continue
        why = []
        if any(t in C.ID_HINTS for t in tokens(c)):
            why.append("name hint")
        st = stats.get(c, {})
        if "n_numeric_parsable" in st and st["n_numeric_parsable"] < 0.99 * len(df):
            why.append("non-numeric values")
        if st.get("all_values_distinct"):
            why.append("every value distinct")
        if st.get("looks_like_row_index"):
            why.append("equals a running row index")
        if why:
            out[c] = why
    return out


def time_report(df, fm, col, label, group, log):
    t, fmt = C.parse_time(df[col], fm)
    sec = C.to_seconds(t)
    R = {"formats_tried": fm, "per_file": {}}
    fv = df["_file"].to_numpy()
    for fi in np.unique(fv):
        ii = np.where(fv == fi)[0]
        cnt = {fm[k]: int((fmt[ii] == k).sum()) for k in range(len(fm))}
        cnt["UNPARSED"] = int((fmt[ii] < 0).sum())
        R["per_file"][int(fi)] = cnt
    un = fmt < 0
    R["n_unparsed"] = int(un.sum())
    R["unparsed_examples"] = df.loc[un, col].astype(str).unique()[:10].tolist()
    if un.any():
        alt = pd.to_datetime(df.loc[un, col].astype(str).head(2000), format="mixed", dayfirst=True, errors="coerce")
        R["unparsed_parsable_by_mixed_dayfirst"] = int(alt.notna().sum())
    R["day_month_evidence"] = C.day_month_evidence(df[col])
    R["share_with_seconds"] = float(df[col].astype(str).str.count(":").ge(2).mean())
    R["range"] = [str(t.min()), str(t.max())]
    d = pd.DataFrame({"label": label, "date": t.dt.strftime("%Y-%m-%d"), "sec": sec})
    if group is not None:
        d["group"] = group
    keys = ["label", "group"] if group is not None else ["label"]
    sess = d.dropna(subset=["date"]).groupby(keys + ["date"]).size()
    R["sessions_by_date"] = {" | ".join(map(str, k)): int(v) for k, v in sess.items()}
    rng = d.groupby(keys)["sec"].agg(["min", "max"])
    R["time_range_by_class"] = {" | ".join(map(str, k if isinstance(k, tuple) else (k,))):
                                [str(pd.to_datetime(a, unit="s")) if np.isfinite(a) else None,
                                 str(pd.to_datetime(b, unit="s")) if np.isfinite(b) else None]
                                for k, (a, b) in rng.iterrows()}
    log(f"  timestamps ({col}): unparsed {R['n_unparsed']:,}; per file/format {R['per_file']}")
    log(f"    dd/mm evidence {R['day_month_evidence']}; with seconds {R['share_with_seconds']:.3f}; range {R['range']}")
    items = list(R["sessions_by_date"].items())
    for k, v in items[:80]:
        log(f"    session {k}: {v:,}")
    if len(items) > 80:
        log(f"    ... {len(items) - 80} more class/date sessions in the JSON")
    return R, sec


def pair_stats(df, sp, label):
    codes, uniq = C.host_pair_codes(df[sp["src"]], df[sp["dst"]])
    d = pd.DataFrame({"y": label.values, "p": codes, "s": df[sp["src"]].astype(str).values, "t": df[sp["dst"]].astype(str).values})
    out = {"n_host_pairs": int(len(uniq)), "per_class": {}}
    for y, g in d.groupby("y"):
        vc = g["p"].value_counts()
        out["per_class"][str(y)] = {"flows": int(len(g)), "host_pairs": int(len(vc)), "src_addrs": int(g["s"].nunique()),
                                    "dst_addrs": int(g["t"].nunique()), "top_pair_share": float(vc.iloc[0] / len(g)),
                                    "effective_pairs": round(C.eff_n(vc.values), 2)}
    return out


def sdn_physical(df):
    r = {}
    has = lambda *c: all(x in df.columns for x in c)
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    sh = lambda m: float(np.mean(m))
    for c in ("byte_per_flow", "pkt_rate", "byte_count", "pkt_count", "tot_kbps", "pktper_flow"):
        if c in df.columns:
            r[f"neg_{c}"] = sh(num(c) < 0)
    if has("byte_count", "pkt_count"):
        bpp = num("byte_count") / num("pkt_count").clip(lower=1)
        r["bytes_per_pkt_gt_1500"] = sh(bpp > 1500)
        r["bytes_per_pkt_gt_9000"] = sh(bpp > 9000)
    if has("tot_kbps", "tx_kbps", "rx_kbps"):
        s = num("tx_kbps") + num("rx_kbps")
        r["tot_kbps_eq_tx_plus_rx_1pct"] = sh(np.abs(num("tot_kbps") - s) <= 0.01 * s.clip(lower=1))
    if has("pktper_flow", "pkt_count", "flows"):
        r["pktper_flow_eq_pkt_over_flows_1pct"] = sh(np.abs(num("pktper_flow") - num("pkt_count") / num("flows").clip(lower=1))
                                                    <= 0.01 * num("pktper_flow").abs().clip(lower=1))
    if has("tot_duration", "duration", "duration_nsec"):
        tot = num("duration") * 1e9 + num("duration_nsec")
        r["tot_duration_eq_sec_nsec_1pct"] = sh(np.abs(num("tot_duration") - tot) <= 0.01 * tot.abs().clip(lower=1))
    if has("host", "src_ip"):
        r["src_ips_per_host_median"] = float(df.groupby("host")["src_ip"].nunique().median())
    if has("src_ip", "switch"):
        r["switches_per_src_median"] = float(df.groupby("src_ip")["switch"].nunique().median())
    if has("src_ip", "dst_ip"):
        r["src_eq_dst"] = sh(df["src_ip"].astype(str) == df["dst_ip"].astype(str))
    r["n_rows_is_excel_limit"] = len(df) == 2**20 - 1
    return r


def text_files(cfg, ds):
    """README / manifest / data dictionary files in the dataset folders (up to data_root)."""
    out, root = {}, cfg["paths"]["data_root"].resolve()
    dirs = set()
    for p in C.files(cfg, ds):
        d = p.parent.resolve()
        while d != root and root in d.parents:
            dirs.add(d)
            d = d.parent
    for d in sorted(dirs):
        for p in sorted(d.glob("*")):
            doc = p.suffix.lower() in (".txt", ".md") or (p.suffix.lower() == ".csv" and "dictionary" in p.name.lower())
            if doc and p.is_file():
                try:
                    out[str(p.relative_to(root))] = p.read_text(encoding="utf-8", errors="replace").splitlines()[:200]
                except OSError:
                    pass
    return out


def profile(cfg, ds, log):
    sp = C.spec(cfg, ds)
    log(f"\n==================== {sp['name']} ({ds})")
    df, F = load_all(cfg, ds)
    if df is None:
        log("  SKIPPED: file(s) missing (see 00_check_data)")
        return {"skipped": "missing files"}
    R = {"files": F["files"], "alignment": F["alignment"], "n_rows": len(df)}
    for f in F["files"]:
        log(f"  {f['file']}: {f['rows']:,} rows x {f['cols']} cols (encoding {f['encoding']})")
    if not F["alignment"]["same_columns_in_all_files"]:
        log(f"  WARNING columns differ between files: {F['alignment']['only_in_some_files']}")

    label_col, cands = C.resolve_label(df.columns, sp)
    R["label_column"], R["label_candidates"] = label_col, cands
    cols = [c for c in df.columns if not c.startswith("_")]
    sp = dict(sp, label=label_col)
    log(f"  {len(cols)} columns; label column: {label_col!r}" + (f" (candidates {cands})" if sp.get("generic") else ""))
    if sp.get("auto_identifiers"):
        fixed = set(sp["ident"]) | set(sp["drop"]) | set(sp["cat"]) | set(sp["keys"]) | {label_col}
        auto = C.auto_identifier_columns(df, [c for c in cols if c not in fixed and not c.lower().startswith("unnamed")])
        R["auto_identifiers"] = auto
        sp["ident"] = list(sp["ident"]) + list(auto)
        log(f"  identifiers detected automatically (excluded from features; check them): {auto}")
    R["roles"] = roles(df, sp, cols)
    stats = col_stats(df, cols)
    R["column_stats"] = stats
    by_role = {}
    for c, rl in R["roles"].items():
        by_role.setdefault(rl, []).append(c)
    for rl, cs in by_role.items():
        log(f"  role {rl} ({len(cs)}): {cs if rl != 'feature' else str(len(cs)) + ' columns'}")
    R["expected_identifiers_missing"] = [c for c in sp["ident"] if c not in df.columns]
    if R["expected_identifiers_missing"]:
        log(f"  WARNING expected identifier columns missing: {R['expected_identifiers_missing']}")
    R["suspected_identifiers"] = suspected_identifiers(df, R["roles"], stats)
    if R["suspected_identifiers"]:
        log("  feature columns to review as possible identifiers:")
        for c, why in R["suspected_identifiers"].items():
            log(f"    {c}: {', '.join(why)}")
    obj = {c: s for c, s in stats.items() if "n_numeric_parsable" in s and R["roles"][c] == "feature"}
    if obj:
        log(f"  non-numeric-typed feature columns: { {c: (s['n_unique'], s['n_numeric_parsable']) for c, s in obj.items()} } (n_unique, numeric-parsable)")
    for c in sp["cat"]:
        if c in df.columns:
            log(f"  categorical {c}: {df[c].astype(str).value_counts().to_dict()}")

    # ---------------- labels
    if label_col:
        raw = df[label_col]
        R["label_raw_per_file"] = {F["files"][int(fi)]["file"]: {str(k): int(v) for k, v in g.astype(str).str.strip().value_counts().items()}
                                   for fi, g in raw.groupby(df["_file"])}
        lab = C.map_labels(ds, raw, sp.get("label_map"))
        R["label_mapped"] = {str(k): int(v) for k, v in lab.value_counts(dropna=False).items()}
        unknown = sorted(set(lab.dropna()) - set(sp["classes"])) if sp["classes"] else []
        R["labels_not_in_spec"] = unknown
        log("  labels (raw, per file):")
        for f, vc in R["label_raw_per_file"].items():
            log(f"    {f}: {vc}")
        log(f"  labels (mapped): {R['label_mapped']}")
        if unknown:
            log(f"  WARNING labels not in the class list {sp['classes']}: {unknown}")
    else:
        lab = pd.Series(df["_file"].map(lambda i: C.label_from_file(F["files"][i]["file"])).values, index=df.index)
        R["label_mapped"] = {str(k): int(v) for k, v in lab.value_counts().items()}
        log(f"  NO label column found: label taken from the file name (Normal/Attack): {R['label_mapped']}")

    # ---------------- NaN / inf / non-numeric / constant
    feats, unnamed = C.feature_candidates(df, sp)
    X, nonnum = C.to_numeric_frame(df, feats)
    R["non_numeric_strings"] = nonnum
    if nonnum:
        log(f"  non-numeric strings in features (become NaN): { {c: v['n'] for c, v in nonnum.items()} }")
    fin = np.isfinite(X.to_numpy())
    bad = ~fin.all(1)
    R["rows_with_nan_or_inf"] = int(bad.sum())
    R["nan_inf_by_column"] = {c: int((~fin[:, j]).sum()) for j, c in enumerate(feats) if (~fin[:, j]).any()}
    R["nan_inf_rows_by_class"] = {str(k): int(v) for k, v in pd.Series(bad).groupby(lab.values, dropna=False).sum().items() if v}
    log(f"  rows with NaN/inf in features: {R['rows_with_nan_or_inf']:,} {R['nan_inf_by_column']}")
    if R["nan_inf_rows_by_class"]:
        log(f"    by class: {R['nan_inf_rows_by_class']}")
    valid = ~bad & lab.notna().to_numpy()
    Xv = X.to_numpy()[valid]
    const = [c for j, c in enumerate(feats) if len(Xv) and np.nanmax(Xv[:, j]) == np.nanmin(Xv[:, j])]
    R["constant_feature_columns"] = const
    R["n_features_before_onehot"] = len(feats)
    R["n_features_nonconstant"] = len(feats) - len(const)
    log(f"  numeric feature candidates {len(feats)}, constant on valid rows {len(const)} -> {len(feats) - len(const)}"
        + (f" (+ one-hot of {sp['cat']})" if sp["cat"] else ""))
    log(f"    constant: {const}")
    if unnamed:
        log(f"  index-like columns auto-dropped: {unnamed}")
    if ds == "cic2017" and {"Fwd Header Length", "Fwd Header Length.1"} <= set(df.columns):
        eq = float((df["Fwd Header Length"] == df["Fwd Header Length.1"]).mean())
        R["fwd_header_length_dup_equal_share"] = eq
        log(f"  'Fwd Header Length.1' equals 'Fwd Header Length' in {eq:.4%} of rows")

    # ---------------- time and group keys
    group = None
    if ds == "insdn":
        group = df["_file"].map(lambda i: "OVS" if "ovs" in F["files"][i]["file"].lower()
                                else ("META" if "meta" in F["files"][i]["file"].lower() else "NORMAL"))
        R["class_by_capture_group"] = pd.crosstab(lab, group).to_dict(orient="index")
        log(f"  class x capture group: {R['class_by_capture_group']}")
    if sp.get("time") in df.columns:
        R["time"], _ = time_report(df, C.time_formats(sp, ds), sp["time"], lab, group, log)
    elif sp.get("generic"):
        tcols = [c for c in sp["ident"] if set(C.name_tokens(c)) & {"time", "timestamp", "date", "datetime"}]
        R["time_candidates"] = {}
        for c in tcols:
            log(f"  candidate time column {c!r}:")
            R["time_candidates"][c], _ = time_report(df, C.time_formats(sp, ds), c, lab, None, log)
        addr = [c for c in sp["ident"] if set(C.name_tokens(c)) & {"ip", "ipv4", "addr", "address", "mac", "src", "dst"}]
        R["address_candidates"] = addr
        log(f"  candidate address columns (for host pairs): {addr}")
    if sp.get("src") and sp.get("dst") and {sp["src"], sp["dst"]} <= set(df.columns):
        R["host_pairs"] = pair_stats(df, sp, lab)
        log(f"  host pairs: {R['host_pairs']['n_host_pairs']:,}")
        for k, v in R["host_pairs"]["per_class"].items():
            log(f"    {k}: {v}")
    if ds == "cic2017":
        day = df["_file"].map(lambda i: C.cic_day_index(F["files"][i]["file"]))
        R["class_by_day"] = pd.crosstab(lab.fillna("(dropped)"), day).to_dict(orient='index')
        R["raw_label_by_day"] = pd.crosstab(df[label_col].astype(str).str.strip(), day).to_dict(orient='index')
        log(f"  class x day (0=Mon ... 7=Fri DDoS): {R['class_by_day']}")
    if ds == "lan" and "topology" in df.columns:
        R["class_by_topology"] = pd.crosstab(lab, df["topology"]).to_dict(orient='index')
        log(f"  class x topology: {R['class_by_topology']}")
    if ds == "sdnddos":
        if "switch" in df.columns:
            sw = pd.to_numeric(df["switch"], errors="coerce")
            R["class_by_switch"] = pd.crosstab(lab, sw).to_dict(orient='index')
            log(f"  switches: {sorted(sw.dropna().unique().tolist())}; class x switch group (1-6 / 7-12): "
                f"{pd.crosstab(lab, np.where(sw > 6, 'sw7-12', 'sw1-6')).to_dict(orient='index')}")
        R["physical_checks"] = sdn_physical(df)
        log(f"  physical checks: {R['physical_checks']}")
    if sp.get("generic"):
        R["label_by_file"] = pd.crosstab(lab, df["_file"].map(lambda i: F["files"][i]["file"])).to_dict(orient='index')
        log(f"  label x file: {R['label_by_file']}")
        log("  first rows:")
        for f in F["files"]:
            log(f"    {f['file']} columns: {f['columns']}")
        R["head"] = df.head(5).astype(str).to_dict(orient="records")
        for r in R["head"][:3]:
            log(f"    {r}")
    R["text_files"] = text_files(cfg, ds)
    for name, lines in R["text_files"].items():
        log(f"  --- {name} (first {len(lines)} lines) ---")
        for line in lines:
            log(f"    | {line}")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None, help="comma-separated dataset keys")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = C.out_dir(cfg, "01_profile")
    log = C.Log(out / ("01_profile.log" if not a.only else f"01_profile_{a.only.replace(',', '_')}.log"))
    todo = a.only.split(",") if a.only else C.enabled(cfg)
    for ds in todo:
        R = profile(cfg, ds, log)
        R["meta"] = C.run_meta("01_profile.py", cfg, log)
        C.write_json(out / f"{ds}.json", R)
    log(f"\nDone in {log.elapsed()} s. Share outputs/01_profile/01_profile.log (and the JSON files if asked).")


if __name__ == "__main__":
    main()
