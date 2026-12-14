"""02 - Preprocess: the cleaning pipeline on the FULL tables (no caps), before any split.

Steps per dataset
  1. read every file; strip column names; map labels (CIC: drop Heartbleed/Infiltration)
  2. separate identifiers, group keys and categorical columns; one-hot the categoricals
  3. drop rows with NaN/inf in any feature (non-numeric strings are counted, not silently lost)
  4. parse timestamps with every known format (InSDN has two) and build one global capture order
  5. exact dedup on the feature vector (128-bit row hash, at float32 and float64; config picks which applies):
     vectors that occur with more than one label are removed entirely (conflicts, counted separately);
     of the remaining copies the earliest in capture order is kept
  6. record, for every kept vector, how many copies it had and across how many host pairs / capture
     groups / dates / days / topologies / switch groups they were spread (exact duplicates across sessions)
  7. drop columns that are constant on the kept rows
No statistic is fitted here (no scaling, log transform or selection): those are fitted on training data later.

Outputs (cache_dir/clean/<ds>/):
  X.npy           float32 [n_kept, n_features], rows in capture order (row i = order i)
  meta.parquet    one row per kept flow: y, label, order keys, group keys, duplicate-spread stats
  columns.json    features, dropped constants, identifiers, categories, classes
  host_pairs.parquet  code -> "addrA|addrB" (datasets with addresses)
  raw.parquet     every file row with identifiers and flags (for P1 and identifier probes; optional)
and outputs/02_preprocess/<ds>.json + manifest.json + 02_preprocess.log

Usage:  python 02_preprocess.py [--config config.toml] [--only insdn,lan]
"""
import argparse
import json

import numpy as np
import pandas as pd

import common as C


def resolve_spec(cfg, ds, log):
    """Dataset spec. For a generic dataset (SDNFlow) the label and identifier columns not set in config.toml
    are detected from a sample of every file (same rules as 01_profile) and recorded as provisional."""
    sp = C.spec(cfg, ds)
    if not sp.get("generic"):
        return sp, None
    heads = [C.read_csv(p, sp["encoding"], nrows=200_000)[0] for p in C.files(cfg, ds)]
    cols = [c for c in heads[0].columns]
    label, cands = C.resolve_label(cols, sp)
    sp["label"] = label
    G = {"label_column": label, "label_candidates": cands,
         "label_source": "column" if label else "file name (Normal/Attack)", "auto_identifiers": {}}
    if sp.get("auto_identifiers"):
        fixed = set(sp["ident"]) | set(sp["drop"]) | set(sp["cat"]) | set(sp["keys"]) | {label}
        for h in heads:
            cand = [c for c in h.columns if c not in fixed and not c.lower().startswith("unnamed")]
            G["auto_identifiers"].update(C.auto_identifier_columns(h, cand))
        sp["ident"] = list(sp["ident"]) + [c for c in G["auto_identifiers"] if c not in sp["ident"]]
    G["identifiers_used"] = sp["ident"]
    log(f"  generic dataset: label = {G['label_source']} {label!r}; identifiers excluded: {sp['ident']}")
    log("  (provisional until confirmed from 01_profile; set label / extra_identifiers in config.toml to fix them)")
    return sp, G


def read_dataset(cfg, ds, sp, log):
    paths = C.files(cfg, ds)
    if sp["cat"] and len(paths) > 1:
        raise SystemExit(f"{ds}: one-hot columns across several files are not supported")
    feat_cols, Xs, Ms, info = None, [], [], {"files": [], "non_numeric": {}, "auto_dropped_index_columns": []}
    for fi, p in enumerate(paths):
        df, enc = C.read_csv(p, sp["encoding"])
        log(f"  read {p.name}: {len(df):,} rows x {df.shape[1]} cols ({enc})")
        info["files"].append({"file": p.name, "rows": len(df), "cols": df.shape[1], "encoding": enc})
        miss = [c for c in [sp["label"]] + sp["ident"] + sp["keys"] + sp["cat"] if c is not None and c not in df.columns]
        if miss:
            raise SystemExit(f"{ds}/{p.name}: expected columns missing: {miss}. Check 01_profile and config.toml.")
        feats, unnamed = C.feature_candidates(df, sp)
        info["auto_dropped_index_columns"] = sorted(set(info["auto_dropped_index_columns"]) | set(unnamed))
        if feat_cols is None:
            feat_cols = feats
        elif set(feats) != set(feat_cols):
            raise SystemExit(f"{ds}: feature columns differ between files: {sorted(set(feats) ^ set(feat_cols))}")
        X, nonnum = C.to_numeric_frame(df, feat_cols)
        for c, v in nonnum.items():
            info["non_numeric"].setdefault(c, 0)
            info["non_numeric"][c] += v["n"]
        if sp["cat"]:
            cat = df[sp["cat"]].astype(str).apply(lambda s: s.str.strip())
            X = pd.concat([X, pd.get_dummies(cat, prefix=sp["cat"], prefix_sep="=", dtype=np.float64)], axis=1)
        bad = ~np.isfinite(X.to_numpy()).all(1)
        h64 = C.hash_rows(X)
        X32 = X.astype(np.float32)
        bad |= ~np.isfinite(X32.to_numpy()).all(1)        # values beyond float32 range
        h32 = C.hash_rows(X32)
        if sp["label"] is not None:
            lab_raw = df[sp["label"]].astype(str).str.strip().where(df[sp["label"]].notna())
            lab = C.map_labels(ds, df[sp["label"]], sp.get("label_map"))
        else:                                   # generic dataset without a label column: one class per file
            lab_raw = pd.Series(p.name, index=df.index)
            lab = pd.Series(C.label_from_file(p.name), index=df.index)
        M = pd.DataFrame({"label_raw": lab_raw.to_numpy(), "label": lab.to_numpy(),
                          "file": np.int16(fi), "row": np.arange(len(df), dtype=np.int64), "bad": bad,
                          "h64a": h64[0], "h64b": h64[1], "h32a": h32[0], "h32b": h32[1]})
        for c in sp["ident"]:
            M[f"id:{c}"] = df[c].astype(str).str.strip().to_numpy()
        for c in sp["keys"]:
            M[c] = df[c].astype(str).str.strip().to_numpy()
        if sp.get("time"):
            t, fmt = C.parse_time(df[sp["time"]], C.time_formats(sp, ds))
            M["t"] = C.to_seconds(t)
            M["t_fmt"] = fmt
            M["date"] = t.dt.strftime("%Y-%m-%d").to_numpy()
        if ds == "insdn":
            low = p.name.lower()
            M["capture_group"] = "OVS" if "ovs" in low else ("META" if "meta" in low else "NORMAL")
        if ds == "cic2017":
            M["day"] = np.int8(C.cic_day_index(p.name))
        if sp.get("generic"):
            M["capture_group"] = p.stem          # each released file treated as its own capture
        Xs.append(X32)
        Ms.append(M)
        del df, X
    X = pd.concat(Xs, ignore_index=True)
    M = pd.concat(Ms, ignore_index=True)
    if ds == "sdnddos":
        sw = pd.to_numeric(M["id:switch"], errors="coerce")
        M["switch"] = sw.astype("Int16")
        M["switch_group"] = np.where(sw > 6, "sw7-12", "sw1-6")
    pairs = None
    if sp.get("src"):
        M["host_pair"], pairs = C.host_pair_codes(M[f"id:{sp['src']}"], M[f"id:{sp['dst']}"])
    return X, M, pairs, info


def dedup(ha, hb, ycode, vidx):
    """Exact dedup among valid rows. Returns vector ids, conflict mask (both over vidx) and counts."""
    vid = C.vector_ids(ha[vidx], hb[vidx])
    nl = pd.Series(ycode[vidx]).groupby(vid).nunique().to_numpy()
    conf = nl[vid] > 1
    return vid, conf, {"conflicting_rows": int(conf.sum()), "conflicting_vectors": int((nl > 1).sum()),
                       "kept": int((nl == 1).sum())}


SPREAD_KEYS = ["host_pair", "capture_group", "date", "day", "topology", "switch_group"]


def build(cfg, ds, log):
    sp, G = resolve_spec(cfg, ds, log)
    pc = cfg["preprocess"]
    X, M, pairs, info = read_dataset(cfg, ds, sp, log)
    n = len(M)
    R = {"dataset": sp["name"], "input": info, "counts": {}}
    if G:
        R["generic_resolution"] = dict(G, provisional=True)

    # ---- labels and validity
    lab = M["label"]
    classes = C.order_classes(lab.dropna(), sp)
    extra = [c for c in classes if sp["classes"] and c not in sp["classes"]]
    if extra:
        log(f"  WARNING labels not in the class list, appended: {extra}")
    log(f"  classes: {classes}")
    if not sp.get("benign"):
        sp["benign"] = classes[0] if classes and classes[0].lower() in C.BENIGN_WORDS else None
    cid = {c: i for i, c in enumerate(classes)}
    ycode = lab.map(cid).fillna(-1).astype(np.int16).to_numpy()
    no_class = lab.isna().to_numpy()
    valid = ~M["bad"].to_numpy() & ~no_class
    R["classes"] = classes
    R["counts"].update(file_rows=n, rows_dropped_class=int(no_class.sum()),
                       dropped_class_labels={str(k): int(v) for k, v in M.loc[no_class, "label_raw"].value_counts(dropna=False).items()},
                       rows_nan_inf=int((M["bad"].to_numpy() & ~no_class).sum()), valid_rows=int(valid.sum()))
    if info["non_numeric"]:
        log(f"  non-numeric strings turned NaN (rows then dropped): {info['non_numeric']}")

    # ---- capture order
    row, fil = M["row"].to_numpy(), M["file"].to_numpy()
    if "t" in M:
        tv = M["t"].to_numpy()
        unparsed = int((np.isnan(tv) & valid).sum())
        R["time"] = {"unparsed_valid_rows": unparsed,
                     "rows_per_format": {f: int((M["t_fmt"].to_numpy() == k).sum()) for k, f in enumerate(C.time_formats(sp, ds))},
                     "unparsed_examples": M.loc[np.isnan(tv) & valid, f"id:{sp['time']}"].unique()[:10].tolist()}
        log(f"  timestamps: {R['time']['rows_per_format']}; unparsed valid rows {unparsed}")
        if unparsed > pc["max_unparsed_time_share"] * valid.sum():
            raise SystemExit(f"{ds}: {unparsed} valid rows have an unparsed timestamp, e.g. {R['time']['unparsed_examples']}. "
                             "Add the format to common.TIME_FORMATS or time_formats in config.toml.")
        primary = np.where(np.isnan(tv), np.inf, tv)
        R["order_definition"] = "timestamp (s), then file, then row"
    elif ds == "cic2017":
        primary = M["day"].to_numpy().astype(np.float64)
        R["order_definition"] = "capture day (file), then row within the file"
    else:
        primary = np.zeros(n)
        R["order_definition"] = "file, then row (no timestamp used)"
    perm = np.lexsort((row, fil, primary))
    rank = np.empty(n, np.int64)
    rank[perm] = np.arange(n)

    # ---- exact dedup at both precisions
    vidx = np.where(valid)[0]
    out = {}
    for prec, (a, b) in {"float64": ("h64a", "h64b"), "float32": ("h32a", "h32b")}.items():
        out[prec] = dedup(M[a].to_numpy(), M[b].to_numpy(), ycode, vidx)
        log(f"  dedup @ {prec}: {out[prec][2]}")
    prec = pc["dedup_precision"]
    vid, conf, st = out[prec]
    nv = int(valid.sum())
    redundant = nv - st["conflicting_rows"] - st["kept"]
    R["counts"].update(dedup_precision=prec, conflicting_rows=st["conflicting_rows"],
                       conflicting_vectors=st["conflicting_vectors"], redundant_copies_removed=redundant, kept=st["kept"])
    R["counts"]["both_precisions"] = {p: o[2] for p, o in out.items()}
    R["counts"]["float32_extra_collisions"] = out["float64"][2]["kept"] - out["float32"][2]["kept"]
    # One definition, used everywhere: duplicate share = redundant copies / valid rows; conflicts separately.
    R["counts"]["duplicate_share"] = redundant / nv if nv else None
    R["counts"]["conflict_share"] = st["conflicting_rows"] / nv if nv else None
    R["counts"]["legacy_v11_paper_share"] = 1 - st["kept"] / nv if nv else None            # (conflicts+copies)/valid
    R["counts"]["legacy_v1_kit_share"] = 1 - st["kept"] / (nv - st["conflicting_rows"]) if nv > st["conflicting_rows"] else None
    if st["kept"] == 0:
        raise SystemExit(f"{ds}: no rows left after removing conflicting vectors ({st}). Check the label and "
                         "identifier columns chosen for this dataset (01_profile.log).")
    R["definitions"] = {
        "duplicate_share": "redundant exact copies removed / valid rows (conflicting rows excluded from the numerator)",
        "conflict_share": "rows whose feature vector occurs with more than one label / valid rows (all removed)",
        "legacy_v11_paper_share": "1 - kept/valid (what v11 Table XVI reported)",
        "legacy_v1_kit_share": "1 - kept/(valid - conflicting) (what the v1 audit kit reported)"}

    # ---- reference check (at the precision the v1 kit used)
    ref = C.REF_COUNTS.get(ds)
    if ref:
        rp = out[ref["precision"]][2]
        got = {"file_rows": n, "valid_rows": nv, "conflicting_rows": rp["conflicting_rows"], "kept": rp["kept"]}
        R["reference_check"] = {"precision": ref["precision"]}
        for k, v in got.items():
            if ref.get(k) is None:
                R["reference_check"][k] = {"got": v, "expected": None, "status": "no reference"}
            else:
                R["reference_check"][k] = {"got": v, "expected": ref[k], "status": "PASS" if v == ref[k] else "DIFF"}
            log(f"  v1 reference {k:17s} @ {ref['precision']}: got {v:>10,}  expected "
                f"{ref[k] if ref.get(k) is not None else '-':>10}  {R['reference_check'][k]['status']}")

    # ---- keep the earliest copy; spread of the copies across groups
    keep_rows = ~conf
    sub = pd.DataFrame({"pos": vidx[keep_rows], "vid": vid[keep_rows], "rank": rank[vidx[keep_rows]]})
    for k in SPREAD_KEYS:
        if k in M:
            sub[k] = M[k].to_numpy()[sub["pos"].to_numpy()]
    if "t" in M:
        sub["t"] = M["t"].to_numpy()[sub["pos"].to_numpy()]
    sub = sub.sort_values("rank", kind="stable")
    g = sub.groupby("vid", sort=False)
    agg = pd.DataFrame({"dup_mult": g.size()})
    for k in SPREAD_KEYS:
        if k in sub:
            agg[f"dup_n_{k}"] = g[k].nunique()
    if "t" in sub:
        agg["dup_t_first"], agg["dup_t_last"] = g["t"].min(), g["t"].max()
    first = sub.drop_duplicates("vid", keep="first")
    kept_pos = first["pos"].to_numpy()                 # already in capture order
    kv = first["vid"].to_numpy()
    assert len(kept_pos) == st["kept"]

    # ---- meta for kept rows
    keepcols = ["label", "file", "row"] + [c for c in ["t", "t_fmt", "date", "capture_group", "day", "topology",
                                                     "switch", "switch_group", "host_pair"] if c in M]
    meta = M.iloc[kept_pos][keepcols].reset_index(drop=True)
    meta.insert(0, "y", ycode[kept_pos])
    meta.insert(1, "order", np.arange(len(kept_pos), dtype=np.int64))
    meta["global_rank"] = rank[kept_pos]
    meta = pd.concat([meta, agg.loc[kv].reset_index(drop=True)], axis=1)
    for c in ["label", "capture_group", "date", "topology", "switch_group"]:
        if c in meta:
            meta[c] = meta[c].astype("category")

    # ---- features: drop constants on kept rows
    Xk = X.iloc[kept_pos].to_numpy(dtype=np.float32)
    const = (Xk.max(0) == Xk.min(0))
    feats = [c for c, z in zip(X.columns, const) if not z]
    Xk = np.ascontiguousarray(Xk[:, ~const])
    log(f"  features: {X.shape[1]} candidates, {int(const.sum())} constant -> {len(feats)}")

    # ---- summaries
    vc = lambda s: {str(k): int(v) for k, v in s.items()}
    yv = pd.Series(lab.to_numpy())
    R["class_counts"] = {
        "file": vc(lab.value_counts(dropna=False)),
        "valid": vc(yv[valid].value_counts()),
        "conflicting": vc(yv.iloc[vidx[conf]].value_counts()),
        "kept": vc(meta["label"].value_counts()),
    }
    cc = R["class_counts"]
    R["class_counts"]["duplicate_share"] = {   # same definition as the dataset-level share
        c: (cc["valid"].get(c, 0) - cc["conflicting"].get(c, 0) - cc["kept"].get(c, 0)) / max(1, cc["valid"].get(c, 0))
        for c in classes}
    sp_out = {}
    for k in SPREAD_KEYS:
        col = f"dup_n_{k}"
        if col in meta:
            multi = meta[col] > 1
            sp_out[k] = {"kept_vectors_with_copies_in_more_than_one": int(multi.sum()),
                         "rows_behind_them": int(meta.loc[multi, "dup_mult"].sum()),
                         "by_class": vc(meta.loc[multi, "label"].value_counts())}
    R["duplicates_across_groups"] = sp_out
    R["multiplicity"] = {"max": int(meta["dup_mult"].max()), "kept_vectors_with_copies": int((meta["dup_mult"] > 1).sum()),
                         "by_class_mean": {str(k): float(v) for k, v in meta.groupby("label", observed=True)["dup_mult"].mean().items()}}
    groups = {}
    for k in ["capture_group", "date", "day", "topology", "switch_group"]:
        if k in meta:
            groups[k] = pd.crosstab(meta["label"], meta[k]).to_dict(orient="index")
    if "host_pair" in meta:
        hp = {}
        for c, gg in meta.groupby("label", observed=True):
            v = gg["host_pair"].value_counts()
            hp[str(c)] = {"flows": int(len(gg)), "host_pairs": int(len(v)), "top_pair_share": float(v.iloc[0] / len(gg)),
                          "effective_pairs": round(C.eff_n(v.values), 2)}
        groups["host_pairs_per_class"] = hp
        groups["n_host_pairs"] = int(meta["host_pair"].nunique())
    R["groups_kept"] = groups
    R["features"] = {"n": len(feats), "constant_dropped": [c for c, z in zip(X.columns, const) if z]}

    # ---- write
    d = C.cache_dir(cfg, "clean", ds)
    np.save(d / "X.npy", Xk)
    meta.to_parquet(d / "meta.parquet", index=False)
    cols = {"features": feats, "constant_dropped": R["features"]["constant_dropped"], "all_candidates": list(X.columns),
            "identifiers": sp["ident"], "label_column": sp["label"], "categorical": sp["cat"], "group_keys": sp["keys"], "classes": classes,
            "class_index": cid, "benign": sp["benign"], "dataset_config_hash": C.dataset_config_hash(cfg, ds), "dedup_precision": prec, "order_definition": R["order_definition"]}
    (d / "columns.json").write_text(json.dumps(cols, indent=1), encoding="utf-8")
    if pairs is not None:
        pd.DataFrame({"code": np.arange(len(pairs)), "pair": np.asarray(pairs, dtype=str)}).to_parquet(d / "host_pairs.parquet", index=False)
    if pc.get("save_raw_table", True):
        flags = np.full(n, -1, np.int64)
        flags[vidx] = vid
        cf = np.zeros(n, bool)
        cf[vidx[conf]] = True
        kp = np.zeros(n, bool)
        kp[kept_pos] = True
        Xr = X.reset_index(drop=True)
        if set(Xr.columns) & set(M.columns):
            Xr.columns = [f"f:{c}" for c in Xr.columns]
        raw = pd.concat([M.drop(columns=["h64a", "h64b", "h32a", "h32b"]).reset_index(drop=True), Xr], axis=1)
        raw["valid"], raw["conflict"], raw["kept"], raw["vector_id"], raw["global_rank"] = valid, cf, kp, flags, rank
        raw.to_parquet(d / "raw.parquet", index=False)
        del raw
    R["outputs"] = {"dir": str(d), "X_shape": list(Xk.shape), "X_sha256": C.sha256_file(d / "X.npy"),
                    "meta_sha256": C.sha256_file(d / "meta.parquet")}
    c = R["counts"]
    log(f"  {n:,} rows -> valid {c['valid_rows']:,} -> conflicts {c['conflicting_rows']:,} -> kept {c['kept']:,} | "
        f"dup share {c['duplicate_share']:.4f} (legacy v11 {c['legacy_v11_paper_share']:.4f}) | X {Xk.shape}")
    log(f"  kept per class: {R['class_counts']['kept']}")
    for k, v in sp_out.items():
        log(f"  exact copies spread over >1 {k}: {v['kept_vectors_with_copies_in_more_than_one']:,} vectors "
            f"({v['rows_behind_them']:,} rows) {v['by_class']}")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = C.out_dir(cfg, "02_preprocess")
    log = C.Log(out / ("02_preprocess.log" if not a.only else f"02_preprocess_{a.only.replace(',', '_')}.log"))
    log(f"cache_dir = {cfg['paths']['cache_dir']}")
    todo = a.only.split(",") if a.only else C.enabled(cfg)
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {"datasets": {}}
    for ds in todo:
        sp = C.spec(cfg, ds)
        log(f"\n==================== {sp['name']} ({ds})")
        if not all(p.exists() for p in C.files(cfg, ds)):
            log("  skipped: file(s) missing")
            continue
        R = build(cfg, ds, log)
        R["meta"] = C.run_meta("02_preprocess.py", cfg, log)
        C.write_json(out / f"{ds}.json", R)
        manifest["datasets"][ds] = {"counts": R["counts"], "classes": R["classes"], "n_features": R["features"]["n"],
                                    "reference_check": R.get("reference_check"), "outputs": R["outputs"],
                                    "order_definition": R["order_definition"], "utc": R["meta"]["utc"]}
        manifest["config_sha256"] = cfg["_config_sha256"]
        C.write_json(man_path, manifest)
    log("\nSummary")
    log(f"{'dataset':10s} {'file rows':>11s} {'valid':>11s} {'conflict':>9s} {'kept':>11s} {'dup share':>9s} {'feat':>5s}  v1 check")
    for ds, m in manifest["datasets"].items():
        c = m["counts"]
        chk = ",".join(f"{k}:{v['status']}" for k, v in (m.get("reference_check") or {}).items() if isinstance(v, dict))
        log(f"{ds:10s} {c['file_rows']:>11,} {c['valid_rows']:>11,} {c['conflicting_rows']:>9,} {c['kept']:>11,} "
            f"{c['duplicate_share']:>9.4f} {m['n_features']:>5d}  {chk}")
    log(f"\nDone in {log.elapsed()} s.")


if __name__ == "__main__":
    main()
