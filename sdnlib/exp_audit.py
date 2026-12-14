"""Stage audit: single-column probes (identifiers and behavioural features) and the identifier/duplicate
inflation ladder with the random forest.

P1 = raw table (duplicates kept) with identifiers, random 60/10/30. Identifier columns are encoded as integers
(addresses, flow IDs and categorical keys by code, ports numerically, timestamps as seconds)."""
from __future__ import annotations

import gc
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.tree import DecisionTreeClassifier

from . import data as Dm
from .metrics import report
from .models import make_sk
from .runner import Unit

HOST_AGG = "host_aggregate_features"


def raw_path(ctx, ds):
    return ctx.cache / "clean" / ds / "raw.parquet"


def raw_columns(ctx, ds, wanted):
    """Resolve wanted column names against the raw table (features may carry an 'f:' prefix)."""
    names = set(pq.read_schema(raw_path(ctx, ds)).names)
    out = []
    for c in wanted:
        c2 = c if c in names else (f"f:{c}" if f"f:{c}" in names else None)
        if c2 and c2 not in out:
            out.append(c2)
    return out


def load_raw(ctx, ds, kept_only, columns=None):
    """Read only the needed columns of the raw table (valid rows, or kept rows aligned with X), in capture order.
    Arrow memory is handed back to the OS right after the conversion."""
    D = ctx.data(ds)
    flt = [("kept", "==", True)] if kept_only else [("valid", "==", True)]
    cols = None if columns is None else raw_columns(ctx, ds, list(columns) + ["global_rank"])
    t = pq.read_table(raw_path(ctx, ds), columns=cols, filters=flt)
    df = t.to_pandas()
    del t
    pa.default_memory_pool().release_unused()
    df = df.sort_values("global_rank", kind="stable").reset_index(drop=True)
    if kept_only:
        df = df.iloc[D.sel].reset_index(drop=True)
    elif ctx.quick and len(df) > 2 * ctx.E["quick_rows"]:
        df = df.iloc[np.linspace(0, len(df) - 1, 2 * ctx.E["quick_rows"]).astype(int)].reset_index(drop=True)
    return df


def feat_col(df, c):
    return c if c in df.columns else f"f:{c}"


def ident_columns(D):
    return [f"id:{c}" for c in D.cols["identifiers"]] + list(D.cols.get("group_keys", []))


def encode(df, col):
    if col == "id:Timestamp" and "t" in df:
        return df["t"].fillna(-1).to_numpy(np.float64)
    s = df[col]
    v = pd.to_numeric(s, errors="coerce")
    if v.notna().mean() > 0.99:
        return v.fillna(-1).to_numpy(np.float64)
    return pd.factorize(s.astype(str))[0].astype(np.float64)


def ylabels(D, df):
    return df["label"].astype(str).map(D.cols["class_index"]).to_numpy().astype(np.int64)


def time_parts(y):
    part = np.full(len(y), -1, np.int8)
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        n = len(ii)
        part[ii[: int(.6 * n)]], part[ii[int(.6 * n): int(.7 * n)]], part[ii[int(.7 * n):]] = 0, 1, 2
    return part


def unit_probes(ctx, ds):
    D = ctx.data(ds)
    ms = ctx.E["min_support"]
    R = {"dataset": ds, "model": "decision tree, max_depth=12, one column", "splits": {}}
    agg = set(ctx.cfg["datasets"][ds].get(HOST_AGG, []))
    for split in ["P1_random_raw", "P3_time_dedup"]:
        if split.startswith("P3") and ds not in Dm.HAS_TIME:
            continue
        df = load_raw(ctx, ds, kept_only=split.startswith("P3"),
                      columns=ident_columns(D) + list(D.cols["all_candidates"]) + ["label", "t"])
        y = ylabels(D, df)
        if split.startswith("P1"):
            perm = np.random.RandomState(0).permutation(len(y))
            tr, te = perm[: int(.6 * len(y))], perm[int(.7 * len(y)):]
        else:
            p = time_parts(y)                                     # rows are in capture order
            tr, te = np.where(p == 0)[0], np.where(p == 2)[0]
        cols = [(c, "identifier") for c in ident_columns(D)] + \
               [(c, "host aggregate" if c in agg else "behavioural") for c in D.cols["all_candidates"]]
        res = {}
        for c, kind in cols:
            cc = c if c in df.columns else feat_col(df, c)
            if cc not in df.columns:
                continue
            x = encode(df, cc) if kind == "identifier" else df[cc].to_numpy(np.float64)
            m = DecisionTreeClassifier(max_depth=12, random_state=0).fit(x[tr, None], y[tr])
            r = report(y[te], m.predict(x[te, None]), D.K, np.unique(y[tr]), ms, D.classes, D.benign)
            res[c] = {"kind": kind, "accuracy": r["accuracy_seen"], "macro_f1_seen": r["macro_f1_seen"],
                      "macro_f1_supported": r["macro_f1_supported"]}
        best_beh = max((v["macro_f1_seen"] or 0, k) for k, v in res.items() if v["kind"] == "behavioural")
        R["splits"][split] = {"n_train": int(len(tr)), "n_test": int(len(te)), "columns": res,
                              "best_behavioural": {"column": best_beh[1], "macro_f1_seen": best_beh[0]}}
        if split.startswith("P1"):
            for k in D.cols.get("group_keys", []):
                if k in df.columns:
                    R.setdefault("key_by_class", {})[k] = pd.crosstab(df[k].astype(str), df["label"].astype(str)).to_dict(orient="index")
    return R


def audit_arrays(ctx, ds):
    """Encoded matrices for the ladder, built once per dataset and memory-mapped afterwards:
    P1 (raw valid rows: features, identifier codes, labels) and identifier codes of the kept rows."""
    d = ctx.cache / "audit" / ("quick" if ctx.quick else "full") / ds
    if not (d / "done.json").exists():
        D = ctx.data(ds)
        d.mkdir(parents=True, exist_ok=True)
        idc = ident_columns(D)
        df = load_raw(ctx, ds, kept_only=False, columns=list(D.features) + idc + ["label", "t"])
        X = np.empty((len(df), len(D.features)), np.float32)
        for j, c in enumerate(D.features):
            X[:, j] = df[feat_col(df, c)].to_numpy(np.float32)
        np.save(d / "p1_X.npy", X)
        del X
        icols = [c for c in idc if c in df.columns]
        np.save(d / "p1_I.npy", np.stack([encode(df, c) for c in icols], 1).astype(np.float32))
        np.save(d / "p1_y.npy", ylabels(D, df))
        del df
        gc.collect()
        dk = load_raw(ctx, ds, kept_only=True, columns=idc + ["label", "t"])
        np.save(d / "kept_I.npy", np.stack([encode(dk, c) for c in icols], 1).astype(np.float32))
        del dk
        gc.collect()
        (d / "done.json").write_text(json.dumps({"identifiers": icols}), encoding="utf-8")
    meta = json.loads((d / "done.json").read_text(encoding="utf-8"))
    load = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")
    return {"p1_X": load("p1_X"), "p1_I": load("p1_I"), "p1_y": np.asarray(load("p1_y")),
            "kept_I": load("kept_I"), "identifiers": meta["identifiers"]}


def unit_arrays(ctx, ds):
    """Build the ladder matrices in a unit of their own (the memory peak of reading the raw table is not added
    to a random-forest fit in the same worker)."""
    A = audit_arrays(ctx, ds)
    return {"dataset": ds, "p1_rows": int(A["p1_X"].shape[0]), "kept_rows": int(A["kept_I"].shape[0]),
            "identifiers": A["identifiers"]}


def _mem(tag):
    """Print this process's memory use (relayed to the console and run_all.log)."""
    try:
        import sys
        import psutil
        vm = psutil.virtual_memory()
        print(f"[mem] {tag}: worker {psutil.Process().memory_info().rss / 2**30:.2f} GB, system free "
              f"{vm.available / 2**30:.2f} GB, torch loaded={'torch' in sys.modules}", flush=True)
    except Exception:
        pass


class _Info:
    """Class names / features from columns.json, without loading the dataset."""

    def __init__(self, ctx, ds):
        c = json.loads((ctx.cache / "clean" / ds / "columns.json").read_text(encoding="utf-8"))
        self.cols, self.classes, self.features = c, c["classes"], c["features"]
        self.K = len(self.classes)
        self.benign = self.classes.index(c["benign"]) if c.get("benign") in self.classes else 0


def unit_ladder(ctx, ds, variant, seed):
    """RF with identifiers / duplicates / host aggregates switched in or out.
    The forest is fitted on the raw feature values (trees are invariant to the monotone signed-log / z-score
    transform), which avoids holding transformed copies of multi-million-row tables in memory."""
    p1 = variant in ("P1_ident", "P1_noident")
    D = _Info(ctx, ds) if (p1 and not ctx.quick) else ctx.data(ds)      # P1 never needs the cleaned table
    hp, hp_src = ctx.tuned(ds, "rf")
    agg = list(ctx.cfg["datasets"][ds].get(HOST_AGG, []))
    tag = f"{ds} {variant} s{seed}"
    _mem(f"{tag} start")
    A = audit_arrays(ctx, ds)
    if p1:
        X, I, y = A["p1_X"], A["p1_I"], A["p1_y"]
        perm = np.random.RandomState(seed).permutation(len(y))
        tr, te = np.sort(perm[: int(.6 * len(y))]), np.sort(perm[int(.7 * len(y)):])
        info = {"rows": "raw valid rows, duplicates kept", "n_train": int(len(tr)), "n_test": int(len(te))}
    else:
        proto = {"P2_ident": "P2", "P3_ident": "P3", "P2_noagg": "P2", "P5_noagg": "P5"}[variant]
        tr, _, te, info = ctx.split(ds, proto, seed)
        y, X, I = D.y, D.X, A["kept_I"]
    names = list(D.features)
    keep = None
    if variant.endswith("_noagg"):
        keep = [i for i, c in enumerate(names) if c not in agg]
        names = [names[i] for i in keep]
    use_id = variant.endswith("_ident")
    if use_id:
        names += A["identifiers"]

    def matrix(idx):
        M = np.asarray(X[idx], np.float32)
        if keep is not None:
            M = M[:, keep]
        if use_id:
            M = np.hstack([M, np.asarray(I[idx], np.float32)])
        return np.ascontiguousarray(M)

    Xtr = matrix(tr)
    _mem(f"{tag} training matrix {Xtr.shape[0]:,} x {Xtr.shape[1]} built")
    m = make_sk("rf", hp, seed, ctx.E, ctx.n_jobs, len(tr)).fit(Xtr, y[tr])
    del Xtr
    gc.collect()
    nodes = [e.tree_.node_count for e in m.estimators_]
    _mem(f"{tag} forest fitted ({len(nodes)} trees, mean {np.mean(nodes):,.0f} nodes/tree, hp {hp})")
    pred = np.concatenate([m.predict(matrix(te[i:i + 250_000])) for i in range(0, len(te), 250_000)])
    rep = report(y[te], pred, D.K, np.unique(y[tr]), ctx.E["min_support"], D.classes, D.benign)
    imp = sorted(zip(m.feature_importances_.tolist(), names), reverse=True)[:15]
    return {"dataset": ds, "variant": variant, "seed": seed, "hp": hp, "hp_source": hp_src, "features": names,
            "input": "raw feature values (no transform)", "split": info, "metrics": rep,
            "forest": {"trees": len(nodes), "mean_nodes": float(np.mean(nodes)), "max_nodes": int(np.max(nodes))},
            "top_importances": [{"feature": n, "importance": v} for v, n in imp]}


def ladder_variants(ctx, ds):
    v = ["P1_ident", "P1_noident", "P2_ident"]          # every dataset has identifiers or a group key (LAN: topology)
    if ds in Dm.HAS_TIME:
        v += ["P3_ident"]
    if ctx.cfg["datasets"][ds].get(HOST_AGG):
        v += ["P2_noagg", "P5_noagg"]
    return v


def plan_audit(ctx, datasets):
    U = []
    for ds in datasets:
        n = ctx.n_rows(ds)
        U.append(Unit("audit", ds, "probes", 2 + n / 2e5, unit_probes, {"ds": ds}))
        U.append(Unit("audit", ds, "arrays", 1 + n / 5e5, unit_arrays, {"ds": ds}))
        for v in ladder_variants(ctx, ds):
            for s in ctx.seeds:
                U.append(Unit("audit", ds, f"ladder|{v}|s{s}", 2 + 0.1 * n / 1e5, unit_ladder,
                              {"ds": ds, "variant": v, "seed": s}))
    return U