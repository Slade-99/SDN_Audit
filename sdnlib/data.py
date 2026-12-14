"""Cleaned datasets (from 02_preprocess), evaluation protocols (splits) and the signed-log / z-score transform.

Every split is computed from the cleaned, deduplicated table and cached under cache_dir/splits[_quick]/.
Rows of X are in capture order, so row index = position in time (where the dataset has a time order)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

TOPOLOGIES = ["Linear", "Tree", "Star", "Mesh", "Subnets"]
# cluster used by the cluster bootstrap: host pair where addresses exist, else blocks of consecutive flows
CLUSTER = {"insdn": "host_pair", "aseados": "host_pair", "sdnflow": "host_pair",
           "cic2017": "block", "lan": "block", "sdnddos": "block"}
# keys that define "the same session" for the near-duplicate analysis
SESSION_KEYS = {"insdn": ["host_pair", "capture_group", "date"], "aseados": ["host_pair", "date"],
                "cic2017": ["day"], "lan": ["topology"], "sdnddos": ["host_pair", "switch_group"],
                "sdnflow": ["host_pair"]}
HAS_TIME = {"insdn", "aseados", "cic2017"}


def protocols(ds: str) -> list[str]:
    """All closed-set protocols the dataset's structure supports."""
    return {"insdn": ["P2", "P3", "P3g", "P4", "P5", "P3P5", "XCAP:OVS>META", "XCAP:META>OVS"],
            "lan": ["P2"] + [f"LOTO:{t}" for t in TOPOLOGIES],
            "aseados": ["P2", "P3", "P4", "P5", "P3P5"],
            "cic2017": ["P2", "P3", "P3g", "P4"],
            "sdnddos": ["P2", "SW:sw1-6>sw7-12", "SW:sw7-12>sw1-6"],
            "sdnflow": ["P2", "P5"]}[ds]


def strict_protocols(ds: str) -> list[str]:
    """The main strict protocol(s) of each dataset (neural models, open set, tuning)."""
    return {"insdn": ["P3"], "lan": [f"LOTO:{t}" for t in TOPOLOGIES], "aseados": ["P3"], "cic2017": ["P3"],
            "sdnddos": ["SW:sw1-6>sw7-12", "SW:sw7-12>sw1-6"], "sdnflow": ["P5"]}[ds]


def nn_protocols(ds: str) -> list[str]:
    extra = ["P5"] if ds in ("insdn", "aseados") else []
    return ["P2"] + strict_protocols(ds) + extra


def is_random(proto: str) -> bool:
    """Does the seed change the split itself?"""
    return proto in ("P2", "P5", "P3P5") or proto.startswith(("LOTO", "SW", "XCAP"))


# ----------------------------------------------------------------------------------------------
class Dataset:
    def __init__(self, cfg, ds: str, quick_rows: int | None = None):
        d = Path(cfg["paths"]["cache_dir"]) / "clean" / ds
        self.name, self.dir = ds, d
        self.cols = json.loads((d / "columns.json").read_text(encoding="utf-8"))
        X = np.load(d / "X.npy")
        meta = pd.read_parquet(d / "meta.parquet")
        y = meta["y"].to_numpy().astype(np.int64)
        sel = np.arange(len(y))
        if quick_rows and len(y) > quick_rows:         # stratified, evenly spaced in capture order
            parts = []
            for c in np.unique(y):
                ii = np.where(y == c)[0]
                m = min(len(ii), max(300, int(len(ii) * quick_rows / len(y))))
                parts.append(ii[np.linspace(0, len(ii) - 1, m).astype(int)])
            sel = np.unique(np.concatenate(parts))
        self.sel = sel                                    # positions in the full kept table
        self.X = X if len(sel) == len(y) else np.ascontiguousarray(X[sel])   # no second copy in full mode
        self.meta = meta.iloc[sel].reset_index(drop=True)
        self.y = y[sel]
        self.classes = self.cols["classes"]
        self.K = len(self.classes)
        self.features = self.cols["features"]
        b = self.cols.get("benign")
        self.benign = self.classes.index(b) if b in self.classes else 0
        self.n = len(self.y)

    def key(self, name):
        if name not in self.meta:
            return None
        v = self.meta[name]
        return v.astype(str).to_numpy() if isinstance(v.dtype, pd.CategoricalDtype) or v.dtype == object else v.to_numpy()

    def clusters(self, idx: np.ndarray, block: int) -> np.ndarray:
        """Cluster id of each flow in idx (host pair, or blocks of `block` consecutive flows in capture order)."""
        if CLUSTER[self.name] == "host_pair" and "host_pair" in self.meta:
            return self.meta["host_pair"].to_numpy()[idx].astype(np.int64)
        o = np.argsort(idx, kind="stable")
        out = np.empty(len(idx), np.int64)
        out[o] = np.arange(len(idx)) // block
        return out


# ----------------------------------------------------------------------------------------------
def _frac(ii, a=0.6, b=0.7):
    n = len(ii)
    return ii[: int(a * n)], ii[int(a * n): int(b * n)], ii[int(b * n):]


def _time_parts(D, by=None):
    """Per class (and group) chronological 60/10/30; returns part label per row (0 train, 1 val, 2 test)."""
    part = np.full(D.n, -1, np.int8)
    g = D.key(by) if by else np.zeros(D.n)
    for c in np.unique(D.y):
        for gv in np.unique(g[D.y == c]):
            ii = np.where((D.y == c) & (g == gv))[0]          # already in capture order
            a, b, t = _frac(ii)
            part[a], part[b], part[t] = 0, 1, 2
    return part


def _pair_parts(D, rng):
    """Host-pair-disjoint 60/10/30 (by flows), stratified by each pair's majority class.
    Every stratum with >= 2 pairs sends at least one pair to training and one to test."""
    hp = D.key("host_pair")
    df = pd.DataFrame({"p": hp, "y": D.y})
    cnt = df.groupby(["p", "y"]).size().reset_index(name="n").sort_values(["p", "n"], ascending=[True, False])
    maj = cnt.drop_duplicates("p").set_index("p")["y"]
    size = df.groupby("p").size()
    part_of = {}
    for c in np.unique(maj.values):
        P = maj.index[maj.values == c].to_numpy()
        P = P[rng.permutation(len(P))]
        w = size.loc[P].to_numpy().astype(float)
        start = (np.cumsum(w) - w) / w.sum()
        prt = np.where(start < 0.6, 0, np.where(start < 0.7, 1, 2))
        if len(P) >= 2 and not (prt == 2).any():
            prt[-1] = 2
        for p, q in zip(P, prt):
            part_of[p] = q
    return np.array([part_of[p] for p in hp], np.int8)


def _env(D, train_mask, test_mask, rng, val_frac=0.125):
    pool = np.where(train_mask)[0]
    pool = pool[rng.permutation(len(pool))]
    k = int(len(pool) * val_frac)
    return np.sort(pool[k:]), np.sort(pool[:k]), np.where(test_mask)[0]


def compute_split(D, proto: str, seed: int):
    rng = np.random.RandomState(seed)
    n, y = D.n, D.y
    if proto == "P2":
        tr, va, te = _frac(rng.permutation(n))
    elif proto in ("P3", "P3g"):
        by = None if proto == "P3" else ("capture_group" if D.name == "insdn" else "day")
        p = _time_parts(D, by)
        tr, va, te = (np.where(p == k)[0] for k in range(3))
    elif proto == "P4":
        tr, va, te = _frac(np.arange(n))
    elif proto == "P5":
        p = _pair_parts(D, rng)
        tr, va, te = (np.where(p == k)[0] for k in range(3))
    elif proto == "P3P5":
        t, g = _time_parts(D), _pair_parts(D, rng)
        tr = np.where((t == 0) & (g == 0))[0]
        va = np.where((t == 1) & (g != 2))[0]
        te = np.where((t == 2) & (g == 2))[0]
    elif proto.startswith("XCAP:"):
        a, b = proto[5:].split(">")
        env = D.key("capture_group")
        shared = [D.classes.index(c) for c in ["DoS", "DDoS", "Probe", "BFA"] if c in D.classes]
        nrm = np.where(y == D.benign)[0]
        n1, n2 = nrm[: len(nrm) // 2], nrm[len(nrm) // 2:]
        trm = np.zeros(n, bool); tem = np.zeros(n, bool)
        trm[(env == a) & np.isin(y, shared)] = True; trm[n1] = True
        tem[(env == b) & np.isin(y, shared)] = True; tem[n2] = True
        tr, va, te = _env(D, trm, tem, rng)
    elif proto.startswith("LOTO:"):
        topo = D.key("topology")
        tr, va, te = _env(D, topo != proto[5:], topo == proto[5:], rng)
    elif proto.startswith("SW:"):
        a, b = proto[3:].split(">")
        sw = D.key("switch_group")
        tr, va, te = _env(D, sw == a, sw == b, rng)
    else:
        raise ValueError(proto)
    tr, va, te = (np.sort(np.asarray(v, np.int64)) for v in (tr, va, te))
    fallback = False
    if len(va) < max(50, 0.005 * len(tr)) or len(np.intersect1d(np.unique(y[va]), np.unique(y[tr]))) < 2:
        perm = tr[rng.permutation(len(tr))]                 # validation too small: carve 10% of training
        k = max(1, len(perm) // 10)
        va, tr = np.sort(perm[:k]), np.sort(perm[k:])
        fallback = True
    return tr, va, te, fallback


def split_info(D, tr, va, te, block, fallback, proto, seed):
    cl = D.clusters(te, block)
    pc = {}
    trc = set(np.unique(D.y[tr]).tolist())
    for c, name in enumerate(D.classes):
        m = D.y[te] == c
        pc[name] = {"train": int((D.y[tr] == c).sum()), "val": int((D.y[va] == c).sum()), "test": int(m.sum()),
                    "test_clusters": int(len(np.unique(cl[m]))), "in_train": c in trc}
    return {"protocol": proto, "seed": seed, "seed_changes_split": is_random(proto), "n_train": len(tr),
            "n_val": len(va), "n_test": len(te), "val_carved_from_train": fallback, "per_class": pc,
            "cluster": CLUSTER[D.name], "test_clusters": int(len(np.unique(cl)))}


# ----------------------------------------------------------------------------------------------
class LogZ:
    """sign(x)*log(1+|x|), z-scored with training statistics, clipped to [-10, 10]. Fitted on training rows only."""

    def __init__(self, X, idx, chunk=250_000):
        d = X.shape[1]
        s, ss, n = np.zeros(d), np.zeros(d), 0
        for i in range(0, len(idx), chunk):
            Z = self._slog(X[idx[i:i + chunk]]).astype(np.float64)
            s += Z.sum(0); ss += (Z * Z).sum(0); n += len(Z)
        self.mu = s / max(n, 1)
        sd = np.sqrt(np.maximum(ss / max(n, 1) - self.mu ** 2, 0))
        sd[sd < 1e-9] = 1.0
        self.sd = sd

    @staticmethod
    def _slog(A):
        A = np.asarray(A, np.float32)
        return np.sign(A) * np.log1p(np.abs(A))

    def __call__(self, X, idx=None, chunk=250_000):
        n = len(idx) if idx is not None else len(X)
        out = np.empty((n, X.shape[1]), np.float32)
        mu, sd = self.mu.astype(np.float32), self.sd.astype(np.float32)
        for i in range(0, n, chunk):
            A = X[idx[i:i + chunk]] if idx is not None else X[i:i + chunk]
            out[i:i + chunk] = np.clip((self._slog(A) - mu) / sd, -10, 10)
        return out


class Prepared:
    """A split with transformed arrays."""

    def __init__(self, D, tr, va, te, info, cap=None, rng=None):
        if cap:
            tr = np.sort(np.concatenate([rng.permutation(tr[D.y[tr] == c])[:cap] for c in np.unique(D.y[tr])]))
        self.tr, self.va, self.te, self.info = tr, va, te, info
        self.tf = LogZ(D.X, tr)
        self.Xtr, self.Xva, self.Xte = self.tf(D.X, tr), self.tf(D.X, va), self.tf(D.X, te)
        self.ytr, self.yva, self.yte = D.y[tr], D.y[va], D.y[te]
        self.K = D.K