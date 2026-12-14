"""Diagnose random-forest memory on the CIC-IDS2017 P1 table (about 1-3 minutes).
Usage:  python diag_rf.py      (can run while run_all.py is running; uses 4 trees only)"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import sklearn
from sklearn.ensemble import RandomForestClassifier

import common as C

cfg = C.load_config()
E = cfg["experiment"]
print("sklearn", sklearn.__version__, "| config rf_max_samples =", E.get("rf_max_samples"), "| rf_trees =", E.get("rf_trees"))

# 1) does max_samples limit the rows each tree sees?
rng = np.random.default_rng(0)
X = rng.normal(size=(100_000, 5)).astype(np.float32)
y = rng.integers(0, 3, 100_000)
for cw in (None, "balanced_subsample"):
    m = RandomForestClassifier(n_estimators=2, max_samples=1000, class_weight=cw, random_state=0).fit(X, y)
    print(f"test class_weight={cw}: rows at root per tree {[int(e.tree_.n_node_samples[0]) for e in m.estimators_]} "
          f"(about 1000 = limit works, about 100000 = limit ignored)")

# 2) the real P1 table, 4 trees, tuned hyperparameters
d = Path(cfg["paths"]["cache_dir"]) / "audit" / "full" / "cic2017"
Xp = np.load(d / "p1_X.npy", mmap_mode="r")
Ip = np.load(d / "p1_I.npy", mmap_mode="r")
yp = np.load(d / "p1_y.npy")
tune = Path(cfg["paths"]["out_dir"]) / "results" / "full" / "tune" / "cic2017" / "rf.json"
hp = json.loads(tune.read_text(encoding="utf-8"))["best"] if tune.exists() else {"max_features": "sqrt", "min_samples_leaf": 1}
perm = np.random.RandomState(0).permutation(len(yp))
tr = np.sort(perm[: int(.6 * len(yp))])
Xtr = np.ascontiguousarray(np.hstack([np.asarray(Xp[tr], np.float32), np.asarray(Ip[tr], np.float32)]))
ytr = yp[tr]
del Xp, Ip
me = psutil.Process()
peak = [0.0]
stop = [False]


def watch():
    while not stop[0]:
        peak[0] = max(peak[0], me.memory_info().rss / 2**30)
        time.sleep(0.05)


base = me.memory_info().rss / 2**30
print(f"\nP1 training matrix {Xtr.shape}, labels {np.bincount(ytr).tolist()}, hp {hp}; process {base:.2f} GB")
threading.Thread(target=watch, daemon=True).start()
t = time.time()
m = RandomForestClassifier(n_estimators=4, max_features=hp["max_features"], min_samples_leaf=hp["min_samples_leaf"],
                           max_samples=int(E.get("rf_max_samples", 100000)), class_weight="balanced_subsample",
                           n_jobs=4, random_state=0).fit(Xtr, ytr)
stop[0] = True
print(f"4 trees fitted in {time.time() - t:.0f} s; peak process memory {peak[0]:.2f} GB (+{peak[0] - base:.2f} GB)")
for i, e in enumerate(m.estimators_):
    print(f"  tree {i}: rows at root {int(e.tree_.n_node_samples[0]):,}, nodes {e.tree_.node_count:,}, depth {e.tree_.max_depth}")
print(f"=> about {(peak[0] - base) / 4 * E.get('rf_trees', 200):.1f} GB for {E.get('rf_trees', 200)} trees if growth is linear")