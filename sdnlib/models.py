"""Classical models, exact nearest-neighbour search (GPU when available), tuning grids and the common
fit/predict entry point used by every experiment."""
from __future__ import annotations

import time

import numpy as np
from tqdm.auto import tqdm

SK_MODELS = ["lr", "svm", "knn", "rf", "hgb"]
NN_MODELS = ["mlp", "cnn", "bilstm", "base", "ext"]
ALL_MODELS = SK_MODELS + NN_MODELS
DETERMINISTIC = {"lr", "svm", "knn"}          # no random init: one run per split
NICE = {"lr": "Logistic regression", "svm": "Linear SVM", "knn": "kNN", "rf": "Random forest",
        "hgb": "Hist. gradient boosting", "mlp": "MLP", "cnn": "1D-CNN", "bilstm": "CNN-BiLSTM",
        "base": "Base hybrid", "ext": "Extended hybrid"}

# Equal tuning budget: four configurations per model, chosen on validation macro-F1.
GRIDS = {
    "lr": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "svm": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "knn": [{"k": k} for k in (1, 3, 5, 15)],
    "rf": [{"max_features": mf, "min_samples_leaf": l} for mf in ("sqrt", 0.3) for l in (1, 5)],
    "hgb": [{"learning_rate": 0.1, "max_leaf_nodes": 31}, {"learning_rate": 0.1, "max_leaf_nodes": 127},
            {"learning_rate": 0.05, "max_leaf_nodes": 63}, {"learning_rate": 0.2, "max_leaf_nodes": 31}],
}
for _m in NN_MODELS:
    GRIDS[_m] = [{"lr": lr, "width": w} for lr in (1e-3, 3e-3) for w in (1, 2)]
DEFAULTS = {"lr": {"C": 1.0}, "svm": {"C": 1.0}, "knn": {"k": 5},
            "rf": {"max_features": "sqrt", "min_samples_leaf": 1},
            "hgb": {"learning_rate": 0.1, "max_leaf_nodes": 31}}
for _m in NN_MODELS:
    DEFAULTS[_m] = {"lr": 2e-3, "width": 1}


class BoundedForest:
    """Random forest with bounded memory: the same algorithm as sklearn's RandomForestClassifier(bootstrap=True,
    max_samples=m, class_weight='balanced_subsample'), built from sklearn DecisionTreeClassifiers.
    Each tree: draw m rows with replacement, weight classes 'balanced' on that draw, fit a tree with random feature
    subsets per split. Prediction averages the trees' class probabilities.
    Why: sklearn 1.10's forest keeps O(n_train) memory per tree (about 45 MB per tree on 1.7M rows), which made
    a 200-tree forest exceed 9 GB; this implementation keeps only the fitted trees."""

    def __init__(self, n_estimators=200, max_features="sqrt", min_samples_leaf=1, max_samples=100_000,
                 n_jobs=1, random_state=0):
        self.n_estimators, self.max_features, self.min_samples_leaf = n_estimators, max_features, min_samples_leaf
        self.max_samples, self.n_jobs, self.random_state = max_samples, n_jobs, random_state

    def _fit_one(self, X, y, seed):
        from sklearn.tree import DecisionTreeClassifier
        rng = np.random.RandomState(seed)
        n = len(y)
        idx = rng.randint(0, n, min(self.max_samples or n, n))
        yi = y[idx]
        cls, cnt = np.unique(yi, return_counts=True)
        w = (len(yi) / (len(cls) * cnt))[np.searchsorted(cls, yi)]
        t = DecisionTreeClassifier(max_features=self.max_features, min_samples_leaf=self.min_samples_leaf,
                                   random_state=rng.randint(np.iinfo(np.int32).max))
        return t.fit(X[idx], yi, sample_weight=w)

    def fit(self, X, y):
        from joblib import Parallel, delayed
        X = np.ascontiguousarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        seeds = np.random.RandomState(self.random_state).randint(np.iinfo(np.int32).max, size=self.n_estimators)
        self.estimators_ = Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(self._fit_one)(X, y, s) for s in seeds)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X, chunk=200_000):
        from joblib import Parallel, delayed
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.zeros((len(X), len(self.classes_)))
        pos = {c: i for i, c in enumerate(self.classes_)}
        for s in range(0, len(X), chunk):
            A = X[s:s + chunk]

            def one(t):
                P = np.zeros((len(A), len(self.classes_)))
                P[:, [pos[c] for c in t.classes_]] = t.predict_proba(A)
                return P
            for P in Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(one)(t) for t in self.estimators_):
                out[s:s + chunk] += P
        return out / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    @property
    def feature_importances_(self):
        return np.mean([t.feature_importances_ for t in self.estimators_], axis=0)


def make_sk(name, hp, seed, E, n_jobs, n_train):
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=hp["C"], max_iter=2000, class_weight="balanced")
    if name == "svm":
        from sklearn.svm import LinearSVC
        return LinearSVC(C=hp["C"], class_weight="balanced", dual=False, max_iter=5000, random_state=seed)
    if name == "rf":
        ms = E["rf_max_samples"]
        return BoundedForest(n_estimators=E["rf_trees"], max_features=hp["max_features"],
                             min_samples_leaf=hp["min_samples_leaf"], max_samples=(int(ms) if ms else None),
                             n_jobs=n_jobs, random_state=seed)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(learning_rate=hp["learning_rate"], max_leaf_nodes=hp["max_leaf_nodes"],
                                              max_iter=300, early_stopping=True, validation_fraction=0.1,
                                              class_weight="balanced", random_state=seed)
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------
def nn_search(train, query, k, ctx, metric="euclid", desc=None):
    """Exact k nearest neighbours of each query row in `train` (float32 arrays).
    Returns (distance, index); euclid distances are recomputed exactly for the returned neighbours.
    Runs on the GPU when available, otherwise on the CPU with the same code."""
    import torch
    dev = ctx.device
    cuda = dev.type == "cuda"
    T = torch.from_numpy(np.ascontiguousarray(train, dtype=np.float32))
    on_dev = cuda and T.numel() * 4 < ctx.gpu_bytes
    if on_dev:
        T = T.to(dev)
    if metric == "cosine":
        T = T / T.norm(dim=1, keepdim=True).clamp_min(1e-12)
    tc = 16384 if cuda else 32768
    qc = (4096 if metric != "manhattan" else 1024) if cuda else (1024 if metric != "manhattan" else 256)
    nt, nq = len(train), len(query)
    k = min(k, nt)
    tn = (T * T).sum(1) if metric == "euclid" else None
    D = np.empty((nq, k), np.float32)
    I = np.empty((nq, k), np.int64)
    bar = tqdm(range(0, nq, qc), desc=desc or f"NN {metric}", leave=False, position=1, mininterval=2)
    with torch.no_grad():
        for qs in bar:
            q = torch.from_numpy(np.ascontiguousarray(query[qs:qs + qc], dtype=np.float32)).to(dev)
            if metric == "cosine":
                q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
            qn = (q * q).sum(1) if metric == "euclid" else None
            bd = torch.full((len(q), k), float("inf"), device=dev)
            bi = torch.zeros((len(q), k), dtype=torch.long, device=dev)
            for ts in range(0, nt, tc):
                t = T[ts:ts + tc]
                if not on_dev:
                    t = t.to(dev)
                if metric == "euclid":
                    d = (qn[:, None] + tn[ts:ts + tc].to(dev)[None, :] - 2.0 * (q @ t.T)).clamp_min_(0)
                elif metric == "cosine":
                    d = 1.0 - q @ t.T
                else:                                   # L1, accumulated feature by feature (bounded memory)
                    d = torch.zeros((len(q), len(t)), device=dev)
                    for j in range(q.shape[1]):
                        d += (q[:, j:j + 1] - t[:, j][None, :]).abs()
                kk = min(k, d.shape[1])
                v, i = torch.topk(d, kk, dim=1, largest=False)
                v2, j = torch.topk(torch.cat([bd, v], 1), k, dim=1, largest=False)
                bi = torch.gather(torch.cat([bi, i + ts], 1), 1, j)
                bd = v2
            if metric == "euclid":                       # exact distances for the selected neighbours
                nb = T[bi.cpu()] if not on_dev else T[bi]
                bd = ((q[:, None, :] - nb.to(dev)) ** 2).sum(-1).sqrt()
                bd, o = torch.sort(bd, dim=1)
                bi = torch.gather(bi, 1, o)
            D[qs:qs + qc] = bd.cpu().numpy()
            I[qs:qs + qc] = bi.cpu().numpy()
    return D, I


def knn_predict(Xtr, ytr, Xq, k, ctx, desc="kNN"):
    _, I = nn_search(Xtr, Xq, k, ctx, "euclid", desc)
    lab = ytr[I]
    K = int(ytr.max()) + 1
    V = np.zeros((len(Xq), K))
    for j in range(I.shape[1]):                          # majority vote, ties go to the nearer neighbour
        np.add.at(V, (np.arange(len(Xq)), lab[:, j]), 1.0 + (I.shape[1] - j) * 1e-3)
    return V.argmax(1)


# ----------------------------------------------------------------------------------------------
def fit_predict(ctx, model, hp, P, seed, *, want_val=False, want_test=True, epochs=None, keep=False, desc=""):
    """Fit `model` with hyperparameters `hp` on P.Xtr/P.ytr; return (pred_test, pred_val, info[, fitted])."""
    from . import nets
    E, t0 = ctx.E, time.time()
    info = {"hp": hp}
    fitted = None
    pva = pte = None
    if model == "knn":
        if want_test:
            pte = knn_predict(P.Xtr, P.ytr, P.Xte, hp["k"], ctx, f"{desc} kNN test")
        if want_val:
            pva = knn_predict(P.Xtr, P.ytr, P.Xva, hp["k"], ctx, f"{desc} kNN val")
    elif model in SK_MODELS:
        m = make_sk(model, hp, seed, E, ctx.n_jobs, len(P.ytr))
        if model == "hgb":
            cnt = np.bincount(P.ytr)
            if cnt[cnt > 0].min() < 2:          # stratified early-stopping split impossible with a 1-flow class
                m.set_params(early_stopping=False, max_iter=100)
                info["early_stopping"] = "disabled: a class has a single training flow (fixed 100 iterations)"
        m.fit(P.Xtr, P.ytr)
        info["fit_s"] = round(time.time() - t0, 1)
        if want_test:
            pte = m.predict(P.Xte)
        if want_val:
            pva = m.predict(P.Xva)
        if model == "hgb":
            info["n_iter"] = int(m.n_iter_)
        fitted = m
    else:
        fitted = nets.fit_nn(ctx, model, hp, P, seed, max_epochs=epochs or E["nn_max_epochs"],
                             patience=E["nn_patience"], desc=desc)
        info.update(fitted.history)
        if want_test:
            pte = fitted.predict(P.Xte)
        if want_val:
            pva = fitted.predict(P.Xva)
    info["total_s"] = round(time.time() - t0, 1)
    out = (None if pte is None else np.asarray(pte, np.int64), None if pva is None else np.asarray(pva, np.int64), info)
    return out + ((fitted,) if keep else ())