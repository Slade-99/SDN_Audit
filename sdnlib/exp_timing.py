"""Stage timing: ONE inference-cost protocol for every model (offline, no controller in the loop).

Models are trained on InSDN P3 (seed 0, tuned hyperparameters; weight values do not change inference cost).
  latency_ms      : one flow per call, raw features in, prediction out (signed-log/z-score transform and wide-stream
                    GMM included); median and p99 over `n` calls after warm-up; 1 CPU thread.  UNIT: milliseconds.
  throughput      : flows per second at batch 4096, 1 thread and n_jobs threads (CPU), and on the GPU for neural nets.
  size_kb         : serialised model incl. transform and GMMs.
  score_us_per_flow: extra cost of each rejection score at batch 4096, 1 thread.  UNIT: microseconds per flow.
Flow-arrival rates of the captures (raw rows, duplicates included) put throughput in context."""
from __future__ import annotations

import io
import pickle
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import openset as O
from .exp_audit import load_raw
from .models import ALL_MODELS, fit_predict
from .runner import Unit


def _size(obj):
    import torch
    from . import nets
    b = io.BytesIO()
    if isinstance(obj, nets.FittedNN):
        torch.save(obj.net.state_dict(), b)
        pickle.dump(obj.wide, b)
    else:
        pickle.dump(obj, b)
    return b.getbuffer().nbytes


def unit_timing(ctx):
    import torch
    from . import nets
    E = ctx.E
    D = ctx.data("insdn")
    P = ctx.prepared("insdn", "P3", 0)
    raw = D.X[P.te[:4096]]
    n_calls = 100 if ctx.quick else int(E["timing_calls"])
    R = {"protocol": "InSDN P3 seed 0, offline, raw features -> label", "n_latency_calls": n_calls, "models": {},
         "units": {"latency": "ms per flow (batch 1)", "throughput": "flows/s (batch 4096)", "size": "kB",
                   "scores": "microseconds per flow (batch 4096, 1 thread)"}}
    cpu = torch.device("cpu")
    for m in ALL_MODELS:
        hp, _ = ctx.tuned("insdn", m)
        if m == "knn":
            Xtr, ytr, k = P.Xtr, P.ytr, hp["k"]

            xn = (Xtr * Xtr).sum(1)

            def infer(A, _X=Xtr, _y=ytr, _k=k, _xn=xn):
                Z, out = P.tf(A), []
                for i in range(0, len(Z), 128):          # brute force, CPU, 128 queries at a time
                    z = Z[i:i + 128]
                    d = (z * z).sum(1)[:, None] + _xn[None, :] - 2 * z @ _X.T
                    idx = np.argpartition(d, _k - 1, axis=1)[:, :_k]
                    out += [np.bincount(_y[r]).argmax() for r in idx]
                return np.array(out)
            obj = (P.tf, Xtr, ytr)
        else:
            _, _, _, fitted = fit_predict(ctx, m, hp, P, 0, want_test=False, keep=True,
                                          epochs=min(3, E["nn_max_epochs"]), desc="timing")
            if isinstance(fitted, nets.FittedNN):
                fitted.net.to(cpu)
                fitted.device = cpu

                def infer(A, _f=fitted):
                    return _f.predict(P.tf(A))
            else:
                def infer(A, _f=fitted):
                    return _f.predict(P.tf(A))
            obj = (P.tf, fitted)
        r = {}
        with threadpool_limits(1):
            torch.set_num_threads(1)
            if hasattr(obj[-1], "n_jobs"):
                obj[-1].n_jobs = 1
            for i in range(20):
                infer(raw[i:i + 1])
            lat = []
            for i in range(n_calls):
                t = time.perf_counter()
                infer(raw[i % len(raw): i % len(raw) + 1])
                lat.append((time.perf_counter() - t) * 1e3)
            r["latency_ms_median"], r["latency_ms_p99"] = float(np.median(lat)), float(np.percentile(lat, 99))
            t = time.perf_counter()
            for _ in range(3):
                infer(raw)
            r["throughput_1thread"] = 3 * len(raw) / (time.perf_counter() - t)
        torch.set_num_threads(max(1, ctx.n_jobs))
        if hasattr(obj[-1], "n_jobs"):
            obj[-1].n_jobs = ctx.n_jobs
        t = time.perf_counter()
        for _ in range(3):
            infer(raw)
        r[f"throughput_{ctx.n_jobs}threads"] = 3 * len(raw) / (time.perf_counter() - t)
        if isinstance(obj[-1], nets.FittedNN) and ctx.device.type == "cuda":
            f = obj[-1]
            f.net.to(ctx.device); f.device = ctx.device
            infer(raw)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(5):
                infer(raw)
            torch.cuda.synchronize()
            r["throughput_gpu"] = 5 * len(raw) / (time.perf_counter() - t)
            f.net.to(cpu); f.device = cpu
            r["params"] = int(sum(p.numel() for p in f.net.parameters()))
        r["size_kb"] = _size(obj[-1] if m != "knn" else obj) / 1024
        R["models"][m] = r
    # rejection-score cost (batch 4096, 1 thread)
    Z = P.tf(raw)
    with threadpool_limits(1):
        torch.set_num_threads(1)
        gate = nets.Wide("base", P.Xtr, P.ytr, D.K, 0, E["gmm_fit_max"])
        H = np.random.RandomState(0).randn(len(Z), 64)
        mh = O.Mahalanobis(H, np.random.RandomState(1).randint(0, D.K, len(Z)))
        L = np.random.RandomState(2).randn(len(Z), D.K)
        sc = {}
        for name, f in (("gate_nll", lambda: gate.gate(Z)), ("energy", lambda: O.energy(L)), ("msp", lambda: O.msp(L)),
                        ("mahalanobis", lambda: mh(H))):
            t = time.perf_counter()
            f()
            sc[name] = (time.perf_counter() - t) / len(Z) * 1e6
        R["score_us_per_flow"] = sc
    torch.set_num_threads(max(1, ctx.n_jobs))
    # flow-arrival rates
    rates = {}
    for ds in ("insdn", "aseados"):
        try:
            df = load_raw(ctx, ds, kept_only=False, columns=["t", "t_fmt"])[["t", "t_fmt"]].dropna()
        except Exception as e:
            rates[ds] = f"unavailable: {e}"
            continue
        sec_res = df["t_fmt"].to_numpy() != 2 if ds == "insdn" else np.ones(len(df), bool)
        per_s = pd.Series(np.floor(df["t"].to_numpy()[sec_res])).value_counts()
        per_min = pd.Series(np.floor(df["t"].to_numpy() / 60)).value_counts()
        rates[ds] = {"per_second_bins_on_second_resolution_rows": {
                         "rows": int(sec_res.sum()), "mean": float(per_s.mean()) if len(per_s) else None,
                         "p99": float(per_s.quantile(.99)) if len(per_s) else None, "max": float(per_s.max()) if len(per_s) else None},
                     "per_minute_bins_all_rows_as_flows_per_s": {
                         "mean": float(per_min.mean() / 60), "p99": float(per_min.quantile(.99) / 60), "max": float(per_min.max() / 60)},
                     "note": "InSDN stores most timestamps at minute resolution; per-second rates use only rows with seconds"}
    R["flow_rates"] = rates
    return R


def plan_timing(ctx, datasets):
    return [Unit("timing", "insdn", "all_models", 20, unit_timing, {})] if "insdn" in datasets else []