"""Experiment context, units and the resumable runner with an overall progress bar.

A unit is one result file. Finished units are skipped on the next run (resume after a crash or reboot).
A failed unit writes <key>.failed.json with the traceback and is retried next time; the run continues."""
from __future__ import annotations

import gc
import json
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

import common as C
from . import data as Dm


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=+-]+", "_", s)


@dataclass
class Unit:
    stage: str
    ds: str
    key: str
    weight: float
    fn: object
    args: dict = field(default_factory=dict)

    def path(self, ctx) -> Path:
        return ctx.res_dir / self.stage / self.ds / f"{safe(self.key)}.json"


class Ctx:
    def __init__(self, cfg, quick=False, init_cuda=True):
        self.cfg, self.quick = cfg, quick
        self.E = dict(cfg["experiment"])
        self.n_jobs = int(cfg["run"].get("n_jobs", -1))
        if quick:
            self.E.update(nn_max_epochs=2, tune_epochs=1, ablation_epochs=2, n_boot=50, n_boot_auroc=30,
                          rf_trees=30, near_query_sample=2000, gmm_fit_max=5000)
            self.seeds = [0, 1]
            self.nn_seeds_default = 2
        else:
            self.seeds = list(cfg["run"]["seeds"])
            self.nn_seeds_default = int(self.E["nn_seeds"])
        sub = "quick" if quick else "full"
        self.res_dir = Path(cfg["paths"]["out_dir"]) / "results" / sub
        self.cache = Path(cfg["paths"]["cache_dir"])
        self.pred_dir = self.cache / "preds" / sub
        self.split_dir = self.cache / "splits" / sub
        self.gpu_bytes = float(self.E.get("gpu_data_max_gb", 0.8)) * 2**30
        self._init_cuda = init_cuda
        self._device = None                      # PyTorch / CUDA are loaded only by units that need them
        self._ds, self._prep = {}, {}

    @property
    def device(self):
        if self._device is None:
            import torch
            want = str(self.E.get("device", "auto"))
            self._device = torch.device("cuda" if (want == "auto" and torch.cuda.is_available()) or want == "cuda" else "cpu")
            if self._init_cuda and self._device.type == "cuda":   # leave VRAM for the Windows desktop
                torch.cuda.set_per_process_memory_fraction(float(self.cfg.get("safety", {}).get("gpu_mem_fraction", 0.7)))
            torch.backends.cudnn.benchmark = False
        return self._device

    def device_name(self):
        return str(self._device) if self._device is not None else "cpu (no torch)"

    # -- seeds --------------------------------------------------------------------------------
    def nn_seeds(self, ds):
        if self.quick:
            return self.seeds[: self.nn_seeds_default]
        n = int(self.E.get("nn_seeds_override", {}).get(ds, self.nn_seeds_default))
        return self.seeds[:n]

    # -- data ---------------------------------------------------------------------------------
    def data(self, ds) -> Dm.Dataset:
        if ds not in self._ds:
            self._ds.clear(); self._prep.clear(); gc.collect()
            self._ds[ds] = Dm.Dataset(self.cfg, ds, self.E["quick_rows"] if self.quick else None)
        return self._ds[ds]

    def split(self, ds, proto, seed):
        D = self.data(ds)
        s_eff = seed if Dm.is_random(proto) else 0
        p = self.split_dir / ds / f"{safe(proto)}_s{s_eff}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=False)
            info = json.loads(str(z["info"]))
            return z["tr"], z["va"], z["te"], info
        tr, va, te, fb = Dm.compute_split(D, proto, s_eff)
        info = Dm.split_info(D, tr, va, te, self.E["block_size"], fb, proto, s_eff)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, tr=tr, va=va, te=te, info=json.dumps(info))
        return tr, va, te, info

    def prepared(self, ds, proto, seed, cap=None) -> Dm.Prepared:
        s_eff = seed if Dm.is_random(proto) else 0
        key = (ds, proto, s_eff, cap, seed if cap else None)
        if key not in self._prep:
            self._prep.clear(); gc.collect()
            tr, va, te, info = self.split(ds, proto, seed)
            self._prep[key] = Dm.Prepared(self.data(ds), tr, va, te, info, cap=cap,
                                          rng=np.random.RandomState(seed) if cap else None)
        return self._prep[key]

    def tuned(self, ds, model):
        from .models import DEFAULTS
        p = self.res_dir / "tune" / ds / f"{model}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["best"], "tuned"
        return dict(DEFAULTS[model]), "default (tuning result missing)"

    def result(self, stage, ds, key):
        p = self.res_dir / stage / ds / f"{safe(key)}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def save_arrays(self, rel, **arrs):
        p = self.pred_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrs)
        return str(p)

    def load_arrays(self, rel):
        p = self.pred_dir / rel
        return np.load(p) if p.exists() else None

    def n_rows(self, ds):
        """Number of kept rows (for cost estimates) without loading the data."""
        if self.quick:
            return self.E["quick_rows"]
        man = json.loads((Path(self.cfg["paths"]["out_dir"]) / "02_preprocess" / "manifest.json").read_text(encoding="utf-8"))
        return man["datasets"][ds]["counts"]["kept"]


# ----------------------------------------------------------------------------------------------
def is_done(ctx, u):
    return u.path(ctx).exists()


def failed_in_session(ctx, u, session):
    f = u.path(ctx).with_name(u.path(ctx).stem + ".failed.json")
    if not f.exists():
        return False
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("session") == session
    except Exception:
        return False


def mark_failed(ctx, u, session, error, tb=""):
    out = u.path(ctx)
    C.write_json(out.with_name(out.stem + ".failed.json"), {"error": error, "traceback": tb, "session": session})


def cleanup():
    """Give memory back between units (Python, Arrow, CUDA)."""
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    import sys
    if "torch" in sys.modules:                   # never import torch just to clean up
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def run_one(ctx, u, session):
    """Run one unit inside a worker. Returns True on success."""
    t0 = time.time()
    out = u.path(ctx)
    fail = out.with_name(out.stem + ".failed.json")
    ok = True
    try:
        res = dict(u.fn(ctx, **u.args) or {})
        res["unit"] = {"stage": u.stage, "dataset": u.ds, "key": u.key, "runtime_s": round(time.time() - t0, 1),
                       "quick": ctx.quick, "device": ctx.device_name()}
        C.write_json(out, res)
        if fail.exists():
            fail.unlink()
    except Exception as e:
        ok = False
        mark_failed(ctx, u, session, f"{type(e).__name__}: {e}", traceback.format_exc())
        print(f"FAILED {u.stage}:{u.ds}:{u.key}: {type(e).__name__}: {e}", flush=True)
    with open(ctx.res_dir / "unit_timings.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": u.stage, "ds": u.ds, "key": u.key, "weight": u.weight,
                            "seconds": round(time.time() - t0, 1), "ok": ok}) + "\n")
    cleanup()
    return ok