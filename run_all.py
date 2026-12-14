"""Run the whole study with one command.

    python run_all.py --quick     # smoke test on small stratified subsets (outputs/results/quick)
    python run_all.py             # the full study (outputs/results/full); resumable

Order: preprocess check -> tune -> audit -> closed -> cap -> neardup -> purge -> openset -> adaptive ->
ablation -> crossdata -> timing -> aggregate.

Crash safety
  * Units run in a separate WORKER process (one per stage x dataset, recycled every few units), so memory is
    returned to Windows regularly.
  * A watchdog kills a worker that uses more than [safety] mem_limit_gb, or when free system RAM drops below
    min_free_gb, BEFORE Windows starts swapping. That unit is marked failed (reason in its .failed.json) and the
    run continues with the next unit. Workers run at below-normal priority with capped threads.
  * Finished units are skipped, so after any interruption the same command continues where it stopped.
    Units that failed are retried on the next run.

Options: --stages tune,closed   run only these stages
         --datasets insdn,lan   restrict datasets
         --plan                 print the plan and exit
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

import common as C

STAGES = ["tune", "audit", "closed", "cap", "neardup", "purge", "openset", "adaptive", "ablation", "crossdata",
          "timing", "aggregate"]
DONE_TAG = "@@DONE "


STAGE_PLANNER = {"tune": ("exp_closed", "plan_tune"), "audit": ("exp_audit", "plan_audit"),
                 "closed": ("exp_closed", "plan_closed"), "cap": ("exp_closed", "plan_cap"),
                 "neardup": ("exp_neardup", "plan_neardup"), "purge": ("exp_neardup", "plan_purge"),
                 "openset": ("exp_openset", "plan_openset"), "adaptive": ("exp_openset", "plan_adaptive"),
                 "ablation": ("exp_ablation", "plan_ablation"), "crossdata": ("exp_cross", "plan_cross"),
                 "timing": ("exp_timing", "plan_timing")}


def planner(stage):
    """Import only the module of this stage (a worker for a classical stage never loads PyTorch)."""
    import importlib
    mod, fn = STAGE_PLANNER[stage]
    return getattr(importlib.import_module(f"sdnlib.{mod}"), fn)


def ensure_preprocessed(cfg, datasets, log):
    stale = []
    for ds in datasets:
        p = Path(cfg["paths"]["cache_dir"]) / "clean" / ds / "columns.json"
        if not p.exists() or json.loads(p.read_text(encoding="utf-8")).get("dataset_config_hash") != C.dataset_config_hash(cfg, ds):
            stale.append(ds)
    if stale:
        log(f"Preprocessing (missing or config changed): {stale}")
        r = subprocess.run([sys.executable, str(C.PROJECT / "02_preprocess.py"), "--config", cfg["_config_path"],
                            "--only", ",".join(stale)])
        if r.returncode != 0:
            raise SystemExit("02_preprocess.py failed; see outputs/02_preprocess/")
    else:
        log("Cleaned data up to date.")


# ------------------------------------------------------------------------------------------------ worker
def worker(a, cfg):
    """Run the pending units of one stage x dataset; exit early when told to recycle."""
    import psutil
    from sdnlib.runner import Ctx, failed_in_session, is_done, run_one
    S = cfg.get("safety", {})
    ctx = Ctx(cfg, quick=a.quick)
    datasets = a.all_datasets.split(",")
    units = [u for u in planner(a.stage)(ctx, datasets) if u.ds == a.dataset]
    hb = ctx.res_dir / "_current_unit.json"
    me = psutil.Process()
    n = 0
    cur = {"key": None, "t": time.time()}

    def heartbeat():                              # memory report every 20 s while a unit uses > 4 GB
        while True:
            time.sleep(20)
            try:
                rss = me.memory_info().rss / 2**30
                if cur["key"] and rss > 4.0:
                    print(f"[mem] {a.stage}:{a.dataset}:{cur['key']} running {time.time() - cur['t']:.0f} s: worker "
                          f"{rss:.2f} GB, system free {psutil.virtual_memory().available / 2**30:.2f} GB, "
                          f"torch loaded={'torch' in sys.modules}", flush=True)
            except Exception:
                pass

    threading.Thread(target=heartbeat, daemon=True).start()
    for u in units:
        if is_done(ctx, u) or failed_in_session(ctx, u, a.session):
            continue
        hb.write_text(json.dumps({"stage": u.stage, "ds": u.ds, "key": u.key}), encoding="utf-8")
        cur.update(key=u.key, t=time.time())
        ok = run_one(ctx, u, a.session)
        hb.unlink(missing_ok=True)
        cur["key"] = None
        print(DONE_TAG + json.dumps({"key": u.key, "w": u.weight, "ok": ok}), flush=True)
        n += 1
        rss = me.memory_info().rss / 2**30
        if n >= int(S.get("units_per_worker", 30)) or rss > float(S.get("worker_soft_gb", 7.0)):
            print(f"worker recycling after {n} units (RSS {rss:.1f} GB)", flush=True)
            return


# ------------------------------------------------------------------------------------------------ parent
def tree_rss_gb(proc):
    import psutil
    tot = 0
    try:
        for p in [proc] + proc.children(recursive=True):
            try:
                tot += p.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return tot / 2**30


def kill_tree(proc):
    import psutil
    try:
        kids = proc.children(recursive=True)
    except psutil.Error:
        kids = []
    for p in kids + [proc]:
        try:
            p.kill()
        except psutil.Error:
            pass


def wait_for_memory(cfg, log):
    """Do not start a worker while the system is short of memory: wait, then stop the run with instructions."""
    import psutil
    S = cfg.get("safety", {})
    need_c, need_r = float(S.get("min_free_commit_gb", 3.0)) + 1.0, float(S.get("min_free_gb", 1.5)) + 1.0
    for i in range(20):                                   # up to 10 minutes
        cfree, _ = C.commit_gb()
        ram = psutil.virtual_memory().available / 2**30
        if (cfree is None or cfree >= need_c) and ram >= need_r:
            return
        if i == 0:
            log(f"Waiting for memory before starting the next worker (commit free {cfree:.1f} GB, need {need_c:.1f}; "
                f"RAM free {ram:.1f} GB, need {need_r:.1f}). Close other programs.")
        time.sleep(30)
    raise SystemExit("Stopping: the system stayed short of memory for 10 minutes. Enlarge the paging file "
                     "(see the WARNING above), restart the PC, then run the same command; finished units are kept.")


def spawn(a, cfg, stage, ds, datasets, session, bar, log):
    """Start a worker, relay its output, enforce the memory limits. Returns (n_done, kill_reason, returncode)."""
    import psutil
    from tqdm.auto import tqdm
    S = cfg.get("safety", {})
    lim, free_min = float(S.get("mem_limit_gb", 11.0)), float(S.get("min_free_gb", 1.5))
    commit_min = float(S.get("min_free_commit_gb", 3.0))
    nj = str(cfg["run"].get("n_jobs", 8))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=nj, MKL_NUM_THREADS=nj,
               OPENBLAS_NUM_THREADS=nj, PYTHONWARNINGS="ignore::FutureWarning")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--stage", stage, "--dataset", ds,
           "--all-datasets", ",".join(datasets), "--session", session, "--config", cfg["_config_path"]]
    if a.quick:
        cmd.append("--quick")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
    pp = psutil.Process(p.pid)
    try:
        pp.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    state = {"reason": None, "peak": 0.0}

    def watch():
        while p.poll() is None:
            rss = tree_rss_gb(pp)
            state["peak"] = max(state["peak"], rss)
            avail = psutil.virtual_memory().available / 2**30
            cfree, _ = C.commit_gb()
            low_commit = cfree is not None and cfree < commit_min and rss > 1.0   # only blame a worker that holds memory
            if rss > lim or avail < free_min or low_commit:
                state["reason"] = (f"killed by watchdog: worker {rss:.1f} GB (limit {lim}), system free {avail:.1f} GB "
                                   f"(min {free_min})" + (f", commit free {cfree:.1f} GB (min {commit_min})" if cfree is not None else ""))
                kill_tree(pp)
                return
            time.sleep(1.0)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    n = 0
    for line in p.stdout:
        line = line.rstrip()
        if line.startswith(DONE_TAG):
            d = json.loads(line[len(DONE_TAG):])
            bar.update(d["w"])
            n += 1
        elif line:
            tqdm.write(line)
            log(line, echo=False)
    rc = p.wait()
    th.join(timeout=5)
    return n, state["reason"], rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default=None)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--allow-small-pagefile", action="store_true", help="start even if the Windows paging file is small")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--stage", help=argparse.SUPPRESS)
    ap.add_argument("--dataset", help=argparse.SUPPRESS)
    ap.add_argument("--all-datasets", help=argparse.SUPPRESS)
    ap.add_argument("--session", help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    if a.worker:
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        worker(a, cfg)
        return

    mode = "quick" if a.quick else "full"
    out = C.out_dir(cfg, "results", mode)
    log_f = open(out / "run_all.log", "a", encoding="utf-8")

    def log(msg, echo=True):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        log_f.write(line + "\n")
        log_f.flush()
        if echo:
            from tqdm.auto import tqdm
            tqdm.write(line)

    datasets = [d for d in C.enabled(cfg) if not a.datasets or d in a.datasets.split(",")]
    skip = list(cfg["run"].get("skip_stages", []))
    stages = a.stages.split(",") if a.stages else [s for s in STAGES if s not in skip]
    session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    log(f"=== run_all ({mode}) session={session} datasets={datasets} stages={stages}")
    ensure_preprocessed(cfg, datasets, log)

    from tqdm.auto import tqdm
    from sdnlib.runner import Ctx, failed_in_session, is_done, mark_failed
    from sdnlib import aggregate
    ctx = Ctx(cfg, quick=a.quick, init_cuda=False)     # the parent never loads CUDA
    env = C.env_info(with_torch=False)
    S = cfg.get("safety", {})
    log(f"n_jobs={ctx.n_jobs} RAM={env.get('ram_gb')} GB "
        f"worker limit={S.get('mem_limit_gb', 11.0)} GB min free={S.get('min_free_gb', 1.5)} GB")
    cfree, climit = C.commit_gb()
    if climit is not None:
        log(f"Windows commit limit (RAM + paging file) {climit:.1f} GB, free {cfree:.1f} GB")
        if climit < (env.get("ram_gb") or 16) + 15:
            log("WARNING: the paging file is small. PyTorch/CUDA processes on Windows reserve a lot of memory, and a "
                "small paging file causes MemoryError even with RAM free. Set a paging file of at least 24-32 GB "
                "(System > About > Advanced system settings > Performance > Advanced > Virtual memory), reboot, rerun.")
            if not a.allow_small_pagefile and not a.plan:
                raise SystemExit("Not starting with this paging file (use --allow-small-pagefile to force it).")
    plan_ds = C.enabled(cfg)                       # planners see every dataset (cross-dataset needs all three)
    units = [u for st in stages if st in STAGE_PLANNER for u in planner(st)(ctx, plan_ds) if u.ds in datasets]
    by = Counter()
    for u in units:
        by[u.stage] += u.weight
    log("Plan: " + ", ".join(f"{s} {sum(1 for u in units if u.stage == s)} units / {by[s]:,.0f}w" for s in stages if s in by))
    C.write_json(out / "plan.json", {"mode": mode, "datasets": datasets, "stages": stages,
                                     "units": [{"stage": u.stage, "dataset": u.ds, "key": u.key, "weight": round(u.weight, 2)}
                                               for u in units], "config_sha256": cfg["_config_sha256"], "env": env})
    if a.plan:
        return
    pending = [u for u in units if not is_done(ctx, u)]
    log(f"{len(units)} units planned, {len(units) - len(pending)} already done, {len(pending)} to run "
        f"(cost weight {sum(u.weight for u in pending):,.0f}).")
    groups = []
    for u in pending:
        if not groups or (groups[-1][0], groups[-1][1]) != (u.stage, u.ds):
            groups.append((u.stage, u.ds, []))
        groups[-1][2].append(u)
    pctx = ctx
    bar = tqdm(total=round(sum(u.weight for u in pending), 1), desc="overall", unit="w", position=0, dynamic_ncols=True,
               bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f}w [{elapsed}<{remaining}] {postfix}")
    t0 = time.time()
    hb = pctx.res_dir / "_current_unit.json"
    try:
        for gi, (stage, ds, gu) in enumerate(groups):
            stalls = 0
            while True:
                left = [u for u in gu if not is_done(pctx, u) and not failed_in_session(pctx, u, session)]
                if not left:
                    break
                bar.set_postfix_str(f"group {gi + 1}/{len(groups)} {stage}:{ds} ({len(left)} left)")
                wait_for_memory(cfg, log)
                n, reason, rc = spawn(a, cfg, stage, ds, plan_ds, session, bar, log)
                culprit = None
                if (reason or rc != 0) and hb.exists():
                    h = json.loads(hb.read_text(encoding="utf-8"))
                    culprit = next((u for u in gu if u.key == h["key"]), None)
                    hb.unlink(missing_ok=True)
                if culprit is not None and not is_done(pctx, culprit):
                    why = reason or f"worker exited with code {rc} (crash outside Python, e.g. out of memory)"
                    mark_failed(pctx, culprit, session, why)
                    log(f"FAILED {stage}:{ds}:{culprit.key}: {why}")
                    bar.update(culprit.weight)
                elif rc != 0 or reason:
                    log(f"worker for {stage}:{ds} stopped ({reason or f'exit code {rc}'}) outside a unit")
                stalls = 0 if (n or culprit) else stalls + 1
                if stalls >= 2:
                    log(f"giving up on group {stage}:{ds} for this session (worker makes no progress)")
                    break
    except KeyboardInterrupt:
        bar.close()
        log("Interrupted. Finished units are kept; run the same command to resume.")
        return
    bar.close()
    if "aggregate" in stages:
        aggregate.run(pctx, log)
    failed = [u for u in units if failed_in_session(pctx, u, session)]
    log(f"=== finished in {(time.time() - t0) / 3600:.2f} h; {len(failed)} unit(s) failed this session"
        + (": " + ", ".join(f"{u.stage}:{u.ds}:{u.key}" for u in failed[:20]) if failed else ""))
    if failed:
        log("Rerun the same command to retry them (reasons in their .failed.json files).")


if __name__ == "__main__":
    main()