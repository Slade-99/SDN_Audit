"""00 - Data check: file presence, size, SHA-256, row and column counts against the v1 reference,
unexpected files in the data folder, and the software/hardware environment.

Usage:  python 00_check_data.py [--config config.toml] [--skip-hash]
Writes: outputs/00_check_data.json, outputs/00_check_data.log, outputs/env_lock.txt
"""
import argparse
import csv
import shutil

import pandas as pd

import common as C


def count_lines(p):
    n, last = 0, b""
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            n += b.count(b"\n")
            last = b[-1:]
    return n + (1 if last and last != b"\n" else 0)


def count_rows(p, enc):
    n = 0
    for ch in pd.read_csv(p, usecols=[0], chunksize=1_000_000, encoding=enc, low_memory=False):
        n += len(ch)
    return n


def header(p, enc):
    with open(p, newline="", encoding=enc, errors="replace") as f:
        return next(csv.reader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-hash", action="store_true")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = C.out_dir(cfg)
    log = C.Log(out / "00_check_data.log")
    root = cfg["paths"]["data_root"]
    log(f"data_root = {root}\ncache_dir = {cfg['paths']['cache_dir']}\nout_dir   = {cfg['paths']['out_dir']}\n")

    R = {"datasets": {}, "problems": []}
    listed = set()
    for ds in C.DATASET_ORDER:
        if ds not in cfg["datasets"]:
            continue
        sp = C.SPEC[ds]
        enc = sp["encoding"] or "utf-8-sig"
        on = cfg["datasets"][ds].get("enabled", False)
        log(f"== {sp['name']} ({ds}){'' if on else '  [disabled]'}")
        D = {"enabled": on, "files": []}
        tot_rows, all_found = 0, True
        for p in C.files(cfg, ds):
            listed.add(p.resolve())
            F = {"path": str(p.relative_to(root)) if p.is_relative_to(root) else str(p), "exists": p.exists()}
            if not p.exists():
                all_found = False
                log(f"  MISSING  {F['path']}")
                R["problems"].append(f"{ds}: missing file {F['path']}")
                D["files"].append(F)
                continue
            F["size_mb"] = round(p.stat().st_size / 2**20, 2)
            h = header(p, enc)
            F["n_cols"] = len(h)
            F["columns_with_whitespace"] = [c for c in h if c != c.strip()]
            F["duplicate_column_names"] = sorted({c.strip() for c in h if [x.strip() for x in h].count(c.strip()) > 1})
            F["lines_incl_header"] = count_lines(p)
            F["rows"] = count_rows(p, enc)
            if F["rows"] != F["lines_incl_header"] - 1:
                F["note"] = "row count differs from line count - 1 (quoted newlines or blank lines)"
            tot_rows += F["rows"]
            ref = C.REF_SHA256.get(p.name)
            if not a.skip_hash:
                F["sha256"] = C.sha256_file(p)
                F["sha256_matches_v1"] = None if ref is None else (F["sha256"] == ref)
            tag = "" if a.skip_hash else ("  sha=PASS" if F.get("sha256_matches_v1") else
                                          ("  sha=no-reference" if ref is None else "  sha=DIFF"))
            if F.get("sha256_matches_v1") is False:
                R["problems"].append(f"{ds}: {p.name} differs from the v1 file (SHA-256)")
            log(f"  {F['path']}: {F['rows']:,} rows, {F['n_cols']} cols, {F['size_mb']} MB{tag}")
            D["files"].append(F)
        D["total_rows"] = tot_rows if all_found else None
        ref = C.REF_COUNTS.get(ds, {}).get("file_rows")
        if all_found and ref is not None:
            D["rows_match_v1"] = tot_rows == ref
            log(f"  total {tot_rows:,} rows; v1 reference {ref:,} -> {'PASS' if tot_rows == ref else 'DIFF'}")
            if tot_rows != ref:
                R["problems"].append(f"{ds}: {tot_rows:,} rows, v1 had {ref:,}")
        if len({f["n_cols"] for f in D["files"] if f["exists"]}) > 1:
            log("  NOTE: files of this dataset have different column counts")
        R["datasets"][ds] = D
        log("")

    other = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.resolve() not in listed)
    R["files_not_in_config"] = other
    if other:
        log("Files in data_root not listed in config.toml:")
        for o in other:
            log(f"  {o}")
        log("")

    env = C.env_info(with_torch=True)
    for k, p in (("data_root", root), ("cache_dir", cfg["paths"]["cache_dir"])):
        q = p if p.exists() else p.anchor or p.parent
        try:
            du = shutil.disk_usage(q)
            env[f"disk_free_gb_{k}"] = round(du.free / 2**30, 1)
        except OSError:
            pass
    R["env"] = env
    log("Environment:")
    for k, v in env.items():
        log(f"  {k}: {v}")
    import importlib.metadata as md
    lock = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"])
    (out / "env_lock.txt").write_text("\n".join(lock) + "\n", encoding="utf-8")

    R["meta"] = C.run_meta("00_check_data.py", cfg, log)
    C.write_json(out / "00_check_data.json", R)
    log(f"\n{len(R['problems'])} problem(s):")
    for p in R["problems"]:
        log(f"  - {p}")
    log(f"\nWrote {out / '00_check_data.json'} ({log.elapsed()} s)")


if __name__ == "__main__":
    main()
