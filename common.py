"""Shared helpers for the SDN-IDS re-run: config, dataset specs, raw reading, label maps,
timestamp parsing, row hashing, environment capture and JSON output.

No absolute paths: everything comes from config.toml."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or newer is required (config is read with tomllib).")
import tomllib

PROJECT = Path(__file__).resolve().parent
PIPELINE_VERSION = "2.0.0-dev"
DATASET_ORDER = ["insdn", "lan", "aseados", "cic2017", "sdnddos", "sdnflow"]

# --------------------------------------------------------------------------------------------
# Reference values: SHA-256 from the v1.0.0 audit kit (expected.json), counts from the handoff.
REF_SHA256 = {
    "Normal_data.csv": "75c5ea5e3526c9500e3d73cbdb11b99ff3fbfb8dac8dff8c39e9dd35d60556b3",
    "OVS.csv": "8b218c16769dea961028d511928e7da139302afe341cea29dd65e526d580e092",
    "metasploitable-2.csv": "5cc80c7b5707bf92d3ea501a9af8b488cc4680f0a5b29b5b608e92bbe6e297a7",
    "FULL_SDN_NIDS.csv": "3e84beeb9afbe806fceb35ad180d77455ac2d6a0ce13fad3b72d342d16a4b56d",
    "ASEADOS_SDN_IoT.csv": "0faf2b7d5d8fad3469880d6cff4a59a14dce0fa2deb383d9c49ba047ad06779d",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000",
    "Monday-WorkingHours.pcap_ISCX.csv": "852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851",
    "Wednesday-workingHours.pcap_ISCX.csv": "893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a",
    "SDN-DDoS_Traffic_Dataset.csv": "02e38ee594ccb396b3560a9561166463ee096f33f1990d95ae39edf0f1dbcfcf",
}
# file_rows: data rows in the CSV files. valid_rows: after dropped classes and NaN/inf rows.
# precision: the float precision at which the v1 kit hashed rows (CIC was cast to float32 first).
# None = not stated in the reference material.
REF_COUNTS = {
    "insdn":   {"file_rows": 343_889,   "valid_rows": 343_889,   "conflicting_rows": 207,    "kept": 184_667,   "precision": "float64"},
    "lan":     {"file_rows": 1_125_059, "valid_rows": None,      "conflicting_rows": 199,    "kept": 1_103_558, "precision": "float64"},
    "aseados": {"file_rows": 457_044,   "valid_rows": 456_974,   "conflicting_rows": 3_698,  "kept": 425_403,   "precision": "float64"},
    # 2,830,743 file rows = 2,830,696 (handoff, after dropping 47 Heartbleed/Infiltration rows) + 47
    "cic2017": {"file_rows": 2_830_743, "valid_rows": 2_827_829, "conflicting_rows": 82_704, "kept": 2_198_339, "precision": "float32"},
    "sdnddos": {"file_rows": 1_048_575, "valid_rows": 1_048_575, "conflicting_rows": 0,      "kept": 1_048_575, "precision": "float64"},
}

# --------------------------------------------------------------------------------------------
# Dataset semantics (what each column means). File locations live in config.toml.
INSDN_MAP = {"normal": "Normal", "dos": "DoS", "ddos": "DDoS", "probe": "Probe", "bfa": "BFA",
             "web-attack": "Web-Attack", "botnet": "BOTNET", "u2r": "U2R"}
CIC_MAP = {"BENIGN": "Benign", "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS",
           "DoS Slowhttptest": "DoS", "DDoS": "DDoS", "PortScan": "PortScan", "FTP-Patator": "BruteForce",
           "SSH-Patator": "BruteForce", "Bot": "Bot"}          # "Web Attack*" -> WebAttack; others dropped
CIC_DAY_ORDER = ["monday", "tuesday", "wednesday", "thursday-workinghours-morning",
                 "thursday-workinghours-afternoon", "friday-workinghours-morning",
                 "friday-workinghours-afternoon-portscan", "friday-workinghours-afternoon-ddos"]
TIME_FORMATS = {
    # InSDN stores two formats in one column; parsing only one silently loses ~85k OVS rows.
    "insdn": ["%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"],
    "aseados": ["%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
                "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"],
}

SPEC = {
    "insdn": dict(name="InSDN", label="Label",
                  ident=["Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp"],
                  drop=[], cat=[], keys=[], encoding=None, src="Src IP", dst="Dst IP", time="Timestamp",
                  classes=["Normal", "DoS", "DDoS", "Probe", "BFA", "Web-Attack", "BOTNET", "U2R"], benign="Normal"),
    "lan": dict(name="LAN-SDN-NIDS", label="label", ident=[], drop=[],
                cat=["last_layer", "eth_type", "OFpredominant_type"], keys=["topology"], encoding=None,
                classes=["Normal", "DDoS", "PortScan", "Hijack", "Injection", "Linkfab"], benign="Normal"),
    "aseados": dict(name="ASEADOS-SDN-IoT", label="Label",
                    ident=["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"],
                    drop=[], cat=[], keys=[], encoding=None, src="Src IP", dst="Dst IP", time="Timestamp",
                    classes=["Benign", "Dos", "DDoS", "Bot", "Prob"], benign="Benign"),
    "cic2017": dict(name="CIC-IDS2017", label="Label", ident=["Destination Port"], drop=["Fwd Header Length.1"],
                    cat=[], keys=[], encoding="latin1",
                    classes=["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"], benign="Benign"),
    "sdnddos": dict(name="SDN-DDoS Traffic", label="label", ident=["switch", "host", "src_ip", "dst_ip"],
                    drop=[], cat=["Protocol"], keys=[], encoding=None, src="src_ip", dst="dst_ip",
                    classes=["Benign", "DDoS"], benign="Benign"),
    # SDNFlow (Buzzio-Garcia et al., IEEE Access 2024): schema not yet confirmed. Label, identifier and
    # key columns are detected automatically (generic=True) unless config.toml sets them explicitly.
    "sdnflow": dict(name="SDNFlow", label=None, ident=[], drop=[], cat=[], keys=[], encoding=None,
                    classes=[], benign=None, generic=True),
}
GENERIC_TIME_FORMATS = TIME_FORMATS["aseados"] + ["%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S"]
LABEL_NAMES = ["label", "class", "attack", "attack_type", "attack_cat", "category", "target", "type"]
# A column is an identifier when ALL tokens of its name are identifier words (e.g. ip_src, tp_dst, in_port,
# dpid, flow_id, timestamp). "port_rx_bytes" or "flow_duration" stay features.
ID_TOKENS = {"ip", "ipv4", "ipv6", "src", "dst", "source", "destination", "mac", "port", "id", "dpid", "datapath",
             "timestamp", "time", "date", "datetime", "cookie", "switch", "sw", "host", "in", "eth", "addr",
             "address", "flow", "no", "nw", "tp", "dl", "num", "number", "table", "priority"}
BENIGN_WORDS = ("normal", "benign")

ID_HINTS = ("ip", "port", "id", "time", "stamp", "date", "switch", "host", "src", "dst", "mac", "addr", "dpid", "seq")


# --------------------------------------------------------------------------------------------
def load_config(path=None) -> dict:
    p = Path(path) if path else PROJECT / "config.toml"
    raw = p.read_bytes()
    cfg = tomllib.loads(raw.decode("utf-8"))
    base = p.resolve().parent
    for k in ("data_root", "cache_dir", "out_dir"):
        v = Path(os.path.expandvars(str(cfg["paths"][k]))).expanduser()
        cfg["paths"][k] = v if v.is_absolute() else (base / v)
    cfg["_config_path"] = str(p.resolve())
    cfg["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    return cfg


def enabled(cfg) -> list[str]:
    return [d for d in DATASET_ORDER if cfg["datasets"].get(d, {}).get("enabled", False)]


def files(cfg, ds) -> list[Path]:
    root = cfg["paths"]["data_root"]
    return [root / f for f in cfg["datasets"][ds]["files"]]


def spec(cfg, ds) -> dict:
    s = dict(SPEC[ds])
    c = cfg["datasets"].get(ds, {})
    for k in ("label", "src", "dst", "time", "benign", "encoding"):      # explicit settings win
        if c.get(k) not in (None, ""):
            s[k] = c[k]
    for k in ("cat", "keys", "classes", "time_formats"):
        if c.get(k):
            s[k] = list(c[k])
    if c.get("label_map"):
        s["label_map"] = dict(c["label_map"])
    s["auto_identifiers"] = c.get("auto_identifiers", bool(s.get("generic")))
    s["ident"] = list(s["ident"]) + [x for x in c.get("extra_identifiers", []) if x not in s["ident"]]
    s["drop"] = list(s["drop"]) + [x for x in c.get("extra_drop", []) if x not in s["drop"]]
    return s


def dataset_config_hash(cfg, ds) -> str:
    """Hash of everything in config.toml that changes a dataset's cleaned table."""
    blob = json.dumps({"dataset": cfg["datasets"].get(ds, {}), "preprocess": cfg.get("preprocess", {}),
                       "version": PIPELINE_VERSION}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def out_dir(cfg, *parts) -> Path:
    p = Path(cfg["paths"]["out_dir"], *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir(cfg, *parts) -> Path:
    p = Path(cfg["paths"]["cache_dir"], *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------------------------
class Log:
    """Print and write to a log file at the same time."""

    def __init__(self, path: Path):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        self.f = open(path, "w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def elapsed(self) -> float:
        return round(time.time() - self.t0, 1)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else (None if math.isnan(f) else ("inf" if f > 0 else "-inf"))
    if isinstance(o, (Path,)):
        return str(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return None if pd.isna(o) else o.isoformat()
    if o is None or isinstance(o, (str, int)):
        return o
    if o is pd.NaT:
        return None
    return str(o)


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=1, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def sha256_file(p: Path, block=1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def env_info(with_torch=False) -> dict:
    import importlib.metadata as md
    pk = {}
    for name in ["numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "psutil", "torch", "faiss-cpu", "faiss-gpu"]:
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(), "packages": pk}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info.update(ram_gb=round(vm.total / 2**30, 1), ram_available_gb=round(vm.available / 2**30, 1),
                    physical_cores=psutil.cpu_count(logical=False))
    except ImportError:
        info["note"] = "psutil not installed: RAM not reported"
    if with_torch:
        try:
            import torch
            t = {"version": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
                 "cuda_build": torch.version.cuda}
            if torch.cuda.is_available():
                pr = torch.cuda.get_device_properties(0)
                t.update(device=pr.name, vram_gb=round(pr.total_memory / 2**30, 2), capability=f"{pr.major}.{pr.minor}")
            info["torch"] = t
        except Exception as e:  # not installed yet is fine at this stage
            info["torch"] = {"error": f"{type(e).__name__}: {e}"}
    return info


def run_meta(script: str, cfg: dict, log: Log | None = None) -> dict:
    return {"script": script, "pipeline_version": PIPELINE_VERSION,
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_path": cfg["_config_path"], "config_sha256": cfg["_config_sha256"],
            "runtime_s": log.elapsed() if log else None, "env": env_info()}


# --------------------------------------------------------------------------------------------
def read_csv(path: Path, encoding=None, **kw) -> tuple[pd.DataFrame, str]:
    """Read a CSV with stripped column names. Falls back to latin1 if the declared encoding fails."""
    enc = encoding or "utf-8-sig"
    try:
        df = pd.read_csv(path, low_memory=False, encoding=enc, **kw)
    except UnicodeDecodeError:
        enc = "latin1"
        df = pd.read_csv(path, low_memory=False, encoding=enc, **kw)
    df.columns = [str(c).strip() for c in df.columns]
    return df, enc


def map_labels(ds: str, raw: pd.Series, label_map: dict | None = None) -> pd.Series:
    """Canonical class names; NaN = row belongs to a class that is dropped (CIC Heartbleed/Infiltration).
    A label_map from config.toml (e.g. SDNFlow 0/1 -> Benign/Attack) takes precedence."""
    s = raw.astype(str).str.strip()
    if label_map:
        s = s.str.replace(r"\.0+$", "", regex=True)          # "1.0" -> "1"
        return s.map({str(k): v for k, v in label_map.items()})
    if ds == "insdn":
        return s.map(lambda v: INSDN_MAP.get(v.lower(), v))
    if ds == "cic2017":
        out = s.map(CIC_MAP)
        out[s.str.startswith("Web Attack")] = "WebAttack"
        return out
    if ds == "sdnddos":
        return pd.to_numeric(s, errors="coerce").map({0: "Benign", 1: "DDoS"})
    return s.where(raw.notna(), np.nan)


def cic_day_index(fname: str) -> int:
    f = Path(fname).name.lower()
    for i, k in enumerate(CIC_DAY_ORDER):
        if f.startswith(k):
            return i
    raise ValueError(f"Cannot place CIC-IDS2017 file in the capture order: {fname}")


def parse_time(s: pd.Series, formats: list[str]) -> tuple[pd.Series, np.ndarray]:
    """Try each explicit format on the still-unparsed values. Returns (datetime series, format index; -1 = unparsed)."""
    s = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    fmt = np.full(len(s), -1, np.int8)
    for i, f in enumerate(formats):
        todo = np.where(fmt < 0)[0]
        if len(todo) == 0:
            break
        t = pd.to_datetime(s.iloc[todo], format=f, errors="coerce")
        ok = t.notna().values
        if ok.any():
            out.iloc[todo[ok]] = t.values[ok]
            fmt[todo[ok]] = i
    return out, fmt


def to_seconds(t: pd.Series) -> np.ndarray:
    return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64, na_value=np.nan)


def day_month_evidence(s: pd.Series) -> dict:
    """Is the date dd/mm or mm/dd? Count values whose first or second field exceeds 12."""
    m = s.astype(str).str.extract(r"^\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})")
    a, b = pd.to_numeric(m[0], errors="coerce"), pd.to_numeric(m[1], errors="coerce")
    return {"n_matched_d_m_y_pattern": int(a.notna().sum()), "first_field_gt12": int((a > 12).sum()),
            "second_field_gt12": int((b > 12).sum())}


INF_STR = {"inf": np.inf, "+inf": np.inf, "infinity": np.inf, "+infinity": np.inf, "-inf": -np.inf, "-infinity": -np.inf}
NA_STR = {"", "nan", "na", "n/a", "null", "none"}


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """float64 frame. Infinity strings become +/-inf; other non-numeric strings become NaN and are counted."""
    out, nonnum = {}, {}
    for c in cols:
        col = df[c]
        if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
            out[c] = col.astype(np.float64).to_numpy()
            continue
        s = col.astype(str).str.strip()
        low = s.str.lower()
        v = pd.to_numeric(s, errors="coerce")
        inf = low.map(INF_STR)
        v = v.where(inf.isna(), inf)
        bad = v.isna() & ~low.isin(NA_STR) & col.notna()
        if bad.any():
            nonnum[c] = {"n": int(bad.sum()), "examples": s[bad].unique()[:5].tolist()}
        out[c] = v.astype(np.float64).to_numpy()
    return pd.DataFrame(out, index=df.index), nonnum


def feature_candidates(df: pd.DataFrame, sp: dict) -> tuple[list[str], list[str]]:
    """Columns that are not label/identifier/drop/categorical/key. Returns (features, auto-excluded index columns)."""
    excl = set(sp["ident"]) | set(sp["drop"]) | set(sp["cat"]) | set(sp["keys"])
    if sp.get("label"):
        excl.add(sp["label"])
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    feats = [c for c in df.columns if c not in excl and c not in unnamed and not c.startswith("_")]
    return feats, unnamed


def hash_rows(F: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Two independent 64-bit row hashes (128 bits together). -0.0 is folded into 0.0 first."""
    F = F + 0.0
    a = pd.util.hash_pandas_object(F, index=False, hash_key="sdnaudit-key-A01").to_numpy()
    b = pd.util.hash_pandas_object(F, index=False, hash_key="sdnaudit-key-B02").to_numpy()
    return a, b


def vector_ids(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return pd.DataFrame({"a": a, "b": b}).groupby(["a", "b"], sort=False).ngroup().to_numpy()


def host_pair_codes(src: pd.Series, dst: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """Unordered src-dst pair -> integer code (and the pair strings, indexed by code)."""
    s, d = src.astype(str).str.strip().to_numpy(), dst.astype(str).str.strip().to_numpy()
    lo, hi = np.where(s <= d, s, d), np.where(s <= d, d, s)
    codes, uniq = pd.factorize(pd.Series(lo, dtype=object) + "|" + pd.Series(hi, dtype=object))
    return codes.astype(np.int64), uniq


def eff_n(counts) -> float:
    """Effective number of groups (inverse Simpson): small = flows concentrated in few groups."""
    p = np.asarray(counts, float)
    p = p[p > 0] / p.sum() if p.sum() > 0 else p
    return float(1.0 / np.sum(p ** 2)) if len(p) else 0.0


# --------------------------------------------------------------------------------------------
# Generic datasets (SDNFlow): label / identifier detection
def name_tokens(name: str) -> list[str]:
    import re
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def resolve_label(columns, sp) -> tuple[str | None, list[str]]:
    """Configured label column, else the best candidate by name. Returns (column or None, candidates)."""
    cols = [c for c in columns if not c.startswith("_")]
    if sp.get("label") and sp["label"] in cols:
        return sp["label"], [sp["label"]]
    low = {c.lower(): c for c in cols}
    cands = [low[n] for n in LABEL_NAMES if n in low]
    cands += [c for c in cols if c not in cands and any(h in c.lower() for h in ("label", "class", "attack"))]
    return (cands[0] if cands else None), cands


def label_from_file(fname: str) -> str:
    f = Path(fname).stem.lower()
    return "Normal" if any(w in f for w in BENIGN_WORDS) else "Attack"


def auto_identifier_columns(df: pd.DataFrame, cols: list[str]) -> dict:
    """Columns to treat as identifiers in a generic dataset: name made only of identifier words,
    or mostly non-numeric values (addresses, timestamps, strings). Returns {column: reason}."""
    out = {}
    for c in cols:
        t = name_tokens(c)
        if t and all(x in ID_TOKENS for x in t):
            out[c] = "name made of identifier words"
            continue
        x = df[c]
        if not (pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x)):
            num = pd.to_numeric(x.astype(str).str.strip(), errors="coerce")
            if num.notna().mean() < 0.99:
                out[c] = "non-numeric values"
    return out


def time_formats(sp: dict, ds: str) -> list[str]:
    return sp.get("time_formats") or TIME_FORMATS.get(ds) or GENERIC_TIME_FORMATS


def order_classes(labels, sp) -> list[str]:
    """Class order: configured list (present ones), then extras; benign-like class first when no list is set."""
    present = sorted({str(v) for v in labels})
    if sp.get("classes"):
        return [c for c in sp["classes"] if c in present] + [c for c in present if c not in sp["classes"]]
    ben = [c for c in present if c.lower() in BENIGN_WORDS or (sp.get("benign") and c == sp["benign"])]
    return ben + [c for c in present if c not in ben]


def commit_gb():
    """Windows commit charge: (free GB, limit GB) = what programs may still reserve (RAM + paging file).
    Returns (None, None) on other systems. Memory errors on Windows happen when this runs out, even with RAM free."""
    if os.name != "nt":
        return None, None
    import ctypes
    from ctypes import wintypes

    class PI(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                    ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                    ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                    ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                    ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                    ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD)]
    pi = PI()
    pi.cb = ctypes.sizeof(pi)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
        return None, None
    g = pi.PageSize / 2**30
    return (pi.CommitLimit - pi.CommitTotal) * g, pi.CommitLimit * g