# SDN-IDS leakage study: full re-run, stage 1

## Setup (once)

Put this folder in `D:\Works\SDN_Audit\` so that `Datasets\` sits beside `config.toml`
(or edit `data_root` in `config.toml`).

```powershell
conda create -n sdnaudit python=3.12 -y
conda activate sdnaudit
pip install -r requirements.txt
```

Optional but faster: point `cache_dir` in `config.toml` at the NVMe drive (e.g. `"C:/sdn_cache"`).
The cleaned tables need roughly 3-5 GB.

## Run, in order

```powershell
python 00_check_data.py      # ~1-3 min (SHA-256 of ~2.5 GB on the HDD)
python 01_profile.py         # ~3-6 min, peak RAM ~6 GB (CIC-IDS2017)
python 02_preprocess.py      # ~5-10 min, peak RAM ~8 GB
```

`--only insdn,cic2017` limits a run to some datasets (separate log file). `--skip-hash` skips the SHA-256 in 00.

## Send back

- `outputs/00_check_data.log`
- `outputs/01_profile/01_profile.log`
- `outputs/02_preprocess/02_preprocess.log` and `outputs/02_preprocess/manifest.json`
- any traceback

## What 02 produces (per dataset, in `cache/clean/<ds>/`)

| file | content |
|---|---|
| `X.npy` | float32 features of the kept (deduplicated, valid) flows, rows in capture order |
| `meta.parquet` | label, class index, order, timestamp, capture group / day / topology / switch group, host pair, and how many exact copies each kept vector had and across how many groups they were spread |
| `columns.json` | feature names, dropped constant columns, identifiers, classes |
| `raw.parquet` | every file row with identifiers and flags (valid, conflict, kept): for P1 and identifier probes |

## Fixed definitions (used everywhere from now on)

- **Duplicate share** = redundant exact copies removed / valid rows. Conflicting rows (same vector, more
  than one label; all copies removed) are reported separately. The v11 paper and v1 kit definitions are
  also written, labelled `legacy_*`, for comparison.
- **Exact duplicate** = identical float32 feature vectors (what the models see). Counts at float64 are
  reported too; the v1 reference counts are checked at the precision the v1 kit used.
- **Kept copy** = the earliest in capture order.
- **Capture order**: InSDN/ASEADOS timestamp (all formats parsed), then file, then row; CIC-IDS2017 day
  (file) then row; LAN-SDN-NIDS and SDN-DDoS file row order (no timestamps).
- No statistic (scaling, log transform, PCA, GMM, thresholds) is fitted in stage 1.
