"""
Data split summary.

This script summarizes the generated train/validation/test split files for
the metals and polymers datasets.

The split files are expected under the local `03_Data/00_Splits/` directory.
Generated summaries are written to local result folders that are excluded
from the public repository unless explicitly selected for release.
"""

from pathlib import Path
import json
import pandas as pd

CWD = Path.cwd()
ROOT = CWD

while not (ROOT / "03_Data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

assert (ROOT / "03_Data").exists(), f"Project root not found from {CWD}"

DATA = ROOT / "03_Data"
SPLITS = DATA / "00_Splits"
RESULTS = ROOT / "06_Results"

MP_RAW = DATA / "Metals_MP_Raw" / "mp_formation_energy_raw.parquet"
MP_CLEAN = DATA / "Metals_MP_Clean" / "mp_formation_energy_clean.parquet"

PI1M_RAW_PARQ = DATA / "Polymers_PI1M_Raw" / "pi1m_v2_raw.parquet"
PI1M_RAW_CSV = DATA / "Polymers_PI1M_Raw" / "PI1M_v2.csv"
PI1M_CLEAN = DATA / "Polymers_PI1M_Clean" / "pi1m_sa_score_clean.parquet"

MET_TRAIN = SPLITS / "metals_train_ids.parquet"
MET_VAL = SPLITS / "metals_val_ids.parquet"
MET_TEST = SPLITS / "metals_test_ids.parquet"

POL_TRAIN = SPLITS / "polymers_train_ids.parquet"
POL_VAL = SPLITS / "polymers_val_ids.parquet"
POL_TEST = SPLITS / "polymers_test_ids.parquet"

def count_rows(path: Path):
    if not path.exists():
        return None
    if path.suffix == ".parquet":
        return len(pd.read_parquet(path))
    if path.suffix == ".csv":
        return len(pd.read_csv(path))
    return None

def count_unique_ids(path: Path):
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if df.shape[1] == 1:
        return df.iloc[:, 0].nunique()
    for col in ["material_id", "mp_id", "id", "smiles", "SMILES", "polymer_id"]:
        if col in df.columns:
            return df[col].nunique()
    return len(df)


met_raw = count_rows(MP_RAW)
met_clean = count_rows(MP_CLEAN)

pol_raw = count_rows(PI1M_RAW_PARQ) if PI1M_RAW_PARQ.exists() else count_rows(PI1M_RAW_CSV)
pol_clean = count_rows(PI1M_CLEAN)

met_train = count_unique_ids(MET_TRAIN)
met_val = count_unique_ids(MET_VAL)
met_test = count_unique_ids(MET_TEST)

pol_train = count_unique_ids(POL_TRAIN)
pol_val = count_unique_ids(POL_VAL)
pol_test = count_unique_ids(POL_TEST)

summary = [
    {
        "dataset": "Metals (Materials Project)",
        "raw": met_raw,
        "cleaned": met_clean,
        "train": met_train,
        "val": met_val,
        "test": met_test,
    },
    {
        "dataset": "Polymers (PI1M)",
        "raw": pol_raw,
        "cleaned": pol_clean,
        "train": pol_train,
        "val": pol_val,
        "test": pol_test,
    },
]

df_sizes = pd.DataFrame(summary)
df_sizes


print("MP_RAW:", MP_RAW, "exists:", MP_RAW.exists())
print("MP_CLEAN:", MP_CLEAN, "exists:", MP_CLEAN.exists())
print("PI1M_RAW_PARQ:", PI1M_RAW_PARQ, "exists:", PI1M_RAW_PARQ.exists())
print("PI1M_RAW_CSV:", PI1M_RAW_CSV, "exists:", PI1M_RAW_CSV.exists())
print("PI1M_CLEAN:", PI1M_CLEAN, "exists:", PI1M_CLEAN.exists())

print("MET_TRAIN:", MET_TRAIN, "exists:", MET_TRAIN.exists())
print("MET_VAL:", MET_VAL, "exists:", MET_VAL.exists())
print("MET_TEST:", MET_TEST, "exists:", MET_TEST.exists())

print("POL_TRAIN:", POL_TRAIN, "exists:", POL_TRAIN.exists())
print("POL_VAL:", POL_VAL, "exists:", POL_VAL.exists())
print("POL_TEST:", POL_TEST, "exists:", POL_TEST.exists())


if None not in [met_train, met_val, met_test, met_clean]:
    print("Metals split sum:", met_train + met_val + met_test, "| cleaned:", met_clean)
else:
    print("Metals split check skipped due to missing files.")

if None not in [pol_train, pol_val, pol_test, pol_clean]:
    print("Polymers split sum:", pol_train + pol_val + pol_test, "| cleaned:", pol_clean)
else:
    print("Polymers split check skipped due to missing files.")


if MP_RAW.exists() and MP_CLEAN.exists():
    mp_raw_df = pd.read_parquet(MP_RAW)
    mp_clean_df = pd.read_parquet(MP_CLEAN)
    print("Metals raw cols:", mp_raw_df.columns.tolist()[:20], "...")
    print("Metals clean cols:", mp_clean_df.columns.tolist()[:20], "...")
    print("Same file?", MP_RAW.resolve() == MP_CLEAN.resolve())
else:
    print("Metals raw/clean files missing.")

if (PI1M_RAW_PARQ.exists() or PI1M_RAW_CSV.exists()) and PI1M_CLEAN.exists():
    pi_raw_df = pd.read_parquet(PI1M_RAW_PARQ) if PI1M_RAW_PARQ.exists() else pd.read_csv(PI1M_RAW_CSV)
    pi_clean_df = pd.read_parquet(PI1M_CLEAN)
    print("Polymers raw cols:", list(pi_raw_df.columns)[:20], "...")
    print("Polymers clean cols:", pi_clean_df.columns.tolist()[:20], "...")
else:
    print("Polymers raw/clean files missing.")


for domain in ["Metals", "Polymers"]:
    metrics_path = RESULTS / domain / "GIN_baseline_pyg" / "test_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        print(domain, "| MAE:", metrics.get("MAE"), "| RMSE:", metrics.get("RMSE"))
    else:
        print("Missing metrics file:", metrics_path)

