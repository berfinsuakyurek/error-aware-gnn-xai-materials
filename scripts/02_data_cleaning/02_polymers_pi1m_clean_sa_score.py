"""
PI1M polymer data cleaning.

This script cleans the raw PI1M polymer dataset for the target property
`SA Score`.

The raw input file is expected under the local `03_Data/Polymers_PI1M_Raw/`
directory, and the cleaned output is written to `03_Data/Polymers_PI1M_Clean/`.

Raw and cleaned data files are excluded from the public repository through
`.gitignore`.
"""

from pathlib import Path
import json
from datetime import datetime
import pandas as pd

PROJECT_ROOT = Path("../../")
RAW_DIR = PROJECT_ROOT / "03_Data" / "Polymers_PI1M_Raw"
CLEAN_DIR = PROJECT_ROOT / "03_Data" / "Polymers_PI1M_Clean"

INPUT_PARQUET = RAW_DIR / "pi1m_v2_raw.parquet"
OUTPUT_PARQUET = CLEAN_DIR / "pi1m_sa_score_clean.parquet"
OUTPUT_METADATA = CLEAN_DIR / "pi1m_clean_metadata.json"

assert INPUT_PARQUET.exists(), f"Input file not found: {INPUT_PARQUET}"

print("Loading:", INPUT_PARQUET)


df_raw = pd.read_parquet(INPUT_PARQUET)

print("Raw shape:", df_raw.shape)
df_raw.info()

required_columns = ["SMILES", "SA Score"]

missing_required = [c for c in required_columns if c not in df_raw.columns]
assert not missing_required, f"Missing required columns: {missing_required}"

null_counts_before = df_raw[required_columns].isnull().sum()
duplicate_smiles = int(df_raw.duplicated(subset=["SMILES"]).sum())

print("Null counts before cleaning:\n", null_counts_before)
print("Duplicate SMILES:", duplicate_smiles)


df_clean = (
    df_raw
    .dropna(subset=required_columns)
    .drop_duplicates(subset=["SMILES"])
    .copy()
)

print("Clean shape:", df_clean.shape)

assert df_clean["SMILES"].notna().all(), "SMILES contains null values after cleaning"
assert df_clean["SA Score"].notna().all(), "SA Score contains null values after cleaning"
assert df_clean["SMILES"].is_unique, "SMILES not unique after cleaning"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

df_clean.to_parquet(OUTPUT_PARQUET, index=False)

print("Saved CLEAN parquet to:", OUTPUT_PARQUET)
print("Final shape:", df_clean.shape)

metadata = {
    "source": "PI1M_v2",
    "input_file": str(INPUT_PARQUET),
    "output_file": str(OUTPUT_PARQUET),
    "cleaning_time": datetime.utcnow().isoformat(),
    "target": "SA Score",
    "required_columns": required_columns,
    "num_rows_before": int(df_raw.shape[0]),
    "num_rows_after": int(df_clean.shape[0]),
    "rows_removed": int(df_raw.shape[0] - df_clean.shape[0]),
    "duplicate_smiles_before": duplicate_smiles,
    "null_counts_before": {k: int(v) for k, v in null_counts_before.to_dict().items()},
    "columns_after": list(df_clean.columns)
}

with open(OUTPUT_METADATA, "w") as f:
    json.dump(metadata, f, indent=2)

print("Saved metadata:", OUTPUT_METADATA)
