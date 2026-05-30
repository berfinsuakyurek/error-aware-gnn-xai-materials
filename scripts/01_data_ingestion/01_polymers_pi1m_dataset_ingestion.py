"""
PI1M polymer dataset ingestion.

This script ingests the local PI1M CSV file and prepares the raw polymer
dataset for downstream cleaning.

The raw PI1M file is not included in this public repository. Users should
obtain the dataset from its original source and place it under the local
data directory configured for this project.
"""

from pathlib import Path
import json
from datetime import datetime
import pandas as pd

PROJECT_ROOT = Path("../../")
DATA_DIR = PROJECT_ROOT / "03_Data" / "Polymers_PI1M_Raw"

INPUT_CSV = DATA_DIR / "PI1M_v2.csv"
OUTPUT_PARQUET = DATA_DIR / "pi1m_v2_raw.parquet"
OUTPUT_METADATA = DATA_DIR / "pi1m_download_metadata.json"

REQUIRED_COLUMNS = ["SMILES", "SA Score"]

assert INPUT_CSV.exists(), f"Input file not found: {INPUT_CSV}"

print("Loading:", INPUT_CSV)

df_raw = pd.read_csv(INPUT_CSV)

print("shape:", df_raw.shape)
print("columns:", list(df_raw.columns))
df_raw.head()


missing_required = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
assert not missing_required, f"Missing required columns: {missing_required}"

null_counts = df_raw.isnull().sum()
duplicate_rows = int(df_raw.duplicated().sum())
unique_smiles = int(df_raw["SMILES"].nunique())

print("nulls:\n", null_counts)
print("duplicate rows:", duplicate_rows)
print("unique SMILES:", unique_smiles)
print("SA Score stats:\n", df_raw["SA Score"].describe())

# %%
assert df_raw["SMILES"].notna().all(), "SMILES column contains null values"
assert df_raw["SA Score"].notna().all(), "SA Score column contains null values"


DATA_DIR.mkdir(parents=True, exist_ok=True)
df_raw.to_parquet(OUTPUT_PARQUET, index=False)

print("Saved RAW parquet to:", OUTPUT_PARQUET)
print("shape:", df_raw.shape)


metadata = {
    "source": "PI1M_v2",
    "input_file": str(INPUT_CSV),
    "output_file": str(OUTPUT_PARQUET),
    "download_time": datetime.utcnow().isoformat(),
    "target": "SA Score",
    "smiles_column": "SMILES",
    "num_rows": int(df_raw.shape[0]),
    "num_columns": int(df_raw.shape[1]),
    "duplicate_rows": duplicate_rows,
    "unique_smiles": unique_smiles,
    "columns": list(df_raw.columns),
}

with open(OUTPUT_METADATA, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Saved metadata to:", OUTPUT_METADATA)
