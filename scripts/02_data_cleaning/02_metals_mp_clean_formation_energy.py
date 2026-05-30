"""
Materials Project metals data cleaning.

This script cleans the raw Materials Project metals dataset for the target
property `formation_energy_per_atom`.

The raw input file is expected under the local `03_Data/Metals_MP_Raw/`
directory, and the cleaned output is written to `03_Data/Metals_MP_Clean/`.

Raw and cleaned data files are excluded from the public repository through
`.gitignore`.
"""

from pathlib import Path
import json
from datetime import datetime
import pandas as pd

PROJECT_ROOT = Path("../../")
RAW_DIR = PROJECT_ROOT / "03_Data" / "Metals_MP_Raw"
CLEAN_DIR = PROJECT_ROOT / "03_Data" / "Metals_MP_Clean"

INPUT_PARQUET = RAW_DIR / "mp_formation_energy_raw.parquet"
OUTPUT_PARQUET = CLEAN_DIR / "mp_formation_energy_clean.parquet"
OUTPUT_METADATA = CLEAN_DIR / "mp_clean_metadata.json"

assert INPUT_PARQUET.exists(), f"Input file not found: {INPUT_PARQUET}"

print("Loading:", INPUT_PARQUET)

df_raw = pd.read_parquet(INPUT_PARQUET)

print("Raw shape:", df_raw.shape)
df_raw.info()


required_columns = ["material_id", "formation_energy_per_atom"]
missing_required = [col for col in required_columns if col not in df_raw.columns]
assert not missing_required, f"Missing required columns: {missing_required}"

null_counts_before = df_raw[required_columns].isnull().sum()
duplicate_material_ids = int(df_raw.duplicated(subset=["material_id"]).sum())

print("Null counts before cleaning:\n", null_counts_before)
print("Duplicate material_id count:", duplicate_material_ids)

assert duplicate_material_ids == 0, "Duplicate material_id values found in raw dataset"

df_clean = df_raw.dropna(subset=required_columns).copy()

print("Clean shape:", df_clean.shape)

assert df_clean["material_id"].notna().all(), "material_id contains null values after cleaning"
assert df_clean["formation_energy_per_atom"].notna().all(), "formation_energy_per_atom contains null values after cleaning"
assert df_clean["material_id"].is_unique, "material_id is not unique after cleaning"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
df_clean.to_parquet(OUTPUT_PARQUET, index=False)

print("Saved CLEAN parquet to:", OUTPUT_PARQUET)
print("Final shape:", df_clean.shape)

metadata = {
    "source": "Materials Project",
    "input_file": str(INPUT_PARQUET),
    "output_file": str(OUTPUT_PARQUET),
    "cleaning_time": datetime.utcnow().isoformat(),
    "target": "formation_energy_per_atom",
    "required_columns": required_columns,
    "num_rows_before": int(df_raw.shape[0]),
    "num_rows_after": int(df_clean.shape[0]),
    "num_rows_removed": int(df_raw.shape[0] - df_clean.shape[0]),
    "duplicate_material_id_count_before": duplicate_material_ids,
    "null_counts_before": {k: int(v) for k, v in null_counts_before.to_dict().items()},
    "columns_after": list(df_clean.columns),
}

with open(OUTPUT_METADATA, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Saved metadata to:", OUTPUT_METADATA)
