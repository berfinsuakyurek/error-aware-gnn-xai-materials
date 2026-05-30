"""
Materials Project dataset download.

This script downloads the metals dataset from the Materials Project API
for the target property `formation_energy_per_atom`.

The Materials Project API key is read from a local `.env` file using
the environment variable `MP_API_KEY`. The `.env` file is excluded from
the public repository.
"""

QUERY_FIELDS = [
    "material_id",
    "formation_energy_per_atom",
    "formula_pretty",
]

CHUNK_SIZE = 1000
TEST_NUM_CHUNKS = 1
TEST_CHUNK_SIZE = 100


import os
from dotenv import load_dotenv

# Script/notebook location: scripts/01_data_ingestion/ or notebooks/01_data_ingestion/
# .env location: repository root
load_dotenv(dotenv_path="../../.env")

API_KEY = os.getenv("MP_API_KEY")
assert API_KEY is not None, "MP_API_KEY not found in .env"

print("API key loaded:", API_KEY is not None)


from mp_api.client import MPRester

print("MPRester import OK")


with MPRester(API_KEY) as mpr:
    docs = mpr.materials.summary.search(
        deprecated=False,
        all_fields=False,
        fields=QUERY_FIELDS,
        num_chunks=TEST_NUM_CHUNKS,
        chunk_size=TEST_CHUNK_SIZE,
    )

docs_list = list(docs)

print("Fetched docs:", len(docs_list))
print(
    docs_list[0].material_id,
    docs_list[0].formation_energy_per_atom,
    docs_list[0].formula_pretty,
)


import pandas as pd

with MPRester(API_KEY) as mpr:
    docs = mpr.materials.summary.search(
        deprecated=False,
        all_fields=False,
        fields=QUERY_FIELDS,
        chunk_size=CHUNK_SIZE,
    )

df = pd.DataFrame(
    [
        {
            "material_id": d.material_id,
            "formation_energy_per_atom": d.formation_energy_per_atom,
            "formula_pretty": d.formula_pretty,
        }
        for d in docs
    ]
)

df.head()


from pathlib import Path

out_dir = Path("../../03_Data/Metals_MP_Raw")
out_dir.mkdir(parents=True, exist_ok=True)

out_path = out_dir / "mp_formation_energy_raw.parquet"
df.to_parquet(out_path, index=False)

print("Saved to:", out_path)
print("Shape:", df.shape)
print("Unique material_id:", df["material_id"].nunique())


import json
from datetime import datetime

metadata = {
    "source": "Materials Project",
    "fields": QUERY_FIELDS,
    "chunk_size": CHUNK_SIZE,
    "download_time_utc": datetime.utcnow().isoformat(),
    "target": "formation_energy_per_atom",
    "num_rows": int(df.shape[0]),
}

meta_path = out_dir / "mp_download_metadata.json"

with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Metadata saved:", meta_path)


assert df["material_id"].is_unique, "material_id contains duplicates."
assert df["formation_energy_per_atom"].notna().all(), "Missing target values found."

print("Integrity checks passed.")

