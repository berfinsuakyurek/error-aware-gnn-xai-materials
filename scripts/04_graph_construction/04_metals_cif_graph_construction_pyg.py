"""
Metals CIF graph construction for PyTorch Geometric.

This script constructs graph representations for metals using crystal
structure information associated with the Materials Project dataset.

The workflow uses Materials Project identifiers, CIF/structure information,
and pymatgen-based neighbor analysis to prepare graph data for downstream
GIN and GCN model training.

Generated graph files are written to local data directories under `03_Data/`
and are excluded from the public repository through `.gitignore`.
"""

import os
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from mp_api.client import MPRester
from pymatgen.core import Structure
from pymatgen.analysis.local_env import CrystalNN

SEED = 42
BATCH_SIZE = 50
SLEEP_BETWEEN = 0.20
MAX_RETRIES = 5
SHARD_SIZE = 10_000

random.seed(SEED)
np.random.seed(SEED)

def find_project_root(cwd: Path) -> Path:
    for p in [cwd] + list(cwd.parents):
        if (p / "03_Data" / "00_Splits").exists():
            return p
    raise FileNotFoundError(f"PROJECT_ROOT not found from {cwd}")

CWD = Path.cwd().resolve()
PROJECT_ROOT = find_project_root(CWD)
DATA_ROOT = PROJECT_ROOT / "03_Data"
SPLIT_ROOT = DATA_ROOT / "00_Splits"

METALS_RAW_DIR = DATA_ROOT / "Metals_MP_Raw"
METALS_CLEAN_DIR = DATA_ROOT / "Metals_MP_Clean"
OUT_ROOT = DATA_ROOT / "Metals_MP_Features" / "PyGGraph_CIF"

CIF_DIR = METALS_RAW_DIR / "cif"
TRAIN_OUT = OUT_ROOT / "train"
VAL_OUT = OUT_ROOT / "val"
TEST_OUT = OUT_ROOT / "test"

for d in [CIF_DIR, TRAIN_OUT, VAL_OUT, TEST_OUT]:
    d.mkdir(parents=True, exist_ok=True)

ID_COL = "material_id"
Y_COL = "formation_energy_per_atom"

METALS_TRAIN_IDS = SPLIT_ROOT / "metals_train_ids.parquet"
METALS_VAL_IDS = SPLIT_ROOT / "metals_val_ids.parquet"
METALS_TEST_IDS = SPLIT_ROOT / "metals_test_ids.parquet"

for p in [METALS_TRAIN_IDS, METALS_VAL_IDS, METALS_TEST_IDS]:
    assert p.exists(), f"Missing split file: {p}"

clean_candidates = sorted(METALS_CLEAN_DIR.glob("*.parquet"))
assert clean_candidates, f"No clean parquet found in {METALS_CLEAN_DIR}"
CLEAN_PATH = clean_candidates[0]

df = pd.read_parquet(CLEAN_PATH)
df[ID_COL] = df[ID_COL].astype(str)

train_ids = pd.read_parquet(METALS_TRAIN_IDS)[ID_COL].astype(str)
val_ids = pd.read_parquet(METALS_VAL_IDS)[ID_COL].astype(str)
test_ids = pd.read_parquet(METALS_TEST_IDS)[ID_COL].astype(str)

df_train = df[df[ID_COL].isin(set(train_ids))].copy()
df_val = df[df[ID_COL].isin(set(val_ids))].copy()
df_test = df[df[ID_COL].isin(set(test_ids))].copy()

assert set(df_train[ID_COL]).isdisjoint(set(df_val[ID_COL]))
assert set(df_train[ID_COL]).isdisjoint(set(df_test[ID_COL]))
assert set(df_val[ID_COL]).isdisjoint(set(df_test[ID_COL]))


MP_API_KEY = os.getenv("MP_API_KEY")
assert MP_API_KEY is not None and len(MP_API_KEY) > 10, "MP_API_KEY not found"


all_ids = pd.concat([train_ids, val_ids, test_ids]).unique().tolist()

def structure_to_cif_str(structure):
    return structure.to(fmt="cif")

failed_downloads = []
existing = set(p.stem for p in CIF_DIR.glob("*.cif"))
todo = [mid for mid in all_ids if mid not in existing]

with MPRester(MP_API_KEY) as mpr:
    for i in tqdm(range(0, len(todo), BATCH_SIZE), desc="Downloading CIF batches"):
        batch_ids = todo[i:i+BATCH_SIZE]
        docs = []
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                docs = mpr.materials.summary.search(
                    material_ids=batch_ids,
                    fields=["material_id", "structure"],
                )
                break
            except Exception as e:
                if attempt == MAX_RETRIES:
                    failed_downloads.extend(batch_ids)
                else:
                    wait = (2 ** attempt) + random.random()
                    time.sleep(wait)

        for d in docs:
            mid = str(d.material_id)
            if d.structure is None:
                failed_downloads.append(mid)
                continue
            cif_path = CIF_DIR / f"{mid}.cif"
            if cif_path.exists():
                continue
            try:
                cif_path.write_text(structure_to_cif_str(d.structure))
            except Exception:
                failed_downloads.append(mid)

        time.sleep(SLEEP_BETWEEN)


cnn = CrystalNN()

def structure_to_record(structure: Structure, y_value: float, mid: str):
    Z = np.array([site.specie.Z for site in structure.sites], dtype=np.int64).reshape(-1, 1)

    edges = set()
    for i in range(len(structure)):
        try:
            neighs = cnn.get_nn_info(structure, i)
        except Exception:
            neighs = []
        for n in neighs:
            j = int(n["site_index"])
            edges.add((i, j))
            edges.add((j, i))

    if not edges:
        edges = {(i, i) for i in range(len(structure))}

    edge_index = np.array(list(edges), dtype=np.int64).T.tolist()

    return {
        "material_id": mid,
        "y": float(y_value),
        "x": Z.tolist(),
        "edge_index": edge_index,
    }

def write_shards(split_name, split_df, out_dir):
    ids = split_df[ID_COL].astype(str).tolist()
    ys = split_df[Y_COL].astype(float).tolist()

    pairs = []
    missing_cif = 0
    failed_graphs = 0
    written = 0

    for mid, yv in zip(ids, ys):
        if (CIF_DIR / f"{mid}.cif").exists():
            pairs.append((mid, yv))
        else:
            missing_cif += 1

    n = len(pairs)
    n_shards = math.ceil(n / SHARD_SIZE)

    for shard_i in range(n_shards):
        shard_path = out_dir / f"graphs_{shard_i:05d}.jsonl"
        row_start = shard_i * SHARD_SIZE
        row_end = min((shard_i + 1) * SHARD_SIZE, n)

        with shard_path.open("w", encoding="utf-8") as f:
            for mid, yv in tqdm(pairs[row_start:row_end], desc=f"{split_name} shard {shard_i:05d}"):
                try:
                    structure = Structure.from_file(CIF_DIR / f"{mid}.cif")
                    rec = structure_to_record(structure, yv, mid)
                    f.write(json.dumps(rec) + "\n")
                    written += 1
                except Exception:
                    failed_graphs += 1

    return {
        "split": split_name,
        "n_input": len(ids),
        "n_with_cif": n,
        "missing_cif": missing_cif,
        "written_graphs": written,
        "failed_graphs": failed_graphs,
        "n_shards": n_shards,
    }

train_stats = write_shards("train", df_train, TRAIN_OUT)
val_stats = write_shards("val", df_val, VAL_OUT)
test_stats = write_shards("test", df_test, TEST_OUT)

metadata = {
    "seed": SEED,
    "graph_method": "CrystalNN",
    "node_features": ["atomic_number"],
    "clean_input_file": str(CLEAN_PATH),
    "split_root": str(SPLIT_ROOT),
    "cif_dir": str(CIF_DIR),
    "output_root": str(OUT_ROOT),
    "shard_size": SHARD_SIZE,
    "download": {
        "batch_size": BATCH_SIZE,
        "sleep_between": SLEEP_BETWEEN,
        "max_retries": MAX_RETRIES,
        "failed_downloads": sorted(set(failed_downloads)),
    },
    "splits": {
        "train": train_stats,
        "val": val_stats,
        "test": test_stats,
    },
}

with open(OUT_ROOT / "metals_graph_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Saved metadata:", OUT_ROOT / "metals_graph_metadata.json")
print("DONE")
