"""
Leakage-safe train/validation/test split generation.

This script creates fixed train, validation, and test splits for the metals
and polymers datasets using a fixed random seed.

The split files are written under the local `03_Data/00_Splits/` directory.
These split files are excluded from the public repository but are required
for reproducing the reported experiments.
"""

from pathlib import Path
import json
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.10
VAL_SIZE = 0.10  # fraction of full dataset

# Robust project root discovery
CWD = Path.cwd()
ROOT = CWD
while not (ROOT / "03_Data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

assert (ROOT / "03_Data").exists(), f"Project root not found from {CWD}"

DATA_ROOT = ROOT / "03_Data"
SPLIT_ROOT = DATA_ROOT / "00_Splits"
SPLIT_ROOT.mkdir(parents=True, exist_ok=True)

print("DATA_ROOT:", DATA_ROOT)
print("SPLIT_ROOT:", SPLIT_ROOT)

METALS_CLEAN_PATH = DATA_ROOT / "Metals_MP_Clean" / "mp_formation_energy_clean.parquet"
POLYMERS_CLEAN_PATH = DATA_ROOT / "Polymers_PI1M_Clean" / "pi1m_sa_score_clean.parquet"

assert METALS_CLEAN_PATH.exists(), f"Missing file: {METALS_CLEAN_PATH}"
assert POLYMERS_CLEAN_PATH.exists(), f"Missing file: {POLYMERS_CLEAN_PATH}"

metals_df = pd.read_parquet(METALS_CLEAN_PATH)
polymers_df = pd.read_parquet(POLYMERS_CLEAN_PATH)

print("Metals shape:", metals_df.shape)
print("Polymers shape:", polymers_df.shape)
print("Metals columns:", list(metals_df.columns))
print("Polymers columns:", list(polymers_df.columns))

METALS_ID_COL = "material_id"
METALS_TARGET_COL = "formation_energy_per_atom"

POLYMERS_ID_COL = "SMILES"
POLYMERS_TARGET_COL = "SA Score"


def validate_contract(df, id_col, target_col, name):
    assert id_col in df.columns, f"{name}: missing ID column: {id_col}"
    assert target_col in df.columns, f"{name}: missing target column: {target_col}"
    assert df[id_col].notna().all(), f"{name}: null IDs"
    assert df[target_col].notna().all(), f"{name}: null targets"
    assert df[id_col].is_unique, f"{name}: IDs not unique"
    print(f"{name}: contract OK | n={len(df)}")

validate_contract(metals_df, METALS_ID_COL, METALS_TARGET_COL, "Metals")
validate_contract(polymers_df, POLYMERS_ID_COL, POLYMERS_TARGET_COL, "Polymers")


def make_splits(df, id_col, target_col, seed=42, test_size=0.10, val_size=0.10):
    df_min = df[[id_col, target_col]].copy()

    trainval, test = train_test_split(
        df_min,
        test_size=test_size,
        random_state=seed,
        shuffle=True
    )

    val_frac_of_trainval = val_size / (1.0 - test_size)
    train, val = train_test_split(
        trainval,
        test_size=val_frac_of_trainval,
        random_state=seed,
        shuffle=True
    )

    return train, val, test

m_train, m_val, m_test = make_splits(
    metals_df, METALS_ID_COL, METALS_TARGET_COL,
    seed=SEED, test_size=TEST_SIZE, val_size=VAL_SIZE
)

p_train, p_val, p_test = make_splits(
    polymers_df, POLYMERS_ID_COL, POLYMERS_TARGET_COL,
    seed=SEED, test_size=TEST_SIZE, val_size=VAL_SIZE
)

print("Metals splits:", len(m_train), len(m_val), len(m_test))
print("Polymers splits:", len(p_train), len(p_val), len(p_test))

def assert_disjoint(train_ids, val_ids, test_ids, name):
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    assert train_set.isdisjoint(val_set), f"{name}: train/val overlap"
    assert train_set.isdisjoint(test_set), f"{name}: train/test overlap"
    assert val_set.isdisjoint(test_set), f"{name}: val/test overlap"
    print(f"{name}: disjoint OK")

assert_disjoint(m_train[METALS_ID_COL], m_val[METALS_ID_COL], m_test[METALS_ID_COL], "Metals")
assert_disjoint(p_train[POLYMERS_ID_COL], p_val[POLYMERS_ID_COL], p_test[POLYMERS_ID_COL], "Polymers")


assert len(m_train) + len(m_val) + len(m_test) == len(metals_df), "Metals split sizes do not sum to total"
assert len(p_train) + len(p_val) + len(p_test) == len(polymers_df), "Polymers split sizes do not sum to total"


def save_ids(df_split, id_col, out_path):
    df_split[[id_col]].to_parquet(out_path, index=False)

save_ids(m_train, METALS_ID_COL, SPLIT_ROOT / "metals_train_ids.parquet")
save_ids(m_val,   METALS_ID_COL, SPLIT_ROOT / "metals_val_ids.parquet")
save_ids(m_test,  METALS_ID_COL, SPLIT_ROOT / "metals_test_ids.parquet")

save_ids(p_train, POLYMERS_ID_COL, SPLIT_ROOT / "polymers_train_ids.parquet")
save_ids(p_val,   POLYMERS_ID_COL, SPLIT_ROOT / "polymers_val_ids.parquet")
save_ids(p_test,  POLYMERS_ID_COL, SPLIT_ROOT / "polymers_test_ids.parquet")

metadata = {
    "split_time": datetime.utcnow().isoformat(),
    "seed": SEED,
    "test_size": TEST_SIZE,
    "val_size": VAL_SIZE,
    "metals": {
        "id_col": METALS_ID_COL,
        "target_col": METALS_TARGET_COL,
        "n_total": int(len(metals_df)),
        "n_train": int(len(m_train)),
        "n_val": int(len(m_val)),
        "n_test": int(len(m_test)),
        "clean_file": str(METALS_CLEAN_PATH.name),
    },
    "polymers": {
        "id_col": POLYMERS_ID_COL,
        "target_col": POLYMERS_TARGET_COL,
        "n_total": int(len(polymers_df)),
        "n_train": int(len(p_train)),
        "n_val": int(len(p_val)),
        "n_test": int(len(p_test)),
        "clean_file": str(POLYMERS_CLEAN_PATH.name),
    }
}

with open(SPLIT_ROOT / "split_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Saved splits to:", SPLIT_ROOT)
print("Saved metadata:", SPLIT_ROOT / "split_metadata.json")
