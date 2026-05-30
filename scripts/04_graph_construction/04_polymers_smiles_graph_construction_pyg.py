"""
Polymer SMILES graph construction for PyTorch Geometric.

This script constructs graph representations for polymers from cleaned PI1M
SMILES data after the fixed train/validation/test split.

Generated polymer graph shards are written to local data directories under
`03_Data/` and are excluded from the public repository through `.gitignore`.
"""

# Root discovery

CWD = Path.cwd().resolve()

def find_project_root(cwd: Path) -> Path:
    """
    Find project root as the directory containing 03_Data/00_Splits.
    """
    for p in [cwd] + list(cwd.parents):
        if (p / "03_Data" / "00_Splits").exists():
            return p
    raise FileNotFoundError(f"03_Data/00_Splits not found from CWD: {cwd}")

PROJECT_ROOT = find_project_root(CWD)
DATA_ROOT = PROJECT_ROOT / "03_Data"

SPLIT_ROOT = DATA_ROOT / "00_Splits"
CLEAN_DIR = DATA_ROOT / "Polymers_PI1M_Clean"

print("CWD         :", CWD)
print("PROJECT_ROOT:", PROJECT_ROOT)
print("DATA_ROOT   :", DATA_ROOT, "| exists:", DATA_ROOT.exists())
print("SPLIT_ROOT  :", SPLIT_ROOT, "| exists:", SPLIT_ROOT.exists())
print("CLEAN_DIR   :", CLEAN_DIR, "| exists:", CLEAN_DIR.exists())

# Contract columns + paths

ID_COL = "SMILES"
Y_COL = "SA Score"

CLEAN_PATH = CLEAN_DIR / "pi1m_sa_score_clean.parquet"
TRAIN_IDS_PATH = SPLIT_ROOT / "polymers_train_ids.parquet"
VAL_IDS_PATH = SPLIT_ROOT / "polymers_val_ids.parquet"
TEST_IDS_PATH = SPLIT_ROOT / "polymers_test_ids.parquet"

assert CLEAN_PATH.exists(), f"Missing clean parquet: {CLEAN_PATH}"
assert TRAIN_IDS_PATH.exists(), f"Missing split file: {TRAIN_IDS_PATH}"
assert VAL_IDS_PATH.exists(), f"Missing split file: {VAL_IDS_PATH}"
assert TEST_IDS_PATH.exists(), f"Missing split file: {TEST_IDS_PATH}"

OUT_ROOT = DATA_ROOT / "Polymers_PI1M_Features" / "PyGGraph_SMILES"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

print("CLEAN_PATH  :", CLEAN_PATH)
print("OUT_ROOT    :", OUT_ROOT)

# Load clean data + split IDs

df = pd.read_parquet(CLEAN_PATH)

train_ids = pd.read_parquet(TRAIN_IDS_PATH)[ID_COL].astype(str)
val_ids = pd.read_parquet(VAL_IDS_PATH)[ID_COL].astype(str)
test_ids = pd.read_parquet(TEST_IDS_PATH)[ID_COL].astype(str)

df[ID_COL] = df[ID_COL].astype(str)

df_train = df[df[ID_COL].isin(set(train_ids))].copy()
df_val = df[df[ID_COL].isin(set(val_ids))].copy()
df_test = df[df[ID_COL].isin(set(test_ids))].copy()

print("CLEAN shape     :", df.shape)
print("train/val/test  :", df_train.shape, df_val.shape, df_test.shape)

# Leakage-safe checks
assert df_train[ID_COL].is_unique, "Train SMILES are not unique"
assert df_val[ID_COL].is_unique, "Val SMILES are not unique"
assert df_test[ID_COL].is_unique, "Test SMILES are not unique"

assert set(df_train[ID_COL]).isdisjoint(set(df_val[ID_COL])), "Train/Val overlap detected"
assert set(df_train[ID_COL]).isdisjoint(set(df_test[ID_COL])), "Train/Test overlap detected"
assert set(df_val[ID_COL]).isdisjoint(set(df_test[ID_COL])), "Val/Test overlap detected"

assert len(df_train) + len(df_val) + len(df_test) == len(df), "Split sizes do not sum to clean dataset"

print("OK: splits are unique, disjoint, and complete")

# SMILES -> graph

def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")

    # Node feature: atomic number only
    atom_fea = np.array(
        [[atom.GetAtomicNum()] for atom in mol.GetAtoms()],
        dtype=np.int64
    )

    # Undirected bond edges
    edges = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges.append((i, j))
        edges.append((j, i))

    if len(edges) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index = np.array(edges, dtype=np.int64).T

    return {
        "atom_fea": atom_fea,
        "edge_index": edge_index
    }

# Smoke test

sample_smiles = df_train[ID_COL].head(3).tolist()
print("Sample SMILES:", sample_smiles)

for smi in sample_smiles:
    g = smiles_to_graph(smi)
    print("SMILES:", smi)
    print("  atom_fea  :", g["atom_fea"].shape)
    print("  edge_index:", g["edge_index"].shape)

# Build + save split graphs (sharded JSONL)

def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

def build_and_save_split(
    df_split: pd.DataFrame,
    split_name: str,
    out_root: Path,
    id_col: str,
    y_col: str,
    shard_size: int = 10_000,
    resume: bool = False,
    log_every: int = 5_000,
):
    """
    Writes:
      out_root/<split_name>/graphs_00000.jsonl, graphs_00001.jsonl, ...
      out_root/<split_name>/errors.jsonl
      out_root/<split_name>/stats.json
    """
    split_dir = out_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    if not resume:
        # clean previous outputs for a fresh deterministic run
        for old in split_dir.glob("graphs_*.jsonl"):
            old.unlink()
        if (split_dir / "errors.jsonl").exists():
            (split_dir / "errors.jsonl").unlink()
        if (split_dir / "stats.json").exists():
            (split_dir / "stats.json").unlink()

    start_shard = 0
    if resume:
        existing = sorted(split_dir.glob("graphs_*.jsonl"))
        if existing:
            last = existing[-1].stem.split("_")[-1]
            try:
                start_shard = int(last) + 1
            except Exception:
                start_shard = 0

    n = len(df_split)
    n_shards = math.ceil(n / shard_size)

    errors_path = split_dir / "errors.jsonl"
    errors_mode = "a" if (resume and errors_path.exists()) else "w"

    ok_total = 0
    err_total = 0

    print(f"[{split_name}] n={n} | shard_size={shard_size} | n_shards={n_shards} | start_shard={start_shard}")

    with open(errors_path, errors_mode, encoding="utf-8") as ef:
        for shard_idx in range(start_shard, n_shards):
            lo = shard_idx * shard_size
            hi = min((shard_idx + 1) * shard_size, n)

            shard_rows = []
            ok = 0
            err = 0

            chunk = df_split.iloc[lo:hi]

            for k, (_, row) in enumerate(chunk.iterrows(), start=1):
                smi = row[id_col]
                y = row[y_col]

                try:
                    g = smiles_to_graph(smi)

                    shard_rows.append({
                        id_col: smi,
                        y_col: float(y),
                        "atom_fea": g["atom_fea"].tolist(),
                        "edge_index": g["edge_index"].tolist(),
                    })
                    ok += 1

                except Exception as e:
                    err += 1
                    ef.write(json.dumps({
                        "split": split_name,
                        id_col: smi,
                        "error_type": type(e).__name__,
                        "error": str(e)[:400],
                        "shard": shard_idx,
                    }) + "\n")

                if log_every and (k % log_every == 0):
                    print(
                        f"[{split_name}] shard {shard_idx}/{n_shards - 1} "
                        f"processed {k}/{len(chunk)} | ok={ok} err={err}"
                    )

            shard_path = split_dir / f"graphs_{shard_idx:05d}.jsonl"
            _write_jsonl(shard_path, shard_rows)

            ok_total += ok
            err_total += err

            print(f"[{split_name}] wrote {shard_path.name} | ok={ok} err={err}")

    stats = {
        "split": split_name,
        "n_total": n,
        "ok_total": ok_total,
        "err_total": err_total,
        "shard_size": shard_size,
        "n_shards": n_shards,
        "resume": resume,
    }

    (split_dir / "stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8"
    )
    print(f"[{split_name}] DONE:", stats)
    return stats

# Run full export

stats_train = build_and_save_split(
    df_train, "train", OUT_ROOT, ID_COL, Y_COL,
    shard_size=10_000, resume=False
)

stats_val = build_and_save_split(
    df_val, "val", OUT_ROOT, ID_COL, Y_COL,
    shard_size=10_000, resume=False
)

stats_test = build_and_save_split(
    df_test, "test", OUT_ROOT, ID_COL, Y_COL,
    shard_size=10_000, resume=False
)

# Quick summary

def count_jsonl_lines(path: Path) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def split_summary(out_root: Path, split: str):
    split_dir = out_root / split
    shards = sorted(split_dir.glob("graphs_*.jsonl"))
    err_path = split_dir / "errors.jsonl"
    stats_path = split_dir / "stats.json"

    n_graphs = sum(count_jsonl_lines(s) for s in shards)
    n_err = count_jsonl_lines(err_path) if err_path.exists() else 0
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    print(f"\n[{split}]")
    print("  shards      :", len(shards))
    print("  graph lines :", n_graphs)
    print("  error lines :", n_err)
    if stats:
        print("  stats.json  :", stats)

for split_name in ["train", "val", "test"]:
    split_summary(OUT_ROOT, split_name)

# Feature metadata

meta_path = OUT_ROOT / "feature_metadata.json"

feature_metadata = {
    "created_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
    "dataset": "PI1M",
    "representation_name": "PyGGraph_SMILES_minimal_Z",
    "id_col": ID_COL,
    "target_col": Y_COL,
    "input_clean_file": str(CLEAN_PATH),
    "input_split_root": str(SPLIT_ROOT),
    "output_root": str(OUT_ROOT),
    "notes": {
        "format": "sharded_jsonl",
        "node_features": ["atomic_number"],
        "edges": "undirected RDKit bonds",
        "target": "SA Score",
    },
    "splits": {
        "train": stats_train,
        "val": stats_val,
        "test": stats_test,
    },
}

if meta_path.exists():
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    hist = old.get("history", [])
    old.pop("history", None)
    hist.append(old)
    feature_metadata["history"] = hist

meta_path.write_text(json.dumps(feature_metadata, indent=2), encoding="utf-8")
print("Wrote metadata:", meta_path)

