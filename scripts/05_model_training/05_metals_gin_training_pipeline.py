"""
Metals GIN model training pipeline.

This script trains a Graph Isomorphism Network (GIN) model on the metals
graph dataset for predicting `formation_energy_per_atom`.

The workflow uses the fixed train/validation/test split and locally generated
PyTorch Geometric graph files. Model checkpoints and generated artifacts are
written to local output directories and are excluded from the public repository.
"""

from pathlib import Path
import json
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import IterableDataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINConv, global_mean_pool

# Reproducibility + device

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

SEED = 42
seed_everything(SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("SEED   :", SEED)
print("DEVICE :", DEVICE)


# Config

@dataclass
class CFG:
    batch_size: int = 64
    num_workers: int = 0

    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 5
    log_every_n_steps: int = 200

    z_emb_dim: int = 32
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.0
    max_z: int = 120

cfg = CFG()
print(cfg)


# Project root discovery + paths

CWD = Path.cwd().resolve()
ROOT = CWD
while not (ROOT / "03_Data" / "00_Splits").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

assert (ROOT / "03_Data" / "00_Splits").exists(), f"Could not find project root from {CWD}"

PROJECT_ROOT = ROOT
DATA_ROOT = PROJECT_ROOT / "03_Data"

FEAT_ROOT = DATA_ROOT / "Metals_MP_Features" / "PyGGraph_CIF"
TRAIN_DIR = FEAT_ROOT / "train"
VAL_DIR = FEAT_ROOT / "val"
TEST_DIR = FEAT_ROOT / "test"

for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    assert d.exists(), f"Missing split directory: {d}"

OUT_MODELS = PROJECT_ROOT / "05_Models" / "Metals" / "GIN_baseline_pyg"
OUT_RESULTS = PROJECT_ROOT / "06_Results" / "Metals" / "GIN_baseline_pyg"

OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_RESULTS.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("FEAT_ROOT   :", FEAT_ROOT, "| exists:", FEAT_ROOT.exists())
print("TRAIN_DIR   :", TRAIN_DIR, "| exists:", TRAIN_DIR.exists())
print("VAL_DIR     :", VAL_DIR, "| exists:", VAL_DIR.exists())
print("TEST_DIR    :", TEST_DIR, "| exists:", TEST_DIR.exists())
print("OUT_MODELS  :", OUT_MODELS)
print("OUT_RESULTS :", OUT_RESULTS)

# Shard listing

def list_shards(split_dir: Path):
    shards = sorted(split_dir.glob("graphs_*.jsonl"))
    assert len(shards) > 0, f"No graphs_*.jsonl found in {split_dir}"
    return shards

train_shards = list_shards(TRAIN_DIR)
val_shards = list_shards(VAL_DIR)
test_shards = list_shards(TEST_DIR)

print("[TRAIN]")
print("  n_shards:", len(train_shards))
print("  first   :", train_shards[0].name)
print("  last    :", train_shards[-1].name)

print("[VAL]")
print("  n_shards:", len(val_shards))
print("  first   :", val_shards[0].name)
print("  last    :", val_shards[-1].name)

print("[TEST]")
print("  n_shards:", len(test_shards))
print("  first   :", test_shards[0].name)
print("  last    :", test_shards[-1].name)


# JSONL -> PyG Data streaming dataset

class MetalsJSONLIterableDataset(IterableDataset):
    def __init__(self, shard_files):
        super().__init__()
        self.shard_files = list(shard_files)

    def _parse_line(self, line: str) -> Data:
        r = json.loads(line)

        if "x" not in r:
            raise KeyError(f"Missing x in record. Keys: {list(r.keys())}")

        if "edge_index" not in r:
            raise KeyError(f"Missing edge_index in record. Keys: {list(r.keys())}")

        if "y" not in r:
            raise KeyError(f"Missing y in record. Keys: {list(r.keys())}")

        x = torch.tensor(r["x"], dtype=torch.long)                 # (N, 1)
        edge_index = torch.tensor(r["edge_index"], dtype=torch.long)  # (2, E)
        y = torch.tensor([r["y"]], dtype=torch.float32)           # (1,)

        data = Data(x=x, edge_index=edge_index, y=y)

        if "material_id" in r:
            data.material_id = r["material_id"]

        return data

    def __iter__(self):
        for fp in self.shard_files:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    yield self._parse_line(line)

train_ds = MetalsJSONLIterableDataset(train_shards)
val_ds = MetalsJSONLIterableDataset(val_shards)
test_ds = MetalsJSONLIterableDataset(test_shards)

print("Streaming datasets ready.")

# DataLoaders + smoke test

def pyg_collate(data_list):
    return Batch.from_data_list(data_list)

train_loader = DataLoader(
    train_ds,
    batch_size=cfg.batch_size,
    num_workers=cfg.num_workers,
    collate_fn=pyg_collate,
)

val_loader = DataLoader(
    val_ds,
    batch_size=cfg.batch_size,
    num_workers=cfg.num_workers,
    collate_fn=pyg_collate,
)

test_loader = DataLoader(
    test_ds,
    batch_size=cfg.batch_size,
    num_workers=cfg.num_workers,
    collate_fn=pyg_collate,
)

print("Loaders created.")
print("batch_size:", cfg.batch_size, "| num_workers:", cfg.num_workers)

batch = next(iter(train_loader))
print("\n[SMOKE TEST]")
print("num_graphs       :", batch.num_graphs)
print("x shape          :", tuple(batch.x.shape), "| dtype:", batch.x.dtype)
print("edge_index shape :", tuple(batch.edge_index.shape), "| dtype:", batch.edge_index.dtype)
print("y shape          :", tuple(batch.y.shape), "| dtype:", batch.y.dtype)

assert batch.x.ndim == 2 and batch.x.size(1) == 1, "Expected x shape (total_nodes, 1)"
assert batch.edge_index.ndim == 2 and batch.edge_index.size(0) == 2, "Expected edge_index shape (2, E)"
assert batch.y.ndim in (1, 2), "Expected y shape (B,) or (B,1)"
if batch.y.ndim == 2:
    assert batch.y.size(1) == 1, "Expected y shape (B,1) if 2D"

print("OK: batch format valid for PyG.")

# GIN model

class GINRegressor(nn.Module):
    def __init__(self, z_emb_dim=32, hidden_dim=128, num_layers=3, dropout=0.0, max_z=120):
        super().__init__()

        self.emb = nn.Embedding(max_z, z_emb_dim)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        in_dim = z_emb_dim
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
            in_dim = hidden_dim

        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch

        z = x.squeeze(-1).clamp(min=0, max=self.emb.num_embeddings - 1)
        h = self.emb(z)

        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)

        g = global_mean_pool(h, batch_idx)
        y_hat = self.head(g).squeeze(-1)
        return y_hat

model = GINRegressor(
    z_emb_dim=cfg.z_emb_dim,
    hidden_dim=cfg.hidden_dim,
    num_layers=cfg.num_layers,
    dropout=cfg.dropout,
    max_z=cfg.max_z,
).to(DEVICE)

batch = next(iter(train_loader)).to(DEVICE)
with torch.no_grad():
    pred = model(batch)

print("pred shape:", tuple(pred.shape), "| dtype:", pred.dtype)
print("y shape   :", tuple(batch.y.shape), "| dtype:", batch.y.dtype)
assert pred.shape[0] == batch.num_graphs
print("OK: forward pass works.")

# GIN model

class GINRegressor(nn.Module):
    def __init__(self, z_emb_dim=32, hidden_dim=128, num_layers=3, dropout=0.0, max_z=120):
        super().__init__()

        self.emb = nn.Embedding(max_z, z_emb_dim)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        in_dim = z_emb_dim
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
            in_dim = hidden_dim

        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch

        z = x.squeeze(-1).clamp(min=0, max=self.emb.num_embeddings - 1)
        h = self.emb(z)

        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)

        g = global_mean_pool(h, batch_idx)
        y_hat = self.head(g).squeeze(-1)
        return y_hat

model = GINRegressor(
    z_emb_dim=cfg.z_emb_dim,
    hidden_dim=cfg.hidden_dim,
    num_layers=cfg.num_layers,
    dropout=cfg.dropout,
    max_z=cfg.max_z,
).to(DEVICE)

batch = next(iter(train_loader)).to(DEVICE)
with torch.no_grad():
    pred = model(batch)

print("pred shape:", tuple(pred.shape), "| dtype:", pred.dtype)
print("y shape   :", tuple(batch.y.shape), "| dtype:", batch.y.dtype)
assert pred.shape[0] == batch.num_graphs
print("OK: forward pass works.")

# Train / eval helpers

@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    preds = []
    ys = []

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        y = batch.y.view(-1)

        preds.append(pred.detach().cpu())
        ys.append(y.detach().cpu())

    pred = torch.cat(preds, dim=0)
    y = torch.cat(ys, dim=0)

    return {
        "rmse": float(torch.sqrt(F.mse_loss(pred, y)).item()),
        "mae": float(torch.mean(torch.abs(pred - y)).item()),
    }

def run_train_epoch(model, loader, optimizer, device, log_every=200):
    model.train()
    t0 = time.time()

    running_loss = 0.0
    n_graphs = 0
    step = 0

    for batch in loader:
        step += 1
        batch = batch.to(device)

        optimizer.zero_grad()
        pred = model(batch)
        y = batch.y.view(-1)

        loss = F.mse_loss(pred, y)
        loss.backward()
        optimizer.step()

        bs = batch.num_graphs
        running_loss += loss.item() * bs
        n_graphs += bs

        if step % log_every == 0:
            avg_loss = running_loss / max(n_graphs, 1)
            print(f"  step={step:6d} | avg_mse={avg_loss:.6f} | seen_graphs={n_graphs}")

    avg_loss = running_loss / max(n_graphs, 1)
    dt = time.time() - t0
    return {"mse": float(avg_loss), "sec": float(dt)}

# Training loop

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=cfg.lr,
    weight_decay=cfg.weight_decay,
)

history = []
best_val_rmse = float("inf")
ckpt_path = OUT_MODELS / "best.pt"

print("Training started...")
for epoch in range(1, cfg.epochs + 1):
    tr = run_train_epoch(
        model,
        train_loader,
        optimizer,
        DEVICE,
        log_every=cfg.log_every_n_steps,
    )
    va = run_eval(model, val_loader, DEVICE)

    row = {
        "epoch": epoch,
        "train_mse": tr["mse"],
        "train_sec": tr["sec"],
        "val_rmse": va["rmse"],
        "val_mae": va["mae"],
    }
    history.append(row)

    print(
        f"[EPOCH {epoch:02d}] "
        f"train_mse={tr['mse']:.6f} | "
        f"val_rmse={va['rmse']:.6f} | "
        f"val_mae={va['mae']:.6f} | "
        f"sec={tr['sec']:.1f}"
    )

    if va["rmse"] < best_val_rmse:
        best_val_rmse = va["rmse"]
        torch.save(
            {
                "model_state": model.state_dict(),
                "cfg": cfg.__dict__,
                "epoch": epoch,
                "best_val_rmse": best_val_rmse,
                "seed": SEED,
            },
            ckpt_path,
        )
        print(f"  saved best checkpoint -> {ckpt_path} | best_val_rmse={best_val_rmse:.6f}")

hist_path = OUT_RESULTS / "train_history.json"
with open(hist_path, "w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)

print("Wrote history:", hist_path)


# Load best checkpoint + evaluate on test

assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"

ckpt = torch.load(ckpt_path, map_location=DEVICE)
print("Checkpoint keys:", list(ckpt.keys()))

if "model_state" in ckpt:
    model.load_state_dict(ckpt["model_state"])
elif "state_dict" in ckpt:
    model.load_state_dict(ckpt["state_dict"])
elif "model" in ckpt:
    model.load_state_dict(ckpt["model"])
else:
    raise KeyError(f"Unknown checkpoint format: {list(ckpt.keys())}")

model.to(DEVICE)
model.eval()

test_metrics = run_eval(model, test_loader, DEVICE)

print(f"[TEST] RMSE: {test_metrics['rmse']:.6f} | MAE: {test_metrics['mae']:.6f}")

test_path = OUT_RESULTS / "test_metrics.json"
with open(test_path, "w", encoding="utf-8") as f:
    json.dump(test_metrics, f, indent=2)

print("Wrote:", test_path)

# Final summary

assert hist_path.exists(), f"Missing: {hist_path}"
assert test_path.exists(), f"Missing: {test_path}"

history = json.loads(hist_path.read_text(encoding="utf-8"))
test_metrics = json.loads(test_path.read_text(encoding="utf-8"))

print("=== METALS | GIN baseline (PyG) | Summary ===")
print("Results dir :", OUT_RESULTS)
print("History file:", hist_path.name)
print("Test file   :", test_path.name)
print()

if isinstance(history, list) and len(history) > 0:
    last = history[-1]
    best_val = min([h["val_rmse"] for h in history if "val_rmse" in h], default=None)

    print(f"Epochs       : {len(history)}")
    print(f"Last val RMSE: {last['val_rmse']:.6f}")
    if best_val is not None:
        print(f"Best val RMSE: {best_val:.6f}")

print()
print(f"TEST RMSE: {test_metrics['rmse']:.6f}")
print(f"TEST MAE : {test_metrics['mae']:.6f}")

print("\n--- Thesis-ready one-liner ---")
print(
    f"Metals MP baseline (GIN, PyTorch Geometric) achieved "
    f"TEST RMSE={test_metrics['rmse']:.3f} and MAE={test_metrics['mae']:.3f}."
)
