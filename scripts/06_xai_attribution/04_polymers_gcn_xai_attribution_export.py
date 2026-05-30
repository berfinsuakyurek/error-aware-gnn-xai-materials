"""
Polymers GCN XAI attribution export.

This script applies GNNExplainer to the trained polymer GCN model and exports
edge-level attribution information for downstream explanation analysis.

Generated attribution files are written to local result directories and are
excluded from the public repository unless explicitly selected for release.
"""

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.explain import Explainer
from torch_geometric.explain.algorithm import GNNExplainer
from torch_geometric.nn import GCNConv, global_mean_pool

# %%
# Reproducibility + device

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("SEED   :", SEED)
print("DEVICE :", DEVICE)

# %%
# Project root discovery + paths

CWD = Path.cwd().resolve()
ROOT = CWD
while not (ROOT / "03_Data" / "00_Splits").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

assert (ROOT / "03_Data" / "00_Splits").exists(), f"Could not find project root from {CWD}"

PROJECT_ROOT = ROOT
DATA_ROOT = PROJECT_ROOT / "03_Data"

FEAT_ROOT = DATA_ROOT / "Polymers_PI1M_Features" / "PyGGraph_SMILES"
TEST_DIR = FEAT_ROOT / "test"

OUT_MODELS = PROJECT_ROOT / "05_Models" / "Polymers" / "GCN_baseline_pyg"
OUT_RESULTS = PROJECT_ROOT / "06_Results" / "Polymers" / "GCN_baseline_pyg"
CKPT_PATH = OUT_MODELS / "best.pt"

XAI_OUT = OUT_RESULTS / "XAI"
XAI_OUT.mkdir(parents=True, exist_ok=True)

assert TEST_DIR.exists(), f"Missing TEST_DIR: {TEST_DIR}"
assert CKPT_PATH.exists(), f"Missing checkpoint: {CKPT_PATH}"

print("PROJECT_ROOT:", PROJECT_ROOT)
print("TEST_DIR    :", TEST_DIR)
print("CKPT_PATH   :", CKPT_PATH)
print("XAI_OUT     :", XAI_OUT)

# %%
# Config

ID_KEY = "SMILES"
Y_KEY = "SA Score"

N_EXPLAIN = 30
EXPLAINER_EPOCHS = 100
TOPK = 10

# %%
# Shard helpers

def list_shards(split_dir: Path):
    shards = sorted(split_dir.glob("graphs_*.jsonl"))
    assert len(shards) > 0, f"No graphs_*.jsonl found in {split_dir}"
    return shards

def load_one_graph_from_shard(shard_path: Path, idx: int):
    with open(shard_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == idx:
                return json.loads(line)
    raise IndexError(f"Index {idx} out of range in {shard_path.name}")

def shard_num_graphs(shard_path: Path) -> int:
    with open(shard_path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def build_index_pool(split_dir: Path):
    pool = []
    for shard_path in list_shards(split_dir):
        n = shard_num_graphs(shard_path)
        for local_idx in range(n):
            pool.append((shard_path, local_idx))
    return pool

test_pool = build_index_pool(TEST_DIR)
print("Total test graphs:", len(test_pool))
print("First 3 pool items:", test_pool[:3])

# %%
# JSON object -> PyG Data

def parse_graph_obj(obj: dict) -> Data:
    if "atom_fea" not in obj:
        raise KeyError(f"Missing atom_fea. Keys: {list(obj.keys())}")

    if "edge_index" not in obj:
        raise KeyError(f"Missing edge_index. Keys: {list(obj.keys())}")

    if Y_KEY not in obj:
        raise KeyError(f"Missing target key '{Y_KEY}'. Keys: {list(obj.keys())}")

    x = torch.tensor(obj["atom_fea"], dtype=torch.long)              # (N,1)
    edge_index = torch.tensor(obj["edge_index"], dtype=torch.long)   # (2,E)
    y = torch.tensor([float(obj[Y_KEY])], dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, y=y)

    if ID_KEY in obj:
        data.smiles = obj[ID_KEY]

    return data

# Smoke test
obj0 = load_one_graph_from_shard(test_pool[0][0], test_pool[0][1])
g0 = parse_graph_obj(obj0)

print(g0)
print("x shape         :", tuple(g0.x.shape), g0.x.dtype)
print("edge_index shape:", tuple(g0.edge_index.shape), g0.edge_index.dtype)
print("y shape         :", tuple(g0.y.shape), g0.y.dtype)
print("smiles exists   :", hasattr(g0, "smiles"))

# %%
# Load checkpoint and rebuild trained GCN model

ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
assert "model_state" in ckpt, f"Unexpected checkpoint format: {list(ckpt.keys())}"

state = ckpt["model_state"]
cfg = ckpt.get("cfg", {})

Z_EMB_DIM = int(cfg.get("z_emb_dim", 32))
HIDDEN_DIM = int(cfg.get("hidden_dim", 64))
NUM_LAYERS = int(cfg.get("num_layers", 3))
DROPOUT = float(cfg.get("dropout", 0.0))

# infer embedding size from checkpoint
assert "emb.weight" in state, "Expected emb.weight in GCN checkpoint"
MAX_Z = int(state["emb.weight"].shape[0] - 1)

print("Checkpoint config:")
print("  z_emb_dim :", Z_EMB_DIM)
print("  hidden_dim:", HIDDEN_DIM)
print("  num_layers:", NUM_LAYERS)
print("  dropout   :", DROPOUT)
print("  max_z     :", MAX_Z)

# %%
# Rebuild trained GCN model

class GCNPolyBaseline(nn.Module):
    def __init__(self, max_z, z_emb_dim, hidden_dim, num_layers, dropout):
        super().__init__()

        self.emb = nn.Embedding(max_z + 1, z_emb_dim)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.convs.append(GCNConv(z_emb_dim, hidden_dim))
        self.bns.append(nn.BatchNorm1d(hidden_dim))

        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        x = batch.x
        if x.dim() == 2 and x.size(-1) == 1:
            x = x.view(-1)
        x = x.long().clamp(min=0, max=self.emb.num_embeddings - 1)

        h = self.emb(x)

        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, batch.edge_index)
            h = bn(h)
            h = F.relu(h)
            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)

        hg = global_mean_pool(h, batch.batch)
        out = self.head(hg).view(-1)
        return out

base_model = GCNPolyBaseline(MAX_Z, Z_EMB_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
base_model.load_state_dict(state, strict=True)
base_model.eval()

print("GCN checkpoint loaded successfully.")

# %%
# Wrap model for PyG Explainer

class WrappedForExplainer(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x, edge_index, batch=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        data = Data(x=x, edge_index=edge_index, batch=batch)
        out = self.base_model(data)

        if out.dim() == 2 and out.size(-1) == 1:
            out = out.view(-1)
        return out

wrapped_model = WrappedForExplainer(base_model).to(DEVICE)
wrapped_model.eval()

print("Wrapped model ready.")

# %%
# Build explainer

explainer = Explainer(
    model=wrapped_model,
    algorithm=GNNExplainer(epochs=EXPLAINER_EPOCHS),
    explanation_type="model",
    node_mask_type=None,
    edge_mask_type="object",
    model_config=dict(
        mode="regression",
        task_level="graph",
        return_type="raw",
    ),
)

print("Explainer ready.")

# %%
# Fixed explained subset selection

rng = np.random.default_rng(SEED)
chosen_idx = rng.choice(len(test_pool), size=min(N_EXPLAIN, len(test_pool)), replace=False)

subset_rows = []
for global_idx in chosen_idx:
    shard_path, local_idx = test_pool[int(global_idx)]
    subset_rows.append({
        "example_global": int(global_idx),
        "shard": shard_path.name,
        "local_idx": int(local_idx),
    })

subset_df = pd.DataFrame(subset_rows).sort_values(["shard", "local_idx"]).reset_index(drop=True)

subset_path = XAI_OUT / "polymers_gcn_explained_subset.csv"
subset_df.to_csv(subset_path, index=False)

print("Saved explained subset:", subset_path)
display(subset_df.head(10))

# %%
# Attribution export helpers

def topk_edges_from_mask(edge_index_np, edge_mask_np, k=10):
    order = np.argsort(-edge_mask_np)[:k]
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({
            "rank": rank,
            "edge_id": int(idx),
            "src": int(edge_index_np[0, idx]),
            "dst": int(edge_index_np[1, idx]),
            "importance": float(edge_mask_np[idx]),
        })
    return rows

# %%
# Run explanations and export

attrib_jsonl_path = XAI_OUT / "polymers_gcn_attributions.jsonl"
top10_csv_path = XAI_OUT / "polymers_gcn_top10_edges.csv"

top_rows = []

with open(attrib_jsonl_path, "w", encoding="utf-8") as fout:
    for _, row in subset_df.iterrows():
        shard_path = TEST_DIR / row["shard"]
        local_idx = int(row["local_idx"])
        example_global = int(row["example_global"])

        obj = load_one_graph_from_shard(shard_path, local_idx)
        g = parse_graph_obj(obj).to(DEVICE)

        batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            y_pred = float(wrapped_model(g.x, g.edge_index, batch=batch_vec).item())

        explanation = explainer(g.x, g.edge_index, batch=batch_vec)
        assert explanation.edge_mask is not None, "edge_mask is None"

        edge_mask = explanation.edge_mask.detach().cpu().numpy()
        edge_index = g.edge_index.detach().cpu().numpy()

        rec = {
            "domain": "polymers",
            "model": "GCN",
            "seed": SEED,
            "example_global": example_global,
            "shard": row["shard"],
            "local_idx": local_idx,
            "graph_id": f"{row['shard']}__{local_idx}",
            "smiles": getattr(g, "smiles", None),
            "y_true": float(g.y.item()),
            "y_pred": y_pred,
            "num_nodes": int(g.num_nodes),
            "num_edges": int(g.edge_index.shape[1]),
            "edge_index": edge_index.tolist(),
            "edge_mask": edge_mask.tolist(),
        }
        fout.write(json.dumps(rec) + "\n")

        for tr in topk_edges_from_mask(edge_index, edge_mask, k=TOPK):
            tr.update({
                "example_global": example_global,
                "shard": row["shard"],
                "local_idx": local_idx,
                "smiles": getattr(g, "smiles", None),
                "y_true": float(g.y.item()),
                "y_pred": y_pred,
            })
            top_rows.append(tr)

print("Saved attribution records:", attrib_jsonl_path)

top_df = pd.DataFrame(top_rows)
top_df.to_csv(top10_csv_path, index=False)
print("Saved top-k edge summary:", top10_csv_path)

# %%
# Quick summary

print("=== POLYMERS | GCN XAI Export Summary ===")
print("Explained subset size :", len(subset_df))
print("Attribution jsonl     :", attrib_jsonl_path)
print("Top10 edge csv        :", top10_csv_path)
print()
display(top_df.head(10))
