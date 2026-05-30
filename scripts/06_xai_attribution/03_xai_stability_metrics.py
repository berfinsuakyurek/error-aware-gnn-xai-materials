"""
XAI stability metrics computation.

This script computes explanation-level summary metrics from exported
GNNExplainer attributions, including entropy, top-k attribution mass fraction,
and related stability summaries used in the paper.

Generated metric tables are written to local result directories and should be
checked against the submitted manuscript before public release.
"""

from pathlib import Path
import json
import math
from itertools import combinations

import numpy as np
import pandas as pd

# Project root discovery

CWD = Path.cwd().resolve()
ROOT = CWD
while not (ROOT / "03_Data" / "00_Splits").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

assert (ROOT / "03_Data" / "00_Splits").exists(), f"Could not find project root from {CWD}"

PROJECT_ROOT = ROOT
RESULTS_ROOT = PROJECT_ROOT / "06_Results"
OUT_DIR = RESULTS_ROOT / "XAI_Stability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("RESULTS_ROOT:", RESULTS_ROOT)
print("OUT_DIR     :", OUT_DIR)

# Config

TOPK_VALUES = [10, 20]
EPS = 1e-12

# Helper: candidate attribution files
#
# Expected default file names:
# - 06_Results/Polymers/GIN_baseline_pyg/XAI/polymers_gin_attributions.jsonl
# - 06_Results/Metals/GIN_baseline_pyg/XAI/metals_gin_attributions.jsonl
# - 06_Results/Polymers/GCN_baseline_pyg/XAI/polymers_gcn_attributions.jsonl
# - 06_Results/Metals/GCN_baseline_pyg/XAI/metals_gcn_attributions.jsonl
#
# If a file does not exist, it is skipped.

CANDIDATES = [
    {
        "domain": "polymers",
        "model": "GIN",
        "path": RESULTS_ROOT / "Polymers" / "GIN_baseline_pyg" / "XAI" / "polymers_gin_attributions.jsonl",
    },
    {
        "domain": "metals",
        "model": "GIN",
        "path": RESULTS_ROOT / "Metals" / "GIN_baseline_pyg" / "XAI" / "metals_gin_attributions.jsonl",
    },
    {
        "domain": "polymers",
        "model": "GCN",
        "path": RESULTS_ROOT / "Polymers" / "GCN_baseline_pyg" / "XAI" / "polymers_gcn_attributions.jsonl",
    },
    {
        "domain": "metals",
        "model": "GCN",
        "path": RESULTS_ROOT / "Metals" / "GCN_baseline_pyg" / "XAI" / "metals_gcn_attributions.jsonl",
    },
]

available = [c for c in CANDIDATES if c["path"].exists()]

print("Available attribution files:")
for c in available:
    print(f"  - {c['domain']:9s} | {c['model']:3s} | {c['path']}")

# JSONL reader

def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

# Metrics

def normalized_entropy(mask):
    """
    Normalized Shannon entropy of positive attribution weights.
    Returns value in [0, 1] when len(mask) > 1.
    """
    a = np.asarray(mask, dtype=float)
    a = np.abs(a)

    if a.size == 0:
        return np.nan
    if a.size == 1:
        return 0.0

    s = a.sum()
    if s <= 0:
        return 0.0

    p = a / s
    h = -np.sum(p * np.log(p + EPS))
    h_max = np.log(len(p))
    return float(h / h_max) if h_max > 0 else 0.0

def topk_mass_fraction(mask, k=10):
    """
    Fraction of total attribution mass captured by top-k edges.
    Higher => more concentrated explanations.
    """
    a = np.asarray(mask, dtype=float)
    a = np.abs(a)

    if a.size == 0:
        return np.nan

    denom = a.sum()
    if denom <= 0:
        return 0.0

    k = min(k, len(a))
    top = np.sort(a)[::-1][:k].sum()
    return float(top / denom)

def topk_indices(mask, k=10):
    a = np.asarray(mask, dtype=float)
    k = min(k, len(a))
    return np.argsort(-np.abs(a))[:k]

def topk_overlap(mask_a, mask_b, k=10):
    idx_a = set(map(int, topk_indices(mask_a, k=k)))
    idx_b = set(map(int, topk_indices(mask_b, k=k)))
    if len(idx_a) == 0 and len(idx_b) == 0:
        return np.nan
    denom = max(len(idx_a), len(idx_b), 1)
    return float(len(idx_a.intersection(idx_b)) / denom)

def spearman_rank_corr(mask_a, mask_b):
    """
    Spearman correlation without scipy dependency.
    Assumes aligned edge masks (same graph, same edge ordering, same length).
    """
    a = np.asarray(mask_a, dtype=float)
    b = np.asarray(mask_b, dtype=float)

    if len(a) != len(b) or len(a) == 0:
        return np.nan
    if len(a) == 1:
        return 1.0

    # rank via double argsort
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))

    ra = ra.astype(float)
    rb = rb.astype(float)

    ra -= ra.mean()
    rb -= rb.mean()

    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    if denom <= 0:
        return np.nan
    return float((ra * rb).sum() / denom)

# Parse one attribution export into graph-level rows

def parse_attribution_rows(records, domain_label, model_label, run_label):
    rows = []

    for r in records:
        edge_mask = r.get("edge_mask", [])
        edge_index = r.get("edge_index", [])

        num_edges = int(r.get("num_edges", len(edge_mask)))
        if len(edge_mask) != num_edges:
            # keep going but trust actual mask length
            num_edges = len(edge_mask)

        graph_key = r.get("graph_id", None)
        if graph_key is None:
            graph_key = f"{r.get('shard','NA')}__{r.get('local_idx','NA')}"

        row = {
            "domain": domain_label,
            "model": model_label,
            "run": run_label,
            "graph_key": graph_key,
            "example_global": r.get("example_global", None),
            "shard": r.get("shard", None),
            "local_idx": r.get("local_idx", None),
            "y_true": r.get("y_true", np.nan),
            "y_pred": r.get("y_pred", np.nan),
            "abs_err": abs(float(r["y_pred"]) - float(r["y_true"])) if ("y_true" in r and "y_pred" in r) else np.nan,
            "num_nodes": r.get("num_nodes", np.nan),
            "num_edges": num_edges,
            "entropy": normalized_entropy(edge_mask),
            "edge_mask": edge_mask,
            "edge_index": edge_index,
        }

        for k in TOPK_VALUES:
            row[f"top{k}_mass_frac"] = topk_mass_fraction(edge_mask, k=k)

        rows.append(row)

    return rows

# Load all available exports
#
# run label defaults to model name if only one file exists.
# If later you add multiple runs, you can duplicate file entries in CANDIDATES
# or extend this logic to search for *_run*.jsonl patterns.

graph_rows = []

for c in available:
    records = read_jsonl(c["path"])
    run_label = c["model"]  # single-run default
    graph_rows.extend(parse_attribution_rows(records, c["domain"], c["model"], run_label))

graph_df = pd.DataFrame(graph_rows)

print("Graph-level rows:", graph_df.shape)
display(graph_df.head())

# Save graph-level metrics

graph_level_path = OUT_DIR / "xai_stability_graph_level.csv"

graph_level_export = graph_df.drop(columns=["edge_mask", "edge_index"], errors="ignore")
graph_level_export.to_csv(graph_level_path, index=False)

print("Saved graph-level metrics:", graph_level_path)

# Summary from single-run exports
#
# These are available immediately:
# - entropy mean/std
# - top-k mass fraction mean/std
# - absolute error mean
# - number of explained graphs

summary_rows = []

for (domain, model), sub in graph_df.groupby(["domain", "model"]):
    row = {
        "domain": domain,
        "model": model,
        "n_graphs": int(len(sub)),
        "mean_abs_err": float(sub["abs_err"].mean()),
        "std_abs_err": float(sub["abs_err"].std(ddof=0)),
        "mean_entropy": float(sub["entropy"].mean()),
        "std_entropy": float(sub["entropy"].std(ddof=0)),
    }

    for k in TOPK_VALUES:
        row[f"mean_top{k}_mass_frac"] = float(sub[f"top{k}_mass_frac"].mean())
        row[f"std_top{k}_mass_frac"] = float(sub[f"top{k}_mass_frac"].std(ddof=0))

    # placeholders for multi-run metrics if not available
    row["mean_spearman"] = np.nan
    row["mean_top10_overlap"] = np.nan
    row["mean_top20_overlap"] = np.nan

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows).sort_values(["domain", "model"]).reset_index(drop=True)


# Optional cross-run stability
#
# If multiple runs exist for same (domain, model, graph_key), compute:
# - Spearman rank correlation
# - Top-k overlap
#
# This block will automatically activate only when duplicate graph_key values
# exist across different "run" labels.

pair_rows = []

group_cols = ["domain", "model", "graph_key"]
for keys, sub in graph_df.groupby(group_cols):
    runs = sub["run"].tolist()
    if len(sub) < 2:
        continue

    recs = sub.to_dict("records")
    for a, b in combinations(recs, 2):
        pair = {
            "domain": a["domain"],
            "model": a["model"],
            "graph_key": a["graph_key"],
            "run_a": a["run"],
            "run_b": b["run"],
            "spearman": spearman_rank_corr(a["edge_mask"], b["edge_mask"]),
            "top10_overlap": topk_overlap(a["edge_mask"], b["edge_mask"], k=10),
            "top20_overlap": topk_overlap(a["edge_mask"], b["edge_mask"], k=20),
        }
        pair_rows.append(pair)

pair_df = pd.DataFrame(pair_rows)

if len(pair_df) > 0:
    print("Cross-run stability pairs found:", pair_df.shape)
    display(pair_df.head())

    pair_path = OUT_DIR / "xai_stability_cross_run_pairs.csv"
    pair_df.to_csv(pair_path, index=False)
    print("Saved cross-run pairs:", pair_path)

    cross_summary = (
        pair_df.groupby(["domain", "model"], as_index=False)
        .agg(
            mean_spearman=("spearman", "mean"),
            mean_top10_overlap=("top10_overlap", "mean"),
            mean_top20_overlap=("top20_overlap", "mean"),
        )
    )

    summary_df = summary_df.drop(
        columns=["mean_spearman", "mean_top10_overlap", "mean_top20_overlap"],
        errors="ignore"
    ).merge(cross_summary, on=["domain", "model"], how="left")

else:
    print("No cross-run pairs found. Spearman / overlap remain unavailable until multiple attribution runs exist.")


# Save summary

summary_path = OUT_DIR / "xai_stability_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("Saved summary:", summary_path)
display(summary_df)

# Paper table
#
# For the current single-run setup:
# - use mean_entropy as an attribution stability descriptor
# - optionally report top10/top20 mass fraction as concentration measure
#
# If cross-run files are later added, this same notebook will fill
# mean_spearman and overlap columns automatically.

paper_df = summary_df.copy()

paper_df["attribution_stability_descriptor"] = paper_df["mean_entropy"]

paper_cols = [
    "domain",
    "model",
    "n_graphs",
    "mean_entropy",
    "mean_top10_mass_frac",
    "mean_top20_mass_frac",
    "mean_spearman",
    "mean_top10_overlap",
    "mean_top20_overlap",
    "attribution_stability_descriptor",
]

paper_df = paper_df[paper_cols].sort_values(["domain", "model"]).reset_index(drop=True)

paper_table_path = OUT_DIR / "xai_stability_table_for_paper.csv"
paper_df.to_csv(paper_table_path, index=False)

print("Saved paper table:", paper_table_path)
display(paper_df)


# Final console summary

print("=== XAI STABILITY SUMMARY ===")
for _, r in summary_df.iterrows():
    print(
        f"{r['domain']:9s} | {r['model']:3s} | "
        f"n={int(r['n_graphs']):3d} | "
        f"entropy={r['mean_entropy']:.4f} | "
        f"top10_mass={r['mean_top10_mass_frac']:.4f} | "
        f"top20_mass={r['mean_top20_mass_frac']:.4f}"
    )

print("\nFiles written:")
print(" -", graph_level_path)
print(" -", summary_path)
print(" -", paper_table_path)
if len(pair_df) > 0:
    print(" -", OUT_DIR / "xai_stability_cross_run_pairs.csv")
