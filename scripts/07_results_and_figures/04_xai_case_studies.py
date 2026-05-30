"""
XAI case study figure generation.

This script generates case-study visualizations for selected graph-level
explanations from the metals and polymers experiments.

Generated figures are written to local result directories and should be
checked against the submitted manuscript before public release.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

# %%
# Global plot style

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# %%
# Project root discovery

CWD = Path.cwd().resolve()

def find_project_root(start: Path) -> Path:
    p = start
    for _ in range(12):
        if (p / "06_Results").exists() and (p / "05_Models").exists() and (p / "03_Data").exists():
            return p
        p = p.parent
    raise FileNotFoundError(f"Project root bulunamadı. CWD={start}")

PROJECT_ROOT = find_project_root(CWD)
RES = PROJECT_ROOT / "06_Results"
OUT_DIR = RES / "Comparative"
OUT_DIR.mkdir(parents=True, exist_ok=True)

metals_path = RES / "Metals" / "GIN_baseline_pyg" / "XAI" / "metals_gin_attributions.jsonl"
polymers_path = RES / "Polymers" / "GIN_baseline_pyg" / "XAI" / "polymers_gin_attributions.jsonl"

assert metals_path.exists(), f"Missing: {metals_path}"
assert polymers_path.exists(), f"Missing: {polymers_path}"

print("PROJECT_ROOT :", PROJECT_ROOT)
print("OUT_DIR      :", OUT_DIR)
print("metals_path  :", metals_path)
print("polymers_path:", polymers_path)

# %%
# Readers

def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

metals_records = read_jsonl(metals_path)
polymers_records = read_jsonl(polymers_path)

print("Metals records  :", len(metals_records))
print("Polymers records:", len(polymers_records))

# %%
# Build dataframe

def records_to_df(records, domain_name: str) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append({
            "domain": domain_name,
            "model": r.get("model"),
            "graph_id": r.get("graph_id"),
            "example_global": r.get("example_global"),
            "shard": r.get("shard"),
            "local_idx": r.get("local_idx"),
            "y_true": float(r["y_true"]),
            "y_pred": float(r["y_pred"]),
            "abs_err": abs(float(r["y_pred"]) - float(r["y_true"])),
            "num_nodes": int(r["num_nodes"]),
            "num_edges": int(r["num_edges"]),
            "edge_index": r["edge_index"],
            "edge_mask": r["edge_mask"],
            "smiles": r.get("smiles", None),
        })
    return pd.DataFrame(rows)

df_met = records_to_df(metals_records, "Metals")
df_pol = records_to_df(polymers_records, "Polymers")

df_cases = pd.concat([df_met, df_pol], ignore_index=True)
df_cases = df_cases.sort_values(["domain", "abs_err"]).reset_index(drop=True)

df_cases[["domain", "graph_id", "abs_err", "y_true", "y_pred", "num_nodes", "num_edges"]]

# %%
# Representative selection rules
#
# Rationale:
# - avoid trivial graphs (too small)
# - avoid overly dense / unreadable graphs
# - keep low-error and high-error examples representative for paper figures

CASE_RULES = {
    "Metals": {
        "best_min_nodes": 40,
        "best_max_nodes": 100,
        "best_min_edges": 40,
        "best_max_edges": 400,

        "worst_min_nodes": 20,
        "worst_max_nodes": 100,
        "worst_min_edges": 20,
        "worst_max_edges": 400,
    },
    "Polymers": {
        "best_min_nodes": 15,
        "best_max_nodes": 45,
        "best_min_edges": 20,
        "best_max_edges": 120,

        "worst_min_nodes": 20,
        "worst_max_nodes": 45,
        "worst_min_edges": 20,
        "worst_max_edges": 120,
    },
}

CASE_RULES

# %%
# Representative selector

def select_representative_cases(df_domain: pd.DataFrame, domain: str):
    rules = CASE_RULES[domain]
    sub = df_domain.sort_values("abs_err").reset_index(drop=True)

    best_pool = sub[
        (sub["num_nodes"] >= rules["best_min_nodes"]) &
        (sub["num_nodes"] <= rules["best_max_nodes"]) &
        (sub["num_edges"] >= rules["best_min_edges"]) &
        (sub["num_edges"] <= rules["best_max_edges"])
    ].copy()

    if len(best_pool) == 0:
        best_row = sub.iloc[0].copy()
    else:
        best_row = best_pool.iloc[0].copy()
    best_row["case_type"] = "best"

    worst_pool = sub[
        (sub["num_nodes"] >= rules["worst_min_nodes"]) &
        (sub["num_nodes"] <= rules["worst_max_nodes"]) &
        (sub["num_edges"] >= rules["worst_min_edges"]) &
        (sub["num_edges"] <= rules["worst_max_edges"])
    ].copy()

    if len(worst_pool) == 0:
        worst_row = sub.sort_values("abs_err", ascending=False).iloc[0].copy()
    else:
        worst_row = worst_pool.sort_values("abs_err", ascending=False).iloc[0].copy()
    worst_row["case_type"] = "worst"

    return best_row, worst_row

best_met, worst_met = select_representative_cases(df_met, "Metals")
best_pol, worst_pol = select_representative_cases(df_pol, "Polymers")

case_df = pd.DataFrame([best_met, worst_met, best_pol, worst_pol]).reset_index(drop=True)

case_df = case_df[[
    "domain", "case_type", "graph_id", "example_global", "shard", "local_idx",
    "y_true", "y_pred", "abs_err", "num_nodes", "num_edges", "smiles", "edge_index", "edge_mask"
]]

case_df[["domain", "case_type", "graph_id", "abs_err", "y_true", "y_pred", "num_nodes", "num_edges", "smiles"]]

# %%
# Save case summary

csv_summary = OUT_DIR / "case_studies_summary.csv"
md_summary = OUT_DIR / "case_studies_summary.md"

case_df.drop(columns=["edge_index", "edge_mask"], errors="ignore").to_csv(csv_summary, index=False)
md_summary.write_text(
    "## Table: XAI Case Studies Summary\n\n"
    + case_df.drop(columns=["edge_index", "edge_mask"], errors="ignore").to_markdown(index=False)
    + "\n",
    encoding="utf-8"
)

print("Saved:", csv_summary)
print("Saved:", md_summary)

# %%
# Helpers: top-k edges + graph plotting

def topk_edges_df(edge_index, edge_mask, k=10):
    ei = np.asarray(edge_index)
    em = np.asarray(edge_mask, dtype=float)

    order = np.argsort(-em)[:min(k, len(em))]
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({
            "rank": rank,
            "edge_id": int(idx),
            "src": int(ei[0, idx]),
            "dst": int(ei[1, idx]),
            "importance": float(em[idx]),
        })
    return pd.DataFrame(rows)

def make_graph(edge_index, num_nodes):
    ei = np.asarray(edge_index)
    G = nx.Graph()
    G.add_nodes_from(range(int(num_nodes)))
    for e in range(ei.shape[1]):
        G.add_edge(int(ei[0, e]), int(ei[1, e]), edge_id=e)
    return G

def plot_case_graph(edge_index, edge_mask, num_nodes, title, save_path, topk=10):
    G = make_graph(edge_index, num_nodes)
    pos = nx.spring_layout(G, seed=42)

    em = np.asarray(edge_mask, dtype=float)
    order = np.argsort(-em)[:min(topk, len(em))]
    top_edge_ids = set(map(int, order))

    plt.figure(figsize=(6, 6))
    nx.draw_networkx_nodes(G, pos, node_size=220)
    nx.draw_networkx_labels(G, pos, font_size=8)

    base_edges = []
    top_edges = []

    for u, v, d in G.edges(data=True):
        if int(d["edge_id"]) in top_edge_ids:
            top_edges.append((u, v))
        else:
            base_edges.append((u, v))

    nx.draw_networkx_edges(G, pos, edgelist=base_edges, width=1.0, alpha=0.30)
    nx.draw_networkx_edges(G, pos, edgelist=top_edges, width=3.0, alpha=0.95)

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

# %%
# Export top-edge tables and figures

export_rows = []

for _, r in case_df.iterrows():
    domain = r["domain"].lower()
    case_type = r["case_type"]

    top_df = topk_edges_df(r["edge_index"], r["edge_mask"], k=10)

    top_csv = OUT_DIR / f"case_{domain}_{case_type}_top_edges.csv"
    fig_png = OUT_DIR / f"case_{domain}_{case_type}_graph.png"

    top_df.to_csv(top_csv, index=False)

    title = (
        f"{r['domain']} | {case_type.capitalize()} case\n"
        f"true={r['y_true']:.3f}, pred={r['y_pred']:.3f}, abs_err={r['abs_err']:.3f}"
    )

    plot_case_graph(
        edge_index=r["edge_index"],
        edge_mask=r["edge_mask"],
        num_nodes=r["num_nodes"],
        title=title,
        save_path=fig_png,
        topk=10,
    )

    export_rows.append({
        "domain": r["domain"],
        "case_type": case_type,
        "graph_id": r["graph_id"],
        "top_edges_csv": str(top_csv),
        "graph_png": str(fig_png),
    })

pd.DataFrame(export_rows)

# %%
# Quick print of selected cases

print("=== XAI CASE STUDIES ===")
for _, r in case_df.iterrows():
    print(
        f"{r['domain']:8s} | {r['case_type']:5s} | "
        f"graph_id={r['graph_id']} | "
        f"true={r['y_true']:.3f} | pred={r['y_pred']:.3f} | "
        f"abs_err={r['abs_err']:.3f} | nodes={r['num_nodes']:3d} | edges={r['num_edges']:3d}"
    )

# %% [markdown]
# ## Case Study Interpretation – Paper Text
#
# Representative qualitative case studies were selected for each domain using both prediction error and graph readability criteria.
#
# For metals, the selected low-error example shows a relatively coherent concentration of edge importance across a structured crystal graph,
# whereas the selected high-error example exhibits less decisive attribution behavior. This supports the quantitative observation that
# explanation quality varies substantially with predictive reliability.
#
# For polymers, the low-error case displays more focused importance on a restricted subset of chemically relevant bonds,
# while the high-error case distributes attribution more broadly across the molecular graph.
#
# These representative examples complement the aggregate stability metrics and illustrate how local explanation structure changes
# between reliable and less reliable predictions.

# %% [markdown]
# ## Figure Captions
#
# **Figure X.** Representative metals case-study explanations for the best and worst prediction examples. Highlighted edges correspond to the ten most important attributions.
#
# **Figure Y.** Representative polymer case-study explanations for the best and worst prediction examples. Highlighted edges correspond to the ten most important attributions.

# %%
# Final file summary

print("Files written:")
print(" -", csv_summary)
print(" -", md_summary)

for domain in ["metals", "polymers"]:
    for case_type in ["best", "worst"]:
        print(" -", OUT_DIR / f"case_{domain}_{case_type}_top_edges.csv")
        print(" -", OUT_DIR / f"case_{domain}_{case_type}_graph.png")
