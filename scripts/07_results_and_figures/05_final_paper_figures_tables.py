"""
Final paper figure and table export.

This script prepares the final collection of paper-ready figures and tables
used for the journal manuscript.

Generated artifacts are written to local result directories and should be
verified against the submitted manuscript before public release.
"""

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# %%
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 13,
    "savefig.dpi": 400,
    "figure.dpi": 160,
    "axes.linewidth": 0.9,
})

SEED = 42
np.random.seed(SEED)

# %%
CWD = Path.cwd().resolve()

def find_project_root(start: Path) -> Path:
    p = start
    for _ in range(12):
        if (p / "06_Results").exists() and (p / "05_Models").exists() and (p / "03_Data").exists():
            return p
        p = p.parent
    raise FileNotFoundError(f"Project root not found from: {start}")

PROJECT_ROOT = find_project_root(CWD)

RES_DIR = PROJECT_ROOT / "06_Results"
COMP_DIR = RES_DIR / "Comparative"

FINAL_DIR = COMP_DIR / "Final_Paper_Items"
FIG_DIR = FINAL_DIR / "Figures"
TAB_DIR = FINAL_DIR / "Tables"
CAPTION_DIR = FINAL_DIR / "Captions"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
CAPTION_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("RES_DIR     :", RES_DIR)
print("COMP_DIR    :", COMP_DIR)
print("FINAL_DIR   :", FINAL_DIR)

# %%
# %%
COLORS = {
    "Metals": "#4C78A8",
    "Polymers": "#F58518",
}

MODEL_ORDER = ["GCN", "GIN"]
DOMAIN_ORDER = ["Metals", "Polymers"]

def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None

def normalize_domain_values(series: pd.Series) -> pd.Series:
    return series.replace({
        "metals": "Metals",
        "Metals": "Metals",
        "polymers": "Polymers",
        "Polymers": "Polymers",
    })

def save_markdown_caption(stem: str, title: str, caption: str):
    path = CAPTION_DIR / f"{stem}_caption.md"
    path.write_text(f"**{title}**\n\n{caption}\n", encoding="utf-8")
    print("Saved:", path)

def annotate_bars(ax, fmt="{:.3f}", fontsize=10):
    for p in ax.patches:
        h = p.get_height()
        if pd.notna(h):
            ax.annotate(
                fmt.format(h),
                (p.get_x() + p.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                xytext=(0, 3),
                textcoords="offset points",
            )

def export_table(df: pd.DataFrame, stem: str, title: str):
    csv_path = TAB_DIR / f"{stem}.csv"
    md_path = TAB_DIR / f"{stem}.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(f"## {title}\n\n" + df.to_markdown(index=False) + "\n", encoding="utf-8")
    print("Saved:", csv_path)
    print("Saved:", md_path)

def safe_read_csv(path: Path, label: str):
    if path is None:
        raise FileNotFoundError(f"Missing required file for {label}")
    print(f"Loading {label}: {path}")
    return pd.read_csv(path)

# %%
perf_long_path = first_existing([
    COMP_DIR / "table_model_performance_long.csv",
])

perf_paper_path = first_existing([
    COMP_DIR / "table_model_performance_paper.csv",
])

xai_summary_path = first_existing([
    COMP_DIR / "table_xai_results_summary.csv",
    COMP_DIR / "xai_stability_summary.csv",
])

case_summary_path = first_existing([
    COMP_DIR / "case_studies_summary.csv",
    COMP_DIR / "table_case_studies_summary.csv",
])

final_comp_path = first_existing([
    COMP_DIR / "table_final_comparison.csv",
])

print("perf_long_path   :", perf_long_path)
print("perf_paper_path  :", perf_paper_path)
print("xai_summary_path :", xai_summary_path)
print("case_summary_path:", case_summary_path)
print("final_comp_path  :", final_comp_path)

# %%
df_perf_long = safe_read_csv(perf_long_path, "performance long table")
df_perf_paper = safe_read_csv(perf_paper_path, "performance paper table")
df_xai = safe_read_csv(xai_summary_path, "XAI summary table")
df_case = safe_read_csv(case_summary_path, "case study summary table")

print("\ndf_perf_long columns:", df_perf_long.columns.tolist())
print("df_perf_paper columns:", df_perf_paper.columns.tolist())
print("df_xai columns:", df_xai.columns.tolist())
print("df_case columns:", df_case.columns.tolist())

# %%
print("Rebuilding corrected FINAL comparison table...")

perf = df_perf_paper.copy()
perf = perf.rename(columns={"model": "Model"})

xai = df_xai.copy()

domain_col = "domain" if "domain" in xai.columns else "Domain"
model_col = "model" if "model" in xai.columns else "Model"

xai[domain_col] = normalize_domain_values(xai[domain_col])

entropy_candidates = [
    "mean_entropy",
    "Mean Entropy",
]

entropy_col = None
for c in entropy_candidates:
    if c in xai.columns:
        entropy_col = c
        break

if entropy_col is None:
    raise KeyError(f"No entropy column found in df_xai. Available columns: {xai.columns.tolist()}")

print("Using entropy column:", entropy_col)

xai_small = xai[[domain_col, model_col, entropy_col]].copy()
xai_small["stability"] = 1.0 - xai_small[entropy_col]

xai_pivot = xai_small.pivot(
    index=model_col,
    columns=domain_col,
    values="stability"
).reset_index()

xai_pivot = xai_pivot.rename(columns={
    model_col: "Model",
    "Metals": "Metals Stability",
    "Polymers": "Polymers Stability",
})

df_final = perf.merge(xai_pivot, on="Model", how="left")

model_order = {"GIN": 0, "GCN": 1}
df_final["_order"] = df_final["Model"].map(model_order)
df_final = df_final.sort_values("_order").drop(columns="_order").reset_index(drop=True)

final_comp_path = COMP_DIR / "table_final_comparison.csv"
df_final.to_csv(final_comp_path, index=False)

print("Saved corrected final table:", final_comp_path)
display(df_final)

# %%
def shannon_entropy_from_mask(mask):
    arr = np.asarray(mask, dtype=float)
    arr = arr[arr > 0]
    if arr.size == 0:
        return np.nan
    p = arr / arr.sum()
    h = -(p * np.log(p)).sum()
    h_max = np.log(len(p)) if len(p) > 1 else 1.0
    return float(h / h_max) if h_max > 0 else 0.0

def topk_mass_fraction(mask, k):
    arr = np.asarray(mask, dtype=float)
    arr = arr[arr >= 0]
    if arr.size == 0:
        return np.nan
    denom = arr.sum()
    if denom <= 0:
        return np.nan
    k = min(k, len(arr))
    topk = np.sort(arr)[-k:]
    return float(topk.sum() / denom)

def load_jsonl_rows(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

# %%
graph_level_candidates = [
    RES_DIR / "XAI Stability" / "xai_stability_graph_level.csv",
    COMP_DIR / "xai_stability_graph_level.csv",
]

graph_level_path = first_existing(graph_level_candidates)
print("Existing graph_level_path:", graph_level_path)

# %%
if graph_level_path is None:
    print("Graph-level file not found. Rebuilding from attribution jsonl files...")

    attrib_sources = [
        {
            "domain": "metals",
            "model": "GIN",
            "path": RES_DIR / "Metals" / "GIN_baseline_pyg" / "XAI" / "metals_gin_attributions.jsonl",
        },
        {
            "domain": "polymers",
            "model": "GIN",
            "path": RES_DIR / "Polymers" / "GIN_baseline_pyg" / "XAI" / "polymers_gin_attributions.jsonl",
        },
        {
            "domain": "metals",
            "model": "GCN",
            "path": RES_DIR / "Metals" / "GCN_baseline_pyg" / "XAI" / "metals_gcn_attributions.jsonl",
        },
        {
            "domain": "polymers",
            "model": "GCN",
            "path": RES_DIR / "Polymers" / "GCN_baseline_pyg" / "XAI" / "polymers_gcn_attributions.jsonl",
        },
    ]

    graph_rows = []

    for src in attrib_sources:
        path = src["path"]
        if not path.exists():
            print("Missing, skipped:", path)
            continue

        print("Reading:", path)
        rows = load_jsonl_rows(path)

        for obj in rows:
            edge_mask = obj.get("edge_mask", [])
            y_true = obj.get("y_true", np.nan)
            y_pred = obj.get("y_pred", np.nan)

            try:
                y_true_f = float(y_true)
                y_pred_f = float(y_pred)
                abs_err = abs(y_pred_f - y_true_f)
            except Exception:
                y_true_f = np.nan
                y_pred_f = np.nan
                abs_err = np.nan

            graph_rows.append({
                "domain": src["domain"],
                "model": src["model"],
                "graph_key": obj.get("graph_id", f"{obj.get('shard','')}_{obj.get('local_idx','')}"),
                "example_global": obj.get("example_global", np.nan),
                "shard": obj.get("shard", None),
                "local_idx": obj.get("local_idx", np.nan),
                "y_true": y_true_f,
                "y_pred": y_pred_f,
                "abs_err": abs_err,
                "num_nodes": obj.get("num_nodes", np.nan),
                "num_edges": obj.get("num_edges", np.nan),
                "entropy": shannon_entropy_from_mask(edge_mask),
                "top10_mass_frac": topk_mass_fraction(edge_mask, 10),
                "top20_mass_frac": topk_mass_fraction(edge_mask, 20),
            })

    df_graph = pd.DataFrame(graph_rows)

    graph_out_dir = RES_DIR / "XAI Stability"
    graph_out_dir.mkdir(parents=True, exist_ok=True)

    graph_level_path = graph_out_dir / "xai_stability_graph_level.csv"
    df_graph.to_csv(graph_level_path, index=False)

    print("Saved graph-level file:", graph_level_path)
    print("Shape:", df_graph.shape)
    display(df_graph.head())

else:
    print("Using existing graph-level file.")

# %%
df_graph = pd.read_csv(graph_level_path)
df_graph["domain"] = normalize_domain_values(df_graph["domain"])
if "model" in df_graph.columns:
    df_graph["model"] = df_graph["model"].astype(str)

print("Loaded graph-level file:", graph_level_path)
print("Shape:", df_graph.shape)
print("Columns:", df_graph.columns.tolist())
display(df_graph.head())

# %%
df_perf_long_clean = df_perf_long.copy()
if "domain" in df_perf_long_clean.columns:
    df_perf_long_clean["domain"] = normalize_domain_values(df_perf_long_clean["domain"])
if "model" in df_perf_long_clean.columns:
    df_perf_long_clean["model"] = pd.Categorical(df_perf_long_clean["model"], categories=MODEL_ORDER, ordered=True)
if "domain" in df_perf_long_clean.columns:
    df_perf_long_clean["domain"] = pd.Categorical(df_perf_long_clean["domain"], categories=DOMAIN_ORDER, ordered=True)

sort_cols = [c for c in ["domain", "model"] if c in df_perf_long_clean.columns]
if sort_cols:
    df_perf_long_clean = df_perf_long_clean.sort_values(sort_cols).reset_index(drop=True)

display(df_perf_long_clean)
export_table(df_perf_long_clean, "table01_model_performance_long", "Table 1: Model Performance (Long Format)")

# %%
df_perf_paper_clean = df_perf_paper.copy()
if "model" in df_perf_paper_clean.columns:
    df_perf_paper_clean["model"] = pd.Categorical(df_perf_paper_clean["model"], categories=MODEL_ORDER, ordered=True)
    df_perf_paper_clean = df_perf_paper_clean.sort_values("model").reset_index(drop=True)

display(df_perf_paper_clean)
export_table(df_perf_paper_clean, "table02_model_performance_paper", "Table 2: Predictive Performance for Paper")

# %%
df_xai_clean = df_xai.copy()
if "domain" in df_xai_clean.columns:
    df_xai_clean["domain"] = normalize_domain_values(df_xai_clean["domain"])
if "model" in df_xai_clean.columns:
    df_xai_clean["model"] = pd.Categorical(df_xai_clean["model"], categories=MODEL_ORDER, ordered=True)
if "domain" in df_xai_clean.columns:
    df_xai_clean["domain"] = pd.Categorical(df_xai_clean["domain"], categories=DOMAIN_ORDER, ordered=True)

sort_cols = [c for c in ["domain", "model"] if c in df_xai_clean.columns]
if sort_cols:
    df_xai_clean = df_xai_clean.sort_values(sort_cols).reset_index(drop=True)

display(df_xai_clean)
export_table(df_xai_clean, "table03_xai_summary", "Table 3: XAI Summary Metrics")

# %%
display(df_final)
export_table(df_final, "table04_final_comparison", "Table 4: Final Performance–Stability Comparison")

# %%
df_case_clean = df_case.copy()
if "domain" in df_case_clean.columns:
    df_case_clean["domain"] = normalize_domain_values(df_case_clean["domain"])

display(df_case_clean)
export_table(df_case_clean, "table05_case_study_summary", "Table 5: Representative Case Studies")

# %%
plot_df = df_perf_paper_clean.copy()
plot_df["model"] = pd.Categorical(plot_df["model"], categories=MODEL_ORDER, ordered=True)
plot_df = plot_df.sort_values("model")

x = np.arange(len(plot_df))
width = 0.26

fig, ax = plt.subplots(figsize=(6.2, 4.4))

ax.bar(x - width/2, plot_df["Metals MAE"], width, label="Metals", color=COLORS["Metals"])
ax.bar(x + width/2, plot_df["Polymers MAE"], width, label="Polymers", color=COLORS["Polymers"])

ax.set_xticks(x)
ax.set_xticklabels(plot_df["model"])
ax.set_xlabel("Model")
ax.set_ylabel("MAE")
ax.legend(frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.25)

annotate_bars(ax, fmt="{:.3f}", fontsize=9)

fig_path = FIG_DIR / "fig01_model_comparison_mae.png"
plt.tight_layout()
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "fig01_model_comparison_mae",
    "Figure 1.",
    "Comparison of predictive performance (MAE) for GIN and GCN across metals and polymers."
)

print("Saved:", fig_path)

# %%
data = [
    df_graph.loc[df_graph["domain"] == "Polymers", "abs_err"].dropna().values,
    df_graph.loc[df_graph["domain"] == "Metals", "abs_err"].dropna().values,
]

fig, ax = plt.subplots(figsize=(5.6, 4.4))
ax.boxplot(data, labels=["Polymers", "Metals"], widths=0.42)

ax.set_ylabel("Absolute Error")
ax.grid(axis="y", linestyle="--", alpha=0.25)

fig_path = FIG_DIR / "fig02_error_distribution_boxplot.png"
plt.tight_layout()
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "fig02_error_distribution_boxplot",
    "Figure 2.",
    "Distribution of absolute prediction errors for metals and polymers."
)

print("Saved:", fig_path)

# %%
fig, ax = plt.subplots(figsize=(6.0, 4.4))

ax.hist(
    df_graph.loc[df_graph["domain"] == "Polymers", "abs_err"].dropna(),
    bins=18,
    alpha=0.50,
    label="Polymers",
    color=COLORS["Polymers"],
)
ax.hist(
    df_graph.loc[df_graph["domain"] == "Metals", "abs_err"].dropna(),
    bins=18,
    alpha=0.50,
    label="Metals",
    color=COLORS["Metals"],
)

ax.set_xlabel(r"Absolute Error $|y_{pred} - y_{true}|$")
ax.set_ylabel("Count")
ax.legend(frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.25)

fig_path = FIG_DIR / "figA1_error_distribution_histogram.png"
plt.tight_layout()
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "figA1_error_distribution_histogram",
    "Figure A1.",
    "Histogram representation of absolute prediction errors for metals and polymers."
)

print("Saved:", fig_path)

# %%
fig, ax = plt.subplots(figsize=(6.2, 4.6))

for domain in DOMAIN_ORDER:
    sub = df_graph[df_graph["domain"] == domain]
    ax.scatter(
        sub["abs_err"],
        sub["top10_mass_frac"],
        s=52,
        alpha=0.80,
        label=domain,
        color=COLORS[domain],
    )

ax.set_xlabel(r"Absolute Prediction Error $|y_{pred} - y_{true}|$")
ax.set_ylabel("Explanation Concentration")
ax.legend(frameon=True)
ax.grid(True, linestyle="--", alpha=0.22)

fig_path = FIG_DIR / "fig03_error_vs_explanation.png"
plt.tight_layout()
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "fig03_error_vs_explanation",
    "Figure 3.",
    "Relationship between prediction error and explanation concentration for metals and polymers."
)

print("Saved:", fig_path)

# %%
plot_df = df_xai_clean.copy()
plot_df["domain"] = normalize_domain_values(plot_df["domain"])

entropy_pivot = plot_df.pivot(index="model", columns="domain", values="Mean Entropy").reindex(MODEL_ORDER)
top10_pivot   = plot_df.pivot(index="model", columns="domain", values="Top10 Mass").reindex(MODEL_ORDER)
top20_pivot   = plot_df.pivot(index="model", columns="domain", values="Top20 Mass").reindex(MODEL_ORDER)

x = np.arange(len(MODEL_ORDER))
width = 0.26

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

# (a) entropy
ax = axes[0]
ax.bar(x - width/2, entropy_pivot["Metals"], width, color=COLORS["Metals"], label="Metals")
ax.bar(x + width/2, entropy_pivot["Polymers"], width, color=COLORS["Polymers"], label="Polymers")
ax.set_xticks(x)
ax.set_xticklabels(MODEL_ORDER)
ax.set_xlabel("Model")
ax.set_ylabel("Entropy")
ax.grid(axis="y", linestyle="--", alpha=0.25)
annotate_bars(ax, fmt="{:.3f}", fontsize=8)
ax.text(0.5, -0.22, "(a) Entropy", transform=ax.transAxes, ha="center", va="top", fontsize=12)

# (b) top10
ax = axes[1]
ax.bar(x - width/2, top10_pivot["Metals"], width, color=COLORS["Metals"])
ax.bar(x + width/2, top10_pivot["Polymers"], width, color=COLORS["Polymers"])
ax.set_xticks(x)
ax.set_xticklabels(MODEL_ORDER)
ax.set_xlabel("Model")
ax.set_ylabel("Top-10 Mass")
ax.grid(axis="y", linestyle="--", alpha=0.25)
annotate_bars(ax, fmt="{:.3f}", fontsize=8)
ax.text(0.5, -0.22, "(b) Top-10 mass fraction", transform=ax.transAxes, ha="center", va="top", fontsize=12)

# (c) top20
ax = axes[2]
ax.bar(x - width/2, top20_pivot["Metals"], width, color=COLORS["Metals"])
ax.bar(x + width/2, top20_pivot["Polymers"], width, color=COLORS["Polymers"])
ax.set_xticks(x)
ax.set_xticklabels(MODEL_ORDER)
ax.set_xlabel("Model")
ax.set_ylabel("Top-20 Mass")
ax.grid(axis="y", linestyle="--", alpha=0.25)
annotate_bars(ax, fmt="{:.3f}", fontsize=8)
ax.text(0.5, -0.22, "(c) Top-20 mass fraction", transform=ax.transAxes, ha="center", va="top", fontsize=12)

handles = [
    plt.Rectangle((0, 0), 1, 1, color=COLORS["Metals"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["Polymers"]),
]
fig.legend(handles, ["Metals", "Polymers"], loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.02))

fig_path = FIG_DIR / "fig04_attribution_metrics_panel.png"
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "fig04_attribution_metrics_panel",
    "Figure 4.",
    "Quantitative attribution characteristics across domains: (a) entropy, (b) top-10 attribution mass fraction, and (c) top-20 attribution mass fraction."
)

print("Saved:", fig_path)

# %%
def draw_case_graph(ax, rec: dict):
    G = build_nx_graph_from_record(rec)

    if len(G.nodes) == 0:
        ax.text(0.5, 0.5, "No graph data", ha="center", va="center", fontsize=11)
        ax.axis("off")
        return

    # deterministic layout
    pos = nx.spring_layout(G, seed=SEED)

    # edge importances
    importances = np.array([G[u][v].get("importance", 0.0) for u, v in G.edges()], dtype=float)

    if len(importances) == 0:
        widths = []
        edge_colors = []
    else:
        thr = np.quantile(importances, 0.85)
        widths = [
            2.8 if G[u][v]["importance"] >= thr else 0.8
            for u, v in G.edges()
        ]
        edge_colors = [
            "black" if G[u][v]["importance"] >= thr else "0.72"
            for u, v in G.edges()
        ]

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=250,
        node_color="#2c7fb8",
        linewidths=0.6,
        edgecolors="white",
    )

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        width=widths,
        edge_color=edge_colors,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        ax=ax,
        font_size=8,
        font_color="black",
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.axis("off")

# %%
case_for_plot = df_case_clean.copy()
case_for_plot["domain"] = normalize_domain_values(case_for_plot["domain"])

panel_specs = [
    ("Metals", "best", "(a) metals low-error"),
    ("Metals", "worst", "(b) metals high-error"),
    ("Polymers", "best", "(c) polymers low-error"),
    ("Polymers", "worst", "(d) polymers high-error"),
]

fig, axes = plt.subplots(2, 2, figsize=(10, 10))

for ax, (domain, case_type, panel_title) in zip(axes.ravel(), panel_specs):
    case_row = pick_case_record(domain, case_type, case_for_plot)
    rec = find_matching_attribution_record(case_row, model="GIN")
    draw_case_graph(ax, rec)

    ax.text(
        0.5, -0.06, panel_title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=14
    )

fig_path = FIG_DIR / "fig05_case_studies_panel.png"
plt.tight_layout()
plt.savefig(fig_path, dpi=400, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "fig05_case_studies_panel",
    "Figure 5.",
    "Representative low-error and high-error explanation cases for metals and polymers. Edge thickness reflects attribution importance."
)

print("Saved:", fig_path)

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

plot_frequency_bar(axes[0, 0], met_edge_freq, "edge", "(a) Metals — top edge frequency")
plot_frequency_bar(axes[0, 1], met_node_freq, "node", "(b) Metals — top node frequency")
plot_frequency_bar(axes[1, 0], pol_edge_freq, "edge", "(c) Polymers — top edge frequency")
plot_frequency_bar(axes[1, 1], pol_node_freq, "node", "(d) Polymers — top node frequency")

fig_path = FIG_DIR / "figA2_aggregate_attribution_frequency.png"
plt.tight_layout()
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "figA2_aggregate_attribution_frequency",
    "Figure A2.",
    "Aggregated attribution frequency analysis across metals and polymers. The panels summarize the most frequently attributed edges and nodes in each domain."
)

print("Saved:", fig_path)

# %%
# Using GIN outputs for the final attribution-frequency figure
met_edges_df = load_top_edges_table("Metals", model="GIN")
pol_edges_df = load_top_edges_table("Polymers", model="GIN")

met_edge_freq = edge_frequency_from_top_edges(met_edges_df, top_n=15)
met_node_freq = node_frequency_from_top_edges(met_edges_df, top_n=15)

pol_edge_freq = edge_frequency_from_top_edges(pol_edges_df, top_n=15)
pol_node_freq = node_frequency_from_top_edges(pol_edges_df, top_n=15)

print("Metals edge freq:")
display(met_edge_freq.head())

print("Metals node freq:")
display(met_node_freq.head())

print("Polymers edge freq:")
display(pol_edge_freq.head())

print("Polymers node freq:")
display(pol_node_freq.head())

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

plot_frequency_bar(
    axes[0, 0],
    met_edge_freq,
    label_col="edge",
    title="(a) Metals — top edge frequency"
)

plot_frequency_bar(
    axes[0, 1],
    met_node_freq,
    label_col="node",
    title="(b) Metals — top node frequency"
)

plot_frequency_bar(
    axes[1, 0],
    pol_edge_freq,
    label_col="edge",
    title="(c) Polymers — top edge frequency"
)

plot_frequency_bar(
    axes[1, 1],
    pol_node_freq,
    label_col="node",
    title="(d) Polymers — top node frequency"
)

fig_path = FIG_DIR / "fig09_attribution_frequency_panel.png"
plt.tight_layout()
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

save_markdown_caption(
    "fig09_attribution_frequency_panel",
    "Figure 9.",
    "Aggregated attribution frequency analysis across metals and polymers, reconstructed directly from the exported top-edge attribution tables. Panels (a) and (b) summarize the most frequently attributed edges and nodes in metal systems, while panels (c) and (d) report the corresponding frequency patterns for polymer systems."
)

print("Saved:", fig_path)

# %%
export_table(met_edge_freq, "table06_metals_top_edge_frequency", "Table 6: Metals Top Edge Frequency")
export_table(met_node_freq, "table07_metals_top_node_frequency", "Table 7: Metals Top Node Frequency")
export_table(pol_edge_freq, "table08_polymers_top_edge_frequency", "Table 8: Polymers Top Edge Frequency")
export_table(pol_node_freq, "table09_polymers_top_node_frequency", "Table 9: Polymers Top Node Frequency")

# %%
from scipy.stats import spearmanr

print("Computing Spearman correlation (error vs explanation)...")

# domain isimlerini standardize et
df_graph_s = df_graph.copy()
df_graph_s["domain"] = df_graph_s["domain"].replace({
    "metals": "Metals",
    "polymers": "Polymers",
    "Metals": "Metals",
    "Polymers": "Polymers",
})

results = []

for domain in ["Metals", "Polymers"]:
    for model in ["GCN", "GIN"]:
        df_sub = df_graph_s[
            (df_graph_s["domain"] == domain) &
            (df_graph_s["model"] == model)
        ].copy()

        print(f"{domain} | {model} | n={len(df_sub)}")

        if len(df_sub) < 2:
            print("  skipped: not enough rows")
            continue

        # güvenli numeric dönüşüm
        x = pd.to_numeric(df_sub["abs_err"], errors="coerce")
        y = pd.to_numeric(df_sub["top10_mass_frac"], errors="coerce")

        valid = x.notna() & y.notna()
        x = x[valid]
        y = y[valid]

        print(f"  valid rows={len(x)}")

        if len(x) < 2:
            print("  skipped: not enough valid numeric rows")
            continue

        rho, pval = spearmanr(x, y)

        results.append({
            "domain": domain,
            "model": model,
            "spearman": float(rho),
            "p_value": float(pval),
            "n": int(len(x)),
        })

df_spearman = pd.DataFrame(results)

print("\ndf_spearman:")
display(df_spearman)

if df_spearman.empty:
    raise ValueError("df_spearman is empty. Check df_graph['domain'], df_graph['model'], abs_err, and top10_mass_frac columns.")

spearman_pivot = df_spearman.pivot(
    index="model",
    columns="domain",
    values="spearman"
).reset_index()

# eksik kolon olsa bile hata vermesin
for col in ["Metals", "Polymers"]:
    if col not in spearman_pivot.columns:
        spearman_pivot[col] = np.nan

spearman_pivot = spearman_pivot.rename(columns={
    "model": "Model",
    "Metals": "Metals Spearman",
    "Polymers": "Polymers Spearman",
})

# model sırası
model_order = {"GIN": 0, "GCN": 1}
spearman_pivot["_order"] = spearman_pivot["Model"].map(model_order)
spearman_pivot = spearman_pivot.sort_values("_order").drop(columns="_order").reset_index(drop=True)

print("\nspearman_pivot:")
display(spearman_pivot)

# %%
manifest_rows = []

for p in sorted(FIG_DIR.glob("*")):
    manifest_rows.append({"type": "figure", "filename": p.name})

for p in sorted(TAB_DIR.glob("*")):
    manifest_rows.append({"type": "table", "filename": p.name})

for p in sorted(CAPTION_DIR.glob("*")):
    manifest_rows.append({"type": "caption", "filename": p.name})

manifest_df = pd.DataFrame(manifest_rows)
manifest_path = FINAL_DIR / "final_paper_items_manifest.csv"
manifest_df.to_csv(manifest_path, index=False)

print("Saved:", manifest_path)
display(manifest_df)

# %%
print("=== FINAL PAPER FIGURES & TABLES GENERATED ===")
print("Figures :", FIG_DIR)
print("Tables  :", TAB_DIR)
print("Captions:", CAPTION_DIR)
print("Manifest:", manifest_path)
