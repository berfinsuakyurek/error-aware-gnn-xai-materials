"""
Model performance result generation.

This script summarizes model performance results for the metals and polymers
experiments, including GIN and GCN models.

Generated tables and figures are written to local result directories and
should be checked against the submitted manuscript before public release.
"""

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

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

print("CWD         :", CWD)
print("PROJECT_ROOT:", PROJECT_ROOT)
print("RES         :", RES)
print("OUT_DIR     :", OUT_DIR)

# %%
# Input paths

paths = {
    ("Polymers", "GIN"): RES / "Polymers" / "GIN_baseline_pyg" / "test_metrics.json",
    ("Polymers", "GCN"): RES / "Polymers" / "GCN_baseline_pyg" / "test_metrics.json",
    ("Metals", "GIN"):   RES / "Metals"   / "GIN_baseline_pyg" / "test_metrics.json",
    ("Metals", "GCN"):   RES / "Metals"   / "GCN_baseline_pyg" / "test_metrics.json",
}

for (domain, model), p in paths.items():
    assert p.exists(), f"Missing {domain}-{model}: {p}"
    print(f"{domain:9s} | {model:3s} | {p}")

# %%
# Load metrics into a long table

def load_json(p: Path) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

rows = []
for (domain, model), p in paths.items():
    m = load_json(p)
    rows.append({
        "domain": domain,
        "model": model,
        "rmse": float(m["rmse"]),
        "mae": float(m["mae"]),
    })

df_long = pd.DataFrame(rows).sort_values(["domain", "model"]).reset_index(drop=True)

csv_long = OUT_DIR / "table_model_performance_long.csv"
md_long  = OUT_DIR / "table_model_performance_long.md"

df_long.to_csv(csv_long, index=False)
md_long.write_text(
    "## Table: Model Performance (Long Format)\n\n" + df_long.to_markdown(index=False) + "\n",
    encoding="utf-8"
)

print("Saved:", csv_long)
print("Saved:", md_long)
df_long

# %%
# Paper table: MAE pivot

pivot = df_long.pivot(index="model", columns="domain", values="mae").reset_index()
pivot.columns.name = None
pivot = pivot.rename(columns={
    "Metals": "Metals MAE",
    "Polymers": "Polymers MAE",
})

csv_pivot = OUT_DIR / "table_model_performance_paper.csv"
md_pivot  = OUT_DIR / "table_model_performance_paper.md"

pivot.to_csv(csv_pivot, index=False)
md_pivot.write_text(
    "## Table: Model Performance for Paper\n\n" + pivot.to_markdown(index=False) + "\n",
    encoding="utf-8"
)

print("Saved:", csv_pivot)
print("Saved:", md_pivot)
pivot

# %%
# Best model per domain

best_metals = pivot.sort_values("Metals MAE").iloc[0]
best_polymers = pivot.sort_values("Polymers MAE").iloc[0]

print("Best Metals model   :", best_metals["model"])
print("Best Polymers model :", best_polymers["model"])

# %%
# Figure: MAE comparison

pivot_plot = pivot.set_index("model")

ax = pivot_plot.plot(kind="bar", figsize=(6, 4))

plt.ylabel("MAE")
plt.xlabel("Model")
plt.title("Predictive Performance Across Domains")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.ylim(0, 0.5)

for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.3f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=9
    )

fig_path = OUT_DIR / "figure_model_performance_mae.png"
plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", fig_path)

# %%
# Final console summary

print("=== MODEL PERFORMANCE SUMMARY ===")
for _, r in df_long.iterrows():
    print(
        f"{r['domain']:9s} | {r['model']:3s} | "
        f"RMSE={r['rmse']:.3f} | MAE={r['mae']:.3f}"
    )

print("\nFiles written:")
print(" -", csv_long)
print(" -", md_long)
print(" -", csv_pivot)
print(" -", md_pivot)
print(" -", fig_path)
