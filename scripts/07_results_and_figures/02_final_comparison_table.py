"""
Final comparison table generation.

This script generates the final comparison table used to summarize predictive
performance and explanation-related metrics across domains and models.

The output is written to local result directories and should remain consistent
with the submitted journal manuscript.
"""

from pathlib import Path
import pandas as pd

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
COMP_DIR = RES / "Comparative"
XAI_DIR = RES / "XAI_Stability"

print("CWD         :", CWD)
print("PROJECT_ROOT:", PROJECT_ROOT)
print("RES         :", RES)
print("COMP_DIR    :", COMP_DIR)
print("XAI_DIR     :", XAI_DIR)

# %%
# Input files

perf_path = COMP_DIR / "table_model_performance_paper.csv"
xai_path = XAI_DIR / "xai_stability_table_for_paper.csv"

assert perf_path.exists(), f"Missing: {perf_path}"
assert xai_path.exists(), f"Missing: {xai_path}"

print("Performance table:", perf_path)
print("XAI stability    :", xai_path)

# %%
# Load input tables

df_perf = pd.read_csv(perf_path)
df_xai = pd.read_csv(xai_path)

print("Performance table:")
display(df_perf)

print("XAI stability table:")
display(df_xai)

# %%
# Keep only required XAI columns

xai_small = df_xai[["domain", "model", "attribution_stability_descriptor"]].copy()
xai_small = xai_small.rename(columns={"attribution_stability_descriptor": "stability"})

display(xai_small)

# %%
# Pivot XAI stability into wide format:
# model | Metals Stability | Polymers Stability

xai_pivot = xai_small.pivot(index="model", columns="domain", values="stability").reset_index()
xai_pivot.columns.name = None
xai_pivot = xai_pivot.rename(columns={
    "metals": "Metals Stability",
    "polymers": "Polymers Stability",
    "Metals": "Metals Stability",
    "Polymers": "Polymers Stability",
})

display(xai_pivot)

# %%
# Merge performance + stability

final_df = df_perf.merge(xai_pivot, on="model", how="left")

# nicer column naming
final_df = final_df.rename(columns={
    "model": "Model"
})

# optional sorting
model_order = {"GIN": 0, "GCN": 1}
final_df["_order"] = final_df["Model"].map(model_order)
final_df = final_df.sort_values("_order").drop(columns="_order").reset_index(drop=True)

display(final_df)

# %%
# Save outputs

csv_out = COMP_DIR / "table_final_comparison_paper.csv"
md_out = COMP_DIR / "table_final_comparison_paper.md"

final_df.to_csv(csv_out, index=False)
md_out.write_text(
    "## Table: Final Comparison for Paper\n\n" + final_df.to_markdown(index=False) + "\n",
    encoding="utf-8"
)

print("Saved:", csv_out)
print("Saved:", md_out)

# %%
# Final console summary

print("=== FINAL COMPARISON TABLE ===")
display(final_df)

for _, r in final_df.iterrows():
    print(
        f"{r['Model']:3s} | "
        f"Metals MAE={r['Metals MAE']:.3f} | "
        f"Polymers MAE={r['Polymers MAE']:.3f} | "
        f"Metals Stability={r['Metals Stability']:.3f} | "
        f"Polymers Stability={r['Polymers Stability']:.3f}"
    )

# %%
# Highlight best values (for markdown export)

df_fmt = final_df.copy()

# helper
def bold_best(col, minimize=True):
    best = col.min() if minimize else col.max()
    return col.apply(lambda x: f"**{x:.3f}**" if x == best else f"{x:.3f}")

df_fmt["Metals MAE"] = bold_best(df_fmt["Metals MAE"], minimize=True)
df_fmt["Polymers MAE"] = bold_best(df_fmt["Polymers MAE"], minimize=True)
df_fmt["Metals Stability"] = bold_best(df_fmt["Metals Stability"], minimize=False)
df_fmt["Polymers Stability"] = bold_best(df_fmt["Polymers Stability"], minimize=False)

md_pretty = (
    "## Table: Final Comparison for Paper (Highlighted)\n\n"
    "| Model | Metals MAE ↓ | Polymers MAE ↓ | Metals Stability ↑ | Polymers Stability ↑ |\n"
    "|------|-------------|---------------|-------------------|---------------------|\n"
)

for _, r in df_fmt.iterrows():
    md_pretty += f"| {r['Model']} | {r['Metals MAE']} | {r['Polymers MAE']} | {r['Metals Stability']} | {r['Polymers Stability']} |\n"

pretty_path = COMP_DIR / "table_final_comparison_highlighted.md"
pretty_path.write_text(md_pretty, encoding="utf-8")

print("Saved:", pretty_path)


