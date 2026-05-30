"""
XAI results summary generation.

This script summarizes explanation metrics derived from GNNExplainer
attributions, including entropy and top-k attribution mass fraction.

Generated figures and tables are written to local result directories and
should be checked against the submitted manuscript before public release.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# %%
# Global plot style (journal-friendly)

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
XAI_DIR = RES / "XAI_Stability"
OUT_DIR = RES / "Comparative"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("CWD         :", CWD)
print("PROJECT_ROOT:", PROJECT_ROOT)
print("RES         :", RES)
print("XAI_DIR     :", XAI_DIR)
print("OUT_DIR     :", OUT_DIR)

# %%
# Input file

summary_path = XAI_DIR / "xai_stability_summary.csv"
assert summary_path.exists(), f"Missing: {summary_path}"

print("XAI summary:", summary_path)

# %%
# Load summary

df = pd.read_csv(summary_path)

cols = [
    "domain",
    "model",
    "n_graphs",
    "mean_entropy",
    "std_entropy",
    "mean_top10_mass_frac",
    "std_top10_mass_frac",
    "mean_top20_mass_frac",
    "std_top20_mass_frac",
]

df = df[cols].copy()

df = df.rename(columns={
    "mean_entropy": "Mean Entropy",
    "std_entropy": "Std Entropy",
    "mean_top10_mass_frac": "Top10 Mass",
    "std_top10_mass_frac": "Std Top10 Mass",
    "mean_top20_mass_frac": "Top20 Mass",
    "std_top20_mass_frac": "Std Top20 Mass",
})

df = df.sort_values(["domain", "model"]).reset_index(drop=True)
df

# %%
# Save clean XAI summary table

csv_out = OUT_DIR / "table_xai_results_summary.csv"
md_out = OUT_DIR / "table_xai_results_summary.md"

df.to_csv(csv_out, index=False)
md_out.write_text(
    "## Table: XAI Results Summary\n\n" + df.to_markdown(index=False) + "\n",
    encoding="utf-8"
)

print("Saved:", csv_out)
print("Saved:", md_out)

# %%
# Helper to standardize domain column order

def ordered_plot_table(df_in: pd.DataFrame, value_col: str) -> pd.DataFrame:
    p = df_in.pivot(index="model", columns="domain", values=value_col)

    if "metals" in p.columns and "polymers" in p.columns:
        p = p[["metals", "polymers"]]
    elif "Metals" in p.columns and "Polymers" in p.columns:
        p = p[["Metals", "Polymers"]]

    p.columns = ["Metals", "Polymers"]
    return p

# %%
# Figure 1: Entropy comparison

entropy_plot = ordered_plot_table(df, "Mean Entropy")

ax = entropy_plot.plot(kind="bar", figsize=(6, 4))

plt.ylabel("Attribution Entropy (↑ = diffuse)")
plt.xlabel("Model")
plt.title("Attribution Entropy Across Domains")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.ylim(0.0, 1.4)
plt.legend(loc="upper right")

for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.3f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=9
    )

fig_entropy = OUT_DIR / "figure_xai_entropy_comparison.png"
plt.tight_layout()
plt.savefig(fig_entropy, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", fig_entropy)

# %%
# Figure 2: Top-10 mass comparison

top10_plot = ordered_plot_table(df, "Top10 Mass")

ax = top10_plot.plot(kind="bar", figsize=(6, 4))

plt.ylabel("Attribution Mass (↑ = concentrated)")
plt.xlabel("Model")
plt.title("Top-10 Attribution Mass Fraction Across Domains")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.ylim(0, 0.65)
plt.legend(loc="upper right")

for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.3f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=9
    )

fig_top10 = OUT_DIR / "figure_xai_top10_mass_comparison.png"
plt.tight_layout()
plt.savefig(fig_top10, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", fig_top10)

# %%
# Figure 3: Top-20 mass comparison

top20_plot = ordered_plot_table(df, "Top20 Mass")

ax = top20_plot.plot(kind="bar", figsize=(6, 4))

plt.ylabel("Attribution Mass (↑ = concentrated)")
plt.xlabel("Model")
plt.title("Top-20 Attribution Mass Fraction Across Domains")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.ylim(0, 0.65)
plt.legend(loc="upper right")

for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.3f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=9
    )

fig_top20 = OUT_DIR / "figure_xai_top20_mass_comparison.png"
plt.tight_layout()
plt.savefig(fig_top20, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", fig_top20)

# %%
# Console summary

print("=== XAI RESULTS SUMMARY ===")
for _, r in df.iterrows():
    print(
        f"{r['domain']:9s} | {r['model']:3s} | "
        f"Entropy={r['Mean Entropy']:.3f} | "
        f"Top10={r['Top10 Mass']:.3f} | "
        f"Top20={r['Top20 Mass']:.3f}"
    )

# %% [markdown]
# ## XAI Results – Paper Text
#
# The explainability behavior exhibits a clear domain-dependent pattern.
#
# For metals, GIN produces more concentrated attribution patterns, as indicated by lower entropy
# and slightly higher top-k mass fractions. In contrast, GCN yields more diffuse explanations.
#
# However, this trend reverses in the polymers domain. GCN achieves higher top-10 and top-20
# attribution mass fractions, indicating more concentrated explanations, whereas GIN produces
# the most diffuse attribution distributions with the highest entropy values.
#
# These findings suggest that explainability characteristics are strongly domain-dependent and
# should not be assumed to transfer uniformly across material classes.

# %% [markdown]
# ## Figure Captions
#
# **Figure X.** Attribution entropy across metals and polymers for GIN and GCN models. Higher entropy indicates more diffuse attribution distributions.
#
# **Figure Y.** Top-10 attribution mass fraction across domains and models. Higher values indicate that a larger share of explanatory importance is concentrated in the ten most important edges.
#
# **Figure Z.** Top-20 attribution mass fraction across domains and models. Higher values indicate more concentrated attribution behavior across the twenty most important edges.

# %%
# Final console summary

print("Files written:")
print(" -", csv_out)
print(" -", md_out)
print(" -", fig_entropy)
print(" -", fig_top10)
print(" -", fig_top20)
