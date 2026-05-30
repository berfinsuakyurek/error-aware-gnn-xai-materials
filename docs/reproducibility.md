# Reproducibility Guide

This document describes the recommended workflow for reproducing the experiments and outputs associated with the journal paper:

**Error-Aware Cross-Domain Evaluation of Graph Neural Network Explanations for Materials Property Prediction**

The repository is organized to support academic transparency, journal peer review, and reproducible execution of the main workflow.

## 1. Repository Scope

This repository provides the code required to reproduce the following stages:

```text
1. Materials Project data download
2. PI1M data ingestion
3. Data cleaning
4. Leakage-safe train/validation/test splitting
5. Graph construction for metals and polymers
6. GIN and GCN model training
7. GNNExplainer attribution export
8. XAI stability metric computation
9. Final result table and figure generation
```

The repository does not redistribute raw datasets, private API credentials, local configuration files, large intermediate graph objects, or model checkpoint files.

## 2. Expected Workflow Order

Run the notebooks in the following order:

```text
notebooks/01_data_ingestion/
notebooks/02_data_cleaning/
notebooks/03_splitting/
notebooks/04_graph_construction/
notebooks/05_model_training/
notebooks/06_xai_attribution/
notebooks/07_results_and_figures/
```

The conceptual workflow is:

```text
data ingestion
→ data cleaning
→ leakage-safe split
→ graph construction
→ model training
→ GNNExplainer attribution export
→ XAI stability metric computation
→ final paper figures and tables
```

## 3. Notebook Execution Order

### 3.1 Data Ingestion

```text
notebooks/01_data_ingestion/01_metals_mp_dataset_download.ipynb
notebooks/01_data_ingestion/01_polymers_pi1m_dataset_ingestion.ipynb
```

Purpose:

* Download or ingest raw data.
* Prepare the initial metals and polymers datasets for later cleaning.
* Keep raw data local and outside the public GitHub repository.

### 3.2 Data Cleaning

```text
notebooks/02_data_cleaning/02_metals_mp_clean_formation_energy.ipynb
notebooks/02_data_cleaning/02_polymers_pi1m_clean_sa_score.ipynb
```

Purpose:

* Clean the metals dataset for `formation_energy_per_atom`.
* Clean the polymers dataset for synthetic accessibility score.
* Export cleaned intermediate files locally.

### 3.3 Leakage-Safe Splitting

```text
notebooks/03_splitting/01_metals_polymers_leakage_safe_split.ipynb
notebooks/03_splitting/00_data_split_summary.ipynb
```

Purpose:

* Create leakage-safe train/validation/test splits.
* Summarize the generated splits.
* Ensure downstream training and evaluation use fixed split files.

### 3.4 Graph Construction

```text
notebooks/04_graph_construction/04_metals_cif_graph_construction_pyg.ipynb
notebooks/04_graph_construction/04_polymers_smiles_graph_construction_pyg.ipynb
```

Purpose:

* Convert metals structures into PyTorch Geometric graph objects.
* Convert polymer SMILES representations into PyTorch Geometric graph objects.
* Store generated graph objects locally.

### 3.5 Model Training

```text
notebooks/05_model_training/05_metals_gin_training_pipeline.ipynb
notebooks/05_model_training/05_metals_gcn_training_pipeline.ipynb
notebooks/05_model_training/05_polymers_gin_training_pipeline.ipynb
notebooks/05_model_training/05_polymers_gcn_training_pipeline.ipynb
```

Purpose:

* Train GIN and GCN models for metals and polymers.
* Evaluate predictive performance using MAE.
* Save model outputs and training artifacts locally.

### 3.6 XAI Attribution Export

```text
notebooks/06_xai_attribution/01_polymers_gin_xai_attribution_export.ipynb
notebooks/06_xai_attribution/02_metals_gin_xai_attribution_export.ipynb
notebooks/06_xai_attribution/04_polymers_gcn_xai_attribution_export.ipynb
notebooks/06_xai_attribution/05_metals_gcn_xai_attribution_export.ipynb
notebooks/06_xai_attribution/03_xai_stability_metrics.ipynb
```

Purpose:

* Generate GNNExplainer-based attribution outputs.
* Compute attribution concentration and stability metrics.
* Evaluate entropy, top-k attribution mass fraction, and Spearman correlation.

### 3.7 Final Results and Figures

```text
notebooks/07_results_and_figures/01_model_performance.ipynb
notebooks/07_results_and_figures/02_final_comparison_table.ipynb
notebooks/07_results_and_figures/03_xai_results_summary.ipynb
notebooks/07_results_and_figures/04_xai_case_studies.ipynb
notebooks/07_results_and_figures/05_final_paper_figures_tables.ipynb
```

Purpose:

* Generate final paper-ready model performance summaries.
* Generate final comparison tables.
* Summarize XAI results.
* Prepare final figures and tables used in the manuscript.

## 4. Local Configuration

Before running the notebooks, create local configuration files from the provided examples.

### 4.1 Environment Variables

Copy:

```bash
cp configs/environment.example .env
```

Then edit `.env` and add your own Materials Project API key:

```bash
MP_API_KEY=your_own_materials_project_api_key
```

Do not commit `.env` to GitHub.

### 4.2 Local Paths

Copy:

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Then edit `configs/paths.yaml` according to your local machine.

Do not commit `configs/paths.yaml` to GitHub.

## 5. Files Intentionally Excluded from GitHub

The following files are intentionally excluded from the public repository:

```text
.env
configs/paths.yaml
03_Data/
data/
raw/
intermediate/
*.pt
*.pth
*.pkl
*.pickle
05_Models/
checkpoints/
models/
```

These files may contain private credentials, raw data, large intermediate graph files, local path information, or model checkpoints.

## 6. Result Verification

After reproducing the workflow, generated outputs should be compared against the values reported in the journal manuscript.

The most important outputs to verify are:

```text
1. MAE values for Metals-GIN, Metals-GCN, Polymers-GIN, and Polymers-GCN
2. Entropy values for attribution distributions
3. Top-k attribution mass fraction values
4. Spearman correlation results
5. Final paper comparison tables
6. Final paper figures
```

No values should be manually changed to match the manuscript. If reproduced outputs differ, the random seed, data version, split files, package versions, and local preprocessing outputs should be checked.

## 7. Reproducibility Notes

* Use the fixed train/validation/test split files generated by the splitting notebook.
* Do not create new splits when reproducing the reported experiments.
* Do not modify the model architectures when reproducing the reported experiments.
* Do not change the target properties.
* Do not mix outputs generated from different runs.
* Keep all local raw and intermediate data outside the public repository.
* Ensure that final result files are consistent with the submitted manuscript before public release.

## 8. Public Release Recommendation

Before making the repository public, check that:

```text
[ ] No API keys are committed.
[ ] No `.env` file is committed.
[ ] No `configs/paths.yaml` file is committed.
[ ] No raw Materials Project data is committed.
[ ] No raw PI1M data is committed.
[ ] No large PyTorch Geometric graph files are committed.
[ ] No model checkpoints are committed unless intentionally released.
[ ] Notebook outputs are cleaned or reviewed.
[ ] Final figures and tables match the manuscript.
[ ] README instructions are consistent with this reproducibility guide.
```