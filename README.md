# Error-Aware Cross-Domain Evaluation of GNN Explanations for Materials Property Prediction

This repository contains the reproducibility materials for the journal paper:

**Error-Aware Cross-Domain Evaluation of Graph Neural Network Explanations for Materials Property Prediction**

The study evaluates graph neural network prediction and explanation behaviour across two materials domains:

- crystalline metals from the Materials Project
- polymers from PI1M

The repository is prepared to support transparent peer review, reproducibility inspection, and future reuse of the code workflow.

---

## Repository Scope

This repository provides code and documentation for:

- data ingestion
- data cleaning
- leakage-safe train/validation/test splitting
- graph construction
- GIN and GCN model training
- GNNExplainer attribution export
- explanation stability metric computation
- final result tables and paper figures

The repository does **not** include private credentials, raw datasets, generated graph files, trained model checkpoints, or large intermediate artifacts.

---

## Research Overview

The workflow compares metals and polymers under a controlled graph-learning setting.

### Domains

| Domain | Source | Input representation | Prediction target |
|---|---|---|---|
| Metals | Materials Project | crystal/CIF-derived graphs | `formation_energy_per_atom` |
| Polymers | PI1M | SMILES-derived molecular graphs | synthetic accessibility score |

### Models

The repository includes both:

- Graph Isomorphism Network (GIN)
- Graph Convolutional Network (GCN)

### Explainability

Post-hoc explanation is performed using GNNExplainer. The exported edge-level attributions are used to compute explanation-focused metrics such as:

- attribution entropy
- top-k attribution mass fraction
- error-aware attribution summaries
- stability-related comparison metrics

---

## Repository Structure

```text
error-aware-gnn-xai-materials/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── CITATION.cff
├── configs/
│   ├── environment.example
│   └── paths.example.yaml
├── docs/
│   ├── data_access.md
│   ├── reproducibility.md
│   └── repository_structure.md
├── notebooks/
│   ├── 01_data_ingestion/
│   ├── 02_data_cleaning/
│   ├── 03_splitting/
│   ├── 04_graph_construction/
│   ├── 05_model_training/
│   ├── 06_xai_attribution/
│   └── 07_results_and_figures/
├── scripts/
│   ├── 01_data_ingestion/
│   ├── 02_data_cleaning/
│   ├── 03_splitting/
│   ├── 04_graph_construction/
│   ├── 05_model_training/
│   ├── 06_xai_attribution/
│   └── 07_results_and_figures/
├── results/
│   ├── model_performance/
│   ├── xai_metrics/
│   ├── spearman_analysis/
│   └── paper_figures_tables/
└── src/
    ├── data/
    ├── graphs/
    ├── models/
    ├── explainability/
    └── utils/
```

---

## Scripts and Notebooks

The repository contains both notebooks and Python script versions of the workflow.

### Recommended for GitHub inspection

Use the files under:

```text
scripts/
```

The Python scripts are intended for browser-based code inspection and reviewer readability.

### Retained for local interactive execution

The original notebook workflow is retained under:

```text
notebooks/
```

If GitHub fails to render `.ipynb` notebook previews, reviewers should use the corresponding `.py` files under `scripts/` for browser-based inspection. The notebook files are retained for local interactive execution.

---

## Workflow Order

The intended workflow order is:

```text
01_data_ingestion
→ 02_data_cleaning
→ 03_splitting
→ 04_graph_construction
→ 05_model_training
→ 06_xai_attribution
→ 07_results_and_figures
```

The same high-level workflow is used for both materials domains, with domain-specific processing steps for crystalline metals and polymers.

---

## Data Access

Raw datasets are not included in this repository.

### Materials Project

Materials Project data access requires a local API key.

Create a local `.env` file in the repository root:

```text
MP_API_KEY=your_materials_project_api_key_here
```

The `.env` file is excluded from GitHub and must not be committed.

A template is provided at:

```text
configs/environment.example
```

### PI1M

The PI1M raw file is not redistributed in this repository. Users should obtain the dataset from its original source and place it in the local data directory expected by the scripts.

Further notes are provided in:

```text
docs/data_access.md
```

---

## Local Data and Output Directories

The workflow expects local data and output folders such as:

```text
03_Data/
05_Models/
06_Results/
```

These folders are intentionally excluded from the public repository because they may contain:

- raw data
- cleaned data
- graph shards
- model checkpoints
- attribution files
- generated result tables
- generated figures

Only lightweight placeholder files or selected reproducibility materials should be committed.

---

## Environment Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

For RDKit, installation through conda-forge may be more reliable:

```bash
conda install -c conda-forge rdkit
```

Depending on the machine and operating system, PyTorch and PyTorch Geometric may require installation commands specific to the available hardware and Python version.

---

## Reproducibility Notes

The code uses fixed seeds where applicable. The workflow is designed around leakage-safe train/validation/test splits and consistent processing across domains.

Important reproducibility assumptions:

- raw data must be obtained locally
- private credentials must be configured locally
- generated data, models, and result artifacts are not committed by default
- scripts should be executed in the documented workflow order
- final generated results should be checked against the submitted manuscript before public release

Additional details are provided in:

```text
docs/reproducibility.md
```

---

## Main Script Groups

### 1. Data ingestion

```text
scripts/01_data_ingestion/
```

Downloads or ingests the raw metals and polymer datasets.

### 2. Data cleaning

```text
scripts/02_data_cleaning/
```

Cleans the raw datasets and prepares target-specific clean data files.

### 3. Splitting

```text
scripts/03_splitting/
```

Creates fixed train/validation/test splits and summarizes split files.

### 4. Graph construction

```text
scripts/04_graph_construction/
```

Constructs graph representations for metals and polymers.

### 5. Model training

```text
scripts/05_model_training/
```

Trains GIN and GCN models for both domains.

### 6. XAI attribution

```text
scripts/06_xai_attribution/
```

Exports GNNExplainer edge-level attributions and computes explanation metrics.

### 7. Results and figures

```text
scripts/07_results_and_figures/
```

Generates model performance summaries, XAI result summaries, case-study figures, comparison tables, and paper-ready outputs.

---

## Public Repository Safety

This repository is prepared so that the following files are not committed:

- `.env`
- API keys
- raw datasets
- cleaned datasets
- graph files
- model checkpoints
- large intermediate artifacts
- generated private result files

Before making the repository public, run:

```bash
git status
git ls-files | grep -E "(\.env|\.pt|\.pth|\.pkl|\.parquet|\.csv|\.jsonl|\.h5|\.zip)$"
grep -R "OneDrive\|Desktop\|Users/berfin\|MP_API_KEY=" . --exclude-dir=.git --exclude=.env
```

If `.env`, private paths, raw data, checkpoints, or large artifacts appear in tracked files, the repository should not be made public until they are removed.

---

## License

This repository is released under the MIT License.

See:

```text
LICENSE
```

---

## Citation

If you use this repository, please cite the accompanying journal paper and this repository.

Repository citation metadata is provided in:

```text
CITATION.cff
```

---

## Notes for Reviewers

This repository is prepared to support transparent peer review and reproducibility. The workflow is notebook-based, but Python script versions are provided for easier GitHub inspection.

The repository intentionally excludes private credentials, raw data files, generated graph files, large intermediate artifacts, and model checkpoints.

If GitHub fails to render notebook previews, please inspect the corresponding Python scripts under:

```text
scripts/
```

The notebooks are retained for local interactive execution, while the scripts provide a readable version of the full workflow.
