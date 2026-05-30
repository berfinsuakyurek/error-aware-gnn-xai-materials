# Data Access

This repository does not redistribute raw Materials Project or PI1M data files. The repository provides the code and workflow required to reproduce the data processing, graph construction, model training, explainability analysis, and final result generation used in the journal paper:

**Error-Aware Cross-Domain Evaluation of Graph Neural Network Explanations for Materials Property Prediction**

## 1. Metals Dataset: Materials Project

The metals dataset is derived from the Materials Project using the official Materials Project API.

Target property:

```text
formation_energy_per_atom
```

Users who want to reproduce the metals data collection step must:

1. Create or log in to a Materials Project account.
2. Obtain a personal Materials Project API key from the user dashboard.
3. Create a local `.env` file in the repository root.
4. Add the API key to the `.env` file:

```bash
MP_API_KEY=your_own_materials_project_api_key
```

Do not commit the `.env` file to GitHub.

The public repository only includes:

```text
configs/environment.example
```

with the placeholder:

```bash
MP_API_KEY=your_materials_project_api_key_here
```

The Materials Project download workflow is implemented in:

```text
notebooks/01_data_ingestion/01_metals_mp_dataset_download.ipynb
```

## 2. Polymers Dataset: PI1M

The polymers dataset is based on PI1M, a large-scale polymer informatics benchmark dataset.

Target property:

```text
synthetic accessibility score
```

The raw PI1M file is not redistributed in this repository. Users should obtain PI1M from its original public source and place it in their local data directory according to their local path configuration.

The PI1M ingestion workflow is implemented in:

```text
notebooks/01_data_ingestion/01_polymers_pi1m_dataset_ingestion.ipynb
```

## 3. Local Path Configuration

This repository provides an example path configuration file:

```text
configs/paths.example.yaml
```

To reproduce the workflow locally:

1. Copy the example file:

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

2. Edit `configs/paths.yaml` according to your local machine.

3. Do not commit `configs/paths.yaml` to GitHub.

The real `paths.yaml` file is ignored by `.gitignore` because it may contain user-specific local paths.

## 4. Data Files Not Included in the Repository

The following files and directories are intentionally excluded from GitHub:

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

These files may contain credentials, raw datasets, intermediate graph objects, model checkpoints, or large generated artifacts.

## 5. Reproducibility Workflow

After obtaining the required data access and configuring local paths, the workflow should be executed in the following order:

```text
1. notebooks/01_data_ingestion/
2. notebooks/02_data_cleaning/
3. notebooks/03_splitting/
4. notebooks/04_graph_construction/
5. notebooks/05_model_training/
6. notebooks/06_xai_attribution/
7. notebooks/07_results_and_figures/
```

This order follows the journal paper workflow:

```text
data ingestion → data cleaning → leakage-safe split → graph construction → GNN training → GNNExplainer attribution export → XAI stability metrics → final paper figures and tables
```

## 6. Important Notes

* Raw datasets are not included in the repository.
* Materials Project API credentials must remain private.
* Local absolute paths should not be committed.
* Final paper-ready tables and figures may be included under `results/` after manuscript consistency checking.
* Any reproduced result should be compared against the values reported in the journal manuscript.
