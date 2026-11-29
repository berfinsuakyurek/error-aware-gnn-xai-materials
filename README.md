# Error-Aware Cross-Domain Evaluation of Graph Neural Network Explanations for Materials Property Prediction

This repository contains the code and compact verification materials for the JCAMD
major revision. The study evaluates predictive performance and explanation behaviour
for crystalline-material formation-energy prediction and polymer
synthetic-accessibility prediction using GIN and GCN models.

## Scientific scope

The final workflow includes:

- predefined-group-disjoint (`grouped-v2`) train/validation/test assignment;
- node-only and edge-aware GIN/GCN configurations;
- five independently trained predictive seeds (11, 22, 33, 44, and 55);
- a fixed diagnostic XAI cohort of 240 test graphs per domain;
- three model seeds and three GNNExplainer seeds for the primary XAI analysis;
- attribution concentration, explainer-seed stability, model-seed stability, and
  reciprocal-edge deletion fidelity with matched random controls;
- graph bootstrap, joint seed/group bootstrap, permutation testing, and BH-FDR;
- Integrated Gradients sensitivity analyses;
- representation-and-architecture sensitivity analyses;
- structural-similarity, perturbation-topology, historical leakage-control, and
  random-split versus grouped-v2 sensitivity analyses; and
- an exploratory PolyMetriX glass-transition-temperature analysis.

Grouped-v2 guarantees disjointness only under the predefined composition,
scaffold, and topology grouping rules. It does not establish complete structural
independence. Node-only versus edge-aware comparisons change graph information,
message passing, and model capacity together and are therefore not controlled
edge-feature ablations. Cross-domain differences are task- and
configuration-specific rather than isolated causal effects of material class.

## Repository layout

```text
configs/                 Example local configuration
docs/                    Data-access and reproducibility documentation
notebooks/               Historical early workflow retained for provenance
scripts/                 Historical early script workflow retained for provenance
reproducibility/         Final major-revision workflow
  notebooks/             Clean publication copies grouped by analysis stage
  scripts/               A5 analyses, final figures, and manifest verification
  manifests/             Integrity records for compact published outputs
  expected_results/      Small frozen result tables used in the manuscript
results/                 Lightweight public result placeholders
```

The historical top-level `notebooks/` and `scripts/` directories do not by
themselves reproduce the final major-revision protocol. Use `reproducibility/` for
the final workflow and consult its execution guide.

## Data and target provenance

### Crystalline materials

Materials Project records were retrieved through the official API using
`deprecated=False` and the fields `material_id`, `formation_energy_per_atom`, and
`formula_pretty`. The archived local snapshot contained 154,879 records. The exact
database release and historical `mp-api` version were not retained in the original
download metadata, so the archived snapshot—not a new API query—is authoritative
for exact reproduction.

### PI1M polymers

The archived `PI1M_v2.csv` contained 995,799 rows with `SMILES` and `SA Score`
columns. The synthetic-accessibility score was taken directly from that source
column and was not recalculated in this study. SAS is a computed accessibility score,
not an experimentally measured polymer property.

Raw datasets are not redistributed. See `docs/data_access.md` for access conditions,
snapshot hashes, and limitations.

## Environment

The verified revision environment used Python 3.11.11. Install the pinned packages:

```bash
python -m pip install -r requirements.txt
```

or create the supplied environment:

```bash
conda env create -f reproducibility/environment.yml
conda activate jcamd-revision
```

Hardware-specific PyTorch/PyG installation requirements may require following the
official package instructions before installing the remaining dependencies.

## Local configuration

Copy the environment example and edit only the local copy:

```bash
cp configs/environment.example .env
```

The reproducibility notebooks use:

- `JCAMD_DATA_ROOT`: authorized local source-data and historical-artifact root;
- `JCAMD_WORK_ROOT`: optional grouped-v2 working root, defaulting to `work/` in the
  repository; and
- `MP_API_KEY`: needed only for a new Materials Project API query, not for analysis
  of an authorized archived snapshot.

Never commit `.env`, raw data, graph shards, checkpoints, prediction-level exports,
or full attribution masks.

## Running the workflow

Do not select **Run All** across the entire repository. Some notebooks train models
or run long XAI and perturbation jobs. Follow:

```text
reproducibility/README.md
```

It classifies every notebook as summary analysis, artifact construction, model
training, or long XAI execution. Five-seed predictive results and three-model-seed
primary XAI results must remain distinct.

## Compact expected results

Small tables underlying the manuscript are available in
`reproducibility/expected_results/`. Verify them without changing any artifact:

```bash
python reproducibility/scripts/verify_manifest.py \
  reproducibility/manifests/expected_results_sha256.csv --root .
```

These files do not replace the unavailable raw datasets, graph shards, model
checkpoints, or full attribution exports. They support numerical and provenance
inspection of the reported summaries.

## Interpretation limits

Attribution concentration, stability, and deletion fidelity are distinct diagnostics.
None independently establishes physical, chemical, or causal explanation
correctness. Residual similarity remains after predefined-group separation, and
equal-budget graph perturbations can cause unequal topological disruption.

## Public-release policy

The repository excludes:

- credentials and local configuration;
- Materials Project and PI1M raw/processed data;
- grouped graph shards and feature sidecars;
- model checkpoints and prediction-level exports;
- full XAI mask collections;
- local revision archives and manuscript source backups.

The compact published result tables contain no credentials or user-specific paths.

## License and citation

Code is released under the MIT License. Citation metadata is provided in
`CITATION.cff`. No article DOI should be added until an authoritative DOI exists.
