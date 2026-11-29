# JCAMD reproducibility workflow

This directory contains cleaned, publication-oriented copies of the notebooks and
scripts used for the major revision. The historical working copies and frozen
experimental artifacts are not stored here and are not modified by this package.

## Important execution rule

Do not run every notebook in one operation. Several notebooks train models,
construct graphs, generate explanations, or perform long perturbation analyses.
Run a notebook only after its required inputs have been validated.

The public copies have no saved outputs or execution counts. Their original results
remain represented by the frozen result tables and provenance manifests.

## Path configuration

Before running a notebook, set:

- `JCAMD_DATA_ROOT`: authorized local root containing the source datasets and
  historical graph artifacts.
- `JCAMD_WORK_ROOT` (optional): root for grouped-v2 artifacts and new outputs.
  It defaults to `<repository>/work`.

No API key, raw dataset, checkpoint, graph shard, or full attribution-mask
collection is distributed in this repository.

## Execution classes

### Class A — Read-only or summary analysis

These notebooks consume existing frozen outputs and do not train models. They are
the first candidates for manual validation after the required artifacts are present:

- `02_training/10_multiseed_training_quality_control.ipynb`
- `02_training/11_final_multiseed_metrics_and_confidence_intervals.ipynb`
- `03_primary_xai/15_xai_multilevel_stability_and_concentration.ipynb`
- `03_primary_xai/17_error_xai_associations_and_final_tables.ipynb`
- `04_integrated_gradients/19_full_integrated_gradients_comparison.ipynb`
- `05_representation_sensitivity/22_geometry_feature_feasibility_audit.ipynb`
- `05_representation_sensitivity/27_representation_sensitivity_bootstrap.ipynb`
- `05_representation_sensitivity/30_representation_xai_paired_comparison.ipynb`
- `07_polymetrix_tg/32_polymetrix_tg_feasibility_audit.ipynb`
- `07_polymetrix_tg/37_tg_vs_sa_target_sensitivity_comparison.ipynb`

Some of these notebooks write compact summary tables. Use a disposable or
versioned work directory when validating them.

### Class B — Cohort, split, graph, or feature construction

These notebooks write derived artifacts and must not be run until paths, source
versions, and existing-output safeguards have been checked:

- `01_grouped_splitting/05_grouped_splits_for_retraining.ipynb`
- `01_grouped_splitting/05b_balanced_group_assignment.ipynb`
- `01_grouped_splitting/06_reshard_graphs_grouped_v2.ipynb`
- `03_primary_xai/12_build_grouped_v2_xai_cohort.ipynb`
- `05_representation_sensitivity/24_generate_full_edge_feature_sidecars.ipynb`
- `06_leakage_and_topology/20_build_matched_leakage_control_cohort.ipynb`
- `07_polymetrix_tg/33_polymetrix_tg_class_split_and_graphs.ipynb`
- `07_polymetrix_tg/35_polymetrix_tg_xai_cohort_and_smoke.ipynb`

### Class C — Model training

Run manually only. These notebooks may take hours and create checkpoints:

- `02_training/09_resumable_multiseed_retraining.ipynb`
- `02_training/26_resumable_edge_aware_multiseed_training.ipynb`
- `02_training/31_extend_node_and_edge_models_to_five_seeds.ipynb`
- `07_polymetrix_tg/34_polymetrix_tg_five_seed_training.ipynb`
- `08_random_vs_grouped/38_r1_02_random_vs_grouped_v2_gcn.ipynb`

Notebook 38 contains explicit manual gates. Training and evaluation must be enabled
only after its preflight checks pass.

### Class D — Long XAI, inference, or perturbation execution

Run manually only after checkpoints, cohorts, graph ordering, and masks have been
validated:

- `03_primary_xai/14_full_grouped_v2_multilevel_xai.ipynb`
- `03_primary_xai/16_reciprocal_edge_deletion_fidelity.ipynb`
- `05_representation_sensitivity/29_full_edge_aware_xai_and_fidelity.ipynb`
- `06_leakage_and_topology/21_leakage_control_prediction_and_fidelity.ipynb`
- `07_polymetrix_tg/36_full_polymetrix_tg_xai_and_fidelity.ipynb`
- `scripts/run_a5_additional_analyses.py`

## Figure production

`scripts/generate_final_figures.py` regenerates figures only from saved grouped-v2
artifacts. It does not train models or rerun XAI, but it writes figure and manifest
outputs. Use a versioned work directory and verify all inputs before execution.

## Recommended order

1. Verify environment and authorized data access.
2. Verify source-data hashes and split definitions.
3. Run Class B construction only if the corresponding frozen artifacts are absent.
4. Run Class C training only when reproduction of checkpoints is explicitly needed.
5. Freeze and hash checkpoints, cohorts, and graph order.
6. Run Class D explainability and perturbation jobs.
7. Run Class A summaries and statistical analyses.
8. Generate figures from the verified saved outputs.
9. Compare compact outputs with `expected_results/` and validate manifests.

## Scientific interpretation constraints

- Grouped-v2 is disjoint only under its predefined grouping rules; it does not prove
  complete structural independence.
- Node-only versus edge-aware comparisons are representation-and-architecture
  sensitivity analyses, not controlled edge-feature ablations.
- Five-seed predictive results and three-model-seed primary XAI results must remain
  distinct.
- Concentration, stability, and deletion fidelity do not independently establish
  physical or chemical explanation correctness.
- The PolyMetriX Tg analysis is exploratory and retains documented scaffold overlap.
