# Reproducibility guide

This guide describes the final major-revision workflow. Historical top-level
notebooks and scripts are retained for provenance but do not by themselves represent
the final protocol.

## 1. Install the verified environment

The inspected revision environment used Python 3.11.11. Either install the pinned
requirements:

```bash
python -m pip install -r requirements.txt
```

or create the supplied environment:

```bash
conda env create -f reproducibility/environment.yml
conda activate jcamd-revision
```

PyTorch and PyTorch Geometric installation can be hardware-specific. Confirm the
official installation instructions for the target CPU/GPU platform if the pinned
wheel cannot be installed directly.

## 2. Configure local roots

Copy the environment template:

```bash
cp configs/environment.example .env
```

Set:

```text
JCAMD_DATA_ROOT=/authorized/local/data-and-artifact/root
JCAMD_WORK_ROOT=/versioned/local/work/root
```

`JCAMD_WORK_ROOT` is optional and defaults to `<repository>/work`. `MP_API_KEY` is
required only for a new Materials Project query. Do not commit `.env`.

## 3. Understand the implemented order

The historical workflow cleaned data and constructed graphs before final grouped-v2
assignment. Leakage groups were then constructed and the existing graphs were
deterministically reassigned while maintaining predefined group integrity. The
workflow was therefore not strictly split-first. No globally fitted feature scaler or
learned graph featurizer was identified for the primary tasks.

Grouped-v2 uses domain-specific criteria:

- crystals: transitive components based on shared reduced formula or atom-labelled
  topology fingerprints;
- polymers: canonical Bemis–Murcko scaffold where available and anonymous topology
  fingerprints otherwise.

These rules prevent overlap of the defined groups; they do not eliminate all residual
structural or chemical similarity.

## 4. Final notebook workflow

Use `reproducibility/notebooks/`, not the historical top-level notebooks. Detailed
execution classes are in `reproducibility/README.md`.

Recommended dependency order:

```text
01_grouped_splitting
→ 02_training
→ 03_primary_xai
→ 04_integrated_gradients
→ 05_representation_sensitivity
→ 06_leakage_and_topology
→ 07_polymetrix_tg
→ 08_random_vs_grouped
→ compact summaries and final figures
```

Do not run the whole directory at once. Training and long XAI notebooks require
manual execution after preflight validation.

## 5. Model and seed protocol

The primary predictive workflow uses node-only and edge-aware GIN/GCN models for
two domains and five seeds (11, 22, 33, 44, 55), for 40 trained configurations.
Training is capped at 20 epochs with validation-RMSE checkpoint selection and early
stopping after at least five epochs, patience four, and minimum improvement
`1e-4`. Batch sizes are 128 for crystals and 256 for polymers.

Primary GNNExplainer analyses use model seeds 11, 22, and 33 and explainer seeds
11, 22, and 33 on 240 diagnostic graphs per domain. Five-seed predictive and
three-model-seed XAI evidence must not be pooled or described as the same sampling
design.

The recorded hyperparameters were fixed configurations. No preserved evidence of a
systematic grid, random, Optuna, or validation-based hyperparameter search was found;
do not claim that the configuration was optimized.

## 6. Explanation analyses

The final workflow evaluates:

- GNNExplainer concentration per individual mask before graph/model averaging in
  the primary Figure 5 analysis;
- explainer-seed and model-seed stability separately;
- reciprocal-edge deletion at 5%, 10%, and 20% with ten equal-budget random
  controls;
- 20 prespecified error–XAI Spearman tests with graph bootstrap, permutation tests,
  and BH-FDR;
- node-only IG50 and edge-aware IG32 representation sensitivity; and
- node-only PolyMetriX Tg IG32 with an implicit zero baseline in the inspected
  PyG/Captum implementation.

Section 4.6.1 uses a distinct GNNExplainer aggregation: three signed explainer masks
are averaged element-wise within each trained model before concentration metrics are
calculated. This must not be confused with the primary Figure 5 procedure.

Concentration, stability, and deletion fidelity do not establish physical or chemical
correctness.

## 7. Compact result verification

Verify the published small result tables without rerunning experiments:

```bash
python reproducibility/scripts/verify_manifest.py \
  reproducibility/manifests/expected_results_sha256.csv --root .
```

The expected result directory includes the authoritative A2.2 joint seed/group
intervals. Conditional-group and joint seed/group intervals are different uncertainty
procedures and must remain labelled separately.

## 8. Manual execution gates

Before any training or XAI run:

1. confirm the source-data snapshot and hashes;
2. confirm grouped-v2 membership and graph ordering;
3. confirm the output directory is new or explicitly resumable;
4. confirm existing frozen evidence cannot be overwritten;
5. run notebook preflight cells;
6. enable any explicit manual training/evaluation gate only after all checks pass.

Do not change a seed, split, model definition, cohort, baseline, integration-step
count, deletion rule, or bootstrap procedure merely to match an expected result.

## 9. Release checks

Before committing or publishing:

- verify no `.env`, credential, API key, or personal path is tracked;
- verify no raw data, graph shard, checkpoint, full prediction file, or mask archive
  is included;
- verify all public notebooks have cleared outputs and execution counts;
- verify `local_revision/`, `work/`, and ZIP archives are ignored;
- verify all compact result hashes;
- verify the README matches the manuscript terminology;
- record the final Git commit and create a versioned submission release.

## 10. Known limits

- Exact source-provider release IDs were not preserved for the archived PI1M and
  Materials Project snapshots.
- Large artifacts and checkpoints are not public.
- Some historical scripts use fixed relative paths and are retained only for
  provenance.
- Three training runs reached the 20-epoch cap without independently verified
  convergence.
- PolyMetriX Tg splits retain documented scaffold overlap.
- Random-split versus grouped-v2 comparisons measure protocol sensitivity and do not
  isolate a causal leakage effect.
