# Repository structure

```text
error-aware-gnn-xai-materials/
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── configs/
│   ├── environment.example
│   └── paths.example.yaml
├── docs/
│   ├── data_access.md
│   ├── reproducibility.md
│   └── repository_structure.md
├── reproducibility/
│   ├── README.md
│   ├── environment.yml
│   ├── notebooks/
│   │   ├── 01_grouped_splitting/
│   │   ├── 02_training/
│   │   ├── 03_primary_xai/
│   │   ├── 04_integrated_gradients/
│   │   ├── 05_representation_sensitivity/
│   │   ├── 06_leakage_and_topology/
│   │   ├── 07_polymetrix_tg/
│   │   └── 08_random_vs_grouped/
│   ├── scripts/
│   ├── manifests/
│   └── expected_results/
├── notebooks/        # historical early workflow retained for provenance
├── scripts/          # historical early workflow retained for provenance
├── results/          # lightweight public placeholders
└── src/              # historical package placeholders
```

The authoritative major-revision workflow is under `reproducibility/`. The
historical top-level notebooks and scripts remain available to document the earlier
workflow but must not be described as the final experimental protocol.

Large data, graph shards, feature sidecars, checkpoints, full prediction files,
attribution masks, local working outputs, and revision archives are intentionally
excluded.
