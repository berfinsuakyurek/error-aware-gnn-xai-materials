# Data access and provenance

Raw Materials Project, PI1M, and PolyMetriX files are not redistributed by this
repository. Users must obtain them from their respective providers and comply with
the applicable access and licensing terms.

## Materials Project snapshot

The archived study snapshot was collected through the official Materials Project API
with:

```text
deprecated=False
fields=[material_id, formation_energy_per_atom, formula_pretty]
```

The local download metadata records:

- retrieval timestamp: `2026-03-07T23:25:21.987380Z`;
- records: 154,879; and
- target: `formation_energy_per_atom`.

The archived raw parquet SHA-256 was:

```text
fd687a565b0f7f92bd4f5a080dc96f9d66829b3edf876b49edcab40932f54f85
```

The original metadata did not preserve a Materials Project database-release ID or
the historical `mp-api` package version. A new API query may therefore return a
different snapshot and must not be presented as an exact reconstruction of the
archived study data.

To make a new authorized query, copy `configs/environment.example` to `.env`, add
your own `MP_API_KEY`, and keep that file private.

## PI1M snapshot and SAS target

The archived source file was named `PI1M_v2.csv` and contained 995,799 rows with
two columns:

```text
SMILES
SA Score
```

The study used the existing `SA Score` field directly. It did not calculate a new SAS
target during ingestion or cleaning. The target is a computed synthetic-accessibility
score and must not be described as an experimentally measured polymer property.

The archived source CSV SHA-256 was:

```text
8b8d3ce5720d43a3c241385083aa34acfb8bf009b314cd4dc588f2d00ce9e77e
```

The historical metadata identifies the source as `PI1M_v2` but does not preserve a
provider release identifier or original download URL. Exact reproduction therefore
requires an authorized copy matching the recorded hash.

## PolyMetriX Tg sensitivity data

The exploratory Tg analysis used a locally archived curated PolyMetriX table. Four
red-reliability records were excluded, leaving 7,363 samples. The source table is not
redistributed here. The final split was polymer-class-disjoint but not scaffold-
disjoint; 456 of 730 test graphs shared a scaffold with the training set.

## Local path variables

The final reproducibility notebooks use environment variables rather than personal
absolute paths:

```text
JCAMD_DATA_ROOT   authorized source data and historical artifacts
JCAMD_WORK_ROOT   grouped-v2 working artifacts and generated outputs
```

`JCAMD_WORK_ROOT` defaults to `<repository>/work`. Both the default work directory
and local configuration files are excluded from Git.

`configs/paths.example.yaml` documents a more detailed optional directory layout for
legacy ingestion and graph-construction scripts. Not every historical script reads
that YAML file directly; scripts with legacy fixed relative paths must be reviewed
before execution.

## Files intentionally excluded

- API credentials and `.env`;
- raw and cleaned datasets;
- exact split tables containing full sample membership;
- PyTorch Geometric graph shards and edge-feature sidecars;
- model checkpoints;
- prediction-level exports;
- full attribution masks;
- large intermediate bootstrap and perturbation tables.

Compact manuscript result summaries and cryptographic integrity records are provided
under `reproducibility/expected_results/` and `reproducibility/manifests/`.

## Reproducibility boundary

The public repository supports code inspection, protocol inspection, environment
reconstruction, and verification of compact reported summaries. Exact end-to-end
numerical reproduction additionally requires authorized copies of the archived source
data and excluded large artifacts or rerunning the documented training and XAI
workflow. The repository must not be described as independently reproducing every
reported number without those inputs.
