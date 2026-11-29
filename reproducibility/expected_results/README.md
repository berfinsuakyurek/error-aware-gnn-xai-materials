# Expected compact results

These CSV files are compact, frozen result summaries used to validate the values
reported in the revised manuscript. They do not contain raw datasets, graph shards,
model checkpoints, full prediction exports, or complete attribution masks.

The tables cover five-seed predictive metrics, authoritative representation-
sensitivity intervals, the 20 error–XAI tests, Figure 5 and Figure 6 provenance,
Integrated Gradients summaries, PolyMetriX Tg summaries, paired split-protocol
intervals, and the A5.1/A5.2 supplementary analyses.

Use `../scripts/verify_manifest.py` with
`../manifests/expected_results_sha256.csv` to verify file integrity. Confidence
intervals from different procedures are not interchangeable; consult the manuscript
and reproducibility workflow before interpreting a table.
