# Reproducibility protocol

## Environment

- Python 3.10+.
- Install `pip install -e ".[faiss,dev]"` for the complete FAISS comparison.
- Run `python -m unittest discover -s tests -v` and `python benchmarks/run_benchmarks.py` from repository root.
- All benchmark data is generated locally from seeds 11, 29 and 47; no API, GPU, or download is required after dependency installation.

## Fixed workload

The runner uses 32-dimensional vectors, 48 topics, 12 hyperplanes, probe radius 1, 60-unit time bins and datasets of 2,000, 4,000 and 8,000 records. Every topic supplies one recent verified record, one semantically closer but strongly contested record, and a historical tail. Queries require `timestamp >= 900` at logical time 1,000.

## Methods

1. `ChronoWeave-LSH`: native temporal-bin LSH and full weighted evidence score.
2. `ExactEvidence`: complete flat scan and the same score; recall oracle.
3. `SemanticLSH`: same LSH candidate generator but semantic-only scoring.
4. `FaissFlatPostFilter`: real FAISS `IndexFlatIP` candidate retrieval followed by time/evidence post-filter and the same full score.

The FAISS candidate budget is `k * 128`; it makes post-filter recall observable rather than assuming metadata filtering is free.

## Metrics

- `trusted@1`: first result has expected topic and verified-source flag;
- `topic@1`: first result has expected topic;
- `recall@10`: overlap with `ExactEvidence` top 10;
- p50/p95 query milliseconds after warm-up;
- semantic candidates examined per query;
- `memory_estimate_mb`: transparent vector/index/ledger lower-bound estimate;
- `python_peak_mb`: `tracemalloc` peak during build, explicitly excluding native FAISS allocations;
- speedup relative to exact evidence scan on the same machine.

## Limits

This is a deliberately targeted synthetic task. It validates the expected trade-off between evidence-aware pruning, exact recall and post-filtering. It is not an ANN leaderboard and does not establish general performance against tuned FAISS, HNSW, IVF-PQ, GPU implementations or production vector databases.
