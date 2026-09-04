# ChronoWeave

<img width="1024" height="559" alt="image" src="https://github.com/user-attachments/assets/66d62c21-f150-4719-bd94-72905dfd63be" />


[![CI](https://github.com/antofallea/chronoweave/actions/workflows/ci.yml/badge.svg)](https://github.com/antofallea/chronoweave/actions/workflows/ci.yml)

**ChronoWeave is a pluggable vector index for AI retrieval where similarity is not enough.** It ranks normalized embeddings with explicit, auditable contributions from semantic similarity, temporal freshness, source-aware evidence, and corroboration strength.

It is aimed at RAG, agent memory, fact-sensitive retrieval and continual systems where a newer or more similar item should not automatically outrank a corroborated source.

> Alpha research software. The included benchmark is synthetic and demonstrates a defined trade-off; it does not claim to outperform optimized ANN engines on all workloads.

## Why it exists

Most vector engines can store metadata, but time and reliability commonly become a post-filter or an ad-hoc prompt instruction. ChronoWeave makes them part of the query contract:

```python
from chronoweave import ChronoWeave, ScoringWeights

index = ChronoWeave(
    dimension=768,
    backend="lsh",  # "flat", "faiss-flat", or "faiss-hnsw" also available
    backend_options={"planes": 16, "probe_radius": 2, "temporal_width": 3600},
    weights=ScoringWeights(semantic=.45, recency=.15, evidence=.30, support=.10),
)
index.upsert(
    "paper:42", embedding, timestamp=now, payload={"text": chunk},
    support=3.0, contradiction=0.0,
    source_id="crossref", source_group="scholarly-index", source_weight=1.0,
)
hits, trace = index.query(query_embedding, now=now, min_timestamp=now - 30 * 86400, k=8, with_trace=True)
```

Every `QueryHit` exposes its score, cosine, recency, posterior reliability, support, contradiction and temporal/semantic address. `QueryTrace` exposes candidate pruning.

## Scoring contract

Each signal is normalized to `[0, 1]`:

- `semantic = max(0, cosine(q, x))`
- `recency = exp(-decay * age)`
- `reliability = (S + prior) / (S + C + 2 * prior)`
- `support_strength = S / (S + support_half_saturation)`

The final score is an explicit weighted mean:

```text
score = (ws * semantic + wt * recency + we * reliability + wc * support_strength)
        / (ws + wt + we + wc)
```

Use `ScoringWeights` to change the trade-off. The test suite verifies monotonicity of all four components.

## Source-aware evidence

Evidence is not a single static number. Every upsert carries a `source_id`, a `source_group`, a source weight and a support/contradiction contribution. Contributions by the same source accumulate. For each correlation group, only the strongest weighted source contributes; group contributions are then summed. This prevents syndicated copies of one source from posing as independent corroboration.

See [the formal specification](docs/formal_specification.md) for the aggregation law and conflict semantics.

## Backends

| Backend | Candidate generation | Time/evidence behavior | Notes |
|---|---|---|---|
| `flat` | exact Python cosine scan | native score after full scan | recall oracle and correctness control |
| `lsh` | random-hyperplane LSH with temporal bins | native bin pruning before scoring | default ChronoWeave layout |
| `faiss-flat` | FAISS `IndexFlatIP` | time/evidence post-filter | optional `faiss` extra |
| `faiss-hnsw` | FAISS `IndexHNSWFlat` | time/evidence post-filter | reference adapter; rebuilds on mutation |

The FAISS adapters follow FAISS's index/add/search model. `faiss-hnsw` prioritizes transparent correctness over update throughput, because its reference adapter rebuilds for mutations.

## Persistence and concurrent updates

Pass `storage_path` to enable a durable JSONL WAL and atomic snapshot:

```python
index = ChronoWeave(384, storage_path="./state")
index.upsert("claim:7", vector, timestamp=now, mutation_id="ingest-7-v1")
index.checkpoint()

# On restart, snapshot and remaining WAL are recovered automatically.
recovered = ChronoWeave(384, storage_path="./state")
```

- The WAL is fsync'd before in-memory mutation.
- `mutation_id` makes retries idempotent.
- Operations are linearizable inside one process via `RLock`.
- Content uses the deterministic maximum `(timestamp, mutation_id)`; source evidence contributions are commutative.
- Multiple cooperative processes append through an advisory file lock and call `sync()` to ingest one another's WAL entries. `checkpoint()` serializes snapshot/truncation under that same lock.

Read [persistence semantics](docs/persistence.md) before production use.

## Installation

```bash
git clone https://github.com/antofallea/chronoweave.git
cd chronoweave
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[faiss,dev]"
```

The core library has no mandatory third-party dependency. The `faiss` extra enables FAISS flat/HNSW backends and the full comparison benchmark.

## Verification and benchmark

```bash
python -m unittest discover -s tests -v
python benchmarks/run_benchmarks.py
# Optional, with the `paper` extra installed:
python benchmarks/render_chart.py
```

The benchmark produces CSV, JSON and Markdown under `results/`. It compares native ChronoWeave LSH, exact evidence retrieval, semantic-only LSH, and actual FAISS `IndexFlatIP` followed by ChronoWeave post-filtering. It reports `trusted@1`, `topic@1`, `recall@10`, p50/p95 latency, candidate counts and two clearly labeled memory metrics.

## Repository map

- `src/chronoweave/backends.py`: backend protocol and flat/LSH/FAISS adapters.
- `src/chronoweave/store.py`: query contract, source ledger, WAL integration and concurrency semantics.
- `src/chronoweave/evidence.py`: score and correlated-source aggregation law.
- `src/chronoweave/persistence.py`: WAL and snapshot primitives.
- `tests/`: unit, monotonicity, WAL/recovery, concurrency and optional FAISS tests.
- `benchmarks/`: seeded benchmark runner.
- `docs/`: architecture, formal model, persistence and reproducibility guides.
- `paper/`: research paper source and generated deliverables.

## Scope and limitations

ChronoWeave is not a replacement for a tuned vector database. The LSH implementation trades recall for pruning; FAISS filter post-processing may require large candidate budgets; cross-process writers must call `sync()`; distributed consensus, encryption at rest, sharding and robust adversarial source-reputation policies are out of scope for v0.2.

## Contributing and citation

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
