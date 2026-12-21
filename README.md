# ChronoWeave

<img width="1024" height="559" alt="image" src="https://github.com/user-attachments/assets/66d62c21-f150-4719-bd94-72905dfd63be" />


<p align="left">
  <a href="https://antofallea.github.io/ChronoWeave/">
    <img src="https://img.shields.io/badge/Live_Playground-Try_in_Browser-0284c7?style=for-the-badge&logo=githubpages&logoColor=white" alt="Live Interactive Playground" />
  </a>
  <a href="https://github.com/antofallea/ChronoWeave/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/antofallea/ChronoWeave/ci.yml?style=for-the-badge&label=CI&logo=githubactions" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core_Deps-Zero-00c835?style=for-the-badge" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/MCP-Stdio_Server-7c3aed?style=for-the-badge" alt="MCP Server" />
  <a href="https://github.com/antofallea/ChronoWeave/releases">
    <img src="https://img.shields.io/github/v/release/antofallea/ChronoWeave?style=for-the-badge&color=0ea5e9" alt="Latest Release" />
  </a>
  <img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge" alt="MIT License" />
</p>

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-antofallea-chronoweave-fdc89d42/badge.svg)](https://www.tensorblock.co/mcp/servers/github-antofallea-chronoweave-fdc89d42)

<p align="left">
  <a href="https://github.com/TeleAI-UAGI/Awesome-Agent-Memory">
    <img src="https://img.shields.io/badge/Listed_In-Awesome_Agent_Memory_(TeleAI)-00c835?style=flat-square&logo=awesomelists&logoColor=white" alt="TeleAI Awesome Agent Memory" />
  </a>
  <a href="https://github.com/tfatykhov/awesome-agent-memory/pull/68">
    <img src="https://img.shields.io/badge/Listed_In-Awesome_Agent_Memory_(tfatykhov)-16a34a?style=flat-square&logo=awesomelists&logoColor=white" alt="tfatykhov awesome-agent-memory" />
  </a>
  <a href="https://github.com/TensorBlock/awesome-mcp-servers/pull/10868">
    <img src="https://img.shields.io/badge/Listed_In-TensorBlock_Awesome_MCP-7c3aed?style=flat-square&logo=awesomelists&logoColor=white" alt="TensorBlock awesome-mcp-servers" />
  </a>
  <a href="https://github.com/abordage/awesome-mcp/pull/475">
    <img src="https://img.shields.io/badge/Listed_In-abordage_Awesome_MCP-0284c7?style=flat-square&logo=awesomelists&logoColor=white" alt="abordage awesome-mcp" />
  </a>
  <a href="https://github.com/AIAnytime/Awesome-MCP-Servers/pull/1310">
    <img src="https://img.shields.io/badge/Listed_In-AIAnytime_Awesome_MCP-0ea5e9?style=flat-square&logo=awesomelists&logoColor=white" alt="AIAnytime Awesome-MCP-Servers" />
  </a>
  <a href="https://github.com/mcpHQ/awesome-mcp-servers/pull/1841">
    <img src="https://img.shields.io/badge/Listed_In-mcpHQ_Awesome_MCP-f59e0b?style=flat-square&logo=awesomelists&logoColor=black" alt="mcpHQ awesome-mcp-servers" />
  </a>
  <a href="https://github.com/Sagargupta16/awesome-mcp-servers/pull/1418">
    <img src="https://img.shields.io/badge/Listed_In-Sagargupta16_Awesome_MCP-10b981?style=flat-square&logo=awesomelists&logoColor=white" alt="Sagargupta16 awesome-mcp-servers" />
  </a>
</p>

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

### Quick demo: echo-chamber vs corroborated evidence

Run the included zero-dependency demo ([`examples/rag_stale_vs_corroborated.py`](examples/rag_stale_vs_corroborated.py)):

```bash
PYTHONPATH=src python3 examples/rag_stale_vs_corroborated.py
```

Pure cosine similarity would rank `claim:echo` #1 (`1.000`), even though it is 60 days old, contradicted, and repeated only by 3 syndicated mirrors in the same `source_group`. ChronoWeave caps correlated mirrors to one source contribution and promotes the fresh, independently corroborated claim:

```text
Rank  Key                Score  Cosine  Recency  Reliab  Support
----------------------------------------------------------------
#1    claim:verified     0.859   0.940    0.996   0.818     3.50
#2    claim:rumor        0.741   0.971    0.999   0.500     0.20
#3    claim:echo         0.587   1.000    0.003   0.409     0.80
```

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

## Model Context Protocol (MCP) Server for AI Agents

ChronoWeave ships with a **zero-dependency stdio MCP server** (`chronoweave-mcp`) so Claude Desktop, Cursor, Windsurf, Codex, and other MCP clients can use temporal, source-corroborated memory locally with durable WAL persistence — no API keys or external vector DB required.

**Exposed MCP tools:**
- `remember` — store/update a claim or memory with `source_id`, `source_group`, `support`, `contradiction`, and timestamp.
- `recall` — retrieve top-`k` memories ranked by semantic similarity + recency + reliability + corroboration with a full score trace.
- `corroborate` — add independent supporting or contradicting evidence from another source onto an existing memory key.
- `inspect` — inspect the full source-evidence ledger for a key.
- `checkpoint` — sync concurrent writers and compact the WAL into an atomic snapshot.

**Claude Desktop / Cursor / MCP client config (`mcpServers`):**

```json
{
  "mcpServers": {
    "chronoweave": {
      "command": "chronoweave-mcp",
      "args": ["--storage-path", "/path/to/chronoweave-memory"]
    }
  }
}
```

Or run directly without installing the console script: `python -m chronoweave.mcp_server --storage-path ./memory`.

## LangChain / RAG Retriever Adapter

Use `ChronoWeaveRetriever` (`chronoweave.integrations`) as a drop-in retriever exposing `.invoke(query)` and `.get_relevant_documents(query)` with auditable score metadata (returns native `langchain_core.documents.Document` when `langchain-core` is installed, or a lightweight zero-dependency `RetrievedDocument` otherwise):

```python
from chronoweave import ChronoWeave, ChronoWeaveRetriever

retriever = ChronoWeaveRetriever(ChronoWeave(dimension=256, backend="flat"), k=5)
retriever.add_texts(
    ["Current API limit is 600 req/min"],
    keys=["doc:changelog"],
    source_id="official-changelog",
    source_group="vendor-docs",
    support=2.5,
)
docs = retriever.invoke("What is the API limit?")
print(docs[0].page_content, docs[0].metadata["score"])
```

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

Install the zero-dependency core directly from GitHub:

```bash
pip install git+https://github.com/antofallea/ChronoWeave.git
```

Or clone for development and optional FAISS / benchmark extras:

```bash
git clone https://github.com/antofallea/ChronoWeave.git
cd ChronoWeave
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[faiss,dev]"
```

The core library has no mandatory third-party dependency. The `faiss` extra enables FAISS flat/HNSW backends and the full comparison benchmark.

## Verification and benchmark

<p align="center">
  <img src="results/benchmark_chart.png" alt="ChronoWeave v0.2 benchmark comparison against ExactEvidence, SemanticLSH, and FAISS post-filter" width="90%" />
</p>

Synthetic benchmark snapshot at **N = 8,000** items (full table in [`results/benchmark_summary.md`](results/benchmark_summary.md)):

| Method | `trusted@1` | `topic@1` | `recall@10` | p50 (ms) | p95 (ms) | Speedup vs Exact |
|---|---:|---:|---:|---:|---:|---:|
| **ChronoWeave-LSH** | **0.979** | 0.995 | 0.210 | **0.057** | **0.081** | **31.58x** |
| ExactEvidence | 1.000 | 1.000 | 1.000 | 1.811 | 2.869 | 1.00x |
| SemanticLSH | 0.000 | 0.995 | 0.210 | 0.057 | 0.081 | 31.80x |
| FaissFlatPostFilter | 1.000 | 1.000 | 0.866 | 2.156 | 3.035 | 0.84x |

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
- `src/chronoweave/mcp_server.py`: zero-dependency stdio MCP server (`chronoweave-mcp`) and deterministic text feature hasher.
- `tests/`: unit, monotonicity, WAL/recovery, concurrency, MCP server, and optional FAISS tests.
- `examples/`: runnable zero-dependency RAG & agent memory demonstrations.
- `benchmarks/`: seeded benchmark runner.
- `docs/`: architecture, formal model, persistence and reproducibility guides.
- `paper/`: research paper source and generated deliverables.

## Scope and limitations

ChronoWeave is not a replacement for a tuned vector database. The LSH implementation trades recall for pruning; FAISS filter post-processing may require large candidate budgets; cross-process writers must call `sync()`; distributed consensus, encryption at rest, sharding and robust adversarial source-reputation policies are out of scope for v0.2.

## Contributing and citation

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
