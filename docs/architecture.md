# Architecture

```text
application
    |
    v
ChronoWeave store
  - source-aware evidence ledger
  - explicit score and query audit trace
  - RLock, idempotent mutation handling
  - WAL / snapshot integration
    |
    +--> flat backend             (exact control)
    +--> temporal LSH backend     (signature -> time bin -> key)
    +--> FAISS flat backend       (semantic candidate generation)
    +--> FAISS HNSW backend       (semantic candidate generation)
```

`store.py` owns record semantics. Backends never decide whether a source is reliable; they only produce semantic candidates. This separation makes a benchmark meaningful: the same score can be used above flat, LSH and FAISS retrieval.

The native LSH backend is exceptional only in one respect: it retains timestamps in its address structure and can eliminate whole historical bins before candidate scoring. FAISS backends intentionally show the alternative architecture: retrieve semantic candidates first, then post-filter by time and evidence.

## Public extension point

Implement `VectorBackend` to add a backend. It must provide `dimension`, `name`, `size`, `memory_bytes`, `last_candidates_examined`, and `upsert`, `remove`, and `search` methods. Return unit-cosine `BackendCandidate` values from `search`.

Custom backends are supported for in-memory use. Snapshot recovery requires a named built-in backend because the index must be rebuilt from persisted vectors deterministically.
