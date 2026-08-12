# Formal specification: ChronoWeave v0.2

## 1. State

ChronoWeave stores normalized vectors in `R^d`. A record is:

```text
r = (id, v, tau, payload, E, version)
```

where `E` is a map from source identifiers to source observations:

```text
e_j = (source_id, group_id, weight_j, support_j, contradiction_j, observations_j)
```

with positive source weight and non-negative evidence masses. A source may not change its group or weight for the same record. This makes correlation policy stable and auditable.

## 2. Evidence aggregation

For each correlation group `g`, ChronoWeave retains the strongest weighted contribution:

```text
S_g = max_{j: group(j)=g} weight_j * support_j
C_g = max_{j: group(j)=g} weight_j * contradiction_j
S = sum_g S_g
C = sum_g C_g
```

Independent groups add corroboration. Sources within the same group do not produce linear evidence inflation. `support` and `contradiction` are pseudo-counts, not truth labels; source grouping and source weights are application policy.

The posterior reliability is the mean of `Beta(S + a, C + a)`:

```text
reliability(r) = (S + a) / (S + C + 2a),  a > 0
```

## 3. Explicit query score

For unit query `q`, candidate vector `v`, non-negative age `Delta`, decay `lambda >= 0`, and support saturation `h > 0`:

```text
semantic(q, v) = max(0, <q, v>)
recency(r)     = exp(-lambda * Delta)
strength(r)    = S / (S + h)
```

With non-negative weights `(ws, wt, we, wc)` whose sum is positive:

```text
Score(q, r) = (ws * semantic + wt * recency + we * reliability + wc * strength)
              / (ws + wt + we + wc)
```

The score lies in `[0, 1]`. Holding all other terms fixed, it is monotone non-decreasing in cosine, freshness, `S`, and every positive weight on that component; it is monotone non-increasing in `C` when `we > 0`. These properties are executable tests.

## 4. Backends and candidate sets

The backend interface is:

```python
upsert(key, vector, timestamp)
remove(key)
search(vector, limit, min_timestamp=None) -> list[BackendCandidate]
```

`flat` enumerates all vectors. `lsh` maps a vector to a random-hyperplane signature and a temporal bin:

```text
sigma(v)_i = 1[<v, f_i> >= 0]
b(tau) = floor(tau / width)
W: signature -> temporal_bin -> set[id]
```

An LSH query probes signatures at Hamming distance at most `rho`; if a temporal lower bound is supplied it skips bins older than `floor(t_min / width)` before scoring. FAISS flat/HNSW adapters retrieve semantic candidates and apply ChronoWeave's time/evidence filtering afterwards.

## 5. Update and concurrency semantics

An upsert is an immutable mutation with globally unique `mutation_id`.

1. The mutation is appended and fsync'd to the WAL.
2. Repeated `mutation_id`s are ignored.
3. The source observation is merged into `E`.
4. Vector, timestamp, payload and metadata are selected by lexicographic maximum `(timestamp, mutation_id)`, not arrival order.
5. The active vector is inserted into the selected backend.

Within one process, these steps are linearizable under a reentrant lock. Evidence additions from different sources commute. Across cooperative processes, WAL appends use an advisory file lock; `sync()` imports unseen mutations. The model does not provide distributed consensus or Byzantine source protection.

## 6. Persistence and recovery

Snapshots contain complete records and the set of applied mutation IDs. Recovery loads the latest atomic snapshot and replays unseen WAL entries. Checkpointing acquires the WAL lock, replays all visible entries, atomically replaces the snapshot and only then truncates the covered WAL. Thus a process crash before truncation leaves harmless already-applied events, while a crash after truncation has a durable snapshot.

## 7. Complexity

Let `C` be candidates emitted by a backend.

- Source update: expected `O(1)` plus backend update.
- LSH signature: `O(pd)` for `p` planes and dimension `d`.
- LSH query: `O(pd + |C|d + |C| log |C|)`; it probes `sum(i=0..rho) binom(p,i)` signature buckets.
- Flat query: `O(Nd + N log N)` in this reference implementation.
- FAISS backend costs follow the selected FAISS index; post-filter scoring is `O(|C|)` plus result sorting.

The LSH recall bound depends on embedding geometry and probe parameters. No universal recall or latency claim is made.
