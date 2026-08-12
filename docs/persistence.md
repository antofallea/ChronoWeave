# Persistence and concurrency

## Durability model

When `storage_path` is set, an upsert is written to `operations.jsonl` and fsync'd before the in-memory index changes. The event includes the normalized vector, time, source contribution, payload, metadata and `mutation_id`; payload and metadata must therefore be JSON-serializable.

`checkpoint()` writes `snapshot.json` to a temporary file, fsyncs it, atomically replaces the former snapshot, and truncates the WAL only while holding the cooperative WAL lock. `ChronoWeave(..., storage_path=...)` recovers automatically.

## Idempotency and order

Use a stable `mutation_id` for retried ingest jobs. An event that is already present in the snapshot or replayed from the WAL is ignored. Evidence deltas are additive per source. Active content uses maximum `(timestamp, mutation_id)`, so two threads that deliver the same events in different orders converge on the same active embedding/payload.

## Concurrent writers

- **Same process:** all upserts and queries are linearizable through `RLock`.
- **Multiple processes on a local filesystem:** append and checkpoint operations use an advisory lock. Each process must call `sync()` before a read that needs other processes' mutations.
- **Not provided:** distributed consensus, leader election, network filesystem safety, encryption, access control and conflict-free deletion semantics.

For a production multi-writer service, use this reference model behind a transactional database or log service and centralize source-weight policy.
