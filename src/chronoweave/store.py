"""ChronoWeave's concurrent, persistent temporal-evidence index."""

from __future__ import annotations

import json
import threading
import uuid
from math import isclose
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .backends import VectorBackend, create_backend
from .evidence import aggregate_sources, score_components
from .mathutils import normalize
from .persistence import JsonlWal, atomic_write_json, read_json
from .types import EvidenceRecord, QueryHit, QueryTrace, ScoringWeights, SourceEvidence


class ChronoWeave:
    """Time- and evidence-aware semantic index with pluggable backends.

    ``backend`` may be ``"lsh"`` (the native temporal weave), ``"flat"``,
    ``"faiss-flat"``, ``"faiss-hnsw"``, or any object satisfying
    :class:`chronoweave.backends.VectorBackend`. FAISS backends generate
    semantic candidates first and apply ChronoWeave's time/evidence filters
    afterwards; the LSH backend can prune historical temporal bins natively.

    Updates are linearizable within one process through an ``RLock``. Evidence
    contributions are commutative; content (vector, timestamp, payload and
    metadata) is selected deterministically by max ``(timestamp, mutation_id)``
    rather than arrival order. With ``storage_path`` enabled, every mutation is
    fsync'd to a WAL before it changes memory; ``sync`` imports mutations from
    other cooperative writers and ``checkpoint`` atomically snapshots state.
    """

    SNAPSHOT_SCHEMA = "chronoweave.snapshot.v2"
    WAL_SCHEMA = "chronoweave.wal.v1"

    def __init__(
        self,
        dimension: int,
        *,
        backend: str | VectorBackend = "lsh",
        backend_options: Mapping[str, Any] | None = None,
        decay: float = 0.001,
        prior: float = 1.0,
        support_half_saturation: float = 5.0,
        weights: ScoringWeights | None = None,
        candidate_multiplier: int = 32,
        storage_path: str | Path | None = None,
        auto_recover: bool = True,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        if decay < 0 or prior <= 0 or support_half_saturation <= 0:
            raise ValueError("decay must be non-negative; prior and saturation positive")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be positive")
        self.dimension = dimension
        self.decay = decay
        self.prior = prior
        self.support_half_saturation = support_half_saturation
        self.weights = weights or ScoringWeights()
        self.candidate_multiplier = candidate_multiplier
        self._lock = threading.RLock()
        self._records: dict[str, EvidenceRecord] = {}
        self._applied_mutations: set[str] = set()
        self._backend_options = dict(backend_options or {})
        self._backend_kind: str | None
        if isinstance(backend, str):
            self._backend_kind = backend
            self._backend: VectorBackend = create_backend(backend, dimension, **self._backend_options)
        else:
            if backend.dimension != dimension:
                raise ValueError("custom backend dimension does not match index")
            self._backend_kind = None
            self._backend = backend
        self._storage_path = Path(storage_path) if storage_path is not None else None
        self._wal = JsonlWal(self._storage_path) if self._storage_path is not None else None
        self._snapshot_path = self._storage_path / "snapshot.json" if self._storage_path else None
        if auto_recover and self._wal is not None:
            self.recover()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def memory_bytes(self) -> int:
        """A transparent lower-bound estimate for vectors, index, and source ledger."""

        with self._lock:
            ledger = sum(112 * len(record.sources) for record in self._records.values())
            record_vectors = self.size * self.dimension * 8
            return self._backend.memory_bytes + record_vectors + ledger

    def _new_backend(self) -> VectorBackend:
        if self._backend_kind is None:
            raise RuntimeError("custom backends cannot be reconstructed from a snapshot")
        return create_backend(self._backend_kind, self.dimension, **self._backend_options)

    @staticmethod
    def _serializable(value: Any, name: str) -> None:
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be JSON-serializable when WAL persistence is enabled") from exc

    def _event(
        self,
        *,
        key: str,
        vector: Sequence[float],
        timestamp: float,
        payload: Any,
        support: float,
        contradiction: float,
        metadata: Mapping[str, Any] | None,
        source_id: str,
        source_group: str,
        source_weight: float,
        mutation_id: str,
    ) -> dict[str, Any]:
        event = {
            "schema": self.WAL_SCHEMA,
            "kind": "upsert",
            "mutation_id": mutation_id,
            "key": key,
            "vector": list(vector),
            "timestamp": float(timestamp),
            "payload": payload,
            "support": float(support),
            "contradiction": float(contradiction),
            "metadata": dict(metadata or {}),
            "source_id": source_id,
            "source_group": source_group,
            "source_weight": float(source_weight),
        }
        if self._wal is not None:
            self._serializable(event, "payload and metadata")
        return event

    def upsert(
        self,
        key: str,
        vector: Iterable[float],
        timestamp: float,
        *,
        payload: Any = None,
        support: float = 1.0,
        contradiction: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
        source_id: str = "anonymous",
        source_group: str | None = None,
        source_weight: float = 1.0,
        mutation_id: str | None = None,
    ) -> bool:
        """Durably merge one source observation and optionally move record content.

        Returns ``True`` when a new mutation was applied, and ``False`` for an
        idempotent replay with an already-seen ``mutation_id``.
        """

        if not key:
            raise ValueError("key must be a non-empty string")
        if support < 0 or contradiction < 0:
            raise ValueError("support and contradiction must be non-negative")
        unit = normalize(vector)
        if len(unit) != self.dimension:
            raise ValueError("embedding dimension does not match index")
        identifier = mutation_id or str(uuid.uuid4())
        event = self._event(
            key=key,
            vector=unit,
            timestamp=timestamp,
            payload=payload,
            support=support,
            contradiction=contradiction,
            metadata=metadata,
            source_id=source_id,
            source_group=source_group or source_id,
            source_weight=source_weight,
            mutation_id=identifier,
        )
        with self._lock:
            if identifier in self._applied_mutations:
                return False
            if self._wal is not None:
                self._wal.append(event)
            return self._apply_event(event)

    def _apply_event(self, event: Mapping[str, Any]) -> bool:
        identifier = str(event["mutation_id"])
        if identifier in self._applied_mutations:
            return False
        if event.get("kind") != "upsert":
            raise ValueError(f"unsupported ChronoWeave event kind: {event.get('kind')}")
        key = str(event["key"])
        unit = normalize(event["vector"])
        if len(unit) != self.dimension:
            raise ValueError("WAL embedding dimension does not match index")
        timestamp = float(event["timestamp"])
        support_delta = float(event["support"])
        contradiction_delta = float(event["contradiction"])
        source_id = str(event["source_id"])
        source_group = str(event["source_group"])
        source_weight = float(event["source_weight"])
        if support_delta < 0 or contradiction_delta < 0 or source_weight <= 0:
            raise ValueError("invalid evidence contribution in event")
        previous = self._records.get(key)
        sources = dict(previous.sources) if previous else {}
        old_source = sources.get(source_id)
        if old_source is not None and (
            old_source.group_id != source_group or not isclose(old_source.weight, source_weight)
        ):
            raise ValueError("a source cannot change correlation group or weight for one record")
        sources[source_id] = SourceEvidence(
            source_id=source_id,
            group_id=source_group,
            weight=source_weight,
            support=support_delta + (old_source.support if old_source else 0.0),
            contradiction=contradiction_delta + (old_source.contradiction if old_source else 0.0),
            observations=1 + (old_source.observations if old_source else 0),
        )
        support, contradiction = aggregate_sources(sources)
        content_wins = previous is None or (timestamp, identifier) >= (
            previous.timestamp,
            previous.version_id,
        )
        if content_wins:
            if previous is not None:
                self._backend.remove(key)
            self._backend.upsert(key, unit, timestamp)
            chosen_vector = unit
            chosen_timestamp = timestamp
            chosen_payload = event.get("payload") if event.get("payload") is not None else (
                previous.payload if previous else None
            )
            chosen_metadata = dict(event.get("metadata") or (previous.metadata if previous else {}))
            version_id = identifier
        else:
            chosen_vector = previous.vector
            chosen_timestamp = previous.timestamp
            chosen_payload = previous.payload
            chosen_metadata = previous.metadata
            version_id = previous.version_id
        self._records[key] = EvidenceRecord(
            key=key,
            vector=chosen_vector,
            timestamp=chosen_timestamp,
            payload=chosen_payload,
            support=support,
            contradiction=contradiction,
            updates=1 + (previous.updates if previous else 0),
            metadata=chosen_metadata,
            sources=sources,
            version_id=version_id,
        )
        self._applied_mutations.add(identifier)
        return True

    def query(
        self,
        vector: Iterable[float],
        now: float,
        *,
        k: int = 5,
        min_timestamp: float | None = None,
        candidate_multiplier: int | None = None,
        with_trace: bool = False,
    ) -> list[QueryHit] | tuple[list[QueryHit], QueryTrace]:
        """Rank semantic candidates using explicit similarity/time/evidence weights."""

        if k < 1:
            raise ValueError("k must be positive")
        unit = normalize(vector)
        if len(unit) != self.dimension:
            raise ValueError("embedding dimension does not match index")
        with self._lock:
            if self.size == 0:
                empty: list[QueryHit] = []
                if with_trace:
                    return empty, QueryTrace(self.backend_name, 0, 0, 0)
                return empty
            multiplier = candidate_multiplier or self.candidate_multiplier
            if multiplier < 1:
                raise ValueError("candidate_multiplier must be positive")
            # Flat is the exact oracle: it must see the complete collection before reranking.
            limit = self.size if self.backend_name == "flat" else min(self.size, k * multiplier)
            candidates = self._backend.search(unit, limit, min_timestamp=min_timestamp)
            after_time = 0
            hits: list[QueryHit] = []
            for candidate in candidates:
                record = self._records.get(candidate.key)
                if record is None:
                    continue
                if min_timestamp is not None and record.timestamp < min_timestamp:
                    continue
                after_time += 1
                score, recency, evidence, strength, _ = score_components(
                    cosine=candidate.cosine,
                    age=float(now) - record.timestamp,
                    support=record.support,
                    contradiction=record.contradiction,
                    decay=self.decay,
                    prior=self.prior,
                    support_half_saturation=self.support_half_saturation,
                    weights=self.weights,
                )
                hits.append(
                    QueryHit(
                        key=record.key,
                        payload=record.payload,
                        score=score,
                        cosine=candidate.cosine,
                        recency=recency,
                        reliability=evidence,
                        support=record.support,
                        contradiction=record.contradiction,
                        support_strength=strength,
                        timestamp=record.timestamp,
                        semantic_signature=candidate.semantic_signature,
                        temporal_bin=candidate.temporal_bin,
                    )
                )
            hits.sort(key=lambda hit: (-hit.score, -hit.cosine, hit.key))
            result = hits[:k]
            if with_trace:
                signatures = tuple(getattr(self._backend, "last_probed_signatures", ()))
                return result, QueryTrace(
                    self.backend_name,
                    self._backend.last_candidates_examined,
                    after_time,
                    len(result),
                    signatures,
                )
            return result

    def get(self, key: str) -> EvidenceRecord | None:
        with self._lock:
            return self._records.get(key)

    def iter_records(self) -> Iterator[EvidenceRecord]:
        with self._lock:
            yield from tuple(self._records.values())

    def validate(self) -> None:
        """Check ownership, normalization, aggregation and backend cardinality invariants."""

        with self._lock:
            assert self._backend.size == len(self._records), "backend and record map disagree"
            for record in self._records.values():
                assert len(record.vector) == self.dimension
                assert isclose(sum(value * value for value in record.vector), 1.0, rel_tol=1e-9)
                support, contradiction = aggregate_sources(record.sources)
                assert isclose(support, record.support, rel_tol=1e-12)
                assert isclose(contradiction, record.contradiction, rel_tol=1e-12)
                assert record.support >= 0 and record.contradiction >= 0
                assert record.version_id in self._applied_mutations

    @staticmethod
    def _source_to_state(source: SourceEvidence) -> dict[str, Any]:
        return {
            "source_id": source.source_id,
            "group_id": source.group_id,
            "weight": source.weight,
            "support": source.support,
            "contradiction": source.contradiction,
            "observations": source.observations,
        }

    def _snapshot_state(self) -> dict[str, Any]:
        records = []
        for record in sorted(self._records.values(), key=lambda item: item.key):
            records.append(
                {
                    "key": record.key,
                    "vector": list(record.vector),
                    "timestamp": record.timestamp,
                    "payload": record.payload,
                    "support": record.support,
                    "contradiction": record.contradiction,
                    "updates": record.updates,
                    "metadata": record.metadata,
                    "sources": [self._source_to_state(source) for source in record.sources.values()],
                    "version_id": record.version_id,
                }
            )
        return {
            "schema": self.SNAPSHOT_SCHEMA,
            "dimension": self.dimension,
            "backend": self._backend_kind,
            "backend_options": self._backend_options,
            "records": records,
            "applied_mutations": sorted(self._applied_mutations),
        }

    def _restore_snapshot(self, state: Mapping[str, Any]) -> None:
        if state.get("schema") != self.SNAPSHOT_SCHEMA:
            raise ValueError("unsupported ChronoWeave snapshot schema")
        if int(state.get("dimension", -1)) != self.dimension:
            raise ValueError("snapshot dimension does not match index")
        if self._backend_kind is not None and state.get("backend") != self._backend_kind:
            raise ValueError("snapshot backend does not match index configuration")
        self._records.clear()
        self._applied_mutations = set(map(str, state.get("applied_mutations", [])))
        self._backend = self._new_backend()
        for item in state.get("records", []):
            vector = normalize(item["vector"])
            sources = {
                source["source_id"]: SourceEvidence(**source)
                for source in item.get("sources", [])
            }
            support, contradiction = aggregate_sources(sources)
            record = EvidenceRecord(
                key=item["key"],
                vector=vector,
                timestamp=float(item["timestamp"]),
                payload=item.get("payload"),
                support=support,
                contradiction=contradiction,
                updates=int(item["updates"]),
                metadata=dict(item.get("metadata", {})),
                sources=sources,
                version_id=str(item["version_id"]),
            )
            self._records[record.key] = record
            self._backend.upsert(record.key, record.vector, record.timestamp)

    def recover(self) -> int:
        """Recover snapshot plus unseen WAL events. Returns applied WAL count."""

        if self._wal is None or self._snapshot_path is None:
            return 0
        with self._lock, self._wal.exclusive():
            snapshot = read_json(self._snapshot_path)
            if snapshot is not None:
                self._restore_snapshot(snapshot)
            applied = 0
            for event in self._wal.events_unlocked():
                if self._apply_event(event):
                    applied += 1
            return applied

    def sync(self) -> int:
        """Import unseen, cooperatively written WAL mutations into this process."""

        if self._wal is None:
            return 0
        with self._lock, self._wal.exclusive():
            applied = 0
            for event in self._wal.events_unlocked():
                if self._apply_event(event):
                    applied += 1
            return applied

    def checkpoint(self) -> Path:
        """Atomically persist state then clear the covered WAL under the WAL lock."""

        if self._wal is None or self._snapshot_path is None:
            raise RuntimeError("checkpoint requires storage_path")
        with self._lock, self._wal.exclusive():
            for event in self._wal.events_unlocked():
                self._apply_event(event)
            state = self._snapshot_state()
            self._serializable(state, "snapshot state")
            atomic_write_json(self._snapshot_path, state)
            self._wal.truncate_unlocked()
            return self._snapshot_path
