"""Interchangeable semantic backends for ChronoWeave.

Backends retrieve by vector similarity only. ChronoWeave applies the common
time/evidence scoring contract after candidate generation, except that the LSH
backend can skip entire historical temporal bins before vector scoring.
"""

from __future__ import annotations

from collections import defaultdict
from math import inf
from typing import Iterable, Protocol, Sequence, runtime_checkable

from .mathutils import dot, normalize
from .signatures import RandomHyperplaneSignature
from .types import BackendCandidate


@runtime_checkable
class VectorBackend(Protocol):
    """The stable interface consumed by :class:`chronoweave.ChronoWeave`."""

    name: str
    dimension: int
    last_candidates_examined: int

    @property
    def size(self) -> int: ...

    @property
    def memory_bytes(self) -> int: ...

    def upsert(self, key: str, vector: Sequence[float], timestamp: float) -> None: ...

    def remove(self, key: str) -> None: ...

    def search(
        self, vector: Sequence[float], limit: int, *, min_timestamp: float | None = None
    ) -> list[BackendCandidate]: ...


class FlatBackend:
    """Exact in-memory cosine backend; reference for recall and post-filtering."""

    name = "flat"

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._timestamps: dict[str, float] = {}
        self.last_candidates_examined = 0

    @property
    def size(self) -> int:
        return len(self._vectors)

    @property
    def memory_bytes(self) -> int:
        return self.size * self.dimension * 8

    def upsert(self, key: str, vector: Sequence[float], timestamp: float) -> None:
        self._vectors[key] = tuple(vector)
        self._timestamps[key] = float(timestamp)

    def remove(self, key: str) -> None:
        self._vectors.pop(key, None)
        self._timestamps.pop(key, None)

    def search(
        self, vector: Sequence[float], limit: int, *, min_timestamp: float | None = None
    ) -> list[BackendCandidate]:
        self.last_candidates_examined = 0
        candidates: list[BackendCandidate] = []
        for key, stored in self._vectors.items():
            self.last_candidates_examined += 1
            if min_timestamp is not None and self._timestamps[key] < min_timestamp:
                continue
            candidates.append(BackendCandidate(key, dot(vector, stored)))
        candidates.sort(key=lambda item: (-item.cosine, item.key))
        return candidates[:limit]


class TemporalLSHBackend:
    """Random-hyperplane LSH with temporal bins as a first-class address level."""

    name = "temporal-lsh"

    def __init__(
        self,
        dimension: int,
        *,
        planes: int = 12,
        probe_radius: int = 1,
        temporal_width: float = 60.0,
        seed: int = 7,
    ) -> None:
        if temporal_width <= 0:
            raise ValueError("temporal_width must be positive")
        self.dimension = dimension
        self.temporal_width = temporal_width
        self._signature = RandomHyperplaneSignature(dimension, planes, seed)
        self._masks = self._signature.probe_masks(probe_radius)
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._locations: dict[str, tuple[int, int]] = {}
        self._buckets: dict[int, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.last_candidates_examined = 0
        self.last_probed_signatures: tuple[int, ...] = ()

    @property
    def planes(self) -> int:
        return self._signature.planes

    @property
    def size(self) -> int:
        return len(self._vectors)

    @property
    def memory_bytes(self) -> int:
        return self.size * self.dimension * 8 + self.size * 24

    def _bin(self, timestamp: float) -> int:
        return int(timestamp // self.temporal_width)

    def upsert(self, key: str, vector: Sequence[float], timestamp: float) -> None:
        self.remove(key)
        signature = self._signature.signature(vector)
        temporal_bin = self._bin(timestamp)
        self._vectors[key] = tuple(vector)
        self._locations[key] = (signature, temporal_bin)
        self._buckets[signature][temporal_bin].add(key)

    def remove(self, key: str) -> None:
        location = self._locations.pop(key, None)
        self._vectors.pop(key, None)
        if location is None:
            return
        signature, temporal_bin = location
        strand = self._buckets[signature][temporal_bin]
        strand.discard(key)
        if not strand:
            del self._buckets[signature][temporal_bin]
        if not self._buckets[signature]:
            del self._buckets[signature]

    def search(
        self, vector: Sequence[float], limit: int, *, min_timestamp: float | None = None
    ) -> list[BackendCandidate]:
        signature = self._signature.signature(vector)
        self.last_probed_signatures = tuple(signature ^ mask for mask in self._masks)
        minimum_bin = self._bin(min_timestamp) if min_timestamp is not None else -inf
        self.last_candidates_examined = 0
        candidates: list[BackendCandidate] = []
        for probed in self.last_probed_signatures:
            for temporal_bin, keys in self._buckets.get(probed, {}).items():
                if temporal_bin < minimum_bin:
                    continue
                for key in keys:
                    self.last_candidates_examined += 1
                    candidates.append(
                        BackendCandidate(key, dot(vector, self._vectors[key]), probed, temporal_bin)
                    )
        candidates.sort(key=lambda item: (-item.cosine, item.key))
        return candidates[:limit]


def faiss_available() -> bool:
    """Return whether the optional FAISS dependency can be imported."""

    try:
        import faiss  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


class _FaissBackend:
    """Shared ID mapping and vector bookkeeping for optional FAISS backends."""

    index_kind = "faiss"

    def __init__(self, dimension: int) -> None:
        if not faiss_available():
            raise ImportError("Install ChronoWeave with the 'faiss' extra to use this backend")
        import faiss
        import numpy as np

        self._faiss = faiss
        self._np = np
        self.dimension = dimension
        self._id_by_key: dict[str, int] = {}
        self._key_by_id: dict[int, str] = {}
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._next_id = 0
        self.last_candidates_examined = 0
        self._index = self._make_index()

    @property
    def name(self) -> str:
        return self.index_kind

    @property
    def size(self) -> int:
        return len(self._vectors)

    @property
    def memory_bytes(self) -> int:
        # Conservative lower bound: vectors plus one 64-bit FAISS identifier.
        return self.size * (self.dimension * 4 + 8)

    def _make_index(self):
        raise NotImplementedError

    def _array(self, vector: Sequence[float]):
        return self._np.asarray([vector], dtype="float32")

    def _new_id(self, key: str) -> int:
        identifier = self._id_by_key.get(key)
        if identifier is not None:
            return identifier
        identifier = self._next_id
        self._next_id += 1
        self._id_by_key[key] = identifier
        self._key_by_id[identifier] = key
        return identifier

    def _rebuild(self) -> None:
        self._index = self._make_index()
        if not self._vectors:
            return
        keys = sorted(self._vectors, key=self._id_by_key.__getitem__)
        vectors = self._np.asarray([self._vectors[key] for key in keys], dtype="float32")
        ids = self._np.asarray([self._id_by_key[key] for key in keys], dtype="int64")
        self._index.add_with_ids(vectors, ids)

    def upsert(self, key: str, vector: Sequence[float], timestamp: float) -> None:
        identifier = self._new_id(key)
        if key in self._vectors:
            self._index.remove_ids(self._np.asarray([identifier], dtype="int64"))
        self._vectors[key] = tuple(vector)
        self._index.add_with_ids(
            self._array(vector), self._np.asarray([identifier], dtype="int64")
        )

    def remove(self, key: str) -> None:
        if key not in self._vectors:
            return
        identifier = self._id_by_key[key]
        self._vectors.pop(key)
        self._index.remove_ids(self._np.asarray([identifier], dtype="int64"))

    def search(
        self, vector: Sequence[float], limit: int, *, min_timestamp: float | None = None
    ) -> list[BackendCandidate]:
        if self.size == 0:
            self.last_candidates_examined = 0
            return []
        count = min(limit, self.size)
        distances, identifiers = self._index.search(self._array(vector), count)
        output = []
        for cosine, identifier in zip(distances[0], identifiers[0]):
            if int(identifier) < 0:
                continue
            output.append(BackendCandidate(self._key_by_id[int(identifier)], float(cosine)))
        self.last_candidates_examined = len(output)
        return output


class FaissFlatBackend(_FaissBackend):
    """FAISS `IndexFlatIP` candidate generation followed by ChronoWeave filtering."""

    index_kind = "faiss-flat-postfilter"

    def _make_index(self):
        return self._faiss.IndexIDMap2(self._faiss.IndexFlatIP(self.dimension))


class FaissHNSWBackend(_FaissBackend):
    """FAISS HNSW candidate generation followed by ChronoWeave filtering.

    FAISS HNSW does not support removals in all configurations, so this
    reference adapter rebuilds on mutation. It is intentionally correct and
    transparent rather than a write-optimized production adapter.
    """

    index_kind = "faiss-hnsw-postfilter"

    def __init__(self, dimension: int, *, m: int = 16, ef_search: int = 64) -> None:
        self.m = m
        self.ef_search = ef_search
        super().__init__(dimension)

    @property
    def memory_bytes(self) -> int:
        # Vector payload plus an approximate M outgoing 32-bit edge budget.
        return super().memory_bytes + self.size * self.m * 4

    def _make_index(self):
        base = self._faiss.IndexHNSWFlat(
            self.dimension, self.m, self._faiss.METRIC_INNER_PRODUCT
        )
        base.hnsw.efSearch = self.ef_search
        return self._faiss.IndexIDMap2(base)

    def upsert(self, key: str, vector: Sequence[float], timestamp: float) -> None:
        self._new_id(key)
        self._vectors[key] = tuple(vector)
        self._rebuild()

    def remove(self, key: str) -> None:
        if key in self._vectors:
            self._vectors.pop(key)
            self._rebuild()


def create_backend(kind: str, dimension: int, **options) -> VectorBackend:
    """Construct a backend by its public, stable name."""

    normalized = kind.lower().replace("_", "-")
    if normalized in {"flat", "bruteforce", "brute-force"}:
        return FlatBackend(dimension)
    if normalized in {"lsh", "temporal-lsh", "chronoweave"}:
        return TemporalLSHBackend(dimension, **options)
    if normalized in {"faiss", "faiss-flat", "faiss-flat-postfilter"}:
        return FaissFlatBackend(dimension)
    if normalized in {"hnsw", "faiss-hnsw", "faiss-hnsw-postfilter"}:
        return FaissHNSWBackend(dimension, **options)
    raise ValueError(f"unknown backend kind: {kind}")
