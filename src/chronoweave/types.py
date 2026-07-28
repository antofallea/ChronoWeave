"""Public types and scoring semantics for ChronoWeave."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ScoringWeights:
    """Explicit, non-negative weights for the four normalized score signals.

    ChronoWeave uses a normalized additive score so the user can reason about
    trade-offs directly. The components are cosine similarity clipped to
    ``[0, 1]``, exponential recency, Beta-posterior reliability, and a bounded
    support-strength transform. At least one weight must be positive.
    """

    semantic: float = 0.45
    recency: float = 0.15
    evidence: float = 0.30
    support: float = 0.10

    def __post_init__(self) -> None:
        values = (self.semantic, self.recency, self.evidence, self.support)
        if any(value < 0 for value in values):
            raise ValueError("scoring weights must be non-negative")
        if sum(values) == 0:
            raise ValueError("at least one scoring weight must be positive")

    @property
    def total(self) -> float:
        return self.semantic + self.recency + self.evidence + self.support


@dataclass(frozen=True, slots=True)
class SourceEvidence:
    """Evidence accrued by one source for a record.

    Sources in the same ``group_id`` are treated as correlated. During
    aggregation only the strongest weighted source from that group contributes
    to support and contradiction, preventing syndicated sources from being
    counted as independent confirmations.
    """

    source_id: str
    group_id: str
    weight: float = 1.0
    support: float = 0.0
    contradiction: float = 0.0
    observations: int = 0

    def __post_init__(self) -> None:
        if not self.source_id or not self.group_id:
            raise ValueError("source_id and group_id must be non-empty")
        if self.weight <= 0:
            raise ValueError("source evidence weight must be positive")
        if self.support < 0 or self.contradiction < 0:
            raise ValueError("source evidence masses must be non-negative")


@dataclass(slots=True)
class EvidenceRecord:
    """A vector record with a deterministic content version and source ledger."""

    key: str
    vector: tuple[float, ...]
    timestamp: float
    payload: Any = None
    support: float = 0.0
    contradiction: float = 0.0
    updates: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, SourceEvidence] = field(default_factory=dict)
    version_id: str = ""


@dataclass(frozen=True, slots=True)
class BackendCandidate:
    """A semantic candidate produced by a pluggable vector backend."""

    key: str
    cosine: float
    semantic_signature: int = 0
    temporal_bin: int = 0


@dataclass(frozen=True, slots=True)
class QueryHit:
    """A ranked result with every normalized component exposed for audit."""

    key: str
    payload: Any
    score: float
    cosine: float
    recency: float
    reliability: float
    support: float
    contradiction: float
    support_strength: float
    timestamp: float
    semantic_signature: int
    temporal_bin: int


@dataclass(frozen=True, slots=True)
class QueryTrace:
    """Diagnostics for candidate pruning and post-filtering."""

    backend: str
    candidates_examined: int
    candidates_after_time_filter: int
    returned: int
    probed_signatures: tuple[int, ...] = ()
