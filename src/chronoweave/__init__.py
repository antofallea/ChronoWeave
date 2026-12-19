"""ChronoWeave: configurable temporal-evidence vector retrieval."""

from .backends import (
    FaissFlatBackend,
    FaissHNSWBackend,
    FlatBackend,
    TemporalLSHBackend,
    VectorBackend,
    create_backend,
    faiss_available,
)
from .baseline import FlatCosineStore, FlatEvidenceStore, RandomHyperplaneLSHStore
from .mcp_server import ChronoWeaveMCPServer, hash_text_embedding
from .store import ChronoWeave
from .types import (
    BackendCandidate,
    EvidenceRecord,
    QueryHit,
    QueryTrace,
    ScoringWeights,
    SourceEvidence,
)

__all__ = [
    "BackendCandidate",
    "ChronoWeave",
    "ChronoWeaveMCPServer",
    "EvidenceRecord",
    "FaissFlatBackend",
    "FaissHNSWBackend",
    "FlatBackend",
    "FlatCosineStore",
    "FlatEvidenceStore",
    "QueryHit",
    "QueryTrace",
    "RandomHyperplaneLSHStore",
    "ScoringWeights",
    "SourceEvidence",
    "TemporalLSHBackend",
    "VectorBackend",
    "create_backend",
    "faiss_available",
    "hash_text_embedding",
]

__version__ = "0.3.0"
