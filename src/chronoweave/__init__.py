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
from .integrations import ChronoWeaveRetriever, RetrievedDocument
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
    "ChronoWeaveRetriever",
    "EvidenceRecord",
    "FaissFlatBackend",
    "FaissHNSWBackend",
    "FlatBackend",
    "FlatCosineStore",
    "FlatEvidenceStore",
    "QueryHit",
    "QueryTrace",
    "RandomHyperplaneLSHStore",
    "RetrievedDocument",
    "ScoringWeights",
    "SourceEvidence",
    "TemporalLSHBackend",
    "VectorBackend",
    "create_backend",
    "faiss_available",
    "hash_text_embedding",
]

__version__ = "0.3.1"
