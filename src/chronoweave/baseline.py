"""Convenience controls built on the public ChronoWeave backend API."""

from __future__ import annotations

from .store import ChronoWeave
from .types import ScoringWeights


class FlatCosineStore(ChronoWeave):
    """Exact cosine-only control with no temporal or evidence contribution."""

    def __init__(self, dimension: int, *, decay: float = 0.001, prior: float = 1.0) -> None:
        super().__init__(
            dimension,
            backend="flat",
            decay=decay,
            prior=prior,
            weights=ScoringWeights(semantic=1.0, recency=0.0, evidence=0.0, support=0.0),
        )


class FlatEvidenceStore(ChronoWeave):
    """Exact full-score control; its output defines benchmark recall oracle."""

    def __init__(self, dimension: int, *, decay: float = 0.001, prior: float = 1.0) -> None:
        super().__init__(dimension, backend="flat", decay=decay, prior=prior)


class RandomHyperplaneLSHStore(ChronoWeave):
    """Semantic-only LSH control with time bins but no evidence score."""

    def __init__(
        self,
        dimension: int,
        *,
        planes: int = 12,
        probe_radius: int = 1,
        temporal_width: float = 60.0,
        decay: float = 0.001,
        seed: int = 7,
    ) -> None:
        super().__init__(
            dimension,
            backend="lsh",
            backend_options={
                "planes": planes,
                "probe_radius": probe_radius,
                "temporal_width": temporal_width,
                "seed": seed,
            },
            decay=decay,
            weights=ScoringWeights(semantic=1.0, recency=0.0, evidence=0.0, support=0.0),
        )

    @property
    def last_candidates_examined(self) -> int:
        return self._backend.last_candidates_examined
