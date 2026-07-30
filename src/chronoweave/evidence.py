"""Source-aware evidence aggregation and score components."""

from __future__ import annotations

from collections import defaultdict
from math import exp
from typing import Mapping

from .types import ScoringWeights, SourceEvidence


def aggregate_sources(sources: Mapping[str, SourceEvidence]) -> tuple[float, float]:
    """Aggregate source evidence with a correlated-source guard.

    For every correlation group ``g``, the group contributes the maximum
    weighted support and maximum weighted contradiction observed among its
    sources. Group totals are then summed. Consequently, corroboration by
    independent groups increases mass, while mirrored or syndicated sources in
    one group cannot linearly inflate confidence.
    """

    support_by_group: dict[str, float] = defaultdict(float)
    contradiction_by_group: dict[str, float] = defaultdict(float)
    for source in sources.values():
        support_by_group[source.group_id] = max(
            support_by_group[source.group_id], source.weight * source.support
        )
        contradiction_by_group[source.group_id] = max(
            contradiction_by_group[source.group_id], source.weight * source.contradiction
        )
    return sum(support_by_group.values()), sum(contradiction_by_group.values())


def reliability(support: float, contradiction: float, prior: float) -> float:
    """Return the posterior mean of Beta(support+prior, contradiction+prior)."""

    if prior <= 0:
        raise ValueError("prior must be positive")
    return (support + prior) / (support + contradiction + 2.0 * prior)


def support_strength(support: float, half_saturation: float) -> float:
    """Map non-negative support to ``[0, 1)`` with a transparent saturation law."""

    if half_saturation <= 0:
        raise ValueError("support_half_saturation must be positive")
    return support / (support + half_saturation)


def score_components(
    *,
    cosine: float,
    age: float,
    support: float,
    contradiction: float,
    decay: float,
    prior: float,
    support_half_saturation: float,
    weights: ScoringWeights,
) -> tuple[float, float, float, float, float]:
    """Compute the explicit weighted score and its four normalized components."""

    semantic = max(0.0, min(1.0, cosine))
    recency = exp(-decay * max(0.0, age))
    evidence = reliability(support, contradiction, prior)
    support_component = support_strength(support, support_half_saturation)
    score = (
        weights.semantic * semantic
        + weights.recency * recency
        + weights.evidence * evidence
        + weights.support * support_component
    ) / weights.total
    return score, recency, evidence, support_component, semantic
