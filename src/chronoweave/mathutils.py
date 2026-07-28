"""Small dependency-free vector helpers."""

from __future__ import annotations

from math import sqrt
from typing import Iterable, Sequence


def normalize(vector: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(x) for x in vector)
    norm = sqrt(sum(x * x for x in values))
    if norm == 0:
        raise ValueError("embedding vectors must have non-zero norm")
    return tuple(x / norm for x in values)


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions do not match")
    return sum(a * b for a, b in zip(left, right))


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()
