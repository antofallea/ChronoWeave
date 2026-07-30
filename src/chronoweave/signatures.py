"""Deterministic random-hyperplane semantic signatures."""

from __future__ import annotations

from itertools import combinations
from random import Random
from typing import Iterable, Sequence

from .mathutils import dot


class RandomHyperplaneSignature:
    """Binary locality-sensitive signature for unit vectors.

    The projection planes are generated from a local seed, so an experiment can
    reconstruct the same address space without serializing index internals.
    """

    def __init__(self, dimension: int, planes: int, seed: int = 0) -> None:
        if dimension < 1 or planes < 1:
            raise ValueError("dimension and planes must be positive")
        self.dimension = dimension
        self.planes = planes
        rng = Random(seed)
        self._planes = tuple(
            tuple(rng.gauss(0.0, 1.0) for _ in range(dimension))
            for _ in range(planes)
        )

    def signature(self, vector: Sequence[float]) -> int:
        if len(vector) != self.dimension:
            raise ValueError("embedding dimension does not match index")
        result = 0
        for position, plane in enumerate(self._planes):
            if dot(vector, plane) >= 0.0:
                result |= 1 << position
        return result

    def probe_masks(self, radius: int) -> tuple[int, ...]:
        """Return xor masks for all buckets at Hamming distance <= radius."""

        if radius < 0 or radius > self.planes:
            raise ValueError("probe radius must be between 0 and planes")
        masks = [0]
        positions = range(self.planes)
        for count in range(1, radius + 1):
            for combination in combinations(positions, count):
                mask = 0
                for bit in combination:
                    mask |= 1 << bit
                masks.append(mask)
        return tuple(masks)
