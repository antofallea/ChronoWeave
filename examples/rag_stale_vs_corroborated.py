"""Minimal zero-dependency demo: why similarity alone fails in RAG & agent memory.

Compares three items for the same user query:
  1. `claim:echo`      — Highest cosine similarity (1.00), but 60 days old,
                         contradicted, and repeated by 3 syndicated mirrors in
                         the SAME `source_group` (capped as 1 source).
  2. `claim:rumor`     — Brand new (10 min old) and high cosine (0.97),
                         but uncorroborated single source with low weight.
  3. `claim:verified`  — Slightly lower cosine (0.94), fresh (2 hours old),
                         corroborated by two independent source groups.

Run:
    PYTHONPATH=src python3 examples/rag_stale_vs_corroborated.py
"""

from __future__ import annotations

import math

from chronoweave import ChronoWeave, ScoringWeights


def main() -> None:
    now = 1_750_000_000.0
    query = [1.0, 0.0, 0.0, 0.0]

    index = ChronoWeave(
        dimension=4,
        backend="flat",
        weights=ScoringWeights(semantic=0.45, recency=0.15, evidence=0.30, support=0.10),
        decay=math.log(2) / (7 * 86400.0),  # 7-day recency half-life
    )

    # 1. Stale claim repeated by 3 syndicated mirrors in the same correlation group
    for mirror in ("mirror-a", "mirror-b", "mirror-c"):
        index.upsert(
            "claim:echo",
            [1.0, 0.0, 0.0, 0.0],  # cosine = 1.00
            timestamp=now - 60 * 86400,
            payload={"text": "Outdated API limit is 100 req/min (syndicated blog copies)"},
            support=1.0,
            contradiction=2.0,
            source_id=mirror,
            source_group="syndicated-blog-network",
            source_weight=0.8,
        )

    # 2. Brand-new unverified rumor
    index.upsert(
        "claim:rumor",
        [0.97, 0.24, 0.0, 0.0],  # cosine ~ 0.97
        timestamp=now - 600,
        payload={"text": "Unconfirmed forum post claiming rate limit was removed"},
        support=0.5,
        contradiction=0.5,
        source_id="anon-forum",
        source_group="community-forum",
        source_weight=0.4,
    )

    # 3. Fresh claim corroborated by two independent source groups
    index.upsert(
        "claim:verified",
        [0.94, 0.34, 0.0, 0.0],  # cosine ~ 0.94
        timestamp=now - 7200,
        payload={"text": "Current API limit is 600 req/min (official changelog + status page)"},
        support=2.0,
        contradiction=0.0,
        source_id="official-changelog",
        source_group="vendor-docs",
        source_weight=1.0,
    )
    index.upsert(
        "claim:verified",
        [0.94, 0.34, 0.0, 0.0],
        timestamp=now - 3600,
        payload={"text": "Current API limit is 600 req/min (official changelog + status page)"},
        support=1.5,
        contradiction=0.0,
        source_id="sdk-release-notes",
        source_group="github-releases",
        source_weight=1.0,
    )

    hits, trace = index.query(query, now=now, k=3, with_trace=True)

    print("ChronoWeave ranking (pure cosine order would be: echo -> rumor -> verified):\n")
    print(f"{'Rank':<5} {'Key':<16} {'Score':>7} {'Cosine':>7} {'Recency':>8} {'Reliab':>7} {'Support':>8}")
    print("-" * 64)
    for rank, hit in enumerate(hits, start=1):
        print(
            f"#{rank:<4} {hit.key:<16} {hit.score:>7.3f} {hit.cosine:>7.3f} "
            f"{hit.recency:>8.3f} {hit.reliability:>7.3f} {hit.support:>8.2f}"
        )
    print(
        f"\nTrace: backend={trace.backend!r}, examined={trace.candidates_examined}, "
        f"returned={trace.returned}."
    )


if __name__ == "__main__":
    main()
