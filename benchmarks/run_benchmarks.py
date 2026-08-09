"""Seeded benchmark: native temporal LSH vs exact, semantic LSH and FAISS filter.

Run with ``python benchmarks/run_benchmarks.py`` after installing the optional
``faiss`` extra. Every method sees identical records, source evidence and
queries. FAISS intentionally receives only vector candidates, then applies the
same time/evidence score as ChronoWeave post-hoc.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chronoweave import ChronoWeave, ScoringWeights, faiss_available  # noqa: E402
from chronoweave.mathutils import normalize  # noqa: E402

DIMENSION = 32
TOPICS = 48
NOW = 1000.0
MIN_TIMESTAMP = 900.0
SIZES = (2_000, 4_000, 8_000)
SEEDS = (11, 29, 47)
TOP_K = 10


@dataclass(frozen=True)
class Workload:
    records: tuple[dict[str, Any], ...]
    queries: tuple[tuple[tuple[float, ...], int], ...]


def noisy(center: tuple[float, ...], rng: Random, scale: float) -> tuple[float, ...]:
    return normalize(value + rng.gauss(0.0, scale) for value in center)


def build_workload(size: int, seed: int) -> Workload:
    if size < TOPICS * 2:
        raise ValueError("size is too small for benchmark topics")
    rng = Random(seed)
    centers = tuple(normalize(rng.gauss(0, 1) for _ in range(DIMENSION)) for _ in range(TOPICS))
    records: list[dict[str, Any]] = []
    queries: list[tuple[tuple[float, ...], int]] = []
    for topic, center in enumerate(centers):
        records.append(
            {
                "key": f"trusted:{topic}",
                "vector": noisy(center, rng, 0.006),
                "timestamp": 972.0 + rng.random() * 18.0,
                "payload": {"topic": topic, "trusted": True, "kind": "verified"},
                "support": 20.0 + rng.random() * 5.0,
                "contradiction": 0.0,
                "source_id": f"lab:{topic}",
                "source_group": "verified-labs",
                "source_weight": 1.0,
            }
        )
        records.append(
            {
                "key": f"contested:{topic}",
                "vector": noisy(center, rng, 0.002),
                "timestamp": 992.0 + rng.random() * 6.0,
                "payload": {"topic": topic, "trusted": False, "kind": "contested"},
                "support": 1.0,
                "contradiction": 24.0 + rng.random() * 6.0,
                "source_id": f"unverified:{topic}",
                "source_group": "unverified-feed",
                "source_weight": 0.8,
            }
        )
        for _ in range(4):
            queries.append((noisy(center, rng, 0.004), topic))
    for item in range(size - len(records)):
        topic = item % TOPICS
        records.append(
            {
                "key": f"history:{item}",
                "vector": noisy(centers[topic], rng, 0.010),
                "timestamp": rng.random() * 840.0,
                "payload": {"topic": topic, "trusted": bool(item % 5), "kind": "history"},
                "support": 1.0 + rng.random() * 3.0,
                "contradiction": rng.random() * 2.0,
                "source_id": f"archive:{item % 7}",
                "source_group": "historical-archive",
                "source_weight": 0.6,
            }
        )
    rng.shuffle(records)
    return Workload(tuple(records), tuple(queries))


def make_store(name: str) -> ChronoWeave:
    default = dict(
        dimension=DIMENSION,
        decay=0.001,
        prior=1.0,
        support_half_saturation=5.0,
        candidate_multiplier=128,
    )
    if name == "ChronoWeave-LSH":
        return ChronoWeave(
            **default,
            backend="lsh",
            backend_options={"planes": 12, "probe_radius": 1, "temporal_width": 60.0, "seed": 7},
        )
    if name == "ExactEvidence":
        return ChronoWeave(**default, backend="flat")
    if name == "SemanticLSH":
        return ChronoWeave(
            **default,
            backend="lsh",
            backend_options={"planes": 12, "probe_radius": 1, "temporal_width": 60.0, "seed": 7},
            weights=ScoringWeights(semantic=1.0, recency=0.0, evidence=0.0, support=0.0),
        )
    if name == "FaissFlatPostFilter":
        return ChronoWeave(**default, backend="faiss-flat")
    raise ValueError(name)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def build_store(name: str, workload: Workload) -> tuple[ChronoWeave, float]:
    tracemalloc.start()
    store = make_store(name)
    for record in workload.records:
        store.upsert(**record)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.validate()
    return store, peak / (1024 * 1024)


def query_metrics(
    store: ChronoWeave,
    workload: Workload,
    oracle: list[list[str]],
) -> dict[str, float]:
    for vector, _ in workload.queries[:12]:
        store.query(vector, NOW, k=TOP_K, min_timestamp=MIN_TIMESTAMP)
    latency_ms: list[float] = []
    candidate_counts: list[int] = []
    trusted_correct = 0
    topic_correct = 0
    recall_at_k = []
    for position, (vector, expected_topic) in enumerate(workload.queries):
        started = time.perf_counter_ns()
        hits, trace = store.query(vector, NOW, k=TOP_K, min_timestamp=MIN_TIMESTAMP, with_trace=True)
        latency_ms.append((time.perf_counter_ns() - started) / 1_000_000)
        candidate_counts.append(trace.candidates_examined)
        if hits:
            payload = hits[0].payload
            trusted_correct += int(payload["topic"] == expected_topic and payload["trusted"])
            topic_correct += int(payload["topic"] == expected_topic)
        retrieved = {hit.key for hit in hits}
        oracle_keys = set(oracle[position])
        recall_at_k.append(len(retrieved & oracle_keys) / max(1, len(oracle_keys)))
    count = len(workload.queries)
    return {
        "trusted_at_1": trusted_correct / count,
        "topic_at_1": topic_correct / count,
        "recall_at_10": statistics.mean(recall_at_k),
        "p50_ms": statistics.median(latency_ms),
        "p95_ms": percentile(latency_ms, 0.95),
        "candidates_mean": statistics.mean(candidate_counts),
        "memory_estimate_mb": store.memory_bytes / (1024 * 1024),
    }


def run_seed(size: int, seed: int) -> list[dict[str, Any]]:
    workload = build_workload(size, seed)
    methods = ["ChronoWeave-LSH", "ExactEvidence", "SemanticLSH"]
    if faiss_available():
        methods.append("FaissFlatPostFilter")
    stores: dict[str, ChronoWeave] = {}
    peaks: dict[str, float] = {}
    for method in methods:
        stores[method], peaks[method] = build_store(method, workload)
    oracle = [
        [hit.key for hit in stores["ExactEvidence"].query(vector, NOW, k=TOP_K, min_timestamp=MIN_TIMESTAMP)]
        for vector, _ in workload.queries
    ]
    rows = []
    for method in methods:
        metrics = query_metrics(stores[method], workload, oracle)
        rows.append({"size": size, "seed": seed, "method": method, "python_peak_mb": peaks[method], **metrics})
    return rows


def aggregate(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    method_order = ("ChronoWeave-LSH", "ExactEvidence", "SemanticLSH", "FaissFlatPostFilter")
    for size in SIZES:
        exact_p50 = statistics.median(
            row["p50_ms"] for row in raw if row["size"] == size and row["method"] == "ExactEvidence"
        )
        for method in method_order:
            rows = [row for row in raw if row["size"] == size and row["method"] == method]
            if not rows:
                continue
            item: dict[str, Any] = {"size": size, "method": method, "seeds": len(rows)}
            for field in (
                "trusted_at_1", "topic_at_1", "recall_at_10", "p50_ms", "p95_ms",
                "candidates_mean", "memory_estimate_mb", "python_peak_mb",
            ):
                item[field] = statistics.median(row[field] for row in rows)
            item["speedup_vs_exact"] = exact_p50 / item["p50_ms"]
            output.append(item)
    return output


def write_outputs(raw: list[dict[str, Any]], summary: list[dict[str, Any]]) -> None:
    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    (result_dir / "benchmark_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    (result_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (result_dir / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines = [
        "# Benchmark results", "",
        "The FAISS result is a real FAISS `IndexFlatIP` retrieval followed by ChronoWeave's time/evidence post-filter.", "",
        "| N | Method | trusted@1 | topic@1 | recall@10 | p50 ms | p95 ms | candidates | index MiB | Python peak MiB | speedup vs exact |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['size']:,} | {row['method']} | {row['trusted_at_1']:.3f} | {row['topic_at_1']:.3f} | "
            f"{row['recall_at_10']:.3f} | {row['p50_ms']:.4f} | {row['p95_ms']:.4f} | "
            f"{row['candidates_mean']:.1f} | {row['memory_estimate_mb']:.3f} | {row['python_peak_mb']:.3f} | "
            f"{row['speedup_vs_exact']:.2f}x |"
        )
    (result_dir / "benchmark_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if not faiss_available():
        print("FAISS is not installed: benchmark will omit FaissFlatPostFilter.")
    raw: list[dict[str, Any]] = []
    for size in SIZES:
        for seed in SEEDS:
            for result in run_seed(size, seed):
                raw.append(result)
                print(
                    f"N={size:5d} seed={seed:2d} {result['method']:20s} "
                    f"p50={result['p50_ms']:.4f} ms recall@10={result['recall_at_10']:.3f}"
                )
    summary = aggregate(raw)
    write_outputs(raw, summary)
    print(f"Wrote {len(summary)} aggregate rows to {ROOT / 'results'}")


if __name__ == "__main__":
    main()
