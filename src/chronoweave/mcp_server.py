"""Zero-dependency stdio Model Context Protocol (MCP) server for ChronoWeave.

Exposes ChronoWeave's temporal and evidence-aware vector memory to any MCP-compatible
AI client (Claude Desktop, Cursor, Windsurf, Codex, etc.) over JSON-RPC 2.0 stdio,
with durable JSONL WAL persistence and no mandatory third-party dependencies.

Run:
    chronoweave-mcp --storage-path ~/.chronoweave/mcp_state
    # or:
    python -m chronoweave.mcp_server --storage-path ~/.chronoweave/mcp_state
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from .store import ChronoWeave
from .types import ScoringWeights

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "chronoweave-mcp"
SERVER_VERSION = "0.3.0"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def hash_text_embedding(text: str, dimension: int = 256) -> list[float]:
    """Deterministic, zero-dependency signed feature-hashing text embedding.

    Combines word unigrams, word bigrams, and character 3-grams via BLAKE2b so
    lexical overlap and morphological variants map to consistent unit vectors
    across Python processes without external ML dependencies.
    """
    if dimension <= 0:
        raise ValueError("dimension must be positive")

    vec = [0.0] * dimension
    normalized = text.lower().strip()
    tokens = _TOKEN_RE.findall(normalized)
    if not tokens:
        vec[0] = 1.0
        return vec

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 3:
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                features.append((f"c:{padded[i:i + 3]}", 0.6))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = (val >> 1) % dimension
        sign = 1.0 if (val & 1) else -1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "remember",
            "description": (
                "Store or update a memory/claim in ChronoWeave with temporal timestamp, "
                "source provenance, and support/contradiction evidence. Correlated sources "
                "in the same source_group are capped to prevent echo-chamber amplification."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Unique identifier for the memory or claim (e.g. 'decision:auth-jwt').",
                    },
                    "text": {
                        "type": "string",
                        "description": "Human-readable memory content to store and index.",
                    },
                    "embedding": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional explicit float embedding vector matching the store dimension.",
                    },
                    "source_id": {
                        "type": "string",
                        "description": "Identifier of the originating source (e.g. 'official-docs', 'user-session').",
                        "default": "agent",
                    },
                    "source_group": {
                        "type": "string",
                        "description": "Correlation group for source deduplication (defaults to source_id).",
                    },
                    "source_weight": {
                        "type": "number",
                        "description": "Trust weight multiplier for this source (> 0).",
                        "default": 1.0,
                    },
                    "support": {
                        "type": "number",
                        "description": "Supporting evidence contribution (>= 0).",
                        "default": 1.0,
                    },
                    "contradiction": {
                        "type": "number",
                        "description": "Contradicting evidence contribution (>= 0).",
                        "default": 0.0,
                    },
                    "timestamp": {
                        "type": "number",
                        "description": "Unix epoch timestamp in seconds (defaults to current time).",
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Optional arbitrary JSON metadata attached to the record.",
                    },
                },
                "required": ["key", "text"],
            },
        },
        {
            "name": "recall",
            "description": (
                "Retrieve top-k memories ranked by semantic similarity, temporal recency, "
                "posterior source reliability, and corroboration strength, with an auditable score trace."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language query text (required unless embedding is provided).",
                    },
                    "embedding": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional explicit query embedding vector.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Maximum number of memories to return.",
                        "default": 5,
                    },
                    "max_age_seconds": {
                        "type": "number",
                        "description": "Optional freshness window: exclude items older than now - max_age_seconds.",
                    },
                    "min_timestamp": {
                        "type": "number",
                        "description": "Optional minimum Unix timestamp filter.",
                    },
                    "now": {
                        "type": "number",
                        "description": "Optional reference Unix timestamp (defaults to current time).",
                    },
                },
            },
        },
        {
            "name": "corroborate",
            "description": (
                "Record independent supporting or contradicting evidence from a source on an "
                "existing memory key without needing to resend its vector or text."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Existing memory key to corroborate or challenge.",
                    },
                    "source_id": {
                        "type": "string",
                        "description": "Source providing the new evidence.",
                    },
                    "source_group": {
                        "type": "string",
                        "description": "Correlation group for deduplication (defaults to source_id).",
                    },
                    "source_weight": {
                        "type": "number",
                        "default": 1.0,
                    },
                    "support": {
                        "type": "number",
                        "default": 1.0,
                    },
                    "contradiction": {
                        "type": "number",
                        "default": 0.0,
                    },
                    "timestamp": {
                        "type": "number",
                        "description": "Unix epoch timestamp in seconds (defaults to current time).",
                    },
                },
                "required": ["key", "source_id"],
            },
        },
        {
            "name": "inspect",
            "description": "Inspect the stored record and full source-evidence ledger for a memory key.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Memory key to inspect.",
                    }
                },
                "required": ["key"],
            },
        },
        {
            "name": "checkpoint",
            "description": "Sync any concurrent WAL updates and compact the WAL into an atomic snapshot on disk.",
            "inputSchema": {
                "type": "object",
                "properties": {},
            },
        },
    ]


class ChronoWeaveMCPServer:
    """Stateless JSON-RPC 2.0 dispatcher wrapping a durable ChronoWeave store."""

    def __init__(
        self,
        *,
        storage_path: str | Path | None = None,
        dimension: int = 256,
        backend: str = "flat",
        half_life_days: float = 14.0,
        weights: ScoringWeights | None = None,
    ) -> None:
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        self.dimension = dimension
        decay = math.log(2.0) / (half_life_days * 86400.0)
        self.store = ChronoWeave(
            dimension=dimension,
            backend=backend,
            decay=decay,
            weights=weights or ScoringWeights(semantic=0.45, recency=0.15, evidence=0.30, support=0.10),
            storage_path=storage_path,
        )

    def _vector_from_args(self, args: dict[str, Any], text_field: str) -> list[float]:
        emb = args.get("embedding")
        if emb is not None:
            if not isinstance(emb, list) or len(emb) != self.dimension:
                raise ValueError(f"embedding must be a list of {self.dimension} floats")
            return [float(x) for x in emb]
        text = args.get(text_field)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"either '{text_field}' (non-empty string) or 'embedding' is required")
        return hash_text_embedding(text, dimension=self.dimension)

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments or {}
        if name == "remember":
            key = str(args.get("key", "")).strip()
            if not key:
                raise ValueError("'key' must be a non-empty string")
            text = str(args.get("text", "")).strip()
            if not text:
                raise ValueError("'text' must be a non-empty string")
            vec = self._vector_from_args(args, "text")
            ts = float(args["timestamp"]) if args.get("timestamp") is not None else time.time()
            source_id = str(args.get("source_id", "agent"))
            source_group = args.get("source_group")
            source_weight = float(args.get("source_weight", 1.0))
            support = float(args.get("support", 1.0))
            contradiction = float(args.get("contradiction", 0.0))
            metadata = args.get("metadata") if isinstance(args.get("metadata"), dict) else None

            self.store.upsert(
                key,
                vec,
                timestamp=ts,
                payload={"text": text},
                support=support,
                contradiction=contradiction,
                metadata=metadata,
                source_id=source_id,
                source_group=str(source_group) if source_group is not None else None,
                source_weight=source_weight,
            )
            record = self.store.get(key)
            return {
                "status": "stored",
                "key": key,
                "timestamp": record.timestamp if record else ts,
                "support": round(record.support, 4) if record else support,
                "contradiction": round(record.contradiction, 4) if record else contradiction,
                "sources_count": len(record.sources) if record else 1,
            }

        if name == "recall":
            self.store.sync()
            vec = self._vector_from_args(args, "query")
            now = float(args["now"]) if args.get("now") is not None else time.time()
            k = int(args.get("k", 5))
            if k <= 0:
                raise ValueError("'k' must be positive")
            min_ts: float | None = None
            if args.get("min_timestamp") is not None:
                min_ts = float(args["min_timestamp"])
            elif args.get("max_age_seconds") is not None:
                min_ts = now - float(args["max_age_seconds"])

            hits, trace = self.store.query(vec, now=now, k=k, min_timestamp=min_ts, with_trace=True)
            return {
                "hits": [
                    {
                        "key": h.key,
                        "text": h.payload.get("text") if isinstance(h.payload, dict) else h.payload,
                        "score": round(h.score, 4),
                        "cosine": round(h.cosine, 4),
                        "recency": round(h.recency, 4),
                        "reliability": round(h.reliability, 4),
                        "support": round(h.support, 4),
                        "contradiction": round(h.contradiction, 4),
                        "timestamp": h.timestamp,
                    }
                    for h in hits
                ],
                "trace": {
                    "backend": trace.backend,
                    "candidates_examined": trace.candidates_examined,
                    "candidates_after_time_filter": trace.candidates_after_time_filter,
                    "returned": trace.returned,
                },
            }

        if name == "corroborate":
            self.store.sync()
            key = str(args.get("key", "")).strip()
            if not key:
                raise ValueError("'key' must be a non-empty string")
            existing = self.store.get(key)
            if existing is None:
                raise ValueError(f"memory key {key!r} does not exist")
            source_id = str(args.get("source_id", "")).strip()
            if not source_id:
                raise ValueError("'source_id' must be a non-empty string")
            source_group = args.get("source_group")
            ts = float(args["timestamp"]) if args.get("timestamp") is not None else time.time()
            self.store.upsert(
                key,
                existing.vector,
                timestamp=ts,
                payload=existing.payload,
                metadata=existing.metadata,
                support=float(args.get("support", 1.0)),
                contradiction=float(args.get("contradiction", 0.0)),
                source_id=source_id,
                source_group=str(source_group) if source_group is not None else None,
                source_weight=float(args.get("source_weight", 1.0)),
            )
            updated = self.store.get(key)
            return {
                "status": "corroborated",
                "key": key,
                "support": round(updated.support, 4) if updated else 0.0,
                "contradiction": round(updated.contradiction, 4) if updated else 0.0,
                "sources_count": len(updated.sources) if updated else 0,
            }

        if name == "inspect":
            self.store.sync()
            key = str(args.get("key", "")).strip()
            record = self.store.get(key)
            if record is None:
                return {"found": False, "key": key}
            return {
                "found": True,
                "key": record.key,
                "payload": record.payload,
                "metadata": record.metadata,
                "timestamp": record.timestamp,
                "support": round(record.support, 4),
                "contradiction": round(record.contradiction, 4),
                "sources": {
                    sid: {
                        "group_id": s.group_id,
                        "weight": s.weight,
                        "support": round(s.support, 4),
                        "contradiction": round(s.contradiction, 4),
                        "observations": s.observations,
                    }
                    for sid, s in record.sources.items()
                },
            }

        if name == "checkpoint":
            synced = self.store.sync()
            snapshot_path = self.store.checkpoint()
            return {
                "status": "checkpointed",
                "synced_mutations": synced,
                "snapshot_path": str(snapshot_path),
            }

        raise ValueError(f"Unknown tool: {name!r}")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification."""
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        # Notifications have no 'id' and expect no response
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                client_version = params.get("protocolVersion") or PROTOCOL_VERSION
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": client_version,
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": SERVER_NAME,
                            "version": SERVER_VERSION,
                        },
                    },
                }

            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"tools": _tool_definitions()},
                }

            if method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments")
                try:
                    payload = self.call_tool(str(tool_name), tool_args)
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [
                                {"type": "text", "text": json.dumps(payload, indent=2, sort_keys=True)}
                            ],
                            "isError": False,
                        },
                    }
                except Exception as exc:  # noqa: BLE001
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    }

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run the newline-delimited JSON-RPC 2.0 MCP loop on stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err) + "\n")
                out_stream.flush()
                continue
            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chronoweave-mcp",
        description="Zero-dependency stdio MCP server for ChronoWeave temporal-evidence agent memory.",
    )
    parser.add_argument(
        "--storage-path",
        default=os.environ.get("CHRONOWEAVE_STORAGE_PATH", str(Path.home() / ".chronoweave" / "mcp_state")),
        help="Directory for durable JSONL WAL and snapshots.",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=int(os.environ.get("CHRONOWEAVE_DIMENSION", "256")),
        help="Embedding vector dimension (default: 256).",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("CHRONOWEAVE_BACKEND", "flat"),
        choices=["flat", "lsh", "faiss-flat", "faiss-hnsw"],
        help="ChronoWeave vector backend (default: flat).",
    )
    parser.add_argument(
        "--half-life-days",
        type=float,
        default=float(os.environ.get("CHRONOWEAVE_HALF_LIFE_DAYS", "14.0")),
        help="Temporal recency half-life in days (default: 14.0).",
    )
    args = parser.parse_args(argv)

    server = ChronoWeaveMCPServer(
        storage_path=args.storage_path,
        dimension=args.dimension,
        backend=args.backend,
        half_life_days=args.half_life_days,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
