"""Zero-dependency LangChain / LlamaIndex compatible retriever adapter for ChronoWeave.

Works out of the box without requiring ``langchain-core`` or ``llama-index`` to be
installed, while automatically returning native ``langchain_core.documents.Document``
objects when ``langchain-core`` is present in the environment.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .mcp_server import hash_text_embedding
from .store import ChronoWeave

EmbedFn = Callable[[str], Iterable[float]]


@dataclass(slots=True)
class RetrievedDocument:
    """Lightweight LangChain-compatible Document fallback with auditable ChronoWeave scores."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _make_document(text: str, metadata: dict[str, Any]) -> Any:
    try:
        from langchain_core.documents import Document  # type: ignore[import-not-found]

        return Document(page_content=text, metadata=metadata)
    except Exception:  # noqa: BLE001
        return RetrievedDocument(page_content=text, metadata=metadata)


class ChronoWeaveRetriever:
    """Drop-in RAG retriever adapter compatible with LangChain and custom agent loops.

    Supports both ``invoke(query)`` (LangChain LCEL style) and
    ``get_relevant_documents(query)`` (legacy LangChain style), exposing
    ChronoWeave's full auditable scoring components in each document's ``metadata``.
    """

    def __init__(
        self,
        store: ChronoWeave,
        *,
        embed_fn: EmbedFn | None = None,
        k: int = 5,
        max_age_seconds: float | None = None,
    ) -> None:
        self.store = store
        self.embed_fn = embed_fn or (lambda text: hash_text_embedding(text, dimension=store.dimension))
        self.k = k
        self.max_age_seconds = max_age_seconds

    def add_texts(
        self,
        texts: Iterable[str],
        *,
        keys: Iterable[str] | None = None,
        metadatas: Iterable[Mapping[str, Any]] | None = None,
        timestamp: float | None = None,
        source_id: str = "rag-ingest",
        source_group: str | None = None,
        source_weight: float = 1.0,
        support: float = 1.0,
        contradiction: float = 0.0,
    ) -> list[str]:
        """Embed and upsert a batch of texts with shared source provenance."""
        text_list = list(texts)
        key_list = list(keys) if keys is not None else [f"doc:{i}" for i in range(len(text_list))]
        meta_list = list(metadatas) if metadatas is not None else [{} for _ in text_list]
        if len(key_list) != len(text_list) or len(meta_list) != len(text_list):
            raise ValueError("texts, keys, and metadatas must have matching lengths")

        ts = float(timestamp) if timestamp is not None else time.time()
        for key, text, meta in zip(key_list, text_list, meta_list):
            vec = list(self.embed_fn(text))
            self.store.upsert(
                key,
                vec,
                timestamp=ts,
                payload={"text": text},
                metadata=dict(meta),
                support=support,
                contradiction=contradiction,
                source_id=source_id,
                source_group=source_group,
                source_weight=source_weight,
            )
        return key_list

    def retrieve(
        self,
        query: str,
        *,
        now: float | None = None,
        k: int | None = None,
        min_timestamp: float | None = None,
    ) -> list[Any]:
        """Query ChronoWeave and return Document objects enriched with score components."""
        ref_now = float(now) if now is not None else time.time()
        limit = k if k is not None else self.k
        min_ts = min_timestamp
        if min_ts is None and self.max_age_seconds is not None:
            min_ts = ref_now - self.max_age_seconds

        vec = list(self.embed_fn(query))
        hits = self.store.query(vec, now=ref_now, k=limit, min_timestamp=min_ts)
        docs: list[Any] = []
        for hit in hits:
            text = hit.payload.get("text", "") if isinstance(hit.payload, dict) else str(hit.payload)
            meta = {
                "key": hit.key,
                "score": hit.score,
                "cosine": hit.cosine,
                "recency": hit.recency,
                "reliability": hit.reliability,
                "support": hit.support,
                "contradiction": hit.contradiction,
                "timestamp": hit.timestamp,
            }
            docs.append(_make_document(text, meta))
        return docs

    def get_relevant_documents(self, query: str) -> list[Any]:
        """Legacy LangChain BaseRetriever interface."""
        return self.retrieve(query)

    def invoke(self, input: str, config: Any = None) -> list[Any]:  # noqa: A002
        """LangChain LCEL Runnable interface."""
        _ = config
        return self.retrieve(input)
