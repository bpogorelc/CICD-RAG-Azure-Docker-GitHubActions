"""Lexical, vector and hybrid retrieval against Azure AI Search.

Hybrid sends ``search_text`` and ``vector_queries`` in one request; Azure AI
Search runs both and merges them with Reciprocal Rank Fusion (RRF).
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery

from . import index_schema as f
from .config import RETRIEVAL_MODES
from .embeddings import Embedder
from .filters import WineFilters


@dataclass(frozen=True)
class WineHit:
    id: str
    name: str
    grape: str
    region: str
    variety: str
    rating: Optional[float]
    notes: str
    score: Optional[float]

    @classmethod
    def from_result(cls, result: Dict[str, Any]) -> "WineHit":
        return cls(
            id=str(result.get(f.ID)),
            name=result.get(f.NAME) or "",
            grape=result.get(f.GRAPE) or "",
            region=result.get(f.REGION) or "",
            variety=result.get(f.VARIETY) or "",
            rating=result.get(f.RATING),
            notes=result.get(f.NOTES) or "",
            score=result.get("@search.score"),
        )


@dataclass
class RetrievalResult:
    mode: str
    filter: Optional[str]
    hits: List[WineHit]
    embedding_ms: float = 0.0
    search_ms: float = 0.0


class WineRetriever:
    def __init__(self, search_client: SearchClient, embedder: Optional[Embedder] = None,
                 top_k: int = 10, vector_k: int = 50):
        self.search_client = search_client
        self.embedder = embedder
        self.top_k = top_k
        self.vector_k = max(vector_k, top_k)

    def build_search_kwargs(self, query: str, mode: str, filters: Optional[WineFilters] = None,
                            query_vector: Optional[List[float]] = None) -> Dict[str, Any]:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"unknown retrieval mode '{mode}'")
        odata = filters.to_odata() if filters else None
        kwargs: Dict[str, Any] = {"select": f.SELECT_FIELDS, "top": self.top_k}
        if odata:
            kwargs["filter"] = odata
        if mode in ("lexical", "hybrid"):
            kwargs["search_text"] = query
        if mode in ("vector", "hybrid"):
            if query_vector is None:
                raise ValueError(f"{mode} retrieval needs a query vector")
            # Vector-only returns k results, so k equals top there. Hybrid uses
            # a larger k to give RRF more vector candidates to fuse.
            k = self.top_k if mode == "vector" else self.vector_k
            kwargs["vector_queries"] = [
                VectorizedQuery(vector=query_vector, k_nearest_neighbors=k, fields=f.CONTENT_VECTOR)
            ]
            if odata:
                # The default for current API versions, set explicitly so that
                # filters always restrict the vector candidates too.
                kwargs["vector_filter_mode"] = "preFilter"
        return kwargs

    def retrieve(self, query: str, mode: str, filters: Optional[WineFilters] = None) -> RetrievalResult:
        query_vector = None
        embedding_ms = 0.0
        if mode in ("vector", "hybrid"):
            if self.embedder is None:
                raise ValueError(f"{mode} retrieval requires EMBEDDING_DEPLOYMENT to be configured")
            start = time.perf_counter()
            query_vector = self.embedder.embed_query(query)
            embedding_ms = (time.perf_counter() - start) * 1000

        kwargs = self.build_search_kwargs(query, mode, filters, query_vector)
        start = time.perf_counter()
        hits = [WineHit.from_result(r) for r in self.search_client.search(**kwargs)]
        search_ms = (time.perf_counter() - start) * 1000
        return RetrievalResult(mode=mode, filter=kwargs.get("filter"), hits=hits,
                               embedding_ms=embedding_ms, search_ms=search_ms)
