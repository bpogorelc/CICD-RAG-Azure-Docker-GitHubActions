"""Settings read from environment variables.

Secrets are excluded from repr() so that printing a Settings object (or an
exception that contains one) never leaks them.
"""

import os
from dataclasses import dataclass, field
from typing import Mapping, Optional

RETRIEVAL_MODES = ("lexical", "vector", "hybrid")

# Defaults that keep the existing deployment working unchanged.
DEFAULT_OPENAI_BASE_URL = "https://bogda-mflnsc12-eastus2.cognitiveservices.azure.com/openai/v1/"
DEFAULT_SEARCH_ENDPOINT = "https://demo-bogdan-search.search.windows.net"
DEFAULT_SEARCH_INDEX = "demo-index"
DEFAULT_HYBRID_INDEX = "wine-ratings-hybrid"
DEFAULT_CHAT_DEPLOYMENT = "gpt-35-turbo-2"
DEFAULT_EMBEDDING_DIMENSIONS = 1536


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class Settings:
    openai_api_key: Optional[str] = field(repr=False)
    openai_base_url: str
    chat_deployment: str
    embedding_deployment: Optional[str]
    embedding_dimensions: int
    search_endpoint: str
    search_api_key: Optional[str] = field(repr=False)
    search_index_name: str
    hybrid_index_name: str
    retrieval_mode: str
    top_k: int
    vector_k: int

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        env = os.environ if env is None else env
        mode = env.get("RETRIEVAL_MODE", "lexical").strip().lower() or "lexical"
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {', '.join(RETRIEVAL_MODES)}")
        top_k = _int(env, "RETRIEVAL_TOP_K", 10)
        return cls(
            openai_api_key=env.get("OPENAI_API_KEY") or None,
            openai_base_url=env.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL,
            chat_deployment=env.get("CHAT_DEPLOYMENT") or DEFAULT_CHAT_DEPLOYMENT,
            embedding_deployment=env.get("EMBEDDING_DEPLOYMENT") or None,
            embedding_dimensions=_int(env, "EMBEDDING_DIMENSIONS", DEFAULT_EMBEDDING_DIMENSIONS),
            search_endpoint=env.get("SEARCH_SERVICE_NAME") or DEFAULT_SEARCH_ENDPOINT,
            search_api_key=env.get("SEARCH_API_KEY") or None,
            search_index_name=env.get("SEARCH_INDEX_NAME") or DEFAULT_SEARCH_INDEX,
            hybrid_index_name=env.get("HYBRID_SEARCH_INDEX_NAME") or DEFAULT_HYBRID_INDEX,
            retrieval_mode=mode,
            top_k=top_k,
            # Azure guidance for hybrid: k in the 30-50 range, top 10-20.
            vector_k=max(_int(env, "RETRIEVAL_VECTOR_K", 50), top_k),
        )
