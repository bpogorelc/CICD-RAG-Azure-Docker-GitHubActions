"""Shared fixtures. Every test runs offline: real sockets are blocked and the
developer's .env file is never loaded."""

import importlib
import io
import json
import socket
import sys
from types import SimpleNamespace
from typing import Callable, List, Optional

import pytest
import requests
from azure.core.pipeline.transport import HttpTransport
from azure.core.rest._requests_basic import RestRequestsTransportResponse

FAKE_ENV = {
    "OPENAI_API_KEY": "test-openai-key",
    "OPENAI_BASE_URL": "https://fake-openai.invalid/openai/v1/",
    "SEARCH_SERVICE_NAME": "https://fake-search.invalid",
    "SEARCH_API_KEY": "test-search-key",
    "SEARCH_INDEX_NAME": "test-index",
    "EMBEDDING_DEPLOYMENT": "test-embedding",
    "EMBEDDING_DIMENSIONS": "4",
    "RETRIEVAL_MODE": "hybrid",
}
CLEARED_ENV = ["API_KEY", "ENVIRONMENT", "HYBRID_SEARCH_INDEX_NAME", "CHAT_DEPLOYMENT",
               "RETRIEVAL_TOP_K", "RETRIEVAL_VECTOR_K"]


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Refuse every non-loopback connection (asyncio on Windows needs a
    loopback socket pair for its event loop)."""
    real_connect = socket.socket.connect

    def guarded_connect(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK:
            raise RuntimeError(f"tests must not open network connections (tried {host})")
        return real_connect(sock, address)

    def refuse(address, *args, **kwargs):
        raise RuntimeError(f"tests must not open network connections (tried {address[0]})")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def fake_env(monkeypatch):
    for name in CLEARED_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


@pytest.fixture
def app_module(fake_env, monkeypatch):
    """Import webapp.main with fake settings and without reading .env."""
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    sys.modules.pop("webapp.main", None)
    module = importlib.import_module("webapp.main")
    yield module
    sys.modules.pop("webapp.main", None)


class FakeEmbedder:
    """Deterministic stand-in for wine_rag.embeddings.Embedder."""

    def __init__(self, dimensions: int = 4):
        self.dimensions = dimensions
        self.deployment = "test-embedding"
        self.calls: List[List[str]] = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t) % 7), 0.5, 0.25, 1.0][: self.dimensions] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


def search_result(wine_id: str, name: str = "Test Wine", rating: Optional[float] = 92.0, **extra):
    doc = {"@search.score": 0.03, "id": wine_id, "name": name, "grape": "Cabernet Sauvignon",
           "region": "Napa Valley, California", "variety": "Red Wine", "rating": rating,
           "notes": "Blackcurrant and cedar."}
    doc.update(extra)
    return doc


class CapturingTransport(HttpTransport):
    """azure-core transport that records requests and returns canned JSON."""

    def __init__(self, responder: Callable[[object], dict], status: int = 200):
        self.requests = []
        self.responder = responder
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def open(self):
        pass

    def close(self):
        pass

    def send(self, request, **kwargs):
        self.requests.append(request)
        raw = requests.Response()
        raw.status_code = self.status
        raw.raw = io.BytesIO(json.dumps(self.responder(request)).encode("utf-8"))
        raw.headers["Content-Type"] = "application/json"
        raw.url = request.url
        raw.encoding = "utf-8"
        return RestRequestsTransportResponse(request=request, internal_response=raw)


def fake_completion(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
