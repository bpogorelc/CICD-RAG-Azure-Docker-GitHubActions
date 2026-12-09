from unittest.mock import MagicMock

import pytest
from azure.core.exceptions import HttpResponseError
from conftest import FAKE_ENV, fake_completion, search_result
from fastapi.testclient import TestClient

from wine_rag.config import Settings
from wine_rag.retrieval import WineRetriever

QUESTION = {"message": "What is the best Cabernet Sauvignon wine in Napa Valley above 94 points"}


@pytest.fixture
def wired(app_module, fake_embedder):
    """The app with mocked Azure AI Search and OpenAI clients."""
    search_client = MagicMock()
    search_client.search.return_value = iter([search_result("12", rating=95.0), search_result("345")])
    openai_client = MagicMock()
    openai_client.chat.completions.create.return_value = fake_completion("Pick [wine:12].")
    app_module.openai_client = openai_client
    app_module.search_client = search_client
    app_module.retriever = WineRetriever(search_client, fake_embedder, top_k=10, vector_k=50)
    client = TestClient(app_module.app, base_url="http://localhost")
    return client, search_client, openai_client


def test_root_and_health_keep_their_shape(wired):
    client, _, _ = wired
    root = client.get("/")
    assert root.status_code == 200
    assert {"message", "status", "security"} <= root.json().keys()

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert {"status", "security_status", "ssl_info", "openai_client", "search_client", "environment"} <= body.keys()
    assert body["retrieval"]["default_mode"] == "hybrid"
    assert health.headers["Strict-Transport-Security"].startswith("max-age=")
    for secret in (FAKE_ENV["OPENAI_API_KEY"], FAKE_ENV["SEARCH_API_KEY"]):
        assert secret not in health.text


def test_legacy_request_body_still_works(wired):
    client, search_client, _ = wired
    response = client.post("/ask-public", json=QUESTION)
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "Pick [wine:12]."
    assert [s["id"] for s in body["sources"]] == ["12", "345"]
    assert body["cited_source_ids"] == ["12"]
    assert body["retrieval"] == {"mode": "hybrid", "filter": None, "result_count": 2}
    # RETRIEVAL_MODE=hybrid in the test env: one call with text and vector.
    kwargs = search_client.search.call_args.kwargs
    assert kwargs["search_text"] == QUESTION["message"] and kwargs["vector_queries"]


def test_filters_and_mode_are_passed_through(wired):
    client, search_client, _ = wired
    payload = dict(QUESTION, retrieval_mode="lexical",
                   filters={"min_rating": 95, "grape": "Cabernet Sauvignon", "region": "Napa Valley"})
    response = client.post("/ask-public", json=payload)
    assert response.status_code == 200
    kwargs = search_client.search.call_args.kwargs
    assert "vector_queries" not in kwargs
    assert kwargs["filter"].startswith("rating ge 95 and grape_tags/any(")
    assert response.json()["retrieval"]["mode"] == "lexical"


@pytest.mark.parametrize("payload", [
    {"message": "x", "filters": {"min_rating": 101}},
    {"message": "x", "filters": {"grape": "Banana"}},
    {"message": "x", "filters": {"region": "Napa; drop"}},
    {"message": "x", "filters": {"price": 10}},
    {"message": "x", "retrieval_mode": "semantic"},
    {"message": ""},
    {},
])
def test_invalid_requests_are_rejected_before_any_search(wired, payload):
    client, search_client, _ = wired
    assert client.post("/ask-public", json=payload).status_code == 422
    search_client.search.assert_not_called()


def test_no_results_returns_an_explanation(wired):
    client, search_client, openai_client = wired
    search_client.search.return_value = iter([])
    response = client.post("/ask-public", json=dict(QUESTION, filters={"min_rating": 99, "region": "Oregon"}))
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == [] and body["retrieval"]["result_count"] == 0
    assert "No wines in the index match" in body["response"]
    openai_client.chat.completions.create.assert_not_called()


def test_protected_endpoints_require_api_key(wired, monkeypatch):
    client, _, _ = wired
    monkeypatch.setenv("API_KEY", "expected-key")
    for path in ("/ask", "/chat"):
        assert client.post(path, json=QUESTION).status_code == 401
        assert client.post(path, json=QUESTION, headers={"X-API-Key": "wrong"}).status_code == 401
        ok = client.post(path, json=QUESTION, headers={"X-API-Key": "expected-key"})
        assert ok.status_code == 200 and "response" in ok.json()


def test_vector_mode_without_embedding_deployment_is_a_client_error(wired, app_module):
    client, search_client, _ = wired
    app_module.retriever.embedder = None
    response = client.post("/ask-public", json=dict(QUESTION, retrieval_mode="vector"))
    assert response.status_code == 400
    assert "EMBEDDING_DEPLOYMENT" in response.json()["detail"]
    search_client.search.assert_not_called()


def test_search_400_maps_to_helpful_client_error(wired):
    client, search_client, _ = wired
    error = HttpResponseError(message="Invalid expression: Could not find a property named 'grape_tags'")
    error.status_code = 400
    search_client.search.side_effect = error
    response = client.post("/ask-public", json=dict(QUESTION, filters={"grape": "Merlot"}))
    assert response.status_code == 400
    assert "hybrid index" in response.json()["detail"]


def test_settings_repr_never_contains_secrets(fake_env):
    text = repr(Settings.from_env())
    assert FAKE_ENV["OPENAI_API_KEY"] not in text and FAKE_ENV["SEARCH_API_KEY"] not in text


def test_existing_deployment_defaults_are_preserved():
    settings = Settings.from_env({"OPENAI_API_KEY": "k", "SEARCH_API_KEY": "k"})
    assert settings.retrieval_mode == "lexical"
    assert settings.search_index_name == "demo-index"
    assert settings.chat_deployment == "gpt-35-turbo-2"


def test_invalid_retrieval_mode_setting_fails_fast():
    with pytest.raises(ValueError, match="RETRIEVAL_MODE"):
        Settings.from_env({"RETRIEVAL_MODE": "semantic"})
