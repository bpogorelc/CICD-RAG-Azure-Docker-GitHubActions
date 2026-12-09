import json
from unittest.mock import MagicMock

import pytest
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from conftest import CapturingTransport, search_result

from wine_rag.filters import WineFilters
from wine_rag.retrieval import WineRetriever

QUERY = "bold Napa Cabernet"


def mock_search_client(results=None):
    client = MagicMock()
    client.search.return_value = iter(results if results is not None else [search_result("1")])
    return client


def test_hybrid_sends_text_and_vector_in_one_call(fake_embedder):
    client = mock_search_client()
    retriever = WineRetriever(client, fake_embedder, top_k=10, vector_k=50)

    result = retriever.retrieve(QUERY, "hybrid")

    client.search.assert_called_once()
    kwargs = client.search.call_args.kwargs
    assert kwargs["search_text"] == QUERY
    (vector_query,) = kwargs["vector_queries"]
    assert isinstance(vector_query, VectorizedQuery)
    assert vector_query.fields == "content_vector"
    assert vector_query.k_nearest_neighbors == 50
    assert vector_query.vector == fake_embedder.embed_query(QUERY)
    assert kwargs["top"] == 10
    assert fake_embedder.calls[0] == [QUERY]
    assert [h.id for h in result.hits] == ["1"]


def test_lexical_sends_no_vector_and_needs_no_embedder():
    client = mock_search_client()
    WineRetriever(client, embedder=None).retrieve(QUERY, "lexical")
    kwargs = client.search.call_args.kwargs
    assert kwargs["search_text"] == QUERY
    assert "vector_queries" not in kwargs


def test_vector_sends_no_search_text(fake_embedder):
    client = mock_search_client()
    WineRetriever(client, fake_embedder, top_k=10).retrieve(QUERY, "vector")
    kwargs = client.search.call_args.kwargs
    assert "search_text" not in kwargs
    assert kwargs["vector_queries"][0].k_nearest_neighbors == 10


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_vector_modes_require_an_embedder(mode):
    with pytest.raises(ValueError, match="EMBEDDING_DEPLOYMENT"):
        WineRetriever(mock_search_client(), embedder=None).retrieve(QUERY, mode)


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_filters_are_applied_in_every_mode(mode, fake_embedder):
    client = mock_search_client()
    filters = WineFilters(min_rating=95, grape="Cabernet Sauvignon", region="Napa Valley")
    result = WineRetriever(client, fake_embedder).retrieve(QUERY, mode, filters)
    kwargs = client.search.call_args.kwargs
    assert kwargs["filter"] == filters.to_odata()
    assert result.filter == filters.to_odata()
    if mode != "lexical":
        assert kwargs["vector_filter_mode"] == "preFilter"


def test_select_only_uses_fields_present_in_the_legacy_index():
    client = mock_search_client()
    WineRetriever(client).retrieve(QUERY, "lexical")
    assert client.search.call_args.kwargs["select"] == ["id", "name", "grape", "region", "variety", "rating", "notes"]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        WineRetriever(mock_search_client()).retrieve(QUERY, "semantic")


def test_hybrid_wire_request_contains_search_and_vector_queries(fake_embedder):
    """Through the real SDK serialisation: one POST with both query types."""
    transport = CapturingTransport(lambda request: {"value": [search_result("7", rating=96.0)]})
    client = SearchClient("https://fake-search.invalid", "wines", AzureKeyCredential("test"), transport=transport)
    retriever = WineRetriever(client, fake_embedder, top_k=10, vector_k=50)

    result = retriever.retrieve(QUERY, "hybrid", WineFilters(min_rating=95))

    assert len(transport.requests) == 1
    request = transport.requests[0]
    assert request.method == "POST"
    body = json.loads(request.content)
    assert body["search"] == QUERY
    assert body["vectorQueries"] == [{
        "vector": fake_embedder.embed_query(QUERY), "k": 50, "fields": "content_vector", "kind": "vector",
    }]
    assert body["filter"] == "rating ge 95"
    assert body["vectorFilterMode"] == "preFilter"
    assert body["top"] == 10
    assert result.hits[0].id == "7" and result.hits[0].rating == 96.0
