from unittest.mock import MagicMock

from conftest import fake_completion, search_result

from wine_rag.filters import WineFilters
from wine_rag.rag import answer_question, build_context, extract_cited_ids
from wine_rag.retrieval import WineHit, WineRetriever


def hits(*ids):
    return [WineHit.from_result(search_result(i, name=f"Wine {i}")) for i in ids]


def test_context_is_structured_with_stable_ids_not_a_dict_dump():
    context = build_context(hits("12", "345"), WineFilters(min_rating=94))
    assert "[wine:12]" in context and "[wine:345]" in context
    assert "rating: 92" in context
    assert "region: Napa Valley, California" in context
    assert "grape: Cabernet Sauvignon (derived)" in context
    assert "All of them satisfy: rating of at least 94." in context
    assert "@search.score" not in context and "{'" not in context


def test_long_notes_are_truncated():
    hit = WineHit.from_result(search_result("1", notes="x" * 5000))
    assert len(build_context([hit])) < 1000


def test_cited_ids_must_have_been_retrieved():
    answer = "Try [wine:12] or [wine:999], and again [wine:12]."
    assert extract_cited_ids(answer, hits("12", "345")) == ["12"]


def test_answer_returns_sources_and_citations():
    search_client = MagicMock()
    search_client.search.return_value = iter([search_result("12"), search_result("345")])
    openai_client = MagicMock()
    openai_client.chat.completions.create.return_value = fake_completion("I recommend [wine:345].")

    answer = answer_question(openai_client, "chat", WineRetriever(search_client), "a red", "lexical")

    assert [s.id for s in answer.sources] == ["12", "345"]
    assert answer.cited_ids == ["345"]
    messages = openai_client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["system", "system", "user"]
    assert "[wine:12]" in messages[1]["content"]
    assert messages[2]["content"] == "a red"


def test_chat_call_uses_reasoning_model_parameters():
    search_client = MagicMock()
    search_client.search.return_value = iter([search_result("12")])
    openai_client = MagicMock()
    openai_client.chat.completions.create.return_value = fake_completion("Try [wine:12].")

    answer_question(openai_client, "gpt-5.4-mini", WineRetriever(search_client), "a red", "lexical")

    kwargs = openai_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-5.4-mini"
    assert kwargs["max_completion_tokens"] == 4096
    # Rejected by GPT-5 family models with HTTP 400
    for unsupported in ("max_tokens", "temperature", "top_p", "frequency_penalty", "presence_penalty"):
        assert unsupported not in kwargs


def test_no_results_explains_constraints_without_calling_the_model():
    search_client = MagicMock()
    search_client.search.return_value = iter([])
    openai_client = MagicMock()
    filters = WineFilters(min_rating=99, grape="Gamay", region="Napa Valley")

    answer = answer_question(openai_client, "chat", WineRetriever(search_client), "a red", "lexical", filters)

    openai_client.chat.completions.create.assert_not_called()
    assert answer.sources == [] and answer.cited_ids == []
    assert "rating of at least 99" in answer.response
    assert "grape Gamay" in answer.response
    assert "region 'Napa Valley'" in answer.response
