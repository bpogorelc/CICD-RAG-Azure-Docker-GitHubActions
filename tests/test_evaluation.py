import csv
import importlib.util
import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from conftest import search_result

from wine_rag.evaluation import judged_fraction, load_labels, load_queries, ndcg_at_k, percentile
from wine_rag.retrieval import WineRetriever

REPO_ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("evaluate", REPO_ROOT / "scripts" / "evaluate_retrieval.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


def test_ndcg_perfect_and_hand_computed():
    labels = {"a": 3, "b": 2, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], labels) == pytest.approx(1.0)
    # Ranking b, x, a: DCG = 3/log2(2) + 0 + 7/log2(4); ideal = 7/log2(2) + 3/log2(3)
    expected = (3 + 7 / 2) / (7 + 3 / math.log2(3))
    assert ndcg_at_k(["b", "x", "a"], labels) == pytest.approx(expected)


def test_ndcg_is_undefined_without_relevant_labels():
    assert ndcg_at_k(["a"], {}) is None
    assert ndcg_at_k(["a"], {"a": 0}) is None


def test_ndcg_cutoff():
    assert ndcg_at_k(["x"] * 10 + ["a"], {"a": 3}, k=10) == 0.0


def test_judged_fraction():
    assert judged_fraction(["a", "b", "c", "d"], {"a": 1, "c": 0}) == 0.5


def test_percentile_nearest_rank():
    assert percentile([10, 20, 30, 40], 50) == 20
    assert percentile([10, 20, 30, 40], 95) == 40


def test_shipped_queries_and_labels_are_consistent():
    queries = load_queries(REPO_ROOT / "evaluation" / "queries.jsonl")
    assert len(queries) >= 10
    assert any(q.filters and q.filters.min_rating for q in queries)

    labels = load_labels(REPO_ROOT / "evaluation" / "relevance_labels.csv")
    query_ids = {q.id for q in queries}
    # Every labelled query exists, every query is labelled, grades stay on the 0-3 scale
    assert set(labels) == query_ids
    assert all(0 <= rel <= 3 for judged in labels.values() for rel in judged.values())
    with open(REPO_ROOT / "evaluation" / "relevance_labels.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r["query_id"], r["wine_id"]) for r in rows}), "duplicate (query, wine) labels"


def test_labels_validation(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("query_id,wine_id,relevance,labeler,comment\nq1,5,3,bp,\nq1,6,,bp,unlabelled\n", encoding="utf-8")
    assert load_labels(path) == {"q1": {"5": 3}}
    path.write_text("query_id,wine_id,relevance,labeler,comment\nq1,5,7,bp,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_labels(path)


def test_evaluate_reports_latency_ndcg_and_exports_pool(tmp_path, fake_embedder):
    client = MagicMock()
    client.search.side_effect = lambda **kwargs: iter([search_result("1"), search_result("2")])
    retriever = WineRetriever(client, fake_embedder, top_k=10)
    queries = load_queries(REPO_ROOT / "evaluation" / "queries.jsonl")[:2]
    labels = {queries[0].id: {"2": 3}}

    report = evaluate.evaluate(retriever, queries, labels, ["lexical", "hybrid"], k=10, repeats=2)

    lexical = report["modes"]["lexical"]
    assert lexical["latency_ms"]["samples"] == 4
    assert lexical["labelled_queries"] == 1
    assert lexical["ndcg_at_k"] == pytest.approx(1 / math.log2(3))
    assert lexical["queries"][1]["ndcg"] is None
    assert report["modes"]["hybrid"]["latency_ms"]["mean_embedding"] >= 0
    text = evaluate.format_report(report, queries)
    assert "| lexical | 0.631 | 1 |" in text and "n/a" in text

    pool = tmp_path / "pool.csv"
    count = evaluate.export_pool(report, queries, labels, pool)
    rows = list(csv.DictReader(open(pool, encoding="utf-8")))
    assert count == len(rows) == 3  # (q01, 1), (q02, 1), (q02, 2); (q01, 2) is labelled
    assert all(r["relevance"] == "" for r in rows)
    assert rows[0]["retrieved_by"] == "lexical@1;hybrid@1"


def test_report_says_when_no_labels_exist(fake_embedder):
    client = MagicMock()
    client.search.side_effect = lambda **kwargs: iter([search_result("1")])
    queries = load_queries(REPO_ROOT / "evaluation" / "queries.jsonl")[:1]
    report = evaluate.evaluate(WineRetriever(client, fake_embedder), queries, {}, ["vector"], k=10, warmup=False)
    assert report["modes"]["vector"]["ndcg_at_k"] is None
    assert "no query has relevance labels yet" in evaluate.format_report(report, queries)
