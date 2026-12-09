"""Compare lexical, vector and hybrid retrieval on the same index.

Reports latency for every mode and nDCG@k for queries that have manual
relevance labels. Nothing is labelled automatically: run with --export-pool,
fill in the relevance column by hand, and re-run to get nDCG.

Examples (PowerShell, from the repository root):
    python scripts/evaluate_retrieval.py --export-pool evaluation/labeling_pool.csv
    python scripts/evaluate_retrieval.py --labels evaluation/relevance_labels.csv --repeats 3
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from wine_rag.config import RETRIEVAL_MODES, Settings  # noqa: E402
from wine_rag.evaluation import (  # noqa: E402
    LABEL_FIELDS,
    EvalQuery,
    judged_fraction,
    load_labels,
    load_queries,
    ndcg_at_k,
    percentile,
)
from wine_rag.retrieval import WineRetriever  # noqa: E402

EVAL_DIR = REPO_ROOT / "evaluation"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, default=EVAL_DIR / "queries.jsonl")
    parser.add_argument("--labels", type=Path, default=EVAL_DIR / "relevance_labels.csv")
    parser.add_argument("--modes", nargs="+", choices=RETRIEVAL_MODES, default=list(RETRIEVAL_MODES))
    parser.add_argument("--index", default=None, help="index to query (default: HYBRID_SEARCH_INDEX_NAME)")
    parser.add_argument("--k", type=int, default=10, help="results per query and nDCG cutoff")
    parser.add_argument("--repeats", type=int, default=1, help="timed runs per query and mode")
    parser.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up request per mode")
    parser.add_argument("--output", type=Path, default=None, help="write full results as JSON")
    parser.add_argument("--export-pool", type=Path, default=None,
                        help="write a CSV of retrieved (query, wine) pairs that still need labels")
    args = parser.parse_args(argv)
    if args.k <= 0 or args.repeats <= 0:
        parser.error("--k and --repeats must be positive")
    return args


def evaluate(retriever: WineRetriever, queries: List[EvalQuery], labels: Dict[str, Dict[str, int]],
             modes: Sequence[str], k: int, repeats: int = 1, warmup: bool = True) -> Dict[str, object]:
    per_mode: Dict[str, object] = {}
    for mode in modes:
        if warmup and queries:
            retriever.retrieve(queries[0].query, mode, queries[0].filters)
        totals: List[float] = []
        embeds: List[float] = []
        searches: List[float] = []
        per_query = []
        for query in queries:
            first = None
            for _ in range(repeats):
                start = time.perf_counter()
                result = retriever.retrieve(query.query, mode, query.filters)
                totals.append((time.perf_counter() - start) * 1000)
                embeds.append(result.embedding_ms)
                searches.append(result.search_ms)
                first = first or result
            ranked = [hit.id for hit in first.hits]
            judgements = labels.get(query.id, {})
            per_query.append({
                "query_id": query.id,
                "ndcg": ndcg_at_k(ranked, judgements, k),
                "judged_at_k": judged_fraction(ranked, judgements, k),
                "results": [{"id": h.id, "name": h.name, "grape": h.grape, "region": h.region,
                             "rating": h.rating, "score": h.score} for h in first.hits],
            })
        scored = [q["ndcg"] for q in per_query if q["ndcg"] is not None]
        per_mode[mode] = {
            "ndcg_at_k": statistics.mean(scored) if scored else None,
            "labelled_queries": len(scored),
            "mean_judged_at_k": statistics.mean(q["judged_at_k"] for q in per_query) if per_query else 0.0,
            "latency_ms": {
                "p50": percentile(totals, 50), "p95": percentile(totals, 95), "mean": statistics.mean(totals),
                "mean_embedding": statistics.mean(embeds), "mean_search": statistics.mean(searches),
                "samples": len(totals),
            } if totals else None,
            "queries": per_query,
        }
    return {"k": k, "repeats": repeats, "query_count": len(queries), "modes": per_mode}


def format_report(report: Dict[str, object], queries: List[EvalQuery]) -> str:
    k = report["k"]
    lines = [
        f"Queries: {report['query_count']}, repeats: {report['repeats']}",
        "",
        f"| mode | nDCG@{k} | labelled queries | judged@{k} | p50 ms | p95 ms | mean ms | embed ms | search ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, data in report["modes"].items():
        lat = data["latency_ms"] or {}
        ndcg = "n/a" if data["ndcg_at_k"] is None else f"{data['ndcg_at_k']:.3f}"
        lines.append(
            f"| {mode} | {ndcg} | {data['labelled_queries']} | {data['mean_judged_at_k']:.0%} | "
            f"{lat.get('p50', 0):.0f} | {lat.get('p95', 0):.0f} | {lat.get('mean', 0):.0f} | "
            f"{lat.get('mean_embedding', 0):.0f} | {lat.get('mean_search', 0):.0f} |"
        )
    if all(d["ndcg_at_k"] is None for d in report["modes"].values()):
        lines += ["", "nDCG is not reported because no query has relevance labels yet. "
                      "Use --export-pool, label the pairs and re-run."]
    lines += ["", f"Per-query nDCG@{k} (n/a = no labels):", ""]
    modes = list(report["modes"])
    lines.append("| query | " + " | ".join(modes) + " |")
    lines.append("|---|" + "---|" * len(modes))
    for i, query in enumerate(queries):
        cells = []
        for mode in modes:
            value = report["modes"][mode]["queries"][i]["ndcg"]
            cells.append("n/a" if value is None else f"{value:.3f}")
        lines.append(f"| {query.id} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_pool(report: Dict[str, object], queries: List[EvalQuery], labels: Dict[str, Dict[str, int]],
                path: Path) -> int:
    """Union of retrieved wines per query across modes, minus already-labelled pairs."""
    texts = {q.id: q.query for q in queries}
    rows: Dict[tuple, dict] = {}
    for mode, data in report["modes"].items():
        for query in data["queries"]:
            for rank, hit in enumerate(query["results"], 1):
                key = (query["query_id"], hit["id"])
                if hit["id"] in labels.get(query["query_id"], {}):
                    continue
                row = rows.setdefault(key, {
                    "query_id": query["query_id"], "wine_id": hit["id"], "relevance": "", "labeler": "",
                    "comment": "", "query": texts[query["query_id"]], "wine_name": hit["name"],
                    "grape": hit["grape"], "region": hit["region"], "rating": hit["rating"], "retrieved_by": "",
                })
                row["retrieved_by"] = ";".join(filter(None, [row["retrieved_by"], f"{mode}@{rank}"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS + [
            "query", "wine_name", "grape", "region", "rating", "retrieved_by"])
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: (r["query_id"], r["wine_id"])))
    return len(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from dotenv import load_dotenv
    from openai import OpenAI

    from wine_rag.embeddings import Embedder

    load_dotenv(REPO_ROOT / ".env")
    settings = Settings.from_env()
    if not settings.search_api_key:
        print("SEARCH_API_KEY must be set (see .env.example)", file=sys.stderr)
        return 2
    if any(m != "lexical" for m in args.modes) and not (settings.embedding_deployment and settings.openai_api_key):
        print("vector/hybrid modes need EMBEDDING_DEPLOYMENT and OPENAI_API_KEY", file=sys.stderr)
        return 2

    index_name = args.index or settings.hybrid_index_name
    search_client = SearchClient(endpoint=settings.search_endpoint, index_name=index_name,
                                 credential=AzureKeyCredential(settings.search_api_key))
    embedder = None
    if settings.embedding_deployment and settings.openai_api_key:
        embedder = Embedder(OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key),
                            settings.embedding_deployment, settings.embedding_dimensions)
    retriever = WineRetriever(search_client, embedder, top_k=args.k, vector_k=settings.vector_k)

    queries = load_queries(args.queries)
    labels = load_labels(args.labels)
    print(f"Index '{index_name}', modes: {', '.join(args.modes)}")
    report = evaluate(retriever, queries, labels, args.modes, args.k, args.repeats, warmup=not args.no_warmup)
    print(format_report(report, queries))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(report, index=index_name), indent=2, ensure_ascii=False),
                               encoding="utf-8")
        print(f"\nFull results: {args.output}")
    if args.export_pool:
        count = export_pool(report, queries, labels, args.export_pool)
        print(f"Wrote {count} unlabelled (query, wine) pairs to {args.export_pool}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
