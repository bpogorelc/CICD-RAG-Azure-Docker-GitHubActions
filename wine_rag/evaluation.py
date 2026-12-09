"""Retrieval evaluation helpers: queries, manual relevance labels, nDCG@k."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .filters import WineFilters

LABEL_FIELDS = ["query_id", "wine_id", "relevance", "labeler", "comment"]
MAX_RELEVANCE = 3


@dataclass(frozen=True)
class EvalQuery:
    id: str
    query: str
    filters: Optional[WineFilters]
    intent: str = ""


def load_queries(path: Path) -> List[EvalQuery]:
    queries: List[EvalQuery] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            data = json.loads(line)
            filters = WineFilters(**data["filters"]) if data.get("filters") else None
            queries.append(EvalQuery(id=data["id"], query=data["query"], filters=filters,
                                     intent=data.get("intent", "")))
    ids = [q.id for q in queries]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate query ids in {path}")
    return queries


def load_labels(path: Path) -> Dict[str, Dict[str, int]]:
    """{query_id: {wine_id: relevance}} from a CSV of manual judgements.

    Rows with an empty relevance are ignored, so an exported labelling pool can
    be filled in gradually.
    """
    labels: Dict[str, Dict[str, int]] = {}
    if not path.exists():
        return labels
    with open(path, encoding="utf-8", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), 2):
            raw = (row.get("relevance") or "").strip()
            if not raw:
                continue
            try:
                relevance = int(raw)
            except ValueError as exc:
                raise ValueError(f"{path}:{row_number}: relevance must be an integer 0-{MAX_RELEVANCE}") from exc
            if not 0 <= relevance <= MAX_RELEVANCE:
                raise ValueError(f"{path}:{row_number}: relevance must be between 0 and {MAX_RELEVANCE}")
            labels.setdefault(row["query_id"].strip(), {})[row["wine_id"].strip()] = relevance
    return labels


def _dcg(relevances: Sequence[int]) -> float:
    return sum((2 ** rel - 1) / math.log2(rank + 2) for rank, rel in enumerate(relevances))


def ndcg_at_k(ranked_ids: Sequence[str], judgements: Dict[str, int], k: int = 10) -> Optional[float]:
    """nDCG@k with gain 2^rel - 1. Unjudged results count as not relevant.

    Returns None when the query has no relevant (rel > 0) judgement, because
    nDCG is undefined there.
    """
    ideal = sorted((r for r in judgements.values() if r > 0), reverse=True)[:k]
    if not ideal:
        return None
    gains = [judgements.get(wine_id, 0) for wine_id in ranked_ids[:k]]
    return _dcg(gains) / _dcg(ideal)


def judged_fraction(ranked_ids: Sequence[str], judgements: Dict[str, int], k: int = 10) -> float:
    top = list(ranked_ids[:k])
    if not top:
        return 0.0
    return sum(1 for wine_id in top if wine_id in judgements) / len(top)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; values must not be empty."""
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]
