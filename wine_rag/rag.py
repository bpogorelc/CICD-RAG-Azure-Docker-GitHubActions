"""Answer generation over retrieved wines, with citable source IDs."""

import re
from dataclasses import dataclass
from typing import List, Optional

from openai import OpenAI

from .filters import WineFilters
from .retrieval import RetrievalResult, WineHit, WineRetriever

MAX_NOTES_CHARS = 600

SYSTEM_PROMPT = (
    "You are a knowledgeable wine sommelier assistant. Recommend wines using only the "
    "wines listed in the retrieved context. Each wine starts with an ID such as [wine:123]; "
    "cite the ID of every wine you mention, in that exact format. Respect any constraints "
    "in the user's request (rating, grape, region) and say so if none of the retrieved "
    "wines satisfies them. Grape values marked 'derived' were inferred from the wine name "
    "or notes. Do not invent wines, ratings or tasting notes."
)

_CITATION = re.compile(r"\[wine:([A-Za-z0-9_\-=]+)\]")


@dataclass
class RagAnswer:
    response: str
    retrieval: RetrievalResult
    cited_ids: List[str]

    @property
    def sources(self) -> List[WineHit]:
        return self.retrieval.hits


def _format_rating(rating: Optional[float]) -> str:
    if rating is None:
        return "unknown"
    return f"{rating:g}"


def build_context(hits: List[WineHit], filters: Optional[WineFilters] = None) -> str:
    lines = [f"Retrieved wines ({len(hits)}), best match first."]
    if filters and not filters.is_empty():
        lines.append(f"All of them satisfy: {filters.describe()}.")
    for hit in hits:
        notes = hit.notes if len(hit.notes) <= MAX_NOTES_CHARS else hit.notes[:MAX_NOTES_CHARS].rstrip() + "..."
        lines.append("")
        lines.append(f"[wine:{hit.id}]")
        lines.append(f"name: {hit.name}")
        lines.append(f"grape: {hit.grape + ' (derived)' if hit.grape else 'unknown'}")
        lines.append(f"region: {hit.region or 'unknown'}")
        lines.append(f"type: {hit.variety or 'unknown'}")
        lines.append(f"rating: {_format_rating(hit.rating)}")
        lines.append(f"tasting_notes: {notes or 'none'}")
    return "\n".join(lines)


def no_results_message(filters: Optional[WineFilters]) -> str:
    if filters and not filters.is_empty():
        message = (
            f"No wines in the index match all of your constraints ({filters.describe()}), "
            "so I can't recommend one without breaking them. Try relaxing a constraint, "
            "for example a lower minimum rating or a broader region."
        )
        if filters.grape:
            message += (
                " Note: grape values are derived from wine names and blend notes, so some "
                "wines of that grape may not be tagged with it."
            )
        return message
    return "No wines in the index matched your question. Try different wording, a grape or a region."


def extract_cited_ids(answer: str, hits: List[WineHit]) -> List[str]:
    """IDs cited in the answer that were really retrieved, in citation order."""
    retrieved = {hit.id for hit in hits}
    cited: List[str] = []
    for wine_id in _CITATION.findall(answer or ""):
        if wine_id in retrieved and wine_id not in cited:
            cited.append(wine_id)
    return cited


def answer_question(openai_client: OpenAI, chat_deployment: str, retriever: WineRetriever,
                    message: str, mode: str, filters: Optional[WineFilters] = None) -> RagAnswer:
    retrieval = retriever.retrieve(message, mode, filters)
    if not retrieval.hits:
        # Deterministic answer: nothing to ground a recommendation on.
        return RagAnswer(response=no_results_message(filters), retrieval=retrieval, cited_ids=[])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": build_context(retrieval.hits, filters)},
        {"role": "user", "content": message},
    ]
    # GPT-5 family (reasoning) models: no temperature/top_p/penalties, and the
    # output limit is max_completion_tokens, which also covers reasoning tokens.
    completion = openai_client.chat.completions.create(
        model=chat_deployment,
        messages=messages,
        max_completion_tokens=4096,
        reasoning_effort="low",
    )
    text = completion.choices[0].message.content or ""
    return RagAnswer(response=text, retrieval=retrieval, cited_ids=extract_cited_ids(text, retrieval.hits))
