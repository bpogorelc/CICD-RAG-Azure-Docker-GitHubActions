"""Load wine-ratings.csv and turn rows into Azure AI Search documents."""

import csv
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from . import index_schema as f
from .grapes import derive_grapes
from .text import normalize_tag

# Bump when build_embedding_text() changes so that old and new vectors are
# never mixed in one index (checked by the ingestion script).
EMBEDDING_TEXT_VERSION = "v1"


@dataclass(frozen=True)
class WineRecord:
    id: str
    name: str
    grape: str
    region: str
    variety: str
    rating: Optional[float]
    notes: str
    grapes: List[str] = field(default_factory=list)
    grape_source: str = "unknown"

    @property
    def region_tags(self) -> List[str]:
        """Every comma-separated region component plus the full region string.

        "Russian River, Sonoma County, California" can then be filtered as
        "Sonoma County", "California" or the full value.
        """
        parts = [normalize_tag(p) for p in self.region.split(",") if p.strip()]
        full = normalize_tag(self.region)
        if full and full not in parts:
            parts.append(full)
        return parts


def _parse_rating(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def record_from_row(row: Dict[str, str]) -> WineRecord:
    """Convert one CSV row. The unnamed first column is the stable wine ID."""
    wine_id = (row.get("") or row.get("id") or "").strip()
    if not wine_id:
        raise ValueError(f"CSV row has no ID column: {row!r}")
    name = (row.get("name") or "").strip()
    region = (row.get("region") or "").strip()
    variety = (row.get("variety") or "").strip()
    notes = (row.get("notes") or "").strip()
    csv_grape = (row.get("grape") or "").strip()
    grapes, source = derive_grapes(name, notes, region, variety, csv_grape)
    return WineRecord(
        id=wine_id,
        name=name,
        grape=", ".join(grapes),
        region=region,
        variety=variety,
        rating=_parse_rating(row.get("rating", "")),
        notes=notes,
        grapes=grapes,
        grape_source=source,
    )


def iter_wines(csv_path: Path, limit: Optional[int] = None, offset: int = 0) -> Iterator[WineRecord]:
    """Yield wines in CSV order, so --limit N always selects the same N wines."""
    with open(csv_path, encoding="utf-8", newline="") as handle:
        rows = islice(csv.DictReader(handle), offset, None if limit is None else offset + limit)
        for row in rows:
            yield record_from_row(row)


def build_embedding_text(wine: WineRecord) -> str:
    """The single text representation that is embedded for every document."""
    return "\n".join([
        f"Wine: {wine.name}",
        f"Grape: {wine.grape or 'unknown'}",
        f"Region: {wine.region or 'unknown'}",
        f"Tasting notes: {wine.notes or 'none'}",
    ])


def build_content(wine: WineRecord) -> str:
    """Searchable full-text field in the same "key: value" layout as the
    original notebook index, so lexical behaviour stays comparable."""
    rating = "" if wine.rating is None else wine.rating
    return (
        f"name: {wine.name}\ngrape: {wine.grape}\nregion: {wine.region}\n"
        f"variety: {wine.variety}\nrating: {rating}\nnotes: {wine.notes}"
    )


def to_search_document(wine: WineRecord, vector: Optional[List[float]] = None) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        f.ID: wine.id,
        f.NAME: wine.name,
        f.GRAPE: wine.grape,
        f.REGION: wine.region,
        f.VARIETY: wine.variety,
        f.RATING: wine.rating,
        f.NOTES: wine.notes,
        f.CONTENT: build_content(wine),
        f.GRAPE_TAGS: [normalize_tag(g) for g in wine.grapes],
        f.REGION_TAGS: wine.region_tags,
        f.GRAPE_SOURCE: wine.grape_source,
    }
    if vector is not None:
        doc[f.CONTENT_VECTOR] = vector
    return doc
