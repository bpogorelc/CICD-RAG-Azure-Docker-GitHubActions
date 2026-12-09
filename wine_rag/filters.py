"""Validated request filters and their Azure AI Search OData translation."""

import re
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import index_schema as f
from .grapes import canonical_grape
from .text import normalize_tag

# Letters (any script), digits, spaces and the punctuation that occurs in the
# dataset's region names, e.g. "St. Emilion", "Cote d'Or", "Pays d’Oc",
# "San Antonio Valley (Chile)". Quotes are escaped by _odata_string().
_SAFE_TEXT = re.compile(r"^[\w .,'’()-]+$")


def _odata_string(value: str) -> str:
    """Quote a string literal for OData: single quotes are doubled."""
    return "'" + value.replace("'", "''") + "'"


class WineFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_rating: Optional[float] = Field(
        default=None, ge=0, le=100, allow_inf_nan=False,
        description="Minimum rating (inclusive). Ratings in the dataset range from 85 to 99.",
    )
    grape: Optional[str] = Field(
        default=None, min_length=2, max_length=60,
        description="Grape variety, e.g. 'Cabernet Sauvignon' or 'Shiraz' (synonyms are resolved).",
    )
    region: Optional[str] = Field(
        default=None, min_length=2, max_length=100,
        description="Any part of the region, e.g. 'Napa Valley', 'Burgundy' or 'Italy'.",
    )

    @field_validator("grape")
    @classmethod
    def _known_grape(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not _SAFE_TEXT.match(value):
            raise ValueError("grape contains unsupported characters")
        grape = canonical_grape(value)
        if grape is None:
            raise ValueError(f"unknown grape '{value}'")
        return grape

    @field_validator("region")
    @classmethod
    def _safe_region(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        if not _SAFE_TEXT.match(value):
            raise ValueError("region contains unsupported characters")
        return value

    def is_empty(self) -> bool:
        return self.min_rating is None and self.grape is None and self.region is None

    def to_odata(self) -> Optional[str]:
        clauses: List[str] = []
        if self.min_rating is not None:
            # A numeric comparison on the Edm.Double field, never a string match.
            clauses.append(f"{f.RATING} ge {self.min_rating:g}")
        if self.grape is not None:
            clauses.append(f"{f.GRAPE_TAGS}/any(g: g eq {_odata_string(normalize_tag(self.grape))})")
        if self.region is not None:
            clauses.append(f"{f.REGION_TAGS}/any(r: r eq {_odata_string(normalize_tag(self.region))})")
        return " and ".join(clauses) or None

    def describe(self) -> str:
        parts: List[str] = []
        if self.min_rating is not None:
            parts.append(f"rating of at least {self.min_rating:g}")
        if self.grape is not None:
            parts.append(f"grape {self.grape}")
        if self.region is not None:
            parts.append(f"region '{self.region}'")
        return ", ".join(parts)
