"""Grape derivation for wine-ratings.csv.

The CSV has a ``grape`` column, but it is empty for every row, and ``variety``
holds the wine type ("Red Wine", "White Wine", ...) rather than the grape.
To support grape filters, grapes are derived from, in order of preference:

1. the CSV ``grape`` column, if a future version of the dataset fills it in;
2. grape names in the wine name ("Caymus Cabernet Sauvignon 2016");
3. ``Blend: 90% Merlot, 10% Cabernet Franc`` statements in the notes;
4. a short list of appellations that are (near-)single-variety by regulation
   (Barolo -> Nebbiolo, Brunello di Montalcino -> Sangiovese, ...).

This is a heuristic. Wines that match none of these keep an empty grape list
and are therefore excluded by a grape filter.
"""

import re
from typing import Dict, List, Optional, Tuple

from .text import normalize_tag

CANONICAL_GRAPES = [
    "Aglianico", "Albarino", "Arneis", "Barbera", "Blaufrankisch", "Cabernet Franc",
    "Cabernet Sauvignon", "Carignan", "Carmenere", "Chardonnay", "Chenin Blanc",
    "Cinsault", "Corvina", "Cortese", "Dolcetto", "Falanghina", "Fiano", "Friulano",
    "Furmint", "Gamay", "Gewurztraminer", "Glera", "Godello", "Grenache",
    "Grenache Blanc", "Gruner Veltliner", "Lagrein", "Malbec", "Marsanne",
    "Mencia", "Merlot", "Montepulciano", "Mourvedre", "Muscat", "Nebbiolo",
    "Nero d'Avola", "Petit Verdot", "Petite Sirah", "Pinot Blanc", "Pinot Gris",
    "Pinot Meunier", "Pinot Noir", "Pinotage", "Primitivo", "Riesling",
    "Roussanne", "Sagrantino", "Sangiovese", "Sauvignon Blanc", "Semillon",
    "Syrah", "Tannat", "Tempranillo", "Torrontes", "Touriga Nacional",
    "Trebbiano", "Verdejo", "Vermentino", "Viognier", "Zinfandel", "Zweigelt",
]

# Alternative spellings and synonyms -> canonical name. Keys are matched after
# normalize_tag(), so accents and case do not matter.
GRAPE_ALIASES: Dict[str, str] = {
    "shiraz": "Syrah",
    "petite syrah": "Petite Sirah",
    "durif": "Petite Sirah",
    "garnacha": "Grenache",
    "garnacha blanca": "Grenache Blanc",
    "monastrell": "Mourvedre",
    "mataro": "Mourvedre",
    "pinot grigio": "Pinot Gris",
    "moscato": "Muscat",
    "fume blanc": "Sauvignon Blanc",
    "tinto fino": "Tempranillo",
    "tinta de toro": "Tempranillo",
    "montepulciano d'abruzzo": "Montepulciano",
    # Californian labels often write just "Cabernet" for Cabernet Sauvignon.
    # Longer names ("Cabernet Franc") are matched first, see _NAME_PATTERN.
    "cabernet": "Cabernet Sauvignon",
}

_CANONICAL_BY_TAG = {normalize_tag(g): g for g in CANONICAL_GRAPES}

# Plain "Montepulciano" is left out on purpose: "Vino Nobile di Montepulciano"
# is a Sangiovese wine named after the town (see _APPELLATION_RULES).
_NAME_TERMS = {
    tag: grape for tag, grape in _CANONICAL_BY_TAG.items() if tag != "montepulciano"
}
_NAME_TERMS.update(GRAPE_ALIASES)
_NAME_PATTERN = re.compile(
    r"(?<![\w'])(" + "|".join(re.escape(t) for t in sorted(_NAME_TERMS, key=len, reverse=True)) + r")(?![\w'])"
)
_BLEND_PATTERN = re.compile(r"blend:\s*([^.\n]+)")

# (keywords in normalised name or region, required wine type or None, grape)
_APPELLATION_RULES: List[Tuple[Tuple[str, ...], Optional[str], str]] = [
    (("brunello di montalcino", "rosso di montalcino", "chianti", "vino nobile di montepulciano",
      "rosso di montepulciano", "morellino di scansano"), None, "Sangiovese"),
    (("barolo", "barbaresco", "gattinara"), None, "Nebbiolo"),
    (("amarone", "valpolicella"), None, "Corvina"),
    (("beaujolais",), None, "Gamay"),
    (("chablis",), None, "Chardonnay"),
    (("cote rotie", "cornas", "hermitage"), "red wine", "Syrah"),
    (("condrieu",), None, "Viognier"),
    (("sancerre", "pouilly-fume"), "white wine", "Sauvignon Blanc"),
    (("vouvray",), None, "Chenin Blanc"),
    (("prosecco",), None, "Glera"),
    (("blanc de blancs",), None, "Chardonnay"),
    (("burgundy", "bourgogne"), "red wine", "Pinot Noir"),
    (("burgundy", "bourgogne"), "white wine", "Chardonnay"),
]


def canonical_grape(value: str) -> Optional[str]:
    """Return the canonical grape name for user input, or None if unknown."""
    tag = normalize_tag(value)
    return GRAPE_ALIASES.get(tag) or _CANONICAL_BY_TAG.get(tag)


def _dedupe(grapes: List[str]) -> List[str]:
    seen: List[str] = []
    for grape in grapes:
        if grape not in seen:
            seen.append(grape)
    return seen


def _grapes_in(text: str) -> List[str]:
    return _dedupe([_NAME_TERMS[m.group(1)] for m in _NAME_PATTERN.finditer(normalize_tag(text))])


def derive_grapes(name: str, notes: str, region: str, variety: str, csv_grape: str = "") -> Tuple[List[str], str]:
    """Return (grapes, source), where source says which rule produced them."""
    if csv_grape.strip():
        parts = [canonical_grape(p) or p.strip() for p in re.split(r"[,/]", csv_grape) if p.strip()]
        return _dedupe(parts), "csv"

    from_name = _grapes_in(name)
    if from_name:
        return from_name, "name"

    blend_grapes: List[str] = []
    for match in _BLEND_PATTERN.finditer(normalize_tag(notes)):
        blend_grapes.extend(_grapes_in(match.group(1)))
    if blend_grapes:
        return _dedupe(blend_grapes), "notes_blend"

    # Rules are ordered: Beaujolais (Gamay) is checked before the generic
    # Burgundy rules because the dataset files some Beaujolais under Burgundy.
    haystack = f"{normalize_tag(name)} | {normalize_tag(region)}"
    wine_type = normalize_tag(variety)
    for keywords, required_type, grape in _APPELLATION_RULES:
        if required_type and required_type != wine_type:
            continue
        if any(k in haystack for k in keywords):
            return [grape], "appellation_rule"

    return [], "unknown"
