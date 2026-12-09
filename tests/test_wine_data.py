import csv
from pathlib import Path

import pytest

from wine_rag.grapes import canonical_grape, derive_grapes
from wine_rag.wine_data import build_embedding_text, iter_wines, record_from_row, to_search_document

REPO_ROOT = Path(__file__).resolve().parent.parent


def row(**values):
    base = {"": "42", "name": "", "grape": "", "region": "", "variety": "Red Wine", "rating": "90.0", "notes": ""}
    base.update(values)
    return base


@pytest.mark.parametrize("name, expected", [
    ("Caymus Cabernet Sauvignon 2016", ["Cabernet Sauvignon"]),
    ("Cloudy Bay Sauvignon Blanc 2019", ["Sauvignon Blanc"]),
    ("Chinon Cabernet Franc 2015", ["Cabernet Franc"]),
    ("Henschke Hill of Grace Shiraz 2012", ["Syrah"]),
    ("Santa Margherita Pinot Grigio 2018", ["Pinot Gris"]),
    ("Silver Oak Alexander Valley Cabernet 2014", ["Cabernet Sauvignon"]),
    ("Turley Petite Syrah 2015", ["Petite Sirah"]),
])
def test_grapes_from_name(name, expected):
    grapes, source = derive_grapes(name, "", "", "Red Wine")
    assert (grapes, source) == (expected, "name")


def test_grapes_from_blend_notes():
    grapes, source = derive_grapes("Chateau Pavie 2018", "Blend: 60% Merlot, 30% Cabernet Franc, 10% Cabernet Sauvignon",
                                   "St. Emilion, Bordeaux, France", "Red Wine")
    assert grapes == ["Merlot", "Cabernet Franc", "Cabernet Sauvignon"]
    assert source == "notes_blend"


@pytest.mark.parametrize("name, region, variety, expected", [
    ("Gaja Barbaresco 2005", "Barbaresco, Piedmont, Italy", "Red Wine", "Nebbiolo"),
    ("La Gerla Brunello di Montalcino 2011", "Montalcino, Tuscany, Italy", "Red Wine", "Sangiovese"),
    ("Vino Nobile di Montepulciano 2015", "Tuscany, Italy", "Red Wine", "Sangiovese"),
    ("Faiveley Gevrey-Chambertin 2014", "Cote de Nuits, Cote d'Or, Burgundy, France", "Red Wine", "Pinot Noir"),
    ("Faiveley Meursault 2014", "Cote de Beaune, Cote d'Or, Burgundy, France", "White Wine", "Chardonnay"),
    ("Jadot Morgon 2015", "Beaujolais, Burgundy, France", "Red Wine", "Gamay"),
])
def test_grapes_from_appellation_rules(name, region, variety, expected):
    assert derive_grapes(name, "", region, variety) == ([expected], "appellation_rule")


def test_unknown_blend_stays_unknown():
    assert derive_grapes("Chateau Lafite Rothschild 1983", "", "Pauillac, Bordeaux, France", "Red Wine") == ([], "unknown")


def test_csv_grape_column_wins_when_present():
    assert derive_grapes("Some Red 2015", "", "", "Red Wine", csv_grape="Shiraz") == (["Syrah"], "csv")


def test_canonical_grape_handles_case_accents_and_synonyms():
    assert canonical_grape("GRÜNER VELTLINER") == "Gruner Veltliner"
    assert canonical_grape("garnacha") == "Grenache"
    assert canonical_grape("not a grape") is None


def test_record_uses_csv_row_number_as_stable_id_and_region_tags():
    wine = record_from_row(row(name="Balletto Pinot Noir 2016", region="Russian River, Sonoma County, California"))
    assert wine.id == "42"
    assert wine.region_tags == ["russian river", "sonoma county", "california",
                                "russian river, sonoma county, california"]


def test_embedding_text_contains_name_grape_region_and_notes():
    wine = record_from_row(row(name="Caymus Cabernet Sauvignon 2016", region="Napa Valley, California",
                               notes="Dark fruit and cocoa."))
    assert build_embedding_text(wine) == (
        "Wine: Caymus Cabernet Sauvignon 2016\nGrape: Cabernet Sauvignon\n"
        "Region: Napa Valley, California\nTasting notes: Dark fruit and cocoa."
    )


def test_search_document_keeps_legacy_fields_and_adds_tags_and_vector():
    wine = record_from_row(row(name="Caymus Cabernet Sauvignon 2016", region="Napa Valley, California", rating="94.0"))
    doc = to_search_document(wine, [0.1, 0.2])
    for legacy in ["id", "name", "grape", "region", "variety", "rating", "notes", "content"]:
        assert legacy in doc
    assert doc["rating"] == 94.0
    assert doc["grape_tags"] == ["cabernet sauvignon"]
    assert "napa valley" in doc["region_tags"]
    assert doc["content_vector"] == [0.1, 0.2]
    assert doc["content"].startswith("name: Caymus Cabernet Sauvignon 2016\ngrape: Cabernet Sauvignon\n")


def test_real_csv_ids_are_unique_and_limit_is_deterministic():
    csv_path = REPO_ROOT / "wine-ratings.csv"
    first = [w.id for w in iter_wines(csv_path, limit=1000)]
    assert len(first) == len(set(first)) == 1000
    assert first == [w.id for w in iter_wines(csv_path, limit=1000)]
    with open(csv_path, encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == ["", "name", "grape", "region", "variety", "rating", "notes"]
