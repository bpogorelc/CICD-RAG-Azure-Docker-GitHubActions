import pytest
from pydantic import ValidationError

from wine_rag.filters import WineFilters


def test_no_filters_produce_no_odata():
    assert WineFilters().to_odata() is None
    assert WineFilters().is_empty()


def test_min_rating_is_a_numeric_comparison():
    odata = WineFilters(min_rating=94).to_odata()
    assert odata == "rating ge 94"
    assert "'" not in odata


def test_fractional_rating_keeps_precision():
    assert WineFilters(min_rating=93.5).to_odata() == "rating ge 93.5"


@pytest.mark.parametrize("value", [-1, 100.5, "high", float("nan"), float("inf")])
def test_invalid_ratings_are_rejected(value):
    with pytest.raises(ValidationError):
        WineFilters(min_rating=value)


def test_grape_is_canonicalised_and_matched_on_tags():
    filters = WineFilters(grape="shiraz")
    assert filters.grape == "Syrah"
    assert filters.to_odata() == "grape_tags/any(g: g eq 'syrah')"


def test_unknown_grape_is_rejected():
    with pytest.raises(ValidationError, match="unknown grape"):
        WineFilters(grape="Banana")


def test_region_matches_any_component_case_and_accent_insensitive():
    assert WineFilters(region="Côtes du Rhône").to_odata() == "region_tags/any(r: r eq 'cotes du rhone')"


def test_quotes_are_escaped_not_injected():
    odata = WineFilters(region="Cote d'Or").to_odata()
    assert odata == "region_tags/any(r: r eq 'cote d''or')"


def test_injection_attempt_stays_inside_one_string_literal():
    odata = WineFilters(region="Napa') or true or ('").to_odata()
    assert odata == "region_tags/any(r: r eq 'napa'') or true or (''')"
    # Stripping the escaped quotes leaves exactly one literal: nothing leaked out.
    assert odata.replace("''", "").count("'") == 2


@pytest.mark.parametrize("region", ["x; drop", "a/b", "napa\nvalley", "<script>", "R&D", "a" * 101])
def test_unsafe_region_characters_are_rejected(region):
    with pytest.raises(ValidationError):
        WineFilters(region=region)


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        WineFilters(max_price=50)


def test_combined_filters_are_anded():
    odata = WineFilters(min_rating=95, grape="Cabernet Sauvignon", region="Napa Valley").to_odata()
    assert odata == ("rating ge 95 and grape_tags/any(g: g eq 'cabernet sauvignon') "
                     "and region_tags/any(r: r eq 'napa valley')")
