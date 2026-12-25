"""The check of the base years that `scripts/series_prices.py` reads from served values."""

from __future__ import annotations

import pytest

from scripts import series_prices
from scripts.series_prices import renamed, unproven

_KEN, _IND = "country/KEN", "country/IND"
_DOLLARS, _LOCAL = ("Accounts", "USD"), ("Accounts", "local")
_PAIRS = [(_DOLLARS, "one_KD", "one_CD"), (_DOLLARS, "two_KD", "two_CD")]
_DECLARED = {_DOLLARS: 2015}


def _served(base: dict[tuple[str, str], str]) -> dict[tuple[str, str], dict[str, float]]:
    """Values of each variable of `base` and of its pair, equal in the year it gives alone."""
    years = ("2015", "2016", "2017")
    values = {}
    for (name, place), equal in base.items():
        values[f"{name}_KD", place] = dict.fromkeys(years, 100.0)
        values[f"{name}_CD", place] = {year: 100.0 if year == equal else 50.0 for year in years}
    return values


def test_series_that_equal_their_pair_in_one_year_have_one_base_year():
    values = _served({(name, at): "2015" for name in ("one", "two") for at in (_KEN, _IND)})

    assert unproven(_PAIRS, values, declared=_DECLARED) == []


def test_a_series_with_another_base_year_is_named():
    values = _served({(name, at): "2015" for name in ("one", "two") for at in (_KEN, _IND)})
    values |= _served({("two", _IND): "2016"})

    [problem] = unproven(_PAIRS, values, declared=_DECLARED)
    assert f"two_KD at {_IND}" in problem


@pytest.mark.parametrize("declared", [{_DOLLARS: 2010}, {}], ids=["another", "none"])
def test_a_collection_that_declares_another_year_than_it_is_served_at_is_named(declared):
    values = _served({(name, at): "2015" for name in ("one", "two") for at in (_KEN, _IND)})

    [problem] = unproven(_PAIRS, values, declared=declared)
    assert "2015" in problem


@pytest.mark.parametrize("gone", ["two_KD", "two_CD"])
def test_a_pair_with_no_values_is_named(gone):
    values = _served({(name, at): "2015" for name in ("one", "two") for at in (_KEN, _IND)})
    del values[gone, _KEN]

    [problem] = unproven(_PAIRS, values, declared=_DECLARED)
    assert f"{gone} at {_KEN}" in problem


def test_local_currency_has_a_base_year_for_each_place():
    pairs = [(_LOCAL, *each) for _, *each in _PAIRS]
    of_place = {_KEN: "2016", _IND: "2017"}
    base = {(name, at): year for name in ("one", "two") for at, year in of_place.items()}

    assert unproven(pairs, _served(base), declared={}) == []
    assert unproven(_PAIRS, _served(base), declared=_DECLARED)


def test_a_graph_that_answers_nothing_fails_the_check(monkeypatch):
    monkeypatch.setattr(series_prices, "_values", lambda _series: {})
    monkeypatch.setattr(series_prices, "_graph_names", lambda _series: {})

    with pytest.raises(SystemExit, match=r"(?s)NA_COD.*NY_GDP_MKTP_KD: listed as misnamed"):
        series_prices.check()


def test_a_series_that_the_graph_names_anew_is_no_longer_misnamed():
    misnamed = {"one_KD": "One (constant 2010 US$)", "two_KD": "Two (constant 2010 US$)"}

    assert renamed(misnamed, misnamed) == []
    [problem] = renamed(misnamed, {**misnamed, "two_KD": "Two (constant 2015 US$)"})
    assert "two_KD" in problem and "2015" in problem
    [problem] = renamed(misnamed, {"one_KD": misnamed["one_KD"]})
    assert "two_KD" in problem
