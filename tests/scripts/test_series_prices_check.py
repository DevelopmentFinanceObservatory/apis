"""The check of the base years that `scripts/series_prices.py` reads from served values."""

from __future__ import annotations

import tomllib

import httpx
import pytest

from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import packaged_series_prices
from scripts import series_prices
from scripts.series_prices import (
    corrected,
    local_base_years,
    misstated,
    places_apart,
    renamed,
    shared_currencies,
    unproven,
)

_PLACES = tuple(f"country/{each}" for each in ("GHA", "IND", "KEN"))
_KEN = "country/KEN"
_DOLLARS, _LOCAL = ("Accounts", "USD"), ("Accounts", "local")
_NAMES = ("one", "two", "three", "four", "five", "six")
_PAIRS = [(_DOLLARS, f"{name}_KD", f"{name}_CD") for name in _NAMES]
_IN_LOCAL = [(_LOCAL, *each) for _, *each in _PAIRS]
_DECLARED = {_DOLLARS: 2015}


def _served(
    base: dict[tuple[str, str], str], *, ratio: float = 2.0
) -> dict[tuple[str, str], dict[str, float]]:
    """Values of each variable of `base` and of its pair, equal in the year it gives alone, and at
    `ratio` to each other in the others."""
    years = ("2015", "2016", "2017")
    values = {}
    for (name, place), equal in base.items():
        values[f"{name}_KD", place] = dict.fromkeys(years, 100.0 * ratio)
        values[f"{name}_CD", place] = {
            year: 100.0 * ratio if year == equal else 100.0 for year in years
        }
    return values


def _all_at(year: str) -> dict[tuple[str, str], str]:
    return {(name, place): year for name in _NAMES for place in _PLACES}


def _problems(pairs, values, *, declared=_DECLARED, listed=None):
    return unproven(pairs, values, declared=declared, listed={"Accounts": listed or {}})


def test_series_that_equal_their_pair_in_one_year_have_one_base_year():
    assert _problems(_PAIRS, _served(_all_at("2015"))) == []


def test_a_series_with_another_base_year_at_most_places_is_named():
    moved = {("two", place): "2016" for place in _PLACES[:2]}

    [problem] = _problems(_PAIRS, _served(_all_at("2015") | moved))
    assert "two_KD" in problem and "2 of 3" in problem


@pytest.mark.parametrize("declared", [{_DOLLARS: 2017}, {}], ids=["another", "none"])
def test_a_collection_that_declares_another_year_than_it_is_served_at_fails(declared):
    assert _problems(_PAIRS, _served(_all_at("2015")), declared=declared)


@pytest.mark.parametrize("gone", ["two_KD", "two_CD"])
def test_a_pair_with_no_values_is_named(gone):
    values = {key: held for key, held in _served(_all_at("2015")).items() if key[0] != gone}

    [problem] = _problems(_PAIRS, values)
    assert "two_KD" in problem


def test_local_currency_has_a_base_year_for_each_place():
    years = dict(zip(_PLACES, ("2015", "2016", "2017"), strict=True))
    values = _served({(name, place): years[place] for name in _NAMES for place in _PLACES})

    assert places_apart(_IN_LOCAL, values) == {"Accounts": {}}
    assert _problems(_IN_LOCAL, values, declared={}) == []
    assert _problems(_PAIRS, values)


def _with_no_value_in_the_base_year(count: int) -> dict[tuple[str, str], dict[str, float]]:
    """The values without those of 2015 of `count` series of Kenya."""
    values = _served(_all_at("2015"))
    for name in _NAMES[:count]:
        del values[f"{name}_KD", _KEN]["2015"]
    return values


def _in_no_year(count: int, *, ratio: float) -> dict[tuple[str, str], dict[str, float]]:
    """The values with `count` series of Kenya that equal their pair in no year."""
    return _served(_all_at("2015")) | _served(
        {(name, _KEN): "" for name in _NAMES[:count]}, ratio=ratio
    )


@pytest.mark.parametrize(
    ("values", "found"),
    [
        pytest.param(
            _served(_all_at("2015") | {(name, _KEN): "2016" for name in _NAMES[:2]}),
            "differ",
            id="two-series-at-another-year",
        ),
        pytest.param(
            _served(_all_at("2015") | {("one", _KEN): "2016"}), None, id="one-at-another-year"
        ),
        pytest.param(_in_no_year(6, ratio=2.0), "not_checked", id="no-year"),
        pytest.param(_in_no_year(3, ratio=1.02), "differ", id="three-far"),
        pytest.param(_in_no_year(2, ratio=1.02), None, id="two-far"),
        pytest.param(_in_no_year(3, ratio=1.005), None, id="three-near"),
        pytest.param(_with_no_value_in_the_base_year(3), "not_checked", id="three-of-six-lack-it"),
        pytest.param(_with_no_value_in_the_base_year(2), None, id="two-of-six-lack-it"),
    ],
)
def test_a_place_whose_series_share_no_base_year_is_listed_and_fails_the_check_until_it_is(
    values, found
):
    listed = places_apart(_IN_LOCAL, values)["Accounts"]

    assert {place: each.base_years for place, each in listed.items()} == (
        {_KEN: found} if found else {}
    )
    assert len(_problems(_IN_LOCAL, values, declared={})) == bool(found)
    # An entry that the values do not bear out fails too, and so does one for the other cause.
    for stated in ("differ", "not_checked"):
        problems = _problems(_IN_LOCAL, values, declared={}, listed={_KEN: stated})
        assert len(problems) == (stated != found)


def test_a_place_in_dollars_that_lacks_values_in_the_base_year_keeps_the_year_declared():
    assert _problems(_PAIRS, _with_no_value_in_the_base_year(6)) == []


@pytest.mark.parametrize(
    ("values", "name", "series"),
    [
        (_in_no_year(3, ratio=1.02), "without_constant_dollars", ["one_in_dollars"]),
        (_with_no_value_in_the_base_year(3), "checked", ["five_KD", "four_KD", "six_KD"]),
        (_in_no_year(6, ratio=2.0), "checked", []),
    ],
    ids=["differ", "not-checked", "none-checked"],
)
def test_the_file_states_why_a_place_is_listed_and_which_series_it_is_about(values, name, series):
    dollars = {"one_KD": "one_in_dollars", "two_KD": "two_in_dollars", "gone_KD": "gone_in_dollars"}
    values = {**values, ("two_in_dollars", _KEN): {"2015": 1.0}}
    found = series_prices._stated(_IN_LOCAL, values, dollars=dollars)

    written = tomllib.loads("\n".join(local_base_years(found)))["local_base_years"]

    assert written == found
    stated = written["Accounts"][_KEN]
    assert stated["reason"] and stated[name] == series
    assert misstated(written, found=found) == []
    other = {"Accounts": {_KEN: {**stated, name: ["another"]}}}
    [problem] = misstated(other, found=found)
    assert _KEN in problem and name in problem


def test_a_graph_that_answers_nothing_fails_the_check(monkeypatch):
    monkeypatch.setattr(series_prices, "_values", lambda _series: {})
    monkeypatch.setattr(series_prices, "_graph_names", lambda _series: {})
    monkeypatch.setattr(series_prices, "_national_currencies", dict)
    monkeypatch.setattr(series_prices, "_published", lambda _listed: {})

    with pytest.raises(SystemExit, match=r"(?s)NA_COD.*NY_GDP_MKTP_KD: listed as misnamed"):
        series_prices.check()


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(503),
        # The World Bank answers an indicator it does not know with 200 and a message.
        httpx.Response(200, json=[{"message": [{"id": "120", "value": "Invalid value"}]}]),
    ],
    ids=["down", "message"],
)
def test_the_check_fails_where_the_world_bank_gives_no_figures(monkeypatch, answer):
    """Every other part of the check passes."""
    served = httpx.Client(transport=httpx.MockTransport(lambda _request: answer))
    monkeypatch.setattr(series_prices.httpx, "Client", lambda **_options: served)
    monkeypatch.setattr(series_prices, "_values", lambda _series: {})
    monkeypatch.setattr(series_prices, "_graph_names", lambda _series: {})
    monkeypatch.setattr(series_prices, "_national_currencies", dict)
    for name in ("unproven", "misstated", "shared_otherwise", "renamed"):
        monkeypatch.setattr(series_prices, name, lambda *_each, **_named: [])

    with pytest.raises(SystemExit, match=r"\A[^\n]*not checked[^\n]*\Z"):
        series_prices.check()


@pytest.mark.parametrize(
    ("years", "published", "named"),
    [
        (range(10_000), {"2015": 200.0, "2016": 50.0}, None),
        (frozenset({2015}), {"2015": 200.0, "2016": 100.0}, None),
        (range(10_000), {"2015": 200.0, "2016": 101.0}, "2016"),
        (frozenset({2015}), {"2015": 100.0, "2016": 200.0}, "2015"),
        (frozenset({2015}), {"2016": 200.0}, "2015"),
        (frozenset({2014}), {"2014": 200.0}, "2014"),
    ],
    ids=["wrong", "wrong-that-year", "one-right", "right", "not-published", "not-served"],
)
def test_a_figure_listed_as_wrong_that_agrees_or_cannot_be_compared_is_named(
    years, published, named
):
    one = ("one_KD", _KEN)

    problems = corrected(
        {one: years}, {one: {"2015": 100.0, "2016": 100.0}}, published={one: published}
    )

    assert [named in problem for problem in problems] == ([] if named is None else [True])


def test_the_check_compares_the_refused_and_the_cautioned_years_of_one_place(monkeypatch):
    """The refused year agrees with the publisher's figure, and the cautioned year does not."""
    listed = {"refuse": frozenset({2017}), "caution": frozenset({2018})}
    values = {("one_CD", _KEN): {"2017": 100.0, "2018": 100.0}}
    monkeypatch.setattr(series_prices, "known_wrong", lambda each: {"one_CD": {_KEN: listed[each]}})
    monkeypatch.setattr(series_prices, "_values", lambda _series: values)
    monkeypatch.setattr(
        series_prices,
        "_published",
        lambda _listed: {("one_CD", _KEN): {"2017": 100.0, "2018": 200.0}},
    )
    monkeypatch.setattr(series_prices, "_graph_names", lambda _series: {})
    monkeypatch.setattr(series_prices, "_national_currencies", dict)
    for name in ("unproven", "misstated", "shared_otherwise", "renamed"):
        monkeypatch.setattr(series_prices, name, lambda *_each, **_named: [])

    with pytest.raises(
        SystemExit, match=rf"\Aone_CD at {_KEN}: listed as wrong and right in 2017\Z"
    ):
        series_prices.check()


def test_writing_the_file_keeps_every_figure_listed_as_wrong():
    text = packaged_series_prices().read_text("utf-8")
    kept = series_prices._KNOWN_WRONG.search(text)

    assert kept
    assert tomllib.loads(kept[0]) == {"known_wrong": tomllib.loads(text)["known_wrong"]}


def test_a_series_that_the_graph_names_anew_is_no_longer_misnamed():
    misnamed = {"one_KD": "One (constant 2010 US$)", "two_KD": "Two (constant 2010 US$)"}

    assert renamed(misnamed, misnamed) == []
    [problem] = renamed(misnamed, {**misnamed, "two_KD": "Two (constant 2015 US$)"})
    assert "two_KD" in problem and "2015" in problem
    [problem] = renamed(misnamed, {"one_KD": misnamed["one_KD"]})
    assert "two_KD" in problem


def _currency_values(
    place: str, official: dict[int, float], converted: dict[int, float]
) -> dict[tuple[str, str], dict[str, float]]:
    """The served values that give `place` these exchange rates, and its output these ones."""
    local, dollars = series_prices._OUTPUT
    return {
        (series_prices._IN_USE, place): {str(year): rate for year, rate in official.items()},
        (local, place): {str(year): 10 * rate for year, rate in converted.items()},
        (dollars, place): {str(year): 10.0 for year in converted},
    }


@pytest.mark.parametrize(
    ("official", "converted", "since"),
    [
        pytest.param({}, {}, 2018, id="as-the-others"),
        # A currency given up in 2021, whose amounts are served at one fixed rate.
        pytest.param({2018: 7.0, 2019: 7.0, 2020: 7.0}, {}, 2021, id="joined"),
        pytest.param({}, {2018: 0.1, 2019: 0.2, 2020: 0.7}, 2021, id="joined-by-output-alone"),
        pytest.param({}, {2020: 1.3}, 2018, id="one-year-at-another-rate"),
        pytest.param({2022: 7.0}, {}, None, id="not-yet-joined"),
        pytest.param({}, dict.fromkeys(range(2018, 2023), 0.3), None, id="served-in-dollars"),
    ],
)
def test_a_place_shares_a_currency_from_the_year_its_rates_are_those_of_the_others(
    official, converted, since
):
    rate = dict.fromkeys(range(2018, 2023), 1.0)
    values = {}
    for place in _PLACES[:2]:
        values |= _currency_values(place, rate, rate)
    values |= _currency_values(_KEN, rate | official, rate | converted)

    found = shared_currencies(dict.fromkeys(_PLACES, "CurrencyOne"), values)

    others = dict.fromkeys(_PLACES[:2], 2018)
    assert found == {"CurrencyOne": others | ({_KEN: since} if since else {})}
