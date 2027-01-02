"""Acceptance cases for serving each place its national currency (#1273), with nothing converted. A
place with no currency, several, or no facet in it is a coverage gap the trace names.

The data is WEO GDP from dev. The gap places are constructed, since every real one there maps to one
currency and has a facet in it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.materialise.facets.candidates import FacetBinding, NationalCurrency
from dfo_data_tools.materialise.facets.facets import subject_probe
from dfo_data_tools.materialise.facets.national_currency import narrow_to_currencies
from dfo_data_tools.materialise.output.reshape import (
    RollupNotSummableError,
    classify_columns,
    groupby_sum,
)
from dfo_data_tools.materialise.run.request import MaterialisationResult, PreviewResult
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.data_tools.materialise._weo_recorded import (
    ECUADOR,
    FRANCE,
    KENYA,
    WEO,
    ZIMBABWE,
    facet,
    facet_id,
    mint,
    preview,
    recorded_currencies,
    recorded_facets,
    recorded_values,
    rows,
)
from tests.data_tools.materialise.conftest import only_chunk

_REPORTED = RequestedWindow(kind="range", start_year=2016, end_year=2024)
_LOCAL = {
    FRANCE: "CurrencyEUR",
    KENYA: "CurrencyKES",
    ZIMBABWE: "CurrencyZWG",
    ECUADOR: "CurrencyUSD",
}
_UNNAMED = "country/XNA"
_DOUBLY_NAMED = "country/XNB"
_UNHELD = "country/XNC"


def national_currency_bindings() -> dict[str, FacetBinding]:
    from dfo_data_tools.materialise.facets.candidates import NationalCurrency

    return {
        "unit": FacetBinding(
            state="national_currency",
            national_currency=NationalCurrency(role="observationAbout"),
        )
    }


def _served_units(result: PreviewResult | MaterialisationResult) -> dict[str, set[str]]:
    units: dict[str, set[str]] = {}
    for row in rows(result):
        units.setdefault(str(row["observationAbout"]), set()).add(str(row["unit"]))
    return units


def with_a_second_source_in_euros() -> tuple[dict[str, list[Facet]], dict]:
    """Five more observations than the IMF's, so its one facet outranks any one of theirs."""
    facets_by_place = recorded_facets()
    values = recorded_values()
    imf = facet(FRANCE, unit="CurrencyEUR", method=None)
    other = replace(
        imf,
        facet_id="facetSecondSourceEUR",
        provenance_id="provenance/SecondSource",
        obs_count=imf.obs_count + 5,
        earliest_date="2000",
    )
    facets_by_place[FRANCE] = [*facets_by_place[FRANCE], other]
    values[(FRANCE, "facetSecondSourceEUR")] = {str(y): 1.0 for y in range(2000, 2025)}
    return facets_by_place, values


@pytest.mark.parametrize(
    ("places", "second_source"),
    [
        pytest.param((FRANCE, KENYA), False, id="france-and-kenya"),
        pytest.param((FRANCE, KENYA, ZIMBABWE, ECUADOR), False, id="a-place-whose-currency-is-usd"),
        # The IMF's facets serve all four places, so its provenance leads.
        pytest.param(
            (FRANCE, KENYA, ZIMBABWE, ECUADOR), True, id="a-second-source-in-one-currency"
        ),
    ],
)
def test_each_place_is_served_in_its_own_currency_from_one_provenance(places, second_source):
    facets_by_place, values = with_a_second_source_in_euros() if second_source else (None, None)
    result = preview(
        places,
        window=_REPORTED,
        facet_bindings=national_currency_bindings(),
        facets_by_place=facets_by_place,
        values=values,
    )

    assert _served_units(result) == {place: {_LOCAL[place]} for place in places}
    assert {row["provenance"] for row in rows(result)} == {WEO}
    assert {row["measurementMethod"] for row in rows(result)} == {None}
    values = recorded_values()
    for row in rows(result):
        place, year = str(row["observationAbout"]), str(row["time_period"])
        native = facet_id(place, unit=_LOCAL[place], method=None)
        assert row["value"] == values[(place, native)][year]
    assert result.coverage.entity_refs["observationAbout"] == frozenset(places)


def _with_constructed_places() -> tuple[dict[str, list[Facet]], dict, dict[str, tuple[str, ...]]]:
    """Kenya loses its shilling facets, so its one currency has no facet."""
    facets_by_place = recorded_facets()
    values = recorded_values()
    for place in (_UNNAMED, _DOUBLY_NAMED):
        facets_by_place[place] = list(facets_by_place[FRANCE])
        for candidate in facets_by_place[FRANCE]:
            assert candidate.facet_id is not None
            values[(place, candidate.facet_id)] = dict(values[(FRANCE, candidate.facet_id)])
    facets_by_place[_UNHELD] = [
        candidate for candidate in facets_by_place[KENYA] if candidate.unit != "CurrencyKES"
    ]
    for candidate in facets_by_place[_UNHELD]:
        assert candidate.facet_id is not None
        values[(_UNHELD, candidate.facet_id)] = dict(values[(KENYA, candidate.facet_id)])
    currencies = {
        **recorded_currencies(),
        _DOUBLY_NAMED: ("CurrencyEUR", "CurrencyKES"),
        _UNHELD: ("CurrencyKES",),
    }
    return facets_by_place, values, currencies


@pytest.mark.parametrize(
    ("places", "left_out"),
    [
        pytest.param(
            (FRANCE, KENYA, _UNNAMED),
            {_UNNAMED: "no_national_currency"},
            id="no-currency-names-it",
        ),
        pytest.param(
            (FRANCE, KENYA, _DOUBLY_NAMED),
            {_DOUBLY_NAMED: "several_national_currencies"},
            id="two-currencies-name-it",
        ),
        pytest.param(
            (FRANCE, KENYA, _UNHELD),
            {_UNHELD: "no_facet_in_national_currency"},
            id="no-facet-in-its-own-currency",
        ),
        pytest.param(
            (FRANCE, KENYA, _UNNAMED, _UNHELD),
            {_UNNAMED: "no_national_currency", _UNHELD: "no_facet_in_national_currency"},
            id="two-gaps-of-two-kinds",
        ),
        pytest.param((FRANCE, KENYA), {}, id="control-every-place-mapped"),
    ],
)
def test_a_place_without_a_facet_in_one_national_currency_is_a_coverage_gap(places, left_out):
    facets_by_place, values, currencies = _with_constructed_places()

    result = mint(
        places,
        window=_REPORTED,
        facet_bindings=national_currency_bindings(),
        facets_by_place=facets_by_place,
        values=values,
        currencies=currencies,
    )

    gaps = result.trace.coverage_gaps
    named = {
        entity: gap["reason"]
        for gap in gaps
        if gap["role"] == "observationAbout"
        for entity in gap["entities"]
    }
    assert named == left_out
    served = set(places) - set(left_out)
    assert _served_units(result) == {place: {_LOCAL[place]} for place in served}
    assert result.coverage.entity_refs["observationAbout"] == frozenset(served)
    assert result.conversion_record is None
    assert result.trace.conversion is None


def test_each_series_names_its_unit_and_no_total_is_offered_across_them():
    """A sum across places refuses, since units differ within the group it would form."""
    places = (FRANCE, KENYA, ZIMBABWE, ECUADOR)
    result = mint(places, window=_REPORTED, facet_bindings=national_currency_bindings())

    by_unit = {
        (figure.source, figure.unit): figure.series
        for figure in result.series_statistics.figures.by_source_unit
    }
    assert by_unit == {(WEO, _LOCAL[place]): 1 for place in places}

    frame = only_chunk(result)
    with pytest.raises(RollupNotSummableError) as refused:
        groupby_sum(
            frame,
            axis="observationAbout",
            classification=classify_columns(frame.columns),
            summable_axes=frozenset({"observationAbout"}),
        )
    assert (refused.value.code, refused.value.precondition) == (
        "rollup_not_summable",
        "facet_homogeneity",
    )


def test_a_national_currency_hold_keys_on_its_currency_map():
    """A memo keyed on a national-currency hold must never serve a read made under another currency
    map, as after a conversion catalogue reload, or over other StatVars.
    """
    from dfo_data_tools.materialise.facets.national_currency import NationalCurrencyHold

    kenya = {"country/KEN": frozenset({"KES"}), "country/USA": frozenset({"USD"})}
    gdp = frozenset({"GDP"})
    held = NationalCurrencyHold(codes=kenya, stat_vars=gdp)
    same = NationalCurrencyHold(codes=dict(reversed(kenya.items())), stat_vars=gdp)
    redenominated = NationalCurrencyHold(
        codes={**kenya, "country/KEN": frozenset({"USD"})}, stat_vars=gdp
    )
    other_stat_vars = NationalCurrencyHold(codes=kenya, stat_vars=frozenset({"GNI"}))

    assert held.key == same.key
    assert held.key != redenominated.key
    assert held.key != other_stat_vars.key


@pytest.mark.parametrize("settled", [True, False])
def test_the_narrowed_probe_keeps_whether_its_place_scope_settled(settled):
    probe = replace(subject_probe({FRANCE: recorded_facets()[FRANCE]}, [FRANCE]), settled=settled)

    narrowed, gaps = narrow_to_currencies(
        probe,
        NationalCurrency(role="observationAbout"),
        codes={FRANCE: frozenset({"EUR"})},
    )

    assert narrowed.by_place and not gaps
    assert narrowed.settled is settled
