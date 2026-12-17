"""Route 7 lists each option with the years a build of its edit keeps once the definition
leaves party totals out (`search.engine.options.surface._cut_axis_years`), each coverage row
narrowed by the cut of its own dataset (`party_totals.coverage_cut`)."""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.options.surface import _cut_axis_years
from search.engine.region.observations.party_totals import LeftOutTotals
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.apis.search.test_preview_party_totals import (
    _DEVELOPING,
    _FRANCE,
    _G7,
    _GHANA,
    _KENYA,
    _MEMBERS,
    _MIXED,
    _PIN_FACETS,
    _PIN_PARTIES,
    _SV,
    _bind,
    _pin_coverage,
)

pytestmark = pytest.mark.usefixtures("_label_reads_inline")


def test_route_7_years_are_the_years_an_edit_keeps(monkeypatch):
    """Route 7 lists each provider with the years a build of its edit keeps: the edit binds
    the provider, so the cut leaves the developing-countries total out of France's years
    beside Kenya and Ghana, and keeps the G7's flows to that total, its only recipient."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    coverage = build_coverage_index(
        [
            (_SV, "p", _FRANCE, _KENYA, [2019, 2020]),
            (_SV, "p", _FRANCE, _DEVELOPING, [2018, 2021]),
            (_SV, "p", _FRANCE, _GHANA, [2021]),
            (_SV, "p", _G7, _DEVELOPING, [2015]),
        ],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata=_PIN_FACETS,
    )
    years = coverage.axis_years(variables=[_SV], axis="donor")

    narrowed = _cut_axis_years(
        coverage,
        years,
        variables=[_SV],
        axis="origin",
        bound={},
        first_year=None,
        last_year=None,
        facets=None,
        party_totals=LeftOutTotals(open_axes=frozenset({"origin", "destination"})),
    )

    assert years == {_FRANCE: (2018, 2021), _G7: (2015, 2015)}
    assert narrowed == {_FRANCE: (2019, 2021), _G7: (2015, 2015)}


def test_route_7_narrows_each_coverage_row_by_its_own_dataset(monkeypatch):
    """Route 7 narrows each coverage row by the cut of its own dataset: the EU institutions
    are a total in D, which loses France's 2018 flows to them beside Kenya, and a party in Q,
    which keeps France's 2015 flows to them, so France's years start in 2015."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    coverage = _pin_coverage(
        [
            (_FRANCE, _MIXED, "a", [2018]),
            (_FRANCE, _KENYA, "a", [2018, 2019]),
            (_FRANCE, _MIXED, "q", [2015]),
        ]
    )
    years = coverage.axis_years(variables=[_SV], axis="donor")

    narrowed = _cut_axis_years(
        coverage,
        years,
        variables=[_SV],
        axis="origin",
        bound={},
        first_year=None,
        last_year=None,
        facets=None,
        party_totals=LeftOutTotals(open_axes=frozenset({"origin", "destination"})),
    )

    assert narrowed == {_FRANCE: (2015, 2019)}
