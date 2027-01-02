from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from unittest.mock import patch

import pytest

import search.engine.region.observations.fetch as region_fetch
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.render.observations import OBSERVATIONS_PREVIEW_TOO_LARGE
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan, plan_pairs
from dfo_apis.search.retrieval.plans.plan_series import PlanSeries, plan_window
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.materialise.facets.candidates import merge_facets
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.run.preview_generation import (
    SpanRead,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from search.engine.app import search_surface
from tests._json_fields import json_fields
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    ObsFacetFixture,
    build_materialise_double,
    build_observations_planned,
    harness_reader,
    sdmx_double,
    stub_preview_result,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_search_surface_accepts_materialise_graph_and_sdmx_injection():
    surface = search_surface(
        graph=FakeGraph(),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=FakeGraphReader(),
        materialise_sdmx=sdmx_double(),
    )
    assert surface is not None


def test_per_pair_request_construction_standard_shape():
    captured: list[MaterialisationRequest] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(request)
        entity = next(iter(request.role_bindings["observationAbout"]))
        return stub_preview_result(sv="Count_Person", entity=entity)

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND", "country/USA"]},
            graph=FakeGraph(),
            materialise_graph=harness_reader(["country/IND", "country/USA"]),
            materialise_sdmx=sdmx_double(),
            window=TimeWindow(start_year=2015, end_year=2020),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(captured) == 2
    by_entity = {next(iter(r.role_bindings["observationAbout"])): r for r in captured}
    assert set(by_entity) == {"country/IND", "country/USA"}
    for entity, req in by_entity.items():
        assert req.stat_var == "dcid:Count_Person"
        assert req.role_bindings == {"observationAbout": [entity]}
        assert req.declared_roles == ("observationAbout",)
        assert req.facet_bindings == {}
        assert req.window == RequestedWindow(kind="range", start_year=2015, end_year=2020)


def test_per_pair_preview_reads_under_the_obs_preview_max_rows_ceiling():
    bounds: list[tuple[int, int, int | None]] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        bounds.append((limit, ceiling, series_limit))
        return stub_preview_result(sv="Count_Person", entity="country/IND")

    with patch.object(region_fetch, "materialise_preview", _spy):
        build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND"]},
            graph=FakeGraph(),
            materialise_graph=harness_reader(["country/IND"]),
            materialise_sdmx=sdmx_double(),
            window=TimeWindow(start_year=2015, end_year=2020),
            coverage=empty_coverage_snapshot(),
        )

    max_rows = config.settings().obs_preview_max_rows
    assert bounds == [(max_rows, max_rows, max_rows)]


def test_per_pair_request_construction_unwindowed_query_is_kind_all():
    captured: list[MaterialisationRequest] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(request)
        return stub_preview_result(entity="country/IND")

    with patch.object(region_fetch, "materialise_preview", _spy):
        build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND"]},
            graph=FakeGraph(),
            materialise_graph=harness_reader(["country/IND"]),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert captured[0].window == RequestedWindow(kind="all")


def test_per_pair_request_construction_role_bearing_shape():
    captured: list[MaterialisationRequest] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(request)
        entity = next(iter(request.role_bindings["provider"]))
        return stub_preview_result(sv="Test_Flow_SV", role_key="provider", entity=entity)

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Test_Flow_SV"],
            {"provider": ["country/NOR", "country/SWE"], "recipient": ["country/KEN"]},
            graph=FakeGraph(),
            materialise_graph=FakeGraphReader(),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(captured) == 2  # 2 providers x 1 recipient
    pairs = {
        (dict(r.role_bindings)["provider"][0], dict(r.role_bindings)["recipient"][0])
        for r in captured
    }
    assert pairs == {("country/NOR", "country/KEN"), ("country/SWE", "country/KEN")}
    for r in captured:
        assert set(r.declared_roles) == {"provider", "recipient"}


def test_declared_roles_widen_to_the_family_signature_when_only_one_role_is_bound():
    """#881/#627: a one-role declared signature made the SDMX role-divergence check fail every pair."""
    two_role_arcs = {
        "observationProperties": {
            "nodes": [{"dcid": "provider"}, {"dcid": "recipient"}],
        }
    }
    captured: list[MaterialisationRequest] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        rate_cache=None,
        deadline=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(request)
        entity = next(iter(request.role_bindings["recipient"]))
        return stub_preview_result(sv="Test_Flow_SV", role_key="recipient", entity=entity)

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Test_Flow_SV"],
            {"recipient": ["country/KEN"]},
            graph=FakeGraph(),
            materialise_graph=FakeGraphReader(),
            materialise_sdmx=sdmx_double(),
            member_facts={"Test_Flow_SV": ArcsMemberFacts(arcs=two_role_arcs)},
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(captured) == 1
    request = captured[0]
    assert request.role_bindings == {"recipient": ["country/KEN"]}
    assert request.declared_roles == ("provider", "recipient")


def test_declared_roles_falls_back_to_bound_roles_when_member_facts_has_no_entry():
    captured: list[MaterialisationRequest] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        rate_cache=None,
        deadline=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(request)
        entity = next(iter(request.role_bindings["recipient"]))
        return stub_preview_result(sv="Test_Flow_SV", role_key="recipient", entity=entity)

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Test_Flow_SV"],
            {"recipient": ["country/KEN"]},
            graph=FakeGraph(),
            materialise_graph=FakeGraphReader(),
            materialise_sdmx=sdmx_double(),
            member_facts=None,
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(captured) == 1
    assert captured[0].declared_roles == ("recipient",)


def test_pair_count_at_ceiling_still_previews():
    entities = [f"country/E{i}" for i in range(observation_settings().obs_preview_max_pairs)]

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        entity = next(iter(request.role_bindings["observationAbout"]))
        return stub_preview_result(sv="Count_Person", entity=entity)

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(observations.series) == observation_settings().obs_preview_max_pairs


def test_pair_count_over_ceiling_degrades_whole_preview_without_fetching_any_pair():
    entities = [f"country/E{i}" for i in range(observation_settings().obs_preview_max_pairs + 1)]

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        raise AssertionError(
            "materialise_preview must not be called once the pair-count ceiling is exceeded"
        )

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_PREVIEW_TOO_LARGE
    assert warn is not None
    assert warn.code == OBSERVATIONS_PREVIEW_TOO_LARGE


def test_pair_count_planned_over_ceiling_but_pairs_with_data_under_ceiling_previews():
    entities = [f"country/E{i}" for i in range(observation_settings().obs_preview_max_pairs + 10)]
    with_data = entities[:100]
    captured: list[MaterialisationRequest] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        entity = next(iter(request.role_bindings["observationAbout"]))
        captured.append(request)
        return stub_preview_result(sv="Count_Person", entity=entity)

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(with_data),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    fetched_entities = {next(iter(r.role_bindings["observationAbout"])) for r in captured}
    assert fetched_entities == set(with_data)


def test_rate_cache_forwarded_to_materialise_preview():
    sentinel_cache = RateTableCache()
    captured: list[object] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(rate_cache)
        return stub_preview_result(sv="Count_Person", entity="country/IND")

    with patch.object(region_fetch, "materialise_preview", _spy):
        build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND"]},
            graph=FakeGraph(),
            materialise_graph=harness_reader(["country/IND"]),
            materialise_sdmx=sdmx_double(),
            rate_cache=sentinel_cache,
            coverage=empty_coverage_snapshot(),
        )

    assert captured == [sentinel_cache]


def test_rate_cache_omitted_serves_existing_fixture_unchanged():
    captured: list[object] = []

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        captured.append(rate_cache)
        return stub_preview_result(sv="Count_Person", entity="country/IND")

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND"]},
            graph=FakeGraph(),
            materialise_graph=harness_reader(["country/IND"]),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert captured == [None]


_KEN = (("observationAbout", "country/KEN"),)
_ELECTED = TimeWindow(start_year=1973, end_year=2024)


def _points(years: range | Sequence[int], value: float) -> tuple[tuple[str, float], ...]:
    return tuple((str(year), value) for year in years)


_SPAN_FACETS = {
    "one-facet": [ObsFacetFixture("1", _points(range(1973, 2025), 1.0), provenance_id="p")],
    # Recorded to 2015 and in 2019, estimated from 2010: estimates serve the years after the last
    # recorded one.
    "continued": [
        ObsFacetFixture("1", _points([*range(1973, 2016), 2019], 1.0), provenance_id="p"),
        ObsFacetFixture(
            "2", _points(range(2010, 2025), 2.0), provenance_id="p", measurement_method="Estimated"
        ),
    ],
    # Reported monthly to 2020-01 and estimated monthly from 2020-02.
    "continued-monthly": [
        ObsFacetFixture(
            "1",
            (
                *((f"{y}-{m:02d}", 1.0) for y in (2018, 2019) for m in range(1, 13)),
                ("2020-01", 1.0),
            ),
            provenance_id="p",
            observation_period="P1M",
        ),
        ObsFacetFixture(
            "2",
            tuple((f"{y}-{m:02d}", 2.0) for y in (2020, 2021) for m in range(1, 13))[1:],
            provenance_id="p",
            measurement_method="Estimated",
            observation_period="P1M",
        ),
    ],
    # Two facets under one method contest 2011 to 2018: 46 and 14 rows in the window, 8 and 14 in
    # the span.
    "contested": [
        ObsFacetFixture("1", _points(range(1973, 2019), 1.0), provenance_id="p"),
        ObsFacetFixture("2", _points(range(2011, 2025), 2.0), provenance_id="p"),
    ],
    # Here the first facet has more rows in the window and in the span alike.
    "outranked": [
        ObsFacetFixture("1", _points(range(2011, 2025), 1.0), provenance_id="p"),
        ObsFacetFixture("2", _points(range(2011, 2019), 2.0), provenance_id="p"),
    ],
}


def _span_preview(
    case: str,
    served: frozenset[int] | None,
    *,
    candidates: dict[str, MaterialiseFacet] | None = None,
    years: TimeWindow | None = _ELECTED,
) -> tuple[list[list[tuple[str, float | None]]], list[list[str] | None]]:
    graph, sdmx, requests = build_materialise_double(
        {("Count_Person", _KEN): _SPAN_FACETS[case]}, honour_periods=True
    )
    held = graph.variable_facets_batch(
        stat_var="Count_Person", entities=["country/KEN"], needs_dates=True
    )["country/KEN"]
    plan = _plan([(candidates or {}).get(f.facet_id or "", f) for f in held], years=years)
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/KEN"]},
        plan=plan,
        graph=FakeGraph(),
        materialise_graph=graph,
        materialise_sdmx=sdmx,
        coverage=empty_coverage_snapshot(),
        years=served,
    )
    assert warn is None
    data = [r for r in requests if "c[variableMeasured]" in r.url.params]
    periods = [
        r.url.params["c[TIME_PERIOD]"].split(",") if "c[TIME_PERIOD]" in r.url.params else None
        for r in data
    ]
    return [[(p.date, p.value) for p in s.points] for s in observations.series], periods


def _plan(candidates: Sequence[MaterialiseFacet], *, years: TimeWindow | None) -> PairPlan:
    return plan_pairs(
        [PlanSeries(stat_var="Count_Person", role_tuple=_KEN, candidates=tuple(candidates))],
        share_latest_year=False,
        members=["Count_Person"],
        years=years,
        declared=NO_DECLARED_POLICIES,
    )


def _whole_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        region_fetch,
        "_span_read",
        lambda _dispatch, *, served, selected: SpanRead(served=plan_window(served)),
    )


_SERVED = frozenset(range(2011, 2025))


@pytest.mark.parametrize("case", ["one-facet", "continued", "contested"])
def test_a_component_read_in_its_served_years_asks_sdmx_for_none_before_them(case):
    _points_read, periods = _span_preview(case, _SERVED)

    assert periods == [[str(year) for year in range(2011, 2025)]]


@pytest.mark.parametrize(
    ("case", "served", "point"),
    [
        pytest.param("one-facet", _SERVED, ("2011", 1.0), id="one-facet"),
        # The recorded 2019 cuts the estimates up to it, so 2016 to 2018 serve none.
        pytest.param("continued", frozenset(range(2011, 2019)), ("2015", 1.0), id="continued"),
        pytest.param("contested", _SERVED, ("2018", 1.0), id="contested"),
        pytest.param(
            "continued-monthly", frozenset({2020}), ("2020-02", 2.0), id="continued-monthly"
        ),
    ],
)
def test_a_component_read_in_its_served_years_serves_the_whole_window_read_s_points(
    monkeypatch, case, served, point
):
    unnarrowed, _periods = _span_preview(case, None)
    bounded, _periods = _span_preview(case, served)
    _whole_window(monkeypatch)
    whole, whole_periods = _span_preview(case, served)

    assert whole_periods == [None]
    assert bounded == whole
    assert whole == [
        kept for points in unnarrowed if (kept := [p for p in points if int(p[0][:4]) in served])
    ]
    assert point in whole[0]


def test_a_component_read_in_its_served_years_ranks_contested_facets_by_coverage(monkeypatch):
    """Coverage and SDMX disagree on the second facet's years: the span read ranks by coverage, a
    whole-window read by rows.
    """
    second = replace(
        _facet("outranked", "2"),
        dates=tuple(str(year) for year in range(1973, 2025)),
        values=(2.0,) * 52,
        obs_count=52,
        earliest_date="1973",
    )

    (bounded,), _periods = _span_preview("outranked", _SERVED, candidates={"2": second})
    _whole_window(monkeypatch)
    (whole,), _periods = _span_preview("outranked", _SERVED, candidates={"2": second})

    assert bounded == [*_points(range(2011, 2019), 2.0), *_points(range(2019, 2025), 1.0)]
    assert whole == list(_points(range(2011, 2025), 1.0))


def _facet(case: str, facet_id: str) -> MaterialiseFacet:
    graph, _sdmx, _requests = build_materialise_double({("Count_Person", _KEN): _SPAN_FACETS[case]})
    (facet,) = [
        f
        for f in graph.variable_facets_batch(
            stat_var="Count_Person", entities=["country/KEN"], needs_dates=True
        )["country/KEN"]
        if f.facet_id == facet_id
    ]
    return facet


@pytest.mark.parametrize(
    ("observation_period", "dated", "bounded"),
    [
        pytest.param(None, "coverage", False, id="coverage-years-alone"),
        pytest.param("P1Y", "coverage", True, id="annual-period"),
        # Merged coverage years are still no evidence against annual.
        pytest.param("P1Y", "coverage-merged", True, id="annual-period-merged-coverage"),
        # The period says annual and the graph's dates say monthly.
        pytest.param("P1Y", "month", False, id="annual-period-dated-by-month"),
        pytest.param("P1Y", "coverage-merged-with-month", False, id="merged-with-a-month"),
        # Bare-year bounds read annual while the incomplete date list contains a month.
        pytest.param(None, "month-in-incomplete-dates", False, id="month-in-incomplete-dates"),
    ],
)
def test_a_span_read_asks_for_years_on_annual_evidence_with_none_against_it(
    observation_period, dated, bounded, caplog
):
    facet = replace(_facet("one-facet", "1"), observation_period=observation_period)
    if dated == "coverage":
        facet = replace(facet, dates_coarsened=True)
    elif dated == "coverage-merged":
        facet = merge_facets([replace(facet, dates_coarsened=True)] * 2)
    elif dated == "coverage-merged-with-month":
        facet = replace(facet, dates_coarsened=True, annual_evidence=False)
    elif dated == "month-in-incomplete-dates":
        facet = replace(
            facet,
            dates=("2010", "2015-06", "2020"),
            values=(1.0, 1.0, 1.0),
            earliest_date="2010",
            latest_date="2020",
            dates_complete=False,
        )
    else:
        facet = replace(
            facet,
            dates=tuple(f"{date}-06" for date in facet.dates),
            earliest_date=f"{facet.earliest_date}-06",
            latest_date=f"{facet.latest_date}-06",
        )

    caplog.set_level(logging.INFO, logger=region_fetch.logger.name)

    _points_read, periods = _span_preview("one-facet", _SERVED, candidates={"1": facet})

    assert periods == ([[str(year) for year in range(2011, 2025)]] if bounded else [None])
    (fields,) = json_fields(caplog, "span_reads_bounded")
    assert (fields["span_reads_bounded"], fields["span_reads_whole_window"]) == (
        int(bounded),
        int(not bounded),
    )


def test_an_every_date_span_read_fetches_past_a_lagging_graph_to_the_clock_year(monkeypatch):
    """The graph lags SDMX here, so the read runs to the clock's year (pinned 2026)."""
    served = frozenset(range(2011, 2017))
    second = _facet("contested", "2")
    lagging = replace(
        second,
        dates=second.dates[:6],
        values=second.values[:6],
        obs_count=6,
        latest_date="2016",
    )

    bounded, periods = _span_preview("contested", served, candidates={"2": lagging}, years=None)
    _whole_window(monkeypatch)
    whole, _periods = _span_preview("contested", served, candidates={"2": lagging}, years=None)

    assert periods == [[str(year) for year in range(2011, 2027)]]
    assert bounded == whole


def test_an_every_date_span_read_of_a_facet_with_no_known_end_reads_the_whole_window():
    lagging = replace(_facet("contested", "2"), latest_date=None)

    _points_read, periods = _span_preview(
        "contested", frozenset(range(2011, 2017)), candidates={"2": lagging}, years=None
    )

    assert periods == [None]


def test_a_span_read_ranks_every_facet_it_dispatches_at_each_series():
    """Uganda's ranks name facet "2" with no rows, so its SDMX rows there never rank by rows beside
    "1" ranked over the window.
    """
    first, second = _facet("contested", "1"), _facet("contested", "2")
    uga = (("observationAbout", "country/UGA"),)
    series = (
        PlanSeries(
            stat_var="Count_Person",
            role_tuple=_KEN,
            candidates=(first, second),
            group=(first, second),
        ),
        PlanSeries(stat_var="Count_Person", role_tuple=uga, candidates=(first,), group=(first,)),
    )
    dispatch = region_fetch._Dispatch(
        stat_var="Count_Person", bound=(), series=series, years=_ELECTED
    )

    span = region_fetch._span_read(
        dispatch,
        served=TimeWindow(start_year=2011, end_year=2024, include=["partial"]),
        selected=frozenset({"1"}),
    )

    assert span.fetched is not None
    assert span.fetched.include == span.served.include == frozenset({"partial"})
    assert span.ranks is not None
    assert {key: set(ranks) for key, ranks in span.ranks.items()} == {
        ("country/KEN",): {"1", "2"},
        ("country/UGA",): {"1", "2"},
    }
