from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_NO_POINTS
from dfo_apis.search.models.spec.observations import (
    omitted_observations,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import (
    plan_pairs,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanSeries,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    current_year,
    read_in_years,
    serves_continuation,
)
from dfo_apis.search.retrieval.units.departures import spec_departure_facts
from dfo_apis.search.scope.composite import (
    CompositeMint,
    component_preview,
    component_spec_id,
    compose_observations,
    served_components,
    table_document,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.materialise.vocabulary.errors import FacetNotAvailableError
from search.engine.region.observations import fetch
from search.engine.region.observations.fetch import _no_points_in_years
from search.engine.region.observations.served_years import (
    no_points_in_served_years,
    year_count,
)
from search.engine.spec_build import build_spec
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.support._assemble_fixtures import make_coverage, make_spec
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._harness import (
    build_observations_planned,
    materialise_double_from_obs,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_build_observations_window_filters_points_before_start_year():
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/IND": [
                {
                    "earliestDate": "2010",
                    "latestDate": "2020",
                    "obsCount": 3,
                    "provenanceId": "dc/base/Src",
                    "observations": [
                        {"date": "2010", "value": 1.0},
                        {"date": "2015", "value": 2.0},
                        {"date": "2020", "value": 3.0},
                    ],
                }
            ],
        }
    )
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/IND"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=TimeWindow(start_year=2015),
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    series = observations.series[0]
    assert [p.date for p in series.points] == ["2015", "2020"]
    assert observations.total_obs == 2


def test_build_observations_window_years_decide_between_facets_that_both_reach_the_window():
    """Both facets reach 2015+, so the one covering more of the window's years leads, although the
    other has more observations.
    """
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/IND": [
                {
                    "earliestDate": "2005",
                    "latestDate": "2015",
                    "obsCount": 3,
                    "provenanceId": "dc/base/old",
                    "observations": [
                        {"date": "2005", "value": 1.0},
                        {"date": "2010", "value": 2.0},
                        {"date": "2015", "value": 3.0},
                    ],
                },
                {
                    "earliestDate": "2018",
                    "latestDate": "2020",
                    "obsCount": 2,
                    "provenanceId": "dc/base/new",
                    "observations": [
                        {"date": "2018", "value": 4.0},
                        {"date": "2020", "value": 5.0},
                    ],
                },
            ],
        }
    )
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/IND"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=TimeWindow(start_year=2015),
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    series = observations.series[0]
    assert [p.date for p in series.points] == ["2018", "2020"]
    assert observations.total_obs == 2


def _old_and_new_obs() -> dict:
    return {
        "Count_Person|country/IND": [
            {
                "earliestDate": "2005",
                "latestDate": "2015",
                "obsCount": 11,
                "provenanceId": "dc/base/old",
                "observations": [{"date": str(year), "value": 1.0} for year in range(2005, 2016)],
            },
            {
                "earliestDate": "2016",
                "latestDate": "2020",
                "obsCount": 5,
                "provenanceId": "dc/base/new",
                "observations": [{"date": str(year), "value": 2.0} for year in range(2016, 2021)],
            },
        ],
    }


def _dates_read(window: TimeWindow | None, years: frozenset[int] | None) -> tuple[list[str], int]:
    materialise_graph, materialise_sdmx = materialise_double_from_obs(_old_and_new_obs())
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/IND"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=window,
        coverage=empty_coverage_snapshot(),
        years=years,
    )
    assert warn is None
    (series,) = observations.series
    return [p.date for p in series.points], observations.total_obs


def test_a_read_in_given_years_keeps_the_facet_its_own_window_elects():
    span = TimeWindow(start_year=2015, end_year=2017)
    assert _dates_read(span, None) == (["2016", "2017"], 2)

    assert _dates_read(None, frozenset({2015, 2016, 2017})) == (["2015"], 1)


def test_a_read_in_given_years_collapses_its_facets_as_a_mint_of_its_window_does():
    """A mint collapses under its window and keeps the served years afterwards, so this read does
    too.
    """
    obs = {
        "Count_Person|country/IND": [
            {
                "facetId": facet_id,
                "earliestDate": str(years[0]),
                "latestDate": str(years[-1]),
                "obsCount": len(years),
                "provenanceId": "dc/base/same",
                "observations": [{"date": str(year), "value": value} for year in years],
            }
            for facet_id, years, value in (
                ("fA", [2010, 2011, 2012, 2013, 2014, 2015, 2020], 1.0),
                ("fB", [2019, 2020], 2.0),
            )
        ],
    }

    def read(years: frozenset[int] | None) -> list[tuple[str, float | None]]:
        materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
        observations, _warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND"]},
            graph=FakeGraph(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            coverage=empty_coverage_snapshot(),
            years=years,
        )
        (series,) = observations.series
        return [(p.date, p.value) for p in series.points]

    served = frozenset({2019, 2020})
    whole = [point for point in read(None) if int(point[0]) in served]

    assert read(served) == whole == [("2019", 2.0), ("2020", 1.0)]


@pytest.mark.parametrize(
    ("years", "max_rows", "dates"),
    [
        pytest.param(frozenset({2018, 2019, 2020}), None, ["2018", "2019", "2020"], id="tail"),
        pytest.param(frozenset({2016, 2017}), 2, ["2016", "2017"], id="row-limit"),
        # 2017 and 2018 lie inside the span the read takes and outside the years.
        pytest.param(frozenset({2016, 2019, 2020}), None, ["2016", "2019", "2020"], id="gap"),
    ],
)
def test_a_read_in_given_years_shows_and_counts_their_points_alone(
    search_settings, years, max_rows, dates
):
    if max_rows is not None:
        search_settings(obs_preview_max_rows=max_rows)

    assert _dates_read(TimeWindow(start_year=2016), years) == (dates, len(dates))


@pytest.mark.parametrize(
    ("window", "years", "served"),
    [
        pytest.param(TimeWindow(start_year=2016), frozenset({2010}), None, id="outside-window"),
        pytest.param(None, frozenset({2022}), frozenset({2022}), id="no-series-in-years"),
        pytest.param(
            TimeWindow(start_year=2016),
            frozenset({2010, 2022}),
            frozenset({2022}),
            id="no-series-in-the-years-the-plan-holds",
        ),
    ],
)
def test_a_read_in_years_no_series_holds_omits_with_no_points_and_no_read(window, years, served):
    materialise_graph, materialise_sdmx = materialise_double_from_obs(_old_and_new_obs())
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/IND"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=window,
        coverage=empty_coverage_snapshot(),
        years=years,
    )
    assert warn is None
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_POINTS
    assert observations.omitted.dispatched == 0
    if served is None:
        assert observations == _no_points_in_years(years)[0]
    else:
        assert observations == no_points_in_served_years(served, dispatched=0, empty=0)


def _continued_in_years(estimated_years: list[int], years: frozenset[int]):
    preview, _reader = _continued_preview_and_reader(estimated_years, years)
    return preview


def _continued_preview_and_reader(
    estimated_years: list[int], years: frozenset[int], *, empty_beside: bool = False
):
    def facet(dates: list[int], value: float, **method: str) -> dict:
        return {
            "earliestDate": str(dates[0]),
            "latestDate": str(dates[-1]),
            "obsCount": len(dates),
            "provenanceId": "dc/base/Src",
            **({"measurementMethod": method["method"]} if method else {}),
            "observations": [{"date": str(year), "value": value} for year in dates],
        }

    empty = {
        "earliestDate": "2010",
        "latestDate": "2020",
        "obsCount": 11,
        "provenanceId": "dc/base/Src",
        "observations": [],
    }
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/KEN": [
                facet([*range(2010, 2017), 2019], 1.0),
                facet(estimated_years, 2.0, method="Estimated"),
            ],
            **({"Count_Person|country/IND": [empty]} if empty_beside else {}),
        }
    )
    preview = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/KEN", *(["country/IND"] if empty_beside else [])]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=TimeWindow(start_year=2010, end_year=2027),
        coverage=empty_coverage_snapshot(),
        years=years,
    )
    return preview, materialise_graph


def test_a_read_in_years_states_estimates_only_where_a_served_point_is_one():
    observations, warn = _continued_in_years([2020, *range(2022, 2030)], frozenset({2019, 2021}))

    assert warn is None
    (series,) = observations.series
    assert [(p.date, p.value) for p in series.points] == [("2019", 1.0)]
    assert series.holds_estimates is False


@pytest.mark.parametrize(
    ("years", "continued"),
    [
        pytest.param(frozenset({2019, 2021}), False, id="estimate-between-served-years"),
        pytest.param(frozenset({2019, 2020}), True, id="estimate-in-a-served-year"),
    ],
)
def test_a_plan_read_in_years_states_a_continuation_only_in_a_served_year(years, continued):
    (observations, _warn), materialise_graph = _continued_preview_and_reader(
        [2020, *range(2022, 2030)], years
    )
    candidates = materialise_graph.variable_facets_batch(
        stat_var="Count_Person", entities=["country/KEN"], needs_dates=True
    )["country/KEN"]
    plan = plan_pairs(
        [
            PlanSeries(
                stat_var="Count_Person",
                role_tuple=(("observationAbout", "country/KEN"),),
                candidates=tuple(candidates),
            )
        ],
        share_latest_year=False,
        members=["Count_Person"],
        years=TimeWindow(start_year=2010, end_year=2027),
        declared=NO_DECLARED_POLICIES,
    )
    narrowed = read_in_years(plan, years)
    spec = make_spec(sv_dcid="Count_Person", purpose_dcid="DAC/Health", place_dcid="country/KEN")
    previewed = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=spec.resolved.shape,
        slots=[],
        stat_vars=[],
        entities=[],
        coverage=make_coverage(),
        plan=plan,
        preview_years=years,
    )
    modelled = [
        fact
        for fact in spec_departure_facts(previewed, operations=())
        if fact.code == "modelled_values"
    ]

    assert narrowed is not None
    assert serves_continuation(plan) is True
    assert serves_continuation(narrowed) is continued
    assert any(series.holds_estimates for series in observations.series) is continued
    assert bool(modelled) is continued


@pytest.mark.parametrize(
    ("read", "filtered", "rewindowed", "end"),
    [
        (None, False, False, "asked"),
        ("table", False, False, "asked"),
        ("grant-equivalent", False, False, "asked"),
        ("grant-equivalent", True, False, "asked"),
        ("grant-equivalent", False, True, "asked"),
        ("grant-equivalent", False, False, "open"),
        ("grant-equivalent", False, False, "past-horizon"),
        ("grant-equivalent", False, True, "open"),
        ("grant-equivalent", False, True, "past-horizon"),
    ],
)
def test_a_spliced_composite_states_no_continuation_from_its_table_plan(
    read, filtered, rewindowed, end
):
    """A composite's Spec states a plan's continuation for a component only where the answer's rows
    were read for the identity that component's preview resolves. The table identity is the net
    definition over the whole window, so it states none.
    """
    (_observations, _warn), materialise_graph = _continued_preview_and_reader(
        [2020, *range(2022, 2030)], frozenset({2020})
    )
    candidates = materialise_graph.variable_facets_batch(
        stat_var="Count_Person", entities=["country/KEN"], needs_dates=True
    )["country/KEN"]
    facts = provider._dac1_facts(provider._DAC1_TOTAL_ODA)
    identity = provider._dac1_identity(
        provider._DAC1_TOTAL_ODA, (provider._USA,), window=(2010, 2024), headline=True
    )
    with bound_catalogue(current_catalogue()):
        served = served_components(identity.model_dump(mode="json", exclude_none=True), facts=facts)
    net, grant_equivalent = served
    horizon = facts.coverage.index.horizon
    if end != "asked":
        asked_end = None if end == "open" else horizon.max_year + 10
        component = grant_equivalent.component
        grant_equivalent = replace(
            grant_equivalent,
            component=replace(
                component,
                identity={
                    **component.identity,
                    "requested_window": {
                        "kind": "range",
                        "start_year": 2018,
                        "end_year": asked_end,
                    },
                },
            ),
        )
        served = [net, grant_equivalent]
    assert max(net.served) == 2017 and 2020 in grant_equivalent.served
    table = table_document(identity, facts.index)
    assert table is not None
    net_document, _years = component_preview(net)
    assert {**net_document, "requested_window": None} == {**table, "requested_window": None}
    assert net_document["requested_window"] != table["requested_window"]
    documents = {"table": table, "grant-equivalent": component_preview(grant_equivalent)[0]}
    window = (
        documents[read]["requested_window"]
        if read is not None and not rewindowed
        else {"start_year": 2010, "end_year": 2027}
    )
    if end != "asked" and not rewindowed:
        clamped = current_year() if end == "open" else horizon.max_year
        window = {**window, "end_year": clamped}
    plan = plan_pairs(
        [
            PlanSeries(
                stat_var="Count_Person",
                role_tuple=(("observationAbout", "country/KEN"),),
                candidates=tuple(candidates),
            )
        ],
        share_latest_year=False,
        members=["Count_Person"],
        years=TimeWindow(start_year=window["start_year"], end_year=window["end_year"]),
        declared=NO_DECLARED_POLICIES,
    )
    mint = CompositeMint(
        identity=identity,
        spec_id="composite",
        served=tuple(served),
        facts=facts,
        read=None if read is None else BaseIdentity.model_validate(documents[read]),
    )
    spec = make_spec(sv_dcid="Count_Person", purpose_dcid="DAC/Health", place_dcid="country/KEN")
    minted = build_spec(
        identity_version="spec1",
        composite=mint,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=spec.resolved.shape,
        slots=[],
        stat_vars=[],
        entities=[],
        coverage=make_coverage(),
        plan=replace(plan, request_filtered=True) if filtered else plan,
        coverage_index=facts.coverage.index,
    )
    reads = [
        omitted_observations(
            OBSERVATIONS_NO_POINTS, "none", dispatched=1, empty=1
        ).stating_continued(False)
        for _item in served
    ]
    answered = minted.model_copy(
        update={
            "resolved": minted.resolved.model_copy(
                update={"observations": compose_observations(served, reads)}
            )
        }
    )

    assert serves_continuation(read_in_years(plan, frozenset(mint.years))) is True
    assert minted.resolved.continued is False
    assert "modelled_values" not in {
        fact.code for fact in spec_departure_facts(answered, operations=())
    }
    stated = {
        item.component.role: minted.resolved.component_continued(
            component_spec_id(item), item.preview_years
        )
        for item in served
    }
    assert stated == {
        net.component.role: None,
        grant_equivalent.component.role: (
            True if read == "grant-equivalent" and not filtered and not rewindowed else None
        ),
    }


@pytest.mark.parametrize(
    ("empty_beside", "dispatched"),
    [
        pytest.param(False, 1, id="cut"),
        pytest.param(True, 2, id="cut-beside-a-read-finding-no-facet"),
    ],
)
def test_a_series_the_continuation_cuts_from_its_years_is_served_empty(
    monkeypatch, empty_beside, dispatched
):
    preview_one = fetch._preview_one

    def no_facet_for_india(dispatch, **kwargs):
        if ("observationAbout", "country/IND") in dispatch.bound:
            raise FacetNotAvailableError("no facet")
        return preview_one(dispatch, **kwargs)

    monkeypatch.setattr(fetch, "_preview_one", no_facet_for_india)
    (observations, warn), _reader = _continued_preview_and_reader(
        list(range(2017, 2030)), frozenset({2018}), empty_beside=empty_beside
    )

    assert warn is None
    assert observations == no_points_in_served_years(
        frozenset({2018}),
        dispatched=dispatched,
        empty=dispatched,
        hard_failed=0,
        facet_rejected=0,
    )


@pytest.mark.parametrize(
    ("years", "counted"), [({2018}, "1 year"), ({2018, 2020, 2021}, "3 years")]
)
def test_served_years_are_counted_with_their_noun(years, counted):
    assert year_count(frozenset(years)) == counted


def recorded_and_estimated_obs() -> dict:
    recorded_years = range(1970, 2025)
    estimated_years = range(2024, 2033)
    return {
        "Count_Person|country/KEN": [
            {
                "earliestDate": "1970",
                "latestDate": "2024",
                "obsCount": len(recorded_years),
                "provenanceId": "dc/base/WorldBankIDS",
                "observations": [{"date": str(y), "value": float(y)} for y in recorded_years],
            },
            {
                "earliestDate": "2024",
                "latestDate": "2032",
                "obsCount": len(estimated_years),
                "provenanceId": "dc/base/WorldBankIDS",
                "measurementMethod": "Estimated",
                "observations": [{"date": str(y), "value": y + 0.5} for y in estimated_years],
            },
        ],
    }


def test_build_observations_window_reaching_only_projections_serves_the_estimated_facet():
    materialise_graph, materialise_sdmx = materialise_double_from_obs(recorded_and_estimated_obs())

    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/KEN"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=TimeWindow(start_year=2027, end_year=2027),
        coverage=empty_coverage_snapshot(),
    )

    assert warn is None
    assert observations is not None
    series = observations.series[0]
    assert [p.date for p in series.points] == ["2027"]
    assert series.facet["measurementMethod"].ref == "Estimated"


def test_build_observations_window_past_the_recorded_years_continues_with_the_estimates():
    materialise_graph, materialise_sdmx = materialise_double_from_obs(recorded_and_estimated_obs())

    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/KEN"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=TimeWindow(start_year=2020, end_year=2027),
        coverage=empty_coverage_snapshot(),
    )

    assert warn is None
    assert observations is not None
    series = observations.series[0]
    assert [(p.date, p.value) for p in series.points] == [
        ("2020", 2020.0),
        ("2021", 2021.0),
        ("2022", 2022.0),
        ("2023", 2023.0),
        ("2024", 2024.0),
        ("2025", 2025.5),
        ("2026", 2026.5),
        ("2027", 2027.5),
    ]
    assert "measurementMethod" not in series.facet


def test_build_observations_facet_selection_deterministic_under_full_tie():
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/IND": [
                {
                    "earliestDate": "2020",
                    "latestDate": "2020",
                    "obsCount": 1,
                    "provenanceId": "dc/base/aaa",
                    "observations": [{"date": "2020", "value": 100.0}],
                },
                {
                    "earliestDate": "2020",
                    "latestDate": "2020",
                    "obsCount": 1,
                    "provenanceId": "dc/base/zzz",
                    "observations": [{"date": "2020", "value": 200.0}],
                },
            ],
        }
    )
    for _ in range(5):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/IND"]},
            graph=FakeGraph(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            coverage=empty_coverage_snapshot(),
        )
        assert warn is None
        assert observations is not None
        # "aaa" sorts before "zzz", the ascending `provenance_id` tie-break.
        assert observations.series[0].points[0].value == 100.0


def test_build_observations_populates_entity_label_when_in_scope():
    graph = FakeGraph(nodes={"country/USA": {"label": "United States"}})
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/USA": [
                {
                    "earliestDate": "2024",
                    "latestDate": "2024",
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2024", "value": 24607887.18}],
                }
            ],
        }
    )
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/USA"]},
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    series = observations.series[0]
    assert series.entities[0].ref == "country/USA"
    assert series.entities[0].label == "United States"


def test_build_observations_entity_label_none_when_not_in_scope():
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/IND": [
                {
                    "earliestDate": "2020",
                    "latestDate": "2020",
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 100.0}],
                }
            ],
        }
    )
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/IND"]},
        graph=FakeGraph(nodes={}),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    assert observations.series[0].entities[0].label is None


def test_build_observations_entity_label_survives_truncation(search_settings):
    search_settings(obs_inline_max=2)
    search_settings(obs_preview_points=2)
    graph = FakeGraph(nodes={"country/IND": {"label": "India"}})
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/IND": [
                {
                    "earliestDate": "2019",
                    "latestDate": "2022",
                    "obsCount": 4,
                    "provenanceId": "dc/base/Src",
                    "observations": [
                        {"date": "2019", "value": 9.0},
                        {"date": "2020", "value": 10.0},
                        {"date": "2021", "value": 11.0},
                        {"date": "2022", "value": 12.0},
                    ],
                }
            ],
        }
    )
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/IND"]},
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    assert observations.truncated is True
    assert observations.series[0].entities[0].label == "India"
