from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.coverage import (
    BreadthDim,
    CoverageBare,
    CoverageBreadth,
    CoverageExact,
    Headline,
    HeadlineYear,
)
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate
from dfo_apis.search.retrieval.plans.coverage import (
    MEMBER_VARIABLES_LABEL,
    CoverageForm,
    answer_coverage,
    citable_source_ids,
    headline_from_coverage_index,
)
from dfo_apis.search.retrieval.plans.facet_election import merge_role_candidates
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanSeries,
    role_election,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    plan_standard,
    plan_years,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet, parse_ordered_facets
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.apis.search.support._harness import dimensions_of
from tests.apis.search.support._role_candidates import role_candidate

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# The graph names a provenance on every facet it serves; `select_facet` refuses one without.
_PROVENANCE = "dc/base/CoverageFixture"


def _facet(
    obs_count: int = 10,
    earliest: str = "2010",
    latest: str = "2024",
    dates: list[str] | None = None,
    provenance_id: str | None = _PROVENANCE,
    facet_id: str | None = "f1",
) -> Facet:
    return Facet(
        earliest_date=earliest,
        latest_date=latest,
        obs_count=obs_count,
        dates=tuple(dates or ()),
        provenance_id=provenance_id,
        facet_id=facet_id,
    )


def _one_series(facets: list[Facet]) -> dict[tuple[str, str], list[Facet]]:
    return {("sv", "country/KEN"): list(facets)}


def _series_each(facets: list[Facet]) -> dict[tuple[str, str], list[Facet]]:
    """The variables elect one group, so every facet sharing the first's id and provenance is
    served.
    """
    return {(f"sv{i}", "country/KEN"): [facet] for i, facet in enumerate(facets)}


def _served_each(facets: list[Facet], **form) -> object:
    series = tuple(
        PlanSeries(
            stat_var=f"sv{i}",
            role_tuple=(("observationAbout", "country/KEN"),),
            candidates=(facet,),
            group=(facet,),
        )
        for i, facet in enumerate(facets)
    )
    plan = PairPlan(
        share_latest_year=False,
        members=tuple(s.stat_var for s in series),
        years=None,
        series=series,
        declared=NO_DECLARED_POLICIES,
    )
    return answer_coverage(plan, CoverageForm(**form))


def _coverage(
    series: dict[tuple[str, str], list[Facet]],
    date_request: DateRequest | None = None,
    *,
    scope: bool = False,
    **form,
):
    stat_vars = list(dict.fromkeys(sv for sv, _entity in series))
    plan = plan_standard(
        series,
        share_latest_year=False,
        members=stat_vars,
        years=plan_years(date_request),
        scope=scope,
        declared=NO_DECLARED_POLICIES,
    )
    return answer_coverage(plan, CoverageForm(**form))


def _candidate(facet_id: str = "f1", latest: str | None = "2024") -> RoleFacetCandidate:
    return role_candidate(facet_id=facet_id, role_tuples=frozenset(), latest_date=latest)


def _one_index(candidates: list[RoleFacetCandidate]) -> dict[str, list[RoleFacetCandidate]]:
    return {"sv": list(candidates)}


def test_no_request_returns_coverage_exact() -> None:
    cov = _coverage(_one_series([_facet(obs_count=402), _facet(obs_count=18)]))
    assert isinstance(cov, CoverageExact)
    assert cov.kind == "exact"


def test_no_request_observation_count_is_sum_of_obs_count() -> None:
    facets = [_facet(obs_count=100), _facet(obs_count=200), _facet(obs_count=50)]
    cov = _coverage(_series_each(facets))
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 350


def test_no_request_window_is_none() -> None:
    cov = _coverage(_one_series([_facet(obs_count=402)]))
    assert isinstance(cov, CoverageExact)
    assert cov.window is None


def test_no_request_has_data_true_when_obs_present() -> None:
    cov = _coverage(_one_series([_facet(obs_count=402)]))
    assert cov.has_data is True


def test_no_request_dimensions_two() -> None:
    cov = _coverage(_one_series([_facet(obs_count=402)]))
    assert isinstance(cov, CoverageExact)
    assert len(dimensions_of(cov)) == 2


def test_concrete_window_full_cover_counts_all_dates() -> None:
    dates_in = ["2015", "2016", "2017", "2018", "2020"]
    facets = [_facet(obs_count=5, dates=dates_in)]
    req = DateRequest(window=TimeWindow(start_year=2010, end_year=2024), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 5


def test_a_range_states_the_years_it_serves() -> None:
    req = DateRequest(window=TimeWindow(start_year=2010, end_year=2024), latest=False)
    cov = _coverage(_one_series([_facet(obs_count=2, dates=["2015", "2016"])]), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.window == TimeWindow(start_year=2015, end_year=2016)


def test_concrete_window_full_cover_dimensions_two() -> None:
    req = DateRequest(window=TimeWindow(start_year=2010, end_year=2024), latest=False)
    cov = _coverage(_one_series([_facet(obs_count=2, dates=["2015", "2016"])]), date_request=req)
    assert len(dimensions_of(cov)) == 2


@pytest.mark.parametrize(
    ("dates", "obs_count", "window", "expected_count"),
    [
        pytest.param(
            ["2012", "2014", "2016", "2018", "2022"],
            5,
            TimeWindow(start_year=2014, end_year=2018),
            3,
            id="five-dates-three-in-window",
        ),
        pytest.param(
            ["2012", "2014", "2016"],
            3,
            TimeWindow(start_year=2014, end_year=2016),
            2,
            id="three-dates-two-in-window",
        ),
    ],
)
def test_partial_overlap(
    dates: list[str], obs_count: int, window: TimeWindow, expected_count: int
) -> None:
    req = DateRequest(window=window, latest=False)
    cov = _coverage(_one_series([_facet(obs_count=obs_count, dates=dates)]), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == expected_count
    assert cov.has_data is True
    assert len(dimensions_of(cov)) == 2


@pytest.mark.parametrize(
    ("dates", "obs_count"),
    [
        pytest.param(["2000", "2001", "2002"], 3, id="three-date-zero-count"),
        pytest.param(["2000"], 1, id="one-date-dimensions"),
    ],
)
def test_exclude_all_window(dates: list[str], obs_count: int) -> None:
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    cov = _coverage(_one_series([_facet(obs_count=obs_count, dates=dates)]), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 0
    assert len(dimensions_of(cov)) == 2
    obs_dim = next(d for d in dimensions_of(cov) if d.label == "observations")
    assert obs_dim.count == 0


def test_exclude_all_window_has_data_false() -> None:
    dates = ["2000", "2001"]
    facets = [_facet(obs_count=2, dates=dates)]
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert cov.has_data is False


def test_windowed_observations_dim_agrees_with_observation_count_not_lifetime_max() -> None:
    """Guards "observations: 33" beside observation_count 0 when no point is inside the window."""
    facets = [_facet(obs_count=33, dates=[str(y) for y in range(1970, 1970 + 33)])]
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 0
    obs_dim = next(d for d in dimensions_of(cov) if d.label == "observations")
    assert obs_dim.count == 0


def test_windowed_observations_dim_counts_the_richest_facet_in_window() -> None:
    facets = [
        _facet(obs_count=10, dates=["2010", "2011"]),
        _facet(obs_count=10, dates=["2016", "2017", "2018"]),
    ]
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    cov = _coverage(_series_each(facets), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 3
    obs_dim = next(d for d in dimensions_of(cov) if d.label == "observations")
    assert obs_dim.count == 3


def test_unwindowed_observations_dim_stays_lifetime_max() -> None:
    facets = [_facet(obs_count=34), _facet(obs_count=402), _facet(obs_count=18)]
    cov = _coverage(_series_each(facets))
    assert isinstance(cov, CoverageExact)
    obs_dim = next(d for d in dimensions_of(cov) if d.label == "observations")
    assert obs_dim.count == 402


def test_windowed_without_dates_observations_dim_stays_lifetime() -> None:
    facets = [_facet(obs_count=40, earliest="2010", latest="2020", dates=[])]
    req = DateRequest(window=TimeWindow(start_year=2012, end_year=2018), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageBreadth)
    obs_dim = next(d for d in dimensions_of(cov) if d.label == "observations")
    assert obs_dim.count == 40


def _one_provenance_facets(second_provenance: str) -> list[Facet]:
    return [
        _facet(
            obs_count=55,
            latest="2024",
            dates=[str(y) for y in range(1970, 2025)],
            provenance_id="prov-a",
            facet_id="f-long",
        ),
        _facet(
            obs_count=7,
            earliest="2020",
            latest="2026",
            dates=[str(y) for y in range(2020, 2027)],
            provenance_id=second_provenance,
            facet_id="f-short",
        ),
    ]


def test_latest_dates_a_series_by_its_joint_dispatch_groups_latest_point() -> None:
    """Both facets share provenance, method and unit, so `latest` dispatches both and reads 2026."""
    req = DateRequest(window=None, latest=True)
    cov = _coverage(_one_series(_one_provenance_facets("prov-a")), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.window == TimeWindow(start_year=2026, end_year=2026)
    assert cov.observation_count == 1


def test_latest_leaves_out_a_facet_of_another_provenance() -> None:
    req = DateRequest(window=None, latest=True)
    cov = _coverage(_one_series(_one_provenance_facets("prov-b")), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.window == TimeWindow(start_year=2024, end_year=2024)
    assert cov.observation_count == 1


def test_dateless_counts_the_points_the_joint_dispatch_group_collapses_to() -> None:
    """Materialise collapses the two facets to one row per date: 55 + 7 less the five shared years
    2020 to 2024 is 57.
    """
    cov = _coverage(_one_series(_one_provenance_facets("prov-a")))
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 57
    sources_dim = next(d for d in dimensions_of(cov) if d.label == "sources")
    assert sources_dim.count == 1


def test_latest_serves_one_period_across_the_read() -> None:
    facets = [
        _facet(obs_count=3, latest="2021", dates=["2019", "2020", "2021"]),
        _facet(obs_count=2, latest="2023", dates=["2022", "2023"]),
    ]
    req = DateRequest(window=None, latest=True)
    cov = _coverage(_series_each(facets), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.window == TimeWindow(start_year=2023, end_year=2023)
    assert cov.observation_count == 1


def test_latest_dimensions_two() -> None:
    facets = [_facet(obs_count=3, latest="2022", dates=["2022", "2020", "2021"])]
    req = DateRequest(window=None, latest=True)
    cov = _coverage(_one_series(facets), date_request=req)
    assert len(dimensions_of(cov)) == 2


def test_no_facets_returns_coverage_bare() -> None:
    cov = _coverage(_one_series([]))
    assert isinstance(cov, CoverageBare)


def test_no_facets_has_data_false() -> None:
    cov = _coverage(_one_series([]))
    assert cov.has_data is False


def test_default_labels_are_sources_and_observations() -> None:
    cov = _coverage(_one_series([_facet(obs_count=10)]))
    assert isinstance(cov, CoverageExact)
    dim_labels = [d.label for d in dimensions_of(cov)]
    assert dim_labels[0] == "sources"
    assert dim_labels[1] == "observations"


def test_sources_dim_count_equals_distinct_provenance_count() -> None:
    facets = [
        _facet(obs_count=100, provenance_id="prov-a"),
        _facet(obs_count=150, provenance_id="prov-a"),
        _facet(obs_count=200, provenance_id="prov-b"),
    ]
    cov = _served_each(facets)
    assert isinstance(cov, CoverageExact)
    sources_dim = next(d for d in dimensions_of(cov) if d.label == "sources")
    assert sources_dim.count == 2


def test_observations_dim_count_is_max_obs_count() -> None:
    facets = [_facet(obs_count=34), _facet(obs_count=402), _facet(obs_count=18)]
    cov = _coverage(_series_each(facets))
    assert isinstance(cov, CoverageExact)
    obs_dim = next(d for d in dimensions_of(cov) if d.label == "observations")
    assert obs_dim.count == 402


def test_devfinance_labels_donors_and_years() -> None:
    cov = _coverage(
        _one_series([_facet(obs_count=34)]),
        facet_label="donors",
        obs_label="years",
    )
    assert isinstance(cov, CoverageExact)
    dim_labels = {d.label for d in dimensions_of(cov)}
    assert "donors" in dim_labels
    assert "years" in dim_labels


def test_devfinance_donors_dim_count_equals_distinct_provenance_count() -> None:
    facets = [
        _facet(obs_count=100, provenance_id="prov-a"),
        _facet(obs_count=75, provenance_id="prov-a"),
        _facet(obs_count=200, provenance_id="prov-b"),
        _facet(obs_count=50, provenance_id="prov-c"),
    ]
    cov = _served_each(facets, facet_label="donors", obs_label="years")
    assert isinstance(cov, CoverageExact)
    donors_dim = next(d for d in dimensions_of(cov) if d.label == "donors")
    assert donors_dim.count == 3


def test_devfinance_years_dim_count_is_max_obs_count() -> None:
    facets = [_facet(obs_count=34), _facet(obs_count=402), _facet(obs_count=18)]
    cov = _coverage(_series_each(facets), facet_label="donors", obs_label="years")
    assert isinstance(cov, CoverageExact)
    years_dim = next(d for d in dimensions_of(cov) if d.label == "years")
    assert years_dim.count == 402


def test_three_facets_sharing_one_provenance_report_one_source() -> None:
    facets = [
        _facet(obs_count=10, provenance_id="prov-a"),
        _facet(obs_count=20, provenance_id="prov-a"),
        _facet(obs_count=30, provenance_id="prov-a"),
    ]
    cov = _coverage(_one_series(facets))
    assert isinstance(cov, CoverageExact)
    sources_dim = next(d for d in dimensions_of(cov) if d.label == "sources")
    assert sources_dim.count == 1
    assert cov.observation_count == 60  # obs_count still sums across all three


def test_sources_and_observations_count_only_the_served_facet() -> None:
    """One series serves its most observed facet, so a passed-over source counts for nothing."""
    facets = [
        _facet(obs_count=200, provenance_id="prov-a", facet_id="fa"),
        _facet(obs_count=3, provenance_id="prov-b", facet_id="fb"),
    ]
    cov = _coverage(_one_series(facets))
    assert isinstance(cov, CoverageExact)
    sources_dim = next(d for d in dimensions_of(cov) if d.label == "sources")
    assert sources_dim.count == 1
    assert cov.observation_count == 200


def test_a_facet_without_provenance_id_serves_and_cites_no_source() -> None:
    facets = [_facet(obs_count=10, provenance_id=None), _facet(obs_count=5, provenance_id="prov-a")]
    cov = _served_each(facets)
    assert isinstance(cov, CoverageExact)
    assert citable_source_ids(facets) == ["prov-a"]
    sources_dim = next(d for d in dimensions_of(cov) if d.label == "sources")
    assert sources_dim.count == 1
    assert cov.observation_count == 15


def _usd_facet(facet_id: str, provenance_id: str | None, years: range) -> Facet:
    dates = [str(y) for y in years]
    return Facet(
        facet_id=facet_id,
        provenance_id=provenance_id,
        unit="USD",
        obs_count=len(dates),
        earliest_date=dates[0],
        latest_date=dates[-1],
        dates=tuple(dates),
    )


@pytest.mark.parametrize(
    ("date_request", "served_points"),
    [
        (DateRequest(window=TimeWindow(start_year=2015, end_year=2019), latest=False), 5),
        (None, 10),
        (DateRequest(window=None, latest=True), 1),
    ],
    ids=["range", "dateless", "latest"],
)
def test_a_filter_that_removes_nothing_leaves_the_count_unchanged(
    date_request: DateRequest | None, served_points: int
) -> None:
    """`fB` is passed over, so the narrowed count is the served facet's, never the pool's."""
    fa = _usd_facet("fA", "prov/A", range(2010, 2020))
    fb = _usd_facet("fB", "prov/B", range(2012, 2020))
    series = {("sv", "country/KEN"): [fa, fb]}
    plan = plan_standard(
        series,
        share_latest_year=False,
        members=["sv"],
        years=plan_years(date_request),
        declared=NO_DECLARED_POLICIES,
    )
    unfiltered = answer_coverage(plan, CoverageForm())

    narrowed = answer_coverage(plan.narrowed(lambda _sv, f: f.unit == "USD"), CoverageForm())

    assert isinstance(unfiltered, CoverageExact) and isinstance(narrowed, CoverageExact)
    assert unfiltered.observation_count == narrowed.observation_count == served_points
    assert dimensions_of(narrowed) == dimensions_of(unfiltered)


def test_a_series_whose_top_facet_has_no_provenance_serves_it() -> None:
    """`fX` names no import and is read by its facet id; Ethiopia's series ends in 2020, before the
    variable's latest period, 2024.
    """
    kept = _usd_facet("fA", "prov/A", range(2010, 2021))
    series = {
        ("sv", "country/KEN"): [_usd_facet("fX", None, range(2000, 2025)), kept],
        ("sv", "country/ETH"): [_usd_facet("fX", None, range(2000, 2021)), kept],
    }

    cov = _coverage(series, date_request=DateRequest(window=None, latest=True))

    assert isinstance(cov, CoverageExact)
    assert cov.window == TimeWindow(start_year=2024, end_year=2024)
    assert cov.observation_count == 1


def test_a_scope_range_elects_the_facet_inside_the_window() -> None:
    """Ranking inside 2015 to 2020 elects `fB`; over whole histories `fA` would win and report no
    data.
    """
    fa = _usd_facet("fA", "dc/base/A", range(1990, 2011))
    fb = _usd_facet("fB", "dc/base/B", range(2015, 2021))
    series = {
        ("sv", "country/A"): [fa, fb],
        ("sv", "country/B"): [fa, fb],
        ("sv", "country/C"): [fa],
    }
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)

    cov = _coverage(series, date_request=req, facet_label="countries", scope=True)

    assert isinstance(cov, CoverageExact)
    assert (cov.has_data, cov.observation_count) == (True, 12)


def test_windowed_without_dates_keeps_family_dimensions() -> None:
    facets = [_facet(obs_count=5, dates=[]), _facet(obs_count=3, dates=[])]
    req = DateRequest(window=TimeWindow(start_year=2012, end_year=2018), latest=False)
    cov = _coverage(_one_series(facets), facet_label="donors", obs_label="years", date_request=req)
    assert isinstance(cov, CoverageBreadth)
    assert {d.label for d in cov.dimensions} == {"donors", "years"}


def test_windowed_without_dates_degrades_to_breadth() -> None:
    facets = [_facet(obs_count=40, earliest="2010", latest="2020", dates=[])]
    req = DateRequest(window=TimeWindow(start_year=2012, end_year=2018), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageBreadth)
    assert cov.has_data is True
    assert cov.window == TimeWindow(start_year=2012, end_year=2018)


def test_incomplete_dates_breadth_keeps_lifetime_has_data() -> None:
    facets = [
        Facet(
            earliest_date="2000",
            latest_date="2020",
            obs_count=3,
            dates=["2000"],
            dates_complete=False,
            facet_id="f1",
            provenance_id=_PROVENANCE,
        )
    ]
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)

    cov = _coverage(_one_series(facets), date_request=req)

    assert isinstance(cov, CoverageBreadth)
    assert cov.has_data is True


def test_latest_without_dates_degrades_to_breadth() -> None:
    facets = [_facet(obs_count=40, latest="2023", dates=[])]
    req = DateRequest(window=None, latest=True)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageBreadth)


def test_partial_dates_missing_degrades_to_breadth() -> None:
    facets = [
        _facet(obs_count=2, dates=["2015", "2016"]),
        _facet(obs_count=9, dates=[]),
    ]
    req = DateRequest(window=TimeWindow(start_year=2014, end_year=2018), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageBreadth)


def test_windowed_with_dates_stays_exact() -> None:
    facets = [_facet(obs_count=3, dates=["2012", "2015", "2030"])]
    req = DateRequest(window=TimeWindow(start_year=2010, end_year=2020), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 2  # 2012, 2015 inside, 2030 outside


def test_zero_obs_facets_without_dates_stay_exact() -> None:
    facets = [_facet(obs_count=2, dates=["2015"]), _facet(obs_count=0, dates=[])]
    req = DateRequest(window=TimeWindow(start_year=2010, end_year=2020), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.observation_count == 1


def test_window_on_exact_is_concrete_time_window() -> None:
    req = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    cov = _coverage(_one_series([_facet(obs_count=5, dates=["2016", "2018"])]), date_request=req)
    assert isinstance(cov, CoverageExact)
    assert cov.window == TimeWindow(start_year=2016, end_year=2018)


def test_sources_dim_count_after_facet_id_merge_excludes_an_id_less_block() -> None:
    facets_raw = [
        {"facetId": "A", "obsCount": 1, "earliestDate": "2020", "latestDate": "2020"},
        {"facetId": "A", "obsCount": 1, "earliestDate": "2021", "latestDate": "2021"},
        {"facetId": "B", "obsCount": 1, "earliestDate": "2020", "latestDate": "2020"},
        {"obsCount": 1, "earliestDate": "2022", "latestDate": "2022"},
    ]
    top_facets_map = {
        "A": {"provenanceId": "prov-a"},
        "B": {"provenanceId": "prov-b"},
    }
    facets = parse_ordered_facets(facets_raw, top_facets_map, with_dates=True)
    assert len(facets) == 3  # two merged-by-id facets plus the id-less block

    cov = _served_each(facets)

    assert isinstance(cov, CoverageExact)
    sources_dim = next(d for d in dimensions_of(cov) if d.label == "sources")
    assert sources_dim.count == 2


def test_windowed_duplicate_facet_id_with_undated_block_stays_breadth() -> None:
    facets = parse_ordered_facets(
        [
            {
                "facetId": "A",
                "obsCount": 1,
                "earliestDate": "2020",
                "latestDate": "2020",
                "observations": [{"date": "2020", "value": 1.0}],
            },
            {
                "facetId": "A",
                "obsCount": 2,
                "earliestDate": "2021",
                "latestDate": "2022",
            },
        ],
        {"A": {"provenanceId": _PROVENANCE}},
        with_dates=True,
    )
    assert len(facets) == 1
    assert facets[0].obs_count == 3
    assert facets[0].dates == ("2020",)
    assert facets[0].dates_complete is False

    req = DateRequest(window=TimeWindow(start_year=2020, end_year=2022), latest=False)
    cov = _coverage(_one_series(facets), date_request=req)

    assert isinstance(cov, CoverageBreadth)


def _bulk_plan(years, candidates: list[RoleFacetCandidate]) -> BulkPlan:
    merged = merge_role_candidates(_one_index(candidates), ["sv"])
    facet_id, selected, _unserved, _continuing = role_election(
        merged, members=["sv"], read_years=None, declared=NO_DECLARED_POLICIES
    )
    return BulkPlan(
        members=("sv",),
        years=years,
        facet_id=facet_id,
        selected=selected,
        candidates=merged,
        declared=NO_DECLARED_POLICIES,
    )


def _pairs(latest: str, counts: dict[str, int]) -> RoleFacetCandidate:
    return role_candidate(
        facet_id="f1",
        role_tuples={(("debtor", dcid),): n for dcid, n in counts.items()},
        latest_date=latest,
        provenance_id=_PROVENANCE,
    )


def test_bulk_coverage_counts_the_elected_facet_across_every_pair() -> None:
    cov = answer_coverage(
        _bulk_plan(None, [_pairs("2024", {"A": 4, "B": 2, "C": 1})]), CoverageForm(variables=True)
    )

    assert isinstance(cov, CoverageExact)
    assert (cov.observation_count, cov.window) == (7, None)
    assert dimensions_of(cov) == [
        BreadthDim(label="sources", count=1),
        BreadthDim(label="observations", count=4),
        BreadthDim(label=MEMBER_VARIABLES_LABEL, count=1),
    ]


def test_bulk_coverage_under_latest_names_the_elected_facets_latest_year() -> None:
    cov = answer_coverage(_bulk_plan("latest", [_pairs("2022", {"A": 1})]), CoverageForm())

    assert cov.window == TimeWindow(start_year=2022, end_year=2022)


def test_bulk_coverage_carries_the_plans_range() -> None:
    window = TimeWindow(start_year=2015, end_year=2020)
    cov = answer_coverage(_bulk_plan(window, [_pairs("2024", {"A": 1})]), CoverageForm())

    assert cov.window == window


def test_bulk_coverage_without_a_facet_serves_nothing() -> None:
    cov = answer_coverage(_bulk_plan("latest", []), CoverageForm())

    assert isinstance(cov, CoverageExact)
    assert (cov.has_data, cov.observation_count, cov.window) == (False, 0, None)


def test_a_discovered_bulk_scope_counts_the_members_it_serves() -> None:
    cov = answer_coverage(
        _bulk_plan(None, [_pairs("2024", {"A": 4, "B": 2})]),
        CoverageForm(variables=True, open_axis=("recipients", "recipient")),
    )

    assert isinstance(cov, CoverageBreadth)
    assert dimensions_of(cov) == [
        BreadthDim(label="recipients", count=2),
        BreadthDim(label="sources", count=1),
        BreadthDim(label=MEMBER_VARIABLES_LABEL, count=1),
    ]


def test_the_variables_dimension_follows_the_two_count_dimensions() -> None:
    cov = _coverage(
        {("sv1", "country/KEN"): [_facet(obs_count=100)], ("sv2", "country/KEN"): [_facet()]},
        variables=True,
    )
    assert isinstance(cov, CoverageExact)
    assert [d.label for d in dimensions_of(cov)] == ["sources", "observations", "variables"]
    assert dimensions_of(cov)[-1].count == 2


def test_the_variables_dimension_counts_only_served_stat_vars() -> None:
    cov = _coverage(
        {
            ("sv1", "country/KEN"): [_facet(obs_count=1)],
            ("sv2", "country/KEN"): [_facet(obs_count=1, facet_id=None)],
        },
        variables=True,
    )
    assert dimensions_of(cov)[-1] == BreadthDim(label=MEMBER_VARIABLES_LABEL, count=1)


_ROLE_DCID_BY_COVERAGE_ROLE = {"donor": "financingProvider", "recipient": "financingRecipient"}

# V1 has two rows active in 2024 and one only in 2010.
_HEADLINE_ROWS = [
    ("V1", "f1", "KEN", "USA", [2020, 2024]),
    ("V1", "f2", "FRA", "USA", [2024]),
    ("V1", "f3", "DEU", "GBR", [2010]),
]
_HEADLINE_ROLE_NAMES = {"V1": RoleNames(donor="financingProvider", recipient="financingRecipient")}
_EVERY_HEADLINE_FACET = [("V1", facet_id, None, None) for facet_id in ("f1", "f2", "f3")]


def _headline_index():
    return build_coverage_index(_HEADLINE_ROWS, role_names=_HEADLINE_ROLE_NAMES)


def test_headline_from_coverage_index_explicit_year_matching_latest_is_named() -> None:
    req = DateRequest(window=TimeWindow(start_year=2024, end_year=2024), latest=False)
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=req,
    )
    assert headline is not None
    assert headline.year == 2024
    assert headline.year_named is True


def test_headline_from_coverage_index_explicit_year_before_the_latest_is_named() -> None:
    req = DateRequest(window=TimeWindow(start_year=2020, end_year=2020), latest=False)
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=req,
        first_year=2020,
        last_year=2020,
    )
    assert headline is not None
    assert headline.year == 2020
    assert headline.year_named is True


def test_headline_from_coverage_index_dateless_request_is_not_named() -> None:
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=None,
    )
    assert headline is not None
    assert headline.year_named is False


def test_headline_from_coverage_index_latest_request_is_not_named() -> None:
    req = DateRequest(window=None, latest=True)
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=req,
    )
    assert headline is not None
    assert headline.year_named is False


@pytest.mark.parametrize(
    ("window", "year", "observations"),
    [
        (TimeWindow(start_year=2010, end_year=2024), 2024, 2),
        (TimeWindow(start_year=2015, end_year=2020), 2020, 1),
        (TimeWindow(start_year=2015), 2024, 2),
        (TimeWindow(end_year=2020), 2020, 1),
        (TimeWindow(start_year=2020, end_year=2020), 2020, 1),
    ],
)
def test_headline_from_coverage_index_carries_the_years_the_request_names(
    window, year, observations
) -> None:
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=DateRequest(window=window, latest=False),
        first_year=window.start_year,
        last_year=window.end_year,
    )
    assert headline is not None
    assert headline.year == year
    assert headline.year_named is True
    assert headline.named_window == window
    assert headline.observations == observations


@pytest.mark.parametrize("date_request", [None, DateRequest(window=None, latest=True)])
def test_headline_from_coverage_index_names_no_window_without_one(date_request) -> None:
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=date_request,
    )
    assert headline is not None
    assert headline.year_named is False
    assert headline.named_window is None


def test_headline_from_coverage_index_role_counts_and_observations_series() -> None:
    """Donors {KEN, FRA} give 2; recipient USA is shared, giving 1."""
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=None,
    )
    assert headline is not None
    assert headline.observations == 2
    assert headline.series == 2
    assert headline.role_counts == {"financingProvider": 2, "financingRecipient": 1}


def test_a_plain_dump_of_a_headline_leaves_the_counts_beside_its_year_out() -> None:
    headline = Headline(
        year=2025,
        year_named=False,
        observations=1,
        series=1,
        role_counts={},
        recent_years=[HeadlineYear(year=2025, observations=1, series=1, role_counts={})],
        recent_parties={2025: {"origin": 1}},
    )
    assert "recent_parties" not in headline.model_dump()
    dumped = headline.model_dump(context=ROW_IDENTITY_CONTEXT)
    assert dumped["recent_parties"] == {"2025": {"origin": 1}}


def test_headline_from_coverage_index_multi_role_dcid_mapping_omits_unmapped_role() -> None:
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role={"donor": "financingProvider"},
        served=_EVERY_HEADLINE_FACET,
        date_request=None,
    )
    assert headline is not None
    assert headline.role_counts == {"financingProvider": 2}


def test_headline_counts_only_the_served_facets() -> None:
    """Leaving out f2 drops its 2024 row; leaving out f1 too lets f3's 2010 row date the headline."""
    served_f1_f3 = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=[("V1", "f1", None, None), ("V1", "f3", None, None)],
        date_request=None,
    )
    assert served_f1_f3 is not None
    assert (served_f1_f3.year, served_f1_f3.series) == (2024, 1)

    served_f3 = headline_from_coverage_index(
        _headline_index(),
        variables=["V1"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=[("V1", "f3", None, None)],
        date_request=None,
    )
    assert served_f3 is not None
    assert (served_f3.year, served_f3.series) == (2010, 1)


def test_headline_counts_a_facet_only_for_the_pair_that_serves_it() -> None:
    """A mask keyed by variable alone would count all four rows; keyed by pair it counts two."""
    index = build_coverage_index(
        [
            ("V1", "f-A", ABSENT_ENTITY, "KEN", [2024]),
            ("V1", "f-B", ABSENT_ENTITY, "KEN", [2024]),
            ("V1", "f-A", ABSENT_ENTITY, "NOR", [2024]),
            ("V1", "f-B", ABSENT_ENTITY, "NOR", [2024]),
        ],
        role_names={"V1": RoleNames(donor=None, recipient="debtor")},
    )
    headline = headline_from_coverage_index(
        index,
        variables=["V1"],
        bound={"recipient": frozenset({"KEN", "NOR"})},
        role_dcid_by_coverage_role={"recipient": "debtor"},
        served=[("V1", "f-A", "KEN", None), ("V1", "f-B", "NOR", None)],
        date_request=None,
    )
    assert headline is not None
    assert (headline.year, headline.series, headline.observations) == (2024, 2, 2)


def test_headline_from_coverage_index_no_survivors_returns_none() -> None:
    headline = headline_from_coverage_index(
        _headline_index(),
        variables=["nonexistent-variable"],
        bound={},
        role_dcid_by_coverage_role=_ROLE_DCID_BY_COVERAGE_ROLE,
        served=_EVERY_HEADLINE_FACET,
        date_request=None,
    )
    assert headline is None
