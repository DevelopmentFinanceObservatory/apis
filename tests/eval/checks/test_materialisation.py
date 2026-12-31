"""The materialisation check: breadth, observation counts, coverage and graph errors."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import pytest

from dfo_apis.stores.specs.definition import public_definition
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import SeriesSelection
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.release.serving.coverage_loader import CoverageArtifactError
from search.eval.checks import CHECKS, MODAL_ONLY_CHECKS, Result, Verdict
from search.eval.gate import Observation, Outcome, judge
from tests.eval.checks.conftest import (
    failing_members,
    make_case,
    panel,
    panel_context,
    refusing_members,
)
from tests.eval.conftest import RaisingGraphClient, StubGraphClient

PASS, FAIL, NA, U = Verdict.PASS, Verdict.FAIL, Verdict.NA, Verdict.UNVERIFIABLE
DEFINITE = make_case({"definite": {}})


type Answer = tuple[dict[str, Any], dict[str, Any], Sequence[str]]
"""An answer, the definition of the dataset its parts name, and the StatVars that serves."""


class Coverage:
    """A coverage service serving `snapshots()` on each read."""

    def __init__(self, snapshots):
        self.snapshots = snapshots

    def snapshot(self):
        return self.snapshots()


def check(answer: Answer, *, graph=None, coverage=None, case=DEFINITE, members=None) -> Result:
    body, definition, stat_vars = answer
    ctx = panel_context(
        graph=graph if graph is not None else StubGraphClient(),
        coverage=Coverage(coverage) if coverage is not None else None,
        datasets=lambda key: {"id": key, "kind": "base", "definition": definition},
        members=members or (lambda key, definition: list(stat_vars)),
    )
    return CHECKS["materialisation"](case, body, ctx)


def test_materialisation_is_the_one_modal_only_check():
    assert set(MODAL_ONLY_CHECKS) == {"materialisation"}


@pytest.mark.parametrize(
    ("case", "verdict"),
    [
        (make_case({"candidates": {}}), NA),
        # A definite-only expectation asserts the check, which the candidates status skips.
        (DEFINITE, Verdict.UNREACHED),
    ],
)
def test_materialisation_skips_candidates(case, verdict):
    assert check((panel("weo-034"), {}, ()), case=case).verdict == verdict


@pytest.mark.parametrize(
    ("expect", "verdict", "parts"),
    [
        # A mixed block asserts the check on the definite parts of a mixed answer.
        ({"mixed": {}}, Verdict.UNREACHED, None),
        ({"parts": [{"definite": {}}, {"definite": {}}]}, Verdict.UNREACHED, {0, 1}),
        ({"parts": [{"no_data": {}}, {"candidates": {}}]}, NA, None),
    ],
    ids=["mixed", "parts", "parts-unasserted"],
)
def test_materialisation_is_unreached_where_a_definite_or_mixed_block_goes_unpaired(
    expect, verdict, parts
):
    """crs-013 returns one no-data part."""
    result = check((panel("crs-013"), {}, ()), case=make_case(expect))
    assert result.verdict == verdict
    assert (set(result.parts) if result.parts is not None else None) == parts


_WDI = "dc/base/WorldDevelopmentIndicators"
_UN = "dc/base/UN_WorldPopulationProspects"


def _facet(
    facet_id: str,
    years: range | list[int],
    *,
    provenance: str | None = _WDI,
    method: str | None = None,
    unit: str | None = None,
    period: str | None = None,
) -> Facet:
    dates = tuple(str(year) for year in years)
    return Facet(
        obs_count=len(dates),
        earliest_date=min(dates),
        latest_date=max(dates),
        facet_id=facet_id,
        provenance_id=provenance,
        measurement_method=method,
        unit=unit,
        observation_period=period,
        dates=dates,
    )


def _exact_response(
    count: int,
    *,
    facets: dict | None = None,
    window: tuple[int, int] = (1900, 2100),
    requested: dict | None = None,
    stat_vars: tuple[str, ...] = ("sv1",),
    entities: tuple[str, ...] = ("country/ETH",),
) -> Answer:
    """A definite answer stating `count` rows inside `window` for `stat_vars` at `entities`,
    whose dataset binds `facets` (World Development Indicators by default)."""
    definition = {
        "identity_version": 2,
        "roles": {"place": list(entities)},
        "facets": {"provenance": _WDI} if facets is None else facets,
        **({"window": requested} if requested else {}),
    }
    return _answer(count, window, served=len(stat_vars)), definition, stat_vars


def _answer(
    count: int, window: tuple[int, int], *, served: int, release: str | None = None
) -> dict[str, Any]:
    part = {
        "status": "definite",
        "dataset": {"id": "spec_counted"},
        "members": {"served": served},
        "coverage": {
            "kind": "exact",
            "from": window[0],
            "to": window[1],
            "rows": count,
            "rows_exact": True,
        },
    }
    return {
        "release": release or current_release().release_id,
        "status": "definite",
        "parts": [part],
    }


def _score(resp: Answer, facets: dict[tuple[str, str], list[Facet]]) -> Result:
    return check(resp, graph=StubGraphClient(facets=facets))


_ETH = ("sv1", "country/ETH")
_KEN = ("sv1", "country/KEN")
_TWO_SOURCES = {
    _ETH: [
        _facet("f-wdi", range(2010, 2020)),
        _facet("f-un", range(2010, 2020), provenance=_UN),
    ]
}


def test_materialisation_exact_counts_the_stated_source_alone():
    """Two sources hold ten observations each and the answer serves one: ten, not twenty."""
    ev = _score(_exact_response(10), _TWO_SOURCES)
    assert ev.verdict == PASS, ev.detail
    assert "observed=10," in ev.detail


def test_materialisation_exact_fails_an_answer_counting_every_source():
    ev = _score(_exact_response(20), _TWO_SOURCES)
    assert ev.verdict == FAIL
    assert "count mismatch: observed=10, expected=20" in ev.detail


def test_materialisation_exact_counts_the_other_source_when_stated():
    """The count follows the provenance the answer states, whichever facet is larger."""
    facets = {
        _ETH: [
            _facet("f-wdi", range(2000, 2020)),
            _facet("f-un", range(2010, 2020), provenance=_UN),
        ]
    }
    stated = {"provenance": _UN}
    assert _score(_exact_response(10, facets=stated), facets).verdict == PASS
    assert _score(_exact_response(20, facets=stated), facets).verdict == FAIL


def test_materialisation_exact_counts_a_declared_dataset_over_every_member():
    """An answer states a declared dataset's id, and the graph serves its series under the
    member provenances (`tests.data_tools.materialise._ledger`), so the count reads each facet as its
    dataset and sums both members."""
    from tests.data_tools.materialise._ledger import LEDGER, NORTH, SOUTH, bound_ledger_index

    facets = {
        _ETH: [
            _facet("f-north", range(2000, 2010), provenance=NORTH),
            _facet("f-south", range(2010, 2020), provenance=SOUTH),
            _facet("f-wdi", range(1990, 2020)),
        ]
    }
    stated = {"provenance": LEDGER}

    with bound_ledger_index():
        assert _score(_exact_response(20, facets=stated), facets).verdict == PASS
        assert _score(_exact_response(10, facets=stated), facets).verdict == FAIL


@pytest.mark.unbound_release
def test_materialisation_exact_with_no_release_bound_is_unverifiable():
    answer = _answer(10, (1900, 2100), served=1, release="a" * 64)
    ev = _score((answer, {"roles": {"place": ["country/ETH"]}}, ("sv1",)), _TWO_SOURCES)
    assert ev.verdict == U


def test_materialisation_exact_counts_overlapping_dates_of_one_group_once():
    """Two facets of one group at one observation period share 2015 to 2019: the series
    holds fifteen dates, not twenty."""
    facets = {
        _ETH: [
            _facet("f-annual", range(2005, 2020), period="P1Y"),
            _facet("f-other", range(2015, 2020), period="P1Y"),
        ]
    }
    ev = _score(_exact_response(15), facets)
    assert ev.verdict == PASS, ev.detail
    assert "observed=15," in ev.detail
    assert _score(_exact_response(20), facets).verdict == FAIL


def test_materialisation_exact_counts_one_observation_period_of_a_group():
    """A dispatch serves a series at one observation period. WHO antenatal care coverage
    at Nigeria holds four facets of one source and unit at four periods; the answer serves
    the P6Y facet's five points, which no union of the four (ten dates) states."""
    facets = {
        _ETH: [
            _facet("f-p4y", [1999, 2024], period="P4Y"),
            _facet("f-p3y", [2011, 2021], period="P3Y"),
            _facet("f-p6y", [1990, 2003, 2008, 2013, 2018], period="P6Y"),
            _facet("f-p5y", [2017], period="P5Y"),
        ]
    }
    ev = _score(_exact_response(5), facets)
    assert ev.verdict == PASS, ev.detail
    assert "observed=5," in ev.detail
    assert _score(_exact_response(10), facets).verdict == FAIL


def test_materialisation_exact_counts_inside_the_window():
    window = (2015, 2017)
    ev = _score(_exact_response(3, window=window), _TWO_SOURCES)
    assert ev.verdict == PASS, ev.detail
    assert "observed=3," in ev.detail
    assert _score(_exact_response(10, window=window), _TWO_SOURCES).verdict == FAIL


def test_materialisation_exact_matches_method_and_unit():
    """A bound method and unit select the facets carrying both."""
    facets = {
        _ETH: [
            _facet("f-usd", range(2000, 2012), method="Estimate", unit="USD"),
            _facet("f-lcu", range(2000, 2030), method="Estimate", unit="LCU"),
            _facet("f-bare", range(2000, 2007)),
        ]
    }
    stated = {"provenance": _WDI, "measurement_method": "Estimate", "unit": "USD"}
    ev = _score(_exact_response(12, facets=stated), facets)
    assert ev.verdict == PASS, ev.detail
    assert "observed=12," in ev.detail


def test_materialisation_exact_sums_series_and_counts_nothing_where_the_source_is_absent():
    """Kenya holds the stated source and Ethiopia holds another alone, so Ethiopia adds
    nothing."""
    facets = {
        _KEN: [
            _facet("f-wdi", range(2000, 2030)),
            _facet("f-un", range(1990, 2030), provenance=_UN),
        ],
        _ETH: [_facet("f-un", range(1990, 2030), provenance=_UN)],
    }
    resp = _exact_response(30, entities=("country/KEN", "country/ETH"))
    ev = _score(resp, facets)
    assert ev.verdict == PASS, ev.detail
    assert "observed=30," in ev.detail


@pytest.mark.parametrize(
    ("stat_vars", "window", "observed"),
    [
        pytest.param(("sv1",), (2022, 2023), 1, id="ethiopia-ends-before-the-statvar"),
        pytest.param(("sv1", "sv2"), (2022, 2023), 1, id="one-period-across-statvars"),
    ],
)
def test_materialisation_exact_latest_counts_the_series_reaching_their_statvars_period(
    stat_vars: tuple[str, ...], window: tuple[int, int], observed: int
):
    """Under `latest` the read serves the newest stated period across its StatVars, one
    point from each series reaching it: sv1 reaches 2023 at Kenya alone, so sv2, which
    reaches 2022 at both, serves nothing."""
    facets = {
        _KEN: [
            _facet("f-wdi", range(2000, 2024)),
            _facet("f-un", range(2000, 2026), provenance=_UN),
        ],
        _ETH: [_facet("f-wdi", range(2000, 2023))],
        ("sv2", "country/ETH"): [_facet("f-wdi", range(2000, 2023))],
        ("sv2", "country/KEN"): [_facet("f-wdi", range(2000, 2023))],
    }
    entities = ("country/KEN", "country/ETH")
    resp = _exact_response(
        observed,
        window=window,
        requested={"kind": "latest"},
        stat_vars=stat_vars,
        entities=entities,
    )
    ev = _score(resp, facets)
    assert ev.verdict == PASS, ev.detail
    assert f"observed={observed}," in ev.detail


def test_materialisation_exact_latest_counts_nothing_outside_the_window():
    """The latest period is 2023, which a window ending in 2022 leaves out."""
    resp = _exact_response(2, window=(2022, 2022), requested={"kind": "latest"})
    ev = _score(resp, {_ETH: [_facet("f-wdi", range(2000, 2024))]})
    assert ev.verdict == FAIL
    assert "count mismatch: observed=0, expected=2" in ev.detail


def test_materialisation_exact_range_counts_every_date_in_the_window():
    """The same window read as a range holds Kenya's two dates and Ethiopia's one."""
    facets = {
        _KEN: [_facet("f-wdi", range(2000, 2024))],
        _ETH: [_facet("f-wdi", range(2000, 2023))],
    }
    resp = _exact_response(3, window=(2022, 2023), entities=("country/KEN", "country/ETH"))
    ev = _score(resp, facets)
    assert ev.verdict == PASS, ev.detail
    assert "observed=3," in ev.detail


@pytest.mark.parametrize(
    ("estimates", "window", "observed"),
    [
        pytest.param(_WDI, (2015, 2027), 13, id="estimates-continue-past-the-series-end"),
        pytest.param(_WDI, (2015, 2024), 10, id="series-reaches-the-window-end"),
        pytest.param(_UN, (2015, 2027), 10, id="another-sources-estimates-continue-nothing"),
    ],
)
def test_materialisation_exact_counts_the_estimates_continuing_a_series(
    estimates: str, window: tuple[int, int], observed: int
):
    """Kenya's reported series runs to 2024 and an `Estimated` facet to 2030. The answer
    states no method, and serves the estimates of the reported series' own source after
    2024 inside its window, so 2015 to 2027 counts ten reported years and three
    estimated ones."""
    facets = {
        _KEN: [
            _facet("f-wdi", range(2000, 2025)),
            _facet("f-est", range(2020, 2031), provenance=estimates, method="Estimated"),
        ]
    }
    resp = _exact_response(observed, window=window, entities=("country/KEN",))
    ev = _score(resp, facets)
    assert ev.verdict == PASS, ev.detail
    assert f"observed={observed}," in ev.detail


def test_materialisation_exact_counts_another_member_s_estimates_continuing_a_series():
    """Kenya's reported Ledger series is held by one member to 2024 and the other member's
    `Estimated` facet runs to 2030. Both read as the Ledger dataset, as in a mint, so the
    estimates continue the series: 2015 to 2027 counts ten reported years and three
    estimated ones."""
    from tests.data_tools.materialise._ledger import LEDGER, NORTH, SOUTH, bound_ledger_index

    facets = {
        _KEN: [
            _facet("f-north", range(2000, 2025), provenance=NORTH),
            _facet("f-south", range(2020, 2031), provenance=SOUTH, method="Estimated"),
        ]
    }
    resp = _exact_response(
        13,
        facets={"provenance": LEDGER},
        window=(2015, 2027),
        entities=("country/KEN",),
    )

    with bound_ledger_index():
        ev = _score(resp, facets)

    assert ev.verdict == PASS, ev.detail
    assert "observed=13," in ev.detail


_PER_SERIES: dict[str, str] = {}
"""The facets of a definition that binds no axis, so each series is read from its own source."""


def test_materialisation_exact_per_series_axis_admits_either_group():
    """A definition binding no axis admits every facet, so a series holding two groups serves
    either group's count and nothing between them."""
    facets = {
        _ETH: [
            _facet("f-wdi", range(2000, 2040)),
            _facet("f-un", range(2000, 2080), provenance=_UN),
        ]
    }
    for count in (40, 80):
        ev = _score(_exact_response(count, facets=_PER_SERIES), facets)
        assert ev.verdict == PASS, ev.detail
        assert f"observed={count}, expected={count} (within 5%), nearest of 2" in ev.detail
    for count, nearest in ((30, 40), (60, 40), (120, 80)):
        ev = _score(_exact_response(count, facets=_PER_SERIES), facets)
        assert ev.verdict == FAIL
        assert f"count mismatch: observed={nearest}, expected={count}" in ev.detail


def test_materialisation_exact_per_series_checks_the_totals_one_group_per_series_gives():
    """Two places each hold a 10-point and a 50-point group, so one group per place totals
    20, 60 or 100. A count of 40 or 80 lies between them and fails."""
    two_groups = [
        _facet("f-wdi", range(2000, 2010)),
        _facet("f-un", range(2000, 2050), provenance=_UN),
    ]
    facets = {_ETH: two_groups, _KEN: two_groups}
    entities = ("country/ETH", "country/KEN")
    for count in (20, 60, 100):
        ev = _score(_exact_response(count, facets=_PER_SERIES, entities=entities), facets)
        assert ev.verdict == PASS, ev.detail
        assert f"observed={count}, expected={count} (within 5%), nearest of 3" in ev.detail
    for count in (40, 80):
        ev = _score(_exact_response(count, facets=_PER_SERIES, entities=entities), facets)
        assert ev.verdict == FAIL
        assert f"count mismatch: observed={count - 20}, expected={count}" in ev.detail


def test_materialisation_exact_per_series_applies_the_tolerance_around_each_total():
    """The 5% tolerance applies around each reachable total: 62 is within 3.1 of 60, and 64
    is 4 from 60, past its 3.2."""
    two_groups = [
        _facet("f-wdi", range(2000, 2010)),
        _facet("f-un", range(2000, 2050), provenance=_UN),
    ]
    facets = {_ETH: two_groups, _KEN: two_groups}
    entities = ("country/ETH", "country/KEN")
    ev = _score(_exact_response(62, facets=_PER_SERIES, entities=entities), facets)
    assert ev.verdict == PASS, ev.detail
    assert "observed=60, expected=62 (within 5%)" in ev.detail
    ev = _score(_exact_response(64, facets=_PER_SERIES, entities=entities), facets)
    assert ev.verdict == FAIL
    assert "count mismatch: observed=60, expected=64, tolerance=3.2" in ev.detail


def test_materialisation_exact_within_tolerance():
    ev = _score(_exact_response(100), {_ETH: [_facet("f-wdi", range(1900, 1998))]})
    assert ev.verdict == PASS, ev.detail
    assert "observed=98, expected=100 (within 5%)" in ev.detail


def test_materialisation_exact_outside_tolerance():
    ev = _score(_exact_response(100), {_ETH: [_facet("f-wdi", range(1900, 1950))]})
    assert ev.verdict == FAIL
    assert "count mismatch: observed=50, expected=100, tolerance=5.0" in ev.detail


def test_materialisation_exact_stated_source_absent_from_the_graph_fails():
    ev = _score(_exact_response(10), {_ETH: [_facet("f-un", range(2010, 2020), provenance=_UN)]})
    assert ev.verdict == FAIL
    assert "count mismatch: observed=0, expected=10" in ev.detail


def test_materialisation_exact_graph_returns_no_facets_is_unverifiable():
    ev = _score(_exact_response(100), {})
    assert ev.verdict == U
    assert "incomplete observation facets" in ev.detail


def test_materialisation_scores_each_part_of_a_conjunction():
    resp = _exact_response(10)
    body = resp[0]
    miscounted = {**body["parts"][0]["coverage"], "rows": 99}
    body["parts"].append({**body["parts"][0], "coverage": miscounted})
    two_parts = make_case({"parts": [{"definite": {}}, {"definite": {}}]})
    ev = check(resp, graph=StubGraphClient(facets=_TWO_SOURCES), case=two_parts)
    assert ev.verdict == FAIL
    assert ev.detail.startswith("parts[1]")


_IDS = "dc/base/WorldBankInternationalDebtStatistics"
_IDS_SV = "Amount_FinancialPosition_AmountOutstanding_ByCreditor_Nominal"
_IDS_FACET = "ids-facet"
# The IDS provenance whose `Estimated` rows are projections (`materialise/data/method_status.json`).
_IDS_PROJECTING = "provenance/WorldBankInternationalDebtStatistics"


_IDS_ROWS = (
    (_IDS_SV, _IDS_FACET, "country/CHN", "country/KEN", range(1983, 2025)),
    (_IDS_SV, _IDS_FACET, "country/FRA", "country/KEN", range(2009, 2025)),
)


def _ids_coverage(
    stamp: str | None = None,
    rows=_IDS_ROWS,
    methods=None,
    provenance: str = _IDS,
    roles: tuple[str, str | None] = ("creditor", "debtor"),
):
    """Coverage for ids-debt-to-china-kenya's StatVar, holding China's claims on Kenya, 1983
    to 2024 (42 observations, as the dev coverage build records them), and France's, 2009 to
    2024, or the `rows` given, each facet of `methods` under its measurement method and
    stating the observation period P1Y, every facet from `provenance` and every StatVar
    naming its donor and recipient roles `roles`. The stamp defaults to the bound release."""
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.schema import (
        CoverageManifest,
        FacetMetadata,
        RoleNames,
    )
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
    from tests.data_tools.indexes.series_coverage.support import coverage_table

    stamp = stamp or current_release().release_id
    table, horizon = coverage_table(list(rows))
    index = CoverageIndex(
        table,
        {sv: RoleNames(donor=roles[0], recipient=roles[1]) for sv, *_ in rows},
        {
            facet_id: FacetMetadata(
                provenance_id=provenance, measurement_method=method, observation_period="P1Y"
            )
            for facet_id, method in (methods or {_IDS_FACET: None}).items()
        },
        horizon=horizon,
    )
    manifest = CoverageManifest(
        stamp=stamp,
        build_id=f"{stamp}-build",
        built_at="2026-10-03T00:00:00Z",
        horizon=horizon,
    )
    return CoverageSnapshot(index=index, manifest=manifest, stamp=stamp)


def _role_response(
    count: int,
    roles: dict[str, list[str]],
    *,
    stat_vars: tuple[str, ...] = (_IDS_SV,),
    window: tuple[int, int] = (1900, 2100),
    requested: dict | None = None,
    provenance: str = _IDS,
) -> Answer:
    definition = {
        "identity_version": 2,
        "roles": roles,
        "facets": {"provenance": provenance},
        **({"window": requested} if requested else {}),
    }
    return _answer(count, window, served=len(stat_vars)), definition, stat_vars


_KEN_DEBTOR = {"recipient": ["country/KEN"]}
_CHN_CREDITOR = {"provider": ["country/CHN"]}
# Read as places, Kenya's own total and China's would add to 58.
_IDS_GRAPH = {
    (_IDS_SV, "country/KEN"): [_facet("f-ids", range(2009, 2025), provenance=_IDS)],
    (_IDS_SV, "country/CHN"): [_facet("f-ids", range(1983, 2025), provenance=_IDS)],
}


@pytest.mark.parametrize(
    ("roles", "count", "verdict"),
    [
        pytest.param(_KEN_DEBTOR | _CHN_CREDITOR, 42, PASS, id="ids-debt-to-china-kenya"),
        pytest.param(_KEN_DEBTOR | _CHN_CREDITOR, 58, FAIL, id="both-roles-read-as-places"),
        pytest.param(_KEN_DEBTOR, 58, PASS, id="open-origin-one-series-per-creditor"),
    ],
)
def test_materialisation_role_bearing_counts_each_bound_role_tuple(
    roles: dict[str, list[str]], count: int, verdict: Verdict
):
    graph = StubGraphClient(facets=_IDS_GRAPH)
    ev = check(_role_response(count, roles), graph=graph, coverage=_ids_coverage)
    assert ev.verdict == verdict, ev.detail


_IDS_SV_B = "Amount_FinancialPosition_AmountOutstanding_ByCreditor_Concessional"


@pytest.mark.parametrize(
    ("stat_vars", "observed"),
    [
        pytest.param((_IDS_SV,), 1, id="france-ends-before-the-statvar"),
        pytest.param((_IDS_SV, _IDS_SV_B), 1, id="one-year-across-statvars"),
    ],
)
def test_materialisation_role_bearing_latest_counts_the_tuples_reaching_their_statvars_period(
    stat_vars: tuple[str, ...], observed: int
):
    """Under `latest` the read serves the one year the index elects over the pooled role
    tuples of every StatVar: China's claims on Kenya reach 2024 and France's end in 2020,
    and the second StatVar's China tuple ends in 2020, so 2024 is elected and only China's
    first tuple serves. The answer's window, 2020 to 2024, holds every tuple's latest
    year."""
    rows = (
        (_IDS_SV, _IDS_FACET, "country/CHN", "country/KEN", range(1983, 2025)),
        (_IDS_SV, _IDS_FACET, "country/FRA", "country/KEN", range(2009, 2021)),
        (_IDS_SV_B, _IDS_FACET, "country/CHN", "country/KEN", range(2000, 2021)),
    )
    resp = _role_response(
        observed,
        _KEN_DEBTOR,
        stat_vars=stat_vars,
        window=(2020, 2024),
        requested={"kind": "latest"},
    )
    ev = check(resp, coverage=functools.partial(_ids_coverage, rows=rows))
    assert ev.verdict == PASS, ev.detail
    assert f"observed={observed}," in ev.detail


@pytest.mark.parametrize(
    ("count", "year", "verdict"),
    [
        pytest.param(85, 2023, PASS, id="the-series-holding-the-elected-year"),
        pytest.param(44, 2024, FAIL, id="the-newest-period-where-a-year-was-elected"),
    ],
)
def test_materialisation_role_bearing_latest_counts_the_series_holding_the_elected_year(
    count: int, year: int, verdict: Verdict
):
    """Of Kenya's 91 creditors, 44 report to 2024, 41 to 2023 and 6 to 2022. The index
    elects 2023 for the yearly facet, which 85 series hold."""
    ends = [2024] * 44 + [2023] * 41 + [2022] * 6
    rows = tuple(
        (_IDS_SV, _IDS_FACET, f"creditor/{i}", "country/KEN", range(2010, end + 1))
        for i, end in enumerate(ends)
    )
    coverage = functools.partial(_ids_coverage, rows=rows)
    assert coverage().index.elected_family_year(selections=[SeriesSelection(variables=[_IDS_SV])])
    resp = _role_response(
        count,
        _KEN_DEBTOR,
        window=(year, year),
        requested={"kind": "latest"},
    )
    ev = check(resp, coverage=coverage)
    assert ev.verdict == verdict, ev.detail
    if verdict == PASS:
        assert f"observed={count}," in ev.detail


@pytest.mark.parametrize(
    ("window", "observed", "provenance", "include"),
    [
        pytest.param((2015, 2026), 12, _IDS, None, id="estimates-continue-past-the-tuples-end"),
        pytest.param((2015, 2022), 8, _IDS, None, id="tuple-reaches-the-window-end"),
        pytest.param(
            (2015, 2026),
            12,
            _IDS_PROJECTING,
            ["projected"],
            id="projections-continue-an-opted-in-window",
        ),
        pytest.param(
            (2015, 2026), 8, _IDS_PROJECTING, None, id="projections-held-back-without-opt-in"
        ),
    ],
)
def test_materialisation_role_bearing_counts_the_estimates_continuing_a_tuple(
    window: tuple[int, int], observed: int, provenance: str, include: list[str] | None
):
    """China's reported claims on Kenya run to 2022 and IDS's `Estimated` facet to 2030, so
    2015 to 2026 serves eight reported years and the four estimated years after them. Where
    the provenance declares `Estimated` a projection (`dfo_data_tools.indexes.source_facts.member_folds.is_projection`),
    the estimated years count only under a requested window that opts in to projected years."""
    rows = (
        (_IDS_SV, _IDS_FACET, "country/CHN", "country/KEN", range(2010, 2023)),
        (_IDS_SV, "ids-estimated", "country/CHN", "country/KEN", range(2020, 2031)),
    )
    resp = _role_response(
        observed,
        _KEN_DEBTOR | _CHN_CREDITOR,
        window=window,
        requested={"kind": "range", "from": window[0], "to": window[1]}
        | ({"include": include} if include else {}),
        provenance=provenance,
    )
    coverage = functools.partial(
        _ids_coverage,
        rows=rows,
        methods={_IDS_FACET: None, "ids-estimated": "Estimated"},
        provenance=provenance,
    )
    ev = check(resp, coverage=coverage)
    assert ev.verdict == PASS, ev.detail
    assert f"observed={observed}," in ev.detail


def test_materialisation_role_bearing_answer_from_another_release():
    resp = _role_response(42, _KEN_DEBTOR | _CHN_CREDITOR)
    ev = check(resp, coverage=functools.partial(_ids_coverage, "newer-stamp"))
    assert ev.verdict == U
    assert "coverage stamp differs" in ev.detail


@pytest.mark.parametrize(
    ("base_stamp", "outcome"),
    [
        pytest.param("older-stamp", Outcome.UNVERIFIABLE_AT_BASE, id="base-on-another-stamp"),
        pytest.param(None, Outcome.REGRESSION, id="base-on-the-read-stamp"),
    ],
)
def test_gate_reads_a_base_count_on_another_coverage_stamp_as_unverifiable(
    base_stamp: str | None, outcome: Outcome
):
    """A head miscounting China's claims on Kenya regresses from a base whose count the
    check confirmed, and is unverifiable at base when the check cannot read the base's
    coverage build."""
    roles = _KEN_DEBTOR | _CHN_CREDITOR
    head = check(_role_response(30, roles), coverage=_ids_coverage)
    base = check(_role_response(42, roles), coverage=functools.partial(_ids_coverage, base_stamp))

    def observed(result: Result) -> Observation:
        return Observation(verdict=result.verdict, parts=result.parts)

    judged = judge(
        check="materialisation",
        head=[observed(head)],
        base=[observed(base)],
        confirm=(observed(head), observed(base)),
    )
    assert judged.outcome == outcome


_DAC1 = "provenance/OECDDAC1"
_HEADLINE = "provenance/ONEOECDHeadlineODA"
_ODA_NET = "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal"
_ODA_GE = "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal"
# DAC1 publishes Japan's net ODA from 1960 and its grant equivalents from 2018, both to 2025.
_HEADLINE_ROWS = (
    (_ODA_NET, "dac1", "country/JPN", ABSENT_ENTITY, range(1960, 2026)),
    (_ODA_GE, "dac1", "country/JPN", ABSENT_ENTITY, range(2018, 2026)),
)


def headline_definition() -> dict[str, Any]:
    """dq-crs-003's dataset, "aid from Japan": Japan's ODA on the OECD headline composite."""
    return _composite_definition(
        _HEADLINE,
        aid_type=("dac1AidType", "DAC1AidType1010"),
        netting="Net",
        entities={"origin": ["country/JPN"]},
        requested_window={"kind": "all"},
    )


def _composite_definition(
    provenance: str, *, aid_type: tuple[str, str], netting: str, **identity: Any
) -> dict[str, Any]:
    bound = [aid_type, ("financialFlowType", "Disbursement"), ("nettingBasis", netting)]
    return public_definition(
        {
            "identity_version": 2,
            "shape": {
                "kind": "statvar_schema",
                "population_type": "FinancialFlow",
                "measured_property": "amount",
                "stat_type": "measuredValue",
                "measurement_qualifier": "Nominal",
            },
            "slots": [
                {"property": slot, "binding": {"state": "value", "ref": ref}} for slot, ref in bound
            ],
            "facets": {"provenance": {"state": "value", "ref": provenance}},
            **identity,
        }
    )


_DAC2A = "provenance/OECDDAC2A"
_DAC2A_BILATERAL = "provenance/ONEDAC2aBilateral"
_DAC2A_GROSS_ODA = next(
    row.dcid
    for row in get_index().statvars
    if row.datasets == (_DAC2A,)
    and row.measured_property == "amount"
    and row.constraint_properties.get("dac2aAidType") == "DAC2aAidType206"
    and row.constraint_properties.get("nettingBasis") == "Gross"
)
# France's DAC2a total ODA to Ethiopia, a bilateral-side destination, to the European
# Commission, an agency, and to DACAllRecipients, the total spanning both sides, 2019 to 2021.
_DAC2A_ROWS = tuple(
    (_DAC2A_GROSS_ODA, "dac2a", "country/FRA", recipient, range(2019, 2022))
    for recipient in ("country/ETH", "EuropeanCommission", "DACAllRecipients")
)


def bilateral_definition() -> dict[str, Any]:
    """France's total ODA on the DAC2a bilateral composite to an open destination, 2019 to
    2021."""
    return _composite_definition(
        _DAC2A_BILATERAL,
        aid_type=("dac2aAidType", "DAC2aAidType206"),
        netting="Gross",
        entities={"origin": ["country/FRA"]},
        open_roles=["destination"],
        requested_window={"kind": "range", "start_year": 2019, "end_year": 2021},
    )


@pytest.mark.parametrize("include", [["forecast"], "projected"])
def test_materialisation_unknown_requested_include_is_unverifiable(include: object):
    """A requested window opting in to a kind no read holds back is unverifiable, naming the
    value."""
    resp = _exact_response(
        10,
        window=(2010, 2019),
        requested={"kind": "range", "from": 2010, "to": 2019, "include": include},
    )
    ev = _score(resp, {_ETH: [_facet("f-wdi", range(2010, 2020))]})
    assert ev.verdict == U
    assert repr(include) in ev.detail


def _failing_coverage():
    raise CoverageArtifactError("coverage view unreadable")


def _buggy_coverage():
    raise ValueError("a bug")


@pytest.mark.parametrize(
    ("graph", "coverage", "response"),
    [
        pytest.param(
            None,
            None,
            _role_response(42, _KEN_DEBTOR | _CHN_CREDITOR),
            id="role-bearing-without-coverage",
        ),
        pytest.param(
            None,
            _failing_coverage,
            _role_response(42, _KEN_DEBTOR | _CHN_CREDITOR),
            id="coverage-error",
        ),
        pytest.param(RaisingGraphClient(), None, _exact_response(100), id="graph-error"),
    ],
)
def test_materialisation_read_failures_are_infra(graph, coverage, response):
    """A graph or coverage failure scores nothing and marks the result as infrastructure."""
    ev = check(response, graph=graph, coverage=coverage)
    assert (ev.verdict, ev.infra) == (U, True)
    assert ev.detail.startswith("parts[0]")


@pytest.mark.parametrize(
    ("graph", "coverage", "response"),
    [
        pytest.param(
            None,
            _buggy_coverage,
            _role_response(42, _KEN_DEBTOR | _CHN_CREDITOR),
            id="coverage",
        ),
        pytest.param(
            RaisingGraphClient(ValueError("a bug")), None, _exact_response(100), id="graph"
        ),
    ],
)
def test_materialisation_lets_an_error_that_is_no_read_failure_propagate(graph, coverage, response):
    """A bug in the check or its clients stops the run; it is no infrastructure result."""
    with pytest.raises(ValueError, match="a bug"):
        check(response, graph=graph, coverage=coverage)


@pytest.mark.parametrize(
    ("door", "verdict", "infra", "named"),
    [
        (failing_members, U, True, "HTTPStatusError: 404"),
        (refusing_members, FAIL, False, "member_not_resolvable"),
    ],
    ids=["failed_read", "refused_definition"],
)
def test_materialisation_exact_scores_the_members_door_failure(
    door, verdict, infra: bool, named: str
):
    """An exact count reads the served StatVars from the members door. A failed read is
    infrastructure, and a door refusing the definition fails the answer. Each names what
    the door answered."""
    ev = check(_exact_response(10), graph=StubGraphClient(facets=_TWO_SOURCES), members=door)

    assert (ev.verdict, ev.infra) == (verdict, infra), ev.detail
    assert named in ev.detail


def test_materialisation_graph_infra_error_names_the_http_status():
    from dfo_apis.search.runtime.errors import GraphInfraError

    class _Raising(StubGraphClient):
        def observation_facets_batch(self, stat_vars, entities, needs_dates=False):
            raise GraphInfraError(
                "Graph returned HTTP 500 for 'https://graph.example.org/v2/observation'"
            )

    ev = check(_exact_response(100), graph=_Raising())
    assert ev.infra
    assert "GraphInfraError: Graph returned HTTP 500" in ev.detail


def test_materialisation_reads_the_coverage_snapshot_served_when_each_answer_is_scored():
    """A coverage view published between two answers is read by the next answer alone."""
    served = iter([_ids_coverage(), _ids_coverage("after-publish")])
    verdicts = [
        check(
            _role_response(42, _KEN_DEBTOR | _CHN_CREDITOR), coverage=lambda: next(served)
        ).verdict
        for _ in range(2)
    ]
    assert verdicts == [PASS, U]
