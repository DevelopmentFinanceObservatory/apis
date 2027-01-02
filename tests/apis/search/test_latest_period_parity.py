"""A `latest` answer and a Datasets read of the same StatVars serve one period from the same
entities.

A role-bearing read serves the year the coverage index elects over the pooled series of every
StatVar, or, when no row holds it, the newest period any of its series holds. A place-keyed read is
not in the index and serves the newest period. Each world's series end in different years or have a
coverage index that disagrees with SDMX.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.datasets.models.manifest import MissingYearCoverage
from dfo_apis.datasets.serving.builds.build import under_recorded_periods
from dfo_apis.datasets.serving.builds.engine_query import sharing_years
from dfo_apis.datasets.versions.manifests.coverage import year_members
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    DATE_COVERAGE_PARTIAL,
    OBSERVATIONS_PROBE_FAILED,
)
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import FacetBinding, UnitRequest
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.materialise.run.pipeline import (
    materialise_group,
    materialise_preview,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    MaterialisationResult,
)
from dfo_data_tools.materialise.vocabulary.named_members import newer_year_warning
from dfo_data_tools.materialise.vocabulary.window import (
    RequestedWindow,
)
from search.engine.region.observations import bulk_role_series as bulk_role_series_module
from search.engine.region.observations import fetch as fetch_module
from search.engine.region.observations.fetch import _at_latest_periods, _SeriesRead
from tests.apis.search.support import _answer_invariants_world as world_module
from tests.apis.search.support._answer_invariants_world import (
    ALAND,
    BLAND,
    CREDITOR,
    DATES,
    EUR,
    IDS,
    USD,
    Answer,
    Row,
    World,
)
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import documenting
from tests.data_tools.materialise._rate_table_support import recipe_table_bodies
from tests.data_tools.materialise.conversion.test_conversion_finish import (
    BARE_STAT_VAR,
    BARE_STAT_VAR_B,
    EXCHANGE_VAR,
    MEMBER_PROVENANCE,
    ROLE_HEADER,
    STAT_VAR,
    STAT_VAR_B,
    SUBJECT_HEADER,
    base_arcs,
    conversion_request,
    fake_graph_reader,
    rate_row,
    role_row,
    router_sdmx,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_ALTCRED = "country/ALT"
_TO_2020, _TO_2022 = tuple(range(2010, 2021)), tuple(range(2012, 2023))
_TO_2023, _TO_2024 = tuple(range(2012, 2024)), tuple(range(2012, 2025))
_TO_2025 = tuple(range(2012, 2026))
_INDEX_DISAGREES = "the coverage index and the observations read disagree"


def _world(route: str, holdings: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]) -> World:
    stat_var = f"TESTFIXTURE/LatestParity/{'Amount' if route == 'standard' else 'Flow'}"
    return World(
        route=route,
        rows=tuple(
            Row(stat_var, "f-ids", place, indexed, sdmx_years=read)
            for place, indexed, read in holdings
        ),
        stat_vars={stat_var: ("latestParityAmount", None)},
    )


def _latest_answer(world: World, *, identity_version: IdentityVersion = "spec1") -> Answer:
    with world_module.door_loop():
        return world.first(
            [ALAND, BLAND],
            DATES["latest"],
            preview=True,
            unit_text=None,
            identity_version=identity_version,
        )


def _search_served(
    world: World, answer: Answer | None = None
) -> tuple[set[tuple[str, str]], TimeWindow | None, tuple[Warning, ...]]:
    if answer is None:
        answer = _latest_answer(world)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    place_role = "destination" if world.role else "observationAbout"
    served = {
        (next(e.ref for e in s.entities if e.role == place_role), p.date)
        for s in observations.series
        for p in s.points
    }
    assert answer.result is not None
    return served, spec.resolved.coverage.window, answer.result.warnings


def _datasets_served(
    world: World, stat_var: str | None = None, *, unit_text: str | None = None
) -> set[tuple[str, str]]:
    if stat_var is None:
        (stat_var,) = world.stat_vars
    place_role = "debtor" if world.role else "observationAbout"
    preview = materialise_preview(
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings={} if world.role else {place_role: [ALAND, BLAND]},
            declared_roles=world.declared_roles,
            facet_bindings=(
                {
                    "unit": FacetBinding(
                        state="request", request=UnitRequest(currency=unit_text, prices="current")
                    )
                }
                if unit_text is not None
                else {}
            ),
            window=RequestedWindow(kind="latest"),
        ),
        sdmx=world.materialise_sdmx,
        graph=world.materialise_graph,
        limit=10_000,
        coverage=world.index,
        rate_cache=RateTableCache(),
    )
    columns = preview.frame.columns
    place, period = columns.index(place_role), columns.index("time_period")
    return {(cast(str, row[place]), cast(str, row[period])) for row in preview.frame.rows}


@pytest.mark.parametrize(
    ("route", "max_pairs", "bulk_reads"),
    [
        pytest.param("discovered_pair", 120, 0, id="open-role"),
        pytest.param("discovered_bulk", 1, 1, id="open-role-bulk"),
        pytest.param("standard", 120, 0, id="place-keyed"),
    ],
)
def test_latest_uses_the_newest_period_sdmx_returns_when_coverage_is_ahead(
    route: str, max_pairs: int, bulk_reads: int, search_settings
) -> None:
    search_settings(obs_preview_max_pairs=max_pairs)
    world = _world(
        route,
        ((ALAND, _TO_2023, _TO_2022), (BLAND, _TO_2023, _TO_2022)),
    )

    answer = _latest_answer(world)
    served, _window, _warnings = _search_served(world, answer)

    assert served == _datasets_served(world) == {(ALAND, "2022"), (BLAND, "2022")}
    assert answer.recorder.counts().get("sdmx.role_series", 0) == bulk_reads


@pytest.mark.parametrize(
    "route",
    [
        pytest.param("discovered_pair", id="open-role"),
        pytest.param("standard", id="place-keyed"),
    ],
)
def test_latest_recovers_the_actual_winner_excluded_by_coverage(
    route: str, search_settings
) -> None:
    search_settings(obs_preview_max_pairs=120)
    world = _world(
        route,
        ((ALAND, _TO_2023, _TO_2020), (BLAND, _TO_2022, _TO_2022)),
    )

    served, _window, _warnings = _search_served(world)

    assert served == _datasets_served(world) == {(BLAND, "2022")}


@pytest.mark.parametrize(
    ("holdings", "period", "short", "outside"),
    [
        pytest.param(
            ((ALAND, _TO_2020, _TO_2020), (BLAND, _TO_2023, _TO_2023)),
            "2023",
            0,
            False,
            id="ends-differ",
        ),
        pytest.param(
            ((ALAND, _TO_2023, _TO_2022), (BLAND, _TO_2023, _TO_2023)),
            "2023",
            1,
            False,
            id="index-ahead",
        ),
        pytest.param(
            ((ALAND, _TO_2023, _TO_2023), (BLAND, _TO_2023, _TO_2024)),
            "2024",
            1,
            True,
            id="index-lags",
        ),
    ],
)
@pytest.mark.parametrize(
    "route",
    [
        pytest.param("discovered_pair", id="open-role"),
        pytest.param("standard", id="place-keyed"),
    ],
)
def test_search_and_datasets_serve_one_latest_period_from_the_same_entities(
    route: str,
    holdings: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    period: str,
    short: int,
    outside: bool,
    search_settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    search_settings(obs_preview_max_pairs=120)
    world = _world(route, holdings)
    expected = {(BLAND, period)}
    if world.role and outside:
        expected, short, outside = {(ALAND, "2023"), (BLAND, "2023")}, 0, False

    with caplog.at_level(logging.WARNING):
        served, window, warnings = _search_served(world)

    assert served == _datasets_served(world) == expected
    assert window == TimeWindow(start_year=2023, end_year=2023)
    partial = [
        w.message
        for w in warnings
        if w.code == OBSERVATIONS_PROBE_FAILED and "could not be served" in w.message
    ]
    assert partial == (
        [f"1 of 2 requested series are included; {short} could not be served."] if short else []
    )
    dropped = [r for r in caplog.records if "planned series held no point" in r.getMessage()]
    assert [r.args for r in dropped] == ([(short, [_series_key(world, ALAND)])] if short else [])
    outside_logged = any(
        "outside its coverage window" in r.getMessage() and _INDEX_DISAGREES in r.getMessage()
        for r in caplog.records
    )
    assert outside_logged is outside


@pytest.mark.parametrize(
    ("version", "aland", "served"),
    [
        pytest.param(
            2,
            _TO_2022,
            {(ALAND, "2022"), (BLAND, "2022")},
            id="How equal are incomes in Aland and Bland today, Aland's survey being a year older?",
        ),
        pytest.param(
            2,
            tuple(range(2005, 2016)),
            {(BLAND, "2023")},
            id="How equal are incomes in Aland and Bland today, Aland's last survey being of 2015?",
        ),
        pytest.param(
            "spec1",
            _TO_2022,
            {(BLAND, "2023")},
            id="How equal are incomes in Aland and Bland today, asked of version 1?",
        ),
    ],
)
def test_the_latest_year_of_two_named_places_is_one_that_both_have(
    version: IdentityVersion,
    aland: tuple[int, ...],
    served: set[tuple[str, str]],
    search_settings,
) -> None:
    search_settings(obs_preview_max_pairs=120)
    world = _world("standard", ((ALAND, aland, aland), (BLAND, _TO_2023, _TO_2023)))
    with admitting(version):
        answer = _latest_answer(world, identity_version=version)
    found, window, warnings = _search_served(world, answer)
    (spec,) = answer.specs
    (year,) = {int(period) for _, period in served}
    names = {each.ref: {"label": each.label} for each in spec.resolved.entities}
    newer = ("2023", (ALAND,)) if year == 2022 else None
    said = [] if newer is None else [newer_year_warning("2022", *newer, fields=names)["detail"]]
    assert [each.message for each in warnings if each.code == DATE_COVERAGE_PARTIAL] == said

    assert found == served
    assert window == TimeWindow(start_year=year, end_year=year)
    assert spec.resolved.download is not None
    assert spec.resolved.download.rows == len(served)
    assert spec.resolved.download.window == window

    stored = cast(StoredDefinition, SimpleNamespace(identity_version=str(version)))
    two = replace(
        world,
        rows=(*world.rows, *(replace(row, stat_var=_COMPANION) for row in world.rows)),
        stat_vars={**world.stat_vars, _COMPANION: ("latestParityCompanion", None)},
    )
    for each in (world, two):
        requests = [
            replace(request, role_bindings={"observationAbout": [ALAND, BLAND]})
            for request in _requests(each)
        ]
        read = partial(
            materialise_group,
            sdmx=each.materialise_sdmx,
            graph=each.materialise_graph,
            materialiser_build="latest-parity",
            capability_version="v1",
            parties={},
            coverage=each.index,
        )
        result = read(sharing_years(stored, requests))
        recorded = result.dependencies.as_json()
        again = read(under_recorded_periods(sharing_years(stored, requests), recorded))
        for built in (result, again):
            assert {late.newer for _, late in built.dependencies.latest_years} == {newer}
        built = [
            (row[frame.columns.index("observationAbout")], row[frame.columns.index("time_period")])
            for frame in result.frame_chunks()
            for row in frame.rows
        ]
        assert sorted(built) == sorted([*served] * len(requests))


_TOTAL, _PART = "TESTFIXTURE/LatestParity/Total", "TESTFIXTURE/LatestParity/Part"
_CREDITORS = tuple(f"country/CR{i}" for i in range(5))


type _Held = int | tuple[int, ...]
"""A series' years: from 2015 to the year given, or the years given."""


def _held_years(held: _Held) -> tuple[int, ...]:
    return tuple(range(2015, held + 1)) if isinstance(held, int) else held


def _creditor_rows(
    stat_var: str,
    ends: tuple[_Held, ...],
    read_ends: tuple[_Held, ...] | None = None,
    blank: tuple[int, ...] = (),
) -> tuple[Row, ...]:
    return tuple(
        Row(
            stat_var,
            "f-ids",
            BLAND,
            _held_years(end),
            creditor=creditor,
            sdmx_years=None if read_ends is None else _held_years(read_end),
            blank_years=(_held_years(read_end)[-1],) if position in blank else (),
        )
        for position, (creditor, end, read_end) in enumerate(
            zip(_CREDITORS, ends, read_ends or ends, strict=False)
        )
    )


def _requests(world: World) -> list[MaterialisationRequest]:
    return [
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings={},
            declared_roles=world.declared_roles,
            facet_bindings={},
            window=RequestedWindow(kind="latest"),
        )
        for stat_var in world.stat_vars
    ]


def _mint(world: World) -> MaterialisationResult:
    graph = world.materialise_graph
    return materialise_group(
        _requests(world),
        sdmx=world.materialise_sdmx,
        graph=graph,
        materialiser_build="latest-parity",
        capability_version="v1",
        parties={},
        coverage=world.index,
    )


def _minted_points(result: MaterialisationResult) -> set[tuple[str, str, str, str]]:
    points: set[tuple[str, str, str, str]] = set()
    for frame in result.frame_chunks():
        at = {name: frame.columns.index(name) for name in ("creditor", "debtor", "time_period")}
        stat_var = frame.columns.index("stat_var")
        points.update(
            (
                cast(str, row[stat_var]).removeprefix("dcid:"),
                cast(str, row[at["creditor"]]),
                cast(str, row[at["debtor"]]),
                cast(str, row[at["time_period"]]),
            )
            for row in frame.rows
        )
    return points


_COMPANION = "TESTFIXTURE/LatestParity/Companion"


def _datasets_missing(world: World, result: MaterialisationResult) -> MissingYearCoverage | None:
    return cast(
        "MissingYearCoverage | None",
        year_members(result, requests=_requests(world), index=world.index).get("missing_year"),
    )


@pytest.mark.parametrize(
    "route",
    [pytest.param("discovered_pair", id="per-pair"), pytest.param("discovered_bulk", id="bulk")],
)
@pytest.mark.parametrize(
    ("ends", "reads", "year", "elected", "missing", "build_year", "blank", "partial"),
    [
        pytest.param(
            {_TOTAL: (2024, 2024, 2023, 2023, 2022)},
            None,
            2023,
            2023,
            (1, 2022, 2022),
            None,
            (),
            None,
            id="one-variable",
        ),
        pytest.param(
            {_TOTAL: (2024, 2024, 2024, 2024, 2023), _PART: (2024, 2023, 2023, 2023, 2023)},
            None,
            2024,
            2024,
            (5, 2023, 2023),
            None,
            (),
            None,
            id="a-part-electing-an-earlier-year",
        ),
        pytest.param(
            {_TOTAL: (2024, 2024, 2024, 2024, 2023), _PART: (2023, 2023, 2023, 2023, 2023)},
            None,
            2023,
            2023,
            None,
            None,
            (),
            None,
            id="a-family-electing-below-its-newest-member",
        ),
        pytest.param(
            {_TOTAL: (2024, 2024, 2024, 2024, 2023), _PART: (2024, 2023, 2023, 2023, 2023)},
            {_TOTAL: (2023, 2023, 2023, 2023, 2023), _PART: (2022, 2022, 2022, 2022, 2022)},
            2023,
            2024,
            (5, 2022, 2022),
            None,
            (),
            None,
            id="no-member-holding-the-elected-year",
        ),
        pytest.param(
            {_TOTAL: (2023, 2023, 2023, 2023, 2023)},
            {_TOTAL: (2023, 2023, 2023, 2023, 2022)},
            2023,
            2023,
            (1, 2022, 2022),
            None,
            (),
            None,
            id="a-series-ending-before-the-year-its-index-holds",
        ),
        pytest.param(
            {_TOTAL: (2019, 2017), _PART: (2018,)},
            None,
            2019,
            None,
            (2, 2017, 2018),
            2014,
            (),
            None,
            id="no-year-elected",
        ),
        pytest.param(
            {_TOTAL: ((2023, 2024), (2022, 2025), (2025,))},
            None,
            2024,
            2024,
            (1, 2022, 2022),
            2024,
            (),
            None,
            id="a-gap-at-the-elected-year",
        ),
        pytest.param(
            {_TOTAL: (2023, 2023, 2023, 2023, 2023)},
            None,
            2023,
            2023,
            (1, 2022, 2022),
            None,
            (4,),
            None,
            id="a-blank-newest-value",
        ),
        pytest.param(
            {_TOTAL: ((*range(2015, 2022), 2024), 2023, 2023, 2023, 2023)},
            None,
            2023,
            2023,
            (1, 2021, 2021),
            None,
            (),
            2024,
            id="a-held-back-newest-year",
        ),
    ],
)
def test_search_predicts_the_year_and_the_series_a_mint_serves(
    route: str,
    ends: dict[str, tuple[_Held, ...]],
    reads: dict[str, tuple[_Held, ...]] | None,
    year: int,
    elected: int | None,
    missing: tuple[int, int, int] | None,
    build_year: int | None,
    blank: tuple[int, ...],
    partial: int | None,
    search_settings,
    bind_catalogue,
) -> None:
    """A series with no row in the elected year serves nothing, and the headline states it under
    `missing_year`, on every surface alike.
    """
    search_settings(obs_preview_max_pairs=1 if route.endswith("bulk") else 120)
    if partial is not None:
        bind_catalogue(documenting({IDS: {"partialObservationDate": (str(partial),)}}))
    world = World(
        route=route,
        rows=tuple(
            row
            for stat_var, held in ends.items()
            for row in _creditor_rows(
                stat_var, held, (reads or {}).get(stat_var), blank if stat_var == _TOTAL else ()
            )
        ),
        stat_vars=dict.fromkeys(ends, ("latestParityAmount", None)),
        build_year=build_year,
    )
    expected = {
        (row.stat_var, row.creditor, BLAND, str(year))
        for row in world.rows
        if year in row.read_years and year not in row.blank_years
    }

    with world_module.door_loop():
        answer = world.first([BLAND], DATES["latest"], preview=True, unit_text=None)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        (
            s.stat_var.ref,
            next(e.ref for e in s.entities if e.role == "origin"),
            next(e.ref for e in s.entities if e.role == "destination"),
            p.date,
        )
        for s in observations.series
        for p in s.points
    }
    minted = _mint(world)
    serving = {stat_var for stat_var, *_rest in expected}

    assert served == _minted_points(minted) == expected
    assert {sv.removeprefix("dcid:"): y.served for sv, y in minted.latest_years.items()} == {
        stat_var: year if stat_var in serving else None for stat_var in ends
    }
    assert {y.elected for y in minted.latest_years.values()} == {elected}
    predicted = spec.resolved.headline
    assert predicted is not None and (predicted.year, predicted.series) == (year, len(expected))
    assert predicted.role_counts == {
        "creditor": len({creditor for _sv, creditor, _debtor, _date in expected}),
        "debtor": 1,
    }
    if reads is not None:
        assert [entry.year for entry in predicted.recent_years] == [year, year - 1, year - 2]
    stated = (
        None
        if missing is None
        else MissingYearCoverage(series=missing[0], start_year=missing[1], end_year=missing[2])
    )
    by_surface = {
        "search": None
        if predicted.missing_year is None
        else MissingYearCoverage(**predicted.missing_year.model_dump()),
        "datasets": _datasets_missing(world, minted),
    }
    if len(ends) == 1:
        paired = replace(
            world, stat_vars={**world.stat_vars, _COMPANION: ("latestParityAmount", None)}
        )
        by_surface["datasets-group"] = _datasets_missing(paired, _mint(paired))
    assert by_surface == dict.fromkeys(by_surface, stated)


_FLOW = "TESTFIXTURE/LatestParity/Flow"


@pytest.mark.parametrize(
    ("route", "settings", "rows", "failing", "counted", "role_counts", "missing"),
    [
        pytest.param(
            "discovered_bulk",
            {"obs_preview_max_pairs": 1, "role_bulk_rank_max_rows": 0, "role_bulk_series_max": 1},
            _creditor_rows(_TOTAL, (2023, 2023, 2023, 2023, 2022)),
            None,
            (2023, 4),
            {"creditor": 4, "debtor": 1},
            (1, 2022, 2022),
            id="fixed-bulk-below-the-population",
        ),
        pytest.param(
            "discovered_pair",
            {"obs_preview_max_pairs": 120},
            (
                Row(_FLOW, "f-ids", ALAND, _TO_2023),
                Row(_FLOW, "f-ids", ALAND, _TO_2023, creditor=_ALTCRED),
                Row(_FLOW, "f-ids", BLAND, _TO_2023),
            ),
            ALAND,
            (2023, 3),
            {"creditor": 2, "debtor": 2},
            None,
            id="a-failed-dispatch",
        ),
        pytest.param(
            "discovered_pair",
            {"obs_preview_max_pairs": 120},
            (
                Row(_FLOW, "f-ids", ALAND, _TO_2024, sdmx_years=_TO_2023),
                Row(_FLOW, "f-ids", ALAND, _TO_2024, creditor=_ALTCRED, sdmx_years=_TO_2023),
                Row(_FLOW, "f-ids", BLAND, _TO_2024, sdmx_years=_TO_2023),
            ),
            ALAND,
            (2023, 3),
            {"creditor": 2, "debtor": 2},
            None,
            id="a-failed-dispatch-and-a-fallback",
        ),
    ],
)
def test_a_series_the_read_did_not_read_keeps_the_index_dating(
    route: str,
    settings: dict[str, int],
    rows: tuple[Row, ...],
    failing: str | None,
    counted: tuple[int, int],
    role_counts: dict[str, int],
    missing: tuple[int, int, int] | None,
    search_settings,
    monkeypatch,
) -> None:
    search_settings(**settings)
    world = World(
        route=route, rows=rows, stat_vars={rows[0].stat_var: ("latestParityAmount", None)}
    )
    original = fetch_module._preview_one

    def failing_at(dispatch, **kwargs):
        if failing is not None and ("debtor", failing) in dispatch.bound:
            raise GraphReadError("an injected upstream failure")
        return original(dispatch, **kwargs)

    monkeypatch.setattr(fetch_module, "_preview_one", failing_at)
    with world_module.door_loop():
        answer = world.first(
            sorted({row.place for row in rows}), DATES["latest"], preview=True, unit_text=None
        )
    (spec,) = answer.specs
    headline = spec.resolved.headline

    assert headline is not None
    assert (headline.year, headline.series) == counted
    assert headline.role_counts == role_counts
    stated = headline.missing_year
    assert (
        None if stated is None else (stated.series, stated.start_year, stated.end_year)
    ) == missing


@pytest.mark.parametrize(
    "route",
    [pytest.param("discovered_pair", id="per-pair"), pytest.param("discovered_bulk", id="bulk")],
)
def test_an_answer_states_the_headline_of_the_year_its_read_falls_back_to(
    route: str, search_settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    search_settings(obs_preview_max_pairs=1 if route.endswith("bulk") else 120)
    ends = {_TOTAL: (2024, 2024, 2024, 2024, 2023), _PART: (2024, 2023, 2023, 2023, 2023)}
    reads = {_TOTAL: (2023,) * 5, _PART: (2022,) * 5}
    world = World(
        route=route,
        rows=tuple(
            row
            for stat_var, held in ends.items()
            for row in _creditor_rows(stat_var, held, reads[stat_var])
        ),
        stat_vars=dict.fromkeys(ends, ("latestParityAmount", None)),
    )
    with world_module.door_loop(), answering(AnswerProfile(counts_recent_parties=True)):
        planned = world.first([BLAND], DATES["latest"], preview=False, unit_text=None)
        buffered = world.first([BLAND], DATES["latest"], preview=True, unit_text=None)
    # The read found 2024 empty and serves 2023, so the index's counts of those are left out.
    beside = planned.specs[0].resolved.headline.recent_parties
    assert set(beside) == {2024, 2023, 2022}
    (spec,) = buffered.specs
    stated = spec.resolved.headline
    assert stated is not None and (stated.year, stated.series) == (2023, 5)
    assert stated.recent_years[0].year == 2023
    assert stated.recent_parties == {2022: beside[2022]}


@pytest.mark.parametrize(
    ("indexed", "read", "served", "left"),
    [
        pytest.param((2024,) * 5, (2024,) * 4 + (2023,), (2024, 4), {2023, 2022}, id="own-year"),
        pytest.param((2024,) * 4 + (2025,), (2023,) * 5, (2023, 5), set(), id="later-years-empty"),
    ],
)
def test_a_restated_headline_drops_the_counts_of_the_years_the_read_contradicts(
    indexed: tuple[int, ...], read: tuple[int, ...], served: tuple[int, int], left: set[int]
) -> None:
    world = World(
        route="discovered_pair",
        rows=tuple(_creditor_rows(_TOTAL, indexed, read)),
        stat_vars={_TOTAL: ("latestParityAmount", None)},
    )
    with world_module.door_loop(), answering(AnswerProfile(counts_recent_parties=True)):
        planned, buffered = (
            world.first([BLAND], DATES["latest"], preview=preview, unit_text=None)
            for preview in (False, True)
        )
    beside = planned.specs[0].resolved.headline.recent_parties
    newest = max(indexed)
    assert set(beside) == {newest, newest - 1, newest - 2}
    stated = buffered.specs[0].resolved.headline
    assert (stated.year, stated.series) == served
    assert (stated.recent_parties or {}) == {year: beside[year] for year in left}


def _minted_by_stat_var(
    world: World, stat_vars: tuple[str, ...], *, role: str
) -> dict[str, set[tuple[str, str]]]:
    at = 1 if role == "creditor" else 2
    points = _minted_points(_mint(world))
    return {
        stat_var: {(point[at], point[3]) for point in points if point[0] == stat_var}
        for stat_var in stat_vars
    }


def _series_key(world: World, place: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    (stat_var,) = world.stat_vars
    if world.role:
        return stat_var, (("creditor", CREDITOR), ("debtor", place))
    return stat_var, (("observationAbout", place),)


def test_a_rate_gap_in_a_dropped_series_year_refuses_neither_surface(
    search_settings, monkeypatch
) -> None:
    """A mint reduces before it converts, and Search reads the latest year alone, so Altcred's 2020
    row, with no euro rate, is never converted.
    """
    search_settings(obs_preview_max_pairs=120)
    years = range(1990, 2031)
    rates = {USD: dict.fromkeys(years, 1.0), EUR: {y: 0.9 for y in years if y != 2020}}
    recipe = RECIPE_BODIES["ConversionRecipeDAC"]
    monkeypatch.setattr(
        world_module,
        "RATE_BODY",
        recipe_table_bodies(recipe.recipe_id, rates=rates)[recipe.exchange_rate_variable],
    )
    stat_var = "TESTFIXTURE/LatestParity/Flow"
    world = World(
        route="named_pair",
        rows=(
            Row(stat_var, "f-ids", BLAND, tuple(range(2012, 2024))),
            Row(stat_var, "f-ids", BLAND, tuple(range(2010, 2021)), creditor=_ALTCRED),
        ),
        stat_vars={stat_var: ("latestParityAmount", None)},
    )

    with world_module.door_loop():
        answer = world.first([BLAND], DATES["latest"], preview=True, unit_text="EUR")
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        (next(e.ref for e in s.entities if e.role == "origin"), p.date)
        for s in observations.series
        for p in s.points
    }
    preview = materialise_preview(
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings={"debtor": [BLAND]},
            declared_roles=world.declared_roles,
            facet_bindings={
                "unit": FacetBinding(
                    state="request", request=UnitRequest(currency="EUR", prices="current")
                )
            },
            window=RequestedWindow(kind="latest"),
        ),
        sdmx=world.materialise_sdmx,
        graph=world.materialise_graph,
        limit=10_000,
        coverage=world.index,
        rate_cache=RateTableCache(),
    )
    columns = preview.frame.columns
    creditor, period = columns.index("creditor"), columns.index("time_period")
    datasets = {(cast(str, row[creditor]), cast(str, row[period])) for row in preview.frame.rows}

    assert served == datasets == {(CREDITOR, "2023")}
    assert spec.resolved.coverage.window == TimeWindow(start_year=2023, end_year=2023)


def test_a_converted_latest_read_ignores_a_rate_gap_after_its_elected_year(
    search_settings, monkeypatch
) -> None:
    search_settings(obs_preview_max_pairs=120)
    years = range(1990, 2031)
    rates = {USD: dict.fromkeys(years, 1.0), EUR: {y: 0.9 for y in years if y != 2024}}
    recipe = RECIPE_BODIES["ConversionRecipeDAC"]
    monkeypatch.setattr(
        world_module,
        "RATE_BODY",
        recipe_table_bodies(recipe.recipe_id, rates=rates)[recipe.exchange_rate_variable],
    )
    stat_var = "TESTFIXTURE/LatestParity/ConvertedFlow"
    world = World(
        route="discovered_pair",
        rows=(
            Row(stat_var, "f-ids", ALAND, (2023,), sdmx_years=(2023, 2024)),
            Row(stat_var, "f-ids", BLAND, (2023,), sdmx_years=(2023, 2024, 2025)),
        ),
        stat_vars={stat_var: ("latestParityAmount", None)},
    )

    with world_module.door_loop():
        answer = world.first([ALAND, BLAND], DATES["latest"], preview=True, unit_text="EUR")

    assert answer.refusal is None
    assert answer.error is None
    assert answer.result is not None
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        (next(e.ref for e in s.entities if e.role == "destination"), p.date)
        for s in observations.series
        for p in s.points
    }

    assert served == _datasets_served(world, unit_text="EUR") == {(ALAND, "2023"), (BLAND, "2023")}
    assert all(series.conversion is not None for series in observations.series)
    assert [point.value for series in observations.series for point in series.points] == [
        pytest.approx(0.9),
        pytest.approx(0.9),
    ]
    assert all(warning.code != "rate_missing" for warning in answer.result.warnings)


@pytest.mark.parametrize(
    "aland_indexed_to",
    [pytest.param(2020, id="index-agrees"), pytest.param(2023, id="index-ahead")],
)
def test_a_bulk_read_serves_one_period_across_its_statvars(
    aland_indexed_to: int, search_settings, caplog: pytest.LogCaptureFixture
) -> None:
    search_settings(obs_preview_max_pairs=1)
    flow_a, flow_b = "TESTFIXTURE/LatestParity/FlowA", "TESTFIXTURE/LatestParity/FlowB"
    world = World(
        route="discovered_bulk",
        rows=(
            Row(
                flow_a,
                "f-ids",
                ALAND,
                tuple(range(2010, aland_indexed_to + 1)),
                sdmx_years=tuple(range(2010, 2021)),
            ),
            Row(flow_a, "f-ids", BLAND, tuple(range(2012, 2024))),
            Row(flow_b, "f-ids", ALAND, tuple(range(2010, 2019))),
            Row(flow_b, "f-ids", BLAND, tuple(range(2010, 2017))),
        ),
        stat_vars={flow_a: ("latestParityAmount", None), flow_b: ("latestParityAmount", None)},
    )

    with caplog.at_level(logging.WARNING), world_module.door_loop():
        answer = world.first([ALAND, BLAND], DATES["latest"], preview=True, unit_text=None)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    assert answer.recorder.counts()["sdmx.role_series"] == 1
    dropped = [r for r in caplog.records if "the bulk role read disagree" in r.getMessage()]
    assert [r.args for r in dropped] == (
        [(1, [(flow_a, (("creditor", CREDITOR), ("debtor", ALAND)))])]
        if aland_indexed_to == 2023
        else []
    )
    served = {
        stat_var: {
            (next(e.ref for e in s.entities if e.role == "destination"), p.date)
            for s in observations.series
            if s.stat_var.ref == stat_var
            for p in s.points
        }
        for stat_var in (flow_a, flow_b)
    }

    minted = _minted_by_stat_var(world, (flow_a, flow_b), role="debtor")

    assert served == minted == {flow_a: {(BLAND, "2023")}, flow_b: set()}
    assert spec.resolved.coverage.window == TimeWindow(start_year=2023, end_year=2023)


def test_a_bulk_read_whose_elected_year_no_pair_holds_serves_the_newest_period_across_it(
    search_settings,
) -> None:
    search_settings(obs_preview_max_pairs=1)
    flow_a, flow_b = "TESTFIXTURE/LatestParity/FlowA", "TESTFIXTURE/LatestParity/FlowB"
    world = World(
        route="discovered_bulk",
        rows=(
            Row(flow_a, "f-ids", ALAND, _TO_2020),
            Row(flow_a, "f-ids", BLAND, _TO_2023),
            Row(flow_b, "f-ids", ALAND, _TO_2024, sdmx_years=_TO_2023),
            Row(flow_b, "f-ids", BLAND, _TO_2024, sdmx_years=tuple(range(2010, 2017))),
        ),
        stat_vars={flow_a: ("latestParityAmount", None), flow_b: ("latestParityAmount", None)},
    )

    answer = _latest_answer(world)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        stat_var: {
            (next(e.ref for e in s.entities if e.role == "destination"), p.date)
            for s in observations.series
            if s.stat_var.ref == stat_var
            for p in s.points
        }
        for stat_var in (flow_a, flow_b)
    }

    minted = _minted_by_stat_var(world, (flow_a, flow_b), role="debtor")

    assert served == minted == {flow_a: {(BLAND, "2023")}, flow_b: {(ALAND, "2023")}}
    # `LATEST` for flow B alone, a 2024 read for both flows with no row, then the fallback's
    # `LATEST` for both.
    assert answer.recorder.counts()["sdmx.role_series"] == 3


def test_a_bulk_read_falls_back_to_the_newest_period_any_returned_series_holds(
    search_settings,
) -> None:
    search_settings(obs_preview_max_pairs=1)
    flow, third = "TESTFIXTURE/LatestParity/Flow", "country/THD"
    world = World(
        route="discovered_bulk",
        rows=(
            Row(flow, "f-ids", ALAND, _TO_2023, sdmx_years=_TO_2020),
            Row(flow, "f-ids", ALAND, _TO_2023, creditor=_ALTCRED, sdmx_years=_TO_2020),
            Row(flow, "f-ids", ALAND, _TO_2022, creditor=third),
        ),
        stat_vars={flow: ("latestParityAmount", None)},
    )

    answer = _latest_answer(world)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        (next(e.ref for e in s.entities if e.role == "origin"), p.date)
        for s in observations.series
        for p in s.points
    }

    assert served == {(third, "2022")}
    assert _datasets_served(world) == {(ALAND, "2022")}
    assert answer.recorder.counts()["sdmx.role_series"] == 1


@pytest.mark.parametrize(
    ("route", "bland_creditor", "bland_read", "year"),
    [
        pytest.param("named_bulk", CREDITOR, None, "2023", id="bound-places"),
        pytest.param("discovered_bulk", _ALTCRED, None, "2023", id="every-role-open"),
        pytest.param("named_bulk", CREDITOR, _TO_2025, "2024", id="elected-year-off-the-index"),
    ],
)
def test_a_bulk_fallback_reads_every_place_for_the_newest_period(
    route: str,
    bland_creditor: str,
    bland_read: tuple[int, ...] | None,
    year: str,
    search_settings,
) -> None:
    search_settings(obs_preview_max_pairs=1)
    flow = "TESTFIXTURE/LatestParity/Flow"
    world = World(
        route=route,
        rows=(
            Row(flow, "f-ids", ALAND, _TO_2024, sdmx_years=_TO_2022),
            Row(flow, "f-ids", BLAND, _TO_2023, creditor=bland_creditor, sdmx_years=bland_read),
        ),
        stat_vars={flow: ("latestParityAmount", None)},
    )

    answer = _latest_answer(world)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        (next(e.ref for e in s.entities if e.role == "destination"), p.date)
        for s in observations.series
        for p in s.points
    }

    assert served == _minted_by_stat_var(world, (flow,), role="debtor")[flow] == {(BLAND, year)}


def _fallback_world() -> World:
    flow = "TESTFIXTURE/LatestParity/Flow"
    return World(
        route="named_bulk",
        rows=(
            Row(flow, "f-ids", ALAND, (2024,), sdmx_years=_TO_2022),
            Row(flow, "f-ids", BLAND, (2023,)),
            Row(flow, "f-ids", BLAND, (2023,), creditor=_ALTCRED),
        ),
        stat_vars={flow: ("latestParityAmount", None)},
    )


def test_a_bulk_fallback_counts_the_series_it_serves(search_settings) -> None:
    search_settings(obs_preview_max_pairs=1, role_bulk_series_max=1)

    answer = _latest_answer(_fallback_world())

    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and len(observations.series) == 1
    assert answer.result is not None
    (truncated,) = [w for w in answer.result.warnings if w.code == "observations_series_truncated"]
    assert truncated.params is not None
    assert (truncated.params["shown"], truncated.params["total"]) == (1, 2)
    headline = spec.resolved.headline
    assert headline is not None and (headline.year, headline.series) == (2023, 2)


def test_a_bulk_fallback_counts_only_the_series_its_conversion_keeps(
    search_settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    search_settings(obs_preview_max_pairs=1)
    converting = bulk_role_series_module.convert_pairs

    def leaving_out_altcred(pair_points, **kwargs):
        converted = converting(pair_points, **kwargs)
        kept = {
            pair: points
            for pair, points in converted.points.items()
            if ("creditor", _ALTCRED) not in pair[1]
        }
        return replace(converted, points=kept)

    monkeypatch.setattr(bulk_role_series_module, "convert_pairs", leaving_out_altcred)

    with world_module.door_loop():
        answer = _fallback_world().first(
            [ALAND, BLAND], DATES["latest"], preview=True, unit_text="EUR"
        )

    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and len(observations.series) == 1
    headline = spec.resolved.headline
    assert headline is not None and (headline.year, headline.series) == (2023, 1)


_CREDITORS = tuple(f"country/C{i:02d}" for i in range(5))


def _years(first: int, last: int, *, without: tuple[int, ...] = ()) -> tuple[int, ...]:
    return tuple(year for year in range(first, last + 1) if year not in without)


@pytest.mark.parametrize(
    ("flow_a_reads", "flow_a_served"),
    [
        pytest.param(None, {(c, "2024") for c in _CREDITORS}, id="both-flows-hold-the-year"),
        pytest.param(
            (_years(2012, 2025, without=(2024,)), _years(2012, 2022)),
            set(),
            id="flow-a-holds-no-row-of-it",
        ),
    ],
)
def test_a_bulk_read_of_two_statvars_serves_the_year_elected_over_both(
    search_settings,
    flow_a_reads: tuple[tuple[int, ...], tuple[int, ...]] | None,
    flow_a_served: set[tuple[str, str]],
) -> None:
    search_settings(obs_preview_max_pairs=1)
    flow_a, flow_b = "TESTFIXTURE/LatestParity/FlowA", "TESTFIXTURE/LatestParity/FlowB"
    lead_reads, rest_reads = flow_a_reads or (None, None)
    world = World(
        route="discovered_bulk",
        rows=(
            Row(flow_a, "f-ids", ALAND, _years(2012, 2025), _CREDITORS[0], lead_reads),
            *(
                Row(flow_a, "f-ids", ALAND, _years(2012, 2024), creditor, rest_reads)
                for creditor in _CREDITORS[1:]
            ),
            Row(flow_b, "f-ids", ALAND, _years(2012, 2024, without=(2023,)), _CREDITORS[0]),
            *(
                Row(flow_b, "f-ids", ALAND, _years(2012, 2022), creditor)
                for creditor in _CREDITORS[1:]
            ),
        ),
        stat_vars={flow_a: ("latestParityAmount", None), flow_b: ("latestParityAmount", None)},
    )

    answer = _latest_answer(world)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        stat_var: {
            (next(e.ref for e in s.entities if e.role == "origin"), p.date)
            for s in observations.series
            if s.stat_var.ref == stat_var
            for p in s.points
        }
        for stat_var in (flow_a, flow_b)
    }

    assert served == {flow_a: flow_a_served, flow_b: {(_CREDITORS[0], "2024")}}
    assert served == _minted_by_stat_var(world, (flow_a, flow_b), role="creditor")
    assert answer.recorder.counts()["sdmx.role_series"] == 2


@pytest.mark.parametrize(
    ("route", "max_pairs"),
    [
        pytest.param("discovered_pair", 120, id="per-pair"),
        pytest.param("discovered_bulk", 1, id="bulk"),
    ],
)
def test_a_latest_read_whose_elected_year_holds_only_blank_values_serves_the_newest_valid(
    search_settings, route: str, max_pairs: int
) -> None:
    search_settings(obs_preview_max_pairs=max_pairs)
    flow = "TESTFIXTURE/LatestParity/Flow"
    world = World(
        route=route,
        rows=(
            *(
                Row(flow, "f-ids", ALAND, _years(2012, 2022), creditor, blank_years=(2022,))
                for creditor in _CREDITORS
            ),
            *(
                Row(flow, "f-ids", ALAND, (*_years(2012, 2021), 2023), creditor)
                for creditor in (_ALTCRED, "country/THD")
            ),
        ),
        stat_vars={flow: ("latestParityAmount", None)},
    )

    answer = _latest_answer(world)
    (spec,) = answer.specs
    observations = spec.resolved.observations
    assert observations is not None and observations.omitted is None
    served = {
        (next(e.ref for e in s.entities if e.role == "origin"), p.date, p.value)
        for s in observations.series
        for p in s.points
    }

    assert served == {(_ALTCRED, "2023", 1.0), ("country/THD", "2023", 1.0)}
    assert _datasets_served(world) == {(ALAND, "2023")}


def _read(*dates: str) -> _SeriesRead:
    return _SeriesRead(
        points=[(date, 1.0) for date in dates],
        total_rows=len(dates),
        selections={},
        conversion_record=None,
    )


def test_a_preview_keeps_the_reads_one_latest_period_across_its_statvars() -> None:
    flow = "TESTFIXTURE/LatestParity/Flow"
    other = "TESTFIXTURE/LatestParity/Other"

    def key(stat_var: str, place: str) -> tuple[str, tuple[tuple[str, str], ...]]:
        return stat_var, (("debtor", place),)

    reads = {
        key(flow, ALAND): _read("2023-06"),
        key(flow, BLAND): _read("2023-06", "2023-12"),
        key(flow, "country/CCC"): _read(),
        key(other, ALAND): _read("2020"),
    }

    kept, dropped = _at_latest_periods(reads)

    assert {k: read.points for k, read in kept.items()} == {key(flow, BLAND): [("2023-12", 1.0)]}
    assert kept[key(flow, BLAND)].total_rows == 1
    assert dropped == (key(flow, ALAND), key(flow, "country/CCC"), key(other, ALAND))


_KEN, _UGA, _TZA, _REGION = "country/KEN", "country/UGA", "country/TZA", "southOfSahara"


@pytest.mark.parametrize("read", ["one-statvar", "group"])
def test_a_mint_counts_missing_year_against_the_rows_it_serves(read: str, bind_catalogue) -> None:
    """The region has no currency so is left out, Uganda's 2023 is marked partial so is held back,
    and Tanzania's 2022 row is blank.
    """
    bind_catalogue(documenting({MEMBER_PROVENANCE: {"partialObservationDate": ("2023",)}}))
    stat_vars = (STAT_VAR, STAT_VAR_B) if read == "group" else (STAT_VAR,)
    bare = [stat_var.removeprefix("dcid:") for stat_var in stat_vars]
    arcs = base_arcs(bare_stat_vars=tuple(bare))
    currencies = {_KEN: "CurrencyKES", _UGA: "CurrencyUGX", _TZA: "CurrencyTZS"}
    for place, currency in currencies.items():
        arcs[currency] = {"typeOf": ("CurrencyUnit",), "nationalCurrencyOf": (place,)}
    held = {
        _KEN: {"2021": "100", "2022": "1"},
        _UGA: {"2020": "100", "2023": "1"},
        _TZA: {"2021": "100", "2022": ""},
        _REGION: {"2022": "50"},
    }
    rows = "".join(
        role_row(recipient=place, year=year, value=value)
        for place, values in held.items()
        for year, value in values.items()
    )
    rates = SUBJECT_HEADER + "".join(
        rate_row(
            stat_var=EXCHANGE_VAR,
            entity=currency,
            year=str(year),
            value="1.0" if currency == "CurrencyUSD" else "2.0",
        )
        for currency in ("CurrencyUSD", *currencies.values())
        for year in range(2020, 2024)
    )
    sdmx, _ = router_sdmx(
        role_bodies={BARE_STAT_VAR: ROLE_HEADER + rows, BARE_STAT_VAR_B: ROLE_HEADER},
        subject_bodies={EXCHANGE_VAR: rates},
    )
    index = build_coverage_index(
        [
            (BARE_STAT_VAR, "f1", "country/FRA", place, sorted(int(year) for year in values))
            for place, values in held.items()
        ],
        role_names=dict.fromkeys(
            bare, RoleNames(donor="financingProvider", recipient="financingRecipient")
        ),
        facet_metadata={
            "f1": FacetMetadata(
                provenance_id=MEMBER_PROVENANCE,
                measurement_method="GrantEquivalent",
                unit="CurrencyUSD",
            )
        },
    )
    requests = [
        conversion_request(
            stat_var=stat_var,
            unit=FacetBinding(state="request", request=UnitRequest("destination", "current")),
            window=RequestedWindow(kind="latest"),
            role_bindings={"financingProvider": ["country/FRA"], "financingRecipient": [*held]},
        )
        for stat_var in stat_vars
    ]

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=fake_graph_reader(arcs),
        materialiser_build="test-build",
        capability_version="v1",
        parties={},
        rate_cache=RateTableCache(),
        coverage=index,
    )

    served = {
        (recipient, period)
        for frame in result.frame_chunks()
        for recipient, period in zip(
            frame.table["financingRecipient"].to_pylist(),
            frame.table["time_period"].to_pylist(),
            strict=True,
        )
    }
    assert served == {(_KEN, "2022")}
    assert year_members(result, requests=requests, index=index).get(
        "missing_year"
    ) == MissingYearCoverage(series=2, start_year=2020, end_year=2021)
