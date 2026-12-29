"""A composite answer's observation preview composes from its components' own, each read in
the years it serves, and an empty composite says why. Its download facts count the composite
file's rows in memory, zero rows included."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    SeriesStatVarRef,
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.spec.resolved_facts import (
    DownloadFacts,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.scope.composite import (
    ServedComponent,
    YearCounts,
    compose_observations,
    composite_download,
)
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_data_tools.indexes.code_index.model.composites import ComponentIdentity
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.withheld_previews import read_failed
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.indexes.code_index.aid_identity import education_aid_identity

_CRS_INCLUSIVE, _, _, _HEADLINE = COMPOSITES


def _served(declaration: CompositeDeclaration, *years: range) -> list[ServedComponent]:
    return [
        ServedComponent(
            component=ComponentIdentity(role=recipe.role, recipe=recipe, identity={}),
            years=YearCounts(counts={}),
            served=frozenset(served),
            members=None,
        )
        for recipe, served in zip(declaration.components, years, strict=True)
    ]


def _series(stat_var: str, *years: int, total_obs: int | None = None) -> ObservationSeries:
    return ObservationSeries(
        stat_var=SeriesStatVarRef(ref=stat_var),
        entities=[],
        points=[ObservationPoint(date=str(year), value=float(year)) for year in years],
        total_obs=len(years) if total_obs is None else total_obs,
    )


def _read(*series: ObservationSeries, truncated: bool = False) -> SpecObservations:
    return SpecObservations(
        series=list(series), total_obs=sum(s.total_obs for s in series), truncated=truncated
    )


def _dates(observations: SpecObservations) -> dict[str, list[str]]:
    return {s.stat_var.ref: [p.date for p in s.points] for s in observations.series}


_SPLICED = _served(_HEADLINE, range(2015, 2018), range(2018, 2026))


def test_spliced_keeps_both_components_years_and_series() -> None:
    composed = compose_observations(
        _SPLICED,
        [_read(_series("net", 2015, 2016, 2017)), _read(_series("ge", *range(2018, 2026)))],
    )
    assert _dates(composed) == {
        "net": ["2015", "2016", "2017"],
        "ge": [str(year) for year in range(2018, 2026)],
    }
    assert (composed.total_obs, composed.truncated, composed.omitted) == (11, False, None)


def test_a_kept_series_holds_its_estimates() -> None:
    estimated = _series("ge", 2018, 2019).stating_estimates(True)
    composed = compose_observations(_SPLICED, [None, _read(estimated)])
    assert [s.holds_estimates for s in composed.series] == [True]


def test_components_with_no_point_in_their_years_omit_no_points() -> None:
    composed = compose_observations(
        _SPLICED,
        [
            omitted_observations("observations_no_points", "none", dispatched=1, empty=1),
            omitted_observations("observations_no_points", "none", dispatched=3, empty=3),
        ],
    )
    assert composed.series == []
    assert composed.omitted is not None
    assert (composed.omitted.reason, composed.omitted.dispatched) == ("observations_no_points", 4)


def test_a_component_omission_explains_an_empty_composite() -> None:
    composed = compose_observations(
        _SPLICED,
        [None, omitted_observations("observations_timed_out", "late", dispatched=2)],
    )
    assert composed.omitted is not None
    assert composed.omitted.reason == "observations_timed_out"


def test_a_missing_read_omits_probe_failed() -> None:
    composed = compose_observations(_SPLICED, [None, _read()])
    assert composed.omitted is not None
    assert composed.omitted.reason == "observations_probe_failed"


_NET, _GE = _read(_series("net", 2015)), _read(_series("ge", 2018))
_TOO_LARGE = omitted_observations("observations_preview_too_large", "large")
_TIMED_OUT = omitted_observations("observations_timed_out", "late")


@pytest.mark.parametrize(
    ("served", "reads", "lost"),
    [
        pytest.param(_SPLICED, [_NET, _GE], False, id="whole"),
        pytest.param(_SPLICED, [_NET, None], True, id="no-read"),
        pytest.param(_SPLICED, [_NET, _TIMED_OUT], True, id="failed-read"),
        pytest.param(_SPLICED, [_NET.stating_lost(True), _GE], True, id="partial-read"),
        pytest.param(_SPLICED, [_TOO_LARGE, _TIMED_OUT], True, id="too-large-before-failed"),
        pytest.param(_SPLICED, [_NET, _TOO_LARGE], False, id="too-large"),
        pytest.param(
            _served(_HEADLINE, range(2015, 2018), range(0)), [_NET, None], False, id="no-year"
        ),
    ],
)
def test_a_composite_states_a_lost_read_of_any_table(
    served: list[ServedComponent], reads: list[SpecObservations | None], lost: bool
) -> None:
    composed = compose_observations(served, reads)

    assert read_failed(composed) is lost
    # The mark stays on a copy, and neither the wire form nor equality has it.
    assert composed.model_copy().lost is lost
    unmarked = composed.stating_lost(False)
    assert composed == unmarked
    assert composed.model_dump_json() == unmarked.model_dump_json()


_USA, _KEN, _UGA = "country/USA", "country/KEN", "country/UGA"


def _download(
    members: tuple[frozenset[str] | None, frozenset[str] | None],
    series: list[tuple[str, str, list[int]]],
    served: range | tuple[range, range],
    *,
    settled: bool = False,
) -> DownloadFacts | None:
    """`composite_download` of the provider-inclusive composite whose bilateral and imputed
    components serve `members` in `served`, one range for both or one each, over a snapshot
    holding each of `series`, a (StatVar, recipient, years) from the United States, and
    which settles each component's years when `settled`."""
    coverage = build_coverage_index(
        [(dcid, "facet", _USA, recipient, years) for dcid, recipient, years in series],
        role_names=dict.fromkeys(
            (dcid for dcid, _, _ in series),
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
    )
    identity = {"entities": {"origin": [_USA]}}
    components = [
        ServedComponent(
            component=ComponentIdentity(role=recipe.role, recipe=recipe, identity=identity),
            years=YearCounts(counts={}, settled=settled),
            served=frozenset(years),
            members=held,
        )
        for recipe, held, years in zip(
            _CRS_INCLUSIVE.components,
            members,
            served if isinstance(served, tuple) else (served, served),
            strict=True,
        )
    ]
    return composite_download(
        components,
        BaseIdentity.model_validate(education_aid_identity(source=_CRS_INCLUSIVE.provenance)),
        facts=ScopeFacts(
            identity_version="spec1",
            index=get_index(),
            coverage=FakeCoverageService(coverage).snapshot(),
        ),
    )


def test_a_zero_filling_component_writes_a_row_per_member_and_cell() -> None:
    # The bilateral rows fill three cells in the shared 2020-2021: Kenya in both years and
    # Uganda in 2020. Its 2019 row lies outside them. Each of the three imputed members, the
    # one holding a Kenya 2020 row among them, writes one row per cell.
    download = _download(
        (frozenset({"a", "b"}), frozenset({"c", "d", "e"})),
        [("a", _KEN, [2019, 2020, 2021]), ("b", _UGA, [2020]), ("c", _KEN, [2020])],
        range(2020, 2022),
    )
    assert download is not None
    assert (download.rows, download.series, download.rows_exact) == (
        2 + 1 + 3 * 3,
        2 + 3 * 2,
        False,
    )
    assert download.window is not None
    assert (download.window.start_year, download.window.end_year) == (2020, 2021)


def test_a_component_whose_members_are_not_settled_states_no_rows() -> None:
    # An `observationAbout` family's rows are counted from facet metadata, which a count in
    # memory does not read.
    download = _download(
        (frozenset({"a"}), None), [("a", _KEN, [2020]), ("c", _KEN, [2020])], range(2020, 2021)
    )
    assert download is not None
    assert (download.rows, download.rows_exact, download.series, download.window) == (
        None,
        False,
        None,
        None,
    )


@pytest.mark.parametrize("settled", [True, False], ids=["settled", "unknown-to-the-snapshot"])
def test_a_component_serving_no_year_writes_nothing_only_where_the_snapshot_settles_it(
    settled: bool,
) -> None:
    # The bilateral component serves no year and its members are not settled in memory. Where
    # the snapshot settles its years it writes no row, and the imputed member fills its own
    # Kenya 2020 cell. Where the snapshot may not know its years, the count is unknown.
    download = _download(
        (None, frozenset({"c"})),
        [("c", _KEN, [2020])],
        (range(0), range(2020, 2021)),
        settled=settled,
    )
    assert download is not None
    window = (
        None if download.window is None else (download.window.start_year, download.window.end_year)
    )
    expected = (1, 1, (2020, 2020)) if settled else (None, None, None)
    assert (download.rows, download.series, window) == expected
