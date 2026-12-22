"""Tests the dependency fingerprint a materialisation produces (`dfo_data_tools.materialise.run.dependencies`):
what `build_dependencies` records, how `dependency_changes` compares a stored fingerprint with a
current one, and that a run reads each dispatched provenance's refresh date from a precomputed
probe or, lacking one, from the graph, giving the same fingerprint either way."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

import dfo_data_tools.indexes.code_index.model.composites as composites_module
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import ProvenanceRefresh
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.composites import declared_composite_digest
from dfo_data_tools.indexes.code_index.model.declarations import (
    COMPOSITES,
    CRS_INCLUSIVE,
    DAC2A_BILATERAL,
)
from dfo_data_tools.indexes.code_index.model.scope_conventions import destination_side
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO, UN_SYSTEM, DataCommons
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.facets.candidates import (
    FacetBinding,
    probe_provenance_refresh,
)
from dfo_data_tools.materialise.facets.facets import (
    probe_collection_facets,
)
from dfo_data_tools.materialise.frames.content_version import recipe_dependency_fingerprint
from dfo_data_tools.materialise.frames.stated_unit import stated_unit_of
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.materialise.run import composite as composite_module
from dfo_data_tools.materialise.run.dependencies import (
    DONOR_MEMBERSHIP,
    Dependencies,
    applied_horizons,
    build_dependencies,
    decode_dependencies,
    dependency_changes,
    members_digest,
    refreshed_dependencies,
    run_imported_data,
    serves_several_latest_periods,
    unstamped_donor_membership,
)
from dfo_data_tools.materialise.run.pipeline import materialise_group
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import (
    LatestYear,
    RequestedWindow,
    election_window,
)
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    dev_provenance_nodes,
    documenting,
    provenance_row,
)
from tests.data_tools.materialise._ledger import (
    LEDGER,
    NORTH,
    PLAIN,
    SOLO,
    SOLO_MEMBER,
    SOUTH,
    bound_ledger_index,
)
from tests.data_tools.materialise.conftest import FakeGraphReader


def _parse_index():
    with gzip.open(INDEX_FIXTURE) as handle:
        return parse_index(json.load(handle), source="fixture", composites=COMPOSITES)


# A code index declaring every composite, whose DAC2a population every destination places.
_INDEX = _parse_index()


_STAT_VAR = "dcid:MalariaGrantDisbursements"
_BARE_STAT_VAR = "MalariaGrantDisbursements"
_RECIPE_ID = next(iter(sorted(RECIPE_BODIES)))

_LATEST_A = LatestYear(
    elected=2024, served=2023, facet_ids=("facet1",), omitted=(("recipient", "country/KEN"),)
)
_LATEST_YEARS = (("dcid:A", _LATEST_A),)

_BASE = Dependencies(
    members=members_digest(["A", "B"]),
    sources=(("provenance/OECDDAC2A", "2026-10-07"), ("provenance/IMF", None)),
    conversion_sources=(("provenance/ONEConversionTablesDAC", "2026-09-30"),),
    recipes=((_RECIPE_ID, "sha256:abc"),),
    window=(2015, 2026),
)


def _stored(**changes: Any) -> dict[str, object]:
    return replace(_BASE, **changes).as_json()


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        pytest.param(_BASE.as_json(), (), id="identical"),
        pytest.param(None, ("schema",), id="no-stored-fingerprint"),
        pytest.param({**_BASE.as_json(), "schema": 1}, ("schema",), id="earlier-schema"),
        pytest.param({**_BASE.as_json(), "schema": 2}, ("schema",), id="schema-two"),
        pytest.param({**_BASE.as_json(), "schema": 4}, ("schema",), id="later-schema"),
        pytest.param({"schema": 2, "members": "x"}, ("schema",), id="malformed"),
        pytest.param({**_BASE.as_json(), "imported_data": 7}, ("schema",), id="non-text-import"),
        pytest.param(_stored(members=members_digest(["A"])), ("members",), id="members"),
        pytest.param(
            _stored(sources=(("provenance/OECDDAC2A", "2026-10-01"), ("provenance/IMF", None))),
            ("sources:provenance/OECDDAC2A",),
            id="source-token",
        ),
        pytest.param(
            _stored(sources=(("provenance/OECDDAC2A", "2026-10-07"),)),
            ("sources:provenance/IMF",),
            id="source-missing-from-stored",
        ),
        pytest.param(
            _stored(sources=(*_BASE.sources, ("provenance/WB", "2026-01-01"))),
            ("sources:provenance/WB",),
            id="source-missing-from-current",
        ),
        pytest.param(
            _stored(
                sources=(("provenance/OECDDAC2A", "2026-10-07"), ("provenance/IMF", "2026-01-01"))
            ),
            (),
            id="source-date-to-none",
        ),
        pytest.param(
            _stored(conversion_sources=(("provenance/ONEConversionTablesDAC", None),)),
            ("conversion_sources:provenance/ONEConversionTablesDAC",),
            id="conversion-source-token",
        ),
        pytest.param(
            _stored(recipes=((_RECIPE_ID, "sha256:old"),)),
            (f"recipes:{_RECIPE_ID}",),
            id="recipe-digest",
        ),
        pytest.param(_stored(window=(2015, 2025)), ("window",), id="window"),
        pytest.param(_stored(window=None), ("window",), id="window-missing"),
        pytest.param(_stored(imported_data="sha256:a"), (), id="import-never-compared"),
        pytest.param(_stored(scope_unsettled=True), (), id="unsettled-scope-never-compared"),
        pytest.param(
            _stored(members=members_digest(["C"]), window=(2014, 2026)),
            ("members", "window"),
            id="two-members",
        ),
    ],
)
def test_dependency_changes_names_each_differing_member(stored, expected):
    assert dependency_changes(stored, _BASE) == expected


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        pytest.param(_stored(latest_years=_LATEST_YEARS), (), id="identical"),
        pytest.param(
            _stored(latest_years=(("dcid:A", replace(_LATEST_A, elected=2025)),)),
            ("latest_years",),
            id="elected-year",
        ),
        pytest.param(_BASE.as_json(), ("latest_years",), id="no-recorded-year"),
        pytest.param(
            {**_BASE.as_json(), "latest_years": [{"stat_var": "dcid:A", "elected": "2024"}]},
            ("schema",),
            id="malformed",
        ),
    ],
)
def test_dependency_changes_compares_the_years_a_latest_run_recorded(stored, expected):
    assert dependency_changes(stored, replace(_BASE, latest_years=_LATEST_YEARS)) == expected


def test_build_dependencies_records_each_latest_member_and_the_stored_shape_reads_back():
    """A `latest` member the run holds no year for records that it elected none, so a check
    of the same requests names the same members."""
    latest = RequestedWindow(kind="latest")

    dependencies = build_dependencies(
        [_request("dcid:B", latest), _request("dcid:A", latest)],
        source_refs=(),
        provenance_refresh={},
        conversion_records=(),
        latest_years={"dcid:A": _LATEST_A},
        candidate_provenances=(),
        scope_settled=True,
    )

    assert dependencies.latest_years == (
        ("dcid:A", _LATEST_A),
        ("dcid:B", LatestYear(elected=None, served=None)),
    )
    assert dependencies.as_json()["latest_years"] == [
        {
            "stat_var": "dcid:A",
            "elected": 2024,
            "served": 2023,
            "facet_ids": ["facet1"],
            "omitted": [{"role": "recipient", "entity": "country/KEN"}],
        },
        {"stat_var": "dcid:B", "elected": None, "served": None, "facet_ids": [], "omitted": []},
    ]
    assert decode_dependencies(dependencies.as_json()) == dependencies


def test_a_run_at_an_unsettled_scope_records_it_and_a_check_keeps_it():
    request = _request("dcid:A", RequestedWindow(kind="all"))
    minted = build_dependencies(
        [request],
        source_refs=(),
        provenance_refresh={},
        conversion_records=(),
        latest_years={},
        candidate_provenances=(),
        scope_settled=False,
    )

    stored = decode_dependencies(minted.as_json())

    assert stored == minted and minted.scope_unsettled
    assert refreshed_dependencies(
        stored, [request], graph=FakeGraphReader(), coverage=None, code_index=_INDEX
    ).scope_unsettled


@pytest.mark.parametrize(
    ("stat_vars", "served", "changed"),
    [
        pytest.param(("A", "B"), (2023, 2024), True, id="group-served-several-years"),
        pytest.param(("A", "B"), (2024, 2024), False, id="group-served-one-year"),
        pytest.param(("A", "B"), (2024, None), False, id="group-member-served-nothing"),
        pytest.param(("A",), (2024,), False, id="single-stat-var"),
    ],
)
def test_a_stored_latest_head_rebuilds_only_when_its_members_served_several_years(
    stat_vars, served, changed
):
    """A head stored under the current schema whose `latest` members served different years
    differs once refreshed, the rebuild a read serving one year needs; a group that served
    one year, a member that served nothing, and a single StatVar compare as stored."""
    latest = RequestedWindow(kind="latest")
    stored = replace(
        _BASE,
        latest_years=tuple(
            (f"dcid:{name}", LatestYear(elected=None, served=year))
            for name, year in zip(stat_vars, served, strict=True)
        ),
    )

    current = refreshed_dependencies(
        stored,
        [_request(f"dcid:{name}", latest) for name in stat_vars],
        graph=FakeGraphReader(
            arcs={
                "provenance/OECDDAC2A": {"lastDataRefreshDate": ("2026-10-07",)},
                "provenance/ONEConversionTablesDAC": {"lastDataRefreshDate": ("2026-09-30",)},
            }
        ),
        coverage=None,
        code_index=_INDEX,
    )

    assert ("latest_years" in dependency_changes(stored.as_json(), current)) is changed


def _entry(elected: int | None, served: int | None, period: str | None = None) -> dict[str, Any]:
    """One stored `latest_years` entry, recording `served_period` when `period` is set."""
    entry: dict[str, Any] = {"stat_var": "dcid:M", "elected": elected, "served": served}
    return entry | ({"served_period": period} if period is not None else {})


@pytest.mark.parametrize(
    ("entries", "several"),
    [
        pytest.param([_entry(2024, 2024), _entry(2024, 2023)], True, id="two-years"),
        pytest.param([_entry(2024, 2024), _entry(2024, 2024)], False, id="one-elected-year"),
        pytest.param([_entry(2024, 2024), _entry(2024, None)], False, id="a-member-serving-none"),
        pytest.param(
            [_entry(None, 2024, "2024-06"), _entry(None, 2024, "2024-03")],
            True,
            id="two-periods-of-one-year",
        ),
        pytest.param(
            [_entry(None, 2024, "2024-06"), _entry(None, 2024, "2024-06")],
            False,
            id="one-period",
        ),
        pytest.param(
            [_entry(None, 2024), _entry(None, 2024)], True, id="year-only-with-no-elected-year"
        ),
        pytest.param([_entry(None, 2024)], False, id="one-member-year-only"),
        pytest.param([_entry(2024, 2024), _entry(2024, 2024)], False, id="year-only-elected"),
    ],
)
def test_a_stored_latest_head_serves_several_periods(entries, several):
    """A multi-member `latest` head serves several periods when its members recorded
    different served years or periods, and, recorded before members recorded a period, when
    its members elected no year, as a sub-annual group does: such a head rebuilds once and
    records each member's period. A head electing a year and a single StatVar do not."""
    assert serves_several_latest_periods({"latest_years": entries}) is several


def test_a_refreshed_fingerprint_reads_every_stored_ref_in_one_call():
    """The freshness side keeps the stored refs and recipe ids, dates every source and
    conversion source from one `node_arcs_many`, and takes members and window from the
    requests."""
    graph = FakeGraphReader(
        arcs={
            "provenance/OECDDAC2A": {"lastDataRefreshDate": ("2026-10-10",)},
            "provenance/ONEConversionTablesDAC": {"lastDataRefreshDate": ("2026-09-30",)},
        }
    )
    window = election_window(RequestedWindow(kind="range", start_year=2015), clock_year=2026)

    refreshed = refreshed_dependencies(
        _BASE,
        [_request("A", window), _request("B", window)],
        graph=graph,
        coverage=None,
        code_index=_INDEX,
    )

    assert graph.node_arcs_many_calls == [
        (
            ("provenance/IMF", "provenance/OECDDAC2A", "provenance/ONEConversionTablesDAC"),
            ("lastDataRefreshDate",),
        )
    ]
    assert refreshed == replace(
        _BASE,
        sources=(("provenance/OECDDAC2A", "2026-10-10"), ("provenance/IMF", None)),
        recipes=(recipe_dependency_fingerprint(_RECIPE_ID),),
    )
    assert dependency_changes(_BASE.as_json(), refreshed) == (
        "recipes:" + _RECIPE_ID,
        "sources:provenance/OECDDAC2A",
    )


@pytest.mark.parametrize(
    ("stored_digest", "provenance", "changed"),
    [
        pytest.param(None, CRS_INCLUSIVE, False, id="deployed-declaration"),
        pytest.param("sha256:old", CRS_INCLUSIVE, True, id="changed-declaration"),
        pytest.param("sha256:old", "provenance/NoLongerDeclared", True, id="dropped-composite"),
    ],
)
def test_a_composite_head_rebuilds_when_its_deployed_declaration_changes(
    stored_digest, provenance, changed
):
    digest = stored_digest or declared_composite_digest(provenance, index=_INDEX)
    stored = replace(_BASE, composites=((provenance, digest),))
    graph = FakeGraphReader(
        arcs={
            "provenance/OECDDAC2A": {"lastDataRefreshDate": ("2026-10-07",)},
            "provenance/ONEConversionTablesDAC": {"lastDataRefreshDate": ("2026-09-30",)},
        }
    )
    window = election_window(RequestedWindow(kind="range", start_year=2015), clock_year=2026)
    current = replace(
        refreshed_dependencies(
            stored,
            [_request("A", window), _request("B", window)],
            graph=graph,
            coverage=None,
            code_index=_INDEX,
        ),
        recipes=stored.recipes,
    )

    decoded = decode_dependencies(stored.as_json())
    assert decoded is not None and decoded.composites == stored.composites
    assert dependency_changes(stored.as_json(), current) == (
        (f"composites:{provenance}",) if changed else ()
    )


@pytest.mark.parametrize(
    ("provenance", "changed"),
    [
        pytest.param(DAC2A_BILATERAL, True, id="stacked"),
        pytest.param("provenance/ONEOECDHeadlineODA", False, id="spliced"),
    ],
)
def test_a_stacked_composite_head_composed_under_an_earlier_years_rule_rebuilds(
    monkeypatch: pytest.MonkeyPatch, provenance, changed
):
    """A head a stacked composite was composed under the previous served-years rule fails its
    fingerprint check, though its declaration is unchanged; a spliced composite, which that
    rule never reads, keeps its head."""
    with monkeypatch.context() as patched:
        patched.setattr(
            composites_module, "STACKED_YEARS_RULE", composites_module.STACKED_YEARS_RULE - 1
        )
        stored = replace(
            _BASE, composites=((provenance, declared_composite_digest(provenance, index=_INDEX)),)
        )
    graph = FakeGraphReader(
        arcs={
            "provenance/OECDDAC2A": {"lastDataRefreshDate": ("2026-10-07",)},
            "provenance/ONEConversionTablesDAC": {"lastDataRefreshDate": ("2026-09-30",)},
        }
    )
    window = election_window(RequestedWindow(kind="range", start_year=2015), clock_year=2026)
    current = replace(
        refreshed_dependencies(
            stored,
            [_request("A", window), _request("B", window)],
            graph=graph,
            coverage=None,
            code_index=_INDEX,
        ),
        recipes=stored.recipes,
    )

    assert dependency_changes(stored.as_json(), current) == (
        (f"composites:{provenance}",) if changed else ()
    )


def test_a_composite_whose_population_is_unavailable_rebuilds_without_raising(
    monkeypatch: pytest.MonkeyPatch,
):
    """Under a code index that cannot place a DAC2a destination on a side, the
    bilateral composite has no digest: the check reports it changed, so the head rebuilds and
    the mint answers the refusal, and nothing raises out of the check."""
    stored = replace(
        _BASE,
        composites=((DAC2A_BILATERAL, declared_composite_digest(DAC2A_BILATERAL, index=_INDEX)),),
    )

    def unplaced_kenya(row, *, datasets, index):
        return (
            None
            if row.dcid == "country/KEN"
            else destination_side(row, datasets=datasets, index=index)
        )

    monkeypatch.setattr(composites_module, "destination_side", unplaced_kenya)
    drifted = _parse_index()
    graph = FakeGraphReader(
        arcs={
            "provenance/OECDDAC2A": {"lastDataRefreshDate": ("2026-10-07",)},
            "provenance/ONEConversionTablesDAC": {"lastDataRefreshDate": ("2026-09-30",)},
        }
    )
    window = election_window(RequestedWindow(kind="range", start_year=2015), clock_year=2026)

    current = replace(
        refreshed_dependencies(
            stored,
            [_request("A", window), _request("B", window)],
            graph=graph,
            coverage=None,
            code_index=drifted,
        ),
        recipes=stored.recipes,
    )

    assert current.composites == ((DAC2A_BILATERAL, None),)
    assert dependency_changes(stored.as_json(), current) == (f"composites:{DAC2A_BILATERAL}",)


_MARKED = (("partial:provenance/OECDDAC2A", "2025"),)


@pytest.mark.parametrize(
    ("stored_horizon", "current_horizon", "expected"),
    [
        pytest.param(_MARKED, (), ("held_back:partial:provenance/OECDDAC2A",), id="mark-to-none"),
        pytest.param((), _MARKED, ("held_back:partial:provenance/OECDDAC2A",), id="mark-appears"),
        pytest.param(_MARKED, _MARKED, (), id="equal-horizons"),
    ],
)
def test_a_moved_partial_mark_changes_the_fingerprint_while_the_sources_hold(
    stored_horizon, current_horizon, expected
):
    stored = replace(_BASE, held_back=stored_horizon).as_json()
    assert dependency_changes(stored, replace(_BASE, held_back=current_horizon)) == expected


def test_applied_horizons_records_marks_and_declared_projections():
    crs = "provenance/OECDCreditorReportingSystem"
    imf = "provenance/IMFWorldEconomicOutlook"
    with bound_catalogue(documenting({crs: dev_provenance_nodes()[crs]})):
        assert applied_horizons([crs, imf, "provenance/Unlisted"]) == (
            (f"partial:{crs}", "2025"),
            (f"projected:{imf}", "Estimated"),
        )
    assert applied_horizons([crs]) == ()


def _ledger_nodes(north: str | None, south: str | None) -> dict[str, dict[str, tuple[str, ...]]]:
    """`LEDGER`'s member provenances as the catalogue documents them, each marking the partial
    period given, or none."""
    crs = dev_provenance_nodes()["provenance/OECDCreditorReportingSystem"]
    unmarked = {prop: values for prop, values in crs.items() if prop != "partialObservationDate"}
    return {
        provenance: unmarked if mark is None else {**unmarked, "partialObservationDate": (mark,)}
        for provenance, mark in ((NORTH, north), (SOUTH, south))
    }


@pytest.mark.parametrize(
    ("north", "south", "horizon"),
    [
        pytest.param("2026", None, ((f"partial:{LEDGER}", "2026"),), id="one-member"),
        pytest.param("2026", "2026", ((f"partial:{LEDGER}", "2026"),), id="both-agree"),
        pytest.param("2026", "2025", ((f"partial:{LEDGER}", "2025,2026"),), id="both-differ"),
        pytest.param(None, None, (), id="none"),
    ],
)
def test_a_dataset_of_two_member_provenances_holds_back_each_period_a_member_marks(
    north, south, horizon
):
    """`dataset/Ledger`'s series sit under two member provenances, which the catalogue
    documents, and the dataset holds back every period either marks partial. The members come
    from the bound code index, whatever dataset the request elects; outside it the id is a
    provenance the catalogue does not document."""
    request = _request(_STAT_VAR, RequestedWindow(kind="all"))

    with bound_catalogue(documenting(_ledger_nodes(north, south))):
        assert applied_horizons([LEDGER]) == ()
        with bound_ledger_index():
            assert applied_horizons([LEDGER]) == horizon
            dependencies = build_dependencies(
                [request],
                source_refs=[LEDGER],
                provenance_refresh={},
                conversion_records=(),
                latest_years={},
                candidate_provenances=(),
                scope_settled=True,
            )
    assert dependencies.held_back == horizon


# A third member provenance the Ledger gains in a later code index.
_EAST = "provenance/LedgerEast"


@pytest.mark.parametrize(
    ("source", "before", "after", "changed"),
    [
        pytest.param(
            LEDGER,
            {NORTH: "2026-01-01", SOUTH: "2026-03-01"},
            {NORTH: "2026-02-01", SOUTH: "2026-03-01"},
            (f"revisions:{LEDGER}",),
            id="a-member-moves-under-a-newer-member",
        ),
        pytest.param(
            LEDGER,
            {NORTH: "2026-01-01", SOUTH: "2026-03-01"},
            {NORTH: "2026-01-01", SOUTH: "2026-03-01", _EAST: "2026-02-01"},
            (f"member_sets:{LEDGER}", f"revisions:{LEDGER}"),
            id="a-member-added",
        ),
        pytest.param(
            LEDGER,
            {NORTH: "2026-01-01", SOUTH: "2026-03-01"},
            {NORTH: "2026-01-01", SOUTH: "2026-03-01", _EAST: None},
            (f"member_sets:{LEDGER}",),
            id="a-member-added-with-no-date",
        ),
        pytest.param(
            LEDGER,
            {NORTH: "2026-01-01", SOUTH: "2026-03-01"},
            {SOUTH: "2026-03-01"},
            (f"member_sets:{LEDGER}", f"revisions:{LEDGER}"),
            id="a-member-removed",
        ),
        pytest.param(
            LEDGER,
            {NORTH: None, SOUTH: "2026-03-01"},
            {SOUTH: "2026-03-01"},
            (f"member_sets:{LEDGER}", f"revisions:{LEDGER}"),
            id="a-member-with-no-date-removed",
        ),
        pytest.param(
            LEDGER,
            {NORTH: "2026-01-01", SOUTH: "2026-03-01"},
            {NORTH: None, SOUTH: "2026-03-01"},
            (),
            id="a-member-date-unread-is-unknown",
        ),
        pytest.param(
            PLAIN, {PLAIN: "2026-03-01"}, {PLAIN: "2026-03-01"}, (), id="plain-table-unchanged"
        ),
    ],
)
def test_a_declared_dataset_is_stale_when_a_member_moves_or_its_membership_changes(
    source, before, after, changed
):
    """The run records the dataset's newest member date in `sources`, a digest of each
    member with its own date in `revisions` and a digest of the members alone in
    `member_sets`. A member moving from January to February under another at March leaves
    the newest date at March and moves the revision. A member added or removed moves the
    member set, whether or not its date is known. A member whose date the graph stops
    serving makes the revision unknown, and an unknown revision never differs. A plain table
    records its date alone and no `revisions` or `member_sets` entry."""
    request = _request(_STAT_VAR, RequestedWindow(kind="all"))

    def graph(dates: dict[str, str | None]) -> FakeGraphReader:
        return FakeGraphReader(
            arcs={
                dcid: {"lastDataRefreshDate": (date,)}
                for dcid, date in dates.items()
                if date is not None
            }
        )

    def members(dates: dict[str, str | None]) -> tuple[str, ...]:
        return tuple(sorted(dates.keys() - {PLAIN}))

    with bound_ledger_index(members(before)):
        stored = build_dependencies(
            [request],
            source_refs=[source],
            provenance_refresh=probe_provenance_refresh([source], graph=graph(before)),
            conversion_records=(),
            latest_years={},
            candidate_provenances=(),
            scope_settled=True,
        )
    with bound_ledger_index(members(after)) as index:
        refreshed = refreshed_dependencies(
            stored, [request], graph=graph(after), coverage=None, code_index=index
        )

    assert stored.sources == refreshed.sources == ((source, "2026-03-01"),)
    assert dependency_changes(stored.as_json(), refreshed) == changed
    if source == PLAIN:
        assert not {"revisions", "member_sets"} & stored.as_json().keys()
        assert stored == refreshed


@pytest.mark.parametrize(
    ("after", "changed"),
    [
        pytest.param({NORTH: "2026-01-01", SOUTH: "2026-03-01"}, (), id="same-set"),
        pytest.param(
            {NORTH: "2026-01-01", SOUTH: "2026-03-01", _EAST: "2026-02-01"},
            (f"revisions:{LEDGER}",),
            id="a-member-added",
        ),
    ],
)
def test_a_stored_fingerprint_with_no_member_sets_key_does_not_know_the_member_set(after, changed):
    """A fingerprint stored before `member_sets` was recorded names no member set, so its
    member set is unknown, as an unknown date is, and never differs; its other members
    compare as stored."""
    request = _request(_STAT_VAR, RequestedWindow(kind="all"))
    before = {NORTH: "2026-01-01", SOUTH: "2026-03-01"}

    def graph(dates: dict[str, str]) -> FakeGraphReader:
        return FakeGraphReader(
            arcs={dcid: {"lastDataRefreshDate": (date,)} for dcid, date in dates.items()}
        )

    with bound_ledger_index(tuple(sorted(before))):
        stored = build_dependencies(
            [request],
            source_refs=[LEDGER],
            provenance_refresh=probe_provenance_refresh([LEDGER], graph=graph(before)),
            conversion_records=(),
            latest_years={},
            candidate_provenances=(),
            scope_settled=True,
        )
    with bound_ledger_index(tuple(sorted(after))) as index:
        refreshed = refreshed_dependencies(
            stored, [request], graph=graph(after), coverage=None, code_index=index
        )
    unkeyed = stored.as_json()
    assert unkeyed.pop("member_sets")

    assert dependency_changes(unkeyed, refreshed) == changed


@pytest.mark.parametrize(
    ("source", "origins", "keyed"),
    [
        pytest.param(LEDGER, {NORTH: DFO, SOUTH: DFO}, True, id="two-dfo-members"),
        pytest.param(LEDGER, {NORTH: DFO, SOUTH: BASE}, False, id="a-base-member"),
        pytest.param(LEDGER, {NORTH: DFO}, False, id="an-unlisted-member"),
        pytest.param(SOLO, {SOLO_MEMBER: DFO}, True, id="one-member"),
    ],
)
def test_a_mint_of_a_declared_dataset_keys_on_the_import_its_members_name(source, origins, keyed):
    """The run's source is the dataset's id, which the catalogue does not list; its member
    provenances are what the catalogue lists, so the run keys on the import when each is
    DFO's."""
    catalogue = FakeCatalogue(
        provenances={ref: provenance_row(ref, origin) for ref, origin in origins.items()},
        dfo_variables=frozenset({_BARE_STAT_VAR}),
    )
    with bound_catalogue(catalogue), bound_ledger_index():
        dependencies = build_dependencies(
            [_request(_STAT_VAR, RequestedWindow(kind="all"))],
            source_refs=[source],
            provenance_refresh={},
            conversion_records=(),
            latest_years={},
            candidate_provenances=[next(iter(origins))],
            scope_settled=True,
        )

    assert dependencies.imported_data == (current_release().imported_data if keyed else None)


def test_a_source_with_no_date_on_both_sides_is_unchanged():
    current = replace(_BASE, sources=(("provenance/IMF", None),))
    assert dependency_changes(current.as_json(), current) == ()


def _record(*, recipe_id: str, provenance: str, refresh: str | None) -> ConversionRecord:
    return ConversionRecord(
        recipe_id=recipe_id,
        exchange_rate_table_version="sha256:rates",
        deflator_table_version=None,
        native_currency="USD",
        native_unit_ref="USDollar",
        table_provenance_id=provenance,
        table_refresh_date=refresh,
        fallback_count=0,
        fallback_examples=(),
        projected_count=0,
        projected_examples=(),
    )


def _request(stat_var: str, window: RequestedWindow) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=window,
    )


def test_build_dependencies_records_what_the_run_dispatched():
    open_window = election_window(RequestedWindow(kind="range", start_year=2015), clock_year=2026)
    record = _record(recipe_id=_RECIPE_ID, provenance="provenance/Tables", refresh="2026-09-30")

    dependencies = build_dependencies(
        [_request("dcid:B", open_window), _request("A", open_window)],
        source_refs=["provenance/X", "provenance/X", "provenance/W"],
        provenance_refresh={
            "provenance/X": ProvenanceRefresh("2026-10-07"),
            "provenance/W": ProvenanceRefresh(None),
        },
        conversion_records=[record, None, record],
        latest_years={},
        candidate_provenances=(),
        scope_settled=True,
    )

    assert dependencies.members == members_digest(["A", "B"])
    assert dependencies.sources == (("provenance/W", None), ("provenance/X", "2026-10-07"))
    assert dependencies.conversion_sources == (("provenance/Tables", "2026-09-30"),)
    assert dependencies.recipes == (recipe_dependency_fingerprint(_RECIPE_ID),)
    assert dependencies.window == (2015, 2026)
    assert dependencies.as_json() == {
        "schema": 3,
        "members": members_digest(["A", "B"]),
        "sources": [
            {"ref": "provenance/W", "token": None},
            {"ref": "provenance/X", "token": "2026-10-07"},
        ],
        "conversion_sources": [{"ref": "provenance/Tables", "token": "2026-09-30"}],
        "recipes": [{"id": _RECIPE_ID, "digest": recipe_dependency_fingerprint(_RECIPE_ID)[1]}],
        "held_back": [],
        "window": {"start_year": 2015, "end_year": 2026},
    }


_TABLES = "provenance/Tables"


def _keyed_run(
    source_origins: dict[str, DataCommons],
    tables: DataCommons,
    *,
    held_by_dfo: bool = True,
) -> Dependencies:
    """The fingerprint of a run over the sources `source_origins` names, converted under
    `_TABLES`, with the bound catalogue listing each provenance under the origin given."""
    record = _record(recipe_id=_RECIPE_ID, provenance=_TABLES, refresh="2026-09-30")
    rows = {ref: provenance_row(ref, origin) for ref, origin in source_origins.items()}
    catalogue = FakeCatalogue(
        provenances={**rows, _TABLES: provenance_row(_TABLES, tables)},
        dfo_variables=frozenset({_BARE_STAT_VAR} if held_by_dfo else ()),
    )
    with bound_catalogue(catalogue):
        return build_dependencies(
            [_request(_STAT_VAR, RequestedWindow(kind="all"))],
            source_refs=source_origins,
            provenance_refresh={},
            conversion_records=[record],
            latest_years={},
            candidate_provenances=(),
            scope_settled=True,
        )


@pytest.mark.parametrize(
    ("source_origins", "tables", "keyed"),
    [
        pytest.param({"provenance/X": DFO, "provenance/Y": DFO}, DFO, True, id="all-dfo"),
        pytest.param({"provenance/X": DFO, "provenance/Y": BASE}, DFO, False, id="base-source"),
        pytest.param({"provenance/X": DFO, "undata/Y": UN_SYSTEM}, DFO, False, id="un-source"),
        pytest.param({"provenance/X": DFO}, BASE, False, id="base-rate-tables"),
    ],
)
def test_a_run_keys_on_the_bound_import_only_when_every_provenance_is_dfos(
    source_origins, tables, keyed
):
    dependencies = _keyed_run(source_origins, tables)

    expected = current_release().imported_data if keyed else None
    assert dependencies.imported_data == expected
    assert dependencies.as_json().get("imported_data") == expected
    assert decode_dependencies(dependencies.as_json()) == dependencies


def test_a_provenance_the_catalogue_does_not_list_keys_on_no_import():
    with bound_catalogue(FakeCatalogue()):
        dependencies = build_dependencies(
            [_request(_STAT_VAR, RequestedWindow(kind="all"))],
            source_refs=["provenance/X"],
            provenance_refresh={},
            conversion_records=(),
            latest_years={},
            candidate_provenances=(),
            scope_settled=True,
        )

    assert dependencies.imported_data is None


def test_a_run_over_a_statvar_another_origin_holds_keys_on_no_import():
    """The fake catalogue names base as holding every StatVar outside `dfo_variables`, so a
    base facet could win the member's election though the run dispatched DFO's."""
    assert _keyed_run({"provenance/X": DFO}, DFO, held_by_dfo=False).imported_data is None


@pytest.mark.unbound_release
def test_a_run_with_no_release_bound_keys_on_none():
    catalogue = FakeCatalogue(
        provenances={"provenance/X": provenance_row("provenance/X", DFO)},
        dfo_variables=frozenset({_BARE_STAT_VAR}),
    )
    with bound_catalogue(catalogue):
        assert run_imported_data(stat_vars=[_STAT_VAR], provenances=["provenance/X"]) is None


@pytest.mark.parametrize(
    "window",
    [
        RequestedWindow(kind="range", start_year=2015, end_year=2020),
        RequestedWindow(kind="all"),
        RequestedWindow(kind="latest"),
    ],
)
def test_a_window_that_reads_no_clock_has_no_window_member(window):
    dependencies = build_dependencies(
        [_request(_STAT_VAR, window)],
        source_refs=(),
        provenance_refresh={},
        conversion_records=(),
        latest_years={},
        candidate_provenances=(),
        scope_settled=True,
    )
    assert dependencies.window is None


def test_members_digest_ignores_order_prefix_and_repeats():
    assert members_digest(["dcid:B", "A", "B"]) == members_digest(["A", "B"])
    assert members_digest(["A", "B"]).startswith("sha256:")
    assert members_digest(["A"]) != members_digest(["A", "B"])


def test_a_recipe_without_a_body_records_no_digest():
    dependencies = build_dependencies(
        [_request(_STAT_VAR, RequestedWindow(kind="all"))],
        source_refs=(),
        provenance_refresh={},
        conversion_records=[_record(recipe_id="NoSuchRecipe", provenance="p", refresh=None)],
        latest_years={},
        candidate_provenances=(),
        scope_settled=True,
    )
    assert dependencies.recipes == (("NoSuchRecipe", None),)


_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=2,
    earliest_date="2015",
    latest_date="2016",
)

# A second member, so a run of both takes the group path (`generation._generate_group`).
_SECOND_STAT_VAR = "dcid:MalariaGrantCommitments"

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _csv(request: httpx.Request) -> str:
    """One observation for each StatVar the SDMX request names."""
    named = str(request.url.params.get("c[variableMeasured]", "")).split(",")
    return _CSV_HEADER + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},country/TGO,USD,GrantEquivalent,"
        "NotApplicable,OECD_DAC2A,2015,1000,,facet1\r\n"
        for stat_var in (_STAT_VAR, _SECOND_STAT_VAR)
        if stat_var in named or stat_var.removeprefix("dcid:") in named
    )


def _materialise(
    *,
    with_probe: bool,
    refreshed_during_fetch: str | None = None,
    members: int = 1,
    other_provenance: str | None = None,
):
    """Materialise `members` members (one or two) against a fake graph whose `OECD_DAC2A`
    refresh date reads 2026-10-07, moving to `refreshed_during_fetch` on the first SDMX request
    when given, and whose coverage also holds a facet of `other_provenance` when given.
    Returns the result, the refresh reads the run made, the graph and the requests."""
    stat_vars = (_STAT_VAR, _SECOND_STAT_VAR)[:members]
    bare = [stat_var.removeprefix("dcid:") for stat_var in stat_vars]
    arcs: dict[str, dict[str, tuple[str, ...]]] = {
        "OECD_DAC2A": {"lastDataRefreshDate": ("2026-10-07",)}
    }

    def _respond(request: httpx.Request) -> httpx.Response:
        if refreshed_during_fetch is not None:
            arcs["OECD_DAC2A"] = {"lastDataRefreshDate": (refreshed_during_fetch,)}
        return httpx.Response(
            200,
            text=_csv(request),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    sdmx = SdmxClient(
        base_url="https://datacommons.one.org/core/api", transport=httpx.MockTransport(_respond)
    )
    graph = FakeGraphReader(
        arcs=arcs, facets={(stat_var, "country/TGO"): [_FACET] for stat_var in bare}
    )
    facet_ids = ["facet1"] if other_provenance is None else ["facet1", "facetOther"]
    coverage = build_coverage_index(
        [
            (stat_var, facet_id, "country/DONOR", "country/TGO", [2015])
            for stat_var in bare
            for facet_id in facet_ids
        ],
        role_names={stat_var: RoleNames(donor="donor", recipient="recipient") for stat_var in bare},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            ),
            "facetOther": FacetMetadata(
                provenance_id=other_provenance or "", measurement_method="Other", unit="EUR"
            ),
        },
    )
    requests = [
        MaterialisationRequest(
            stat_var=stat_var,
            role_bindings={"recipient": ["country/TGO"]},
            declared_roles=("recipient",),
            facet_bindings={
                "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
                "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
                "unit": FacetBinding(state="bound", ref="USD"),
            },
            window=RequestedWindow(kind="all"),
        )
        for stat_var in stat_vars
    ]
    probe = (
        probe_collection_facets(
            requests,
            graph=graph,
            availability=sdmx,
            settle=True,
            coverage=coverage,
        )
        if with_probe
        else None
    )
    reads_before = len(graph.node_arcs_many_calls)
    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-1",
        capability_version="cap-1",
        coverage=coverage,
        precomputed_probe=probe,
    )
    refresh_reads = [
        dcids
        for dcids, properties in graph.node_arcs_many_calls[reads_before:]
        if "lastDataRefreshDate" in properties
    ]
    return result, refresh_reads, graph, requests


def test_a_run_takes_source_tokens_from_its_probe_and_reads_them_without_one():
    probed, probed_reads, _, _ = _materialise(with_probe=True)
    unprobed, unprobed_reads, _, _ = _materialise(with_probe=False)

    assert probed.dependencies.sources == (("OECD_DAC2A", "2026-10-07"),)
    assert probed.dependencies == unprobed.dependencies
    assert probed_reads == []
    assert unprobed_reads == [("OECD_DAC2A",)]


@pytest.mark.parametrize("members", [1, 2], ids=["member", "group"])
@pytest.mark.parametrize("with_probe", [True, False], ids=["probed", "unprobed"])
def test_a_refresh_during_the_fetch_records_the_pre_fetch_token_and_the_next_check_sees_it(
    with_probe, members
):
    """A run records the refresh date it read before its first SDMX request, on the member
    path and the group path alike, so a source refresh that lands while the rows stream is
    caught by the next freshness check."""
    result, _, graph, requests = _materialise(
        with_probe=with_probe, refreshed_during_fetch="2026-10-11", members=members
    )

    assert result.coverage.rows == members
    assert result.dependencies.sources == (("OECD_DAC2A", "2026-10-07"),)
    current = refreshed_dependencies(
        result.dependencies, requests, graph=graph, coverage=None, code_index=_INDEX
    )
    assert dependency_changes(result.dependencies.as_json(), current) == ("sources:OECD_DAC2A",)


@pytest.mark.parametrize("members", [1, 2], ids=["member", "group"])
@pytest.mark.parametrize(
    ("other_provenance", "keyed"),
    [(None, True), ("dc/base/Other", False), ("OECD_DAC2A_TWIN", True)],
    ids=["dfo-alone", "base-candidate", "dfo-candidate"],
)
def test_a_run_keys_on_no_import_when_its_election_ranked_a_facet_outside_dfo(
    bind_catalogue, other_provenance, keyed, members
):
    """A base facet the mixer holds for a StatVar the catalogue lists under DFO alone, at a
    place the catalogue's scan does not cover, is a candidate election ranks though the run
    dispatches DFO's. The run that ranked it keys on no import."""
    bind_catalogue(
        FakeCatalogue(
            provenances={
                ref: provenance_row(ref, DFO) for ref in ("OECD_DAC2A", "OECD_DAC2A_TWIN")
            },
            dfo_variables=frozenset({_BARE_STAT_VAR, _SECOND_STAT_VAR.removeprefix("dcid:")}),
        )
    )

    result, _, _, _ = _materialise(
        with_probe=False, members=members, other_provenance=other_provenance
    )

    assert result.dependencies.sources == (("OECD_DAC2A", "2026-10-07"),)
    assert result.dependencies.imported_data == (current_release().imported_data if keyed else None)


_DAC2A = "provenance/OECDDAC2A"
_DAC1 = "provenance/OECDDAC1"


@pytest.mark.parametrize(
    ("source", "stamped"),
    [
        pytest.param(_DAC2A, True, id="official-finance-table"),
        pytest.param(CRS_INCLUSIVE, True, id="composite-over-the-crs"),
        pytest.param(_DAC1, False, id="other-table"),
    ],
)
def test_a_run_over_an_official_finance_table_records_the_donor_membership(source, stamped):
    """A run whose sources include DAC2a or the CRS, a composite's components counted,
    records the donor membership it read under, and its stored fingerprint decodes with it; a
    run over another table records none."""
    dependencies = build_dependencies(
        [_request(_STAT_VAR, RequestedWindow(kind="all"))],
        source_refs=[source],
        provenance_refresh={},
        conversion_records=(),
        latest_years={},
        candidate_provenances=(),
        scope_settled=True,
    )

    expected = DONOR_MEMBERSHIP if stamped else None
    assert dependencies.donor_membership == expected
    assert dependencies.as_json().get("donor_membership") == expected
    decoded = decode_dependencies(dependencies.as_json())
    assert decoded is not None
    assert decoded.donor_membership == expected


@pytest.mark.parametrize(
    ("encoded", "unstamped"),
    [
        pytest.param(None, False, id="no-fingerprint"),
        pytest.param({"sources": [{"ref": _DAC2A, "token": "t"}]}, True, id="dac2a-unstamped"),
        pytest.param(
            {"sources": [{"ref": _DAC2A, "token": "t"}], "donor_membership": DONOR_MEMBERSHIP},
            False,
            id="dac2a-stamped",
        ),
        pytest.param(
            {"sources": [{"ref": _DAC2A, "token": "t"}], "donor_membership": "official_donors/0"},
            True,
            id="dac2a-stamped-with-another-membership",
        ),
        pytest.param(
            {"composites": [{"provenance": CRS_INCLUSIVE, "digest": "d"}]},
            True,
            id="crs-composite-unstamped",
        ),
        pytest.param({"sources": [{"ref": _DAC1, "token": "t"}]}, False, id="dac1"),
    ],
)
def test_a_stored_run_over_an_official_finance_table_without_the_membership_is_unstamped(
    encoded, unstamped
):
    assert unstamped_donor_membership(encoded) is unstamped


_GROWTH = "dcid:GrowthRate_Amount_EconomicActivity_GrossDomesticProduction"
_WDI = "provenance/WorldDevelopmentIndicators"


def _growth_request(stat_type: str | None) -> MaterialisationRequest:
    """A request for the growth rate as `adapter.to_materialisation_request` builds it, its
    `stated_unit` the one `stat_type` fixes."""
    window = election_window(RequestedWindow(kind="range", start_year=2015), clock_year=2026)
    return MaterialisationRequest(
        stat_var=_GROWTH,
        role_bindings={},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=window,
        stat_type=stat_type,
        stated_unit=stated_unit_of(stat_type),
    )


@pytest.mark.parametrize("composed", [False, True], ids=["group", "composite"])
@pytest.mark.parametrize(
    ("minted_stat_type", "now_stat_type", "changed"),
    [
        pytest.param(None, "growthRate", ("stated_units:" + _GROWTH,), id="minted-before-the-rule"),
        pytest.param("growthRate", "growthRate", (), id="minted-under-the-rule"),
        pytest.param("growthRate", None, ("stated_units:" + _GROWTH,), id="rule-withdrawn"),
        pytest.param(None, None, (), id="no-unit-fixed"),
    ],
)
def test_a_head_rebuilds_when_the_unit_its_mint_stated_differs_from_the_rule_now(
    minted_stat_type, now_stat_type, changed, composed
):
    """A head minted with identical upstream inputs differs only on `stated_units` when the
    unit a mint states for its unitless rows has moved, so a head minted before the growth
    rate's `Percent` rule rebuilds at its next check, and one the rule leaves alone serves.
    A composite's fingerprint keeps the units its components state, since its check reads
    the component requests."""
    minted = build_dependencies(
        [_growth_request(minted_stat_type)],
        source_refs=[_WDI],
        provenance_refresh={_WDI: ProvenanceRefresh("2026-11-01")},
        conversion_records=[None],
        latest_years={},
        candidate_provenances=(),
        scope_settled=True,
    )
    if composed:
        component = SimpleNamespace(result=SimpleNamespace(dependencies=minted))
        minted = composite_module.dependencies(
            cast("Any", [component]),
            composite=cast("Any", SimpleNamespace(provenance=CRS_INCLUSIVE)),
            requests=[_growth_request(minted_stat_type)],
            digest=cast("str", declared_composite_digest(CRS_INCLUSIVE, index=_INDEX)),
        )
    stored = minted.as_json()
    decoded = decode_dependencies(stored)
    assert decoded is not None and decoded.stated_units == minted.stated_units

    now = refreshed_dependencies(
        minted,
        [_growth_request(now_stat_type)],
        graph=FakeGraphReader(arcs={_WDI: {"lastDataRefreshDate": ("2026-11-01",)}}),
        coverage=None,
        code_index=_INDEX,
    )

    assert dependency_changes(stored, now) == changed
