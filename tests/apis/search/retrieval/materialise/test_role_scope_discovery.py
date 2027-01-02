from __future__ import annotations

import dataclasses
import functools

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.materialise.dispatch import (
    materialise,
)
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import graph_confirm_resolve
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.platform.vocabulary.roles import axis_for_role
from tests.apis.search.support._fake_coverage import (
    CoverageRow,
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.indexes.series_coverage.support import BUILD_EPOCH_YEAR
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "TESTFIXTURE/RoleScopeDiscovery/Flow"
_SV_A = "TESTFIXTURE/RoleScopeDiscovery/FlowA"
_SV_B = "TESTFIXTURE/RoleScopeDiscovery/FlowB"


def _role_arcs(declared_roles: tuple[str, ...] | None) -> dict:
    arcs: dict = {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }
    if declared_roles is None or declared_roles == ("observationAbout",):
        return arcs
    arcs["observationProperties"] = {"nodes": [{"dcid": r} for r in declared_roles]}
    return arcs


def _shape(
    *, declared_roles: tuple[str, ...] | None, sv_dcids: tuple[str, ...] = (_SV,)
) -> ShapeDraft:
    return ShapeDraft(
        shape_id="test_role_scope_discovery_shape",
        label="test flow",
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={dcid: _role_arcs(declared_roles) for dcid in sv_dcids},
        slot_taxonomy={},
        declared_roles=declared_roles,
    )


def _facet(obs_count: int, facet_id: str = "f1", provenance_id: str | None = None) -> Facet:
    return Facet(
        earliest_date="2010",
        latest_date="2020",
        obs_count=obs_count,
        dates=["2020"],
        values=[1.0],
        facet_id=facet_id,
        provenance_id=provenance_id,
    )


_UNBOUND_DONOR = "TESTFIXTURE/RoleScopeDiscovery/UnboundDonor"
_UNBOUND_RECIPIENT = "TESTFIXTURE/RoleScopeDiscovery/UnboundRecipient"


def _coverage_seed_for(
    role_name: str,
    members: list[str],
    svs: list[str],
    *,
    filters: dict[str, list[str]] | None = None,
    time_period: list[str] | None = None,
    facet_id: str = "f1",
) -> tuple[list[CoverageRow], dict[str, RoleNames]]:
    """Unbound axes use a placeholder dcid. Coverage rows have no facet metadata, so facet filters
    are left out.
    """
    discover_axis = axis_for_role(role_name)
    assert discover_axis is not None, f"{role_name!r} has no flow axis"
    opposite_role_name, opposite_dcids = next(iter(filters.items())) if filters else (None, None)
    opposite_dcids = opposite_dcids or [
        _UNBOUND_DONOR if discover_axis == "destination" else _UNBOUND_RECIPIENT
    ]
    years = [int(y) for y in time_period] if time_period else [2020]
    rows: list[CoverageRow] = [
        (sv, facet_id, *((opp, member) if discover_axis == "destination" else (member, opp)), years)
        for sv in svs
        for member in members
        for opp in opposite_dcids
    ]
    role_names = {
        sv: (
            RoleNames(donor=opposite_role_name or "creditor", recipient=role_name)
            if discover_axis == "destination"
            else RoleNames(donor=role_name, recipient=opposite_role_name or "debtor")
        )
        for sv in svs
    }
    return rows, role_names


def _resolve(shape: ShapeDraft, sdmx: FakeSdmxClient, **kwargs):
    monkeypatch = kwargs.pop("monkeypatch", None)
    coverage_rows = kwargs.pop("coverage_rows", None)
    coverage_role_names = kwargs.pop("coverage_role_names", None)
    coverage_facet_metadata = kwargs.pop("coverage_facet_metadata", None)
    coverage_snapshot = empty_coverage_snapshot()
    if coverage_rows is not None:
        assert monkeypatch is not None, "coverage_rows needs monkeypatch to seed it"
        _coverage_index = patch_coverage(
            monkeypatch,
            coverage_rows,
            role_names=coverage_role_names or {},
            facet_metadata=coverage_facet_metadata,
        )
        coverage_snapshot = FakeCoverageService(_coverage_index).snapshot()
    return graph_confirm_resolve(
        shape=shape,
        bindings=kwargs.pop("bindings", []),
        subject_dcids=kwargs.pop("subject_dcids", []),
        origin_dcids=kwargs.pop("origin_dcids", None),
        graph=FakeGraph(raise_on_call=True),
        sdmx=sdmx,
        discover_scope=True,
        coverage_snapshot=coverage_snapshot,
        **kwargs,
        within=None,
    )


def _read_years(result: Materialised) -> list[str] | None:
    years = result.read_plan.years if result.read_plan is not None else None
    if not isinstance(years, TimeWindow):
        return None
    return [str(y) for y in range(years.start_year, years.end_year + 1)]


def test_discover_scope_off_by_default_still_variable_not_resolved():
    shape = _shape(declared_roles=("creditor", "debtor"))
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=[],
        origin_dcids=None,
        graph=FakeGraph(raise_on_call=True),
        sdmx=sdmx,
        coverage_snapshot=empty_coverage_snapshot(),
        within=None,
    )

    assert isinstance(result, NoDataDraft)
    assert result.reason == "variable_not_resolved"
    assert sdmx.availability_calls == []


def test_neither_axis_bound_discovers_destination_with_no_opposite_filter(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN", "country/UGA"], [_SV])
    observations = {_SV: {(("debtor", "country/KEN"),): [_facet(4)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    assert result.discovered_scope is not None
    assert result.discovered_scope.role_name == "debtor"
    assert result.discovered_scope.filters == {}
    assert sdmx.availability_calls == []


def test_discover_role_scope_headline_reflects_open_axis_population(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN", "country/UGA"], [_SV])
    observations = {_SV: {(("debtor", "country/KEN"),): [_facet(4)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    assert result.headline is not None
    assert result.headline.year == 2020
    assert result.headline.year_named is False  # no date_request passed
    assert result.headline.observations == 2
    assert result.headline.series == 2
    assert result.headline.role_counts == {"creditor": 1, "debtor": 2}


def test_origin_bound_carries_the_opposite_role_filter(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    filters = {"creditor": ["country/FRA"]}
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV], filters=filters)
    observations = {_SV: {(("creditor", "country/FRA"), ("debtor", "country/KEN")): [_facet(4)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape,
        sdmx,
        origin_dcids=["country/FRA"],
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert result.discovered_scope.filters == filters
    assert result.discovered_scope.member_dcids == ["country/KEN"]
    assert sdmx.availability_calls == []


def test_multiple_origins_carry_the_full_opposite_role_filter(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    origins = ["country/FRA", "country/USA"]
    filters = {"creditor": origins}
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV], filters=filters)
    observations = {_SV: {(("creditor", origins[1]), ("debtor", "country/KEN")): [_facet(4)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})
    _auto_coverage_index_1 = patch_coverage(monkeypatch, rows, role_names=role_names)

    result = materialise(
        shape,
        [],
        {"creditor": origins},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=sdmx,
        discover_scope=True,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.discovered_scope is not None
    assert result.discovered_scope.filters == filters
    assert result.discovered_scope.member_dcids == ["country/KEN"]
    assert sdmx.availability_calls == []


def test_origin_only_signature_without_discovery_stays_role_incompatible():
    shape = _shape(declared_roles=("financingProvider",))

    direct = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=["country/KEN"],
        origin_dcids=None,
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage_snapshot=empty_coverage_snapshot(),
        within=None,
    )
    assert isinstance(direct, NoDataDraft)
    assert direct.reason == "role_incompatible"

    via_materialise = materialise(
        shape,
        [],
        {},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        within=None,
    )
    assert isinstance(via_materialise, NoDataDraft)
    assert via_materialise.reason == "role_not_resolved"


def _provider_only_seed(
    members: list[str], svs: list[str]
) -> tuple[list[CoverageRow], dict[str, RoleNames]]:
    rows: list[CoverageRow] = [
        (sv, "f1", member, ABSENT_ENTITY, [2020]) for sv in svs for member in members
    ]
    return rows, {sv: RoleNames(donor="financingProvider", recipient=None) for sv in svs}


@pytest.mark.parametrize(
    "seed",
    [
        functools.partial(_coverage_seed_for, "financingProvider"),
        _provider_only_seed,
    ],
    ids=["two-role-coverage", "provider-only-coverage"],
)
def test_origin_only_signature_discovers_the_origin_axis(monkeypatch, seed):
    shape = _shape(declared_roles=("financingProvider",))
    rows, role_names = seed(["country/DEU", "country/FRA"], [_SV])
    observations = {_SV: {(("financingProvider", "country/FRA"),): [_facet(5)]}}
    _auto_coverage_index_1 = patch_coverage(monkeypatch, rows, role_names=role_names)

    direct = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=[],
        origin_dcids=None,
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        discover_scope=True,
        coverage_snapshot=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        within=None,
    )
    assert isinstance(direct, Materialised)
    assert direct.discovered_scope.role_name == "financingProvider"
    assert direct.discovered_scope.axis == "origin"
    assert direct.discovered_scope.member_dcids == ["country/DEU", "country/FRA"]

    via_materialise = materialise(
        shape,
        [],
        {},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        discover_scope=True,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        within=None,
    )
    assert isinstance(via_materialise, Materialised)


@pytest.mark.parametrize(
    "seed",
    [
        functools.partial(_coverage_seed_for, "financingProvider"),
        _provider_only_seed,
    ],
    ids=["two-role-coverage", "provider-only-coverage"],
)
@pytest.mark.parametrize("discover_scope", [False, True])
def test_origin_only_signature_confirms_at_its_bound_origin(seed, discover_scope):
    shape = _shape(declared_roles=("financingProvider",))
    sdmx = FakeSdmxClient(observations={}, availability={})
    rows, role_names = seed(["country/FRA"], [_SV])

    result = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=[],
        origin_dcids=["country/FRA"],
        graph=FakeGraph(raise_on_call=True),
        sdmx=sdmx,
        discover_scope=discover_scope,
        coverage_snapshot=FakeCoverageService(
            build_coverage_index(rows, role_names=role_names)
        ).snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.has_data
    assert result.sv_dcids == [_SV]
    assert result.discovered_scope is None
    assert result.destination_confirmed is None
    assert sdmx.availability_calls == []


def _constrained(arcs: dict, flow_type: str) -> dict:
    return {
        **arcs,
        "constraintProperties": {"nodes": [{"dcid": "flowType"}]},
        "flowType": {"nodes": [{"dcid": flow_type}]},
    }


@pytest.mark.parametrize("discover_scope", [False, True])
def test_a_bound_origin_confirms_the_donor_total_beside_an_optional_recipient(discover_scope):
    provider, pair = ("financingProvider",), ("financingProvider", "financingRecipient")
    shape = dataclasses.replace(
        _shape(declared_roles=pair),
        sv_arc_facts={
            _SV_A: _constrained(_role_arcs(provider), "Service"),
            _SV_B: _constrained(_role_arcs(pair), "Arrears"),
        },
        optional_roles=frozenset({"financingRecipient"}),
    )
    coverage = build_coverage_index(
        [
            (_SV_A, "f1", "country/FRA", ABSENT_ENTITY, [2020]),
            (_SV_B, "f1", "country/FRA", "country/KEN", [2020]),
        ],
        role_names={
            _SV_A: RoleNames(donor="financingProvider", recipient=None),
            _SV_B: RoleNames(donor="financingProvider", recipient="financingRecipient"),
        },
    )

    result = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=[],
        origin_dcids=["country/FRA"],
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        discover_scope=discover_scope,
        coverage_snapshot=FakeCoverageService(coverage).snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.has_data
    assert result.sv_dcids == [_SV_A]
    assert result.discovered_scope is None


def test_origin_only_signature_with_named_subject_skips_discovery():
    """A named subject on an origin-only shape skips discovery, which would silently drop the entity
    and enumerate the whole provider axis.
    """
    shape = _shape(declared_roles=("financingProvider",))
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=["country/KEN"],
        origin_dcids=None,
        graph=FakeGraph(raise_on_call=True),
        sdmx=sdmx,
        discover_scope=True,
        coverage_snapshot=empty_coverage_snapshot(),
        within=None,
    )

    assert isinstance(result, NoDataDraft)
    assert result.reason == "role_incompatible"
    assert sdmx.availability_calls == []


def test_dateless_request_carries_no_time_filter(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV])
    observations = {_SV: {(("debtor", "country/KEN"),): [_facet(3)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=None,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) is None


def test_exact_year_becomes_a_single_element_time_filter(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=2020, end_year=2020), latest=False)
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV], time_period=["2020"])
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=date_request,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) == ["2020"]
    assert result.coverage.window == TimeWindow(start_year=2020, end_year=2020)


def test_bounded_window_becomes_an_explicit_year_list(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=2018, end_year=2020), latest=False)
    rows, role_names = _coverage_seed_for(
        "debtor", ["country/KEN"], [_SV], time_period=["2018", "2019", "2020"]
    )
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=date_request,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) == ["2018", "2019", "2020"]
    assert result.coverage.window == TimeWindow(start_year=2018, end_year=2020)


def test_open_start_window_floors_at_the_configured_minimum_year(monkeypatch):
    """Coverage's bitmask cannot represent a year before its epoch (1960, equal to the
    `SEARCH_SCOPE_MIN_YEAR` default), so an open start floors there.
    """
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(end_year=BUILD_EPOCH_YEAR + 2), latest=False)
    time_period = [str(y) for y in range(BUILD_EPOCH_YEAR, BUILD_EPOCH_YEAR + 3)]
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV], time_period=time_period)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=date_request,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) == time_period
    assert result.coverage.window == TimeWindow(
        start_year=BUILD_EPOCH_YEAR, end_year=BUILD_EPOCH_YEAR + 2
    )


def test_explicit_pre_floor_start_reports_the_floored_window(monkeypatch, search_settings):
    """The reported window is the floored read, not the requested one, so a member with only earlier
    data reads as out of range. The floor is set to 2015, above the requested start.
    """
    search_settings(scope_min_year=2015)
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=2005, end_year=2020), latest=False)
    time_period = [str(y) for y in range(2015, 2021)]
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV], time_period=time_period)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=date_request,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) == time_period
    assert result.coverage.window == TimeWindow(start_year=2015, end_year=2020)


def test_open_end_window_caps_at_the_current_year(monkeypatch):
    """The pinned date is 2026-06-23, so an open end caps at 2026."""
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=2024), latest=False)
    rows, role_names = _coverage_seed_for(
        "debtor", ["country/KEN"], [_SV], time_period=["2024", "2025", "2026"]
    )
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=date_request,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) == ["2024", "2025", "2026"]
    assert result.coverage.window == TimeWindow(start_year=2024, end_year=2026)


def test_latest_request_carries_no_time_filter_but_resolves_global_coverage_window(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=None, latest=True)
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV])
    observations = {_SV: {(("debtor", "country/KEN"),): [_facet(1)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape,
        sdmx,
        date_request=date_request,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert _read_years(result) is None
    assert result.coverage.window == TimeWindow(start_year=2020, end_year=2020)


def test_window_too_long_refuses_before_any_read(search_settings):
    search_settings(scope_max_window_years=2)
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=2020, end_year=2026), latest=False)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(shape, sdmx, date_request=date_request)

    assert isinstance(result, UnsupportedDraft)
    assert result.code == "scope_too_broad"
    assert result.pointer == "/definition/identity/entities/destination"
    assert "year" in result.detail
    assert sdmx.availability_calls == []


def test_unit_and_source_bound_facets_reach_the_envelope(monkeypatch):
    """Coverage has no per-row facet metadata, so a facet-axis filter is recorded but never narrows
    the lookup, unlike the opposite-role binding.
    """
    shape = _shape(declared_roles=("creditor", "debtor"))
    bindings = [
        SlotBindingDraft(
            axis="source", property_dcid="provenance", kind="value", value_dcids=["source/OECD"]
        ),
        SlotBindingDraft(axis="what", property_dcid="unit", kind="value", value_dcids=["USDollar"]),
    ]
    filters = {"provenance": ["source/OECD"], "unit": ["USDollar"]}
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV])
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        bindings=bindings,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert isinstance(result, Materialised)
    assert result.discovered_scope.filters == filters
    assert sdmx.availability_calls == []


def test_window_entirely_before_the_floor_reports_no_observations():
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=1950, end_year=1950), latest=False)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(shape, sdmx, date_request=date_request)

    assert isinstance(result, NoDataDraft)
    assert result.reason == "no_observations"
    assert result.sv_dcids == [_SV]
    assert sdmx.availability_calls == []


def test_window_entirely_after_the_current_year_reports_no_observations():
    shape = _shape(declared_roles=("creditor", "debtor"))
    date_request = DateRequest(window=TimeWindow(start_year=2030), latest=False)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(shape, sdmx, date_request=date_request)

    assert isinstance(result, NoDataDraft)
    assert result.reason == "no_observations"
    assert result.sv_dcids == [_SV]
    assert sdmx.availability_calls == []


def test_empty_members_reports_no_observations():
    shape = _shape(declared_roles=("creditor", "debtor"))
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(shape, sdmx)

    assert isinstance(result, NoDataDraft)
    assert result.reason == "no_observations"
    assert result.sv_dcids == [_SV]


def test_empty_statvars_reports_no_observations():
    shape = _shape(declared_roles=("creditor", "debtor"))
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(shape, sdmx)

    assert isinstance(result, NoDataDraft)
    assert result.reason == "no_observations"
    assert result.sv_dcids == [_SV]


def test_role_index_by_sv_covers_every_confirmed_sv(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"), sv_dcids=(_SV_A, _SV_B))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV_A, _SV_B])
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    assert result.role_index_by_sv is not None
    assert _SV_A in result.role_index_by_sv
    assert _SV_B in result.role_index_by_sv
    assert [c.facet_id for c in result.role_index_by_sv[_SV_A]] == ["f1"]
    assert [c.facet_id for c in result.role_index_by_sv[_SV_B]] == ["f1"]


def test_confirmed_svs_keep_surviving_svs_order(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"), sv_dcids=(_SV_A, _SV_B))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV_B, _SV_A])
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [_SV_A, _SV_B]


def test_sources_dimension_counts_the_served_facet_and_the_role_index_keeps_every_source(
    monkeypatch,
):
    """The role index keeps every candidate's provenance, while the sources dimension counts only
    the served facet.
    """
    shape = _shape(declared_roles=("creditor", "debtor"))
    rows: list[CoverageRow] = [
        (_SV, "fA", _UNBOUND_DONOR, "country/KEN", [2020]),
        (_SV, "fB", _UNBOUND_DONOR, "country/KEN", [2020]),
    ]
    role_names = {_SV: RoleNames(donor="creditor", recipient="debtor")}
    facet_metadata = {
        "fA": FacetMetadata(provenance_id="source/A"),
        "fB": FacetMetadata(provenance_id="source/B"),
    }
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape,
        sdmx,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
        coverage_facet_metadata=facet_metadata,
    )

    assert isinstance(result, Materialised)
    assert result.coverage.dimensions[1].count == 1
    assert {c.provenance_id for c in result.role_index_by_sv[_SV]} == {"source/A", "source/B"}


def test_members_are_sorted_by_dcid(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    rows, role_names = _coverage_seed_for(
        "debtor", ["country/UGA", "country/FRA", "country/KEN"], [_SV]
    )
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    assert result.discovered_scope.member_dcids == ["country/FRA", "country/KEN", "country/UGA"]
    assert result.scope_member_dcids == result.discovered_scope.member_dcids


def test_discovered_scope_reports_the_shapes_own_member_count(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN", "country/UGA"], [_SV])
    observations = {_SV: {(("debtor", "country/KEN"),): [_facet(4)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    dims = result.coverage.dimensions
    assert dims is not None
    variables_dim = next(d for d in dims if d.label == "variables")
    assert variables_dim.count == 1


def test_discovered_scope_counts_confirmed_members_not_the_declared_population(monkeypatch):
    shape = _shape(declared_roles=("creditor", "debtor"), sv_dcids=(_SV_A, _SV_B))
    rows, role_names = _coverage_seed_for("debtor", ["country/KEN"], [_SV_A])
    observations = {_SV_A: {(("debtor", "country/KEN"),): [_facet(4)]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = _resolve(
        shape, sdmx, monkeypatch=monkeypatch, coverage_rows=rows, coverage_role_names=role_names
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [_SV_A]
    dims = result.coverage.dimensions
    assert dims is not None
    variables_dim = next(d for d in dims if d.label == "variables")
    assert variables_dim.count == 1
