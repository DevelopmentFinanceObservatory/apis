"""Tests for role-bearing bulk observations when the role-pair count exceeds the preview cap.
Coverage selects facets. SDMX fetches points for the selected facet. Tests cover truncation,
windowing, ranking, filtering, failures, and the bound-unit pipeline path.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.search.models.parts.warning_codes import (
    DEFLATOR_MISSING_OMITTED,
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_NO_DISPATCHABLE_FACET,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_SERIES_TRUNCATED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.observations import (
    OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
    OBSERVATIONS_PREVIEW_TOO_LARGE,
)
from dfo_apis.search.retrieval.clients.sdmx import official_role_series
from dfo_apis.search.retrieval.plans.facet_election import (
    merge_role_candidates,
    rank_role_candidates,
    role_n_obs,
)
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan
from dfo_apis.search.retrieval.plans.plan_series import PlanRoles
from dfo_apis.search.retrieval.plans.read_plan import read_in_years
from dfo_apis.search.runtime.errors import GraphDeadlineFailure
from dfo_apis.search.runtime.observation_settings import (
    observation_settings,
)
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import UnitRequest
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from search.engine.region.facets import facet_admitted
from search.engine.region.observations import bulk_role_series
from search.engine.region.observations import fetch as region_fetch
from search.engine.region.observations.bulk_conversion import (
    NATIVE_CURRENCY_SELECTION_REASON,
    BulkConversion,
    ConvertedPairs,
)
from search.engine.region.observations.bulk_role_series import (
    _bulk_role_series,
    _narrowest_common_role,
    _pair_rows,
    _preview_pairs,
    _served_pairs,
)
from search.engine.region.observations.served_years import no_points_in_served_years
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import FacetAxisFilter, RegionResult
from search.engine.region.state import EngineOptions
from tests._json_fields import json_fields
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import (
    FIXTURE_PROVENANCE,
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    ObsFacetFixture,
    build_materialise_double,
    build_observations_planned,
    bulk_plan,
    bulk_role_series_planned,
    csv_header,
    csv_row,
    door_roles_for_test_query,
    lead_selected,
    sdmx_double,
    unit_check_planned,
)
from tests.apis.search.support._role_candidates import role_candidate
from tests.data_tools.indexes.series_coverage.support import BUILD_EPOCH_YEAR
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "TEST/BulkRoleObs_Flow"
_SV_B = "TEST/BulkRoleObs_FlowB"
_DONOR = "country/BRDonor"
# One recipient over the cap reproduces a large region-bound destination set.
_RECIPIENTS = [f"country/BR{i}" for i in range(1, observation_settings().obs_preview_max_pairs + 2)]
_NODES: dict = {
    _SV: {
        "label": "Bulk Role Flow",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Bulk Role Flow"}]},
            "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            "observationProperties": {"nodes": [{"dcid": "provider"}, {"dcid": "recipient"}]},
        },
    },
    _DONOR: {"label": "Donor"},
    **{c: {"label": f"Recipient {c.rsplit('BR', 1)[-1]}"} for c in _RECIPIENTS},
}
_GRAPH = FakeGraph(nodes=_NODES, obs={})

# Coverage rows use the StatVar's provider/recipient role names.
_ROLE_NAMES = {_SV: RoleNames(donor="provider", recipient="recipient")}


def _role_tuple(recipient: str) -> tuple[tuple[str, str], ...]:
    # `role_series` keys are sorted by role name.
    return (("provider", _DONOR), ("recipient", recipient))


def _facet(
    *,
    dates: list[str],
    value: float = 0.0,
    facet_id: str = "F1",
    unit: str | None = None,
    provenance_id: str | None = None,
    measurement_method: str | None = None,
) -> Facet:
    return Facet(
        earliest_date=dates[0],
        latest_date=dates[-1],
        obs_count=len(dates),
        dates=dates,
        values=[value for _ in dates],
        facet_id=facet_id,
        unit=unit,
        provenance_id=provenance_id,
        measurement_method=measurement_method,
    )


def _obs_entities(recipients: list[str]) -> dict[str, list[str]]:
    return {"provider": [_DONOR], "recipient": list(recipients)}


def _patch_role_coverage(
    monkeypatch,
    rows: list[tuple[str, str, str, list[int]]],
    *,
    sv: str = _SV,
    facet_metadata: dict[str, FacetMetadata] | None = None,
):
    """Patch role-index rows and return their snapshot. Each row is `(facet_id, donor, recipient,
    years)`. `sv` defaults to this module's StatVar.
    """
    index = patch_coverage(
        monkeypatch,
        [(sv, facet_id, donor, recipient, years) for facet_id, donor, recipient, years in rows],
        role_names={sv: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata=facet_metadata,
    )
    return FakeCoverageService(index).snapshot()


# ---------------------------------------------------------------------------
# (1) overflow delivers a truncated series
# ---------------------------------------------------------------------------


def test_role_bearing_overflow_delivers_series_instead_of_probe_failed(monkeypatch):
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in _RECIPIENTS])
    sdmx = FakeSdmxClient(
        observations={_SV: {_role_tuple(r): [_facet(dates=["2020"])] for r in _RECIPIENTS}}
    )
    observations, warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        coverage=coverage,
    )
    assert observations is not None
    assert len(observations.series) > 0
    assert warn is None or warn.code != OBSERVATIONS_PROBE_FAILED
    # The served facet's coverage metadata names its provenance.
    assert observations.series[0].facet["provenance"].ref == FIXTURE_PROVENANCE
    # Every confirmed recipient contributes its 2020 point to `total_obs`.
    assert observations.total_obs == len(_RECIPIENTS)
    # The overflow branch dispatches exactly one narrowed series read,
    # regardless of recipient count -- no LATEST-scoped SDMX call precedes
    # it any more, since the role index came from coverage.
    assert len(sdmx.series_calls) == 1


def test_role_bearing_overflow_windowed_takes_the_bulk_path(monkeypatch):
    """A resolved window limits both coverage selection and the SDMX read to its years."""
    dates = ["2019", "2020", "2021", "2022"]
    coverage = _patch_role_coverage(
        monkeypatch, [("F1", _DONOR, r, [int(d) for d in dates]) for r in _RECIPIENTS]
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [_facet(dates=dates, value=float(i))]
                for i, r in enumerate(_RECIPIENTS)
            }
        }
    )
    observations, _warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        window=TimeWindow(start_year=2020, end_year=2021),
        coverage=coverage,
    )
    assert observations.omitted is None
    assert len(observations.series) > 0
    for series in observations.series:
        assert series.points, "every emitted series should carry an in-window point"
        assert {p.date for p in series.points} <= {"2020", "2021"}
        assert series.total_obs <= 2
    assert len(sdmx.series_calls) == 1
    assert sdmx.series_calls[0]["time_period"] == ["2020", "2021"]


def test_role_bearing_overflow_window_before_epoch_year_clamps_to_it(monkeypatch):
    """The explicit year list starts at BUILD_EPOCH_YEAR (1960), the scope floor.

    Coverage cannot represent earlier years.
    """
    dates = [str(y) for y in range(BUILD_EPOCH_YEAR, BUILD_EPOCH_YEAR + 3)]
    coverage = _patch_role_coverage(
        monkeypatch, [("F1", _DONOR, r, [int(d) for d in dates]) for r in _RECIPIENTS]
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [_facet(dates=dates, value=float(i))]
                for i, r in enumerate(_RECIPIENTS)
            }
        }
    )
    observations, _warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        window=TimeWindow(start_year=None, end_year=BUILD_EPOCH_YEAR + 2),
        coverage=coverage,
    )
    assert observations.omitted is None
    assert len(observations.series) > 0
    assert len(sdmx.series_calls) == 1
    assert sdmx.series_calls[0]["time_period"] == dates


def test_windowed_bulk_path_matches_per_pair_path_total_obs_and_points(
    monkeypatch, search_settings
):
    """The per-pair and bulk paths return the same in-window points and `total_obs`."""
    window = TimeWindow(start_year=2020, end_year=2021)
    recipients = [f"country/BRParity{i}" for i in range(1, 4)]
    dates = ["2019", "2020", "2021", "2022"]

    def _make_sdmx() -> FakeSdmxClient:
        return FakeSdmxClient(
            observations={
                _SV: {
                    _role_tuple(r): [
                        _facet(dates=dates, value=float(i), provenance_id="TEST/RoleParitySrc")
                    ]
                    for i, r in enumerate(recipients, start=1)
                }
            }
        )

    materialise_graph, materialise_sdmx, _requests = build_materialise_double(
        {
            (_SV, _role_tuple(r)): [
                ObsFacetFixture(
                    facet_id="F1",
                    points=tuple((d, float(i)) for d in dates),
                    # A provenance id avoids the default-policy failure in the materialise fixture.
                    provenance_id="TEST/RoleParitySrc",
                )
            ]
            for i, r in enumerate(recipients, start=1)
        }
    )

    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, [int(d) for d in dates]) for r in recipients],
        facet_metadata={"F1": FacetMetadata(provenance_id="TEST/RoleParitySrc")},
    )

    per_pair_observations, per_pair_warn = build_observations_planned(
        [_SV],
        _obs_entities(recipients),
        graph=_GRAPH,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        window=window,
        coverage=coverage,
    )
    assert per_pair_warn is None
    assert len(per_pair_observations.series) == len(recipients)

    search_settings(obs_preview_max_pairs=1)
    bulk_observations, bulk_warn = build_observations_planned(
        [_SV],
        _obs_entities(recipients),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=_make_sdmx(),
        window=window,
        coverage=coverage,
    )
    assert bulk_warn is None
    assert len(bulk_observations.series) == len(recipients)

    def _points_by_recipient(observations) -> dict[str, list[tuple[str, float | None]]]:
        # Both paths project the "recipient" role name onto the wire's
        # "destination" EntityRoleKey via _as_entity_role_key.
        return {
            next(e.ref for e in s.entities if e.role == "destination"): sorted(
                (p.date, p.value) for p in s.points
            )
            for s in observations.series
        }

    assert per_pair_observations.total_obs == bulk_observations.total_obs
    assert _points_by_recipient(per_pair_observations) == _points_by_recipient(bulk_observations)


def test_role_bearing_overflow_without_sdmx_still_degrades():
    """A caller without an SDMX client gets the ceiling degrade."""
    observations, warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        coverage=empty_coverage_snapshot(),
    )
    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_PREVIEW_TOO_LARGE
    assert warn is not None
    assert warn.code == OBSERVATIONS_PREVIEW_TOO_LARGE


# Bound-unit requests on role-bearing bulk previews.


def test_role_bearing_overflow_unit_request_without_an_election_withholds_preview(monkeypatch):
    """A bound unit request with no unit election to convert by withholds the preview
    before any SDMX call."""
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in _RECIPIENTS])
    sdmx = FakeSdmxClient(
        observations={_SV: {_role_tuple(r): [_facet(dates=["2020"])] for r in _RECIPIENTS}}
    )
    unit_request = IdentityUnitRequest(currency="USD", prices="current")
    observations, warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        unit_request=unit_request,
        coverage=coverage,
    )

    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_CLIENTS_UNAVAILABLE
    assert warn is None
    assert sdmx.series_calls == []

    # Without the unit request, the same fixture reaches SDMX.
    observations, warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        coverage=coverage,
        sdmx=sdmx,
    )
    assert observations is not None
    assert len(observations.series) > 0
    assert warn is None or warn.code != OBSERVATIONS_PROBE_FAILED
    assert len(sdmx.series_calls) == 1


def _facet_selection(
    *, axis: str, ref: str | None, selection_reason: str | None, request=None
) -> FacetSelection:
    return FacetSelection(
        axis=axis,
        ref=ref,
        basis="deployment_fallback",
        default_policy=None,
        default_policy_version=None,
        selection_reason=selection_reason,
        dispatch_facet_id="F1",
        request=request,
    )


def test_role_bearing_overflow_conversion_without_materialise_clients_calls_no_sdmx():
    """A selected EUR facet needs converting to answer a USD request, which the bulk path
    cannot do without the materialise clients, so it makes no SDMX call."""
    sdmx = FakeSdmxClient(
        observations={_SV: {_role_tuple(r): [_facet(dates=["2020"])] for r in _RECIPIENTS}}
    )
    unit_request = IdentityUnitRequest(currency="USD", prices="current")
    elected = {
        _SV: (
            {
                "provenance": _facet_selection(
                    axis="provenance", ref="dc/base/Src", selection_reason="sole_candidate"
                ),
                "unit": _facet_selection(
                    axis="unit",
                    ref="CurrencyEUR",
                    selection_reason="most_observations",
                    request=UnitRequest(currency="USD", prices="current"),
                ),
            },
        )
    }
    observations, warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        unit_request=unit_request,
        elected=elected,
        coverage=empty_coverage_snapshot(),
    )

    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_CLIENTS_UNAVAILABLE
    assert warn is None
    assert sdmx.series_calls == []


def test_role_bearing_overflow_unit_request_natively_satisfied_falls_through_to_bulk_path(
    monkeypatch,
):
    """A native EUR match narrows the bulk plan to CurrencyEUR before the read, so the
    USD facet that ranks first on coverage is never dispatched."""
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, [2020]) for r in _RECIPIENTS[:-1]]
        + [("F2", _DONOR, r, [2020]) for r in _RECIPIENTS],
        facet_metadata={
            "F1": FacetMetadata(unit="CurrencyEUR"),
            "F2": FacetMetadata(unit="CurrencyUSD"),
        },
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [
                    _facet(dates=["2020"], unit="CurrencyEUR"),
                    _facet(dates=["2020"], facet_id="F2", unit="CurrencyUSD"),
                ]
                for r in _RECIPIENTS
            }
        }
    )
    unit_request = IdentityUnitRequest(currency="EUR", prices="current")
    elected = {
        _SV: (
            {
                "provenance": _facet_selection(
                    axis="provenance", ref="dc/base/Src", selection_reason="sole_candidate"
                ),
                "unit": _facet_selection(
                    axis="unit",
                    ref="CurrencyEUR",
                    selection_reason="native_currency_preferred",
                    request=UnitRequest(currency="EUR", prices="current"),
                ),
            },
        )
    }
    captured_plans: list = []
    real_bulk_role_series = region_fetch._bulk_role_series

    def _capture(*args, **kwargs):
        captured_plans.append(args[0])
        return real_bulk_role_series(*args, **kwargs)

    monkeypatch.setattr(region_fetch, "_bulk_role_series", _capture)

    observations, warn = build_observations_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        unit_request=unit_request,
        elected=elected,
        coverage=coverage,
    )

    assert warn is None or warn.code != OBSERVATIONS_PROBE_FAILED
    assert observations is not None
    assert len(observations.series) > 0
    assert len(sdmx.series_calls) == 1  # the bulk path actually ran
    assert sdmx.series_calls[0]["facet_ids"] == {"F1"}
    (plan,) = captured_plans
    assert {candidate.unit for candidate in plan.candidates.values()} == {"CurrencyEUR"}


# ---------------------------------------------------------------------------
# (2) merge/rank/dispatch logic, called directly
# ---------------------------------------------------------------------------


def test_facet_ranked_by_role_tuple_coverage_not_facet_id(monkeypatch):
    recipients = [f"country/BRSmall{i}" for i in range(1, 6)]  # 5 recipients
    # ZZZLow covers 5/5 role tuples, AAAHigh only 3/5 -- coverage (the count
    # of role tuples a facet_id's own coverage rows name) must win the
    # ranking over facet_id ordering and over recency (AAAHigh's own facet
    # is more recent, per its own SDMX points below). The two hold different
    # sources, so the group ZZZLow leads holds it alone.
    coverage = _patch_role_coverage(
        monkeypatch,
        [("ZZZLow", _DONOR, r, [2019]) for r in recipients]
        + [("AAAHigh", _DONOR, r, [2020]) for r in recipients[:3]],
        facet_metadata={
            "ZZZLow": FacetMetadata(provenance_id="dc/base/CoverageFixture"),
            "AAAHigh": FacetMetadata(provenance_id="dc/base/OtherFixture"),
        },
    )
    obs: dict[tuple[tuple[str, str], ...], list[Facet]] = {}
    for i, r in enumerate(recipients):
        facets = [_facet(dates=["2019"], facet_id="ZZZLow")]
        if i < 3:
            facets.append(_facet(dates=["2020"], facet_id="AAAHigh"))
        obs[_role_tuple(r)] = facets
    sdmx = FakeSdmxClient(observations={_SV: obs})
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
    )
    assert warn is None
    assert observations is not None
    assert sdmx.series_calls[0]["facet_ids"] == {"ZZZLow"}
    assert len(observations.series) == 5


_R1, _R2, _R3 = "country/BRMethod1", "country/BRMethod2", "country/BRMethod3"
# `FM1` and `FM3` share source, unit and method; `FM2` and `FM4`, an estimated method
# (`dfo_data_tools.indexes.source_facts.method_status`), share their source and unit alone.
_METHODS = {
    "FM1": "Commitment",
    "FM2": "Disbursement",
    "FM3": "Commitment",
    "FM4": "Estimated",
    "FM5": "Estimated",
}


_SIBLING = (_SV_B, "FM1", _R2, [2020])
"""A second family member holding the lead facet, so an index-resolved group of `_SV` and
it serves each member every method under its source and unit."""
_SIBLING_SERIES = {(_SV_B, _R2): ("Commitment", [("2020", 1.0)])}


@pytest.mark.parametrize(
    ("holdings", "index_sourced", "facet_ids", "series"),
    [
        pytest.param(
            [(_SV, "FM1", _R1, [2020]), (_SV, "FM1", _R2, [2020]), (_SV_B, "FM2", _R1, [2020])],
            True,
            {"FM1", "FM2"},
            {
                (_SV, _R1): ("Commitment", [("2020", 1.0)]),
                (_SV, _R2): ("Commitment", [("2020", 1.0)]),
                (_SV_B, _R1): ("Disbursement", [("2020", 2.0)]),
            },
            id="two-members-index-sourced",
        ),
        pytest.param(
            [(_SV, "FM1", _R1, [2020]), (_SV, "FM1", _R2, [2020]), (_SV_B, "FM2", _R1, [2020])],
            False,
            {"FM1"},
            {
                (_SV, _R1): ("Commitment", [("2020", 1.0)]),
                (_SV, _R2): ("Commitment", [("2020", 1.0)]),
            },
            id="two-members-by-facet-id",
        ),
        pytest.param(
            [
                (_SV, "FM1", _R1, [2020]),
                (_SV, "FM1", _R2, [2020]),
                (_SV, "FM2", _R3, [2020]),
                _SIBLING,
            ],
            True,
            {"FM1", "FM2"},
            {
                (_SV, _R1): ("Commitment", [("2020", 1.0)]),
                (_SV, _R2): ("Commitment", [("2020", 1.0)]),
                (_SV, _R3): ("Disbursement", [("2020", 2.0)]),
                **_SIBLING_SERIES,
            },
            id="a-family-member-a-method-per-pair",
        ),
        pytest.param(
            [
                (_SV, "FM1", _R1, [2020]),
                (_SV, "FM2", _R1, [2020]),
                (_SV, "FM1", _R2, [2020]),
                _SIBLING,
            ],
            True,
            {"FM1", "FM2"},
            {
                (_SV, _R1): (None, [("2020", 1.0), ("2020", 2.0)]),
                (_SV, _R2): ("Commitment", [("2020", 1.0)]),
                **_SIBLING_SERIES,
            },
            id="one-pair-two-methods-one-date",
        ),
        pytest.param(
            [(_SV, "FM1", _R1, [2019, 2020]), (_SV, "FM3", _R1, [2020])],
            True,
            {"FM1", "FM3"},
            {(_SV, _R1): ("Commitment", [("2019", 1.0), ("2020", 1.0)])},
            id="one-pair-one-identity-one-date",
        ),
        pytest.param(
            [(_SV, "FM1", _R1, [2020]), (_SV, "FM1", _R2, [2020]), (_SV, "FM3", _R1, [2019, 2020])],
            True,
            {"FM1", "FM3"},
            {
                (_SV, _R1): ("Commitment", [("2019", 3.0), ("2020", 3.0)]),
                (_SV, _R2): ("Commitment", [("2020", 1.0)]),
            },
            id="one-pair-one-identity-the-wider-facet-wins",
        ),
        pytest.param(
            [
                (_SV, "FM1", _R1, [2020]),
                (_SV, "FM1", _R2, [2020]),
                (_SV, "FM4", _R3, [2020]),
                _SIBLING,
            ],
            True,
            {"FM1", "FM4"},
            {
                (_SV, _R1): ("Commitment", [("2020", 1.0)]),
                (_SV, _R2): ("Commitment", [("2020", 1.0)]),
                (_SV, _R3): ("Estimated", [("2020", 4.0)]),
                **_SIBLING_SERIES,
            },
            id="one-pair-an-estimated-method",
        ),
    ],
)
@pytest.mark.parametrize("order", ["ranked", "fixed"])
def test_an_index_sourced_bulk_read_serves_each_member_its_own_method_s_facet(
    monkeypatch,
    search_settings,
    order: str,
    holdings: list[tuple[str, str, str, list[int]]],
    index_sourced: bool,
    facet_ids: set[str],
    series: dict[tuple[str, str], tuple[str | None, list[tuple[str, float]]]],
):
    """`FM1` and `FM2` hold one source, unit and cadence under two methods. The group of an
    index-resolved family of several members is that source and unit, so its one bulk read
    asks for both facets and each pair serves its own, as its mint dispatches them; grouped
    by facet id, the read asks for the lead's facet alone and serves its holder. A row
    serving two methods holds `_SIBLING`, `_SV_B` at `_R2` under `FM1`, beside `_SV`, since
    one member elects one method. Each series states
    the method of the facet serving its pair. A pair holding both methods on one date keeps
    both points, as a mint keeps rows of distinct methods, and states no method. A pair
    holding `FM1` and `FM3`, one identity, on one date keeps the best-ranked facet's point
    alone, as `dfo_data_tools.materialise.frames.facet_collapse` keeps a mint's, and counts its points so: every
    pair is read, so `total_obs` is the points served, in a ranked read and in a fixed one
    over the row gate alike. A pair served by an estimated method holds estimates."""
    if order == "fixed":
        search_settings(role_bulk_rank_max_rows=0)
    sdmx, observations = _read_holdings(monkeypatch, holdings, index_sourced=index_sourced)
    assert [set(call["facet_ids"]) for call in sdmx.series_calls] == [facet_ids]
    _assert_serves(observations, series)


@pytest.mark.parametrize(
    ("holdings", "read", "facet_ids", "series"),
    [
        pytest.param(
            [
                (_SV, "FM1", _R1, [2019, 2020, 2021]),
                (_SV, lag, _R1, [2019]),
                (_SV, lag, _R2, [2021]),
                (_SV_B, "FM1", _R2, [2021]),
            ],
            "latest",
            {"FM1", lag},
            {
                (_SV, _R1): ("Commitment", [("2021", 1.0)]),
                (_SV, _R2): (_METHODS[lag], [("2021", float(sorted(_METHODS).index(lag) + 1))]),
                (_SV_B, _R2): ("Commitment", [("2021", 1.0)]),
            },
            id=f"latest-a-lagging-{_METHODS[lag].lower()}",
        )
        for lag in ("FM2", "FM4")
    ]
    + [
        pytest.param(
            [
                (_SV, "FM1", _R1, [2020]),
                (_SV, "FM1", _R2, [2017, 2018, 2019, 2020]),
                (_SV, "FM3", _R1, [2019, 2020]),
            ],
            "every-year",
            {"FM1", "FM3"},
            {
                (_SV, _R1): ("Commitment", [("2019", 3.0), ("2020", 1.0)]),
                (_SV, _R2): ("Commitment", [(str(y), 1.0) for y in range(2017, 2021)]),
            },
            id="every-year-one-identity-contested",
        )
    ],
)
def test_a_bulk_read_labels_and_ranks_the_points_a_mint_keeps(
    monkeypatch,
    holdings: list[tuple[str, str, str, list[int]]],
    read: str,
    facet_ids: set[str],
    series: dict[tuple[str, str], tuple[str | None, list[tuple[str, float]]]],
):
    """A series states, and holds estimates by, only the points its pair serves. Under
    `latest`, `_R1` holds `FM1` to 2021 and a lagging second method to 2019, which `_R2`
    holds in 2021: the member's period is 2021, so `_R1` serves `FM1`'s point alone and
    states `FM1`'s method, and holds no estimate where the lagging method is estimated.
    `_SV_B` holds `FM1` at `_R2`, so the family has several members and its group serves
    both methods.

    `FM1` and `FM3`, one identity, contest 2020 at `_R1`. A mint with no conversion ranks
    each facet over the member's whole table (`member_conversion.apply_member_conversion`),
    where `FM1`'s five points outrank `FM3`'s two, so `_R1` keeps `FM1`'s 2020 value."""
    sdmx, observations = _read_holdings(
        monkeypatch, holdings, index_sourced=True, latest=read == "latest"
    )
    assert {frozenset(call["facet_ids"]) for call in sdmx.series_calls} == {frozenset(facet_ids)}
    _assert_serves(observations, series)


_CONTESTED = [
    ("FM1", _R1, [2020]),
    ("FM1", _R2, [2019, 2020]),
    ("FM3", _R1, [2018, 2020]),
]
"""`FM1` and `FM3`, one identity, contest 2020 at `_R1`: `FM1`'s three points across the
member outrank `FM3`'s two, though `FM3` spans more years, while at `_R1` alone `FM3`'s
two outrank `FM1`'s one."""


@pytest.mark.parametrize("series_max", [1, 50])
def test_a_fixed_read_of_some_pairs_ranks_facets_over_the_member_s_table(
    monkeypatch, search_settings, series_max: int
):
    """Over the row gate a read fetches at most `role_bulk_series_max` pairs. With one, it
    reads `_R1` alone, where `FM3` holds more points than `FM1`; the mint ranks over the
    member's whole table, where `FM1` holds more, so `_R1` keeps `FM1`'s 2020 value
    whichever pairs the read fetched."""
    search_settings(role_bulk_rank_max_rows=0, role_bulk_series_max=series_max)
    sdmx, observations = _read_holdings(
        monkeypatch, [(_SV, *holding) for holding in _CONTESTED], index_sourced=True
    )
    read = {r for call in sdmx.series_calls for r in call["entities"]["recipient"]}
    assert read == ({_R1} if series_max == 1 else {_R1, _R2})
    served = {
        next(e.ref for e in s.entities if e.role == "destination"): sorted(
            (p.date, p.value) for p in s.points
        )
        for s in observations.series
    }
    assert served[_R1] == [("2018", 3.0), ("2020", 1.0)]


def test_a_converting_read_ranks_by_series_only_the_members_it_converts(monkeypatch):
    """One USD request reads `_SV`, whose elected unit for the read's USD facets is USD
    natively, and `_SV_B`, whose unit converts, each holding `_CONTESTED`. A mint ranks
    within each series only for a member whose conversion runs arithmetic
    (`generation._convert_by_series`), decided from the combination its rows convert under,
    so `_SV` ranks over its whole table and keeps `FM1`'s 2020 value at `_R1` though another
    of its combinations converts from EUR, and `_SV_B` ranks at `_R1` alone and keeps
    `FM3`'s."""
    monkeypatch.setattr(bulk_role_series, "convert_pairs", _identity_conversion)

    def unit(reason: str, ref: str = "CurrencyUSD") -> dict[str, FacetSelection]:
        return {"unit": _facet_selection(axis="unit", ref=ref, selection_reason=reason)}

    conversion = BulkConversion(
        unit_request=UnitRequest(currency="USD", prices="current"),
        elected={
            _SV: (unit(NATIVE_CURRENCY_SELECTION_REASON), unit("most_observations", "CurrencyEUR")),
            _SV_B: (unit("converted_from_native"),),
        },
        graph=cast("GraphReader", None),
        sdmx=cast("MaterialiseSdmxClient", None),
        rate_cache=cast("RateTableCache", None),
    )
    _sdmx, observations = _read_holdings(
        monkeypatch,
        [(sv, *holding) for sv in (_SV, _SV_B) for holding in _CONTESTED],
        index_sourced=True,
        conversion=conversion,
    )
    at_r1 = {
        s.stat_var.ref: {p.date: p.value for p in s.points}["2020"]
        for s in observations.series
        if any(e.ref == _R1 for e in s.entities)
    }
    assert at_r1 == {_SV: 1.0, _SV_B: 3.0}


@pytest.mark.parametrize("order", ["ranked", "fixed"])
def test_continuing_facets_rank_over_the_rows_the_continuation_keeps(
    monkeypatch, search_settings, order: str
):
    """`FM1` serves both pairs to 2020 and `FM4` and `FM5`, estimates of one identity,
    continue it in a 2018 to 2022 range. `FM4` holds `_R1` from 2018 and `FM5` both pairs
    from 2021. A mint ranks them over the rows its continuation mask keeps after `FM1`'s
    2020, where `FM5`'s four outrank `FM4`'s two, so `_R1` serves `FM5`'s 2021 and 2022
    values, though `FM4` holds more rows before the cut."""
    if order == "fixed":
        search_settings(role_bulk_rank_max_rows=0)
    _sdmx, observations = _read_holdings(
        monkeypatch,
        [
            (_SV, "FM1", _R1, [2018, 2019, 2020]),
            (_SV, "FM1", _R2, [2018, 2019, 2020]),
            (_SV, "FM4", _R1, [2018, 2019, 2020, 2021, 2022]),
            (_SV, "FM5", _R1, [2021, 2022]),
            (_SV, "FM5", _R2, [2021, 2022]),
        ],
        index_sourced=False,
        time_period=[str(y) for y in range(2018, 2023)],
    )
    served = {
        next(e.ref for e in s.entities if e.role == "destination"): sorted(
            (p.date, p.value) for p in s.points
        )
        for s in observations.series
    }
    fm1 = [(str(y), 1.0) for y in (2018, 2019, 2020)]
    assert served == {
        _R1: [*fm1, ("2021", 5.0), ("2022", 5.0)],
        _R2: [*fm1, ("2021", 5.0), ("2022", 5.0)],
    }


def test_a_latest_member_falling_back_reads_a_selected_facet_without_its_elected_year(
    monkeypatch,
):
    """Coverage holds `FM1` at `_R1` to 2020 and `FM3`, one source, unit and method, at
    `_R1` in 2018, so the member elects 2020 and `FM3` holds no pair there. SDMX holds no
    2020 row, `FM1`'s last at 2019 and `FM3`'s at 2021, so the member falls back to its
    newest period, 2021, which only `FM3` serves. The election is stubbed at the year
    coverage dates, so the test reads the fallback alone. The read asks for every selected
    facet, `FM3` with `FM1`, and `_R1` serves `FM3`'s 2021 point."""
    index = patch_coverage(
        monkeypatch,
        [(_SV, "FM1", _DONOR, _R1, [2019, 2020]), (_SV, "FM3", _DONOR, _R1, [2018])],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=_METHODS[facet_id],
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id in ("FM1", "FM3")
        },
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(_R1): [
                    _facet(dates=["2019"], value=1.0, facet_id="FM1"),
                    _facet(dates=["2021"], value=2.0, facet_id="FM3"),
                ]
            }
        }
    )
    observations, _warn = bulk_role_series_planned(
        [_SV],
        _obs_entities([_R1]),
        sdmx=sdmx,
        graph=_GRAPH,
        coverage=FakeCoverageService(index).snapshot(),
        index_sourced=True,
        latest=True,
        roles=PlanRoles(
            bound={"donor": frozenset({_DONOR}), "recipient": frozenset({_R1})},
            role_names={"recipient": "recipient", "donor": "provider"},
        ),
        elect=lambda _plan: {_SV: 2020},
    )

    assert all(set(call["facet_ids"]) == {"FM1", "FM3"} for call in sdmx.series_calls)
    assert observations is not None
    assert {
        next(e.ref for e in s.entities if e.role == "destination"): [
            (p.date, p.value) for p in s.points
        ]
        for s in observations.series
    } == {_R1: [("2021", 2.0)]}


@pytest.mark.parametrize(
    ("order", "served"),
    [("ranked", {_R2: [("2021", 2.0)]}), ("fixed", {})],
)
def test_a_latest_member_falls_back_only_when_the_read_holds_every_pair(
    monkeypatch, search_settings, order: str, served: dict[str, list[tuple[str, float]]]
):
    """Coverage holds `FM1` at `_R1` in 2019 and 2021 and at `_R2` in 2021, so the member
    elects 2021. SDMX holds `_R1` in 2019 alone and `_R2` in 2021. A mint holds 2021 at
    `_R2` and serves it. A `ranked` read holds both pairs and serves the same. A `fixed`
    read of one pair holds `_R1` alone, with no 2021 point, and cannot tell which period a
    mint serves, so it serves no series, and its preview says none was read."""
    if order == "fixed":
        search_settings(role_bulk_rank_max_rows=0, role_bulk_series_max=1)
    index = patch_coverage(
        monkeypatch,
        [(_SV, "FM1", _DONOR, _R1, [2019, 2021]), (_SV, "FM1", _DONOR, _R2, [2021])],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            "FM1": FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=_METHODS["FM1"],
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
        },
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(_R1): [_facet(dates=["2019"], value=1.0, facet_id="FM1")],
                _role_tuple(_R2): [_facet(dates=["2021"], value=2.0, facet_id="FM1")],
            }
        }
    )
    observations, _warn = bulk_role_series_planned(
        [_SV],
        _obs_entities([_R1, _R2]),
        sdmx=sdmx,
        graph=_GRAPH,
        coverage=FakeCoverageService(index).snapshot(),
        index_sourced=True,
        latest=True,
        roles=PlanRoles(
            bound={"donor": frozenset({_DONOR}), "recipient": frozenset({_R1, _R2})},
            role_names={"recipient": "recipient", "donor": "provider"},
        ),
        elect=lambda _plan: {_SV: 2021},
    )

    assert observations is not None
    assert {
        next(e.ref for e in s.entities if e.role == "destination"): [
            (p.date, p.value) for p in s.points
        ]
        for s in observations.series
    } == served
    if not served:
        assert observations.omitted is not None
        assert observations.omitted.reason == OBSERVATIONS_NO_POINTS


def test_a_latest_member_falling_back_ranks_facets_in_the_year_it_serves(monkeypatch):
    """Coverage holds `FM1` at both pairs in 2021, so the member elects 2021, and `FM1` at
    `_R1` and `FM3`, one identity, at both pairs in 2019. SDMX holds no 2021 row, so the
    member falls back to 2019, where `FM1` and `FM3` contest `_R1`. A mint ranks over the
    rows at that period, where `FM3`'s two outrank `FM1`'s one, so `_R1` serves `FM3`'s
    value, though `FM1` alone holds rows in the elected year."""
    holdings = [
        ("FM1", _R1, [2019, 2021]),
        ("FM1", _R2, [2021]),
        ("FM3", _R1, [2019]),
        ("FM3", _R2, [2019]),
    ]
    index = patch_coverage(
        monkeypatch,
        [(_SV, facet_id, _DONOR, r, years) for facet_id, r, years in holdings],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=_METHODS[facet_id],
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id in ("FM1", "FM3")
        },
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(_R1): [
                    _facet(dates=["2019"], value=1.0, facet_id="FM1"),
                    _facet(dates=["2019"], value=3.0, facet_id="FM3"),
                ],
                _role_tuple(_R2): [_facet(dates=["2019"], value=3.0, facet_id="FM3")],
            }
        }
    )
    observations, _warn = bulk_role_series_planned(
        [_SV],
        _obs_entities([_R1, _R2]),
        sdmx=sdmx,
        graph=_GRAPH,
        coverage=FakeCoverageService(index).snapshot(),
        index_sourced=True,
        latest=True,
        roles=PlanRoles(
            bound={"donor": frozenset({_DONOR}), "recipient": frozenset({_R1, _R2})},
            role_names={"recipient": "recipient", "donor": "provider"},
        ),
        elect=lambda _plan: {_SV: 2021},
    )

    assert observations is not None
    assert {
        next(e.ref for e in s.entities if e.role == "destination"): [
            (p.date, p.value) for p in s.points
        ]
        for s in observations.series
    } == {_R1: [("2019", 3.0)], _R2: [("2019", 3.0)]}


def _read_holdings(monkeypatch, holdings, *, index_sourced: bool, **read):
    """The bulk read of `holdings`, each `(stat_var, facet_id, recipient, years)` with the
    value `_METHODS` orders its facet by, under `_METHODS`' facets of one source, unit and
    annual cadence: the SDMX double and the observations."""
    stat_vars = list(dict.fromkeys(sv for sv, *_rest in holdings))
    recipients = sorted({r for _sv, _f, r, _y in holdings})
    index = patch_coverage(
        monkeypatch,
        [(sv, facet_id, _DONOR, r, years) for sv, facet_id, r, years in holdings],
        role_names={sv: RoleNames(donor="provider", recipient="recipient") for sv in stat_vars},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in _METHODS.items()
        },
    )
    observations_by_sv: dict[str, dict] = {}
    for sv, facet_id, r, years in holdings:
        observations_by_sv.setdefault(sv, {}).setdefault(_role_tuple(r), []).append(
            _facet(
                dates=[str(y) for y in years],
                value=float(sorted(_METHODS).index(facet_id) + 1),
                facet_id=facet_id,
            )
        )
    sdmx = FakeSdmxClient(observations=observations_by_sv)
    observations, _warn = bulk_role_series_planned(
        stat_vars,
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        coverage=FakeCoverageService(index).snapshot(),
        index_sourced=index_sourced,
        **read,
    )
    return sdmx, observations


def _assert_serves(observations, series) -> None:
    """`observations` hold exactly `series`, each pair's method and points, hold estimates
    at the pairs an estimated method serves, and count the points served in `total_obs`."""
    assert observations is not None
    served = {
        (s.stat_var.ref, next(e.ref for e in s.entities if e.role == "destination")): (
            s.facet["measurementMethod"].ref if "measurementMethod" in s.facet else None,
            sorted((p.date, p.value) for p in s.points),
        )
        for s in observations.series
    }
    assert served == series
    assert {
        (s.stat_var.ref, next(e.ref for e in s.entities if e.role == "destination"))
        for s in observations.series
        if s.holds_estimates
    } == {key for key, (method, _points) in series.items() if method == "Estimated"}
    assert observations.total_obs == sum(len(points) for _method, points in series.values())


def test_a_pair_serves_no_point_of_a_facet_another_member_selects() -> None:
    """`_SV`'s pair holds `FM2`, which the group's selection serves `_SV_B` alone (as when
    `_SV`'s copy of it sits at another cadence), dated after `FM1`'s last point. `FM2`
    continues no facet (`BulkPlan.continuing`), so the pair serves `FM1`'s point alone and
    states `FM1`, as a mint of `_SV` dispatches no row of `FM2`."""
    pair = _role_tuple(_R1)
    candidates = {
        facet_id: role_candidate(
            facet_id=facet_id,
            role_tuples=[pair],
            latest_date="2021",
            provenance_id="dc/base/Shared",
            measurement_method=_METHODS[facet_id],
            unit="CurrencyUSD",
        )
        for facet_id in ("FM1", "FM2")
    }
    merged = merge_role_candidates(
        {_SV: list(candidates.values()), _SV_B: [candidates["FM2"]]}, [_SV, _SV_B]
    )
    plan = BulkPlan(
        members=(_SV, _SV_B),
        years=None,
        facet_id="FM1",
        selected={_SV: ("FM1",), _SV_B: ("FM2",)},
        candidates=merged,
        declared=NO_DECLARED_POLICIES,
    )

    rows = _pair_rows(
        _SV,
        [_facet(dates=["2020"], facet_id="FM1"), _facet(dates=["2021"], value=2.0, facet_id="FM2")],
        plan=plan,
        include=None,
    )
    served = _served_pairs(plan, {(_SV, pair): rows}, ranked_by_series=(), estimated=frozenset())

    assert served.points == {(_SV, pair): [("2020", 0.0)]}
    assert served.stated[(_SV, pair)]["measurementMethod"] == "Commitment"


def test_a_pair_a_continuation_extends_states_the_selection_s_method() -> None:
    """`FM4`, an estimated method, continues `FM1` past its last year
    (`BulkPlan.continuing`). A pair served by `FM1` to 2020 and `FM4` in 2021 serves both
    points, states `FM1`'s method as a mint's selection states the facet a continuation
    joins, and holds estimates."""
    pair = _role_tuple(_R1)
    candidates = {
        facet_id: role_candidate(
            facet_id=facet_id,
            role_tuples=[pair],
            latest_date=latest,
            provenance_id="dc/base/Shared",
            measurement_method=_METHODS[facet_id],
            unit="CurrencyUSD",
        )
        for facet_id, latest in (("FM1", "2020"), ("FM4", "2021"))
    }
    plan = BulkPlan(
        members=(_SV,),
        years=None,
        facet_id="FM1",
        selected={_SV: ("FM1",)},
        continuing=("FM4",),
        candidates=merge_role_candidates({_SV: list(candidates.values())}, [_SV]),
        declared=NO_DECLARED_POLICIES,
    )
    rows = _pair_rows(
        _SV,
        [
            _facet(dates=["2020"], value=1.0, facet_id="FM1"),
            _facet(dates=["2020", "2021"], value=4.0, facet_id="FM4"),
        ],
        plan=plan,
        include=None,
    )
    served = _served_pairs(
        plan, {(_SV, pair): rows}, ranked_by_series=(), estimated=frozenset({"FM4"})
    )

    assert served.points == {(_SV, pair): [("2020", 1.0), ("2021", 4.0)]}
    assert served.stated[(_SV, pair)]["measurementMethod"] == "Commitment"
    assert served.estimated == {(_SV, pair)}


def test_merged_candidates_keep_or_drop_whole_and_preview_pairs_in_sorted_order():
    """Preview role pairs in sorted order.
    Filter whole candidates by metadata, then rank by width.
    """
    role_tuples = [
        _role_tuple("country/BRStable3"),
        _role_tuple("country/BRStable1"),
        _role_tuple("country/BRStable2"),
    ]
    usd_wide = role_candidate(
        facet_id="F-A",
        role_tuples=frozenset(role_tuples),
        latest_date="2020",
        provenance_id="source/a",
        measurement_method="method/a",
        unit="USD",
    )
    usd_narrow = role_candidate(
        facet_id="F-B",
        role_tuples=frozenset(role_tuples[:2]),
        latest_date="2020",
        provenance_id="source/b",
        measurement_method="method/b",
        unit="USD",
    )
    eur = role_candidate(
        facet_id="F-C",
        role_tuples=frozenset(role_tuples),
        latest_date="2020",
        provenance_id="source/c",
        measurement_method="method/c",
        unit="EUR",
    )
    merged = merge_role_candidates({_SV: [usd_narrow, eur, usd_wide]}, [_SV])
    preview = _preview_pairs(
        BulkPlan(
            members=(_SV,),
            years=None,
            facet_id="F-A",
            selected=lead_selected(merged, "F-A"),
            candidates=merged,
            declared=NO_DECLARED_POLICIES,
        ),
        10,
        member_year=lambda _sv: 2020,
    )
    assert [pair for pair, _n_obs in preview] == [(_SV, rt) for rt in sorted(role_tuples)]

    usd_filter = {"unit": FacetAxisFilter(predicate=lambda facet: facet.unit == "USD")}
    narrowed = {
        facet_id: candidate
        for facet_id, candidate in merged.items()
        if facet_admitted(usd_filter, candidate)
    }
    assert narrowed["F-A"] is merged["F-A"]
    assert "F-C" not in narrowed
    assert [c.facet_id for c in rank_role_candidates(narrowed, stat_vars=[_SV], window=None)] == [
        "F-A",
        "F-B",
    ]


def test_windowed_selection_prefers_the_only_facet_overlapping_the_window():
    """A facet that reaches the requested years beats a wider one that ends before them.

    Without a window the wider facet leads on pair count. A window no facet reaches leaves
    the pool whole, so the wider facet leads again.
    """
    role_tuples = [_role_tuple(f"country/BRWin{i}") for i in range(3)]
    stale_wide = role_candidate(
        facet_id="F-STALE",
        role_tuples=frozenset(role_tuples),
        latest_date="2015",
        provenance_id="source/a",
    )
    current_narrow = role_candidate(
        facet_id="F-CURRENT",
        role_tuples=frozenset(role_tuples[:1]),
        latest_date="2022",
        provenance_id="source/b",
    )
    index = {_SV: [stale_wide, current_narrow]}

    def selected(time_period: list[str] | None) -> str:
        best = bulk_plan(
            [_SV],
            {},
            coverage=empty_coverage_snapshot(),
            discovered_role_index=index,
            read_years=time_period,
        ).elected
        assert best is not None
        return best.facet_id

    assert selected(None) == "F-STALE"
    assert selected(["2020", "2021", "2022"]) == "F-CURRENT"
    assert selected(["2030", "2031"]) == "F-STALE"


def test_facet_filter_narrows_to_zero_returns_no_matching_source(monkeypatch):
    recipients = [f"country/BRFilt{i}" for i in range(1, 4)]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, [2020]) for r in recipients],
        facet_metadata={"F1": FacetMetadata(unit="EUR")},
    )
    obs = {_role_tuple(r): [_facet(dates=["2020"], unit="EUR")] for r in recipients}
    sdmx = FakeSdmxClient(observations={_SV: obs})
    facet_filter = {"unit": FacetAxisFilter(predicate=lambda f: f.unit == "USD")}
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=facet_filter,
        coverage=coverage,
    )
    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_MATCHING_SOURCE
    assert warn is not None
    assert warn.code == OBSERVATIONS_NO_MATCHING_SOURCE
    assert sdmx.series_calls == []


def test_shared_facet_labels_every_role_pair_with_the_coverage_metadata(monkeypatch):
    """Pairs sharing a facet id receive its coverage metadata."""
    recipients = [f"country/BRMeta{i}" for i in range(1, 5)]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, [2020]) for r in recipients],
        facet_metadata={
            "F1": FacetMetadata(
                provenance_id="dc/base/UsdSource",
                unit="USD",
                measurement_method="dcAggregate/Usd",
            )
        },
    )
    observations_by_tuple = {
        _role_tuple(recipient): [
            _facet(
                dates=["2020"],
                value=float(index),
                unit="USD",
                provenance_id="dc/base/UsdSource",
                measurement_method="dcAggregate/Usd",
            )
        ]
        for index, recipient in enumerate(recipients)
    }
    graph = FakeGraph(
        nodes={**_NODES, "dc/base/UsdSource": {"label": "USD source"}},
        obs={},
    )
    sdmx = FakeSdmxClient(observations={_SV: observations_by_tuple})

    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=graph,
        facet_filter=None,
        coverage=coverage,
    )

    assert warn is None
    assert observations is not None
    assert len(observations.series) == len(recipients)
    for series in observations.series:
        assert series.facet["unit"].ref == "USD"
        assert series.facet["measurementMethod"].ref == "dcAggregate/Usd"
        assert series.facet["provenance"].ref == "dc/base/UsdSource"
        assert [source.ref for source in series.source_refs] == ["dc/base/UsdSource"]


def test_facet_filter_excludes_a_whole_facet_whose_coverage_metadata_disagrees(monkeypatch):
    """An EUR facet is excluded entirely when its coverage metadata fails the USD filter."""
    usd_recipients = [f"country/BRUsd{i}" for i in range(1, 3)]
    eur_recipients = [f"country/BREur{i}" for i in range(1, 3)]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F-USD", _DONOR, r, [2020]) for r in usd_recipients]
        + [("F-EUR", _DONOR, r, [2020]) for r in eur_recipients],
        facet_metadata={
            "F-USD": FacetMetadata(unit="USD", provenance_id="dc/base/UsdSource"),
            "F-EUR": FacetMetadata(unit="EUR", provenance_id="dc/base/EurSource"),
        },
    )
    observations_by_tuple = {
        **{
            _role_tuple(r): [_facet(dates=["2020"], value=1.0, unit="USD", facet_id="F-USD")]
            for r in usd_recipients
        },
        **{
            _role_tuple(r): [_facet(dates=["2020"], value=2.0, unit="EUR", facet_id="F-EUR")]
            for r in eur_recipients
        },
    }
    sdmx = FakeSdmxClient(observations={_SV: observations_by_tuple})
    usd_filter = {"unit": FacetAxisFilter(predicate=lambda f: f.unit == "USD")}

    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(usd_recipients + eur_recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=usd_filter,
        coverage=coverage,
    )

    assert warn is None
    assert observations is not None
    assert {
        next(e.ref for e in s.entities if e.role == "destination") for s in observations.series
    } == set(usd_recipients)
    assert all(s.facet["unit"].ref == "USD" for s in observations.series)


def test_overflow_facet_filter_keeps_only_the_matching_facets_role_pairs(monkeypatch):
    """Unit filtering precedes truncation, so EUR pairs cannot take display slots."""
    half = len(_RECIPIENTS) // 2
    usd_recipients = _RECIPIENTS[:half]
    eur_recipients = _RECIPIENTS[half:]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F-USD", _DONOR, r, [2020]) for r in usd_recipients]
        + [("F-EUR", _DONOR, r, [2020]) for r in eur_recipients],
        facet_metadata={
            "F-USD": FacetMetadata(unit="USD", provenance_id="dc/base/UsdSource"),
            "F-EUR": FacetMetadata(unit="EUR", provenance_id="dc/base/EurSource"),
        },
    )
    observations_by_tuple = {
        **{
            _role_tuple(r): [_facet(dates=["2020"], value=float(i), unit="USD", facet_id="F-USD")]
            for i, r in enumerate(usd_recipients)
        },
        **{
            _role_tuple(r): [_facet(dates=["2020"], value=float(i), unit="EUR", facet_id="F-EUR")]
            for i, r in enumerate(eur_recipients)
        },
    }
    graph = FakeGraph(
        nodes={**_NODES, "dc/base/UsdSource": {"label": "USD source"}},
        obs={},
    )
    sdmx = FakeSdmxClient(observations={_SV: observations_by_tuple})
    usd_filter = {"unit": FacetAxisFilter(predicate=lambda f: f.unit == "USD")}

    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        sdmx=sdmx,
        graph=graph,
        facet_filter=usd_filter,
        coverage=coverage,
    )

    assert observations is not None
    assert warn is not None
    assert warn.code == OBSERVATIONS_SERIES_TRUNCATED
    # USD filtering happens before top-20 truncation.
    assert all(series.facet["unit"].ref == "USD" for series in observations.series)
    assert all(
        [source.ref for source in series.source_refs] == ["dc/base/UsdSource"]
        for series in observations.series
    )
    assert len(sdmx.series_calls) == 1


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        pytest.param(
            SdmxCapExceededError("cap tripped", cap_kind="rows", cap=10, observed=20),
            OBSERVATIONS_BULK_FETCH_FAILED,
            id="cap",
        ),
        pytest.param(GraphDeadlineFailure("cut"), OBSERVATIONS_TIMED_OUT, id="graph-deadline"),
        pytest.param(TimeoutError("cut"), OBSERVATIONS_TIMED_OUT, id="sdmx-deadline"),
    ],
)
def test_a_failed_series_read_omits_the_preview_under_its_reason(monkeypatch, exc, code):
    recipients = [f"country/BRFail2_{i}" for i in range(1, 4)]
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in recipients])
    obs = {_role_tuple(r): [_facet(dates=["2020"])] for r in recipients}
    sdmx = FakeSdmxClient(observations={_SV: obs}, raise_series=exc)
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
    )
    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == code
    assert warn is not None
    assert warn.code == code


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        pytest.param(GraphReadError("transient"), OBSERVATIONS_BULK_FETCH_FAILED, id="graph"),
        pytest.param(TimeoutError("deadline"), OBSERVATIONS_TIMED_OUT, id="deadline"),
        pytest.param(
            GraphDeadlineExceededError("cut"), OBSERVATIONS_TIMED_OUT, id="graph-deadline"
        ),
    ],
)
def test_a_converted_role_read_whose_conversion_read_fails_omits_the_preview(
    monkeypatch, exc: Exception, code: str
):
    """The bulk role read serves its pairs, then a read its conversion makes fails or
    crosses the deadline. The preview is omitted under the failure's code with a matching
    warning, as the scope read's is, and nothing raises."""
    recipients = [f"country/BRConv_{i}" for i in range(1, 4)]
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in recipients])
    sdmx = FakeSdmxClient(
        observations={_SV: {_role_tuple(r): [_facet(dates=["2020"])] for r in recipients}}
    )

    def fail(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(bulk_role_series, "convert_pairs", fail)
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
        # The conversion itself never runs: `convert_pairs` fails first.
        conversion=SimpleNamespace(
            target_unit_ref="CurrencyUSD", converts_under=lambda _sv, _facet: True
        ),
    )

    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == code
    assert warn is not None
    assert warn.code == code


@pytest.mark.parametrize("omitted_count", [1, 3], ids=["one-pair", "every-pair"])
def test_a_role_conversion_names_the_pairs_whose_deflator_it_lacks(monkeypatch, omitted_count: int):
    """The conversion leaves out every row of the first `omitted_count` pairs for a missing
    deflator (`ConvertedPairs.omitted`). Those pairs hold data: the conversion's warning, or
    its omission when nothing converts, names them under `deflator_missing_omitted`, and the
    preview never reports that the read returned no rows."""
    recipients = [f"country/BRDefl_{i}" for i in range(1, 4)]
    omitted = {(_SV, _role_tuple(r)) for r in recipients[:omitted_count]}
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in recipients])
    sdmx = FakeSdmxClient(
        observations={_SV: {_role_tuple(r): [_facet(dates=["2020"])] for r in recipients}}
    )

    def convert(pair_points, *, facet, conversion):
        return ConvertedPairs(
            points={pair: p for pair, p in pair_points.items() if pair not in omitted},
            conversions={},
            left_out={},
            omitted=dict.fromkeys(omitted, DEFLATOR_MISSING_OMITTED),
        )

    monkeypatch.setattr(bulk_role_series, "convert_pairs", convert)
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
        conversion=SimpleNamespace(target_unit_ref=None, converts_under=lambda _sv, _facet: True),
    )

    assert len(observations.series) == len(recipients) - omitted_count
    if omitted_count == len(recipients):
        assert observations.omitted is not None
        assert observations.omitted.reason == OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED
    else:
        assert observations.omitted is None
    assert warn is not None
    assert warn.code == OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED
    for _sv, role_tuple in omitted:
        assert f"{_DONOR} / {role_tuple[1][1]} (deflator_missing_omitted)" in warn.message
    assert observations.incomplete


@pytest.mark.parametrize("omits_rows", [True, False])
def test_a_role_conversion_that_leaves_out_some_rows_of_a_pair_is_incomplete(
    monkeypatch, omits_rows: bool
):
    recipients = ["country/BRPart_1"]
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in recipients])
    monkeypatch.setattr(
        bulk_role_series,
        "convert_pairs",
        lambda points, **_read: ConvertedPairs(dict(points), {}, {}, {}, omits_rows=omits_rows),
    )
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=FakeSdmxClient(
            observations={_SV: {_role_tuple(r): [_facet(dates=["2020"])] for r in recipients}}
        ),
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
        conversion=SimpleNamespace(target_unit_ref=None, converts_under=lambda _sv, _facet: True),
    )

    assert warn is None
    assert observations.incomplete is omits_rows


def test_no_coverage_rows_at_all_returns_no_dispatchable_facet(monkeypatch):
    """No coverage candidate can be dispatched when no facet filter is active."""
    recipients = [f"country/BRNoCand{i}" for i in range(1, 4)]
    coverage = _patch_role_coverage(monkeypatch, [])  # no rows for _SV at all
    sdmx = FakeSdmxClient(observations={_SV: {}})
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
    )
    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_DISPATCHABLE_FACET
    assert warn is not None
    assert warn.code == OBSERVATIONS_NO_DISPATCHABLE_FACET
    assert sdmx.series_calls == []


def test_narrowed_series_read_disagreeing_with_the_index_is_no_points():
    """A reused index confirms a facet, but its points fall outside the requested 1900 period.

    A fresh index build is narrowed by the period too and would find no candidate.
    """
    recipients = [f"country/BRDisagree{i}" for i in range(1, 4)]
    obs = {_role_tuple(r): [_facet(dates=["2020"])] for r in recipients}
    sdmx = FakeSdmxClient(observations={_SV: obs})
    role_tuples = frozenset(_role_tuple(r) for r in recipients)
    discovered_index = {
        _SV: [
            role_candidate(
                facet_id="F1",
                role_tuples=role_tuples,
                latest_date="2020",
            )
        ]
    }
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        discovered_role_index=discovered_index,
        time_period=["1900"],
        coverage=empty_coverage_snapshot(),
    )
    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_POINTS
    assert warn is None


def test_an_elected_facet_with_no_pair_in_its_years_is_no_points_unread():
    """A facet elected on a role tuple with no observation in the read's years dispatches
    no pair, so nothing is read. SDMX refuses a read with no entity filter."""
    sdmx = FakeSdmxClient(
        observations={_SV: {_role_tuple("country/BR1"): [_facet(dates=["2024"])]}}
    )
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(["country/BR1"]),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        discovered_role_index={
            _SV: [
                role_candidate(
                    facet_id="F1", role_tuples={_role_tuple("country/BR1"): 0}, latest_date="2024"
                )
            ]
        },
        coverage=empty_coverage_snapshot(),
    )
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_POINTS
    assert warn is None
    assert sdmx.series_calls == []


# Under the row gate the read takes every series and ranks them. Over it, or converting
# into each entity's own currency, coverage chooses a fixed selection before any value.


def _identity_conversion(pair_points, *, facet, conversion):
    return ConvertedPairs(points=dict(pair_points), conversions={}, left_out={}, omitted={})


@pytest.mark.parametrize(
    ("gate", "target_unit", "order", "bound"),
    [
        (25, "absent", "ranked", {"donor": frozenset({_DONOR})}),
        (25, "absent", "ranked", {}),
        (25, "CurrencyUSD", "ranked", {"donor": frozenset({_DONOR})}),
        (24, "absent", "fixed", {"donor": frozenset({_DONOR})}),
        (25, None, "fixed", {"donor": frozenset({_DONOR})}),
    ],
    ids=[
        "ranked-at-the-gate",
        "ranked-every-role-open",
        "ranked-converted",
        "fixed-over-the-gate",
        "fixed-role-currency",
    ],
)
def test_series_truncated_to_the_order_the_row_gate_chooses(
    monkeypatch, search_settings, gate: int, target_unit: str | None, order: str, bound
):
    search_settings(role_bulk_rank_max_rows=gate)
    recipients = [f"country/BRTrunc{i}" for i in range(1, 26)]  # 25 recipients, 25 rows
    coverage = _patch_role_coverage(monkeypatch, [("F1", _DONOR, r, [2020]) for r in recipients])
    # Values rise with the recipient's position, so ranking keeps the last 20.
    obs = {
        _role_tuple(r): [_facet(dates=["2020"], value=float(i))] for i, r in enumerate(recipients)
    }
    sdmx = FakeSdmxClient(observations={_SV: obs})
    conversion = None
    if target_unit != "absent":
        monkeypatch.setattr(bulk_role_series, "convert_pairs", _identity_conversion)
        conversion = SimpleNamespace(
            target_unit_ref=target_unit, converts_under=lambda _sv, _facet: True
        )
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
        conversion=conversion,
        roles=PlanRoles(bound=bound, role_names={"recipient": "recipient", "donor": "provider"}),
    )
    shown = observation_settings().role_bulk_series_max
    assert observations is not None
    assert len(observations.series) == shown
    # `total_obs` includes all 25 pairs, unshipped pairs counted from coverage.
    assert observations.total_obs == 25
    assert warn is not None
    assert warn.code == OBSERVATIONS_SERIES_TRUNCATED
    assert warn.params == {"shown": shown, "total": 25, "order": order}
    assert observations.order == order
    assert f"showing {shown} of 25" in warn.message
    assert ("not ranked by value" in warn.message) == (order == "fixed")
    (call,) = sdmx.series_calls
    delivered = [
        next(e.ref for e in s.entities if e.role == "destination") for s in observations.series
    ]
    if order == "ranked":
        # One read of every series, filtered on the bound provider. With every role open,
        # the filter is the narrower role, the one provider against 25 recipients.
        assert call["entities"] == {"provider": [_DONOR]}
        assert delivered == recipients[:4:-1]
    else:
        # The first 20 by identity, read pair by pair, shown largest first.
        fixed = sorted(recipients)[:shown]
        assert set(call["entities"]["recipient"]) == set(fixed)
        assert set(delivered) == set(fixed)
        assert delivered == sorted(fixed, key=recipients.index, reverse=True)


def test_a_read_in_served_years_keeps_the_facet_its_own_window_elects(monkeypatch):
    """F1 holds every recipient from 2010 to 2016 and F2 two of them from 2017 to 2020.
    Under the plan's own window, 2010 to 2020, F1 leads, as a Datasets mint under that
    window elects it, while a plan built over the served years 2017 to 2020 alone elects F2.
    Read in the served years, the plan keeps F1 and lists those years alone."""
    recipients = [f"country/BRElect{i}" for i in range(5)]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, list(range(2010, 2017))) for r in recipients]
        + [("F2", _DONOR, r, list(range(2017, 2021))) for r in recipients[:2]],
    )
    entities = _obs_entities(recipients)
    own = bulk_plan(
        [_SV], entities, coverage=coverage, window=TimeWindow(start_year=2010, end_year=2020)
    )
    narrow = bulk_plan(
        [_SV], entities, coverage=coverage, window=TimeWindow(start_year=2017, end_year=2020)
    )
    assert (own.facet_id, narrow.facet_id) == ("F1", "F2")
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [
                    _facet(dates=[str(y) for y in range(2010, 2017)], facet_id="F1"),
                    _facet(dates=[str(y) for y in range(2017, 2021)], facet_id="F2"),
                ]
                for r in recipients[:2]
            }
        }
    )

    region_fetch._build_observations(
        own,
        [_SV],
        entities,
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        coverage=coverage,
        years=frozenset(range(2017, 2021)),
    )

    (call,) = sdmx.series_calls
    assert "F1" in call["facet_ids"]
    assert call["time_period"] == ["2017", "2018", "2019", "2020"]


@pytest.mark.parametrize(
    ("years", "dates"),
    [
        pytest.param(frozenset(range(2018, 2021)), ["2019", "2020"], id="contiguous"),
        # 2019 lies inside the span and outside the years: the read lists 2018 and 2020 alone.
        pytest.param(frozenset({2018, 2020}), ["2020"], id="gap"),
    ],
)
def test_a_read_in_served_years_picks_counts_and_shows_their_series_alone(
    monkeypatch, search_settings, years, dates
):
    """Three recipients hold data in 2011 alone and two in 2011, 2019 and 2020. Over the
    plan's own window, 2010 to 2020, a fixed read of two series takes the first two by
    identity, which hold no point in the served years, and warns that it shows two of five.
    Read in the served years, it takes the two holding a point there, shows both with no
    warning and counts their points in those years alone."""
    search_settings(role_bulk_rank_max_rows=0, role_bulk_series_max=2)
    old = [f"country/BRA{i}" for i in range(3)]
    new = [f"country/BRZ{i}" for i in range(2)]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, [2011]) for r in old]
        + [("F1", _DONOR, r, [2011, 2019, 2020]) for r in new],
    )
    entities = _obs_entities([*old, *new])
    plan = bulk_plan(
        [_SV], entities, coverage=coverage, window=TimeWindow(start_year=2010, end_year=2020)
    )

    def preview(in_years: frozenset[int] | None):
        sdmx = FakeSdmxClient(
            observations={
                _SV: {
                    **{_role_tuple(r): [_facet(dates=["2011"])] for r in old},
                    **{_role_tuple(r): [_facet(dates=["2011", "2019", "2020"])] for r in new},
                }
            }
        )
        observations, warn = region_fetch._build_observations(
            plan,
            [_SV],
            entities,
            graph=_GRAPH,
            materialise_graph=None,
            materialise_sdmx=None,
            sdmx=sdmx,
            coverage=coverage,
            years=in_years,
        )
        (call,) = sdmx.series_calls
        return observations, warn, call

    _, warn, call = preview(None)
    assert set(call["entities"]["recipient"]) == set(old[:2])
    assert warn is not None
    assert warn.code == OBSERVATIONS_SERIES_TRUNCATED

    observations, warn, call = preview(years)

    assert set(call["entities"]["recipient"]) == set(new)
    assert call["time_period"] == [str(year) for year in sorted(years)]
    assert warn is None
    assert not observations.truncated
    assert [[p.date for p in series.points] for series in observations.series] == [dates] * 2
    assert observations.total_obs == 2 * len(dates)


@pytest.mark.parametrize(
    ("period", "listed", "bounded"),
    [
        pytest.param("P1Y", ["2019", "2020"], True, id="annual"),
        pytest.param("P1M", [str(year) for year in range(2010, 2021)], False, id="monthly"),
    ],
)
def test_a_read_in_served_years_lists_them_alone_only_for_annual_facets(
    monkeypatch, caplog, period, listed, bounded
):
    """A facet the coverage states by month cannot be asked for by the year, so the read
    lists the plan's whole window and keeps the served years once it has read it. Both
    reads show the same points and log their span counts."""
    recipients = [f"country/BRM{i}" for i in range(2)]
    index = patch_coverage(
        monkeypatch,
        [(_SV, "F1", _DONOR, r, list(range(2010, 2021))) for r in recipients],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            "F1": FacetMetadata(provenance_id="dc/base/Src", observation_period=period)
        },
    )
    coverage = FakeCoverageService(index).snapshot()
    entities = _obs_entities(recipients)
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [_facet(dates=[str(y) for y in range(2010, 2021)])]
                for r in recipients
            }
        }
    )
    caplog.set_level(logging.INFO, logger=region_fetch.logger.name)

    observations, _warn = region_fetch._build_observations(
        bulk_plan(
            [_SV],
            entities,
            coverage=coverage,
            window=TimeWindow(start_year=2010, end_year=2020),
        ),
        [_SV],
        entities,
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        coverage=coverage,
        years=frozenset({2019, 2020}),
    )

    (call,) = sdmx.series_calls
    assert call["time_period"] == listed
    assert [[p.date for p in series.points] for series in observations.series] == [
        ["2019", "2020"]
    ] * 2
    (fields,) = json_fields(caplog, "span_reads_bounded")
    assert (fields["span_reads_bounded"], fields["span_reads_whole_window"]) == (
        int(bounded),
        int(not bounded),
    )


def test_a_converted_read_in_served_years_counts_and_converts_their_points_alone(
    monkeypatch, search_settings
):
    """Thirty recipients hold data from 2010 to 2015 alone and two from 2010 to 2020, under
    a plan over 2010 to 2020 that shows at most five series. Read in 2019 and 2020, the
    preview converts, shows and counts the two recipients' points in those years alone,
    with no truncation or partial-scope warning: the converter is handed no other year."""
    search_settings(role_bulk_series_max=5)
    old = [f"country/BRWide{i}" for i in range(30)]
    new = [f"country/BRServed{i}" for i in range(2)]
    held = {**dict.fromkeys(old, range(2010, 2016)), **dict.fromkeys(new, range(2010, 2021))}
    index = patch_coverage(
        monkeypatch,
        [(_SV, "F1", _DONOR, r, list(years)) for r, years in held.items()],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={"F1": FacetMetadata(provenance_id="dc/base/Src", unit="CurrencyEUR")},
    )
    coverage = FakeCoverageService(index).snapshot()
    entities = _obs_entities([*old, *new])
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [_facet(dates=[str(y) for y in years], unit="CurrencyEUR")]
                for r, years in held.items()
            }
        }
    )
    converted: list[str] = []

    def convert(pair_points, *, facet, conversion):
        converted.extend(date for points in pair_points.values() for date, _value in points)
        return _identity_conversion(pair_points, facet=facet, conversion=conversion)

    monkeypatch.setattr(bulk_role_series, "convert_pairs", convert)
    elected = {
        _SV: (
            {
                "provenance": _facet_selection(
                    axis="provenance", ref="dc/base/Src", selection_reason="sole_candidate"
                ),
                "unit": _facet_selection(
                    axis="unit",
                    ref="CurrencyEUR",
                    selection_reason="converted_from_native",
                    request=UnitRequest(currency="USD", prices="current"),
                ),
            },
        )
    }

    observations, warn = region_fetch._build_observations(
        bulk_plan(
            [_SV], entities, coverage=coverage, window=TimeWindow(start_year=2010, end_year=2020)
        ),
        [_SV],
        entities,
        graph=_GRAPH,
        materialise_graph=cast("GraphReader", object()),
        materialise_sdmx=cast("MaterialiseSdmxClient", object()),
        rate_cache=cast("RateTableCache", object()),
        sdmx=sdmx,
        unit_request=IdentityUnitRequest(currency="USD", prices="current"),
        elected=elected,
        coverage=coverage,
        years=frozenset({2019, 2020}),
    )

    assert sorted(converted) == ["2019", "2019", "2020", "2020"]
    assert warn is None
    assert not observations.truncated
    assert [sorted(p.date for p in s.points) for s in observations.series] == [["2019", "2020"]] * 2
    assert observations.total_obs == 4


def _points_at(observations, recipient: str) -> list[tuple[str, float | None]]:
    """The points `observations` serve at `recipient`, empty for none."""
    return [
        (p.date, p.value)
        for s in observations.series
        if any(e.ref == recipient for e in s.entities)
        for p in s.points
    ]


@pytest.mark.parametrize(
    ("holdings", "window", "years", "converted", "served"),
    [
        # `FM1` and `FM3`, one identity, contest 2020. Over 2015 to 2020 `FM1`'s four rows
        # outrank `FM3`'s two; over 2019 to 2020 alone `FM3`'s two outrank `FM1`'s one.
        pytest.param(
            [("FM1", [2015, 2016, 2017, 2020]), ("FM3", [2019, 2020])],
            (2015, 2020),
            frozenset({2019, 2020}),
            False,
            [("2019", 3.0), ("2020", 1.0)],
            id="collapse-rank",
        ),
        # The same contest for a member whose conversion runs arithmetic, which a mint
        # ranks within each series.
        pytest.param(
            [("FM1", [2015, 2016, 2017, 2020]), ("FM3", [2019, 2020])],
            (2015, 2020),
            frozenset({2019, 2020}),
            True,
            [("2019", 3.0), ("2020", 1.0)],
            id="collapse-rank-by-series",
        ),
        # `FM4` continues `FM1` past 2020, its last year in the window. In 2018 and 2019 the
        # read holds no `FM1` point, yet the continuation serves none of `FM4`'s there.
        pytest.param(
            [("FM1", [2015, 2016, 2017, 2020]), ("FM4", [2018, 2019, 2021, 2022])],
            (2015, 2022),
            frozenset({2018, 2019}),
            False,
            [],
            id="continuation-cut",
        ),
        # The read holds `FM1`'s 2018 point, and `FM4`'s 2019 one lies after it, yet before
        # `FM1`'s last year in the window.
        pytest.param(
            [("FM1", [2015, 2018, 2020]), ("FM4", [2019, 2021, 2022])],
            (2015, 2022),
            frozenset({2018, 2019}),
            False,
            [("2018", 1.0)],
            id="continuation-cut-after-a-selected-point",
        ),
    ],
)
def test_a_read_in_served_years_serves_the_points_a_mint_of_its_window_keeps(
    monkeypatch, holdings, window, years, converted, served
):
    """A Datasets mint of a composite's component masks and collapses its rows under the
    component's window and keeps the served years afterwards. Read in those years
    (`read_plan.read_in_years`), the bulk preview ranks and cuts its facets over coverage
    in the window it elected under, so at `_R1` it serves what its read of the whole window
    serves in them."""
    monkeypatch.setattr(bulk_role_series, "convert_pairs", _identity_conversion)
    index = patch_coverage(
        monkeypatch,
        [(_SV, facet_id, _DONOR, _R1, list(held)) for facet_id, held in holdings],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in _METHODS.items()
        },
    )
    plan = replace(
        bulk_plan(
            [_SV],
            _obs_entities([_R1]),
            coverage=FakeCoverageService(index).snapshot(),
            window=TimeWindow(start_year=window[0], end_year=window[1]),
        ),
        index_sourced=True,
    ).narrowed(lambda _sv, _candidate: True)
    conversion = BulkConversion(
        unit_request=UnitRequest(currency="USD", prices="current"),
        elected={
            _SV: (
                {
                    "unit": _facet_selection(
                        axis="unit", ref="CurrencyUSD", selection_reason="converted_from_native"
                    )
                },
            )
        },
        graph=cast("GraphReader", None),
        sdmx=cast("MaterialiseSdmxClient", None),
        rate_cache=cast("RateTableCache", None),
    )

    def read(read_plan: BulkPlan) -> list[tuple[str, float | None]]:
        sdmx = FakeSdmxClient(
            observations={
                _SV: {
                    _role_tuple(_R1): [
                        _facet(
                            dates=[str(y) for y in held],
                            value=float(sorted(_METHODS).index(facet_id) + 1),
                            facet_id=facet_id,
                        )
                        for facet_id, held in holdings
                    ]
                }
            }
        )
        observations, _warn = _bulk_role_series(
            read_plan,
            [_SV],
            sdmx=sdmx,
            graph=_GRAPH,
            facet_filter=None,
            stated_units={},
            conversion=conversion if converted else None,
        )
        return _points_at(observations, _R1)

    narrowed = read_in_years(plan, years)
    assert narrowed is not None
    whole = [point for point in read(plan) if int(point[0]) in years]

    assert read(narrowed) == whole == served


def _read_in_years(monkeypatch, window, years: frozenset[int], *, covered=(2019, 2020)):
    """The bulk preview of five recipients holding `F1` in 2019 and 2020 under a plan over
    `window`, read in `years`, and the SDMX double. Coverage counts their series in
    `covered`."""
    recipients = [f"country/BRYear{i}" for i in range(5)]
    coverage = _patch_role_coverage(
        monkeypatch, [("F1", _DONOR, r, list(covered)) for r in recipients]
    )
    entities = _obs_entities(recipients)
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [_facet(dates=["2019", "2020"], facet_id="F1")] for r in recipients
            }
        }
    )
    observations, _warn = region_fetch._build_observations(
        bulk_plan([_SV], entities, coverage=coverage, window=window),
        [_SV],
        entities,
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        coverage=coverage,
        years=years,
    )
    return observations, sdmx


def test_a_bulk_read_in_years_its_plan_does_not_hold_omits_with_no_points_and_no_read(
    monkeypatch,
):
    """A plan over 2019 to 2020 read in 2015 alone holds no year to read: the preview omits
    as holding no point, with no SDMX read."""
    observations, sdmx = _read_in_years(
        monkeypatch, TimeWindow(start_year=2019, end_year=2020), frozenset({2015})
    )

    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_POINTS
    assert (observations.omitted.dispatched, observations.omitted.empty) == (0, 0)
    assert sdmx.series_calls == []


@pytest.mark.parametrize(
    ("covered", "dispatched"),
    [
        pytest.param((2019, 2020), 0, id="no-series-to-read"),
        # Coverage counts 2017, which the read returns no point in.
        pytest.param((2017, 2019, 2020), 5, id="read-returns-none"),
    ],
)
def test_a_bulk_read_in_years_holding_no_point_omits_as_a_per_series_read_does(
    monkeypatch, covered, dispatched
):
    """The plan over 2015 to 2020 holds 2017, where no recipient's read holds a point: the
    preview omits for want of points in the year it serves, counting every dispatched pair
    empty, stated as a per-series read states it
    (`served_years.no_points_in_served_years`)."""
    years = frozenset({2017})
    observations, sdmx = _read_in_years(
        monkeypatch, TimeWindow(start_year=2015, end_year=2020), years, covered=covered
    )

    assert len(sdmx.series_calls) == (1 if dispatched else 0)
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_NO_POINTS
    assert observations == no_points_in_served_years(years, dispatched=dispatched, empty=dispatched)


def test_a_ranked_read_takes_every_stat_var_with_data_in_its_years():
    """A StatVar whose role tuple holds no observation in the read's years takes no place in
    a ranked read, however new its latest date, so every StatVar with data there is read
    and shown, newest year first."""
    late, newer, older = (f"TEST/BulkRoleObs_{name}" for name in ("Late", "Newer", "Older"))
    # Counts are the observations in the read's years: the late StatVar's one tuple has none.
    members = [
        (late, "country/BR1", "2024", 0),
        (newer, "country/BR2", "2018", 1),
        (older, "country/BR3", "2017", 1),
    ]
    sdmx = FakeSdmxClient(
        observations={
            sv: {_role_tuple(recipient): [_facet(dates=[year])]}
            for sv, recipient, year, _n_obs in members
        }
    )
    observations, warn = bulk_role_series_planned(
        [sv for sv, *_ in members],
        _obs_entities([recipient for _sv, recipient, _year, _n_obs in members]),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        discovered_role_index={
            sv: [
                role_candidate(
                    facet_id="F1", role_tuples={_role_tuple(recipient): n_obs}, latest_date=year
                )
            ]
            for sv, recipient, year, n_obs in members
        },
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert [s.stat_var.ref for s in observations.series] == [newer, older]
    assert observations.order is None


def test_a_fixed_range_read_takes_only_series_with_data_in_the_range(search_settings):
    """Over the row gate a range read selects only role tuples holding an observation in
    the range, so a tuple sorting first with none there takes no place in the preview."""
    search_settings(role_bulk_rank_max_rows=0)
    shown = observation_settings().role_bulk_series_max
    dataless = "country/BRFixed00"
    with_data = [f"country/BRFixed{i:02d}" for i in range(1, shown + 2)]
    sdmx = FakeSdmxClient(
        observations={
            _SV: {
                _role_tuple(r): [_facet(dates=["2020"], value=float(i))]
                for i, r in enumerate(with_data)
            }
        }
    )
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities([dataless, *with_data]),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        discovered_role_index={
            _SV: [
                role_candidate(
                    facet_id="F1",
                    role_tuples={
                        _role_tuple(dataless): 0,
                        **{_role_tuple(r): 1 for r in with_data},
                    },
                    latest_date="2020",
                )
            ]
        },
        time_period=["2019", "2020"],
        coverage=empty_coverage_snapshot(),
    )
    (call,) = sdmx.series_calls
    assert dataless not in call["entities"]["recipient"]
    assert len(observations.series) == shown
    assert warn is not None
    assert warn.params == {"shown": shown, "total": shown + 1, "order": "fixed"}
    assert observations.order == "fixed"


def test_unshipped_pair_total_obs_selects_the_same_facet_as_the_shipped_ones(
    monkeypatch, search_settings
):
    """An unshipped pair adds the selected facet's count to `total_obs`."""
    # Over the row gate the preview reads a fixed selection, which leaves BRTrunc7 out.
    search_settings(role_bulk_rank_max_rows=0)
    recipients = [f"country/BRTrunc{i}" for i in range(1, 26)]  # 25 recipients
    # BRTrunc7 is unshipped. Its F1 row has 2 points and F2 has 5.
    rows = [("F1", _DONOR, r, [2020]) for r in recipients if r != "country/BRTrunc7"]
    rows.append(("F1", _DONOR, "country/BRTrunc7", [2020, 2021]))
    rows.append(("F2", _DONOR, "country/BRTrunc7", [2020, 2021, 2022, 2023, 2024]))
    # F2 holds another source, so the group F1 leads holds F1 alone.
    coverage = _patch_role_coverage(
        monkeypatch,
        rows,
        facet_metadata={
            "F1": FacetMetadata(provenance_id="dc/base/CoverageFixture"),
            "F2": FacetMetadata(provenance_id="dc/base/OtherFixture"),
        },
    )
    obs = {
        _role_tuple(r): [_facet(dates=["2020"], value=float(i))] for i, r in enumerate(recipients)
    }
    sdmx = FakeSdmxClient(observations={_SV: obs})
    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
    )
    assert observations is not None
    assert len(observations.series) == observation_settings().role_bulk_series_max
    assert "country/BRTrunc7" not in {
        next(e.ref for e in s.entities if e.role == "destination") for s in observations.series
    }
    # BRTrunc7 contributes F1's count to `total_obs`.
    assert observations.total_obs == 26
    assert warn is not None
    assert warn.code == OBSERVATIONS_SERIES_TRUNCATED


_SINGLE_AXIS_SV = "TEST/BulkRoleObs_SingleAxis"
_SINGLE_AXIS_UNBOUND_DONOR = "country/SAUnbound"
# This shape has one entity role. Coverage rows use fixed donor/recipient columns.
_SINGLE_AXIS_ROLE_NAMES = {_SINGLE_AXIS_SV: RoleNames(donor="provider", recipient="recipient")}


def _single_axis_role_tuple(recipient: str) -> tuple[tuple[str, str], ...]:
    return (("recipient", recipient),)


def _single_axis_obs_entities(recipients: list[str]) -> dict[str, list[str]]:
    # The one-role shape omits the provider key entirely.
    return {"recipient": list(recipients)}


def test_unshipped_pair_total_obs_for_a_one_role_shape(monkeypatch):
    """Unshipped counts must use the one-entry role tuple for a one-role shape."""
    recipients = [f"country/SATrunc{i}" for i in range(1, 26)]  # 25 recipients
    rows = [(_SINGLE_AXIS_SV, "F1", _SINGLE_AXIS_UNBOUND_DONOR, r, [2020]) for r in recipients]
    index = patch_coverage(monkeypatch, rows, role_names=_SINGLE_AXIS_ROLE_NAMES)
    coverage = FakeCoverageService(index).snapshot()
    obs = {
        _single_axis_role_tuple(r): [_facet(dates=["2020"], value=float(i))]
        for i, r in enumerate(recipients)
    }
    sdmx = FakeSdmxClient(observations={_SINGLE_AXIS_SV: obs})
    observations, warn = bulk_role_series_planned(
        [_SINGLE_AXIS_SV],
        _single_axis_obs_entities(recipients),
        sdmx=sdmx,
        graph=_GRAPH,
        facet_filter=None,
        coverage=coverage,
    )
    assert observations is not None
    assert len(observations.series) == observation_settings().role_bulk_series_max
    # Every one of the 25 confirmed pairs carries exactly one in-window
    # `total_obs` includes 20 fetched pairs and 5 counted from coverage.
    assert observations.total_obs == 25
    assert warn is not None
    assert warn.code == OBSERVATIONS_SERIES_TRUNCATED


@pytest.mark.parametrize(
    ("to_fetch", "expected"),
    [
        pytest.param(
            [
                ("sv", (("a_role", "x1"), ("z_role", "y"))),
                ("sv", (("a_role", "x2"), ("z_role", "y"))),
            ],
            {"z_role": ["y"]},
            id="narrower-role-sorts-last-by-name",
        ),
        pytest.param(
            [
                ("sv", (("b_role", "y1"), ("a_role", "x1"))),
                ("sv", (("b_role", "y2"), ("a_role", "x2"))),
            ],
            {"a_role": ["x1", "x2"]},
            id="tie-resolves-by-role-name",
        ),
        pytest.param(
            [
                ("sv", (("a_role", "x1"), ("b_role", "y1"))),
                ("sv", (("a_role", "x2"),)),
            ],
            {"a_role": ["x1", "x2"]},
            id="role-missing-from-a-pair-is-excluded",
        ),
        pytest.param(
            [("sv", (("a_role", "x1"),)), ("sv", (("b_role", "y1"),))],
            ValueError,
            id="no-common-role-raises",
        ),
    ],
)
def test_narrowest_common_role_filters_on_the_role_with_fewest_dcids_every_pair_carries(
    to_fetch, expected
) -> None:
    if expected is ValueError:
        with pytest.raises(ValueError):
            _narrowest_common_role(to_fetch)
    else:
        assert _narrowest_common_role(to_fetch) == expected


def test_preview_pairs_takes_stat_vars_newest_year_first_round_robin_up_to_the_limit() -> None:
    """Preview `(StatVar, role_tuple)` pairs StatVar by StatVar, newest member year first,
    taking each StatVar's next role tuple in turn. StatVars past the limit are not read.
    """

    class _Unread:
        def head(self, limit, *, first_year, last_year, with_data=False):
            raise AssertionError("a StatVar past the preview limit was read")

        def n_obs(self, *, first_year, last_year):
            return 7

    sv_a, sv_b, sv_c = "sv/A", "sv/B", "sv/C"
    index = {
        sv_b: [
            role_candidate(
                facet_id="F1",
                role_tuples={_role_tuple("country/Z"): 4, _role_tuple("country/V"): 1},
                latest_date="2020",
            )
        ],
        sv_a: [
            role_candidate(
                facet_id="F1",
                role_tuples={_role_tuple("country/Y"): 2, _role_tuple("country/X"): 3},
                latest_date="2020",
            )
        ],
        sv_c: [
            replace(
                role_candidate(
                    facet_id="F1", role_tuples=[_role_tuple("country/W")], latest_date="2020"
                ),
                pairs=_Unread(),
            )
        ],
    }
    merged = merge_role_candidates(index, [sv_b, sv_c, sv_a])

    member_years = {sv_b: 2022, sv_a: 2021, sv_c: 2019}
    preview = _preview_pairs(
        BulkPlan(
            members=(sv_b, sv_c, sv_a),
            years=None,
            facet_id="F1",
            selected=lead_selected(merged, "F1"),
            candidates=merged,
            declared=NO_DECLARED_POLICIES,
        ),
        2,
        member_year=member_years.get,
    )

    # sv_b is newest, so it gives its first tuple. sv_a then gives its first before sv_b
    # gives a second.
    assert preview == [
        ((sv_b, _role_tuple("country/V")), 1),
        ((sv_a, _role_tuple("country/X")), 3),
    ]
    assert merged["F1"].pair_count == 5
    assert role_n_obs(merged["F1"], first_year=None, last_year=None) == 3 + 2 + 4 + 1 + 7


# Pipeline test for a bound-unit request at the preview ceiling.


_PIPE_SV_DCID = "TESTFIXTURE/BulkRolePipeline/Flow"
_NOR = "country/NOR"
_KEN = "country/KEN"
_UGA = "country/UGA"


def _pipe_declaring_arcs() -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": "provider"}, {"dcid": "recipient"}]},
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
    }


class _FixedBindLLM:
    """Elects shape index 0 unconditionally, with no constraint bindings."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[]), None


def test_role_bearing_bound_unit_overflow_never_escalates_to_graph_infra_error(
    monkeypatch, search_settings
):
    """Two destinations exceed a one-pair cap, as more than 120 pairs do live.
    The degrade must not become a retryable 503 GraphInfraError; the result is definite.
    """
    search_settings(obs_preview_max_pairs=1)
    resolve = {"Norway": _NOR, "Kenya": _KEN, "Uganda": _UGA}
    role_query = "aid from Norway to Kenya and Uganda"
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in resolve.items()},
            _PIPE_SV_DCID: {"label": "Bulk role pipeline flow", "arcs": _pipe_declaring_arcs()},
        },
        detect={role_query: {"svs": [_PIPE_SV_DCID], "cosine_scores": [0.9]}},
        resolve=resolve,
        obs={},
    )
    # Confirmation and bulk indexing share coverage. Its facet F1 must be the id SDMX serves
    # points under, or the narrowed read comes back empty.
    coverage_index = patch_coverage(
        monkeypatch,
        [
            (_PIPE_SV_DCID, "F1", _NOR, _KEN, [2020]),
            (_PIPE_SV_DCID, "F1", _NOR, _UGA, [2020]),
        ],
        role_names={_PIPE_SV_DCID: RoleNames(donor="provider", recipient="recipient")},
        # The shared coverage facet carries native USD, so no recipe is needed.
        facet_metadata={"F1": FacetMetadata(provenance_id="dc/base/BRSrc", unit="CurrencyUSD")},
    )
    coverage = FakeCoverageService(coverage_index).snapshot()
    sdmx = FakeSdmxClient(
        observations={
            _PIPE_SV_DCID: {
                (("provider", _NOR), ("recipient", _KEN)): [
                    _facet(dates=["2020"], value=1.0, unit="CurrencyUSD")
                ],
                (("provider", _NOR), ("recipient", _UGA)): [
                    _facet(dates=["2020"], value=2.0, unit="CurrencyUSD")
                ],
            }
        },
    )
    # Materialise uses a separate graph/client pair to confirm the native USD facet.
    materialise_body = csv_header(["provider", "recipient"]) + csv_row(
        stat_var=_PIPE_SV_DCID,
        role_dcids=[_NOR, _KEN],
        fixture=ObsFacetFixture(
            facet_id="f1",
            points=(("2020", 1.0),),
            provenance_id="dc/base/BRSrc",
            unit="CurrencyUSD",
        ),
        date_str="2020",
        value=1.0,
    )
    materialise_graph = FakeGraphReader(
        arcs={
            _PIPE_SV_DCID: {"measurementQualifier": ("Nominal",)},
            "CurrencyUSD": {"typeOf": ("CurrencyUnit",)},
        }
    )
    materialise_sdmx = sdmx_double(csv_body=materialise_body)
    result = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=["Norway", "Kenya", "Uganda"],
            date_request=None,
            detect_query=role_query,
            role_query=role_query,
            entity_roles=door_roles_for_test_query(role_query, ["Norway", "Kenya", "Uganda"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            unit_text="US dollars",
            coverage=coverage,
            options=EngineOptions(
                include_observations=True,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
            ),
        )
    )
    assert result.status == "definite", (
        f"expected definite, got {result.status!r} "
        f"(no_data_reason={getattr(result, 'no_data_reason', None)!r})"
    )
    assert not any(
        w.code in (OBSERVATIONS_PROBE_FAILED, OBSERVATIONS_BULK_FETCH_FAILED)
        for w in result.warnings
    )
    observations = result.specs[0].resolved.observations
    assert observations is not None
    assert len(observations.series) == 2


def test_a_bulk_preview_keeps_the_exact_headline_of_every_confirmed_pair(
    monkeypatch, search_settings
):
    """Norway funds 25 recipients in 2020, read in bulk. The preview ships the first 20
    series (`role_bulk_series_max`), and the headline still counts the 25 series and 25
    recipients the read serves, never the 20 previewed."""
    search_settings(obs_preview_max_pairs=1)
    recipients = [f"country/BRTrunc{i:02d}" for i in range(1, 26)]
    role_query = "aid from Norway"
    graph = FakeGraph(
        nodes={
            _NOR: {"label": "Norway", "type": "Country"},
            _PIPE_SV_DCID: {"label": "Bulk role pipeline flow", "arcs": _pipe_declaring_arcs()},
        },
        detect={role_query: {"svs": [_PIPE_SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Norway": _NOR},
        obs={},
    )
    coverage_index = patch_coverage(
        monkeypatch,
        [(_PIPE_SV_DCID, "F1", _NOR, recipient, [2020]) for recipient in recipients],
        role_names={_PIPE_SV_DCID: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={"F1": FacetMetadata(provenance_id="dc/base/BRSrc")},
    )
    sdmx = FakeSdmxClient(
        observations={
            _PIPE_SV_DCID: {
                (("provider", _NOR), ("recipient", recipient)): [
                    _facet(dates=["2020"], value=float(i), provenance_id="dc/base/BRSrc")
                ]
                for i, recipient in enumerate(recipients)
            }
        },
    )
    result = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=["Norway"],
            date_request=None,
            detect_query=role_query,
            role_query=role_query,
            entity_roles=door_roles_for_test_query(role_query, ["Norway"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            coverage=FakeCoverageService(coverage_index).snapshot(),
            options=EngineOptions(include_observations=True),
        )
    )

    assert result.status == "definite", result.no_data_reason
    resolved = result.specs[0].resolved
    assert resolved.observations is not None
    assert len(resolved.observations.series) == observation_settings().role_bulk_series_max == 20
    assert resolved.headline is not None
    assert resolved.headline.series == 25
    assert sorted(resolved.headline.role_counts.values()) == [1, 25]


def _bulk_answer_in(monkeypatch, window: TimeWindow) -> tuple[RegionResult, FakeSdmxClient]:
    """Norway's aid to Kenya and Uganda in 2020, asked for `window` over a one-pair cap,
    so the preview reads in bulk. Returns the region result and the SDMX double."""
    resolve = {"Norway": _NOR, "Kenya": _KEN, "Uganda": _UGA}
    role_query = "aid from Norway to Kenya and Uganda"
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in resolve.items()},
            _PIPE_SV_DCID: {"label": "Bulk role pipeline flow", "arcs": _pipe_declaring_arcs()},
        },
        detect={role_query: {"svs": [_PIPE_SV_DCID], "cosine_scores": [0.9]}},
        resolve=resolve,
        obs={},
    )
    coverage_index = patch_coverage(
        monkeypatch,
        [
            (_PIPE_SV_DCID, "F1", _NOR, _KEN, [2020]),
            (_PIPE_SV_DCID, "F1", _NOR, _UGA, [2020]),
        ],
        role_names={_PIPE_SV_DCID: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={"F1": FacetMetadata(provenance_id="dc/base/BRSrc")},
    )
    sdmx = FakeSdmxClient(
        observations={
            _PIPE_SV_DCID: {
                (("provider", _NOR), ("recipient", recipient)): [
                    _facet(dates=["2020"], value=1.0, provenance_id="dc/base/BRSrc")
                ]
                for recipient in (_KEN, _UGA)
            }
        },
    )
    result = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=["Norway", "Kenya", "Uganda"],
            date_request=DateRequest(window=window, latest=False),
            detect_query=role_query,
            role_query=role_query,
            entity_roles=door_roles_for_test_query(role_query, ["Norway", "Kenya", "Uganda"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            coverage=FakeCoverageService(coverage_index).snapshot(),
            options=EngineOptions(include_observations=True),
        )
    )
    return result, sdmx


def test_a_bulk_window_in_the_data_years_reads_in_bulk(monkeypatch, search_settings):
    """The control for the pre-epoch window below: 2020 reads both pairs in one bulk read."""
    search_settings(obs_preview_max_pairs=1)
    result, sdmx = _bulk_answer_in(monkeypatch, TimeWindow(start_year=2020, end_year=2020))

    assert result.status == "definite", result.no_data_reason
    assert len(sdmx.series_calls) == 1
    assert sdmx.series_calls[0]["time_period"] == ["2020"]


def test_a_bulk_window_wholly_before_the_epoch_year_answers_no_observations_unread(
    monkeypatch, search_settings
):
    """1800 to 1850 ends before BUILD_EPOCH_YEAR (1960), the first year coverage can
    represent, so the read holds no year (`read_plan.role_years` raises `NoYearsToRead`):
    the answer is `no_observations` and no SDMX read is made."""
    from dfo_apis.search.retrieval.materialise import role_resolve, role_scope
    from dfo_apis.search.retrieval.plans import read_plan

    assert BUILD_EPOCH_YEAR > 1850
    search_settings(obs_preview_max_pairs=1)
    refused: list[object] = []
    real = read_plan.role_years

    def role_years(date_request, horizon):
        try:
            return real(date_request, horizon)
        except read_plan.NoYearsToRead:
            refused.append(date_request)
            raise

    for module in (role_resolve, role_scope):
        monkeypatch.setattr(module, "role_years", role_years)
    result, sdmx = _bulk_answer_in(monkeypatch, TimeWindow(start_year=1800, end_year=1850))

    assert refused, "the read plan found years to read"
    assert result.status == "no_data", result
    assert result.no_data_reason == "no_observations"
    assert sdmx.series_calls == []
    assert sdmx.availability_calls == []
    assert sdmx.subject_observations_calls == []


def test_shared_facet_unit_and_method_carry_their_graph_names(monkeypatch):
    """The unit and measurement method are labelled from the graph, so a native USD answer
    renders "US dollar" in place of the split dcid "Currency USD"."""
    recipients = [f"country/BRLabel{i}" for i in range(1, 3)]
    coverage = _patch_role_coverage(
        monkeypatch,
        [("F1", _DONOR, r, [2020]) for r in recipients],
        facet_metadata={
            "F1": FacetMetadata(unit="CurrencyUSD", measurement_method="dcAggregate/Usd")
        },
    )
    observations_by_tuple = {
        _role_tuple(recipient): [
            _facet(
                dates=["2020"],
                value=float(index),
                unit="CurrencyUSD",
                measurement_method="dcAggregate/Usd",
            )
        ]
        for index, recipient in enumerate(recipients)
    }
    graph = FakeGraph(
        nodes={
            **_NODES,
            "CurrencyUSD": {"label": "US dollar"},
            "dcAggregate/Usd": {"label": "USD aggregate"},
        },
        obs={},
    )
    sdmx = FakeSdmxClient(observations={_SV: observations_by_tuple})

    observations, warn = bulk_role_series_planned(
        [_SV],
        _obs_entities(recipients),
        sdmx=sdmx,
        graph=graph,
        facet_filter=None,
        coverage=coverage,
    )

    assert warn is None
    assert observations is not None
    assert observations.series
    for series in observations.series:
        assert series.facet["unit"].label == "US dollar"
        assert series.facet["measurementMethod"].label == "USD aggregate"


def _native_usd_elected(stat_vars) -> dict:
    native_usd = _facet_selection(
        axis="unit",
        ref="CurrencyUSD",
        selection_reason="native_currency_preferred",
        request=UnitRequest(currency="USD", prices="current"),
    )
    return {sv: ({"unit": native_usd},) for sv in stat_vars}


def test_unit_availability_covers_every_confirmed_statvar_when_emission_truncates(
    monkeypatch, search_settings
):
    """The preview ships `role_bulk_series_max` pairs, all of the first StatVar in identity
    order; the evidence still names every StatVar the plan serves under the elected unit."""
    search_settings(obs_preview_max_pairs=1)
    sv_b = "TEST/BulkRoleObs_FlowB"
    recipients = [f"country/BRTrunc{i}" for i in range(1, 26)]
    index = patch_coverage(
        monkeypatch,
        [(sv, "F1", _DONOR, r, [2020]) for sv in (_SV, sv_b) for r in recipients],
        role_names={sv: RoleNames(donor="provider", recipient="recipient") for sv in (_SV, sv_b)},
        facet_metadata={"F1": FacetMetadata(unit="CurrencyUSD")},
    )
    sdmx = FakeSdmxClient(
        observations={
            sv: {_role_tuple(r): [_facet(dates=["2020"], unit="CurrencyUSD")] for r in recipients}
            for sv in (_SV, sv_b)
        }
    )
    (observations, warn), evidence = unit_check_planned(
        [_SV, sv_b],
        _obs_entities(recipients),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=sdmx,
        unit_request=IdentityUnitRequest(currency="USD", prices="current"),
        elected=_native_usd_elected((_SV, sv_b)),
        coverage=FakeCoverageService(index).snapshot(),
    )

    shown = {s.stat_var.ref for s in observations.series}
    assert len(observations.series) == observation_settings().role_bulk_series_max
    assert shown == {_SV}
    assert warn is not None
    assert warn.code == OBSERVATIONS_SERIES_TRUNCATED
    assert evidence.confirmed == {_SV, sv_b}


def test_unit_availability_counts_only_in_window_coverage(monkeypatch):
    """A StatVar whose coverage rows all fall before the window is not confirmed."""
    sv_b = "TEST/BulkRoleObs_FlowB"
    index = patch_coverage(
        monkeypatch,
        [(_SV, "F1", _DONOR, r, [2020]) for r in _RECIPIENTS]
        + [(sv_b, "F1", _DONOR, r, [2010]) for r in _RECIPIENTS],
        role_names={sv: RoleNames(donor="provider", recipient="recipient") for sv in (_SV, sv_b)},
        facet_metadata={"F1": FacetMetadata(unit="CurrencyUSD")},
    )
    _preview, evidence = unit_check_planned(
        [_SV, sv_b],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        window=TimeWindow(start_year=2019, end_year=2021),
        sdmx=FakeSdmxClient(
            observations={
                _SV: {
                    _role_tuple(r): [_facet(dates=["2020"], unit="CurrencyUSD")]
                    for r in _RECIPIENTS
                }
            }
        ),
        unit_request=IdentityUnitRequest(currency="USD", prices="current"),
        elected=_native_usd_elected((_SV, sv_b)),
        coverage=FakeCoverageService(index).snapshot(),
    )
    assert evidence.confirmed == {_SV}


def test_unit_availability_under_latest_confirms_the_members_holding_the_read_year(monkeypatch):
    """A `latest` bulk read serves every StatVar the one year it elects over their pooled
    series, 2020, as a mint of them does, so a StatVar whose pairs end in 2015 serves nothing
    and is not confirmed."""
    sv_b = "TEST/BulkRoleObs_FlowB"
    index = patch_coverage(
        monkeypatch,
        [(_SV, "F1", _DONOR, r, [2015, 2020]) for r in _RECIPIENTS]
        + [(sv_b, "F1", _DONOR, r, [2015]) for r in _RECIPIENTS],
        role_names={sv: RoleNames(donor="provider", recipient="recipient") for sv in (_SV, sv_b)},
        facet_metadata={"F1": FacetMetadata(unit="CurrencyUSD")},
    )
    _preview, evidence = unit_check_planned(
        [_SV, sv_b],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        window="latest",
        sdmx=FakeSdmxClient(observations={}),
        unit_request=IdentityUnitRequest(currency="USD", prices="current"),
        elected=_native_usd_elected((_SV, sv_b)),
        coverage=FakeCoverageService(index).snapshot(),
    )
    assert evidence.confirmed == {_SV}


def test_unit_availability_confirms_only_the_elected_unit(monkeypatch):
    """The StatVar's US dollar facet ends before the window and only its euro facet holds
    in-window pairs. The plan narrowed to the elected US dollar unit serves no pair in the
    window, so the StatVar is unconfirmed although the index holds it in the window."""
    index = patch_coverage(
        monkeypatch,
        [(_SV, "FUSD", _DONOR, r, [2015]) for r in _RECIPIENTS]
        + [(_SV, "FEUR", _DONOR, r, [2020]) for r in _RECIPIENTS],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            "FUSD": FacetMetadata(provenance_id="dc/base/Src", unit="CurrencyUSD"),
            "FEUR": FacetMetadata(provenance_id="dc/base/Src", unit="CurrencyEUR"),
        },
    )
    _preview, evidence = unit_check_planned(
        [_SV],
        _obs_entities(_RECIPIENTS),
        graph=_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        window=TimeWindow(start_year=2019, end_year=2021),
        sdmx=FakeSdmxClient(observations={}),
        unit_request=IdentityUnitRequest(currency="USD", prices="current"),
        elected=_native_usd_elected((_SV,)),
        coverage=FakeCoverageService(index).snapshot(),
    )
    assert evidence.confirmed == frozenset()
    assert evidence.serves_any([_SV]) is False


def test_official_role_series_drops_a_private_donor_s_facets_on_official_finance():
    """A `role_series` result keeps Bloomberg Philanthropies' CRS private development finance
    facet and the United States' DAC2a facet, and loses Bloomberg's DAC2a facet, the role
    tuple with it, as a mint's ingestion drops its rows."""
    dac2a = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
    flow30 = (
        "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow30_CRSTypeOfFinance110_"
        "CRSCooperationModalityA02_CRSPurposeCode12110_Nominal"
    )

    def facet(provenance: str) -> Facet:
        return Facet(
            obs_count=1, earliest_date="2020", latest_date="2020", provenance_id=provenance
        )

    bloomberg = (("financingProvider", "BloombergPhilanthropies"),)
    usa = (("financingProvider", "country/USA"),)
    dac2a_facet = facet("provenance/OECDDAC2A")
    crs_facet = facet("provenance/OECDCreditorReportingSystem")

    kept = official_role_series(
        {dac2a: {bloomberg: [dac2a_facet], usa: [dac2a_facet]}, flow30: {bloomberg: [crs_facet]}}
    )

    assert kept == {dac2a: {usa: [dac2a_facet]}, flow30: {bloomberg: [crs_facet]}}
