"""Pin offline extraction to 2026-06-23 so prompt-based fixture keys stay stable."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import logging
import math
import re
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import httpx
from dfo_frame_grammar import Frame

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    RawTextInput,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    ResolveResponse,
)
from dfo_apis.search.models.spec.coverage import (
    BreadthDim,
    Coverage,
    CoverageBreadth,
    CoverageExact,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.terms.grammar import (
    BindingValue,
    GraphRef,
    Slot,
    TimeWindow,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient, RoleFacetIndex
from dfo_apis.search.retrieval.materialise.role_scope import role_index_for_named_entities
from dfo_apis.search.retrieval.plans.facet_election import merge_role_candidates
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
    plan_pairs,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanRoles,
    PlanSeries,
    PlanYears,
    role_election,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    minimal_constraint_svs,
    plan_standard,
    role_years,
)
from dfo_apis.search.retrieval.units.base_year import TABLE_PROVENANCES
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.budgets import deadline as deadline_mod
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.facets import probe_facets
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.request import PreviewResult
from dfo_data_tools.materialise.vocabulary.window import Coverage as MaterialisePreviewCoverage
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine import envelope as envelope_mod
from search.engine import fanout as fanout_mod
from search.engine.core import ResolveRecord, resolve_async, resolve_events
from search.engine.entry.describe import DescribeRequest
from search.engine.envelope import _terminal_events
from search.engine.events import Event
from search.engine.region.bound_unit_gate import UnitEvidence, plan_unit_evidence
from search.engine.region.convertibility import elected_unit_refs
from search.engine.region.facets import FacetAdmission, facet_admitted
from search.engine.region.observations.bulk_role_series import _bulk_role_series
from search.engine.region.observations.bulk_scope import BulkScope, _bulk_scope_series
from search.engine.region.observations.fetch import _build_observations
from search.engine.region.result import FacetAxisFilter
from search.engine.region.state import EngineOptions
from search.engine.response_cache_flow import CacheScope
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.materialise._scope_availability import NO_SCOPE_READ
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, _load_json
from tests.fixtures.provenance import facet_provenance

_TEST_PREPOSITION_RE = re.compile(r"\b(from|to)\b", re.IGNORECASE)


async def observe_answer(scope: CacheScope, response: ResolveResponse) -> None:
    for event in _terminal_events(response, degraded_leg=False):
        await scope.observe(event)


def wire_parts(response: ResolveResponse) -> list[dict]:
    return [part.model_dump() for part in response.parts]


def door_roles_for_test_query(query: str, names: Sequence[str]) -> dict[str, list[DoorRole]]:
    matches = list(_TEST_PREPOSITION_RE.finditer(query))
    segments: list[tuple[int, int, RoleAxis]] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(query)
        axis: RoleAxis = "origin" if m.group(1).lower() == "from" else "destination"
        segments.append((start, end, axis))
    roles: dict[str, list[DoorRole]] = {}
    for name in names:
        pos = query.find(name)
        while pos != -1:
            for start, end, axis in segments:
                if start <= pos < end:
                    occurrences = roles.setdefault(name, [])
                    role = DoorRole(axis=axis, span=name)
                    if role not in occurrences:
                        occurrences.append(role)
                    break
            pos = query.find(name, pos + len(name))
    return roles


MATERIALISE_BASE_URL = "https://example.org/core/api"

SDMX_CSV_CONTENT_TYPE = "application/vnd.sdmx.data+csv;version=2.0.0"

_CSV_PREFIX = ("STRUCTURE", "STRUCTURE_ID", "ACTION", "variableMeasured")
_CSV_TRAILING = (
    "unit",
    "measurementMethod",
    "observationPeriod",
    "provenance",
    "TIME_PERIOD",
    "OBS_VALUE",
    "scalingFactor",
    "facetId",
)

PairKey = tuple[str, tuple[tuple[str, str], ...]]


def sdmx_double(
    csv_body: str = "", *, base_url: str = MATERIALISE_BASE_URL
) -> MaterialiseSdmxClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=csv_body, headers={"content-type": SDMX_CSV_CONTENT_TYPE})

    return MaterialiseSdmxClient(base_url=base_url, transport=httpx.MockTransport(handler))


HARNESS_FACET = MaterialiseFacet(
    facet_id="f1",
    provenance_id="prov1",
    measurement_method=None,
    unit=None,
    obs_count=1,
    earliest_date=None,
    latest_date=None,
    scaling_factor=None,
)


def pair_plan(
    sv_dcids: Sequence[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears = None,
    reader: GraphReader | None = None,
    coverage: CoverageIndex | None = None,
) -> PairPlan:
    """A series' candidates come from `reader`'s facet probe for a standard pair and materialise's
    coverage probe for a role-bearing pair in `coverage`, else `HARNESS_FACET`.
    """
    roles = list(obs_entities)
    series: list[PlanSeries] = []
    for sv in sv_dcids:
        for combo in itertools.product(*(obs_entities[role] for role in roles)):
            role_tuple = tuple(zip(roles, combo, strict=True))
            if reader is not None and roles == ["observationAbout"]:
                candidates = reader.variable_facets_batch(stat_var=sv, entities=combo).get(
                    combo[0], []
                )
            elif coverage is not None and sv in coverage.role_names:
                candidates = probe_facets(
                    availability=NO_SCOPE_READ,
                    stat_var=sv,
                    bound_entities=combo,
                    settle=False,
                    graph=FakeGraphReader(),
                    declared_roles=tuple(roles),
                    role_bindings={role: [dcid] for role, dcid in role_tuple},
                    coverage=coverage,
                ).candidates
            else:
                candidates = [HARNESS_FACET]
            if candidates:
                series.append(
                    PlanSeries(stat_var=sv, role_tuple=role_tuple, candidates=tuple(candidates))
                )
    return plan_pairs(
        series,
        share_latest_year=False,
        members=sv_dcids,
        years=years,
        declared=NO_DECLARED_POLICIES,
    )


@dataclass
class HarnessScope(BulkScope):
    facets_by_sv_entity: Mapping[str, Mapping[str, Sequence[MaterialiseFacet]]] = field(
        default_factory=dict
    )


def harness_plan(
    sv_dcids: Sequence[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    coverage: CoverageSnapshot,
    window: PlanYears = None,
    materialise_graph: GraphReader | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
    scope: BulkScope | None = None,
    discovered_role_index: RoleFacetIndex | None = None,
    discovered_time_period: Sequence[str] | None = None,
) -> ReadPlan:
    members = minimal_constraint_svs(
        sv_dcids, {sv: facts.read_constraints() for sv, facts in (member_facts or {}).items()}
    )
    if isinstance(scope, HarnessScope):
        places = set(obs_entities.get("observationAbout", ()))
        return plan_standard(
            {
                (sv, entity): facets
                for sv in members
                for entity, facets in scope.facets_by_sv_entity.get(sv, {}).items()
                if entity in places and facets
            },
            share_latest_year=False,
            members=members,
            years=window,
            scope=True,
            declared=NO_DECLARED_POLICIES,
        )
    role_bearing = "observationAbout" not in obs_entities
    pairs = math.prod(len(dcids) for dcids in obs_entities.values()) * len(members)
    if role_bearing and pairs > observation_settings().obs_preview_max_pairs:
        return bulk_plan(
            members,
            obs_entities,
            coverage=coverage,
            window=window,
            discovered_role_index=discovered_role_index,
            read_years=discovered_time_period,
        )
    return pair_plan(
        members, obs_entities, years=window, reader=materialise_graph, coverage=coverage.index
    )


def bulk_plan(
    members: Sequence[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    coverage: CoverageSnapshot,
    window: PlanYears = None,
    discovered_role_index: RoleFacetIndex | None = None,
    read_years: Sequence[str] | None = None,
) -> BulkPlan:
    if read_years is None and isinstance(window, TimeWindow):
        read_years = role_years(
            DateRequest(window=window, latest=False), coverage.index.horizon
        ).listed
    index = (
        discovered_role_index
        if discovered_role_index is not None
        else role_index_for_named_entities(
            members, obs_entities, time_period=read_years, coverage_index=coverage.index
        )
    )
    merged = merge_role_candidates(index, members)
    listed = tuple(read_years) if read_years is not None else None
    return BulkPlan(
        members=tuple(members),
        years=window,
        read_years=listed,
        **role_election(
            merged, members=members, read_years=listed, declared=NO_DECLARED_POLICIES
        )._asdict(),
        candidates=merged,
        declared=NO_DECLARED_POLICIES,
    )


def bulk_role_series_planned(
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    coverage: CoverageSnapshot,
    facet_filter: Mapping[str, FacetAxisFilter] | None = None,
    discovered_role_index: RoleFacetIndex | None = None,
    time_period: Sequence[str] | None = None,
    latest: bool = False,
    roles: PlanRoles | None = None,
    index_sourced: bool = False,
    elect: Callable[[ReadPlan], Mapping[str, int]] | None = None,
    **kwargs,
) -> tuple[SpecObservations, Warning | None]:
    window: PlanYears = (
        "latest"
        if latest
        else TimeWindow(start_year=int(time_period[0]), end_year=int(time_period[-1]))
        if time_period
        else None
    )
    plan = bulk_plan(
        sv_dcids,
        obs_entities,
        coverage=coverage,
        window=window,
        discovered_role_index=discovered_role_index,
        read_years=time_period,
    )
    if roles is not None:
        plan = replace(plan, roles=roles)
    if elect is not None:
        plan = replace(plan, elect=elect)
    if index_sourced:
        plan = replace(plan, index_sourced=True).narrowed(lambda _sv, _candidate: True)
    if facet_filter:
        plan = plan.narrowed(lambda _sv, candidate: facet_admitted(facet_filter, candidate))
    return _bulk_role_series(
        plan, sv_dcids, facet_filter=facet_filter, **{"stated_units": {}, **kwargs}
    )


def bulk_scope_series_planned(
    sv_dcids: list[str],
    entity_dcids: Sequence[str],
    *,
    scope: HarnessScope,
    **kwargs,
) -> tuple[SpecObservations, Warning | None]:
    plan = harness_plan(
        sv_dcids,
        {"observationAbout": list(entity_dcids)},
        coverage=empty_coverage_snapshot(),
        window="latest",
        scope=scope,
    )
    assert isinstance(plan, PairPlan)
    return _bulk_scope_series(
        plan, sv_dcids, entity_dcids, scope=scope, **{"stated_units": {}, **kwargs}
    )


def _planned_read(
    sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]], kwargs: dict
) -> ReadPlan:
    plan = kwargs.pop("plan", None)
    window = kwargs.pop("window", None)
    discovered_role_index = kwargs.pop("discovered_role_index", None)
    discovered_time_period = kwargs.pop("discovered_time_period", None)
    if plan is not None:
        return plan
    plan = harness_plan(
        sv_dcids,
        obs_entities,
        coverage=kwargs["coverage"],
        window=window,
        materialise_graph=kwargs.get("materialise_graph"),
        member_facts=kwargs.get("member_facts"),
        scope=kwargs.get("scope"),
        discovered_role_index=discovered_role_index,
        discovered_time_period=discovered_time_period,
    )
    elected = kwargs.get("elected")
    admission = FacetAdmission(
        axes=kwargs.get("facet_filter"),
        elected_units=(
            elected_unit_refs(elected)
            if elected is not None and kwargs.get("unit_request") is not None
            else None
        ),
    )
    return plan.narrowed(admission.admits) if admission else plan


def build_observations_planned(
    sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]], **kwargs
) -> tuple[SpecObservations, Warning | None]:
    plan = _planned_read(sv_dcids, obs_entities, kwargs)
    return _build_observations(plan, sv_dcids, obs_entities, **kwargs)


def preview_and_plan(
    sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]], **kwargs
) -> tuple[tuple[SpecObservations, Warning | None], ReadPlan]:
    plan = _planned_read(sv_dcids, obs_entities, kwargs)
    return _build_observations(plan, sv_dcids, obs_entities, **kwargs), plan


def unit_check_planned(
    sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]], **kwargs
) -> tuple[tuple[SpecObservations, Warning | None], UnitEvidence]:
    preview, plan = preview_and_plan(sv_dcids, obs_entities, **kwargs)
    return preview, plan_unit_evidence(plan)


def harness_reader(entities: Sequence[str], *, stat_var: str = "Count_Person") -> FakeGraphReader:
    return FakeGraphReader(facets={(stat_var, entity): [HARNESS_FACET] for entity in entities})


@dataclass(frozen=True)
class ObsFacetFixture:
    facet_id: str
    points: tuple[tuple[str, float | None], ...] = ()
    provenance_id: str | None = None
    measurement_method: str | None = None
    unit: str | None = None
    scaling_factor: str | None = None
    obs_count: int | None = None
    earliest_date: str | None = None
    latest_date: str | None = None
    observation_period: str | None = None


def facet_from_fixture(fixture: ObsFacetFixture) -> MaterialiseFacet:
    dates = [d for d, _ in fixture.points]
    obs_count = fixture.obs_count if fixture.obs_count is not None else len(fixture.points)
    return MaterialiseFacet(
        facet_id=fixture.facet_id,
        provenance_id=fixture.provenance_id,
        measurement_method=fixture.measurement_method,
        unit=fixture.unit,
        obs_count=obs_count,
        earliest_date=fixture.earliest_date
        if fixture.earliest_date is not None
        else (min(dates) if dates else None),
        latest_date=fixture.latest_date
        if fixture.latest_date is not None
        else (max(dates) if dates else None),
        scaling_factor=fixture.scaling_factor,
        observation_period=fixture.observation_period,
        dates=tuple(dates),
        values=tuple(value for _, value in fixture.points),
        dates_complete=len(dates) >= obs_count,
    )


def csv_header(role_names: Sequence[str]) -> str:
    return ",".join((*_CSV_PREFIX, *role_names, *_CSV_TRAILING)) + "\r\n"


_NOT_APPLICABLE = "NotApplicable"
"""`NotApplicable` maps missing dimensions to `None`; empty dimensions and `OBS_VALUE` stay `""`,
and empty scaling and facet cells map to `None`.
"""

_OPEN_ROLE_ENTITY = "dcid:OpenRoleAxisFixture/UnfilteredEntity"
"""An unbound but declared role needs a non-null entity, since `Frame.build` rejects null and
`NotApplicable` parses to null.
"""


def csv_row(
    *,
    stat_var: str,
    role_dcids: Sequence[str],
    fixture: ObsFacetFixture,
    date_str: str,
    value: float | None,
) -> str:
    fields = [
        "dataflow",
        "DC:DF_OBS(1.0.0)",
        "I",
        f"dcid:{stat_var}",
        *role_dcids,
        fixture.unit or _NOT_APPLICABLE,
        fixture.measurement_method or _NOT_APPLICABLE,
        fixture.observation_period or _NOT_APPLICABLE,
        fixture.provenance_id or _NOT_APPLICABLE,
        date_str,
        "" if value is None else str(value),
        fixture.scaling_factor or "",
        fixture.facet_id or "",
    ]
    return ",".join(fields) + "\r\n"


def build_materialise_double(
    pairs: Mapping[PairKey, Sequence[ObsFacetFixture]],
    *,
    base_url: str = MATERIALISE_BASE_URL,
    declared_roles: Mapping[str, Sequence[str]] | None = None,
    honour_periods: bool = False,
) -> tuple[FakeGraphReader, MaterialiseSdmxClient, list[httpx.Request]]:
    """Pair fixture-backed graph and SDMX clients for real materialise facet selection.

    A shared dcid must have one candidate set; use `build_materialise_double_union_candidates` for
    shared entities. `declared_roles` adds open-axis columns the SDMX header has even when
    unfiltered. A request binding only some of a pair's roles reads the rest open, as SDMX does.
    """
    facets_map: dict[tuple[str, str], list[MaterialiseFacet]] = {}
    csv_by_key: dict[tuple[str, frozenset[tuple[str, str]]], str] = {}
    for (stat_var, role_tuple), fixtures in pairs.items():
        candidate_facets = [facet_from_fixture(f) for f in fixtures]
        for _role, dcid in role_tuple:
            facets_map[(stat_var, dcid)] = candidate_facets
        role_names = [role for role, _ in role_tuple]
        role_dcids = [dcid for _, dcid in role_tuple]
        open_roles = [
            role for role in (declared_roles or {}).get(stat_var, ()) if role not in role_names
        ]
        body = csv_header([*role_names, *open_roles])
        for fixture in fixtures:
            for date_str, value in fixture.points:
                body += csv_row(
                    stat_var=stat_var,
                    role_dcids=[*role_dcids, *(_OPEN_ROLE_ENTITY for _ in open_roles)],
                    fixture=fixture,
                    date_str=date_str,
                    value=value,
                )
        csv_by_key[(stat_var, frozenset(role_tuple))] = body

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        params = request.url.params
        stat_var = params.get("c[variableMeasured]", "")
        role_tuple = tuple(
            (key[2:-1], params[key])
            for key in params
            if key.startswith("c[")
            and key not in ("c[variableMeasured]", "c[facetId]", "c[TIME_PERIOD]")
        )
        body = csv_by_key.get((stat_var, frozenset(role_tuple)))
        if body is None:
            body = _open_role_body(pairs, stat_var, role_tuple, declared_roles or {})
        periods = params.get("c[TIME_PERIOD]")
        if honour_periods and periods is not None and periods != "LATEST":
            body = _at_periods(body, frozenset(periods.split(",")))
        return httpx.Response(200, text=body, headers={"content-type": SDMX_CSV_CONTENT_TYPE})

    sdmx = MaterialiseSdmxClient(base_url=base_url, transport=httpx.MockTransport(handler))
    return FakeGraphReader(facets=facets_map), sdmx, requests


def _at_periods(body: str, periods: frozenset[str]) -> str:
    header, *rows = body.split("\r\n")
    at = header.split(",").index("TIME_PERIOD")
    kept = [row for row in rows if row and row.split(",")[at] in periods]
    return "\r\n".join([header, *kept, ""])


def _open_role_body(
    pairs: Mapping[PairKey, Sequence[ObsFacetFixture]],
    stat_var: str,
    bound: tuple[tuple[str, str], ...],
    declared_roles: Mapping[str, Sequence[str]],
) -> str:
    matching = {
        role_tuple: fixtures
        for (sv, role_tuple), fixtures in pairs.items()
        if sv == stat_var and set(bound) < set(role_tuple)
    }
    if not matching:
        return csv_header([role for role, _ in bound])
    roles = list(
        declared_roles.get(stat_var)
        or dict.fromkeys(role for role_tuple in matching for role, _dcid in role_tuple)
    )
    body = csv_header(roles)
    for role_tuple, fixtures in matching.items():
        by_role = dict(role_tuple)
        for fixture in fixtures:
            for date_str, value in fixture.points:
                body += csv_row(
                    stat_var=stat_var,
                    role_dcids=[by_role.get(role, _OPEN_ROLE_ENTITY) for role in roles],
                    fixture=fixture,
                    date_str=date_str,
                    value=value,
                )
    return body


def build_materialise_double_union_candidates(
    pairs: Mapping[PairKey, Sequence[ObsFacetFixture]],
    *,
    base_url: str = MATERIALISE_BASE_URL,
) -> tuple[FakeGraphReader, MaterialiseSdmxClient, list[httpx.Request]]:
    """A graph read returns every facet for an entity, so distinct pair facet ids let materialise
    rank each pair's facet by its counts across bound entities.
    """
    _ignored_graph, materialise_sdmx, requests = build_materialise_double(pairs, base_url=base_url)
    candidates_by_dcid: dict[tuple[str, str], list[MaterialiseFacet]] = {}
    for (stat_var, role_tuple), fixtures in pairs.items():
        facets = [facet_from_fixture(f) for f in fixtures]
        # A self-flow pair binds one dcid to two roles, so add its facets once per distinct dcid.
        for dcid in {dcid for _role, dcid in role_tuple}:
            candidates_by_dcid.setdefault((stat_var, dcid), []).extend(facets)
    return FakeGraphReader(facets=candidates_by_dcid), materialise_sdmx, requests


def _candidate_facets_by_dcid(
    pairs: Mapping[PairKey, Sequence[ObsFacetFixture]],
) -> dict[tuple[str, str], list[MaterialiseFacet]]:
    facets_map: dict[tuple[str, str], list[MaterialiseFacet]] = {}
    for (stat_var, role_tuple), fixtures in pairs.items():
        facets = [facet_from_fixture(f) for f in fixtures]
        for _role, dcid in role_tuple:
            facets_map[(stat_var, dcid)] = facets
    return facets_map


class _ProbeFailingGraphReader(FakeGraphReader):
    def __init__(self, *, message: str = "facet-probe boom", **kwargs) -> None:
        super().__init__(**kwargs)
        self._probe_failure_message = message

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[MaterialiseFacet]]]:
        self._count("observation_facets_batch_many")
        raise GraphInfraError(self._probe_failure_message)


def materialise_double_from_obs(
    obs: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    base_url: str = MATERIALISE_BASE_URL,
    fail_option_coverage_probe: bool = False,
) -> tuple[FakeGraphReader, MaterialiseSdmxClient]:
    pairs: dict[PairKey, list[ObsFacetFixture]] = {}
    for key, facet_dicts in obs.items():
        sv, entity = key.split("|", 1)
        fixtures = []
        for i, facet_dict in enumerate(facet_dicts):
            dates = facet_dict.get("dates")
            values = facet_dict.get("values")
            if dates is None:
                observations = facet_dict.get("observations", [])
                dates = [o["date"] for o in observations if "date" in o]
                values = [o.get("value") for o in observations if "date" in o]
            points = tuple((d, v) for d, v in zip(dates, values, strict=True) if v is not None)
            fixtures.append(
                ObsFacetFixture(
                    facet_id=facet_dict.get("facetId") or f"f{i}",
                    points=points,
                    provenance_id=facet_provenance(sv, facet_dict),
                    measurement_method=facet_dict.get("measurementMethod"),
                    unit=facet_dict.get("unit"),
                    scaling_factor=facet_dict.get("scalingFactor"),
                    obs_count=facet_dict.get("obsCount"),
                    earliest_date=facet_dict.get("earliestDate"),
                    latest_date=facet_dict.get("latestDate"),
                )
            )
        pairs[(sv, (("observationAbout", entity),))] = fixtures
    graph, sdmx, _requests = build_materialise_double(pairs, base_url=base_url)
    if fail_option_coverage_probe:
        return _ProbeFailingGraphReader(facets=_candidate_facets_by_dcid(pairs)), sdmx
    return graph, sdmx


def stub_preview_result(
    *,
    sv: str = "Count_Person",
    role_key: str = "observationAbout",
    entity: str = "country/IND",
    rows: tuple[tuple[str, float], ...] = (("2020", 5.0),),
    total_rows: int | None = None,
    provenance: str = "prov1",
) -> PreviewResult:
    frame = Frame.build(
        role_keys=(role_key,),
        rows=[
            {
                "stat_var": f"dcid:{sv}",
                role_key: entity,
                "time_period": date_str,
                "value": value,
                "unit": "USD",
                "measurementMethod": "Test",
                "provenance": provenance,
            }
            for date_str, value in rows
        ],
    )
    return PreviewResult(
        frame=frame,
        coverage=MaterialisePreviewCoverage(rows=len(rows), dimensions=(), window=None),
        total_rows=total_rows if total_rows is not None else len(rows),
        truncated=total_rows is not None and total_rows > len(rows),
        conversion_record=None,
        conversion_recipe_id=None,
        selections={
            "provenance": FacetSelection(
                axis="provenance",
                ref=provenance,
                basis="deployment_fallback",
                default_policy="dfo/facet-policy/most-observations",
                default_policy_version="1",
                selection_reason=None,
                dispatch_facet_id="f1",
            ),
        },
        warnings=(),
    )


CONVERSION_TABLES_BASE_YEAR = "2024"
CONVERSION_TABLES_REFRESHED = "2026-10-01"


def conversion_table_nodes() -> dict[str, dict]:
    table = {
        "label": "Conversion tables",
        "arcs": {
            "lastDataRefreshDate": {"nodes": [{"value": CONVERSION_TABLES_REFRESHED}]},
            "deflatorBaseYear": {"nodes": [{"value": CONVERSION_TABLES_BASE_YEAR}]},
        },
    }
    return dict.fromkeys(TABLE_PROVENANCES, table)


def graph_with_conversion_tables() -> FakeGraph:
    return FakeGraph(nodes={**_load_json("graph_nodes.json"), **conversion_table_nodes()})


FAKE_GRAPH = FakeGraph()
_FAKE_LLM = FakeLLM()
# Stops offline resolves loading dev-finance fixtures or calling live SDMX. A test that inspects
# call records needs a separate instance.
EMPTY_SDMX = FakeSdmxClient(observations={}, availability={})
_FAKE_SDMX = EMPTY_SDMX

# The timeout tests advance the 30-second request budget with the fake clock.
DEADLINE_TIMEOUT_S = 30.0


class FakeClock:
    def __init__(self, start: float) -> None:
        self.now = start
        self._waits: list[tuple[float, asyncio.Future[None]]] = []

    def __call__(self) -> float:
        return self.now

    def pass_by(self, seconds: float) -> None:
        self.now += seconds
        for until, due in self._waits:
            if until <= self.now and not due.done():
                due.set_result(None)

    async def wait(
        self, tasks: Collection[asyncio.Task], *, timeout: float
    ) -> tuple[set[asyncio.Task], set[asyncio.Task]]:
        due = asyncio.get_running_loop().create_future()
        self._waits.append((self.now + timeout, due))
        unfinished = set(tasks)
        while unfinished and not due.done():
            await asyncio.wait({*unfinished, due}, return_when=asyncio.FIRST_COMPLETED)
            unfinished = {task for task in unfinished if not task.done()}
        return set(tasks) - unfinished, unfinished


class _ClockedAsyncio:
    def __init__(self, clock: FakeClock) -> None:
        self.wait = clock.wait

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)


def frozen_monotonic_clock(monkeypatch) -> FakeClock:
    clock = FakeClock(time.monotonic())
    fake_time = SimpleNamespace(monotonic=clock)
    monkeypatch.setattr(envelope_mod, "time", fake_time)
    monkeypatch.setattr(deadline_mod, "time", fake_time)
    monkeypatch.setattr(fanout_mod, "time", fake_time)
    monkeypatch.setattr(fanout_mod, "asyncio", _ClockedAsyncio(clock))
    return clock


def run_pinned(coro):
    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        return asyncio.run(coro)


def ref_dcid(ref: GraphRef | None) -> str:
    assert ref is not None
    return ref.ref


def slot_value_dcid(slot: Slot) -> str:
    binding = slot.binding
    assert isinstance(binding, BindingValue)
    return ref_dcid(binding.value.ref)


def dimensions_of(coverage: Coverage) -> list[BreadthDim]:
    assert isinstance(coverage, (CoverageExact, CoverageBreadth))
    assert coverage.dimensions is not None
    return coverage.dimensions


def member_walk_reader(
    graph: FakeGraph | None = None, *, stat_vars: Sequence[str] | None = None
) -> FakeMintGraphReader:
    arcs = walk_arcs(FAKE_GRAPH if graph is None else graph)
    if stat_vars is not None:
        arcs = {sv: arcs[sv] for sv in stat_vars}
    return FakeMintGraphReader(arcs=arcs)


def walk_arcs(graph: FakeGraph) -> dict[str, dict[str, tuple[str, ...]]]:
    return {
        dcid: node_arcs
        for dcid, node_arcs in graph.member_arcs().items()
        if not _stale_recording(node_arcs)
    }


def _stale_recording(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    """Whether a recorded node states two values on a five-tuple arc, which the live graph never
    does: `Count_BirthEvent_LiveBirth` was recorded with populationType `Person` beside
    `BirthEvent`.
    """
    return any(
        len(arcs.get(prop, ())) > 1 for prop in ("populationType", "measuredProperty", "statType")
    )


_MEMBER_ARCS_OVERLAYS = itertools.count()


class MemberArcsOverlay:
    """`inner` with the StatVar arcs of `arcs` beneath it.

    It serves a different graph from `inner`, so its generation stamp adds a token and its source
    key is unique: a cache keyed on `inner`'s would serve `inner`'s reads to its callers. The stamp
    still reads `inner`'s, so a recorded request tape sees that read.
    """

    def __init__(self, inner: GraphReader, arcs: Mapping[str, Mapping[str, tuple[str, ...]]]):
        self._inner = inner
        self._arcs = arcs
        self._id = next(_MEMBER_ARCS_OVERLAYS)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def generation_stamp(self) -> GenerationStamp:
        stamp = self._inner.generation_stamp()
        token = f"{stamp.token or 'unknown'}+member-arcs-overlay-{self._id}"
        return replace(stamp, token=token)

    def source_key(self) -> str:
        return f"member-arcs-overlay-{self._id}"

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        inner = self._inner.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )
        matches = list(
            dict.fromkeys(
                [
                    *inner.dcids,
                    *(
                        subject
                        for subject, node in self._arcs.items()
                        if dcid in node.get(property, ())
                        and all(
                            value in node.get(key, ()) for key, value in (filters or {}).items()
                        )
                    ),
                ]
            )
        )
        return SubjectPage(
            dcids=tuple(matches[:max_results]),
            truncated=inner.truncated or len(matches) > max_results,
        )

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        found = self._inner.node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )
        result: dict[str, dict[str, tuple[str, ...]] | None] = {}
        for dcid in dcids:
            inner, below = found.get(dcid), self._arcs.get(dcid)
            if below is None:
                result[dcid] = inner
                continue
            result[dcid] = {
                prop: (inner or {}).get(prop) or below.get(prop, ()) for prop in properties
            }
        return result


def with_member_arcs(reader: GraphReader | None, graph: FakeGraph) -> GraphReader:
    if reader is None:
        return member_walk_reader(graph)
    arcs = {
        dcid: node_arcs
        for dcid, node_arcs in walk_arcs(graph).items()
        if "StatisticalVariable" in node_arcs.get("typeOf", ())
    }
    return cast(GraphReader, MemberArcsOverlay(reader, arcs))


def walk_options(graph: EngineGraphClient, options: EngineOptions | None = None) -> EngineOptions:
    options = options if options is not None else EngineOptions()
    if options.materialise_graph is not None or not isinstance(graph, FakeGraph):
        return options
    return dataclasses.replace(options, materialise_graph=member_walk_reader(graph))


@contextmanager
def resolve_log_lines() -> Iterator[list[dict]]:
    # A handler on the module's logger, since the `search` logger may stop propagation.
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append
    core_logger = logging.getLogger("search.engine.core")
    core_logger.addHandler(handler)
    previous_level = core_logger.level
    core_logger.setLevel(logging.INFO)
    lines: list[dict] = []
    try:
        yield lines
    finally:
        core_logger.removeHandler(handler)
        core_logger.setLevel(previous_level)
        lines.extend(
            json.loads(r.getMessage().removeprefix("resolve "))
            for r in records
            if r.getMessage().startswith("resolve {")
        )


def make_request(query: str) -> ResolveRequest:
    return ResolveRequest(input=RawTextInput(query=query))


def offline_resolve(
    request: ResolveRequest | DescribeRequest,
    *,
    identity_version: IdentityVersion = "spec1",
    graph: EngineGraphClient | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    pac: bool | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    binder: Binder | None = None,
    record: ResolveRecord | None = None,
) -> ResolveResponse:
    graph = FAKE_GRAPH if graph is None else graph
    with _offline(pac):
        return asyncio.run(
            resolve_async(
                request,
                identity_version=identity_version,
                graph=graph,
                llm=_FAKE_LLM if llm is None else llm,
                sdmx=_FAKE_SDMX if sdmx is None else sdmx,
                materialise_graph=_materialise_graph(request, graph, materialise_graph),
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                binder=binder,
                record=record,
            )
        )


def offline_events(
    request: ResolveRequest | DescribeRequest,
    *,
    identity_version: IdentityVersion = "spec1",
    graph: EngineGraphClient | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    response_cache: ResponseCache | None = None,
    close_after: str | None = None,
    binder: Binder | None = None,
    record: ResolveRecord | None = None,
) -> list[Event]:
    graph = FAKE_GRAPH if graph is None else graph

    async def collect() -> list[Event]:
        events: list[Event] = []
        stream = resolve_events(
            request,
            identity_version=identity_version,
            graph=graph,
            llm=_FAKE_LLM if llm is None else llm,
            sdmx=_FAKE_SDMX if sdmx is None else sdmx,
            materialise_graph=_materialise_graph(request, graph, materialise_graph),
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            response_cache=response_cache,
            binder=binder,
            record=record,
        )
        async with aclosing(stream):
            async for event in stream:
                events.append(event)
                if event.kind == close_after:
                    break
        return events

    with _offline(None):
        return asyncio.run(collect())


def _materialise_graph(
    request: ResolveRequest | DescribeRequest,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
) -> GraphReader | None:
    if (
        materialise_graph is None
        and request.input.kind == "dataset_resubmit"
        and isinstance(graph, FakeGraph)
    ):
        return member_walk_reader(graph)
    return materialise_graph


@contextmanager
def _offline(pac: bool | None) -> Iterator[None]:
    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        if pac is None:
            yield
            return
        base = config.settings().model_dump(exclude={"capability_version_override", "jev_api_key"})
        overridden = config.SearchSettings.model_validate({**base, "seam_default": pac})
        with patch.object(config, "SETTINGS", overridden):
            yield


def lead_selected(candidates, facet_id: str) -> dict[str, tuple[str, ...]]:
    return dict.fromkeys(candidates[facet_id].by_sv, (facet_id,))
