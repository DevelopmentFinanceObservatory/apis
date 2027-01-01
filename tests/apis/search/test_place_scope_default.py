"""Test the default country scope for standard queries without a named place.

`resolve_variable` runs with a fixed shape election so these cases cover scope
selection and data checks, not shape ranking.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import threading
import time
from collections.abc import Collection, Coroutine
from concurrent.futures import wait
from contextlib import nullcontext
from typing import Any

import pytest

import search.engine.region.candidate_collapse as candidate_collapse
from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import (
    MEMBERSHIP_UNVERIFIED,
    NO_MEMBER_ASSERTS_BOUND_PROPERTIES,
    NO_MEMBER_HAS_DATA_AT_PLACE,
    PLACE_SCOPE_DEFAULTED,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
    ResubmitIdentityEntry,
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.response import DefinitePart, ResolveResponse
from dfo_apis.search.models.spec.coverage import CoverageExact
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.parts.assumptions import assumptions_for
from dfo_apis.search.render.plan import render_sentence_plan
from dfo_apis.search.render.tokens import sentence_from_plan
from dfo_apis.search.retrieval.units.departures import spec_departure_facts
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.v2.answer.projection import project
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.datacommons.sdmx.errors import SdmxHttpError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.reads import default_presence, place_scope
from dfo_data_tools.materialise.reads.place_scope import SeriesList, use_passed_caps
from search.engine.core import ResolveRecord
from search.engine.enrichment import _stream_slot_options
from search.engine.events import ResponseEvent, SlotOptionsEvent
from search.engine.region.pipeline import (
    resolve_variable,
)
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.result import (
    RegionResult,
    stating_lost_reads,
)
from search.engine.region.state import EngineOptions
from search.engine.response_cache_memo import PartMemo
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    materialise_double_from_obs,
    member_walk_reader,
    offline_events,
    with_member_arcs,
)
from tests.apis.search.support._reading import ReadingLLM, target
from tests.apis.search.support._replies import NO_RATING
from tests.apis.v2.answer.conftest import CONTEXT
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.data_tools.materialise._scope_availability import ScopeAvailability
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


SV = "TEST/PlaceScopeDefault_Population"
DETECT_QUERY = "test place scope population"
EARTH_CHILDREN = {
    "Earth": {"Country": ["country/A1", "country/A2", "country/A3"]},
}
_NODES: dict = {
    SV: {
        "label": "Test Population",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Test place scope population"}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
}
_DETECT: dict = {DETECT_QUERY: {"svs": [SV]}}


class FixedBindLLM:
    """Elects the sole candidate shape with no constraint bindings, unconditionally."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=None), None


class OpenSlotsBindLLM:
    """Elects the sole candidate shape and drafts each slot of `properties` unbound, as a
    reply that names no value of them does."""

    def __init__(self, *properties: str) -> None:
        self.properties = properties

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        drafts = [
            SlotBindingDraft(axis="how", property_dcid=prop, kind="unbound")
            for prop in self.properties
        ]
        return elected_reply(0, bindings=drafts, also_plausible=None), None


class _CountingFakeGraph(FakeGraph):
    """Count presence and observation probes, including requested entity IDs, and record the
    default scope's availability reads (`availability_reads`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.presence_calls = 0
        self.probe_calls = 0
        self.presence_entity_dcids: list[list[str]] = []

    def entities_with_data_by_variable(self, variable_dcids, entity_dcids, *, deadline=None):
        self.presence_calls += 1
        self.presence_entity_dcids.append(list(entity_dcids))
        return super().entities_with_data_by_variable(
            variable_dcids, entity_dcids, deadline=deadline
        )

    @functools.cached_property
    def scope_availability(self) -> ScopeAvailability:
        return super().scope_availability

    @property
    def availability_reads(self) -> list[tuple[str, ...]]:
        return self.scope_availability.reads

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs):
        self.probe_calls += 1
        return super().observation_facets_batch(stat_vars, entities, needs_dates=needs_dates)


class _RaiseOnChildPlacesBatch(FakeGraph):
    """Simulate an Earth enumeration failure after shape binding."""

    def child_places_batch(
        self,
        parent_dcids,
        child_type,
        *,
        deadline: float | None = None,
    ):
        raise GraphInfraError("simulated Earth-enumeration transport failure")


# The graph names a provenance on every facet it serves; `select_facet` refuses one without.
OBS_PROVENANCE = "dc/base/WorldDevelopmentIndicators"


def _resolve(
    *,
    graph: FakeGraph,
    resolver=None,
    llm=None,
    sdmx: FakeSdmxClient | None = None,
    materialise_graph=None,
    materialise_sdmx=None,
    include_observations: bool = False,
    include_option_coverage: bool = False,
    stream_slot_options: bool = False,
    date_request: DateRequest | None = None,
    deadline: float | None = None,
) -> Coroutine[Any, Any, RegionResult]:
    return resolve_variable(
        DETECT_QUERY,
        identity_version="spec1",
        entities=[],
        date_request=date_request,
        detect_query=DETECT_QUERY,
        role_query=DETECT_QUERY,
        pac=True,
        graph=graph,
        resolver=resolver if resolver is not None else make_resolver(graph),
        llm=llm if llm is not None else FixedBindLLM(),
        base_timing={},
        sdmx=sdmx
        if sdmx is not None
        else FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=EngineOptions(
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            include_observations=include_observations,
            include_option_coverage=include_option_coverage,
            stream_slot_options=stream_slot_options,
            deadline=deadline,
        ),
    )


def run(**kwargs) -> RegionResult:
    return asyncio.run(_resolve(**kwargs))


def make_graph(*, obs: dict, children: dict | None = None, cls=FakeGraph) -> FakeGraph:
    return cls(
        nodes=_NODES,
        detect=_DETECT,
        resolve={},
        obs=obs,
        children=children if children is not None else EARTH_CHILDREN,
    )


# ---------------------------------------------------------------------------
# (a) single shape, real data -> definite, CoverageExact, place_scope_defaulted
# ---------------------------------------------------------------------------


def test_single_shape_with_data_is_definite_with_real_country_count():
    """Two of three countries have data; coverage counts only those two."""
    obs = {
        f"{SV}|country/A1": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
        f"{SV}|country/A2": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
    }
    graph = make_graph(obs=obs)
    result = run(graph=graph)

    assert result.status == "definite", f"expected definite, got {result.status!r}"
    spec = result.specs[0]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.has_data is True
    assert spec.resolved.coverage.dimensions is not None
    places_dim = next(d for d in spec.resolved.coverage.dimensions if d.label == "places")
    assert places_dim.count == 2  # A1 + A2 only; A3 never carried data

    defaulted = [w for w in result.warnings if w.code == PLACE_SCOPE_DEFAULTED]
    assert len(defaulted) == 1
    assert defaulted[0].message == _EVERY_PLACE_MESSAGE


# ---------------------------------------------------------------------------
# (i) no country carries data, but Earth itself does -> worldwide fallback
# ---------------------------------------------------------------------------


def test_earth_only_data_resolves_worldwide_via_per_pair_series():
    """Earth-only data resolves as a worldwide total through the per-pair path.

    Coverage has no place-count dimension, and the scope takes one availability read and no
    presence read."""
    obs = {
        f"{SV}|Earth": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": "dc/base/Src",
                "observations": [{"date": "2020", "value": 42.0}],
            }
        ],
    }
    graph = _CountingFakeGraph(
        nodes=_NODES, detect=_DETECT, resolve={}, obs=obs, children=EARTH_CHILDREN
    )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    sdmx = FakeSdmxClient(
        observations={}, availability={}, scope_availability=graph.scope_availability
    )
    result = run(
        graph=graph,
        sdmx=sdmx,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        include_observations=True,
    )

    assert result.status == "definite", f"expected definite, got {result.status!r}"
    spec = result.specs[0]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.has_data is True
    assert spec.resolved.coverage.dimensions is not None
    assert all(d.label not in {"countries", "places"} for d in spec.resolved.coverage.dimensions)

    assert (graph.availability_reads, graph.presence_calls) == ([(SV,)], 0)

    assert sdmx.subject_observations_calls == []
    assert spec.resolved.observations is not None
    assert len(spec.resolved.observations.series) == 1
    assert spec.resolved.observations.series[0].points

    defaulted = [w for w in result.warnings if w.code == PLACE_SCOPE_DEFAULTED]
    assert len(defaulted) == 1
    assert defaulted[0].message == (
        "no place was named; the answer was resolved as a worldwide total."
    )

    plan = render_sentence_plan(spec)
    assert "worldwide" in sentence_from_plan(plan)


# ---------------------------------------------------------------------------
# (ii) both Earth and countries carry data -> every place, Earth included
# ---------------------------------------------------------------------------


def test_earth_data_alongside_country_data_scopes_every_place_with_earth():
    """Availability lists both countries and Earth, so the scope is every place, Earth last,
    from one availability read and no presence read."""
    obs = {
        f"{SV}|country/A1": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
        f"{SV}|country/A2": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
        f"{SV}|Earth": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 5,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
    }
    graph = _CountingFakeGraph(
        nodes=_NODES, detect=_DETECT, resolve={}, obs=obs, children=EARTH_CHILDREN
    )
    result = run(graph=graph)

    assert result.status == "definite", f"expected definite, got {result.status!r}"
    spec = result.specs[0]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    places_dim = next(d for d in spec.resolved.coverage.dimensions if d.label == "places")
    assert places_dim.count == 3
    assert spec.resolved.scope is not None
    assert [m.ref for m in spec.resolved.scope.members] == ["country/A1", "country/A2", "Earth"]

    assert (graph.availability_reads, graph.presence_calls) == ([(SV,)], 0)

    defaulted = [w for w in result.warnings if w.code == PLACE_SCOPE_DEFAULTED]
    assert len(defaulted) == 1
    assert defaulted[0].message == _EVERY_PLACE_MESSAGE


# ---------------------------------------------------------------------------
# (b) multiple shapes -> candidates, each with real (probe-derived) has_data
# ---------------------------------------------------------------------------


class _CandidatesBindLLM:
    """Elect the first shape and mark the second as plausible."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=[1]), None


_SV_A = "TEST/PlaceScopeDefault_Population"
_SV_B = "TEST/PlaceScopeDefault_Household"
_CANDIDATES_NODES: dict = {
    _SV_A: _NODES[SV],
    # A genuinely distinct five-tuple (populationType differs) so this groups
    # into a SECOND ShapeDraft, not the same shape as _SV_A. Its label holds every word of
    # _SV_A's, so the query picks neither and the nomination is a rival (status rule 2(b)).
    _SV_B: {
        "label": "Test Household Population",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Test place scope household population"}]},
            "populationType": {"nodes": [{"dcid": "Household"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
}
_CANDIDATES_DETECT: dict = {DETECT_QUERY: {"svs": [_SV_A, _SV_B], "cosine_scores": [0.9, 0.85]}}


def test_multiple_shapes_yield_candidates_with_probe_derived_has_data():
    """Each candidate's `has_data` comes from its own observation probe.

    SV_A has data at A1; SV_B has none. Each StatVar's availability is read once, and no
    presence read runs.
    """
    obs = {
        f"{_SV_A}|country/A1": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
        # SV_B carries no observations anywhere in the default scope.
    }
    graph = _CountingFakeGraph(
        nodes=_CANDIDATES_NODES,
        detect=_CANDIDATES_DETECT,
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    result = run(graph=graph, llm=_CandidatesBindLLM())

    assert result.status == "definite", (
        f"SV_B has no data anywhere in the scope, so it never survives "
        f"_materialise_alt_shapes' own has_data filter; got {result.status!r}"
    )
    assert sorted(graph.availability_reads) == sorted([(_SV_A,), (_SV_B,)])
    assert graph.presence_calls == 0
    spec = result.specs[0]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.has_data is True
    assert any(sv.ref.ref == _SV_A for sv in spec.resolved.members)


def test_multiple_shapes_both_with_real_data_yield_two_real_candidates():
    """Both shapes carry real data at distinct default-scope countries: both
    survive as candidates, each with its own real CoverageExact, and each StatVar's
    availability is read once."""
    obs = {
        f"{_SV_A}|country/A1": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
        f"{_SV_B}|country/A2": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
    }
    graph = _CountingFakeGraph(
        nodes=_CANDIDATES_NODES,
        detect=_CANDIDATES_DETECT,
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    result = run(graph=graph, llm=_CandidatesBindLLM())

    assert result.status == "candidates", f"expected candidates, got {result.status!r}"
    assert len(result.specs) == 2
    assert sorted(graph.availability_reads) == sorted([(_SV_A,), (_SV_B,)])
    assert graph.presence_calls == 0
    for spec in result.specs:
        assert isinstance(spec.resolved.coverage, CoverageExact)
        assert spec.resolved.coverage.has_data is True


# ---------------------------------------------------------------------------
# (c) no country in the default scope has data -> no_observations
# ---------------------------------------------------------------------------


def test_no_country_has_data_reports_no_observations_flagged_match():
    """No place named, a confirmed shape, but no Earth-listed country carries
    data for it: honest no_data (genuine data gap), never a fabricated
    definite from SV existence."""
    graph = make_graph(obs={})
    result = run(graph=graph)

    assert result.status == "no_data"
    assert result.no_data_reason == "no_observations"
    assert result.flagged_match is not None and len(result.flagged_match) == 1
    assert result.gate == NO_MEMBER_HAS_DATA_AT_PLACE
    assert any(w.code == PLACE_SCOPE_DEFAULTED for w in result.warnings)


# ---------------------------------------------------------------------------
# (d) no member asserts the bound property -> no_matching_slice, zero probes
# ---------------------------------------------------------------------------

_BOUND_SV = "TEST/PlaceScopeDefault_BareIncidence"
_BOUND_DETECT_QUERY = "test place scope bare incidence"
_BOUND_NODES: dict = {
    _BOUND_SV: {
        "label": "Test Bare Incidence",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Test place scope bare incidence"}]},
            "populationType": {"nodes": [{"dcid": "TestIncidenceEvent"}]},
            "measuredProperty": {"nodes": [{"dcid": "testIncidence"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            # A bare aggregate: silent on testSex entirely (no
            # constraintProperties entry for it), so it cannot back a
            # testSex=Female claim -- fully_bound_members asks only whether
            # the property is ASSERTED at all, and this member asserts
            # nothing on that axis.
            "constraintProperties": {"nodes": []},
        },
    },
}
_BOUND_DETECT: dict = {_BOUND_DETECT_QUERY: {"svs": [_BOUND_SV]}}
_BOUND_FEMALE_SV = "TEST/PlaceScopeDefault_FemaleIncidence"
_BOUND_OLD_SV = "TEST/PlaceScopeDefault_OldIncidence"


def _bound_family_catalogue() -> FakeCatalogue:
    """Holds the bare aggregate and two unrecalled siblings, one asserting `testSex=Female`
    and one `testAge=Old`, so the shape recall builds from the aggregate has a `testSex` and
    a `testAge` slot and its family no member asserting both (`derive.held_family`)."""

    def target(dcid: str, *types: str) -> dict:
        return {"nodes": [{"dcid": dcid, "name": dcid, "types": list(types)}]}

    def arcs(name: str, *, asserts: tuple[str, str, str] | None = None) -> dict:
        constraint = {}
        if asserts is not None:
            prop, value, value_type = asserts
            constraint = {
                "constraintProperties": target(prop, "Property"),
                prop: target(value, value_type),
            }
        return {
            "typeOf": target("StatisticalVariable", "Class"),
            "name": {"nodes": [{"value": name}]},
            "populationType": target("TestIncidenceEvent", "Class"),
            "measuredProperty": target("testIncidence", "Property"),
            "statType": target("measuredValue", "Property"),
            "constraintProperties": {"nodes": []},
            **constraint,
        }

    return FakeCatalogue(
        arcs=build_arc_tables(
            dfo={},
            base={
                _BOUND_SV: arcs("Test place scope bare incidence"),
                _BOUND_FEMALE_SV: arcs(
                    "Test Female Incidence", asserts=("testSex", "Female", "TestSexEnum")
                ),
                _BOUND_OLD_SV: arcs(
                    "Test Old Incidence", asserts=("testAge", "Old", "TestAgeEnum")
                ),
            },
            schema={},
        )
    )


class _BindFemaleLLM:
    """Bind `testSex=Female`, which the bare aggregate does not assert."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft

        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="what",
                    property_dcid="testSex",
                    kind="value",
                    value_dcids=["Female"],
                ),
            ],
            also_plausible=None,
        ), None


class _BindFemaleOldLLM:
    """Bind `testSex=Female` and `testAge=Old`, which no member of the family asserts
    together."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft

        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="what", property_dcid="testSex", kind="value", value_dcids=["Female"]
                ),
                SlotBindingDraft(
                    axis="what", property_dcid="testAge", kind="value", value_dcids=["Old"]
                ),
            ],
            also_plausible=None,
        ), None


def test_no_member_asserts_bound_property_reports_no_matching_slice_zero_probes(
    bind_catalogue,
):
    """The `testSex` and `testAge` bindings, slots of the shape's family that no member
    asserts together, reject every member before any probe: the recalled aggregate asserts
    neither, and each sibling asserts one."""
    bind_catalogue(_bound_family_catalogue())
    obs = {
        f"{_BOUND_SV}|country/A1": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
    }
    graph = _CountingFakeGraph(
        nodes=_BOUND_NODES,
        detect=_BOUND_DETECT,
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    result = asyncio.run(
        resolve_variable(
            _BOUND_DETECT_QUERY,
            identity_version="spec1",
            entities=[],
            date_request=None,
            detect_query=_BOUND_DETECT_QUERY,
            role_query=_BOUND_DETECT_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindFemaleOldLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "no_data"
    assert result.no_data_reason == "no_matching_slice"
    assert result.flagged_match is not None and len(result.flagged_match) == 1
    assert result.gate == NO_MEMBER_ASSERTS_BOUND_PROPERTIES
    assert graph.probe_calls == 0  # the eligibility check short-circuits before any probe
    assert any(w.code == PLACE_SCOPE_DEFAULTED for w in result.warnings)


def test_a_value_bound_on_an_aggregate_without_its_slot_is_disclosed():
    """Recall builds only the bare aggregate, which has no `testSex` slot, and the bind
    model binds `testSex=Female` on it, which no word of the question names. The stray
    value is dropped and the aggregate answers, departing `measure_not_applied` under
    Female."""
    obs = {
        f"{_BOUND_SV}|country/A1": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": OBS_PROVENANCE,
            }
        ],
    }
    graph = _CountingFakeGraph(
        nodes=_BOUND_NODES, detect=_BOUND_DETECT, resolve={}, obs=obs, children=EARTH_CHILDREN
    )
    result = asyncio.run(
        resolve_variable(
            _BOUND_DETECT_QUERY,
            identity_version="spec1",
            entities=[],
            date_request=None,
            detect_query=_BOUND_DETECT_QUERY,
            role_query=_BOUND_DETECT_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindFemaleLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "definite"
    (spec,) = result.specs
    assert [m.ref.ref for m in spec.resolved.members] == [_BOUND_SV]
    assert [fact.asked for fact in result.departure_facts.values()] == ["Female"]


# ---------------------------------------------------------------------------
# (e) enumeration/presence failure fails closed
# ---------------------------------------------------------------------------


def test_scope_enumeration_failure_propagates_as_graph_infra_error():
    """An enumeration failure propagates instead of using StatVar existence as data."""
    graph = make_graph(obs={}, cls=_RaiseOnChildPlacesBatch)

    with pytest.raises(GraphInfraError):
        run(graph=graph)


def _dated_facet(facet_id: str, provenance: str, years: range) -> dict:
    return {
        "facetId": facet_id,
        "provenanceId": provenance,
        "unit": "USD",
        "earliestDate": str(years[0]),
        "latestDate": str(years[-1]),
        "obsCount": len(years),
        "dates": [str(y) for y in years],
        "values": [1.0] * len(years),
    }


@pytest.mark.parametrize(
    ("obs", "date_request"),
    [
        (
            {
                f"{SV}|country/A1": [_dated_facet("fW", OBS_PROVENANCE, range(2010, 2020))],
                f"{SV}|country/A2": [_dated_facet("fW", OBS_PROVENANCE, range(2015, 2025))],
            },
            DateRequest(window=TimeWindow(start_year=2021, end_year=None), latest=False),
        ),
        (
            {
                f"{SV}|country/A1": [_dated_facet("fI", "dc/base/IMF_WEO", range(2010, 2015))],
                f"{SV}|country/A2": [_dated_facet("fW", OBS_PROVENANCE, range(2010, 2025))],
            },
            None,
        ),
    ],
    ids=["since_2021", "dateless_two_sources"],
)
def test_the_scope_lists_the_places_its_plan_serves(obs: dict, date_request) -> None:
    """A1's data ends in 2019 ("since 2021"), or lies on another source than the facet the
    scope read elects (dateless): either way the plan serves A2 alone, and the scope lists
    A2 alone, the place coverage counts."""
    result = run(graph=make_graph(obs=obs), date_request=date_request)

    assert result.status == "definite", result
    spec = result.specs[0]
    assert spec.resolved.scope is not None
    assert [m.ref for m in spec.resolved.scope.members] == ["country/A2"]
    places = next(d for d in spec.resolved.coverage.dimensions if d.label == "places")
    assert places.count == 1


_SINCE_2016 = DateRequest(window=TimeWindow(start_year=2016, end_year=None), latest=False)


@pytest.mark.parametrize(
    ("obs", "sentence_years"),
    [
        (
            {
                f"{SV}|country/A1": [_dated_facet("fW", OBS_PROVENANCE, range(2010, 2020))],
                f"{SV}|country/A2": [
                    _dated_facet("fW", OBS_PROVENANCE, range(2010, 2016)),
                    _dated_facet("fU", "dc/base/UN", range(2016, 2023)),
                ],
                f"{SV}|country/A3": [_dated_facet("fU", "dc/base/UN", range(2018, 2023))],
            },
            "2016 to 2022",
        ),
        (
            {
                f"{SV}|country/A1": [_dated_facet("fW", OBS_PROVENANCE, range(2010, 2023))],
                f"{SV}|country/A2": [
                    _dated_facet("fW", OBS_PROVENANCE, range(2010, 2013)),
                    _dated_facet("fU", "dc/base/UN", range(2016, 2018)),
                ],
                f"{SV}|country/A3": [
                    _dated_facet("fW", OBS_PROVENANCE, range(2010, 2013)),
                    _dated_facet("fU", "dc/base/UN", range(2016, 2018)),
                ],
            },
            "2016 to 2017",
        ),
    ],
    ids=["more_points_inside", "fewer_points_inside"],
)
def test_a_range_elects_the_facet_covering_the_most_places_inside_it(
    obs: dict, sentence_years: str
) -> None:
    """Over every year `fW` covers more places than `fU`, but since 2016 it holds a point at
    A1 alone, while `fU` holds one at A2 and A3: the plan elects `fU`, and the scope,
    coverage and sentence state its two places. It does so whether `fU` holds more points
    inside the years than `fW` or fewer: places lead the election."""
    result = run(graph=make_graph(obs=obs), date_request=_SINCE_2016)

    assert result.status == "definite", result
    spec = result.specs[0]
    assert spec.resolved.scope is not None
    assert [m.ref for m in spec.resolved.scope.members] == ["country/A2", "country/A3"]
    coverage = spec.resolved.coverage
    assert isinstance(coverage, CoverageExact)
    assert {d.label: d.count for d in coverage.dimensions or []}["places"] == 2
    assert f", {sentence_years}" in sentence_from_plan(render_sentence_plan(spec))


def test_a_clipped_scope_window_notes_where_the_served_series_starts() -> None:
    """Inside 2015 to 2020 `fW` and `fU` each hold a point at two places, and `fU`'s span
    covers five of the years against `fW`'s two, so the plan serves `fU` from 2016. `fW`
    publishes 2015 at A1 and A2, so the sentence and its `year_unavailable` departure state
    where the served series runs."""
    obs = {
        f"{SV}|country/A1": [_dated_facet("fW", OBS_PROVENANCE, range(2010, 2017))],
        f"{SV}|country/A2": [
            _dated_facet("fW", OBS_PROVENANCE, range(2010, 2016)),
            _dated_facet("fU", "dc/base/UN", range(2016, 2023)),
        ],
        f"{SV}|country/A3": [_dated_facet("fU", "dc/base/UN", range(2018, 2023))],
    }
    window = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)

    result = run(graph=make_graph(obs=obs), date_request=window)

    assert result.status == "definite", result
    spec = result.specs[0]
    assert spec.resolved.scope is not None
    assert [m.ref for m in spec.resolved.scope.members] == ["country/A2", "country/A3"]
    heading = sentence_from_plan([t for t in render_sentence_plan(spec) if t.segment == "heading"])
    assert heading.endswith(", 2016 to 2020."), heading
    assert [
        fact.shown
        for fact in spec_departure_facts(spec, operations=())
        if fact.code == "year_unavailable"
    ] == ["2016 to 2020"]


# ---------------------------------------------------------------------------
# nearest-real relaxations of a placeless shape probe their own default scope
# ---------------------------------------------------------------------------

_RELAX_BOTH = "TEST/PlaceScopeDefault_FemaleAdult"
_RELAX_SEX = "TEST/PlaceScopeDefault_MaleAdult"
_RELAX_AGE = "TEST/PlaceScopeDefault_FemaleSenior"


def _relax_sv(label: str, sex: str, age: str) -> dict:
    return {
        "label": label,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": label}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            "constraintProperties": {"nodes": [{"dcid": "gender"}, {"dcid": "age"}]},
            "gender": {"nodes": [{"dcid": sex}]},
            "age": {"nodes": [{"dcid": age}]},
        },
    }


class _BindFemaleAdultLLM:
    """Bind `gender=Female` and `age=Years15Onwards`."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="what", property_dcid="gender", kind="value", value_dcids=["Female"]
                ),
                SlotBindingDraft(
                    axis="what", property_dcid="age", kind="value", value_dcids=["Years15Onwards"]
                ),
            ],
            also_plausible=None,
        ), None


@pytest.mark.parametrize("fell_back", [False, True])
def test_a_placeless_relaxation_is_suggested_over_the_default_scope_of_its_own_members(
    monkeypatch, fell_back: bool
) -> None:
    """The bound female adult count has data nowhere, so the shape in play's default scope
    is empty. Dropping the gender binding admits the male adult count, which has data
    worldwide alone; dropping the age binding admits the female senior count, held in one
    country. Each relaxation is probed over the default scope of the members it admits, as
    a resubmit of it is, so both are suggested: the first as a worldwide total. One whose
    place check fell back states no rows."""
    if fell_back:
        _fall_back(monkeypatch, _RELAX_AGE)
    graph = FakeGraph(
        nodes={
            _RELAX_BOTH: _relax_sv(
                "Test place scope population: female adults", "Female", "Years15Onwards"
            ),
            _RELAX_SEX: _relax_sv(
                "Test place scope population: male adults", "Male", "Years15Onwards"
            ),
            _RELAX_AGE: _relax_sv(
                "Test place scope population: female seniors", "Female", "Years65Onwards"
            ),
            "Female": {"label": "Female"},
            "Male": {"label": "Male"},
            "Years15Onwards": {"label": "15 years or over"},
            "Years65Onwards": {"label": "65 years or over"},
        },
        detect={DETECT_QUERY: {"svs": [_RELAX_BOTH, _RELAX_SEX, _RELAX_AGE]}},
        resolve={},
        obs={
            f"{_RELAX_SEX}|Earth": [_dated_facet("fW", OBS_PROVENANCE, range(2015, 2023))],
            f"{_RELAX_AGE}|country/A1": [_dated_facet("fW", OBS_PROVENANCE, range(2015, 2023))],
        },
        children=EARTH_CHILDREN,
    )
    result = run(graph=graph, llm=_BindFemaleAdultLLM())

    assert result.status == "no_data", result
    assert result.no_data_reason == "no_observations"
    suggested = {
        s.relaxation.property_dcid: (
            [sv.ref.ref for sv in s.resolved.members],
            _coverage(s),
        )
        for s in result.nearest_real or ()
    }
    assert suggested == {
        "gender": ([_RELAX_SEX], ("exact", "worldwide", "observations", "variables")),
        "age": (
            [_RELAX_AGE],
            ("bare",) if fell_back else ("exact", "sources", "observations", "variables"),
        ),
    }
    rows = {
        s.relaxation.property_dcid: (s.resolved.download.rows, s.resolved.download.rows_exact)
        for s in result.nearest_real or ()
        if s.resolved.download is not None
    }
    assert rows == {"gender": (8, True), "age": (None, False) if fell_back else (8, True)}


def _coverage(spec) -> tuple[str, ...]:
    """The kind of `spec`'s coverage, then the label of each dimension it counts."""
    coverage = spec.resolved.coverage
    return (coverage.kind, *(dim.label for dim in getattr(coverage, "dimensions", None) or ()))


def _fall_back(monkeypatch, *stat_vars: str) -> None:
    """The default scope of each of `stat_vars` is a fallback of this request alone."""
    read = default_presence.read_default_presence

    def presence(**kwargs):
        return dataclasses.replace(read(**kwargs), unsettled=frozenset(stat_vars))

    monkeypatch.setattr(default_presence, "read_default_presence", presence)


def scope_sdmx(graph: FakeGraph) -> FakeSdmxClient:
    """The SDMX client of a place-less run. Its availability names the places `graph` holds
    data at, so the default scope is every place the graph's observations name."""
    return FakeSdmxClient(
        observations={}, availability={}, scope_availability=graph.scope_availability
    )


_EVERY_PLACE_MESSAGE = (
    "no place was named; the answer covers every place with data, at every level."
)
_WORLDWIDE_MESSAGE = "no place was named; the answer was resolved as a worldwide total."
_CITY = "wikidataId/Q3870"


def _scope_messages(result: RegionResult) -> dict[str | None, str]:
    """Each `PLACE_SCOPE_DEFAULTED` message by the StatVar of the Spec it names, or by `None`
    for the answer's own."""
    specs = {
        spec.spec_id: spec
        for spec in (*result.specs, *((result.alternate_match,) if result.alternate_match else ()))
    }
    return {
        (specs[w.spec_id].resolved.members[0].ref.ref if w.spec_id else None): w.message
        for w in result.warnings
        if w.code == PLACE_SCOPE_DEFAULTED
    }


# ---------------------------------------------------------------------------
# A shape whose members a mint serves differently from the members recall holds
# ---------------------------------------------------------------------------

SV_FEMALE = "TEST/PlaceScopeDefault_PopulationFemale"
TOTAL_AND_PART_NODES: dict = {
    **_NODES,
    SV_FEMALE: {
        "label": "Test Population, female",
        "type": "StatisticalVariable",
        "arcs": {
            **_NODES[SV]["arcs"],
            "name": {"nodes": [{"value": "Test place scope population, female"}]},
            "constraintProperties": {"nodes": [{"dcid": "gender"}]},
            "gender": {"nodes": [{"dcid": "Female"}]},
        },
    },
}


def _one_point(year: str) -> list[dict]:
    return [{"earliestDate": year, "latestDate": year, "obsCount": 1}]


def test_a_shape_with_a_total_and_its_part_is_scoped_over_the_total_its_mint_serves():
    """The total and its female part share the shape, and `gender` reads `aggregate`, so the
    total dominates the part and the mint serves the total alone. The part's data in A2
    stays out of the answer's scope, which is the total's own country."""
    graph = FakeGraph(
        nodes=TOTAL_AND_PART_NODES,
        detect={DETECT_QUERY: {"svs": [SV, SV_FEMALE], "cosine_scores": [0.9, 0.89]}},
        resolve={},
        obs={
            f"{SV}|country/A1": _one_point("2020"),
            f"{SV_FEMALE}|country/A2": _one_point("2021"),
        },
        children=EARTH_CHILDREN,
    )

    result = run(graph=graph, sdmx=scope_sdmx(graph))

    assert result.status == "definite", result.no_data_reason
    (spec,) = result.specs
    assert [sv.ref.ref for sv in spec.resolved.members] == [SV]
    assert spec.resolved.scope is not None
    assert [entity.ref for entity in spec.resolved.scope.members] == ["country/A1"]
    assert _scope_messages(result) == {None: _EVERY_PLACE_MESSAGE}


@pytest.mark.parametrize(
    "llm",
    [FixedBindLLM(), OpenSlotsBindLLM("gender")],
    ids=["slot-left-out", "slot-drafted-unbound"],
)
def test_a_recalled_part_answers_as_the_total_its_mint_serves(llm):
    """Recall holds the female part alone and `gender` stays unbound. The mint resolves the
    emitted identity by its walk to the total and its part, and serves the total, so the
    answer lists the total and is scoped over the total's own country. A reply drafting
    `gender` unbound leaves a slot whose sampled taxonomy holds `Female` alone, so the
    engine claims it from the sample, and the walk, which reads the family with the claim
    open, refutes it on the total."""
    graph = FakeGraph(
        nodes=TOTAL_AND_PART_NODES,
        detect={DETECT_QUERY: {"svs": [SV_FEMALE], "cosine_scores": [0.9]}},
        resolve={},
        obs={
            f"{SV}|country/A1": _one_point("2020"),
            f"{SV_FEMALE}|country/A2": _one_point("2021"),
        },
        children=EARTH_CHILDREN,
    )
    member_graph = member_walk_reader(graph)

    result = run(graph=graph, llm=llm, sdmx=scope_sdmx(graph), materialise_graph=member_graph)

    assert result.status == "definite", result.no_data_reason
    (spec,) = result.specs
    minted = resolve_definition_members(
        MemberQuery(spec.definition.identity.model_dump(mode="json", exclude_none=True)),
        spec_id=spec.spec_id,
        graph=member_graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    answered = [sv.ref.ref for sv in spec.resolved.members]
    assert answered == [shape.stat_var.removeprefix("dcid:") for shape in minted.shapes]
    assert answered == [SV]
    assert MEMBERSHIP_UNVERIFIED not in [w.code for w in result.warnings]
    assert spec.resolved.scope is not None
    assert [entity.ref for entity in spec.resolved.scope.members] == ["country/A1"]


# ---------------------------------------------------------------------------
# A shape whose served members hold data at different places -> each member at its own
# ---------------------------------------------------------------------------

_U_FEMALE = "TEST/PlaceScopeDefault_PopulationFemaleOnly"
_U_OVER65 = "TEST/PlaceScopeDefault_PopulationOver65"


def _member_node(name: str, prop: str, value: str) -> dict:
    return {
        "label": name,
        "type": "StatisticalVariable",
        "arcs": {
            **_NODES[SV]["arcs"],
            "name": {"nodes": [{"value": name}]},
            "constraintProperties": {"nodes": [{"dcid": prop}]},
            prop: {"nodes": [{"dcid": value}]},
        },
    }


class _ProbeLogGraph(FakeGraph):
    """Records the StatVars and places of every observation probe."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probes: list[tuple[list[str], list[str]]] = []

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs):
        self.probes.append((list(stat_vars), list(entities)))
        return super().observation_facets_batch(stat_vars, entities, needs_dates=needs_dates)


@pytest.mark.parametrize(
    "answer", ["elected", "elected_slots_drafted", "alternate", "lone_alternate"]
)
def test_each_member_is_counted_and_grounded_at_its_own_scope(answer, monkeypatch):
    """The shape serves two members neither of which dominates the other: `_U_FEMALE` holds
    data in A1 and `_U_OVER65` in A2. The shape answers as the elected one, as an alternate
    beside the elected Household shape, or as the lone alternate of an elected shape with no
    data. One batch reads both members at the union of their scopes. Elected or as an
    alternate, which settles the reply on its own shape as a question electing it does, the
    shape leaves both open and serves both, each counted at its own country. Its two places
    preview through a scope-wide SDMX read, which this test's SDMX double holds no rows for. A reply
    drafting `gender` and `age` unbound, or leaving both out, leaves each a slot whose
    sampled taxonomy holds one value, so the engine claims both from the sample, and the
    walk over the members' arcs, which reads the family with both claims open, refutes each
    on the member that asserts the other."""
    elected = answer in ("elected", "elected_slots_drafted")

    def facet(year: str) -> list[dict]:
        return [
            {
                "earliestDate": year,
                "latestDate": year,
                "obsCount": 1,
                "facetId": "f1",
                "observations": [{"date": year, "value": 1.0}],
            }
        ]

    obs = {f"{_U_FEMALE}|country/A1": facet("2020"), f"{_U_OVER65}|country/A2": facet("2021")}
    svs, scores = [_U_FEMALE, _U_OVER65], [0.9, 0.89]
    if not elected:
        svs, scores = [_SV_B, *svs], [0.95, *scores]
    if answer == "alternate":
        obs[f"{_SV_B}|country/A3"] = facet("2021")
    if answer == "lone_alternate":
        # As in `test_an_alternate_that_answers_states_its_own_scope`.
        monkeypatch.setattr(
            candidate_collapse,
            "_handle_sparse_survivors",
            lambda _state, specs, *_a, **_k: specs,
        )
    graph = _ProbeLogGraph(
        nodes={
            _SV_B: _CANDIDATES_NODES[_SV_B],
            _U_FEMALE: _member_node("Test place scope population, female", "gender", "Female"),
            _U_OVER65: _member_node(
                "Test place scope population, 65 and over", "age", "Years65Onwards"
            ),
        },
        detect={DETECT_QUERY: {"svs": svs, "cosine_scores": scores}},
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    materialise_graph = with_member_arcs(materialise_graph, graph)

    result = run(
        graph=graph,
        llm={
            "elected": FixedBindLLM(),
            "elected_slots_drafted": OpenSlotsBindLLM("gender", "age"),
        }.get(answer, _CandidatesBindLLM()),
        sdmx=scope_sdmx(graph),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        include_observations=True,
    )

    assert result.status == ("candidates" if answer == "alternate" else "definite"), (
        result.no_data_reason
    )
    spec = next(spec for spec in result.specs if spec.resolved.members[0].ref.ref == _U_FEMALE)
    members, places = [_U_FEMALE, _U_OVER65], ["country/A1", "country/A2"]
    assert [sv.ref.ref for sv in spec.resolved.members] == members
    coverage = spec.resolved.coverage
    assert isinstance(coverage, CoverageExact)
    assert coverage.observation_count == len(members)
    assert spec.resolved.scope is not None
    assert [entity.ref for entity in spec.resolved.scope.members] == places
    assert ([_U_FEMALE, _U_OVER65], ["country/A1", "country/A2"]) in graph.probes
    if answer == "lone_alternate":
        # Its two places preview through the scope-wide SDMX read, as the elected answer's do,
        # which the SDMX double holds no rows for.
        observations = spec.resolved.observations
        assert observations is not None and observations.omitted is not None
        assert observations.omitted.reason == "observations_no_points"


@pytest.mark.parametrize("fell_back", [False, True])
def test_each_candidate_counts_the_places_of_its_own_scope(monkeypatch, fell_back: bool):
    """SV_A holds data in A1 and at a city, SV_B at that city and at Earth. Availability lists
    the city, so each default scope is every place its StatVar holds data at. Each candidate
    counts and states what its own mint serves: SV_A its country and the city, SV_B the city
    and Earth. Where SV_B's place check fell back, it alone states no count."""
    if fell_back:
        _fall_back(monkeypatch, _SV_B)
    obs = {
        f"{_SV_A}|country/A1": _one_point("2020"),
        f"{_SV_A}|{_CITY}": _one_point("2020"),
        f"{_SV_B}|{_CITY}": _one_point("2021"),
        f"{_SV_B}|Earth": _one_point("2021"),
    }
    graph = FakeGraph(
        nodes=_CANDIDATES_NODES,
        detect=_CANDIDATES_DETECT,
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )

    result = run(graph=graph, llm=_CandidatesBindLLM(), sdmx=scope_sdmx(graph))

    assert result.status == "candidates", result.no_data_reason
    by_stat_var = {spec.resolved.members[0].ref.ref: spec for spec in result.specs}
    assert {sv: _stated(spec) for sv, spec in by_stat_var.items()} == {
        _SV_A: _WHOLE,
        # The scope lists the city and Earth, so the words of a cut check name no countries.
        _SV_B: ("every place that could be checked", _FELL_BACK[1], ("breadth", "places"))
        if fell_back
        else _WHOLE,
    }
    if not fell_back:
        counts = {spec.resolved.coverage.observation_count for spec in result.specs}
        assert counts == {2}
    assert {
        sv: [entity.ref for entity in spec.resolved.scope.members]
        for sv, spec in by_stat_var.items()
        if spec.resolved.scope is not None
    } == {_SV_A: ["country/A1", _CITY], _SV_B: [_CITY, "Earth"]}
    # Both scopes are every place, so the answer's one warning states the alternate's too,
    # unless the alternate's fell back.
    messages = _scope_messages(result)
    assert not fell_back or "the countries with data" in messages.pop(_SV_B)
    assert messages == {None: _EVERY_PLACE_MESSAGE}


def _alternate_only_run() -> RegionResult:
    """SV_A, elected, holds data nowhere. SV_B, the alternate, holds data at a city and at
    Earth, so its scope is every place: the city and Earth."""
    obs = {f"{_SV_B}|{_CITY}": _one_point("2021"), f"{_SV_B}|Earth": _one_point("2021")}
    graph = FakeGraph(
        nodes=_CANDIDATES_NODES,
        detect=_CANDIDATES_DETECT,
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    return run(graph=graph, llm=_CandidatesBindLLM(), sdmx=scope_sdmx(graph))


def test_a_lone_alternate_match_states_its_own_scope_beside_the_elected_one():
    result = _alternate_only_run()

    assert result.status == "no_data"
    assert result.alternate_match is not None
    # Both scopes are every place, so the answer's one warning states the alternate's too.
    assert _scope_messages(result) == {None: _EVERY_PLACE_MESSAGE}


def test_an_alternate_that_answers_states_its_own_scope(monkeypatch):
    # A lone nominated alternate rides on the refusal of an elected shape with no data
    # (`candidate_collapse._handle_sparse_survivors`); this lets it answer, to read the
    # scope it states.
    monkeypatch.setattr(
        candidate_collapse,
        "_handle_sparse_survivors",
        lambda _state, specs, *_a, **_k: specs,
    )

    result = _alternate_only_run()

    assert result.status == "definite", result.no_data_reason
    assert [sv.ref.ref for sv in result.specs[0].resolved.members] == [_SV_B]
    assert _scope_messages(result) == {None: _EVERY_PLACE_MESSAGE}


# ---------------------------------------------------------------------------
# The scope reads run under the request's deadline
# ---------------------------------------------------------------------------


def _is_place_check(dcids) -> bool:
    """Whether a `node_arcs_many` read is the default scope's check of listed places."""
    return any(dcid.startswith("country/") or dcid == "Earth" for dcid in dcids)


class _DeadlineLogGraph(FakeGraph):
    """Records the deadline of each default-scope graph read: Earth's countries, then the
    check of the places availability lists."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scope_reads: list[tuple[str, float | None]] = []

    def child_places_batch(self, parent_dcids, child_type, *, deadline=None):
        self.scope_reads.append(("countries", deadline))
        return super().child_places_batch(parent_dcids, child_type, deadline=deadline)

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if _is_place_check(dcids):
            self.scope_reads.append(("places", deadline))
        return super().node_arcs_many(dcids, properties=properties, deadline=deadline)


def test_the_scope_reads_run_under_the_request_deadline():
    # Sooner than the place check's own window, so the request's deadline bounds that read.
    graph = make_graph(obs={f"{SV}|country/A1": _one_point("2020")}, cls=_DeadlineLogGraph)
    deadline = time.monotonic() + place_scope.PLACE_CHECK_SECONDS / 2

    run(graph=graph, sdmx=scope_sdmx(graph), deadline=deadline)

    assert graph.scope_reads == [("countries", deadline), ("places", deadline)]


class _PlaceCheckPastDeadlineGraph(FakeGraph):
    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if _is_place_check(dcids):
            assert deadline is not None
            time.sleep(max(0.0, deadline - time.monotonic()))
            raise errors.GraphDeadlineExceededError("the place check ran past the deadline")
        return super().node_arcs_many(dcids, properties=properties, deadline=deadline)


def test_a_scope_the_request_deadline_leaves_unread_propagates_as_a_timeout():
    # The app answers a deadline failure 504 `timeout`; no scope reads as empty.
    graph = make_graph(
        obs={f"{SV}|country/A1": _one_point("2020")}, cls=_PlaceCheckPastDeadlineGraph
    )

    with pytest.raises(place_scope.PlaceScopeDeadlineError):
        run(graph=graph, sdmx=scope_sdmx(graph), deadline=time.monotonic() + 0.5)


# A read that outlives the test's wait would hang it, so the hold has a ceiling.
_HOLD_CEILING_S = 30.0
# The timeout and its cancellation finish while the read is held. The bound is far above
# scheduler delay on a loaded shard and far below the hold, which a cancellation waiting
# for the read would reach.
_CANCEL_BOUND_S = 5.0


class _HeldAvailability(ScopeAvailability):
    """Holds each availability read until `release` is set, and records where it ran.

    A read on the event-loop thread cannot be held without hanging the test, so it
    returns at once and sets `ran_on_loop`.
    """

    def __init__(self, *, data) -> None:
        super().__init__(data=data)
        self.started = threading.Event()
        self.release = threading.Event()
        self.ran_on_loop = False

    def availability_values(self, **kwargs) -> list[str]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.started.set()
            self.release.wait(_HOLD_CEILING_S)
        else:
            self.ran_on_loop = True
            self.started.set()
        return super().availability_values(**kwargs)


class _SlowPresenceGraph(FakeGraph):
    """Answers the default scope's availability reads slowly (`_HeldAvailability`)."""

    @functools.cached_property
    def scope_availability(self) -> _HeldAvailability:
        return _HeldAvailability(data=super().scope_availability.pairs)


@pytest.mark.parametrize("answer", ["definite", "candidates"])
def test_a_slow_scope_read_cannot_carry_the_request_past_its_deadline(answer):
    # The buffered route bounds the pipeline with `asyncio.wait_for`, whose timer fires only
    # while the event loop runs. A scope read on the loop thread would hold the loop, and the
    # request with it, until the read returned.
    obs = {f"{_SV_A}|country/A1": _one_point("2020"), f"{_SV_B}|country/A2": _one_point("2021")}
    if answer == "definite":
        graph = make_graph(obs={f"{SV}|country/A1": _one_point("2020")}, cls=_SlowPresenceGraph)
        llm = FixedBindLLM()
    else:
        graph = _SlowPresenceGraph(
            nodes=_CANDIDATES_NODES,
            detect=_CANDIDATES_DETECT,
            resolve={},
            obs=obs,
            children=EARTH_CHILDREN,
        )
        llm = _CandidatesBindLLM()

    availability = graph.scope_availability

    async def deadline_passes_during_the_read() -> None:
        task = asyncio.ensure_future(_resolve(graph=graph, llm=llm, sdmx=scope_sdmx(graph)))
        try:
            # The deadline starts counting only once the read is in progress, so no
            # scheduler delay can move it ahead of the read.
            started = await asyncio.to_thread(availability.started.wait, _HOLD_CEILING_S)
            assert started, "the availability read never ran, so nothing was slow"
            assert not availability.ran_on_loop, "the read ran on the event-loop thread"
            began = time.monotonic()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, timeout=0.05)
            elapsed = time.monotonic() - began
            assert elapsed < _CANCEL_BOUND_S, f"cancelling the request waited {elapsed:.1f} s"
        finally:
            availability.release.set()

    asyncio.run(deadline_passes_during_the_read())


class _FailedPlaceCheckGraph(FakeGraph):
    """Fails the default scope's check of listed places while `failing`."""

    failing = True

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if self.failing and _is_place_check(dcids):
            raise errors.GraphReadError("the graph is down", upstream_status=503)
        return super().node_arcs_many(dcids, properties=properties, deadline=deadline)


def _stated(spec) -> tuple[str, tuple[int | None, bool, int | None, bool], tuple[str, ...]]:
    """The words of the answer's place scope, its download's rows, whether they are exact,
    its series and whether it states a window, and its coverage's kind and dimensions."""
    resolved = spec.resolved
    assert resolved.download is not None
    (words,) = (a.text for a in assumptions_for(spec) if a.kind == "place_scope")
    download = resolved.download
    return (
        words,
        (download.rows, download.rows_exact, download.series, download.window is not None),
        _coverage(spec),
    )


_COUNTED = ("exact", "places", "observations", "variables")
_WHOLE = ("every place", (2, True, 2, True), _COUNTED)
_FELL_BACK = ("every country with data", (None, False, None, False), ("bare",))


@pytest.mark.parametrize(
    ("cause", "stated"),
    [
        ("wait", _FELL_BACK),
        ("node_check", _FELL_BACK),
        # A list past the cap is countries for every request, the mint's too.
        (
            "too_large",
            (
                "every country with data",
                (1, True, 1, True),
                ("exact", "sources", "observations", "variables"),
            ),
        ),
    ],
)
def test_only_a_scope_that_did_not_settle_leaves_the_rows_unknown(
    monkeypatch, cause: str, stated
) -> None:
    """The variable has a row at a country and one at a city. A request whose place read
    outran its wait or failed its check covers the country and states no rows, and the next
    request covers both places and counts them."""
    cls = {"wait": _SlowPresenceGraph, "node_check": _FailedPlaceCheckGraph}.get(cause, FakeGraph)
    graph = make_graph(
        obs={f"{SV}|{p}": _one_point("2020") for p in ("country/A1", _CITY)}, cls=cls
    )
    with monkeypatch.context() as patch:
        if cause == "wait":
            patch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
        if cause == "too_large":
            patch.setattr(default_presence, "MAX_EVERY_PLACE", 1)
        try:
            first = run(graph=graph, sdmx=scope_sdmx(graph))
        finally:
            if isinstance(graph, _SlowPresenceGraph):
                graph.scope_availability.release.set()
    assert _stated(first.spec) == stated
    # A degraded answer is kept in no cache.
    assert first.degraded is first.spec.resolved.scope.unsettled is (stated is _FELL_BACK)
    # The mark is the engine's own: the wire states the scope as it always does.
    assert set(first.spec.resolved.scope.model_dump()) == {"axis", "members"}

    if isinstance(graph, _FailedPlaceCheckGraph):
        graph.failing = False
    assert _stated(run(graph=graph, sdmx=scope_sdmx(graph)).spec) == (
        stated if cause == "too_large" else _WHOLE
    )


@pytest.mark.parametrize("settled", [False, True])
def test_only_a_scope_that_settled_states_the_years_with_data(settled: bool) -> None:
    """The city's year is earlier than the country's. An answer whose place check failed covers
    the country alone, so it cannot say when the data begin or which years have none."""
    graph = make_graph(
        obs={f"{SV}|country/A1": _one_point("2020"), f"{SV}|{_CITY}": _one_point("2015")},
        cls=_FailedPlaceCheckGraph,
    )
    graph.failing = not settled

    years = run(graph=graph, sdmx=scope_sdmx(graph)).spec.resolved.years_with_data

    assert (years and (years.start_year, years.end_year)) == ((2015, 2020) if settled else None)


class _OneFailedAvailability(ScopeAvailability):
    """Times out each availability read of `_U_OVER65`."""

    def availability_values(self, *, variables, **kwargs) -> list[str]:
        if _U_OVER65 in variables:
            raise TimeoutError("the read ran past its bound")
        return super().availability_values(variables=variables, **kwargs)


def _two_members(other_place: str, *, fell_back: bool) -> dict[str, Any]:
    """The clients of a run over two members. `_U_FEMALE` is listed at a country and a city and
    `_U_OVER65` at `other_place`, whose availability read times out when `fell_back`."""
    obs = {
        f"{_U_FEMALE}|country/A1": _one_point("2020"),
        f"{_U_FEMALE}|{_CITY}": _one_point("2020"),
        f"{_U_OVER65}|{other_place}": _one_point("2021"),
    }
    graph = FakeGraph(
        nodes={
            _U_FEMALE: _member_node("Test place scope population, female", "gender", "Female"),
            _U_OVER65: _member_node(
                "Test place scope population, 65 and over", "age", "Years65Onwards"
            ),
        },
        detect={DETECT_QUERY: {"svs": [_U_FEMALE, _U_OVER65], "cosine_scores": [0.9, 0.89]}},
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    availability = _OneFailedAvailability if fell_back else ScopeAvailability
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    return {
        "graph": graph,
        "sdmx": FakeSdmxClient(
            observations={},
            availability={},
            scope_availability=availability(data=graph.scope_availability.pairs),
        ),
        "materialise_graph": with_member_arcs(materialise_graph, graph),
        "materialise_sdmx": materialise_sdmx,
    }


@pytest.mark.parametrize("fell_back", [False, True])
@pytest.mark.parametrize("other_place", ["country/A2", "wikidataId/Q64"])
def test_one_members_fallback_leaves_the_whole_part_at_countries_with_unknown_rows(
    other_place: str, fell_back: bool
) -> None:
    """One member is listed at a country and a city. The other's read failed, so the part
    covers no more than countries for it, and says so of the whole, including when that
    member's one place is a city and it has no row in the answer."""
    result = run(**_two_members(other_place, fell_back=fell_back))

    # The served places are counted under the label of the served members' own scope.
    dimension = "countries" if other_place == "country/A2" else "places"
    assert _stated(result.spec) == (
        (
            # The scope holds a city, so the words name no countries.
            "every place that could be checked",
            _FELL_BACK[1],
            ("breadth", dimension),
        )
        if fell_back
        else ("every place", (3, True, 3, True), _COUNTED)
    )
    (scope_warning,) = (w for w in result.warnings if w.code == PLACE_SCOPE_DEFAULTED)
    assert ("the countries with data" in scope_warning.message) is fell_back
    scope = result.spec.resolved.scope
    assert scope is not None and _CITY in [member.ref for member in scope.members]
    assert scope.unsettled is fell_back


@pytest.mark.parametrize("fell_back", [False, True])
@pytest.mark.parametrize("store", ["response", "bundle", "part_memo"])
def test_no_cache_stores_an_answer_that_lost_a_member_to_a_fallback(
    store: str, fell_back: bool
) -> None:
    """A member whose place read timed out and whose one place is a city has no row, so the
    answer does not name it. A later request can, so the response cache, the event bundle and
    the part memo keep nothing."""
    city = "wikidataId/Q64"
    cache = PartMemo() if store == "part_memo" else ResponseCache()
    request = ResolveRequest(input=ParsedInput(parts=[ParsedPart(variable_text=DETECT_QUERY)]))
    if store == "part_memo":
        spec = run(**_two_members(city, fell_back=False)).spec
        entry = ResubmitIdentityEntry(variable_text=DETECT_QUERY, identity=spec.definition.identity)
        request = ResolveRequest(input=DatasetResubmitInput(entries=[entry]))

    events = offline_events(
        request,
        llm=FixedBindLLM(),
        stream_slot_options=store == "bundle",
        **{"part_memo" if store == "part_memo" else "response_cache": cache},
        **_two_members(city, fell_back=fell_back),
    )

    (response,) = (e.response for e in events if isinstance(e, ResponseEvent))
    members = [sv.ref.ref for sv in response.parts[0].spec.resolved.members]
    assert members == ([_U_FEMALE] if fell_back else [_U_FEMALE, _U_OVER65])
    stats = cache.stats()
    entries = stats["entries"] if isinstance(stats, dict) else stats.entries
    assert (not entries) is fell_back


async def _menus(resolving: Coroutine[Any, Any, RegionResult], *, streamed: bool) -> list:
    """The slot menus of an answer, or the events that stream them after it."""
    async with scoped_concurrency():
        result = await resolving
        if not streamed:
            return [menu for spec in result.specs for menu in spec.resolved.slot_options]
        return [
            event
            async for event in _stream_slot_options(
                [result],
                identity_version="spec1",
                deadline=time.monotonic() + 30,
                warnings_out=[],
                late_departures_out=[],
                incomplete_out=[],
                response=None,
                answered=(),
            )
            if isinstance(event, SlotOptionsEvent)
        ]


def _open_gender_clients(*stat_vars: str) -> dict[str, Any]:
    """The clients of a run over `stat_vars`, each with a row at one country. `_RELAX_SEX` and
    `_RELAX_AGE` are one family, whose open gender slot lists Male and Female."""
    obs = {f"{sv}|country/A1": _one_point("2020") for sv in stat_vars}
    graph = FakeGraph(
        nodes={
            _RELAX_SEX: _relax_sv("Test place scope population: men", "Male", "Years15Onwards"),
            _RELAX_AGE: _relax_sv("Test place scope population: women", "Female", "Years15Onwards"),
            _SV_B: _CANDIDATES_NODES[_SV_B],
            "Female": {"label": "Female"},
            "Male": {"label": "Male"},
            "Years15Onwards": {"label": "15 years or over"},
        },
        detect={
            DETECT_QUERY: {
                "svs": list(stat_vars),
                "cosine_scores": [0.9, 0.89, 0.88][: len(stat_vars)],
            }
        },
        resolve={},
        obs=obs,
        children=EARTH_CHILDREN,
    )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    return {
        "graph": graph,
        "sdmx": scope_sdmx(graph),
        "materialise_graph": with_member_arcs(materialise_graph, graph),
        "materialise_sdmx": materialise_sdmx,
    }


@pytest.mark.parametrize("fell_back", [False, True])
@pytest.mark.parametrize("door", ["counted", "probed", "streamed", "candidates", "resubmitted"])
def test_no_slot_option_of_an_answer_that_fell_back_states_rows(
    monkeypatch, door: str, fell_back: bool
) -> None:
    """A pick would read the places the answer lacks, so its option states no rows, whether
    the answer's own plan or the option probe counted it."""
    svs = [_RELAX_SEX, _RELAX_AGE]
    if fell_back:
        _fall_back(monkeypatch, *svs)
    recalled = [*svs, _SV_B] if door == "candidates" else svs
    clients = _open_gender_clients(*recalled)
    graph, member_graph = clients["graph"], clients["materialise_graph"]

    resolving = _resolve(
        llm=_CandidatesBindLLM() if door == "candidates" else OpenSlotsBindLLM("gender"),
        include_option_coverage=door in ("probed", "candidates"),
        stream_slot_options=door == "streamed",
        **clients,
    )
    if door == "resubmitted":
        answered = asyncio.run(resolving)
        menus = resolve_spec_resubmit(
            identity_version="spec1",
            inp=ResubmitIdentityPayload(identity=answered.spec.definition.identity),
            graph=graph,
            sdmx=scope_sdmx(graph),
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(materialise_graph=member_graph, include_option_coverage=True),
        ).spec.resolved.slot_options
    else:
        menus = asyncio.run(_menus(resolving, streamed=door == "streamed"))

    options = [option for menu in menus for option in menu.options]
    assert {option.value.ref.ref for option in options} >= {"Male", "Female"}
    assert any(option.served_rows for option in options) is not fell_back
    assert not (fell_back and any(option.coverage for option in options))
    # The mark `/v2` offers an edit by is in no dump.
    assert not any("counted" in o.model_dump(context=ROW_IDENTITY_CONTEXT) for o in options)


@pytest.mark.parametrize("unsettled", [False, True], ids=["settled", "fell-back"])
@pytest.mark.parametrize("held", [True, False], ids=["definite", "no-data"])
def test_an_answer_on_a_countries_fallback_says_so_to_the_engine_alone(
    monkeypatch, held: bool, unsettled: bool
) -> None:
    """A definite answer's scope and a refusal's search are marked when the place check fell
    back for this request alone, the part is degraded, and the v1 wire has neither mark."""
    read = default_presence.read_default_presence

    def presence(**kwargs):
        found = read(**kwargs)
        return dataclasses.replace(found, unsettled=frozenset({SV} if unsettled else ()))

    monkeypatch.setattr(default_presence, "read_default_presence", presence)
    result = run(graph=make_graph(obs={f"{SV}|country/A1": _one_point("2020")} if held else {}))

    assert result.degraded is unsettled
    if held:
        scope = result.spec.resolved.scope
        assert scope is not None and scope.unsettled is unsettled
        assert "unsettled" not in scope.model_dump()
        assert scope.model_dump(context=ROW_IDENTITY_CONTEXT).get("unsettled", False) is unsettled
    else:
        assert result.no_data_reason == "no_observations"
        assert result.search_unfinished is unsettled


class _Listed:
    """A store of passed caps that lists `SV`."""

    def listed(self, series: Collection[SeriesList]) -> set[SeriesList]:
        return {entry for entry in series if entry.stat_var == SV}

    def record(self, series: SeriesList) -> None:
        raise AssertionError(f"{series} was recorded again")


class _ServerErrorAvailability(_HeldAvailability):
    """Holds each availability read, then fails it with a 500."""

    def availability_values(self, **kwargs) -> list[str]:
        super().availability_values(**kwargs)
        raise SdmxHttpError("internal", upstream_status=500)


class _ServerErrorPresenceGraph(FakeGraph):
    @functools.cached_property
    def scope_availability(self) -> _ServerErrorAvailability:
        return _ServerErrorAvailability(data=super().scope_availability.pairs)


class _ReadAndBindLLM(ReadingLLM):
    """Reads the question as `DETECT_QUERY` and elects its sole shape."""

    def __init__(self) -> None:
        super().__init__(target(measures=[DETECT_QUERY]))

    async def generate_structured(self, *, prompt, system, schema):
        reader = super() if schema is Target else FixedBindLLM()
        return await reader.generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.mark.parametrize("listed", [True, False], ids=["listed", "server-error"])
def test_a_settled_countries_answer_is_whole_and_its_repeat_is_a_cache_hit(
    monkeypatch, listed: bool
) -> None:
    """The variable has a row at a country and one at a city, and no read of its places ends
    within the wait. A listed variable takes its countries at once, so the first answer is
    settled. An unlisted one's first answer is unsettled and kept in no cache, and once its
    read has ended in a 500 the next answer is settled. A settled answer states its counts,
    and a repeat of the question comes from the cache."""
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    graph = make_graph(
        obs={f"{SV}|{p}": _one_point("2020") for p in ("country/A1", _CITY)},
        cls=_ServerErrorPresenceGraph,
    )
    cache = ResponseCache()
    records: list[ResolveRecord] = []

    def ask() -> ResolveResponse:
        records.append(ResolveRecord())
        (response,) = (
            event.response
            for event in offline_events(
                make_request(DETECT_QUERY),
                graph=graph,
                llm=_ReadAndBindLLM(),
                sdmx=scope_sdmx(graph),
                materialise_graph=member_walk_reader(graph),
                response_cache=cache,
                record=records[-1],
            )
            if isinstance(event, ResponseEvent)
        )
        return response

    def stated(response: ResolveResponse) -> tuple[bool, bool, int | None, int | None, str]:
        """Whether the scope is unsettled and the served part partial, its places and rows,
        and the words of its place scope."""
        (engine,) = response.parts
        assert isinstance(engine, DefinitePart) and engine.spec.resolved.scope is not None
        (part,) = project(response, context=CONTEXT)["parts"]
        (words,) = (a["detail"] for a in part["assumptions"] if a["code"] == "place_scope")
        (axis,) = part["entity_axes"]
        return (
            engine.spec.resolved.scope.unsettled,
            part.get("partial", False),
            axis["members"],
            part["coverage"].get("rows"),
            words,
        )

    availability = graph.scope_availability
    with use_passed_caps(_Listed()) if listed else nullcontext():
        try:
            first = ask()
        finally:
            availability.release.set()
        if not listed:
            assert stated(first) == (True, True, None, None, "every country with data")
            assert cache.stats().entries == 0
            assert records.pop().not_stored == "degraded_leg"
            wait(list(place_scope.flights.values()))
            first = ask()
        assert stated(first) == (False, False, 1, 1, "every country with data")
        assert cache.stats().hits == 0

        repeat = ask()

    assert cache.stats().hits == 1
    assert [(r.cache, r.not_stored) for r in records] == [("miss", None), ("hit layer1", None)]
    assert repeat.parts == first.parts
    assert len(availability.reads) == (0 if listed else 1)


@pytest.mark.parametrize(
    ("reason", "marked"),
    [
        ("no_observations", True),
        ("facet_not_available", True),
        ("rate_coverage_gap", True),
        ("no_matching_slice", False),
        ("variable_not_resolved", False),
        ("unit_not_resolved", False),
    ],
)
def test_a_refusal_is_unfinished_only_where_more_places_could_answer_it(reason, marked) -> None:
    refusal = RegionResult(
        variable_text="aid",
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=(),
        timing_by_step={},
    )

    stated = stating_lost_reads(refusal, DegradedReads(unsettled={SV}))

    assert (stated.degraded, stated.search_unfinished) == (True, marked)
    # A read lost elsewhere says nothing of the places, but one the refusal rests on does.
    assert not stating_lost_reads(refusal, DegradedReads(reads=["labels"])).search_unfinished
    lost = DegradedReads(reads=["presence"], unfinished=["presence"])
    assert stating_lost_reads(refusal, lost).search_unfinished
