"""Pins the response cache's part memo: what keys a resubmitted identity, what it refuses to
store, and that a hit answers as the fresh resolution it replaces on both transports."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.response import (
    ResolveResponse,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.runtime.answer_profile import AnswerProfile
from dfo_apis.search.runtime.degraded_reads import DegradedReads, fail_open_reads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.materialise.facets.facet_profile import (
    FacetProfile,
    FacetProfileCache,
    profile_breadth,
)
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine import core
from search.engine.core import ResolveRecord, resolve_events
from search.engine.events import ObservationsEvent, ResponseEvent
from search.engine.region import resubmit as resubmit_module
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.result import RegionResult
from search.engine.region.state import EngineOptions
from search.engine.response_cache_flow import PartMemoScope
from search.engine.response_cache_keys import part_memo_key
from search.engine.response_cache_memo import PartMemo, region_bytes
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._base_identity import make_identity, subject_entity
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    member_walk_reader,
    offline_resolve,
)
from tests.apis.search.test_dataset_resubmit import gender_entry, gender_fold_graph
from tests.apis.search.test_membership_authority import (
    PLACES,
    UNSETTLED_WALKS,
    debt_coverage,
)
from tests.apis.search.test_membership_authority import run as _first_answer
from tests.apis.search.test_response_cache_keys import _scope
from tests.apis.search.test_resubmit_entity_groups import CONFIRMED, NODE, TRIANGLE, nodes
from tests.apis.search.test_resubmit_entity_groups import OBS as _TRIANGLE_OBS
from tests.apis.search.test_resubmit_entity_groups import group_identity as _triangle_identity
from tests.apis.search.test_role_class_shapes import DEBT_NODES, OBS, TOTAL, walk_reader
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.fixtures import FakeGraph, FakeLLM, _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# The key: every input that changes the answer changes it
# ---------------------------------------------------------------------------

_SHAPE = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "fertilityRate",
    "stat_type": "measuredValue",
}
_FERTILITY_SV = "FertilityRate_Person_Female"
_FEMALE = value_slot("how", "gender", "gender", "Female", "Female")


def _identity(slots: list) -> BaseIdentity:
    return make_identity(_SHAPE, slots, entities=[subject_entity("country/KEN")])


def _payload(
    identity: BaseIdentity | None = None,
    entity_groups: dict[str, EntityGroup] | None = None,
) -> ResubmitIdentityPayload:
    return ResubmitIdentityPayload(
        identity=identity or _identity([_FEMALE]), entity_groups=entity_groups
    )


_FLAGS = {
    "include_option_coverage": False,
    "stream_slot_options": False,
    "include_observations": False,
    "stream_observations": False,
}
_STAMPS: dict[str, str | None] = {
    "build_commit": "build-a",
    "graph_generation": "gen-a",
    "coverage_stamp": "coverage-a",
    "conversion_catalogue": "catalogue-a",
    "origin_catalogue": "build-a",
    "today": "2026-10-06",
}


def _key(
    payload: ResubmitIdentityPayload | None = None,
    profile: AnswerProfile | None = None,
    /,
    *,
    flag: str | None = None,
    un_system_enabled: bool = True,
    preview_years: frozenset[int] | None = None,
    unshown_left_out: bool = False,
    slot_menus_left_out: bool = False,
    identity_version: IdentityVersion = "spec1",
    **stamps: str | None,
) -> str:
    """The key of `payload` under the baseline flags and stamps, with `flag` turned on,
    `preview_years` kept and `stamps` replaced."""
    scope = {**_STAMPS, **stamps}
    return part_memo_key(
        payload=payload if payload is not None else _payload(),
        engine_flags={**_FLAGS, **({flag: True} if flag is not None else {})},
        preview_years=preview_years,
        build_commit=scope["build_commit"] or "",
        graph_generation=scope["graph_generation"] or "",
        coverage_stamp=scope["coverage_stamp"] or "",
        conversion_catalogue=scope["conversion_catalogue"],
        origin_catalogue=scope["origin_catalogue"] or "",
        un_system_enabled=un_system_enabled,
        profile=profile
        or AnswerProfile(
            unshown_left_out=unshown_left_out,
            slot_menus_left_out=slot_menus_left_out,
        ),
        identity_version=identity_version,
        today=scope["today"] or "",
    )


_GROUPS = {"observationAbout": EntityGroup(ref=None, label="East Africa")}


@pytest.mark.parametrize(
    "perturbed",
    [
        pytest.param(lambda: _key(_payload(entity_groups=_GROUPS)), id="entity_groups"),
        pytest.param(lambda: _key(_payload(identity=_identity([]))), id="identity_slots"),
        *(pytest.param(lambda flag=flag: _key(flag=flag), id=flag) for flag in _FLAGS),
        *(
            pytest.param(lambda stamp=stamp: _key(**{stamp: "changed"}), id=stamp)
            for stamp in _STAMPS
        ),
        pytest.param(lambda: _key(conversion_catalogue=None), id="no_conversion_catalogue"),
        pytest.param(lambda: _key(un_system_enabled=False), id="un_system_enabled"),
        pytest.param(lambda: _key(preview_years=frozenset({2020})), id="preview_years"),
        pytest.param(lambda: _key(unshown_left_out=True), id="unshown_left_out"),
        pytest.param(lambda: _key(identity_version=2), id="identity_version"),
        pytest.param(lambda: _key(slot_menus_left_out=True), id="slot_menus_left_out"),
    ],
)
def test_each_key_input_alone_changes_the_key(perturbed):
    assert perturbed() != _key()


def test_every_profile_field_reaches_both_cache_keys():
    """A field off its default changes the scope, which layers 1 and 2 key on, and the part
    memo key."""
    for field in dataclasses.fields(AnswerProfile):
        profile = dataclasses.replace(AnswerProfile(), **{field.name: not field.default})
        assert _scope(profile) != _scope(), field.name
        assert _key(None, profile) != _key(), field.name


def test_equal_inputs_built_independently_share_a_key():
    assert _key(_payload()) == _key(_payload())


def test_a_resubmit_passes_the_preview_years_its_options_name_to_the_promote(monkeypatch):
    """`EngineOptions.preview_years` reaches the promote, whose preview reads rows in those
    years (`fetch._build_observations`)."""
    bound: list[frozenset[int] | None] = []

    def recording(*_args: object, preview_years: frozenset[int] | None, **_kwargs: object):
        bound.append(preview_years)
        raise _Stopped

    monkeypatch.setattr(resubmit_module, "_resolve_standard_promote", recording)
    for years in (frozenset({2019, 2020}), None):
        with pytest.raises(_Stopped):
            resolve_spec_resubmit(
                identity_version="spec1",
                inp=_payload(),
                graph=FakeGraph(),
                sdmx=FakeSdmxClient(),
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(preview_years=years),
            )

    assert bound == [frozenset({2019, 2020}), None]


class _Stopped(Exception):
    """Ends a resubmit at its promote."""


@pytest.mark.parametrize(
    ("live", "same"),
    [
        pytest.param(FakeCatalogue(), True, id="same-catalogue"),
        pytest.param(FakeCatalogue(build_id="build-b"), False, id="new-build"),
        pytest.param(FakeCatalogue(un_system_enabled=False), False, id="un-system-off"),
    ],
)
def test_the_scope_keys_on_the_origin_catalogue_it_was_built_under(live, same: bool):
    def scope_key() -> str:
        scope = PartMemoScope(
            PartMemo(),
            identity_version="spec1",
            request_reads=DegradedReads(),
            build_commit="b",
            today="2026-10-06",
            coverage=empty_coverage_snapshot(),
        )
        return scope.key(_payload(), EngineOptions())

    with bound_catalogue(FakeCatalogue()):
        before = scope_key()
    with bound_catalogue(live):
        assert (scope_key() == before) is same


# ---------------------------------------------------------------------------
# A region that swallowed a failed read is never stored
# ---------------------------------------------------------------------------


class _GroupReadFails(FakeGraph):
    def node_subjects_many(self, *args, **kwargs):
        raise GraphInfraError("members read failed")


def _edited_debt_resubmit(
    member_graph, *, group_read_fails: bool = False
) -> tuple[ResubmitIdentityPayload, RegionResult]:
    """Edit a recipient-only debt total to the public guarantee, so the mint's walk elects
    the members. With `group_read_fails` the identity also names a destination group the
    membership policy does not hold, whose members read fails, which drops the group and
    answers with no warning."""
    base = _first_answer([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0]
    document = base.definition.identity.model_dump(mode="json", exclude_none=True)
    edited = BaseIdentity.model_validate(
        {
            **document,
            "slots": [
                *document["slots"],
                {"property": "guarantee", "binding": {"state": "value", "ref": "Public"}},
            ],
        }
    )
    payload = ResubmitIdentityPayload(
        identity=edited,
        entity_groups=(
            {"destination": EntityGroup(ref="testonia", label="Testonia")}
            if group_read_fails
            else None
        ),
    )
    graph = (_GroupReadFails if group_read_fails else FakeGraph)(
        nodes={**PLACES, **DEBT_NODES},
        detect={},
        resolve={"Kenya": "country/KEN"},
        obs={f"{dcid}|country/KEN": OBS for dcid in DEBT_NODES},
    )
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=payload,
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=debt_coverage(),
        options=EngineOptions(materialise_graph=member_graph),
    )
    return payload, region


@pytest.mark.parametrize(
    ("group_read_fails", "stored"),
    [(False, 1), (True, 0)],
    ids=["settled", "group-read-failed"],
)
def test_a_region_that_swallowed_a_failed_read_is_not_stored(group_read_fails, stored):
    payload, region = _edited_debt_resubmit(
        walk_reader(DEBT_NODES), group_read_fails=group_read_fails
    )
    memo = PartMemo()
    scope = PartMemoScope(
        memo,
        identity_version="spec1",
        request_reads=DegradedReads(),
        build_commit="b",
        today="2026-10-06",
        coverage=empty_coverage_snapshot(),
    )

    scope.store(scope.key(payload, EngineOptions()), region)

    assert region.warnings == ()
    assert region.degraded is group_read_fails
    assert memo.stats()["entries"] == stored


@pytest.mark.parametrize(
    ("walk", "error"), [("timeout", TimeoutError), ("graph_failure", GraphInfraError)]
)
def test_a_walk_that_fails_raises_and_leaves_no_region_to_store(walk, error):
    """A resubmit refuses a walk past its deadline (504) or a failed walk read (503), so no
    region reaches the memo."""
    with pytest.raises(error):
        _edited_debt_resubmit(UNSETTLED_WALKS[walk]())


# ---------------------------------------------------------------------------
# A hit answers as the fresh resolution: folded, buffered and streamed
# ---------------------------------------------------------------------------


def _without_timing(response: ResolveResponse) -> dict:
    """The response's wire form less what describes one run: its trace, timing and usage."""
    document = response.model_dump(mode="json")
    for key in ("trace_id", "timing_ms", "llm_usage"):
        document["diagnostics"].pop(key, None)
    for part in document.get("parts", []):
        part.pop("timing_ms", None)
    return document


def test_a_hit_folded_with_a_fresh_sibling_equals_an_all_fresh_run():
    """The female part is stored by a request that resolves it alone. A request posting it
    beside a male part hits it, resolves the male part fresh, and folds the two into one
    Spec exactly as a request that resolves both fresh does. Its log record counts the hit."""
    graph = gender_fold_graph()
    sdmx = FakeSdmxClient(observations={}, availability={})
    female = gender_entry("Female", "Count_Person_Female", window=None)
    male = gender_entry("Male", "Count_Person_Male", window=None)
    both = ResolveRequest(input=DatasetResubmitInput(entries=[female, male]))

    walk = member_walk_reader(graph)
    fresh = offline_resolve(both, graph=graph, sdmx=sdmx, materialise_graph=walk)
    memo = PartMemo()
    offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[female])),
        graph=graph,
        sdmx=sdmx,
        materialise_graph=walk,
        part_memo=memo,
    )
    record = ResolveRecord()
    warm = offline_resolve(
        both, graph=graph, sdmx=sdmx, materialise_graph=walk, part_memo=memo, record=record
    )

    assert any(w.code == "binding_folded" for w in warm.parts[1].warnings)
    assert _without_timing(warm) == _without_timing(fresh)
    # The scope compile runs before the memo lookup, since it names the key the hit reads.
    assert set(warm.parts[0].timing_ms.by_step or {}) == {
        "response_cache_part_memo",
        "served_entry",
    }
    assert (record.memo_hits, record.memo_misses) == (1, 1)


def test_a_memo_hit_overlays_comparison_without_mutating_the_stored_region():
    graph = gender_fold_graph()
    sdmx = FakeSdmxClient(observations={}, availability={})
    memo = PartMemo()
    plain = gender_entry("Female", "Count_Person_Female", window=None)
    comparison = plain.model_copy(update={"separate": True})

    def resolve(entry: ResubmitIdentityEntry):
        return offline_resolve(
            ResolveRequest(input=DatasetResubmitInput(entries=[entry])),
            graph=graph,
            sdmx=sdmx,
            materialise_graph=member_walk_reader(graph),
            part_memo=memo,
        )

    assert resolve(plain).parts[0].separate is False
    assert resolve(comparison).parts[0].separate is True
    assert resolve(plain).parts[0].separate is False
    assert (memo.stats()["hits"], memo.stats()["entries"]) == (2, 1)


@pytest.mark.parametrize("grouped_first", [True, False], ids=["group_then_none", "none_then_group"])
def test_one_identity_posted_with_and_without_a_group_gets_an_answer_for_each(grouped_first):
    """The same identity posted with a graph-confirmed group and with none, through one live
    memo: each post is a miss, the grouped one serves the group on `resolved.entity_groups`
    and the other serves none."""
    spec_id, identity = _triangle_identity(TRIANGLE)
    graph = FakeGraph(nodes=nodes(TRIANGLE), obs=_TRIANGLE_OBS)
    memo = PartMemo()
    posted = {"observationAbout": EntityGroup(ref=NODE, label="posted")}
    order = [posted, None] if grouped_first else [None, posted]

    served = []
    for entity_groups in order:
        entry = ResubmitIdentityEntry(
            variable_text="population", identity=identity, entity_groups=entity_groups
        )
        response = offline_resolve(
            ResolveRequest(input=DatasetResubmitInput(entries=[entry])),
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            part_memo=memo,
        )
        (part,) = response.parts
        assert part.spec.spec_id == spec_id
        served.append(part.spec.resolved.entity_groups)

    assert served == ([CONFIRMED, None] if grouped_first else [None, CONFIRMED])
    assert (memo.stats()["hits"], memo.stats()["entries"]) == (0, 2)


def _fertility_request(options: ResolveOptions) -> ResolveRequest:
    payload = _payload()
    return ResolveRequest(
        input=DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(
                    variable_text="fertility",
                    identity=payload.identity,
                )
            ]
        ),
        response_options=options,
    )


class _WalkAndReadGraph:
    """The mint's member walk over `walk` and every other read over `reads`."""

    def __init__(self, walk: FakeMintGraphReader, reads: object) -> None:
        self._walk, self._reads = walk, reads

    def node_subjects(self, *args, **kwargs):
        return self._walk.node_subjects(*args, **kwargs)

    def node_arcs_many(self, *args, **kwargs):
        return self._walk.node_arcs_many(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._reads, name)


def _fertility_materialise():
    """A materialise graph that walks the fixture graph's members and serves the fertility
    series at Kenya, and its SDMX double."""
    key = f"{_FERTILITY_SV}|country/KEN"
    reads, sdmx = materialise_double_from_obs({key: _load_json("graph_obs.json")[key]})
    return _WalkAndReadGraph(member_walk_reader(), reads), sdmx


def test_cold_and_warm_buffered_responses_are_equal_except_timing():
    materialise_graph, materialise_sdmx = _fertility_materialise()
    request = _fertility_request(
        ResolveOptions(include_observations=True, include_option_coverage=True)
    )
    memo = PartMemo()

    def _resolve() -> ResolveResponse:
        return offline_resolve(
            request,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            part_memo=memo,
        )

    cold = _resolve()
    warm = _resolve()

    assert cold.status == "definite"
    assert cold.parts[0].spec.resolved.observations is not None
    assert memo.stats()["hits"] == 1
    assert _without_timing(warm) == _without_timing(cold)


def test_a_part_whose_read_its_budget_cut_is_served_whole_and_not_stored(monkeypatch):
    """A read the promote's own fail-open budget cut leaves the region unmarked and its
    answer equal to one whose read answered, and the memo stores no region of the request,
    so the repeat resolves afresh."""
    materialise_graph, materialise_sdmx = _fertility_materialise()
    request = _fertility_request(ResolveOptions(include_observations=True))

    def _resolve(memo: PartMemo) -> ResolveResponse:
        return offline_resolve(
            request,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            part_memo=memo,
        )

    clean = _resolve(PartMemo())
    promote = resubmit_module._resolve_standard_promote
    fired: list[str] = []

    def cut_then_promote(*args, **kwargs):
        with fail_open_reads("promote read", budget_s=0.0):
            fired.append("promote read")
            raise TimeoutError("the promote read ran past its budget")
        return promote(*args, **kwargs)

    monkeypatch.setattr(resubmit_module, "_resolve_standard_promote", cut_then_promote)
    memo = PartMemo()
    cut = _resolve(memo)
    repeat = _resolve(memo)

    assert fired == ["promote read", "promote read"]
    assert _without_timing(cut) == _without_timing(repeat) == _without_timing(clean)
    assert memo.stats()["entries"] == 0


def test_a_streamed_hit_still_emits_its_trailing_observations_event():
    """The stored region holds no closure, so the hit binds this request's own and its
    observations read streams after the response as on the fresh run."""
    materialise_graph, materialise_sdmx = _fertility_materialise()
    request = _fertility_request(ResolveOptions(include_observations=True))
    memo = PartMemo()
    generation = FakeGeneration(token="gen-a")

    async def _stream() -> list:
        return [
            event
            async for event in resolve_events(
                request,
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(),
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                stream_slot_options=True,
                part_memo=memo,
                generation=generation,
            )
        ]

    cold = asyncio.run(_stream())
    warm = asyncio.run(_stream())

    assert memo.stats()["hits"] == 1
    assert [event.kind for event in warm] == [event.kind for event in cold]
    cold_observations = [e for e in cold if isinstance(e, ObservationsEvent)]
    warm_observations = [e for e in warm if isinstance(e, ObservationsEvent)]
    assert cold_observations
    assert warm_observations == cold_observations
    (cold_response,) = [e.response for e in cold if isinstance(e, ResponseEvent)]
    (warm_response,) = [e.response for e in warm if isinstance(e, ResponseEvent)]
    assert _without_timing(warm_response) == _without_timing(cold_response)


# ---------------------------------------------------------------------------
# The memo is bounded by bytes
# ---------------------------------------------------------------------------


def _region_of(message: str) -> RegionResult:
    """A no-data region weighing what its one warning serialises to."""
    return RegionResult(
        variable_text="x",
        status="no_data",
        specs=(),
        no_data_reason="no_observations",
        warnings=(Warning(code="part_restated", severity="info", message=message),),
        timing_by_step={},
    )


def test_a_region_over_the_entry_cap_is_served_and_not_kept():
    small, large = _region_of("a" * 10), _region_of("a" * 500)
    memo = PartMemo(max_bytes=10_000, max_entry_bytes=region_bytes(small))

    memo.put("gen-a", "small", small)
    memo.put("gen-a", "large", large)

    assert memo.get("gen-a", "small") is small
    assert memo.get("gen-a", "large") is None
    stats = memo.stats()
    assert (stats["entries"], stats["oversized"], stats["bytes"]) == (1, 1, region_bytes(small))


def _holding_members(count: int) -> RegionResult:
    """A no-data region whose wire part is one short warning, holding `count` served members
    and their observation entities, as a large role-bearing family's region does."""
    return dataclasses.replace(
        _region_of("a"),
        served_members=tuple(
            ArcsMemberFacts(arcs={"constraintProperties": [f"prop{i}"], "name": [f"sv {i}"]})
            for i in range(count)
        ),
        observation_entities={"recipient": [f"country/{i:03d}" for i in range(count)]},
    )


def test_a_region_is_weighed_by_everything_it_holds_beside_its_wire_part():
    """Two regions with the same wire part weigh apart by the members they hold, so the
    memo refuses the one whose members pass the per-entry cap."""
    few, many = _holding_members(1), _holding_members(2_000)
    memo = PartMemo(max_bytes=1 << 30, max_entry_bytes=10 * region_bytes(few))

    memo.put("gen-a", "few", few)
    memo.put("gen-a", "many", many)

    assert region_bytes(many) > 100 * region_bytes(few)
    assert memo.get("gen-a", "few") is few
    assert memo.get("gen-a", "many") is None
    assert memo.stats()["oversized"] == 1


def _profile_cache() -> FacetProfileCache:
    return FacetProfileCache(
        graph=FakeMintGraphReader(),
        availability=FakeSdmxClient(),
        executor=ThreadPoolExecutor(max_workers=1),
        reads=ThreadPoolExecutor(max_workers=1),
        generation=FakeGeneration(token="g1"),
        flight_timeout_s=5.0,
        maxsize=1,
        max_bytes=1,
    )


@pytest.mark.parametrize(
    "shared",
    [
        pytest.param(get_index, id="code_index"),
        pytest.param(get_measure_index, id="measure_index"),
        pytest.param(lambda: empty_coverage_snapshot().index, id="coverage_index"),
        pytest.param(_profile_cache, id="facet_profile_cache"),
    ],
)
def test_a_region_reaching_a_process_wide_object_is_weighed_by_its_own_heap(shared):
    """A role-bearing region reaches the coverage index through its served filter, and a
    region at one place the facet profile cache through its probes' pending breadth. The
    process holds each whether or not the memo keeps the region, so the weight leaves it
    out."""

    def holding(obj: object) -> RegionResult:
        return dataclasses.replace(_region_of("a"), observation_entities={"x": [obj]})

    assert region_bytes(holding(shared())) == region_bytes(holding(None))


def test_a_region_is_weighed_with_the_facet_profile_its_election_read():
    """The profile cache evicts, so a region can be the last holder of a profile whose
    breadth broke a tie."""
    places = frozenset(f"country/{i:04d}" for i in range(2_000))
    profile = FacetProfile(
        stat_var="Count_Person",
        candidates=(),
        breadth={"f": len(places)},
        default=(),
        places_by_facet={"f": places},
    )
    breadth = profile_breadth(profile, coverage=empty_coverage_snapshot().index)
    region = dataclasses.replace(_region_of("a"), observation_entities={"x": [breadth]})

    assert region_bytes(region) > sum(map(sys.getsizeof, places))


def test_weighing_stops_once_past_the_limit():
    many = _holding_members(2_000)
    limit = region_bytes(_holding_members(10))

    assert limit < region_bytes(many, limit=limit) < region_bytes(many) // 10


def test_the_total_bound_evicts_the_least_recently_used_region_by_bytes():
    regions = {name: _region_of(name * 100) for name in "abc"}
    size = region_bytes(regions["a"])
    memo = PartMemo(max_bytes=2 * size, max_entry_bytes=size)

    memo.put("gen-a", "a", regions["a"])
    memo.put("gen-a", "b", regions["b"])
    assert memo.get("gen-a", "a") is regions["a"]
    memo.put("gen-a", "c", regions["c"])

    assert memo.get("gen-a", "b") is None
    assert memo.get("gen-a", "a") is regions["a"]
    assert memo.get("gen-a", "c") is regions["c"]
    assert memo.stats()["bytes"] == 2 * size


def test_a_zero_byte_bound_turns_the_memo_off():
    memo = PartMemo(max_bytes=0)
    scope = PartMemoScope(
        memo,
        identity_version="spec1",
        request_reads=DegradedReads(),
        build_commit="b",
        today="2026-10-06",
        coverage=empty_coverage_snapshot(),
    )
    assert not scope.active


def test_stats_from_another_thread_waits_for_a_request_in_progress():
    # The timer runs inside `get`, after the request has entered the memo. From there it starts
    # `stats` on a second thread, the way the generation provider's refresh thread calls it, and
    # gives it 0.2 s to finish. `stats` expires entries through `len` and `currsize`, so it must
    # wait for the request instead of mutating the store under it.
    outcome: dict[str, bool] = {}
    caller = threading.get_ident()

    def timer() -> float:
        if threading.get_ident() == caller and "stats_ran_inside" not in outcome:
            reader = threading.Thread(target=memo.stats)
            reader.start()
            reader.join(timeout=0.2)
            outcome["stats_ran_inside"] = not reader.is_alive()
        return time.monotonic()

    memo = PartMemo(timer=timer)
    memo.get("stamp", "key")

    assert outcome == {"stats_ran_inside": False}


class _NoCallBinder(GeminiBinder):
    """A binder that fails the test when called."""

    async def bind(self, request, *, llm):
        raise AssertionError("an identity entry bound through the binder")


def test_an_identity_entry_makes_no_binder_call(monkeypatch):
    """The part memo holds identity-entry regions, which bind nothing, so the binder is not
    in its key (`part_memo_key`). An identity entry resolved under a binder that fails on
    any call still answers, and memoises."""
    monkeypatch.setattr(core, "configured_binder", lambda query: _NoCallBinder())
    graph = gender_fold_graph()
    memo = PartMemo()
    request = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[gender_entry("Female", "Count_Person_Female", window=None)]
        )
    )

    response = offline_resolve(
        request,
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=member_walk_reader(graph),
        part_memo=memo,
    )

    assert response.status == "definite"
    assert memo.stats()["entries"] == 1
