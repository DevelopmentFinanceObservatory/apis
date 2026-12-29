"""Pins what one resubmitted identity resolves to, and which of those regions a cache may keep."""

from __future__ import annotations

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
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
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_apis.search.runtime.errors import GraphInfraError
from search.engine import core
from search.engine.region import resubmit as resubmit_module
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.result import RegionResult
from search.engine.region.state import EngineOptions
from search.engine.response_cache_keys import is_region_storable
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
from tests.apis.search.test_resubmit_entity_groups import CONFIRMED, NODE, TRIANGLE, nodes
from tests.apis.search.test_resubmit_entity_groups import OBS as _TRIANGLE_OBS
from tests.apis.search.test_resubmit_entity_groups import group_identity as _triangle_identity
from tests.apis.search.test_role_class_shapes import DEBT_NODES, OBS, TOTAL, walk_reader
from tests.fixtures import FakeGraph, _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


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


@pytest.mark.parametrize("group_read_fails", [False, True], ids=["settled", "group-read-failed"])
def test_a_region_that_swallowed_a_failed_read_is_not_storable(group_read_fails):
    _, region = _edited_debt_resubmit(walk_reader(DEBT_NODES), group_read_fails=group_read_fails)

    assert region.warnings == ()
    assert region.degraded is group_read_fails
    assert is_region_storable(region, refused_at_build=frozenset()) is not group_read_fails


@pytest.mark.parametrize(
    ("walk", "error"), [("timeout", TimeoutError), ("graph_failure", GraphInfraError)]
)
def test_a_walk_that_fails_raises(walk, error):
    """A resubmit refuses a walk past its deadline (504) or a failed walk read (503)."""
    with pytest.raises(error):
        _edited_debt_resubmit(UNSETTLED_WALKS[walk]())


def _without_timing(response: ResolveResponse) -> dict:
    """The response's wire form less what describes one run: its trace, timing and usage."""
    document = response.model_dump(mode="json")
    for key in ("trace_id", "timing_ms", "llm_usage"):
        document["diagnostics"].pop(key, None)
    for part in document.get("parts", []):
        part.pop("timing_ms", None)
    return document


@pytest.mark.parametrize("grouped_first", [True, False], ids=["group_then_none", "none_then_group"])
def test_one_identity_posted_with_and_without_a_group_gets_an_answer_for_each(grouped_first):
    """The same identity posted with a graph-confirmed group and with none: the grouped post serves the group on `resolved.entity_groups`
    and the other serves none."""
    spec_id, identity = _triangle_identity(TRIANGLE)
    graph = FakeGraph(nodes=nodes(TRIANGLE), obs=_TRIANGLE_OBS)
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
        )
        (part,) = response.parts
        assert part.spec.spec_id == spec_id
        served.append(part.spec.resolved.entity_groups)

    assert served == ([CONFIRMED, None] if grouped_first else [None, CONFIRMED])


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


def test_a_part_whose_read_its_budget_cut_is_served_whole(monkeypatch):
    """A read the promote's own fail-open budget cut leaves the region unmarked and its
    answer equal to one whose read answered."""
    materialise_graph, materialise_sdmx = _fertility_materialise()
    request = _fertility_request(ResolveOptions(include_observations=True))

    def _resolve() -> ResolveResponse:
        return offline_resolve(
            request,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )

    clean = _resolve()
    promote = resubmit_module._resolve_standard_promote
    fired: list[str] = []

    def cut_then_promote(*args, **kwargs):
        with fail_open_reads("promote read", budget_s=0.0):
            fired.append("promote read")
            raise TimeoutError("the promote read ran past its budget")
        return promote(*args, **kwargs)

    monkeypatch.setattr(resubmit_module, "_resolve_standard_promote", cut_then_promote)
    cut = _resolve()

    assert fired == ["promote read"]
    assert _without_timing(cut) == _without_timing(clean)


class _NoCallBinder(GeminiBinder):
    """A binder that fails the test when called."""

    async def bind(self, request, *, llm):
        raise AssertionError("an identity entry bound through the binder")


def test_an_identity_entry_makes_no_binder_call(monkeypatch):
    """An identity entry resolved under a binder that fails on any call still answers."""
    monkeypatch.setattr(core, "configured_binder", lambda query: _NoCallBinder())
    graph = gender_fold_graph()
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
    )

    assert response.status == "definite"
