"""How Search decides an answer's members. For an identity the index does not decide, the mint's
walk settles them; a first answer whose walk does not run or settles nothing keeps the recalled
members under an uncacheable `membership_unverified` warning, and a resubmit, with no recalled
members, fails retryably.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
    elected_role_class_shape,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    entity_role_keys,
    shape_query,
)
from dfo_apis.search.families.values.walked_members import (
    MembershipAuthority,
    ResubmitWalk,
)
from dfo_apis.search.models.parts.warning_codes import MEMBERSHIP_UNVERIFIED
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.runtime.degraded_reads import fail_open_reads, recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.indexes.statvar_members.cache import (
    MemberEnumerator,
)
from dfo_data_tools.indexes.statvar_members.digest import (
    member_digest,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DEFAULT_MEMBER_CAP,
    Member,
    MemberGroup,
    five_tuple_from_identity,
)
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from search.engine.region import definition_reread
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.grounding import carrier_flag_warnings
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_context import PlaceContext
from search.engine.region.place_roles import PlaceRoles
from search.engine.region.state import EngineOptions, served_stat_vars
from search.engine.response_cache_keys import is_storable
from tests.apis.datasets._graph_doubles import FakeMintGraphReader, _FakeSubjectPage
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.search.support._builders import (
    bound_place_context,
    materialise_alternates,
    subject_place_roles,
)
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, member_walk_reader, offline_resolve
from tests.apis.search.test_place_scope_default import (
    DETECT_QUERY,
    EARTH_CHILDREN,
    TOTAL_AND_PART_NODES,
    FixedBindLLM,
    OpenSlotsBindLLM,
    scope_sdmx,
)
from tests.apis.search.test_place_scope_default import SV as _POPULATION
from tests.apis.search.test_place_scope_default import SV_FEMALE as _POPULATION_FEMALE
from tests.apis.search.test_place_scope_default import run as _run_place_less
from tests.apis.search.test_role_class_shapes import (
    BY_CREDITOR,
    BY_CREDITOR_GUARANTEED,
    DEBT_NODES,
    OBS,
    PLACES,
    RECIPIENT,
    TOTAL,
    TOTAL_GUARANTEED,
    BindLLM,
    debt_shape,
    one_role_coverage,
    role_node,
    walk_arcs,
    walk_reader,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_WDI = "dc/base/WorldDevelopmentIndicators"
_KENYA = {"Kenya": [DoorRole(axis="destination", span="Kenya")]}


class _FailingWalkReader(FakeMintGraphReader):
    def __init__(self, error: Exception, nodes: dict = DEBT_NODES) -> None:
        super().__init__(arcs={dcid: walk_arcs(node) for dcid, node in nodes.items()})
        self._error = error

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        raise self._error


class _TruncatedWalkReader(FakeMintGraphReader):
    def __init__(self) -> None:
        super().__init__(arcs={dcid: walk_arcs(node) for dcid, node in DEBT_NODES.items()})

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        page = super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )
        return _FakeSubjectPage(dcids=page.dcids, truncated=True)


UNSETTLED_WALKS = {
    "timeout": lambda: _FailingWalkReader(GraphDeadlineExceededError("the read timed out")),
    "graph_failure": lambda: _FailingWalkReader(GraphReadError("the graph returned HTTP 503")),
    "incomplete_enumeration": _TruncatedWalkReader,
    # A candidate a later read can settle settles nothing, as a failed read.
    "rereadable_undismissed": lambda: _VanishingWalkReader(TOTAL),
}

# A total population and its female part, with no flow role; the total dominates the part.
_UNSETTLED_POPULATION_WALKS = {
    "no_member_graph": lambda: None,
    "timeout": lambda: _FailingWalkReader(
        GraphDeadlineExceededError("the read timed out"), TOTAL_AND_PART_NODES
    ),
    "graph_failure": lambda: _FailingWalkReader(
        GraphReadError("the graph returned HTTP 503"), TOTAL_AND_PART_NODES
    ),
}


def debt_coverage() -> CoverageSnapshot:
    return one_role_coverage(DEBT_NODES, {f"{dcid}|country/KEN": OBS for dcid in DEBT_NODES})


def _arcs_graph() -> FakeGraph:
    return FakeGraph(nodes=DEBT_NODES, obs={}, detect={}, resolve={})


def run(recalled: list[str], *, member_graph: FakeMintGraphReader | None):
    query = "external debt stocks of Kenya"
    graph = FakeGraph(
        nodes={**PLACES, **DEBT_NODES},
        detect={query: {"svs": recalled, "cosine_scores": [0.9] * len(recalled)}},
        resolve={"Kenya": "country/KEN"},
        obs={f"{dcid}|country/KEN": OBS for dcid in DEBT_NODES},
    )
    return asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=["Kenya"],
            entity_roles=_KENYA,
            date_request=None,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=BindLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            coverage=debt_coverage(),
            options=EngineOptions(materialise_graph=member_graph),
        )
    )


def _resubmit(identity: BaseIdentity, *, member_graph: FakeMintGraphReader):
    graph = FakeGraph(
        nodes={**PLACES, **DEBT_NODES},
        detect={},
        resolve={"Kenya": "country/KEN"},
        obs={f"{dcid}|country/KEN": OBS for dcid in DEBT_NODES},
    )
    return resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=identity),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=debt_coverage(),
        options=EngineOptions(materialise_graph=member_graph),
    )


def _minted_members(identity: dict) -> list[str]:
    graph = walk_reader(DEBT_NODES)
    resolved = resolve_definition_members(
        MemberQuery(identity),
        spec_id="spec_membership",
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    return [shape.stat_var.removeprefix("dcid:") for shape in resolved.shapes]


def _codes(result) -> list[str]:
    return [warning.code for warning in result.warnings]


def _population_graph(*recalled: str) -> FakeGraph:
    return FakeGraph(
        nodes=TOTAL_AND_PART_NODES,
        detect={DETECT_QUERY: {"svs": list(recalled), "cosine_scores": [0.9] * len(recalled)}},
        resolve={},
        obs={
            f"{dcid}|country/A1": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 1}]
            for dcid in TOTAL_AND_PART_NODES
        },
        children=EARTH_CHILDREN,
    )


def _subject_only_shape(*members: str, posted: bool = False) -> ShapeDraft:
    (shape,) = derive_shapes(confirmed_svs=list(members), graph=_population_graph())
    return dataclasses.replace(shape, sv_arc_facts_complete=posted)


def test_a_walk_that_finds_more_of_the_samples_role_class_replaces_the_sample():
    shape = debt_shape(TOTAL_GUARANTEED)

    resolution = elected_role_class_shape(
        shape,
        shape_query(shape, [], ["destination"]),
        walks=RoleClassWalks(walk_reader(DEBT_NODES)),
        arcs_graph=_arcs_graph(),
    )

    assert resolution.authority is MembershipAuthority.AUTHORITATIVE
    assert set(resolution.value.sv_arc_facts or {}) == {TOTAL, TOTAL_GUARANTEED}
    assert resolution.value.label == "External debt stocks"


def test_the_answer_and_its_emitted_identity_mint_the_same_members():
    result = run([TOTAL_GUARANTEED], member_graph=walk_reader(DEBT_NODES))

    assert result.status == "definite"
    spec = result.specs[0]
    guarantee = next(
        slot for slot in spec.definition.identity.slots if slot.property == "guarantee"
    )
    assert guarantee.binding.state == "unbound"
    answered = [sv.ref.ref for sv in spec.resolved.members]
    assert answered == _minted_members(
        spec.definition.identity.model_dump(mode="json", exclude_none=True)
    )
    assert answered == [TOTAL]
    assert MEMBERSHIP_UNVERIFIED not in _codes(result)


@pytest.mark.parametrize(
    ("walk", "reason"),
    [
        ("timeout", "budget"),
        ("graph_failure", "read_failure"),
        ("incomplete_enumeration", "truncated"),
        ("undismissed", "undismissed"),
        ("rereadable_undismissed", "undismissed"),
    ],
)
def test_an_unsettled_walk_leaves_the_sample_and_says_so(walk, reason, caplog):
    caplog.set_level(logging.WARNING, logger="dfo_apis.search.families.values.measure_families")
    shape = debt_shape(BY_CREDITOR, BY_CREDITOR_GUARANTEED)
    reader = (
        _WithholdingWalkReader(BY_CREDITOR) if walk == "undismissed" else UNSETTLED_WALKS[walk]()
    )
    walks = RoleClassWalks(reader)

    with recording_degraded_reads() as lost:
        resolution = elected_role_class_shape(
            shape, shape_query(shape, [], ["destination"]), walks=walks, arcs_graph=_arcs_graph()
        )

    assert resolution.authority is MembershipAuthority.FAILED
    assert resolution.value is shape
    assert lost.degraded is (walk in ("timeout", "graph_failure"))
    logged = [
        (r.levelname, r.getMessage().split(" ")[1])
        for r in caplog.records
        if r.getMessage().startswith("role_class_walk_failed")
    ]
    assert logged == [("WARNING", f"reason={reason}")]


@pytest.mark.parametrize(("walk", "noted"), [("timeout", False), ("graph_failure", True)])
def test_a_walk_cut_by_a_fail_open_budget_notes_nothing(walk: str, noted: bool) -> None:
    shape = debt_shape(BY_CREDITOR, BY_CREDITOR_GUARANTEED)
    walks = RoleClassWalks(UNSETTLED_WALKS[walk]())

    with (
        request_deadline(time.monotonic() + 60),
        recording_degraded_reads() as lost,
        fail_open_reads("the walk", budget_s=0.0),
    ):
        resolution = elected_role_class_shape(
            shape, shape_query(shape, [], ["destination"]), walks=walks, arcs_graph=_arcs_graph()
        )

    assert resolution.authority is MembershipAuthority.FAILED
    assert lost.degraded is noted


def test_a_shape_with_no_walk_is_answered_from_its_sample():
    shape = debt_shape(BY_CREDITOR, BY_CREDITOR_GUARANTEED)

    resolution = elected_role_class_shape(shape, shape_query(shape, [], ["destination"]))

    assert resolution.authority is MembershipAuthority.SAMPLED
    assert resolution.value is shape


def test_a_failed_read_of_the_walked_familys_arcs_leaves_the_sample():
    shape = debt_shape(BY_CREDITOR, BY_CREDITOR_GUARANTEED)

    walks = RoleClassWalks(walk_reader(DEBT_NODES))

    with recording_degraded_reads() as lost:
        resolution = elected_role_class_shape(
            shape,
            shape_query(shape, [], ["destination"]),
            walks=walks,
            arcs_graph=FakeGraph(nodes={}, obs={}, detect={}, resolve={}, raise_on_call=True),
        )

    assert resolution.authority is MembershipAuthority.FAILED
    assert resolution.value is shape
    assert lost.degraded


@pytest.mark.parametrize("walk", list(UNSETTLED_WALKS))
def test_an_answer_whose_walk_settles_nothing_warns_and_is_not_cached(walk):
    result = run([TOTAL, TOTAL_GUARANTEED], member_graph=UNSETTLED_WALKS[walk]())

    assert result.status == "definite"
    assert result.degraded is (walk in {"timeout", "graph_failure"})
    (warning,) = [w for w in result.warnings if w.code == MEMBERSHIP_UNVERIFIED]
    base = offline_resolve(
        make_request("total population India"), materialise_graph=member_walk_reader()
    )
    assert is_storable(
        base,
        timed_out=False,
        degraded_leg=False,
        refused_at_build=frozenset(),
        skills_index_incomplete=False,
    )
    tainted = base.model_copy(
        update={"parts": [base.parts[0].model_copy(update={"warnings": [warning]})]}
    )
    assert not is_storable(
        tainted,
        timed_out=False,
        degraded_leg=False,
        refused_at_build=frozenset(),
        skills_index_incomplete=False,
    )


def test_an_answer_with_no_member_graph_warns():
    result = run([TOTAL, TOTAL_GUARANTEED], member_graph=None)

    assert result.status == "definite"
    assert MEMBERSHIP_UNVERIFIED in _codes(result)


def test_an_answer_whose_walk_settles_its_members_does_not_warn():
    result = run([TOTAL, TOTAL_GUARANTEED], member_graph=walk_reader(DEBT_NODES))

    assert result.status == "definite"
    assert MEMBERSHIP_UNVERIFIED not in _codes(result)


@pytest.mark.parametrize(
    ("walk", "failure"),
    [
        ("timeout", TimeoutError),
        ("graph_failure", GraphInfraError),
        ("rereadable_undismissed", GraphInfraError),
    ],
)
def test_a_resubmit_whose_walk_fails_fails_retryably(walk, failure):
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity

    with pytest.raises(failure):
        _resubmit(identity, member_graph=UNSETTLED_WALKS[walk]())


def test_a_resubmit_whose_family_is_past_the_ceiling_answers_scope_too_broad():
    """The first answer binds the position type every debt member asserts, and the total, whose one
    constraint it is, proves a truncated page complete, so the resubmit leaves the slot open.
    """
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    assert [slot.property for slot in identity.slots] == ["positionType"]
    identity = identity.model_copy(update={"slots": []})

    result = _resubmit(identity, member_graph=_TruncatedWalkReader())

    assert result.status == "unsupported"
    assert result.unsupported is not None
    assert (result.unsupported.code, result.unsupported.pointer) == (
        "scope_too_broad",
        "/definition/identity",
    )
    assert result.unsupported.definition["identity"] == identity.model_dump(
        mode="json", exclude_none=True
    )


class _WithholdingWalkReader(FakeMintGraphReader):
    def __init__(self, withheld: str) -> None:
        super().__init__(arcs={dcid: walk_arcs(node) for dcid, node in DEBT_NODES.items()})
        self._withheld = withheld

    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        arcs = super().node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )
        return {
            dcid: {**value, "statType": ()} if dcid == self._withheld and value else value
            for dcid, value in arcs.items()
        }


class _VanishingWalkReader(_WithholdingWalkReader):
    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        if list(dcids) == [self._withheld]:
            return {self._withheld: None}
        return super().node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )


@pytest.mark.parametrize("budget", [None, 0], ids=["read-alone-contradicts", "past-the-budgets"])
def test_a_resubmit_whose_walk_leaves_a_candidate_undismissed_refuses_as_the_mint_does(
    monkeypatch: pytest.MonkeyPatch, budget: int | None
):
    """Read alone, the candidate contradicts the reverse index, a settled read the mint refuses as
    final. Past the probe budgets it rests on a batch read the mint answers as retryable.
    """
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    if budget is not None:
        monkeypatch.setattr(
            "dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", budget
        )
        monkeypatch.setattr(
            "dfo_data_tools.indexes.statvar_members.enumerate.TWIN_PROBE_BUDGET", budget
        )

    if budget is not None:
        with pytest.raises(GraphInfraError):
            _resubmit(identity, member_graph=_WithholdingWalkReader(BY_CREDITOR))
        return
    result = _resubmit(identity, member_graph=_WithholdingWalkReader(BY_CREDITOR))

    assert (result.status, result.no_data_reason) == ("no_data", "variable_not_resolved")


def test_a_resubmit_whose_walk_settles_does_not_warn():
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity

    settled = _resubmit(identity, member_graph=walk_reader(DEBT_NODES))

    assert settled.status == "definite"
    assert not settled.degraded
    assert MEMBERSHIP_UNVERIFIED not in _codes(settled)


class _FullReadEnumerator:
    member_cap = DEFAULT_MEMBER_CAP

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def enumerate(self, **kwargs) -> MemberGroup:
        self.calls.append(kwargs)
        member = Member(stat_var=TOTAL, constraints={}, declared_roles=("debtor",))
        return MemberGroup(
            five_tuple=kwargs["five_tuple"],
            members=(member,),
            family=(TOTAL,),
            candidates_considered=1,
            candidate_cap=kwargs["subject_ceiling"],
            truncated=False,
            proven_complete=True,
            root_confirmed=True,
            full_read=True,
        )


def test_a_resubmit_walk_reads_unseeded_under_the_ceiling_and_its_full_read_deadline():
    enumerator = _FullReadEnumerator()
    walks = RoleClassWalks(
        walk_reader(DEBT_NODES),
        enumerator=cast(MemberEnumerator, enumerator),
        resubmit=ResubmitWalk(subject_ceiling=20_000, full_read_deadline=1_090.0),
    )

    resolution = walks.family(
        shape_query(debt_shape(), [], ["destination"]), (BY_CREDITOR,), deadline=1_045.0
    )

    (call,) = enumerator.calls
    assert (call["extra_candidates"], call["subject_ceiling"]) == ((), 20_000)
    assert (call["deadline"], call["full_read_deadline"]) == (1_045.0, 1_090.0)
    assert resolution.value is not None
    assert resolution.value.bound == 1_090.0


class _FailingEnumerator:
    member_cap = DEFAULT_MEMBER_CAP

    def __init__(self) -> None:
        self.calls = 0

    def enumerate(self, **kwargs) -> MemberGroup:
        self.calls += 1
        raise GraphReadError("the graph returned HTTP 503")


def test_a_resubmit_walk_whose_read_failed_raises_again_without_walking():
    enumerator = _FailingEnumerator()
    walks = RoleClassWalks(
        walk_reader(DEBT_NODES),
        enumerator=cast(MemberEnumerator, enumerator),
        resubmit=ResubmitWalk(subject_ceiling=20_000, full_read_deadline=None),
    )
    query = shape_query(debt_shape(), [], ["destination"])

    raised = []
    for _ in range(2):
        with pytest.raises(GraphInfraError) as excinfo:
            walks.family(query, (), deadline=None)
        raised.append(excinfo.value)

    assert enumerator.calls == 1
    first, second = raised
    assert second is not first
    assert (type(second), second.args) == (type(first), first.args)


def test_a_resubmit_whose_walk_ran_the_full_read_moves_its_deadline_to_the_full_read_bound():
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    walks = RoleClassWalks(
        walk_reader(DEBT_NODES),
        enumerator=cast(MemberEnumerator, _FullReadEnumerator()),
        resubmit=ResubmitWalk(subject_ceiling=20_000, full_read_deadline=1_090.0),
    )
    state = SimpleNamespace(
        inp=DefinitionPayload(identity=identity),
        deadline=1_045.0,
        role_class_walks=walks,
        variable_text="external debt stocks",
    )

    elected = definition_reread._elected_members(cast(_DefinitionState, state))

    assert elected == [TOTAL]
    assert state.deadline == 1_090.0


@pytest.mark.parametrize("full_read", [False, True], ids=["first_page", "full_read"])
def test_a_resubmits_region_reads_to_the_bound_its_walk_ran_to(
    monkeypatch: pytest.MonkeyPatch, full_read: bool
):
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    enumerator = _FullReadEnumerator() if full_read else MemberEnumerator()
    monkeypatch.setattr(
        "dfo_apis.search.families.values.bound_values.shared_enumerator", lambda: enumerator
    )
    graph = FakeGraph(
        nodes={**PLACES, **DEBT_NODES},
        detect={},
        resolve={"Kenya": "country/KEN"},
        obs={f"{dcid}|country/KEN": OBS for dcid in DEBT_NODES},
    )
    deadline = time.monotonic() + 30

    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=identity),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=debt_coverage(),
        options=EngineOptions(materialise_graph=walk_reader(DEBT_NODES), deadline=deadline),
        full_read_deadline=deadline + 45,
    )

    assert region.status == "definite"
    assert region.reads_deadline == (deadline + 45 if full_read else deadline)


def test_a_resubmits_walk_is_named_by_the_posted_identitys_spec_id(
    monkeypatch: pytest.MonkeyPatch,
):
    spec = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0]
    enumerator = _FullReadEnumerator()
    monkeypatch.setattr(
        "dfo_apis.search.families.values.bound_values.shared_enumerator", lambda: enumerator
    )

    _resubmit(spec.definition.identity, member_graph=walk_reader(DEBT_NODES))

    assert [call["spec_id"] for call in enumerator.calls] == [spec.spec_id]


def test_a_resubmit_dropping_a_group_for_a_failed_read_is_degraded():
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    groups = {"destination": EntityGroup(ref="testonia", label="Testonia")}

    class _GroupReadFails(FakeGraph):
        def node_subjects_many(self, *args, **kwargs):
            raise GraphInfraError("members read failed")

    graph = _GroupReadFails(
        nodes={**PLACES, **DEBT_NODES},
        detect={},
        resolve={"Kenya": "country/KEN"},
        obs={f"{dcid}|country/KEN": OBS for dcid in DEBT_NODES},
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=identity, entity_groups=groups),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=debt_coverage(),
        options=EngineOptions(materialise_graph=walk_reader(DEBT_NODES)),
    )

    assert region.status == "definite"
    assert region.degraded
    assert region.specs[0].resolved.entity_groups is None


def test_a_resubmit_leaving_the_guarantee_open_answers_the_total_the_mint_serves():
    identity = (
        run([TOTAL_GUARANTEED], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    )

    result = _resubmit(identity, member_graph=walk_reader(DEBT_NODES))

    assert result.status == "definite"
    (spec,) = result.specs
    assert spec.definition.identity == identity
    answered = [sv.ref.ref for sv in spec.resolved.members]
    assert answered == _minted_members(identity.model_dump(mode="json", exclude_none=True))
    assert answered == [TOTAL]
    assert MEMBERSHIP_UNVERIFIED not in _codes(result)


@pytest.mark.parametrize("posted", [False, True])
def test_a_walk_that_finds_the_total_of_a_subject_only_part_replaces_the_part(posted):
    shape = _subject_only_shape(_POPULATION_FEMALE, posted=posted)

    resolution = elected_role_class_shape(
        shape,
        shape_query(shape, [], []),
        walks=RoleClassWalks(member_walk_reader(_population_graph())),
        arcs_graph=_population_graph(),
    )

    assert resolution.authority is MembershipAuthority.AUTHORITATIVE
    assert set(resolution.value.sv_arc_facts or {}) == {_POPULATION, _POPULATION_FEMALE}
    assert resolution.value.sv_arc_facts_complete is posted
    assert served_stat_vars(resolution.value, [], RoleKeys()) == [_POPULATION]


def test_a_walked_family_keeps_the_order_of_the_members_the_shape_held():
    """Later readers rank a shape's members by their order."""
    shape = _subject_only_shape(_POPULATION_FEMALE)

    resolution = elected_role_class_shape(
        shape,
        shape_query(shape, [], []),
        walks=RoleClassWalks(member_walk_reader(_population_graph())),
        arcs_graph=_population_graph(),
    )

    assert list(resolution.value.sv_arc_facts or {}) == [_POPULATION_FEMALE, _POPULATION]


def test_a_shape_with_an_unresolved_denominator_is_walked_under_its_identitys_five_tuple():
    shape = dataclasses.replace(
        _subject_only_shape(_POPULATION), meas_denom_dcid="PerCapita", meas_denom_unresolved=True
    )
    identity = {
        "kind": "statvar_schema",
        "population_type": shape.pop_type_dcid,
        "measured_property": shape.meas_prop_dcid,
        "stat_type": shape.stat_type_dcid,
        "measurement_denominator": {"unresolved": True},
    }

    assert shape_query(shape, [], ()).five_tuple == five_tuple_from_identity(identity)


def test_a_posted_set_that_is_the_walked_family_is_kept():
    shape = _subject_only_shape(_POPULATION, _POPULATION_FEMALE, posted=True)

    resolution = elected_role_class_shape(
        shape,
        shape_query(shape, [], []),
        walks=RoleClassWalks(member_walk_reader(_population_graph())),
        arcs_graph=_population_graph(),
    )

    assert (resolution.value, resolution.authority) == (
        shape,
        MembershipAuthority.AUTHORITATIVE,
    )


@pytest.mark.parametrize(
    "llm",
    [FixedBindLLM(), OpenSlotsBindLLM("gender")],
    ids=["slot-left-out", "slot-drafted-unbound"],
)
@pytest.mark.parametrize("walk", list(_UNSETTLED_POPULATION_WALKS))
def test_a_subject_only_answer_whose_walk_settles_nothing_answers_its_recall_and_warns(walk, llm):
    graph = _population_graph(_POPULATION_FEMALE)

    result = _run_place_less(
        graph=graph,
        llm=llm,
        sdmx=scope_sdmx(graph),
        materialise_graph=_UNSETTLED_POPULATION_WALKS[walk](),
    )

    assert result.status == "definite"
    assert [sv.ref.ref for sv in result.specs[0].resolved.members] == [_POPULATION_FEMALE]
    assert MEMBERSHIP_UNVERIFIED in _codes(result)


def test_a_sampled_claim_the_walked_family_confirms_states_the_members_the_mint_serves():
    graph = _population_graph(_POPULATION_FEMALE)
    member_graph = member_walk_reader(graph, stat_vars=[_POPULATION_FEMALE])

    result = _run_place_less(
        graph=graph,
        llm=OpenSlotsBindLLM("gender"),
        sdmx=scope_sdmx(graph),
        materialise_graph=member_graph,
    )

    assert result.status == "definite", result.no_data_reason
    (spec,) = result.specs
    assert [sv.ref.ref for sv in spec.resolved.members] == [_POPULATION_FEMALE]
    assert MEMBERSHIP_UNVERIFIED not in _codes(result)
    minted = resolve_definition_members(
        MemberQuery(spec.definition.identity.model_dump(mode="json", exclude_none=True)),
        spec_id=spec.spec_id,
        graph=member_graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    assert [shape.stat_var.removeprefix("dcid:") for shape in minted.shapes] == [_POPULATION_FEMALE]
    assert spec.resolved.shape.member_digest == member_digest([_POPULATION_FEMALE])


def test_a_claim_every_held_member_asserts_binds_though_the_walk_reaches_further(
    bind_catalogue,
):
    """The claim stands on the held family, so the walk settles the female part under it, although a
    walk with `gender` open would reach the total.
    """
    graph = _population_graph(_POPULATION_FEMALE)
    arcs = {_POPULATION_FEMALE: TOTAL_AND_PART_NODES[_POPULATION_FEMALE]["arcs"]}
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_WDI, BASE)],
            base_variables={dcid: ([_WDI], []) for dcid in arcs},
            arcs=build_arc_tables(dfo={}, base=arcs, schema={}),
        )
    )
    member_graph = member_walk_reader(graph, stat_vars=[_POPULATION, _POPULATION_FEMALE])

    result = _run_place_less(
        graph=graph,
        llm=OpenSlotsBindLLM("gender"),
        sdmx=scope_sdmx(graph),
        materialise_graph=member_graph,
    )

    assert result.status == "definite", result.no_data_reason
    (spec,) = result.specs
    (gender,) = [slot for slot in spec.definition.identity.slots if slot.property == "gender"]
    assert gender.binding.model_dump(mode="json") == {"state": "value", "ref": "Female"}
    assert [sv.ref.ref for sv in spec.resolved.members] == [_POPULATION_FEMALE]


def _role_keys(place: PlaceContext) -> RoleKeys:
    return entity_role_keys(place.roles.resolved_entities, open_axes=place.roles.open_axes)


def _alternates(
    member_graph: FakeMintGraphReader,
    shape: ShapeDraft | None = None,
    *,
    nodes: dict = DEBT_NODES,
):
    roles = PlaceRoles(
        destination_dcids=["country/KEN"],
        origin_dcids=[],
        resolved_entities={"financingRecipient": ["country/KEN"]},
        roles=[("country/KEN", "destination")],
        where_dcids=["country/KEN"],
        obs_destination_dcid="country/KEN",
    )
    return materialise_alternates(
        [shape if shape is not None else debt_shape(TOTAL, TOTAL_GUARANTEED)],
        places=[bound_place_context(roles, "country/KEN")],
        elected_bindings=[],
        elected_has_data=False,
        named_place_dcids=["country/KEN"],
        graph=FakeGraph(
            nodes={**PLACES, **nodes},
            detect={},
            resolve={},
            obs={f"{dcid}|country/KEN": OBS for dcid in nodes},
        ),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        date_request=None,
        coverage=one_role_coverage(nodes, {f"{dcid}|country/KEN": OBS for dcid in nodes}),
        role_class_walks=RoleClassWalks(member_graph),
    )


@pytest.mark.parametrize("walk", ["timeout", "graph_failure"])
def test_an_alternate_whose_walk_settles_nothing_carries_the_flag(walk):
    (settled,), _ = _alternates(walk_reader(DEBT_NODES))
    (unsettled,), _ = _alternates(UNSETTLED_WALKS[walk]())

    assert settled.mat.membership_unverified is False
    assert unsettled.mat.membership_unverified is True
    warnings = carrier_flag_warnings(
        role_declaration_unverified=False,
        open_origin_defaulted=False,
        membership_unverified=unsettled.mat.membership_unverified,
    )
    assert [warning.code for warning in warnings] == [MEMBERSHIP_UNVERIFIED]


def test_an_alternate_whose_truncated_walk_a_root_proves_complete_is_settled():
    (proven,), _ = _alternates(_TruncatedWalkReader())

    assert proven.mat.membership_unverified is False


def test_an_alternate_a_settled_walk_narrows_is_scoped_and_answered_over_the_walked_family():
    shape = debt_shape(BY_CREDITOR_GUARANTEED, BY_CREDITOR, TOTAL_GUARANTEED, TOTAL)

    (answered,), _ = _alternates(walk_reader(DEBT_NODES), shape)

    assert served_stat_vars(answered.shape, answered.bindings, _role_keys(answered.place)) == [
        TOTAL_GUARANTEED
    ]
    assert answered.mat.sv_dcids == [TOTAL_GUARANTEED]
    assert set(answered.shape.sv_arc_facts or {}) == {TOTAL_GUARANTEED}


_TOTAL_PRIVATE = "Debt_Total_Private"
_PRIVATE_NODES = {
    **DEBT_NODES,
    _TOTAL_PRIVATE: role_node(
        "Private external debt stocks",
        RECIPIENT,
        positionType="AmountOutstanding",
        guarantee="Private",
    ),
}


@pytest.mark.parametrize("walk", ["timeout", "graph_failure"])
def test_an_alternate_whose_walk_settles_nothing_is_scoped_over_the_members_it_answers(walk):
    (shape,) = derive_shapes(
        confirmed_svs=[TOTAL_GUARANTEED, _TOTAL_PRIVATE],
        graph=FakeGraph(nodes=_PRIVATE_NODES, obs={}, detect={}, resolve={}),
    )

    (answered,), _ = _alternates(UNSETTLED_WALKS[walk](), shape, nodes=_PRIVATE_NODES)

    assert answered.mat.membership_unverified is True
    assert answered.mat.sv_dcids == [TOTAL_GUARANTEED]
    assert served_stat_vars(answered.shape, answered.bindings, _role_keys(answered.place)) == [
        TOTAL_GUARANTEED
    ]


def _population_alternate(reader: FakeMintGraphReader, *members: str):
    graph = _population_graph()
    (candidate,), _ = materialise_alternates(
        [_subject_only_shape(*(members or (_POPULATION_FEMALE,)))],
        places=[bound_place_context(subject_place_roles(), "country/A1")],
        elected_bindings=[],
        elected_has_data=False,
        named_place_dcids=[],
        graph=graph,
        sdmx=scope_sdmx(graph),
        date_request=None,
        coverage=empty_coverage_snapshot(),
        role_class_walks=RoleClassWalks(reader),
    )
    return candidate


def test_an_offered_alternate_that_declares_no_flow_role_is_walked_and_flagged_like_a_role_bearing_one():
    settled = member_walk_reader(_population_graph())

    walked = _population_alternate(settled)
    unsettled = _population_alternate(_UNSETTLED_POPULATION_WALKS["graph_failure"]())

    assert settled.calls["node_subjects"] == 1
    assert walked.mat.membership_unverified is False
    assert unsettled.mat.membership_unverified is True


def test_an_offered_alternate_listing_a_member_the_mint_does_not_serve_answers_the_walked_family():
    candidate = _population_alternate(
        member_walk_reader(_population_graph()), _POPULATION, _POPULATION_FEMALE
    )

    assert candidate.mat.sv_dcids == [_POPULATION]
    assert candidate.mat.membership_unverified is False
