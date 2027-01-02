"""The house-policy step at `_phase_bind`: the rated pool, one run per electing bind call, the
drafts a moved election keeps, and the `bind_decision` line.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import httpx
import httpx2
import pytest
from pydantic import SecretStr

from dfo_apis.search.binding import bind as bind_module
from dfo_apis.search.binding.bind import (
    _MEASURING_BIND_SYSTEM_PROMPT,
    ShapeRating,
    _UniversalBindOutput,
    bind_schema,
    bind_universal,
    ground_bind_output,
    rank_elected,
)
from dfo_apis.search.binding.binders.base import BindRequest, BindResult, PolicyContractError
from dfo_apis.search.binding.binders.election import held_on_move, reelect
from dfo_apis.search.binding.binders.gemini import (
    decision as gemini_decision,
)
from dfo_apis.search.binding.binders.gemini.binder import (
    RATED_POOL_FRACTION,
    GeminiBinder,
    rated_pool,
    shape_ratings,
    with_valid_requested_all,
)
from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers
from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyPool
from dfo_apis.search.binding.binders.house_policy import context_of as policy_context_of
from dfo_apis.search.binding.binders.house_policy import shape_facts as policy_shape_facts
from dfo_apis.search.binding.binders.jev import binder as jev_module
from dfo_apis.search.binding.binders.jev.binder import JevBinder
from dfo_apis.search.families.shape import Pool, ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.measure_election import shape_vocabulary
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.models.request import Operation
from dfo_apis.search.reading.frame import Frame, door_frame
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    QualifierMatch,
    declared_measures_named,
)
from dfo_apis.search.reading.matches.quantity import NamedDenominator
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.render.facts.departure_fact import UndirectedReading
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.runtime.clients import (
    jev_client,
)
from dfo_apis.search.runtime.clients.jev_client import (
    CircuitBreaker,
    JevError,
    JevResponse,
    JevUsage,
    build_client,
)
from dfo_apis.search.runtime.clients.llm_clients import UNCOUNTED_CALLS, SupportsLLM
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    note_degraded_read,
    note_unsettled_scope,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import LLMOutputRefused
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.entry.parsed_fields import purpose_qualifier
from search.engine.region import phase_election, phase_rank_bind
from search.engine.region.admissibility import rule_four_verdicts
from search.engine.region.decisions import PartyReadingWithdrawn
from search.engine.region.phase_rank_bind import _elected_index, _HousePolicyStep, _phase_bind
from search.engine.region.state import ResolveState
from tests.apis.search.binding.test_bind import EDUCATION_AMOUNT, EDUCATION_LEAVES
from tests.apis.search.support._binders import FakeAsk
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._index_slots import query_qualifiers

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_HOUSE = get_index().house_defaults()
_AID_TYPE = SlotKeyDraft(axis="how", property_dcid="dac2aAidType", label="aid type")
_CHANNEL = SlotKeyDraft(axis="how", property_dcid="crsChannel", label="channel")


def _shape(
    shape_id: str,
    *slots: SlotKeyDraft,
    taxonomy: Mapping[str, list[str]] | None = None,
    datasets: tuple[str, ...] | None = None,
    population_type: str = "FinancialFlow",
    measured_property: str = "amount",
) -> ShapeDraft:
    return ShapeDraft(
        shape_id=shape_id,
        label=shape_id,
        pop_type_dcid=population_type,
        meas_prop_dcid=measured_property,
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=slots,
        slot_taxonomy=dict(taxonomy or {}),
        datasets=datasets,
    )


_DAC2A = _shape(
    "dac2a",
    _AID_TYPE,
    taxonomy={"how:dac2aAidType": ["DAC2aAidTypeODA"]},
    datasets=(_HOUSE["recipient"],),
)
_CRS = _shape(
    "crs",
    _CHANNEL,
    taxonomy={"how:crsChannel": ["ChannelA", "ChannelB"]},
    datasets=(_HOUSE["sector"],),
)
_DAC1 = _shape("dac1", datasets=(_HOUSE["donor"],))


def _value(prop: str, value: str, evidence: str = "mentioned") -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how", property_dcid=prop, kind="value", value_dcids=[value], evidence=evidence
    )


_SOLE_AID_TYPE = _value("dac2aAidType", "DAC2aAidTypeODA", "sole_option")


def _reply(
    chosen: int, *bindings: SlotBindingDraft, rated: Sequence[int] = (), **fields: object
) -> _UniversalBindOutput:
    return _UniversalBindOutput(
        chosen_shape_index=chosen,
        bindings=list(bindings),
        measuring=[ShapeRating(index=i, rating=1.0) for i in rated],
        **fields,
    )


class _StubLLM:
    def __init__(self, reply: _UniversalBindOutput | None) -> None:
        self.reply = reply

    async def generate_structured(self, *, prompt, system, schema):
        if self.reply is None:
            raise LLMOutputRefused("response.parsed is None")
        return self.reply, None


def _frame(places: Mapping[str, tuple[str, ...]]) -> Frame:
    return door_frame(
        door="parsed",
        variable="aid",
        entities=list(places),
        entity_roles={
            name: [DoorRole(axis=axis, span=name) for axis in axes] for name, axes in places.items()
        },
        member_entities=frozenset(),
        pins={},
        date_request=None,
        unit_text=None,
        scope=None,
        operations=(),
        open_axes=frozenset(),
    )


_TO_UGANDA = _frame({"Uganda": ("destination",)})
_NO_PLACE = _frame({})

_EDUCATION = QualifierMatch(
    code_system="crsPurpose",
    code_dcid="CRSPurpose110",
    label="education",
    source="label",
    matched_text="education",
)


def _bind(
    shapes: list[ShapeDraft],
    reply: _UniversalBindOutput,
    *,
    frame: Frame,
    admitted_qualifiers: Sequence[tuple[QualifierMatch, ...]] = (),
) -> BindResult:
    qualifiers = list(admitted_qualifiers) or [() for _ in shapes]
    step = _HousePolicyStep(
        shapes=shapes,
        frame=frame,
        admitted_qualifiers=qualifiers,
        availability=[],
        code_index=get_index(),
    )
    request = BindRequest(
        variable="aid",
        shapes=shapes,
        admitted_qualifiers=qualifiers,
        frame=frame,
        query_text=None,
        apply_policies=step,
    )
    result, _usage = asyncio.run(GeminiBinder().bind(request, llm=_StubLLM(reply)))
    assert step.calls == 1
    return result


def test_the_bind_s_own_step_chooses_no_dataset():
    shapes = [_DAC2A, _CRS, _DAC1]
    reply = _reply(0, _SOLE_AID_TYPE, also_plausible=[1, 2], rated=(0, 1, 2))

    result = _bind(shapes, reply, frame=_TO_UGANDA, admitted_qualifiers=[(), (_EDUCATION,), ()])

    assert result.policy_pool == PolicyPool(measuring=(0, 1, 2))
    assert result.policy_choice is not None
    assert (result.policy_choice.survivor, result.policy_choice.fired) == (0, ())
    assert result.output.chosen_shape_index == 0


_US_TO_KENYA = _frame({"United States": ("origin",), "Kenya": ("destination",)})


_OUTPUT = _shape("output", population_type="EconomicActivity")
_VALUE_ADDED = _shape(
    "value_added", population_type="EconomicProduction", measured_property="valueAdded"
)
_GRANT_EQUIVALENT = _shape("grant_equivalent", measured_property="grantEquivalent")


def test_where_no_policy_fires_the_reply_is_gemini_s():
    shapes = [_DAC2A, _CRS, _DAC1]
    reply = _reply(2, also_plausible=[0, 1], rated=(0, 1, 2))

    result = _bind(shapes, reply, frame=_NO_PLACE)

    assert result.policy_pool == PolicyPool(measuring=(2, 0, 1))
    assert result.policy_choice is not None and result.policy_choice.fired == ()
    direct, _usage = asyncio.run(
        bind_universal("aid", shapes, frame=_NO_PLACE, llm=_StubLLM(reply))
    )
    assert result.output == direct


_FLOW = SlotKeyDraft(axis="how", property_dcid="flowKind", label="flow kind")


def _rated_alike(shapes: Sequence[ShapeDraft], reply: _UniversalBindOutput) -> PolicyPool:
    pool, _holds = rated_pool(shapes, reply, dict.fromkeys(range(len(shapes)), 1.0))
    return pool


def test_the_pool_admits_a_shape_only_with_a_slot_for_each_mentioned_value():
    shapes = [_CRS, _DAC2A, _DAC1]
    channel = _value("crsChannel", "ChannelA")
    open_channel = SlotBindingDraft(axis="how", property_dcid="crsChannel", kind="unbound")
    grants = _shape("grants", _FLOW, taxonomy={"how:flowKind": ["Grant", "Loan"]})
    loans = _shape("loans", _FLOW, taxonomy={"how:flowKind": ["Loan"]})
    both = _shape("both", _FLOW, taxonomy={"how:flowKind": ["Loan", "Grant"]})

    assert _rated_alike(shapes, _reply(0, channel)).measuring == (0,)
    assert _rated_alike([grants, loans, both], _reply(0, _value("flowKind", "Grant"))) == (
        PolicyPool(measuring=(0, 2))
    )
    assert _rated_alike(shapes, _reply(1, _SOLE_AID_TYPE)).measuring == (1, 0, 2)
    assert _rated_alike(shapes, _reply(0, open_channel)).measuring == (0, 1, 2)
    every_flow = SlotBindingDraft(
        axis="how", property_dcid="flowKind", kind="unbound", evidence="requested_all"
    )
    assert _rated_alike([grants, loans, both], _reply(0, every_flow)).measuring == (0, 2)
    assert _rated_alike(shapes, _reply(0, _value("crsChannel", "ChannelA", "sole_option"))) == (
        PolicyPool(measuring=(0, 1, 2))
    )


_PURPOSE = SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="purpose")
_EVERY_PURPOSE = SlotBindingDraft(
    axis="how", property_dcid="crsPurpose", kind="unbound", evidence="requested_all"
)


@pytest.mark.parametrize(
    ("grant_equivalent_codes", "pool"),
    [
        pytest.param(EDUCATION_LEAVES, (0, 1), id="the-leaves-the-rollups-cover"),
        pytest.param(EDUCATION_LEAVES[1:], (0,), id="missing-a-leaf"),
    ],
)
def test_a_slot_asked_for_in_full_is_held_by_the_leaves_its_rollups_cover(
    grant_equivalent_codes: list[str], pool: tuple[int, ...]
):
    amount = _shape("amount", _PURPOSE, taxonomy={"how:crsPurpose": EDUCATION_AMOUNT})
    grant_equivalent = _shape(
        "grant_equivalent",
        _PURPOSE,
        taxonomy={"how:crsPurpose": grant_equivalent_codes},
        measured_property="grantEquivalent",
    )

    reply = _reply(0, _EVERY_PURPOSE)

    assert _rated_alike([amount, grant_equivalent], reply).measuring == pool


def test_grant_aid_to_uganda_keeps_the_crs_shape_whose_slot_holds_the_grant():
    crs = _shape(
        "crs", _FLOW, taxonomy={"how:flowKind": ["Grant", "Loan"]}, datasets=(_HOUSE["sector"],)
    )
    dac2a = _shape(
        "dac2a", _FLOW, taxonomy={"how:flowKind": ["Loan"]}, datasets=(_HOUSE["recipient"],)
    )

    reply = _reply(0, _value("flowKind", "Grant"), rated=(0, 1))

    result = _bind([crs, dac2a], reply, frame=_TO_UGANDA)

    assert result.policy_pool == PolicyPool(measuring=(0,))
    assert result.output.chosen_shape_index == 0
    assert [(b.property_dcid, b.value_dcids) for b in result.output.bindings] == [
        ("flowKind", ["Grant"])
    ]


def test_a_moved_election_keeps_only_the_drafts_the_new_shape_holds():
    sole = SlotKeyDraft(axis="how", property_dcid="soleKind", label="sole kind")
    old = _shape(
        "old",
        _FLOW,
        sole,
        _AID_TYPE,
        taxonomy={
            "how:flowKind": ["Grant"],
            "how:soleKind": ["Only"],
            "how:dac2aAidType": ["DAC2aAidTypeODA"],
        },
    )
    new = _shape(
        "new", _FLOW, sole, taxonomy={"how:flowKind": ["Grant", "Loan"], "how:soleKind": ["Only"]}
    )
    other = replace(
        new, shape_id="other", slot_taxonomy={"how:flowKind": ["Grant"], "how:soleKind": ["Else"]}
    )
    grant = _value("flowKind", "Grant")
    output = _reply(
        0, grant, _value("soleKind", "Only", "sole_option"), _SOLE_AID_TYPE, also_plausible=[1, 2]
    )

    def moved_to(index: int) -> _UniversalBindOutput:
        choice = PolicyChoice(
            survivor=index, fired=("default_dataset",), dropped=frozenset({0}), facts=()
        )
        return reelect(output, choice, [old, new, other])

    assert moved_to(1).chosen_shape_index == 1
    assert [(b.property_dcid, b.value_dcids) for b in moved_to(1).bindings] == [
        ("flowKind", ["Grant"]),
        ("soleKind", ["Only"]),
    ]
    assert [(b.property_dcid, b.value_dcids) for b in moved_to(2).bindings] == [
        ("flowKind", ["Grant"])
    ]
    assert moved_to(1).also_plausible == [2]


def test_a_move_grounds_the_replys_drafts_as_written_on_the_new_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    """The old shape narrows the drafted set to Grant alone, so the move must ground the reply as
    written (`_UniversalBindOutput.drafted`).
    """
    # The old shape's family is held whole, so grounding narrows a drafted set on its taxonomy.
    monkeypatch.setattr(
        bind_module, "held_family_exact", lambda shape: shape.held_family is not None
    )
    old = dataclasses.replace(
        _shape("old", _FLOW, taxonomy={"how:flowKind": ["Grant"]}),
        held_family=FamilyKey("Flow", "amount", "measuredValue", None, None, False, False),
    )
    new = _shape("new", _FLOW, taxonomy={"how:flowKind": ["Grant", "Loan"]})
    both = SlotBindingDraft(
        axis="how", property_dcid="flowKind", kind="set", value_dcids=["Grant", "Loan"]
    )
    output = ground_bind_output(_reply(0, both, also_plausible=[1]), [old, new])
    assert output.bindings[0].narrowed_out == ("Loan",)
    choice = PolicyChoice(survivor=1, fired=("default_dataset",), dropped=frozenset({0}), facts=())

    (moved,) = reelect(output, choice, [old, new]).bindings

    assert (moved.value_dcids, moved.narrowed_out) == (["Grant", "Loan"], ())


def test_a_move_to_a_shape_without_a_named_value_is_refused():
    old = _shape("old", _FLOW, taxonomy={"how:flowKind": ["Grant"]})
    new = _shape("new", _FLOW, taxonomy={"how:flowKind": ["Loan"]})
    choice = PolicyChoice(survivor=1, fired=("default_dataset",), dropped=frozenset({0}), facts=())

    with pytest.raises(PolicyContractError, match="does not hold"):
        reelect(_reply(0, _value("flowKind", "Grant")), choice, [old, new])


@pytest.mark.parametrize("route", ["reelect", "jev-redraft"])
def test_a_moved_election_judges_unplaced_on_the_new_shape(route: str):
    grant = QualifierMatch(
        code_system="crsFlowKind",
        code_dcid="Grant",
        label="grant",
        source="label",
        matched_text="grant",
    )
    reply = _reply(0, _SOLE_AID_TYPE, unplaced=["grant", "blended"], rated=(0, 1))
    choice = PolicyChoice(survivor=1, fired=("default_dataset",), dropped=frozenset({0}), facts=())

    if route == "reelect":
        moved = reelect(reply, choice, [_DAC2A, _CRS], [(), (_EDUCATION, grant)])
    else:
        state = _state([_DAC2A, _CRS], llm=_StubLLM(None), frame=_TO_UGANDA)
        state.bind_menu_size = 2
        state.bind_decision = BindResult(
            output=reply,
            binder="jev",
            policy_pool=PolicyPool(measuring=(0, 1)),
            policy_choice=PolicyChoice(survivor=0, fired=(), dropped=frozenset(), facts=()),
            redraft=lambda index: [],
        )
        moved = phase_rank_bind._take_seat(
            state,
            reply,
            _CRS,
            read=((_EDUCATION, grant), (), ()),
            source=0,
            fired=("default_dataset",),
            drafts=reply.bindings,
            series=None,
        )

    assert moved.chosen_shape_index == 1
    assert moved.unplaced == ["blended"]


def _state(
    shapes: list[ShapeDraft], *, llm: SupportsLLM, pool: Pool = "ours", frame: Frame = _NO_PLACE
) -> ResolveState:
    state = ResolveState(
        identity_version="spec1",
        variable="aid",
        entities=[],
        date_request=None,
        detect_query="aid",
        role_query="aid",
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=llm,
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        include_option_coverage=False,
        include_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        rcl=Recall(candidates=[], resolutions={}),
        coverage=empty_coverage_snapshot(),
        pool=pool,
    )
    state.frame = frame
    state.capped_shapes = list(shapes)
    return state


@pytest.mark.parametrize(
    ("evidence", "elected", "bindings"),
    [
        pytest.param("sole_option", 1, [], id="sole-option-moves"),
        pytest.param("mentioned", 0, [("crsChannel", ["ChannelA"])], id="mentioned-stays"),
    ],
)
def test_a_part_moved_to_the_recipient_dataset_keeps_no_stray_value(
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
    elected: int,
    bindings: list[tuple[str, list[str]]],
):
    reply = _reply(0, _value("crsChannel", "ChannelA", evidence), rated=(0, 1))
    monkeypatch.setattr(phase_rank_bind, "apply_house_policies", _elect_last_holding)
    state = _state([_CRS, _DAC2A], llm=_StubLLM(reply), frame=_TO_UGANDA)

    assert asyncio.run(_phase_bind(state)) is None

    assert state.bind_result.chosen_shape_index == elected
    assert [(b.property_dcid, b.value_dcids) for b in state.bind_result.bindings] == bindings
    assert state.stray_requirements == ()
    assert not [r for r in state.requirements if r.origin == "stray"]


_SECTOR = SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="sector")


@pytest.mark.parametrize(
    ("variable", "query_text", "elected"),
    [
        pytest.param("aid", None, 0, id="recipient-total-keeps-dac2a"),
        pytest.param("aid by sector", None, 1, id="sector-breakdown-moves-to-crs"),
        pytest.param("aid", "aid to Uganda by sector", 1, id="query-breakdown-moves-to-crs"),
        pytest.param("aid", "aid to Uganda for each sector", 1, id="for-each-moves-to-crs"),
        pytest.param("aid", "aid to Uganda's private sector", 0, id="no-connective-keeps-dac2a"),
        pytest.param(
            "aid", "total aid to Uganda, all sectors combined", 0, id="all-sectors-keeps-dac2a"
        ),
    ],
)
def test_a_sector_breakdown_makes_aid_to_a_recipient_a_sector_question(
    variable: str, query_text: str | None, elected: int
):
    """A sector noun that no breakdown connective governs asks for no breakdown."""
    crs = _shape(
        "crs",
        _SECTOR,
        taxonomy={"how:crsPurpose": ["CRSPurpose110"]},
        datasets=(_HOUSE["sector"],),
    )
    state = _state([_DAC2A, crs], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)
    state.variable = variable
    state.query_text = query_text

    assert asyncio.run(_phase_bind(state)) is None

    assert _elected_index(state) == elected


_TYPE_OF_FLOW = SlotKeyDraft(axis="how", property_dcid="crsTypeOfFlow", label="type of flow")
_FLOW_TYPE = SlotKeyDraft(axis="how", property_dcid="financialFlowType", label="flow type")
_CRS_FLOWS = _shape(
    "crs_flows",
    _TYPE_OF_FLOW,
    _FLOW_TYPE,
    _SECTOR,
    taxonomy={
        "how:crsTypeOfFlow": ["CRSTypeOfFlow10", "CRSTypeOfFlow21"],
        "how:financialFlowType": ["Disbursement"],
        "how:crsPurpose": ["CRSPurposeCode110", "CRSPurposeCode700"],
    },
    datasets=(_HOUSE["sector"],),
)
_DAC2A_ODA = _shape(
    "dac2a_oda",
    _AID_TYPE,
    _FLOW_TYPE,
    taxonomy={
        "how:dac2aAidType": ["DAC2aAidType206"],
        "how:financialFlowType": ["Disbursement"],
    },
    datasets=(_HOUSE["recipient"],),
)


@pytest.mark.parametrize(
    ("draft", "rated", "query_text", "elected", "bindings"),
    [
        pytest.param(
            _value("crsTypeOfFlow", "CRSTypeOfFlow10"), (0, 1), None, 1, [], id="oda-moves"
        ),
        pytest.param(
            _value("crsTypeOfFlow", "CRSTypeOfFlow10"), (0,), None, 1, [], id="unrated-oda-moves"
        ),
        pytest.param(
            _value("crsTypeOfFlow", "CRSTypeOfFlow10"),
            (0,),
            "ODA to Uganda by sector",
            0,
            [("crsTypeOfFlow", ["CRSTypeOfFlow10"])],
            id="oda-by-sector-stays",
        ),
        pytest.param(
            _value("financialFlowType", "Disbursement"),
            (0,),
            None,
            1,
            [("financialFlowType", ["Disbursement"])],
            id="disbursements-move",
        ),
    ],
)
def test_a_recipient_total_picked_on_the_crs_moves_to_dac2a(
    draft: SlotBindingDraft,
    rated: tuple[int, ...],
    query_text: str | None,
    elected: int,
    bindings: list[tuple[str, list[str]]],
):
    reply = _reply(0, draft, rated=rated)
    state = _state([_CRS_FLOWS, _DAC2A_ODA], llm=_StubLLM(reply), frame=_TO_UGANDA)
    state.query_text = query_text

    assert asyncio.run(_phase_bind(state)) is None

    assert state.bind_result.chosen_shape_index == elected
    assert [
        (b.property_dcid, b.value_dcids) for b in state.bind_result.bindings if b.value_dcids
    ] == bindings
    assert state.stray_requirements == ()


_DAC2A_HUMANITARIAN = _shape(
    "dac2a_humanitarian",
    _AID_TYPE,
    _FLOW_TYPE,
    taxonomy={
        "how:dac2aAidType": ["DAC2aAidType216"],
        "how:financialFlowType": ["Disbursement"],
    },
    datasets=(_HOUSE["recipient"],),
)
_HUMANITARIAN = QualifierMatch(
    code_system="crsPurpose",
    code_dcid="CRSPurposeCode700",
    label="humanitarian aid",
    source="label",
    matched_text="humanitarian",
)


@pytest.mark.parametrize(
    ("posted", "properties", "asked"),
    [
        (True, {"crsPurpose", "crsChannel"}, {"crsPurpose"}),
        (True, {"dac2aAidType"}, set()),
        (False, {"crsPurpose", "crsChannel"}, set()),
    ],
)
def test_a_posted_code_asks_for_the_property_that_holds_it(
    posted: bool, properties: set[str], asked: set[str]
):
    state = _state([], llm=_StubLLM(None), frame=_TO_UGANDA)
    match = replace(_HUMANITARIAN, source="code", matched_text="700", posted=posted)
    state.qualifiers = (CodedQualifier(phrase="700", spans=(), matches=(match,)),)

    read = phase_rank_bind._asked_breakdown_properties(state, properties, query_text=None)

    assert read == asked


@pytest.mark.parametrize(
    ("posted", "combined"),
    [
        (("230", "332"), ("230", "332")),
        (("332", "230"), ("332", "230")),
        (("110", "111"), ("110",)),
    ],
)
def test_codes_posted_by_their_numbers_form_a_union(posted, combined):
    matches = [
        replace(
            _HUMANITARIAN,
            code_dcid=f"CRSPurposeCode{code}",
            source="code",
            matched_text=code,
            posted=True,
        )
        for code in posted
    ]

    values = phase_rank_bind._combine_matches("aid", matches, get_index()).values

    assert values == {"crsPurpose": tuple(f"CRSPurposeCode{code}" for code in combined)}


@pytest.mark.parametrize(
    ("variable", "words", "posted", "combined"),
    [
        ("aid", ("332", "tourism"), "230", ("332", "230")),
        ("aid for health", ("120", "health"), "110", ("120", "110")),
        ("education aid", ("110", "education"), "112", ("112",)),
    ],
)
def test_a_posted_code_joins_the_code_of_other_words(variable, words, posted, combined):
    code, text = words
    start = variable.find(text)
    at = {"start": start, "end": start + len(text)} if start >= 0 else {}
    matches = [
        replace(_HUMANITARIAN, code_dcid=f"CRSPurposeCode{code}", matched_text=text, **at),
        replace(_HUMANITARIAN, code_dcid=f"CRSPurposeCode{posted}", source="code", posted=True),
    ]

    values = phase_rank_bind._combine_matches(variable, matches, get_index()).values

    assert values == {"crsPurpose": tuple(f"CRSPurposeCode{code}" for code in combined)}


@pytest.mark.parametrize(
    ("variable", "query", "posted", "combined"),
    [
        ("aid", "aid for energy and tourism", ("230", "332"), ("230", "332")),
        ("aid for energy", "aid for energy and tourism", ("230", "332"), ("230", "332")),
        ("aid", "aid for education and basic education", ("110", "112"), ("110",)),
        ("aid", "aid for purpose codes 110 and 111", ("110", "111"), ("110",)),
        ("aid for energy and education", "aid", ("230",), ("230", "110")),
        ("aid for education excluding basic education", "aid", ("112",), ("110",)),
    ],
)
def test_posted_codes_the_words_name_too_stay_one_list(variable, query, posted, combined):
    index = get_index()
    vocabulary = frozenset({"crsPurpose"})
    coded = [purpose_qualifier(code, index, query=query) for code in posted]
    read = query_qualifiers(
        variable, query_text=query, qualifiers=[c for c in coded if c], vocabularies=[vocabulary]
    )

    values = phase_rank_bind._combine_matches(variable, read.matches[vocabulary], index).values

    assert sorted(values["crsPurpose"]) == sorted(f"CRSPurposeCode{code}" for code in combined)


def test_posted_codes_a_comparison_names_form_no_union():
    index = get_index()
    query = "compare aid for 120 and 230"
    coded = [purpose_qualifier(c, index, query=query, compared=True) for c in ("120", "230")]
    matches = [match for c in coded if c for match in c.matches]

    assert phase_rank_bind._combine_matches("aid", matches, index).values == {}


@pytest.mark.parametrize(
    ("posted", "shown", "admits"),
    [("120", None, False), ("120", "health", True), ("230", None, True)],
)
def test_a_code_its_words_read_is_admitted(posted: str, shown: str | None, admits: bool):
    def read(code: str, text: str) -> QualifierMatch:
        dcid = f"CRSPurposeCode{code}"
        return replace(_HUMANITARIAN, code_dcid=dcid, matched_text=text)

    matches = (read("120", "Health"), read("230", "Energy"))
    match = replace(read(posted, posted), posted=True, shown=shown)
    coded = CodedQualifier(phrase=posted, spans=(), matches=(match,))

    phrases = phase_rank_bind._admitted_qualifier_phrases(matches, (coded,))

    assert (posted in phrases) is admits


def test_a_shape_s_own_codes_cannot_recast_the_question_that_admits_it():
    """ "Humanitarian" is admitted by the CRS purpose slot, but the house rule reads only the seat
    and pooled shapes, so the CRS is no candidate.
    """
    reply = _reply(0, _value("dac2aAidType", "DAC2aAidType216"), rated=(0,))
    state = _state([_DAC2A_HUMANITARIAN, _CRS_FLOWS], llm=_StubLLM(reply), frame=_TO_UGANDA)
    state.query_qualifier_matches = {shape_vocabulary(_CRS_FLOWS): (_HUMANITARIAN,)}

    assert asyncio.run(_phase_bind(state)) is None

    assert _elected_index(state) == 0


def test_the_menu_rank_never_undoes_a_policy_move(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    first = replace(_shape("a", datasets=(_HOUSE["sector"],)), label="aid")
    second = replace(_shape("b", datasets=(_HOUSE["recipient"],)), label="aid")
    monkeypatch.setattr(phase_rank_bind, "apply_house_policies", _elect_last_holding)
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([first, second], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)

    assert asyncio.run(_phase_bind(state)) is None

    assert rank_elected([first, second], state.bind_result) == 0
    assert _elected_index(state) == 1
    [decision] = _decisions(caplog)
    assert (decision["chosen"], decision["elected"], decision["answered"]) == (0, 1, 1)


def _elect_last_holding(facts, pool, context, *, chosen, holds=None, **kwargs) -> PolicyChoice:
    kept = [i for i in pool.measuring if i == chosen or holds is None or holds.get(i)]
    return PolicyChoice(
        survivor=kept[-1],
        fired=("default_dataset",) if kept[-1] != chosen else (),
        dropped=frozenset(pool.measuring) - {kept[-1]},
        facts=(),
    )


def _decisions(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [
        json.loads(r.getMessage().removeprefix("bind_decision "))
        for r in caplog.records
        if r.getMessage().startswith("bind_decision ")
    ]


class _CountingGemini(GeminiBinder):
    def __init__(self) -> None:
        self.calls = 0

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        step = request.apply_policies

        def counted(
            pool: PolicyPool,
            *,
            ratings: Mapping[int, float] | None = None,
            holds: Mapping[int, bool] | None = None,
            drafts: Sequence[SlotBindingDraft] | None = None,
        ) -> PolicyChoice:
            self.calls += 1
            return step(pool, ratings=ratings, holds=holds, drafts=drafts)

        return await super().bind(replace(request, apply_policies=counted), llm=llm)


@pytest.mark.parametrize(
    ("shapes", "reply", "calls"),
    [
        pytest.param([_DAC2A, _CRS], _reply(1, rated=(0, 1)), 1, id="elects"),
        pytest.param([_DAC2A, _CRS], _reply(0, ask="Which aid?"), 0, id="asks"),
        pytest.param([_DAC2A, _CRS], _reply(7), 0, id="index-out-of-range"),
        pytest.param([_DAC2A, _CRS], None, 0, id="schema-refusal"),
        pytest.param([], _reply(0), 0, id="empty-menu"),
    ],
)
def test_the_policy_step_runs_once_per_bind_call_that_elects(
    shapes: list[ShapeDraft], reply: _UniversalBindOutput | None, calls: int
):
    binder = _CountingGemini()
    state = _state(shapes, llm=_StubLLM(reply))
    state.binder = binder

    asyncio.run(_phase_bind(state))

    assert binder.calls == calls
    decision = state.bind_decision
    assert (decision is not None and decision.policy_choice is not None) == bool(calls)


def test_the_policy_step_reads_each_shape_s_facts_once(monkeypatch: pytest.MonkeyPatch):
    """The Jev binder asks `chooses_on` about 25 times per bind, so the facts are read once."""
    read: list[int] = []
    contexts: list[frozenset[int]] = []

    def facts(shapes, availability, indices, *, code_index):
        read.extend(indices)
        return policy_shape_facts(shapes, availability, indices, code_index=code_index)

    def context(frame, admitted, pool, **kwargs):
        contexts.append(frozenset(pool))
        return policy_context_of(frame, admitted, pool, **kwargs)

    monkeypatch.setattr(phase_rank_bind, "shape_facts", facts)
    monkeypatch.setattr(phase_rank_bind, "context_of", context)
    step = _HousePolicyStep(
        shapes=[_CRS, _DAC2A],
        frame=_TO_UGANDA,
        admitted_qualifiers=(),
        availability=(),
        code_index=get_index(),
    )

    for _ in range(3):
        step.chooses_on((0, 1), "populationType")
        step.chooses_on((1, 0), "measuredProperty")
        step.chooses_on((1,), "measuredProperty")
    step(PolicyPool(measuring=(0, 1)))

    assert sorted(read) == [0, 1]
    assert sorted(contexts, key=sorted) == [frozenset({0, 1}), frozenset({1})]


class _MiscountingBinder(GeminiBinder):
    def __init__(self, output: _UniversalBindOutput, calls: int) -> None:
        self.output = output
        self.calls = calls

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        for _ in range(self.calls):
            request.apply_policies(PolicyPool(measuring=(0,)))
        return BindResult(output=self.output, binder="miscounting"), None


@pytest.mark.parametrize(
    ("output", "calls"),
    [
        pytest.param(_reply(0), 0, id="elects-without-the-step"),
        pytest.param(_reply(0), 2, id="elects-with-two-steps"),
        pytest.param(_reply(0, ask="Which aid?"), 1, id="asks-with-a-step"),
    ],
)
def test_a_binder_that_miscounts_the_policy_step_refuses_the_part(
    output: _UniversalBindOutput, calls: int, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([_DAC2A, _CRS], llm=_StubLLM(None))
    state.binder = _MiscountingBinder(output, calls)

    result = asyncio.run(_phase_bind(state))

    assert result is not None and result.no_data_reason == "variable_not_resolved"
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "house policies ran" in error.getMessage()
    assert _decisions(caplog) == []


class _MovingBinder(GeminiBinder):
    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        def moves(pool: PolicyPool, **_kwargs: object) -> PolicyChoice:
            return PolicyChoice(
                survivor=1, fired=("default_dataset",), dropped=frozenset(), facts=()
            )

        return await super().bind(replace(request, apply_policies=moves), llm=llm)


def test_a_move_to_a_shape_without_a_named_value_refuses_the_part():
    old = _shape("old", _FLOW, taxonomy={"how:flowKind": ["Grant"]})
    new = _shape("new", _FLOW, taxonomy={"how:flowKind": ["Loan"]})
    state = _state([old, new], llm=_StubLLM(_reply(0, _value("flowKind", "Grant"), rated=(0, 1))))
    state.binder = _MovingBinder()

    result = asyncio.run(_phase_bind(state))

    assert result is not None and result.no_data_reason == "variable_not_resolved"


@pytest.mark.parametrize(
    ("reply", "binder", "matched"),
    [
        pytest.param(_reply(0, ask="Which aid?"), None, True, id="declined"),
        pytest.param(None, None, False, id="schema-refusal"),
        pytest.param(_reply(0), _MiscountingBinder(_reply(0), 0), False, id="contract-breach"),
    ],
)
def test_only_a_bind_that_declines_every_shape_finds_no_measure(
    reply: _UniversalBindOutput | None, binder: GeminiBinder | None, matched: bool
):
    state = _state([_DAC2A, _CRS], llm=_StubLLM(reply))
    if binder is not None:
        state.binder = binder

    result = asyncio.run(_phase_bind(state))

    assert result is not None and result.no_data_reason == "variable_not_resolved"
    assert result.no_measure_matched is matched


def test_each_bind_call_logs_one_bind_decision_line(caplog: pytest.LogCaptureFixture):
    reply = _reply(0, _value("crsChannel", "ChannelA", "sole_option"), rated=(0, 1))
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")

    for pool in ("ours", "un_system"):
        state = _state([_CRS, _DAC2A], llm=_StubLLM(reply), pool=pool, frame=_TO_UGANDA)
        if pool == "ours":
            state.undirected = UndirectedReading("destination", "complement")
        asyncio.run(_phase_bind(state))

    decisions = _decisions(caplog)
    assert [{k: v for k, v in d.items() if k != "facts"} for d in decisions] == [
        {
            "part": 0,
            "pass": pool,
            "binder": "gemini",
            "menu": ["crs", "dac2a"],
            "chosen": 0,
            "elected": 1,
            "answered": 1,
            "pool": [0, 1],
            "fired": ["default_dataset"],
            "ratings": [{"index": 0, "rating": 1.0}, {"index": 1, "rating": 1.0}],
            "scores": {},
            "verdicts": [],
            "undirected_axis": "destination" if pool == "ours" else None,
            "undirected_rule": "complement" if pool == "ours" else None,
            "refused": False,
        }
        for pool in ("ours", "un_system")
    ]
    assert [(f["index"], f["datasets"]) for f in decisions[0]["facts"]] == [
        (0, [_HOUSE["sector"]]),
        (1, [_HOUSE["recipient"]]),
    ]


def test_a_schema_refusal_logs_a_refused_bind_decision(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")

    asyncio.run(_phase_bind(_state([_CRS], llm=_StubLLM(None))))

    [decision] = _decisions(caplog)
    assert decision == {
        "part": 0,
        "pass": "ours",
        "binder": "gemini",
        "menu": ["crs"],
        "chosen": None,
        "elected": None,
        "answered": None,
        "pool": [],
        "fired": [],
        "ratings": None,
        "scores": {},
        "verdicts": [],
        "facts": [],
        "undirected_axis": None,
        "undirected_rule": None,
        "refused": True,
    }


def test_the_bind_decision_line_logs_the_verdicts_rule_4_read(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state(
        [_shape("health expenditure"), _shape("aid flows")],
        llm=_StubLLM(_reply(0, rated=(0, 1))),
    )
    state.variable = "health expenditure as a share of GDP"
    state.named_denominator = NamedDenominator(ref=None, base_words="GDP")
    state.named_measures = phase_rank_bind._named_measure_nouns(
        state, declared_measures_named(state.variable)
    )
    state.measure_verdicts = {
        shape.shape_id: rule_four_verdicts(shape, state.named_measures, state.denominator_reads)
        for shape in state.capped_shapes
    }

    def _judged_again(*_args: object) -> list[str]:
        raise AssertionError("the line re-judged rule 4")

    monkeypatch.setattr(phase_rank_bind, "rule_four_verdicts", _judged_again)

    asyncio.run(_phase_bind(state))

    [decision] = _decisions(caplog)
    assert decision["verdicts"] == [
        {"health expenditure": "holds"},
        {"health expenditure": "unknown"},
    ]


class _RecordingLLM(_StubLLM):
    def __init__(self, reply: _UniversalBindOutput | None) -> None:
        super().__init__(reply)
        self.requests: list[tuple[str, str, type]] = []

    async def generate_structured(self, *, prompt, system, schema):
        self.requests.append((prompt, system, schema))
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _rated(chosen: int, ratings: Mapping[int, float], *bindings: SlotBindingDraft):
    return _UniversalBindOutput(
        chosen_shape_index=chosen,
        bindings=list(bindings),
        measuring=[ShapeRating(index=i, rating=r) for i, r in ratings.items()],
    )


def test_the_bind_call_asks_for_ratings_bounded_to_its_menu():
    recording = _RecordingLLM(_reply(0))
    asyncio.run(_phase_bind(_state([_DAC2A, _CRS], llm=recording)))

    [(_prompt, system, schema)] = recording.requests
    assert system is _MEASURING_BIND_SYSTEM_PROMPT
    assert schema is bind_schema(2)
    assert schema.model_json_schema()["properties"]["measuring"]["maxItems"] == 2


def _rated_bind(shapes: list[ShapeDraft], reply: _UniversalBindOutput) -> BindResult:
    return _bind(shapes, reply, frame=_NO_PLACE)


_PER_CAPITA_OUTPUT = replace(_OUTPUT, shape_id="output_per_capita", meas_denom_dcid="Count_Person")
_GROSS_AMOUNT = _shape(
    "gross_amount",
    SlotKeyDraft(axis="how", property_dcid="nettingBasis", label="netting basis"),
    taxonomy={"how:nettingBasis": ["Gross", "Net"]},
)


@pytest.mark.parametrize(
    ("shapes", "ratings", "pool", "elected"),
    [
        pytest.param([_GRANT_EQUIVALENT, _GROSS_AMOUNT], {0: 0.9, 1: 0.5}, (0,), 0, id="guard"),
        pytest.param([_VALUE_ADDED, _OUTPUT], {0: 0.9, 1: 0.5}, (0,), 0, id="guard-gdp"),
        pytest.param(
            [_VALUE_ADDED, _OUTPUT],
            {0: 0.9, 1: 0.9 * (1 - RATED_POOL_FRACTION)},
            (0, 1),
            1,
            id="near-gdp",
        ),
    ],
)
def test_only_shapes_rated_near_the_best_reach_the_policies(
    shapes: list[ShapeDraft],
    ratings: Mapping[int, float],
    pool: tuple[int, ...],
    elected: int,
):
    result = _rated_bind(shapes, _rated(0, ratings))

    assert result.policy_pool == PolicyPool(measuring=pool)
    assert result.output.chosen_shape_index == elected


@pytest.mark.parametrize(
    ("ratings", "pool"),
    [
        pytest.param({0: 1.0, 1: 0.9}, (0, 1), id="at-the-bound"),
        pytest.param({0: 0.8, 1: 0.72}, (0, 1), id="at-a-bound-the-float-product-rounds-up"),
        pytest.param({0: 1.0, 1: 0.99 - RATED_POOL_FRACTION}, (0,), id="below-the-bound"),
        pytest.param({0: 0.1, 1: 0.1}, (0,), id="at-the-floor"),
        pytest.param({0: 1.0}, (0,), id="missing"),
        pytest.param({0: 0.9, 1: 1.5}, (0,), id="out-of-range"),
        pytest.param({0: 0.3, 1: 1.0}, (0, 1), id="chosen-below-the-bound"),
    ],
)
def test_the_rated_pool_reads_each_rating_against_the_bound(
    ratings: Mapping[int, float], pool: tuple[int, ...]
):
    """The float product of the bound rounds, and a shape at 0.9 of the best must still join. A
    rating outside 0 to 1 sets no best.
    """
    shapes = [_OUTPUT, replace(_OUTPUT, shape_id="output_other", label="other output")]
    reply = _rated(0, ratings)

    pooled, _holds = rated_pool(shapes, reply, shape_ratings(reply, len(shapes)))
    assert pooled == PolicyPool(measuring=pool)


@pytest.mark.parametrize(
    "ratings",
    [
        pytest.param({1: 1.0}, id="unrated"),
        pytest.param({1: 1.0, 0: 0.5}, id="below-the-bound"),
        pytest.param({1: 1.0, 0: 0.05}, id="under-the-floor"),
    ],
)
def test_a_twin_of_the_pick_joins_the_pool_whatever_its_rating(ratings: Mapping[int, float]):
    shapes = [replace(_OUTPUT, shape_id="output_first"), _OUTPUT]
    reply = _rated(1, ratings)

    result = _rated_bind(shapes, reply)

    assert result.policy_pool == PolicyPool(measuring=(1, 0))
    among = frozenset(result.policy_pool.measuring)
    assert rank_elected(shapes, result.output, among=among) == 0


def test_a_stand_ins_replay_elects_the_stand_in_outright():
    shapes = [replace(_OUTPUT, shape_id="output_first"), _OUTPUT]
    reply = _rated(1, {1: 1.0})

    result = _rated_bind(shapes, reply)

    replay = SimpleNamespace(
        bind_result=result.output,
        declined=None,
        bind_decision=result,
        capped_shapes=shapes,
        menu_availability=(),
        read_empty=frozenset(),
        replayed_index=1,
    )
    assert _elected_index(cast(ResolveState, replay)) == 1
    replay.replayed_index = None
    assert _elected_index(cast(ResolveState, replay)) == 0


def test_a_pick_the_reply_leaves_unrated_takes_its_twins_rating():
    shapes = [replace(_OUTPUT, shape_id="output_first"), _OUTPUT]

    result = _rated_bind(shapes, _rated(1, {0: 1.0}))

    assert result.output.ask is None
    assert result.policy_pool == PolicyPool(measuring=(1, 0))


def test_the_rated_pool_keeps_the_chosen_denominator_and_the_named_values():
    channel = _value("crsChannel", "ChannelA")
    shapes = [_OUTPUT, _PER_CAPITA_OUTPUT, _CRS, replace(_CRS, shape_id="crs_twin")]
    reply = _rated(2, {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, channel)

    assert rated_pool(shapes, reply, shape_ratings(reply, 4))[0].measuring == (2, 3)
    plain = _rated(0, {0: 1.0, 1: 1.0, 2: 1.0})
    assert rated_pool(shapes, plain, shape_ratings(plain, 4))[0].measuring == (0, 2)


def test_a_chosen_shape_below_the_bound_survives_as_the_pick():
    shapes = [_OUTPUT, replace(_OUTPUT, shape_id="output_twin")]

    result = _rated_bind(shapes, _rated(0, {0: 0.6, 1: 1.0}))

    assert result.policy_pool == PolicyPool(measuring=(0, 1))
    assert result.output.chosen_shape_index == 0


def test_the_bind_decision_line_records_the_ratings_as_the_reply_wrote_them(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    reply = _rated(1, {1: 0.9, 0: 0.85})
    state = _state([_VALUE_ADDED, _OUTPUT], llm=_StubLLM(reply))

    asyncio.run(_phase_bind(state))

    [line] = _decisions(caplog)
    assert (line["pool"], line["fired"], line["elected"]) == (
        [1, 0],
        ["nominal_vs_va"],
        1,
    )
    assert line["ratings"] == [{"index": 1, "rating": 0.9}, {"index": 0, "rating": 0.85}]


_BIRTHS = _shape("births", population_type="BirthEvent", measured_property="count")
_DEATHS = _shape("deaths", population_type="MortalityEvent", measured_property="count")
_BIRTHS_PER_CAPITA = replace(_BIRTHS, shape_id="births_per_capita", meas_denom_dcid="Count_Person")


@pytest.mark.parametrize(
    ("nominee", "rating", "nominated"),
    [
        pytest.param(_DEATHS, 0.8, [], id="below-the-bar-leaves"),
        pytest.param(_DEATHS, 0.9, [1], id="at-the-bar-stays"),
        pytest.param(_BIRTHS_PER_CAPITA, 0.95, [1], id="another-denominator-near-best-stays"),
        pytest.param(_BIRTHS_PER_CAPITA, 0.8, [], id="another-denominator-below-the-bar-leaves"),
    ],
)
def test_a_nomination_stands_only_when_rated_near_the_best(
    nominee: ShapeDraft, rating: float, nominated: list[int]
):
    reply = _rated(0, {0: 1.0, 1: rating}).model_copy(update={"also_plausible": [1]})

    result = _rated_bind([_BIRTHS, nominee], reply)

    assert result.output.chosen_shape_index == 0
    assert result.output.also_plausible == nominated


_SECTOR_SLOT = SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="sector")
_NETTING = SlotKeyDraft(axis="how", property_dcid="nettingBasis", label="netting basis")
_EVERY_SECTOR = _shape(
    "every_sector",
    _SECTOR_SLOT,
    _NETTING,
    taxonomy={
        "how:crsPurpose": ["CRSPurposeCode111", "CRSPurposeCode112"],
        "how:nettingBasis": ["Net"],
    },
)
_ONE_SECTOR_GROSS = _shape(
    "one_sector_gross",
    _SECTOR_SLOT,
    _NETTING,
    taxonomy={"how:crsPurpose": ["CRSPurposeCode111"], "how:nettingBasis": ["Gross", "Net"]},
)


def _bind_every_sector(binder: str, *, phrase: str | None) -> BindResult:
    shapes = [_EVERY_SECTOR, _ONE_SECTOR_GROSS]
    step = _HousePolicyStep(
        shapes=shapes,
        frame=_NO_PLACE,
        admitted_qualifiers=[(), ()],
        availability=[],
        code_index=get_index(),
    )
    request = BindRequest(
        variable="aid",
        shapes=shapes,
        admitted_qualifiers=[(), ()],
        dropped_qualifier_phrases=(phrase,) if phrase else (),
        frame=_NO_PLACE,
        query_text=None,
        apply_policies=step,
        policy_chooses_on=step.chooses_on,
    )
    if binder == "gemini":
        sectors = SlotBindingDraft(
            axis="how",
            property_dcid="crsPurpose",
            kind="unbound",
            evidence="requested_all" if phrase else "mentioned",
            requested_all_phrase=phrase,
        )
        reply = _reply(0, sectors, rated=(0, 1))
        result, _usage = asyncio.run(GeminiBinder().bind(request, llm=_StubLLM(reply)))
    else:
        stored = {
            "m|0": {"type": "noul", "noul": 0.9},
            "m|1": {"type": "noul", "noul": 0.9},
            "elect": {"type": "choice", "probabilities": {"Shape 0": 0.6, "Shape 1": 0.4}},
            "all|how:crsPurpose|0": {"type": "noul", "noul": 0.9},
        }
        result, _usage = asyncio.run(JevBinder(ask=FakeAsk(stored)).bind(request, llm=None))
    assert step.calls == 1
    return result


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("phrase", "elected"), [("across all sectors", 0), (None, 1), ("in total", 1)]
)
def test_a_slot_asked_for_in_full_keeps_every_value_through_the_policies(
    binder: str, phrase: str | None, elected: int
):
    """ "In total" names no slot, so its claim on the sectors is demoted before the pool reads it."""
    result = _bind_every_sector(binder, phrase=phrase)

    assert result.output.chosen_shape_index == elected


@pytest.mark.parametrize(("phrase", "kept"), [("across all sectors", True), ("in total", False)])
def test_a_demoted_claim_stays_demoted_in_the_drafts_a_move_grounds_from(phrase: str, kept: bool):
    """`reelect` grounds a moved election from the drafts as written, so the demotion must apply
    there too.
    """
    claim = SlotBindingDraft(
        axis="how",
        property_dcid="crsPurpose",
        kind="unbound",
        evidence="requested_all",
        requested_all_phrase=phrase,
    )
    reply = _reply(0, claim, drafted=[claim])

    validated = with_valid_requested_all(reply, _EVERY_SECTOR, (phrase,))

    assert validated.drafted is not None
    assert [d.evidence == "requested_all" for d in (*validated.bindings, *validated.drafted)] == [
        kept,
        kept,
    ]


# Recall adds the grant equivalents of the "source" amounts as a basis sibling, which the binder
# does not read.
_PICK = _shape("pick", _FLOW, taxonomy={"how:flowKind": ["Grant"]})
_SOURCE = _shape("source", _FLOW, taxonomy={"how:flowKind": ["Grant", "Loan"]})
_SIBLING = replace(
    _shape(
        "sibling", _FLOW, taxonomy={"how:flowKind": ["Grant"]}, measured_property="grantEquivalent"
    ),
    basis_of=frozenset({"amounts"}),
)


@pytest.fixture
def _pools(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    pools: list[tuple[int, ...]] = []

    def elect_last(facts, pool, context, **kwargs) -> PolicyChoice:
        pools.append(pool.measuring)
        return PolicyChoice(survivor=pool.measuring[-1], fired=(), dropped=frozenset(), facts=())

    monkeypatch.setattr(
        phase_rank_bind, "_family_ref", lambda shape: "amounts" if shape is _SOURCE else None
    )
    monkeypatch.setattr(phase_rank_bind, "apply_house_policies", elect_last)
    return pools


@pytest.mark.parametrize(
    ("holds", "drafts", "pooled"),
    [
        ({0: True, 1: True}, (), (0, 1, 2)),
        ({0: True, 1: False}, (), (0, 1)),
        ({0: True}, (), (0, 1)),
        (None, (), (0, 1)),
        ({0: True, 1: True}, None, (0, 1)),
    ],
    ids=["source-holds", "source-lacks", "source-unreported", "no-holds", "no-drafts"],
)
def test_a_basis_sibling_joins_only_beside_a_source_the_binder_reports_holding(
    holds, drafts, pooled, _pools
):
    step = _HousePolicyStep(
        shapes=[_PICK, _SOURCE],
        frame=_NO_PLACE,
        admitted_qualifiers=[(), ()],
        availability=[],
        code_index=get_index(),
        siblings=[_SIBLING],
    )

    step(PolicyPool(measuring=(0, 1)), holds=holds, drafts=drafts)

    assert _pools == [pooled]


class _ReboundBinder(GeminiBinder):
    """Jev assembles its bindings apart from the drafts it reports."""

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        pool = PolicyPool(measuring=(0, 1))
        choice = request.apply_policies(
            pool, holds={0: True, 1: True}, drafts=[_value("flowKind", "Grant")]
        )
        every_flow = SlotBindingDraft(
            axis="how",
            property_dcid="flowKind",
            kind="unbound",
            evidence="requested_all",
            requested_all_phrase="all flows",
        )
        output = _reply(choice.survivor, every_flow)
        return BindResult(
            output=output, binder="rebound", policy_pool=pool, policy_choice=choice
        ), None


def test_a_move_to_a_basis_sibling_holds_it_to_the_drafts_the_policies_judged(_pools):
    state = _state([_PICK, _SOURCE], llm=_StubLLM(None))
    state.basis_siblings = [_SIBLING]
    state.binder = _ReboundBinder()

    assert asyncio.run(_phase_bind(state)) is None

    assert _pools == [(0, 1, 2)]
    assert [shape.shape_id for shape in state.capped_shapes] == ["pick", "source", "sibling"]
    assert state.bind_result.chosen_shape_index == 2
    assert state.bind_menu_size == 2
    assert state.basis_siblings == []


def test_a_seat_sharing_a_dataset_with_the_pick_moves_with_the_drafts_it_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    pick = _shape(
        "pick", _CHANNEL, taxonomy={"how:crsChannel": ["ChannelA"]}, datasets=(_HOUSE["sector"],)
    )
    added = _shape("added", datasets=(_HOUSE["sector"],))
    state = _state([pick], llm=_StubLLM(None))
    state.bind_menu_size = 1
    output = _reply(0, _value("crsChannel", "ChannelA"))
    state.bind_decision = BindResult(
        output=output,
        binder="gemini",
        policy_pool=PolicyPool(measuring=(0,)),
        policy_choice=PolicyChoice(survivor=0, fired=(), dropped=frozenset(), facts=()),
    )

    moved = phase_rank_bind._take_seat(
        state,
        output,
        added,
        read=((), (), ()),
        source=0,
        fired=("default_dataset",),
        drafts=held_on_move(pick, added, output.bindings),
        series=None,
    )

    assert moved.chosen_shape_index == 1
    assert [shape.shape_id for shape in state.capped_shapes] == ["pick", "added"]
    assert moved.bindings == []


# Bind menus recorded for climate finance questions: one flow's amounts and attributed amounts,
# which differ on the basis axis alone.
_CF_DATASET = ("provenance/ONEClimateFinance",)
_CF_FLOW = _shape("cf_flow", datasets=_CF_DATASET)
_CF_ATTRIBUTED_FLOW = _shape(
    "cf_attributed_flow", datasets=_CF_DATASET, measured_property="attributedAmount"
)
_CF_GRANT_EQUIVALENT = _shape(
    "cf_grant_equivalent", datasets=(_HOUSE["donor"],), measured_property="grantEquivalent"
)
_CF_COMMITMENTS = _shape(
    "cf_commitments", datasets=_CF_DATASET, population_type="FinancialObligation"
)
_CF_ATTRIBUTED_COMMITMENTS = _shape(
    "cf_attributed_commitments",
    datasets=_CF_DATASET,
    population_type="FinancialObligation",
    measured_property="attributedAmount",
)
# Jev rated the two flows alike and read "adaptation disbursements" as attributed at 0.47, which
# narrowed its pool to the attributed flow.
_CF_DISBURSEMENTS_MENU = [_CF_FLOW, _CF_ATTRIBUTED_FLOW, _CF_GRANT_EQUIVALENT]
_CF_DISBURSEMENTS_JEV = {
    "m|0": 0.885,
    "m|1": 0.895,
    "m|2": 0.66,
    "mv|attributedAmount": 0.47,
    "mv|grantEquivalent": 0.38,
}
# Jev elected the attributed commitments, 0.61 to 0.35.
_CF_COMMITMENTS_MENU = [_CF_COMMITMENTS, _CF_FLOW, _CF_ATTRIBUTED_COMMITMENTS]
_CF_COMMITMENTS_JEV = {"m|0": 0.635, "m|1": 0.21, "m|2": 0.495}


def _cf_jev(nouls: Mapping[str, float], elect: Mapping[int, float]) -> JevBinder:
    stored: dict[str, dict] = {k: {"type": "noul", "noul": v} for k, v in nouls.items()}
    stored["elect"] = {
        "type": "choice",
        "probabilities": {f"Shape {i}": p for i, p in elect.items()},
    }
    return JevBinder(ask=FakeAsk(stored))


def _cf_bind(
    shapes: list[ShapeDraft],
    variable: str,
    binder: GeminiBinder | JevBinder,
    reply: _UniversalBindOutput | None,
) -> int:
    state = _state(shapes, llm=_StubLLM(reply))
    state.variable = variable
    state.binder = binder
    assert asyncio.run(_phase_bind(state)) is None
    return _elected_index(state)


@pytest.mark.parametrize(
    ("shapes", "variable", "binder", "reply", "elected"),
    [
        pytest.param(
            _CF_DISBURSEMENTS_MENU,
            "adaptation disbursements",
            _cf_jev(_CF_DISBURSEMENTS_JEV, {0: 0.55, 1: 0.445, 2: 0.0}),
            None,
            0,
            id="jev-disbursements-read-as-attributed",
        ),
        pytest.param(
            _CF_COMMITMENTS_MENU,
            "climate finance commitments",
            _cf_jev(_CF_COMMITMENTS_JEV, {0: 0.35, 1: 0.01, 2: 0.61}),
            None,
            0,
            id="jev-commitments-electing-attributed",
        ),
        pytest.param(
            _CF_COMMITMENTS_MENU,
            "climate finance commitments",
            GeminiBinder(),
            _reply(2, rated=(2,)),
            0,
            id="gemini-commitments-rating-attributed-alone",
        ),
        pytest.param(
            _CF_COMMITMENTS_MENU,
            "attributed climate finance commitments",
            _cf_jev(_CF_COMMITMENTS_JEV | {"mv|attributedAmount": 0.1}, {0: 0.9, 2: 0.1}),
            None,
            2,
            id="jev-attributed-commitments-electing-amounts",
        ),
        pytest.param(
            _CF_DISBURSEMENTS_MENU,
            "attributed aid",
            _cf_jev(_CF_DISBURSEMENTS_JEV | {"mv|attributedAmount": 0.1}, {0: 0.9, 1: 0.1}),
            None,
            1,
            id="jev-attributed-aid-electing-amounts",
        ),
        pytest.param(
            _CF_DISBURSEMENTS_MENU,
            "attributed aid",
            GeminiBinder(),
            _reply(0, rated=(0,)),
            1,
            id="gemini-attributed-aid-rating-amounts-alone",
        ),
        pytest.param(
            _CF_COMMITMENTS_MENU,
            "imputed multilateral climate finance commitments",
            _cf_jev(_CF_COMMITMENTS_JEV | {"mv|attributedAmount": 0.9}, {0: 0.05, 2: 0.95}),
            None,
            2,
            id="jev-imputed-multilateral-electing-attributed",
        ),
        pytest.param(
            _CF_COMMITMENTS_MENU,
            "climate finance commitments excluding attributed amounts",
            _cf_jev(_CF_COMMITMENTS_JEV, {0: 0.95, 2: 0.05}),
            None,
            0,
            id="jev-attributed-amounts-excluded",
        ),
    ],
)
def test_an_unnamed_basis_value_follows_the_declared_preference(
    shapes: list[ShapeDraft],
    variable: str,
    binder: GeminiBinder | JevBinder,
    reply: _UniversalBindOutput | None,
    elected: int,
):
    assert _cf_bind(shapes, variable, binder, reply) == elected


def test_a_move_to_a_menu_shape_holds_through_the_rank_after_the_election():
    aside = replace(_DAC2A, shape_id="dac2a_aside")
    shapes = [_CRS, aside, _DAC2A]
    state = _state(shapes, llm=_StubLLM(None), frame=_TO_UGANDA)
    state.bind_menu_size = 3
    output = _reply(0, rated=(0, 1, 2))
    state.bind_decision = BindResult(
        output=output,
        binder="gemini",
        policy_pool=PolicyPool(measuring=(0, 1, 2)),
        policy_choice=PolicyChoice(survivor=0, fired=(), dropped=frozenset({1}), facts=()),
    )

    state.bind_result = phase_rank_bind._take_seat(
        state,
        output,
        _DAC2A,
        read=((), (), ()),
        source=0,
        fired=("default_dataset",),
        drafts=output.bindings,
        series=None,
    )

    assert state.bind_result.chosen_shape_index == 2
    assert state.bind_decision.policy_pool == PolicyPool(measuring=(0, 1, 2))
    assert state.bind_decision.policy_choice.dropped == frozenset({0, 1})
    assert _elected_index(state) == 2


def _framed(
    places: Mapping[str, tuple[str, ...]],
    *,
    operations: Sequence[Operation] = (),
    open_axes: frozenset[RoleAxis] = frozenset(),
) -> Frame:
    return door_frame(
        door="parsed",
        variable="aid",
        entities=list(places),
        entity_roles={
            name: [DoorRole(axis=axis, span=name) for axis in axes] for name, axes in places.items()
        },
        member_entities=frozenset(),
        pins={},
        date_request=None,
        unit_text=None,
        scope=None,
        operations=operations,
        open_axes=open_axes,
    )


class _Asked:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def __call__(self, state, questions, *, settings, deadline=None) -> DecisionAnswers:
        self.calls.append(dict(questions))
        return DecisionAnswers(nouls=dict.fromkeys(questions, 0.1), input_tokens=0, ms=0)


def _seat_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [
        json.loads(r.getMessage().removeprefix("house_dataset_seat "))
        for r in caplog.records
        if r.getMessage().startswith("house_dataset_seat ")
    ]


_SLOTLESS_CRS = _shape("crs_total", datasets=(_HOUSE["sector"],))


@pytest.mark.parametrize(
    ("pick", "elected", "verdict"),
    [
        pytest.param(_SLOTLESS_CRS, 1, "move", id="nothing-to-ask-moves"),
        pytest.param(_CRS, 0, "keep", id="a-question-to-ask-keeps-the-pick"),
    ],
)
def test_an_empty_decision_model_moves_only_where_nothing_needs_asking(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    pick: ShapeDraft,
    elected: int,
    verdict: str,
):
    search_settings(move_decision_model="")
    monkeypatch.setattr(phase_rank_bind, "decide", asked := _Asked())
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([pick, _DAC2A], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)

    with recording_degraded_reads() as lost:
        assert asyncio.run(_phase_bind(state)) is None

    assert _elected_index(state) == state.bind_result.chosen_shape_index == elected
    assert asked.calls == []
    assert [(line["verdict"], line["moved"]) for line in _seat_lines(caplog)] == [
        (verdict, verdict == "move")
    ]
    assert lost.reads == []


class _ByCriteria:
    """The narrow question lists the parts that narrow nothing without the channel it asks about,
    which this judge reads off the criteria.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def __call__(self, state, questions, *, settings, deadline=None) -> DecisionAnswers:
        self.calls.append(dict(questions))
        nouls = {}
        for qid, question in questions.items():
            nouls[qid] = 0.1
            if qid.startswith("narrow|"):
                listed = re.search(r"the words name a (.+?) and no ", question["criteria"]["false"])
                assert listed is not None
                nouls[qid] = 0.1 if "channel" in re.split(r", | or ", listed.group(1)) else 0.9
        return DecisionAnswers(nouls=nouls, input_tokens=0, ms=0)


def test_a_channel_the_query_names_keeps_the_crs_s_channel(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, search_settings
):
    search_settings(move_decision_model="gemini-decision-1")
    monkeypatch.setattr(phase_rank_bind, "decide", judge := _ByCriteria())
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([_CRS, _DAC2A], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)
    state.query_text = "aid to Uganda through NGOs"

    assert asyncio.run(_phase_bind(state)) is None

    assert [sorted(call) for call in judge.calls] == [["narrow|crsChannel"]]
    assert _elected_index(state) == state.bind_result.chosen_shape_index == 0
    assert [line["verdict"] for line in _seat_lines(caplog)] == ["refuse"]


class _Splitting:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def __call__(self, state, questions, *, settings, deadline=None) -> DecisionAnswers:
        self.calls.append(dict(questions))
        nouls = {qid: 0.9 if qid.startswith("split|") else 0.1 for qid in questions}
        return DecisionAnswers(nouls=nouls, input_tokens=0, ms=0)


@pytest.mark.parametrize(
    ("query", "asked", "verdict"),
    [
        pytest.param("aid to Uganda", ["narrow|crsChannel"], "move", id="no-breakdown"),
        pytest.param(
            "aid to Uganda by donor", ["narrow|crsChannel"], "move", id="a-role-breakdown"
        ),
        pytest.param(
            "aid to Uganda for each donor country",
            ["narrow|crsChannel"],
            "move",
            id="a-party-breakdown",
        ),
        pytest.param(
            "aid to Uganda by aid type",
            ["narrow|crsChannel"],
            "move",
            id="a-breakdown-the-house-table-gives",
        ),
        pytest.param(
            "aid to Uganda by channel",
            ["narrow|crsChannel", "split|crsChannel"],
            "refuse",
            id="a-breakdown-the-house-table-lacks",
        ),
        pytest.param(
            "aid to Uganda by region",
            ["narrow|crsChannel", "split|crsChannel"],
            "refuse",
            id="an-unplaced-breakdown",
        ),
    ],
)
def test_the_move_asks_a_split_only_of_a_breakdown_the_house_table_lacks(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    query: str,
    asked: list[str],
    verdict: str,
):
    search_settings(move_decision_model="gemini-decision-1")
    monkeypatch.setattr(phase_rank_bind, "decide", judge := _Splitting())
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([_CRS, _DAC2A], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)
    state.query_text = query

    assert asyncio.run(_phase_bind(state)) is None

    assert [sorted(call) for call in judge.calls] == [asked]
    assert [line["verdict"] for line in _seat_lines(caplog)] == [verdict]
    assert _elected_index(state) == (1 if verdict == "move" else 0)


@pytest.mark.parametrize("route", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("left", "requests", "verdict"),
    [
        pytest.param(None, 1, "move", id="no-deadline"),
        pytest.param(60.0, 1, "move", id="time-left"),
        pytest.param(1.0, 1, "move", id="less-time-left-than-the-ceiling"),
        pytest.param(-1.0, 0, "keep", id="a-deadline-passed"),
    ],
)
def test_the_decision_call_runs_within_the_part_s_deadline(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    route: str,
    left: float | None,
    requests: int,
    verdict: str,
):
    settings = search_settings(move_decision_model="gemini-decision-1")
    sent: list[float | None] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(None)
        asked = json.loads(request.content)["questions"]
        return httpx.Response(
            200,
            json={
                "answers": {qid: {"type": "noul", "noul": 0.1, "confidence": 0.9} for qid in asked},
                "usage": {"total_input_tokens": 100, "total_output_tokens": 0},
            },
        )

    async def ask(state, questions, *, settings, ceiling=None) -> JevResponse:
        sent.append(ceiling)
        return JevResponse(
            nouls=dict.fromkeys(questions, 0.1),
            choices={},
            model="jev-test",
            usage=JevUsage(input_tokens=100, output_tokens=1),
            seconds=0.01,
            chunks=1,
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        gemini_decision.httpx,
        "AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(answer), **kwargs),
    )
    monkeypatch.setattr(gemini_decision, "_CLIENTS", gemini_decision.LoopLocal())
    monkeypatch.setattr(phase_rank_bind, "decide", gemini_decision.decide)
    if route == "jev":
        monkeypatch.setattr(phase_rank_bind, "_jev_of", lambda _state: JevBinder(ask=ask))
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([_CRS, _DAC2A], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)
    state.deadline = None if left is None else time.monotonic() + left

    with recording_degraded_reads() as lost:
        assert asyncio.run(_phase_bind(state)) is None

    assert len(sent) == requests
    assert [line["verdict"] for line in _seat_lines(caplog)] == [verdict]
    assert bool(lost.reads) is (requests == 0)
    assert lost.words == [state.query_text or state.role_query]
    if route == "jev" and sent:
        (ceiling,) = sent
        if left is None or left > settings.jev_ceiling_s:
            assert ceiling == settings.jev_ceiling_s
        else:
            assert ceiling is not None and ceiling < left


def test_a_move_call_cut_while_waiting_for_a_slot_bills_nothing(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, search_settings
):
    """The time left is pinned at 0.3 s, under Jev's 5 s ceiling, and the part's deadline sits a
    minute away, so neither depends on load.
    """
    settings = search_settings(
        TYPESAFE_API_KEY=SecretStr("test-key"), jev_max_concurrency=1, jev_ceiling_s=5.0
    )
    events: dict[str, asyncio.Event] = {}
    requests = 0

    async def stall(request: httpx2.Request) -> httpx2.Response:
        nonlocal requests
        requests += 1
        events["arrived"].set()
        await events["release"].wait()
        return httpx2.Response(503)

    transport = httpx2.MockTransport(stall)
    monkeypatch.setattr(jev_client, "CLIENT", build_client(settings, transport=transport))
    monkeypatch.setattr(jev_client, "BREAKER", CircuitBreaker())
    monkeypatch.setattr(jev_client, "SEMAPHORES", LoopLocal())
    monkeypatch.setattr(jev_module, "call_ceiling", lambda ceiling, deadline: min(ceiling, 0.3))
    monkeypatch.setattr(phase_rank_bind, "_jev_of", lambda _state: JevBinder())
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")
    state = _state([_CRS, _DAC2A], llm=_StubLLM(_reply(0, rated=(0, 1))), frame=_TO_UGANDA)
    state.deadline = time.monotonic() + 60.0

    async def run() -> None:
        events.update(arrived=asyncio.Event(), release=asyncio.Event())
        holder = asyncio.create_task(
            jev_client.ask(
                {"query": "held"},
                {"held": {"type": "noul", "instructions": "Is it held?"}},
                settings=settings,
            )
        )
        try:
            await asyncio.wait_for(events["arrived"].wait(), timeout=5.0)
            assert await asyncio.wait_for(_phase_bind(state), timeout=10.0) is None
            # Only the holder's request reached Jev.
            assert requests == 1
        finally:
            events["release"].set()
            holder.cancel()
            with contextlib.suppress(asyncio.CancelledError, JevError):
                await holder

    with recording_degraded_reads() as lost:
        asyncio.run(run())

    (line,) = _seat_lines(caplog)
    assert line["verdict"] == "keep"
    assert line["decision"]["error"] == "slot_wait"
    assert not {UNCOUNTED_CALLS, "jev_input_tokens"} & set(state.var_usage or {})
    assert lost.reads


_ALL_THREE = ["derivation", "second run", "first run"]


@pytest.mark.parametrize(
    ("second", "reads", "stands_on"),
    [
        pytest.param(None, ["first run"], {"first run"}, id="nothing-joins-so-the-phase-runs-once"),
        pytest.param("raise-first", ["first run"], {"first run"}, id="a-raising-first-run"),
        pytest.param("derived", _ALL_THREE, {"derivation", "second run"}, id="a-derived-seat"),
        pytest.param("recalled", _ALL_THREE, {"second run"}, id="a-recalled-seat"),
        pytest.param("none", _ALL_THREE, {"first run"}, id="no-seat"),
        pytest.param("raise", _ALL_THREE, {"second run"}, id="a-raising-run"),
    ],
)
def test_every_record_the_phase_keeps_apart_reaches_the_part(
    monkeypatch: pytest.MonkeyPatch, second: str | None, reads: list[str], stands_on: set[str]
):
    """Only the records the answer stands on hand on their unsettled scopes; lost reads reach the
    part on every path, so nothing is cached.
    """
    runs: list[int] = []

    def note(record: str) -> None:
        note_degraded_read(record)
        note_unsettled_scope(record)

    async def prune_and_rank(state, *, query_text):
        runs.append(len(runs))
        note("first run" if len(runs) == 1 else "second run")
        if (len(runs), second) in {(1, "raise-first"), (2, "raise")}:
            raise PartyReadingWithdrawn()
        seated = {"derived": [_DAC2A], "recalled": [_CRS]}.get(second or "", [])
        state.capped_shapes = seated if len(runs) == 2 else []

    async def derive(state, *, query_text):
        if second is None:
            return [], DegradedReads()
        with recording_degraded_reads(detached=True) as lost:
            note("derivation")
        return [_DAC2A], lost

    monkeypatch.setattr(phase_rank_bind, "_house_picks", lambda _state: {"crs": _CRS})
    monkeypatch.setattr(phase_rank_bind, "_prune_and_rank", prune_and_rank)
    monkeypatch.setattr(phase_rank_bind, "_house_shapes_without_election", derive)
    state = _state([_CRS], llm=_StubLLM(_reply(0)))

    with recording_degraded_reads() as lost, contextlib.suppress(PartyReadingWithdrawn):
        asyncio.run(phase_rank_bind._phase_prune_and_rank(state))

    assert len(runs) == (1 if second in {None, "raise-first"} else 2)
    assert sorted(lost.reads) == sorted(reads)
    assert lost.unsettled == stands_on


_DAC1_AID_TYPE = SlotKeyDraft(axis="how", property_dcid="dac1AidType", label="aid type")
_DAC1_GRANT_EQUIVALENT = _shape(
    "dac1_grant_equivalent",
    _DAC1_AID_TYPE,
    taxonomy={"how:dac1AidType": ["DAC1AidType1010"]},
    datasets=(_HOUSE["donor"],),
    measured_property="grantEquivalent",
)


def test_an_undirected_part_answers_the_amounts_its_wanted_dataset_publishes():
    state = _state(
        [_DAC1_GRANT_EQUIVALENT, _DAC2A],
        llm=_StubLLM(_reply(0, rated=(0, 1))),
        frame=_framed({"Kenya": ()}),
    )

    assert asyncio.run(_phase_bind(state)) is None

    assert state.capped_shapes[_elected_index(state)] is _DAC2A


_PICK_AMOUNTS = replace(_shape("crs_amounts", datasets=(_HOUSE["sector"],)), label="aid")
_OTHER = _shape("other", population_type="EconomicActivity")
_TARGET = replace(_shape("dac2a_amounts", datasets=(_HOUSE["recipient"],)), label="aid")


@pytest.mark.parametrize("seated", [True, False], ids=["on-the-menu", "after-the-menu"])
def test_the_one_seat_writer_holds_its_seat_through_the_rank(seated: bool):
    menu = [_PICK_AMOUNTS, _OTHER, *([_TARGET] if seated else [])]
    state = _state(menu, llm=_StubLLM(None), frame=_TO_UGANDA)
    state.bind_menu_size = len(menu)
    output = _reply(0, rated=(0, 1))
    state.bind_decision = BindResult(
        output=output,
        binder="gemini",
        policy_pool=PolicyPool(measuring=(0, 1)),
        policy_choice=PolicyChoice(survivor=0, fired=(), dropped=frozenset(), facts=()),
    )

    state.bind_result = phase_rank_bind._take_seat(
        state,
        output,
        _TARGET,
        read=((), (), ()),
        source=0,
        fired=("default_dataset",),
        drafts=output.bindings,
        series=None,
    )

    assert (
        rank_elected(state.capped_shapes, output.model_copy(update={"chosen_shape_index": 2})) == 0
    )
    assert state.bind_result.chosen_shape_index == 2
    assert _elected_index(state) == 2
    assert state.bind_decision.policy_choice.fired == ("default_dataset",)


class _PoollessBinder(GeminiBinder):
    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        choice = request.apply_policies(PolicyPool(measuring=(0,)))
        return BindResult(output=_reply(choice.survivor), binder="poolless"), None


def test_an_election_stating_no_policy_pool_refuses_the_part():
    state = _state([_CRS], llm=_StubLLM(None))
    state.binder = _PoollessBinder()

    result = asyncio.run(_phase_bind(state))

    assert result is not None and result.no_data_reason == "variable_not_resolved"


_TWO_TABLES = _shape(
    "two_tables",
    _SECTOR,
    taxonomy={"how:crsPurpose": ["CRSPurpose110"]},
    datasets=(_HOUSE["recipient"], _HOUSE["sector"]),
)


@pytest.mark.parametrize(
    ("frame", "query_text"),
    [
        pytest.param(_framed({}, open_axes=frozenset({"origin"})), None, id="an-open-role"),
        pytest.param(
            _framed(
                {},
                operations=(Operation(verb="rank", phrase="top recipients", over="destination"),),
            ),
            None,
            id="an-operation-over-the-destination",
        ),
        pytest.param(
            _framed({"Kenya": ("destination",)}), "aid to Kenya by sector", id="a-breakdown"
        ),
    ],
)
def test_the_basis_record_reads_the_part_as_the_house_policies_do(
    frame: Frame, query_text: str | None
):
    state = _state([_TWO_TABLES], llm=_StubLLM(None), frame=frame)
    state.query_text = query_text
    step = _HousePolicyStep(
        shapes=[_TWO_TABLES],
        frame=frame,
        admitted_qualifiers=[()],
        availability=[],
        code_index=get_index(),
        breakdowns=[
            phase_rank_bind._asked_breakdown_properties(
                state, {"crsPurpose"}, query_text=query_text
            )
        ],
    )

    basis = step._context([0]).basis

    assert basis is not None
    assert phase_election._part_basis(state, _TWO_TABLES, ()) == basis


@pytest.mark.parametrize(
    ("query_text", "named"),
    [
        pytest.param("ODA to Kenya by CRS purpose", {"crsPurpose"}, id="by-crs-purpose"),
        pytest.param("ODA to Kenya by purpose", {"crsPurpose"}, id="by-purpose"),
        pytest.param("ODA to Kenya by sector", {"crsPurpose"}, id="by-sector"),
        pytest.param("ODA to Kenya by CRS", set(), id="by-crs-names-a-dataset"),
    ],
)
def test_a_breakdown_names_the_property_its_words_cover_most(query_text: str, named: set[str]):
    state = _state([], llm=_StubLLM(None), frame=_framed({"Kenya": ("destination",)}))
    state.variable = "ODA"

    asked = phase_rank_bind._asked_breakdown_properties(
        state, {"crsPurpose", "crsChannel", "crsTypeOfFlow"}, query_text=query_text
    )

    assert asked == named
