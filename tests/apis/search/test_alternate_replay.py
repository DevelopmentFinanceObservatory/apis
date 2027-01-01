from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import logging
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.binding import bind as bind_module
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.measure_election import RoleKeys
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    note_unsettled_scope,
    recording_degraded_reads,
)
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from search.engine.region import alternate_guard, phase_place_materialise
from search.engine.region import candidates as candidates_module
from search.engine.region import phase_election as phase_election_module
from search.engine.region import pipeline as pipeline_module
from search.engine.region import value_labels as value_labels_module
from search.engine.region.phase_election import SettledShape
from search.engine.region.phase_place_materialise import Drop
from search.engine.region.state import CodeRule, ResolveState
from tests.apis.search import test_aid_dataset_bind_e2e as aid
from tests.apis.search import test_candidate_provenance as provenance
from tests.apis.search import test_zero_observation_election as zero_observation
from tests.apis.search.support._alternate_replay import (
    Answer,
    assert_alternates_replay,
    bound_slots,
    observed,
)
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._builders import sv_arcs

# The aid fixtures' coverage and recorded exclusion reads, applied to every question here.
from tests.apis.search.test_aid_dataset_bind_e2e import (  # noqa: F401 (autouse fixtures)
    _coverage,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


def _aid_to_kenya(
    variable: str, *members: str, drafted: tuple[SlotBindingDraft, ...] = ()
) -> Callable[[], Answer]:
    return lambda: aid.resolve_scripted(
        f"{variable} to Kenya",
        aid.ScriptedLLM(variable, drafted=drafted, also_plausible=[1]),
        graph=aid.aid_graph(variable, members=members),
        binder=ReplyBinder(),
    )


# Official development assistance, a flow the financial-obligation alternate has and its first
# recalled member, at flow 30, does not.
_ODA = "CRSTypeOfFlow10"


# An upper-case gender spelling beside the adult female rate, so the family's taxonomy has two
# values equal to "female" once normalised.
_ADULT_UPPER_FEMALE_LITERACY_SV = "Literacy_Person_15OrMore_UpperFemale_ReplayZeroObsGuard"


def _female_literacy_with_two_spellings(monkeypatch: pytest.MonkeyPatch) -> Answer:
    monkeypatch.setattr(
        zero_observation,
        "LITERACY_NODES",
        {
            **zero_observation.LITERACY_NODES,
            "FEMALE": {"label": "FEMALE", "type": "GenderType"},
            _ADULT_UPPER_FEMALE_LITERACY_SV: zero_observation.literacy_node(
                "Adult female literacy rate, upper case",
                "FEMALE",
                denom="Count_Person_15OrMoreYears",
                meas_prop="literacy",
            ),
        },
    )
    return zero_observation.resolve_stray_gender(
        zero_observation.ADULT_FEMALE_LITERACY_SV,
        [
            _ADULT_UPPER_FEMALE_LITERACY_SV,
            zero_observation.YOUTH_FEMALE_LITERACY_SV,
            zero_observation.YOUTH_MALE_LITERACY_SV,
        ],
        ["female"],
        "literacy rate",
    )


def test_an_alternate_grounds_the_reply_as_written_on_its_own_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    assert assert_alternates_replay(
        monkeypatch, lambda: _female_literacy_with_two_spellings(monkeypatch)
    )


@pytest.mark.parametrize(
    "resolve",
    [
        pytest.param(
            _aid_to_kenya(aid.E, aid.COMMITMENTS_MEMBER, aid.IMPUTED_MEMBER),
            id="crs-commitments-beside-imputed-aid",
        ),
        pytest.param(
            _aid_to_kenya(aid.E, aid.CRS_MEMBER, aid.IMPUTED_MEMBER),
            id="crs-disbursements-beside-imputed-aid",
        ),
        pytest.param(
            _aid_to_kenya(aid.E, aid.IMPUTED_MEMBER, aid.CRS_MEMBER),
            id="imputed-aid-beside-crs-disbursements",
        ),
        pytest.param(
            lambda: provenance.run(
                provenance.QUERY,
                provenance.ElectShape0AlsoPlausibleShape1LLM(),
                binder=ReplyBinder(),
            ),
            id="crs-oda-standard-grants-beside-a-financial-obligation",
        ),
    ],
)
def test_an_alternate_mints_the_identity_electing_it_mints(
    monkeypatch: pytest.MonkeyPatch, resolve: Callable[[], Answer]
):
    assert assert_alternates_replay(monkeypatch, resolve)


class _FlowDraftingLLM:
    def __init__(self, flow: str) -> None:
        self._flow = flow

    async def generate_structured(self, *, prompt, system, schema):
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="what",
                    property_dcid="crsTypeOfFlow",
                    kind="value",
                    value_dcids=[self._flow],
                )
            ],
            also_plausible=[1],
        ), None


def test_a_flow_type_the_reply_drafts_on_the_elected_shape_reaches_the_alternate(
    monkeypatch: pytest.MonkeyPatch,
):
    specs = assert_alternates_replay(
        monkeypatch,
        lambda: provenance.run(
            provenance.NEUTRAL_QUERY, _FlowDraftingLLM(_ODA), binder=ReplyBinder()
        ),
    )
    (spec,) = specs.values()
    assert bound_slots(spec)["crsTypeOfFlow"] == {"state": "value", "ref": _ODA}


_AGE_SLOT = SlotKeyDraft(axis="how", property_dcid="undataAge", label="age")
_UNDER_FIVE = "undata/AGE-Y0T4"


def _held_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bind_module, "held_family_exact", lambda shape: shape.held_family is not None
    )


def _age_shape() -> ShapeDraft:
    return ShapeDraft(
        shape_id="age_5_to_9",
        label="age 5 to 9",
        pop_type_dcid="Person",
        meas_prop_dcid="count",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(_AGE_SLOT,),
        slot_taxonomy={"how:undataAge": ["undata/AGE-Y5T9"]},
        held_family=FamilyKey("Person", "count", "measuredValue", None, None, False, False),
    )


def _drafting_under_five(*, named: bool) -> tuple[ResolveState, SettledShape]:
    match = QualifierMatch(
        code_system="undataAge",
        code_dcid=_UNDER_FIVE,
        label="under 5 years",
        source="label",
        matched_text="under-five",
    )
    state = SimpleNamespace(
        reply_drafts=(
            SlotBindingDraft(
                axis="how", property_dcid="undataAge", kind="value", value_dcids=[_UNDER_FIVE]
            ),
        ),
        stray_drafts=(),
        stray_requirements=(),
        capped_shapes=[],
        variable="population",
        dropped_qualifier_phrases=(),
        query_text=None,
    )
    settled = SimpleNamespace(
        reply=SimpleNamespace(admitted_qualifiers=(match,) if named else (), menu_choices=())
    )
    return cast("ResolveState", state), cast("SettledShape", settled)


@pytest.mark.parametrize(
    ("named", "dropped"),
    [
        pytest.param(False, (), id="reply-only-opens-its-slot"),
        pytest.param(True, (("undataAge", _UNDER_FIVE),), id="named-drops-the-alternate"),
    ],
)
def test_a_drafted_value_the_alternates_shape_lacks_opens_or_drops_by_the_questions_words(
    named, dropped, monkeypatch: pytest.MonkeyPatch
):
    _held_whole(monkeypatch)
    state, settled = _drafting_under_five(named=named)
    shape = _age_shape()

    assert [
        (draft.property_dcid, draft.kind, draft.value_dcids)
        for draft in phase_place_materialise._alternate_drafts(state, shape)
    ] == [("undataAge", "unbound", [])]
    assert phase_place_materialise._named_unheld(state, shape, settled) == dropped


def test_an_alternate_settles_again_beside_another_elected_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    """An alternate's settling reads the part as it stood on entry to the election, so it is
    memoised per election entry and place assignment and never reused from before
    (`phase_place_materialise._alternate_settled`).
    """
    settled_beside: list[object] = []

    def settle(_entry, shape, drafts, binder, **_kwargs):
        settled_beside.append(state.shape_draft)
        return object()

    monkeypatch.setattr(phase_place_materialise, "settle_shape", settle)
    monkeypatch.setattr(phase_place_materialise, "_alternate_drafts", lambda _state, _shape: [])
    monkeypatch.setattr(phase_place_materialise, "_alternate_binder", lambda _state, _index: None)
    elected, stand_in, alternate = object(), object(), object()
    state = SimpleNamespace(
        capped_shapes=[elected, stand_in, alternate],
        shape_draft=elected,
        alternate_settles={},
        alternate_plans={},
        alternate_settles_entry=None,
        alternate_place_roles={2: "recipient"},
        pre_election=SimpleNamespace(),
    )
    settled = cast(ResolveState, state)

    first = phase_place_materialise._alternate_settled(settled, 2)
    again = phase_place_materialise._alternate_settled(settled, 2)
    state.shape_draft = dataclasses.replace(_age_shape(), shape_id="breakdown copy")
    copied = phase_place_materialise._alternate_settled(settled, 2)
    state.shape_draft, state.pre_election = stand_in, SimpleNamespace()
    after = phase_place_materialise._alternate_settled(settled, 2)
    state.alternate_plans[2] = object()
    state.alternate_place_roles = {2: "donor"}
    rebound = phase_place_materialise._alternate_settled(settled, 2)

    assert again is first and copied is first
    assert after is not first and rebound is not after
    assert settled_beside == [elected, stand_in, stand_in]
    assert 2 not in state.alternate_plans


def test_an_alternate_whose_settling_raises_drops_and_the_others_plan(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    threads: list[threading.Thread] = []

    def settle(_entry, shape, drafts, binder, **_kwargs):
        threads.append(threading.current_thread())
        if shape == "faulty":
            raise ValueError("a fault in the settling")
        return SimpleNamespace(refusal="no_member", repair=None)

    monkeypatch.setattr(phase_place_materialise, "settle_shape", settle)
    monkeypatch.setattr(phase_place_materialise, "_alternate_drafts", lambda _state, _shape: [])
    monkeypatch.setattr(phase_place_materialise, "_alternate_binder", lambda _state, _index: None)
    elected = object()
    state = SimpleNamespace(
        capped_shapes=[elected, "faulty", "refusing"],
        shape_draft=elected,
        elected_index=0,
        breakdown_rivals={},
        variable_index=0,
        alternate_settles={},
        alternate_plans={},
        alternate_settles_entry=None,
        alternate_place_roles={1: "recipient", 2: "recipient"},
        pre_election=SimpleNamespace(),
    )

    with caplog.at_level(logging.WARNING, logger=phase_place_materialise.logger.name):
        asyncio.run(phase_place_materialise.ready_alternate_plans(cast(ResolveState, state)))

    assert state.alternate_plans == {
        1: Drop("its settling or plan raised ValueError"),
        2: Drop("its settled bindings refuse (no_member)"),
    }
    assert threading.main_thread() not in threads
    assert [record.levelno for record in caplog.records] == [logging.ERROR]


def _hold_literacy_families(bind_catalogue: Callable[[Catalogue], None]) -> None:
    arcs = {
        zero_observation.LITERACY_UNSEXED_SV: zero_observation.literacy_node("Literacy rate", None)[
            "arcs"
        ],
        zero_observation.ADULT_FEMALE_LITERACY_SV: zero_observation.literacy_node(
            "Adult female literacy rate",
            "Female",
            denom="Count_Person_15OrMoreYears",
            meas_prop="literacy",
        )["arcs"],
        zero_observation.YOUTH_FEMALE_LITERACY_SV: zero_observation.literacy_node(
            "Youth female literacy rate",
            "Female",
            denom="Count_Person_15To24Years",
            meas_prop="youthLiteracy",
        )["arcs"],
    }
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_LITERACY_SOURCE, BASE)],
            base_variables={dcid: ([_LITERACY_SOURCE], []) for dcid in arcs},
            arcs=build_arc_tables(
                dfo={},
                base=arcs,
                schema={
                    denominator: {"typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]}}
                    for denominator in (
                        "Count_Person",
                        "Count_Person_15OrMoreYears",
                        "Count_Person_15To24Years",
                    )
                },
            ),
        )
    )


_LITERACY_SOURCE = "dc/base/WorldDevelopmentIndicators"


def test_a_stray_value_the_question_names_drops_an_alternate_whose_taxonomy_lacks_it(
    monkeypatch: pytest.MonkeyPatch, bind_catalogue: Callable[[Catalogue], None]
):
    _hold_literacy_families(bind_catalogue)
    _held_whole(monkeypatch)
    placed: list[ResolveState] = []
    facet_requests = pipeline_module._phase_facet_requests

    async def recording(state: ResolveState):
        placed.append(state)
        return await facet_requests(state)

    monkeypatch.setattr(
        pipeline_module,
        "_PHASES",
        tuple(recording if phase is facet_requests else phase for phase in pipeline_module._PHASES),
    )

    result = zero_observation.resolve_stray_gender(
        zero_observation.LITERACY_UNSEXED_SV,
        [zero_observation.ADULT_FEMALE_LITERACY_SV, zero_observation.YOUTH_FEMALE_LITERACY_SV],
        ["Male"],
        "male literacy rate",
    )

    (state,) = placed
    assert all(state.capped_shapes[index].held_family is not None for index in (1, 2))
    assert not any(match.code_system == "gender" for match in state.admitted_qualifiers)
    assert [
        phase_place_materialise._walk_plan(
            state, index, state.capped_shapes[index], elected_has_data=True
        )
        for index in (1, 2)
    ] == [None, None]
    assert (result.status, result.no_data_reason) == ("no_data", "qualifier_not_bound")


def test_an_alternate_narrows_a_drafted_set_on_its_walked_family_as_electing_it_does(
    monkeypatch: pytest.MonkeyPatch,
):
    """Each nominee's taxonomy is a recall sample, so grounding leaves the set as written
    (`bind.narrows_at`) and the walk of the youth family narrows it to Female, as the question
    electing youth literacy does.
    """

    def resolve() -> Answer:
        return zero_observation.resolve_by_sex(
            [*zero_observation.ADULT_BY_SEX, zero_observation.YOUTH_FEMALE_BY_SEX],
            ["Female", "Male"],
            walk=True,
        )

    specs = assert_alternates_replay(monkeypatch, resolve)

    assert sorted(
        (index, bound_slots(spec)["gender"]["state"]) for index, spec in specs.items()
    ) == [(1, "set"), (2, "value")]
    assert bound_slots(specs[2])["gender"]["ref"] == "Female"
    offered, _response = observed(monkeypatch, resolve)
    electing, answer = observed(monkeypatch, resolve, chosen=2)
    assert offered.state is not None and electing.state is not None
    assert [(fact.code, fact.asked) for fact in answer.departure_facts.values()] == [
        ("measure_not_applied", "Male")
    ]
    narrowed = [
        requirement
        for requirement in electing.state.requirements
        if isinstance(requirement.rule, CodeRule) and not requirement.refuses
    ]
    assert [requirement.rule.codes for requirement in narrowed] == [("Male",)]
    assert all(requirement in offered.state.requirements for requirement in narrowed)


@pytest.mark.parametrize(
    ("index_rows", "taxonomy_from_index", "grounding_narrows"),
    [
        pytest.param(True, True, True, id="index-family-index-taxonomy"),
        pytest.param(True, False, False, id="index-family-unstamped-taxonomy"),
        pytest.param(False, False, False, id="recall-sample"),
    ],
)
def test_the_walk_narrows_exactly_the_sets_grounding_leaves_as_written(
    monkeypatch: pytest.MonkeyPatch,
    index_rows: bool,
    taxonomy_from_index: bool,
    grounding_narrows: bool,
):
    """A family the index carries whose taxonomy was not read from its rows is no whole taxonomy, so
    grounding leaves the set and the walk narrows it.
    """
    rows = (object(),) if index_rows else ()
    monkeypatch.setattr(bind_module, "identity_index_rows", lambda _shape: rows)
    monkeypatch.setattr(bind_module, "held_family_exact", lambda _shape: False)
    shape = dataclasses.replace(_age_shape(), slot_taxonomy_index_sourced=taxonomy_from_index)
    drafted = SlotBindingDraft(
        axis="how",
        property_dcid="undataAge",
        kind="set",
        value_dcids=["undata/AGE-Y5T9", _UNDER_FIVE],
    )
    walked: list[ShapeDraft] = []

    def narrowed_on_walked(recalled, _walked_shape, bindings, members, _role_keys):
        walked.append(recalled)
        return list(bindings), members, {}

    monkeypatch.setattr(phase_place_materialise, "_narrowed_on_walked", narrowed_on_walked)
    state = cast(
        "ResolveState",
        SimpleNamespace(
            capped_shapes=[shape, shape],
            elected_index=0,
            walked=object(),
            shape_draft=shape,
            bindings=[drafted],
            breakdown_rivals={},
        ),
    )
    alternate = SimpleNamespace(walked=object(), shape=shape, bindings=[drafted])
    plan = SimpleNamespace(roles=SimpleNamespace(role_keys=None))

    grounded = bind_module.narrowed_to_held([drafted], shape)
    phase_place_materialise._narrow_to_walked(state, cast("RoleKeys", None))
    phase_place_materialise._alternate_on_walked(
        state, 1, cast("Any", alternate), cast("Any", plan)
    )

    assert (grounded[0].value_dcids == ["undata/AGE-Y5T9"]) is grounding_narrows
    assert len(walked) == (0 if grounding_narrows else 2)


@pytest.mark.parametrize(
    ("menu_labels", "indexed", "departs"),
    [
        pytest.param({_UNDER_FIVE: "under 5 years"}, False, "under 5 years", id="menu-shape"),
        pytest.param({}, True, "Under five", id="code-index"),
        pytest.param({}, False, _UNDER_FIVE, id="dcid"),
    ],
)
def test_a_narrowed_out_value_departs_under_a_label_the_part_holds(
    monkeypatch: pytest.MonkeyPatch, menu_labels: dict[str, str], indexed: bool, departs: str
):
    index = SimpleNamespace(
        code_by_dcid=lambda dcid: (
            SimpleNamespace(label="Under five") if indexed and dcid == _UNDER_FIVE else None
        )
    )
    monkeypatch.setattr(value_labels_module, "get_index", lambda: index)
    menu = dataclasses.replace(_age_shape(), shape_id="menu", value_labels=menu_labels)
    state = cast(
        "ResolveState",
        SimpleNamespace(requirements=(), capped_shapes=[menu], stray_requirements=()),
    )

    phase_election_module.require_narrowed_out(state, "undataAge", [_UNDER_FIVE], _age_shape())

    [requirement] = state.requirements
    assert [ref.label for ref in requirement.term.named] == [departs]


_EXITS = {
    "refusal": None,
    "graph-read-fails": GraphReadError("a read failed"),
    "graph-deadline": GraphDeadlineExceededError("a read timed out"),
    "timeout": TimeoutError("a held family's decode timed out"),
    "code-fault": ValueError("a fault in the code"),
    "cancelled": asyncio.CancelledError(),
}
_LOST_EXITS = frozenset({"graph-read-fails", "graph-deadline", "timeout"})


def _failing_replay(monkeypatch: pytest.MonkeyPatch, failure: BaseException | None) -> Any:
    fork_walks: list[concurrent.futures.Future] = []
    fork_presence: list[concurrent.futures.Future] = []
    start_presence = phase_place_materialise._start_alternates_presence_read
    facet_requests = phase_place_materialise._phase_facet_requests

    def queued_presence(state, plan):
        if not state.read_empty:
            return start_presence(state, plan)
        assert phase_place_materialise._ALTERNATES_SLOTS.acquire(blocking=False)
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.add_done_callback(lambda _: phase_place_materialise._ALTERNATES_SLOTS.release())
        fork_presence.append(future)
        return future

    async def failing_facet_requests(state):
        if not state.read_empty:
            return await facet_requests(state)
        fork_walks.append(concurrent.futures.Future())
        state.alternate_walks[("queued by the fork",)] = fork_walks[-1]
        note_unsettled_scope(zero_observation.SIBLING_SV)
        if failure is not None:
            raise failure
        return state.no_data("unit_not_resolved")

    monkeypatch.setattr(phase_place_materialise, "_start_alternates_presence_read", queued_presence)
    monkeypatch.setattr(phase_place_materialise, "_phase_facet_requests", failing_facet_requests)
    try:
        result: Any = zero_observation.run(
            svs=[zero_observation.ELECTED_SV, zero_observation.SIBLING_SV],
            scores=[0.90, 0.85],
            obs={f"{zero_observation.SIBLING_SV}|country/KEN": zero_observation.KEN_OBS},
        )
    except BaseException as exc:
        result = exc
    return SimpleNamespace(result=result, walks=fork_walks, presence=fork_presence)


def _failing_alternate(
    monkeypatch: pytest.MonkeyPatch, site: str, failure: BaseException | None
) -> Any:
    def settle(_entry, _shape, _drafts, _binder, **_kwargs):
        if site == "settle" and failure is not None:
            raise failure
        refusal = "no_member" if failure is None else None
        return SimpleNamespace(refusal=refusal, repair=None)

    def alternate_plan(_state, _index):
        assert failure is not None
        raise failure

    monkeypatch.setattr(phase_place_materialise, "settle_shape", settle)
    monkeypatch.setattr(phase_place_materialise, "_alternate_drafts", lambda _state, _shape: [])
    monkeypatch.setattr(phase_place_materialise, "_alternate_binder", lambda _state, _index: None)
    if site == "plan" and failure is not None:
        monkeypatch.setattr(phase_place_materialise, "_alternate_plan", alternate_plan)
    elected = object()
    state = SimpleNamespace(
        capped_shapes=[elected, "alternate"],
        shape_draft=elected,
        elected_index=0,
        breakdown_rivals={},
        variable_index=0,
        alternate_settles={},
        alternate_plans={},
        alternate_walks={},
        alternate_settles_entry=None,
        alternate_place_roles={1: "recipient"},
        pre_election=SimpleNamespace(),
    )
    record = DegradedReads()
    raised: BaseException | None = None
    with recording_degraded_reads(into=record):
        try:
            asyncio.run(phase_place_materialise.ready_alternate_plans(cast(ResolveState, state)))
        except BaseException as exc:
            raised = exc
    return SimpleNamespace(state=state, degraded=record.degraded, raised=raised)


@pytest.mark.parametrize("exit_", list(_EXITS))
@pytest.mark.parametrize("site", ["replay", "settle", "plan"])
def test_a_failed_optional_reading_drops_by_one_rule(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, site: str, exit_: str
):
    """An optional reading drops by one rule (`_failed_optional_read`): a lost read degrades the
    answer, a code fault is logged at error, a refusal does neither, and cancellation propagates.
    """
    failure = _EXITS[exit_]
    lost = exit_ in _LOST_EXITS
    with caplog.at_level(logging.WARNING, logger=phase_place_materialise.logger.name):
        if site == "replay":
            replay = _failing_replay(monkeypatch, failure)
            [walk] = replay.walks
            [presence] = replay.presence
            assert walk.cancelled()
            assert presence.cancelled()
            assert (
                phase_place_materialise._ALTERNATES_SLOTS._value
                == phase_place_materialise._ALTERNATES_WORKERS
            )
            if exit_ == "cancelled":
                assert isinstance(replay.result, asyncio.CancelledError)
                return
            assert (replay.result.status, replay.result.no_data_reason) == (
                "no_data",
                "no_observations",
            )
            degraded = replay.result.degraded
        else:
            planned = _failing_alternate(monkeypatch, site, failure)
            assert planned.state.alternate_walks == {}
            if exit_ == "cancelled":
                assert isinstance(planned.raised, asyncio.CancelledError)
                return
            assert planned.raised is None
            assert planned.state.elected_index == 0
            expected = (
                "its settled bindings refuse (no_member)"
                if failure is None
                else f"its settling or plan raised {type(failure).__name__}"
            )
            assert planned.state.alternate_plans == {1: Drop(expected)}
            degraded = planned.degraded

    assert degraded is lost
    levels = {
        record.levelno
        for record in caplog.records
        if "lost a read" in record.getMessage() or " raised " in record.getMessage()
    }
    if failure is None:
        assert levels == set()
    else:
        assert levels == {logging.WARNING if lost else logging.ERROR}


def test_a_role_bearing_alternate_is_judged_unrealisable_on_the_claims_its_walk_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    claim = SlotBindingDraft(
        axis="how", property_dcid="gender", kind="value", value_dcids=["Female"], sampled=True
    )
    shape = _age_shape()
    judged: list[list[SlotBindingDraft]] = []

    def unrealisable(_shape, _query, bindings):
        judged.append(list(bindings))
        return object() if any(b.sampled for b in bindings) else None

    monkeypatch.setattr(candidates_module, "_served_alternate", lambda s, _k, b, **_: (s, list(b)))
    monkeypatch.setattr(
        candidates_module,
        "elected_role_class_shape",
        lambda s, _q, **_: SimpleNamespace(
            value=s, no_member=True, walked=None, authority=SimpleNamespace(settled=True)
        ),
    )
    monkeypatch.setattr(candidates_module, "shape_query", lambda *_a, **_k: None)
    monkeypatch.setattr(candidates_module, "is_role_bearing", lambda _s: True)
    monkeypatch.setattr(candidates_module, "unrealisable_bound_values", unrealisable)

    alternate = candidates_module.walk_alternate(
        shape,
        cast(RoleKeys, SimpleNamespace(bound=(), open=())),
        [claim],
        graph=cast(EngineGraphClient, None),
    )

    assert alternate is not None
    [bindings] = judged
    assert [(b.property_dcid, b.kind) for b in bindings] == [("gender", "unbound")]


@pytest.mark.parametrize(
    "field",
    ["text_recognized", "grouped", "measure_elected", "defaulted"],
)
def test_two_plans_share_a_walk_only_where_its_result_carries_the_same(field: str):
    roles = cast(Any, SimpleNamespace(role_keys=SimpleNamespace(bound=(), open=())))
    plan = phase_place_materialise._WalkPlan(_age_shape(), [], roles)
    other = dataclasses.replace(plan, **{field: frozenset({"undataAge"})})

    assert phase_place_materialise._walk_key(1, plan) != phase_place_materialise._walk_key(1, other)


_POPULATION_KINDS = {
    "index_rows": (True, True, False, False),
    "index_rows_recalled_taxonomy": (True, False, False, False),
    "held_family_exact": (False, False, True, True),
    "held_family_floor": (False, False, False, True),
    "recall_sample": (False, False, False, False),
}


def _population_kind(monkeypatch: pytest.MonkeyPatch, kind: str) -> ShapeDraft:
    index_rows, taxonomy_from_index, exact, holds = _POPULATION_KINDS[kind]
    female = sv_arcs(
        pop_type="Person", meas_prop="count", stat_type="measuredValue", label="f", gender="Female"
    )
    population = {"Count_Person_Female": ArcsMemberFacts(arcs=female)}
    rows = (object(),) if index_rows else ()
    monkeypatch.setattr(bind_module, "identity_index_rows", lambda _shape: rows)
    monkeypatch.setattr(
        phase_election_module, "identity_member_facts", lambda _shape: (population, index_rows)
    )
    monkeypatch.setattr(bind_module, "held_family_exact", lambda _shape: exact)
    monkeypatch.setattr(bind_module, "holds_family_members", lambda _shape: holds)
    return dataclasses.replace(_age_shape(), slot_taxonomy_index_sourced=taxonomy_from_index)


@pytest.mark.parametrize(
    ("kind", "narrows_at", "claim_whole", "missing_value_open"),
    [
        pytest.param("index_rows", "grounding", True, True, id="index-rows"),
        pytest.param(
            "index_rows_recalled_taxonomy", "walk", True, True, id="index-rows-recalled-taxonomy"
        ),
        pytest.param("held_family_exact", "grounding", True, False, id="held-family-exact"),
        pytest.param("held_family_floor", "walk", True, True, id="held-family-floor"),
        pytest.param("recall_sample", "walk", False, True, id="recall-sample"),
    ],
)
@pytest.mark.parametrize("read", ["recalled", "index-decided", "exact-set"])
def test_each_population_kind_answers_each_question_by_one_table(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    narrows_at: str,
    claim_whole: bool,
    missing_value_open: bool,
    read: str,
):
    shape = _population_kind(monkeypatch, kind)
    assert bind_module.population_kind(shape) == kind
    drafted = SlotBindingDraft(
        axis="how",
        property_dcid="undataAge",
        kind="set",
        value_dcids=["undata/AGE-Y5T9", _UNDER_FIVE],
    )
    walked: list[ShapeDraft] = []

    def narrowed_on_walked(recalled, _walked_shape, bindings, members, _role_keys):
        walked.append(recalled)
        return list(bindings), members, {}

    monkeypatch.setattr(phase_place_materialise, "_narrowed_on_walked", narrowed_on_walked)
    state = cast(
        "ResolveState",
        SimpleNamespace(
            capped_shapes=[shape, shape],
            elected_index=0,
            walked=object(),
            shape_draft=shape,
            bindings=[drafted],
            breakdown_rivals={},
        ),
    )
    alternate = SimpleNamespace(walked=object(), shape=shape, bindings=[drafted])
    plan = SimpleNamespace(roles=SimpleNamespace(role_keys=None))
    grounded = bind_module.narrowed_to_held([drafted], shape)
    phase_place_materialise._narrow_to_walked(state, cast("RoleKeys", None))
    phase_place_materialise._alternate_on_walked(
        state, 1, cast("Any", alternate), cast("Any", plan)
    )
    at_grounding = grounded[0].value_dcids == ["undata/AGE-Y5T9"]
    assert ("grounding" if at_grounding else "walk") == narrows_at
    assert len(walked) == (0 if at_grounding else 2)

    claim = SlotBindingDraft(
        axis="how",
        property_dcid="gender",
        kind="value",
        value_dcids=["Female"],
        evidence="sole_option",
    )
    (validated,) = phase_election_module._validate_sole_option_bindings([claim], shape)
    assert validated.value_dcids == ["Female"]
    assert validated.sampled is not claim_whole

    members = {
        sv: ArcsMemberFacts(
            arcs=sv_arcs(
                pop_type="Person",
                meas_prop="count",
                stat_type="measuredValue",
                label=sv,
                gender=gender,
            )
        )
        for sv, gender in (("Count_Person_Female", "Female"), ("Count_Person_Male", "Male"))
    }
    monkeypatch.setattr(alternate_guard, "shape_query", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        alternate_guard,
        "shape_member_facts",
        lambda _shape, _query: (members, read == "index-decided"),
    )
    monkeypatch.setattr(alternate_guard, "shape_population_arcs", lambda _shape: {})
    reading = alternate_guard.DerivedReading(
        shape=dataclasses.replace(shape, sv_arc_facts_complete=read == "exact-set"),
        bindings=(
            SlotBindingDraft(
                axis="how", property_dcid="gender", kind="value", value_dcids=["Female"]
            ),
            SlotBindingDraft(
                axis="how", property_dcid="undataAge", kind="value", value_dcids=[_UNDER_FIVE]
            ),
        ),
        role_keys=cast("RoleKeys", SimpleNamespace(bound=(), open=())),
        named=frozenset(),
    )
    selected = alternate_guard.AlternateJudge.selected_members(cast("Any", None), reading)
    opens = missing_value_open and read == "recalled"
    assert [member.dcid for member in selected] == (["Count_Person_Female"] if opens else [])
