"""An alternate that settles the bind reply on its own shape mints the identity the same
question electing it mints (`_alternate_replay.assert_alternates_replay`), on the CRS and
imputed multilateral fixtures that offer one."""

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
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.answer.candidates import phase_place_materialise
from dfo_apis.search.resolve.answer.candidates.build import alternates as candidates_module
from dfo_apis.search.resolve.answer.candidates.phase_place_materialise import Drop
from dfo_apis.search.resolve.election import alternate_guard
from dfo_apis.search.resolve.election import phase_election as phase_election_module
from dfo_apis.search.resolve.election.phase_election import SettledShape
from dfo_apis.search.resolve.grounding.state import CodeRule, ResolveState
from dfo_apis.search.resolve.parts import pipeline as pipeline_module
from dfo_apis.search.resolve.readings import value_labels as value_labels_module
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
from tests.apis.search.resolve.answer import test_zero_observation_election as zero_observation
from tests.apis.search.resolve.parts import test_candidate_provenance as provenance
from tests.apis.search.service.entry import test_aid_dataset_bind_e2e as aid

# The aid fixtures' coverage and recorded exclusion reads, applied to every question here.
from tests.apis.search.service.entry.test_aid_dataset_bind_e2e import (  # noqa: F401 (autouse fixtures)
    _coverage,
    _read_recorded_exclusions,
)
from tests.apis.search.support._alternate_replay import (
    Answer,
    assert_alternates_replay,
    bound_slots,
    observed,
)
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._builders import sv_arcs
from tests.apis.search.support._quantity import NO_QUANTITY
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
    "_read_recorded_exclusions",
)


def _aid_to_kenya(
    variable: str, *members: str, drafted: tuple[SlotBindingDraft, ...] = ()
) -> Callable[[], Answer]:
    """`variable` to Kenya, electing the shape of the first of `members` with the reply
    drafting `drafted`, and nominating the second's."""
    return lambda: aid.resolve_scripted(
        f"{variable} to Kenya",
        aid.ScriptedLLM(variable, drafted=drafted, also_plausible=[1]),
        graph=aid.aid_graph(variable, members=members),
        binder=ReplyBinder(),
    )


# Official development assistance, a flow the financial-obligation alternate holds and its
# first recalled member, at flow 30, does not.
_ODA = "CRSTypeOfFlow10"


# An adult literacy rate spelled with an upper-case gender value, beside the adult female
# literacy rate in one family, so the family's gender taxonomy holds two values equal to
# "female" once normalised.
_ADULT_UPPER_FEMALE_LITERACY_SV = "Literacy_Person_15OrMore_UpperFemale_ReplayZeroObsGuard"


def _female_literacy_with_two_spellings(monkeypatch: pytest.MonkeyPatch) -> Answer:
    """ "literacy rate in Bangladesh" electing the adult literacy rate, whose gender
    taxonomy holds Female and FEMALE, with the reply drafting ``female`` on gender, and the
    youth literacy rate, of a female and a male member, nominated. Grounding on the elected
    shape leaves gender to the engine, the value equalling two taxonomy values
    (`bind._grounded_in_taxonomy`); on the youth shape it binds Female."""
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
        # No word of the query names the gender, so only the reply's draft binds it.
        "literacy rate",
    )


def test_an_alternate_grounds_the_reply_as_written_on_its_own_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    """A value the elected shape's grounding leaves to the engine still reaches an
    alternate whose shape grounds it, as a reply electing that shape does
    (`ResolveState.reply_drafts`)."""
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
    """Elect the CRS grant-equivalent shape with the reply drafting `flow` on
    ``crsTypeOfFlow``, and nominate the financial-obligation shape."""

    def __init__(self, flow: str) -> None:
        self._flow = flow

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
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
    """A flow type the reply drafts on the CRS shape (``crsTypeOfFlow=10``), beside a
    question whose words name no flow, reaches the financial-obligation alternate, which
    declares the slot, as a reply electing that shape binds it, in place of the flow its
    first recalled member states."""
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
    """Read every held family as the whole family a walk can elect
    (`walked_members.held_family_exact`), as the catalogue holds a UN family: what its
    taxonomy lacks, the family lacks (`bind.narrows_at`)."""
    monkeypatch.setattr(
        bind_module, "held_family_exact", lambda shape: shape.held_family is not None
    )


def _age_shape() -> ShapeDraft:
    """A menu shape whose age slot holds the 5 to 9 band alone, over a family the catalogue
    holds whole (`ShapeDraft.held_family`), so the band is all the family holds."""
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
    """A state whose reply drafted the under-five band on age, and an alternate's settling
    that admits a qualifier match naming the band when `named`."""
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
    """The reply drafted the under-five band for the elected shape, and an alternate's age
    slot holds the 5 to 9 band alone. The value does not transfer, so the alternate leaves
    age to the engine (`_alternate_drafts`). Where the question names the value for the
    alternate (`value_labels.named_values`), the alternate is dropped instead, as the
    elected answer would refuse on it (`_named_unheld`)."""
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
    """An alternate's settling reads the part as it stood on entry to the election and its
    own places, so the memo serves it once per election entry and assignment of its places
    (`phase_place_materialise._alternate_settled`): kept when a copy of the elected shape
    takes its place, settled again after a stand-in's adopted replay brings an entry of its
    own, and after the part binds the alternate's places again within one election, never
    reused from before."""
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
    """The alternates settle off the event loop (`ready_alternate_plans`), and one whose
    settling raises drops, a fault in the code logged at error, while the others are
    planned."""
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
    """Bind a catalogue holding the unsexed, adult female and youth female literacy rates of
    `test_zero_observation_election.resolve_stray_gender`, each the whole of its family,
    so the nominees' gender taxonomies are exact (`ShapeDraft.held_family`)."""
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
    """ "male literacy rate in Bangladesh" elects the unsexed literacy rate, which has no
    gender slot and admits no match on gender, and the reply drafts Male there, a stray
    value. Each nominee's family, which the catalogue holds whole, holds Female alone, so
    the draft does not transfer and would leave gender to the engine, serving Female. The
    question names Male by its words (`value_labels.named_values`), so the walk drops each
    nominee (`_walk_plan`, `_named_unheld`); the guard refuses them on the stray value too,
    so the part's answer is the refusal it was."""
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
    """ "male and female literacy rate in Bangladesh" drafts Female and Male on the unsexed
    elected reading and nominates adult literacy, of a female and a male member, and youth
    literacy, of a female member alone. Each nominee's taxonomy is a recall sample, so
    grounding leaves the set as written (`bind.narrows_at`), and the walk of the
    youth family narrows it to Female (`phase_place_materialise._alternate_on_walked`), as
    the same question electing youth literacy narrows it (`_narrow_to_walked`). The served
    alternate records "Male" as a requirement that departs and refuses nothing
    (`candidate_collapse._record_narrowed_out`), the one the question electing youth
    literacy records and answers under."""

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
    """A drafted set narrows at grounding where the taxonomy is the whole family's
    (`bind.narrows_at`), and after the walk otherwise, on the elected shape
    (`_narrow_to_walked`) and on an alternate (`_alternate_on_walked`). A family the index
    carries whose taxonomy was not read from the index's rows is no whole taxonomy, so
    grounding leaves the set and the walk narrows it."""
    monkeypatch.setattr(bind_module, "identity_member_facts", lambda _shape: ({}, index_rows))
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
    """A value the walk narrows out of a drafted set departs under the label of the shape
    it was narrowed on, else one the part holds with no read
    (`value_labels.held_value_labels`): a menu shape's, then the code index's. Only a
    value none labels departs under its dcid (`phase_election.require_narrowed_out`)."""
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
    """`test_zero_observation_election`'s part whose stand-in's probe reads data, with its
    replayed election failing by `failure` after it queued a member walk and started its
    alternates' presence read, or refusing at a phase with no `failure`. Returns the walks
    and presence reads the fork queued, and the part's result or the exception it raised."""
    fork_walks: list[concurrent.futures.Future] = []
    fork_presence: list[concurrent.futures.Future] = []
    start_presence = phase_place_materialise._start_alternates_presence_read
    facet_requests = phase_place_materialise._phase_facet_requests

    def queued_presence(state, plan):
        if not state.read_empty:
            return start_presence(state, plan)
        # As `_submit_alternates_read` queues it: a slot held until the read ends.
        assert phase_place_materialise._ALTERNATES_SLOTS.acquire(blocking=False)
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.add_done_callback(lambda _: phase_place_materialise._ALTERNATES_SLOTS.release())
        fork_presence.append(future)
        return future

    async def failing_facet_requests(state):
        if not state.read_empty:
            return await facet_requests(state)
        # A walk the fork queued behind a busy pool (`_start_alternate_walks`).
        fork_walks.append(concurrent.futures.Future())
        state.alternate_walks[("queued by the fork",)] = fork_walks[-1]
        # A scope only the fork's reading consulted.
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
    """Plan the alternate at menu index 1 beside an elected shape (`ready_alternate_plans`),
    its settling (`_settle_each`) or plan (`_guarded_plan`) failing by `failure` at `site`,
    or its settled bindings refusing with no `failure`. Returns the part's state, whether
    the answer is degraded, and the exception planning raised, if any."""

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
    """An optional reading beside the elected one, a stand-in's replayed election
    (`_replayed_election`) or an alternate's settling (`_settle_each`) or plan
    (`_guarded_plan`), drops by one rule wherever it fails (`_failed_optional_read`): the
    elected result stands, a read it lost (`degraded_reads.LOST_READ_ERRORS`) degrades the
    answer and is logged at warning, a fault in the code is logged at error and degrades
    nothing, a refusal does neither, and cancellation propagates. No read the reading
    queued is left queued."""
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
    """A sampled claim selects no member until the walk confirms it, so the walk reads the
    family with the claim open. Where that family holds no member, the alternate is judged
    unrealisable on the same open bindings, and a claim the walk left open does not drop
    it (`candidates.walk_alternate`)."""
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
    """A walk's result carries the plan's records of where its slots came from
    (`candidates._Alternate`), so two plans that differ in one share no walk
    (`_walk_key`)."""
    roles = cast(Any, SimpleNamespace(role_keys=SimpleNamespace(bound=(), open=())))
    plan = phase_place_materialise._WalkPlan(_age_shape(), [], roles)
    other = dataclasses.replace(plan, **{field: frozenset({"undataAge"})})

    assert phase_place_materialise._walk_key(1, plan) != phase_place_materialise._walk_key(1, other)


# The population kinds the engine tells apart, as the facts each reads: whether the index
# carries the identity's rows, whether the slot taxonomy was read from them, whether the
# catalogue holds the family whole, and whether it holds any member of it.
_POPULATION_KINDS = {
    "index_rows": (True, True, False, False),
    "index_rows_recalled_taxonomy": (True, False, False, False),
    "held_family_exact": (False, False, True, True),
    "held_family_floor": (False, False, False, True),
    "recall_sample": (False, False, False, False),
}


def _population_kind(monkeypatch: pytest.MonkeyPatch, kind: str) -> ShapeDraft:
    """`_age_shape` read as population `kind`, its claim population every member asserting
    ``gender=Female``."""
    index_rows, taxonomy_from_index, exact, holds = _POPULATION_KINDS[kind]
    female = sv_arcs(
        pop_type="Person", meas_prop="count", stat_type="measuredValue", label="f", gender="Female"
    )
    population = {"Count_Person_Female": ArcsMemberFacts(arcs=female)}
    for module in (bind_module, phase_election_module):
        monkeypatch.setattr(
            module, "identity_member_facts", lambda _shape: (population, index_rows)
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
    """Each population kind (`bind.population_kind`) answers the engine's three questions of
    it by one table: whether a drafted set narrows at grounding (`bind.narrowed_to_held`)
    or on the walked family (`_narrow_to_walked`, `_alternate_on_walked`), whether a
    ``sole_option`` claim is judged on the whole family or marked sampled for the walk
    (`phase_election._validate_sole_option_bindings`), and whether a bound value no member
    holds reads open in the alternate guard (`AlternateJudge.selected_members`). The guard
    reads the members its query selects, so a read the index decides and an exact elected
    set (`ShapeDraft.sv_arc_facts_complete`) close it whatever the kind."""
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
