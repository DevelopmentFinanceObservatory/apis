"""An alternate that settles the bind reply on its own shape mints the identity the same
question electing it mints (`_alternate_replay.assert_alternates_replay`), on the CRS and
imputed multilateral fixtures that offer one."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from origin_catalogue import BASE, Catalogue
from origin_catalogue.families import FamilyKey
from search.engine import bind as bind_module
from search.engine.bind import SlotBindingDraft
from search.engine.clients.graph import EngineGraphClient
from search.engine.qualifier_match import QualifierMatch
from search.engine.quantity_read import QuantityOutput
from search.engine.region import candidates as candidates_module
from search.engine.region import phase_place_materialise
from search.engine.region import pipeline as pipeline_module
from search.engine.region.phase_election import SettledShape
from search.engine.region.phase_place_materialise import Drop
from search.engine.region.state import CodeRule, ResolveState
from search.engine.retrieval.bound_values import RoleKeys
from search.engine.shape import ShapeDraft, SlotKeyDraft
from tests.engine import test_aid_dataset_bind_e2e as aid
from tests.engine import test_candidate_provenance as provenance
from tests.engine import test_zero_observation_election as zero_observation
from tests.engine._alternate_replay import (
    Answer,
    _observed,
    assert_alternates_replay,
    bound_slots,
)
from tests.engine._binders import ReplyBinder, elected_reply
from tests.engine._quantity import NO_QUANTITY

# The aid fixtures' coverage and recorded exclusion reads, applied to every question here.
from tests.engine.test_aid_dataset_bind_e2e import (  # noqa: F401 (autouse fixtures)
    _coverage,
    _read_recorded_exclusions,
)
from tests.origin_catalogue.fake_catalogue import provenance_row, restrictive_catalogue
from tests.origin_catalogue.support import build_arc_tables


def _aid_to_kenya(
    variable: str, *members: str, drafted: tuple[SlotBindingDraft, ...] = ()
) -> Callable[[], Answer]:
    """`variable` to Kenya, electing the shape of the first of `members` with the reply
    drafting `drafted`, and nominating the second's."""
    return lambda: aid._resolve_scripted(
        f"{variable} to Kenya",
        aid._ScriptedLLM(variable, drafted=drafted, also_plausible=[1]),
        graph=aid._graph(variable, members=members),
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
        "_LITERACY_NODES",
        {
            **zero_observation._LITERACY_NODES,
            "FEMALE": {"label": "FEMALE", "type": "GenderType"},
            _ADULT_UPPER_FEMALE_LITERACY_SV: zero_observation._literacy_node(
                "Adult female literacy rate, upper case",
                "FEMALE",
                denom="Count_Person_15OrMoreYears",
                meas_prop="literacy",
            ),
        },
    )
    return zero_observation._resolve_stray_gender(
        zero_observation._ADULT_FEMALE_LITERACY_SV,
        [
            _ADULT_UPPER_FEMALE_LITERACY_SV,
            zero_observation._YOUTH_FEMALE_LITERACY_SV,
            zero_observation._YOUTH_MALE_LITERACY_SV,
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
            _aid_to_kenya(aid._E, aid._COMMITMENTS_MEMBER, aid._IMPUTED_MEMBER),
            id="crs-commitments-beside-imputed-aid",
        ),
        pytest.param(
            _aid_to_kenya(aid._E, aid._CRS_MEMBER, aid._IMPUTED_MEMBER),
            id="crs-disbursements-beside-imputed-aid",
        ),
        pytest.param(
            _aid_to_kenya(aid._E, aid._IMPUTED_MEMBER, aid._CRS_MEMBER),
            id="imputed-aid-beside-crs-disbursements",
        ),
        pytest.param(
            lambda: provenance._run(
                provenance._QUERY,
                provenance._ElectShape0AlsoPlausibleShape1LLM(),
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
        lambda: provenance._run(
            provenance._NEUTRAL_QUERY, _FlowDraftingLLM(_ODA), binder=ReplyBinder()
        ),
    )
    (spec,) = specs.values()
    assert bound_slots(spec)["crsTypeOfFlow"] == {"state": "value", "ref": _ODA}


_AGE_SLOT = SlotKeyDraft(axis="how", property_dcid="undataAge", label="age")
_UNDER_FIVE = "undata/AGE-Y0T4"


def _held_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read every held family as the whole family a walk can elect
    (`bound_values.held_family_exact`), as the catalogue holds a UN family: what its
    taxonomy lacks, the family lacks (`bind.identity_population`)."""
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
    """An alternate's settling reads the shape in play and its own places, so the memo
    serves it once per elected shape and assignment of its places
    (`phase_place_materialise._alternate_settled`): settled again after a stand-in takes
    the elected shape's place, and after the part binds the alternate's places again
    beside the same elected shape, never reused from before."""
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
        alternate_settles_beside=None,
        alternate_place_roles={2: "recipient"},
        pre_election=SimpleNamespace(),
    )
    settled = cast(ResolveState, state)

    first = phase_place_materialise._alternate_settled(settled, 2)
    again = phase_place_materialise._alternate_settled(settled, 2)
    state.shape_draft = stand_in
    after = phase_place_materialise._alternate_settled(settled, 2)
    state.alternate_plans[2] = object()
    state.alternate_place_roles = {2: "donor"}
    rebound = phase_place_materialise._alternate_settled(settled, 2)

    assert again is first and after is not first and rebound is not after
    assert settled_beside == [elected, stand_in, stand_in]
    assert 2 not in state.alternate_plans


def test_an_alternate_whose_settling_raises_drops_and_the_others_plan(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """The alternates settle off the event loop (`ready_alternate_plans`), and one whose
    settling raises drops, logged at warning, while the others are planned."""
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
        alternate_settles_beside=None,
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
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def _hold_literacy_families(bind_catalogue: Callable[[Catalogue], None]) -> None:
    """Bind a catalogue holding the unsexed, adult female and youth female literacy rates of
    `test_zero_observation_election._resolve_stray_gender`, each the whole of its family,
    so the nominees' gender taxonomies are exact (`ShapeDraft.held_family`)."""
    arcs = {
        zero_observation._LITERACY_UNSEXED_SV: zero_observation._literacy_node(
            "Literacy rate", None
        )["arcs"],
        zero_observation._ADULT_FEMALE_LITERACY_SV: zero_observation._literacy_node(
            "Adult female literacy rate",
            "Female",
            denom="Count_Person_15OrMoreYears",
            meas_prop="literacy",
        )["arcs"],
        zero_observation._YOUTH_FEMALE_LITERACY_SV: zero_observation._literacy_node(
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

    result = zero_observation._resolve_stray_gender(
        zero_observation._LITERACY_UNSEXED_SV,
        [zero_observation._ADULT_FEMALE_LITERACY_SV, zero_observation._YOUTH_FEMALE_LITERACY_SV],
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
    grounding leaves the set as written (`bind.identity_population`), and the walk of the
    youth family narrows it to Female (`phase_place_materialise._alternate_on_walked`), as
    the same question electing youth literacy narrows it (`_narrow_to_walked`). The served
    alternate records "Male" as a requirement that departs and refuses nothing
    (`candidate_collapse._record_narrowed_out`), the one the question electing youth
    literacy records and answers under."""

    def resolve() -> Answer:
        return zero_observation._resolve_by_sex(
            [*zero_observation._ADULT_BY_SEX, zero_observation._YOUTH_FEMALE_BY_SEX],
            ["Female", "Male"],
            walk=True,
        )

    specs = assert_alternates_replay(monkeypatch, resolve)

    assert sorted(
        (index, bound_slots(spec)["gender"]["state"]) for index, spec in specs.items()
    ) == [(1, "set"), (2, "value")]
    assert bound_slots(specs[2])["gender"]["ref"] == "Female"
    offered, _response = _observed(monkeypatch, resolve)
    electing, answer = _observed(monkeypatch, resolve, chosen=2)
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
