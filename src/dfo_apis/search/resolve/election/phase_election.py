"""Settle the elected reading before place binding: vet the election, then repair and
default its bindings (`_phase_settle`)."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace

from dfo_apis.search.binding.bind_repair import (
    apply_shape_slot_defaults,
)
from dfo_apis.search.binding.binders.base import StatedWordsRequest
from dfo_apis.search.binding.binders.house_policy import slot_values
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    read_held_families,
)
from dfo_apis.search.families.values.measure_election import (
    PartNotServed,
    RoleKeys,
    elect_measure_family,
    shape_part_datasets,
    shape_query,
    without_values,
)
from dfo_apis.search.families.values.measure_families import (
    shape_datasets,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    bind_member_values,
    bind_shared_values,
    canonical_pin_bindings,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    RETRIEVAL_SCORE_WEAK,
    SLOT_DEFAULT_NOT_APPLIED,
    SLOT_DEFAULTED,
)
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import (
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
)
from dfo_apis.search.reading.words.written_phrase import written_phrase
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _asked_breakdown_properties,
    _slot_properties,
)
from dfo_apis.search.resolve.election.rank_bind.house_shapes import (
    _bound_code_records,
    _unread_qualifier_phrases,
    operation_slot_phrases,
)
from dfo_apis.search.resolve.election.rank_bind.menus import (
    served_member_names,
    value_requirements,
)
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import (
    _log_admitted_qualifiers,
    _withheld_qualifiers,
)
from dfo_apis.search.resolve.election.rank_bind.query_records import (
    _coverage_reading,
    _coverage_records,
    _coverage_terms,
    _query_records,
    _resolve_query_qualifiers,
    _selected_members,
    _unrated_words,
    judge_value_requirements,
)
from dfo_apis.search.resolve.election.requirements import (
    record_coverage,
    record_reading,
    settle_unanswered,
)
from dfo_apis.search.resolve.election.sampled_claims import (
    sampled_claim_drafts,
    without_sampled_claims,
)
from dfo_apis.search.resolve.election.source_choice import source_record
from dfo_apis.search.resolve.election.vetted_reply import (
    _HELD,
    _UNHELD,
    RoleStageRule,
    SettledShape,
    _bound_properties,
    _coverage_rank,
    _default_disclosures,
    _elect,
    _place_binder,
    _query_rule_facts,
    _RepairedBindings,
    _served,
    _settle_vetted,
    _SettledBindings,
    _SettledReply,
    _words_name_the_election,
    query_rule_bindings,
    with_sampled_claims,
)
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    SlotDefaultDisclosure,
    code_requirement,
    unapplied_departure,
    unjudged_requirement,
    with_requirement,
)
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
    PlacedRoles,
    PlaceRoleRefusal,
)
from dfo_apis.search.resolve.places.place_roles import (
    whole_total_candidates,
)
from dfo_apis.search.resolve.places.wholes.coverage_series import (
    requested_window,
    series_reach,
)
from dfo_apis.search.resolve.readings.qualifier_readings import (
    answer_reads_measure,
    bound_value_reads_measure,
)
from dfo_apis.search.resolve.readings.value_labels import held_value_labels
from dfo_apis.search.resolve.readings.weak_score import _representative_score_is_weak
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.standard_members import (
    BreakdownDecision,
    Narrow,
    bind_named_member_values,
    bind_partition_values,
    breakdown_decision,
)
from dfo_apis.search.retrieval.units.departures import whole_total_ended_fact
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_apis.search.scope.axes.basis import (
    BASIS_RULE,
    HEADLINE_OPTION,
    SERVED_DIFFERS_RULE,
    BasisElection,
    elect_part_basis,
    measure_of,
    oda_flows,
    sector_systems,
)
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.vocabulary import measure_basis_option_id
from dfo_data_tools.indexes.code_index.model.scope_conventions import ODA_FLOW, ODA_FLOW_SYSTEM
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureAxis

logger = logging.getLogger(__name__)


async def _phase_settle(state: ResolveState) -> RegionResult | None:
    """Settle the elected reading's bindings, or return the refusal of a part they cannot
    serve.

    The election takes the shape the model chose and keeps its reply's drafts (`_elect`).
    The election's binding pipeline settles the drafts on that shape, writing nothing
    (`settle_shape`): vetting settles the reply and names the dataset the part is served
    from, and binding repair applies the domain rules and settles the bindings under the
    query's places. `_install` records the results in stage order for place binding.
    Before vetting, read the bind menu's catalogue families off the event loop
    (`read_held_families`).

    The part as it stands on entry is kept (`ResolveState.pre_election`), and the elected
    shape settles on it, as every alternate does, so no install reaches what a settling
    reads.

    On a text that names sources alone (`ResolveState.sources_alone`), the election records
    whether the request's words for the part's tables name the settled shape, once it is
    installed and whether or not the install refuses the part
    (`ResolveState.settled_measure_unnamed`), and the part goes on answering either way.
    "Kenya census" names no population count. The binder can elect that count as the closest
    measure, and the entry door chooses between the Kenya Census catalogue and the part's
    answer (`extraction_prep._answers_as_catalogue`).
    Buffered `frame` and `shape` events wait for the part's final result
    (`fanout._stream_one_variable`), which records whether the words name a measure it
    rests on (`elected_measure_unnamed`).
    """
    state.pre_election = snapshot = state.fork()
    await read_held_families(state.capped_shapes)
    _elect(state)
    settled = settle_shape(
        snapshot, state.shape_draft, state.bind_result.bindings, _place_binder(snapshot)
    )
    refused = _install(state, settled)
    state.settled_measure_unnamed = (
        state.sources_alone is not None and not _words_name_the_election(state)
    )
    return refused


def settle_shape(
    state: ResolveState,
    shape: ShapeDraft,
    drafts: Sequence[SlotBindingDraft],
    assign_places: Callable[[ShapeDraft], PlacedRoles],
    *,
    engine_authored_properties: frozenset[str] | None = None,
) -> SettledShape:
    """The election's bindings of `shape` under a reply's `drafts`, with every record and
    refusal they give, read from `state` with nothing written to it.

    Vetting settles the drafts on the shape and names the dataset the part is served from
    under them (`_settle_vetted`). Binding repair binds values shared by the family or
    the variables for the publisher code, applies the query rules and settles the
    bindings under the query's places
    (`_settle_repair`). `assign_places` assigns the query's places to a shape without
    writing to it (`place_roles.placed_roles`). It runs on `shape` for the role keys the
    served dataset is named under, and on the served shape for the places binding repair
    settles under. The region record either assignment settles rides on the result
    (`SettledShape.region_record`, `_RepairedBindings.region_record`). A refusal ends the
    settling where it arises (`SettledShape.refusal`). `_install` puts the result on the
    state as the elected reading's, and an alternate keeps it and installs nothing
    (`alternate_plans._alternate_settled`).

    `engine_authored_properties` are the properties an engine rule bound, which trigger no
    declared default (`QueryRuleFacts.engine_authored_properties`): the part's measure
    election (`ResolveState.measure_elected_properties`) when not given. The state caches
    the code matcher for each shape (`ResolveState.held_codes_of`).
    """
    vetted = _settle_vetted(state, shape, drafts, assign_places)
    if vetted.unheld:
        return vetted
    repair = _settle_repair(
        state,
        vetted.served,
        vetted.bindings,
        assign_places,
        admitted_qualifiers=vetted.reply.admitted_qualifiers,
        menu_choices=vetted.reply.menu_choices,
        engine_authored_properties=(
            state.measure_elected_properties
            if engine_authored_properties is None
            else engine_authored_properties
        ),
    )
    return replace(vetted, repair=repair)


def _install(state: ResolveState, settled: SettledShape) -> RegionResult | None:
    """Put `settled`, the elected shape's bindings (`settle_shape`), on the state: what
    vetting settled (`_install_vetted`), then what binding repair settled
    (`_install_repaired`). Return the refusal of either."""
    refused = _install_vetted(state, settled)
    if refused is not None:
        return refused
    assert settled.repair is not None  # `settle_shape` repairs every shape vetting admits
    return _install_repaired(state, settled.repair)


def _install_vetted(state: ResolveState, vetted: SettledShape) -> RegionResult | None:
    """Install vetted bindings (`_settle_vetted`) or refuse a code absent from all tables
    in the part's source scope.

    The reply's settled bindings and records go on the state (`_install_reply`), then the
    region record the places settled (`_install_region_record`), and the shape naming the
    served dataset becomes the elected shape (`_install_served_shape`). A weak retrieval
    score warns and does not set any status (`status_rule`). Each tie the bindings
    leave unresolved, and each code a declined reading cannot bind, is a requirement; the
    dataset the elected shape names binds the source, and the measure values the elected
    shape includes are recorded, with a requirement for each it does not."""
    reply = vetted.reply
    # The grounded bindings vetting settled, which include the values grounding narrowed out
    # of a drafted set (`SlotBindingDraft.narrowed_out`). The vetted ones replace them.
    grounded = tuple(state.bind_result.bindings)
    _install_reply(state, reply)
    _install_region_record(state, vetted.region_record)
    _install_served_shape(state, vetted.served)
    if vetted.unheld:
        return state.no_data(
            "qualifier_not_bound", unbound_qualifiers=(*vetted.unheld, *settle_unanswered(state))
        )
    shape_draft: ShapeDraft = state.shape_draft
    # A weak retrieval score is stated as a warning and does not set any status. A topic expansion is
    # judged on its root's recall score, as the floor judges it.
    if _representative_score_is_weak(shape_draft.measured_score):
        state.warnings.append(
            Warning(
                code=RETRIEVAL_SCORE_WEAK,
                severity="info",
                message=(
                    "the chosen reading's match to the query is weak; treat it "
                    "with less confidence than a strong match."
                ),
            )
        )

    # Each tie the bindings leave unresolved is a requirement every final answer is judged
    # against. It departs only if the final answer leaves it unapplied.
    for phrase, asked, prop in reply.unresolved_ties:
        state.require_unapplied(phrase, asked=asked, property_dcid=prop, origin="tie")
    # A declined reading stands in to be flagged, and each code the question names that it
    # cannot bind is a requirement its flagged match leaves unmet, which its
    # `qualifier_not_bound` refusal names (`_declined_refusal`).
    if state.declined is not None:
        for match in state.declined.pinned_codes:
            state.require_unapplied(
                match.phrase,
                asked=match.matched_text,
                property_dcid=match.code_system,
                origin="bind",
            )
    _require_narrowed_out(state, grounded)

    # The dataset the part names.
    state.bind_result.bindings = vetted.bindings

    # Record measure values the elected shape includes and warn on unsupported or conflicting
    # values. Leave dropped phrases to the raw-text warnings.
    # A conflict phrase names two values on one axis, so it does not keep any single match. A
    # two-reading span is satisfied when the shape reads it as the measure value, and was
    # admitted above when the shape reads it as the code. It is unapplied when the shape
    # includes both readings or neither. A measure value that a bound constraint value reads
    # is satisfied too (`bound_value_reads_measure`). A measure value the shape does not
    # include here is judged on each final answer (`ResolveState.require_measure`), since
    # binding repair can bind a value that reads it after this. A value the raw-text path handles is
    # judged without departing, so the part admits it when the final answer meets it.
    unsatisfied: dict[str, QualifierMatch | None] = dict.fromkeys(
        state.measure_qualifier_conflict_phrases
    )
    satisfied_phrases: set[str] = set()
    held = without_sampled_claims(state.bind_result.bindings)
    for match in state.measure_query_matches:
        phrase = normalize(match.matched_text)
        if answer_reads_measure(shape_draft, match, held):
            satisfied_phrases.add(phrase)
        else:
            unsatisfied.setdefault(phrase, match)
    for r, kept in reply.readings.items():
        if kept is r.measure or (
            kept is None and bound_value_reads_measure(shape_draft, r.measure, held)
        ):
            satisfied_phrases.add(normalize(r.matched_text))
        elif kept is None:
            unsatisfied.setdefault(normalize(r.matched_text), r.measure)
    state.satisfied_measure_phrases = frozenset(satisfied_phrases)
    owned = state.variable_matched_qualifier_phrases
    for phrase in sorted(unsatisfied):
        match = unsatisfied[phrase]
        if match is not None and match in state.measure_query_matches:
            state.require_measure(phrase, match, discloses=phrase in owned)
            continue
        if phrase not in owned:
            continue
        state.require_unapplied(
            phrase,
            asked=match.matched_text if match is not None else phrase,
            property_dcid=match.code_system if match is not None else None,
            origin="bind",
        )

    return None


def _require_narrowed_out(state: ResolveState, grounded: Iterable[SlotBindingDraft]) -> None:
    """Record each value grounding removed from a set the reply drafted, which the members
    of the shape it grounded on contain none of (`bind.ground_bind_output`,
    `SlotBindingDraft.narrowed_out`), as a requirement that does not refuse
    (`require_narrowed_out`). The values are those `grounded`, the bindings vetting
    settled, include, so they are the ones that grounding removed, whichever shape the rank
    elected, and no shape is grounded on again. A reading the model declined refuses with
    its flagged match (`ResolveState.declined`), so it records none."""
    if state.declined is not None:
        return
    shape = state.capped_shapes[state.elected_index]
    for draft in grounded:
        if draft.property_dcid is not None and draft.narrowed_out:
            require_narrowed_out(state, draft.property_dcid, draft.narrowed_out, shape)


def require_narrowed_out(
    state: ResolveState, prop: str, values: Iterable[str], shape: ShapeDraft
) -> None:
    """Record each of `values`, removed on `prop` from a set the reply drafted because the
    family of `shape` contains none of it, as a requirement that does not refuse. The answer,
    which binds the rest of the set, departs ``measure_not_applied`` under the value's
    label. Use `shape`'s label (`ShapeDraft.value_labels`) if present. Otherwise use a label
    available without a read (`value_labels.held_value_labels`, from a menu shape or the
    code index), or its dcid. "male and female literacy rate" on a reading whose members
    include only Female binds Female and departs "Male". Grounding removes such a value on a
    whole family (`_require_narrowed_out`), and the walk on a recall sample
    (`place_bindings._narrow_to_walked`)."""
    values = tuple(values)
    labels = {**held_value_labels(state, values), **(shape.value_labels or {})}
    for value in values:
        label = labels.get(value, value)
        state.requirements = with_requirement(
            state.requirements,
            code_requirement(
                property_dcid=prop,
                codes=(value,),
                asked=label,
                named=(GraphRef(ref=value, label=label),),
                departure=unapplied_departure(label, asked=label, property_dcid=prop),
                origin="bind",
                refuses=False,
            ),
        )


def _install_region_record(state: ResolveState, record: AxisRecord | None) -> None:
    """Write `record`, the part's region record an assignment of its places settled
    (`place_assignment.PlacedRoles.region_record`), where its scope selection contains none. The
    first one written stands."""
    if record is not None and "region" not in state.scope_selection.records:
        state.scope_selection.write(record)


def _install_reply(state: ResolveState, reply: _SettledReply) -> None:
    """Put `reply`, the reply's drafts settled on the elected shape (`_settle_reply`), on
    `state.bind_result`, with the qualifier records the settling made, and each sector
    reading's record on the part's scope selection."""
    state.applied_dropped_qualifier_phrases = reply.applied_dropped_qualifier_phrases
    state.admitted_ties = reply.admitted_ties
    state.elected_tie_phrases = reply.elected_tie_phrases
    state.menu_choices = reply.menu_choices
    state.admitted_qualifiers = reply.admitted_qualifiers
    for record in reply.sector_records:
        state.scope_selection.write(record)
    if reply.admitted_qualifiers or reply.menu_choices:
        _log_admitted_qualifiers(reply.admitted_qualifiers)
    state.text_recognized_properties = reply.text_recognized_properties
    state.grouped_properties = reply.grouped_properties
    state.bind_result.bindings = reply.bindings


def _install_served_shape(state: ResolveState, shape: ShapeDraft) -> None:
    """Make `shape` the elected shape, in play and on the menu at its index, where it is
    another shape than the one in play."""
    if shape is state.shape_draft:
        return
    state.capped_shapes[state.elected_index] = shape
    state.shape_draft = shape


def _narrow_to_breakdown(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> tuple[BreakdownDecision, ShapeDraft]:
    """Decide which what and how slots the identity of the elected `shape` includes under
    its settled `bindings` and the query's `role_keys` (`standard_members.breakdown_decision`), and
    return the decision with the shape it leaves.

    A `Narrow` decision leaves every other what or how slot out of the shape's slot keys
    (`ShapeDraft.omitted_slots`), so every reader after it mints, walks, admits and reads
    from the slots the decision keeps, as a resubmit of the identity does from its posted
    slots (`promote_shape._phase_build_shape`): a mint of the definition serves exactly the
    members the answer reads. Any other decision, a family with a total among them, leaves
    `shape` as it stands.
    """
    decision = breakdown_decision(shape, bindings, role_keys.bound)
    if not isinstance(decision, Narrow):
        return decision, shape
    return decision, narrowed_to_breakdown(shape, decision.properties)


def narrowed_to_breakdown(shape: ShapeDraft, properties: frozenset[str]) -> ShapeDraft:
    """`shape` with every what or how slot outside `properties` left out of its slot keys
    and recorded as omitted (`ShapeDraft.omitted_slots`), or `shape` itself when it has no
    such slot."""
    kept = tuple(
        slot
        for slot in shape.slot_keys
        if slot.axis not in ("what", "how")
        or slot.property_dcid is None
        or slot.property_dcid in properties
    )
    if len(kept) == len(shape.slot_keys):
        return shape
    return replace(
        shape,
        slot_keys=kept,
        omitted_slots=frozenset(
            slot.property_dcid
            for slot in shape.slot_keys
            if slot not in kept and slot.property_dcid is not None
        ),
    )


async def _settle_served_dataset(state: ResolveState, role_keys: RoleKeys) -> RegionResult | None:
    """Settle the dataset the part is served from under its final bindings
    (`ResolveState.bindings`), or return the refusal of a part no table serves.

    An unbinding at materialise can leave bindings that select another table than the one
    binding repair named, so the rule runs again there (`_served`), on the bindings every
    identity of the part is minted from. A part none of whose tables has a row for the
    bindings together refuses (`_unserved_refusal`), with stated-word coverage judged first
    (`judge_coverage`). No read has served a member, so the judgement reads the shape's
    named members, and each term the judgement records is named or departs.
    """
    try:
        shape, state.bindings = _served(state, state.shape_draft, state.bindings, role_keys)
    except PartNotServed:
        await judge_coverage(state)
        return _unserved_refusal(state)
    _install_served_shape(state, shape)
    return None


def _unserved_refusal(state: ResolveState) -> RegionResult:
    """The refusal of a part none of whose tables has a row for its bindings together:
    ``qualifier_not_bound`` naming the sources it cannot bind (`_unserved_sources`). A part
    under a scope that names sources names those alone, and any other part names the codes
    its bindings bind (`_bound_code_records`), so no table it excludes and no table of
    another family answers for it at any door. Each refusal also names each requirement
    only an answer can meet (`requirements.settle_unanswered`), such as a value bind drafted
    on a slot the elected shape lacks. A part that names and excludes no table and has none
    of these to name refuses ``variable_not_resolved``."""
    sources = _unserved_sources(state)
    terms = settle_unanswered(state)
    if sources or (state.scope is not None and state.scope.named):
        return state.no_data(
            "qualifier_not_bound", unbound_sources=sources, unbound_qualifiers=terms
        )
    unbound = (*_bound_code_records(state.bindings), *terms)
    if not unbound:
        return state.no_data("variable_not_resolved", llm_usage=state.var_usage)
    return state.no_data("qualifier_not_bound", unbound_qualifiers=unbound)


def _unserved_sources(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """The sources a part no table serves under its final bindings cannot bind, as unbound
    records: the dataset the elected shape names; else, under a scope that excludes, each
    dataset publishing the shape that the scope leaves out. Else none. A part under a scope
    that names its sources refuses naming those (`conjoin._unbound_terms`), and a part
    under no scope names the codes its bindings bind (`_bound_code_records`)."""
    shape = state.shape_draft
    if shape.named_dataset is not None:
        return (source_record(shape.named_dataset),)
    scope = state.scope
    if scope is None or scope.named:
        return ()
    return tuple(
        source_record(dataset) for dataset in shape_datasets(shape) if dataset not in scope.allowed
    )


def _settle_repair(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    assign_places: Callable[[ShapeDraft], PlacedRoles],
    *,
    admitted_qualifiers: Sequence[QualifierMatch],
    menu_choices: Sequence[QualifierMatch],
    engine_authored_properties: frozenset[str],
) -> _RepairedBindings:
    """Repair the vetted `bindings` of the elected `shape` and apply measure elections and
    defaults, writing nothing to `state`. `admitted_qualifiers` and `menu_choices` are the
    query's codes vetting admitted on the shape (`_settle_reply`), and
    `engine_authored_properties` the properties an engine rule bound, which trigger no
    declared default.

    Bind the values an unexported family shares, then values shared by the variables for
    the publisher code. Then apply the rules that read the query (`query_rule_bindings`): the
    values a stretch left out of the query names, the declared defaults (none on a slot an
    invariant of the dataset the part names fixes), and the broad readings. None of these
    reads the query's role keys. The query's places then bind to the elected shape
    (`assign_places`), and the steps that read their role keys settle the bindings under
    them (`_settle_query_places`): the measure election, the shape's slot defaults, the
    named-member and partition binds, the canonical pins, the slots the identity includes
    (`standard_members.breakdown_decision`), and the dataset the part is served from, where a part
    no table serves refuses ``qualifier_not_bound``.

    Every rule up to the slots the identity includes reads each claim a recall sample alone
    backs open (`without_sampled_claims`), so a default, a shared value, the measure election or a
    pin binds its slot over the claim, and its binding is the one the walk reads. "Birth
    rate" recalled as the crude birth rate alone claims ``medicalStatus=LiveBirth`` on that
    sample; the live-birth slot default binds it, where the claim read as bound kept the
    default off and the walk, finding the births total, refuted the claim and answered
    total births. The claims return to the slots the rules leave open
    (`with_sampled_claims`) once the slots the identity includes are decided, ahead of the
    dataset the part is served from.
    """
    claims = sampled_claim_drafts(bindings)
    repaired = without_values(list(bindings), claims)

    # A family the index does not export on a five-tuple it includes binds the values its
    # members share, so its identity resolves apart from the exported family.
    repaired, _shared_bindings = bind_shared_values(shape, repaired)

    # Bind values shared by the variables for the publisher code, so minting the identity
    # elects only those variables. Refuse if they fix a slot requested in full to one value.
    if state.source_code is not None:
        repaired, asked_in_full = bind_member_values(shape, repaired, state.source_code.dcids)
        if asked_in_full:
            return _RepairedBindings(
                member_bindings=with_sampled_claims(repaired, claims), asked_in_full=True
            )
    member_bindings = with_sampled_claims(repaired, claims)

    # The rules that read the query on the bindings: a stretch the question leaves out that
    # is a value's label, the declared defaults, and the broad readings
    # (`query_rule_bindings`). Engine-authored defaults do not add any warning.
    ruled = query_rule_bindings(
        repaired,
        shape,
        _query_rule_facts(
            state,
            shape,
            named_codes=frozenset(
                match.code_dcid for match in (*admitted_qualifiers, *menu_choices)
            ),
            engine_authored_properties=engine_authored_properties,
        ),
    )
    repaired = ruled.bindings
    default_warnings, default_disclosures = _default_disclosures(state, ruled.fired_defaults)

    # A broad reading's note and the reading itself, which applies the narrow value's words,
    # are kept under its property, so unbinding the slot takes both back.
    broad_readings = tuple(
        (
            reading.property_dcid,
            SlotDefaultDisclosure(
                warnings=(Warning(code=SLOT_DEFAULTED, severity="warn", message=reading.note),),
                reading=reading,
            ),
        )
        for reading in ruled.broad_readings
    )

    # Assign the query's places to the elected shape here. Use a whole total where the
    # shape offers one and the bindings settled for its role keys confirm data
    # (`_settle_query_places`). Place binding reads the assignment.
    basis = _part_basis(state, shape, admitted_qualifiers)
    placed = assign_places(shape)
    place_roles, settled = _settle_query_places(
        state, shape, placed.assignment, repaired, claims, basis
    )
    return _RepairedBindings(
        member_bindings=member_bindings,
        named_exclusions=ruled.named_exclusions,
        fired_defaults=tuple(ruled.fired_defaults),
        default_warnings=default_warnings,
        default_disclosures=default_disclosures,
        broad_readings=broad_readings,
        basis=basis,
        place_roles=place_roles,
        settled=settled,
        region_record=placed.region_record,
    )


def _install_repaired(state: ResolveState, repair: _RepairedBindings) -> RegionResult | None:
    """Install binding repair (`_settle_repair`) or return its refusal. A publisher code
    that cannot answer a slot requested in full yields ``variable_not_resolved``. If no
    table serves the part, use `_install_settled`'s refusal. Keep the query records read by
    the coverage rule (`_query_records`) so an unbinding can explain which terms named its
    values (`unrealisable.asked_terms`).
    Stated-word coverage is judged once the pass reaches its answer (`judge_coverage`)."""
    if repair.asked_in_full:
        state.bindings = repair.member_bindings
        return state.no_data("variable_not_resolved", llm_usage=state.var_usage)
    _install_region_record(state, repair.region_record)
    for phrase, prop, value in repair.named_exclusions:
        state.require_named_exclusion(phrase, property_dcid=prop, value=value)
    if repair.fired_defaults:
        state.defaulted_properties = frozenset(
            fired.entry.property_dcid
            for fired in repair.fired_defaults
            if fired.entry.property_dcid is not None
        )
        state.warnings.extend(repair.default_warnings)
        state.slot_defaults = dict(repair.default_disclosures)
    for prop, disclosure in repair.broad_readings:
        state.warnings.extend(disclosure.warnings)
        state.slot_defaults[prop] = disclosure

    assert repair.settled is not None  # `_settle_repair` settles every part a code admits
    state.query_place_roles = repair.place_roles
    refused = _install_settled(state, repair.settled, basis=repair.basis)
    if refused is not None:
        return refused

    # The records no rating reads stand until the coverage judgement replaces them
    # (`judge_coverage`), so an unbinding before it reads the terms naming its values.
    record_reading(state, _query_records(state))
    return None


async def judge_coverage(state: ResolveState) -> None:
    """Judge stated-word coverage on the elected shape over the final bindings, once per
    pass, before its answer is first judged. That is once the read serves members, or on a
    refusal returned before it (`pipeline_phases._run_phases`, `phase_shared._elected_flagged_match`).
    The coverage rule reads the members the read served (`served_member_names`), so the
    lexical readers, the binder's rating and the answer describe one list.

    The binder rates the words the rule leaves unrated (`_rate_unread_words`) and the query
    records over both replace those binding repair kept (`requirements.record_reading`).
    In "refuse" coverage mode a word of the variable no reader covers is a record and the
    part refuses on it. In log mode the records are kept for the line the pass logs when it
    ends (`log_would_refuse`), and a word of a qualifier term the elected shape's
    reading leaves unread is a term no answer is judged on (`_unread_qualifier_phrases`).
    In refuse mode a record already covers that word. In log mode a term of a part naming
    no dataset that names only codes no shape can bind is withheld (`_withheld_qualifiers`),
    kept here alike, and is a term no answer is judged on, whatever its property. Each value
    the request names by its graph label is recorded once as a requirement
    (`value_requirements`) in refuse mode, and in log mode the elected answer's unmet ones
    are kept by the same rule (`judge_value_requirements`). Each value the bind drafted on
    a slot the elected shape lacks is a requirement judged by the same rule, which bind
    recorded (`house_moves._stray_requirements`), so its query record adds none. Every
    requirement departs only if the final answer leaves it unapplied
    (`requirements.with_requirement_departures`). Each candidate the part offers beside or
    in place of the elected answer is judged by the same rule on its read
    (`judge_answer_coverage`)."""
    if state.coverage_judged:
        return
    state.coverage_judged = True
    await _rate_unread_words(state)
    record_reading(state, _resolve_query_qualifiers(state))
    withheld = _withheld_qualifiers(state)
    log_mode = settings().qualifier_coverage == "log"
    recorded = (*state.query_qualifiers, *withheld)
    coverage = _coverage_reading(state, _coverage_terms(state)) if log_mode else None
    values = value_requirements(state, (*recorded, *(coverage.records if coverage else ())))
    if coverage is not None:
        unmet = judge_value_requirements(values, state.shape_draft, state.bindings, state)
        state.would_refuse = (
            *withheld,
            *coverage.records,
            *(requirement.term for requirement in unmet),
        )
        state.word_verdicts = coverage.verdicts
    else:
        for requirement in values:
            state.requirements = with_requirement(state.requirements, requirement)
    index = get_index()
    for record in withheld:
        systems = {
            row.code_system
            for ref in record.named
            if (row := index.code_by_dcid(ref.ref)) is not None
        }
        state.requirements = with_requirement(
            state.requirements,
            unjudged_requirement(
                normalize(record.text),
                asked=record.text,
                property_dcid=systems.pop() if len(systems) == 1 else None,
                origin="bind",
            ),
        )
    for phrase in _unread_qualifier_phrases(state, withheld):
        state.require_unapplied(phrase, asked=phrase, property_dcid=None, origin="bind")


async def judge_answer_coverage(
    state: ResolveState,
    answers: Sequence[tuple[ShapeDraft, Sequence[SlotBindingDraft], Materialised]],
) -> tuple[tuple[ResolvedQualifier, ...], ...]:
    """Judge stated-word coverage on each of `answers`, a candidate the part offers beside
    or in place of the elected answer: its shape, the bindings it is read under and its
    read. The rule is the elected answer's (`judge_coverage`), read on the members the
    candidate's read served (`answer_view`), so "refugee" in "refugee assistance" is
    unread on "Assistance received" and read on "Refugee assistance given", whichever of
    the two was elected. The binder rates the words the lexical readers leave on each
    candidate, one call per candidate that leaves any, all at once (`_rated_words`).

    Add records for phrases absent from the part's ledger (`requirements.record_coverage`).
    Return records in `answers` order so judgement and tracing can use each answer's codes
    for a phrase (`requirements.judge`). In log mode skip the binder and return empty
    records for each answer."""
    if settings().qualifier_coverage != "refuse":
        return tuple(() for _answer in answers)
    views = [answer_view(state, shape, bindings, read) for shape, bindings, read in answers]
    ratings = await asyncio.gather(*(_rated_words(state, view) for view in views))
    uncovered: list[tuple[ResolvedQualifier, ...]] = []
    for view, rated in zip(views, ratings, strict=True):
        view.stated_word_ratings = rated
        records = tuple(
            record
            for record in _coverage_records(view, _query_records(view))
            if record.evidence == "uncovered"
        )
        record_coverage(state, records)
        uncovered.append(records)
    return tuple(uncovered)


def answer_view(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    read: Materialised,
) -> ResolveState:
    """A copy of `state` whose elected answer is `shape` read under `bindings` and served
    by `read`, with no word rated, for the coverage rule, which reads the elected answer
    from the state. Nothing writes to it but the ratings `judge_answer_coverage` keeps."""
    view = copy.copy(state)
    view.shape_draft = shape
    view.bindings = list(bindings)
    view.mat_result = read
    view.stated_word_ratings = {}
    return view


async def _rate_unread_words(state: ResolveState) -> None:
    """Keep the binder's rating of each word the coverage rule leaves unrated on the
    elected shape over the final bindings (`_rated_words`) as
    `ResolveState.stated_word_ratings`."""
    state.stated_word_ratings = await _rated_words(state, state)


async def _rated_words(state: ResolveState, answer: ResolveState) -> dict[str, float]:
    """The binder's rating of each word the coverage rule leaves unrated on the elected
    answer of `answer`, `state` or a view of one of its candidates (`answer_view`), over
    its final bindings (`_unrated_words`), with the read's usage added to `state`'s. The
    binder is asked only when such a word remains. A read that fails
    (`LLMInfraError`) rates no word, so each counts as stated, and is noted as lost
    (`note_degraded_read`), so the response cache stores no answer read without it. A read
    that leaves a word unrated is noted the same way, once: Jev leaving its question
    unanswered or returning no rating for a shape outside the menu, or Gemini answering no index
    for the word or answering it both ways. A shape seated after the binder's menu
    (`ResolveState.bind_menu_size`), such as the basis sibling or the house rule's dataset
    the election moved to, or a stand-in for a declined menu, is off that menu
    (`StatedWordsRequest.on_bind_menu`), and the bind rated none of its words. The
    request identifies every member the read served
    (`served_member_names`), and the binder rates the words on them wherever they differ
    from the shape's label (`stated_words_read.serves_beyond_label`), so a word one of them
    does not state reads as narrower than the answer. Where a served member has no name,
    the request names none and the bind's rating on the label stands, as the coverage rule
    then reads the named members' words (`menus._member_measure_words`). If the
    read serves exactly the member the shape's label names under the final bindings,
    omit its name from the binder request (`_serves_the_labelled_series`)."""
    words = _unrated_words(answer)
    if not words:
        return {}
    shape = answer.shape_draft
    served_names = served_member_names(answer)
    names = list(served_names.values())
    named = [name for name in names if name is not None]
    served = (
        tuple(dict.fromkeys(named))
        if len(named) == len(names) and not _serves_the_labelled_series(answer, served_names)
        else ()
    )
    index = next(
        (
            index
            for index, menu_shape in enumerate(state.capped_shapes)
            if menu_shape.shape_id in (shape.shape_id, shape.menu_shape_id)
        ),
        None,
    )
    request = StatedWordsRequest(
        variable=state.variable,
        shape=shape,
        shape_index=index,
        words=words,
        bindings=tuple(answer.bindings),
        decision=state.bind_decision,
        served=served,
        on_bind_menu=index is None or state.bind_menu_size is None or index < state.bind_menu_size,
        part=state.variable_index,
        pool=state.pool,
    )
    try:
        ratings, usage = await state.binder.rate_words_stated(request, llm=state.llm)
    except LLMInfraError:
        logger.warning("stated words read failed; each word reads as stated", exc_info=True)
        note_degraded_read("stated words read")
        return {}
    rated = {word: ratings[word] for word in words if word in ratings}
    state.var_usage = sum_usage(state.var_usage, usage)
    if len(rated) < len(words):
        note_degraded_read("stated words unrated")
    return rated


def _serves_the_labelled_series(answer: ResolveState, served: Mapping[str, str | None]) -> bool:
    """Whether `served` (`served_member_names`) is the sole member of `answer`'s elected
    shape under the final bindings (`query_records._selected_members`). The shape's label
    may give more context than that member's name: "net disbursements (interest received on
    OOF and export credits, non-grant (DAC type of finance))" labels the variable named
    "Interest received on OOF and export credits (net disbursements)". If the bindings allow
    another member, the label can identify a different variable from the read, as with
    "Refugee population" beside the total population."""
    return (
        len(served) == 1
        and served.keys() == _selected_members(answer.shape_draft, answer.bindings).keys()
    )


def log_would_refuse(state: ResolveState, result: RegionResult) -> None:
    """Log one ``qualifier_coverage would_refuse`` line, a JSON object, per term the pass's
    elected answer would refuse on in refuse mode (`ResolveState.would_refuse`): the part's
    index, the pass's pool, the variable, the elected shape, the term's phrase and the codes
    it names, the status `result`, the pass's answer, reached, the spec ids it answers with,
    and its flagged match's on a refusal, each word of the variable with its verdict
    (`ResolveState.word_verdicts`), and the binder's rating of each word it rated
    (`ResolveState.stated_word_ratings`)."""
    specs = result.specs or result.flagged_match or ()
    for record in state.would_refuse:
        line = {
            "part": state.variable_index,
            "pool": state.pool,
            "variable": state.variable,
            "shape": state.shape_draft.shape_id,
            "phrase": record.text,
            "codes": [ref.ref for ref in record.named],
            "status": result.status,
            "spec_ids": [spec.spec_id for spec in specs],
            "words": [list(verdict) for verdict in state.word_verdicts],
            "ratings": dict(state.stated_word_ratings),
        }
        logger.info("qualifier_coverage would_refuse %s", json.dumps(line, separators=(",", ":")))


def _settle_query_places(
    state: ResolveState,
    shape: ShapeDraft,
    assignment: PlaceAssignment | PlaceRoleRefusal,
    bindings: list[SlotBindingDraft],
    claims: Mapping[str, SlotBindingDraft],
    basis: BasisElection | None,
) -> tuple[PlaceAssignment | PlaceRoleRefusal, _SettledBindings]:
    """The place roles the query's places, bound to the elected `shape` as `assignment`,
    take, and the bindings settled under the role keys they give (`_settle_places`),
    writing nothing to `state`.

    The bindings are settled on `basis`, the measure basis the part is counted on
    (`_part_basis`). Where the convention elected that basis and no entry asked for it, the
    coverage snapshot judges it against the shape's declared default basis at the places
    (`_coverage_rank`). If coverage does not confirm the convention, use the default when
    it ranks higher. For example, prefer a default with data at the places or with known
    absence over a convention with unknown coverage. Record the served basis as a
    departure from the convention (`_record_basis`). `bindings` have `claims`, the claims a recall sample
    alone backs, open, and each settling returns them (`_settle_role_bindings`)."""
    place_roles, settled = _settle_places(state, shape, assignment, bindings, claims, basis)
    if basis is not None and basis.entry is None:
        rank = _coverage_rank(state, place_roles, settled)
        if rank < _HELD:
            default_roles, default = _settle_places(
                state, shape, assignment, bindings, claims, None
            )
            if _coverage_rank(state, default_roles, default) > rank:
                place_roles, settled = default_roles, default
    return place_roles, settled


def _settle_places(
    state: ResolveState,
    shape: ShapeDraft,
    assignment: PlaceAssignment | PlaceRoleRefusal,
    bindings: list[SlotBindingDraft],
    claims: Mapping[str, SlotBindingDraft],
    basis: BasisElection | None,
) -> tuple[PlaceAssignment | PlaceRoleRefusal, _SettledBindings]:
    """The place roles `bindings` settle under and the bindings settled on `basis`
    (`_settle_role_bindings`), writing nothing to `state`.

    The places bind as named (`assignment`). Where the shape offers whole totals on sides
    they leave unnamed (`place_roles.whole_total_candidates`), the bindings are settled under
    each total's role keys in the order offered, and the first total binds whose bindings a
    table serves and that have data in the requested years when read without the claims
    (`coverage_series.series_reach`). Where none does, they are settled under the named
    places' role keys, where no total remains to judge. With at most one total per side,
    the part settles at most three times: once per offered total, and once without. Each
    run starts from the same `bindings`. Places that refuse to bind settle under no role
    keys, as the flagged identity of a role refusal binds no entity and does not leave any axis
    open.

    If all totals with data fall outside the requested years (`coverage_series.series_reach`),
    keep the first one when the named places have confirmed absence (`_coverage_rank`).
    The answer then reads the years covered by the total. Otherwise list the side's members
    and state where the total's years stop
    (`departures.whole_total_ended_fact`)."""
    if not isinstance(assignment, PlaceAssignment):
        return assignment, _settle_role_bindings(
            state, shape, bindings, claims, RoleKeys(), basis=basis
        )
    window = requested_window(state.date_request)
    passed: tuple[PlaceAssignment, _SettledBindings, tuple[int, int]] | None = None
    for whole in whole_total_candidates(state, shape, assignment):
        settled = _settle_role_bindings(
            state, shape, bindings, claims, whole.role_keys, basis=basis
        )
        if not settled.served:
            continue
        held, span = series_reach(
            state,
            settled.shape,
            whole.sets,
            bindings=without_sampled_claims(settled.bindings),
            window=window,
        )
        if held:
            return whole, settled
        if passed is None and span is not None:
            passed = whole, settled, span
    settled = _settle_role_bindings(
        state, shape, bindings, claims, assignment.role_keys, basis=basis
    )
    if passed is None or window is None:
        return assignment, settled
    whole, total, span = passed
    if _coverage_rank(state, assignment, settled) == _UNHELD:
        return whole, total
    reading = whole.whole
    assert reading is not None  # `whole_total_candidates` sets every candidate's reading
    # The fact names the years the words ask for, which the judged `window` of a trailing
    # request reaches past.
    assert state.date_request is not None  # `window` came from it
    asked = state.date_request.window or window
    fact = whole_total_ended_fact(
        requested=(asked.start_year, asked.end_year),
        total_years=span,
        over=reading.axis,
        whole_of=reading.whole_of,
    )
    return assignment, replace(settled, inferred_facts=(*settled.inferred_facts, fact))


def _settle_role_bindings(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    claims: Mapping[str, SlotBindingDraft],
    role_keys: RoleKeys,
    *,
    basis: BasisElection | None = None,
) -> _SettledBindings:
    """Settle `bindings`, the elected `shape`'s after the declared defaults, under the
    query's `role_keys`, writing nothing to `state`. `basis` is the measure basis the part
    is counted on (`_part_basis`), None where the conventions do not read it. `bindings`
    have `claims`, the claims a recall sample alone backs, open, and every step up to the
    slots the identity includes reads them so. The claims then return to the slots those
    steps leave open (`with_sampled_claims`).

    In order: force the measure axes the bindings leave open (`elect_measure_family`, with
    the netting basis of `basis` first, `_basis_axes`), read an ODA flow binding as the flows
    the shape's basis counts (`_with_basis_flows`), bind
    the shape's slot defaults (`apply_shape_slot_defaults`), bind each open slot that
    partitions the served members to the value of the one member the variable phrase names
    (`bind_named_member_values`) and each that partitions a standard family to the one value
    its scored members state (`bind_partition_values`), then put the bindings in canonical
    form: each invariant slot of the dataset the part names that they leave open bound to
    its value (`canonical_pin_bindings`). The slots the identity includes are then decided
    over the family those bindings admit (`_narrow_to_breakdown`), and the dataset the part
    is served from is named under the bindings and those slots (`_served`)."""
    # Force measure axes left open after query matches and declared defaults. Run after draft
    # repair, which judges realizability against a capped recall sample.
    # Keep dropped axes for slot metadata and the elected partition for the sentence event.
    # The final Spec derives its measure from served rows, which can differ from this vote.
    election = elect_measure_family(
        shape,
        get_index(),
        _basis_axes(get_measure_index().axes, basis),
        shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open),
    )
    forced_pairs = election.forced if election is not None else ()
    axis_by_property = {
        slot.property_dcid: slot.axis for slot in shape.slot_keys if slot.property_dcid
    }
    forced_bindings = [
        SlotBindingDraft(axis=axis, property_dcid=prop, kind="value", value_dcids=[value])
        for prop, value in forced_pairs
        if (axis := axis_by_property.get(prop)) is not None
    ]
    forced_props = frozenset(b.property_dcid for b in forced_bindings if b.property_dcid)
    if forced_bindings:
        bindings = [
            b
            for b in bindings
            if not (b.property_dcid in forced_props and b.kind in ("unbound", "absent"))
        ] + forced_bindings

    # Bind each slot the elected shape's population type declares a default for and the
    # query left open. A default no member with data at the place reads stays unapplied, and
    # a warning says so.
    bindings, shape_defaulted, relaxed = apply_shape_slot_defaults(
        bindings, shape, index=get_index()
    )
    bindings = _with_basis_flows(shape, bindings)
    warnings: list[Warning] = []
    for default in relaxed:
        value = (shape.value_labels or {}).get(default.value_dcid, default.value_dcid)
        warnings.append(
            Warning(
                code=SLOT_DEFAULT_NOT_APPLIED,
                severity="info",
                message=(
                    f"No {value} series has data at the places asked, so the answer reads "
                    f"the total over {default.property_dcid} in place of the default, {value}."
                ),
            )
        )

    # A variable phrase equal to the name of one member the part would serve asks for that
    # member, so each open slot partitioning the served members binds to its value, and so
    # does the stretch of a single-variable request that writes a phrase extraction
    # reordered (`written_phrase`). The words outrank recall's evidence, which binds what
    # they leave open. A slot an operation reads is the reader's breakdown and stays as bound.
    bindings, named_bindings = bind_named_member_values(
        shape,
        bindings,
        role_keys,
        variable=state.variable,
        written=written_phrase(state.variable, state.query_text),
        operation_slots=operation_slot_phrases(state.operations, shape),
    )

    # Bind each open slot that partitions a standard family to the one value its scored
    # members state, so no stand-in answers across it. The Spec's bound slot states it.
    bindings, partition_bindings = bind_partition_values(shape, bindings, role_keys.bound)

    # Bind each invariant slot of the dataset the part names that the bindings leave open.
    # Every identity minted from here on, a refusal's flagged one included, is canonical,
    # and qualifier dispositions read the invariants as bound.
    unpinned = _bound_properties(bindings)
    bindings = canonical_pin_bindings(shape, bindings, role_keys)

    # The bindings change no more, so the slots the identity includes are decided on them,
    # over the family they admit, and a family with no total keeps only the slots its
    # answer reads. A claim selects no member until the walk confirms it, so the family
    # is the one the claim-free bindings admit.
    breakdown_shape = shape
    breakdown, shape = _narrow_to_breakdown(shape, bindings, role_keys)
    bindings = with_sampled_claims(bindings, claims)

    # The dataset the part is served from is settled on the bindings and the slots the
    # identity includes.
    served = True
    try:
        shape, bindings = _served(state, shape, bindings, role_keys)
    except PartNotServed:
        served = False
    authored: dict[str, RoleStageRule] = dict.fromkeys(
        _bound_properties(bindings) - unpinned - claims.keys(), "pin"
    )
    for rule, drafts in (
        ("partition", partition_bindings),
        ("named_member", named_bindings),
        ("slot_default", shape_defaulted),
        ("measure", forced_bindings),
    ):
        authored.update((b.property_dcid, rule) for b in drafts if b.property_dcid is not None)
    return _SettledBindings(
        bindings=bindings,
        shape=shape,
        served=served,
        measure_forced=forced_props,
        measure_dropped_axes=election.dropped if election is not None else (),
        measure_elected_partition=election.elected if election is not None else None,
        shape_defaulted=frozenset(
            b.property_dcid for b in shape_defaulted if b.property_dcid is not None
        ),
        warnings=tuple(warnings),
        breakdown=breakdown,
        breakdown_shape=breakdown_shape,
        authored=authored,
    )


def _install_settled(
    state: ResolveState, settled: _SettledBindings, *, basis: BasisElection | None = None
) -> RegionResult | None:
    """Install `settled` on the state, with its warnings and the departures no warning
    discloses, or return the refusal of a part no table serves under its bindings
    (`_unserved_refusal`). A served part counted on `basis` records its measure-basis axis
    (`_record_basis`)."""
    state.bindings = settled.bindings
    _install_served_shape(state, settled.shape)
    state.measure_dropped_axes = settled.measure_dropped_axes
    state.measure_elected_partition = settled.measure_elected_partition
    if settled.measure_forced:
        state.measure_elected_properties = settled.measure_forced
    state.warnings.extend(settled.warnings)
    state.inferred_facts.extend(settled.inferred_facts)
    state.defaulted_properties |= settled.shape_defaulted
    state.breakdown = settled.breakdown
    state.breakdown_shape = settled.breakdown_shape
    if not settled.served:
        return _unserved_refusal(state)
    if basis is not None:
        _record_basis(state, settled, basis)
    return None


def _part_basis(
    state: ResolveState, shape: ShapeDraft, admitted_qualifiers: Sequence[QualifierMatch]
) -> BasisElection | None:
    """The measure basis the part is counted on (`scope.basis.elect_part_basis`): read from
    the shape the flow axes it asks about (`Frame.asked_directions`, a place named without
    a direction on the axis read for it, `ResolveState.undirected_axis`), the codes vetting
    admitted on it (`admitted_qualifiers`) and the code systems it asks of `shape` as a
    breakdown (`house_policy_step._asked_breakdown_properties`) give it, its window and the
    datasets `shape` is answered from (`scope.basis.applicable_convention`), or from its
    explicit or included measure-basis entry when `shape` measures the basis the entry asks
    for, else from the convention alone. The house policies' context reads the part so too
    (`house_policy.context_of`), so the record is judged against the convention that
    elected the dataset. None for a part the conventions read no shape of, and for a
    `shape` no dataset the conventions read publishes."""
    index = get_index()
    breakdowns = _asked_breakdown_properties(
        state, _slot_properties(shape), query_text=state.query_text
    )
    election = elect_part_basis(
        datasets=shape_part_datasets(shape, index),
        directions=state.frame.asked_directions(state.undirected_axis),
        admitted_systems={match.code_system for match in admitted_qualifiers} | breakdowns,
        sector_systems=sector_systems(index),
        window=state.frame.window.value,
        entries=state.scope_selection.entries_on("measure_basis"),
    )
    if election is None:
        return None
    netting = slot_values(shape.slot_taxonomy or {}, "nettingBasis")
    if election.entry is None or election.measured_by(
        shape.pop_type_dcid, shape.meas_prop_dcid, netting
    ):
        return election
    return election.by_convention()


def _basis_axes(
    axes: Sequence[MeasureAxis], basis: BasisElection | None
) -> tuple[MeasureAxis, ...]:
    """`axes` with the netting basis `basis` binds preferred first on its axis, so an open
    netting basis is elected as the basis counts it. `axes` as they are for no basis or a
    basis that binds no netting basis."""
    netting = basis.measure.netting_basis if basis is not None else None
    if netting is None:
        return tuple(axes)
    return tuple(
        replace(axis, prefer=(netting, *(v for v in axis.prefer if v != netting)))
        if axis.axis == "nettingBasis"
        else axis
        for axis in axes
    )


def _with_basis_flows(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """`bindings` with an ODA flow binding (CRS flow 10) read as the flows the basis
    `shape` measures counts (`BasisMeasure.oda_flows`) that its flow slot offers: grant
    equivalents count the private sector instruments of flow 60 beside it. Keyed on the
    served shape alone, however its basis was elected, so a part served on grant
    equivalents binds what a switch to them binds (`scope.edits`)."""
    measure = measure_of(shape.pop_type_dcid, shape.meas_prop_dcid, None)
    if measure is None:
        return list(bindings)
    offered = {
        code
        for key, codes in (shape.slot_taxonomy or {}).items()
        if key.endswith(f":{ODA_FLOW_SYSTEM}")
        for code in codes
    }
    flows = oda_flows(measure, offered)
    if len(flows) < 2:
        return list(bindings)
    return [
        draft.model_copy(update={"kind": "set", "value_dcids": list(flows)})
        if draft.property_dcid == ODA_FLOW_SYSTEM
        and draft.kind == "value"
        and draft.value_dcids == [ODA_FLOW]
        else draft
        for draft in bindings
    ]


def _record_basis(state: ResolveState, settled: _SettledBindings, basis: BasisElection) -> None:
    """Record the measure basis of the part's served bindings
    (`ResolveState.scope_selection`), with the entry that settled it when they have the
    option the entry asked for. A part whose convention is the OECD headline per year and
    which has its net shape records the headline option, which the scope serves from the
    headline composite. A basis no entry settled that is not the convention's, served
    because no shape of the pool measures the convention's or because the coverage shows
    only the shape's default basis at the places (`_settle_query_places`), records
    `SERVED_DIFFERS_RULE` in place of the convention's rule and is logged with the part's
    shape, so the choice does not claim the convention settled it. A shape whose measure no
    declared basis names records none."""
    shape = settled.shape
    netting = next(
        (
            draft.value_dcids[0]
            for draft in settled.bindings
            if draft.property_dcid == "nettingBasis"
            and draft.kind == "value"
            and len(draft.value_dcids) == 1
        ),
        None,
    )
    held = measure_of(shape.pop_type_dcid, shape.meas_prop_dcid, netting)
    if held is None:
        return
    active = measure_basis_option_id(held.basis)
    if basis.entry is None and basis.convention.basis == "oecd_headline" and held == basis.measure:
        # The headline's net shape stands for the headline per year, which the scope serves
        # from the headline composite (`scope.basis.HEADLINE_BINDING`).
        active = HEADLINE_OPTION
    entry = basis.entry if basis.entry is not None and basis.entry.option_id == active else None
    rule = BASIS_RULE
    if entry is None and held != basis.by_convention().measure:
        rule = SERVED_DIFFERS_RULE
        logger.info(
            "measure basis served differs from convention: %s",
            json.dumps(
                {
                    "part_shape": basis.convention.shape,
                    "window": basis.convention.window,
                    "convention": basis.by_convention().basis,
                    "served": held.basis,
                    "population_type": shape.pop_type_dcid,
                    "measured_property": shape.meas_prop_dcid,
                    "netting": netting,
                },
                separators=(",", ":"),
            ),
        )
    state.scope_selection.write(
        AxisRecord(
            axis="measure_basis",
            rule=rule,
            active=active,
            provenance="default" if entry is None else entry.provenance,
            entry=entry,
        )
    )
