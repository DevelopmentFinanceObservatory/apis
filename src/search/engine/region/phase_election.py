"""Settle the elected reading before place binding: vet the election, then repair and default its
bindings (`_phase_settle`).
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple

from dfo_apis.search.binding.bind import (
    claim_needs_walk,
    validate_requested_all_bindings,
)
from dfo_apis.search.binding.bind_repair import (
    FiredDefault,
    apply_broad_readings,
    apply_declared_defaults,
    apply_named_exclusions,
    apply_shape_slot_defaults,
    defaulted_slot_notes,
    defaulted_slots_named,
)
from dfo_apis.search.binding.binders.base import StatedWordsRequest
from dfo_apis.search.binding.binders.house_policy import slot_values
from dfo_apis.search.families.series.member_facts import MemberFacts, asserted_constraint_properties
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    identity_member_facts,
    read_held_families,
    shape_for_part,
)
from dfo_apis.search.families.values.measure_election import (
    PartNotServed,
    RoleKeys,
    collapse_bindings,
    elect_measure_family,
    named_scope,
    part_source,
    shape_part_datasets,
    shape_query,
    without_values,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    shape_datasets,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    bind_member_values,
    bind_shared_values,
    canonical_pin_bindings,
    shape_invariants,
    sole_shared_value,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    RETRIEVAL_SCORE_WEAK,
    SLOT_DEFAULT_NOT_APPLIED,
    SLOT_DEFAULTED,
)
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.exclusion_admission import LeftOut
from dfo_apis.search.reading.matches.qualifier_lookup import (
    normalize,
    slot_default_answers,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    QualifierTie,
)
from dfo_apis.search.reading.words.written_phrase import written_phrase
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.standard_members import (
    BreakdownDecision,
    Narrow,
    StandardAdmissions,
    bind_named_member_values,
    bind_partition_values,
    breakdown_decision,
    family_totals,
    holds_broader_reading,
)
from dfo_apis.search.retrieval.units.departures import whole_total_ended_fact
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import LLMInfraError, may_answer_later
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
from dfo_apis.search.scope.axes.sector import SECTOR_PROPERTIES, read_sector
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.vocabulary import measure_basis_option_id
from dfo_data_tools.indexes.code_index.model.scope_conventions import ODA_FLOW, ODA_FLOW_SYSTEM
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import BroadReading, MeasureAxis
from search.engine.closest_match import words_name_elected_measure, words_name_offered_reading
from search.engine.region.admissibility import draft_evidence
from search.engine.region.coverage_series import holds_series, requested_window, series_reach
from search.engine.region.currency_pair import (
    TO_CURRENCY,
    keys_by_currency_pair,
    without_unread_identity,
)
from search.engine.region.named_source import with_named_source, without_dataset_drafts
from search.engine.region.phase_rank_bind import (
    _admit_qualifier_matches_against_elected_shape,
    _asked_breakdown_properties,
    _bound_code_records,
    _coverage_reading,
    _coverage_records,
    _coverage_terms,
    _elected_index,
    _force_qualifier_bindings,
    _log_admitted_qualifiers,
    _menu_choices,
    _open_breakdown_slots,
    _open_operation_slots,
    _query_records,
    _resolve_query_qualifiers,
    _selected_members,
    _shape_qualifiers,
    _slot_properties,
    _unchosen_matches,
    _unheld_bound_codes,
    _unrated_words,
    _unread_qualifier_phrases,
    _with_named_values,
    _withheld_qualifiers,
    judge_value_requirements,
    operation_slot_phrases,
    served_member_names,
    value_requirements,
)
from search.engine.region.place_roles import (
    PlaceAssignment,
    PlacedRoles,
    PlaceRoleRefusal,
    placed_roles,
    whole_total_candidates,
)
from search.engine.region.qualifier_readings import (
    answer_reads_measure,
    bound_value_reads_measure,
    reading_for_shape,
)
from search.engine.region.requirements import (
    record_coverage,
    record_reading,
    settle_unanswered,
)
from search.engine.region.result import RegionResult
from search.engine.region.source_choice import source_record
from search.engine.region.state import (
    ResolveState,
    SlotDefaultDisclosure,
    code_requirement,
    for_shape,
    unapplied_departure,
    unjudged_requirement,
    with_requirement,
)
from search.engine.region.value_labels import held_value_labels
from search.engine.region.weak_score import _representative_score_is_weak

logger = logging.getLogger(__name__)


async def _phase_settle(state: ResolveState) -> RegionResult | None:
    """Settle the elected reading's bindings, or return the refusal of a part they cannot serve.

    Settling writes nothing until `_install`. The part as it stands on entry is kept
    (`ResolveState.pre_election`), and alternates settle on it too, so no install reaches what a
    settling reads. On a text naming sources alone, record whether the words name the settled
    measure.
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


def elected_measure_unnamed(state: ResolveState, result: RegionResult) -> bool:
    """Whether `result` rests only on measures the request's words for the part's tables do not
    name.

    Read once, from the result the pass returns. A pass that refused before its election elected
    nothing.
    """
    words = state.sources_alone
    if words is None or state.pre_election is None:
        return False
    if result.specs:
        return not any(words_name_offered_reading(words, spec) for spec in result.specs)
    return state.settled_measure_unnamed


def _words_name_the_election(state: ResolveState) -> bool:
    """Whether the request's words for the part's tables name the settled shape's measure.

    A publisher's name gives no words, so it names none.
    """
    bound_codes = (
        code
        for binding in state.bindings
        if binding.axis in ("what", "how")
        for code in binding.value_dcids
    )
    return words_name_elected_measure(
        state.sources_alone or "",
        evidence=draft_evidence(state.shape_draft, {}, state.denominator_reads),
        bound_codes=dict.fromkeys(bound_codes),
    )


def _elect(state: ResolveState) -> None:
    """Fix the election on one index and keep the reply's drafts as written, which vetting settles."""
    state.elected_index = _elected_index(state)
    state.shape_draft = state.capped_shapes[state.elected_index]
    drafted = state.bind_result.drafted
    state.reply_drafts = tuple(state.bind_result.bindings if drafted is None else drafted)


def _place_binder(state: ResolveState) -> Callable[[ShapeDraft], PlacedRoles]:
    return lambda shape: placed_roles(state, shape)


@dataclass(frozen=True)
class SettledShape:
    """One shape's settled bindings with every record and refusal, for `_install` to put on the
    state.
    """

    reply: _SettledReply
    served: ShapeDraft
    # The bindings binding repair starts from.
    bindings: list[SlotBindingDraft]
    # Non-empty means the part refuses `qualifier_not_bound` and binding repair does not run.
    unheld: tuple[ResolvedQualifier, ...] = ()
    # None where none was read or none settles.
    region_record: AxisRecord | None = None
    # None where `unheld` refuses.
    repair: _RepairedBindings | None = None

    @property
    def refusal(self) -> Literal["unheld_codes", "asked_in_full", "not_served"] | None:
        if self.unheld:
            return "unheld_codes"
        assert self.repair is not None  # `settle_shape` repairs every shape vetting admits
        if self.repair.asked_in_full:
            return "asked_in_full"
        assert self.repair.settled is not None  # set wherever the publisher code admits
        return None if self.repair.settled.served else "not_served"


type RoleStageRule = Literal["measure", "slot_default", "named_member", "partition", "pin"]
type BindingProvenance = Literal[
    "mentioned",
    "text_recognized",
    "stray",
    "named_exclusion",
    "when_named",
    "requested_all",
    "named_member",
    "when_open",
    "when_bound_under",
    "sole_option",
    "measure",
    "slot_default",
    "partition",
    "pin",
    "engine",
]
"""Where a settled binding came from.

`engine` is any rule without a separate value here, such as values shared by a family.
"""

NAMED_PROVENANCE: frozenset[BindingProvenance] = frozenset(
    {
        "mentioned",
        "text_recognized",
        "stray",
        "named_exclusion",
        "when_named",
        "requested_all",
        "named_member",
    }
)
"""The provenances under which the question names a slot."""


def binding_provenance(
    settled: SettledShape, *, stray_properties: frozenset[str] = frozenset()
) -> dict[str, BindingProvenance]:
    """Where each binding `settled` leaves came from, by property. Empty for a refused settling.

    Later rules bind only open slots, except defaults and the query's codes, so stages are read last
    first.
    """
    repair = settled.repair
    if repair is None or repair.settled is None:
        return {}
    fired = {
        prop: fired.trigger
        for fired in repair.fired_defaults
        if (prop := fired.entry.property_dcid) is not None
    }
    excluded = {prop for _phrase, prop, _value in repair.named_exclusions}
    shared = _bound_properties(repair.member_bindings) - _bound_properties(settled.bindings)
    reply = {b.property_dcid: b for b in settled.reply.bindings if b.property_dcid is not None}
    found: dict[str, BindingProvenance] = {}
    for binding in repair.settled.bindings:
        prop = binding.property_dcid
        if prop is None:
            continue
        if binding.evidence == "requested_all":
            found[prop] = "requested_all"
        elif not binding.value_dcids:
            continue
        elif prop in repair.settled.authored:
            found[prop] = repair.settled.authored[prop]
        elif prop in fired:
            found[prop] = fired[prop]
        elif prop in excluded:
            found[prop] = "named_exclusion"
        elif prop in shared:
            found[prop] = "engine"
        elif prop in settled.reply.text_recognized_properties:
            found[prop] = "text_recognized"
        elif (drafted := reply.get(prop)) is None or not drafted.value_dcids:
            found[prop] = "engine"
        elif drafted.evidence == "sole_option":
            found[prop] = "sole_option"
        elif prop in stray_properties:
            found[prop] = "stray"
        else:
            found[prop] = "mentioned"
    return found


def settle_shape(
    state: ResolveState,
    shape: ShapeDraft,
    drafts: Sequence[SlotBindingDraft],
    assign_places: Callable[[ShapeDraft], PlacedRoles],
    *,
    engine_authored_properties: frozenset[str] | None = None,
) -> SettledShape:
    """Settle a reply's `drafts` on `shape`, reading `state` and writing nothing to it.

    An alternate keeps the result and installs nothing. `engine_authored_properties` trigger no
    declared default, and default to the part's measure election.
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
    refused = _install_vetted(state, settled)
    if refused is not None:
        return refused
    assert settled.repair is not None  # `settle_shape` repairs every shape vetting admits
    return _install_repaired(state, settled.repair)


def _settle_vetted(
    state: ResolveState,
    shape: ShapeDraft,
    drafts: Sequence[SlotBindingDraft],
    assign_places: Callable[[ShapeDraft], PlacedRoles],
) -> SettledShape:
    """Vet the reply's drafts on the elected shape, writing nothing. The result has no binding
    repair.

    A source-scoped part refuses a code none of its tables has. This is the first point the shape is
    known, and everything that reads the part's dataset comes after it, so an opt-in table candidacy
    withheld becomes the dataset before its invariants, source binding or family are read. Drafted
    source bindings are discarded in favour of the dataset the shape names.
    """
    reply = _settle_reply(state, shape, drafts)
    # Places are assigned only where several tables could serve.
    records: list[AxisRecord] = []

    def role_keys() -> RoleKeys:
        placed = assign_places(shape)
        if placed.region_record is not None:
            records.append(placed.region_record)
        return _query_role_keys(placed.assignment)

    # Binding repair can still change the codes, so a part no table serves is refused after it.
    try:
        served = _name_served_dataset(state, shape, reply.bindings, role_keys)
    except PartNotServed:
        served = shape
    unheld: tuple[ResolvedQualifier, ...] = ()
    if state.scope is not None:
        # A claim only a recall sample backs binds no code yet.
        unheld = _unheld_bound_codes(without_sampled_claims(reply.bindings), served)
    return SettledShape(
        reply=reply,
        served=served,
        bindings=with_named_source(reply.bindings, served),
        unheld=unheld,
        region_record=next(iter(records), None),
    )


def _install_vetted(state: ResolveState, vetted: SettledShape) -> RegionResult | None:
    """Install vetted bindings, or refuse a code absent from every table in the part's source scope."""
    reply = vetted.reply
    # Read before the vetted bindings replace these, as they include the values grounding narrowed
    # out.
    grounded = tuple(state.bind_result.bindings)
    _install_reply(state, reply)
    _install_region_record(state, vetted.region_record)
    _install_served_shape(state, vetted.served)
    if vetted.unheld:
        return state.no_data(
            "qualifier_not_bound", unbound_qualifiers=(*vetted.unheld, *settle_unanswered(state))
        )
    shape_draft: ShapeDraft = state.shape_draft
    # A topic expansion is judged on its root's recall score, as the floor judges it.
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

    # An unresolved tie departs only if the final answer leaves it unapplied.
    for phrase, asked, prop in reply.unresolved_ties:
        state.require_unapplied(phrase, asked=asked, property_dcid=prop, origin="tie")
    # Codes a declined reading cannot bind are requirements its flagged match leaves unmet.
    if state.declined is not None:
        for match in state.declined.pinned_codes:
            state.require_unapplied(
                match.phrase,
                asked=match.matched_text,
                property_dcid=match.code_system,
                origin="bind",
            )
    _require_narrowed_out(state, grounded)

    state.bind_result.bindings = vetted.bindings

    # A conflict phrase keeps no single match. A measure value the shape lacks is judged on each
    # final answer, since binding repair can bind a value that reads it.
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
    currencies = state.currency_reading
    for phrase in sorted(unsatisfied):
        # "real" in "Brazilian real to US dollar" names a currency, and no price basis.
        if currencies is not None and currencies.states(phrase):
            continue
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


@dataclass(frozen=True)
class _SettledReply:
    """A reply's drafts settled on one shape, with its qualifier records."""

    bindings: list[SlotBindingDraft]
    applied_dropped_qualifier_phrases: frozenset[str]
    admitted_ties: tuple[QualifierTie, ...]
    elected_tie_phrases: frozenset[str]
    # The model's menu choices, and the admitted query matches they do not read in place of.
    menu_choices: tuple[QualifierMatch, ...]
    admitted_qualifiers: tuple[QualifierMatch, ...]
    text_recognized_properties: frozenset[str]
    grouped_properties: frozenset[str]
    sector_records: tuple[AxisRecord, ...]
    # Each as its normalised phrase, its words and the one property its rows name (None for
    # several).
    unresolved_ties: tuple[tuple[str, str, str | None], ...]
    readings: Mapping[QualifierReadings, QualifierMatch | None]


def _asks_one_place(state: ResolveState) -> bool:
    sets = list(state.place_sets.values())
    return len(sets) == 1 and sets[0].kind == "place"


def _settle_reply(
    state: ResolveState, shape_draft: ShapeDraft, drafts: Sequence[SlotBindingDraft]
) -> _SettledReply:
    """Settle the reply's drafts on the shape the model bound from, writing nothing to `state`.

    Every slot gets one draft. Claims only a recall sample backs are marked `sampled`, and every
    later step reads them open. The query's codes and the words naming a value are forced in, and
    the question's currencies decide exchange-rate slots last.
    """
    bindings = _with_every_slot_drafted(without_dataset_drafts(drafts), shape_draft)
    bindings, applied_dropped = validate_requested_all_bindings(
        bindings,
        state.dropped_qualifier_phrases,
        slot_keys=shape_draft.slot_keys,
    )
    bindings = _settle_sole_options(bindings, shape_draft)
    bindings = _unbind_implied_values(bindings, shape_draft)
    # Later rules read sampled claims as open, and the claims return to slots left open.
    claims = sampled_claim_drafts(bindings)
    bindings = without_values(bindings, claims)
    bindings = _keep_the_noun_pinned_property(bindings, shape_draft)
    bindings = _open_operation_slots(bindings, state.operations, shape_draft)
    bindings = _open_breakdown_slots(
        bindings,
        state.variable,
        state.dropped_qualifier_phrases,
        shape_draft,
        entities=state.entity_texts,
    )

    # Election vets only what this shape was shown, and reports unheld ties, never offered, as
    # dropped.
    own_matches, admitted_ties, unheld_ties = _shape_qualifiers(state, shape_draft)
    # Vet tie choices against the original bindings, before forced matches are added. One bound row
    # satisfies a tie; zero or several leave it unresolved.
    bindings_by_property = {b.property_dcid: b for b in bindings if b.property_dcid is not None}
    elected_tie_phrases: set[str] = set()
    unresolved: list[tuple[str, str, str | None]] = []
    tie_dropped: dict[str, QualifierTie] = {}
    properties_to_unbind: set[str] = set()
    for tie in admitted_ties:
        bound_rows = [
            row
            for row in tie.rows
            if (binding := bindings_by_property.get(row.code_system)) is not None
            and binding.kind == "value"
            and row.code_dcid in binding.value_dcids
        ]
        phrase = normalize(tie.matched_text)
        if len(bound_rows) == 1:
            elected_tie_phrases.add(phrase)
        else:
            tie_dropped.setdefault(phrase, tie)
            properties_to_unbind.update(row.code_system for row in bound_rows)
    if properties_to_unbind:
        bindings = [
            SlotBindingDraft(axis=b.axis, property_dcid=b.property_dcid, kind="unbound")
            if b.property_dcid in properties_to_unbind
            else b
            for b in bindings
        ]
    for tie in unheld_ties:
        if tie.phrase not in elected_tie_phrases:
            tie_dropped.setdefault(tie.phrase, tie)
    for phrase in sorted(tie_dropped.keys() & state.variable_matched_qualifier_phrases):
        tie = tie_dropped[phrase]
        systems = {row.code_system for row in tie.rows}
        unresolved.append((phrase, tie.matched_text, systems.pop() if len(systems) == 1 else None))

    # A two-reading span admits its code reading only when the shape has that reading alone.
    readings = {r: reading_for_shape(r, shape_draft) for r in state.query_qualifier_readings}
    # A menu choice that reads the phrase binds in place of the terms inside it.
    terms = _admit_qualifier_matches_against_elected_shape(own_matches, shape_draft)
    if state.declined is not None:
        # A declined reading is flagged as it is, so the codes it cannot bind stay off it.
        terms = tuple(m for m in terms if m not in state.declined.pinned_codes)
    choices = _menu_choices(state, shape_draft, bindings, terms=terms)
    admitted_qualifiers = _unchosen_matches(terms, choices)
    text_recognized: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()
    sector_records: list[AxisRecord] = []
    if admitted_qualifiers or choices:
        read = _bind_query_codes(
            bindings,
            shape_draft,
            admitted_qualifiers,
            variable=state.variable,
            scope=state.scope_selection,
            chosen=choices,
            write=sector_records.append,
        )
        bindings = read.bindings
        text_recognized = read.text_recognized
        grouped = read.grouped
    bindings, named = _with_named_values(
        bindings, shape_draft, state.variable, state.named_measures
    )
    settled = with_sampled_claims(bindings, claims)
    if keys_by_currency_pair(shape_draft):
        reading = state.currency_reading
        settled = (
            without_unread_identity(settled)
            if reading is None
            else reading.bind(settled, one_place=_asks_one_place(state))
        )
        if reading is not None and (reading.targets or reading.both_sides):
            named |= {TO_CURRENCY}
    return _SettledReply(
        bindings=settled,
        applied_dropped_qualifier_phrases=applied_dropped,
        admitted_ties=admitted_ties,
        elected_tie_phrases=frozenset(elected_tie_phrases),
        menu_choices=choices,
        admitted_qualifiers=admitted_qualifiers,
        text_recognized_properties=text_recognized | named,
        grouped_properties=grouped,
        sector_records=tuple(sector_records),
        unresolved_ties=tuple(unresolved),
        readings=readings,
    )


def _require_narrowed_out(state: ResolveState, grounded: Iterable[SlotBindingDraft]) -> None:
    """Require, without refusing, each value grounding removed from a drafted set.

    A declined reading records none, since it refuses with its flagged match.
    """
    if state.declined is not None:
        return
    shape = state.capped_shapes[state.elected_index]
    for draft in grounded:
        if draft.property_dcid is not None and draft.narrowed_out:
            require_narrowed_out(state, draft.property_dcid, draft.narrowed_out, shape)


def require_narrowed_out(
    state: ResolveState, prop: str, values: Iterable[str], shape: ShapeDraft
) -> None:
    """Require, without refusing, each value removed on `prop` because `shape`'s family lacks it.

    The answer binds the rest and departs `measure_not_applied` under the value's label.
    """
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
    """The first region record written stands."""
    if record is not None and "region" not in state.scope_selection.records:
        state.scope_selection.write(record)


def _install_reply(state: ResolveState, reply: _SettledReply) -> None:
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


class _QueryCodes(NamedTuple):
    bindings: list[SlotBindingDraft]
    text_recognized: frozenset[str]
    grouped: frozenset[str]


def _bind_query_codes(
    bindings: list[SlotBindingDraft],
    shape_draft: ShapeDraft,
    matches: tuple[QualifierMatch, ...],
    *,
    variable: str,
    scope: ScopeState,
    chosen: tuple[QualifierMatch, ...] = (),
    write: Callable[[AxisRecord], None] | None = None,
) -> _QueryCodes:
    """`bindings` with the codes of the admitted matches and menu choices forced onto the shape's
    slots.

    A property whose matches conflict keeps the model's binding, so the measure election may force
    it. A menu-only property keeps `binder` provenance, since the model chose its code.
    """
    bindings, forced = _force_qualifier_bindings(
        bindings, matches, shape_draft, variable=variable, chosen=chosen
    )
    recognised = forced & {m.code_system for m in matches}
    settled: list[SlotBindingDraft] = []
    grouped: set[str] = set()
    for draft in bindings:
        prop = draft.property_dcid
        if prop not in SECTOR_PROPERTIES or prop not in recognised or not draft.value_dcids:
            settled.append(draft)
            continue
        reading = read_sector(
            codes=draft.value_dcids,
            matches=[match for match in matches if match.code_system == prop],
            variable=variable,
            scope=scope,
        )
        if write is not None:
            write(reading.record)
        if reading.grouped:
            grouped.add(prop)
            draft = SlotBindingDraft(
                axis=draft.axis,
                property_dcid=prop,
                kind="value" if len(reading.codes) == 1 else "set",
                value_dcids=list(reading.codes),
            )
        settled.append(draft)
    return _QueryCodes(settled, recognised, frozenset(grouped))


def _with_every_slot_drafted(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Add an `unbound` draft for each constraint slot the reply left out.

    Later passes read a slot through its draft, so a left-out slot must read as open for sole
    options and declared defaults to act on it.
    """
    drafted = {draft.property_dcid for draft in bindings}
    missing = [
        SlotBindingDraft(axis=slot.axis, property_dcid=slot.property_dcid, kind="unbound")
        for slot in shape_draft.slot_keys
        if slot.property_dcid is not None and slot.property_dcid not in drafted
    ]
    return [*bindings, *missing] if missing else bindings


def _settle_sole_options(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    claimed = _claim_single_member_slots(bindings, shape_draft)
    validated = _validate_sole_option_bindings(claimed, shape_draft)
    return [
        draft if claim is not draft and kept.kind == "unbound" else kept
        for draft, claim, kept in zip(bindings, claimed, validated, strict=True)
    ]


def sampled_claim_drafts(bindings: Sequence[SlotBindingDraft]) -> dict[str, SlotBindingDraft]:
    return {
        b.property_dcid: b
        for b in bindings
        if b.sampled and b.kind == "value" and b.property_dcid is not None
    }


def sampled_claims(bindings: Sequence[SlotBindingDraft]) -> dict[str, str]:
    return {prop: b.value_dcids[0] for prop, b in sampled_claim_drafts(bindings).items()}


def without_sampled_claims(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """`bindings` with sampled claims unbound, since one selects no member until the walk confirms
    it.
    """
    sampled = sampled_claims(bindings)
    return without_values(bindings, sampled.keys()) if sampled else list(bindings)


def with_sampled_claims(
    bindings: Sequence[SlotBindingDraft], claims: Mapping[str, SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """Put each sampled claim back on a slot the rules left unbound, unless asked for in full."""
    return [
        claims[prop]
        if (prop := b.property_dcid) is not None
        and prop in claims
        and b.kind == "unbound"
        and b.evidence != "requested_all"
        else b
        for b in bindings
    ]


def _claim_single_member_slots(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Claim each unbound slot with one taxonomy value as that `sole_option`.

    The prompt asks the reply to do so and it can fail to, so the claim is stamped as the reply's
    and judged like one. A taxonomy from a recall sample can miss values, so validation or the walk
    may refute the claim. A `requested_all` draft stays.
    """
    taxonomy = shape_draft.slot_taxonomy or {}
    claimed: list[SlotBindingDraft] = []
    for draft in bindings:
        values = taxonomy.get(f"{draft.axis}:{draft.property_dcid}", [])
        if (
            draft.kind == "unbound"
            and draft.evidence != "requested_all"
            and draft.property_dcid is not None
            and len(values) == 1
        ):
            draft = draft.model_copy(
                update={
                    "kind": "value",
                    "value_dcids": list(values),
                    "evidence": "sole_option",
                    "drafted_by": "reply",
                }
            )
        claimed.append(draft)
    return claimed


def _validate_sole_option_bindings(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Unbind each `sole_option` claim that the shape's population does not force.

    From the index or catalogue every member must assert the one value. A recall sample can only
    disprove a claim, so one it does not refute stays as `sampled` for the walk to judge. A member
    that asserts no value but narrows on another property is not a reading without it. A shape with
    no members passes every claim.
    """
    if not any(b.kind == "value" and b.evidence == "sole_option" for b in bindings):
        return bindings
    population, _ = identity_member_facts(shape_draft)
    if not population:
        return bindings
    complete = not claim_needs_walk(shape_draft)
    constraints = [member.read_constraints() for member in population.values()]
    # Only claims not under validation state values.
    stated = collapse_bindings([b for b in bindings if b.evidence != "sole_option"])
    validated: list[SlotBindingDraft] = []
    for binding in bindings:
        prop = binding.property_dcid
        if binding.kind == "value" and binding.evidence == "sole_option" and prop is not None:
            value = binding.value_dcids[0] if len(binding.value_dcids) == 1 else None
            others = {p: values for p, values in stated.items() if p != prop}
            if value is None or not (
                sole_shared_value(constraints, prop) == value
                if complete
                else _sample_forces(population, constraints, prop, value, others)
            ):
                binding = binding.model_copy(
                    update={"kind": "unbound", "value_dcids": [], "evidence": "mentioned"}
                )
            elif not complete:
                binding = binding.model_copy(update={"sampled": True})
        validated.append(binding)
    return validated


def _unbind_implied_values(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Unbind each value the reply drafted that the shape's measure already implies.

    Life expectancy means at age 0 and the headline variable omits the property, so binding it would
    elect a narrower variable. It is released only where the family has totals and none asserts the
    property. The draft's evidence does not matter.
    """
    implied = get_index().implied_values_of(shape_draft.pop_type_dcid, shape_draft.meas_prop_dcid)
    if not implied:
        return bindings
    population, _ = identity_member_facts(shape_draft)
    settled = list(bindings)
    for i, binding in enumerate(settled):
        prop = binding.property_dcid
        if (
            binding.kind != "value"
            or binding.drafted_by != "reply"
            or prop is None
            or binding.value_dcids != [implied.get(prop)]
        ):
            continue
        totals = family_totals(population, collapse_bindings(settled[:i] + settled[i + 1 :]))
        asserted = [asserted_constraint_properties(population[sv]) for sv in totals]
        if totals and all(props is not None and prop not in props for props in asserted):
            settled[i] = binding.model_copy(
                update={"kind": "unbound", "value_dcids": [], "evidence": "mentioned"}
            )
    return settled


def _keep_the_noun_pinned_property(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Keep one of two `mentioned` bindings of one value on properties no member has together.

    "External debt service" names `ServicingPayment` as flow type and as what net transfers are net
    of. The property a measure noun pins keeps it; with no such noun, or several, both stand.
    """
    properties_by_value: dict[str, list[str]] = {}
    for b in bindings:
        if (
            b.kind == "value"
            and b.evidence == "mentioned"
            and b.drafted_by == "reply"
            and b.property_dcid is not None
            and len(b.value_dcids) == 1
        ):
            properties_by_value.setdefault(b.value_dcids[0], []).append(b.property_dcid)
    if all(len(drafted) < 2 for drafted in properties_by_value.values()):
        return bindings
    population, _ = identity_member_facts(shape_draft)
    stated = collapse_bindings(bindings)
    released: set[str] = set()
    for value, drafted in properties_by_value.items():
        props = set(drafted)
        if len(drafted) != 2 or len(props) != 2 or not population:
            continue
        if any(
            all(member.read_constraints().get(prop) == value for prop in props)
            for member in population.values()
        ):
            continue
        pinned = _noun_pinned_properties(shape_draft, stated, props, value)
        if len(pinned) == 1:
            released |= props - pinned
    if not released:
        return bindings
    return [
        b.model_copy(update={"kind": "unbound", "value_dcids": []})
        if b.property_dcid in released
        else b
        for b in bindings
    ]


def _noun_pinned_properties(
    shape_draft: ShapeDraft, stated: Mapping[str, list[str]], props: set[str], value: str
) -> set[str]:
    """A noun naming `value` on several of `props` pins none of them."""
    shape_axes = {
        "populationType": shape_draft.pop_type_dcid,
        "measuredProperty": shape_draft.meas_prop_dcid,
        "statType": shape_draft.stat_type_dcid,
        "measurementQualifier": shape_draft.meas_qual_dcid,
        "measurementDenominator": shape_draft.meas_denom_dcid,
    }
    pinned: set[str] = set()
    for noun in get_measure_index().nouns:
        named = {prop for prop, v in noun.axis_values if prop in props and v == value}
        if len(named) != 1:
            continue
        if all(
            shape_axes[axis] == v
            if axis in shape_axes
            else axis in named or axis not in stated or v in stated[axis]
            for axis, v in noun.axis_values
        ):
            pinned |= named
    return pinned


def _sample_forces(
    population: Mapping[str, MemberFacts],
    constraints: Sequence[Mapping[str, str]],
    prop: str,
    value: str,
    stated_values: Mapping[str, list[str]],
) -> bool:
    """Whether a recalled sample leaves `prop` no reading but `value`.

    A member asserting none refutes it when it is the broader reading or the other side of a split,
    not when it narrows on other properties. This governs only answers the walk cannot judge.
    """
    if any(member.get(prop) not in (None, value) for member in constraints):
        return False
    if holds_broader_reading(population, stated_values, prop, value):
        return False
    if _splits_without_value(constraints, prop, value, stated_values):
        return False
    return all(
        population[sv].read_constraints().get(prop) == value
        for sv in family_totals(population, stated_values)
    )


def _splits_without_value(
    constraints: Sequence[Mapping[str, str]],
    prop: str,
    value: str,
    stated_values: Mapping[str, list[str]],
) -> bool:
    """Whether a member asserting nothing on `prop` is the other side of a split from `value`.

    Gross domestic product beside gross value added of agriculture: `holds_broader_reading` misses
    such a pair, as neither's constraints are a subset of the other's.
    """
    part = [
        member
        for member in constraints
        if all(member.get(bound) in values for bound, values in stated_values.items())
    ]
    asserting = [member for member in part if member.get(prop) == value]
    return any(
        other.get(other_prop) not in (None, other_value)
        for other in part
        if prop not in other
        for member in asserting
        for other_prop, other_value in member.items()
        if other_prop != prop
    )


def _name_served_dataset(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Callable[[], RoleKeys],
) -> ShapeDraft:
    """`shape` naming the dataset the part is served from, where its unnamed identity would mint
    another.

    Raises `measure_election.PartNotServed` when no table has a row matching `bindings` together.
    """
    source = part_source(shape, bindings, role_keys, scope=state.scope)
    if source is None or source == shape.named_dataset:
        return shape
    return shape_for_part(shape, named_scope(source))


def _install_served_shape(state: ResolveState, shape: ShapeDraft) -> None:
    if shape is state.shape_draft:
        return
    state.capped_shapes[state.elected_index] = shape
    state.shape_draft = shape


def _served(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    role_keys: RoleKeys,
) -> tuple[ShapeDraft, list[SlotBindingDraft]]:
    """The shape naming the served dataset, with `bindings` in its canonical form where newly named.

    Raises `measure_election.PartNotServed`.
    """
    served = _name_served_dataset(state, shape, bindings, lambda: role_keys)
    if shape.named_dataset is None and served.named_dataset is not None:
        bindings = canonical_pin_bindings(served, with_named_source(bindings, served), role_keys)
    return served, bindings


def _narrow_to_breakdown(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: RoleKeys,
    admissions: StandardAdmissions,
) -> tuple[BreakdownDecision, ShapeDraft]:
    """Decide which what and how slots the identity includes, and return the decision and shape.

    Slots left out are omitted from the shape, so later reads match what a mint of the definition
    serves.
    """
    decision = breakdown_decision(shape, bindings, role_keys.bound, admissions=admissions)
    if not isinstance(decision, Narrow):
        return decision, shape
    return decision, narrowed_to_breakdown(shape, decision.properties)


def narrowed_to_breakdown(shape: ShapeDraft, properties: frozenset[str]) -> ShapeDraft:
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
    """Settle the served dataset under the final bindings, or refuse a part no table serves.

    Unbinding at materialise can select another table than binding repair named, so the rule runs
    again.
    """
    try:
        shape, state.bindings = _served(state, state.shape_draft, state.bindings, role_keys)
    except PartNotServed:
        await judge_coverage(state)
        return _unserved_refusal(state)
    _install_served_shape(state, shape)
    return None


def _unserved_refusal(state: ResolveState) -> RegionResult:
    """The refusal of a part no table serves.

    It names only the sources a source-scoped part names, so no excluded table or other family
    answers for it. With nothing to name it refuses `variable_not_resolved`.
    """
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
    """The sources a part no table serves cannot bind, as unbound records."""
    shape = state.shape_draft
    if shape.named_dataset is not None:
        return (source_record(shape.named_dataset),)
    scope = state.scope
    if scope is None or scope.named:
        return ()
    return tuple(
        source_record(dataset) for dataset in shape_datasets(shape) if dataset not in scope.allowed
    )


def _query_role_keys(bound: PlaceAssignment | PlaceRoleRefusal) -> RoleKeys:
    """The role keys of the named places, read before binding repair. Refused places give none."""
    return RoleKeys() if isinstance(bound, str) else bound.role_keys


@dataclass(frozen=True, slots=True)
class QueryRuleFacts:
    """What the query rules read of a part beside the bindings and shape.

    `raw` query text is a single-variable request's only, as it enters the response cache key.
    """

    variable: str
    query_text: str | None
    qualifier_matches: tuple[QualifierMatch, ...]
    qualifier_ties: tuple[QualifierTie, ...]
    exclusions: tuple[LeftOut, ...]
    named_codes: frozenset[str]
    engine_authored_properties: frozenset[str] = frozenset()


class QueryRuleBindings(NamedTuple):
    bindings: list[SlotBindingDraft]
    named_exclusions: tuple[tuple[str, str, str], ...]
    fired_defaults: list[FiredDefault]
    broad_readings: list[BroadReading]


def _query_rule_facts(
    state: ResolveState,
    shape: ShapeDraft,
    *,
    named_codes: frozenset[str],
    engine_authored_properties: frozenset[str] = frozenset(),
) -> QueryRuleFacts:
    return QueryRuleFacts(
        variable=state.variable,
        query_text=state.query_text,
        qualifier_matches=for_shape(state.query_qualifier_matches, shape),
        qualifier_ties=for_shape(state.query_qualifier_ties, shape),
        exclusions=state.exclusions,
        named_codes=named_codes,
        engine_authored_properties=engine_authored_properties,
    )


def query_rule_bindings(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft, facts: QueryRuleFacts
) -> QueryRuleBindings:
    """Apply the rules that read the query and no role key.

    Order matters: named exclusions bind before declared defaults, which would otherwise take the
    slot, and defaults bind before the measure vote. Slots fixed by a dataset invariant take
    neither.
    """
    index = get_index()
    pinned = frozenset(shape_invariants(shape))
    bindings, named = apply_named_exclusions(
        bindings, shape, exclusions=facts.exclusions, pinned_properties=pinned
    )
    bindings, fired = apply_declared_defaults(
        bindings,
        shape,
        index=index,
        variable=facts.variable,
        query_text=facts.query_text,
        query_qualifier_matches=facts.qualifier_matches,
        query_qualifier_ties=facts.qualifier_ties,
        engine_authored_properties=facts.engine_authored_properties,
        pinned_properties=pinned,
        named_codes=facts.named_codes,
    )
    bindings, broad = apply_broad_readings(bindings, shape, index=index)
    return QueryRuleBindings(bindings, named, fired, broad)


@dataclass(frozen=True)
class _RepairedBindings:
    # Sample-only claims are restored so a code refusal can flag them.
    member_bindings: list[SlotBindingDraft]
    # True refuses the part `variable_not_resolved` before the remaining fields are settled.
    asked_in_full: bool = False
    # Each as phrase, property and value.
    named_exclusions: tuple[tuple[str, str, str], ...] = ()
    fired_defaults: tuple[FiredDefault, ...] = ()
    default_warnings: tuple[Warning, ...] = ()
    default_disclosures: Mapping[str, SlotDefaultDisclosure] = field(default_factory=dict)
    broad_readings: tuple[tuple[str, SlotDefaultDisclosure], ...] = ()
    basis: BasisElection | None = None
    place_roles: PlaceAssignment | PlaceRoleRefusal | None = None
    settled: _SettledBindings | None = None
    region_record: AxisRecord | None = None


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
    """Repair the elected shape's vetted bindings and apply elections and defaults, writing nothing.

    Rules that read role keys run after the query's places bind. Rules up to the slot decision read
    sample-only claims as open, so a default or election binds over them and the walk reads that
    binding: "birth rate" recalled as crude birth rate alone claims live births, which the walk
    would refute on the total.
    """
    claims = sampled_claim_drafts(bindings)
    repaired = without_values(list(bindings), claims)

    # A family the index does not export binds its members' shared values, so its identity resolves
    # apart from the exported family.
    repaired, _shared_bindings = bind_shared_values(shape, repaired)

    # Minting the identity must elect only the publisher code's variables.
    if state.source_code is not None:
        repaired, asked_in_full = bind_member_values(shape, repaired, state.source_code.dcids)
        if asked_in_full:
            return _RepairedBindings(
                member_bindings=with_sampled_claims(repaired, claims), asked_in_full=True
            )
    member_bindings = with_sampled_claims(repaired, claims)

    # Engine-authored defaults add no warning.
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

    # Kept under its property, so unbinding the slot takes both back.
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


def _default_disclosures(
    state: ResolveState, fired_defaults: Sequence[FiredDefault]
) -> tuple[tuple[Warning, ...], dict[str, SlotDefaultDisclosure]]:
    """The warnings of the fired defaults and what each states, by property, so unbinding takes them
    back.
    """
    texts = [
        text
        for text in (
            state.variable,
            state.query_text,
            *state.dropped_qualifier_phrases,
            *(operation.phrase for operation in state.operations),
        )
        if text is not None
    ]
    defaulted = [
        (prop, fired) for fired in fired_defaults if (prop := fired.entry.property_dcid) is not None
    ]
    named = {
        prop: defaulted_slots_named([b], index=get_index(), texts=texts) for prop, b in defaulted
    }
    named_warnings = {
        prop: tuple(
            Warning(
                code=SLOT_DEFAULTED,
                severity="warn",
                message=(
                    f"No {plain_name} was named, so the answer covers {label}, "
                    f"the default {plain_name}."
                ),
            )
            for plain_name, label in pairs
        )
        for prop, pairs in named.items()
    }
    note_warnings = {
        prop: tuple(
            Warning(code=SLOT_DEFAULTED, severity="warn", message=note)
            for note in defaulted_slot_notes([b], index=get_index())
        )
        for prop, b in defaulted
    }
    warnings = (
        *(w for found in named_warnings.values() for w in found),
        *(w for found in note_warnings.values() for w in found),
    )
    triggers = {prop: fired.trigger for prop, fired in defaulted}
    disclosures = {
        prop: SlotDefaultDisclosure(
            warnings=named_warnings[prop] + note_warnings[prop],
            fired_on_word=triggers[prop] == "when_named",
            phrases=frozenset(
                normalize(phrase)
                for phrase in state.dropped_qualifier_phrases
                if any(
                    slot_default_answers(phrase, plain_name=plain_name, variable=state.variable)
                    for plain_name, _label in pairs
                )
            ),
        )
        for prop, pairs in named.items()
    }
    return warnings, disclosures


def _install_repaired(state: ResolveState, repair: _RepairedBindings) -> RegionResult | None:
    """Install binding repair or return its refusal.

    Query records are kept so an unbinding can say which terms named its values.
    """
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

    # These stand until `judge_coverage` replaces them.
    record_reading(state, _query_records(state))
    return None


async def judge_coverage(state: ResolveState) -> None:
    """Judge stated-word coverage on the elected shape, once per pass, before its answer is first
    judged.

    It reads the members the read served, so the lexical readers, binder and answer describe one
    list. In refuse mode an unread word refuses the part, and in log mode it is only logged. Every
    requirement departs only if the final answer leaves it unapplied.
    """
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
    """Judge coverage on each candidate offered beside or instead of the elected answer.

    Returns records in `answers` order, empty in log mode.
    """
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
    """A copy of `state` with this answer elected, for the coverage rule, which reads it from the
    state.
    """
    view = copy.copy(state)
    view.shape_draft = shape
    view.bindings = list(bindings)
    view.mat_result = read
    view.stated_word_ratings = {}
    return view


async def _rate_unread_words(state: ResolveState) -> None:
    state.stated_word_ratings = await _rated_words(state, state)


async def _rated_words(state: ResolveState, answer: ResolveState) -> dict[str, float]:
    """The binder's rating of each word the coverage rule leaves unrated.

    A failed or partial read is noted as degraded so the response cache stores no answer read
    without it, and a failed one counts every word as stated. An off-menu shape had no word rated by
    the bind.
    """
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
    except LLMInfraError as exc:
        logger.warning("stated words read failed; each word reads as stated", exc_info=True)
        note_degraded_read("stated words read", unfinished=may_answer_later(exc))
        return {}
    rated = {word: ratings[word] for word in words if word in ratings}
    state.var_usage = sum_usage(state.var_usage, usage)
    if len(rated) < len(words):
        note_degraded_read("stated words unrated")
    return rated


def _serves_the_labelled_series(answer: ResolveState, served: Mapping[str, str | None]) -> bool:
    """Whether the read serves exactly the member the shape's label names, so its name can be left
    out.

    The label may give more context than the member's name, and other bindings allow other members.
    """
    return (
        len(served) == 1
        and served.keys() == _selected_members(answer.shape_draft, answer.bindings).keys()
    )


def log_would_refuse(state: ResolveState, result: RegionResult) -> None:
    """Log one `qualifier_coverage would_refuse` JSON line per term refuse mode would refuse on."""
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


@dataclass(frozen=True)
class _SettledBindings:
    """What the binding steps after the declared defaults settle under one set of role keys."""

    bindings: list[SlotBindingDraft]
    shape: ShapeDraft
    served: bool
    measure_forced: frozenset[str]
    measure_dropped_axes: tuple[str, ...]
    measure_elected_partition: MeasurePartition | None
    shape_defaulted: frozenset[str]
    warnings: tuple[Warning, ...]
    # `shape` keeps every slot key here.
    breakdown: BreakdownDecision
    breakdown_shape: ShapeDraft
    # Departures no warning discloses.
    inferred_facts: tuple[DepartureFact, ...] = ()
    authored: Mapping[str, RoleStageRule] = field(default_factory=dict)


def _settle_query_places(
    state: ResolveState,
    shape: ShapeDraft,
    assignment: PlaceAssignment | PlaceRoleRefusal,
    bindings: list[SlotBindingDraft],
    claims: Mapping[str, SlotBindingDraft],
    basis: BasisElection | None,
) -> tuple[PlaceAssignment | PlaceRoleRefusal, _SettledBindings]:
    """Place roles and the bindings settled under them, on the basis the part is counted on.

    A convention basis nobody asked for is checked against coverage, and the default is used where
    it ranks higher.
    """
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
    """The place roles `bindings` settle under and the bindings settled there, writing nothing.

    Where the shape offers whole totals on unnamed sides, they are tried in order and the first with
    data in the requested years binds, each run starting from the same `bindings`. If all lie
    outside those years and the named places have confirmed absence, keep the first. Refused places
    settle under no role keys.
    """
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
    # A trailing request's judged `window` reaches past the years the words ask for.
    assert state.date_request is not None  # `window` came from it
    asked = state.date_request.window or window
    fact = whole_total_ended_fact(
        requested=(asked.start_year, asked.end_year),
        total_years=span,
        over=reading.axis,
        whole_of=reading.whole_of,
        total=reading.members
        if (total.bindings, total.shape) == (settled.bindings, settled.shape)
        else (),
    )
    return assignment, replace(settled, inferred_facts=(*settled.inferred_facts, fact))


_UNKNOWN, _UNHELD, _HELD = 0, 1, 2


def _coverage_rank(
    state: ResolveState,
    place_roles: PlaceAssignment | PlaceRoleRefusal,
    settled: _SettledBindings,
) -> int:
    """Rank coverage at bound places, ignoring sampled claims."""
    if not isinstance(place_roles, PlaceAssignment):
        return _UNKNOWN
    if not settled.served:
        return _UNHELD
    held = holds_series(
        state, settled.shape, place_roles.sets, bindings=without_sampled_claims(settled.bindings)
    )
    return _UNKNOWN if held is None else _HELD if held else _UNHELD


def _settle_role_bindings(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    claims: Mapping[str, SlotBindingDraft],
    role_keys: RoleKeys,
    *,
    basis: BasisElection | None = None,
) -> _SettledBindings:
    """Settle the elected shape's bindings under the role keys, writing nothing.

    Order matters: measure election, basis flows, slot defaults, named and partition members,
    canonical pins, then the slots the identity includes and the served dataset. Sample-only claims
    read as open until those slots are decided.
    """
    # Run after draft repair, which judges realizability against a capped recall sample. The final
    # Spec derives its measure from served rows, which can differ from this vote.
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

    # A default no member with data at the place reads stays unapplied, with a warning.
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

    # A phrase equal to one member's name asks for that member, and the words outrank recall's
    # evidence. A slot an operation reads is the reader's breakdown and stays.
    admissions = StandardAdmissions(shape, role_keys.bound)
    bindings, named_bindings = bind_named_member_values(
        shape,
        bindings,
        role_keys,
        variable=state.variable,
        written=written_phrase(state.variable, state.query_text),
        operation_slots=operation_slot_phrases(state.operations, shape),
        admissions=admissions,
    )

    # Bind so no stand-in answers across the partition.
    bindings, partition_bindings = bind_partition_values(
        shape, bindings, role_keys.bound, admissions=admissions
    )

    # Every identity minted from here on, a flagged one included, is canonical.
    unpinned = _bound_properties(bindings)
    bindings = canonical_pin_bindings(shape, bindings, role_keys)

    # A claim selects no member until the walk confirms it, so decide slots on the claim-free
    # family.
    breakdown_shape = shape
    breakdown, shape = _narrow_to_breakdown(shape, bindings, role_keys, admissions)
    bindings = with_sampled_claims(bindings, claims)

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


def _bound_properties(bindings: Sequence[SlotBindingDraft]) -> frozenset[str]:
    return frozenset(b.property_dcid for b in bindings if b.property_dcid and b.value_dcids)


def _install_settled(
    state: ResolveState, settled: _SettledBindings, *, basis: BasisElection | None = None
) -> RegionResult | None:
    """Install `settled`, or return the refusal of a part no table serves."""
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
    """The measure basis the part is counted on, or None where the conventions read no shape of it.

    The house policies read the part the same way, so the record is judged against the same
    convention.
    """
    index = get_index()
    breakdowns = _asked_breakdown_properties(
        state, _slot_properties(shape), query_text=state.query_text
    )
    election = elect_part_basis(
        datasets=shape_part_datasets(shape, index),
        directions=state.frame.asked_directions(state.undirected_axis),
        admitted_systems={match.code_system for match in admitted_qualifiers} | breakdowns,
        admitted_codes={match.code_dcid for match in admitted_qualifiers},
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
    """Prefer the basis's netting basis first on its axis."""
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
    """Read an ODA flow binding as the flows the shape's basis counts.

    Grant equivalents count the private sector instruments of flow 60 beside flow 10.
    """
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
    """Record the measure basis of the served bindings.

    A basis that is neither asked for nor the convention's records `SERVED_DIFFERS_RULE`, so it does
    not claim the convention settled it.
    """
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
        # The headline's net shape stands for the headline per year, served from the headline
        # composite.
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
