"""Settle the elected reading before place binding: vet the election, then repair and
default its bindings (`_phase_settle`)."""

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
    answer (`region.result.read_as_catalogue`).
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


def elected_measure_unnamed(state: ResolveState, result: RegionResult) -> bool:
    """Whether `result`, the final result of the pass `state` ran on a text naming sources
    alone (`ResolveState.sources_alone`), rests only on measures the request's words for
    the part's tables do not name.

    A result that includes specs rests on them: a definite answer on its one reading,
    whether or not the pass adopted the stand-in it answers on, and a candidates part on
    each reading it offers, so it keeps its candidates where the words name any of them
    (`closest_match.words_name_offered_reading`). A result with no specs, a refusal,
    rests on the election the pass settled, or the stand-in copy it adopted
    (`ResolveState.settled_measure_unnamed`), and no later rewrite of the shape draft
    changes that. A pass that refused before its election (`ResolveState.pre_election`
    unset) elected nothing. Read once, from the result the pass returns
    (`pipeline._with_pass_facts`)."""
    words = state.sources_alone
    if words is None or state.pre_election is None:
        return False
    if result.specs:
        return not any(words_name_offered_reading(words, spec) for spec in result.specs)
    return state.settled_measure_unnamed


def _words_name_the_election(state: ResolveState) -> bool:
    """Whether the request's words for the part's tables (`ResolveState.sources_alone`) name
    the measure its settled shape states (`closest_match.words_name_elected_measure`), so
    a table named for its measure ("adolescent birth rate data") names it, and a publisher
    ("UNHCR data"), whose name does not give any words, names none. The rule reads
    the shape draft (`admissibility.draft_evidence`) and the codes the settled bindings
    bind on their what and how slots, the slots `closest_match.reading_inputs` reads on an
    answer."""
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
    """Elect the highest-ranked of the menu shapes stated as the reading the model chose
    (`_elected_index`), so every later reader of the election sees one index, and keep the
    reply's drafts as the binder wrote them, before any grounding on a shape
    (`ResolveState.reply_drafts`, `bind._UniversalBindOutput.drafted`), which vetting
    settles in their place on `ResolveState.bind_result`."""
    state.elected_index = _elected_index(state)
    state.shape_draft = state.capped_shapes[state.elected_index]
    drafted = state.bind_result.drafted
    state.reply_drafts = tuple(state.bind_result.bindings if drafted is None else drafted)


def _place_binder(state: ResolveState) -> Callable[[ShapeDraft], PlacedRoles]:
    """The query's places assigned to a shape, with the region record they settle, without
    writing to the state (`place_roles.placed_roles`)."""
    return lambda shape: placed_roles(state, shape)


@dataclass(frozen=True)
class SettledShape:
    """The election's bindings of one shape under one reply's drafts (`settle_shape`), with
    every record and refusal they give, for `_install` to put on the state."""

    # The reply's drafts settled on the shape (`_settle_reply`).
    reply: _SettledReply
    # The shape naming the dataset the part is served from under the reply's bindings
    # (`_name_served_dataset`), else the shape as given.
    served: ShapeDraft
    # The reply's bindings with the dataset `served` names bound on the source
    # (`with_named_source`): the bindings binding repair starts from.
    bindings: list[SlotBindingDraft]
    # The codes the reply's bindings bind that no table of a source-scoped part includes
    # (`_unheld_bound_codes`). The part refuses ``qualifier_not_bound`` on them, and binding
    # repair does not run.
    unheld: tuple[ResolvedQualifier, ...] = ()
    # The part's region record the places settled while the served dataset was named
    # (`place_roles.PlacedRoles.region_record`), None where none was read or none settles.
    region_record: AxisRecord | None = None
    # Binding repair (`_settle_repair`). None where `unheld` refuses.
    repair: _RepairedBindings | None = None

    @property
    def refusal(self) -> Literal["unheld_codes", "asked_in_full", "not_served"] | None:
        """Return the reason for refusal, if any.

        A code may be absent from every table in scope (`unheld`), the variables for the
        publisher code may fix a slot requested in full to one value
        (`_RepairedBindings.asked_in_full`), or no table may serve the settled bindings
        (`_SettledBindings.served`)."""
        if self.unheld:
            return "unheld_codes"
        assert self.repair is not None  # `settle_shape` repairs every shape vetting admits
        if self.repair.asked_in_full:
            return "asked_in_full"
        assert self.repair.settled is not None  # set wherever the publisher code admits
        return None if self.repair.settled.served else "not_served"


type RoleStageRule = Literal["measure", "slot_default", "named_member", "partition", "pin"]
"""The rule of the role-key stage that bound a slot (`_SettledBindings.authored`)."""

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
"""Where a settled binding came from (`binding_provenance`): the reply's own value
(``mentioned``), a code the query's text reads (``text_recognized``), a value the reply
drafted on a slot the elected reading lacks (``stray``), a value a left-out stretch names
(``named_exclusion``), a declared default by the trigger that fired it (``when_named``,
``when_bound_under``, ``when_open``), a slot asked for in full (``requested_all``), a
slot's one value (``sole_option``), or the rule of the role-key stage that bound it
(`RoleStageRule`). ``engine`` is any other engine rule: the values a family or a series
code's StatVars share, and the source the served dataset names."""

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
"""The provenances under which the question names a slot. Its words, or the reply reading
them, chose the binding. A default that fired on an open slot or under a binding's scope,
a sole option, the measure election, a pin and the other engine rules leave the slot
unnamed."""


def binding_provenance(
    settled: SettledShape, *, stray_properties: frozenset[str] = frozenset()
) -> dict[str, BindingProvenance]:
    """Where each binding `settled` leaves came from, by property: each slot it binds a
    value on, and each it leaves open as asked for in full. `stray_properties` are those the
    drafts included as stray drafts (`ResolveState.stray_drafts`). Empty for a settling that
    refused before binding repair settled its places.

    Each rule after the reply binds only a slot the rules before it leave open, save a
    declared default, which replaces a broader value the question does not name, and the
    query's codes, which replace the reply's. So the first rule that bound a slot, read from
    the last stage back, names it: the role-key stage (`_SettledBindings.authored`), a
    declared default, a left-out stretch, values shared by the family or the variables
    for the publisher code, the query's codes, a sole option, a stray draft, or the reply."""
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
    (`phase_place_materialise._alternate_settled`).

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


def _settle_vetted(
    state: ResolveState,
    shape: ShapeDraft,
    drafts: Sequence[SlotBindingDraft],
    assign_places: Callable[[ShapeDraft], PlacedRoles],
) -> SettledShape:
    """Vet the reply's `drafts` on the elected `shape`, writing nothing to `state`: settle
    them on the shape (`_settle_reply`), name the dataset the part is served from under
    them, and find codes absent from all tables in the part's source scope. The result has no
    binding repair (`SettledShape.repair`).

    A part with a source scope refuses ``qualifier_not_bound`` when no row of its tables
    has a code the bindings bind (`_unheld_bound_codes`), naming those codes and, since it
    judges no answer, each requirement only an answer can meet
    (`requirements.settle_unanswered`), as every refusal of this stage does. A code term
    the elected shape's reading cannot apply in full refuses once the bindings are
    final, with the elected shape as its near match (`phase_rank_bind._unavailable_qualifiers`).
    The elected shape then names the dataset the part is served from wherever its unnamed
    identity would resolve to another at the mint (`_name_served_dataset`), so every later
    read of the part's family names it, from the named places' role keys
    (`assign_places`), which bind no total on a side the part leaves unnamed. Binding
    repair names it again under the bindings it leaves, and refuses a part none of whose
    tables has a row for them (`_settle_query_places`). Every one of these decisions reads
    the final bindings (`_settle_reply`): the model's drafts, vetted, with the query's
    forced codes, settled against the shape the model bound from. This is the first point
    the elected shape is known, and every reader of the part's dataset comes after it, so
    an opt-in table that candidacy withheld from an unnamed part is the part's dataset
    before its invariants, its source binding or its family are read.
    Every drafted binding on the source is discarded. The dataset the elected shape
    names (`ShapeDraft.named_dataset`) binds the source (`with_named_source`): the one
    dataset the part's scope leaves it, or the one opt-in dataset that alone may answer
    the shape. Invalid ``requested_all`` claims are demoted. Only validated phrases
    suppress defaults and dropped-qualifier warnings.
    An operation over a category slot, or a breakdown phrase naming one, opens that slot
    as a valid claim whether or not bind made one.
    """
    reply = _settle_reply(state, shape, drafts)
    # The places are assigned only where several tables could serve, and the region record
    # they settle rides on the result.
    records: list[AxisRecord] = []

    def role_keys() -> RoleKeys:
        placed = assign_places(shape)
        if placed.region_record is not None:
            records.append(placed.region_record)
        return _query_role_keys(placed.assignment)

    # Binding repair can still change the codes, so a part no table serves under these
    # bindings is refused once the repair has run (`_settle_query_places`).
    try:
        served = _name_served_dataset(state, shape, reply.bindings, role_keys)
    except PartNotServed:
        served = shape
    unheld: tuple[ResolvedQualifier, ...] = ()
    if state.scope is not None:
        # The part's tables have every code it binds, the model's and the forced query
        # matches alike. A claim a recall sample alone backs binds none yet.
        unheld = _unheld_bound_codes(without_sampled_claims(reply.bindings), served)
    return SettledShape(
        reply=reply,
        served=served,
        bindings=with_named_source(reply.bindings, served),
        unheld=unheld,
        region_record=next(iter(records), None),
    )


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
    """A reply's drafts settled on one shape (`_settle_reply`), with what the settling
    records of the query's qualifiers."""

    # The settled bindings.
    bindings: list[SlotBindingDraft]
    # The dropped phrases a valid ``requested_all`` claim applies
    # (`bind.validate_requested_all_bindings`).
    applied_dropped_qualifier_phrases: frozenset[str]
    # The shape's qualifier ties, and the phrases of those one bound row satisfies.
    admitted_ties: tuple[QualifierTie, ...]
    elected_tie_phrases: frozenset[str]
    # The codes the model chose from a phrase's candidate menu that read the phrase
    # (`phase_rank_bind._menu_choices`), and the query's qualifier matches the shape admits
    # less those the choices read in place of.
    menu_choices: tuple[QualifierMatch, ...]
    admitted_qualifiers: tuple[QualifierMatch, ...]
    # The properties the query's text bound, and the sector properties that bound a
    # concept's grouping (`_bind_query_codes`, `_with_named_values`).
    text_recognized_properties: frozenset[str]
    grouped_properties: frozenset[str]
    # The sector axis record of each sector reading the query's codes bind, in order
    # (`scope.sector.read_sector`), for the part's scope selection.
    sector_records: tuple[AxisRecord, ...]
    # Each tie phrase the bindings leave unresolved, as its normalised phrase, its words and
    # the one property its rows name (`None` for several), in order.
    unresolved_ties: tuple[tuple[str, str, str | None], ...]
    # The reading the shape keeps of each two-reading span (`reading_for_shape`).
    readings: Mapping[QualifierReadings, QualifierMatch | None]


def _asks_one_place(state: ResolveState) -> bool:
    """Whether the part's entities are one place, a group of places aside."""
    sets = list(state.place_sets.values())
    return len(sets) == 1 and sets[0].kind == "place"


def _settle_reply(
    state: ResolveState, shape_draft: ShapeDraft, drafts: Sequence[SlotBindingDraft]
) -> _SettledReply:
    """Settle the reply's `drafts` on the shape the model bound from, writing nothing to
    `state`: the bindings, each tie phrase they leave unresolved, the reading the shape
    keeps of each two-reading span (`reading_for_shape`), which admission read, and the
    qualifier records `_install_reply` puts on the state.

    Each constraint slot of the shape the reply drafts nothing for gets an ``unbound``
    draft (`_with_every_slot_drafted`), so every later pass reads one draft per slot. The
    source drafts leave and invalid ``requested_all`` claims are demoted
    (`bind.validate_requested_all_bindings`). The binder applies it to its pick's drafts,
    and this pass keeps a claim only on a slot of the elected shape. Each slot
    whose taxonomy has one value and that the reply left unbound is claimed as that
    ``sole_option`` value (`_claim_single_member_slots`). A
    ``sole_option`` claim on a value the shape's population shows the slot a reading
    without leaves the slot unbound (`_validate_sole_option_bindings`), as does a value the
    headline measure already implies (`_unbind_implied_values`). A claim a recall
    sample alone backs stays bound, marked `SlotBindingDraft.sampled`, until the walk of the
    family confirms or refutes it (`phase_place_materialise._judge_sampled_claims`). Every
    step after the implied values reads it open (`without_sampled_claims`). One value drafted
    on two properties that never appear together on a member keeps the property a measure noun pins
    (`_keep_the_noun_pinned_property`). An operation
    over a category slot opens that slot, and so does a breakdown phrase naming it ("by
    wealth quintile", `_open_breakdown_slots`), ahead of `bind_partition_values` in
    `_settle_role_bindings`, which leaves an opened slot open. Model tie choices are
    vetted against the model's bindings, and the query's qualifier matches the elected
    shape admits, with the codes the model chose from a phrase's candidate menu, are
    forced into the bindings (`_force_qualifier_bindings`). A slot still left ``unbound``,
    and not asked for in full, binds the one value of it the variable phrase names by its
    label or through a measure noun it names (`_with_named_values`), as text-recognised:
    "greenhouse gas emissions" binds `emittedThing` to GreenhouseGas whatever the reply
    drafted for it, and "GDP" binds ``activitySource`` to GrossDomesticProduction.

    The currencies the question names (`ResolveState.currency_reading`) decide the currency
    slots of an exchange rate last (`CurrencyReading.bind`), and a draft stands where it names
    none.
    """
    bindings = _with_every_slot_drafted(without_dataset_drafts(drafts), shape_draft)
    bindings, applied_dropped = validate_requested_all_bindings(
        bindings,
        state.dropped_qualifier_phrases,
        slot_keys=shape_draft.slot_keys,
    )
    bindings = _settle_sole_options(bindings, shape_draft)
    bindings = _unbind_implied_values(bindings, shape_draft)
    # The rules from here on read each claim a recall sample alone backs open, and the claims
    # return to the slots they leave open (`with_sampled_claims`).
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

    # The elected shape's qualifiers: the matches its vocabulary reads and admits, and its
    # ties. Election vets only what that shape was shown, and reports its unheld ties, which
    # bind never offered, as dropped.
    own_matches, admitted_ties, unheld_ties = _shape_qualifiers(state, shape_draft)
    # Vet model tie choices against its original bindings before forced matches are added.
    # A row counts when a value binding names its code. One bound row satisfies the tie.
    # Zero or multiple rows leave it unresolved. Multiple bound properties reopen.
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

    # Keep only the qualifier matches the elected shape's vocabulary reads and admits. A
    # two-reading span admits its code reading only when the elected shape includes that
    # reading alone.
    readings = {r: reading_for_shape(r, shape_draft) for r in state.query_qualifier_readings}
    # A code the model chose from a phrase's candidate menu that reads the phrase, a hit of
    # the menu or below one that nests under the terms inside the phrase on the code's
    # system (`_menu_choices`), binds in place of those terms. A phrase with no such
    # choice keeps its terms, which force as they would with no menu.
    terms = _admit_qualifier_matches_against_elected_shape(own_matches, shape_draft)
    if state.declined is not None:
        # A declined reading is flagged as it is: the codes it cannot bind stay off it.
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
    (`phase_place_materialise._narrow_to_walked`)."""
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
    (`place_roles.PlacedRoles.region_record`), where its scope selection contains none. The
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


class _QueryCodes(NamedTuple):
    """The bindings the query's codes leave on a shape (`_bind_query_codes`), the properties
    the text bound, and the sector properties that bound a concept's grouping."""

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
    """`bindings` with the codes the query's admitted `matches` and the model's menu
    choices (`chosen`) combine into forced onto `shape_draft`'s slots
    (`_force_qualifier_bindings`), each text-recognised sector binding read as the sector
    axis reads it (`scope.sector.read_sector`).

    A property whose admitted matches leave each other unresolved ("gross ODA, not net")
    keeps the model's binding, so the text did not bind it and the measure election may
    force it. Intersecting with the matches' systems keeps a property forced only by a menu
    choice at `binder` provenance, since the model chose its code, and out of the sector
    reading. A sector concept the matches name binds its declared grouping's codes, or the
    option an explicit or included entry in `scope` made for it chose, and its property is
    `grouped`: "health aid" binds CRS 120 and 130. A code the text named, "basic health" or
    "purpose code 120", keeps its binding. Each sector reading's record goes to `write`
    when given, the elected shape's scope selection."""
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
    """`bindings` with an ``unbound`` engine draft for each constraint slot of
    `shape_draft` without a draft, in slot order after the reply's drafts.

    The bind prompt asks the reply for one binding per constraint slot, and a reply can
    leave one out. Every pass after it reads the slot through its draft: a single-member
    slot is claimed as its sole option (`_claim_single_member_slots`), and a declared
    default fires on an open slot's draft (`bind_repair.apply_declared_defaults`). A slot
    left out is open, so it reads as one drafted ``unbound``: "German aid to Kenya" binds
    DAC2a's ODA aid type by its default whether or not the reply lists the slot."""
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
    """`bindings` with each single-member slot the reply left unbound claimed
    (`_claim_single_member_slots`) and every ``sole_option`` claim validated
    (`_validate_sole_option_bindings`). A claim the validator demotes leaves its slot as
    the reply drafted it."""
    claimed = _claim_single_member_slots(bindings, shape_draft)
    validated = _validate_sole_option_bindings(claimed, shape_draft)
    return [
        draft if claim is not draft and kept.kind == "unbound" else kept
        for draft, claim, kept in zip(bindings, claimed, validated, strict=True)
    ]


def sampled_claim_drafts(bindings: Sequence[SlotBindingDraft]) -> dict[str, SlotBindingDraft]:
    """Each bound ``sole_option`` claim of the reply in `bindings` that rests on a recall
    sample (`SlotBindingDraft.sampled`), by its property."""
    return {
        b.property_dcid: b
        for b in bindings
        if b.sampled and b.kind == "value" and b.property_dcid is not None
    }


def sampled_claims(bindings: Sequence[SlotBindingDraft]) -> dict[str, str]:
    """The value each claim resting on a recall sample in `bindings`
    (`sampled_claim_drafts`) claims, by its property."""
    return {prop: b.value_dcids[0] for prop, b in sampled_claim_drafts(bindings).items()}


def without_sampled_claims(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """`bindings` with the slot of each claim resting on a recall sample
    (`sampled_claims`) left unbound: a sampled claim selects no member until the walk of
    the family confirms it.

    Every rule before the walk that asks whether a slot is bound reads the bindings so: a
    claim has no slot against a rule that would bind, open or narrow it. Where such a
    rule writes the slot, its binding replaces the claim; the claim returns to each slot
    the rules leave open (`with_sampled_claims`), for the walk to judge."""
    sampled = sampled_claims(bindings)
    return without_values(bindings, sampled.keys()) if sampled else list(bindings)


def with_sampled_claims(
    bindings: Sequence[SlotBindingDraft], claims: Mapping[str, SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """`bindings` with each of `claims` (`sampled_claim_drafts`) back on its slot where the
    rules that read it open (`without_sampled_claims`) left the slot unbound and asked for
    no more of it. A slot a rule bound keeps the rule's binding, and one opened as
    ``requested_all`` stays open."""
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
    """`bindings` with each ``unbound`` draft on a slot whose taxonomy has one value
    (`ShapeDraft.slot_taxonomy`) drafted as that value with evidence ``sole_option``.

    The bind prompt asks the reply to bind a single-member slot that way, and a reply can
    leave it unbound. The recorded reply to "infant mortality rate" leaves ``age`` unbound
    where the taxonomy has only ``Years0``. The claim is the one the prompt asks of the
    reply, so it is stamped as the reply's (`SlotBindingDraft.drafted_by`) and every reader
    of the reply's claims judges it. A taxonomy read from a recall sample can show one value
    absent from the family's total (a population shape whose sample has one gender).
    `_validate_sole_option_bindings` refutes the claim where the sample shows it, and
    otherwise marks it `SlotBindingDraft.sampled`, so the walk of the family reads the slot
    open and refutes it on the total (`phase_place_materialise._judge_sampled_claims`). A
    ``requested_all`` draft asks for the slot in full and stays."""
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
    """Validate model ``sole_option`` claims against the shape's population.

    A ``sole_option`` claim says the slot forces one value and the phrase says nothing
    about it. The population is the family the shape's identity denotes
    (`identity_member_facts`): the rows the index includes for the dataset the part names,
    or for every dataset of the family when it names none, else the members of the family
    from the catalogue alongside recalled members, else its recalled members alone.
    A part excluding a dataset names none, so it mints the identity of the whole family,
    and a row of the excluded dataset with another value keeps the slot open. The phrase did not name the value and a slot that
    the population leaves a reading without it does not force it, so no binding rule
    produced the draft and the slot is left unbound.

    For a family from the index or catalogue, judge the claim as if the family were complete
    (`bind.claim_needs_walk`), even if a walk may extend it. The slot forces
    a value only when every member asserts the property with that one value (`sole_shared_value`,
    the rule the engine binds a shared value by). A member asserting another value or
    none fails the claim: "life expectancy" offers ``Resident`` as the one value of
    ``residentStatus``, but the catalogue's members have no resident status.

    A recalled sample can disprove a family-wide claim. Members outside the sample may
    still assert the value. A claim fails when a sampled member
    asserts another value, when a total of the sample asserts none, or when a member
    asserting none states nothing a member asserting the value does not (`_sample_forces`).
    The last case can apply when the sample has no total: "net transfers on external debt" beside
    "net flows on external debt" splits on what the flow is net of, and the member stating
    no maturity band is the reading without one on its side of the split.
    The IDS "debt service" shape is such a sample, since the catalogue has its family
    only beside the CRS rows of the same five-tuple: its members offer one value each of
    ``idsConcessionality``, ``includesIMFCredit`` and ``maturityBand``, but its
    by-creditor member, which asserts only the flow type every member shares, is the
    total and asserts none of them. A member that asserts none but narrows on another
    property is no reading without the value: "infant mortality rate" binds ``age=Years0``
    beside members that state an age group classification instead. A claim the sample
    does not refute is kept as `SlotBindingDraft.sampled`: a member outside the sample may
    still lack the value, and the walk of the family, which reads the slot open
    (`without_sampled_claims`), settles it (`phase_place_materialise._judge_sampled_claims`).
    A shape with no members passes every claim through.
    """
    if not any(b.kind == "value" and b.evidence == "sole_option" for b in bindings):
        return bindings
    population, _ = identity_member_facts(shape_draft)
    if not population:
        return bindings
    complete = not claim_needs_walk(shape_draft)
    constraints = [member.read_constraints() for member in population.values()]
    # Other claims are under validation themselves, so only the rest state values.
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
    """Unbind each value the bind reply drafted that the shape's measure already implies.

    The code index declares the value an open slot of the measure means
    (`CodeIndex.implied_values_of`): life expectancy is life expectancy at age 0. The
    headline variable omits the property. A member stating the value is a narrower variable
    than the family's total, and the binding elects it instead. The
    binding is released where the family has totals under the other bindings
    (`family_totals`) and none of them asserts the property, so the total answers. A
    family with no total keeps the value, as does one whose totals assert the property or
    have unknown constraints, where the value may distinguish members of the family. The
    population is the one `_validate_sole_option_bindings` reads (`identity_member_facts`).

    The draft's evidence does not matter: the recorded bind reply to "life expectancy"
    drafts ``age=Years0`` as the slot's ``sole_option``, and a reply naming the age as
    ``mentioned`` is released the same way.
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
    """Keep one of two reply-drafted ``mentioned`` bindings of one value on two properties
    that never occur together on a member of the shape's population. Leave the other binding open.

    "External debt service" names ``ServicingPayment`` as the flow type, and the debt
    statistics also contain it as what net transfers are net of. The bind reply to an external
    debt service question drafts ``financialFlowType=ServicingPayment`` and
    ``netOf=ServicingPayment``, both ``mentioned``. No member has both, and the answer
    resolved without the flow type refuses the term (`unrealisable.unbind_unrealisable`).
    A net transfers question drafts ``netOf`` alone, beside the flow type ``Disbursement``,
    and stands. The measure nouns of the code index (`MeasureIndex.nouns`) decide which
    property the value is read on: the one noun of the shape's measure that names the value
    on one of the two properties and whose every other constraint pair the drafts leave
    open or bind to its value. "Net transfers on external debt" names ``netOf`` with the
    flow type ``Disbursement``, which the draft contradicts, so only "external debt
    service" survives and the flow type keeps the value. With no such noun, or several,
    the bindings stand.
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
    """The properties among `props` a measure noun of the shape's measure names `value` on,
    of the nouns whose other constraint pairs `stated` leaves open or binds to the noun's
    value. A noun that names `value` on several of `props` pins none of them."""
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
    """Whether a recalled sample leaves `prop` no reading but `value`: no member asserts
    another value on it (`constraints` are the members' `read_constraints`), no member of
    the part asserting none is a reading without it, and every total of the sample under
    the part's other bindings (`family_totals`), the member a slot left open serves,
    asserts `value`.

    A member of the part asserting nothing on `prop` is one of three readings beside the
    members asserting `value`. Its constraints can be a subset of an asserting member's,
    so it is the broader reading an open `prop` serves (`holds_broader_reading`): in a
    sample that splits on another open slot, which has no total, it is the broadest
    member of its side. It can differ from an asserting member on a property both state,
    so the two are siblings across a split and it is the reading of the part without
    `value` (`_splits_without_value`): gross domestic product beside the gross value added
    of agriculture. Or it can narrow on properties every asserting member leaves unstated,
    which forces nothing against the claim. The first two refute it. The third does not.

    The rule governs only answers the walk of the family cannot judge: where the walk
    reads the slot open, it confirms or refutes the claim on the whole family
    (`phase_place_materialise._judge_sampled_claims`)."""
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
    """Whether a member of the part (the members stating one of the `stated_values` on
    each bound property) asserting nothing on `prop` asserts, on another property, a value
    other than the one a member asserting `value` there asserts. The two are the sides of
    a slot the part leaves open, and the side without `value` is a reading of the part
    without it: "GDP" recalls gross domestic product, which states no economic sector,
    beside the gross value added of agriculture, so the sector is not forced.
    `holds_broader_reading` misses such a pair, since neither member's constraints are a
    subset of the other's. A member asserting none that narrows on a property the members
    asserting `value` leave unstated splits nowhere with them: the age group
    classification members beside the age of zero of "infant mortality rate"."""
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
    """`shape`, the elected shape, naming the dataset the part is served from under
    `bindings`, where it names none and its unnamed identity would resolve to another
    dataset at the mint (`measure_election.part_source`): a part excluding the table that would
    serve, or a shape whose slot keys select a different family. `role_keys` gives
    the query's role keys, read where several tables could serve. Otherwise `shape` as
    candidacy stamped it, and the part mints the plain question's identity. An alternate is
    named the same way under its bindings when it is settled (`settle_shape`).

    Raises `measure_election.PartNotServed` when no table the part may answer the shape from,
    the one it names included, has a row matching `bindings` together.
    """
    source = part_source(shape, bindings, role_keys, scope=state.scope)
    if source is None or source == shape.named_dataset:
        return shape
    return shape_for_part(shape, named_scope(source))


def _install_served_shape(state: ResolveState, shape: ShapeDraft) -> None:
    """Make `shape` the elected shape, in play and on the menu at its index, where it is
    another shape than the one in play."""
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
    """The elected shape naming the dataset the part is served from under `bindings`
    (`_name_served_dataset`), with `bindings` in that dataset's canonical form where the
    shape named none before (`canonical_pin_bindings`). Raises `measure_election.PartNotServed`
    as `_name_served_dataset` does."""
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
    """Decide which what and how slots the identity of the elected `shape` includes under
    its settled `bindings` and the query's `role_keys` (`standard_members.breakdown_decision`),
    read through the settling's `admissions`, and return the decision with the shape it leaves.

    A `Narrow` decision leaves every other what or how slot out of the shape's slot keys
    (`ShapeDraft.omitted_slots`), so every reader after it mints, walks, admits and reads
    from the slots the decision keeps, as a resubmit of the identity does from its posted
    slots (`promote_shape._phase_build_shape`): a mint of the definition serves exactly the
    members the answer reads. Any other decision, a family with a total among them, leaves
    `shape` as it stands.
    """
    decision = breakdown_decision(shape, bindings, role_keys.bound, admissions=admissions)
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


def _query_role_keys(bound: PlaceAssignment | PlaceRoleRefusal) -> RoleKeys:
    """The role keys an identity minted for a shape binds the query's named places under and
    the axes it leaves open, read before binding repair settles the places, from the
    assignment of the places to the shape (`place_roles.placed_roles`,
    `PlaceAssignment.role_keys`), which binds no total on a side the part leaves unnamed.
    Places that refuse to bind give none, as the flagged identity of a role refusal binds no
    entity and does not leave any axis open."""
    return RoleKeys() if isinstance(bound, str) else bound.role_keys


@dataclass(frozen=True, slots=True)
class QueryRuleFacts:
    """What the query rules read of a part beside the bindings and the shape
    (`query_rule_bindings`): the variable phrase, the raw query text (a single-variable
    request's only, as it enters the response cache key), the query's qualifier matches and
    ties on the shape, the stretches the question leaves out, the codes the question names
    (its admitted qualifiers and the model's menu choices), and the properties an engine
    rule bound (a measure election), which trigger no declared default."""

    variable: str
    query_text: str | None
    qualifier_matches: tuple[QualifierMatch, ...]
    qualifier_ties: tuple[QualifierTie, ...]
    exclusions: tuple[LeftOut, ...]
    named_codes: frozenset[str]
    engine_authored_properties: frozenset[str] = frozenset()


class QueryRuleBindings(NamedTuple):
    """The bindings the query rules leave (`query_rule_bindings`), with each phrase a
    left-out stretch binds as its property and value, each declared default that fired, and
    each broad reading that fired."""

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
    """The part's `QueryRuleFacts` on `shape`'s slots, under the codes the question names."""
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
    """`bindings` on `shape` under the rules that read the query and no role key, in order.

    A stretch the question leaves out that is a value's label binds that value
    (`apply_named_exclusions`): "without IMF credit" binds `WithoutIMFCredit`. It binds
    before the defaults, which would otherwise take the slot. A declared default binds where
    the variable, the raw query text or the bindings trigger it (`apply_declared_defaults`),
    before the measure vote, so a default code published at one basis elects that basis. A
    value above the default that no code the question names (`QueryRuleFacts.named_codes`)
    reads gives way to the default where it fires ("total aid" read as official and private
    flows binds total ODA). If a `when_named` word triggers the default and the bound
    code identifies the system's measure, the default also replaces an unnamed reply value ("IATI
    disbursements" read as expenditure binds type 3), and a default word a union connective
    joins to a code the query names adds its code. A bound value the code index reads more
    broadly unless the query identifies a value on another slot binds the broader value
    (`apply_broad_readings`): "publicly guaranteed" reads public and publicly guaranteed
    debt. A slot an invariant of the dataset `shape` names fixes (`shape_invariants`) takes
    its value in canonical form, so neither an exclusion nor a default binds it."""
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
    """What binding repair settles on the vetted bindings of the elected shape
    (`_settle_repair`), for `_install_repaired` to put on the state."""

    # Bindings after applying values shared by the family or publisher code's variables.
    # Restore claims backed only by the recall sample so a code refusal can flag them.
    member_bindings: list[SlotBindingDraft]
    # True if the variables for the publisher code share one value for a slot requested
    # in full. The part then refuses with ``variable_not_resolved`` before settling the
    # remaining fields.
    asked_in_full: bool = False
    # Each left-out stretch that bound a value as its phrase, property and value
    # (`apply_named_exclusions`).
    named_exclusions: tuple[tuple[str, str, str], ...] = ()
    # Each declared default that fired, the warnings the fired defaults raise, in order,
    # and what each states, by property.
    fired_defaults: tuple[FiredDefault, ...] = ()
    default_warnings: tuple[Warning, ...] = ()
    default_disclosures: Mapping[str, SlotDefaultDisclosure] = field(default_factory=dict)
    # What each broad reading that fired states, by property (`apply_broad_readings`).
    broad_readings: tuple[tuple[str, SlotDefaultDisclosure], ...] = ()
    # The measure basis the part is counted on (`_part_basis`), the place roles the
    # bindings settled under, and the settled bindings (`_settle_query_places`).
    basis: BasisElection | None = None
    place_roles: PlaceAssignment | PlaceRoleRefusal | None = None
    settled: _SettledBindings | None = None
    # The part's region record the assignment of its places settled
    # (`place_roles.PlacedRoles.region_record`).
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


def _default_disclosures(
    state: ResolveState, fired_defaults: Sequence[FiredDefault]
) -> tuple[tuple[Warning, ...], dict[str, SlotDefaultDisclosure]]:
    """The warnings the declared defaults that fired raise, in order, and what each states,
    by property.

    A default on a slot the query names by its plain name ("top 5 aid flows") warns, and
    answers each dropped phrase that asked for no more than that slot. A default that
    replaced a reply's value above or beside it names that value, and any other default
    that declares a note states it, whenever it fires. A default a `when_named` word fired
    says so (`SlotDefaultDisclosure.fired_on_word`). Each default's statements are kept
    under its property, so unbinding it takes them back (`ResolveState.forget_bound`)."""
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
    refusal returned before it (`pipeline._run_phases`, `phase_shared._elected_flagged_match`).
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
    recorded (`phase_rank_bind._stray_requirements`), so its query record adds none. Every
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
    then reads the named members' words (`phase_rank_bind._member_measure_words`). If the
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
    """Whether `served` (`served_member_names`) is the sole member of `answer`'s elected
    shape under the final bindings (`phase_rank_bind._selected_members`). The shape's label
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


@dataclass(frozen=True)
class _SettledBindings:
    """What the binding steps after the declared defaults settle under one set of role keys
    (`_settle_role_bindings`), for binding repair to install (`_install_settled`)."""

    # The final bindings, in canonical form.
    bindings: list[SlotBindingDraft]
    # The elected shape, naming the dataset the part is served from where it names one.
    shape: ShapeDraft
    # Whether a table of the part has a row for `bindings` together.
    served: bool
    # The measure election (`measure_election.elect_measure_family`): the properties it forced,
    # the open axes the elected measure's members do not declare, and the partition.
    measure_forced: frozenset[str]
    measure_dropped_axes: tuple[str, ...]
    measure_elected_partition: MeasurePartition | None
    # The properties the shape's slot defaults bound, and the warning of each default no
    # member with data at the places reads.
    shape_defaulted: frozenset[str]
    warnings: tuple[Warning, ...]
    # Which what and how slots the identity includes (`_narrow_to_breakdown`), and the
    # elected shape it read, with every slot key.
    breakdown: BreakdownDecision
    breakdown_shape: ShapeDraft
    # The departures the answer states that no warning discloses: a total of a side the
    # settling passed over for the asked years (`_settle_places`).
    inferred_facts: tuple[DepartureFact, ...] = ()
    # The rule of this stage that bound each slot it bound, by property: the measure
    # election, the shape's slot defaults, the member the variable phrase names, the one
    # value a standard family's scored members state, and the canonical pins.
    authored: Mapping[str, RoleStageRule] = field(default_factory=dict)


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
        total=reading.members
        if (total.bindings, total.shape) == (settled.bindings, settled.shape)
        else (),
    )
    return assignment, replace(settled, inferred_facts=(*settled.inferred_facts, fact))


# Coverage at the requested places, from unknown to confirmed absence to confirmed data
# (`_coverage_rank`).
_UNKNOWN, _UNHELD, _HELD = 0, 1, 2


def _coverage_rank(
    state: ResolveState,
    place_roles: PlaceAssignment | PlaceRoleRefusal,
    settled: _SettledBindings,
) -> int:
    """Rank coverage at bound places, ignoring sampled claims (`coverage_series.holds_series`).

    Use `_HELD` for data and `_UNHELD` if no table serves the bindings or the family has
    confirmed absence there. Use `_UNKNOWN` for a place refusal, no bound flow role, or a
    family absent from the snapshot."""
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
    # The rules from here to the breakdown read the shape's family under the bindings, which
    # most of them leave as they are.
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

    # Bind each open slot that partitions a standard family to the one value its scored
    # members state, so no stand-in answers across it. The Spec's bound slot states it.
    bindings, partition_bindings = bind_partition_values(
        shape, bindings, role_keys.bound, admissions=admissions
    )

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
    breakdown, shape = _narrow_to_breakdown(shape, bindings, role_keys, admissions)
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


def _bound_properties(bindings: Sequence[SlotBindingDraft]) -> frozenset[str]:
    """The properties `bindings` bind a value on."""
    return frozenset(b.property_dcid for b in bindings if b.property_dcid and b.value_dcids)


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
    breakdown (`phase_rank_bind._asked_breakdown_properties`) give it, its window and the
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
