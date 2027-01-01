"""Rank shapes, admit query qualifiers, and run the universal choose-and-bind call."""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import logging
import re
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, field, fields, replace
from itertools import pairwise
from typing import Literal, NamedTuple

from dfo_apis.search.binding.bind import (
    CandidateMenu,
    _UniversalBindOutput,
    grounded_drafts,
    rank_elected,
    slot_name,
    sole_option_properties,
    split_stray_bindings,
    stated_reading,
)
from dfo_apis.search.binding.bind_repair import (
    label_has_negated_occurrence,
    label_named_in_text,
    label_negated_in_text,
    names_trigger_word,
)
from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    PolicyContractError,
)
from dfo_apis.search.binding.binders.code_pinned import binds_on_code, code_pinned_bind
from dfo_apis.search.binding.binders.election import (
    held_on_move,
    holds_mentioned_values,
    holds_values_on_its_slots,
    reelect,
    same_reading,
    still_unplaced,
)
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.gemini.decision import DecisionFailure, decide
from dfo_apis.search.binding.binders.house_policy import (
    POLICY_ORDER,
    Context,
    PolicyChoice,
    PolicyName,
    PolicyPool,
    ShapeFacts,
    apply_house_policies,
    chooses_on,
    context_of,
    differ_on_basis,
    shape_facts,
)
from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevFailure
from dfo_apis.search.binding.binders.jev.menu import describe
from dfo_apis.search.binding.binders.jev.request import move_questions
from dfo_apis.search.binding.binders.part_log import elapsed_ms
from dfo_apis.search.binding.source_code import SeriesCodeMembers, names_only_code
from dfo_apis.search.families.series.facts import read_constraints, read_five_tuple, read_name
from dfo_apis.search.families.series.member_facts import IndexMemberFacts
from dfo_apis.search.families.shape import (
    ShapeDraft,
    SlotKeyDraft,
    counts_persons,
    is_role_bearing,
    measures_count,
    role_names_by_axis,
)
from dfo_apis.search.families.values.bound_values import (
    bound_realizable_members,
    elect_five_tuple_family,
    five_tuple_member_facts,
    read_held_families,
    shape_for_part,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    applies_one_of,
    applies_value,
    bound_values_from_bindings,
    declared_datasets,
    other_families_properties,
    part_datasets,
    ratio_base_axis,
    shape_listed_rows,
    shape_part_datasets,
    vocabulary_datasets,
)
from dfo_apis.search.families.values.measure_families import (
    DefaultReading,
    collapse_measure_families,
    index_carries_shape,
    price_basis_order,
    shape_datasets,
    shape_family,
    shape_five_tuple,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    five_tuple_families,
    held_family_exact,
    part_member_rows,
    phrases_within,
    query_phrases_read,
    shape_constraint_values,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    AVAILABILITY_PROBE_FAILED,
    DEGENERATE_BINDING_DETECTED,
)
from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.spec.scope import (
    Entry,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
    TraceDefaultReading,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.reading.frame import Frame, SlotDefault, with_recall
from dfo_apis.search.reading.interpretation import Interpretation, InterpretationSet
from dfo_apis.search.reading.matches.measure_verdict import measure_verdicts
from dfo_apis.search.reading.matches.qualifier_lookup import (
    BREAKDOWN_CONNECTIVES,
    BREAKDOWN_FILLER_NOUNS,
    CONNECTIVES,
    UNION_CONNECTIVES,
    GoverningConnective,
    NamedMeasure,
    QualifierSpan,
    all_normalized_text_ranges,
    bindable_codes,
    joins,
    match_source,
    names_plain_name,
    normalize,
    plural_forms,
    ranges_overlap,
    row_system,
    slot_noun_named,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    QualifierMatch,
    QualifierTie,
    TextReading,
    breakdown_spans,
    declared_measures_named,
    governing_connectives,
    holds_words,
    match_unsupported_qualifier_phrases,
    measure_value_names,
    measure_values_named,
    read_by_vocabulary,
    token_occurrences,
)
from dfo_apis.search.reading.matches.quantity import (
    PER_HEAD_RATE_BASE_RE,
    SHARE_FORMS,
    DenominatorKind,
    DenominatorRead,
    NamedDenominator,
    NamedNormalisation,
    QuantityOutput,
    names_only_form,
    normalisation_class,
    posted_quantity_answer,
    read_denominators,
    schema_denominator_kind,
    shape_denominator_kind,
    stated_denominator,
    statvar_denominators,
    with_stated_form,
)
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    COUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    PERSON_WORDS,
    RATIO_WORDS,
)
from dfo_apis.search.reading.words.role_text import names_flow_parties
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.render.parts.no_data import OtherPartyRatio, UnfilteredRatio
from dfo_apis.search.render.phrases.labels import humanize_ref
from dfo_apis.search.retrieval.clients.graph import (
    DetectedSV,
    default_families_of,
    family_reads,
    family_ref,
    house_family_rows,
)
from dfo_apis.search.retrieval.materialise.results import Materialised, NoDataDraft
from dfo_apis.search.retrieval.units.departures import qualifier_property
from dfo_apis.search.runtime import answer_profile, request_clock
from dfo_apis.search.runtime.clients.llm_clients import UNCOUNTED_CALLS, sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    carry,
    note_degraded_read,
    note_words_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import (
    GraphInfraError,
    LLMOutputRefused,
    RoleSignatureError,
    may_answer_later,
)
from dfo_apis.search.scope.axes.basis import entry_measure
from dfo_apis.search.scope.axes.sector import concept_grouping
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily, fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import (
    get_index,
    get_measure_index,
    per_index,
)
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    DatasetDeclaration,
    MeasureAxis,
    MeasureIndex,
    MeasureValueRow,
    NotedWord,
    StatedWord,
    StatVarRow,
)
from dfo_data_tools.indexes.code_index.tokens import (
    Token,
    singular,
    tokenize,
    word_tokens,
    words_of,
)
from dfo_data_tools.indexes.code_index.views.labels import without_property_suffix
from dfo_data_tools.indexes.code_index.views.members import (
    ProvenanceScope,
    eligible_among,
    is_opt_in,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.indexes.unit_words.unit_class import denominator_noun
from dfo_data_tools.platform.telemetry.timings import PhaseTimings
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_axis_for_text,
)
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.envelope import now_ms
from search.engine.purpose_words import (
    code_name_words,
    following_words,
    names_of,
    other_name_pairs,
    purpose_only_words,
)
from search.engine.region.admissibility import (
    draft_evidence,
    judge_measure_and_roles,
    judge_pinned_parts,
    own_member_verdicts,
    pinned_code_records,
    rule_four_verdicts,
)
from search.engine.region.alternate_guard import (
    leaves_price_basis_unread,
    measure_class,
    shape_measure_class,
)
from search.engine.region.availability import (
    SeriesReader,
    has_data_where_asked,
    menu_read_places,
    read_menu_availability,
    role_classes_tie_at,
    series_at_places,
)
from search.engine.region.coverage_series import holds_series
from search.engine.region.currency_pair import keys_by_currency_pair
from search.engine.region.decisions import PartyReadingWithdrawn
from search.engine.region.flow_governance import governs
from search.engine.region.grounding import _shape_with_taxonomy
from search.engine.region.headline_word import headline_positions, waits_for_the_scope
from search.engine.region.phase_intake import _UPSTREAM_FAILURES, _derive_pool
from search.engine.region.phase_timing import timed_step
from search.engine.region.place_roles import (
    PlaceAssignment,
    PlaceSet,
    held_party_words,
    names_a_place,
    on_undirected_axis,
    other_party_base,
    part_states,
    parties_of_kind,
    placed_roles,
    without_open_axis_gaps,
    without_unasked_axes,
)
from search.engine.region.place_spans import PlaceSpan, outside_places, place_spans, provider_texts
from search.engine.region.qualifier_readings import (
    answer_reads_measure,
    match_query_readings,
    reading_for_shape,
)
from search.engine.region.result import RegionResult
from search.engine.region.seating import is_expansion, seat_menu
from search.engine.region.source_choice import (
    scope_records,
    source_record,
    with_idle_exclusions,
)
from search.engine.region.state import (
    BindingElsewhere,
    Requirement,
    ResolveState,
    ValueRule,
    for_shape,
    merge_lists,
    qualifier_dropped_warning,
    shape_vocabulary,
    unapplied_departure,
    with_requirement,
)
from search.engine.region.undirected import settle_undirected_axis
from search.engine.region.value_labels import (
    draft_value_labels,
    named_values,
    value_names,
)
from search.engine.sector_choices import CHOICE_WORDS, choice_sectors, name_words, names_read

logger = logging.getLogger(__name__)


def _part_codes(shape: ShapeDraft, index: CodeIndex) -> dict[str, frozenset[str]] | None:
    """Each constraint property's values across the rows the part's datasets publish; `None` where
    the index records none.
    """
    if shape.datasets is None:
        return None
    rows = part_member_rows(shape, index)
    if not rows:
        return None
    held: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for prop, value in row.constraint_properties.items():
            held[prop].add(value)
    return {prop: frozenset(values) for prop, values in held.items()}


def _rank_key(shape: ShapeDraft) -> tuple[bool, bool, float, int, int, str]:
    """Rank our pool ahead of the UN's, since each resolver scores on its scale, then by score,
    breadth and country breadth.

    Unscored shapes sort last. The same key selects the cross-population anchor.
    """
    return (
        shape.pool != "ours",
        shape.rank_score is None,
        -(shape.rank_score or 0.0),
        -(len(shape.sv_arc_facts) if shape.sv_arc_facts else 1),
        -_country_breadth(shape),
        shape.shape_id,
    )


def _country_breadth(shape: ShapeDraft) -> int:
    """UN System and DFO variables are outside the base variable table, so their shapes count 0."""
    catalogue = current_catalogue()
    return max(
        (
            sum(place.startswith("country/") for place in places)
            for sv in shape.sv_arc_facts or ()
            if (places := catalogue.base_places(sv)) is not None
        ),
        default=0,
    )


def _role_bearing_outranks(eligible_shapes: Sequence[ShapeDraft]) -> bool:
    """Whether a role-bearing shape outranks the subject-only ones.

    An indexed role-bearing shape passes the floor whatever its score, so its presence alone says
    nothing of the query.
    """
    if not eligible_shapes:
        return False
    top = min(eligible_shapes, key=_rank_key)
    return any(
        is_role_bearing(s) and governs(top=s is top, score=s.measured_score)
        for s in eligible_shapes
    )


async def _read_denominators(state: ResolveState, shapes: list[ShapeDraft]) -> None:
    """Read the kind and name of every `StatVar` denominator the shapes divide by.

    Every shape is kept, so an off-topic per-capita measure cannot displace the requested one. A
    failed read raises only if the leg names a form; otherwise it is recorded and raises later if
    the quantity read needs it.
    """
    try:
        state.denominator_reads = await asyncio.to_thread(
            read_denominators, statvar_denominators(shapes), graph=state.graph
        )
    except GraphInfraError as exc:
        if state.quantity_requirement.named:
            raise
        logger.warning(
            "denominator read failed; the quantity read lists no denominator", exc_info=True
        )
        state.denominator_reads = {}
        state.denominator_read_failure = exc.with_traceback(None)
        return
    if state.quantity_requirement.named:
        state.denominator_kinds = _kinds_of(state.denominator_reads)


def _kinds_of(reads: Mapping[str, DenominatorRead]) -> dict[str, DenominatorKind]:
    return {denominator: read.kind for denominator, read in reads.items()}


def _quantity_denominators(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[GraphRef]:
    reads = state.denominator_reads
    return [
        GraphRef(ref=dcid, label=reads[dcid].name or dcid)
        for dcid in statvar_denominators(shapes)
        if dcid in reads
    ]


def _read_stated_quantity(state: ResolveState, shapes: Sequence[ShapeDraft]) -> None:
    """Read the form and base the part states, before the form rule. A code-pinned part reads
    nothing.
    """
    if state.code_pinned:
        return
    denominators = _quantity_denominators(state, shapes)
    quantity = posted_quantity_answer(state.posted_quantity, denominators, variable=state.variable)
    _read_quantity_answer(state, quantity, denominators, shapes)


def _entity_spans(state: ResolveState, tokens: Sequence[Token]) -> list[tuple[int, int]]:
    """Character ranges the part's entities own. A role's cue word stays in the phrase."""
    return [
        occurrence
        for text in (
            *state.entity_texts,
            *(role.span for roles in state.entity_roles.values() for role in roles),
        )
        for occurrence in token_occurrences(tokens, text)
    ]


def _named_measure_nouns(
    state: ResolveState, named: Sequence[NamedMeasure]
) -> tuple[NamedMeasure, ...]:
    """Measure nouns the phrase names outside every longer declared name, entity span and quoted
    base.
    """
    owned = _entity_spans(state, tokenize(state.variable))
    if state.named_denominator is not None:
        owned += token_occurrences(
            tokenize(state.variable.replace("-", " ")),
            state.named_denominator.base_words.replace("-", " "),
        )
    nouns = frozenset(get_measure_index().nouns)
    spans: list[NamedMeasure] = []
    for name in named:
        alternatives = tuple(
            alternative for alternative in name.alternatives if alternative in nouns
        )
        occurrences = tuple(
            occurrence
            for occurrence in name.occurrences
            if not any(ranges_overlap(occurrence, span) for span in owned)
        )
        if alternatives and occurrences:
            spans.append(NamedMeasure(alternatives, occurrences))
    return tuple(spans)


def _names_base(state: ResolveState, words: str | None, shapes: Sequence[ShapeDraft]) -> bool:
    """Whether the quoted `words` name a base: a word must remain beyond form and function words,
    entity and value-label spans.

    So "ratio" alone names none and "share of GDP" names GDP. Hyphens match spaces with offsets
    unchanged.
    """
    if not words:
        return False
    entity_spans = _entity_spans(state, tokenize(state.variable))
    return any(
        _grounds_base(text, words, shapes, owned=owned)
        for text, owned in (
            (state.variable, entity_spans),
            *((phrase, []) for phrase in state.dropped_qualifier_phrases),
        )
    )


def _grounds_base(
    text: str, words: str, shapes: Sequence[ShapeDraft], *, owned: list[tuple[int, int]]
) -> bool:
    tokens = tokenize(text.replace("-", " "))
    owned = [*owned, *_value_label_spans(shapes, tokens)]
    return any(
        not names_only_form(
            " ".join(
                token.text
                for token in tokens
                if token.kind == "word"
                and start <= token.start
                and token.end <= end
                and not any(ranges_overlap((token.start, token.end), span) for span in owned)
            )
        )
        for start, end in token_occurrences(tokens, words.replace("-", " "))
    )


def _value_label_spans(
    shapes: Sequence[ShapeDraft], tokens: Sequence[Token]
) -> list[tuple[int, int]]:
    """Character ranges covered by constraint-value graph labels, without the property suffix the
    graph adds.
    """
    spans: list[tuple[int, int]] = []
    for shape in shapes:
        labels = shape.value_labels or {}
        for prop, value in shape_constraint_values(shape):
            label = labels.get(value)
            if label is not None:
                own = without_property_suffix(label, labels.get(prop))
                spans += token_occurrences(tokens, own.replace("-", " "))
    return spans


def _read_quantity_answer(
    state: ResolveState,
    quantity: QuantityOutput,
    denominators: list[GraphRef],
    shapes: Sequence[ShapeDraft],
) -> None:
    """Record the form and denominator the quantity read found.

    A rate or share whose quoted base names none is dropped, but an unquoted one stands. With a
    failed denominator read, a stated form or grounded index raises that error.
    """
    index = quantity.denominator_index
    stated_form = quantity.stated_form
    if state.share_spans_variable:
        set_aside: dict[str, object] = {}
        if index is not None:
            set_aside |= {"denominator_index": index, "base_words": quantity.base_words}
            index = None
        if stated_form in SHARE_FORMS:
            set_aside["stated_form"] = stated_form
            stated_form = None
        if set_aside:
            logger.info(
                "quantity read set aside under a share_of spanning the variable: %s", set_aside
            )
    if not _names_base(state, quantity.base_words, shapes):
        posted = state.posted_quantity
        if (
            answer_profile.current().unread_base_warned
            and posted is not None
            and posted.base is not None
            and not state.share_spans_variable
        ):
            state.warnings.append(qualifier_dropped_warning(posted.base))
        if index is not None:
            logger.info(
                "quantity read names denominator_index %d on ungrounded words %r; no base read",
                index,
                quantity.base_words,
            )
            index = None
        if quantity.base_words and stated_form in ("rate", "share"):
            logger.info(
                "quantity read states %s on quoted words %r that name no base; no form read",
                stated_form,
                quantity.base_words,
            )
            stated_form = None
    failure = state.denominator_read_failure
    if failure is not None and (stated_form is not None or index is not None):
        raise failure
    requirement = with_stated_form(state.quantity_requirement, stated_form)
    if requirement != state.quantity_requirement:
        state.quantity_requirement = requirement
        state.stated_form = stated_form
        state.denominator_kinds = _kinds_of(state.denominator_reads)
    if index is None:
        return
    ref = denominators[index] if index < len(denominators) else None
    state.named_denominator = NamedDenominator(ref=ref, base_words=quantity.base_words or "")


def _slot_defaults(shapes: Sequence[ShapeDraft], texts: Sequence[str | None]) -> list[SlotDefault]:
    """Declared slot defaults for `shapes`. A system with several takes the first whose `when_named`
    word appears, else the last.
    """
    vocabulary = frozenset().union(*(shape_vocabulary(shape) for shape in shapes))
    index = get_index()
    declarations = index.declarations

    def stated(declaration: CodeSystemDeclaration) -> str:
        return next(
            (
                default.code
                for default in declaration.defaults
                if any(
                    names_trigger_word(default.when_named, text)
                    for text in texts
                    if text is not None
                )
            ),
            declaration.defaults[-1].code,
        )

    defaults = [
        SlotDefault(property=prop, value=stated(declaration))
        for prop in sorted(vocabulary)
        if (declaration := declarations.get(prop)) is not None and declaration.defaults
    ]
    population_types = {shape.pop_type_dcid for shape in shapes}
    defaults.extend(
        SlotDefault(property=default.property_dcid, value=default.value_dcid)
        for default in index.shape_slot_defaults
        if default.population_type in population_types and default.property_dcid in vocabulary
    )
    return defaults


def _completed_frame(
    state: ResolveState, eligible_shapes: Sequence[ShapeDraft], read: _QueryQualifiers
) -> Frame:
    return with_recall(
        state.frame,
        dropped_phrases=state.dropped_qualifier_phrases,
        matches=read.matches,
        ties=merge_lists(read.ties.values()),
        readings=state.query_qualifier_readings,
        requirement=state.quantity_requirement,
        stated_form=state.stated_form,
        named_denominator=state.named_denominator,
        measure_class=measure_class(state.variable),
        place_sets=state.place_sets,
        role_bearing=state.role_bearing_outranks,
        slot_defaults=_slot_defaults(eligible_shapes, (state.variable, state.query_text)),
    )


@dataclass(frozen=True)
class _Offer:
    """What the phase reads for the offered readings, written to the part only once the menu seats
    one.
    """

    frame: Frame
    matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    ties: dict[frozenset[str], tuple[QualifierTie, ...]]
    matched_phrases: frozenset[str]
    measure_matches: tuple[QualifierMatch, ...]
    measure_conflict_phrases: frozenset[str]
    unread_price_basis: bool
    default_reading: TraceDefaultReading
    eligible_shapes: list[ShapeDraft]


@dataclass(frozen=True, slots=True)
class _Narrowed:
    eligible: list[ShapeDraft]
    ranked: list[ShapeDraft]
    collapsed: list[ShapeDraft]
    measure_matches: tuple[QualifierMatch, ...]
    measure_conflict_phrases: frozenset[str]
    unread_price_basis: bool


def _narrowed(
    state: ResolveState, eligible_shapes: Sequence[ShapeDraft], query: _QueryQualifiers
) -> _Narrowed:
    """`eligible_shapes` narrowed, ranked and collapsed as the prune seats them. Raises
    `PartyReadingWithdrawn`.
    """
    # Among families of one five-tuple and role class, the one reading most of the query wins. Party
    # binding is settled first.
    codes_read = _codes_reader(state, query)
    noted_read = _noted_reader(state)
    phrases_read = _phrases_reader(codes_read, noted_read)
    query_qualifier_matches = merge_lists(query.matches.values())
    eligible_shapes = with_party_reading(state, eligible_shapes, phrases_read)
    eligible_shapes = elect_five_tuple_family(
        eligible_shapes,
        codes_read,
        series_at_places=series_at_places(state),
        stated_words=_stated_words_reader(state),
        noted_words=noted_read,
        ties=role_classes_tie_at(state),
    )
    eligible_shapes = without_unasked_axes(state, eligible_shapes, phrases_read)
    measure_axes = get_measure_index().axes
    measure_query_matches, measure_qualifier_conflict_phrases = _measure_query_matches(
        query_qualifier_matches, measure_axes
    )
    role_free_axes = {axis.axis for axis in measure_axes if axis.role == "free"}
    role_free_matches = tuple(
        match for match in measure_query_matches if match.code_system in role_free_axes
    )

    # The status rule offers rivals in menu order.
    ranked_shapes = sorted(eligible_shapes, key=_rank_key)
    unread_price_basis = leaves_price_basis_unread(
        state.dropped_qualifier_phrases,
        operation_phrases=[operation.phrase for operation in state.operations],
    )
    # A stated measure basis steers the collapse, so the basis family brought in survives.
    asked = entry_measure(state.scope_selection.entries_on("measure_basis"))
    collapsed = collapse_measure_families(
        ranked_shapes,
        get_index(),
        measure_axes,
        named=role_free_matches,
        reading=(
            None
            if unread_price_basis
            else _default_reading(state, role_free_matches, eligible_shapes)
        ),
        basis=asked[1] if asked is not None else None,
    )
    return _Narrowed(
        eligible=list(eligible_shapes),
        ranked=ranked_shapes,
        collapsed=list(collapsed),
        measure_matches=measure_query_matches,
        measure_conflict_phrases=measure_qualifier_conflict_phrases,
        unread_price_basis=unread_price_basis,
    )


def _hold_offer(state: ResolveState, offer: _Offer) -> None:
    state.frame = offer.frame
    state.query_qualifier_matches = offer.matches
    state.query_qualifier_ties = offer.ties
    state.variable_matched_qualifier_phrases = offer.matched_phrases
    state.measure_query_matches = offer.measure_matches
    state.measure_qualifier_conflict_phrases = offer.measure_conflict_phrases
    state.unread_price_basis = offer.unread_price_basis
    state.default_reading = offer.default_reading
    state.eligible_shapes = offer.eligible_shapes


def _read_offer(
    state: ResolveState,
    eligible_shapes: Sequence[ShapeDraft],
    sources: _SourceReadings,
    reading_owned_phrases: frozenset[str],
) -> tuple[_Offer, Sequence[ShapeDraft]]:
    """Read and narrow the offered readings, writing nothing to the part."""
    query_qualifiers = _match_query_qualifiers(
        sources,
        qualifiers=state.qualifiers,
        vocabularies=(shape_vocabulary(s) for s in eligible_shapes),
    )
    frame = _completed_frame(state, eligible_shapes, query_qualifiers)
    narrowed = _narrowed(state, eligible_shapes, query_qualifiers)
    offer = _Offer(
        frame=frame,
        matches=query_qualifiers.matches,
        ties=query_qualifiers.ties,
        matched_phrases=_outside_unit_text(
            query_qualifiers.phrases | reading_owned_phrases, state.unit_text
        ),
        measure_matches=narrowed.measure_matches,
        measure_conflict_phrases=narrowed.measure_conflict_phrases,
        unread_price_basis=narrowed.unread_price_basis,
        default_reading=_default_reading_trace(
            narrowed.ranked, narrowed.collapsed, applied=not narrowed.unread_price_basis
        ),
        eligible_shapes=narrowed.eligible,
    )
    return offer, narrowed.collapsed


def _outside_unit_text(phrases: frozenset[str], unit_text: str | None) -> frozenset[str]:
    """`phrases` not already in `unit_text`, which the unit request reports, to avoid a duplicate
    warning.
    """
    if unit_text is None:
        return phrases
    unit = f" {normalize(unit_text)} "
    return frozenset(phrase for phrase in phrases if f" {phrase} " not in unit)


async def _phase_prune_and_rank(state: ResolveState) -> RegionResult | None:
    """Judge every reading, then rank and cap the admissible ones into the bind menu, or return a
    terminal.

    The form rule runs before seating, and refusals are recorded first, so an emptied menu can
    refuse.

    A part that only excludes sources is ranked unscoped and filtered before the cap, since rules
    judge each shape against the best reading.

    Every run's swallowed reads reach the part, so no cache stores an answer missing one.
    """
    query_text = state.query_text
    # Only a part that can run again keeps the state to rewind to.
    saved = _saved(state) if _house_picks(state) else None
    first = DegradedReads()
    try:
        with recording_degraded_reads(into=first):
            result = await _prune_and_rank(state, query_text=query_text)
        seated = (
            ([], DegradedReads())
            if state.capped_shapes or saved is None
            else await _house_shapes_without_election(state, query_text=query_text)
        )
    except BaseException:
        # A pass that raises still leaves its swallowed reads to the resolution that answers.
        carry(first)
        raise
    added, derived = seated
    if not added or saved is None:
        carry(first)
        return result
    refused = result
    first_state = _saved(state)
    usage, found = state.var_usage, state.shapes_found
    _rewind(state, saved)
    state.shapes_found = [*found, *added]
    state.var_usage = usage
    second = DegradedReads()
    try:
        with recording_degraded_reads(into=second):
            result = await _prune_and_rank(state, query_text=query_text)
    except BaseException:
        carry(first, consulted=False)
        carry(derived, consulted=False)
        carry(second)
        raise
    if not state.capped_shapes:
        usage = state.var_usage
        _rewind(state, first_state)
        state.var_usage = usage
        carry(first)
        carry(derived, consulted=False)
        carry(second, consulted=False)
        return refused if refused is None else replace(refused, llm_usage=usage)
    seated_ids = {shape.shape_id for shape in state.capped_shapes}
    carry(first, consulted=False)
    carry(derived, consulted=any(shape.shape_id in seated_ids for shape in added))
    carry(second)
    return result


_UNSET = object()

_SHARED_FIELDS = frozenset(
    {
        "identity_version",
        "graph",
        "resolver",
        "admission",
        "llm",
        "binder",
        "sdmx",
        "materialise_graph",
        "materialise_sdmx",
        "rate_cache",
        "role_class_walks",
        "coverage",
        "pre_resolved",
        "request_catalogue",
        "measure_words",
        "opposite_labels",
        "posted_quantity",
        "givers_alone",
        "rcl",
        "un_leg",
        "un_pool",
        "shape_held_codes",
        "related_read",
        "related_reads",
        "alternates_presence",
        "countries_listing",
        "alternates_listing",
        "alternate_walks",
        "alternate_judges",
        "countries_listings",
        "binding_elsewhere",
        "pre_election",
        "alternate_settles_entry",
    }
)
# Fields a run may change in place. Every field must be here, in the shared set or the timings.
_COPIED_FIELDS = frozenset(
    [
        "variable",
        "entities",
        "date_request",
        "detect_query",
        "role_query",
        "bind_query",
        "entity_roles",
        "member_entities",
        "whole_entities",
        "dropped_qualifier_phrases",
        "operations",
        "open_axes",
        "query_text",
        "sources_alone",
        "settled_measure_unnamed",
        "unclaimed",
        "qualifiers",
        "pac",
        "deadline",
        "entity_surfaces",
        "entity_words",
        "party_alias_spans",
        "variable_index",
        "include_option_coverage",
        "include_observations",
        "unit_text",
        "unit_text_best_effort",
        "door",
        "pool",
        "frame",
        "scope_selection",
        "reading",
        "minted",
        "warnings",
        "departure_facts",
        "family_total_absent",
        "var_usage",
        "walked",
        "force_single_shape_path",
        "bound_unit_outcome",
        "unit_facet_filter",
        "unit_request",
        "code_unit",
        "cluster_currency",
        "bound_facet_axes",
        "unit_request_basis",
        "unit_as_declared",
        "unit_elected_selections",
        "currency_reading",
        "recall_only_place_dcids",
        "place_sets",
        "party_sets",
        "party_words_off",
        "whole_sets",
        "whole_named",
        "whole_listed",
        "whole_listed_parties",
        "whole_misdirected",
        "shape_t0",
        "shapes_found",
        "role_bearing_outranks",
        "quantity_requirement",
        "share_spans_variable",
        "denominator_reads",
        "denominator_read_failure",
        "denominator_kinds",
        "stated_form",
        "named_denominator",
        "declared_names",
        "named_measures",
        "measure_verdicts",
        "eligible_shapes",
        "ranked_shapes",
        "capped_shapes",
        "basis_siblings",
        "bind_menu_size",
        "interpretations",
        "declined",
        "query_qualifier_matches",
        "pinned_part_matches",
        "variable_spans_by_vocabulary",
        "variable_spans_in_every_system",
        "variable_matched_qualifier_phrases",
        "scope",
        "scope_names",
        "source_code",
        "code_pinned",
        "scope_removed_readings",
        "scope_settled",
        "pin_scope",
        "query_qualifier_ties",
        "query_qualifier_readings",
        "unread_price_basis",
        "default_reading",
        "admitted_ties",
        "elected_tie_phrases",
        "measure_query_matches",
        "measure_qualifier_conflict_phrases",
        "satisfied_measure_phrases",
        "applied_dropped_qualifier_phrases",
        "admitted_qualifiers",
        "menu_choices",
        "bind_result",
        "bind_decision",
        "shape_draft",
        "menu_availability",
        "elected_index",
        "bindings",
        "stray_requirements",
        "reply_drafts",
        "stray_drafts",
        "breakdown",
        "breakdown_shape",
        "measure_dropped_axes",
        "measure_elected_partition",
        "measure_family",
        "text_recognized_properties",
        "grouped_properties",
        "measure_elected_properties",
        "defaulted_properties",
        "slot_defaults",
        "query_qualifiers",
        "would_refuse",
        "headline_providers",
        "headline_phrases",
        "word_verdicts",
        "stated_word_ratings",
        "coverage_judged",
        "requirements",
        "exclusions",
        "judgement",
        "pinned_entity_dcids",
        "place",
        "places_bound",
        "unsettled_place",
        "node_admissions",
        "default_presence",
        "query_place_roles",
        "elected_place_roles",
        "alternate_place_roles",
        "unbindable_alternates",
        "status_plan",
        "open_measure_axes",
        "offer_bases",
        "direction_rivals",
        "undirected",
        "breakdown_rivals",
        "breakdown_truncated",
        "inferred_facts",
        "reelection_siblings",
        "reelection_warning",
        "alternate_plans",
        "alternate_settles",
        "read_empty",
        "replayed_index",
        "alternates_presence_failure",
        "alternates_may_answer_later",
        "unevaluated_alternates",
        "taker_stat_vars",
        "sibling_candidates",
        "mat_result",
        "quantity_refusal",
        "elected_has_data",
        "elected_coverage",
        "elected_headline",
        "elected_plan",
        "unit_coverage",
        "unit_gate_plan",
        "slots",
        "source_refs",
        "answer_facets",
        "slot_options",
        "inapplicable_slots",
        "unresolved_slots",
        "shape_model",
        "stat_vars",
        "entity_objects",
        "identity_entities",
    ]
)


def _saved(state: ResolveState) -> dict[str, object]:
    """Snapshot every field of `state` but its timings, deep-copying `_COPIED_FIELDS` so in-place
    changes can be rewound.
    """
    values = {f.name: getattr(state, f.name, _UNSET) for f in fields(state) if f.name != "timing"}
    memo = {id(value): value for name, value in values.items() if name not in _COPIED_FIELDS}
    saved: dict[str, object] = {}
    for name, value in values.items():
        if name in _COPIED_FIELDS:
            saved[name] = value if value is _UNSET else copy.deepcopy(value, memo)
        elif isinstance(value, list | dict):
            saved[name] = copy.copy(value)
        else:
            saved[name] = value
    return saved


def _rewind(state: ResolveState, saved: Mapping[str, object]) -> None:
    for name, value in saved.items():
        if value is _UNSET:
            if hasattr(state, name):
                delattr(state, name)
        else:
            setattr(state, name, value)


def _house_picks(state: ResolveState) -> dict[FiveTuple, ShapeDraft]:
    """Each recalled five-tuple a house default dataset answers, with its first shape; none unless
    the leading shape does.
    """
    index = get_index()
    house = frozenset(index.house_defaults().values())

    def five_tuple(shape: ShapeDraft) -> FiveTuple | None:
        family = shape_family(shape)
        if family is None or house.isdisjoint(shape_part_datasets(shape, index)):
            return None
        return family.five_tuple

    if not state.shapes_found or five_tuple(state.shapes_found[0]) is None:
        return {}
    picks: dict[FiveTuple, ShapeDraft] = {}
    for shape in state.shapes_found:
        if (key := five_tuple(shape)) is not None:
            picks.setdefault(key, shape)
    return picks


async def _house_shapes_without_election(
    state: ResolveState, *, query_text: str | None
) -> tuple[list[ShapeDraft], DegradedReads]:
    """The house dataset's shapes to join a part that seated no menu, and the record of their
    swallowed reads.

    Only when the leading recalled shape comes from a house default dataset, so a weak tail of
    recall cannot seat one. Lost and cut reads are carried even when nothing joins.
    """
    for pick in _house_picks(state).values():
        rows = _house_rows_without_election(state, pick, query_text=query_text)
        if not rows:
            continue
        derived, lost = await _derived_house_shapes(state, pick, rows)
        kept = [shape for shape in derived if judge_measure_and_roles(state, [shape])[0].admissible]
        _log_house_dataset_seat(
            {
                "part": state.variable_index,
                "pass": state.pool,
                "pick": pick.shape_id,
                "rows": [row.dcid for row in rows],
                "derived": [shape.shape_id for shape in derived],
                "added": [shape.shape_id for shape in kept],
                "binder": None,
                "moved": None,
            }
        )
        if kept:
            return kept, lost
        carry(lost, consulted=False)
    return [], DegradedReads()


def _house_rows_without_election(
    state: ResolveState, pick: ShapeDraft, *, query_text: str | None
) -> tuple[StatVarRow, ...]:
    vocabulary = shape_vocabulary(pick)
    read = _match_query_qualifiers(
        _part_sources(state, [pick], query_text=query_text),
        qualifiers=state.qualifiers,
        vocabularies=[vocabulary],
    )
    admitted = _admit_qualifier_matches([pick], read.matches)
    step = _HousePolicyStep(
        shapes=[pick],
        frame=state.frame,
        admitted_qualifiers=[admitted],
        availability=[],
        code_index=get_index(),
        basis_entries=state.scope_selection.entries_on("measure_basis"),
        undirected_axis=state.undirected_axis,
        named_values=frozenset().union(
            *(
                measure_values_named(text, get_measure_index())
                for text in (state.variable, *state.unclaimed)
            )
        ),
        breakdowns=[
            _asked_breakdown_properties(state, _slot_properties(pick), query_text=query_text)
        ],
    )
    scope = state.scope
    return _house_dataset_rows(
        state,
        _Seat(shape=pick, index=0, read=(tuple(admitted), (), ())),
        step,
        query_text=query_text,
        shapes=state.shapes_found,
        allowed=None if scope is None else scope.allowed,
    )


async def _prune_and_rank(
    state: ResolveState,
    *,
    query_text: str | None,
) -> RegionResult | None:
    state.scope = with_idle_exclusions(
        state.scope, [s for s in state.shapes_found if _clears_floor(s)]
    )
    _log_pool_origins(state.shapes_found)
    only_excludes = state.scope is not None and not state.scope.named
    candidates = _dataset_candidates(state.shapes_found, None if only_excludes else state.scope)
    state.scope_removed_readings = len(candidates) < len(state.shapes_found)
    excluding = state.scope if only_excludes and _excludes_some(state.scope) else None
    if not candidates and state.scope is not None and state.shapes_found:
        _record_shape_step(state)
        return state.no_data(
            "qualifier_not_bound",
            unbound_sources=_out_of_scope_records(state.shapes_found, state.scope),
            no_measure_matched=True,
        )
    # Each vocabulary (a shape's slot properties) reads the text independently, so a DAC1 label
    # never hides "ODA" from a CRS shape. A code naming part of a place's words is the place's word.
    sources = _part_sources(state, candidates, query_text=query_text)
    _write_variable_spans(state, sources)
    # Retrieval score only bounds and orders the menu. An indexed role-bearing shape is exempt from
    # the floor, since its score describes the flow's direction.
    floored = [s for s in candidates if _clears_floor(s)]
    # A role-bearing shape the floor only exempts, ranked below a subject-only one, evicts nothing.
    named_class = measure_class(state.variable)
    state.role_bearing_outranks = _role_bearing_outranks(
        [s for s in floored if named_class is None or shape_measure_class(s) in (None, named_class)]
    )
    judged = judge_measure_and_roles(state, floored)
    admissible = [i.shape for i in judged if i.admissible]
    # A ratio refused for its divisor is judged on pinned parts too, since the part may refuse on
    # it.
    judgeable = [i.shape for i in judged if i.admissible or i.ratio_base is not None]
    with timed_step(state, "shape_denominators"):
        await _read_denominators(state, judgeable)
    state.code_pinned = _pins_on_code(state, admissible)
    with timed_step(state, "shape_quantity"):
        if admissible:
            _read_stated_quantity(state, admissible)
    # A reading refused on a pinned part keeps its vocabulary's matches, which settle it if it
    # stands in.
    pinned_part_read = _match_query_qualifiers(
        sources,
        qualifiers=state.qualifiers,
        vocabularies=(shape_vocabulary(shape) for shape in judgeable),
    )
    state.pinned_part_matches = pinned_part_read.matches
    state.declared_names = tuple(declared_measures_named(state.variable))
    state.named_measures = _named_measure_nouns(state, state.declared_names)
    own = own_member_verdicts(judgeable, state.named_measures, state.denominator_reads)
    await read_held_families(
        [
            shape
            for shape in judgeable
            if shape.held_family is not None and "contradicts" in own.get(shape.shape_id, ())
        ]
    )
    state.measure_verdicts = {
        shape.shape_id: rule_four_verdicts(
            shape, state.named_measures, state.denominator_reads, own.get(shape.shape_id)
        )
        for shape in judgeable
    }
    judged = judge_pinned_parts(
        state,
        judged,
        state.pinned_part_matches,
        state.named_measures,
        verdicts=state.measure_verdicts,
    )
    state.interpretations = InterpretationSet(interpretations=tuple(judged))
    # Spans naming both a code and a price basis ("PPP") are read per shape.
    query_qualifier_readings, reading_owned_phrases = match_query_readings(
        state.variable,
        state.dropped_qualifier_phrases,
        query_text=query_text,
        places=state.entity_texts,
        providers=provider_texts(state),
    )
    state.query_qualifier_readings = query_qualifier_readings
    admitted = [i.shape for i in judged if i.admissible]
    if not admitted and state.interpretations.refusal_reason() is not None:
        return await _refuse_without_a_menu(
            state, _refused_on_pinned(judged, excluding), pinned_part_read
        )
    gapless = without_open_axis_gaps(state, admitted)
    eligible_shapes = _without_unasked_opt_in(state, gapless)
    if not eligible_shapes:
        # With no admitted candidate the part refuses on the readings that would answer in place of
        # unasked opt-in shapes.
        standing_in = _standing_in_for(judged, gapless)
        if any(i.reason is not None for i in standing_in):
            state.interpretations = InterpretationSet(interpretations=tuple(standing_in))
            return await _refuse_without_a_menu(
                state,
                _refused_on_pinned(standing_in, excluding),
                _match_query_qualifiers(
                    sources,
                    qualifiers=state.qualifiers,
                    vocabularies=(
                        shape_vocabulary(i.shape)
                        for i in standing_in
                        if i.admissible or i.pinned_failure is not None
                    ),
                ),
            )
        _record_shape_step(state)
        return state.no_data(
            "variable_not_resolved", llm_usage=state.var_usage, no_measure_matched=True
        )
    state.undirected = settle_undirected_axis(state, eligible_shapes)
    # A ratio dividing by the party on the other axis answers another question.
    if state.undirected is not None:
        bases = {id(shape): other_party_base(state, shape) for shape in eligible_shapes}
        judged = [
            replace(i, reason="role_incompatible", ratio_base=base)
            if (base := bases.get(id(i.shape))) is not None
            else i
            for i in judged
        ]
        state.interpretations = InterpretationSet(interpretations=tuple(judged))
        eligible_shapes = [shape for shape in eligible_shapes if bases[id(shape)] is None]
        if not eligible_shapes:
            return await _refuse_without_a_menu(
                state, _refused_on_pinned(judged, excluding), pinned_part_read
            )
    eligible_shapes = on_undirected_axis(state, eligible_shapes)
    # What is read for the offer is written to the part only once the menu seats one.
    with timed_step(state, "shape_rank"):
        offer, ranked_shapes = _read_offer(state, eligible_shapes, sources, reading_owned_phrases)
    refused_on_pinned = _refused_on_pinned(judged, excluding)
    top_k = settings().bind_top_k
    # Menu order is the order the status rule offers alternatives in.
    menu, siblings = _seat_menu_and_siblings(ranked_shapes, top_k)
    if excluding is not None:
        in_scope = _dataset_candidates(ranked_shapes, excluding)
        unexcluded, (menu, siblings) = menu, _seat_menu_and_siblings(in_scope, top_k)
        seated = {shape.shape_id for shape in menu}
        state.scope_removed_readings = any(shape.shape_id not in seated for shape in unexcluded)
        ranked_shapes = in_scope
        refuses = state.scope_removed_readings and not menu
        if refuses and ranked_shapes:
            # Leaves of roots larger than the menu are not offered, so they leave nothing on the
            # part.
            unseated = {shape.expansion_root for shape in ranked_shapes}
            offer, _ = _read_offer(
                state,
                [
                    shape
                    for shape in eligible_shapes
                    if not (is_expansion(shape) and shape.expansion_root in unseated)
                ],
                sources,
                reading_owned_phrases,
            )
        offer = replace(
            offer, eligible_shapes=_dataset_candidates(offer.eligible_shapes, excluding)
        )
        if refuses:
            _hold_offer(state, offer)
            _record_shape_step(state)
            return state.no_data(
                "qualifier_not_bound",
                unbound_sources=exclusion_records(state, excluding),
                llm_usage=state.var_usage,
                no_measure_matched=True,
            )
    if not menu:
        if state.interpretations.refusal_reason() is not None:
            return await _refuse_without_a_menu(state, refused_on_pinned, pinned_part_read)
        _record_shape_step(state)
        return _declined_terminal(state, llm_usage=state.var_usage)
    state.ranked_shapes = list(ranked_shapes)
    _hold_offer(state, offer)
    capped_shapes = [_shape_with_taxonomy(s) for s in menu]
    # A menu of one shape skips this: the elected shape's read settles its data.
    places = menu_read_places(state.place_sets, state.recall_only_place_dcids)
    if places and len(capped_shapes) > 1:
        with timed_step(state, "shape_availability"):
            capped_shapes = await _read_availability(state, capped_shapes, places)
    _write_menu(state, capped_shapes)
    state.basis_siblings = [_shape_with_taxonomy(s) for s in siblings]
    state.interpretations = replace(
        state.interpretations, refused_on_pinned=tuple(refused_on_pinned)
    )
    _record_shape_step(state)
    return None


def _log_pool_origins(shapes: Sequence[ShapeDraft]) -> None:
    """Log where each pooled shape came from."""
    origins: dict[str, list[str]] = {"recalled": [], "closure": [], "injected": [], "derived": []}
    for shape in shapes:
        origin = (
            "closure"
            if shape.closure
            else "injected"
            if shape.rival
            else "recalled"
            if shape.recalled
            else "derived"
        )
        origins[origin].append(shape.shape_id)
    logger.info(
        "shape pool: %d recalled, %d closure, %d injected, %d derived; closure %s; injected %s",
        len(origins["recalled"]),
        len(origins["closure"]),
        len(origins["injected"]),
        len(origins["derived"]),
        origins["closure"],
        origins["injected"],
        extra={"pool_origins": origins},
    )


def _seat_menu_and_siblings(
    shapes: Sequence[ShapeDraft], seats: int
) -> tuple[list[ShapeDraft], list[ShapeDraft]]:
    """The shapes that take the menu's seats, and the basis siblings the binder does not read.

    A basis sibling of a seated family is the same reading on another basis, so it only joins the
    house policies' pool.
    """
    if not any(shape.basis_of for shape in shapes):
        return seat_menu(shapes, seats), []
    family_of = {shape.shape_id: _family_ref(shape) for shape in shapes}
    families = {ref for ref in family_of.values() if ref is not None}
    aside = [shape for shape in shapes if shape.basis_of & families]
    seated = seat_menu([shape for shape in shapes if not shape.basis_of & families], seats)
    seated_families = {ref for shape in seated if (ref := family_of[shape.shape_id]) is not None}
    return seated, [shape for shape in aside if shape.basis_of & seated_families]


def _family_ref(shape: ShapeDraft) -> str | None:
    family = shape_family(shape)
    return family_ref(family) if family is not None else None


async def _read_availability(
    state: ResolveState, shapes: list[ShapeDraft], places: list[str]
) -> list[ShapeDraft]:
    """A failed availability read warns that D stayed unknown."""
    read, failed = await asyncio.to_thread(
        read_menu_availability,
        shapes,
        graph=state.graph,
        places=places,
        deadline=state.deadline,
    )
    if failed:
        state.warnings.append(
            Warning(
                code=AVAILABILITY_PROBE_FAILED,
                severity="warn",
                message=(
                    "the read of whether each reading has data at the named places "
                    "failed; no reading was set aside for lack of data."
                ),
            )
        )
    return read


def _clears_floor(shape: ShapeDraft) -> bool:
    return (is_role_bearing(shape) and index_carries_shape(shape)) or _meets_score_floor(shape)


def _meets_score_floor(shape: ShapeDraft) -> bool:
    """A shape with no score was not retrieved against the query, so it passes."""
    score = shape.measured_score
    if score is None:
        return True
    floor = (
        settings().un_unknown_score_threshold
        if shape.pool == "un_system"
        else settings().unknown_score_threshold
    )
    return score >= floor


def _refused_on_pinned(
    judged: Sequence[Interpretation], excluding: SourceScope | None
) -> list[Interpretation]:
    """The not-electable list, seated like the menu so one large root cannot fill it ahead of a
    scored reading.
    """
    ranked = sorted(
        (i for i in judged if i.pinned_failure is not None), key=lambda i: _rank_key(i.shape)
    )
    refused = ranked if excluding is None else _excluded_out(ranked, excluding)
    by_shape = {id(i.shape): i for i in refused}
    seated = seat_menu([i.shape for i in refused], settings().bind_top_k)
    return [by_shape[id(shape)] for shape in seated]


async def _refuse_without_a_menu(
    state: ResolveState, refused: list[Interpretation], pinned_part_read: _QueryQualifiers
) -> RegionResult | None:
    """End a part that offers nothing but refused some: bind names the nearest, or the part refuses
    here.
    """
    if (refusal := await _held_instead_refusal(state)) is not None:
        _record_shape_step(state)
        return refusal
    if refused:
        return _refused_menu(state, refused, pinned_part_read)
    _record_shape_step(state)
    return _refusal_before_bind(state, llm_usage=state.var_usage)


def _refused_menu(
    state: ResolveState, refused: list[Interpretation], pinned_part_read: _QueryQualifiers
) -> None:
    state.capped_shapes = []
    state.frame = _completed_frame(state, (), pinned_part_read)
    state.interpretations = replace(state.interpretations, refused_on_pinned=tuple(refused))
    _record_shape_step(state)


async def _held_instead_refusal(
    state: ResolveState,
    *,
    nearest: Interpretation | None = None,
    llm_usage: dict | None = None,
) -> RegionResult | None:
    """`denominator_not_available` for a ratio held only in another form, else `None`. No series is
    flagged.
    """
    held = _held_instead(state, nearest)
    if held is None:
        return None
    return replace(
        state.no_data("denominator_not_available", llm_usage=llm_usage), held_instead=held
    )


def _held_instead(
    state: ResolveState, nearest: Interpretation | None
) -> OtherPartyRatio | UnfilteredRatio | None:
    """What is held in place of the ratio asked for: the undivided measure under an unreadable
    filter, else the ratio over the other party.
    """
    judged = state.interpretations.interpretations
    refused = [
        i.shape
        for i in sorted(judged, key=lambda i: _rank_key(i.shape))
        if i.ratio_base is not None
    ]
    near = nearest.shape if nearest is not None else None
    ratio = next(
        (
            shape
            for shape in refused
            if _code_phrases(state, shape) or (near is not None and _same_quantity(near, shape))
        ),
        None,
    )
    level = near if nearest is not None and nearest.pinned_failure == "form" else ratio
    if level is not None and (unfiltered := _unfiltered_ratio(state, level)) is not None:
        return unfiltered
    return _other_party_ratio(state, ratio) if ratio is not None else None


def _code_phrases(state: ResolveState, shape: ShapeDraft) -> dict[str, str]:
    measure_axes = frozenset(axis.axis for axis in get_measure_index().axes)
    slots = shape_vocabulary(shape) - measure_axes
    return {
        match.phrase: match.code_system
        for match in for_shape(state.pinned_part_matches, shape)
        if match.code_system in slots
    }


def _undivided(state: ResolveState, quantity: ShapeDraft) -> list[ShapeDraft]:
    return [
        i.shape
        for i in state.interpretations.interpretations
        if i.pinned_failure == "form"
        and i.shape.meas_denom_dcid is None
        and is_role_bearing(i.shape)
        and _same_quantity(i.shape, quantity)
    ]


def _unfiltered_ratio(state: ResolveState, quantity: ShapeDraft) -> UnfilteredRatio | None:
    """What is held where no ratio of `quantity` carries a filter the question names, else `None`."""
    kind = next((k for form, k in _BASE_KINDS if form in state.quantity_requirement.named), None)
    if kind is None:
        return None
    index = get_index()
    ratios = [
        family
        for five_tuple, families in index.families_by_five_tuple.items()
        if (five_tuple.population_type, five_tuple.measured_property)
        == (quantity.pop_type_dcid, quantity.meas_prop_dcid)
        and five_tuple.measurement_denominator is not None
        and schema_denominator_kind(five_tuple.measurement_denominator) == kind
        for family in families
    ]
    if not ratios:
        return None
    asked = [
        state.variable,
        *(match.matched_text for coded in state.qualifiers or () for match in coded.matches),
    ]
    vocabularies = {family.properties: family.datasets for family in ratios}
    readings = read_by_vocabulary(asked, index, vocabularies=vocabularies, datasets=vocabularies)
    named: set[str] = set()
    measures: dict[str, str] = {}
    read_by_ratios: list[frozenset[str]] = []
    for family in ratios:
        matches = [m for text in readings for m in text.by_vocabulary[family.properties].matches]
        published = {
            pair
            for row in family.rows
            for pair in IndexMemberFacts(row=row).read_constraints().items()
        }
        named |= {match.phrase for match in matches}
        words = {(m.code_system, m.code_dcid): m.matched_text for m in matches}
        measures |= {
            code: words.get((prop, code), row.label)
            for prop, code in sorted(published)
            if prop in index.declarations and (row := index.code_by_dcid(code)) is not None
        }
        read_by_ratios.append(
            frozenset(m.phrase for m in matches if (m.code_system, m.code_dcid) in published)
        )
    levels = _undivided(state, quantity)
    filters: dict[str, str] = {}
    for shape in levels:
        read = _code_phrases(state, shape)
        filters |= {
            phrase: prop
            for phrase, prop in read.items()
            if not any(phrases_within({phrase}, held) for held in read_by_ratios)
        }
    if not filters:
        return None
    declared = index.declarations
    return UnfilteredRatio(
        measures=tuple(dict.fromkeys(measures.values())),
        per=kind,
        dimensions=tuple(
            dict.fromkeys(
                declared[prop].plain_name
                for phrase, prop in filters.items()
                if not phrases_within({phrase}, named)
            )
        ),
        phrases=tuple(filters),
        total_held=any(
            phrases_within(filters.keys(), _code_phrases(state, shape).keys())
            and _figures_at(state, shape, _named_sets(state, shape))
            for shape in levels
        ),
    )


_BASE_KINDS: tuple[tuple[NamedNormalisation, DenominatorKind], ...] = (
    ("per_person", "person"),
    ("per_area", "area"),
)


def _other_party_ratio(state: ResolveState, shape: ShapeDraft) -> OtherPartyRatio | None:
    """The ratio held over the total of the party the question does not name.

    A named party with no stated direction is also read on the base's side.
    """
    base_axis = ratio_base_axis(shape, get_index())
    if base_axis is None:
        return None
    named: RoleAxis = "origin" if base_axis == "destination" else "destination"
    base = stated_denominator(shape)
    read = state.denominator_reads.get(base) if base is not None else None
    sets = _named_sets(state, shape).get(named, ())
    undirected = not any(role.stated for roles in state.entity_roles.values() for role in roles)
    return OtherPartyRatio(
        base_axis=base_axis,
        per=shape_denominator_kind(shape) or (read.kind if read is not None else "unknown"),
        base_label=read.name if read is not None else None,
        ratio_held=_figures_at(state, shape, {named: sets}),
        total_held=any(
            _figures_at(state, level, {named: sets})
            for level in _undivided(state, shape)
            if named in role_names_by_axis(level)
        ),
        named_as_base_held=undirected and _figures_at(state, shape, {base_axis: sets}),
    )


def _named_sets(
    state: ResolveState, shape: ShapeDraft
) -> Mapping[EntityRoleKey, tuple[PlaceSet, ...]]:
    assignment = placed_roles(state, shape).assignment
    return {} if isinstance(assignment, str) else assignment.sets


def _figures_at(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
) -> bool:
    """A read that cannot tell counts as no figures, since the refusal states what is held."""
    if not any(sets.values()):
        return False
    slots = {slot.property_dcid: slot.axis for slot in shape.slot_keys if slot.property_dcid}
    codes: dict[str, list[str]] = {}
    for match in for_shape(state.pinned_part_matches, shape):
        if match.code_system in slots and match.code_dcid not in codes.get(match.code_system, ()):
            codes.setdefault(match.code_system, []).append(match.code_dcid)
    bindings = [
        SlotBindingDraft(
            axis=slots[prop],
            property_dcid=prop,
            kind="value" if len(values) == 1 else "set",
            value_dcids=values,
        )
        for prop, values in codes.items()
    ]
    return holds_series(state, shape, sets, bindings=bindings) is True


def _same_quantity(one: ShapeDraft, other: ShapeDraft) -> bool:
    return (one.pop_type_dcid, one.meas_prop_dcid) == (other.pop_type_dcid, other.meas_prop_dcid)


def _refusal_before_bind(state: ResolveState, *, llm_usage: dict | None = None) -> RegionResult:
    """The refusal of a part with no admissible reading and none nominated by bind.

    Only `variable_not_resolved` means no measure was found.
    """
    judged = state.interpretations.interpretations
    reason = state.interpretations.refusal_reason()
    if reason is None:
        logger.error("part %r reached a refusal with no refused reading recorded", state.variable)
        return state.no_data("variable_not_resolved", llm_usage=llm_usage)
    return state.no_data(
        reason,
        unbound_qualifiers=tuple(
            record
            for interpretation in judged
            if reason == "qualifier_not_bound" and interpretation.pinned_codes
            for record in pinned_code_records(interpretation)
        ),
        llm_usage=llm_usage,
        no_measure_matched=reason == "variable_not_resolved",
    )


def _excludes_some(scope: SourceScope | None) -> bool:
    return scope is not None and any(
        mention.polarity == "exclude" and position not in scope.idle
        for position, mention in enumerate(scope.mentions)
    )


def _excluded_out(
    interpretations: Sequence[Interpretation], scope: SourceScope
) -> list[Interpretation]:
    index = get_index()
    return [
        replace(i, shape=shape_for_part(i.shape, scope, index))
        for i in interpretations
        if _in_scope(i.shape, scope, index)
    ]


def _record_shape_step(state: ResolveState) -> None:
    state.timing["shape"] = now_ms() - state.shape_t0


def _dataset_candidates(
    shapes: Sequence[ShapeDraft], scope: ProvenanceScope | None
) -> list[ShapeDraft]:
    index = get_index()
    return [
        shape_for_part(shape, scope, index)
        for shape in shapes
        if scope is None or _in_scope(shape, scope, index)
    ]


def _without_unasked_opt_in(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[ShapeDraft]:
    """`shapes` less each one only opt-in tables publish that a part naming no source does not need.

    It stays when the question names a code no other table of the family reads, or a breakdown only
    it provides. Amount words alone name no breakdown. An excluding part applies the rule as if
    unexcluded, so excluding a table opens no opt-in one.
    """
    if state.scope is not None and state.scope.named:
        return list(shapes)
    index = get_index()

    def opt_in_only(shape: ShapeDraft) -> bool:
        return bool(shape.datasets) and all(is_opt_in(index, d) for d in shape.datasets or ())

    def unasked(shape: ShapeDraft) -> bool:
        if not opt_in_only(shape) or (family := shape_family(shape, index)) is None:
            return False
        others = default_families_of(family, index=index)
        if not others:
            return False
        fixed = {
            prop for dataset in shape.datasets or () for prop in index.datasets[dataset].invariants
        }
        offered = frozenset().union(*(other.properties for other in others))
        breakdown = shape_vocabulary(shape) - offered - fixed
        if not breakdown.isdisjoint(operation_slot_phrases(state.operations, shape)):
            return False
        return not any(
            match.code_system in breakdown
            and not _names_an_amount(match.matched_text)
            and not any(
                family_reads(other, _phrase_codes(match, index), index=index) for other in others
            )
            for match in for_shape(state.pinned_part_matches, shape)
        )

    return [shape for shape in shapes if not unasked(shape)]


def _standing_in_for(
    judged: Sequence[Interpretation], dropped: Sequence[ShapeDraft]
) -> list[Interpretation]:
    """Readings of the families that answer in place of the opt-in shapes dropped. Other families'
    refusals say nothing about the question.
    """
    index = get_index()
    standing_in = {
        (family.five_tuple, family.properties)
        for shape in dropped
        if (opt_in := shape_family(shape, index)) is not None
        for family in default_families_of(opt_in, index=index)
    }
    return [
        i
        for i in judged
        if (family := shape_family(i.shape, index)) is not None
        and (family.five_tuple, family.properties) in standing_in
    ]


def _names_an_amount(phrase: str) -> bool:
    words = [token.text.casefold() for token in word_tokens(phrase)]
    return bool(words) and all(word in AMOUNT_WORDS for word in words)


def _phrase_codes(match: QualifierMatch, index: CodeIndex) -> tuple[CodeRow, ...]:
    words = tokenize(match.matched_text)
    forms = (words,) if (less_s := singular(words)) is None else (words, less_s)
    rows = {row.dcid: row for form in forms for row in index.codes_by_tokens(form)}
    if (own := index.code_by_dcid(match.code_dcid)) is not None:
        rows.setdefault(own.dcid, own)
    return tuple(rows.values())


def _binding_elsewhere(state: ResolveState) -> list[ShapeDraft]:
    """The recalled shapes, before a named dataset narrows them, whose codes another shape's menu
    reads as bound elsewhere.

    Opt-in shapes the part cannot answer from are left out.
    """
    shapes, scope = tuple(state.shapes_found), state.scope
    pinned, operations = dict(state.pinned_part_matches), state.operations
    memo = state.binding_elsewhere
    if (
        memo is not None
        and memo.scope is scope
        and memo.pinned_part_matches == pinned
        and memo.operations == operations
        and len(memo.shapes) == len(shapes)
        and all(built is shape for built, shape in zip(memo.shapes, shapes, strict=True))
    ):
        return memo.found
    index = get_index()

    def opt_in_only(shape: ShapeDraft) -> bool:
        datasets = shape_datasets(shape, index)
        return bool(datasets) and all(is_opt_in(index, dataset) for dataset in datasets)

    if not any(opt_in_only(shape) for shape in shapes):
        found = list(shapes)
    else:
        asked = {
            shape.shape_id
            for shape in _without_unasked_opt_in(state, _dataset_candidates(shapes, None))
        }
        found = [
            shape
            for shape in shapes
            if not opt_in_only(shape)
            or (shape.shape_id in asked and (scope is None or _in_scope(shape, scope, index)))
        ]
    state.binding_elsewhere = BindingElsewhere(
        shapes=shapes,
        scope=scope,
        pinned_part_matches=pinned,
        operations=operations,
        found=found,
    )
    return found


def _in_scope(shape: ShapeDraft, scope: ProvenanceScope, index: CodeIndex) -> bool:
    """Whether a part under `scope` may answer `shape`.

    On a family a dataset that is not opt-in publishes, an opt-in publisher answers only a part
    naming a source. A table the index does not declare stays, and the scoped read excludes the
    excluded provenances.
    """
    if shape_datasets(shape, index):
        return bool(part_datasets(shape, scope, index))
    listed = shape_listed_rows(shape, index)
    if listed:
        return any(not scope.allowed.isdisjoint(row.datasets) for row in listed)
    return not scope.allowed <= index.datasets.keys()


def _declined_terminal(state: ResolveState, *, llm_usage: dict | None = None) -> RegionResult:
    """Refusal of a part left with no reading it accepts: `qualifier_not_bound` if its scope removed
    one, else `variable_not_resolved`.
    """
    scope = state.scope
    if scope is not None and state.scope_removed_readings:
        return state.no_data(
            "qualifier_not_bound",
            unbound_sources=(
                _out_of_scope_records(state.shapes_found, scope)
                if scope.named
                else exclusion_records(state, scope)
            ),
            llm_usage=llm_usage,
            no_measure_matched=True,
        )
    return state.no_data("variable_not_resolved", llm_usage=llm_usage, no_measure_matched=True)


def exclusion_records(state: ResolveState, excluding: SourceScope) -> tuple[ResolvedQualifier, ...]:
    """The sources an excluding part refuses on, marking the scope as settling the answer so the UN
    pass does not run.

    The only place that sets the mark. A refusal for codes the tables lack settles nothing.
    """
    state.scope_settled = True
    return _out_of_scope_records(state.shapes_found, excluding)


def _out_of_scope_records(
    shapes: Sequence[ShapeDraft], scope: SourceScope
) -> tuple[ResolvedQualifier, ...]:
    index = get_index()
    opt_in = dict.fromkeys(
        dataset
        for shape in shapes
        for dataset in shape_datasets(shape, index)
        if dataset in scope.allowed and is_opt_in(index, dataset)
    )
    return (*scope_records(scope), *(source_record(dataset) for dataset in opt_in))


def _bound_code_records(bindings: Sequence[SlotBindingDraft]) -> tuple[ResolvedQualifier, ...]:
    """Each bound code as an unbound record, leaving out sole options, which the request did not
    name.
    """
    index = get_index()
    unnamed = sole_option_properties(bindings)
    records: list[ResolvedQualifier] = []
    for binding in bindings:
        if binding.axis not in ("what", "how") or binding.kind not in ("value", "set"):
            continue
        if binding.property_dcid in unnamed:
            continue
        for dcid in binding.value_dcids:
            row = index.code_by_dcid(dcid)
            label = row.label if row is not None else dcid
            records.append(
                ResolvedQualifier(
                    text=label,
                    named=[GraphRef(ref=dcid, label=label)],
                    slot=None,
                    disposition="unbound",
                )
            )
    return tuple(records)


def _word_ranges(variable: str, words: AbstractSet[str]) -> list[tuple[int, int]]:
    return [
        (word.start, word.end) for word in word_tokens(variable) if word.text.casefold() in words
    ]


def _unread_words(
    variable: str, span: QualifierSpan, read: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    return [
        (span.start + word.start, span.start + word.end)
        for word in word_tokens(variable[span.start : span.end])
        if not any(
            start <= span.start + word.start and span.start + word.end <= end for start, end in read
        )
    ]


class _UnreadRun(NamedTuple):
    start: int
    end: int
    span: QualifierSpan


def _unread_qualifier_runs(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> list[_UnreadRun]:
    """Runs of code-term words the elected shape's reading leaves unread where it reads others.

    "multilateral ODA" is a DAC1 aid type, so a CRS shape leaves "multilateral" unread. Words the
    measure, the datasets' rows or, on a ratio, function words state count as read.
    """
    variable = state.variable
    stated = (
        _series_words(state.shape_draft)
        | _dataset_stated_words(state.shape_draft, get_index(), state)
        | _counted_nouns(state.shape_draft)
    )
    if _ratio_words(state.shape_draft):
        stated |= FUNCTION_WORDS
    read = [
        (span.start, span.end)
        for span in for_shape(state.variable_spans_by_vocabulary, state.shape_draft)
    ]
    found = [
        occurrence
        for qualifier in recorded
        for occurrence in all_normalized_text_ranges(qualifier.text, variable)
    ]
    unread_runs: list[_UnreadRun] = []
    for span in state.variable_spans_in_every_system:
        if not all(isinstance(row, CodeRow) for row in span.rows):
            continue
        unread = _unread_words(variable, span, read)
        if len(unread) == len(_unread_words(variable, span, ())):
            continue
        unread = [
            (start, end)
            for start, end in unread
            if not _holds_word(stated, variable[start:end].casefold())
        ]
        runs: list[tuple[int, int]] = []
        for start, end in unread:
            if runs and not variable[runs[-1][1] : start].strip():
                runs[-1] = (runs[-1][0], end)
            else:
                runs.append((start, end))
        unread_runs.extend(
            _UnreadRun(start, end, span)
            for start, end in runs
            if not any(ranges_overlap((start, end), occurrence) for occurrence in found)
        )
    return unread_runs


def _unread_qualifier_phrases(
    state: ResolveState, withheld: Sequence[ResolvedQualifier] = ()
) -> tuple[str, ...]:
    return tuple(
        state.variable[run.start : run.end]
        for run in _unread_qualifier_runs(state, (*state.query_qualifiers, *withheld))
    )


def _undeclared_qualifiers(
    variable: str,
    spans: Sequence[QualifierSpan],
    shapes: Sequence[ShapeDraft],
    own_spans: Mapping[frozenset[str], tuple[QualifierSpan, ...]],
    chosen: Sequence[tuple[int, int]] = (),
    state: ResolveState | None = None,
    *,
    named: Sequence[NamedMeasure],
) -> tuple[ResolvedQualifier, ...]:
    """Code terms no shape in `shapes` can bind, as unbound records.

    A named dataset's part counts a code only when its rows publish it. A term naming no declared
    code system restricts nothing when every member's name holds the word. A declared system's code
    must be in the rows whatever names say.
    """
    index = get_index()
    readings = [(shape, _part_codes(shape, index)) for shape in shapes]

    def held_on(
        shape: ShapeDraft, codes: Mapping[str, frozenset[str]] | None, row: CodeRow
    ) -> bool:
        if codes is None:
            return row.code_system in shape_vocabulary(shape)
        return bool(
            codes.get(row.code_system, frozenset()) & frozenset(index.descendants(row.dcid))
        )

    def read_on(
        shape: ShapeDraft, codes: Mapping[str, frozenset[str]] | None
    ) -> list[tuple[int, int]]:
        return [
            (own.start, own.end)
            for own in for_shape(own_spans, shape)
            if any(isinstance(row, CodeRow) and held_on(shape, codes, row) for row in own.rows)
        ]

    covered = [
        [
            *read_on(shape, codes),
            *chosen,
            *_word_ranges(variable, _dataset_stated_words(shape, index, state)),
            *_word_ranges(variable, _counted_nouns(shape)),
            *_measure_named_ranges(
                named, spans, shape, state.denominator_reads if state is not None else {}
            ),
        ]
        for shape, codes in readings
    ]
    measure_read: dict[int, list[tuple[int, int]]] = {}

    def measure_on(position: int, shape: ShapeDraft) -> list[tuple[int, int]]:
        if position not in measure_read:
            measure_read[position] = _measure_word_ranges(variable, shape)
        return measure_read[position]

    def held(span: QualifierSpan) -> bool:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if any(held_on(shape, codes, row) for shape, codes in readings for row in code_rows):
            return True
        for position, ((shape, _codes), ranges) in enumerate(zip(readings, covered, strict=True)):
            if not _unread_words(variable, span, ranges):
                return True
            vocabulary = shape_vocabulary(shape)
            if not any(row.code_system in vocabulary for row in code_rows) and not _unread_words(
                variable, span, [*ranges, *measure_on(position, shape)]
            ):
                return True
        return False

    undeclared: list[ResolvedQualifier] = []
    for span in spans:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if len(code_rows) < len(span.rows) or held(span):
            continue
        undeclared.append(_unavailable_record(span, code_rows))
    return tuple(undeclared)


def _measure_word_ranges(variable: str, shape: ShapeDraft) -> list[tuple[int, int]]:
    """Words of `variable` that every member's name has; empty when any member has no name."""
    if len(_member_names(shape)) < len(shape_population_arcs(shape)):
        return []
    words = _shape_measure_words(shape)
    if words is None:
        return []
    measure = _measure_reader(words)
    return [
        (word.start, word.end) for word in word_tokens(variable) if measure(word.text.casefold())
    ]


def _measure_named_ranges(
    named: Sequence[NamedMeasure],
    spans: Sequence[QualifierSpan],
    shape: ShapeDraft,
    denominators: Mapping[str, DenominatorRead],
) -> list[tuple[int, int]]:
    """Spans of `spans` inside a declared name for the shape's measure or denominator.

    Membership arcs are unavailable here, so a verdict of `some` counts. `named` includes partition
    labels and the quoted base.
    """
    if not named:
        return []
    verdicts = measure_verdicts(named, draft_evidence(shape, {}, denominators))
    held = [
        occurrence
        for name, verdict in zip(named, verdicts, strict=True)
        if verdict in ("holds", "some", "base")
        for occurrence in name.occurrences
    ]
    return [
        (span.start, span.end)
        for span in spans
        if any(start <= span.start and span.end <= end for start, end in held)
    ]


def _unbindable_qualifiers(
    variable: str,
    spans: Sequence[QualifierSpan],
    shape: ShapeDraft,
    own_spans: Mapping[frozenset[str], tuple[QualifierSpan, ...]],
    chosen: Sequence[tuple[int, int]] = (),
    *,
    named: Sequence[NamedMeasure],
    denominators: Mapping[str, DenominatorRead],
) -> tuple[ResolvedQualifier, ...]:
    """Terms naming only codes `shape` cannot bind, one of a system it declares, that its reading
    leaves partly unread.

    A term the shape reads otherwise, or inside a menu choice or measure name, yields to that.
    """
    vocabulary = shape_vocabulary(shape)
    index = get_index()
    bindable = bindable_codes(index, datasets=shape_datasets(shape, index))
    read = [
        *((own.start, own.end) for own in for_shape(own_spans, shape)),
        *chosen,
        *_measure_named_ranges(named, spans, shape, denominators),
    ]
    unbindable: list[ResolvedQualifier] = []
    for span in spans:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if (
            not code_rows
            or len(code_rows) < len(span.rows)
            or any(row.dcid in bindable for row in code_rows)
            or not any(row.code_system in vocabulary for row in code_rows)
            or not _unread_words(variable, span, read)
        ):
            continue
        unbindable.append(_unavailable_record(span, code_rows))
    return tuple(unbindable)


def _rival_held_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """Terms the elected shape leaves unread that a rival family of its five-tuple records, with the
    datasets holding them.

    A scope, tie or recall can elect the family that drops the word, and the answer would report its
    total. The check runs on the index alone, whatever recall pooled.
    """
    index = get_index()
    shape = state.shape_draft
    own = shape_family(shape, index)
    if own is None:
        return ()
    role_bearing = is_role_bearing(shape)
    rivals = [
        family
        for family in five_tuple_families(shape_five_tuple(shape), index)
        if family is not own and _bears_roles(family) == role_bearing
    ]
    if not rivals:
        return ()
    variable = state.variable
    stated = (
        _series_words(shape)
        | _dataset_stated_words(shape, index, state)
        | _noted_words_read(shape, index, state)
    )
    if _ratio_words(shape):
        stated |= FUNCTION_WORDS
    read = [
        *(
            (own_span.start, own_span.end)
            for own_span in for_shape(state.variable_spans_by_vocabulary, shape)
        ),
        *_chosen_ranges(state),
        *_word_ranges(variable, stated),
    ]
    records: list[ResolvedQualifier] = []
    for span in state.variable_spans_in_every_system:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if not code_rows or len(code_rows) < len(span.rows):
            continue
        if _names_an_amount(span.matched_text) or not _unread_words(variable, span, read):
            continue
        if family_reads(own, code_rows, index=index):
            continue
        holders = [family for family in rivals if family_reads(family, code_rows, index=index)]
        if holders:
            records.append(
                _unavailable_record(span, code_rows, held_by=_serving_datasets(holders, index))
            )
    return tuple(records)


def _bears_roles(family: IndexFamily) -> bool:
    return any(
        role != "observationAbout" for row in family.rows for role in row.observation_properties
    )


def _serving_datasets(families: Sequence[IndexFamily], index: CodeIndex) -> list[GraphRef]:
    """The declared datasets an unscoped question answers `families` from, each once."""
    served: dict[str, GraphRef] = {}
    for family in families:
        declared = sorted(
            (index.datasets[dataset] for dataset in family.datasets if dataset in index.datasets),
            key=lambda dataset: dataset.rank,
        )
        for provenance in eligible_among(index, [dataset.id for dataset in declared], scope=None):
            served.setdefault(
                provenance, GraphRef(ref=provenance, label=index.datasets[provenance].label)
            )
    return list(served.values())


def _unavailable_qualifiers(state: ResolveState) -> list[ResolvedQualifier]:
    """The code terms the part refuses on, with the elected shape as near match.

    A part naming a source refuses in every coverage mode. One naming none refuses only under
    `SearchSettings.qualifier_coverage="refuse"`.
    """
    if not _names_source(state):
        if settings().qualifier_coverage != "refuse":
            return []
        return sorted(_inapplicable_terms(state), key=lambda record: record.start or 0)
    records = _inapplicable_terms(state)
    recorded = {(record.start, record.end) for record in records}
    records += [
        record
        for record in _undeclared_qualifiers(
            state.variable,
            state.variable_spans_in_every_system,
            [state.shape_draft],
            state.variable_spans_by_vocabulary,
            _chosen_ranges(state),
            state=state,
            named=state.declared_names,
        )
        if (record.start, record.end) not in recorded
    ]
    return sorted(records, key=lambda record: record.start or 0)


def _inapplicable_terms(state: ResolveState) -> list[ResolvedQualifier]:
    """Terms a rival family records, then terms naming only unbindable codes."""
    records = list(_rival_held_qualifiers(state))
    recorded = {(record.start, record.end) for record in records}
    records += [
        record
        for record in _unbindable_qualifiers(
            state.variable,
            state.variable_spans_in_every_system,
            state.shape_draft,
            state.variable_spans_by_vocabulary,
            _chosen_ranges(state),
            named=state.declared_names,
            denominators=state.denominator_reads,
        )
        if (record.start, record.end) not in recorded
    ]
    return records


def _unelected_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """Terms no offered shape matches, on a source-naming part whose bind elected no shape; with no
    bindings, the term is the reason.
    """
    if not _names_source(state):
        return ()
    return _undeclared_qualifiers(
        state.variable,
        state.variable_spans_in_every_system,
        state.capped_shapes,
        state.variable_spans_by_vocabulary,
        state=state,
        named=state.declared_names,
    )


def _names_source(state: ResolveState) -> bool:
    return state.scope is not None and state.scope.named


def _withheld_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """In log mode on a part naming no source, the terms to depart as not applied rather than
    refuse.
    """
    if _names_source(state) or settings().qualifier_coverage == "refuse":
        return ()
    return tuple(_inapplicable_terms(state))


def _unavailable_record(
    span: QualifierSpan, code_rows: Sequence[CodeRow], *, held_by: Sequence[GraphRef] = ()
) -> ResolvedQualifier:
    return ResolvedQualifier(
        text=span.matched_text,
        named=[GraphRef(ref=row.dcid, label=row.label) for row in code_rows],
        slot=None,
        disposition="unbound",
        start=span.start,
        end=span.end,
        evidence="unavailable",
        held_by=list(held_by),
    )


def _unheld_bound_codes(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft
) -> tuple[ResolvedQualifier, ...]:
    """Bound codes another publisher of the family has and the answering datasets do not.

    The query text's codes are forced into the bindings after the model's, so one outside the scope
    can match no row.
    """
    index = get_index()
    codes = _part_codes(shape, index)
    family = _part_codes(replace(shape, datasets=shape_datasets(shape, index)), index)
    if codes is None or family is None:
        return ()
    unheld: list[ResolvedQualifier] = []
    for binding in bindings:
        if binding.axis not in ("what", "how") or binding.property_dcid is None:
            continue
        held = codes.get(binding.property_dcid, frozenset())
        elsewhere = family.get(binding.property_dcid, frozenset())
        for dcid in binding.value_dcids if binding.kind in ("value", "set") else ():
            reads = frozenset(index.descendants(dcid))
            if held & reads or not elsewhere & reads:
                continue
            row = index.code_by_dcid(dcid)
            label = row.label if row is not None else dcid
            unheld.append(
                ResolvedQualifier(
                    text=label,
                    named=[GraphRef(ref=dcid, label=label)],
                    slot=None,
                    disposition="unbound",
                )
            )
    return tuple(unheld)


def _default_reading_trace(
    before: Sequence[ShapeDraft], after: Sequence[ShapeDraft], *, applied: bool
) -> TraceDefaultReading:
    kept = {sv for shape in after for sv in shape.sv_arc_facts or {}}
    removed = {
        sv
        for shape in before
        if not index_carries_shape(shape)
        for sv in shape.sv_arc_facts or {}
        if sv not in kept
    }
    return TraceDefaultReading(applied=applied, removed_stat_vars=sorted(removed))


def _default_reading(
    state: ResolveState,
    free_matches: Sequence[QualifierMatch],
    eligible_shapes: Sequence[ShapeDraft],
) -> DefaultReading:
    """The price-basis order and requested years the default-reading collapse applies."""
    named = [match.code_dcid for match in free_matches]
    named += [
        readings.measure.code_dcid
        for readings in state.query_qualifier_readings
        if any(reading_for_shape(readings, s) is readings.measure for s in eligible_shapes)
    ]
    request = state.date_request
    window = None if request is None else ("latest" if request.latest else request.judged.window)
    return DefaultReading(order=price_basis_order(get_measure_index(), named), window=window)


def _filter_admitted_matches(
    matches: tuple[QualifierMatch, ...], declared: set[str] | frozenset[str]
) -> tuple[QualifierMatch, ...]:
    return tuple(m for m in matches if m.code_system in declared)


def _measure_query_matches(
    matches: tuple[QualifierMatch, ...], axes: Sequence[MeasureAxis]
) -> tuple[tuple[QualifierMatch, ...], frozenset[str]]:
    """One query-named value per declared measure axis; conflicting values refuse the axis."""
    declared_axes = {axis.axis for axis in axes}
    by_axis: dict[str, list[QualifierMatch]] = defaultdict(list)
    for match in matches:
        if match.code_system in declared_axes:
            by_axis[match.code_system].append(match)
    named: list[QualifierMatch] = []
    refused_phrases: set[str] = set()
    for axis_matches in by_axis.values():
        if len({m.code_dcid for m in axis_matches}) == 1:
            named.append(axis_matches[0])
        else:
            refused_phrases.update(normalize(m.matched_text) for m in axis_matches)
    return tuple(named), frozenset(refused_phrases)


@dataclass(frozen=True, slots=True)
class _SourceReadings:
    """Each text source read in every code system and in each vocabulary. The first `owned` are the
    region path's.
    """

    texts: tuple[TextReading, ...]
    owned: int

    @property
    def variable(self) -> TextReading:
        return self.texts[0]


def _read_sources(
    variable: str,
    dropped_qualifier_phrases: Sequence[str] = (),
    *,
    query_text: str | None = None,
    places: Iterable[str] = (),
    providers: Collection[str] = (),
    posted: Collection[str] = (),
    vocabularies: Iterable[frozenset[str]],
    datasets: Mapping[frozenset[str], Collection[str]] | None = None,
) -> _SourceReadings:
    """Read each text source separately, so no match spans sources. The query's reading leaves out
    codes lying in place names, providers or posted purposes.
    """
    texts = [variable, *([query_text] if query_text else []), *dropped_qualifier_phrases]
    read = read_by_vocabulary(
        texts,
        get_index(),
        get_measure_index(),
        vocabularies=vocabularies,
        datasets=datasets,
    )
    if query_text:
        spans = (
            *place_spans(query_text, places, providers=providers),
            *(PlaceSpan(*run, whole=True) for run in names_read(query_text, posted)),
        )
        read = (read[0], outside_places(read[1], spans), *read[2:])
    return _SourceReadings(texts=read, owned=1 + bool(query_text))


def _part_sources(
    state: ResolveState, shapes: Iterable[ShapeDraft], *, query_text: str | None
) -> _SourceReadings:
    scopes = vocabulary_datasets(shapes)
    return _read_sources(
        state.variable,
        state.dropped_qualifier_phrases,
        query_text=query_text,
        places=state.entity_texts,
        providers=provider_texts(state),
        posted=[match.code_dcid for q in state.qualifiers or () if (match := q.posted)],
        vocabularies=scopes,
        datasets=scopes,
    )


def _write_variable_spans(state: ResolveState, sources: _SourceReadings) -> None:
    state.variable_spans_in_every_system = sources.variable.everywhere.spans
    state.variable_spans_by_vocabulary = {
        vocabulary: reading.spans for vocabulary, reading in sources.variable.by_vocabulary.items()
    }


def _in_vocabulary(code_system: str, vocabulary: frozenset[str]) -> bool:
    """A measure value belongs to every vocabulary."""
    return code_system in vocabulary or code_system not in get_index().declarations


@dataclass(frozen=True, slots=True)
class _QueryQualifiers:
    """The query's matches and ties, one list per vocabulary, and the phrases this region path owns."""

    matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    ties: dict[frozenset[str], tuple[QualifierTie, ...]]
    phrases: frozenset[str]


def _sidecar_ties(qualifiers: Sequence[CodedQualifier]) -> list[QualifierTie]:
    ties: list[QualifierTie] = []
    for coded in qualifiers:
        for span in coded.spans:
            if len(span.rows) < 2 or not all(isinstance(row, CodeRow) for row in span.rows):
                continue
            candidate_norm = normalize(span.matched_text)
            ties.append(
                QualifierTie(
                    matched_text=span.matched_text,
                    rows=tuple(
                        QualifierMatch(
                            code_system=row_system(row),
                            code_dcid=row.dcid,
                            label=row.label,
                            source=match_source(row, candidate_norm),
                            matched_text=span.matched_text,
                        )
                        for row in span.rows
                    ),
                )
            )
    return ties


def _codes_reader(
    state: ResolveState, query: _QueryQualifiers
) -> Callable[[ShapeDraft], frozenset[str]]:
    read: dict[int, frozenset[str]] = {}

    def codes_read(shape: ShapeDraft) -> frozenset[str]:
        if id(shape) not in read:
            read[id(shape)] = query_phrases_read(
                state.held_codes_of(shape),
                for_shape(query.matches, shape),
                for_shape(query.ties, shape),
            )
        return read[id(shape)]

    return codes_read


def _noted_reader(state: ResolveState) -> Callable[[ShapeDraft], frozenset[str]]:
    index = get_index()
    noted: dict[int, frozenset[str]] = {}

    def noted_read(shape: ShapeDraft) -> frozenset[str]:
        if id(shape) not in noted:
            noted[id(shape)] = frozenset(
                word.word for word in dataset_noted_words(shape, index, state)
            )
        return noted[id(shape)]

    return noted_read


def _phrases_reader(
    codes_read: Callable[[ShapeDraft], frozenset[str]],
    noted_read: Callable[[ShapeDraft], frozenset[str]],
) -> Callable[[ShapeDraft], frozenset[str]]:
    """Code phrases each shape reads, plus noted words only where it reads any, so a noted word only
    qualifies a reading.
    """

    def phrases_read(shape: ShapeDraft) -> frozenset[str]:
        codes = codes_read(shape)
        return codes | noted_read(shape) if codes else codes

    return phrases_read


def _stated_words_reader(state: ResolveState) -> Callable[[ShapeDraft], frozenset[str]]:
    index = get_index()
    stated: dict[int, frozenset[str]] = {}

    def stated_words(shape: ShapeDraft) -> frozenset[str]:
        if id(shape) not in stated:
            stated[id(shape)] = _dataset_stated_words(shape, index, state)
        return stated[id(shape)]

    return stated_words


def _unlocated(match: QualifierMatch) -> QualifierMatch:
    return replace(match, start=None, end=None)


def _match_query_qualifiers(
    sources: _SourceReadings,
    *,
    qualifiers: Sequence[CodedQualifier] | None = None,
    vocabularies: Iterable[frozenset[str]],
) -> _QueryQualifiers:
    """Raw matches and ties per vocabulary, before shape admission, and the phrases this path owns.

    Dropped phrases are not owned, since the raw-text path already owns their warnings.
    """
    sidecar_matches = [match for coded in qualifiers or () for match in coded.matches]
    posted = {(m.code_system, m.code_dcid): m for m in sidecar_matches if m.posted}
    sidecar_ties = _sidecar_ties(qualifiers or ())
    phrases = {normalize(match.matched_text) for match in sidecar_matches}
    phrases |= {normalize(tie.matched_text) for tie in sidecar_ties}
    matches: dict[frozenset[str], tuple[QualifierMatch, ...]] = {}
    ties: dict[frozenset[str], tuple[QualifierTie, ...]] = {}
    for vocabulary in dict.fromkeys(vocabularies):
        readings = [text.by_vocabulary[vocabulary] for text in sources.texts]
        for reading in readings[: sources.owned]:
            phrases.update(normalize(match.matched_text) for match in reading.matches)
            phrases.update(normalize(tie.matched_text) for tie in reading.ties)

        # Only the variable's matches keep their offsets.
        read_matches = readings[0].matches + tuple(
            _unlocated(match) for reading in readings[1:] for match in reading.matches
        )
        read_matches = tuple(
            replace(match, posted=True, shown=by_number.shown, compared=by_number.compared)
            if (by_number := posted.get((match.code_system, match.code_dcid)))
            else match
            for match in read_matches
        )
        seen_codes = {(m.code_system, m.code_dcid) for m in read_matches}
        joined_matches: list[QualifierMatch] = []
        for match in sidecar_matches:
            key = (match.code_system, match.code_dcid)
            if key in seen_codes or not _in_vocabulary(match.code_system, vocabulary):
                continue
            seen_codes.add(key)
            joined_matches.append(match)
        matches[vocabulary] = read_matches + tuple(joined_matches)

        read_ties = readings[0].ties + tuple(
            replace(tie, rows=tuple(_unlocated(row) for row in tie.rows))
            for reading in readings[1:]
            for tie in reading.ties
        )
        seen_row_sets = {
            frozenset((row.code_system, row.code_dcid) for row in tie.rows) for tie in read_ties
        }
        joined_ties: list[QualifierTie] = []
        for tie in sidecar_ties:
            rows = tuple(row for row in tie.rows if _in_vocabulary(row.code_system, vocabulary))
            key = frozenset((row.code_system, row.code_dcid) for row in rows)
            if not rows or key in seen_row_sets:
                continue
            seen_row_sets.add(key)
            joined_ties.append(QualifierTie(matched_text=tie.matched_text, rows=rows))
        ties[vocabulary] = read_ties + tuple(joined_ties)
    return _QueryQualifiers(matches=matches, ties=ties, phrases=frozenset(phrases))


def _admit_qualifier_matches(
    shapes: list[ShapeDraft],
    matches: Mapping[frozenset[str], tuple[QualifierMatch, ...]],
    also: tuple[QualifierMatch, ...] = (),
) -> tuple[QualifierMatch, ...]:
    """Each shape's matches on the properties it declares, merged in shape order; election vetting
    narrows them.
    """
    return merge_lists(
        _filter_admitted_matches((*for_shape(matches, shape), *also), shape_vocabulary(shape))
        for shape in shapes
    )


class _ShapeTies(NamedTuple):
    """A shape's ties: rows promoted to matches, ties for bind, and ties whose codes its family
    lacks.
    """

    promoted: tuple[QualifierMatch, ...]
    admitted: tuple[QualifierTie, ...]
    unheld: tuple[QualifierTie, ...]


def _admit_qualifier_ties(
    shapes: list[ShapeDraft],
    ties: Mapping[frozenset[str], tuple[QualifierTie, ...]],
    *,
    holds: Callable[[ShapeDraft], Callable[[QualifierMatch], bool]],
) -> _ShapeTies:
    """Narrow each shape's ties to codes it declares and its family contains.

    Nested rows are one reading, answered by the broadest without narrowing the phrase. An identical
    tie is asked once, else the model may answer each copy differently.
    """
    promoted: list[list[QualifierMatch]] = []
    admitted: list[list[QualifierTie]] = []
    unheld: list[list[QualifierTie]] = []
    for shape in shapes:
        declared = shape_vocabulary(shape)
        holds_code = holds(shape)
        promoted.append([])
        admitted.append([])
        unheld.append([])
        for tie in for_shape(ties, shape):
            in_vocabulary = tuple(row for row in tie.rows if row.code_system in declared)
            narrowed = tuple(row for row in in_vocabulary if holds_code(row))
            if not narrowed:
                if in_vocabulary:
                    unheld[-1].append(
                        QualifierTie(matched_text=tie.matched_text, rows=in_vocabulary)
                    )
                continue
            if (broadest := _broadest_row(narrowed)) is not None:
                promoted[-1].append(broadest)
                continue
            admitted[-1].append(QualifierTie(matched_text=tie.matched_text, rows=narrowed))
    return _ShapeTies(merge_lists(promoted), _each_once(admitted), _each_once(unheld))


def _broadest_row(rows: Sequence[QualifierMatch]) -> QualifierMatch | None:
    index = get_index()
    for row in rows:
        under = set(index.descendants(row.code_dcid))
        if all(other.code_dcid in under for other in rows):
            return row
    return None


def _each_once(lists: list[list[QualifierTie]]) -> tuple[QualifierTie, ...]:
    once: dict[tuple[str, tuple[tuple[str, str], ...]], QualifierTie] = {}
    for tie in (tie for ties in lists for tie in ties):
        key = (tie.phrase, tuple((row.code_system, row.code_dcid) for row in tie.rows))
        once.setdefault(key, tie)
    return tuple(once.values())


def _shape_qualifiers(
    state: ResolveState, shape: ShapeDraft, *, query: _QueryQualifiers | None = None
) -> tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...], tuple[QualifierTie, ...]]:
    """`shape`'s admitted matches, its ties with two or more rows, and its unheld ties."""
    reading_codes = tuple(
        readings.code
        for readings in state.query_qualifier_readings
        if reading_for_shape(readings, shape) is readings.code
    )
    matches = _admit_qualifier_matches(
        [shape],
        state.query_qualifier_matches if query is None else query.matches,
        also=reading_codes,
    )
    ties = _admit_qualifier_ties(
        [shape],
        state.query_qualifier_ties if query is None else query.ties,
        holds=state.held_codes_of,
    )
    return matches + ties.promoted, ties.admitted, ties.unheld


def _admit_qualifier_matches_against_elected_shape(
    matches: tuple[QualifierMatch, ...], shape_draft: ShapeDraft
) -> tuple[QualifierMatch, ...]:
    return _filter_admitted_matches(matches, shape_vocabulary(shape_draft))


class _Operation(NamedTuple):
    operation: Literal["union", "refinement"]
    selected: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Combination:
    """How one variable's admitted matches combine, per code system. An unresolved or wholly
    excluded system has no values.
    """

    values: dict[str, tuple[str, ...]]
    operations: dict[tuple[int, int], _Operation]
    unsupported: tuple[tuple[GoverningConnective, bool], ...]


def _offsets(match: QualifierMatch) -> tuple[int, int] | None:
    if match.start is None or match.end is None:
        return None
    return match.start, match.end


def _nests_under(codes: Iterable[str], broader: Sequence[str], index: CodeIndex) -> bool:
    return all(any(code in index.descendants(b) for b in broader) for code in codes)


def _combine_matches(
    variable: str, matches: Sequence[QualifierMatch], index: CodeIndex
) -> _Combination:
    """Combine each code system's matches by the connective between them.

    A union drops codes nested under others; other joins refine to the narrower code if one nests
    under the other, else the system is not forced. Posted codes form one union. An exclusion drops
    its matches, and a system left empty keeps the model's binding.
    """
    governing = governing_connectives(variable, matches)
    excluded = {connective.governed for connective in governing if connective.kind == "exclusion"}
    by_system: dict[str, list[QualifierMatch]] = defaultdict(list)
    for match in matches:
        by_system[match.code_system].append(match)

    values: dict[str, tuple[str, ...]] = {}
    operations: dict[tuple[int, int], _Operation] = {}
    compared: set[tuple[int, int]] = set()
    for code_system, system_matches in by_system.items():
        located = sorted(
            (m for m in system_matches if _offsets(m) is not None), key=lambda m: m.start or 0
        )
        kinds = joins(variable, located, governing)
        unions: list[list[QualifierMatch]] = []
        for position, match in enumerate(located):
            kind = kinds[position - 1] if position else None
            if kind == "exclusion" or _offsets(match) in excluded:
                continue
            if kind == "union" and unions:
                unions[-1].append(match)
                continue
            if kind == "comparison" and unions:
                previous = unions[-1][-1]
                if not (
                    _nests_under([match.code_dcid], [previous.code_dcid], index)
                    or _nests_under([previous.code_dcid], [match.code_dcid], index)
                ):
                    compared.update(span for m in (previous, match) if (span := _offsets(m)))
            unions.append([match])
        # Query-text and dropped-phrase matches union, unless they copy a code the variable names.
        named = {m.code_dcid for m in located}
        others = [m for m in system_matches if _offsets(m) is None and m.code_dcid not in named]
        left_out = named.difference(m.code_dcid for union in unions for m in union)
        listed = [
            m for m in system_matches if m.posted and not m.compared and m.code_dcid not in left_out
        ]
        # The words may already join the posted codes to others.
        joined = not listed or any(all(m in union for m in listed) for union in unions)
        if not joined:
            unions = [union for union in unions if not all(m in listed for m in union)]
        unions += [[m] for m in others if m not in listed]
        if not joined:
            unions.append(listed)

        combined: tuple[str, ...] = ()
        refined: list[str] = []
        for union in unions:
            asked = tuple(dict.fromkeys(m.code_dcid for m in union))
            codes = tuple(
                code
                for code in asked
                if not any(other != code and code in index.descendants(other) for other in asked)
            )
            if len(asked) > 1:
                for m in union:
                    if (span := _offsets(m)) is not None:
                        operations[span] = _Operation("union", asked)
            if not combined:
                combined = codes
            elif _nests_under(codes, combined, index):
                refined += (*combined, *codes)
                combined = codes
            elif _nests_under(combined, codes, index):
                refined += (*combined, *codes)
            elif union is listed and not any(m.compared for m in system_matches):
                combined = tuple(dict.fromkeys((*combined, *codes)))
            else:
                break
        else:
            if combined:
                values[code_system] = combined
            selected = tuple(dict.fromkeys(refined))
            if len(selected) > 1:
                for m in system_matches:
                    if (span := _offsets(m)) is not None and m.code_dcid in selected:
                        operations.setdefault(span, _Operation("refinement", selected))

    unsupported = tuple(
        (connective, connective.kind == "comparison" and connective.governed in compared)
        for connective in governing
    )
    return _Combination(values=values, operations=operations, unsupported=unsupported)


def _force_qualifier_bindings(
    bindings: list[SlotBindingDraft],
    matches: tuple[QualifierMatch, ...],
    shape_draft: ShapeDraft,
    *,
    variable: str,
    chosen: tuple[QualifierMatch, ...] = (),
) -> tuple[list[SlotBindingDraft], frozenset[str]]:
    """Replace each admitted property's binding with the codes its matches and menu choices combine
    into.

    Unresolved matches keep the model's binding. A model code no menu offered drops from a property
    the choices bind.
    """
    axis_by_property = {
        slot.property_dcid: slot.axis for slot in shape_draft.slot_keys if slot.property_dcid
    }
    combination = _combine_matches(variable, (*matches, *chosen), get_index())
    forced = {
        code_system: SlotBindingDraft(
            axis=axis_by_property[code_system],
            property_dcid=code_system,
            kind="value" if len(codes) == 1 else "set",
            value_dcids=list(codes),
        )
        for code_system, codes in combination.values.items()
        if code_system in axis_by_property
    }
    if not forced:
        return bindings, frozenset()
    kept = [b for b in bindings if b.property_dcid not in forced]
    return kept + list(forced.values()), frozenset(forced)


def _log_admitted_qualifiers(matches: tuple[QualifierMatch, ...]) -> None:
    """Keep raw `matched_text` in traces, outside prompts."""
    for match in matches:
        logger.info(
            "qualifier_match admitted code_system=%s code_dcid=%s source=%s matched_text=%r",
            match.code_system,
            match.code_dcid,
            match.source,
            match.matched_text,
        )


def _admitted_qualifier_phrases(
    matches: tuple[QualifierMatch, ...], qualifiers: Sequence[CodedQualifier] | None = None
) -> frozenset[str]:
    """Casefolded admitted phrases for exact comparison, since substring matching could hide a
    warning for a broader dropped phrase.
    """
    read = {(match.code_system, match.code_dcid) for match in matches}
    alone = {
        (match.code_system, match.code_dcid)
        for match in matches
        if concept_grouping(match.code_system, match.matched_text) is None
    }
    coded = {
        normalize(qualifier.phrase)
        for qualifier in qualifiers or ()
        if (posted := qualifier.posted)
        and (posted.code_system, posted.code_dcid) in (read if posted.shown else alone)
    }
    return frozenset(normalize(match.matched_text) for match in matches) | coded


def _qualifier_disposition(
    rows: Sequence[tuple[str, str]],
    bound_values: Mapping[str, Sequence[str]],
    index: CodeIndex,
    union: Sequence[str] = (),
) -> tuple[Literal["bound", "unbound"], str | None]:
    """Bound when a final value identifies the code or a descendant, or is an ancestor of a code in
    `union`.

    Any other ancestor leaves the code unbound.
    """
    for code_system, code_dcid in rows:
        bound = set(bound_values.get(code_system, ()))
        if bound & set(index.descendants(code_dcid)):
            return "bound", code_system
        if code_dcid in union and any(
            code_dcid in index.descendants(value) for value in bound & set(union)
        ):
            return "bound", code_system
    return "unbound", None


def _names_carried_per_head_rate(
    phrase: str, shape: ShapeDraft, kinds: Mapping[str, DenominatorKind]
) -> bool:
    """Whether `phrase` is a per-person base `shape`'s denominator includes, which no constraint
    slot has.
    """
    return (
        PER_HEAD_RATE_BASE_RE.fullmatch(phrase.strip()) is not None
        and normalisation_class(shape, kinds=kinds) == "per_person"
    )


def _names_answering_dataset(phrase: str, state: ResolveState, index: CodeIndex) -> bool:
    """Whether the answering dataset's label, stated or noted words contain every word of `phrase`,
    so election applied it by choosing the table.
    """
    words = _casefolded_words(phrase)
    label_words = _answering_dataset_label_words(state, index)
    if not words or label_words is None:
        return False
    stated = _dataset_stated_words(state.shape_draft, index, state)
    return words <= label_words | stated | _noted_words_read(state.shape_draft, index, state)


def _casefolded_words(text: str) -> frozenset[str]:
    return frozenset(word.text.casefold() for word in word_tokens(text))


def _answering_dataset_label_words(
    state: ResolveState, index: CodeIndex, shape: ShapeDraft | None = None
) -> frozenset[str] | None:
    """Casefolded words in every answering dataset's declared label, or `None` when the index
    declares none.
    """
    labels = [dataset.label for dataset in _answering_datasets(shape or state.shape_draft, index)]
    if not labels:
        return None
    return frozenset.intersection(*(_casefolded_words(label) for label in labels))


def _answering_datasets(shape: ShapeDraft, index: CodeIndex) -> list[DatasetDeclaration]:
    settled = shape.named_dataset
    datasets = (settled,) if settled is not None else shape.datasets or ()
    return [index.datasets[dataset] for dataset in datasets if dataset in index.datasets]


def _dataset_stated_words(
    shape: ShapeDraft, index: CodeIndex, state: ResolveState | None
) -> frozenset[str]:
    """Words of the part that every dataset of `shape` states of the rows it reads.

    "bilateral" holds for a CRS row, but for DAC2a only with countries as destination, since its
    multilateral flows are core contributions. A negated word, or one not modifying the measure, is
    not stated. With no `state`, as on resubmit, none are.
    """
    if state is None:
        return frozenset()
    where_holds: dict[tuple[tuple[str, str], ...], bool] = {}

    def holds(stated: StatedWord) -> bool:
        if stated.measured_property != shape.meas_prop_dcid:
            return False
        if not part_states(state, stated.word):
            return False
        if not stated.where:
            return True
        key = tuple(sorted(stated.where.items()))
        if key not in where_holds:
            where_holds[key] = parties_of_kind(state, shape, stated.where)
        return where_holds[key]

    declared = [
        frozenset(stated.word for stated in dataset.stated_words if holds(stated))
        for dataset in declared_datasets(shape, index)
    ]
    stated = frozenset.intersection(*declared) if declared else frozenset()
    return stated | {named.word for named in held_party_words(state, shape)}


def dataset_noted_words(
    shape: ShapeDraft, index: CodeIndex, state: ResolveState
) -> tuple[NotedWord, ...]:
    """Noted words the part states that every dataset of `shape` declares. Recall reads none, so
    they draw no table into its pool.
    """
    datasets = declared_datasets(shape, index)
    if not datasets:
        return ()
    common = frozenset.intersection(
        *(frozenset(noted.word for noted in dataset.noted_words) for dataset in datasets)
    )
    return tuple(
        noted
        for dataset in datasets
        for noted in dataset.noted_words
        if noted.word in common and part_states(state, noted.word)
    )


def question_noted_words(state: ResolveState) -> tuple[str, ...]:
    """Each declared noted word the part states, once, in the index's dataset order."""
    return tuple(
        dict.fromkeys(
            noted.word
            for dataset in get_index().datasets.values()
            for noted in dataset.noted_words
            if part_states(state, noted.word)
        )
    )


def _noted_words_read(shape: ShapeDraft, index: CodeIndex, state: ResolveState) -> frozenset[str]:
    """Words some dataset of `shape` notes that the part states.

    Any declared dataset may serve the shape and state its note, so one dataset noting the word is
    enough.
    """
    return frozenset(
        part
        for dataset in declared_datasets(shape, index)
        for noted in dataset.noted_words
        if part_states(state, noted.word)
        for part in noted.word.split(" ")
    )


def with_party_reading(
    state: ResolveState,
    shapes: Sequence[ShapeDraft],
    phrases_read: Callable[[ShapeDraft], AbstractSet[str]],
) -> list[ShapeDraft]:
    """On a part with a party word, the shapes that bind the party and read every phrase the others
    read.

    Raises `PartyReadingWithdrawn` when none binds it, or another shape reads more, including the
    word as a separate value.
    """
    if not state.party_sets:
        return list(shapes)
    index = get_index()
    words = {
        id(shape): frozenset(named.word for named in held_party_words(state, shape))
        for shape in shapes
    }

    def keeps_the_reading(binder: ShapeDraft) -> bool:
        read = phrases_read(binder) | words[id(binder)]
        return all(
            phrases_within(phrases_read(other), read)
            and not any(
                phrases_within({word}, phrases_read(other))
                or _holds_value_labelled(other, word, index)
                for word in words[id(binder)] - words[id(other)]
            )
            for other in shapes
            if other is not binder
        )

    kept = [shape for shape in shapes if words[id(shape)] and keeps_the_reading(shape)]
    if not kept:
        raise PartyReadingWithdrawn
    return kept


def _holds_value_labelled(shape: ShapeDraft, word: str, index: CodeIndex) -> bool:
    """A value the code index knows is read through its code, so it does not count here."""
    labels = shape.value_labels or {}
    return any(
        index.code_by_dcid(value) is None and word in _casefolded_words(labels.get(value, ""))
        for _prop, value in shape_constraint_values(shape)
    )


# A year, which the part's window reads.
_YEAR_RE = re.compile(r"\d{4}")

_CAMEL_WORD_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def _ratio_words(shape: ShapeDraft) -> frozenset[str]:
    if shape.meas_denom_dcid is None:
        return frozenset()
    return RATIO_WORDS | _casefolded_words(denominator_noun(shape.meas_denom_dcid) or "")


def _series_words(shape: ShapeDraft) -> frozenset[str]:
    words = set(_casefolded_words(shape.pop_type_name or "")) | _ratio_words(shape)
    for dcid in (
        shape.pop_type_dcid,
        shape.meas_prop_dcid,
        shape.stat_type_dcid,
        shape.meas_qual_dcid,
        shape.meas_denom_dcid,
    ):
        words |= {word.casefold() for word in _CAMEL_WORD_RE.findall(dcid or "")}
    return frozenset(words)


def _holds_word(words: AbstractSet[str], word: str) -> bool:
    """A hyphenated word is read where each part is."""
    return word in words or ("-" in word and all(part in words for part in word.split("-")))


def _conversational_words(
    state: ResolveState, index: CodeIndex, shape: ShapeDraft | None = None
) -> Callable[[str], bool]:
    """Whether a word restricts nothing beyond what the shape already states.

    The shape's label reads nothing: it names one representative member, whose constraint values
    would swallow real restrictions.
    """
    shape = shape or state.shape_draft
    known = set(FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _series_words(shape))
    known |= _answering_dataset_label_words(state, index, shape) or frozenset()
    known |= _dataset_stated_words(shape, index, state)
    known |= _noted_words_read(shape, index, state)
    declarations = [
        index.declarations[prop] for prop in shape_vocabulary(shape) if prop in index.declarations
    ]
    noun_words = [
        word.text for declaration in declarations for word in word_tokens(declaration.plain_name)
    ]
    known |= {
        word.casefold()
        for declaration in declarations
        for default in declaration.defaults
        for word in default.when_named
    }

    def conversational(word: str) -> bool:
        return (
            _holds_word(known, word)
            or _YEAR_RE.fullmatch(word) is not None
            or any(names_plain_name(word, noun) for noun in noun_words)
        )

    return conversational


# Articles and prepositions an unread run reaches past, only when walking back from a restriction
# that follows a code. They can stand between the two without opening a clause.
_TRANSPARENT_NEIGHBOUR_GAPS = frozenset({"a", "an", "the", "for", "with"})
_SKIPPED_NEIGHBOURS = AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _TRANSPARENT_NEIGHBOUR_GAPS


class _UnreadWords(NamedTuple):
    """A run of adjacent uncovered words, with the code spans beside it, else those a union
    connective joins it to.
    """

    first: int
    last: int
    adjacent: tuple[QualifierSpan, ...]
    joined: tuple[QualifierSpan, ...]


# A named reader of character ranges, or a test of one casefolded word.
type _RangeReader = tuple[str, Sequence[tuple[int, int]]]
type _WordReader = tuple[str, Callable[[str], bool]]


class _Reading(NamedTuple):
    """The runs of the variable's words no reader covers (`_UnreadWords`), in query order,
    and each word's verdict by token position: the name of the first reader that reads it,
    ``"code"`` inside a code span's reach, ``"connective"`` for a connective between two
    code spans, ``"date"`` in a run that forms a date phrase, else ``"unread"``."""

    runs: list[_UnreadWords]
    verdicts: dict[int, str]


def _code_span_reach(
    tokens: Sequence[Token], span: QualifierSpan
) -> tuple[int, int, QualifierSpan]:
    """The span widened over adjacent words found in every code's label or synonym. Function words
    and connectives never widen it.
    """
    named = [
        _casefolded_words(" ".join((row.label, *row.synonyms)))
        for row in span.rows
        if isinstance(row, CodeRow)
    ]
    words = frozenset.intersection(*named) - FUNCTION_WORDS - CONNECTIVES if named else frozenset()

    def widens(position: int) -> bool:
        token = tokens[position]
        return token.kind == "word" and token.text.casefold() in words

    first = next(position for position, token in enumerate(tokens) if token.end > span.start)
    last = max(position for position, token in enumerate(tokens) if token.start < span.end)
    while first > 0 and widens(first - 1):
        first -= 1
    while last + 1 < len(tokens) and widens(last + 1):
        last += 1
    return tokens[first].start, tokens[last].end, span


_PURPOSE_SYSTEM = "crsPurpose"

# Code system of flow types, whose words ask for a flow.
_FLOW_SYSTEM = "crsTypeOfFlow"
_FLOW_WORDS = frozenset({"aid", "support", "public"})
_SECTOR_NOUN = fold_word("sector")

# Words people say of any aid. Alone they name no sector; before "sector" they do.
_GENERAL_WORDS = frozenset(
    fold_word(word)
    for word in (
        "activities", "allocable", "analysis", "budget", "combined", "cost", "countries",
        "delivery", "developing", "developmental", "distribution", "equivalent", "financial",
        "fund", "geographical", "government", "growth", "implementation", "international",
        "large", "level", "measure", "net", "operation", "payment", "profile", "program",
        "programme", "project", "provision", "purpose", "reduction", "relating", "resource",
        "scheme", "small", "source", "state", "transfer", "use", "world",
    )
)  # fmt: skip


@per_index
def _purpose_word_readers(
    index: CodeIndex,
) -> Callable[[frozenset[str], frozenset[str]], frozenset[str]]:
    return functools.lru_cache(maxsize=64)(functools.partial(_purpose_words, index))


def _purpose_words(
    index: CodeIndex, other_systems: frozenset[str], datasets: frozenset[str]
) -> frozenset[str]:
    bindable = bindable_codes(index, datasets=datasets) if other_systems else frozenset()
    words = code_name_words(index)
    purposes: set[str] = set()
    others = {fold_word(word) for word in FUNCTION_WORDS | CONNECTIVES | _FLOW_WORDS}
    for row in index.codes:
        if row.code_system == _PURPOSE_SYSTEM:
            held = purposes
        elif row.code_system == _FLOW_SYSTEM or (
            row.code_system in other_systems and row.dcid in bindable
        ):
            held = others
        else:
            continue
        held.update(word for text in names_of(row) for word in words[text])
    return frozenset((purposes | CHOICE_WORDS) - others)


_FLOW_NOUN = fold_word("flows")


def _other_term_words(state: ResolveState, index: CodeIndex) -> frozenset[str]:
    """Words that belong to another kind of term than a sector, so name none."""
    words = {
        fold_word(declared.word)
        for dataset in index.datasets.values()
        for declared in (*dataset.stated_words, *dataset.party_words)
    }
    tokens = word_tokens(state.variable)
    words |= {fold_word(token.text) for token in tokens if class_noun_axis(token.text)}
    folded = [fold_word(token.text) for token in tokens]
    following, together = following_words(index), other_name_pairs(index)
    for pair in pairwise(folded):
        if pair in together:
            words.update(pair)
        elif pair[1] == _FLOW_NOUN and pair[0] in following:
            words.add(pair[0])
    return frozenset(words)


def _sector_words(state: ResolveState, shape: ShapeDraft, index: CodeIndex) -> frozenset[str]:
    """Words naming a sector on `shape`. Only aid tables, with a code system of the index, have any."""
    systems = {slot.property_dcid for slot in shape.slot_keys} & index.codes_by_system.keys()
    if not systems:
        return frozenset()
    if _PURPOSE_SYSTEM in systems:
        named = _purpose_word_readers(index)(frozenset(), frozenset())
    else:
        datasets = frozenset(shape_datasets(shape, index))
        named = _purpose_word_readers(index)(frozenset(filter(None, systems)), datasets)
    folded = [fold_word(token.text) for token in word_tokens(state.variable)]
    before_sector = {word for word, after in pairwise(folded) if after == _SECTOR_NOUN}
    return named - _other_term_words(state, index) - (_GENERAL_WORDS - before_sector)


_CLOSEST_SECTORS = 3


def _closest_sectors(words: Iterable[str], index: CodeIndex) -> list[GraphRef]:
    """At most `_CLOSEST_SECTORS`, except that every sector `SECTOR_CHOICES` gives a named word is
    kept.
    """
    asked = [*words]
    if chosen := choice_sectors(asked):
        return chosen
    shared = [
        (len(index.words_shared(row.dcid, asked)), row)
        for row in index.codes_by_system.get(_PURPOSE_SYSTEM, ())
    ]
    most = max((count for count, _ in shared), default=0)
    rows = [row for count, row in shared if count == most] if most else []
    shortest = min((len(row.code or "") for row in rows), default=0)
    closest = [row for row in rows if len(row.code or "") == shortest]
    return [GraphRef(ref=row.dcid, label=row.label) for row in closest[:_CLOSEST_SECTORS]]


def _unread_runs(
    variable: str,
    tokens: Sequence[Token],
    code_spans: Sequence[QualifierSpan],
    ranges: Sequence[_RangeReader],
    words: Sequence[_WordReader],
    sectors: AbstractSet[str] = frozenset(),
) -> _Reading:
    """Runs of words no reader or connective covers, with the code spans beside each.

    A member's name does not read a word that narrows the sector after it, or a sector word beside
    no sector, since the answer applies neither.
    """
    reach = [_code_span_reach(tokens, span) for span in code_spans]

    def code_span_at(position: int) -> QualifierSpan | None:
        if not 0 <= position < len(tokens):
            return None
        token = tokens[position]
        return next(
            (span for start, end, span in reach if start <= token.start and token.end <= end),
            None,
        )

    def narrows_sector(position: int, word: str) -> bool:
        after = code_span_at(position + 1)
        return (
            after is not None
            and any(
                isinstance(row, CodeRow) and row.code_system == _PURPOSE_SYSTEM
                for row in after.rows
            )
            and fold_word(word) in purpose_only_words(get_index())
        )

    def names_sector(position: int, word: str) -> bool:
        return fold_word(word) in sectors and code_span_at(position - 1) is None

    def reader_of(position: int) -> str | None:
        token = tokens[position]
        for name, read in ranges:
            if any(start <= token.start and token.end <= end for start, end in read):
                return name
        if code_span_at(position) is not None:
            return "code"
        word = token.text.casefold()
        for name, reads in words:
            if reads(word) and not (
                name == "measure"
                and (narrows_sector(position, word) or names_sector(position, word))
            ):
                return name
        if (
            word in CONNECTIVES
            and code_span_at(position - 1) is not None
            and code_span_at(position + 1) is not None
        ):
            return "connective"
        return None

    def joined(position: int, step: int) -> QualifierSpan | None:
        if not 0 <= position < len(tokens):
            return None
        if tokens[position].text.casefold() not in UNION_CONNECTIVES:
            return None
        return code_span_at(position + step)

    def neighbour(position: int, step: int) -> int:
        skipped = _SKIPPED_NEIGHBOURS - (_TRANSPARENT_NEIGHBOUR_GAPS if step > 0 else frozenset())
        position += step
        while (
            0 <= position < len(tokens)
            and tokens[position].kind == "word"
            and code_span_at(position) is None
            and tokens[position].text.casefold() in skipped
        ):
            position += step
        return position

    verdicts: dict[int, str] = {}
    runs: list[tuple[int, int]] = []
    for position, token in enumerate(tokens):
        if token.kind != "word":
            continue
        if (reader := reader_of(position)) is not None:
            verdicts[position] = reader
            continue
        if runs and runs[-1][1] == position - 1:
            runs[-1] = (runs[-1][0], position)
        else:
            runs.append((position, position))

    current_year = request_clock.today().year
    unread: list[_UnreadWords] = []
    for first, last in runs:
        dates, warning = parse_time_text(
            variable[tokens[first].start : tokens[last].end], current_year=current_year
        )
        read_as_date = bool(dates) and warning is None
        for position in range(first, last + 1):
            if tokens[position].kind == "word":
                verdicts[position] = "date" if read_as_date else "unread"
        if read_as_date:
            continue
        before, after = neighbour(first, -1), neighbour(last, 1)
        adjacent = tuple(span for span in (code_span_at(before), code_span_at(after)) if span)
        joined_spans = tuple(span for span in (joined(before, -1), joined(after, 1)) if span)
        unread.append(_UnreadWords(first, last, adjacent, joined_spans))
    return _Reading(unread, verdicts)


def _candidate_menus(state: ResolveState, shape: ShapeDraft) -> tuple[CandidateMenu, ...]:
    """The candidate menu of each phrase `shape` leaves partly unread, in query order.

    A term another recalled shape binds is left to the coverage rule. A menu needs a lexical hit on
    the run. A shape the query's places cannot bind gets none, since a menu would lift it in the
    model's election.
    """
    if isinstance(placed_roles(state, shape).assignment, str):
        return ()
    index = get_index()
    variable = state.variable
    tokens = tokenize(variable)
    spans = for_shape(state.variable_spans_by_vocabulary, shape)
    code_spans = [span for span in spans if any(isinstance(row, CodeRow) for row in span.rows)]
    read = [(span.start, span.end) for span in spans]
    read += [
        occurrence for text in state.entity_texts for occurrence in token_occurrences(tokens, text)
    ]
    read += state.party_alias_spans
    others = [other for other in _binding_elsewhere(state) if other.shape_id != shape.shape_id]

    def bound_elsewhere(row: CodeRow) -> bool:
        return any(
            row.code_system in shape_vocabulary(other)
            and state.held_codes_of(other)(_code_match(row))
            for other in others
        )

    read += [
        (span.start, span.end)
        for span in state.variable_spans_in_every_system
        if any(isinstance(row, CodeRow) and bound_elsewhere(row) for row in span.rows)
    ]
    reading = _unread_runs(
        variable,
        tokens,
        code_spans,
        [("reading", read)],
        [("conversational", _conversational_words(state, index, shape))],
    )
    runs = [run for run in reading.runs if run.adjacent or run.joined]
    vocabulary = shape_vocabulary(shape)
    holds = state.held_codes_of(shape)
    menus: list[CandidateMenu] = []
    for run in runs:
        context = [
            word.text
            for span in run.adjacent
            for word in word_tokens(span.matched_text)
            if word.text.casefold() not in FUNCTION_WORDS
        ]
        seeds = tuple(
            dict.fromkeys(
                row.dcid for span in run.adjacent for row in span.rows if isinstance(row, CodeRow)
            )
        )
        menu = index.candidate_codes(
            (tokens[position].text for position in range(run.first, run.last + 1)),
            code_systems=vocabulary,
            context=context,
            seeds=seeds,
        )
        offered = [
            row
            for dcid in menu.codes
            if (row := index.code_by_dcid(dcid)) is not None and holds(_code_match(row))
        ]
        if not any(row.dcid in menu.hits for row in offered):
            continue
        systems = {row.code_system for row in offered if row.dcid not in seeds}
        inside = [
            span
            for span in run.adjacent
            if any(isinstance(row, CodeRow) and row.code_system in systems for row in span.rows)
        ]
        start = min([tokens[run.first].start, *(span.start for span in inside)])
        end = max([tokens[run.last].end, *(span.end for span in inside)])
        candidates = tuple(row for row in offered if row.code_system in systems)
        menus.append(
            CandidateMenu(
                text=variable[start:end],
                start=start,
                end=end,
                candidates=candidates,
                hits=tuple(row.dcid for row in candidates if row.dcid in menu.hits),
            )
        )
    return tuple(menus)


def _code_match(row: CodeRow, menu: CandidateMenu | None = None) -> QualifierMatch:
    return QualifierMatch(
        code_system=row.code_system,
        code_dcid=row.dcid,
        label=row.label,
        source="label",
        matched_text=menu.text if menu is not None else row.label,
        start=menu.start if menu is not None else None,
        end=menu.end if menu is not None else None,
    )


def _menu_choices(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    terms: Sequence[QualifierMatch],
) -> tuple[QualifierMatch, ...]:
    """The model's menu choices that read their phrase, as located matches.

    A code counts only when on exactly one menu and at or under a lexical hit. It refines the terms
    inside its phrase only if it is, or lies under, their codes or has their words. A code below a
    hit that a term outside the phrase names is that term's.
    """
    menus = _candidate_menus(state, shape)
    if not menus:
        return ()
    index = get_index()
    chosen: list[QualifierMatch] = []
    for binding in bindings:
        if binding.kind not in ("value", "set") or binding.property_dcid is None:
            continue
        for dcid in binding.value_dcids:
            offering = [
                (menu, row) for menu in menus for row in menu.candidates if row.dcid == dcid
            ]
            if len(offering) != 1:
                continue
            menu, row = offering[0]
            if row.code_system != binding.property_dcid:
                continue
            if not any(dcid in index.descendants(hit) for hit in menu.hits):
                continue
            match = _code_match(_broadest_reading(row, menu, index), menu)
            if dcid not in menu.hits and any(
                term.code_dcid == dcid
                and term.start is not None
                and not _reads_in_place_of(match, term)
                for term in terms
            ):
                continue
            if not all(
                match.code_dcid in index.descendants(term.code_dcid)
                or _holds_every_word(index, match.code_dcid, term.matched_text)
                for term in terms
                if _reads_in_place_of(match, term)
            ):
                continue
            if match not in chosen:
                chosen.append(match)
    return tuple(chosen)


def _holds_every_word(index: CodeIndex, dcid: str, text: str) -> bool:
    words = [word.text for word in word_tokens(text) if word.text.casefold() not in FUNCTION_WORDS]
    return bool(words) and all(index.words_shared(dcid, [word]) for word in words)


def _broadest_reading(row: CodeRow, menu: CandidateMenu, index: CodeIndex) -> CodeRow:
    """The furthest ancestor of `row` among the hits sharing the same words of the phrase, since the
    phrase names no narrower kind.
    """
    if row.dcid not in menu.hits:
        return row
    words = [word.text for word in word_tokens(menu.text)]
    shared = index.words_shared(row.dcid, words)
    broadest = row
    for hit in menu.hits:
        if (
            hit != broadest.dcid
            and broadest.dcid in index.descendants(hit)
            and shared <= index.words_shared(hit, words)
            and (ancestor := index.code_by_dcid(hit)) is not None
        ):
            broadest = ancestor
    return broadest


def _unchosen_matches(
    matches: Sequence[QualifierMatch], chosen: Sequence[QualifierMatch]
) -> tuple[QualifierMatch, ...]:
    return tuple(
        match
        for match in matches
        if not any(_reads_in_place_of(choice, match) for choice in chosen)
    )


def _reads_in_place_of(choice: QualifierMatch, term: QualifierMatch) -> bool:
    return (
        term.code_system == choice.code_system
        and term.start is not None
        and term.end is not None
        and choice.start is not None
        and choice.end is not None
        and choice.start <= term.start
        and term.end <= choice.end
    )


def _chosen_spans(state: ResolveState, index: CodeIndex) -> list[QualifierSpan]:
    return [
        QualifierSpan(
            matched_text=choice.matched_text, start=choice.start, end=choice.end, rows=(row,)
        )
        for choice in state.menu_choices
        if choice.start is not None
        and choice.end is not None
        and (row := index.code_by_dcid(choice.code_dcid)) is not None
    ]


def _chosen_ranges(state: ResolveState) -> list[tuple[int, int]]:
    return [
        (choice.start, choice.end)
        for choice in state.menu_choices
        if choice.start is not None and choice.end is not None
    ]


class _CoverageReading(NamedTuple):
    records: list[ResolvedQualifier]
    verdicts: tuple[tuple[str, str], ...]


def _coverage_records(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> list[ResolvedQualifier]:
    """Words no reader covers on the elected shape, as `"uncovered"` records, so a restriction is
    never dropped silently.

    A word beside no code is judged by the binder's rating, and an unrated word counts as read. A
    word naming a measure value the answer lacks is always unread. Any record refuses the part.
    Gated exclusion and comparison phrases come first.
    """
    return _coverage_reading(state, recorded).records


def _coverage_reading(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> _CoverageReading:
    """Each word's verdict beside the records.

    A sector word is read only by a code or a served member's name, and a sum of money only by a
    reader, since the binder can rate either as stated.
    """
    index = get_index()
    variable = state.variable
    shape = state.shape_draft
    combination = _combine_matches(
        variable, (*state.admitted_qualifiers, *state.menu_choices), index
    )
    unsupported = _unsupported_records(state, combination, recorded, gated=True)
    recorded = (*recorded, *unsupported)
    tokens = tokenize(variable)
    spans = for_shape(state.variable_spans_by_vocabulary, shape)
    code_spans = [span for span in spans if any(isinstance(row, CodeRow) for row in span.rows)]
    code_spans += _chosen_spans(state, index)
    free = _free_readers(state, shape, tokens, spans, index)
    measure_words = _member_measure_words(state)
    served = served_member_names(state).values()
    sectors = _sector_words(state, shape, index)
    coded = any(qualifier.posted for qualifier in state.qualifiers or ())
    sector_names = name_words(variable) if coded else frozenset()
    if served and None not in served:
        sectors -= measure_words or frozenset()
    headline = headline_positions(tokens) if waits_for_the_scope(shape) else ()
    ranges: list[_RangeReader] = [
        free.reading,
        ("headline", [(tokens[p].start, tokens[p].end) for p in headline]),
        ("recorded", _occurrences(tokens, (qualifier.text for qualifier in recorded))),
        free.entity,
        free.operation,
        free.unit,
        free.source_code,
        (
            "value",
            [
                (requirement.term.start, requirement.term.end)
                for requirement in value_requirements(state, recorded)
                if requirement.term.start is not None
                and requirement.term.end is not None
                and sectors.isdisjoint(map(fold_word, words_of(requirement.term.text)))
            ],
        ),
        free.form,
        free.base,
        (
            "stray",
            _occurrences(
                tokens, (requirement.term.text for requirement in state.stray_requirements)
            ),
        ),
        (
            "opened",
            _occurrences(
                tokens,
                (
                    binding.requested_all_phrase
                    for binding in state.bindings
                    if binding.evidence == "requested_all"
                ),
            ),
        ),
    ]
    named = {
        *(row.dcid for span in code_spans for row in span.rows if isinstance(row, CodeRow)),
        *(choice.code_dcid for choice in state.menu_choices),
    }
    applied = _unnamed_bound_code_words(state.bindings, named, index, shape.value_labels or {})
    reading = _unread_runs(
        variable,
        tokens,
        code_spans,
        ranges,
        [
            ("bound_code", applied),
            ("posted_code", lambda word: fold_word(word) in sector_names),
            free.conversational,
            ("measure", _measure_reader(measure_words or frozenset())),
            free.count,
            free.role,
        ],
        sectors,
    )
    verdicts = dict(reading.verdicts)
    ratings = state.stated_word_ratings
    bar = settings().stated_word_bar
    measure_values = _uncarried_measure_words(state, tokens)
    sums = {float(word) for word in measure_words or () if _is_number(word)}
    records: list[ResolvedQualifier] = []
    for run in reading.runs:
        if run.adjacent or run.joined:
            start, end = tokens[run.first].start, tokens[run.last].end
            records.append(
                _uncovered_record(
                    variable[start:end],
                    start,
                    end,
                    run.adjacent or run.joined,
                    _run_measure_values(measure_values, run.first, run.last),
                )
            )
            continue
        unread: list[tuple[int, int]] = []
        for position in range(run.first, run.last + 1):
            sector = fold_word(tokens[position].text) in sectors
            other_sum = _states_a_sum(tokens, position) and float(tokens[position].text) not in sums
            if position not in measure_values and not sector and not other_sum:
                if measure_words is None:
                    continue
                rating = ratings.get(tokens[position].text.casefold())
                if rating is None or rating >= bar:
                    verdicts[position] = "unrated" if rating is None else "stated"
                    continue
            if unread and unread[-1][1] == position - 1:
                unread[-1] = (unread[-1][0], position)
            else:
                unread.append((position, position))
        for first, last in unread:
            start, end = tokens[first].start, tokens[last].end
            words = [tokens[position].text for position in range(first, last + 1)]
            named_sectors = _closest_sectors(
                (word for word in words if fold_word(word) in sectors), index
            )
            records.append(
                _uncovered_record(
                    variable[start:end],
                    start,
                    end,
                    (),
                    [*_run_measure_values(measure_values, first, last), *named_sectors],
                )
            )

    records.extend(
        _uncovered_record(variable[run.start : run.end], run.start, run.end, [run.span])
        for run in _unread_qualifier_runs(state, (*recorded, *records))
        if not all(
            applied(word.text.casefold()) for word in word_tokens(variable[run.start : run.end])
        )
    )
    return _CoverageReading(
        [*unsupported, *records],
        tuple((tokens[position].text, verdicts[position]) for position in sorted(verdicts)),
    )


def _states_a_sum(tokens: Sequence[Token], position: int) -> bool:
    return (
        position > 0
        and _is_number(tokens[position].text)
        and unicodedata.category(tokens[position - 1].text[-1]) == "Sc"
    )


def _is_number(word: str) -> bool:
    return word.isascii() and word.replace(".", "", 1).isdigit()


def _uncarried_measure_words(
    state: ResolveState, tokens: Sequence[Token]
) -> dict[int, tuple[GraphRef, ...]]:
    """Measure values each word names that the answer does not include, by token position.

    Only shapes the measure index describes have rivals. A word names a value when every name of its
    reading contains it.
    """
    measure_index = get_measure_index()
    shape, bindings = state.shape_draft, state.bindings
    spans = state.variable_spans_in_every_system
    spanned = frozenset().union(
        *(
            measure_index.reading_set(row.dcid)
            for span in spans
            for row in span.rows
            if isinstance(row, MeasureValueRow)
        )
    )
    described = False
    carried: set[str] = set()
    named: dict[str, list[GraphRef]] = {}
    for value in measure_index.values:
        if value.same_reading_as is not None:
            continue
        names = [set(name) for name in measure_value_names(measure_index, value.dcid)]
        match = QualifierMatch(
            code_system=value.axis,
            code_dcid=value.dcid,
            label=value.label,
            source="label",
            matched_text=value.label,
        )
        if answer_reads_measure(shape, match, bindings):
            described |= value.axis == "populationType"
            carried.update(*names)
        elif value.matchable and value.dcid not in spanned:
            for word in set.intersection(*names):
                named.setdefault(word, []).append(GraphRef(ref=value.dcid, label=value.label))
    if not described:
        return {}
    return {
        position: tuple(values)
        for position, token in enumerate(tokens)
        if token.kind == "word"
        and token.text.casefold() not in FUNCTION_WORDS
        and not any(span.start <= token.start and token.end <= span.end for span in spans)
        and (word := fold_word(token.text)) not in carried
        and (values := named.get(word))
    }


def _run_measure_values(
    measure_values: Mapping[int, Sequence[GraphRef]], first: int, last: int
) -> list[GraphRef]:
    values = {
        ref.ref: ref
        for position in range(first, last + 1)
        for ref in measure_values.get(position, ())
    }
    return list(values.values())


def _occurrences(tokens: Sequence[Token], texts: Iterable[str | None]) -> list[tuple[int, int]]:
    return [occurrence for text in texts if text for occurrence in token_occurrences(tokens, text)]


def _resolved_name_words(state: ResolveState, index: CodeIndex) -> tuple[str, ...]:
    """Content words of each resolved entity name that no vocabulary reads, so one of them alone
    ("Gates funding") reads as the entity.

    A vocabulary word can state a restriction anywhere ("women" beside "UN Women"), so it stays
    rated.
    """
    texts = (*state.place_sets, *(state.entity_words.get(name, "") for name in state.place_sets))
    reads = _vocabulary_reads(index, get_measure_index())
    return tuple(
        dict.fromkeys(
            word.text
            for text in texts
            for word in word_tokens(text)
            if word.text.casefold() not in FUNCTION_WORDS and not reads(word.text)
        )
    )


def _vocabulary_reads(index: CodeIndex, measure_index: MeasureIndex) -> Callable[[str], bool]:
    words = _measure_words(measure_index)
    return lambda word: index.names_word(word) or fold_word(word) in words


# One entry, replaced per release: `MeasureIndex` is a slotted dataclass, so `per_index`'s weak
# finaliser cannot key on it.
_MEASURE_WORDS: dict[str, tuple[MeasureIndex, frozenset[str]]] = {}


def _measure_words(measure_index: MeasureIndex) -> frozenset[str]:
    cached = _MEASURE_WORDS.get("last")
    if cached is not None and cached[0] is measure_index:
        return cached[1]
    texts = [
        *(
            text
            for row in measure_index.values
            if row.matchable
            for text in (row.label, *row.synonyms, row.short_name)
            if text
        ),
        *(label.label for label in (*measure_index.partition_labels, *measure_index.nouns)),
    ]
    words = frozenset(fold_word(word.text) for text in texts for word in word_tokens(text))
    _MEASURE_WORDS["last"] = (measure_index, words)
    return words


class _FreeReaders(NamedTuple):
    reading: _RangeReader
    entity: _RangeReader
    operation: _RangeReader
    unit: _RangeReader
    source_code: _RangeReader
    form: _RangeReader
    base: _RangeReader
    conversational: _WordReader
    count: _WordReader
    role: _WordReader


def _free_readers(
    state: ResolveState,
    shape: ShapeDraft,
    tokens: Sequence[Token],
    spans: Sequence[QualifierSpan],
    index: CodeIndex,
) -> _FreeReaders:
    """The readers of the variable's words that read neither a binding nor the bind's reply."""
    named_base = state.named_denominator
    counted = _counted_nouns(shape)
    try:
        axes = frozenset(role_names_by_axis(shape))
    except ValueError:
        axes = frozenset()
    return _FreeReaders(
        reading=("reading", [(span.start, span.end) for span in spans]),
        entity=(
            "entity",
            [
                *_occurrences(
                    tokens,
                    [
                        *state.entity_texts,
                        *(role.span for roles in state.entity_roles.values() for role in roles),
                        *_resolved_name_words(state, index),
                    ],
                ),
                *state.party_alias_spans,
            ],
        ),
        operation=(
            "operation",
            _occurrences(tokens, (operation.phrase for operation in state.operations)),
        ),
        unit=("unit", _occurrences(tokens, [state.unit_text])),
        source_code=(
            "source_code",
            _occurrences(tokens, [state.source_code.code if state.source_code else None]),
        ),
        form=("form", _form_ranges(state.variable, tokens)),
        base=("base", _occurrences(tokens, [named_base.base_words if named_base else None])),
        conversational=("conversational", _conversational_words(state, index, shape)),
        count=(
            "count",
            lambda word: word in counted,
        ),
        role=("role", lambda word: role_axis_for_text(fold_word(word)) in axes),
    )


def _counted_nouns(shape: ShapeDraft) -> frozenset[str]:
    words: frozenset[str] = frozenset()
    if measures_count(shape):
        words |= COUNT_WORDS
    if counts_persons(shape):
        words |= PERSON_WORDS
    return words


def _measure_reader(words: AbstractSet[str]) -> Callable[[str], bool]:
    """Whether a word is among `words`, compared folded.

    Only equal folded words match, so a similar name never satisfies a restriction.
    """

    def measure(word: str) -> bool:
        return fold_word(word) in words or (
            "-" in word and all(fold_word(part) in words for part in word.split("-"))
        )

    return measure


def _member_names(shape: ShapeDraft) -> dict[str, frozenset[str]]:
    return {
        dcid: _label_words(name)
        for dcid, arcs in shape_population_arcs(shape).items()
        if (name := read_name(arcs, dcid)) is not None
    }


def _shape_measure_words(shape: ShapeDraft) -> frozenset[str] | None:
    """Words common to all member names, or `None` when no member has a name."""
    names = _member_names(shape).values()
    return frozenset.intersection(*names) if names else None


def _nominated_words(state: ResolveState, shape: ShapeDraft) -> tuple[str, ...]:
    """Words the binding-free readers leave unread on a menu shape before the bind.

    A superset of what the coverage rule leaves unrated once the shape is elected.
    """
    words = _shape_measure_words(shape)
    if words is None:
        return ()
    variable = state.variable
    tokens = tokenize(variable)
    spans = for_shape(state.variable_spans_by_vocabulary, shape)
    code_spans = [span for span in spans if any(isinstance(row, CodeRow) for row in span.rows)]
    free = _free_readers(state, shape, tokens, spans, get_index())
    reading = _unread_runs(
        variable,
        tokens,
        code_spans,
        [
            free.reading,
            free.entity,
            free.operation,
            free.unit,
            free.source_code,
            free.form,
            free.base,
        ],
        [free.conversational, ("measure", _measure_reader(words)), free.count, free.role],
        _sector_words(state, shape, get_index()),
    )
    return tuple(
        dict.fromkeys(
            tokens[position].text.casefold()
            for position, verdict in sorted(reading.verdicts.items())
            if verdict == "unread"
        )
    )


def _unrated_words(state: ResolveState) -> tuple[str, ...]:
    reading = _coverage_reading(state, _coverage_terms(state))
    return tuple(
        dict.fromkeys(word.casefold() for word, verdict in reading.verdicts if verdict == "unrated")
    )


def _coverage_terms(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    return (*_query_records(state), *_withheld_qualifiers(state))


def _form_ranges(variable: str, tokens: Sequence[Token]) -> list[tuple[int, int]]:
    ranges = [
        (token.start, token.end)
        for token in tokens
        if token.kind == "word"
        and token.text.casefold() not in FUNCTION_WORDS
        and names_only_form(token.text)
    ]
    ranges += [match.span() for match in PER_HEAD_RATE_BASE_RE.finditer(variable.lower())]
    return ranges


def _member_measure_words(state: ResolveState) -> frozenset[str] | None:
    """Words naming the measure in every served member's name, so they hold whichever member the
    answer shows.

    Falls back to all named members when a served one has no name or none was served.
    """
    shape = state.shape_draft
    if not _member_names(shape):
        return None
    served = served_member_names(state).values()
    if not served or None in served:
        return _shape_measure_words(shape)
    return frozenset.intersection(*(_label_words(name) for name in served if name is not None))


def served_member_names(state: ResolveState) -> dict[str, str | None]:
    """Name of each member the elected read served, by dcid in serving order."""
    result = state.mat_result
    served = result.sv_dcids if isinstance(result, Materialised | NoDataDraft) else None
    if not served:
        return {}
    arcs = shape_population_arcs(state.shape_draft)
    return {dcid: read_name(arcs.get(dcid, {}), dcid) for dcid in served}


# Pure in `label`, and one resolve reads the same names tens of thousands of times.
@functools.lru_cache(maxsize=16_384)
def _label_words(label: str) -> frozenset[str]:
    words = words_of(label)
    return frozenset(map(fold_word, words)) | _initialisms(words)


def _initialisms(words: Sequence[str]) -> frozenset[str]:
    initials = [
        word[0].casefold()
        for word in words
        if word.casefold() not in FUNCTION_WORDS and word[0].isalpha()
    ]
    return frozenset(
        "".join(initials[first:last])
        for first in range(len(initials))
        for last in range(first + 2, len(initials) + 1)
    )


def names_value(phrase: str, *, prop: str, value: str, label: str | None) -> bool:
    return any(holds_words(name, phrase) for name in value_names(prop, value, label))


def value_requirements(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> tuple[Requirement, ...]:
    """Each run of words naming a constraint value on the menu or elected shape, as a requirement
    each answer is judged against.

    A value in the measure's wording that every family member has restricts nothing. A recalled
    sample cannot show that. Words other readers claim, and code-index values, are left to those
    readers.
    """
    index = get_index()
    variable = state.variable
    tokens = tokenize(variable)
    asked: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for menu_shape in (*state.capped_shapes, state.shape_draft):
        labels = menu_shape.value_labels or {}
        measured = _series_words(menu_shape)
        family: list[dict[str, str]] | None = None
        for prop, value in shape_constraint_values(menu_shape):
            label = labels.get(value)
            if label is None or index.code_by_dcid(value) is not None:
                continue
            if all(_holds_word(measured, word) for word in _casefolded_words(label)):
                if family is None:
                    family = _family_constraints(menu_shape)
                if family and all(member.get(prop) == value for member in family):
                    continue
            asked[label].add((prop, value))
    if not asked:
        return ()

    read = [
        (span.start, span.end)
        for span in for_shape(state.variable_spans_by_vocabulary, state.shape_draft)
    ]
    read += [
        occurrence
        for qualifier in recorded
        for occurrence in token_occurrences(tokens, qualifier.text)
    ]
    read += _entity_spans(state, tokens)
    code_spans: list[tuple[tuple[int, int], frozenset[str]]] = []
    for span in state.variable_spans_in_every_system:
        if all(isinstance(row, CodeRow) for row in span.rows):
            systems = frozenset(row.code_system for row in span.rows if isinstance(row, CodeRow))
            code_spans.append(((span.start, span.end), systems))
        else:
            read.append((span.start, span.end))

    named: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
    for label, values in asked.items():
        occurrences = [
            occurrence
            for occurrence in token_occurrences(tokens, label)
            if not any(ranges_overlap(occurrence, other) for other in read)
        ]
        if occurrences and not label_has_negated_occurrence(label, variable):
            for occurrence in occurrences:
                named[occurrence] |= values
    named = _outside_wider_names(named)
    return tuple(
        Requirement(
            term=ResolvedQualifier(
                text=variable[start:end],
                named=[],
                slot=None,
                disposition="no_vocabulary",
                start=start,
                end=end,
            ),
            origin="value",
            rule=ValueRule(
                values=frozenset(values),
                code_systems=frozenset().union(
                    *(systems for span, systems in code_spans if ranges_overlap((start, end), span))
                ),
            ),
            departure=unapplied_departure(
                variable[start:end], asked=variable[start:end], property_dcid=None
            ),
        )
        for (start, end), values in sorted(named.items())
    )


def _outside_wider_names(
    named: Mapping[tuple[int, int], set[tuple[str, str]]],
) -> dict[tuple[int, int], set[tuple[str, str]]]:
    def inside(run: tuple[int, int], wider: tuple[int, int]) -> bool:
        return run != wider and wider[0] <= run[0] and run[1] <= wider[1]

    kept: dict[tuple[int, int], set[tuple[str, str]]] = {}
    for run, values in named.items():
        wider_props = {
            prop
            for other, other_values in named.items()
            if inside(run, other)
            for prop, _value in other_values
        }
        own = {(prop, value) for prop, value in values if prop not in wider_props}
        if own:
            kept[run] = own
    return kept


def _family_constraints(shape: ShapeDraft) -> list[dict[str, str]] | None:
    """Constraints of every member of `shape`'s family, or `None` when no source lists them all. A
    recalled sample is no source.
    """
    if shape.sv_arc_facts_complete:
        return [read_constraints(arcs) for arcs in (shape.sv_arc_facts or {}).values()]
    rows, index_sourced = five_tuple_member_facts(shape)
    if index_sourced or held_family_exact(shape):
        return [row.read_constraints() for row in rows.values()]
    catalogue = current_catalogue()
    five_tuple = shape_five_tuple(shape)
    members = [
        arcs
        for member in catalogue.un_series_members(shape.pop_type_dcid)
        if (variable := catalogue.un_variable(member)) is not None
        and read_five_tuple(arcs := variable.wire_arcs()) == five_tuple
    ]
    return [read_constraints(arcs) for arcs in members] or None


def judge_value_requirements(
    requirements: Sequence[Requirement],
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    state: ResolveState | None = None,
    *,
    read_words: bool = True,
) -> tuple[Requirement, ...]:
    """The value requirements an answer of `shape` under `bindings` leaves unmet.

    A value is applied when the bindings bind it or every selected member has it. With `read_words`
    false, what is left met stays met with words too, so callers may judge early.
    """
    if not requirements:
        return ()
    held = shape_vocabulary(shape)
    bound = {
        (binding.property_dcid, value)
        for binding in bindings
        if binding.kind in ("value", "set")
        for value in binding.value_dcids
    }
    selected = _selected_members(shape, bindings)
    constraints = [read_constraints(arcs) for arcs in selected.values()]
    read_broadly = {
        (reading.property_dcid, reading.value_dcid)
        for disclosure in (state.slot_defaults.values() if state is not None else ())
        if (reading := disclosure.reading) is not None
        and (reading.property_dcid, reading.reads_as) in bound
    }

    def applied(prop: str, value: str) -> bool:
        return (
            (prop, value) in read_broadly
            or any(bound_prop == prop and applies_value(value, held) for bound_prop, held in bound)
            or (
                bool(constraints)
                and all(applies_value(value, member.get(prop)) for member in constraints)
            )
        )

    def applied_as_a_set(values: frozenset[tuple[str, str]]) -> bool:
        prop = next(iter(values))[0]
        named = [value for _prop, value in values]
        return any(
            bound_prop == prop and applies_one_of(named, held) for bound_prop, held in bound
        ) or (
            bool(constraints)
            and all(applies_one_of(named, member.get(prop)) for member in constraints)
        )

    def held_by_some(prop: str, value: str) -> bool:
        return any(
            bound_prop == prop and applies_value(value, held) for bound_prop, held in bound
        ) or any(applies_value(value, member.get(prop)) for member in constraints)

    @functools.cache
    def stated_words() -> tuple[frozenset[str], list[frozenset[str]]]:
        return (
            _series_words(shape) | _dataset_stated_words(shape, get_index(), state),
            [_casefolded_words(read_name(arcs, dcid) or "") for dcid, arcs in selected.items()],
        )

    def states(words: frozenset[str]) -> bool:
        if not read_words:
            return False
        stated, names = stated_words()
        return all(_holds_word(stated, word) for word in words) or (
            bool(names) and all(words <= name for name in names)
        )

    def met(requirement: Requirement, rule: ValueRule) -> bool:
        if requirement.origin == "stray":
            return applied_as_a_set(rule.values)
        if requirement.origin == "set_value":
            return any(held_by_some(prop, value) for prop, value in rule.values)
        if rule.drafted_set:
            return (
                any(value in read_broadly for value in rule.values)
                or (
                    applied_as_a_set(rule.drafted_set)
                    and any(held_by_some(prop, value) for prop, value in rule.values)
                )
                or states(_casefolded_words(requirement.term.text))
            )
        return any(applied(prop, value) for prop, value in rule.values) or states(
            _casefolded_words(requirement.term.text)
        )

    return tuple(
        requirement
        for requirement in requirements
        if isinstance(rule := requirement.rule, ValueRule)
        and not rule.code_systems & held
        and not met(requirement, rule)
    )


def _selected_members(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> dict[str, dict]:
    bound = {
        prop: frozenset(values) for prop, values in bound_values_from_bindings(bindings).items()
    }
    absent = {
        binding.property_dcid
        for binding in bindings
        if binding.property_dcid is not None and binding.kind == "absent"
    }
    selected: dict[str, dict] = {}
    for dcid, arcs in shape_population_arcs(shape).items():
        member = read_constraints(arcs)
        if all(member.get(prop) in values for prop, values in bound.items()) and not (
            absent & member.keys()
        ):
            selected[dcid] = arcs
    return selected


def _unnamed_bound_code_words(
    bindings: Sequence[SlotBindingDraft],
    named: AbstractSet[str],
    index: CodeIndex,
    value_labels: Mapping[str, str],
) -> Callable[[str], bool]:
    """Whether a word is in the name of a bound code that no query span or menu choice named.

    Such codes come from the model or a default, so their names read the words the answer applies. A
    named code reads only its span.
    """
    unnamed = [
        dcid
        for binding in bindings
        if binding.kind in ("value", "set")
        for dcid in binding.value_dcids
        if dcid not in named
    ]

    unindexed = frozenset().union(
        *(
            _label_words(humanize_ref(dcid, value_labels.get(dcid)))
            for dcid in unnamed
            if index.code_by_dcid(dcid) is None
        )
    )

    def applied(word: str) -> bool:
        return fold_word(word) in unindexed or any(
            index.words_shared(dcid, (word,)) for dcid in unnamed
        )

    return applied


def _code_ref(dcid: str, index: CodeIndex) -> GraphRef:
    row = index.code_by_dcid(dcid)
    return GraphRef(ref=dcid, label=row.label if row is not None else dcid)


def _unsupported_records(
    state: ResolveState,
    combination: _Combination,
    recorded: Sequence[ResolvedQualifier],
    *,
    gated: bool,
) -> list[ResolvedQualifier]:
    """Exclusion and comparison phrases not yet recorded, since no binding expresses them.

    `gated` selects those the coverage mode decides. The rest refuse in every mode, else a
    comparison would bind as a union.
    """
    already = {normalize(record.text) for record in recorded}
    records: list[ResolvedQualifier] = []
    for connective, compares_two in combination.unsupported:
        if compares_two == gated:
            continue
        text = state.variable[connective.start : connective.end]
        if normalize(text) in already:
            continue
        already.add(normalize(text))
        records.append(
            ResolvedQualifier(
                text=text,
                named=[],
                slot=None,
                disposition="no_vocabulary",
                start=connective.start,
                end=connective.end,
                evidence="unsupported",
            )
        )
    return records


def _uncovered_record(
    text: str,
    start: int,
    end: int,
    spans: Sequence[QualifierSpan],
    measure_values: Sequence[GraphRef] = (),
) -> ResolvedQualifier:
    named = {
        row.dcid: GraphRef(ref=row.dcid, label=row.label)
        for span in spans
        for row in span.rows
        if isinstance(row, CodeRow)
    }
    named.update((ref.ref, ref) for ref in measure_values)
    return ResolvedQualifier(
        text=text,
        named=list(named.values()),
        slot=None,
        disposition="unbound" if named else "no_vocabulary",
        start=start,
        end=end,
        evidence="uncovered",
    )


def _resolve_query_qualifiers(state: ResolveState) -> list[ResolvedQualifier]:
    """Build qualifier dispositions from final bindings without mutating state.

    Sources have no record here, since candidacy and the read apply them. Records come from code
    terms, variable and sidecar spans, ties, the model's unplaced phrases and menu choices, code
    systems' `no_vocabulary_terms`, exclusions, uncovered words and stray drafts.

    A part naming no source records unavailable terms only in refuse mode. Log mode leaves uncovered
    words to the coverage judgement.
    """
    resolved = _query_records(state)
    if settings().qualifier_coverage == "refuse":
        resolved.extend(_coverage_records(state, resolved))
    already_recorded = {normalize(q.text) for q in resolved}
    resolved.extend(
        requirement.term
        for requirement in state.stray_requirements
        if requirement.refuses and normalize(requirement.term.text) not in already_recorded
    )
    return resolved


def _query_records(state: ResolveState) -> list[ResolvedQualifier]:
    index = get_index()
    declared = shape_vocabulary(state.shape_draft)
    foreign = other_families_properties(state.shape_draft, index)
    bound_values: dict[str, Sequence[str]] = {
        b.property_dcid: b.value_dcids
        for b in state.bindings
        if b.property_dcid is not None and b.kind in ("value", "set")
    }

    variable_spans = for_shape(state.variable_spans_by_vocabulary, state.shape_draft)
    resolved = _unavailable_qualifiers(state)
    unavailable = {(record.start, record.end) for record in resolved}
    occupied_ranges = [(span.start, span.end) for span in variable_spans] + [
        (start, end) for start, end in unavailable if start is not None and end is not None
    ]
    occupied_ranges += _chosen_ranges(state)
    chosen = state.menu_choices
    combination = _combine_matches(state.variable, (*state.admitted_qualifiers, *chosen), index)
    for span in variable_spans:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if not code_rows or (span.start, span.end) in unavailable:
            continue
        if any(
            (choice.start or 0) <= span.start
            and span.end <= (choice.end or 0)
            and any(row.code_system == choice.code_system for row in code_rows)
            for choice in chosen
        ):
            continue
        named = [GraphRef(ref=row.dcid, label=row.label) for row in code_rows]
        operation = combination.operations.get((span.start, span.end))
        disposition, slot = _qualifier_disposition(
            [(row.code_system, row.dcid) for row in code_rows],
            bound_values,
            index,
            union=operation.selected if operation and operation.operation == "union" else (),
        )
        resolved.append(
            ResolvedQualifier(
                text=span.matched_text,
                named=named,
                slot=slot,
                disposition=disposition,
                operation=operation.operation if operation else None,
                selected=[_code_ref(dcid, index) for dcid in operation.selected]
                if operation
                else [],
            )
        )
    resolved.extend(_model_records(chosen, combination, bound_values, index))

    already_recorded = frozenset(normalize(q.text) for q in resolved)
    for tie in state.admitted_ties:
        if normalize(tie.matched_text) in already_recorded:
            continue
        if not any(row.code_system in declared for row in tie.rows):
            continue
        named = [GraphRef(ref=row.code_dcid, label=row.label) for row in tie.rows]
        disposition, slot = _qualifier_disposition(
            [(row.code_system, row.code_dcid) for row in tie.rows], bound_values, index
        )
        resolved.append(
            ResolvedQualifier(
                text=tie.matched_text, named=named, slot=slot, disposition=disposition
            )
        )

    # Sidecar offsets index each coded phrase, apart from `variable` ranges.
    already_recorded = {normalize(q.text) for q in resolved}
    posted = [m.code_dcid for coded in state.qualifiers or () if (m := coded.posted)]
    for coded in state.qualifiers or ():
        for span in coded.spans:
            normalized_phrase = normalize(span.matched_text)
            if normalized_phrase in already_recorded:
                continue
            code_rows = [
                row
                for row in span.rows
                if isinstance(row, CodeRow) and row.code_system not in foreign
            ]
            if not code_rows or not any(row.code_system in declared for row in code_rows):
                continue
            named = [GraphRef(ref=row.dcid, label=row.label) for row in code_rows]
            disposition, slot = _qualifier_disposition(
                [(row.code_system, row.dcid) for row in code_rows],
                bound_values,
                index,
                union=posted if coded.posted else (),
            )
            # A figure over several codes answers none that the question compares.
            if (match := coded.posted) and match.compared:
                alone = set(bound_values.get(match.code_system, ())) <= set(
                    index.descendants(match.code_dcid)
                )
                disposition, slot = (disposition, slot) if alone else ("unbound", None)
            text = coded.shown if coded.posted else span.matched_text
            resolved.append(
                ResolvedQualifier(text=text, named=named, slot=slot, disposition=disposition)
            )
            already_recorded.add(normalized_phrase)

    slot_nouns = [
        index.declarations[prop].plain_name for prop in declared if prop in index.declarations
    ]
    currencies = state.currency_reading
    if currencies is not None and keys_by_currency_pair(state.shape_draft):
        resolved.extend(currencies.records())
    for phrase in state.bind_result.unplaced:
        # The currency slots answer a currency's name, whatever the binder lists.
        if currencies is not None and currencies.states(phrase):
            continue
        if _names_carried_per_head_rate(phrase, state.shape_draft, state.denominator_kinds):
            continue
        if any(
            len(phrase.split()) == len(noun.split()) and names_plain_name(phrase, noun)
            for noun in slot_nouns
        ):
            continue
        if _names_answering_dataset(phrase, state, index):
            continue
        words = tokenize(phrase)
        if waits_for_the_scope(state.shape_draft) and len(headline_positions(words)) == len(words):
            continue
        phrase_ranges = all_normalized_text_ranges(phrase, state.variable)
        if not phrase_ranges:
            continue
        if any(
            ranges_overlap(phrase_range, occ)
            for phrase_range in phrase_ranges
            for occ in occupied_ranges
        ):
            continue
        resolved.append(
            ResolvedQualifier(text=phrase, named=[], slot=None, disposition="no_vocabulary")
        )

    already_recorded = {normalize(q.text) for q in resolved}
    no_vocabulary_terms = frozenset(
        term
        for prop in declared
        if prop in index.declarations
        for term in index.declarations[prop].no_vocabulary_terms
    )
    if no_vocabulary_terms:
        code_phrases = {record.text for record in resolved if record.named}
        for text, places in ((state.variable, ()), (state.query_text, state.entity_texts)):
            if text is None:
                continue
            read = [
                *(
                    occurrence
                    for code_phrase in code_phrases
                    for occurrence in all_normalized_text_ranges(code_phrase, text)
                ),
                *((span.start, span.end) for span in place_spans(text, places)),
            ]
            for phrase in match_unsupported_qualifier_phrases(
                text, terms=no_vocabulary_terms, read=read
            ):
                normalized_phrase = normalize(phrase)
                if normalized_phrase in already_recorded:
                    continue
                resolved.append(
                    ResolvedQualifier(text=phrase, named=[], slot=None, disposition="no_vocabulary")
                )
                already_recorded.add(normalized_phrase)

    resolved.extend(_unsupported_records(state, combination, resolved, gated=False))
    return resolved


def _model_records(
    chosen: Sequence[QualifierMatch],
    combination: _Combination,
    bound_values: Mapping[str, Sequence[str]],
    index: CodeIndex,
) -> list[ResolvedQualifier]:
    """One `"model"` record per phrase a menu choice reads, naming the chosen codes."""
    by_phrase: dict[tuple[int, int], list[QualifierMatch]] = defaultdict(list)
    for choice in chosen:
        if choice.start is not None and choice.end is not None:
            by_phrase[(choice.start, choice.end)].append(choice)
    records: list[ResolvedQualifier] = []
    for (start, end), choices in by_phrase.items():
        operation = combination.operations.get((start, end))
        disposition, slot = _qualifier_disposition(
            [(choice.code_system, choice.code_dcid) for choice in choices],
            bound_values,
            index,
            union=operation.selected if operation and operation.operation == "union" else (),
        )
        records.append(
            ResolvedQualifier(
                text=choices[0].matched_text,
                named=[GraphRef(ref=choice.code_dcid, label=choice.label) for choice in choices],
                slot=slot,
                disposition=disposition,
                start=start,
                end=end,
                evidence="model",
                operation=operation.operation if operation else None,
                selected=[_code_ref(dcid, index) for dcid in operation.selected]
                if operation
                else [],
            )
        )
    return records


def operation_slot_phrases(
    operations: Sequence[Operation], shape_draft: ShapeDraft
) -> dict[str, str]:
    """Each slot an operation over `category` reads, with the phrase of the first operation naming
    it.
    """
    declarations = get_index().declarations
    plain_names = {declaration.plain_name for declaration in declarations.values()}
    phrases: dict[str, str] = {}
    for operation in operations:
        if operation.over != "category":
            continue
        noun = slot_noun_named(operation.phrase, plain_names)
        if noun is None:
            continue
        for slot in shape_draft.slot_keys:
            prop = slot.property_dcid
            if prop is None or prop in phrases or prop not in declarations:
                continue
            if declarations[prop].plain_name == noun:
                phrases[prop] = operation.phrase
    return phrases


def _open_operation_slots(
    bindings: list[SlotBindingDraft],
    operations: Sequence[Operation],
    shape_draft: ShapeDraft,
) -> list[SlotBindingDraft]:
    """Open the slot an operation over `category` names, so no declared default narrows it.

    A phrase naming two slots opens neither, and a slot bind gave a value stays as bound.
    """
    axis_of = {slot.property_dcid: slot.axis for slot in shape_draft.slot_keys}
    opened = {
        prop: SlotBindingDraft(
            axis=axis_of[prop],
            property_dcid=prop,
            kind="unbound",
            evidence="requested_all",
            requested_all_phrase=phrase,
        )
        for prop, phrase in operation_slot_phrases(operations, shape_draft).items()
    }
    return _with_opened_slots(bindings, opened)


def _with_opened_slots(
    bindings: list[SlotBindingDraft], opened: Mapping[str, SlotBindingDraft]
) -> list[SlotBindingDraft]:
    if not opened:
        return bindings

    def is_open(binding: SlotBindingDraft) -> bool:
        return binding.kind in ("unbound", "absent") and not binding.value_dcids

    result = [
        opened[prop]
        if (prop := b.property_dcid) is not None and prop in opened and is_open(b)
        else b
        for b in bindings
    ]
    bound = {b.property_dcid for b in bindings}
    result.extend(binding for prop, binding in opened.items() if prop not in bound)
    return result


def _open_breakdown_slots(
    bindings: list[SlotBindingDraft],
    variable_text: str,
    dropped_phrases: Sequence[str],
    shape_draft: ShapeDraft,
    *,
    entities: Iterable[str],
) -> list[SlotBindingDraft]:
    """Open each slot the text names as a breakdown. A span naming two slots opens neither."""
    entities = tuple(entities)
    vocabularies = {
        slot.property_dcid: _slot_vocabulary(slot, shape_draft)
        for slot in shape_draft.slot_keys
        if slot.property_dcid is not None
    }
    axis_of = {slot.property_dcid: slot.axis for slot in shape_draft.slot_keys}
    opened: dict[str, SlotBindingDraft] = {}
    for text in (variable_text, *dropped_phrases):
        for span in breakdown_spans(text, stops=entities):
            named = [
                prop
                for prop, (name, labels) in vocabularies.items()
                if any(_has_word(word, name) for word in span.words)
                and all(_has_word(word, name | labels) for word in span.words)
            ]
            if len(named) == 1 and named[0] not in opened:
                opened[named[0]] = SlotBindingDraft(
                    axis=axis_of[named[0]],
                    property_dcid=named[0],
                    kind="unbound",
                    evidence="requested_all",
                    requested_all_phrase=span.phrase,
                )
    return _with_opened_slots(bindings, opened)


# "per" asks for a slot's values side by side; "per capita" names no slot.
_ASKED_BREAKDOWN_CONNECTIVES = (*BREAKDOWN_CONNECTIVES, ("per",))


def _asked_breakdown_properties(
    state: ResolveState,
    properties: Iterable[str],
    *,
    query_text: str | None,
) -> frozenset[str]:
    """The properties the part asks for as a breakdown: the one whose name covers more of each
    phrase, none on a tie.
    """
    names = {prop: _property_name_words(prop) for prop in properties}
    asked = {
        prop
        for words in _asked_breakdown_words(state, query_text=query_text)
        if (prop := _breakdown_property(words, names)) is not None
    }
    coded = {
        match.code_system
        for qualifier in state.qualifiers or ()
        for match in qualifier.matches
        if match.posted
    }
    return frozenset(asked | (coded & names.keys()))


def _breakdown_property(
    words: AbstractSet[str], names: Mapping[str, AbstractSet[str]]
) -> str | None:
    covered = {prop: sum(_has_word(word, name) for word in words) for prop, name in names.items()}
    most = max(covered.values(), default=0)
    named = [prop for prop, count in covered.items() if count == most]
    return named[0] if most and len(named) == 1 else None


def listed_breakdown_phrases(specs: Sequence[Spec], phrases: Iterable[str]) -> frozenset[str]:
    """Phrases asking for a breakdown every Spec lists. A property with one value splits nothing."""
    properties = {slot.property for spec in specs for slot in spec.definition.identity.slots}
    names = {prop: _property_name_words(prop) for prop in properties}
    split = [
        {fact.property for fact in spec.resolved.open_axis_facts or () if fact.distinct_count > 1}
        for spec in specs
    ]
    listed: set[str] = set()
    for phrase in phrases:
        spans = breakdown_spans(phrase, connectives=_ASKED_BREAKDOWN_CONNECTIVES)
        words = _content_words(phrase)
        if len(spans) != 1 or label_negated_in_text(spans[0].phrase, phrase):
            continue
        prop = _breakdown_property(words, names)
        if (
            prop is not None
            and all(_has_word(word, names[prop]) for word in words)
            and all(prop in listed_by_spec for listed_by_spec in split)
        ):
            listed.add(normalize(phrase))
    return frozenset(listed)


def _asks_unplaced_split(
    state: ResolveState, pick: ShapeDraft, added: ShapeDraft, *, query_text: str | None
) -> bool:
    """Whether the part asks a breakdown that names no flow role and no slot of `added`, so the move
    asks its `split|P` questions.
    """
    held = _slot_properties(added)
    names = {prop: _property_name_words(prop) for prop in held | _slot_properties(pick)}
    return any(
        not names_flow_parties(words) and _breakdown_property(words, names) not in held
        for words in _asked_breakdown_words(state, query_text=query_text)
    )


def _asked_breakdown_words(state: ResolveState, *, query_text: str | None) -> list[frozenset[str]]:
    """Content words of each phrase asking for a slot's values side by side.

    The raw query counts, since extraction can leave "by sector" out of every field. A "by",
    "across" or "per" span counts only where no operation but a rank runs and not over "all"
    members.
    """
    return list(
        _breakdown_words(
            tuple(
                text
                for text in (state.variable, *state.dropped_qualifier_phrases, query_text)
                if text
            ),
            tuple((op.verb, op.over, op.phrase) for op in state.operations),
            tuple(state.entity_texts),
        )
    )


@functools.lru_cache(maxsize=1024)
def _breakdown_words(
    texts: tuple[str, ...],
    operations: tuple[tuple[str, str | None, str], ...],
    entities: tuple[str, ...],
) -> tuple[frozenset[str], ...]:
    ranks_only = all(verb == "rank" for verb, _over, _phrase in operations)
    phrases = [
        _content_words(phrase)
        for verb, over, phrase in operations
        if over == "category" and (verb == "rank" or _names_each(phrase))
    ]
    spans = [
        frozenset(span.words)
        for text in dict.fromkeys(texts)
        for span in breakdown_spans(text, stops=entities, connectives=_ASKED_BREAKDOWN_CONNECTIVES)
        if not label_negated_in_text(span.phrase, text)
        and (_names_each(span.phrase) or (ranks_only and "all" not in _folded_words(span.phrase)))
    ]
    return (*phrases, *spans)


def _property_name_words(prop: str) -> frozenset[str]:
    index = get_index()
    declaration = index.declarations.get(prop)
    plain = index.slot_plain_names.get(prop) or (declaration.plain_name if declaration else "")
    return _content_words(plain) | _content_words(humanize_ref(prop, None))


def _slot_properties(shape: ShapeDraft) -> frozenset[str]:
    return frozenset(slot.property_dcid for slot in shape.slot_keys if slot.property_dcid)


def _content_words(text: str) -> frozenset[str]:
    return frozenset(
        folded
        for token in word_tokens(text)
        if (folded := token.text.casefold()) not in FUNCTION_WORDS
        and folded not in BREAKDOWN_FILLER_NOUNS
    )


def _names_each(phrase: str) -> bool:
    return not {"each", "every"}.isdisjoint(_folded_words(phrase))


def _folded_words(phrase: str) -> frozenset[str]:
    return frozenset(token.text.casefold() for token in word_tokens(phrase))


def _slot_vocabulary(
    slot: SlotKeyDraft, shape_draft: ShapeDraft
) -> tuple[frozenset[str], frozenset[str]]:
    index = get_index()
    graph_labels = shape_draft.value_labels or {}
    values = (shape_draft.slot_taxonomy or {}).get(f"{slot.axis}:{slot.property_dcid}", [])
    labels: list[str] = []
    for value in values:
        if shape_draft.slot_taxonomy_index_sourced:
            if (row := index.code_by_dcid(value)) is not None:
                labels.append(row.label)
        elif (label := graph_labels.get(value)) is not None:
            labels.append(
                without_property_suffix(label, graph_labels.get(slot.property_dcid or ""))
            )

    return _content_words(slot_name(slot)), frozenset().union(*map(_content_words, labels))


def _has_word(word: str, words: AbstractSet[str]) -> bool:
    return any(word in plural_forms(name) for name in words)


def _only_code(state: ResolveState) -> SeriesCodeMembers | None:
    code = state.source_code
    if code is None or not names_only_code(state.variable, code.code):
        return None
    return code


def _pins_on_code(state: ResolveState, admissible: Sequence[ShapeDraft]) -> bool:
    """Whether the part writes only its publisher code and leaves Jev nothing to read in the bind,
    so the quantity read can be skipped.
    """
    return (
        len(admissible) == 1
        and _only_code(state) is not None
        and not state.dropped_qualifier_phrases
        and not state.unclaimed
    )


def _bind_variable(state: ResolveState, shapes: Sequence[ShapeDraft]) -> str:
    """The phrase the bind model reads: the graph name of a bare publisher code's aggregate, in
    place of an opaque code.
    """
    code = _only_code(state)
    if code is None:
        return state.variable
    named = [
        (len(arcs.get("observationProperties", {}).get("nodes", [])), name)
        for shape in shapes
        for dcid, arcs in (shape.sv_arc_facts or {}).items()
        if dcid in code.dcids and (name := read_name(arcs, dcid)) is not None
    ]
    return min(named)[1] if named else state.variable


@dataclass(frozen=True, slots=True)
class _BasisMove:
    """A basis sibling the policies elected, checked again against the pick's drafts."""

    source: int
    sibling: int
    pick: int
    drafts: tuple[SlotBindingDraft, ...]


_ShapeRead = tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...], tuple[QualifierTie, ...]]

_STEP_POLICIES: tuple[PolicyName, ...] = tuple(p for p in POLICY_ORDER if p != "default_dataset")
"""Every house policy but `default_dataset`: only the step after the election moves a part to the
house dataset.
"""


@dataclass(frozen=True, slots=True)
class _Seat:
    """The shape the election answers on, whether on the binder's menu or seated after it."""

    shape: ShapeDraft
    index: int
    read: _ShapeRead


@dataclass(kw_only=True)
class _HousePolicyStep:
    """A part's house-policy step over a binder's pool, whose first index is the pick.

    Basis siblings sit at pool indices after the menu. One joins only when it holds the pick's
    drafts and its source holds what the binder recognised. The binder reads a choice of its menu
    alone, so an elected sibling stands as its source and the move is recorded.
    """

    shapes: Sequence[ShapeDraft]
    frame: Frame
    admitted_qualifiers: Sequence[Sequence[QualifierMatch]]
    availability: Sequence[bool | None]
    code_index: CodeIndex
    basis_entries: Sequence[Entry] = ()
    undirected_axis: RoleAxis | None = None
    siblings: Sequence[ShapeDraft] = ()
    read_sibling: Callable[[ShapeDraft], tuple[_ShapeRead, bool | None]] | None = None
    named_values: frozenset[str] = frozenset()
    breakdowns: Sequence[frozenset[str]] = ()
    calls: int = 0
    basis_move: _BasisMove | None = None
    sibling_reads: dict[int, tuple[_ShapeRead, bool | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _facts: dict[int, ShapeFacts] = field(default_factory=dict, init=False, repr=False)
    _families: dict[int, str | None] = field(default_factory=dict, init=False, repr=False)
    _contexts: dict[frozenset[int], Context] = field(default_factory=dict, init=False, repr=False)

    def __call__(
        self,
        pool: PolicyPool,
        *,
        ratings: Mapping[int, float] | None = None,
        holds: Mapping[int, bool] | None = None,
        drafts: Sequence[SlotBindingDraft] | None = None,
    ) -> PolicyChoice:
        self.calls += 1
        self.basis_move = None
        pick = pool.measuring[0]
        drafted = drafts or ()
        kept = tuple(pool.measuring)
        joined: dict[int, int] = {}
        variants: tuple[int, ...] = ()
        if holds is not None and drafts is not None:
            joined = self._joining(kept, holds)
            variants = self._basis_variants(pool.measuring)
            holds = {
                **holds,
                **{
                    k: holds_mentioned_values(self.shapes[pick], self.shape(k), drafts)
                    for k in (*joined, *variants)
                },
            }

        def beside(values: Mapping[int, float] | None) -> Mapping[int, float] | None:
            if values is None:
                return None
            return {**values, **{k: values[i] for k, i in joined.items() if i in values}}

        measuring = (*kept, *variants, *joined)
        choice = apply_house_policies(
            self._facts_of(measuring),
            PolicyPool(
                measuring=measuring,
                election=beside(pool.election),
                measures=beside(pool.measures),
            ),
            self._context(measuring),
            chosen=pick,
            ratings=beside(ratings),
            holds=holds,
            reported=range(self.menu),
            policies=_STEP_POLICIES,
        )
        survivor = choice.survivor
        if survivor in joined:
            self.basis_move = _BasisMove(
                source=joined[survivor], sibling=survivor, pick=pick, drafts=tuple(drafted)
            )
            survivor = joined[survivor]
        return PolicyChoice(
            survivor=survivor,
            fired=choice.fired,
            dropped=frozenset(i for i in choice.dropped if i < self.menu and i != survivor),
            facts=choice.facts,
        )

    @property
    def menu(self) -> int:
        return len(self.shapes)

    def shape(self, index: int) -> ShapeDraft:
        return self.shapes[index] if index < self.menu else self.siblings[index - self.menu]

    def chooses_on(
        self, indices: Sequence[int], axis: str, *, policies: Sequence[PolicyName] | None = None
    ) -> bool:
        return chooses_on(
            self._facts_of(indices),
            self._context(indices),
            axis,
            policies=_STEP_POLICIES if policies is None else policies,
        )

    def _joining(self, pool: Sequence[int], holds: Mapping[int, bool]) -> dict[int, int]:
        """Each sibling joining `pool`, with its source: the first pool shape of its families that
        the binder reports as holding.
        """
        joined: dict[int, int] = {}
        for k, sibling in enumerate(self.siblings, start=self.menu):
            source = next((i for i in pool if self._family(i) in sibling.basis_of), None)
            if source is None or not (source == pool[0] or holds.get(source, False)):
                continue
            if k not in self.sibling_reads and self.read_sibling is not None:
                self.sibling_reads[k] = self.read_sibling(sibling)
            joined[k] = source
        return joined

    def _basis_variants(self, pool: Sequence[int]) -> tuple[int, ...]:
        pick = pool[0]
        facts = self._facts_of(range(self.menu))
        admitted = {(m.code_system, m.code_dcid) for m in self.qualifiers_of(pick)}
        denominator = stated_reading(self.shapes[pick]).denominator
        return tuple(
            k
            for k in range(self.menu)
            if k not in pool
            and differ_on_basis(facts[pick], facts[k]) is not None
            and stated_reading(self.shapes[k]).denominator == denominator
            and {(m.code_system, m.code_dcid) for m in self.qualifiers_of(k)} == admitted
        )

    def _family(self, index: int) -> str | None:
        if index not in self._families:
            self._families[index] = _family_ref(self.shapes[index])
        return self._families[index]

    def qualifiers_of(self, index: int) -> Sequence[QualifierMatch]:
        if index < self.menu:
            return self.admitted_qualifiers[index] if self.admitted_qualifiers else ()
        read = self.sibling_reads.get(index)
        return read[0][0] if read is not None else ()

    def _available(self, index: int) -> bool | None:
        if not self.availability:
            return None
        if index < self.menu:
            return self.availability[index]
        read = self.sibling_reads.get(index)
        return read[1] if read is not None else None

    def _facts_of(self, indices: Sequence[int]) -> tuple[ShapeFacts, ...]:
        unread = [i for i in dict.fromkeys(indices) if i not in self._facts]
        if unread:
            shapes = [*self.shapes, *self.siblings]
            availability = [self._available(i) for i in range(len(shapes))]
            facts = shape_facts(shapes, availability, unread, code_index=self.code_index)
            self._facts.update((f.index, f) for f in facts)
        return tuple(self._facts[i] for i in indices)

    def wanted_dataset(
        self,
        seat: _Seat,
        beside: Sequence[str],
        *,
        breakdowns: Collection[str] = (),
        menu: Sequence[int] = (),
    ) -> str | None:
        menu = [i for i in dict.fromkeys(menu) if i != seat.index]
        (own,) = shape_facts([seat.shape], [], [0], code_index=self.code_index)
        datasets = (*own.datasets, *(d for f in self._facts_of(menu) for d in f.datasets), *beside)
        asked = frozenset(breakdowns).union(
            *(self.breakdowns[i] for i in (seat.index, *menu) if i < len(self.breakdowns))
        )
        return context_of(
            self.frame,
            [seat.read[0], *(self.qualifiers_of(i) for i in menu)],
            range(len(menu) + 1),
            wanted_datasets=self.code_index.house_defaults(),
            case_systems=self.code_index.house_case_systems(),
            pool_datasets=tuple(dict.fromkeys(datasets)),
            basis_entries=self.basis_entries,
            undirected_axis=self.undirected_axis,
            named_values=self.named_values,
            breakdown_systems=asked,
        ).wanted_dataset

    def _context(self, pool: Sequence[int]) -> Context:
        key = frozenset(pool)
        if key not in self._contexts:
            self._contexts[key] = self._context_over(
                pool, tuple(dict.fromkeys(d for f in self._facts_of(pool) for d in f.datasets))
            )
        return self._contexts[key]

    def _context_over(self, pool: Sequence[int], datasets: Sequence[str]) -> Context:
        return context_of(
            self.frame,
            [self.qualifiers_of(i) for i in range(max(pool) + 1)],
            pool,
            wanted_datasets=self.code_index.house_defaults(),
            case_systems=self.code_index.house_case_systems(),
            pool_datasets=datasets,
            basis_entries=self.basis_entries,
            undirected_axis=self.undirected_axis,
            named_values=self.named_values,
            breakdown_systems=frozenset().union(
                *(self.breakdowns[i] for i in pool if i < len(self.breakdowns))
            ),
        )


def _elected_index(state: ResolveState) -> int:
    """The menu index of the elected reading: the first shape stating the model's reading in menu
    rank, among policy survivors.

    A stand-in's replayed election takes it outright, since rank could pick a shape its probe read
    empty.
    """
    if state.replayed_index is not None:
        return state.replayed_index
    bind_result = state.bind_result
    if state.declined is not None:
        return bind_result.chosen_shape_index
    pool, choice = _elected_pool(state)
    return rank_elected(
        state.capped_shapes,
        bind_result,
        availability=state.menu_availability,
        among=frozenset(pool.measuring) - choice.dropped,
    )


def _elected_pool(state: ResolveState) -> tuple[PolicyPool, PolicyChoice]:
    """Raises `PolicyContractError` for a bind that states no policy pool and choice."""
    decision = state.bind_decision
    if decision is None or decision.policy_pool is None or decision.policy_choice is None:
        raise PolicyContractError("the elected bind states no policy pool")
    return decision.policy_pool, decision.policy_choice


def _log_bind_decision(state: ResolveState, decision: BindResult | None) -> None:
    """One `bind_decision` line per bind call."""
    pool = decision.policy_pool if decision is not None else None
    choice = decision.policy_choice if decision is not None else None
    output = decision.output if decision is not None else None
    record = {
        "part": state.variable_index,
        "pass": state.pool,
        "binder": decision.binder if decision is not None else state.binder.name,
        "menu": [shape.shape_id for shape in state.capped_shapes],
        "chosen": pool.measuring[0] if pool is not None else None,
        "elected": choice.survivor if choice is not None else None,
        "answered": _elected_index(state) if choice is not None else None,
        "pool": list(pool.measuring) if pool is not None else [],
        "fired": list(choice.fired) if choice is not None else [],
        "ratings": [r.model_dump() for r in output.measuring] if output is not None else None,
        "scores": dict(decision.scores) if decision is not None else {},
        "verdicts": _logged_verdicts(state),
        "facts": [asdict(f) for f in choice.facts] if choice is not None else [],
        "undirected_axis": state.undirected_axis,
        "undirected_rule": state.undirected.rule if state.undirected is not None else None,
        "refused": decision is None,
    }
    logger.info("bind_decision %s", json.dumps(record, separators=(",", ":")))


def _logged_verdicts(state: ResolveState) -> list[dict[str, str]]:
    spans = state.named_measures
    words = [state.variable[slice(*span.occurrences[0])] for span in spans]
    return [
        dict(zip(words, verdicts, strict=True))
        if (verdicts := state.measure_verdicts.get(shape.shape_id)) is not None
        else {}
        for shape in state.capped_shapes
        if spans
    ]


async def _bind_on_code(
    state: ResolveState, request: BindRequest, *, policies: _HousePolicyStep
) -> tuple[BindResult, dict | None]:
    """Bind on the publisher code without a model call.

    A raise before the house policies ran falls back to the binder; one after breaks the policy
    contract (`PolicyContractError`).
    """
    try:
        return code_pinned_bind(request), None
    except Exception as exc:
        if policies.calls:
            raise PolicyContractError(
                "the code-pinned bind raised after the house policies ran"
            ) from exc
        logger.error(
            "code-pinned bind raised for %r; asking the binder", state.variable, exc_info=exc
        )
    return await state.binder.bind(request, llm=state.llm)


async def _phase_bind(state: ResolveState) -> RegionResult | None:
    """Run one choose-and-bind call through the part's binder, or return a terminal result.

    The house policies must run exactly once on a reply that elects a shape; any breach of that
    contract is logged and refuses `variable_not_resolved`. An ask naming a refused reading stands
    that reading in.
    """
    menu = state.capped_shapes
    state.bind_menu_size = len(menu)
    await read_held_families([*menu, *state.basis_siblings])
    per_shape, availability, candidate_menus, state.binding_elsewhere = _initial_bind_menu(
        state, menu
    )
    series = series_at_places(state) if names_a_place(state) else None
    _apply_bind_menu(state, per_shape, availability)
    admitted_qualifiers = [matches for matches, _ties, _unheld in per_shape]
    admitted_ties = [ties for _matches, ties, _unheld in per_shape]
    withheld_measure_axes = frozenset(
        axis.axis for axis in get_measure_index().axes if axis.kind == "constraint"
    )
    availability = state.menu_availability

    def read_sibling(shape: ShapeDraft) -> tuple[_ShapeRead, bool | None]:
        available = None if series is None else has_data_where_asked(state, shape, series=series)
        return _shape_qualifiers(state, shape), available

    variable = _bind_variable(state, menu)
    query_text = state.query_text
    policies = _HousePolicyStep(
        shapes=state.capped_shapes,
        frame=state.frame,
        admitted_qualifiers=admitted_qualifiers,
        availability=availability,
        code_index=get_index(),
        basis_entries=state.scope_selection.entries_on("measure_basis"),
        undirected_axis=state.undirected_axis,
        siblings=state.basis_siblings,
        read_sibling=read_sibling,
        named_values=frozenset().union(
            *(
                measure_values_named(text, get_measure_index())
                for text in (variable, *state.unclaimed)
            )
        ),
        breakdowns=[
            _asked_breakdown_properties(state, _slot_properties(shape), query_text=query_text)
            for shape in menu
        ],
    )
    request = BindRequest(
        variable=variable,
        shapes=menu,
        admitted_qualifiers=admitted_qualifiers,
        admitted_ties=admitted_ties,
        withheld_measure_axes=withheld_measure_axes,
        dropped_qualifier_phrases=tuple(state.dropped_qualifier_phrases),
        candidate_menus=candidate_menus if any(candidate_menus) else (),
        nominated_words=[_nominated_words(state, shape) for shape in menu],
        frame=state.frame,
        refused=state.interpretations.refused_on_pinned,
        availability=availability,
        query_text=state.query_text or state.bind_query or state.role_query,
        apply_policies=policies,
        policy_chooses_on=policies.chooses_on,
        part=state.variable_index,
        pool=state.pool,
    )
    t0 = now_ms()
    bind_result: _UniversalBindOutput
    _bind_usage: dict | None = None
    jev_ms: int | None = None
    code = state.source_code
    bind_call = (
        _bind_on_code(state, request, policies=policies)
        if state.code_pinned
        and code is not None
        and not state.basis_siblings
        and binds_on_code(request, members=code.dcids)
        else state.binder.bind(request, llm=state.llm)
    )
    bind_task = asyncio.create_task(bind_call)
    refused = False
    breach: str | None = None
    try:
        try:
            decision, _bind_usage = await bind_task
            state.bind_decision = decision
            jev_ms = decision.jev_ms
            bind_result = decision.output
        except LLMOutputRefused as exc:
            # A schema-refused answer bound nothing. Gemini leaves it unparsed, which would
            # otherwise read as an infrastructure failure.
            logger.info("bind answer refused at parse for %r: %s", state.variable, exc)
            # The error is not kept: its traceback refers to this frame.
            refused, _bind_usage = True, exc.usage
            if policies.calls:
                breach = f"house policies ran {policies.calls} times on a refusal"
        except PolicyContractError as exc:
            breach = str(exc)
        else:
            elects = not bind_result.ask and 0 <= bind_result.chosen_shape_index < len(menu)
            if policies.calls != int(elects):
                breach = (
                    f"house policies ran {policies.calls} times on a bind call that "
                    f"{'elects' if elects else 'elects no'} shape"
                )
            elif elects and (decision.policy_pool is None or decision.policy_choice is None):
                breach = "the bind elects a shape and states no policy pool"
            elif elects:
                chosen = bind_result.chosen_shape_index
                seat = _Seat(shape=menu[chosen], index=chosen, read=per_shape[chosen])
                try:
                    if policies.basis_move is not None:
                        bind_result, seat = _answer_on_basis_sibling(
                            state, bind_result, policies, seat, series=series
                        )
                    bind_result = await _house_dataset_step(
                        state,
                        bind_result,
                        request,
                        policies,
                        seat,
                        series=series,
                        query_text=query_text,
                    )
                except PolicyContractError as exc:
                    breach = str(exc)
        if breach is None and not refused:
            state.bind_result = bind_result
            await elect_reply(state, bind_result.chosen_shape_index)
            bind_result = state.bind_result
    finally:
        state.basis_siblings = []
        if not bind_task.done():
            bind_task.cancel()
            await asyncio.gather(bind_task, return_exceptions=True)
        # A failed task holds its error, whose traceback refers to this frame.
        del bind_task
    bind_ms = now_ms() - t0
    # Jev requests book apart as `jev_bind`, so no millisecond is counted twice.
    if jev_ms is None:
        state.timing.pop("jev_bind", None)
    else:
        state.timing["jev_bind"] = min(jev_ms, bind_ms)
    state.timing["bind"] = bind_ms - state.timing.get("jev_bind", 0)
    if breach is None:
        _log_bind_decision(state, None if refused else state.bind_decision)
    if breach is not None:
        logger.error(
            "part %r: the binder broke the house-policy contract: %s", state.variable, breach
        )
        return state.no_data(
            "variable_not_resolved", llm_usage=sum_usage(state.var_usage, _bind_usage)
        )
    if refused:
        state.warnings.append(
            Warning(
                code=DEGENERATE_BINDING_DETECTED,
                severity="warn",
                message=(
                    "the binding the search drafted named no value, so the question was "
                    "not resolved."
                ),
            )
        )
        return state.no_data(
            "variable_not_resolved", llm_usage=sum_usage(state.var_usage, _bind_usage)
        )
    _var_usage = state.var_usage = sum_usage(state.var_usage, _bind_usage)

    nearest = (
        state.interpretations.nearest_refused(bind_result.nearest_refused_index)
        if bind_result.ask
        else None
    )
    if bind_result.ask and (
        held := await _held_instead_refusal(state, nearest=nearest, llm_usage=_var_usage)
    ):
        return held
    if nearest is not None:
        _stand_in_declined(state, nearest)
    elif not state.capped_shapes:
        return _refusal_before_bind(state, llm_usage=_var_usage)
    declined = nearest is None and (
        bool(bind_result.ask) or not 0 <= bind_result.chosen_shape_index < len(state.capped_shapes)
    )
    if declined:
        if unelected := _unelected_qualifiers(state):
            return state.no_data(
                "qualifier_not_bound",
                unbound_qualifiers=unelected,
                llm_usage=_var_usage,
                no_measure_matched=True,
            )
        return _declined_terminal(state, llm_usage=_var_usage)
    return None


async def elect_reply(state: ResolveState, index: int) -> None:
    """Make the kept reply elect the menu shape at `index`.

    Another index grounds the drafts as the binder wrote them, and stray values replace the last
    election's requirements before settlement can judge them.
    """
    output = state.bind_result
    if index != output.chosen_shape_index:
        drafted = output.bindings if output.drafted is None else output.drafted
        output = output.model_copy(
            update={
                "chosen_shape_index": index,
                "bindings": grounded_drafts(list(drafted), state.capped_shapes[index]),
            }
        )
    output, stray = split_stray_bindings(output, state.capped_shapes)
    previous = state.stray_requirements
    state.bind_result = output
    state.stray_drafts = stray
    state.stray_requirements = await _stray_requirements(state, stray) if stray else ()
    requirements = tuple(r for r in state.requirements if r not in previous)
    for requirement in state.stray_requirements:
        requirements = with_requirement(requirements, requirement)
    state.requirements = requirements


def _write_menu(state: ResolveState, menu: Sequence[ShapeDraft]) -> None:
    """Seat `menu` on the part: the shapes the bind reads (`ResolveState.capped_shapes`)
    and the admissible readings. The menu the prune seats takes it (`_prune_and_rank`),
    and so does a menu with a shape seated after the binder's (`_take_seat`)."""
    state.capped_shapes = list(menu)
    state.interpretations = replace(
        state.interpretations,
        admissible=tuple(Interpretation(shape=shape) for shape in menu),
    )


def _initial_bind_menu(
    state: ResolveState, menu: Sequence[ShapeDraft]
) -> tuple[
    list[_ShapeRead], list[bool | None], list[tuple[CandidateMenu, ...]], BindingElsewhere | None
]:
    series = series_at_places(state) if names_a_place(state) else None
    reads, availability = _read_bind_menu(state, menu, series=series)
    candidates = [_candidate_menus(state, shape) for shape in menu]
    return reads, availability, candidates, state.binding_elsewhere


def _read_bind_menu(
    state: ResolveState, menu: Sequence[ShapeDraft], *, series: SeriesReader | None
) -> tuple[list[_ShapeRead], list[bool | None]]:
    reads = [_shape_qualifiers(state, shape) for shape in menu]
    availability = (
        []
        if series is None
        else [has_data_where_asked(state, shape, series=series) for shape in menu]
    )
    return reads, availability


def _apply_bind_menu(
    state: ResolveState, reads: list[_ShapeRead], availability: list[bool | None]
) -> None:
    state.admitted_qualifiers = merge_lists(matches for matches, _ties, _unheld in reads)
    state.admitted_ties = merge_lists(ties for _matches, ties, _unheld in reads)
    state.menu_availability = availability


def _answer_on_basis_sibling(
    state: ResolveState,
    output: _UniversalBindOutput,
    step: _HousePolicyStep,
    seat: _Seat,
    *,
    series: SeriesReader | None,
) -> tuple[_UniversalBindOutput, _Seat]:
    """Answer on the basis sibling the policies elected, if that still elects the shape it joined
    beside.

    Raises `PolicyContractError` when the sibling lacks a value the phrase names.
    """
    move = step.basis_move
    assert move is not None
    if output.chosen_shape_index != move.source:
        return output, seat
    sibling = step.shape(move.sibling)
    known = step.sibling_reads.get(move.sibling)
    read = known[0] if known is not None else _shape_qualifiers(state, sibling)
    moved = _take_seat(
        state,
        output,
        sibling,
        read=read,
        source=move.source,
        fired=(),
        drafts=output.bindings,
        judged=(step.shape(move.pick), move.drafts),
        series=series,
    )
    return moved, _Seat(shape=sibling, index=moved.chosen_shape_index, read=read)


def _take_seat(
    state: ResolveState,
    output: _UniversalBindOutput,
    target: ShapeDraft,
    *,
    read: _ShapeRead,
    source: int,
    fired: Sequence[PolicyName],
    drafts: Sequence[SlotBindingDraft],
    judged: tuple[ShapeDraft, Sequence[SlotBindingDraft]] | None = None,
    reading: _MenuReading | None = None,
    series: SeriesReader | None,
) -> _UniversalBindOutput:
    """Answer on `target` in place of the shape at `source`: the one writer of every seat a house
    policy moves to after the bind.

    Raises `PolicyContractError`, leaving the part unchanged, when `target` lacks a value the phrase
    names.
    """
    pool, choice = _elected_pool(state)
    decision = state.bind_decision
    assert decision is not None
    menu = state.capped_shapes
    on_menu = next((i for i, shape in enumerate(menu) if shape is target), None)
    seat = len(menu) if on_menu is None else on_menu
    shapes = menu if on_menu is not None else [*menu, target]
    on_bind_menu = state.bind_menu_size is not None and seat < state.bind_menu_size
    redraft = decision.redraft if on_bind_menu else None
    if redraft is not None:
        moved = output.model_copy(
            update={
                "chosen_shape_index": seat,
                "bindings": list(redraft(seat)),
                "unplaced": still_unplaced(output.unplaced, read[0]),
            }
        )
    else:
        moved = reelect(
            output.model_copy(update={"bindings": list(drafts)}),
            PolicyChoice(survivor=seat, fired=(), dropped=frozenset(), facts=()),
            shapes,
            [read[0] if i == seat else () for i in range(len(shapes))],
            judged=judged,
        )
    if reading is not None:
        _write_menu_reading(state, reading)
    if on_menu is None:
        _write_menu(state, shapes)
        _apply_bind_menu(state, *_read_bind_menu(state, state.capped_shapes, series=series))
    election = pool.election
    state.bind_decision = replace(
        decision,
        policy_pool=PolicyPool(
            measuring=pool.measuring if seat in pool.measuring else (*pool.measuring, seat),
            election=None if election is None else {**election, seat: election.get(source, 0.0)},
        ),
        policy_choice=replace(
            choice,
            survivor=seat,
            fired=tuple(dict.fromkeys((*choice.fired, *fired))),
            dropped=(choice.dropped | {source}) - {seat},
        ),
    )
    return moved.model_copy(
        update={
            "also_plausible": None
            if moved.also_plausible is None
            else [i for i in moved.also_plausible if i != seat]
        }
    )


async def _house_dataset_step(
    state: ResolveState,
    output: _UniversalBindOutput,
    request: BindRequest,
    step: _HousePolicyStep,
    seat: _Seat,
    *,
    series: SeriesReader | None,
    query_text: str | None,
) -> _UniversalBindOutput:
    """Answer on a shape of the house rule's dataset, the one point where a part changes dataset by
    that rule.

    The candidate must pass the prune's chain, have the drafted values and have data under the
    bindings it would use. The move stands only when every `split|P` and `narrow|P` answer is under
    `MOVE_BELOW`; an unanswered question keeps the elected shape.
    """
    pool, choice = _elected_pool(state)
    menu = state.capped_shapes
    scope = state.scope
    on_menu, rows = _house_dataset_named(
        state,
        seat,
        step,
        query_text=query_text,
        shapes=menu,
        allowed=None if scope is None else scope.allowed,
        survivors=[i for i in pool.measuring if i not in choice.dropped],
    )
    if not on_menu and not rows:
        return output
    found = [menu[i].shape_id for i in on_menu]
    record: dict[str, object] = {
        "part": state.variable_index,
        "pass": state.pool,
        "pick": seat.shape.shape_id,
        "rows": [row.dcid for row in rows],
        "derived": found,
        "standing": None,
        "added": None,
        "verdict": None,
        "binder": None,
        "moved": False,
    }
    if on_menu:
        record["menu"] = list(on_menu)
    candidate, reading = _standing(
        state, seat, [menu[i] for i in on_menu], output.bindings, query_text=query_text
    )
    lost = DegradedReads()
    try:
        if candidate is None and rows:
            derived, lost = await _derive_house_shapes(state, seat.shape, rows)
            found.extend(shape.shape_id for shape in derived)
            candidate, reading = _standing(
                state,
                seat,
                [shape for shape in derived if same_reading(seat.shape, shape)],
                output.bindings,
                query_text=query_text,
            )
        if candidate is None or reading is None:
            _log_house_dataset_seat(record)
            return output
        standing = candidate.shape
        record["standing"] = standing.shape_id
        jev = _jev_of(state)
        judged = await _judge_move(
            state,
            seat.shape,
            candidate,
            variable=request.variable,
            query_text=request.query_text,
            jev=jev,
        )
        record["move_slots"] = [prop for prop, _label in _house_move_slots(seat.shape, standing)]
        record["verdict"] = _move_verdict(judged)
        if judged is not None:
            record["nouls"] = judged.nouls
            if (call := judged.call()) is not None:
                record["decision"] = call
            state.var_usage = sum_usage(state.var_usage, judged.usage())
        if record["verdict"] != "move":
            _log_house_dataset_seat(record)
            return output
        record["added"] = standing.shape_id
        decision = state.bind_decision
        record["binder"] = jev.name if jev is not None else decision.binder if decision else None
        try:
            # Drop the values the new dataset lacks from both the grounded and the written drafts,
            # since the re-draft reads the latter.
            held = output.model_copy(
                update={
                    "bindings": held_on_move(seat.shape, standing, output.bindings),
                    "drafted": None
                    if output.drafted is None
                    else held_on_move(seat.shape, standing, output.drafted),
                }
            )
            moved = _take_seat(
                state,
                held,
                standing,
                read=candidate.read,
                source=seat.index,
                fired=("default_dataset",),
                drafts=held.bindings,
                reading=reading,
                series=series,
            )
        except PolicyContractError:
            record["error"] = "policy_contract"
            _log_house_dataset_seat(record)
            raise
        record["moved"] = True
        _log_house_dataset_seat(record)
        return moved
    finally:
        # The derivation's reads reach the part either way, since a lost one may have kept a shape
        # from standing.
        carry(lost, consulted=record["moved"] is True)


def _standing(
    state: ResolveState,
    seat: _Seat,
    candidates: Sequence[ShapeDraft],
    bindings: Sequence[SlotBindingDraft],
    *,
    query_text: str | None,
) -> tuple[_HouseCandidate | None, _MenuReading | None]:
    """The first candidate that stands beside the seat, with the part's reading in their
    vocabularies, or `None`.

    When the seat lacks data in the years asked, a candidate's lack is treated as unknown.
    """
    if not candidates:
        return None, None
    reading = _menu_reading(state, candidates, query_text=query_text)
    at_places = _beside_the_seat(series_at_places(state), seat.shape)
    kept = {
        shape.shape_id
        for shape in _kept_beside(state, seat.shape, candidates, reading.query, at_places)
    }
    for shape in candidates:
        if shape.shape_id not in kept or not holds_values_on_its_slots(seat.shape, shape, bindings):
            continue
        candidate = _HouseCandidate.of(state, shape, reading.query)
        if _serves_moved_reading(at_places, seat.shape, candidate, bindings):
            return candidate, reading
    return None, reading


def _serves_moved_reading(
    at_places: SeriesReader,
    pick: ShapeDraft,
    candidate: _HouseCandidate,
    bindings: Sequence[SlotBindingDraft],
) -> bool:
    """Reject a candidate with unknown coverage only when its broader shape has data at the places."""
    bound = at_places(candidate.shape, bindings=_moved_bindings(pick, candidate, bindings))
    if bound is None:
        return at_places(candidate.shape) is not True
    return bound


def _moved_bindings(
    pick: ShapeDraft, candidate: _HouseCandidate, bindings: Sequence[SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """The values the candidate would answer with: saved drafts, then codes its vocabulary reads,
    then open-slot defaults.
    """
    added = candidate.shape
    held = held_on_move(pick, added, bindings)
    bound = {d.property_dcid for d in held if d.kind in ("value", "set")}
    matches, ties, _unheld = candidate.read
    tied = {row.code_system for tie in ties for row in tie.rows}
    index = get_index()
    read: list[SlotBindingDraft] = []
    for slot in added.slot_keys:
        prop = slot.property_dcid
        if prop is None or prop in bound or prop in tied:
            continue
        codes = list(dict.fromkeys(m.code_dcid for m in matches if m.code_system == prop))
        if not codes and (default := _open_default(index.declarations.get(prop))) is not None:
            codes = [default]
        if codes:
            read.append(
                SlotBindingDraft(
                    axis=slot.axis,
                    property_dcid=prop,
                    kind="value" if len(codes) == 1 else "set",
                    value_dcids=codes,
                )
            )
    return [*held, *read]


@dataclass(frozen=True, slots=True)
class _HouseCandidate:
    """A house-dataset shape standing beside the elected one, read once for every use."""

    shape: ShapeDraft
    read: _ShapeRead

    @classmethod
    def of(cls, state: ResolveState, shape: ShapeDraft, query: _QueryQualifiers) -> _HouseCandidate:
        return cls(shape=shape, read=_shape_qualifiers(state, shape, query=query))


def _house_dataset_rows(
    state: ResolveState,
    seat: _Seat,
    step: _HousePolicyStep,
    *,
    query_text: str | None,
    shapes: Sequence[ShapeDraft],
    allowed: AbstractSet[str] | None = None,
) -> tuple[StatVarRow, ...]:
    _menu, rows = _house_dataset_named(
        state, seat, step, query_text=query_text, shapes=shapes, allowed=allowed, menu=False
    )
    return rows


def _house_dataset_named(
    state: ResolveState,
    seat: _Seat,
    step: _HousePolicyStep,
    *,
    query_text: str | None,
    shapes: Sequence[ShapeDraft],
    allowed: AbstractSet[str] | None = None,
    menu: bool = True,
    survivors: Sequence[int] = (),
) -> tuple[tuple[int, ...], tuple[StatVarRow, ...]]:
    """The house rule's dataset's menu shapes, else rows to derive, where it differs from the
    elected shape's.

    A menu shape outside the binder's pool counts by its dataset alone, since its admitted codes
    would recast the question.
    """
    index = step.code_index
    pick = seat.shape
    house = tuple(dict.fromkeys(index.house_defaults().values()))
    own = set(shape_part_datasets(pick, index))
    if own.isdisjoint(house):
        return (), ()
    others = [dataset for dataset in house if dataset not in own]
    pooled: dict[str, list[int]] = {}
    for i in survivors if menu else ():
        if i != seat.index:
            for dataset in shape_part_datasets(shapes[i], index):
                pooled.setdefault(dataset, []).append(i)
    # A shape of another reading, such as a grant equivalent beside a flow, leaves the dataset to
    # derive.
    family = shape_family(pick)
    held: dict[str, list[int]] = {}
    for i, shape in enumerate(shapes if family is not None else ()):
        other = shape_family(shape)
        if (
            other is None
            or family is None
            or other.five_tuple != family.five_tuple
            or not same_reading(pick, shape)
        ):
            continue
        for dataset in shape_part_datasets(shape, index):
            held.setdefault(dataset, []).append(i)
    on_menu = {
        dataset: indices
        for dataset in others
        if (
            indices := list(
                dict.fromkeys([*pooled.get(dataset, ()), *(held.get(dataset, ()) if menu else ())])
            )
        )
    }
    rows: dict[str, tuple[StatVarRow, ...]] = {}
    if family is not None:
        catalogue = current_catalogue()
        rows = {
            dataset: published
            for dataset in others
            if dataset not in held
            and (allowed is None or dataset in allowed)
            and (
                published := house_family_rows(
                    family.five_tuple, dataset, catalogue=catalogue, index=index
                )
            )
        }
    if not rows and not on_menu:
        return (), ()
    properties = {
        prop
        for published in rows.values()
        for row in published
        for prop in index.family_by_dcid[row.dcid].properties
    }
    properties |= {
        prop
        for indices in on_menu.values()
        for i in indices
        for prop in _slot_properties(shapes[i])
    }
    breakdowns = _asked_breakdown_properties(state, properties, query_text=query_text)
    if seat.index >= len(step.breakdowns):
        breakdowns |= _asked_breakdown_properties(
            state, _slot_properties(pick), query_text=query_text
        )
    wanted = step.wanted_dataset(
        seat,
        tuple(dict.fromkeys([*rows, *on_menu])),
        breakdowns=breakdowns,
        menu=[i for indices in on_menu.values() for i in indices if i in survivors],
    )
    if wanted is None or wanted in own:
        return (), ()
    return tuple(on_menu.get(wanted, ())), rows.get(wanted, ())


async def _derive_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> tuple[list[ShapeDraft], DegradedReads]:
    scope = state.scope
    shapes, lost = await _derived_house_shapes(state, pick, rows)
    # A derived shape of an excluded dataset leaves, as a recalled one does.
    excludes = scope is not None and any(m.polarity == "exclude" for m in scope.mentions)
    applied = scope if scope is not None and (scope.named or excludes) else None
    derived = _dataset_candidates(shapes, applied)
    return [_shape_with_taxonomy(shape) for shape in derived], lost


async def _derived_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> tuple[list[ShapeDraft], DegradedReads]:
    """Shapes derived from `rows` and a separate record of swallowed reads. A failed derivation
    gives none and notes a lost read.
    """
    with recording_degraded_reads(detached=True) as lost:
        derived = await _derive_held_house_shapes(state, pick, rows)
    if isinstance(derived, Exception):
        note_degraded_read("house dataset derivation", unfinished=may_answer_later(derived))
        return [], lost
    return derived, lost


async def _derive_held_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> list[ShapeDraft] | Exception:
    candidates = [
        DetectedSV(
            dcid=row.dcid,
            score=pick.representative_score or 0.0,
            type_of="StatisticalVariable",
            sentence=None,
            rival=True,
        )
        for row in rows
    ]
    try:
        shapes = await _derive_pool(state, candidates, timings=PhaseTimings())
    except (RoleSignatureError, *_UPSTREAM_FAILURES) as exc:
        logger.warning(
            "part %r: no shape derived for the house default rows %s: %s",
            state.variable,
            [row.dcid for row in rows],
            exc,
        )
        return exc
    index = get_index()
    families = {id(family) for row in rows if (family := index.family_by_dcid.get(row.dcid))}
    derived = [shape for shape in shapes if id(shape_family(shape)) in families]
    await read_held_families(derived)
    return derived


def _beside_the_seat(at_places: SeriesReader, pick: ShapeDraft) -> SeriesReader:
    """If `pick` is confirmed to lack data, treat a candidate's negative result as unknown too."""
    if at_places(pick) is not False:
        return at_places

    def read(
        shape: ShapeDraft,
        assignment: PlaceAssignment | None = None,
        /,
        *,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> bool | None:
        return at_places(shape, assignment, bindings=bindings) or None

    return read


def _kept_beside(
    state: ResolveState,
    pick: ShapeDraft,
    beside: Sequence[ShapeDraft],
    query: _QueryQualifiers,
    at_places: SeriesReader,
) -> tuple[ShapeDraft, ...]:
    """The shapes of `beside` the prune's per-shape chain keeps beside `pick`.

    The form rule and score floor do not run, since a derived shape has `pick`'s reading and score.
    """
    # A code the part names in the new vocabulary that the dataset lacks refuses it, as it does a
    # menu shape.
    judged = judge_pinned_parts(
        state,
        judge_measure_and_roles(state, [pick, *beside]),
        {**query.matches, **state.pinned_part_matches},
        state.named_measures,
        verdicts=state.measure_verdicts,
    )
    admitted = [i.shape for i in judged if i.admissible]
    try:
        narrowed = _narrowed(
            state, on_undirected_axis(state, without_open_axis_gaps(state, admitted)), query
        )
    except PartyReadingWithdrawn:
        return ()
    kept = {shape.shape_id for shape in narrowed.collapsed}
    return tuple(
        shape
        for shape in narrowed.ranked
        if shape is not pick and shape.shape_id in kept and at_places(shape) is not False
    )


@dataclass(frozen=True, slots=True)
class _MenuReading:
    spans_by_vocabulary: dict[frozenset[str], tuple[QualifierSpan, ...]]
    query: _QueryQualifiers


def _menu_reading(
    state: ResolveState, shapes: Sequence[ShapeDraft], *, query_text: str | None
) -> _MenuReading:
    """Read the part's texts in each new vocabulary of `shapes`, writing nothing to the part."""
    unread = [
        vocabulary
        for vocabulary in dict.fromkeys(shape_vocabulary(shape) for shape in shapes)
        if vocabulary not in state.query_qualifier_matches
        or vocabulary not in state.variable_spans_by_vocabulary
    ]
    spans: dict[frozenset[str], tuple[QualifierSpan, ...]] = {}
    read = _QueryQualifiers(matches={}, ties={}, phrases=frozenset())
    if unread:
        sources = _part_sources(
            state,
            [shape for shape in shapes if shape_vocabulary(shape) in unread],
            query_text=query_text,
        )
        spans = {
            vocabulary: reading.spans
            for vocabulary, reading in sources.variable.by_vocabulary.items()
        }
        read = _match_query_qualifiers(sources, qualifiers=state.qualifiers, vocabularies=unread)
    return _MenuReading(
        spans_by_vocabulary=spans,
        query=_QueryQualifiers(
            matches={**state.query_qualifier_matches, **read.matches},
            ties={**state.query_qualifier_ties, **read.ties},
            phrases=read.phrases,
        ),
    )


def _write_menu_reading(state: ResolveState, reading: _MenuReading) -> None:
    """Every map kept by vocabulary must cover a newly seated shape, or its refusals cannot read its
    spans.
    """
    state.variable_spans_by_vocabulary = {
        **state.variable_spans_by_vocabulary,
        **reading.spans_by_vocabulary,
    }
    state.query_qualifier_matches = reading.query.matches
    state.query_qualifier_ties = reading.query.ties
    state.variable_matched_qualifier_phrases = (
        state.variable_matched_qualifier_phrases
        | _outside_unit_text(reading.query.phrases, state.unit_text)
    )


def _jev_of(state: ResolveState) -> JevBinder | None:
    """`None` when Gemini answered, including as Jev's fallback."""
    binder = state.binder
    jev = binder.primary if isinstance(binder, FallbackBinder) else binder
    decision = state.bind_decision
    if not isinstance(jev, JevBinder) or decision is None or decision.binder != jev.name:
        return None
    return jev


def _house_move_slots(pick: ShapeDraft, added: ShapeDraft) -> tuple[tuple[str, str], ...]:
    """Property and noun of each slot `pick` keys by that `added` lacks."""
    held = _slot_properties(added)
    slots: dict[str, str] = {}
    for slot in pick.slot_keys:
        prop = slot.property_dcid
        if prop and slot.axis != "source" and prop not in held:
            slots.setdefault(prop, slot_name(slot))
    return tuple(slots.items())


def _open_default(declaration: CodeSystemDeclaration | None) -> str | None:
    if declaration is None:
        return None
    return next((default.code for default in declaration.defaults if default.when_open), None)


def _house_move_context(candidate: _HouseCandidate) -> dict[str, str]:
    """What the candidate states of the part, quoted by the move's questions."""
    index = get_index()

    def label(dcid: str) -> str:
        row = index.code_by_dcid(dcid)
        return row.label if row is not None else dcid

    def named(prop: str | None, value_label: str) -> str:
        declaration = index.declarations.get(prop) if prop else None
        return f"{declaration.plain_name if declaration else prop} '{value_label}'"

    added = candidate.shape
    matches, _ties, _unheld = candidate.read
    defaults = [
        named(prop, label(default))
        for prop in _slot_properties(added)
        if (default := _open_default(index.declarations.get(prop))) is not None
    ]
    values = list(dict.fromkeys([*(named(m.code_system, m.label) for m in matches), *defaults]))
    return {
        "house_table": describe(added),
        "house_reading": ", ".join(values) if values else "no value",
    }


@dataclass(frozen=True, slots=True)
class _MoveJudgement:
    """The answers to the move's questions, by question id; `nouls` is empty when unanswered."""

    judge: str | None
    nouls: dict[str, float]
    ms: int
    input_tokens: int | None = None
    usd: float | None = None
    error: str | None = None
    output_tokens: int = 0
    sent: bool = True

    def usage(self) -> dict[str, int] | None:
        """`None` when no request went out."""
        if not self.sent:
            return None
        if self.input_tokens is None:
            return {UNCOUNTED_CALLS: 1}
        if self.judge == "jev":
            return {"jev_input_tokens": self.input_tokens, "jev_output_tokens": self.output_tokens}
        return {"decision_input_tokens": self.input_tokens, "decision_output_tokens": 0}

    def call(self) -> dict[str, object] | None:
        if self.judge is None:
            return None
        record: dict[str, object] = {"judge": self.judge, "ms": self.ms}
        if self.error is not None:
            return {**record, "error": self.error}
        return {**record, "input_tokens": self.input_tokens, "usd": self.usd}


_UNASKED = _MoveJudgement(judge=None, nouls={}, ms=0, sent=False)
"""With no judge no request goes out and the part keeps its shape."""

_JEV_UNSENT = frozenset(
    {"breaker_open", "no_key", "invalid_request", "slot_wait", "too_large", "deadline"}
)
"""Jev failures raised before a request went out, which bill nothing."""

MOVE_BELOW = 0.3
MOVE_REFUSED = 0.7


def _move_verdict(judged: _MoveJudgement | None) -> str:
    """`move`, `refuse` or `keep`. Only `move` moves the part."""
    if judged is None:
        return "move"
    if not judged.nouls:
        return "keep"
    if all(p < MOVE_BELOW for p in judged.nouls.values()):
        return "move"
    return "refuse" if any(p >= MOVE_REFUSED for p in judged.nouls.values()) else "keep"


async def _judge_move(
    state: ResolveState,
    pick: ShapeDraft,
    candidate: _HouseCandidate,
    *,
    variable: str,
    query_text: str | None,
    jev: JevBinder | None,
) -> _MoveJudgement | None:
    """Ask `split|P` and `narrow|P` on each slot the candidate lacks. `None` when nothing needs
    asking.

    A failed or timed-out call marks the answer degraded, since a later run may move. No decision
    model marks nothing, since that setting is in the response cache key.
    """
    slots = _house_move_slots(pick, candidate.shape)
    if not slots:
        return None
    model = settings().move_decision_model
    if jev is None and not model:
        return _UNASKED
    query = query_text
    asked: dict[str, str] = {"variable_phrase": variable}
    if query is not None:
        asked["query"] = query
        # The response cache keeps layer 2 only where its key has this text.
        note_words_read(query)
    questions = move_questions(
        slots,
        field="query" if query is not None else "variable_phrase",
        context=_house_move_context(candidate),
        splits=_asks_unplaced_split(state, pick, candidate.shape, query_text=query),
    )
    started = time.perf_counter()
    if jev is not None:
        try:
            nouls, call = await jev.judge(asked, questions, deadline=state.deadline)
        except JevFailure as exc:
            cause: Exception = exc
            failure = _MoveJudgement(
                judge=jev.name,
                nouls={},
                ms=exc.call.ms,
                error=exc.kind,
                sent=exc.kind not in _JEV_UNSENT,
            )
        else:
            return _MoveJudgement(
                judge=jev.name,
                nouls=nouls,
                ms=call.ms,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens or 0,
            )
    else:
        try:
            answers = await decide(asked, questions, settings=settings(), deadline=state.deadline)
        except DecisionFailure as exc:
            cause = exc
            failure = _MoveJudgement(
                judge=model, nouls={}, ms=elapsed_ms(started), error=exc.error, sent=exc.sent
            )
        else:
            return _MoveJudgement(
                judge=model,
                nouls=answers.nouls,
                ms=answers.ms,
                input_tokens=answers.input_tokens,
                usd=answers.cost_usd,
            )
    logger.warning(
        "part %r: the move questions on %s failed (%s)",
        state.variable,
        candidate.shape.shape_id,
        failure.error,
    )
    note_degraded_read("house move questions", unfinished=may_answer_later(cause))
    return failure


def _log_house_dataset_seat(record: Mapping[str, object]) -> None:
    """One `house_dataset_seat` line per step that names a candidate."""
    logger.info("house_dataset_seat %s", json.dumps(record, separators=(",", ":")))


async def _stray_requirements(
    state: ResolveState, stray: Sequence[SlotBindingDraft]
) -> tuple[Requirement, ...]:
    """One requirement per property the bind drafted values on that the elected shape has no slot
    for.

    A value the question does not name does not refuse. A set adds one requirement per value that
    only discloses.
    """
    values = list(
        dict.fromkeys(
            (draft.property_dcid, value)
            for draft in stray
            if draft.property_dcid is not None
            for value in draft.value_dcids
        )
    )
    labels = await draft_value_labels(state, [value for _prop, value in values])
    by_prop: dict[str, list[str]] = {}
    for prop, value in values:
        by_prop.setdefault(prop, []).append(value)
    requirements: list[Requirement] = []
    for prop, values_on in by_prop.items():
        named = named_values(state, prop, values_on, labels, settled=state)
        model = tuple(value for value in values_on if value not in named)
        requirements.extend(
            Requirement(
                term=ResolvedQualifier(
                    text=labels[value],
                    named=[GraphRef(ref=value, label=labels[value])],
                    slot=None,
                    disposition="unbound",
                    evidence="model",
                ),
                origin="stray",
                rule=ValueRule(values=frozenset({(prop, value)})),
                departure=unapplied_departure(
                    labels[value], asked=labels[value], property_dcid=prop
                ),
                refuses=False,
            )
            for value in model
        )
        drafted = [value for value in values_on if value not in model]
        if not drafted:
            continue
        named = [GraphRef(ref=value, label=labels[value]) for value in drafted]
        label = " and ".join(ref.label for ref in named)
        requirements.append(
            Requirement(
                term=ResolvedQualifier(
                    text=label,
                    named=named,
                    slot=None,
                    disposition="unbound",
                    evidence="model",
                ),
                origin="stray",
                rule=ValueRule(values=frozenset((prop, value) for value in drafted)),
                departure=unapplied_departure(
                    label, asked=label, property_dcid=qualifier_property(named)
                ),
            )
        )
        if len(named) > 1:
            requirements.extend(
                Requirement(
                    term=ResolvedQualifier(
                        text=ref.label,
                        named=[ref],
                        slot=None,
                        disposition="unbound",
                        evidence="model",
                    ),
                    origin="set_value",
                    rule=ValueRule(values=frozenset({(prop, ref.ref)})),
                    departure=unapplied_departure(
                        ref.label, asked=ref.label, property_dcid=qualifier_property([ref])
                    ),
                )
                for ref in named
            )
    return tuple(requirements)


def _stand_in_declined(state: ResolveState, declined: Interpretation) -> None:
    """Make the refused reading the model named the elected shape, so the part settles it and
    refuses with it as the flagged match.
    """
    state.declined = declined
    if declined.shape.shape_id not in state.measure_verdicts:
        state.measure_verdicts[declined.shape.shape_id] = rule_four_verdicts(
            declined.shape, state.named_measures, state.denominator_reads
        )
    vocabulary = shape_vocabulary(declined.shape)
    if vocabulary not in state.query_qualifier_matches:
        state.query_qualifier_matches = {
            **state.query_qualifier_matches,
            vocabulary: state.pinned_part_matches.get(vocabulary, ()),
        }
    state.capped_shapes.append(_shape_with_taxonomy(declined.shape))
    state.bind_result = state.bind_result.model_copy(
        update={
            "chosen_shape_index": len(state.capped_shapes) - 1,
            "bindings": [],
            "also_plausible": None,
        }
    )


def _named_value_bindings(shape: ShapeDraft, variable: str) -> list[SlotBindingDraft]:
    """A binding for each slot where the phrase names exactly one member value.

    A label that only appears inside a member's name identifies the measure, not a value. Values
    every member shares are skipped.
    """
    measure_axes = {axis.axis for axis in get_measure_index().axes}
    slots = [
        (slot.axis, prop)
        for slot in shape.slot_keys
        if (prop := slot.property_dcid) is not None and prop not in measure_axes
    ]
    if not slots:
        return []
    labels = shape.value_labels or {}
    population = shape_population_arcs(shape)
    constraints = {dcid: read_constraints(member) for dcid, member in population.items()}
    names: dict[str, frozenset[str]] | None = None
    bindings: list[SlotBindingDraft] = []
    for axis, prop in slots:
        held = [stated.get(prop) for stated in constraints.values()]
        values = dict.fromkeys(value for value in held if value)
        if len(values) == 1 and all(held):
            continue
        named: list[str] = []
        for value in values:
            label = humanize_ref(value, labels.get(value))
            if not label_named_in_text(label, variable) or label_negated_in_text(label, variable):
                continue
            if names is None:
                names = _member_names(shape)
            label_words = {fold_word(word.text) for word in word_tokens(label)}
            if all(
                constraints[dcid].get(prop) == value
                for dcid, words in names.items()
                if label_words <= words
            ):
                named.append(value)
        if len(named) == 1:
            bindings.append(
                SlotBindingDraft(axis=axis, property_dcid=prop, kind="value", value_dcids=named)
            )
    if bindings and not bound_realizable_members(
        list(population), population, bound_values_from_bindings(bindings)
    ):
        return []
    return bindings


# A noun binds only on a shape sharing these keys; another names another measure.
_NOUN_SHAPE_KEYS = (("populationType", "pop_type_dcid"), ("measuredProperty", "meas_prop_dcid"))


def _noun_value_bindings(
    shape: ShapeDraft, nouns: Sequence[NamedMeasure]
) -> list[SlotBindingDraft]:
    """A binding for each slot where the measure nouns name one value that only some members have."""
    pairs = [
        pair
        for name in nouns
        for noun in name.alternatives
        if all(
            value == getattr(shape, attribute)
            for key, attribute in _NOUN_SHAPE_KEYS
            for axis, value in noun.axis_values
            if axis == key
        )
        for pair in noun.axis_values
    ]
    if not pairs:
        return []
    population = shape_population_arcs(shape)
    measure_axes = {axis.axis for axis in get_measure_index().axes}
    bindings: list[SlotBindingDraft] = []
    for slot in shape.slot_keys:
        prop = slot.property_dcid
        if prop is None or prop in measure_axes:
            continue
        held = [read_constraints(member).get(prop) for member in population.values()]
        if len(set(held)) == 1:
            continue
        named = sorted({value for axis, value in pairs if axis == prop and value in held})
        if len(named) == 1:
            bindings.append(
                SlotBindingDraft(
                    axis=slot.axis, property_dcid=prop, kind="value", value_dcids=named
                )
            )
    return bindings


def _with_named_values(
    bindings: list[SlotBindingDraft],
    shape: ShapeDraft,
    variable: str,
    nouns: Sequence[NamedMeasure] = (),
) -> tuple[list[SlotBindingDraft], frozenset[str]]:
    """Bind each unbound slot to the one value the phrase names, and return the properties bound.

    A `requested_all` slot stays open, and so does every slot when the named values match no member
    together.
    """
    named = {
        b.property_dcid: b
        for b in (*_noun_value_bindings(shape, nouns), *_named_value_bindings(shape, variable))
        if b.property_dcid is not None
    }
    result = [
        named[prop]
        if (prop := b.property_dcid) in named
        and b.kind == "unbound"
        and b.evidence != "requested_all"
        else b
        for b in bindings
    ]
    bound = frozenset(
        prop
        for b, kept in zip(bindings, result, strict=True)
        if b is not kept and (prop := kept.property_dcid)
    )
    population = shape_population_arcs(shape)
    if bound and not bound_realizable_members(
        list(population), population, bound_values_from_bindings(result)
    ):
        return bindings, frozenset()
    return result, bound
