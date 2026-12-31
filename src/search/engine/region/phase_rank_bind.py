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
from dfo_apis.search.runtime import answer_profile, durable_memo
from dfo_apis.search.runtime.clients.llm_clients import UNCOUNTED_CALLS, sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    carry,
    note_degraded_read,
    note_lost_read,
    note_words_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.durable_memo import note_sample_refused
from dfo_apis.search.runtime.errors import (
    GraphInfraError,
    LLMOutputRefused,
    RoleSignatureError,
    graph_read_cut,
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
from search.engine.envelope import _emit_step, now_ms
from search.engine.events import Event, EventSink, FrameEvent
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
from search.engine.region.index_reads import read_part_index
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
from search.engine.region.sentence_events import _build_shape_event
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
    """Each constraint property the rows of `shape`'s five-tuple that its part's datasets
    publish include (`part_member_rows`), mapped to their values on it. `None` for a
    shape no candidacy stamped or the index does not include, whose slot keys state its code
    systems and whose values the index does not record."""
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
    """Order our pool's shapes ahead of the UN System Data Commons', since each resolver
    scores on its scale (`shape.Pool`), then by recall or topic-root rank, breadth,
    country breadth, then ``shape_id``.

    Unscored shapes sort last. Breadth is the confirmed recall sample. It breaks
    flat-score ties, broadest first. Country breadth (`_country_breadth`) breaks the
    ties left, so of two readings recalled on one sentence the one with data in more
    countries leads: World Bank GDP per capita before Eurostat's European regions. The
    same key selects the cross-population anchor.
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
    """The most `country/` places the bound catalogue lists for one of `shape`'s
    members (`Catalogue.base_places`), 0 when it lists none of them. DFO and UN System
    variables are outside the base variable table, so their shapes count 0."""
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
    """Whether a role-bearing shape among `eligible_shapes` outranks the subject-only ones:
    the top-ranked shape (`_rank_key`) is role-bearing, or a role-bearing shape's
    measured score clears ``SEARCH_UNKNOWN_SCORE_THRESHOLD``. A role-bearing shape the index includes passes
    the floor whatever its score, so its presence alone says nothing of the query: two
    flows recalled at 0.61 for "GDP of Ethiopia" do not outrank GDP shapes above them. The
    rule is `flow_governance.governs`."""
    if not eligible_shapes:
        return False
    top = min(eligible_shapes, key=_rank_key)
    return any(
        is_role_bearing(s) and governs(top=s is top, score=s.measured_score)
        for s in eligible_shapes
    )


async def _read_denominators(state: ResolveState, shapes: list[ShapeDraft]) -> None:
    """Read the kind and name of every `StatVar` denominator the shapes divide by into
    ``state.denominator_reads``, in one batch, and have their kinds in
    ``state.denominator_kinds`` when the leg names a form.

    The quantity read matches the base a part states to a denominator by name ("debt to
    GDP"). Materialise and the alternate guard read the kinds.
    Dividing by `Count_Person_15OrMoreYears` gives a per-person measure. Dividing by GNI
    gives a different kind. Skip the read if no shape has a `StatVar` denominator. Keep
    every shape so an off-topic per-capita measure cannot displace the requested one ("teacher count per
    capita" keeps the teacher count, which refuses ``denominator_not_available`` at
    materialise).

    A leg that names no form reads the denominators for the quantity read's list alone, so
    a graph read that fails or omits a dcid (``GraphInfraError``) leaves the reads empty and
    the list without them (`_quantity_denominators`), and records the error in
    ``state.denominator_read_failure``: the request answers as one that named no
    denominator would unless the quantity read states a form or names a denominator, which
    raise it
    (`_read_quantity_answer`). A leg that names a form needs the kinds to judge its shapes,
    so the failure raises.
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
        if graph_read_cut(exc):
            note_lost_read("quantity denominators", exc)
        state.denominator_reads = {}
        # The traceback refers to this frame, and so to the state.
        state.denominator_read_failure = exc.with_traceback(None)
        return
    if state.quantity_requirement.named:
        state.denominator_kinds = _kinds_of(state.denominator_reads)


def _kinds_of(reads: Mapping[str, DenominatorRead]) -> dict[str, DenominatorKind]:
    return {denominator: read.kind for denominator, read in reads.items()}


def _quantity_denominators(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[GraphRef]:
    """The `StatVar` denominators `shapes` divide by and the graph was read for
    (`_read_denominators`), in shape order, each under its graph name, else its dcid.
    The quantity read matches a stated base among them (`quantity.posted_quantity_answer`)."""
    reads = state.denominator_reads
    return [
        GraphRef(ref=dcid, label=reads[dcid].name or dcid)
        for dcid in statvar_denominators(shapes)
        if dcid in reads
    ]


def _read_stated_quantity(state: ResolveState, shapes: Sequence[ShapeDraft]) -> None:
    """Read the form and the base the part states (`ResolveState.posted_quantity`) over
    the denominators `shapes` divide by (`quantity.posted_quantity_answer`), and record
    them (`_read_quantity_answer`). A part stating none reads as a plain amount or count.

    The read runs after the measure and role rules and before the form rule, so a stated
    form refuses a shape as one a wording pattern names does
    (`admissibility.judge_pinned_parts`), and the bind call elects among what is left.

    A code-pinned part (`ResolveState.code_pinned`) reads nothing. The code fixes the
    measure, and the one shape is the only reading a form could keep or refuse."""
    if state.code_pinned:
        return
    denominators = _quantity_denominators(state, shapes)
    quantity = posted_quantity_answer(state.posted_quantity, denominators, variable=state.variable)
    _read_quantity_answer(state, quantity, denominators, shapes)


def _entity_spans(state: ResolveState, tokens: Sequence[Token]) -> list[tuple[int, int]]:
    """The character ranges of the variable phrase, read as `tokens`, that the part's
    entities name, by their names and the request's words for them
    (`ResolveState.entity_texts`), and by the spans their door roles include
    (`role_text.DoorRole.span`, the query's wording of the place): other reads claim
    those spans ("German" in "German aid" is the origin Germany). A role's cue word ("to" in "aid
    to Kenya") stays in the phrase."""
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
    """The names of measure nouns of the code index (`MeasureIndex.nouns`) among `named`,
    the names of declared measures the variable phrase names
    (`qualifier_match.declared_measures_named`), each with the nouns that
    share it: a label, another whole name (`MeasurePartitionLabel.also_called`) or a
    declared acronym of one (`CodeIndex.variable_aliases`, "GNI"), outside every longer
    occurrence of a declared name, so the longest declared name wins its words, and
    outside the spans the part's belonging to entities (`_entity_spans`) and the base the quantity
    read quoted (`ResolveState.named_denominator`). "GDP" in "health expenditure as a
    share of GDP" names no noun and "health expenditure" does. "GDP growth" names the noun
    "GDP growth" and not "GDP", and "GDP" names its three nouns at once. Admissibility
    judges each shape against them (`admissibility.judge_pinned_parts`)."""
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
    """Whether `words`, the quantity read's quote of the base its denominator names, occur
    in the variable phrase, or in one of the part's qualifier phrases
    (`ResolveState.dropped_qualifier_phrases`), with a word left beyond form wording and
    function words (`quantity.names_only_form`) once the spans the part's belonging to
    entities (`_entity_spans`, in the variable phrase) and the spans occupied by labels of
    `shapes`' values (`_value_label_spans`) are taken out. `shapes` are the shapes the read
    lists the denominators of. A base the model names without quoting the phrase is one
    the phrase does not name: "maternal mortality ratio" names a form, and no base. A quote
    of form words alone, "ratio" in "poverty headcount ratio" or "share" in "debt as a
    share of GDP", names no base either, while "share of GDP" names GDP. Nor does a quote of
    a qualifier and function words: "private creditors" and "to private creditors" in "debt
    service to private creditors" leave nothing or "to" outside the span of the creditor
    type in a shape's slot. "total government spending" leaves "total spending" outside the
    value "Government", and "GDP of private creditors" leaves "GDP of", so both name a
    base. A filter on the value states its base in a qualifier: "GDP" grounds in the
    qualifier "above 60% of GDP" of the measure "debt". The quote matches with hyphens read
    as spaces in both, so "GDP" grounds in "debt-to-GDP ratio", which the tokeniser treats
    as one word. The swap keeps every offset, so the owned spans still apply."""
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
    """Whether `words` occur in `text` with a word left beyond form wording and function
    words outside `owned` and the spans of `shapes`' value labels, as `_names_base` reads
    each phrase."""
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
    """The character ranges in the variable phrase (`tokens`, with hyphens as spaces) where
    a graph label (`ShapeDraft.value_labels`) for a constraint value of a member of one of
    `shapes` occurs (`shape_constraint_values`). The label omits the trailing name of its
    property, which `value_labels` also includes and
    the graph adds to tell code lists apart (`dfo_data_tools.indexes.code_index.views.labels.without_property_suffix`). A code-index
    label includes none. "private creditors (IDS creditor type)" owns "private creditors"
    in "debt service to private creditors", and "holders of GDP-linked bonds" owns nothing
    in "debt to GDP"."""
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
    """Record what the quantity read found the question asks for: the form it states,
    joined to the requirement when no phrase named one (`quantity.with_stated_form`), and
    the denominator it chose from ``denominators``, the last index meaning "none of these".
    The denominator stands only when the read quotes the phrase's words that name it
    (`_names_base`, over `shapes`, the shapes whose denominators the list names); otherwise
    the phrase names no base, whatever the index. A stated rate or share is a division by a
    base, so a quote that names none drops it too: "debt service to private creditors" read
    as a rate on "private creditors", a qualifier, states no form. An unquoted rate or share
    stands, since a share of people quotes no base by design ("HIV prevalence among young
    women" reads as a share), as does a per-person, per-head or per-area form. A part whose
    `share_of` spans the whole variable (`ResolveState.share_spans_variable`) reads as the
    share's numerator measure, so the read's share or rate and any base it quotes are the
    operation's and are not read. The index is one `quantity._denominator_index` returns,
    so it lies within the list or is "none of these". When the denominator read failed (``state.denominator_read_failure``), a stated form or any
    grounded index, "none of these" included, would be judged on reads that are missing, so
    the read's error is raised.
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
    """The declared defaults for constraint slots on `shapes`: the code index's, then
    each one it declares for a population type among them (`CodeIndex.shape_slot_defaults`).
    A code system declaring several defaults gives the first whose `when_named` word one of
    `texts` names, as `bind_repair.apply_declared_defaults` tries them, and otherwise its
    last, the one tried once no other fires (`CodeSystemDeclaration.defaults`): IATI's
    "disbursements" gives the disbursements parent, and so does "funding"."""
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
    """The part's frame completed once `read`, the codes and ties the offered readings'
    vocabularies find in its words, is in (`frame.with_recall`), with the slot defaults
    `eligible_shapes` declare."""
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


async def _send_frame(state: ResolveState, eligible_shapes: Sequence[ShapeDraft]) -> None:
    """Send the part's completed frame with the denominators `eligible_shapes` include
    (`FrameEvent`). A part sends it once: with its seated menu, when a source exclusion
    removes a reading and what it leaves seats nothing, or with the empty menu of a part
    that offers none (`_refused_menu`)."""
    if state.emit is not None:
        await state.emit(
            FrameEvent(
                variable_index=state.variable_index,
                frame=state.frame,
                denominators_on_offer=sorted(
                    {s.meas_denom_dcid for s in eligible_shapes if s.meas_denom_dcid is not None}
                ),
            )
        )


@dataclass(frozen=True)
class _Offer:
    """What the phase reads for the readings it offers, kept apart from the part until the
    menu seats one of them (`_hold_offer`): the completed frame and the shapes whose
    denominators it is sent with, the query's codes, ties and matched phrases in the offered
    vocabularies, the measure matches, and the default-reading collapse."""

    frame: Frame
    framed_shapes: tuple[ShapeDraft, ...]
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
    """The shapes the prune's per-shape chain keeps (`_narrowed`): those the family,
    party and unasked-axis rules leave, in rank order, and collapsed, with the measure
    matches the collapse read."""

    eligible: list[ShapeDraft]
    ranked: list[ShapeDraft]
    collapsed: list[ShapeDraft]
    measure_matches: tuple[QualifierMatch, ...]
    measure_conflict_phrases: frozenset[str]
    unread_price_basis: bool


def _narrowed(
    state: ResolveState, eligible_shapes: Sequence[ShapeDraft], query: _QueryQualifiers
) -> _Narrowed:
    """`eligible_shapes` narrowed, ranked and collapsed as the prune seats its menu
    (`_read_offer`), reading `query`, the query read in their vocabularies. The step after
    the election runs it over the elected shape and the house rule's dataset's
    (`_kept_beside`). Raises `PartyReadingWithdrawn` as `with_party_reading` does."""
    # Families of one five-tuple and role class are rival readings, and the one reading the
    # most of the query reaches the election. Among families that read the same words,
    # prefer data at the named places and members whose role classes do not tie for the
    # places' roles. On a part read with a word
    # naming a party, the shapes binding it are the pool first, or the reading is withdrawn
    # (`with_party_reading`). Then a role-bearing shape publishing on an axis the query
    # does not ask for leaves for one reading as much without it (`without_unasked_axes`).
    codes_read = _codes_reader(state, query)
    noted_read = _noted_reader(state)
    phrases_read = _phrases_reader(codes_read, noted_read)
    # Measure values are read in every system together, so the measure matches come from
    # the union of every vocabulary's matches.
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
    # Only free-axis matches steer family election. Basis matches remain reportable only.
    role_free_axes = {axis.axis for axis in measure_axes if axis.role == "free"}
    role_free_matches = tuple(
        match for match in measure_query_matches if match.code_system in role_free_axes
    )

    # Preserve ranked order: the status rule offers rivals in menu order.
    ranked_shapes = sorted(eligible_shapes, key=_rank_key)
    # Collapse measure-only variants before seating. Newly freed seats follow the same
    # rank. Shapes the index does not include take the declared price-basis order, the query's
    # named readings first, unless the leg left a price-basis phrase unread.
    unread_price_basis = leaves_price_basis_unread(
        state.dropped_qualifier_phrases,
        operation_phrases=[operation.phrase for operation in state.operations],
    )
    # A stated or included measure basis steers the collapse as its words would, so a basis
    # family `phase_intake._with_entry_basis` brought in survives beside its source.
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


async def _hold_offer(state: ResolveState, offer: _Offer) -> None:
    """Write `offer` to the part and send its frame."""
    state.frame = offer.frame
    state.query_qualifier_matches = offer.matches
    state.query_qualifier_ties = offer.ties
    state.variable_matched_qualifier_phrases = offer.matched_phrases
    state.measure_query_matches = offer.measure_matches
    state.measure_qualifier_conflict_phrases = offer.measure_conflict_phrases
    state.unread_price_basis = offer.unread_price_basis
    state.default_reading = offer.default_reading
    state.eligible_shapes = offer.eligible_shapes
    await _send_frame(state, offer.framed_shapes)


def _read_offer(
    state: ResolveState,
    eligible_shapes: Sequence[ShapeDraft],
    sources: _SourceReadings,
    reading_owned_phrases: frozenset[str],
) -> tuple[_Offer, Sequence[ShapeDraft]]:
    """What the phase reads for `eligible_shapes`, the readings it may offer, and those
    readings narrowed, ranked and collapsed, ready to seat. Nothing is written to the
    part (`_hold_offer`). The query-aware measure collapse and bind admission share the
    eligible shapes' matches and ties."""
    query_qualifiers = _match_query_qualifiers(
        sources,
        qualifiers=state.qualifiers,
        vocabularies=(shape_vocabulary(s) for s in eligible_shapes),
    )
    frame = _completed_frame(state, eligible_shapes, query_qualifiers)
    framed_shapes = tuple(eligible_shapes)
    narrowed = _narrowed(state, eligible_shapes, query_qualifiers)
    offer = _Offer(
        frame=frame,
        framed_shapes=framed_shapes,
        matches=query_qualifiers.matches,
        ties=query_qualifiers.ties,
        # Dropped-qualifier warnings cover matches, ties and two-reading spans alike.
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
    """Remove entries of `phrases` that occur as whole words in normalised `unit_text`.

    The unit request uses those words to identify a price basis ("in real terms")
    or records a departure when the answer cannot use it
    (`phase_shared.withdraw_typed_unit`). This avoids a duplicate measure-value warning.
    """
    if unit_text is None:
        return phrases
    unit = f" {normalize(unit_text)} "
    return frozenset(phrase for phrase in phrases if f" {phrase} " not in unit)


async def _phase_prune_and_rank(state: ResolveState) -> RegionResult | None:
    """Judge every reading of the part, then rank and cap the admissible ones into the bind
    menu. Return a terminal result when none is admissible.

    Dataset candidacy (`_dataset_candidates`) and the score floor run first. A part whose
    scope (`ResolveState.scope`) names a source takes candidacy first, so naming a table
    can elect a family the unscoped ranking puts lower. It refuses ``qualifier_not_bound``,
    naming its sources (`_out_of_scope_records`), when the scope leaves none of the
    recalled shapes, before any rule. A code term that none of the scope's rows contains
    refuses once the bindings are final, with the elected shape as its near match
    (`_unavailable_qualifiers`).

    The admissibility rules then judge each shape under the frame
    (`region.admissibility`): measure class, a declared role on every axis the question
    asks, every form it names, and every code it names on a slot the shape contains. Between
    the role and form rules the denominators the shapes divide by are read
    (`_read_denominators`), and the quantity read states the form and base the phrase
    names (`_read_stated_quantity`), so the form rule judges a form only the part posts. Every judged shape is recorded in `ResolveState.interpretations`.
    When none is admissible and some are refused only on a pinned part, the menu is empty
    and those readings are its not-electable list (`_refused_menu`): bind runs so the model
    can name the nearest of them, which the part refuses with as its flagged match. When
    none is refused on a pinned part, the part refuses without a bind call
    (`_refusal_before_bind`), flagging nothing.

    The steps run in this order, and any binder that reads the quantity late keeps it:
    measure and roles. The quantity read. The form rule. Pinned codes. The refusals
    written to `ResolveState.interpretations`; open-axis preference, family election and
    collapse. Seating. The availability read. Bind. The form rule runs before seating, so
    a shape it refuses has no seat, and a menu it empties ends in a refusal because the
    refusals are already recorded.

    The shapes are ours, with `SEARCH_UN_ON_FIRST_MENU` joined by the UN System Data
    Commons' (`phase_intake._merge_un_pool`), or the UN System Data Commons' alone on the
    pass that runs when ours ends no_data (`ResolveState.pool`). Each shape meets its
    pool's score floor (`_meets_score_floor`). The open-axis preference, five-tuple family election, the
    unasked-axes rule and the measure-family collapse narrow the admissible shapes, and
    the menu seats them in rank order under ``bind_top_k``, a topic root with every leaf
    or none (`seating.seat_menu`). What the phase reads for the readings it may offer
    (`_Offer`) is written to the part, and its frame sent, once the menu seats one. A part
    with no exclusion that removed a reading, whose admissible readings seat nothing, the
    leaves of roots larger than the menu, offers none and contains none of it: it takes the
    refused-menu path when it refused a reading (`_refuse_without_a_menu`), and otherwise
    refuses as `_declined_terminal` does. The menu availability read then states whether
    each menu shape has data at the places the part names. The shapes refused only on a
    pinned part, seated by the same rule under the same seat count, are listed beside the
    menu as not electable
    (`InterpretationSet.refused_on_pinned`).

    A part that only excludes sources chooses among the readings the unscoped question
    reaches: every rule and the ranking run unscoped, and candidacy then filters the
    ranked menu before the cap (`_in_scope`). Rules judge each shape against the best
    reading, so removing that reading first would let through readings they drop. A table
    the index does not declare stays, and the scoped read serves none of an excluded
    source's data, so a reading whose only data is the excluded source has none where the
    question asks. The filter removes a reading when the menu would have offered it
    without the exclusion and does not offer it with it: a reading the filter took, or one
    a root displaced that seats only once the filter took some of its leaves. A reading
    offered neither way, a leaf of a root larger than the menu or a shape past the last
    seat, is no loss to the part (`ResolveState.scope_removed_readings`). When the filter
    removes a reading and what it leaves seats nothing, no shape or only the leaves of
    roots larger than the menu, the part refuses
    ``qualifier_not_bound`` naming the excluded sources, which marks the scope as settling
    the answer (`exclusion_records`, `ResolveState.scope_settled`), so the UN pass does not
    run, as it does not when the bind model declines what the exclusion left; it has what
    its eligible readings read, less the leaves of roots it could not seat. A part the
    prunes after admissibility leave with no reading otherwise refuses as
    `_declined_terminal` does: ``qualifier_not_bound`` naming
    its sources when its scope removed a reading, at candidacy for a part naming a source
    and from the seated menu for one that only excludes, else ``variable_not_resolved``,
    as for an excluding part whose filter removed nothing the menu would have offered.
    Falling
    through leaves ``_phase_bind`` to call the model. An excluding source mention that
    publishes none of the recalled shapes the part ranks (`_clears_floor`) is marked idle on
    the scope (`with_idle_exclusions`), since leaving out a shape below the score floor
    removes nothing: "ODA" recalls ozone shapes the World Bank's datasets publish, and
    "ODA to Nigeria excluding the World Bank" leaves the World Bank idle as "official
    development assistance to Nigeria excluding the World Bank" does. Its pass's outcome
    warns that it removed nothing unless the answer's scope shows it withheld a composite
    (`pipeline._stating_idle_exclusions`), and no refusal names it.

    A part whose run seats no menu, refusing or with only a not-electable list, and whose
    recall has a shape of a five-tuple a house default dataset publishes, the CRS, DAC1
    or DAC2a, takes the dataset the house rule names for the part over that shape, as an
    elected shape does (`_house_shapes_without_election`): its shapes are derived and
    join the recalled ones, and the phase runs again over them from the state the first
    run started from (`_rewind`). "Bilateral ODA to Kenya excluding bilateral loans"
    recalls DAC1's provider totals, which publish no recipient, and so binds DAC2a, and "ODA
    to Kenya excluding the CRS" recalls only CRS flows. A part that seats a menu keeps
    it, and the bind after its election seats the house rule's dataset
    (`_house_dataset_step`).

    Until the first run seats a menu, the events it sends wait (`_HeldEvents`) and the
    reads it swallows go to a separate record, as do the second run's and the
    derivation's. The events reach the part when the run stands and never when the phase
    runs again. Every record reaches the part (`degraded_reads.carry`): whole where the
    answer stands on its run or on a shape it derived, and as its lost, cut and words reads
    alone where the answer passes over it, so a read any of them lost marks the answer
    degraded and no cache stores it. A second run that seats no menu leaves the part with
    the first run's refusal and events.
    """
    query_text = state.query_text
    # Only a part whose recall leads with a house default dataset's shape can run again
    # (`_house_picks`), and the phase leaves the recalled shapes as they are, so only such
    # a part keeps the state the first run starts from.
    saved = _saved(state) if _house_picks(state) else None
    held = _HeldEvents(state)
    first = DegradedReads()
    try:
        with recording_degraded_reads(into=first):
            result = await _prune_and_rank(state, query_text=query_text, held=held)
        seated = (
            ([], DegradedReads())
            if state.capped_shapes or saved is None
            else await _house_shapes_without_election(state, query_text=query_text)
        )
    except BaseException:
        # A pass that raises, such as a party reading withdrawn (`with_party_reading`),
        # leaves its swallowed reads to the resolution that answers.
        carry(first)
        await held.release()
        raise
    added, derived = seated
    if not added or saved is None:
        carry(first)
        await held.release()
        return result
    refused, first_events = result, list(held.events)
    held.drop()
    first_state = _saved(state)
    usage, found = state.var_usage, state.shapes_found
    _rewind(state, saved)
    state.shapes_found = [*found, *added]
    state.var_usage = usage
    again = _HeldEvents(state)
    second = DegradedReads()
    try:
        with recording_degraded_reads(into=second):
            result = await _prune_and_rank(state, query_text=query_text, held=again)
    except BaseException:
        carry(first, consulted=False)
        carry(derived, consulted=False)
        carry(second)
        await again.release()
        raise
    if not state.capped_shapes:
        # The derived shapes seated no menu either, so the part answers as the first run
        # did: its state, refusal, events and swallowed reads, with the usage of both runs
        # and the lost and cut reads of the second run and the derivation, readings the
        # answer passed over.
        again.drop()
        usage = state.var_usage
        _rewind(state, first_state)
        state.var_usage = usage
        carry(first)
        carry(derived, consulted=False)
        carry(second, consulted=False)
        await _send_held(state.emit, first_events)
        return refused if refused is None else replace(refused, llm_usage=usage)
    # The answer stands on the second run, and on the derivation where a shape it derived
    # takes a seat on that run's menu.
    seated_ids = {shape.shape_id for shape in state.capped_shapes}
    carry(first, consulted=False)
    carry(derived, consulted=any(shape.shape_id in seated_ids for shape in added))
    carry(second)
    return result


class _HeldEvents:
    """The events a first run of `_phase_prune_and_rank` sends before it seats a menu,
    which the part receives once the run stands (`release`) and never when the phase runs
    again (`drop`). A run that seats a menu releases them as it seats it, so its frame
    reaches the part before the availability read, as it would with no buffered events."""

    def __init__(self, state: ResolveState) -> None:
        self.state = state
        self.emit = state.emit
        self.events: list[Event] = []
        if self.emit is not None:
            state.emit = self._hold

    async def _hold(self, event: Event) -> None:
        self.events.append(event)

    async def release(self) -> None:
        """Send the buffered events and send every later one as it comes."""
        self.state.emit = self.emit
        events, self.events = self.events, []
        await _send_held(self.emit, events)

    def drop(self) -> None:
        """Discard the buffered events and send every later one as it comes."""
        self.state.emit = self.emit
        self.events = []


_UNSET = object()

_SHARED_FIELDS = frozenset(
    {
        # The part's clients, sinks and request-wide data, which both runs read alike.
        "identity_version",
        "graph",
        "resolver",
        "admission",
        "llm",
        "binder",
        "sdmx",
        "emit",
        "materialise_graph",
        "materialise_sdmx",
        "rate_cache",
        "population_memo",
        "place_options_pool",
        "role_class_walks",
        "coverage",
        "pre_resolved",
        "request_catalogue",
        "measure_words",
        "opposite_labels",
        # The quantity the part posts, which no run changes.
        "posted_quantity",
        # The word it asks for its givers by, as fixed.
        "givers_alone",
        # Recall's result and the UN leg's reads, which have their clients and running
        # reads.
        "rcl",
        "un_leg",
        "un_pool",
        # A memo keyed by each shape's identity (`ResolveState.held_codes_of`).
        "shape_held_codes",
        # Reads started for an answer, which have their tasks.
        "related_read",
        "related_reads",
        "alternates_presence",
        "countries_listing",
        "alternates_listing",
        "alternate_walks",
        "alternate_judges",
        "countries_listings",
        # What a fork of the pass shares with the part (`state._SHARED_ON_FORK`).
        "binding_elsewhere",
        "pre_election",
        "alternate_settles_entry",
    }
)
"""The fields of `ResolveState` a snapshot (`_saved`) shares with the state it was taken
of."""

# The fields of `ResolveState` a snapshot copies whole: what the part has read and decided,
# which a run may change in place. Every field is one of these, a shared one or the
# timings (`test_two_ended_menu.test_every_state_field_is_copied_or_shared`).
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
        "stream_slot_options",
        "include_observations",
        "stream_observations",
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
    """Each field of `state` but its timings (`ResolveState.timing`), for `_rewind`, so the
    state it is rewound to contains the snapshot values, however a run
    changed it in place, as a region record written on the part's scope selection
    (`place_roles._with_region_residuals`) changes it. The fields in `_COPIED_FIELDS` are
    deep copies in which the objects of every other field stay shared, and every other field
    is shared, a list or dict among them a copy. An unset field is `_UNSET`."""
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
    """Set each field of `state` back to its value in `saved` (`_saved`)."""
    for name, value in saved.items():
        if value is _UNSET:
            if hasattr(state, name):
                delattr(state, name)
        else:
            setattr(state, name, value)


async def _send_held(emit: EventSink | None, held: Sequence[Event]) -> None:
    """Send the events buffered during a run of the phase (`_phase_prune_and_rank`)."""
    if emit is not None:
        for event in held:
            await emit(event)


def _house_picks(state: ResolveState) -> dict[FiveTuple, ShapeDraft]:
    """Each recalled five-tuple a house default dataset answers
    (`CodeIndex.house_defaults`), in recall order, with its first recalled shape; none when
    the first recalled shape for the part's leading reading does not come from a house default
    dataset (`_house_shapes_without_election`)."""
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
    """The shapes of the dataset the house rule names for a part that seated no menu, to
    join its recalled shapes, and the record of the reads their derivation swallowed
    (`_derived_house_shapes`); none, and an empty record, when nothing joins. A
    five-tuple whose derivation does not give any shape the rules admit hands on its record's lost,
    cut and words reads (`degraded_reads.carry`), since a read it lost may have kept a
    shape from joining.

    Nothing joins when the first recalled shape for the part's leading reading does not come
    from a house default dataset (`CodeIndex.house_defaults`): "what share of Kenya's debt is
    owed to China" leads with a debt measure, so the DAC1 flows at the tail of its recall
    seat nothing and the phase runs once. Otherwise each recalled
    five-tuple a house default dataset answers is read in recall order through its first
    recalled shape, and the house rule reads the part over that shape
    (`_house_rows_without_election`). The first five-tuple whose derived shapes the measure
    and role rules admit (`judge_measure_and_roles`) gives them. A five-tuple that yields
    no rows, or none the rules admit, passes to the next. The prune then judges the shapes
    beside the recalled ones, so "ODA to Kenya excluding the CRS" answers from DAC2a. The
    path does not ask any question, so it runs on either binder route whatever decision model is
    set (`SearchSettings.move_decision_model`), and on a part that pins a code as on any
    other: the prune judges the pinned codes in each derived shape's vocabulary
    (`judge_pinned_parts`)."""
    for pick in _house_picks(state).values():
        rows = _house_rows_without_election(state, pick, query_text=query_text)
        if not rows:
            continue
        derived, lost = await _derived_house_shapes(state, pick, rows)
        # The derived shapes join the recalled ones and the prune runs again, so its
        # rules judge them as they judge a recalled shape.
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
    """The rows `_house_dataset_rows` gives for recalled shape `pick` of a part that seated
    no menu: the house rule reads the part's words in `pick`'s vocabulary as it reads them
    on an elected shape, the part's source scope must allow the dataset, and no recalled
    shape of `pick`'s five-tuple may be answered from it."""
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
    held: _HeldEvents | None,
) -> RegionResult | None:
    """One run of `_phase_prune_and_rank` over `ResolveState.shapes_found`, `query_text`
    the raw query (`ResolveState.query_text`). `held` has the events of a first run,
    released once it seats a menu."""
    # A shape below the score floor ranks nothing, so leaving it out removes nothing.
    state.scope = with_idle_exclusions(
        state.scope, [s for s in state.shapes_found if _clears_floor(s)]
    )
    _log_pool_origins(state.shapes_found)
    only_excludes = state.scope is not None and not state.scope.named
    candidates = _dataset_candidates(state.shapes_found, None if only_excludes else state.scope)
    state.scope_removed_readings = len(candidates) < len(state.shapes_found)
    # An exclusion that removes nothing leaves the part as unscoped.
    excluding = state.scope if only_excludes and _excludes_some(state.scope) else None
    if not candidates and state.scope is not None and state.shapes_found:
        await _record_shape_step(state)
        return state.no_data(
            "qualifier_not_bound",
            unbound_sources=_out_of_scope_records(state.shapes_found, state.scope),
            no_measure_matched=True,
        )
    # One reading of each text source, in every code system and in each candidate's
    # vocabulary (`qualifier_match.read_by_vocabulary`), serves the named-dataset check, the
    # matches and ties, and the elected shape's qualifier records. Each vocabulary, a
    # shape's slot properties, reads the text independently: "ODA" binds the CRS flow type on a
    # CRS shape and the DAC1 aid type on a DAC1 shape, and a DAC1 label such as
    # "multilateral ODA" never hides "ODA" from a CRS shape. Each vocabulary reads only the
    # codes present in its shapes' datasets (`vocabulary_datasets`).
    # A code of the query naming some of a place's words ("unspecified" in "developing
    # countries unspecified"), or all of a provider's ("from EU institutions"), is the
    # place's word (`place_spans`).
    sources = _part_sources(state, candidates, query_text=query_text)
    _write_variable_spans(state, sources)
    # Retrieval score bounds the menu and orders it. The model chooses among the seated
    # menu.
    #
    # The floor filters candidates on their measured recall score, a topic expansion on its
    # root's, against its pool's floor (`_meets_score_floor`). A role-bearing
    # shape the index includes is exempt: its recall score describes the flow's direction,
    # and the index vouches for its members and offers the family's full option sets to
    # bind from. A role-bearing shape outside the index, such as a debt measure, has only
    # its recalled members, so a weak score is the whole of its claim to the question and
    # the floor applies.
    floored = [s for s in candidates if _clears_floor(s)]
    # When the query's places name both flow ends and a role-bearing shape outranks the
    # subject-only ones (`_role_bearing_outranks`), admissibility refuses every subject-only
    # shape `role_incompatible` (`subject_shapes_refused`). Shapes refused on their measure
    # class rank nothing. A role-bearing shape the floor only exempts, ranked below a
    # subject-only one, evicts nothing: "GDP of Ethiopia" beside "aid from Norway to
    # Ethiopia" keeps its GDP shapes.
    named_class = measure_class(state.variable)
    state.role_bearing_outranks = _role_bearing_outranks(
        [s for s in floored if named_class is None or shape_measure_class(s) in (None, named_class)]
    )
    judged = judge_measure_and_roles(state, floored)
    admissible = [i.shape for i in judged if i.admissible]
    # The pinned parts judge a ratio refused for the party it divides by too, since the
    # part refuses on it only where it is the measure asked for (`_held_instead_refusal`).
    judgeable = [i.shape for i in judged if i.admissible or i.ratio_base is not None]
    # The kinds of the denominators the shapes divide by class each one's form, and the
    # quantity read lists them by name to read the form and base the phrase states.
    with timed_step(state, "shape_denominators"):
        await _read_denominators(state, judgeable)
    state.code_pinned = _pins_on_code(state, admissible)
    with timed_step(state, "shape_quantity"):
        if admissible:
            _read_stated_quantity(state, admissible)
    # The question's codes read in each vocabulary the pinned parts are judged in. A reading
    # refused on a pinned part keeps its vocabulary's matches, which settle it when it
    # stands in for a declined election (`_stand_in_declined`).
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
    # Spans naming a code and a price basis ("PPP") are read per shape, so the collapse, the
    # guard and bind admission each keep the reading their shape includes.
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
    # If a role-bearing shape covers the requested open axis and every required axis,
    # drop indexed role-bearing shapes that miss any of those axes (`without_open_axis_gaps`).
    gapless = without_open_axis_gaps(state, admitted)
    eligible_shapes = _without_unasked_opt_in(state, gapless)
    if not eligible_shapes:
        # Every admitted reading was an opt-in shape the part did not ask for, or nothing
        # was admitted or refused, so no candidate cleared the score floor. The part refuses
        # on the readings that would answer in place of the opt-in shapes, as DAC1's provider
        # totals refuse a recipient question beside an unasked IATI shape, and does not find any
        # reading when none of those was refused (`_standing_in_for`).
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
        await _record_shape_step(state)
        return state.no_data(
            "variable_not_resolved", llm_usage=state.var_usage, no_measure_matched=True
        )
    # A place named without a direction is read on the axis one rule settles over the
    # eligible readings, and stays open when none does (`settle_undirected_axis`), so the
    # rules below, the house policies and the measure basis read the part as its directed
    # twin.
    state.undirected = await read_part_index(settle_undirected_axis, state, eligible_shapes)
    # A ratio that divides by the party on the other axis answers another question, as it
    # does for a place named with a direction (`place_roles.lacks_query_axis`).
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
    # A reading that could place that place only beside a place named with a direction
    # leaves, so the binder cannot elect one that merges the two (`on_undirected_axis`).
    eligible_shapes = on_undirected_axis(state, eligible_shapes)
    # From here to the seated menu the phase reads the readings it may offer apart from
    # the part (`_read_offer`), and writes them to it only once the menu seats one, so a
    # part that offers none contains nothing they read.
    with timed_step(state, "shape_rank"):
        offer, ranked_shapes = await read_part_index(
            _read_offer, state, eligible_shapes, sources, reading_owned_phrases
        )
    refused_on_pinned = _refused_on_pinned(judged, excluding)
    top_k = settings().bind_top_k
    # The menu seats the hits in rank order under ``bind_top_k``, a topic root with every
    # leaf or none (`seat_menu`), which is the order the status rule offers alternatives in.
    menu, siblings = _seat_menu_and_siblings(ranked_shapes, top_k)
    if excluding is not None:
        in_scope = _dataset_candidates(ranked_shapes, excluding)
        # The exclusion removed a reading when the menu would have offered it without the
        # exclusion and does not offer it with it: one the exclusion took, or one a root
        # displaced that seats only once the exclusion took some of its leaves. A reading
        # offered neither way, a leaf of a root larger than the menu or a shape past the
        # last seat, is no loss to the part.
        unexcluded, (menu, siblings) = menu, _seat_menu_and_siblings(in_scope, top_k)
        seated = {shape.shape_id for shape in menu}
        state.scope_removed_readings = any(shape.shape_id not in seated for shape in unexcluded)
        ranked_shapes = in_scope
        refuses = state.scope_removed_readings and not menu
        if refuses and ranked_shapes:
            # What the exclusion left is the leaves of roots larger than the menu. The part
            # does not offer them, so they leave nothing on it: the offer is read from the
            # eligible shapes less every leaf of those roots.
            unseated = {shape.expansion_root for shape in ranked_shapes}
            offer, _ = await read_part_index(
                _read_offer,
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
            # The exclusion removed a reading and what it left seats nothing: no shape, or
            # the leaves of roots larger than the menu. The part refuses on the exclusion.
            await _hold_offer(state, offer)
            await _record_shape_step(state)
            return state.no_data(
                "qualifier_not_bound",
                unbound_sources=exclusion_records(state, excluding),
                llm_usage=state.var_usage,
                no_measure_matched=True,
            )
    if not menu:
        # Every admissible reading is a leaf of a root larger than the menu, so the part
        # offers none: it refuses as a part refusing every reading does when it refused
        # some, and as a part its prunes left with no reading does otherwise.
        if state.interpretations.refusal_reason() is not None:
            return await _refuse_without_a_menu(state, refused_on_pinned, pinned_part_read)
        await _record_shape_step(state)
        return _declined_terminal(state, llm_usage=state.var_usage)
    state.ranked_shapes = list(ranked_shapes)
    if held is not None:
        await held.release()
    await _hold_offer(state, offer)
    capped_shapes = [_shape_with_taxonomy(s) for s in menu]
    # The availability read: whether each menu shape has data where the part asks. Derive
    # read the named countries. A part naming any other place reads the menu at every
    # place it names, in one read. A menu of one shape has no alternative to read: the
    # elected shape's read settles its data.
    places = menu_read_places(state.place_sets, state.recall_only_place_dcids)
    if places and len(capped_shapes) > 1:
        with timed_step(state, "shape_availability"):
            capped_shapes = await _read_availability(state, capped_shapes, places)
    _write_menu(state, capped_shapes)
    state.basis_siblings = [_shape_with_taxonomy(s) for s in siblings]
    state.interpretations = replace(
        state.interpretations, refused_on_pinned=tuple(refused_on_pinned)
    )
    await _record_shape_step(state)
    return None


def _log_pool_origins(shapes: Sequence[ShapeDraft]) -> None:
    """Log where each shape of the pool came from: `recalled` when a confirmed member is a
    direct recall, `closure` when every member is a row recall added for a query phrase no
    recalled family of its five-tuple reads (`clients.graph.with_reading_families`),
    `injected` when every member is another row recall added for its five-tuple
    (`clients.graph.with_rival_families`) or a row of the house rule's dataset seated on
    a part with no election (`_house_shapes_without_election`), and `derived`
    otherwise."""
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
    """The shapes of `shapes` that take the menu's seats (`seat_menu`), and the basis
    siblings the binder does not read (`ResolveState.basis_siblings`).

    A basis sibling (`ShapeDraft.basis_of`) of a family another of `shapes` is built from
    measures that family's reading on another basis, a scope choice of the reading the
    binder elects, so it stands aside while the menu is seated. It follows the menu when a
    shape of one of its families takes a seat, for the house policies' pool alone
    (`_HousePolicyStep`), and leaves otherwise. A sibling whose families none of `shapes`
    is built from is a separate reading and is seated as any shape is."""
    if not any(shape.basis_of for shape in shapes):
        return seat_menu(shapes, seats), []
    family_of = {shape.shape_id: _family_ref(shape) for shape in shapes}
    families = {ref for ref in family_of.values() if ref is not None}
    aside = [shape for shape in shapes if shape.basis_of & families]
    seated = seat_menu([shape for shape in shapes if not shape.basis_of & families], seats)
    seated_families = {ref for shape in seated if (ref := family_of[shape.shape_id]) is not None}
    return seated, [shape for shape in aside if shape.basis_of & seated_families]


def _family_ref(shape: ShapeDraft) -> str | None:
    """The index family `shape` is built from (`shape_family`), named as recall names a
    basis sibling's families (`clients.graph.family_ref`), None for a shape the index does
    not include."""
    family = shape_family(shape)
    return family_ref(family) if family is not None else None


async def _read_availability(
    state: ResolveState, shapes: list[ShapeDraft], places: list[str]
) -> list[ShapeDraft]:
    """`shapes` with their availability at `places` (`read_menu_availability`). A failed
    read leaves them as they were and warns that D stayed unknown."""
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
    """Whether `shape` stays in the pool the part ranks: a role-bearing shape the index
    includes, or one whose recall score clears its pool's floor (`_meets_score_floor`)."""
    return (is_role_bearing(shape) and index_carries_shape(shape)) or _meets_score_floor(shape)


def _meets_score_floor(shape: ShapeDraft) -> bool:
    """Whether `shape`'s measured recall score clears its pool's floor:
    `SEARCH_UNKNOWN_SCORE_THRESHOLD` for ours, `SEARCH_UN_UNKNOWN_SCORE_THRESHOLD` for the
    UN System Data Commons' (`ShapeDraft.pool`), since each resolver scores independently
    scale. A shape with no score passes. It was not retrieved against the query."""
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
    """The not-electable list: the interpretations refused only on a pinned part, less
    those an exclusion removes, seated as the menu is under the same seat count
    (`seat_menu`), so a topic root is listed with every leaf or none and the leaves of one
    large root do not fill the list ahead of a scored reading."""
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
    """End the phase of a part that does not offer any reading and has refused some. With a
    not-electable list the menu is empty and bind runs, so the model can name the nearest
    refused reading (`_refused_menu`). With none the part refuses here
    (`_refusal_before_bind`). A part whose ratio is held only over the total of the party on
    the other flow axis refuses here on that (`_held_instead_refusal`), whatever else it
    refused."""
    if (refusal := await _held_instead_refusal(state)) is not None:
        await _record_shape_step(state)
        return refusal
    if refused:
        return await _refused_menu(state, refused, pinned_part_read)
    await _record_shape_step(state)
    return _refusal_before_bind(state, llm_usage=state.var_usage)


async def _refused_menu(
    state: ResolveState, refused: list[Interpretation], pinned_part_read: _QueryQualifiers
) -> None:
    """Set an empty bind menu with `refused`, the seated readings refused only on a pinned
    part (`_refused_on_pinned`), as its not-electable list. The frame takes its codes and
    ties from `pinned_part_read`, the vocabularies the pinned parts were judged in, refused
    readings' included, and no denominator, since no shape is on offer."""
    state.capped_shapes = []
    state.frame = _completed_frame(state, (), pinned_part_read)
    await _send_frame(state, ())
    state.interpretations = replace(state.interpretations, refused_on_pinned=tuple(refused))
    await _record_shape_step(state)


async def _held_instead_refusal(
    state: ResolveState,
    *,
    nearest: Interpretation | None = None,
    llm_usage: dict | None = None,
) -> RegionResult | None:
    """The ``denominator_not_available`` refusal of a part whose ratio is held only otherwise
    than it asks, naming what is held (`_held_instead`) and flagging no series, since none
    was elected. `None` for any other part."""
    held = await read_part_index(_held_instead, state, nearest)
    if held is None:
        return None
    return replace(
        state.no_data("denominator_not_available", llm_usage=llm_usage), held_instead=held
    )


def _held_instead(
    state: ResolveState, nearest: Interpretation | None
) -> OtherPartyRatio | UnfilteredRatio | None:
    """What is held in place of the ratio the part asks for. `nearest` is the refused reading
    the bind model named as nearest to it, `None` before the bind.

    Where a filter the question names reads on no ratio of the measure, it is the measure
    undivided under that filter (`_unfiltered_ratio`): "health ODA per capita from Sweden".
    Else, where the readings held divide by the total of the party on the other flow axis
    (`Interpretation.ratio_base`), it is that ratio (`_other_party_ratio`): "ODA per capita
    from Sweden", which DAC2a holds per head of the recipient's population. The question
    names the measure when it names a code of the ratio's slots, or when `nearest` is a
    reading of the same quantity. `None` where neither holds."""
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
    """The question's phrases that read a code of `shape`'s slots, each with the slot's
    property, the measure axes aside."""
    measure_axes = frozenset(axis.axis for axis in get_measure_index().axes)
    slots = shape_vocabulary(shape) - measure_axes
    return {
        match.phrase: match.code_system
        for match in for_shape(state.pinned_part_matches, shape)
        if match.code_system in slots
    }


def _undivided(state: ResolveState, quantity: ShapeDraft) -> list[ShapeDraft]:
    """The judged readings of `quantity` that divide by nothing and were refused for it."""
    return [
        i.shape
        for i in state.interpretations.interpretations
        if i.pinned_failure == "form"
        and i.shape.meas_denom_dcid is None
        and is_role_bearing(i.shape)
        and _same_quantity(i.shape, quantity)
    ]


def _unfiltered_ratio(state: ResolveState, quantity: ShapeDraft) -> UnfilteredRatio | None:
    """What is held where the question names a filter that no ratio of `quantity` over the
    kind of total it asks for carries: CRS reads "health" in "health ODA per capita", and
    DAC2a, the one dataset holding ODA per person, does not. A family carries a phrase when a
    row of it publishes the phrase's code: DAC2a names humanitarian aid and holds no ratio of
    it. The ratios are named by the codes they publish, in the question's words where it reads
    one and by the code's label otherwise. `None` where some family of such
    ratios reads every phrase the undivided readings read, and where the index holds none."""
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


# The kind of total each form over people or land divides by.
_BASE_KINDS: tuple[tuple[NamedNormalisation, DenominatorKind], ...] = (
    ("per_person", "person"),
    ("per_area", "area"),
)


def _other_party_ratio(state: ResolveState, shape: ShapeDraft) -> OtherPartyRatio | None:
    """What is held for ratio `shape`, which divides by the total of the party the question
    does not name, read from the request's coverage snapshot. The named party is also read
    on the base's side where no word of the question gives it a direction
    (`DoorRole.stated`), so "South Korea ODA per capita" finds the aid South Korea received."""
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
    """The part's places on `shape`'s roles, empty where `shape` refuses them."""
    assignment = placed_roles(state, shape).assignment
    return {} if isinstance(assignment, str) else assignment.sets


def _figures_at(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
) -> bool:
    """Whether the coverage snapshot holds figures for `shape`, under the codes the question
    names on its slots, at `sets` in the years asked. A read that cannot tell counts as
    none, since the refusal states what is held."""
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
    """Whether two shapes share a population type and a measured property, whatever they
    divide by: an ODA amount and ODA per person."""
    return (one.pop_type_dcid, one.meas_prop_dcid) == (other.pop_type_dcid, other.meas_prop_dcid)


def _refusal_before_bind(state: ResolveState, *, llm_usage: dict | None = None) -> RegionResult:
    """The refusal of a part no interpretation of which is admissible and none of whose
    refused readings the bind model named: the reason `NO_DATA_RESOLUTION_ORDER` elects
    among the refused interpretations' reasons (`InterpretationSet.refusal_reason`),
    flagging nothing. A `qualifier_not_bound` refusal identifies the codes each reading refused
    on them cannot bind. Only a `variable_not_resolved` refusal did not find any measure in the
    part's words (`RegionResult.no_measure_matched`). A part whose readings refused on its
    roles, its form or its codes keeps a measure."""
    judged = state.interpretations.interpretations
    reason = state.interpretations.refusal_reason()
    if reason is None:
        # A menu emptied without recording why is a fault upstream. Refuse the part loudly
        # rather than answer from a menu nobody judged.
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
    """Whether an excluding mention of `scope` removes some recalled shape, so it is not
    marked idle (`source_choice.with_idle_exclusions`)."""
    return scope is not None and any(
        mention.polarity == "exclude" and position not in scope.idle
        for position, mention in enumerate(scope.mentions)
    )


def _excluded_out(
    interpretations: Sequence[Interpretation], scope: SourceScope
) -> list[Interpretation]:
    """`interpretations` whose shapes a part excluding sources under `scope` may still
    answer from (`_dataset_candidates`), each with its shape stamped for the part."""
    index = get_index()
    return [
        replace(i, shape=shape_for_part(i.shape, scope, index))
        for i in interpretations
        if _in_scope(i.shape, scope, index)
    ]


async def _record_shape_step(state: ResolveState) -> None:
    """Record the shape timing from the start of shape recall and emit the shape step."""
    state.timing["shape"] = now_ms() - state.shape_t0
    await _emit_step(
        state.emit,
        state.variable_index,
        "shape",
        ms=state.timing["shape"],
    )


def _dataset_candidates(
    shapes: Sequence[ShapeDraft], scope: ProvenanceScope | None
) -> list[ShapeDraft]:
    """The shapes a part under the source scope `scope` may answer from
    (`_in_scope`), each stamped with the datasets the part may answer it from and the
    dataset it names (`shape_for_part`). With no scope every shape stays.
    """
    index = get_index()
    return [
        shape_for_part(shape, scope, index)
        for shape in shapes
        if scope is None or _in_scope(shape, scope, index)
    ]


def _without_unasked_opt_in(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[ShapeDraft]:
    """`shapes` less each one only opt-in tables publish (`is_opt_in`) that a part not
    naming a source has no need of, so a bind reply cannot elect it.

    A table answers from its opt-in rows only when the part names it (`shape_for_part`)
    or asks a breakdown no other table offers. The other tables are the index families of
    the opt-in shape's five-tuple that a table which is not opt-in publishes and whose rows
    contain its measure values (`clients.graph.default_families_of`), whatever recall returned, so
    IATI's gross disbursements leave a part naming no source while the CRS's family includes
    gross disbursements, and recall adds a row of that family beside IATI's whatever else
    it returned (`clients.graph.with_rival_families`). ONE's imputed multilateral sectors
    and DAC2a's imputed multilateral ODA line are both attributed gross disbursements of
    financial flows. The opt-in shape stays when the question names a code
    (`ResolveState.pinned_part_matches`), or asks an operation over `category` of
    (`operation_slot_phrases`), one of its slots that none of those families' properties
    provide and that its tables do not fix on every row
    (`DatasetDeclaration.invariants`): "imputed multilateral aid to health" names a
    sector and "which sectors get the most imputed multilateral ODA" ranks the sectors,
    which only ONE's table breaks down, while "imputed multilateral ODA" names DAC2a's
    aid type and ONE's fixed flow type, so DAC2a's line answers it. A named code
    keeps the opt-in shape only when none of those families reads its phrase
    (`family_reads`, over the codes the phrase names in every code system,
    `_phrase_codes`): "purchase of equity" names IATI's transaction type 8, which no
    other table reads, so IATI stays. "ODA to Kenya" names the CRS flow type, a property
    the CRS family includes the property, so IATI leaves. A phrase of amount words alone (`AMOUNT_WORDS`)
    names the quantity every table counts and no breakdown, so "health spending" and
    "health expenditure", which read IATI's disbursements parent and type 4 on its shape, leave
    IATI out. A part naming a source keeps every shape its
    scope allows. An excluding part keeps the rule as it stands without the exclusion,
    so excluding a table opens no opt-in one, as `dfo_data_tools.indexes.code_index.views.members.eligible_among`
    keeps within one family."""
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
    """The interpretations of `judged` that read a family answering in place of the opt-in
    shapes `dropped` (`_without_unasked_opt_in`): the index families of each one's
    five-tuple that a table which is not opt-in publishes and that have its measure values
    (`clients.graph.default_families_of`). A refusal recorded on a reading of another
    family says nothing about the question those shapes would have answered."""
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
    """Whether every word of `phrase` is an amount word (`AMOUNT_WORDS`): it names the
    quantity a measure counts and no breakdown of it, whatever code a vocabulary reads in
    it."""
    words = [token.text.casefold() for token in word_tokens(phrase)]
    return bool(words) and all(word in AMOUNT_WORDS for word in words)


def _phrase_codes(match: QualifierMatch, index: CodeIndex) -> tuple[CodeRow, ...]:
    """The code rows `match`'s phrase names in every code system, in the plural or the
    singular (`CodeIndex.codes_by_tokens`), with the code it reads."""
    words = tokenize(match.matched_text)
    forms = (words,) if (less_s := singular(words)) is None else (words, less_s)
    rows = {row.dcid: row for form in forms for row in index.codes_by_tokens(form)}
    if (own := index.code_by_dcid(match.code_dcid)) is not None:
        rows.setdefault(own.dcid, own)
    return tuple(rows.values())


def _binding_elsewhere(state: ResolveState) -> list[ShapeDraft]:
    """The shapes the part recalled (`ResolveState.shapes_found`) whose codes another shape's
    menu reads as bound elsewhere (`_candidate_menus`). These are the recalled shapes
    before a named dataset narrows them, less each shape only opt-in tables publish
    (`is_opt_in`) that the part cannot answer from: one outside its source scope
    (`_in_scope`), or one a part naming no source has no need of
    (`_without_unasked_opt_in`). A part naming the CRS still reads
    "multilateral" in "multilateral ODA" as DAC1's aid type, while IATI, unasked, binds none
    of the purpose codes found only in its rows, such as `CRSPurposeCode11321`, on a CRS part.
    Built once per part (`ResolveState.binding_elsewhere`)."""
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
    """Whether a part under `scope` may answer `shape`. `scope.allowed` lists dataset ids
    (`CodeIndex.dataset_of`), a plain table's provenance or a declared Dataset's id for
    its member provenances.

    A shape of a family the index declares stays when a dataset publishing it is eligible
    under the scope (`part_datasets`, `dfo_data_tools.indexes.code_index.views.members.eligible_among`). On a family a
    dataset that is not opt-in publishes, an opt-in publisher answers only a part naming a
    source. A shape whose five-tuple the index lists without declaring a dataset
    (`shape_listed_rows`) stays when a listed row's dataset is one the scope allows.
    Any other shape, a table the index does not declare, stays when the scope allows a
    dataset the index does not declare, and the read applies the scope's member
    provenances to it (`SourceScope.provenances`, `dfo_data_tools.indexes.origin_catalogue.serving.catalogue.Catalogue.scoped`): a
    provenance the part excludes serves none of its data, and the availability read sees
    none of it. A declared dataset publishes only the index's rows, so a scope of declared
    datasets alone contains none of its data. A UN
    System Data Commons shape reaches here only when the scope allows a UN provenance
    (`phase_intake._un_shapes`)."""
    if shape_datasets(shape, index):
        return bool(part_datasets(shape, scope, index))
    listed = shape_listed_rows(shape, index)
    if listed:
        return any(not scope.allowed.isdisjoint(row.datasets) for row in listed)
    return not scope.allowed <= index.datasets.keys()


def _declined_terminal(state: ResolveState, *, llm_usage: dict | None = None) -> RegionResult:
    """The refusal of a part left with no reading it accepts. A part whose source scope
    removed a reading (`ResolveState.scope_removed_readings`) refuses
    ``qualifier_not_bound`` naming its sources: readings exist outside them and none inside
    is accepted. When the scope only excludes sources that refusal settles the answer, so
    the UN pass does not run (`exclusion_records`). A part naming a source is left to
    `source_choice.allows_un_system`. Any other part refuses ``variable_not_resolved``,
    including one whose prunes, run unscoped under an excluding scope, did not leave any reading."""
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
    """The sources a part refuses ``qualifier_not_bound`` on when it only excludes sources
    (`_out_of_scope_records`), marking the scope as settling the answer
    (`ResolveState.scope_settled`): our catalogue has the measure and the part left its
    publishers out, so the UN pass does not run. It is the one place that sets the mark,
    and three refusals name their sources through here: the exclusion did not leave any reading that
    seats, the model declined what it left (`_declined_terminal`), or the scoped read found
    the elected data excluded (`pipeline._excluded_from_the_place`). A refusal of the
    election for codes or rows the part's tables lack settles nothing, though it may name
    an excluded dataset (`phase_election._unserved_sources`)."""
    state.scope_settled = True
    return _out_of_scope_records(state.shapes_found, excluding)


def _out_of_scope_records(
    shapes: Sequence[ShapeDraft], scope: SourceScope
) -> tuple[ResolvedQualifier, ...]:
    """What a part whose scope leaves none of `shapes` cannot bind: the sources the scope
    was compiled from (`scope_records`), then each opt-in dataset the scope allows that
    publishes one of the shapes, which a part answers from only by naming it."""
    index = get_index()
    opt_in = dict.fromkeys(
        dataset
        for shape in shapes
        for dataset in shape_datasets(shape, index)
        if dataset in scope.allowed and is_opt_in(index, dataset)
    )
    return (*scope_records(scope), *(source_record(dataset) for dataset in opt_in))


def _bound_code_records(bindings: Sequence[SlotBindingDraft]) -> tuple[ResolvedQualifier, ...]:
    """Each code `bindings` bind on a what or how slot, as an unbound record under its
    label: what a part cannot bind when no table it may answer from has a row with all
    of them. A value bound as its slot's sole option (`sole_option_properties`) is one the
    request did not name, so it is no code the part cannot bind, whether a recall sample
    or the whole family backs it. A sampled claim can sit on an indexed five-tuple whose
    part datasets publish none of its rows; such a part, unserved, would answer once the
    claim is relaxed, as materialise relaxes it, and this rule only keeps the value out of
    the refusal."""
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
    """The character range of each word of `variable` that is one of the casefolded
    `words`."""
    return [
        (word.start, word.end) for word in word_tokens(variable) if word.text.casefold() in words
    ]


def _unread_words(
    variable: str, span: QualifierSpan, read: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """The character ranges of `span`'s words in `variable` that no range in `read` covers,
    in query order: the words of a term a shape's reading leaves unread."""
    return [
        (span.start + word.start, span.start + word.end)
        for word in word_tokens(variable[span.start : span.end])
        if not any(
            start <= span.start + word.start and span.start + word.end <= end for start, end in read
        )
    ]


class _UnreadRun(NamedTuple):
    """A run of a code term's words the elected shape's reading leaves unread: its
    character range in the variable and the term it belongs to."""

    start: int
    end: int
    span: QualifierSpan


def _unread_qualifier_runs(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> list[_UnreadRun]:
    """The words of the variable's code terms, read in every code system together, that the
    elected shape's reading leaves unread where it reads others, each run of adjacent
    words as one run, in query order.

    "multilateral ODA" is DAC1 aid type 2000 in every system together. A CRS shape reads
    "ODA" alone, so "multilateral" is unread there. Every span of the shape's reading
    counts as read, a measure value's included. A term the shape reads none of names no
    code the answer applies in part: "gross national income" is a CRS type of finance and
    the name of the measure on a GNI shape. A run overlapping a term in `recorded`,
    such as a phrase the bind model listed as unplaced, is left to that record. A word
    from the measure counts as read (`_series_words`, `_holds_word`): "grant" in "ODA grant
    equivalents", DAC2a aid type 201 "ODA grant" in every system together, is read on the
    grant-equivalent shape and is a run on an amount shape. So does a word the shape's
    datasets state of the rows the part reads (`_dataset_stated_words`): "bilateral" in
    "bilateral ODA", DAC1 aid type 1015 in every system together, is read on a CRS shape,
    whose every row is bilateral. On a shape with a denominator,
    function words count as read too: "as a share of GNI" in "ODA as a share of GNI", type
    of finance 2 in every system together, is read on the GNI share shape and is a run on
    an amount shape. A noun naming what the shape counts is read too (`_counted_nouns`):
    "population" in "urban population" is read on a person-count shape.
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
    """The text of each run `_unread_qualifier_runs` finds beside the recorded terms of
    `state.query_qualifiers` and the `withheld` ones (`_withheld_qualifiers`), which depart
    as the words a log-mode part leaves unapplied."""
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
    """The variable's code terms, `spans` read in every code system, that no shape in
    `shapes` can bind, each as an unbound record with evidence ``"unavailable"``.

    A part bound to a named dataset elects from that dataset's rows alone, so a code counts
    as available on a shape only when a row the dataset publishes of its five-tuple has the
    code or one of its descendants (`_part_codes`), whatever other publishers of the
    five-tuple contain. Such a term can bind on none of them: "grants" on imputed multilateral
    aid, whose rows have no type of finance, or a sector only another publisher of the
    five-tuple reports. A shape the index does not include has any code of a code system it
    declares a slot for. A span with a measure value is the measure's to read and is
    left alone, and so is a span inside one of `named`, the names of declared measures the
    variable names, and that the shape's reading recognises (`_measure_named_ranges`).

    `own_spans` contains `variable` as read in each shape's vocabulary
    (`qualifier_match.read_by_vocabulary`). A shape also has a term when spans of its
    reading, each matching a code on that shape, cover every word of the term. "OOF budget support"
    names DAC1 aid type 2210 in every code system together, which no CRS row contains, while
    a CRS shape reads "OOF" and "budget support" and has both. "multilateral ODA" stays
    refused on a CRS part: the CRS reading matches "ODA" and leaves "multilateral" unread.
    A word the shape's datasets state about the rows the part reads (`_dataset_stated_words`,
    which reads the text and places of `state`) is read: "bilateral" in "bilateral ODA
    grants" on a CRS part. So is a noun naming what the shape counts (`_counted_nouns`).
    "Population" names type of finance `CRSTypeOfFinance4`, which no table counting persons
    contains, and is the measure of `Count_Person`, so "urban population" on a part naming a
    source reads that source's urban population.
    The phrases the bind model's menu choices read (`chosen`, `_menu_choices`) count as
    such spans: "population" in "population policies" yields to the purpose chosen for
    the phrase.

    A term naming no code of a code system the shape declares a slot for restricts
    nothing where its words are the shape's measure. A word naming the measure
    (`_measure_word_ranges`) counts as read when every member the shape stands for has a
    name. "population" names type of finance `CRSTypeOfFinance4`, but every member's name
    on the population density shape is "Population Density", so "population density"
    on a part naming a demography table reads that table's population density. "police"
    in "population density for police" names a CRS purpose no member's name contains, so the
    part refuses. A code of a system the shape declares is present only when its rows contain it,
    whatever the members' names say.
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
        """The ranges of `shape`'s spans that have a code on it."""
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
        """`_measure_word_ranges` of `shape`, read once and only where a term needs it."""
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
    """The character range of each word of `variable` that names `shape`'s measure: a word
    that every member `shape` stands for names (`_shape_measure_words`), as the
    coverage rule's measure reader reads it (`_measure_reader`). Empty when any member has
    no name, since that member may lack the words the named members share."""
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
    """Find spans inside a declared name for the measure `shape` represents or its denominator.

    `named` (`ResolveState.declared_names`) is read once per part. Accept
    ``holds``, ``some`` or `base` from `measure_verdict.measure_verdicts` on
    `admissibility.draft_evidence`. Use `denominators` to identify the base `StatVar`.
    Membership arcs are unavailable for `shape` here, so its constraint summary can
    support `some` but cannot establish `holds`. Treat these spans as measure or
    denominator terms. For example, "GNI" names `CRSTypeOfFinance1` and
    `CRSTypeOfFlow40`, which no gross national income row reads as a code. It also names the
    declared measure gross national income, represented by the `"Gross national income"` shape.

    `named` has every declared name of the variable, partition labels and the quoted
    base included, where rule 4's `ResolveState.named_measures` contains measure nouns
    outside the base: a code term inside the base the shape divides by is read as that
    base, so "GDP" in "health expenditure as a share of GDP" is covered on a share of GDP,
    and a term inside the shape's partition label is read as that label. Return the matching
    ranges from `spans`."""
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
    """The variable's code terms, `spans` read in every code system, that name only codes
    `shape` cannot bind (`qualifier_lookup.bindable_codes` of its `shape_datasets`), one of
    them of a system `shape` declares, and whose words `shape`'s reading (`own_spans`)
    leaves partly unread, each as an unbound record with evidence ``"unavailable"``.

    A shape's reading skips such codes, so "population", `CRSTypeOfFinance4`, neither
    binds nor hides a purpose reading on a CRS shape, and "police", `CRSPurposeCode15132`,
    which appears only in IATI rows, is unavailable on one. Where nothing else reads the word,
    "population ODA" refuses on it. A term every word of which the shape reads
    otherwise yields to that reading, and so does one inside a phrase the bind model's
    menu choice reads (`chosen`, `_menu_choices`): "population policies" read as purpose
    13010 records no unavailable "population". So does a term inside one of `named`, the
    names of declared measures in the variable that the shape reads
    (`_measure_named_ranges`).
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
    """The variable's code terms, read in every code system, that the elected shape leaves
    partly unread and that another index family of its five-tuple and role class records
    while its family records none of their codes, each as an unbound record with
    evidence ``"unavailable"`` naming the datasets that serve those families
    (`ResolvedQualifier.held_by`).

    The climate finance tables share the CRS's five-tuples, so "adaptation" on a CRS
    disbursements answer names a policy objective ONE Data Climate Finance records and the
    CRS does not. Election keeps the family reading more of the query
    (`elect_five_tuple_family`), but a named source, a tie on the phrases read or a rival
    recall left out can still elect the family that drops the word, and the answer would
    report the CRS total. A family records a code as recall's closure and the election read
    it (`clients.graph.family_reads`, `retrieval.code_reads`), on the index alone, so the
    check applies regardless of what recall pooled. Families of one five-tuple are rivals when both bear
    roles or neither does, as election pairs them.

    A word counts as read where a span of the shape's reading covers it, a menu choice
    reads it (`_chosen_ranges`), the measure or dataset wording includes it as
    `_unread_qualifier_runs` reads them, or one of those datasets notes it (`_noted_words_read`).
    "bilateral" in "bilateral ODA", DAC1 aid type 1015, is read on a CRS shape, and "ODA" in
    "climate ODA" on ONE Data Climate Finance, which notes that its numbers count other
    official flows too. A term of amount words alone (`_names_an_amount`) names no
    breakdown: "spending" on a CRS shape is the CRS's amount, though IATI's shape
    reads its disbursements parent there. A shape the index does not include has no family to
    compare, and a term no rival records keeps the handling of the checks beside this one.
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
    """Whether a row of `family` declares a role other than the subject, as
    `shape.is_role_bearing` reads a shape."""
    return any(
        role != "observationAbout" for row in family.rows for role in row.observation_properties
    )


def _serving_datasets(families: Sequence[IndexFamily], index: CodeIndex) -> list[GraphRef]:
    """The declared datasets an unscoped question answers `families` from
    (`dfo_data_tools.indexes.code_index.views.members.eligible_among`), lowest rank first within each family, each once,
    by provenance and label. For the climate finance family that is ONE Data Climate Finance,
    whose other publishers are opt-in."""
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
    """The variable's code terms the elected shape cannot apply that the part refuses on,
    each as an unbound record with evidence ``"unavailable"``, in query order, with the
    elected shape as its near match.

    They are the terms another family of the shape's five-tuple records and the shape
    leaves unread (`_rival_held_qualifiers`), such as "adaptation" on a CRS answer, which ONE
    Data Climate Finance records. They are also the terms naming only codes no shape can bind
    (`_unbindable_qualifiers`): "multilateral ODA" names DAC1 aid type 2000, which a CRS part
    cannot apply, so the CRS ODA answer is the near match. On a part naming a source
    (`_names_source`) both join in every coverage mode, with the terms none of its tables'
    rows contains (`_undeclared_qualifiers`). On a part naming no source they join under
    ``SearchSettings.qualifier_coverage="refuse"`` only, and in log mode
    `_withheld_qualifiers` contains them. A term two checks record keeps the first record,
    in that order. For a term found only in a rival's rows, the record lists the datasets
    that contain it.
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
    """The terms another family of the elected shape's five-tuple records and the shape
    leaves unread (`_rival_held_qualifiers`), then the terms naming only codes no shape can
    bind (`_unbindable_qualifiers`) that no rival record covers, which a part refuses
    on or, in log mode on a part naming no source, departs as not applied."""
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
    """The variable's code terms that no shape offered to the bind call matches
    (`_undeclared_qualifiers`), on a part naming a source whose call elected no shape;
    empty on any other part.

    With no elected shape, no final bindings exist for `_unavailable_qualifiers` to read,
    and the term is the reason the call found nothing to elect: "education aid" on a part
    naming IDS, whose debt rows have no CRS purpose.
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
    """Whether the part's source scope includes a source (`SourceScope.named`), so its
    answer comes from those sources' tables alone."""
    return state.scope is not None and state.scope.named


def _withheld_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """The unavailable records `_unavailable_qualifiers` leaves out of the part's records:
    in log mode, on a part naming no source, the terms a rival family records and the terms
    naming only codes no shape can bind (`_inapplicable_terms`). The part answers without
    them and departs each as not applied: "ODA goods donations from France to Kenya"
    answers ODA and says "goods donations" was not applied. Empty otherwise."""
    if _names_source(state) or settings().qualifier_coverage == "refuse":
        return ()
    return tuple(_inapplicable_terms(state))


def _unavailable_record(
    span: QualifierSpan, code_rows: Sequence[CodeRow], *, held_by: Sequence[GraphRef] = ()
) -> ResolvedQualifier:
    """The unbound record of the term `span`, naming `code_rows`, that the part cannot
    apply, with the datasets in `held_by` that include it (`_rival_held_qualifiers`)."""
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
    """The codes `bindings` bind on `shape`'s what and how slots that a row of another
    publisher of its family contains and no row of the datasets answering the part
    (`ShapeDraft.datasets`) contains, itself or as a descendant (`_part_codes`), each as an
    unbound record under its label.

    Candidacy offers the bind model only the codes of a scoped part's tables, but a code
    the query text names is forced into the bindings after the model's
    (`_force_qualifier_bindings`), and one found only in a table outside the scope cannot match any of
    the part's rows. A code no publisher contains is left to the bindings, as it
    is for a part with no scope. A shape the index does not include has no rows to check.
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
    """What the default-reading collapse did to the menu. It alone removes members of shapes
    the index does not include, so the members absent from every surviving shape are
    the ones it removed."""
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
    """The price-basis order and requested years the default-reading collapse applies.

    A price basis is named by a free-axis match, or by a two-reading span ("PPP") whose
    measure reading one of `eligible_shapes` includes alone (`reading_for_shape`).
    `price_basis_order` ignores values of other axes. A trailing span's years are those its
    newest year may lie in (`dates.DateRequest.judged`), as every judgement checks whether data falls within it.
    """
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
    """Keep matches on declared constraint properties."""
    return tuple(m for m in matches if m.code_system in declared)


def _measure_query_matches(
    matches: tuple[QualifierMatch, ...], axes: Sequence[MeasureAxis]
) -> tuple[tuple[QualifierMatch, ...], frozenset[str]]:
    """Keep one query-named value per declared measure axis and return refused phrases.

    Conflicting values on one axis refuse that axis. Matches on undeclared axes are dropped.
    This reporting set includes free and basis axes. The caller separately limits which
    roles can steer measure collapse.
    """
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
    """Each text source read once in every code system and in each vocabulary
    (`qualifier_match.read_by_vocabulary`): the variable, then the query text when given,
    then each dropped phrase. The region path owns the first `owned`. The raw-text path
    owns the dropped phrases' warnings."""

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
    """Read ``variable``, optional ``query_text`` and each dropped phrase separately, so a
    match cannot span sources, each in every one of `vocabularies`, binding codes within
    the rows of its `datasets` entry (`qualifier_match.read_by_vocabulary`). The query's
    reading has no code naming only some of the words of one of `places`, the part's
    place names, or all of the words of one of `providers`, those it directs to the origin
    end (`place_spans.outside_places`), nor one within a name that the purposes `posted` are
    read from (`sector_choices.names_read`)."""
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
    """The part's texts read in every code system and in each vocabulary of `shapes`,
    each binding codes within the rows of its shapes' datasets (`vocabulary_datasets`,
    `_read_sources`): its variable, the raw query `query_text` with the part's places,
    providers and posted codes, and its dropped phrases."""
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
    """Write the variable's code spans in `sources` to the part: in every code system
    (`ResolveState.variable_spans_in_every_system`) and in each vocabulary read
    (`ResolveState.variable_spans_by_vocabulary`)."""
    state.variable_spans_in_every_system = sources.variable.everywhere.spans
    state.variable_spans_by_vocabulary = {
        vocabulary: reading.spans for vocabulary, reading in sources.variable.by_vocabulary.items()
    }


def _in_vocabulary(code_system: str, vocabulary: frozenset[str]) -> bool:
    """Whether a sidecar match or tie row on `code_system` belongs to `vocabulary`: a code
    system's row when the vocabulary has the system, a measure value always, as
    `qualifier_match.read_by_vocabulary` reads measure values in every vocabulary."""
    return code_system in vocabulary or code_system not in get_index().declarations


@dataclass(frozen=True, slots=True)
class _QueryQualifiers:
    """The query's qualifier matches and ties, one list per vocabulary, and the normalised
    phrases this region path owns."""

    matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    ties: dict[frozenset[str], tuple[QualifierTie, ...]]
    phrases: frozenset[str]


def _sidecar_ties(qualifiers: Sequence[CodedQualifier]) -> list[QualifierTie]:
    """Each sidecar span naming two or more ``CodeRow`` values, as a tie."""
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
    """The query phrases each shape's family reads in its codes (`query_phrases_read`),
    in the shape's vocabulary's matches and ties in `query`, each shape read once."""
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
    """The words of the part each shape's datasets note (`dataset_noted_words`), each shape
    read once."""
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
    """The phrases each shape reads in its codes (`codes_read`) and, where it reads any,
    the words its datasets note (`noted_read`), so a noted word only qualifies a reading.
    The party reading (`with_party_reading`) and the unasked-axes rule
    (`place_roles.without_unasked_axes`) compare shapes of different five-tuples by these.
    "Climate ODA from Germany" reads {"climate", "oda"} on ONE Data Climate Finance and
    "ODA from Germany" reads nothing of the climate table's codes, so its noted "ODA"
    reads nothing there either. The family election weighs noted words beside each rival
    instead (`bound_values.elect_five_tuple_family`)."""

    def phrases_read(shape: ShapeDraft) -> frozenset[str]:
        codes = codes_read(shape)
        return codes | noted_read(shape) if codes else codes

    return phrases_read


def _stated_words_reader(state: ResolveState) -> Callable[[ShapeDraft], frozenset[str]]:
    """The words of the part each shape's datasets state of the rows it would read
    (`_dataset_stated_words`), each shape read once."""
    index = get_index()
    stated: dict[int, frozenset[str]] = {}

    def stated_words(shape: ShapeDraft) -> frozenset[str]:
        if id(shape) not in stated:
            stated[id(shape)] = _dataset_stated_words(shape, index, state)
        return stated[id(shape)]

    return stated_words


def _unlocated(match: QualifierMatch) -> QualifierMatch:
    """`match` without offsets, for a match read from text other than the variable."""
    return replace(match, start=None, end=None)


def _match_query_qualifiers(
    sources: _SourceReadings,
    *,
    qualifiers: Sequence[CodedQualifier] | None = None,
    vocabularies: Iterable[frozenset[str]],
) -> _QueryQualifiers:
    """Collect raw qualifier matches and ties per vocabulary, and the phrases owned by this
    region path, from `sources` read in each of `vocabularies`.

    Return matches and ties before shape admission. The owned phrases are those any
    vocabulary matches or ties in the variable and query text, and the typed sidecar's;
    dropped phrases are left out because the raw-text path already owns their warnings.

    Sidecar matches and tie rows join each vocabulary that declares their system
    (`_in_vocabulary`). Matches deduplicate by ``(code_system, code_dcid)`` and ties by
    their row sets. A sidecar phrase stays owned even when its match is a duplicate, and a
    match of a code the part also posts by its number is marked as the posted one is
    (`QualifierMatch.posted`), so the posted codes stay one list. Full
    qualifier spans are collected separately.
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

        # Only the variable's matches keep their offsets (`QualifierMatch.start`).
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
    """Keep each candidate shape's matches (`for_shape`), with `also`, on the constraint
    properties that shape declares, merged in shape order (`merge_lists`).

    Election vetting narrows them to the chosen shape. The caller supplies the shared raw
    matches so each variable's text is recognised once per vocabulary.
    """
    return merge_lists(
        _filter_admitted_matches((*for_shape(matches, shape), *also), shape_vocabulary(shape))
        for shape in shapes
    )


class _ShapeTies(NamedTuple):
    """One reading of a shape's ties (`_admit_qualifier_ties`): the rows that promote to
    matches, the ties bind chooses among, and the ties the shape declares a system of but
    whose codes its family contains none of, which bind is not offered and election reports
    as dropped."""

    promoted: tuple[QualifierMatch, ...]
    admitted: tuple[QualifierTie, ...]
    unheld: tuple[QualifierTie, ...]


def _admit_qualifier_ties(
    shapes: list[ShapeDraft],
    ties: Mapping[frozenset[str], tuple[QualifierTie, ...]],
    *,
    holds: Callable[[ShapeDraft], Callable[[QualifierMatch], bool]],
) -> _ShapeTies:
    """Narrow each candidate shape's ties (`for_shape`) to rows whose properties that
    shape declares and whose family contains the codes (`holds`, the reading the five-tuple
    family election compares. `ResolveState.held_codes_of` keeps one per shape). "ODA"
    ties the CRS flow type and DAC2a's ODA code on ONE's imputed sectors table, whose rows
    have only the flow type.

    Drop a tie of no declared system, promote a single surviving row to an ordinary match,
    and likewise a row every other surviving row is under (`_broadest_row`): nested rows
    are one reading, which the ancestor answers without narrowing the phrase, as admission
    keeps the broadest code of a union ("ODA grants" binds the grants finance type, not the
    standard grant under it). Pass other ties with two or more rows to the model for
    election, vetted after shape choice. Each tie is one question, which code a phrase
    names, so an identical tie the variable and the query text both include is kept once:
    asked twice, the model may answer each copy with another row. A tie of a declared
    system whose codes the family contains none of, though rows of another family do, is
    `unheld`. A shape's reading skips codes absent from every row of its vocabulary's datasets
    (`vocabulary_datasets`), so they form no tie.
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
    """The row of `rows` whose code every other row's code is at or under
    (`CodeIndex.descendants`), a lone row included, else `None`."""
    index = get_index()
    for row in rows:
        under = set(index.descendants(row.code_dcid))
        if all(other.code_dcid in under for other in rows):
            return row
    return None


def _each_once(lists: list[list[QualifierTie]]) -> tuple[QualifierTie, ...]:
    """The ties of `lists` in first-seen order, each tie once: ties of one phrase, compared
    casefolded (`QualifierTie.phrase`), over the same codes are one tie."""
    once: dict[tuple[str, tuple[tuple[str, str], ...]], QualifierTie] = {}
    for tie in (tie for ties in lists for tie in ties):
        key = (tie.phrase, tuple((row.code_system, row.code_dcid) for row in tie.rows))
        once.setdefault(key, tie)
    return tuple(once.values())


def _shape_qualifiers(
    state: ResolveState, shape: ShapeDraft, *, query: _QueryQualifiers | None = None
) -> tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...], tuple[QualifierTie, ...]]:
    """`shape`'s admitted qualifiers and ties: its vocabulary's matches on the properties
    it declares, the code reading of each two-reading span it reads as the code
    (`reading_for_shape`), then its exclusive tie rows, promoted; its ties with two or
    more rows, and its unheld ties (`_ShapeTies.unheld`). The matches and ties are
    the part's (`ResolveState.query_qualifier_matches`), or `query`'s where given."""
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
    """Keep only matches whose constraint property the elected shape declares."""
    return _filter_admitted_matches(matches, shape_vocabulary(shape_draft))


class _Operation(NamedTuple):
    """How a match's codes combined with another match's on its code system, and the codes
    the two asked for before the combination simplified them, in variable order."""

    operation: Literal["union", "refinement"]
    selected: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Combination:
    """How the admitted matches of one variable combine, per code system.

    `values` has each code system's codes once combined. A system whose matches leave
    each other unresolved, or whose every match an exclusion removes, has none.
    `operations` has the operation of each located match that combined with another, by
    its offsets. `unsupported` has each exclusion or comparison phrase, with whether it
    compares two codes of one system that do not nest.
    """

    values: dict[str, tuple[str, ...]]
    operations: dict[tuple[int, int], _Operation]
    unsupported: tuple[tuple[GoverningConnective, bool], ...]


def _offsets(match: QualifierMatch) -> tuple[int, int] | None:
    """`match`'s offsets in the variable, or `None` for a match read from other text."""
    if match.start is None or match.end is None:
        return None
    return match.start, match.end


def _nests_under(codes: Iterable[str], broader: Sequence[str], index: CodeIndex) -> bool:
    """Whether every one of `codes` is one of `broader` or a descendant of one."""
    return all(any(code in index.descendants(b) for b in broader) for code in codes)


def _combine_matches(
    variable: str, matches: Sequence[QualifierMatch], index: CodeIndex
) -> _Combination:
    """Combine the admitted matches on each code system by the connective between each
    pair, read from `variable` (`qualifier_lookup.joins`).

    Matches a union connective joins form a union: each code that nests under another of
    the union drops, so "HIV/AIDS and population policy, programme, and reproductive
    health" binds 130, and codes that do not nest bind a set, as "health and education"
    binds {120, 110}. Two unions joined any other way, or by nothing, are a refinement when
    one's codes nest under the other's, and the narrower binds: "malaria control within
    health" binds 12262. Otherwise they leave each other unresolved and the system is not
    forced. A match without offsets joins its neighbours by nothing, and does not take any part when
    a located match names its code, so "health and education ODA" with the query text
    "health and education ODA to Kenya" still binds {120, 110}. The codes a part posts by
    their numbers are one list, so they form a union, which joins the codes of other words that
    neither nest under it nor hold it: "aid for health" with 110 posted. Posted codes the
    question compares (`QualifierMatch.compared`) join nothing. Codes a comparison
    connective governs form no union with each other. A match an exclusion connective
    governs, and each match a union joins to it, drops from the combination, so "health
    excluding malaria control" binds 120, the code the phrase before the connective names.
    A system whose every match drops is not forced, so "ODA excluding health" keeps the
    model's binding, and the excluded code's record judges it.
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
        # A match of the query text or a dropped phrase is a union, unless it
        # copies a code the variable names, which combines at the variable's offsets.
        named = {m.code_dcid for m in located}
        others = [m for m in system_matches if _offsets(m) is None and m.code_dcid not in named]
        left_out = named.difference(m.code_dcid for union in unions for m in union)
        listed = [
            m for m in system_matches if m.posted and not m.compared and m.code_dcid not in left_out
        ]
        # The words may already join the posted codes to others: "health and education" with 120.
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
    """Replace each admitted property's binding with the codes its matches and the bind
    model's menu choices (`chosen`, `_menu_choices`) combine into (`_combine_matches`), a
    value for one code and a set for several, and return the bindings with the properties
    so replaced.

    `"refugee costs in donor countries ODA"` binds DAC1's in-provider refugee costs, which nest
    under ODA, in either word order. A property whose matches leave each other unresolved
    keeps the model's binding, which the qualifier dispositions then judge. A menu choice
    combines as a match at its phrase, so "population policies and reproductive health"
    binds 130 whether the model chose 13010 or 130 for "population policies". The caller
    leaves out the terms a choice reads in place of (`_unchosen_matches`), and a code of
    the model's binding that no menu offered drops from a property the choices bind.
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
    """Log admitted matches. Keep raw ``matched_text`` in traces, outside prompts."""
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
    """Normalise admitted phrases with strip and casefold for exact warning comparisons.

    Substring matching could hide a warning for a broader dropped phrase. A phrase of
    `qualifiers` is admitted too where words of the query stand for its one code alone, so
    the match is of those words ("Conflict, Peace & Security" beside the posted code 152).
    "Health" stands for 120 and 130 (`concept_grouping`), so it admits a posted 120 only
    where the question writes "health" for it (`QualifierMatch.shown`).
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
    """Return bound when a final bound value identifies a recorded code or a descendant of one,
    or names an ancestor of a recorded code included in `union`, the codes selected by a
    recorded union.

    "HIV" in "HIV/AIDS and population policy, programme, and reproductive health" is
    bound when 130 binds, since the union asked for both. Any other ancestor leaves the
    code unbound. Spans and ties share this rule.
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
    """Whether `phrase` is a per-person rate base that `shape`'s denominator includes.

    No constraint slot has a denominator, so the bind model can list "per 100 people" as
    unplaced on a shape whose measurementDenominator is a count of persons
    (`quantity.normalisation_class` under the leg's `kinds`).
    """
    return (
        PER_HEAD_RATE_BASE_RE.fullmatch(phrase.strip()) is not None
        and normalisation_class(shape, kinds=kinds) == "per_person"
    )


def _names_answering_dataset(phrase: str, state: ResolveState, index: CodeIndex) -> bool:
    """Whether every word of `phrase` occurs in the declared label of the dataset the part
    answers from, or in the words that dataset states or notes (`_dataset_stated_words`,
    `_noted_words_read`): the settled
    dataset (`ResolveState.settled_dataset`), else each dataset the elected shape answers
    from (`ShapeDraft.datasets`), since election may serve any of them.

    Election applied such a word by choosing the table: "imputed" in "imputed education aid"
    picks "ONE Imputed Multilateral Sectors", whose name describes every row it serves. A
    stated word is true of every row the part reads: "bilateral" on the CRS, and the label
    "bilateral OECD" is true of the CRS by its label and stated word together.
    """
    words = _casefolded_words(phrase)
    label_words = _answering_dataset_label_words(state, index)
    if not words or label_words is None:
        return False
    stated = _dataset_stated_words(state.shape_draft, index, state)
    return words <= label_words | stated | _noted_words_read(state.shape_draft, index, state)


def _casefolded_words(text: str) -> frozenset[str]:
    """The casefolded word tokens of `text`."""
    return frozenset(word.text.casefold() for word in word_tokens(text))


def _answering_dataset_label_words(
    state: ResolveState, index: CodeIndex, shape: ShapeDraft | None = None
) -> frozenset[str] | None:
    """The casefolded words contained in every declared label of the datasets the part answers from (`_names_answering_dataset`), or `None` when the part answers from none the
    index declares. They are read for `shape`, the elected shape by default, as
    `ResolveState.settled_dataset` reads the elected one. That is the dataset `shape`
    names, or each dataset it answers from."""
    labels = [dataset.label for dataset in _answering_datasets(shape or state.shape_draft, index)]
    if not labels:
        return None
    return frozenset.intersection(*(_casefolded_words(label) for label in labels))


def _answering_datasets(shape: ShapeDraft, index: CodeIndex) -> list[DatasetDeclaration]:
    """The declared datasets `shape` answers from: the dataset it names
    (`ShapeDraft.named_dataset`), else each dataset it answers from (`ShapeDraft.datasets`),
    as `ResolveState.settled_dataset` reads the elected shape."""
    settled = shape.named_dataset
    datasets = (settled,) if settled is not None else shape.datasets or ()
    return [index.datasets[dataset] for dataset in datasets if dataset in index.datasets]


def _dataset_stated_words(
    shape: ShapeDraft, index: CodeIndex, state: ResolveState | None
) -> frozenset[str]:
    """The words of the part that every dataset `shape` answers from states of the rows the
    part reads on it (`DatasetDeclaration.stated_words`). The datasets are those the shape
    names or candidacy stamped on it, and before candidacy, as in the family election, those
    publishing its family (`measure_election.declared_datasets`), none for a shape the index
    does not include.

    A dataset states a word of the rows with one measured property, and where it names a
    kind of party, of those whose party on that flow axis is of the kind. "bilateral" is true
    of a CRS `amount` shape, every row of which is a flow from one provider to one
    recipient, and on a DAC2a one when the part binds its destination to countries only
    (`parties_of_kind`), since DAC2a's flows to a multilateral organisation are core
    contributions. No DAC2a shape has that property when the part leaves the recipient open.

    The part states a word where its variable or a typed qualifier phrase contains it as a
    modifier of the measure (`place_roles.part_states`): "bilateral ODA", "net bilateral
    ODA". A word inside another ("non-bilateral"), one an occurrence negates or excludes
    in those texts, and one standing past a function word or a connective ("ODA net of
    bilateral flows") names something else and is not stated. A part with none
    of the words the datasets declare reads no place, and so does a call with no `state`,
    as a resubmit makes.

    A word naming a party `shape` binds (`place_roles.held_party_words`) is read too:
    "multilateral" in "multilateral ODA to Kenya" on a DAC2a shape, whose provider it binds
    to the multilaterals total."""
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
    """The noted words of the part that every dataset `shape` answers from declares
    (`DatasetDeclaration.noted_words`, `measure_election.declared_datasets`), each dataset's
    declaration in turn. The part states a word as it states a dataset's stated word
    (`place_roles.part_states`), such as "aid" in "adaptation aid from Germany" on ONE Data
    Climate Finance.

    The family election reads one beside a rival only on a family that reads a phrase of codes in its vocabulary that the rival does not read (`bound_values.elect_five_tuple_family`), so `"aid attributed to donors"` keeps DAC2a's imputed line beside the climate table, which reads
    only the measure DAC2a reads too. Recall reads none, so "aid to Kenya" draws no climate
    finance table into its pool."""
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
    """Each word some declared dataset notes (`DatasetDeclaration.noted_words`) that the part
    states (`place_roles.part_states`), once, in the code index's dataset order. The answer
    states the note each dataset it is served from declares on them (`asked.noted_warnings`),
    and its `asked.question` records them, so a rebuilt part states the notes of the
    datasets it then reads: a switch from a dataset noting none of the words to one noting
    "aid" states that dataset's note."""
    return tuple(
        dict.fromkeys(
            noted.word
            for dataset in get_index().datasets.values()
            for noted in dataset.noted_words
            if part_states(state, noted.word)
        )
    )


def _noted_words_read(shape: ShapeDraft, index: CodeIndex, state: ResolveState) -> frozenset[str]:
    """The casefolded words of each entry some dataset `shape` answers from notes that the
    part states (`measure_election.declared_datasets`, `place_roles.part_states`), such as
    "aid", and "official", "development" and "assistance" where the part states "official
    development assistance".

    The answer states the note of each dataset it is served from on such a word
    (`asked.noted_warnings`), and any declared dataset may serve it, so a word one of them
    notes is read: a shape ONE Data Climate Finance and a table noting nothing both publish
    reads "aid", and an answer served from ONE's table states its note with no warning that
    "aid" was not applied."""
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
    """`shapes`, or, on a part read with a word naming a party (`ResolveState.party_sets`),
    the shapes that bind the party (`place_roles.held_party_words`) and read every phrase
    any other pooled shape reads.

    A shape binding the party reads the word as it reads a phrase of its codes
    (`phrases_read`, `phrases_within`). "Multilateral ODA to Kenya" reads "ODA" on the CRS
    and "ODA" and "multilateral" on DAC2a, so DAC2a's shapes are the pool and every answer
    comes from the multilaterals total. The party reading is withdrawn
    (`PartyReadingWithdrawn`) where no pooled shape binds the party, where another shape
    reads a phrase no binding shape reads, as the CRS reads the sector of "multilateral aid
    for education to Kenya", and where another shape reads the word as a separate value,
    in a phrase of its codes or by a graph label (`_holds_value_labelled`), as a World Bank
    IDS creditor type in "multilateral loans to Kenya"."""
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
    """Whether a member `shape` stands for has a constraint value
    (`shape_constraint_values`) whose graph label (`ShapeDraft.value_labels`) has the
    casefolded `word`. A value the code index knows is read in a phrase of its code and
    counts for nothing here, as in `value_requirements`."""
    labels = shape.value_labels or {}
    return any(
        index.code_by_dcid(value) is None and word in _casefolded_words(labels.get(value, ""))
        for _prop, value in shape_constraint_values(shape)
    )


# Four digits standing alone as a word, a year the part's window reads.
_YEAR_RE = re.compile(r"\d{4}")

# The words of a camelCase dcid ("FinancialFlow", "measuredValue").
_CAMEL_WORD_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def _ratio_words(shape: ShapeDraft) -> frozenset[str]:
    """The words a shape that divides by a denominator states by its division: the ratio
    words (`RATIO_WORDS`) and the words of the denominator's noun
    (`measure_noun.denominator_noun`, "GNI" for a GNI denominator), casefolded. A shape with
    no denominator has none, and "as a share of GNI" restricts it."""
    if shape.meas_denom_dcid is None:
        return frozenset()
    return RATIO_WORDS | _casefolded_words(denominator_noun(shape.meas_denom_dcid) or "")


def _series_words(shape: ShapeDraft) -> frozenset[str]:
    """The casefolded words of `shape`'s measure: its population type name,
    each camelCase word of one of its five dcids ("grant" and "equivalent" of the measured
    property `grantEquivalent`), and its ratio words (`_ratio_words`)."""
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
    """Whether `words` have the casefolded `word`, or every part of it a hyphen joins:
    "grant-equivalent" is read where "grant" and "equivalent" are."""
    return word in words or ("-" in word and all(part in words for part in word.split("-")))


def _conversational_words(
    state: ResolveState, index: CodeIndex, shape: ShapeDraft | None = None
) -> Callable[[str], bool]:
    """Whether a casefolded word names nothing the part restricts beyond what `shape`, the
    elected shape by default, already states: a function word (`FUNCTION_WORDS`), an
    amount word (`AMOUNT_WORDS`: "spending", "flows"), a word naming data itself
    (`DATA_WORDS`: "data" in "health data"), a flow verb (`FLOW_VERBS`:
    "received" in "net ODA received by Kenya"), a word from the measure
    (`_series_words`: "financial", "flow", "amount", and on a shape with a denominator a
    ratio word or a word of the denominator's noun), a word present in every label of the
    datasets the part answers from, a word those datasets state of the rows the part reads
    (`_dataset_stated_words`: "bilateral" on the CRS, and on DAC2a to a country), a word
    one of them notes (`_noted_words_read`: "aid" on ONE Data Climate Finance), the declared
    plain name of a slot the shape declares,
    singular or plural, a word that slot's declared default reads
    (`DeclaredDefault.when_named`: "aid" reads ODA on the CRS flow type), or a year. A
    hyphenated word is read when each of its parts is (`_holds_word`), so
    "grant-equivalent" is read on a grant-equivalent shape and refuses on an amount shape.

    The shape's label reads nothing. It names the representative member, whose
    constraint values ("gross disbursements (population policies and reproductive health,
    ...)") would otherwise read the words a restriction applies.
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


# The words a run of unread words reaches past to its neighbours
# (`_unread_runs`). Articles and the two prepositions below are
# transparent only while walking backward from a post-code restriction. They
# can separate that restriction from the code it narrows without introducing a
# semantic operation or a clause boundary.
_TRANSPARENT_NEIGHBOUR_GAPS = frozenset({"a", "an", "the", "for", "with"})
_SKIPPED_NEIGHBOURS = AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _TRANSPARENT_NEIGHBOUR_GAPS


class _UnreadWords(NamedTuple):
    """A run of adjacent words of the variable no reader covers, by token position: the
    code spans its neighbouring tokens lie in (`adjacent`), else those a union connective
    beside it joins it to (`joined`). Both are empty for a run beside no code span."""

    first: int
    last: int
    adjacent: tuple[QualifierSpan, ...]
    joined: tuple[QualifierSpan, ...]


# A reader of the variable's words, under the name its verdict gives the words it reads
# (`_unread_runs`): the character ranges it reads, or a test of one casefolded word.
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
    """The character range `span` reads in `tokens`: the span, widened over each run of
    adjacent words on either side that appear in the casefolded label or a synonym of every code row
    in the span. Function words and connectives do not widen it, so the
    reach stops at "and" or "excluding" and joins no span to its neighbour."""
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


# The code system of the sectors and purposes of aid.
_PURPOSE_SYSTEM = "crsPurpose"

# The code system of the types of flow, whose names' words ask for a flow, and the words that
# do beside them: "food aid", "budget support", and "public aid" for official aid.
_FLOW_SYSTEM = "crsTypeOfFlow"
_FLOW_WORDS = frozenset({"aid", "support", "public"})
_SECTOR_NOUN = fold_word("sector")

# Words in the names of purposes that people say of any aid ("international aid", "the aid
# budget", "aid levels"). Alone they name no sector, so the binder's rating decides them. Directly
# before "sector" they name one: "aid to the financial sector".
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
    """The folded words that the names of purpose codes and of `SECTOR_CHOICES` hold, less those
    that ask for a flow,
    `FUNCTION_WORDS`, `CONNECTIVES`, and the words of each code of `other_systems` that a shape
    of `datasets` can bind (`bindable_codes`)."""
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


# The noun of the DAC's terms for all that moves to a country: "total resource flows".
_FLOW_NOUN = fold_word("flows")


def _other_term_words(state: ResolveState, index: CodeIndex) -> frozenset[str]:
    """The folded words of the variable that belong to a term of another kind than a sector:

    - two words that stand together in a name of another code system (`other_name_pairs`):
      "budget support", "multilateral organisations". Neither says it alone.
    - a word a dataset declares for a kind of party (`DatasetDeclaration.stated_words`,
      `party_words`): "bilateral", and "multilaterals" in "aid to multilaterals".
    - a noun for a party or a place (`class_noun_axis`): "donors".
    - a word directly before "flows" that no purpose's name opens with (`following_words`), so
      that alone it says no sector: "resource" in "total resource flows"."""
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
    """The folded words that name a sector on `shape` (`_purpose_words`), less those the
    variable says as part of another term (`_other_term_words`) or of any aid
    (`_GENERAL_WORDS`). Only a shape of the
    aid tables has any, one with a slot on a code system of the index. A table with no sectors
    states its measure by the names of its own codes, so their words name none there:
    "multilateral organisations" on DAC1."""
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


# The codes a refusal names for the words of a sector.
_CLOSEST_SECTORS = 3


def _closest_sectors(words: Iterable[str], index: CodeIndex) -> list[GraphRef]:
    """The purpose codes whose names have the most of `words`, sectors before the purposes
    within them, at most `_CLOSEST_SECTORS`. Where some of `words` are names of
    `SECTOR_CHOICES`, every sector the table gives those names, however many."""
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
    """The runs of the variable's words that no reader in `ranges` or `words` and no
    connective between two of `code_spans` covers, and no date phrase forms
    (`time_bind.parse_time_text`), with the code spans beside each (`_UnreadWords`), and
    each word's verdict (`_Reading`). A run is adjacent words with no separator between
    them. Its neighbours lie past the amount words, data words and flow verbs beside it,
    so "maternal" in "maternal data ODA" and "water" in "water spending ODA" lie beside
    "ODA".

    A member's name does not read a word that narrows the sector it stands before
    (`narrows_sector`). The names of all education's series hold "secondary", and "secondary
    education aid" asks for less than they count. The word after a sector is read, as "care"
    in "health care aid". Nor does it read a word of `sectors` (`_sector_words`) beside no
    sector: the recalled members of all aid can share "reconstruction", which no answer of
    all aid applies.

    A code span reaches over adjacent words that occur in the label or a synonym of every
    code it names (`_code_span_reach`), so they are read and the span's neighbours
    lie past them. "multilateral" beside "imputed", DAC2a aid type 106 "imputed
    multilateral ODA", is read, and "grants" in "imputed multilateral grants" lies beside
    the span."""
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
        """Whether `word` stands directly before a sector's words and is a word of purpose
        names alone (`purpose_only_words`), as "secondary" in "secondary education"."""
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
        """Whether `word` is one of `sectors` and does not follow a code's words."""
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
        """The code span a union connective at `position` joins the run to, reading away
        from the run by `step`."""
        if not 0 <= position < len(tokens):
            return None
        if tokens[position].text.casefold() not in UNION_CONNECTIVES:
            return None
        return code_span_at(position + step)

    def neighbour(position: int, step: int) -> int:
        """The position of the first token from `position` by `step` that is not a skipped
        word outside a code span. "maternal" in "ODA for maternal care" lies beside
        "ODA", while "and" in "girls and health" stays the token beside "girls"."""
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

    current_year = durable_memo.today().year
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
    """The candidate menu of each phrase of the variable `shape`'s reading leaves partly
    unread, in query order. A menu lists what the bind model may read the phrase as.

    The phrase's unread words are a run beside a code span `_unread_runs` finds, read
    before any bind output exists by the spans of the shape's reading, the part's entity
    texts, the ranges naming a party the part binds (`ResolveState.party_alias_spans`), the words
    `_conversational_words` accepts for `shape`, a connective between two code spans and a
    date phrase. A code term read in every code system together that names a code another
    shape the part recalled binds (`ResolveState.shapes_found`, before a named dataset
    narrows them), one declaring the code's system whose family contains it
    (`ResolveState.held_codes_of`), is read too, and `shape` leaves its words to the
    coverage rule. A shape only opt-in tables publish binds nothing elsewhere when the part
    cannot answer from it (`_binding_elsewhere`): "culture" in "culture ODA" is purpose
    16066, which appears only in IATI rows, and with IATI left unasked a CRS shape keeps its
    menu for "culture". "imputed" in "imputed education aid" is DAC2a aid type 106, which
    the imputed multilateral shape binds. This excludes "imputed student
    cost" from the CRS menu. "multilateral" in "multilateral ODA", DAC1 aid type 2000, stays an
    unavailable term on a part naming the CRS. "ODA loans" is DAC2a aid type 218, and
    with no recalled shape matching it, "loans" retains its menu, which offers type of
    finance 420. "population", type of finance 4, binds on no shape and keeps its menu.
    Its candidates are `CodeIndex.candidate_codes` over the run's words, with
    the words of the code terms beside it as context and their codes as seeds, in the code
    systems `shape` declares, less the codes absent from its family
    (`ResolveState.held_codes_of`). The candidate test follows the index's bounded menu, so a
    shape whose family includes fewer codes is offered a subset of the same menu. A phrase has a menu
    only when one of its matching codes is a lexical hit, sharing a word of the run: no CRS
    purpose shares "maternal", so "maternal health" is read as it is with no menu. A code
    system keeps its candidates when it has one other than the seeds.

    The phrase spans its run and each code term beside it whose code system kept its
    candidates. "infant health" is "infant" beside "health", and its menu offers the hit
    12240, then 120 and the relatives of each. "contraceptive services ODA" leaves "ODA"
    outside the phrase "contraceptive services", whose menu leads with 13030, since the menu
    does not offer any flow type but ODA itself. "population policies and reproductive health" contains
    the phrase "population policies", which "and" joins to 130.

    A shape the query's places do not bind to (`placed_roles` refuses) has no menu. It
    refuses whatever the model binds on it, and a menu would lift it in the model's
    election: on `"how much do African countries spend on their own health care?"` the CRS
    flow shape, which takes "African countries" in no role, would offer "general
    government and civil society support" for "domestic general government health", and
    the model would elect it over the expenditure measure that answers.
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
    """The code `row` as a match: located at `menu`'s phrase, which a model choice from that
    menu reads, or unlocated, for the code-candidate test. Its source is the code's label."""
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
    """The codes `bindings` bind that the bind model chose from a candidate menu of `shape`
    (`_candidate_menus`) and that read its phrase, each as a match located at the phrase,
    in binding order.

    A code is chosen only on the code system its binding names and on exactly one of the
    menus. A code on two menus belongs to neither. Every menu code belongs to the family of a `shape` in the menu. A chosen code reads its phrase only when it is a lexical hit of the menu
    (`CandidateMenu.hits`) or a descendant of one. Vetting then forces it in place of the
    terms inside the phrase on its code system (`_force_qualifier_bindings`), and the part
    records the phrase with evidence ``"model"`` (`_model_records`). The terms' codes themselves,
    the ancestors of hits and the children of the terms' codes read nothing, so the terms
    force as they would with no menu, so 121 chosen for "infant health", whose menu's one
    hit is 12240, leaves "health" to bind 120.

    A chosen hit reads the phrase as the furthest of its ancestors among the menu's hits
    whose label or synonyms share every word of the phrase its share
    (`_broadest_reading`), because the phrase names no narrower kind than that ancestor.

    A choice refines the terms of `terms` inside its phrase on its code system. It reads
    the phrase only when, for each such term, its code is the term's code or lies under it,
    or its label or a synonym has every content word of the term (`_holds_every_word`).
    41081, "environmental education and training", chosen for
    "environment education" reads the phrase in place of 110, the code "education" names,
    though it lies under 410. 15180, "ending violence against women and girls", chosen for
    "girls education" reads nothing, because it lies outside 110 and has no "education",
    so "education" keeps 110 and "girls" stays unread.

    A code below a hit that a term of the variable outside the phrase names is that term's, and
    reads nothing here: 14031 is "basic drinking water supply" in "basic drinking water supply
    and sanitation", so "sanitation" stays unread. A hit of the menu reads both phrases, as
    130 reads "population policies" beside "reproductive health".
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
    """Whether the label or a synonym of the code `dcid` has every content word of
    `text`, less `FUNCTION_WORDS`, compared as `CodeIndex.words_shared` compares them."""
    words = [word.text for word in word_tokens(text) if word.text.casefold() not in FUNCTION_WORDS]
    return bool(words) and all(index.words_shared(dcid, [word]) for word in words)


def _broadest_reading(row: CodeRow, menu: CandidateMenu, index: CodeIndex) -> CodeRow:
    """The code a choice of `row` from `menu` reads the phrase as: the furthest ancestor of
    `row` among the menu's hits whose label or synonyms share every word of the phrase that
    `row`'s share (`CodeIndex.words_shared`), else `row`. A code outside the hits, the
    model's refinement below one, is itself.

    Type of finance 420 (synonym "loan instrument") and its child 421 ("standard loan")
    share only "loans" with "education loans", so 421 chosen reads as 420. The phrase
    names no kind of loan.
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
    """`matches` less each term a code in `chosen` (`_menu_choices`) reads in place of
    (`_reads_in_place_of`)."""
    return tuple(
        match
        for match in matches
        if not any(_reads_in_place_of(choice, match) for choice in chosen)
    )


def _reads_in_place_of(choice: QualifierMatch, term: QualifierMatch) -> bool:
    """Whether the menu choice `choice` reads in place of `term`: a term on the choice's
    code system inside the choice's phrase."""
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
    """Each phrase a menu choice reads (`ResolveState.menu_choices`) as a span naming the
    chosen code."""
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
    """The offsets of each phrase a menu choice reads (`ResolveState.menu_choices`)."""
    return [
        (choice.start, choice.end)
        for choice in state.menu_choices
        if choice.start is not None and choice.end is not None
    ]


class _CoverageReading(NamedTuple):
    """The coverage rule's records (`_coverage_records`) and each word of the variable
    with its verdict, in query order (`_coverage_reading`)."""

    records: list[ResolvedQualifier]
    verdicts: tuple[tuple[str, str], ...]


def _coverage_records(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> list[ResolvedQualifier]:
    """The variable's words no reader covers on the elected shape, each run as one record
    with evidence ``"uncovered"``. They catch restrictions the answer would otherwise drop
    silently. A run beside a recognised code is ``unbound``, naming that code's rows:
    "maternal" in "maternal health ODA" binds nothing beside health, sector 120. On a
    shape the measure index describes, a word naming a matchable measure value the answer
    does not include, a word shared by every name of that value's reading
    (`_uncarried_measure_words`), is unread, and its record identifies the value too:
    "mobilised" in "private sector investment mobilised" on an amount shape names the
    amount mobilised, and so does "mobilised" beside ODA in "health ODA mobilised". The
    readers only nominate the run's other words. The binder rates how likely each word
    is to describe the shape's measure (`ResolveState.stated_word_ratings`).
    Each stretch of unread words is a record, ``unbound`` naming the measure values its
    words name, else ``no_vocabulary`` naming none: "refugee" in "refugee population" on
    the count of all persons, "tax" in `"tax revenue as a percent of GDP"` on total revenue,
    each rated below `SearchSettings.stated_word_bar`. A word it rates at the bar or
    above, or does not rate, is read. Either way a record refuses the part, and the
    reading it found is its flagged match. A shape none of whose members has a name states
    no words of its measure, so on it only a run beside a code and a measure value's word
    are records.

    The readers are the spans of the elected shape's reading (code and measure
    values), the terms in `recorded`, a phrase a menu choice reads among them
    (`_model_records`), the words naming a value represented by a shape on the menu, which each
    answer is judged on instead (`value_requirements`), the part's entity texts and the
    spans of their door roles ("German" for Germany as origin), its operation phrases,
    its unit text, the publisher code it names (`ResolveState.source_code`),
    a date phrase (`time_bind.parse_time_text`), the words `_conversational_words`
    accepts ("total" among them), the words of the label and synonyms of each code the
    final bindings apply that no span of the reading and no menu choice names
    (`_unnamed_bound_code_words`), so "private" in "private grants" is read when the
    answer binds flow type 30, "private development finance", the words naming the
    shape's measure in the names of the members the read served (`_member_measure_words`),
    so "refugees" is read on a variable named "Refugee population", on a shape measuring a
    count (`shape.measures_count`) the nouns for what it counts (`COUNT_WORDS`), so
    "number" is read on "Refugees, by host country", on one counting persons
    (`shape.counts_persons`) the nouns for people (`PERSON_WORDS`), so "population" is read
    on "Number of refugees, by host country" and "people" is left for the binder on a
    count of households, and a noun naming a role on an axis the shape declares
    (`role_text.role_axis_for_text`), so "creditors" is read on debt by creditor. The form
    wording (`_form_ranges`: "rate", "share", `"percent"`, "per capita") and the question's
    words for the denominator the quantity read names (`NamedDenominator.base_words`) are
    read, since the materialise gate requires the elected shape to meet both
    (`quantity.serves_quantity`) and states a denominator it cannot verify
    (`denominator_unverified`). So are the words of each value the bind
    drafted on a slot the shape lacks, which each answer is judged on
    (`ResolveState.stray_requirements`), and the phrase of each slot the final bindings open
    (``requested_all``, the bind's claim or `_open_operation_slots` and
    `_open_breakdown_slots`), whose every value the answer serves: "quintile" in "by
    wealth quintile" on the "Wealth quantile" slot. A connective
    (`qualifier_lookup.CONNECTIVES`) between two code spans is read. "Headline" on a measure of
    aid is judged on the answer's scope (`headline_word.unread_headline`). A run of unread words
    is adjacent words with no separator between them (`_unread_runs`). Its neighbours lie in a
    code span when the token beside it on either side does, or is a union connective
    (`UNION_CONNECTIVES`) with a code span beyond it ("health and girls"). A phrase a menu
    choice reads is a code span naming the chosen code (`_chosen_spans`), so "maternal" in
    "maternal and infant health ODA" is a record when the model chose 12240 for "infant
    health". A record identifies the rows of the code spans beside it, else of those a union
    connective joins it to.

    A run of the words of a code term read in every code system together that the shape
    reads only in part (`_unread_qualifier_runs`) is a record too, naming that term's rows,
    as "multilateral" in "multilateral ODA" on a CRS shape, which reads "ODA" alone. Such a
    run is no record when the name of an unnamed bound code has every word of it, as
    "loans" in "ODA loans", DAC2a aid type 218, under type of finance 420.

    The exclusion and comparison phrases the coverage mode decides
    (`_unsupported_records` with `gated`) come first, each ``no_vocabulary`` with evidence
    ``"unsupported"``, and are read like the terms in `recorded`.
    """
    return _coverage_reading(state, recorded).records


def _coverage_reading(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> _CoverageReading:
    """`_coverage_records` with the verdict of each word of the variable, in query order:
    the name of the reader that reads it (`_Reading.verdicts`), else, in a run beside no
    code span on a shape with a named member, for a word naming no measure value the
    answer lacks (`_uncarried_measure_words`), ``"stated"`` when the binder rates the
    word's fit with the measure at `SearchSettings.stated_word_bar` or above
    (`ResolveState.stated_word_ratings`), ``"unrated"`` when it gives the word no rating,
    which counts as stated, and ``"unread"`` when it rates it below, else ``"unread"``. A
    word that names a sector (`_sector_words`) is read by a code, or by the names of the
    members the read served, alone: the binder can rate "environment" as stated by all aid.
    On a part that posts a purpose code, the code reads the names of `SECTOR_CHOICES`. A sum
    of money (`_states_a_sum`) is ``"unread"`` unless a reader reads it: the binder can rate
    "$2.15 a day" as stated by the international poverty line, which is another sum."""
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
        # A word beside no code naming a measure value the answer does not include, or a
        # sector, is unread whatever the binder would rate it, and so is a sum of money the
        # served names do not state, since only an equal sum means the same. Any other is unread only on the
        # binder's rating, on a shape with a named member. Each stretch of unread words is one
        # record.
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
    """Whether the token at `position` is a number after a currency sign: "2.15" in "poverty
    at $2.15 a day"."""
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
    """The matchable measure values each word of the variable, whose tokens are `tokens`,
    names that the answer over the elected shape and the final bindings does not include
    (`answer_reads_measure`), by token position. Only a shape the measure index describes,
    one whose answer includes a value of its population type axis (the financial flow, the
    financial obligation), has rival measure values to name, so on any other a word names
    none.

    A word names a value when every name of its reading contains it, folded as the code index
    folds words (`fold_word`): the label and each synonym of the value and of each alias of
    it (`MeasureIndex.reading_set`). No span of the variable may name the value. "mobilised"
    names `amountMobilised`, "amount mobilised", "amounts mobilised from the private sector"
    and "private finance mobilised", where "private" and "finance" name nothing, and
    "inflation" names no `RealValue`, which "real terms" names beside its alias "inflation
    adjusted". A function word names none, and neither does a word inside a span of the
    variable read in every code system together, which is that span's
    (`ResolveState.variable_spans_in_every_system`), nor a word of a name of a measure value
    the answer includes, matchable or not: "financial" on a shape whose population type is
    the financial flow names no financial obligation."""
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
    """The measure values the words at token positions `first`..`last` name
    (`_uncarried_measure_words`), once each, in query order."""
    values = {
        ref.ref: ref
        for position in range(first, last + 1)
        for ref in measure_values.get(position, ())
    }
    return list(values.values())


def _occurrences(tokens: Sequence[Token], texts: Iterable[str | None]) -> list[tuple[int, int]]:
    """The character range of each occurrence among `tokens` of each text of `texts`
    (`qualifier_match.token_occurrences`), skipping an empty or absent one."""
    return [occurrence for text in texts if text for occurrence in token_occurrences(tokens, text)]


def _resolved_name_words(state: ResolveState, index: CodeIndex) -> tuple[str, ...]:
    """The content words, less `FUNCTION_WORDS`, of each text naming an entity the part
    resolved (`ResolveState.place_sets`) and of the request's words for it, that no
    qualifier or measure vocabulary reads (`_vocabulary_reads`). The variable can name the
    entity by one of them ("Gates funding" beside "Bill & Melinda Gates Foundation"), which
    then reads as the entity without a rating for its fit with the measure. A word a
    vocabulary reads can state a separate restriction wherever it appears ("women" beside
    "UN Women", "malaria" beside the Global Fund, "climate" beside the Green Climate Fund),
    so it stays rated outside the entity's text."""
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
    """Whether a word is one a qualifier or measure vocabulary reads: a word of the label or
    a synonym of a code (`CodeIndex.names_word`), or of a matchable measure value's label,
    synonyms or short name, or of a measure partition label or noun, folded alike
    (`fold_word`)."""
    words = _measure_words(measure_index)
    return lambda word: index.names_word(word) or fold_word(word) in words


# The last measure index `_measure_words` read and its words, one entry, replaced when a
# request reads another release's index. `MeasureIndex` is a slotted dataclass, so
# `per_index`'s weak finaliser cannot key on it.
_MEASURE_WORDS: dict[str, tuple[MeasureIndex, frozenset[str]]] = {}


def _measure_words(measure_index: MeasureIndex) -> frozenset[str]:
    """The folded words of each matchable measure value's label, synonyms and short name,
    and of each partition label and noun of `measure_index`, built once per index."""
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
    """The readers of the variable's words on one shape that read no binding
    (`_free_readers`), each under the name its verdict gives the words it reads."""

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
    """The readers of the variable's words, `tokens`, that read neither a binding nor the
    bind's reply, on `shape`: the spans `spans` of its reading, the part's entity
    texts, the spans of their door roles and the ranges naming a party the part binds
    (`ResolveState.party_alias_spans`), its operation phrases, its unit text, the
    publisher code it names, the form wording (`_form_ranges`), the question's words for the
    denominator the quantity read names, the words `_conversational_words` accepts for
    `shape`, on a shape measuring a count (`shape.measures_count`) the nouns for what it
    counts (`COUNT_WORDS`) and, on one counting persons (`shape.counts_persons`), the nouns
    for people (`PERSON_WORDS`), and a noun naming a role on an axis `shape` declares
    (`role_text.role_axis_for_text`). The coverage rule reads them after the bind
    (`_coverage_reading`), and the nomination of each menu shape's words before it
    (`_nominated_words`)."""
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
    """The nouns that name what `shape` counts, none of which restricts it: `COUNT_WORDS` on
    a shape that measures a count (`measures_count`) and `PERSON_WORDS` on one that counts
    persons (`counts_persons`). "Population" is the measure of `Count_Person`, so it
    qualifies nothing on it."""
    words: frozenset[str] = frozenset()
    if measures_count(shape):
        words |= COUNT_WORDS
    if counts_persons(shape):
        words |= PERSON_WORDS
    return words


def _measure_reader(words: AbstractSet[str]) -> Callable[[str], bool]:
    """Whether a casefolded word is one of the folded name words `words`
    (`_member_measure_words`), folded as the code index folds words (`fold_word`), or a
    hyphenated word each of whose parts is. Only equal folded words read each other, so
    "literacy" stays unread on a variable named "Population: Literate", and "coefficient" on
    one named "Gini index". The binder rates both (`_coverage_reading`). This avoids
    treating a restriction as satisfied by a variable whose name is only similar."""

    def measure(word: str) -> bool:
        return fold_word(word) in words or (
            "-" in word and all(fold_word(part) in words for part in word.split("-"))
        )

    return measure


def _member_names(shape: ShapeDraft) -> dict[str, frozenset[str]]:
    """The words of the name of each named member `shape` stands for
    (`shape_population_arcs`, `_label_words`), so members of an assigned catalogue family outside the
    recall sample read their names too."""
    return {
        dcid: _label_words(name)
        for dcid, arcs in shape_population_arcs(shape).items()
        if (name := read_name(arcs, dcid)) is not None
    }


def _shape_measure_words(shape: ShapeDraft) -> frozenset[str] | None:
    """Words common to all available member names for `shape`
    (`_member_names`), which also occur in any selection of its members
    (`_member_measure_words`). None when no member has a name."""
    names = _member_names(shape).values()
    return frozenset.intersection(*names) if names else None


def _nominated_words(state: ResolveState, shape: ShapeDraft) -> tuple[str, ...]:
    """The casefolded words of the variable that the readers reading no binding leave
    unread on menu shape `shape` before the bind (`_free_readers`, and the words every
    named member of `shape` includes in its name, `_shape_measure_words`), once each, in
    query order. Empty on a shape none of whose members has a name, where only a run
    beside a code is a record.

    Every word the coverage rule leaves unrated on `shape` once elected
    (`_unrated_words`) is among them. The rule reads with these readers and more: the
    bindings' code words, the recorded terms, the value and stray requirements, the code
    spans the bind's menu choices add, and the names of a subset of these members, which
    have every word their names share."""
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
    """The casefolded words the coverage rule leaves unrated on the elected shape over the
    final bindings (`_coverage_reading` over `_coverage_terms`), once each, in query
    order: the words of a run beside no code span that no reader reads, which the binder
    rates (`phase_election._rate_unread_words`)."""
    reading = _coverage_reading(state, _coverage_terms(state))
    return tuple(
        dict.fromkeys(word.casefold() for word, verdict in reading.verdicts if verdict == "unrated")
    )


def _coverage_terms(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """The terms the coverage rule reads as recorded: the part's query records before the
    rule's records (`_query_records`) and, in log mode, the withheld ones
    (`_withheld_qualifiers`)."""
    return (*_query_records(state), *_withheld_qualifiers(state))


def _form_ranges(variable: str, tokens: Sequence[Token]) -> list[tuple[int, int]]:
    """The character ranges of the form wording in `variable`, whose tokens are `tokens`:
    each word that names only a form (`quantity.names_only_form`: "rate", "share",
    `"percent"`, "capita", "density"), and each numbered per-head base
    (`PER_HEAD_RATE_BASE_RE`: "per 100,000 people")."""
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
    """The words that name the elected shape's measure in the names of the members the read
    served (`_label_words`, `served_member_names`), so "refugees" is among the words of
    "Refugee population", and "GDP" in Brazil reads "Nominal gross domestic product", the
    one member of a family with no total reporting data there. A family's total answers before
    its breakdowns, so "refugee" in "refugee population" is left for the binder on a family
    containing both the total and a refugee member, and a catalogue family's total reads its name though
    recall found the refugee member alone. The words occur in the names of every served member,
    so they remain the same whichever member the answer shows. When a served member
    has no name, as a code index row recall did not return has none, or no read served
    any, they are the words in every named member (`_shape_measure_words`), the fewest
    any name of the family reads, so the named members alone clear no word. None when no
    member has a name."""
    shape = state.shape_draft
    if not _member_names(shape):
        return None
    served = served_member_names(state).values()
    if not served or None in served:
        return _shape_measure_words(shape)
    return frozenset.intersection(*(_label_words(name) for name in served if name is not None))


def served_member_names(state: ResolveState) -> dict[str, str | None]:
    """The name of each member the elected shape's read served (`ResolveState.mat_result`),
    None for a member with no name, by dcid in serving order: the members of a
    `Materialised` answer, and the recorded or representative member a `NoDataDraft` includes.
    Empty before the read, and for a result naming no member."""
    result = state.mat_result
    served = result.sv_dcids if isinstance(result, Materialised | NoDataDraft) else None
    if not served:
        return {}
    arcs = shape_population_arcs(state.shape_draft)
    return {dcid: read_name(arcs.get(dcid, {}), dcid) for dcid in served}


# Pure in `label`. One resolve reads the same member names tens of thousands of times,
# and 16,384 entries contain the distinct labels of a resolve with room to spare.
@functools.lru_cache(maxsize=16_384)
def _label_words(label: str) -> frozenset[str]:
    """The words of `label`, folded as the code index folds words (`fold_word`), with the
    initials of each run of two or more of its content words (`_initialisms`), so "GDP" is
    among the words of "Nominal gross domestic product"."""
    words = words_of(label)
    return frozenset(map(fold_word, words)) | _initialisms(words)


def _initialisms(words: Sequence[str]) -> frozenset[str]:
    """The casefolded initials of each run of two or more adjacent content words of a name
    split into `words`, less `FUNCTION_WORDS`: "gdp" and "dp" in "Gross Domestic Product",
    "oda" in "Official Development Assistance"."""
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
    """Whether `phrase` names `value` on `prop`: one of the value's names
    (`value_labels.value_names`) has the phrase's words (`holds_words`). "bilateral"
    names DAC1 "bilateral ODA", and "concessional" names no "official non-concessional
    flow"."""
    return any(holds_words(name, phrase) for name in value_names(prop, value, label))


def value_requirements(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> tuple[Requirement, ...]:
    """Each run of the variable's words that names, by its graph label
    (`ShapeDraft.value_labels`), a constraint value a member of a shape on the bind menu
    (`ResolveState.capped_shapes`) or of the elected shape contains (`shape_constraint_values`),
    as a requirement each
    final answer is judged against (`judge_value_requirements`). "female" in "female
    literacy rate" names Female, which a gender-by-literacy shape on the menu includes,
    whatever the bind model lists as unplaced. Its term is the ``no_vocabulary`` record a
    refusal names on an answer whose shape has no slot for the value
    (`requirements._value_term`), and it departs `measure_not_applied` under the request's
    words. A value whose label is part of the shape's measure wording (`_series_words`), and
    which every member of that shape's whole family contains (`_family_constraints`), names
    the shape's measure and restricts nothing: Skill Literacy, the one skill of the UN
    "Youth/adult literacy rate", names no value of "literacy rate", which a variable
    measuring the literate share answers. A value the family splits on restricts it even
    when the measure wording includes the label, as "In extreme poverty" on the ECLAC "Population
    living in extreme poverty and poverty", whose members also include In poverty, and so does
    a value of a shape whose whole family no source lists, since its recalled sample can
    show one value of a split.

    Words other reads claim name nothing here: the elected shape's reading, the terms
    in `recorded`, the part's entities and their spans (`_entity_spans`: "German" in
    "German aid" is the origin Germany), and every measure term the measure index reads. A value
    the code index knows (`CodeIndex.code_by_dcid`) is the code readers', so "health" is
    the reading of purpose 120 alone. A requirement keeps the code systems of the code
    terms its words overlap, read in every code system, for the judge. A value a negated or
    excluded occurrence names (`label_has_negated_occurrence`) is left to the exclusion
    readers. A value whose words lie strictly inside the words of another value of its
    property is no requirement (`_outside_wider_names`): "public or publicly guaranteed"
    names that value, and not also Publicly guaranteed.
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
    """`named` without each value whose run lies strictly inside the run of another value
    of the same property: the words of "public or publicly guaranteed" name that value
    alone, and the "publicly guaranteed" inside them name no second one. The run names a
    value of another property still. Runs that end empty are dropped."""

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
    """The constraints of every member of `shape`'s family, or `None` when no source lists
    them all. The sources: the shape's members when they are complete
    (`ShapeDraft.sv_arc_facts_complete`), the code index's rows of the family its part
    may answer from, or the full family the catalogue provides for the shape
    (`held_family_exact`), both read by `five_tuple_member_facts`, else the origin
    catalogue's UN tables,
    which have every admitted variable for a UN population type (`Catalogue.un_series_members`) with
    all its arcs, narrowed to the shape's five-tuple. A recalled sample is no source."""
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
    """The requirements of `requirements` judged by the values their words name
    (`ValueRule`, `value_requirements`) that an answer of `shape` read under `bindings`
    leaves unmet. With `read_words` false only the value rules judge, and no requirement is
    met by its words, so a caller can judge before it has read the words, since a requirement
    this leaves met is met with them too.

    The answer is the members of `shape` its bindings select (`_selected_members`). It applies a
    value its bindings bind, or one every selected member contains, as every member of a female
    population shape includes gender Female, where a code's descendant applies it as a binding of the
    code reads (`applies_value`). The values the bind drafted on a property the elected reading
    lacks (origin ``stray``) are a set, applied by membership as a set bound on a slot reads: a
    binding has one of them, or every selected member does (`applies_one_of`). One value of such a
    set (origin ``set_value``) is applied when a binding or some selected member contains it, and so is
    a value drafted in a set on a slot the elected reading declares (`ValueRule.drafted_set`) where the
    answer applies that set by membership, or where a broad reading applies it as below. Members
    including health alone apply health of "health and education" and not education. These are judged
    by values alone: a word of a member's name states none of them. Any other requirement is also
    met when every word in the run comes from the measure (`_series_words`), as a Student population
    states "student", or each selected member's name includes, as in "Infant Mortality Rate", the name of
    `Count_Death_0Years_AsFractionOf_Count_BirthEvent_LiveBirth`, includes "infant" though the member
    binds age 0 and not the age group Infant. A run overlapping a code term of a system `shape`
    the `shape_vocabulary` of `shape` assigns to code readers. Any other run is unmet: "female" when the
    answering literacy rate has no gender slot. A word the answer's datasets state of the rows the
    part reads (`_dataset_stated_words`) is stated too: "bilateral", the creditor type of a debt
    measure on the menu, is met by a CRS answer. A broad reading that fired on the part
    (`SlotDefaultDisclosure.reading`) applies its narrow value wherever the bindings have its
    broader one: "publicly guaranteed" is applied by public and publicly guaranteed debt,
    which the part names in its note. Resubmit has no `state` and skips these readings.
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
        # The values the bind drafted on one property the elected reading lacks.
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
        # Words from the measure and its datasets, and words from each selected member's name.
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
    """The arcs of each member `shape` stands for (`shape_population_arcs`) that
    `bindings` select, as materialisation selects them (`bound_values_from_bindings`): one
    including a value of each property they bind as a value or set, or a descendant of one, and
    none of each property they bind as absent."""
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
    """Whether the label or a synonym of a code `bindings` bind as a value or a set has a
    casefolded word (`CodeIndex.words_shared`), counting only codes outside `named`. `named`
    has the codes a span of the query's reading or a menu choice names. A value the
    index has no row for reads by the words of its graph label (`value_labels`, else its
    dcid split into words, `_label_words`), so a bound `Female` reads "female".

    Those codes come from the bind model or a declared default, with no phrase of the
    query standing for them, so their names read the words the answer applies: flow type
    30, "private development finance", reads "private" in "private grants", and type of
    finance 420, synonym "loan instrument", reads "loans". A code a span names reads only
    its span, so 130 for "reproductive health" leaves "policy" in "education policy"
    unread, though its label contains "policy".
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
    """The `GraphRef` of the code `dcid`, under its index label."""
    row = index.code_by_dcid(dcid)
    return GraphRef(ref=dcid, label=row.label if row is not None else dcid)


def _unsupported_records(
    state: ResolveState,
    combination: _Combination,
    recorded: Sequence[ResolvedQualifier],
    *,
    gated: bool,
) -> list[ResolvedQualifier]:
    """Each exclusion or comparison phrase of the variable (`_Combination.unsupported`)
    that `recorded` has no record of, as a ``no_vocabulary`` record with evidence
    ``"unsupported"``. No binding expresses "excluding malaria control" or "versus
    education".

    `gated` selects the phrases the coverage mode decides (`_coverage_records`): every
    exclusion, and a comparison other than one of two codes of one system that do not
    nest. Without them a nested comparison answers its narrower code and a phrase naming
    one code answers it, while an exclusion still refuses on the excluded code's unbound
    record (`_combine_matches` binds the code before the connective). The rest refuse in
    every mode, since "compare aid to health and education" would otherwise bind the set
    {120, 110} as a union.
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
    """The record of the uncovered words `text` at `start`..`end`: ``unbound``, naming the
    code rows of `spans` once each and the `measure_values` its words name
    (`_uncarried_measure_words`), or ``no_vocabulary`` when they name none."""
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

    The part's sources have no record here. Candidacy refused the part when its scope
    did not leave any recalled shape, and the read and the identity's pin apply it otherwise.
    Ten sources contribute records:

    1. The variable's code terms the elected shape cannot apply (`_unavailable_qualifiers`),
       each ``unbound`` with evidence ``"unavailable"``. They are terms a rival family of
       the shape's five-tuple records, terms naming only codes no shape can bind whose
       words the shape's reading leaves unread and, on a part naming a source, terms
       none of its rows contains. A part naming a source records them in every coverage mode.
       A part naming none records terms found in rival rows and terms it cannot bind in refuse mode only.
       A span of the shape's reading at the same offsets, an
       unplaced phrase overlapping one, and a tie or sidecar span of the same text record
       nothing more.
    2. Variable spans, as the elected shape's vocabulary reads them
       (`ResolveState.variable_spans_by_vocabulary`), contribute their ``CodeRow`` values,
       all of systems the shape declares, so a CRS answer's "ODA" names the CRS flow type,
       not the DAC1 aid type of the same text. A word that reading leaves unread is no
       recognised span, so it can return as an ``unplaced`` phrase (source 4).
       Measure-value-only spans are handled by measure warnings. Disposition uses
       ``_qualifier_disposition``, and a span whose admitted match combined with another
       (`_combine_matches`) records the operation and the codes the two selected. A code a
       union joined to its ancestor is bound when the ancestor binds.
    3. ``state.admitted_ties`` records model-offered ambiguities unresolved by the final
       bindings. Keep ties with a row property declared by the elected shape, apply the
       shared disposition rule, and deduplicate normalised phrases against variable spans.
    4. An ``unplaced`` phrase must occur in ``variable`` outside recognised spans, must not
       be a per-person rate base the elected shape's denominator includes, and must not be, as
       a whole, the declared plain name of a slot the elected shape declares, singular or
       plural (`names_plain_name`): "sector" on a shape with `crsPurpose` names a distinction
       the data records, and its slot stays as bound. A longer phrase containing the noun ("space sector", "by sector") still refuses.
       Nor may every word of it occur in the label of a dataset the elected shape answers
       from, or in the words its datasets state (`_names_answering_dataset`): "imputed" on the
       imputed table chose that table, and "bilateral" on the CRS states what every row is.
       Surviving phrases get ``no_vocabulary`` with no named codes.
    5. Match the words each code system the shape declares has no vocabulary for
       (``CodeSystemDeclaration.no_vocabulary_terms``) in variable text and optional query
       text. Record ``no_vocabulary`` and refuse the qualifier. A word inside a phrase
       an earlier record reads as codes is skipped, as "climate" is in "investment
       climate", a CRS purpose name.
    6. Typed-sidecar spans use the same admission and disposition rules, then deduplicate
       against text spans and ties. Their offsets belong to each sidecar phrase and stay out
       of the overlap check on ``variable``.
    7. An exclusion or comparison phrase that compares two codes of one system that do not
       nest (`_unsupported_records`), ``no_vocabulary`` with evidence ``"unsupported"``.
    8. Each phrase the bind model read through a code it chose from the phrase's candidate
       menu (`ResolveState.menu_choices`, `_model_records`), with evidence ``"model"``,
       naming the chosen codes. A variable span inside the phrase on a chosen code's
       system records nothing more, and no unavailable term inside it is recorded.
    9. Under ``SearchSettings.qualifier_coverage="refuse"``, the variable's words no reader
       covers beside a recognised code, each run ``unbound`` with evidence
       ``"uncovered"``, the words beside none that name a measure value the answer does
       not include or that the binder rates unread, each stretch with that evidence,
       ``unbound`` naming the measure values its words name, else ``no_vocabulary``,
       and every other exclusion or comparison phrase (`_coverage_records`). In log mode
       the coverage judgement logs them instead (`phase_election.judge_coverage`) and the
       answer reads without them.
    10. Each value the bind drafted on a property the elected shape has no slot for and a
       recorded term supports (`ResolveState.stray_requirements`), ``unbound`` with
       evidence ``"model"``, in every coverage mode, unless a record above already names
       that text.

    The words naming a value included by a shape on the bind menu are no record here: election
    vetting records them as value requirements (`value_requirements`), which each final
    answer is judged against on its shape and bindings.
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
    """The records of sources 1 to 8 of `_resolve_query_qualifiers`, those the coverage
    rule reads as recorded (`_coverage_terms`)."""
    index = get_index()
    declared = shape_vocabulary(state.shape_draft)
    foreign = other_families_properties(state.shape_draft, index)
    # Each property's final value or set binding.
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

    # Sidecar offsets index each coded phrase. ``variable`` ranges stay separate.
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
        # A phrase as long as the noun that names it is the noun, singular or plural.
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
        # A word of a place's name in the query is the place's (`place_spans`).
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
    """One record per phrase the bind model's menu choices read (`_menu_choices`), with
    evidence ``"model"``, naming the codes chosen for it. Its disposition follows
    `_qualifier_disposition` against the final bindings, as a recognised term's does, and
    it records the operation that combined its codes with another term's."""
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
    """Each slot property of `shape_draft` an operation over `category` reads, with the
    phrase of the first operation that names it. A category slot's name is its code
    system's declared `plain_name`, and an operation reads the slot its phrase names
    exactly one of (`slot_noun_named`). The reader asked for that slot's values as a
    breakdown, however the bindings contain it."""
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
    """Open each slot an operation over `category` names, as a valid ``requested_all``.

    A category slot's name is its code system's declared `plain_name`, the label the part
    shows ("flow", "sector"). An operation whose phrase names exactly one
    (`slot_noun_named`: "top 5 flow types") needs every value of that slot, so the slot
    binds ``unbound`` with ``requested_all`` evidence and the operation's phrase, which
    keeps a declared default from narrowing it, whether or not bind claimed it. A phrase
    naming two ("top 5 sectors by aid flows") opens neither. A slot bind gave a value
    stays as bound. Origin, destination, place and year do not need any rule here: no stage
    narrows them without a value the query names.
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
    """`bindings` with each slot of `opened` they leave open replaced by its
    ``requested_all`` binding, and each they have no binding for added. A slot they bind
    to a value stays."""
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
    """Open each slot of `shape_draft` the variable phrase or a dropped phrase names as a
    breakdown, as a valid ``requested_all``.

    A breakdown span is the words after "by", "across" or "for each", up to the next such
    connective, a number or one of `entities`, less function words and filler nouns
    (`qualifier_match.breakdown_spans`). A span names a slot when one of its words is a
    word of the slot's name (`bind.slot_name`) and each other word is a word of that
    name or of the label of a value in the slot's taxonomy (`_slot_vocabulary`). "By
    wealth quintile in Kenya" names the "Wealth quantile" slot through "wealth", with
    "quintile" from its value "Highest quintile". "Across Africa" names no slot, whatever
    a value's label names, and "per capita" is no breakdown. A span naming two slots opens
    neither. The slot then binds ``unbound`` with ``requested_all`` evidence and the
    span's phrase, so `bind_partition_values`, which runs after, leaves it open. A slot
    the bindings give a value stays as bound (`_with_opened_slots`).
    """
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


# The connectives that ask for a slot's values side by side where the kind of question a
# part asks is read: the breakdown connectives and "per" ("aid per sector"). A slot names
# no base, so "per capita" names none.
_ASKED_BREAKDOWN_CONNECTIVES = (*BREAKDOWN_CONNECTIVES, ("per",))


def _asked_breakdown_properties(
    state: ResolveState,
    properties: Iterable[str],
    *,
    query_text: str | None,
) -> frozenset[str]:
    """The constraint properties among `properties` the part asks for as a breakdown,
    which make it the kind of question their code systems declare
    (`_HousePolicyStep.breakdowns`): for each of its breakdown phrases
    (`_asked_breakdown_words`), the property whose name words (`_property_name_words`)
    cover more of the phrase's words than any other's, none on a tie. "ODA to Kenya by
    sector", "aid to Uganda by purpose", "aid per sector" and "ODA to Kenya by CRS
    purpose" name the CRS purpose codes, the last by "CRS" and "purpose" against the
    "CRS" alone of each other CRS property; "by CRS" names a dataset, every CRS property
    alike, so none. `query_text` is the raw query (`ResolveState.query_text`).

    The system of a code the part posts by its number (`ParsedPart.purpose_codes`) counts
    alike, so "aid" with purpose 230 is a sector question though no name of a series has the
    code. A word that reads as a code ("humanitarian") does not count here."""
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
    """The property of `names`, each property's name words (`_property_name_words`), whose
    name covers more of a breakdown phrase's content words `words` than any other's, None
    on a tie or where no name covers a word."""
    covered = {prop: sum(_has_word(word, name) for word in words) for prop, name in names.items()}
    most = max(covered.values(), default=0)
    named = [prop for prop, count in covered.items() if count == most]
    return named[0] if most and len(named) == 1 else None


def listed_breakdown_phrases(specs: Sequence[Spec], phrases: Iterable[str]) -> frozenset[str]:
    """The `phrases`, normalised, that ask for a breakdown every one of `specs` lists: "by
    purpose" on an answer whose series have more than one CRS purpose
    (`ResolvedSpec.open_axis_facts`). An open property with one value splits nothing. Each word of the phrase names that
    property (`_property_name_words`) and no other property of the answer as well
    (`_breakdown_property`), so "by colour" and "by private sector" are none."""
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
    """Whether the part asks a breakdown the house move's ``split|P`` questions judge
    (`_judge_move`): a breakdown phrase of the part (`_asked_breakdown_words`) whose words
    name no flow role and no slot `added`, the house rule's table, keys by. A phrase whose
    nouns all name a role or a place (`"by donor"`, `"for each donor"`, "by recipient
    country", `role_text.names_flow_parties`) asks one value per party, which no slot
    represents. A phrase naming a slot of `added` more than any other slot of `pick` and `added`
    (`_breakdown_property`) asks a split that table gives, so "which sectors got the most
    aid" asks none of a move to the CRS, whose purpose slot it names, and asks one of a
    move from the CRS to DAC2a. A phrase naming no slot, or two alike, is unplaced and
    asks. `"ODA to Kenya by donor in 2022"` and `"Korea's top donors"` ask none, so the move
    asks only the ``narrow|P`` questions and no wording of the tables' descriptions
    reaches a split."""
    held = _slot_properties(added)
    names = {prop: _property_name_words(prop) for prop in held | _slot_properties(pick)}
    return any(
        not names_flow_parties(words) and _breakdown_property(words, names) not in held
        for words in _asked_breakdown_words(state, query_text=query_text)
    )


def _asked_breakdown_words(state: ResolveState, *, query_text: str | None) -> list[frozenset[str]]:
    """The content words of each phrase in which the part asks for the values of a slot
    side by side (`_asked_breakdown_properties`).

    A breakdown span of the variable, a dropped phrase or the raw query `query_text` is one
    (`qualifier_match.breakdown_spans`), since extraction can leave "by sector" out of
    every field it fills, and so is the phrase of an operation over a category, "Which
    sectors got the most aid". A slot noun no breakdown connective governs ("Kenya's
    private sector", "all sectors combined") is none, and nor is a negated span ("not by
    sector").

    Spans follow the rule role breakdowns follow: an
    each or every span ("for each sector") asks for the breakdown under any operation, and
    a "by", "across" or "per" span only where no operation of the part but a rank runs and
    not over "all" members, since a total over every sector meets "total aid to Uganda
    across all sectors". An operation over a category asks for it when it ranks, or when
    its phrase is an each or every phrase, so a sum over the sectors asks for their
    total. The words are read once for each set of texts, operations and place names a
    part reads them over (`_breakdown_words`), however many shapes ask."""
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
    """The words of `_asked_breakdown_words` over `texts`, the operations' verbs, axes and
    phrases (`operations`) and the place names `entities`."""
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
    """The content words naming constraint property `prop` in a question: its declared
    plain name (`CodeIndex.slot_plain_names`, or its code system's `plain_name`) and its
    dcid's words, so "sector", "CRS" and "purpose" name ``crsPurpose``."""
    index = get_index()
    declaration = index.declarations.get(prop)
    plain = index.slot_plain_names.get(prop) or (declaration.plain_name if declaration else "")
    return _content_words(plain) | _content_words(humanize_ref(prop, None))


def _slot_properties(shape: ShapeDraft) -> frozenset[str]:
    """The constraint properties `shape`'s slots key by."""
    return frozenset(slot.property_dcid for slot in shape.slot_keys if slot.property_dcid)


def _content_words(text: str) -> frozenset[str]:
    """The casefolded words of `text` less function words and filler nouns."""
    return frozenset(
        folded
        for token in word_tokens(text)
        if (folded := token.text.casefold()) not in FUNCTION_WORDS
        and folded not in BREAKDOWN_FILLER_NOUNS
    )


def _names_each(phrase: str) -> bool:
    """Whether `phrase` contains "each" or "every"."""
    return not {"each", "every"}.isdisjoint(_folded_words(phrase))


def _folded_words(phrase: str) -> frozenset[str]:
    """The casefolded words of `phrase`."""
    return frozenset(token.text.casefold() for token in word_tokens(phrase))


def _slot_vocabulary(
    slot: SlotKeyDraft, shape_draft: ShapeDraft
) -> tuple[frozenset[str], frozenset[str]]:
    """The casefolded words of `slot`'s name (`bind.slot_name`) and of its values' labels,
    less function words and filler nouns. A value's label is its code row's on a shape
    whose taxonomy the index sources, else its graph label (`ShapeDraft.value_labels`)
    without its property's name (`dfo_data_tools.indexes.code_index.views.labels.without_property_suffix`)."""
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
    """Whether `word` is one of `words`, singular or plural, in the forms
    `qualifier_lookup.names_plain_name` reads a name in (`plural_forms`)."""
    return any(word in plural_forms(name) for name in words)


def _only_code(state: ResolveState) -> SeriesCodeMembers | None:
    """The part's publisher code (`ResolveState.source_code`) when its variable text writes
    nothing beside the code (`source_code.names_only_code`), else None."""
    code = state.source_code
    if code is None or not names_only_code(state.variable, code.code):
        return None
    return code


def _pins_on_code(state: ResolveState, admissible: Sequence[ShapeDraft]) -> bool:
    """Whether the part is code-pinned (`ResolveState.code_pinned`): its variable text writes
    only its publisher code (`_only_code`), `admissible`, the shapes the measure and role
    rules admit before the quantity read, is one shape, the part drops no qualifier
    phrase (`BindRequest.dropped_qualifier_phrases`), which Jev reads in the bind, and the
    raw-text query does not leave any stretch unclaimed (`ResolveState.unclaimed`), since Jev reads
    the whole query there (`BindRequest.query_text`) and may decline on those words.

    Jev's bind reads the stated form only to choose among menu shapes
    (`jev_assemble._pool`, `jev_assemble._alternates`). The bind of a code-pinned part that
    calls the model (`_phase_bind`) sees one shape, or the empty menu of a refused reading,
    so skipping the read leaves its answer as it would be after the read."""
    return (
        len(admissible) == 1
        and _only_code(state) is not None
        and not state.dropped_qualifier_phrases
        and not state.unclaimed
    )


def _bind_variable(state: ResolveState, shapes: Sequence[ShapeDraft]) -> str:
    """The variable phrase the bind model reads: the part's phrase, or the graph name of its
    publisher code's statistical variables when the code is all the part's variable text writes
    (`ResolveState.source_code`), so the model reads the measure in place of an opaque code.
    The name is that of the code member declaring the fewest roles among `shapes`, the
    code's aggregate: the admissible shapes for the quantity read, which runs before the
    menu is seated, and the seated menu for the bind call. A part none of whose members has
    a name reads its phrase."""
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
    """The house policies elected the basis sibling at `sibling`, which joined their pool
    beside the menu shape at `source`, both pool indices of `_HousePolicyStep`. The step
    judged the sibling against `drafts`, the binder's drafts on the menu shape at `pick`
    (`election.holds_mentioned_values`), and the move checks it against them again."""

    source: int
    sibling: int
    pick: int
    drafts: tuple[SlotBindingDraft, ...]


_ShapeRead = tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...], tuple[QualifierTie, ...]]
"""A shape's admitted qualifiers, ties and unheld ties (`_shape_qualifiers`)."""


_STEP_POLICIES: tuple[PolicyName, ...] = tuple(p for p in POLICY_ORDER if p != "default_dataset")
"""The policies `_HousePolicyStep` runs: every house policy but ``default_dataset``. The
bind never chooses a dataset; the step after the election alone moves a part to the
dataset the house rule names (`_house_dataset_step`)."""


@dataclass(frozen=True, slots=True)
class _Seat:
    """The shape the part's election answers on, S of the house step (`_house_dataset_step`):
    the shape, its index on the part's menu (`ResolveState.capped_shapes`), on the binder's
    menu or seated after it, and its admitted qualifiers, ties and unheld ties
    (`_shape_qualifiers`). A basis sibling seated after the menu and a menu shape read
    alike."""

    shape: ShapeDraft
    index: int
    read: _ShapeRead


@dataclass(kw_only=True)
class _HousePolicyStep:
    """A part's house-policy step (`BindRequest.apply_policies`): the house policies over a
    binder's pool (`house_policy.apply_house_policies`), the pool's first index the binder's
    pick, read against the part's menu, frame, each shape's admitted qualifiers and
    availability, and the code index's house default datasets, with the binder's ratings of
    the pool shapes, its report of the pool shapes that have what it recognised on its
    pick, and the part's measure-basis entries (`basis_entries`), which win over the basis
    convention. `calls` counts the binder's calls. Each shape's facts are read once, when
    a pool first contains it, and the context once per pool, however often the binder asks
    `chooses_on`.

    `shapes` is the binder's menu (`ResolveState.capped_shapes`), which
    `admitted_qualifiers` and `availability` cover, and `siblings` the basis siblings it
    does not read (`ResolveState.basis_siblings`), at the pool indices after the menu. A
    sibling joins the pool after the binder's shapes beside the first pool shape built from
    one of its families (`ShapeDraft.basis_of`), its source, which the binder reports as
    recording what it recognised for its pick (`holds`). It then has that itself when it
    has the pick's drafts (`drafts`) as a menu shape does
    (`election.holds_mentioned_values`), and `read_sibling` reads its qualifiers and
    availability. If either `holds` or `drafts` is omitted, no sibling enters the pool. A sibling
    takes its source's rating and election probability. The binder reads a choice of its
    menu alone: a sibling the policies elect stands as its source, and the step records the
    move (`basis_move`) for the engine to answer on the sibling
    (`_answer_on_basis_sibling`). The choice drops no sibling and states the facts and the
    policies that set aside menu shapes.

    A menu shape the binder left out of its pool joins it when it differs from the pick on
    a basis measure axis alone (`_basis_variants`), so the declared preference on that
    axis (`house_policy` `declared_basis`) decides between the two whatever the binder
    scored them. `named_values` are the measure values the part's words name
    (`qualifier_match.measure_values_named`), which that policy reads. The part's words and the query's unclaimed stretches (`ResolveState.unclaimed`) name
    values that the policy reads. This also counts measure words the reading leaves
    outside the variable. `breakdowns` maps menu indices to, the slot properties the
    part asks for as a breakdown of that shape (`_asked_breakdown_properties`), which the
    context reads as code systems the part names, so "ODA to Kenya by sector" is a sector
    question as "education aid to Kenya" is. The step runs every policy but the dataset
    the house rule names (`_STEP_POLICIES`), which the step after the election decides
    for every part, a code-pinned one among them (`_house_dataset_step`)."""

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
        """How many shapes the binder reads, the first pool index of a sibling."""
        return len(self.shapes)

    def shape(self, index: int) -> ShapeDraft:
        """The menu shape or sibling at pool index `index`."""
        return self.shapes[index] if index < self.menu else self.siblings[index - self.menu]

    def chooses_on(
        self, indices: Sequence[int], axis: str, *, policies: Sequence[PolicyName] | None = None
    ) -> bool:
        """Whether one of `policies` would choose on measure axis `axis` among the menu
        shapes at `indices` (`house_policy.chooses_on`). Not a call of the step."""
        return chooses_on(
            self._facts_of(indices),
            self._context(indices),
            axis,
            policies=_STEP_POLICIES if policies is None else policies,
        )

    def _joining(self, pool: Sequence[int], holds: Mapping[int, bool]) -> dict[int, int]:
        """Each sibling that joins `pool`, by pool index, with its source: the first pool
        shape built from one of its families, which it joins only when that shape represents
        (`holds`, which the pick, `pool`'s first index, does by definition, and a shape it
        leaves out does not). Reads each joining sibling once."""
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
        """The menu shapes outside `pool` that differ from its first index, the pick, on a
        basis measure axis alone (`house_policy.differ_on_basis`), state its denominator
        and admit the qualifiers it admits."""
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
        """The admitted qualifiers of the shape at `index`, none for a sibling not read."""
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
        """The dataset the house rule names for the part over `seat`, the shape its
        election answers on, and the binder's menu shapes at `menu` were the datasets
        `beside` to answer it too, with `breakdowns` the slot properties the part asks for
        as a breakdown of their shapes (`Context.wanted_dataset`), so a basis convention
        row, a breakdown of theirs or a code admitted on a menu shape applies as it would
        with their shapes in the pool. A seat after the binder's menu reads
        qualifiers (`_Seat.read`), as a menu seat does. Not a call of the step."""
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
        """The context over `pool`, which reads the pool as a set."""
        key = frozenset(pool)
        if key not in self._contexts:
            self._contexts[key] = self._context_over(
                pool, tuple(dict.fromkeys(d for f in self._facts_of(pool) for d in f.datasets))
            )
        return self._contexts[key]

    def _context_over(self, pool: Sequence[int], datasets: Sequence[str]) -> Context:
        """The context over `pool`, answered from `datasets` (`house_policy.context_of`)."""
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
    """The menu index of the elected reading: the first shape the bind menu states as the
    reading the model chose, in the rank that orders the menu (`bind.rank_elected`), and
    the model's choice where the menu tells every higher-ranked shape apart from it.
    The rank reads only the shapes the house policies left standing in their pool
    (`BindResult.policy_choice`), so it breaks a tie among the survivors and leaves
    a policy's move in place. The model's bindings and nominations stand as drafted: the
    bindings read the elected shape unchanged, and a nominated shape that is elected here
    is no alternative to itself (`phase_place_materialise._plan_status`). A reading the
    model declined every menu shape for stands in as it is (`_stand_in_declined`).

    A stand-in's replayed election (`ResolveState.replayed_index`) elects the stand-in
    outright. Its probe already chose it on a read of its data, and the rank would
    move the fork to the first shape stating the same reading, an equivalent the probe
    read empty or never read, so the fork would settle elsewhere and the stand-in's data
    would go unserved."""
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
    """The policy pool and choice of the part's electing bind (`ResolveState.bind_decision`),
    which every electing bind states (`_phase_bind` refuses one that does not). Raises
    `PolicyContractError` for a part whose bind states none."""
    decision = state.bind_decision
    if decision is None or decision.policy_pool is None or decision.policy_choice is None:
        raise PolicyContractError("the elected bind states no policy pool")
    return decision.policy_pool, decision.policy_choice


def _log_bind_decision(state: ResolveState, decision: BindResult | None) -> None:
    """One line per bind call, ``bind_decision`` and a JSON object: the part and pass, the
    binder, the menu's shape ids, the shape the binder chose (``chosen``), the one the house
    policies elect (``elected``) and the one the part answers with after the menu-rank
    tie-break (``answered``, `_elected_index`), each None when the reply elects none, the
    policy pool, the policies that narrowed, the reply's
    ratings as it wrote them (None on a refusal), the binder's scores
    (`BindResult.scores`, Jev's per-shape measure score among them), beside them the
    verdict rule 4 read on each name of measure nouns the variable contains, for each menu
    shape (``verdicts``, `_logged_verdicts`), the facts the policies read of
    each pool shape, the axis a place named without a direction is read on and the rule
    that settled it (`ResolveState.undirected`, None while it stays open), and whether the
    schema refused the reply (`decision` None)."""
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
    """For each menu shape, in menu order, the verdict rule 4 read on each of the part's
    `ResolveState.named_measures`, keyed by the words of its first occurrence, as rule 4
    stored them (`ResolveState.measure_verdicts`), for each admissible shape when the phase
    judged them and for a stand-in for a declined election when `_stand_in_declined` added
    it. The line judges nothing, and a shape with no stored verdicts logs none."""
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
    """`request` bound on its publisher code alone (`code_pinned.code_pinned_bind`), with no
    model call and so no usage. A code-pinned bind that raises before the house policies run
    (`policies`) is logged at ERROR and the part's binder answers `request`
    (`ResolveState.binder`), as `FallbackBinder.bind` answers a raising Jev call from its
    fallback. One that raises after they ran breaks the house-policy contract
    (`PolicyContractError`)."""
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
    """Run one choose-and-bind call through the part's binder (`ResolveState.binder`).
    Return a terminal result for an ask that names no nearest reading, or an invalid index.

    The call elects a shape of the admissible menu and binds its slots, and the house
    policies choose among the shapes the binder elects from (`BindRequest.apply_policies`,
    `_HousePolicyStep`), once on a reply that elects a shape and never on one that does
    not. The binder's answer is `ResolveState.bind_decision`, logged as one
    ``bind_decision`` line (`_log_bind_decision`). A binder that runs the step any other
    number of times, answers an election with no policy pool and choice
    (`BindResult.policy_pool`, `BindResult.policy_choice`), or raises
    `PolicyContractError`, breaks that contract. The breach is
    logged at ERROR in place of the line and the part refuses ``variable_not_resolved``
    with the call's usage. The part's frame
    opens the prompt, and the readings refused only on a pinned part follow the menu as not
    electable (`InterpretationSet.refused_on_pinned`). Each shape's admitted qualifiers
    become its fixed context (`_shape_qualifiers`), less the terms inside a phrase its
    reading leaves partly unread, which the shape offers a candidate menu for
    (`_candidate_menus`). Ties with one row become matches, while larger ties remain closed
    alternatives. Declared constraint-measure axes are withheld from index-sourced shapes
    for deterministic repair. Election vetting checks ``requested_all`` claims against the
    chosen shape.

    Each menu shape states whether it has data at the places the part names
    (`has_data_where_asked`), when it names any, and the words of the variable the readers
    that read no binding leave unread on it (`_nominated_words`), which the binder may
    rate once the bindings settle (`Binder.rate_words_stated`). The catalogue families assigned to the
    menu and to the basis siblings that may join the house policies' pool
    (`ResolveState.basis_siblings`), whose members' names those words read, are read first,
    off the event loop (`read_held_families`).

    An answer the schema refuses at parse (`LLMOutputRefused`: a binding that names no
    value) refuses ``variable_not_resolved`` with the call's usage and warns
    ``degenerate_binding_detected``. A value or set draft on a property the elected shape
    has no slot for leaves the output (`split_stray_bindings`), and its value is recorded
    in the ledger as a requirement (`elect_reply`). Every answer must match a value a
    recorded term supports. The part answers from the readings that apply it, and refuses
    ``qualifier_not_bound`` on it, with the elected reading flagged, when none does. An
    answer that leaves a value only the model read unapplied stands and discloses it.

    A model that asks declines every admissible reading. When it names the nearest refused
    reading, that reading stands in as the elected shape (`_stand_in_declined`), so the
    later phases settle its bindings and places and the part refuses with it as the flagged
    match before materialise. A part whose menu is empty, every reading refused, and whose
    model names none refuses as it would have without the call (`_refusal_before_bind`).
    A call that elects no shape and names no refused reading on a part naming a source
    refuses ``qualifier_not_bound`` on the code terms no offered shape can bind
    (`_unelected_qualifiers`), and otherwise as `_declined_terminal` refuses, flagging
    nothing.

    The part's posted quantity was read before admissibility (`_read_stated_quantity`),
    so the election never includes it.

    A code-pinned part (`ResolveState.code_pinned`), with no basis sibling beside the
    menu, binds without a model call when the request leaves the model nothing to decide
    (`code_pinned.binds_on_code`). The one menu shape is elected, its slots are drafted from
    their fixed qualifier matches and one-member taxonomies, the house policies run once,
    and the result is assembled as the model binders assemble theirs
    (`code_pinned.code_pinned_bind`, `assembly.elected_result`). Such a part asks the model
    nothing, unless that bind
    raises before the house policies run and the part's binder answers (`_bind_on_code`).
    A code-pinned part whose request fails that test calls the model without a quantity
    read (`_pins_on_code`).
    """
    menu = state.capped_shapes
    state.bind_menu_size = len(menu)
    await read_held_families([*menu, *state.basis_siblings])
    per_shape, availability, candidate_menus, state.binding_elsewhere = await read_part_index(
        _initial_bind_menu, state, menu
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
        if state.emit is not None and menu:
            # Emit the top-ranked candidate while the bind call runs. It may differ from the choice.
            shape_event = await _build_shape_event(
                menu[0], variable_index=state.variable_index, graph=state.graph
            )
            await state.emit(shape_event)
        try:
            decision, _bind_usage = await bind_task
            state.bind_decision = decision
            jev_ms = decision.jev_ms
            bind_result = decision.output
        except LLMOutputRefused as exc:
            # The schema refuses a binding that names no value, so a model that answers
            # with one has bound nothing it can name: the variable is not resolved. Gemini
            # leaves a schema-refused answer unparsed, which would otherwise read as an
            # infrastructure failure.
            logger.info("bind answer refused at parse for %r: %s", state.variable, exc)
            # The error itself is not kept: its traceback refers to this frame.
            refused, _bind_usage = True, exc.usage
            # Noted here because a later pass may replace this one and drop its warnings.
            note_sample_refused()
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
        # The basis siblings serve this bind's pool alone.
        state.basis_siblings = []
        # Cancel and await an unfinished bind task so cancellation cannot detach it.
        if not bind_task.done():
            bind_task.cancel()
            await asyncio.gather(bind_task, return_exceptions=True)
        # A failed task holds its error, whose traceback refers to this frame and the state.
        del bind_task
    bind_ms = now_ms() - t0
    # `bind` books the step's wall time less the bind call's Jev requests, which book apart
    # as `jev_bind`, so a part's `total` counts each millisecond once. The step event
    # reports the whole wall time.
    if jev_ms is None:
        state.timing.pop("jev_bind", None)
    else:
        state.timing["jev_bind"] = min(jev_ms, bind_ms)
    state.timing["bind"] = bind_ms - state.timing.get("jev_bind", 0)
    # A call that broke the house-policy contract logs its breach in place of a decision.
    if breach is None:
        _log_bind_decision(state, None if refused else state.bind_decision)
    await _emit_step(
        state.emit,
        state.variable_index,
        "bind",
        ms=bind_ms,
    )
    if breach is not None:
        # A binder that breaks the house-policy contract has an election nobody can
        # vouch for, so the part refuses loudly.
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

    # An ask that names a refused reading stands that reading in as the elected shape. Any
    # other ask, or an out-of-range shape index, ends the part here: on code terms no shape
    # can bind, else as `_declined_terminal` refuses. Entity errors were checked before
    # shape derivation.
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
    """Make the kept reply (`ResolveState.bind_result`) elect the menu shape at `index`.

    At the reply's index its drafts stand as the binder grounded them. At another, the
    drafts as the binder wrote them (`bind._UniversalBindOutput.drafted`) are grounded on
    that shape (`bind.grounded_drafts`), as a reply electing it is
    (`bind.ground_bind_output`). The drafts that bind a value on a property the shape has
    no slot for then leave the reply (`split_stray_bindings`, `ResolveState.stray_drafts`),
    and each value they draft is a requirement (`_stray_requirements`) that replaces the
    previous election's in the ledger, before any refusal of settlement can judge or name
    it. A reply that elects nothing drafts no stray, so it records none."""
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
    """Read qualifiers, ties and availability in menu order."""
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
    """`output` answering on the basis sibling the house policies elected
    (`_HousePolicyStep.basis_move`), with the sibling's seat, when it still elects the menu
    shape the sibling joined beside, else `output` and `seat` as they are. The sibling
    takes a seat after the binder's menu (`_take_seat`), with its admitted qualifiers
    and availability, and the drafts move to it as a policy's move does
    (`election.reelect`), checked against the drafts the step judged it on. The binder
    judged no word on the sibling, so the stated-words read rates its words afresh
    (`phase_election._rated_words`, `StatedWordsRequest.on_bind_menu`). Raises
    `PolicyContractError` when the sibling does not have a value the phrase names."""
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
    """`output` answering on `target`, the one writer of every seat a house policy moves
    the election to after the binder's call: the basis sibling the policies elected
    (`_answer_on_basis_sibling`) and the house rule's dataset's shape
    (`_house_dataset_step`), in place of the shape at `source`.

    The election's drafts are first drafted onto `target`, at the seat it takes: its menu
    index, or the seat after the menu for a `target` off it. They come from the binder's
    answers that it keeps for every shape of its menu and `target` is on that
    menu (`BindResult.redraft`, Jev), with the phrases `target`'s qualifiers (`read`)
    place leaving `unplaced` (`election.still_unplaced`). Else `drafts` re-drafted onto it
    as a policy's move re-drafts them (`election.reelect`), checked against `judged`, the
    shape and drafts the move was judged on, where given. A move that breaks the contract
    raises there, before the part takes any of it.

    The part then takes the move. The part's texts read in `target`'s vocabulary
    (`reading`, `_write_menu_reading`) are written where given; a `target` off the menu
    takes the seat after it, and the menu with it is seated and read as the binder's was
    (`_write_menu`, `_read_bind_menu` over `series`), so every field the part keeps per
    menu shape covers it. The decision states the move: the seat in the pool with
    `source`'s election probability, elected, `source` set aside and the seat not, and
    `fired` after the policies that ran in the binder's call, so the rank after the
    election keeps it (`_elected_index`), and the seat leaves `also_plausible`.

    Raises `PolicyContractError` when `target` does not have a value the phrase names,
    with the part's menu, reading, availability and decision as they were."""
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
    """`output` answering on a shape D of the dataset the house rule names for the part,
    the one point where a part changes dataset by the house rule. Else `output` as it is.

    The step runs on the shape the election answers on, S (`seat`): the binder's pick, or
    the basis sibling the house policies moved it to (`_answer_on_basis_sibling`), whose
    basis D must then state as well. It ends at once only on the rule's facts: S is
    answered from no house default dataset (`CodeIndex.house_defaults`), the rule names
    no dataset for the part over S (`_HousePolicyStep.wanted_dataset`), or it names the dataset already assigned to S. D is then, in this order, a shape of the binder's pool the policies left standing
    beside S, of any reading (`BindResult.policy_choice`), so an undirected part's DAC2a
    amounts stand beside DAC1's grant equivalents as `house_policy` leaves them. A menu
    shape of that dataset stating S's five-tuple and reading (`_house_dataset_named`). Else
    a shape of a family of S's five-tuple the dataset publishes
    (`clients.graph.house_family_rows`), derived in one derivation
    (`phase_intake._derive_pool`) and stating S's reading (`same_reading`): recall ranks
    sentences, so "ODA from the United States to Kenya" recalls the CRS flows alone. Every
    other part, a non-aid one among them, keeps the binder's answer, and the step reads no
    graph.

    Every candidate passes one chain, the first that does standing (`_standing`): the
    prune keeps it beside S (`_kept_beside`), with data at the part's places; it has the
    values drafted on S on the slots it keys by (`election.holds_values_on_its_slots`),
    and it has data at the part's places under the bindings it would use
    (`_serves_moved_reading`). So "other official flows from Germany to Brazil",
    whose words DAC2a's codes do not read, keeps the CRS, and so does "ODA from France to
    Kenya" where DAC2a has that pair only on an aid type other than the total ODA "ODA"
    reads. The part's texts are read in D's vocabulary as the prune reads a menu shape's
    (`_menu_reading`). That reading stays only when D takes a seat, so an answer on it
    refuses as one on a menu shape does.

    The questions on each slot S keys by and D lacks are then asked alone, of Jev on a
    part Jev bound and of the decision model on any other (`_judge_move`), and the move
    stands only when no slot needs asking or every answer is under 0.3 (`_move_verdict`).
    A question left unanswered keeps S, whether its call failed or no decision model is
    set. The election then answers on D, which takes its seat (`_take_seat`) with the
    drafts saved for the move (`election.held_on_move`). Each step that names a candidate logs
    one ``house_dataset_seat`` line (`_log_house_dataset_seat`), with ``error`` set to
    ``policy_contract`` when the move breaks the house-policy contract."""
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
            # The move drops the values S keys by and D lacks from the drafts as grounded
            # and as the reply wrote them, which the re-draft reads (`election.reelect`).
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
            # A breach refuses the part (`_phase_bind`). Its seat line still counts the step.
            record["error"] = "policy_contract"
            _log_house_dataset_seat(record)
            raise
        record["moved"] = True
        _log_house_dataset_seat(record)
        return moved
    finally:
        # The derivation's reads reach the part whether or not D takes its seat: a read it
        # lost may have kept a shape from standing (`degraded_reads.carry`).
        carry(lost, consulted=record["moved"] is True)


def _standing(
    state: ResolveState,
    seat: _Seat,
    candidates: Sequence[ShapeDraft],
    bindings: Sequence[SlotBindingDraft],
    *,
    query_text: str | None,
) -> tuple[_HouseCandidate | None, _MenuReading | None]:
    """The first of `candidates`, shapes of the dataset the house rule names, that stands
    beside `seat`'s shape, read in its vocabulary (`_HouseCandidate`): one the prune
    keeps beside it (`_kept_beside`) that has what `bindings`, drafted on the election,
    take from the phrase on the slots it keys by (`election.holds_values_on_its_slots`),
    and that has data at the part's places under the bindings it would use
    (`_serves_moved_reading`), and the part's texts read in the
    candidates' vocabularies (`_menu_reading`). None for both when there are no
    candidates, and no candidate when none stands (`_house_dataset_step`).

    When the seat is known to lack data at the part's places and years, treat a negative
    result for a candidate as unknown (`_beside_the_seat`). So "ODA to Kenya in 2026",
    which neither the CRS nor DAC2a has published, moves to DAC2a as "aid to Kenya in 2026"
    elects it, and refuses on its year."""
    if not candidates:
        return None, None
    # The part reads its texts in the vocabularies of the shapes that may join its menu,
    # as the prune reads them for the menu it seats, and writes that reading only when one
    # takes a seat.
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
    """Read coverage with the candidate's move bindings (`_moved_bindings`). If that
    coverage is unknown, reject the candidate only when its broader shape has data at the
    requested places. "ODA from France to Kenya" keeps the CRS where DAC2a has that pair
    only on an aid type other than the total ODA "ODA" binds."""
    bound = at_places(candidate.shape, bindings=_moved_bindings(pick, candidate, bindings))
    if bound is None:
        return at_places(candidate.shape) is not True
    return bound


def _moved_bindings(
    pick: ShapeDraft, candidate: _HouseCandidate, bindings: Sequence[SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """The values `candidate`'s shape answers with once the move takes it from `pick`:
    the drafts recorded for the move (`election.held_on_move`), and on each slot of the shape
    they leave open the codes its vocabulary reads in the part's words
    (`_HouseCandidate.read`), else the value the slot reads by default when open
    (`_open_default`), as the move's questions quote that reading
    (`_house_move_context`). A slot whose words tie between codes stays open. So "ODA"
    binds DAC2a's aid type 206, total ODA, and DAC2a's coverage at the places is read on
    that aid type alone."""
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
    """The shape D of the dataset the house rule names for the part that stands beside the
    elected shape (`_house_dataset_step`), read once for every use the move makes of it:
    its admitted qualifiers and ties (`_shape_qualifiers`), which the questions' context
    (`_house_move_context`) and the move's re-drafting (`_take_seat`) read."""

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
    """The rows `_house_dataset_named` gives where `shapes` have no shape of the dataset
    the house rule names, so the part that seated no menu reads its recall as before
    (`_house_rows_without_election`)."""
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
    """Where the house rule names for the part a dataset D other than the elected shape's,
    D's shapes: the elected shape is `seat`'s, answered from a house default dataset
    (`CodeIndex.house_defaults`), and D is a house default dataset. With `menu`, the
    indices of `shapes`, the menu, answered from D: first the pool shapes the policies
    left standing beside the seat (`survivors`), of any reading, then the shapes of the
    seat's five-tuple and reading; else, or where the menu has no shape of that
    five-tuple and reading answered from D, a row of each family of that five-tuple D
    publishes (`clients.graph.house_family_rows`), where the request's catalogue scope
    allows D (`Catalogue.scope`), and `allowed` where given. A breakdown the part asks of
    the slots of D's shapes or families counts in the rule as one of a menu shape's does
    (`_asked_breakdown_properties`), so "ODA to Kenya by sector" names the CRS beside an
    elected DAC2a. The codes admitted on a menu shape count in the rule only where the
    binder pooled it: "humanitarian" admitted on a CRS shape's purpose slot leaves
    "humanitarian aid to Yemen", elected on DAC2a's aid type 216, a recipient question.
    Both empty otherwise (`_house_dataset_step`)."""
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
    # A dataset has the pick's reading where one of `shapes` of its five-tuple states it.
    # a shape of another reading, a grant equivalent beside a flow, leaves the dataset to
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
        # A seat after the binder's menu has no breakdown the step read.
        breakdowns |= _asked_breakdown_properties(
            state, _slot_properties(pick), query_text=query_text
        )
    # A menu shape outside the binder's pool counts by its datasets alone: its admitted
    # codes would recast the question that makes it a candidate.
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
    """The shapes and record of `_derived_house_shapes`, each shape stamped with the
    datasets the part may answer it from as candidacy stamps a menu shape
    (`_dataset_candidates`), with its taxonomy."""
    scope = state.scope
    shapes, lost = await _derived_house_shapes(state, pick, rows)
    # A derived shape of a dataset the part excludes leaves as the prune's exclusion
    # filter takes a recalled one.
    excludes = scope is not None and any(m.polarity == "exclude" for m in scope.mentions)
    applied = scope if scope is not None and (scope.named or excludes) else None
    derived = _dataset_candidates(shapes, applied)
    return [_shape_with_taxonomy(shape) for shape in derived], lost


async def _derived_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> tuple[list[ShapeDraft], DegradedReads]:
    """The shapes the families of the index rows `rows` derive, in one derivation
    (`phase_intake._derive_pool`), scored as `pick`, with their assigned catalogue families read, none
    when derivation fails, which it logs and notes as a lost read of the part's
    (`note_degraded_read`); and the reads the derivation swallowed, in a separate record
    that the caller includes to the part whole where a derived shape joins its answer and
    as its lost, cut and words reads alone where none does (`degraded_reads.carry`)."""
    with recording_degraded_reads(detached=True) as lost:
        derived = await _derive_held_house_shapes(state, pick, rows)
    if isinstance(derived, Exception):
        # The part answers without the house rule's dataset it could not derive, so no
        # cache stores the answer (`note_degraded_read`), as when a read is lost.
        note_degraded_read("house dataset derivation", unfinished=may_answer_later(derived))
        return [], lost
    return derived, lost


async def _derive_held_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> list[ShapeDraft] | Exception:
    """The shapes of `_derived_house_shapes`, without its record, or the error the derivation
    failed with."""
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
    """Return `at_places`. If it confirms `pick` lacks data at the part's places and
    years, treat a negative result for a candidate there as unknown too."""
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
    """The shapes of `beside`, the house rule's dataset's, in the menu's rank, that the
    prune's per-shape chain keeps beside `pick`. Keep shapes with data at the part's places
    where `at_places` can tell (`_beside_the_seat`). The chain is the prune's: the
    measure and role rules (`judge_measure_and_roles`), the codes the part pins in each
    shape's vocabulary (`judge_pinned_parts`, read from `query` where the prune read none),
    the open and undirected axes (`without_open_axis_gaps`, `on_undirected_axis`), then the
    family, party and unasked-axis rules, the rank and the collapse (`_narrowed`), reading
    `query`, the query read in their vocabularies (`_menu_reading`). The form rule and the
    score floor do not run: a derived shape states `pick`'s reading (`same_reading`), which
    fixes what the form rule reads, and includes `pick`'s score, and a menu shape passed
    both when the prune seated it (`_standing`)."""
    # The pinned codes are read in every vocabulary of [pick, *beside]: the part's
    # reading where the prune judged that vocabulary, `query`'s for the rest, so a code
    # the part names in D's vocabulary that D does not include refuses D as it refuses a menu
    # shape.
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
    """The part's texts read in the vocabularies of shapes that may join its menu that the
    part has not read them in (`_menu_reading`): the variable's spans and the query's
    matches and ties in each, and their assigned phrases. `query` has the part's
    matches and ties beside them, the query read in every vocabulary of the menu with
    those shapes."""

    spans_by_vocabulary: dict[frozenset[str], tuple[QualifierSpan, ...]]
    query: _QueryQualifiers


def _menu_reading(
    state: ResolveState, shapes: Sequence[ShapeDraft], *, query_text: str | None
) -> _MenuReading:
    """The part's texts read in each vocabulary of `shapes` it has not read them in, as the
    prune reads them for the menu it seats (`_part_sources`, `_match_query_qualifiers`).
    Each vocabulary reads the texts independently, so the vocabularies already read do not need any
    re-read. Nothing is written to the part (`_write_menu_reading`)."""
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
    """Write `reading` to the part beside what it read before: the variable's spans, the
    query's matches and ties in each vocabulary read, and their assigned phrases. Every map
    the part keeps by vocabulary then covers the shape that took a seat, so the refusals of
    an answer on it read its spans as they read a menu shape's (`_coverage_records`,
    `_query_records`)."""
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
    """The Jev binder that answered the part's bind call, None when another binder did:
    Gemini, or Gemini as the fallback of a Jev call that failed."""
    binder = state.binder
    jev = binder.primary if isinstance(binder, FallbackBinder) else binder
    decision = state.bind_decision
    if not isinstance(jev, JevBinder) or decision is None or decision.binder != jev.name:
        return None
    return jev


def _house_move_slots(pick: ShapeDraft, added: ShapeDraft) -> tuple[tuple[str, str], ...]:
    """The slots `pick` keys by and `added`, a shape of another dataset, lacks, in
    `pick`'s slot order: each slot's property dcid and the noun a question names it by
    (`bind.slot_name`). The house move asks whether the query splits or narrows the
    measure by each (`_judge_move`), so "ODA to Kenya by sector" on the CRS asks it of the
    CRS purpose, which DAC2a cannot state."""
    held = _slot_properties(added)
    slots: dict[str, str] = {}
    for slot in pick.slot_keys:
        prop = slot.property_dcid
        if prop and slot.axis != "source" and prop not in held:
            slots.setdefault(prop, slot_name(slot))
    return tuple(slots.items())


def _open_default(declaration: CodeSystemDeclaration | None) -> str | None:
    """The code an open slot of `declaration`'s system reads with no word to trigger
    another: its default that fires on every open slot (`DeclaredDefault.when_open`), the
    last it tries. None for a system that declares none."""
    if declaration is None:
        return None
    return next((default.code for default in declaration.defaults if default.when_open), None)


def _house_move_context(candidate: _HouseCandidate) -> dict[str, str]:
    """What `candidate`'s shape, the house rule's dataset's, states of the part, as the
    questions on the slots the elected shape keys by and it lacks quote it
    (`_house_move_slots`, `jev_request.move_questions`): the shape as the bind quotes it
    (`jev_menu.describe`), and its reading of the part's words, the codes itself
    vocabulary reads in the query (`_HouseCandidate.read`) with the values its open slots
    read by default (`_open_default`). So "ODA" reads as aid type 206,
    total ODA, on DAC2a."""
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
    """The answers to the house move's questions (`_judge_move`): who answered (``jev`` or
    the decision model's name, None when no decision model is set, so nothing was asked),
    the yes probability by question id (``split|P``, ``narrow|P``), empty when the
    questions went unanswered, the call's wall time, the input tokens it billed and, for
    the decision model, its list cost, the failure's class, None on an answer, and whether
    a request went out (`sent`)."""

    judge: str | None
    nouls: dict[str, float]
    ms: int
    input_tokens: int | None = None
    usd: float | None = None
    error: str | None = None
    output_tokens: int = 0
    sent: bool = True

    def usage(self) -> dict[str, int] | None:
        """The call's token usage as the part's usage counts it (`ResolveState.var_usage`):
        Jev's tokens under ``jev_input_tokens`` and ``jev_output_tokens``, the decision
        model's under ``decision_input_tokens`` and ``decision_output_tokens``, apart from
        the Gemini counts, and a sent call that reported no tokens as one of
        `UNCOUNTED_CALLS`. None when no request went out: no decision model set, or a
        failure before sending (`sent`)."""
        if not self.sent:
            return None
        if self.input_tokens is None:
            return {UNCOUNTED_CALLS: 1}
        if self.judge == "jev":
            return {"jev_input_tokens": self.input_tokens, "jev_output_tokens": self.output_tokens}
        return {"decision_input_tokens": self.input_tokens, "decision_output_tokens": 0}

    def call(self) -> dict[str, object] | None:
        """The call's record on the ``house_dataset_seat`` line, None when no judge was
        asked."""
        if self.judge is None:
            return None
        record: dict[str, object] = {"judge": self.judge, "ms": self.ms}
        if self.error is not None:
            return {**record, "error": self.error}
        return {**record, "input_tokens": self.input_tokens, "usd": self.usd}


_UNASKED = _MoveJudgement(judge=None, nouls={}, ms=0, sent=False)
"""The questions with no judge to ask: a part Jev did not bind with no decision model set
(`SearchSettings.move_decision_model` empty). No request goes out and the move keeps S."""

_JEV_UNSENT = frozenset(
    {"breaker_open", "no_key", "invalid_request", "slot_wait", "too_large", "deadline"}
)
"""The Jev failure kinds raised before a request went out (`jev_client`, and
`JevBinder.judge` with too little time left), which bill and count nothing
(`_MoveJudgement.usage`)."""

MOVE_BELOW = 0.3
"""The house move stands when every answer to its questions is under this (`_move_verdict`)."""
MOVE_REFUSED = 0.7
"""An answer at or over this marks the elected table's reading as one the house table loses
(`_move_verdict`), a band the ``house_dataset_seat`` line logs."""


def _move_verdict(judged: _MoveJudgement | None) -> str:
    """The house rule's verdict on a move (`_judge_move`): ``move`` when no slot needs
    asking (`judged` None) and when every answer is under `MOVE_BELOW`, so the query
    neither splits nor narrows the measure by a slot the house rule's table lacks;
    ``refuse`` when an answer is at or over `MOVE_REFUSED`; else ``keep``, as when the
    questions went unanswered, their call failing or no decision model being set. Only
    ``move`` moves the part."""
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
    """The answers to the ``split|P`` and ``narrow|P`` questions on each slot `pick` keys
    by and `candidate`'s shape lacks (`_house_move_slots`), the ``split|P`` ones only where
    the part asks a breakdown that shape cannot place (`_asks_unplaced_split`), asked
    alone over the bind's variable phrase `variable` and the query `query_text` with the
    house rule's table and its reading quoted in each question (`_house_move_context`,
    `jev_request.move_questions`): of Jev on a part Jev bound (`JevBinder.judge`), else of
    the decision model `SearchSettings.move_decision_model` (`gemini_decision.decide`),
    each within the time left before the part's deadline (`ResolveState.deadline`). A
    question asked over the query notes the text it read (`note_words_read`), so layer 2
    of the response cache stores nothing of the request where its key lacks that text.

    Three outcomes: None when no such slot exists, so nothing needs asking; the answers;
    or the questions unanswered (`_MoveJudgement.nouls` empty), which keeps S. They go
    unanswered when the call fails or too little time is left to send it, which logs a
    warning and marks the answer degraded (`note_degraded_read`), since another run with
    more time may move, and when no decision model is set on a part Jev did not bind,
    which sends nothing and marks nothing, since the setting is in the response cache key
    (`response_cache_keys`)."""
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
        # The response cache keeps layer 2 only where its key has this text
        # (`degraded_reads.note_words_read`).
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
    # The part keeps S without the answers the move asked for, so no cache stores it
    # (`note_degraded_read`).
    note_degraded_read("house move questions", unfinished=may_answer_later(cause))
    return failure


def _log_house_dataset_seat(record: Mapping[str, object]) -> None:
    """One ``house_dataset_seat`` line and a JSON object: the part and pass, the shape the
    election answers on (``pick``), the rows whose families were derived (``rows``), the
    menu indices of the house rule's dataset's shapes the step read first (``menu``), the
    shapes so found (``derived``), the one standing beside the pick (``standing``) and the
    one the election moves to (``added``), each None when none does, the slots the
    questions asked about (``move_slots``, `_house_move_slots`), the answers by question
    id (``nouls``, ``split|P`` and ``narrow|P``, no ``split|P`` where the part does not ask any
    breakdown the house table lacks, empty when the questions went unanswered),
    the call's record (``decision``: who answered, its time, input tokens and cost, or its
    error; absent when no decision model is set), the rule's verdict (``verdict``:
    ``move``, ``keep`` or ``refuse``, `_move_verdict`, None when no shape stood), the
    binder, whether the election moved, and ``error`` ``policy_contract`` on a move that
    broke the house-policy contract (`_house_dataset_step`). On a part that seated no menu
    ``pick`` is the recalled shape the rule read, ``added`` the list of shapes joining the
    recalled ones, and ``moved`` None (`_house_shapes_without_election`)."""
    logger.info("house_dataset_seat %s", json.dumps(record, separators=(",", ":")))


async def _stray_requirements(
    state: ResolveState, stray: Sequence[SlotBindingDraft]
) -> tuple[Requirement, ...]:
    """One requirement per property `stray` binds values on: the values the bind drafted on
    properties the elected shape has no slot for (`split_stray_bindings`). A value the
    question does not name (`named_values`, read on the part's state) is a requirement of
    its that does not refuse (`Requirement.refuses`). An answer that leaves it
    unapplied stands and departs
    `measure_not_applied` under the value's name. The other values on one property are a
    set the request names (`ValueRule`), applied by membership: an
    answer that binds one of them, or every member of which has one, applies it, and the
    elected answer, which drops the draft, leaves it unmet unless every member has one.
    Its term is ``unbound`` with evidence ``"model"``, named by the values' labels joined
    by "and" (`draft_value_labels`).

    A set of two or more values adds one requirement per value (origin ``set_value``),
    named by its label: an answer that meets the set but whose selected members do not contain
    one value discloses that value, and neither refuses nor drops the answer for it
    (`requirements.judge`).

    The part's state has the qualifier matches the bind menu admits. It has the menu
    choices of the shape a settling installed (`phase_election._install_reply`), and on a
    first election none, since the bind elects before any shape settles."""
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
            # Each value of a set, which an answer meeting the set by membership may leave
            # out and then discloses (`requirements.judge`).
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
    """Make `declined`, the refused reading the model named as nearest when it asked, the
    elected shape: appended to the menu with its slot menu, chosen with no drafted bindings
    and no nominations. `ResolveState.declined` marks the part to refuse with it.

    Code settles it as it settles an elected reading, so the flagged match names the
    reading the question asked for and not its whole family: each slot takes the one value
    whose name the variable phrase states (`_with_named_values`), the codes the question
    names in its vocabulary join the part's matches (`ResolveState.pinned_part_matches`),
    which vetting forces where it can bind them, and repair applies the declared defaults
    and the values its family shares. Rule 4's verdicts on it are stored beside the menu's
    (`ResolveState.measure_verdicts`) when the phase did not judge it, so the `bind_decision`
    line logs them."""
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
    """A binding for each slot of `shape` one of whose members' values the variable phrase
    names by its label, as a whole word outside a negation or exclusion, when exactly one
    value of the slot is named. A value whose graph label is missing or its dcid is named
    by its dcid in words (`humanize_ref`): the graph labels GreenhouseGas "GreenhouseGas",
    which "greenhouse gas" names. The members are the shape's population
    (`shape_population_arcs`), its family when represented. A label a member includes in
    its name (`_member_names`) without containing the value identifies the measure there, and no
    value: "infant" in "infant mortality rate" names a measure of deaths under
    one year, which no ``ageGroupClassification`` of Infant selects. Skip values shared by
    every member because they do not narrow the population. The measure election binds slots
    on measure axes (`MeasureIndex.axes`). Return an empty list if no member matches all
    bindings together."""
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
    # Read for the first label the phrase names. Most phrases name none.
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


# The five-tuple keys a measure noun must share with a shape for its constraint values to
# bind there. A noun of another population or measured property names another measure.
_NOUN_SHAPE_KEYS = (("populationType", "pop_type_dcid"), ("measuredProperty", "meas_prop_dcid"))


def _noun_value_bindings(
    shape: ShapeDraft, nouns: Sequence[NamedMeasure]
) -> list[SlotBindingDraft]:
    """A binding for each slot of `shape` on which the measure nouns the variable phrase
    names (`ResolveState.named_measures`) name one value that some member of `shape` contains and
    not every member does: "GDP" binds ``activitySource`` to GrossDomesticProduction on a
    real-value economic-activity shape whose members also include gross value added. A noun
    names a value on `shape` only where its population type and measured property, as far
    as it states them, are the shape's, so "GDP" names nothing on a shape of gross
    national income's population. A slot on which the applicable nouns name two values, and a measure axis's slot (`MeasureIndex.axes`), bind nothing."""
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
    """`bindings` with each slot they leave ``unbound`` bound to the one value of it the
    variable phrase names, by a value's label (`_named_value_bindings`) or through a
    measure noun among `nouns` (`_noun_value_bindings`), and the properties so bound. A
    label the phrase names wins a slot a noun also names. A slot drafted
    ``requested_all``, by the reply or by a stated breakdown or operation
    (`_open_breakdown_slots`, `_open_operation_slots`), stays open, and so does every slot
    when the named values match no member together with the values bound by `bindings`."""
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
