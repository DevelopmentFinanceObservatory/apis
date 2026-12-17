from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from dfo_apis.search.binding.bind_repair import names_trigger_word
from dfo_apis.search.binding.binders.base import QuantityRequest
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.source_code import SeriesCodeMembers, names_only_code
from dfo_apis.search.families.series.facts import read_name
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import elect_five_tuple_family
from dfo_apis.search.families.values.measure_election import declared_datasets, shape_vocabulary
from dfo_apis.search.families.values.measure_families import (
    DefaultReading,
    collapse_measure_families,
    price_basis_order,
)
from dfo_apis.search.families.values.walked_members import (
    part_member_rows,
    phrases_within,
    query_phrases_read,
    shape_constraint_values,
)
from dfo_apis.search.models.spec.trace import TraceDefaultReading
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.frame import Frame, SlotDefault
from dfo_apis.search.reading.matches.qualifier_lookup import (
    NamedMeasure,
    normalize,
    ranges_overlap,
    with_role_preposition,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierTie,
    token_occurrences,
)
from dfo_apis.search.reading.matches.quantity import (
    SHARE_FORMS,
    DenominatorKind,
    DenominatorRead,
    NamedDenominator,
    names_only_form,
    read_denominators,
    statvar_denominators,
    with_stated_form,
)
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.election.alternate_guard import leaves_price_basis_unread
from dfo_apis.search.resolve.facets.flow_governance import governs
from dfo_apis.search.resolve.grounding.availability import role_classes_tie_at, series_at_places
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    for_shape,
    merge_lists,
)
from dfo_apis.search.resolve.places.decisions import PartyReadingWithdrawn
from dfo_apis.search.resolve.places.place_assignment import (
    part_states,
)
from dfo_apis.search.resolve.places.place_roles import (
    held_party_words,
    parties_of_kind,
    without_unasked_axes,
)
from dfo_apis.search.resolve.readings.qualifier_readings import reading_for_shape
from dfo_apis.search.resolve.records.envelope import _emit_step, now_ms
from dfo_apis.search.resolve.records.events import Event, EventSink, FrameEvent
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    carry,
    note_lost_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import GraphInfraError, graph_read_cut
from dfo_apis.search.scope.axes.basis import entry_measure
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeSystemDeclaration,
    MeasureAxis,
    NotedWord,
    StatedWord,
)
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize, word_tokens
from dfo_data_tools.indexes.code_index.views.labels import without_property_suffix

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
    rule is `flow_governance.governs`, which the raw-text door's organisation reading shares."""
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

    The quantity read lists the denominators by name, so the model can say which one a
    question names ("debt to GDP"). Materialise and the alternate guard read the kinds.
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
        state.denominator_read_failure = exc
        return
    if state.quantity_requirement.named:
        state.denominator_kinds = _kinds_of(state.denominator_reads)


def _kinds_of(reads: Mapping[str, DenominatorRead]) -> dict[str, DenominatorKind]:
    return {denominator: read.kind for denominator, read in reads.items()}


def _quantity_denominators(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[GraphRef]:
    """The `StatVar` denominators `shapes` divide by and the graph was read for
    (`_read_denominators`), in shape order, each under its graph name, else its dcid.
    The quantity read lists them (`quantity_read.read_stated_quantity`)."""
    reads = state.denominator_reads
    return [
        GraphRef(ref=dcid, label=reads[dcid].name or dcid)
        for dcid in statvar_denominators(shapes)
        if dcid in reads
    ]


def _quantity_request(
    state: ResolveState, *, denominators: Sequence[GraphRef], bind_variable: str
) -> QuantityRequest:
    """The part's quantity read over `denominators`, with `bind_variable` the phrase the
    bind call reads (`_bind_variable`)."""
    return QuantityRequest(
        variable=_quantity_phrase(state),
        denominators=denominators,
        bind_variable=bind_variable,
        query_text=state.query_text or state.role_query,
        part=state.variable_index,
        pool=state.pool,
    )


def start_quantity_read(state: ResolveState) -> None:
    """Send the part's Jev quantity read before recall (`FallbackBinder.start_quantity`),
    over no denominators, as the part reads its quantity when its admissible shapes divide
    by none. Every field the request reads is fixed before recall, save the denominators
    and, for a part whose text is only its publisher code (`_only_code`), the phrase the bind
    reads, so such a part sends none. The part's read takes the answer only when its
    request is equal (`_read_stated_quantity`). A binder with no Jev path sends none."""
    binder = state.binder
    if isinstance(binder, FallbackBinder) and _only_code(state) is None:
        binder.start_quantity(
            _quantity_request(state, denominators=[], bind_variable=state.variable)
        )


async def drop_quantity_read(state: ResolveState) -> dict | None:
    """Drop the part's early quantity read (`start_quantity_read`) when no read took it,
    and return its usage when Jev answered it, which the part's answer books."""
    binder = state.binder
    if isinstance(binder, FallbackBinder):
        return await binder.drop_quantity(state.variable_index)
    return None


async def _read_stated_quantity(
    state: ResolveState, shapes: Sequence[ShapeDraft], *, reads: list[_QuantityRead] | None = None
) -> RegionResult | None:
    """Read the form and the base the variable phrase states, from its words, over the
    denominators `shapes` divide by (`binders.base.Binder.read_quantity`), and record them
    (`_read_quantity_answer`). Return a terminal result for a malformed reading.

    The read runs after the measure and role rules and before the form rule, so a form
    only the model reads refuses a shape as one a wording pattern names does
    (`admissibility.judge_pinned_parts`), and the bind call elects among what is left. Its
    usage opens the part's LLM usage (`ResolveState.var_usage`).

    A code-pinned part (`ResolveState.code_pinned`) reads nothing. The code fixes the
    measure, and the one shape is the only reading a form could keep or refuse.

    `reads` has the reads of the phase's earlier runs (`_phase_prune_and_rank`), and the
    read joins them. A run after the first reuses an earlier answer to an equal request,
    and adds a new read's usage to the part's, so each read counts once. Each read records
    what it swallowed apart, and every run that answers on it includes that record
    (`degraded_reads.carry`), so a reused answer of a failed read marks the part degraded
    as the read itself did."""
    if state.code_pinned:
        return None
    denominators = _quantity_denominators(state, shapes)
    request = _quantity_request(
        state, denominators=denominators, bind_variable=_bind_variable(state, shapes)
    )
    earlier = next((read for read in reads or () if read.request == request), None)
    if earlier is not None:
        quantity = earlier.quantity
        carry(earlier.lost)
    else:
        lost = DegradedReads()
        try:
            with recording_degraded_reads(into=lost):
                quantity, usage = await state.binder.read_quantity(request, llm=state.llm)
        finally:
            carry(lost)
        state.var_usage = sum_usage(state.var_usage, usage) if reads else usage
        if reads is not None:
            reads.append(_QuantityRead(request, quantity, usage, lost))
    if _read_quantity_answer(state, quantity, denominators, shapes):
        return None
    await _record_shape_step(state)
    return state.no_data("variable_not_resolved", llm_usage=state.var_usage)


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


def _quantity_phrase(state: ResolveState) -> str:
    """The phrase for the quantity read, excluding entity spans (`_entity_spans`)
    and any role preposition immediately before each span
    (`role_text.ROLE_PREPOSITIONS`), so a place named inside the phrase is never read as a
    base. The preposition goes with its place: "debt service to China" reads as "debt
    service", since "debt service to" reads as a ratio to a missing base, as "debt to GDP"
    is one."""
    variable = state.variable
    tokens = tokenize(variable)
    words: list[str] = []
    at = 0
    for start, end in sorted(with_role_preposition(_entity_spans(state, tokens), tokens)):
        words.append(variable[at:start] if start > at else "")
        at = max(at, end)
    words.append(variable[at:])
    return " ".join("".join(words).split())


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
    in the variable phrase with a word left beyond form wording and function words
    (`quantity.names_only_form`) once the spans the part's belonging to entities (`_entity_spans`)
    and the spans occupied by labels of `shapes`' values (`_value_label_spans`) are taken
    out. `shapes` are the shapes the read lists the denominators of. A base the
    model names without quoting the phrase is one the phrase does not name: "maternal
    mortality ratio" names a form, and no base. A quote of form words alone, "ratio" in
    "poverty headcount ratio" or "share" in "debt as a share of GDP", names no base
    either, while "share of GDP" names GDP. Nor does a quote of a qualifier and function
    words: "private creditors" and "to private creditors" in "debt service to private
    creditors" leave nothing or "to" outside the span of the creditor type in a shape's slot.
    "total government spending" leaves "total spending" outside the value
    "Government", and "GDP of private creditors" leaves "GDP of", so both name a base. The
    quote matches with hyphens read as spaces in both, so "GDP" grounds in "debt-to-GDP
    ratio", which the tokeniser treats as one word. The swap keeps every offset, so the
    owned spans still apply."""
    if not words:
        return False
    tokens = tokenize(state.variable.replace("-", " "))
    owned = [
        *_entity_spans(state, tokenize(state.variable)),
        *_value_label_spans(shapes, tokens),
    ]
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
) -> bool:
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
    operation's and are not read. Return whether the output is well formed: an index
    outside the list is malformed, with or without a spanning `share_of`, as an
    out-of-range shape index is, and the part refuses ``variable_not_resolved``. Outside
    a spanning `share_of`, an index on no quoted base is dropped before that check. When
    the denominator read failed (``state.denominator_read_failure``), a stated form or any
    grounded index, "none of these" included, would be judged on reads that are missing, so
    the read's error is raised.
    """
    index = quantity.denominator_index
    stated_form = quantity.stated_form
    if state.share_spans_variable:
        if index is not None and not 0 <= index <= len(denominators):
            logger.warning(
                "quantity read returned denominator_index %d outside %d entries",
                index,
                len(denominators) + 1,
            )
            return False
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
        return True
    base_words = quantity.base_words or ""
    if 0 <= index < len(denominators):
        state.named_denominator = NamedDenominator(ref=denominators[index], base_words=base_words)
    elif index == len(denominators):
        state.named_denominator = NamedDenominator(ref=None, base_words=base_words)
    else:
        logger.warning(
            "quantity read returned denominator_index %d outside %d entries",
            index,
            len(denominators) + 1,
        )
        return False
    return True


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


@dataclass(frozen=True, slots=True)
class _QuantityRead:
    """A quantity read a run of `_phase_prune_and_rank` made: its request, answer and
    usage, and the reads it swallowed, in a separate record (`_read_stated_quantity`)."""

    request: QuantityRequest
    quantity: QuantityOutput
    usage: dict | None
    lost: DegradedReads


_UNSET = object()


async def _send_held(emit: EventSink | None, held: Sequence[Event]) -> None:
    """Send the events buffered during a run of the phase (`_phase_prune_and_rank`)."""
    if emit is not None:
        for event in held:
            await emit(event)


async def _record_shape_step(state: ResolveState) -> None:
    """Record the shape timing from the start of shape recall and emit the shape step."""
    state.timing["shape"] = now_ms() - state.shape_t0
    await _emit_step(
        state.emit,
        state.variable_index,
        "shape",
        ms=state.timing["shape"],
    )


def _default_reading(
    state: ResolveState,
    free_matches: Sequence[QualifierMatch],
    eligible_shapes: Sequence[ShapeDraft],
) -> DefaultReading:
    """The price-basis order and requested years the default-reading collapse applies.

    A price basis is named by a free-axis match, or by a two-reading span ("PPP") whose
    measure reading one of `eligible_shapes` includes alone (`reading_for_shape`).
    `price_basis_order` ignores values of other axes. A trailing span's years are those its
    newest year may lie in (`extracted.DateRequest.judged`), as every judgement checks whether data falls within it.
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
class _QueryQualifiers:
    """The query's qualifier matches and ties, one list per vocabulary, and the normalised
    phrases this region path owns."""

    matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    ties: dict[frozenset[str], tuple[QualifierTie, ...]]
    phrases: frozenset[str]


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


def _casefolded_words(text: str) -> frozenset[str]:
    """The casefolded word tokens of `text`."""
    return frozenset(word.text.casefold() for word in word_tokens(text))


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
    modifier of the measure (`place_assignment.part_states`): "bilateral ODA", "net bilateral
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
    (`place_assignment.part_states`), such as "aid" in "adaptation aid from Germany" on ONE Data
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


def _only_code(state: ResolveState) -> SeriesCodeMembers | None:
    """The part's publisher code (`ResolveState.source_code`) when its variable text writes
    nothing beside the code (`source_code.names_only_code`), else None."""
    code = state.source_code
    if code is None or not names_only_code(state.variable, code.code):
        return None
    return code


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
