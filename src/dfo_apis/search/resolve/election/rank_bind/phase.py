"""Rank shapes, admit query qualifiers, and run the universal choose-and-bind call."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
)
from dfo_apis.search.binding.bind_repair import (
    label_named_in_text,
    label_negated_in_text,
)
from dfo_apis.search.binding.binders.base import (
    BindRequest,
    PolicyContractError,
)
from dfo_apis.search.binding.binders.code_pinned import binds_on_code
from dfo_apis.search.binding.binders.election import (
    held_on_move,
    same_reading,
)
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import (
    ShapeDraft,
)
from dfo_apis.search.families.values.bound_values import (
    bound_realizable_members,
    read_held_families,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    bound_values_from_bindings,
    shape_vocabulary,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    DEGENERATE_BINDING_DETECTED,
)
from dfo_apis.search.reading.frame import Frame, with_recall
from dfo_apis.search.reading.interpretation import Interpretation, InterpretationSet
from dfo_apis.search.reading.matches.qualifier_lookup import (
    NamedMeasure,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    declared_measures_named,
    measure_values_named,
)
from dfo_apis.search.render.phrases.labels import humanize_ref
from dfo_apis.search.resolve.election.admissibility import (
    judge_measure_and_roles,
    judge_pinned_parts,
    own_member_verdicts,
    rule_four_verdicts,
)
from dfo_apis.search.resolve.election.alternate_guard import (
    measure_class,
    shape_measure_class,
)
from dfo_apis.search.resolve.election.rank_bind.house_moves import (
    _answer_on_basis_sibling,
    _bind_on_code,
    _derive_house_shapes,
    _house_move_slots,
    _jev_of,
    _judge_move,
    _log_bind_decision,
    _move_verdict,
    _read_bind_menu,
    _standing,
    _take_seat,
    _write_menu,
    elect_reply,
)
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _asked_breakdown_properties,
    _house_picks,
    _HousePolicyStep,
    _match_query_qualifiers,
    _part_sources,
    _rewind,
    _saved,
    _Seat,
    _ShapeRead,
    _slot_properties,
    _SourceReadings,
)
from dfo_apis.search.resolve.election.rank_bind.house_shapes import (
    _clears_floor,
    _dataset_candidates,
    _declined_terminal,
    _excludes_some,
    _house_dataset_named,
    _house_shapes_without_election,
    _log_house_dataset_seat,
    _log_pool_origins,
    _member_names,
    _out_of_scope_records,
    _read_availability,
    _refusal_before_bind,
    _refused_on_pinned,
    _seat_menu_and_siblings,
    _standing_in_for,
    _without_unasked_opt_in,
    exclusion_records,
)
from dfo_apis.search.resolve.election.rank_bind.menus import _candidate_menus
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import (
    _default_reading_trace,
    _shape_qualifiers,
    _unelected_qualifiers,
    _write_variable_spans,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _bind_variable,
    _HeldEvents,
    _hold_offer,
    _named_measure_nouns,
    _narrowed,
    _Offer,
    _outside_unit_text,
    _QuantityRead,
    _QueryQualifiers,
    _read_denominators,
    _read_stated_quantity,
    _record_shape_step,
    _role_bearing_outranks,
    _send_frame,
    _send_held,
    _slot_defaults,
    logger,
)
from dfo_apis.search.resolve.election.rank_bind.query_records import (
    _elected_pool,
    _nominated_words,
    _pins_on_code,
)
from dfo_apis.search.resolve.election.rank_bind.seating import is_expansion
from dfo_apis.search.resolve.election.source_choice import (
    with_idle_exclusions,
)
from dfo_apis.search.resolve.grounding.availability import (
    SeriesReader,
    has_data_where_asked,
    menu_read_places,
    series_at_places,
)
from dfo_apis.search.resolve.grounding.ground import _shape_with_taxonomy
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    merge_lists,
)
from dfo_apis.search.resolve.grounding.undirected import settle_undirected_axis
from dfo_apis.search.resolve.places.place_roles import (
    names_a_place,
    on_undirected_axis,
    without_open_axis_gaps,
)
from dfo_apis.search.resolve.readings.place_spans import provider_texts
from dfo_apis.search.resolve.readings.qualifier_readings import (
    match_query_readings,
)
from dfo_apis.search.resolve.records.envelope import _emit_step, now_ms
from dfo_apis.search.resolve.records.phase_timing import timed_step
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.resolve.records.sentence_events import _build_shape_event
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    carry,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import (
    LLMOutputRefused,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.tokens import word_tokens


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
    (`election.admissibility`): measure class, a declared role on every axis the question
    asks, every form it names, and every code it names on a slot the shape contains. Between
    the role and form rules the denominators the shapes divide by are read
    (`_read_denominators`), and the quantity read states the form and base the phrase
    names (`_read_stated_quantity`), so the form rule judges a form only the model reads. Every judged shape is recorded in `ResolveState.interpretations`.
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
    (`pipeline_phases._stating_idle_exclusions`), and no refusal names it.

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
    the first run's refusal and events. The second run reuses the first run's quantity
    read where its request is unchanged, and the part's usage counts each read once
    (`_read_stated_quantity`).
    """
    query_text = state.query_text
    # Only a part whose recall leads with a house default dataset's shape can run again
    # (`_house_picks`), and the phase leaves the recalled shapes as they are, so only such
    # a part keeps the state the first run starts from.
    saved = _saved(state) if _house_picks(state) else None
    held = _HeldEvents(state)
    quantity_reads: list[_QuantityRead] = []
    first = DegradedReads()
    try:
        with recording_degraded_reads(into=first):
            result = await _prune_and_rank(
                state, query_text=query_text, held=held, quantity_reads=quantity_reads
            )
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
            result = await _prune_and_rank(
                state, query_text=query_text, held=again, quantity_reads=quantity_reads
            )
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


async def _prune_and_rank(
    state: ResolveState,
    *,
    query_text: str | None,
    held: _HeldEvents | None,
    quantity_reads: list[_QuantityRead],
) -> RegionResult | None:
    """One run of `_phase_prune_and_rank` over `ResolveState.shapes_found`, `query_text`
    the raw query (`ResolveState.query_text`). `held` has the events of a first run,
    released once it seats a menu, and `quantity_reads` the quantity reads of the
    phase's runs (`_read_stated_quantity`)."""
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
    # The kinds of the denominators the shapes divide by class each one's form, and the
    # quantity read lists them by name to read the form and base the phrase states.
    with timed_step(state, "shape_denominators"):
        await _read_denominators(state, admissible)
    state.code_pinned = _pins_on_code(state, admissible)
    with timed_step(state, "shape_quantity"):
        malformed = (
            await _read_stated_quantity(state, admissible, reads=quantity_reads)
            if admissible
            else None
        )
    if malformed is not None:
        return malformed
    # The question's codes read in each vocabulary the pinned parts are judged in. A reading
    # refused on a pinned part keeps its vocabulary's matches, which settle it when it
    # stands in for a declined election (`_stand_in_declined`).
    pinned_part_read = _match_query_qualifiers(
        sources,
        qualifiers=state.qualifiers,
        vocabularies=(shape_vocabulary(i.shape) for i in judged if i.admissible),
    )
    state.pinned_part_matches = pinned_part_read.matches
    state.declared_names = tuple(declared_measures_named(state.variable))
    state.named_measures = _named_measure_nouns(state, state.declared_names)
    admissible = [i.shape for i in judged if i.admissible]
    own = own_member_verdicts(admissible, state.named_measures, state.denominator_reads)
    await read_held_families(
        [
            shape
            for shape in admissible
            if shape.held_family is not None and "contradicts" in own.get(shape.shape_id, ())
        ]
    )
    state.measure_verdicts = {
        shape.shape_id: rule_four_verdicts(
            shape, state.named_measures, state.denominator_reads, own.get(shape.shape_id)
        )
        for shape in admissible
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
    state.undirected = settle_undirected_axis(state, eligible_shapes)
    # A reading that could place that place only beside a place named with a direction
    # leaves, so the binder cannot elect one that merges the two (`on_undirected_axis`).
    eligible_shapes = on_undirected_axis(state, eligible_shapes)
    # From here to the seated menu the phase reads the readings it may offer apart from
    # the part (`_read_offer`), and writes them to it only once the menu seats one, so a
    # part that offers none contains nothing they read.
    with timed_step(state, "shape_rank"):
        offer, ranked_shapes = _read_offer(state, eligible_shapes, sources, reading_owned_phrases)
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


async def _refuse_without_a_menu(
    state: ResolveState, refused: list[Interpretation], pinned_part_read: _QueryQualifiers
) -> RegionResult | None:
    """End the phase of a part that does not offer any reading and has refused some. With a
    not-electable list the menu is empty and bind runs, so the model can name the nearest
    refused reading (`_refused_menu`). With none the part refuses here
    (`_refusal_before_bind`)."""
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

    The quantity read ran before admissibility (`_read_stated_quantity`), so the election
    never includes it, and the call's usage adds to the read's.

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
    series = series_at_places(state) if names_a_place(state) else None
    per_shape = _read_bind_menu(state, menu, series=series)
    candidate_menus = [_candidate_menus(state, shape) for shape in menu]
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
        query_text=state.query_text or state.role_query,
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
    refusal: LLMOutputRefused | None = None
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
            refusal = exc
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
        if breach is None and refusal is None:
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
        _log_bind_decision(state, None if refusal is not None else state.bind_decision)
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
        usage = refusal.usage if refusal is not None else _bind_usage
        return state.no_data("variable_not_resolved", llm_usage=sum_usage(state.var_usage, usage))
    if refusal is not None:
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
            "variable_not_resolved", llm_usage=sum_usage(state.var_usage, refusal.usage)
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
    labels = shape.value_labels or {}
    population = shape_population_arcs(shape)
    names = _member_names(shape)
    measure_axes = {axis.axis for axis in get_measure_index().axes}
    bindings: list[SlotBindingDraft] = []
    for slot in shape.slot_keys:
        prop = slot.property_dcid
        if prop is None or prop in measure_axes:
            continue
        held = [read_constraints(member).get(prop) for member in population.values()]
        values = dict.fromkeys(value for value in held if value)
        if len(values) == 1 and all(held):
            continue
        named = [
            value
            for value in values
            if label_named_in_text(label := humanize_ref(value, labels.get(value)), variable)
            and not label_negated_in_text(label, variable)
            and all(
                read_constraints(population[dcid]).get(prop) == value
                for dcid, words in names.items()
                if {fold_word(word.text) for word in word_tokens(label)} <= words
            )
        ]
        if len(named) == 1:
            bindings.append(
                SlotBindingDraft(
                    axis=slot.axis, property_dcid=prop, kind="value", value_dcids=named
                )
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
