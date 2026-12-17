from __future__ import annotations

import asyncio
import functools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import replace
from typing import NamedTuple

from dfo_apis.search.binding.bind import sole_option_properties
from dfo_apis.search.binding.binders.election import same_reading
from dfo_apis.search.families.series.facts import read_name
from dfo_apis.search.families.shape import (
    ShapeDraft,
    counts_persons,
    is_role_bearing,
    measures_count,
)
from dfo_apis.search.families.values.bound_values import (
    read_held_families,
    shape_for_part,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    part_datasets,
    shape_listed_rows,
    shape_part_datasets,
    shape_vocabulary,
)
from dfo_apis.search.families.values.measure_families import (
    index_carries_shape,
    shape_datasets,
    shape_family,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import Operation
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import AVAILABILITY_PROBE_FAILED
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.interpretation import Interpretation
from dfo_apis.search.reading.matches.qualifier_lookup import (
    QualifierSpan,
    all_normalized_text_ranges,
    ranges_overlap,
    slot_noun_named,
)
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, measure_values_named
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    COUNT_WORDS,
    FUNCTION_WORDS,
    PERSON_WORDS,
    RATIO_WORDS,
)
from dfo_apis.search.resolve.election.admissibility import (
    judge_measure_and_roles,
    pinned_code_records,
)
from dfo_apis.search.resolve.election.phase_intake import _UPSTREAM_FAILURES, _derive_pool
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _admit_qualifier_matches,
    _asked_breakdown_properties,
    _family_ref,
    _house_picks,
    _HousePolicyStep,
    _match_query_qualifiers,
    _part_sources,
    _Seat,
    _slot_properties,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _casefolded_words,
    _dataset_stated_words,
    _rank_key,
    logger,
)
from dfo_apis.search.resolve.election.rank_bind.seating import seat_menu
from dfo_apis.search.resolve.election.source_choice import scope_records, source_record
from dfo_apis.search.resolve.grounding.availability import read_menu_availability
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    BindingElsewhere,
    for_shape,
)
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.retrieval.clients.graph import (
    DetectedSV,
    default_families_of,
    family_reads,
    house_family_rows,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    carry,
    note_degraded_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import RoleSignatureError
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow, StatVarRow
from dfo_data_tools.indexes.code_index.tokens import singular, tokenize, word_tokens
from dfo_data_tools.indexes.code_index.views.members import ProvenanceScope, is_opt_in
from dfo_data_tools.indexes.unit_words.unit_class import denominator_noun
from dfo_data_tools.platform.telemetry.timings import PhaseTimings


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
    the elected data excluded (`pipeline_phases._excluded_from_the_place`). A refusal of the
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


# Pure in `label`. One resolve reads the same member names tens of thousands of times,
# and 16,384 entries contain the distinct labels of a resolve with room to spare.
@functools.lru_cache(maxsize=16_384)
def _label_words(label: str) -> frozenset[str]:
    """The words of `label`, folded as the code index folds words (`fold_word`), with the
    initials of each run of two or more of its content words (`_initialisms`), so "GDP" is
    among the words of "Nominal gross domestic product"."""
    return frozenset(fold_word(word.text) for word in word_tokens(label)) | _initialisms(label)


def _initialisms(name: str) -> frozenset[str]:
    """The casefolded initials of each run of two or more adjacent content words of `name`,
    less `FUNCTION_WORDS`: "gdp" and "dp" in "Gross Domestic Product", "oda" in "Official
    Development Assistance"."""
    initials = [
        word.text[0].casefold()
        for word in word_tokens(name)
        if word.text.casefold() not in FUNCTION_WORDS and word.text[0].isalpha()
    ]
    return frozenset(
        "".join(initials[first:last])
        for first in range(len(initials))
        for last in range(first + 2, len(initials) + 1)
    )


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
    if derived is None:
        # The part answers without the house rule's dataset it could not derive, so no
        # cache stores the answer (`note_degraded_read`), as when a read is lost.
        note_degraded_read("house dataset derivation")
        return [], lost
    return derived, lost


async def _derive_held_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> list[ShapeDraft] | None:
    """The shapes of `_derived_house_shapes`, without its record; None when the derivation
    fails."""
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
        return None
    index = get_index()
    families = {id(family) for row in rows if (family := index.family_by_dcid.get(row.dcid))}
    derived = [shape for shape in shapes if id(shape_family(shape)) in families]
    await read_held_families(derived)
    return derived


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
