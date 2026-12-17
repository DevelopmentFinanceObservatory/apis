from __future__ import annotations

import functools
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from dfo_apis.search.binding.bind import rank_elected, slot_name
from dfo_apis.search.binding.binders.base import PolicyContractError
from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyPool
from dfo_apis.search.families.series.facts import read_constraints, read_name
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.bound_values import shape_population_arcs
from dfo_apis.search.families.values.measure_election import (
    applies_one_of,
    applies_value,
    bound_values_from_bindings,
    other_families_properties,
    shape_vocabulary,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import Operation
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import (
    BREAKDOWN_FILLER_NOUNS,
    all_normalized_text_ranges,
    names_plain_name,
    normalize,
    ranges_overlap,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    breakdown_spans,
    holds_words,
    match_unsupported_qualifier_phrases,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_text import names_flow_parties
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _asked_breakdown_words,
    _breakdown_property,
    _has_word,
    _property_name_words,
    _slot_properties,
)
from dfo_apis.search.resolve.election.rank_bind.house_shapes import (
    _holds_word,
    _measure_reader,
    _series_words,
    _shape_measure_words,
    _unread_qualifier_runs,
    operation_slot_phrases,
)
from dfo_apis.search.resolve.election.rank_bind.menus import (
    _chosen_spans,
    _CoverageReading,
    _free_readers,
    _member_measure_words,
    _occurrences,
    _run_measure_values,
    _uncarried_measure_words,
    _uncovered_record,
    _unnamed_bound_code_words,
    _unread_runs,
    _unsupported_records,
    value_requirements,
)
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import (
    _chosen_ranges,
    _Combination,
    _combine_matches,
    _names_answering_dataset,
    _names_carried_per_head_rate,
    _qualifier_disposition,
    _RangeReader,
    _unavailable_qualifiers,
    _withheld_qualifiers,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _casefolded_words,
    _dataset_stated_words,
    _only_code,
)
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    Requirement,
    ValueRule,
    for_shape,
)
from dfo_apis.search.resolve.readings.place_spans import place_spans
from dfo_apis.search.resolve.readings.value_labels import value_names
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import tokenize, word_tokens
from dfo_data_tools.indexes.code_index.views.labels import without_property_suffix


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
    (`qualifier_lookup.CONNECTIVES`) between two code spans is read. A run of unread words
    is adjacent words with no separator between them (`_unread_runs`). Its neighbours lie
    in a code span when the token beside it on either side does, or is a union connective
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
    which counts as stated, and ``"unread"`` when it rates it below, else ``"unread"``."""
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
    ranges: list[_RangeReader] = [
        free.reading,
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
                if requirement.term.start is not None and requirement.term.end is not None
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
    measure_words = _member_measure_words(state)
    reading = _unread_runs(
        variable,
        tokens,
        code_spans,
        ranges,
        [
            ("bound_code", applied),
            free.conversational,
            ("measure", _measure_reader(measure_words or frozenset())),
            free.count,
            free.role,
        ],
    )
    verdicts = dict(reading.verdicts)
    ratings = state.stated_word_ratings
    bar = settings().stated_word_bar
    measure_values = _uncarried_measure_words(state, tokens)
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
        # A word beside no code naming a measure value the answer does not include is unread
        # whatever the binder would rate it. Any other is unread only on the binder's
        # rating, on a shape with a named member. Each stretch of unread words is one
        # record.
        unread: list[tuple[int, int]] = []
        for position in range(run.first, run.last + 1):
            if position not in measure_values:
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
            records.append(
                _uncovered_record(
                    variable[start:end],
                    start,
                    end,
                    (),
                    _run_measure_values(measure_values, first, last),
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


def names_value(phrase: str, *, prop: str, value: str, label: str | None) -> bool:
    """Whether `phrase` names `value` on `prop`: one of the value's names
    (`value_labels.value_names`) has the phrase's words (`holds_words`). "bilateral"
    names DAC1 "bilateral ODA", and "concessional" names no "official non-concessional
    flow"."""
    return any(holds_words(name, phrase) for name in value_names(prop, value, label))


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


def _code_ref(dcid: str, index: CodeIndex) -> GraphRef:
    """The `GraphRef` of the code `dcid`, under its index label."""
    row = index.code_by_dcid(dcid)
    return GraphRef(ref=dcid, label=row.label if row is not None else dcid)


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
                [(row.code_system, row.dcid) for row in code_rows], bound_values, index
            )
            resolved.append(
                ResolvedQualifier(
                    text=span.matched_text, named=named, slot=slot, disposition=disposition
                )
            )
            already_recorded.add(normalized_phrase)

    slot_nouns = [
        index.declarations[prop].plain_name for prop in declared if prop in index.declarations
    ]
    for phrase in state.bind_result.unplaced:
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

    def content_words(text: str) -> frozenset[str]:
        return frozenset(
            folded
            for token in word_tokens(text)
            if (folded := token.text.casefold()) not in FUNCTION_WORDS
            and folded not in BREAKDOWN_FILLER_NOUNS
        )

    return content_words(slot_name(slot)), frozenset().union(*map(content_words, labels))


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


def _elected_index(state: ResolveState) -> int:
    """The menu index of the elected reading: the first shape the bind menu states as the
    reading the model chose, in the rank that orders the menu (`bind.rank_elected`), and
    the model's choice where the menu tells every higher-ranked shape apart from it.
    The rank reads only the shapes the house policies left standing in their pool
    (`BindResult.policy_choice`), so it breaks a tie among the survivors and leaves
    a policy's move in place. The model's bindings and nominations stand as drafted: the
    bindings read the elected shape unchanged, and a nominated shape that is elected here
    is no alternative to itself (`alternate_plans._plan_status`). A reading the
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
