"""The rules of the pass that reads a refused part by meaning.

`pipeline._read_by_meaning` looks the words of a part no other pass answered up in the measure
list (`dfo_apis.search.retrieval.measure_list.match`) and resolves the part on each measure they
match. The rules here say which parts it looks up (`lookup_skip`) and with what words
(`lookup_phrase`), which matches mean the opposite of the words (`differs_in_negation`), what text
the part is read again on (`match_text`), which answers do not stand (`unfit_answer`), what the
others state of a measure with no total (`stating_no_total`), and how they become one
(`merged_readings`, `read_as_fact`) that names what it shows (`_name_with_cuts`).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import Final

from dfo_apis.search.families.shape import is_role_bearing
from dfo_apis.search.families.values.bound_values import shape_population_arcs
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    ELECTED_SHAPE_NO_DATA,
    FAMILY_TOTAL_ABSENT,
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_NO_DISPATCHABLE_FACET,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_NOTHING_TO_PROBE,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_SCOPE_PARTIAL,
    OBSERVATIONS_SERIES_TRUNCATED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.matches.qualifier_match import holds_words
from dfo_apis.search.reading.words.function_words import NEGATION_CUE, NEGATORS
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.facts.pins import identity_pinned_properties
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.render.phrases.how import how_values, shared_constraint_values
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.render.phrases.what import lower_first_word
from dfo_apis.search.retrieval.materialise.results import FamilyTotalAbsent
from dfo_apis.search.retrieval.measure_list.match import MeasureMatch
from search.engine.closest_match import bound_code_names
from search.engine.region.materialise_step import family_total_absent_departure
from search.engine.region.phase_election import UNJUDGED_WORDS_READS
from search.engine.region.phase_rank_bind import _selected_members
from search.engine.region.place_spans import place_spans
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState

# The refusals that say the part's measure words found nothing that answers them.
_MEASURE_REFUSALS: Final = frozenset(
    {"variable_not_resolved", "qualifier_not_bound", "denominator_not_available"}
)

# A preview's warnings, which a candidates part has no preview to attach to.
_PREVIEW_WARNINGS: Final = frozenset(
    {
        OBSERVATIONS_BULK_FETCH_FAILED,
        OBSERVATIONS_CLIENTS_UNAVAILABLE,
        OBSERVATIONS_NO_DISPATCHABLE_FACET,
        OBSERVATIONS_NO_MATCHING_SOURCE,
        OBSERVATIONS_NO_POINTS,
        OBSERVATIONS_NOTHING_TO_PROBE,
        OBSERVATIONS_PROBE_FAILED,
        OBSERVATIONS_SCOPE_PARTIAL,
        OBSERVATIONS_SERIES_TRUNCATED,
        OBSERVATIONS_TIMED_OUT,
    }
)

# Words that say a thing is absent. Unlike "excluding", they turn a measure into its
# opposite wherever they stand in its name.
_ABSENCE: Final = re.compile(
    rf"\b(?:{'|'.join(NEGATORS)}|without|lack|lacks|lacking|cannot|unable|\w+n['\u2019]t)\b",
    re.IGNORECASE,
)
# Words negated by their own form: "unemployed", "illiterate", "nonresident",
# "out-of-school", "jobless". Words such as "under", "until", "unit" and "wireless" only look
# like them.
_NEGATED_FORM: Final = re.compile(
    r"\b(?:un(?!der|til|less|to\b|i(?![mn]))\w{3,}|non\w{3,}|illitera\w*"
    r"|out[\s-]of[\s-](?:school|education|training|work|employment)"
    r"|(?!un|wire|regard|nonethe|neverthe)\w{3,}less(?:ness)?)\b",
    re.IGNORECASE,
)
# A separate "non" and the word after it. In a measure's name it names a class ("Non
# Tertiary"), so there it counts when the request has that word.
_NON_WORD: Final = re.compile(r"\bnon[\s-]+(\w+)", re.IGNORECASE)
# A prefix that negates only some of the words it starts ("inactive" and "income"), so it
# counts when the other text has the word it negates.
_NEGATED_WORD: Final = re.compile(r"\b(?:il|ir|in|im)(\w{4,})", re.IGNORECASE)
_NEGATED_WORD_ALIKE: Final = frozenset({"inflow", "inflows", "inpatient", "inpatients"})
# Letters two words start with to count as one stem: "active" and "activity".
_STEM_LETTERS: Final = 5


def lookup_skip(result: RegionResult, first: ResolveState) -> str | None:
    """Why the part is not looked up after the other passes' `result`, or `None` when it is.

    Only a refusal about the measure words leaves something to look up. Entity checks refuse
    before any of those reasons, so every place of such a part resolved. A part that names a
    publisher code answers from that code alone, and one whose words name sources alone
    (`ResolveState.sources_alone`), or places alone, has no measure words."""
    if result.status != "no_data":
        return "answered"
    if result.no_data_reason not in _MEASURE_REFUSALS:
        return f"reason:{result.no_data_reason}"
    if first.source_code is not None:
        return "source_code"
    if first.sources_alone:
        return "sources_alone"
    if not lookup_phrase(first):
        return "places_alone"
    return None


def lookup_phrase(first: ResolveState) -> str:
    """The part's measure words without the names of its places. The words of its sources are
    out of the variable text already (`ResolveState.measure_words`), and its dates are read
    into `ResolveState.date_request`."""
    kept, end = [], 0
    for span in sorted(place_spans(first.variable, first.entity_texts)):
        kept.append(first.variable[end : span.start])
        end = max(end, span.end)
    kept.append(first.variable[end:])
    return " ".join(" ".join(kept).split())


def place_dcids(first: ResolveState) -> tuple[str, ...]:
    """The dcids of the places the part names: each set's node, or its members when it has
    none."""
    named = (dcid for place in first.place_sets.values() for dcid in place.dcids("default"))
    return tuple(dict.fromkeys(named))


def differs_in_negation(asked: str, name: str) -> bool:
    """Whether only one of the request's words `asked` and the measure `name` is negated, so
    the measure counts the opposite: "people without electricity" and "Access to
    electricity", or "people with jobs" and "Unemployment, total".

    A text is negated by a word of absence, by a word negated in its own form
    (`_NEGATED_FORM`) and by a negating prefix on a word of the other text. A separate "non"
    negates `asked`, and `name` only on a word of `asked`: "Post Secondary Non Tertiary"
    names a class, and is the opposite of "tertiary" alone. An excluding word
    in `asked` negates it too, and a name that excludes answers it. In `name` alone it does
    not: "Total reserves excluding gold" narrows the measure, which the reply's name shows.
    Hardship ("insecurity", "deprived") and antonyms ("mortality") are not read."""
    excludes = NEGATION_CUE.search(name) is not None
    if _negates(asked, name) or NEGATION_CUE.search(asked) is not None:
        return not (_negates(name, asked) or excludes)
    return _negates(name, asked)


def _negates(text: str, other: str) -> bool:
    """Whether `text` says something is absent, or negates a word of `other`."""
    if _ABSENCE.search(text) or any(
        not form.group().isupper() for form in _NEGATED_FORM.finditer(text)
    ):
        return True
    words = re.findall(r"\w+", other.casefold())
    negated = [match.group(1) for match in _NON_WORD.finditer(text)]
    negated += [
        match.group(1)
        for match in _NEGATED_WORD.finditer(text)
        if match.group().casefold() not in _NEGATED_WORD_ALIKE
    ]
    return any(_one_stem(part.casefold(), word) for part in negated for word in words)


def _one_stem(left: str, right: str) -> bool:
    return left == right or (
        min(len(left), len(right)) >= _STEM_LETTERS
        and left[:_STEM_LETTERS] == right[:_STEM_LETTERS]
    )


def match_text(match: MeasureMatch) -> str:
    """The text the part is read again on: the measure's name, then the request's words that
    narrow it, which the engine binds or refuses on."""
    return " ".join((match.name, *match.qualifiers))


def refused_variables(result: RegionResult, first: ResolveState) -> tuple[frozenset[str], ...]:
    """The variables each earlier reading elected and refused: those of the refusal `result`,
    of the measure it flags, and of our own pass `first`, whose refusal another may replace.
    When `first` refused before it elected a shape, they are the variables of each shape
    refused on the form or a code the request names (`Interpretation.pinned_failure`)."""
    elected = [ref.ref for ref in result.elected_stat_vars or ()]
    flagged = [sv.ref.ref for spec in result.flagged_match or () for sv in spec.resolved.members]
    ours = (
        [_selected_members(first.shape_draft, first.bindings)]
        if first.shape_draft is not None
        else [
            shape_population_arcs(interpretation.shape)
            for interpretation in first.interpretations.interpretations
            if interpretation.pinned_failure is not None
        ]
    )
    return tuple(frozenset(found) for found in (elected, flagged, *ours) if found)


def unfit_answer(
    region: RegionResult,
    state: ResolveState,
    match: MeasureMatch,
    *,
    refused: Sequence[frozenset[str]],
    reads: Collection[str],
) -> str | None:
    """Why `region`, the part resolved on `match` in `state`, does not answer it, or `None`
    when it does.

    The reply states the measure by the match's name, so an answer stands only when it shows
    that measure: not on a pick its binder rated "none of the shapes" above, nor on another
    measure shown in its place, nor with a variable outside the match's. It applies every
    word of the text it was read on (`match_text`). In log mode, where coverage refuses
    nothing, the words it would have refused on (`ResolveState.would_refuse`) count as left
    out. `refused` are the variables earlier readings refused (`refused_variables`): the
    measure's name does not make them answer the request. `reads` are the degraded reads of
    the pass: a word its binder left unjudged (`UNJUDGED_WORDS_READS`) reads as stated, so a
    match with qualifiers does not stand on it.

    A series with no total states the breakdown shown in its place as a departure
    (`FAMILY_TOTAL_ABSENT`), and still shows the measure."""
    if region.status not in ("definite", "candidates"):
        return f"{region.status}/{region.no_data_reason}"
    if state.bind_decision is not None and state.bind_decision.none_first:
        return "doubted"
    facts = (*region.departure_facts.values(), *region.inferred_facts)
    codes = {warning.code for warning in region.warnings}
    substituted = any(fact.code == "closest_match" for fact in facts)
    if ELECTED_SHAPE_NO_DATA in codes or (substituted and FAMILY_TOTAL_ABSENT not in codes):
        return "other_measure"
    served = [{member.ref.ref for member in spec.resolved.members} for spec in region.specs]
    if not all(answer <= set(match.dcids) for answer in served):
        return "other_variables"
    if any(answer <= known or answer >= known for answer in served for known in refused):
        return "refused_before"
    if match.qualifiers and not UNJUDGED_WORDS_READS.isdisjoint(reads):
        return "unjudged"
    text = match_text(match)
    left_out = [fact.asked for fact in facts if fact.code == "measure_not_applied"]
    left_out += [term.text for term in state.would_refuse]
    if any(words and holds_words(text, words) for words in left_out):
        return "not_applied"
    return None


def stating_no_total(region: RegionResult, state: ResolveState) -> RegionResult:
    """`region`, an answer on a match resolved in `state`, with the `family_total_absent`
    warning on each Spec that shows the measure by groups and does not state it.

    A match holds every variable of its measure, so an answer of several that differ on a
    slot it binds to no value has no total. The engine's own rule
    (`materialise_step.lone_breakdown_absent`) states that only for a family whose members it
    could confirm, and not for readings that break down by different slots. The members of a
    flow between two parties add up, so an answer of them states nothing."""
    if is_role_bearing(state.shape_draft):
        return region
    stated = {warning.spec_id for warning in region.warnings if warning.code == FAMILY_TOTAL_ABSENT}
    added = [
        _no_total_warning(spec, breakdown, asked=state.variable)
        for spec in region.specs
        if spec.spec_id not in stated and (breakdown := _breakdown_shown(spec))
    ]
    return replace(region, warnings=(*region.warnings, *added)) if added else region


def _breakdown_shown(spec: Spec) -> tuple[str, ...]:
    """The labels of the slots `spec` binds to no value and its several variables differ on."""
    members = spec.resolved.members
    if len(members) < 2:
        return ()
    asserted = {prop for member in members for prop in member.constraint_properties or ()}
    return tuple(
        slot.key.label
        for slot in spec.resolved.slots
        if slot.binding.kind == "unbound"
        and slot.key.property is not None
        and slot.key.property.ref in asserted
    )


def _no_total_warning(spec: Spec, breakdown: tuple[str, ...], *, asked: str) -> Warning:
    first = spec.resolved.members[0].ref
    warning, _departure = family_total_absent_departure(
        FamilyTotalAbsent(total=None, shown=first.ref, places=(), breakdown=breakdown),
        spec=spec,
        variable_text=asked,
        label_of=lambda _dcids: [first.label or first.ref],
    )
    return warning


def read_as_fact(asked: str, names: Sequence[str]) -> DepartureFact:
    """The `closest_match` fact of an answer read by meaning: `asked`, the request's words,
    and `names`, the name of each measure shown for them. Several stand as readings to choose
    between, and a name two of them share is stated once."""
    return DepartureFact(
        code="closest_match",
        binding_ref=None,
        asked=asked,
        shown=join_labels(list(dict.fromkeys(names))),
        readings=len(names) > 1,
    )


def _name_with_cuts(name: str, spec: Spec, *, asked: str) -> str:
    """`name`, the name of the measure `spec` shows, with each cut every variable of `spec`
    is of that neither `name` nor `asked` states: "Literacy rate (15 to 24 years old)".

    The cuts and their words are the heading's (`how_values`), whether it states them
    beside its noun or within it. What a declared noun or the dataset settles is part of
    the measure, so it is no cut."""
    resolved = spec.resolved
    noun = heading_for(spec).heading.noun
    settled = noun.consumed_axes | identity_pinned_properties(spec.definition.identity)
    facts = [
        fact
        for fact in resolved.open_axis_facts or ()
        if not noun.stated and fact.undeclared_count == 0
    ]
    shared = shared_constraint_values(resolved.slots, facts)
    before, after = how_values(resolved.slots, graph_name=None, open_axis_facts=facts)
    cuts = [
        lower_first_word(value.text)
        for value in (*before, *after)
        if value.text
        and value.property in shared
        and value.property not in settled
        and not any(
            holds_words(text, words)
            for text in (name, asked)
            for words in (value.text, *bound_code_names([shared[value.property]]))
        )
    ]
    return f"{name} ({', '.join(cuts)})" if cuts else name


def _names_shown(match: MeasureMatch, specs: Sequence[Spec], *, asked: str) -> list[str]:
    """What `specs`, the readings of `match`, show (`_name_with_cuts`), each name once."""
    return list(dict.fromkeys(_name_with_cuts(match.name, spec, asked=asked) for spec in specs))


def merged_readings(
    standing: Sequence[tuple[MeasureMatch, RegionResult]], *, asked: str, max_candidates: int
) -> tuple[RegionResult, tuple[str, ...]]:
    """The definite or candidates answers `standing` as one result, and the name of each
    measure it shows, with the cuts the request's words `asked` do not state. The result is
    the first answer when they hold one Spec between them, else a candidates result of the
    first `max_candidates` Specs, in match order, one per `spec_id`.

    A warning every answer shown raises speaks for the part, and so does one a candidates
    answer raises for no Spec. Any other is stamped with the Spec of the definite answer that
    raised it. A candidates part shows no observations, so previews and their warnings are
    left out."""
    if len(standing) == 1:
        ((match, only),) = standing
        return only, tuple(_names_shown(match, only.specs, asked=asked))
    specs: dict[str, Spec] = {}
    roles: dict[str, tuple[str, ...]] = {}
    answers: list[RegionResult] = []
    names: list[str] = []
    truncated = any(answer.candidate_budget_truncated for _match, answer in standing)
    for match, answer in standing:
        declared = answer.candidate_answered_roles or (answer.answered_roles or (),)
        added: list[Spec] = []
        for spec, answered in zip(answer.specs, declared, strict=True):
            if spec.spec_id in specs:
                continue
            if len(specs) == max_candidates:
                truncated = True
                break
            specs[spec.spec_id] = _without_observations(spec)
            roles[spec.spec_id] = answered
            added.append(spec)
        if added:
            answers.append(answer)
            names.extend(_names_shown(match, added, asked=asked))
    first = answers[0]
    if len(specs) == 1:
        return first, tuple(names)
    shared = [
        warning
        for warning in first.warnings
        if warning.code not in _PREVIEW_WARNINGS
        and all(warning in answer.warnings for answer in answers)
    ]
    warnings: list[Warning] = []
    for warning in (*shared, *(w for a in answers for w in _own_warnings(a, shared=shared))):
        if warning not in warnings and (warning.spec_id is None or warning.spec_id in specs):
            warnings.append(warning)
    merged = RegionResult(
        variable_text=first.variable_text,
        status="candidates",
        specs=tuple(specs.values()),
        no_data_reason=None,
        warnings=tuple(warnings),
        timing_by_step={},
        earliest_index=first.earliest_index,
        departure_facts={key: fact for a in answers for key, fact in a.departure_facts.items()},
        candidate_budget_truncated=truncated,
        answered_roles=next(iter(roles.values())),
        candidate_answered_roles=tuple(roles.values()),
        admitted_qualifier_phrases=frozenset.intersection(
            *(a.admitted_qualifier_phrases for a in answers)
        ),
        met_exclusions=frozenset.intersection(*(a.met_exclusions for a in answers)),
        every_member_axes=frozenset(axis for a in answers for axis in a.every_member_axes),
        listed_axes=first.listed_axes,
        entity_words={
            name: words for a in answers for name, words in (a.entity_words or {}).items()
        },
        entity_readings={
            label: reading for a in answers for label, reading in a.entity_readings.items()
        },
        entity_refs={text: refs for a in answers for text, refs in a.entity_refs.items()},
        whole_named=first.whole_named,
        unpublished_whole_facts={
            spec_id: facts for a in answers for spec_id, facts in a.unpublished_whole_facts.items()
        },
    )
    return merged, tuple(names)


def _without_observations(spec: Spec) -> Spec:
    if spec.resolved.observations is None:
        return spec
    resolved = spec.resolved.model_copy(update={"observations": None})
    return spec.model_copy(update={"resolved": resolved})


def _own_warnings(answer: RegionResult, *, shared: Sequence[Warning]) -> list[Warning]:
    """The warnings of `answer` outside `shared` and its preview's, a definite answer's each
    under its Spec."""
    own = [w for w in answer.warnings if w not in shared and w.code not in _PREVIEW_WARNINGS]
    if answer.status != "definite":
        return own
    spec_id = answer.spec.spec_id
    return [w if w.spec_id else w.model_copy(update={"spec_id": spec_id}) for w in own]
