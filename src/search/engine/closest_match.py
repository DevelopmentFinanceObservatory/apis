"""Closest match: an answer that shows a measure other than the one the request named.

`closest_match_fact` raises the departure at any retrieval score. A publisher code
the words have that stands for the answer (`SourceCode.exact`) clears it, and so does the
answer's dataset id (`spec_closest_match_fact`).

When the request's words for the variable name declared measures
(`qualifier_match.declared_measures_named`: a label, `also_called` entry or declared acronym,
whole, the longest declared name winning its words), it raises it when some name's verdict
(`measure_verdict.measure_verdicts`) is neither `holds` nor `base`. The verdict reads the
reading's five-tuple and, on each constraint property, the values its served members
declare (`reading_inputs`): a bound slot's values, which every member declares, and the
values on an axis the query left open, which every member declares when none is
undeclared. The verdict is `holds` when every member declares a related value ("gross
disbursements" answered with gross ODA disbursements). Members that split between the
measure and another, or of which some declare nothing, read `some`, and the fact is raised:
"GDP India" answered with GDP beside sector gross value added raises it. The name of the
`StatVar` it divides by names its base, so "GDP" answered with any share of GDP raises none.
Its noun or every `StatVar` name show a measure only where its values relate to no declared
measure, so "GDP" answered with GDP growth raises it.

When the words name no declared measure, it raises it unless a content word
(`dfo_apis.search.render.facts.words`) of them appears in the heading's measure noun, among the words
shared by all `StatVar` names, or in a name of a code the answer binds (its label, synonyms and
`DeclaredDefault.when_named`), or the words have a bound code's `CodeRow.also_called` name
whole ("aid" for ODA). A declared acronym whose expansion names no declared measure ("PPG")
adds the expansion's content words. A hyphenated word in the evidence (the noun, a member
or bound-code name, the elected label) counts with its parts beside it (`_evidence_words`),
so "climate" names "climate-specific"; the asked words are compared whole (`_asked_words`),
so "gender-related" names no "climate-related". "cost of living" answered
with healthcare expenditure per person raises it.

The same rule tells, at election, whether the words name the measure a text naming sources
alone elected (`words_name_elected_measure`), on what the shape draft states before any
member is read (`admissibility.draft_evidence`), where a declared name supported by only some members yields
`some`, and on each reading a part answers with or offers
(`words_name_offered_reading`).

An answer the engine substituted, because its elected measure had no data, raises it without
the test (`substituted_measure_fact`, `materialise_step.family_total_absent_departure`). A
candidates part whose readings stand in for such a measure states the plural one at
assembly unless one reading passes the test (`substituted_readings_fact`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace

from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import (
    Binding,
    BindingSet,
    BindingValue,
    GraphRef,
    SlotValue,
)
from dfo_apis.search.reading.matches.measure_verdict import (
    PropertyEvidence,
    ReadingEvidence,
    Verdict,
    measure_verdicts,
    reading_evidence,
)
from dfo_apis.search.reading.matches.qualifier_match import declared_measures_named, holds_words
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.facts.words import FUNCTION_WORDS, content_words
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.entry.country_adjectives import ADJECTIVES


def closest_match_fact(
    *,
    variable_text: str,
    evidence: ReadingEvidence,
    bound_codes: Iterable[str] = (),
    series_codes: Iterable[str] = (),
) -> DepartureFact | None:
    """The `closest_match` departure for one reading, or `None` when it shows the
    measure asked for.

    Args:
        variable_text: the request's words for the variable.
        evidence: what the reading states of its measure (`reading_inputs`), its `noun`
            the measure noun the heading shows.
        bound_codes: the code dcids the reading binds on its what and how slots
            (`reading_inputs`). Each adds its names
            (`bound_code_names`) and its `CodeRow.also_called` names.
        series_codes: the publisher codes that stand for the reading
            (`SourceCode.exact`), each a whole name of its measure.

    Returns:
        A fact with `asked` set to `variable_text` and `shown` to the evidence's noun. No
        slot edit clears it, so its `binding_ref` is `None`.
    """
    if not content_words(variable_text) or any(
        holds_words(variable_text, code) for code in series_codes
    ):
        return None
    if _names_measure(variable_text, evidence, tuple(bound_codes), named_verdicts=_SHOWN):
        return None
    return DepartureFact(
        code="closest_match", binding_ref=None, asked=variable_text, shown=evidence.noun or ""
    )


def words_name_elected_measure(
    variable_text: str, *, evidence: ReadingEvidence, bound_codes: Iterable[str] = ()
) -> bool:
    """Whether the request's words for the variable name the measure a shape draft states
    (`admissibility.draft_evidence`), by the rule `closest_match_fact` applies to an answer:
    every declared measure the words name yields `holds`, `some` or `base`, else a content word
    of them, or of a declared acronym's expansion, appears in the draft's label or a name
    of a code in `bound_codes`, or the words have a bound code's `also_called` name whole.
    A draft's evidence reads no served member, so a declared name supported by family-level evidence may yield
    `some`, and the draft names no members to share words. Words with no content word
    name no measure."""
    if not content_words(variable_text):
        return False
    return _names_measure(variable_text, evidence, tuple(bound_codes), named_verdicts=_DRAFTED)


def words_name_offered_reading(variable_text: str, spec: Spec) -> bool:
    """Whether the request's words for the variable name the measure of a reading a part
    answers with or offers, by `words_name_elected_measure` on the reading's shape: its
    five-tuple, its label as the noun, and the codes it binds on its what and how slots
    (`reading_inputs`). The rule reads no member names, as on a shape draft. A Spec's
    evidence differs from a draft's (`admissibility.draft_evidence`) in two ways: it includes
    no family summary values, only the values its served members declare, and no
    denominator pairs, only the denominator's name."""
    evidence, bound_codes, _series = reading_inputs(spec, measure_noun=spec.resolved.shape.label)
    return words_name_elected_measure(
        variable_text, evidence=replace(evidence, member_names=()), bound_codes=bound_codes
    )


# The verdicts under which a declared measure the words name is the one shown: on an answer
# (`closest_match_fact`), and on a shape draft, whose evidence reads no member's arcs
# (`words_name_elected_measure`).
_SHOWN: frozenset[Verdict] = frozenset({"holds", "base"})
_DRAFTED: frozenset[Verdict] = frozenset({"holds", "some", "base"})


def _names_measure(
    variable_text: str,
    evidence: ReadingEvidence,
    bound_codes: Sequence[str],
    *,
    named_verdicts: frozenset[Verdict],
) -> bool:
    """Whether `variable_text` names the measure `evidence` states: every declared measure
    it names reads a verdict in `named_verdicts`; else a content word of it, or of a declared
    acronym's expansion, appears in the evidence's noun, in every member name, or in
    a name of a code in `bound_codes`, or it has a bound code's
    `also_called` name whole."""
    named = declared_measures_named(variable_text)
    if named:
        return all(verdict in named_verdicts for verdict in measure_verdicts(named, evidence))
    index = get_index()
    asked = _asked_words(variable_text) | {
        word
        for acronym, expansion in index.variable_aliases.items()
        if holds_words(variable_text, acronym)
        for word in _asked_words(expansion)
    }
    return bool(
        any(
            asked & _evidence_words(name)
            for name in (evidence.noun or "", *bound_code_names(bound_codes))
        )
        or asked & _shared_words(evidence.member_names)
        or _names_bound_code(variable_text, bound_codes)
    )


_NEGATING_PREFIX = "non"


def _asked_words(text: str) -> frozenset[str]:
    """The content words of `text` (`dfo_apis.search.render.facts.words.content_words`), each hyphenated
    word whole: "gender-related" is one word, so it matches no "climate-related"."""
    return frozenset(word for word in content_words(text) if word not in FUNCTION_WORDS)


def _evidence_words(text: str) -> frozenset[str]:
    """The content words of `text` (`dfo_apis.search.render.facts.words.content_words`), each hyphenated
    word with its parts beside it, so "climate" in "climate finance" names "Total
    climate-specific financial support provided". A "non-" compound yields no parts:
    "non-concessional" names no "concessional"."""
    return frozenset(
        part
        for word in content_words(text)
        for part in _word_and_parts(word)
        if part and part not in FUNCTION_WORDS
    )


def _word_and_parts(word: str) -> tuple[str, ...]:
    """`word`, then its hyphen-separated parts unless it opens with `_NEGATING_PREFIX`."""
    parts = word.split("-")
    if parts[0] == _NEGATING_PREFIX:
        return (word,)
    return (word, *parts)


def _shared_words(names: Iterable[str]) -> frozenset[str]:
    """Evidence words shared by all `names` (`_evidence_words`). Empty if there are no names."""
    words = [_evidence_words(name) for name in names]
    return frozenset.intersection(*words) if words else frozenset()


def _names_bound_code(variable_text: str, bound_codes: Sequence[str]) -> bool:
    """Whether `variable_text` has an `also_called` name of a bound code whole."""
    return any(holds_words(variable_text, name) for name in _also_called(bound_codes))


def _also_called(bound_codes: Iterable[str]) -> Iterator[str]:
    """The `CodeRow.also_called` names of each code in `bound_codes`."""
    index = get_index()
    for dcid in bound_codes:
        if (row := index.code_by_dcid(dcid)) is not None:
            yield from row.also_called


def reading_inputs(
    spec: Spec, *, measure_noun: str
) -> tuple[ReadingEvidence, tuple[str, ...], tuple[str, ...]]:
    """The rule's inputs for the reading `spec` answers with, whose heading shows
    `measure_noun`, from what a Spec states whether assembly built it or a recorded response
    rebuilt it with its sentence facts: its evidence, its bound codes and its publisher codes.

    Its member names are the served members' labels (`ResolvedSpec.sentence_facts`). Its bound
    codes are the values bound on its what and how slots, in slot order: every constraint value
    a member asserts on a bound slot is one of them (`spec_build.build_stat_vars`). Its evidence
    (`measure_verdict.reading_evidence`, as `admissibility.draft_evidence` builds a shape's) is
    its shape's five-tuple and, on each constraint property, the values its served members
    declare and whether every one declares one (`measure_verdict.PropertyEvidence`): on a
    bound slot its bound values, which every member declares, and on an axis the query left
    open the values `ResolvedSpec.open_axis_facts` lists. Those are counts of the served
    members, so every member declares one where none is undeclared (`undeclared_count` 0); a
    Spec has no family summary values. Include the publisher codes marked
    `exact` in `ResolvedStatVars.source_codes`. A Spec states no denominator
    pairs (`ReadingEvidence.denominator_pairs` is `None`), only the denominator's name."""
    resolved = spec.resolved
    bound = [
        (slot.key.property.ref if slot.key.property is not None else None, value.ref.ref)
        for slot in resolved.slots
        if slot.key.axis in ("what", "how")
        for value in _bound_values(slot.binding)
        if value.ref is not None
    ]
    shape = resolved.shape
    denominator = shape.measurement_denominator
    properties: dict[str, PropertyEvidence] = {}
    declared = [
        *((prop, frozenset({code}), True) for prop, code in bound if prop is not None),
        *(
            (
                fact.property,
                frozenset(count.value.ref for count in fact.values),
                fact.undeclared_count == 0,
            )
            for fact in resolved.open_axis_facts or ()
            if fact.values
        ),
    ]
    for prop, values, every_member in declared:
        held = properties.get(prop)
        properties[prop] = PropertyEvidence(
            values=values | (held.values if held is not None else frozenset()),
            every_member=every_member or (held is not None and held.every_member),
        )
    evidence = reading_evidence(
        population_type=_ref(shape.population_type),
        measured_property=_ref(shape.measured_property),
        stat_type=_ref(shape.stat_type),
        measurement_qualifier=_ref(shape.measurement_qualifier),
        measurement_denominator=_ref(denominator),
        properties=properties,
        noun=measure_noun,
        member_names=[m.label for m in resolved.sentence_facts.members if m.label],
        denominator_name=denominator.label if denominator is not None else None,
    )
    bound_codes = tuple(dict.fromkeys(code for _property, code in bound))
    series_codes = tuple(code.code for code in resolved.stat_vars.source_codes if code.exact)
    return evidence, bound_codes, series_codes


def spec_closest_match_fact(
    spec: Spec, *, variable_text: str, measure_noun: str
) -> DepartureFact | None:
    """`closest_match_fact` for the reading `spec` answers with, on its `reading_inputs`."""
    evidence, bound_codes, series_codes = reading_inputs(spec, measure_noun=measure_noun)
    return closest_match_fact(
        variable_text=variable_text,
        evidence=evidence,
        bound_codes=bound_codes,
        series_codes=series_codes,
    )


def shows_measure_asked(spec: Spec, *, variable_text: str, measure_noun: str) -> bool:
    """Whether the reading `spec` answers with is the measure `variable_text` asks for, so an
    answer the binder was not sure of needs no note. The words have a publisher code that
    stands for the reading, or every declared measure they name yields `holds` or `base`. Words
    that name no declared measure show it when they are the words of `measure_noun`, or when
    they have a name of a bound code (`bound_code_names`, `CodeRow.also_called`) and every other
    word is in the noun, such a name, the words for a default the noun names
    (`_default_names`) or an adjective of a country the reading binds (`_country_words`):
    "health aid" and "German aid" are ODA, and "health workers" and "food aid" are not.
    `spec_closest_match_fact` asks less of words that name no declared measure: "exports"
    shares one with exports of electricity."""
    evidence, bound_codes, series_codes = reading_inputs(spec, measure_noun=measure_noun)
    if any(holds_words(variable_text, code) for code in series_codes):
        return True
    if named := declared_measures_named(variable_text):
        return all(verdict in _SHOWN for verdict in measure_verdicts(named, evidence))
    asked = _folded(_asked_words(variable_text))
    if asked == _folded(_asked_words(measure_noun)):
        return True
    names = [*bound_code_names(bound_codes), *_also_called(bound_codes)]
    shown = [measure_noun, *names, *_default_names(measure_noun)]
    return any(holds_words(variable_text, name) for name in names) and asked <= _country_words(
        spec, variable_text
    ).union(*(_folded(_evidence_words(name)) for name in shown))


def _default_names(noun: str) -> Iterator[str]:
    """The words that name each code system default `noun` names (`DeclaredDefault.when_named`):
    "aid" for "imputed multilateral ODA". The default's synonyms can be wider than the measure:
    "spending" is one for disbursements, and "health spending" is not aid."""
    for declaration in get_index().declarations.values():
        for default in declaration.defaults:
            if any(holds_words(noun, name) for name in bound_code_names((default.code,))):
                yield from default.when_named


def _country_words(spec: Spec, variable_text: str) -> frozenset[str]:
    """The words of `variable_text` that are an adjective or people form of a country `spec`
    binds: "German" for Germany. Only a whole form counts: "African" is not South Africa's."""
    return _folded(
        word
        for places in spec.definition.identity.entities.values()
        for place in places
        for form in ADJECTIVES.get(place.removeprefix("country/"), ())
        if holds_words(variable_text, form)
        for word in _evidence_words(form)
    )


def _folded(words: Iterable[str]) -> frozenset[str]:
    return frozenset(map(fold_word, words))


def _ref(ref: GraphRef | None) -> str | None:
    return ref.ref if ref is not None else None


def _bound_values(binding: Binding) -> list[SlotValue]:
    """A slot binding's values: one for a value, each for a set, none otherwise."""
    if isinstance(binding, BindingValue):
        return [binding.value]
    if isinstance(binding, BindingSet):
        return list(binding.values)
    return []


def substituted_measure_fact(*, variable_text: str | None, measure_noun: str) -> DepartureFact:
    """The `closest_match` departure of an answer on a measure other than the one elected,
    because the elected measure has no data: its measure sibling, or a member of a family
    whose total contains none. `measure_noun` is the measure noun the answer's heading shows,
    and `variable_text` the request's words for the measure, `None` on a door without request text (a resubmit). The engine made the substitution, so it does not need any lexical test."""
    return DepartureFact(
        code="closest_match", binding_ref=None, asked=variable_text, shown=measure_noun
    )


def substituted_readings_fact(
    *, variable_text: str, readings: Iterable[tuple[Spec, str]]
) -> DepartureFact | None:
    """The `closest_match` departure of a candidates answer offered because the elected
    measure has no data, or `None` when one of its readings shows the measure asked.

    Args:
        variable_text: the request's words for the variable.
        readings: each reading the part shows, with the measure noun its heading shows.
            A reading names the measure asked when `spec_closest_match_fact` finds the
            request's words among its names.

    Returns:
        A fact with `asked` set to `variable_text` and `readings` set, stating that the
        readings stand in for the measure asked.
    """
    if any(
        spec_closest_match_fact(spec, variable_text=variable_text, measure_noun=noun) is None
        for spec, noun in readings
    ):
        return None
    return DepartureFact(code="closest_match", binding_ref=None, asked=variable_text, readings=True)


def bound_code_names(bound_codes: Iterable[str]) -> Iterator[str]:
    """The names of each code in `bound_codes`: its code-index label and synonyms, then,
    when it is its code system's declared default, the words that name that default
    (`DeclaredDefault.when_named`). Skip codes absent from the index."""
    index = get_index()
    for dcid in bound_codes:
        row = index.code_by_dcid(dcid)
        if row is None:
            continue
        yield row.label
        yield from row.synonyms
        declaration = index.declarations.get(row.code_system)
        for default in declaration.defaults if declaration is not None else ():
            if default.code == row.dcid:
                yield from default.when_named
