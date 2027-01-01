"""Closest match: an answer that shows a measure other than the one the request named.

The departure is raised at any retrieval score, and a publisher code or dataset id in the words that
stands for the answer clears it. The same rule judges, at election, whether words name the measure a
shape draft states, and each reading a part answers with or offers. An answer the engine
substituted, because the elected measure had no data, states it without the test.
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
    """The departure for one reading, or None when it shows the measure asked for. No slot edit
    clears it, so its `binding_ref` is None.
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
    """Whether the words name the measure a shape draft states. A draft reads no served member, so a
    declared name that only some members support may yield `some`, which counts.
    """
    if not content_words(variable_text):
        return False
    return _names_measure(variable_text, evidence, tuple(bound_codes), named_verdicts=_DRAFTED)


def words_name_offered_reading(variable_text: str, spec: Spec) -> bool:
    """The same rule on a reading's shape. No member names are read, as on a shape draft."""
    evidence, bound_codes, _series = reading_inputs(spec, measure_noun=spec.resolved.shape.label)
    return words_name_elected_measure(
        variable_text, evidence=replace(evidence, member_names=()), bound_codes=bound_codes
    )


# The verdicts under which a named declared measure is the one shown.
_SHOWN: frozenset[Verdict] = frozenset({"holds", "base"})
_DRAFTED: frozenset[Verdict] = frozenset({"holds", "some", "base"})


def _names_measure(
    variable_text: str,
    evidence: ReadingEvidence,
    bound_codes: Sequence[str],
    *,
    named_verdicts: frozenset[Verdict],
) -> bool:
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
    """Hyphenated words stay whole, so "gender-related" does not match "climate-related"."""
    return frozenset(word for word in content_words(text) if word not in FUNCTION_WORDS)


def _evidence_words(text: str) -> frozenset[str]:
    """Hyphenated words count with their parts, so "climate" names "climate-specific". A "non-"
    compound yields no parts: "non-concessional" does not name "concessional".
    """
    return frozenset(
        part
        for word in content_words(text)
        for part in _word_and_parts(word)
        if part and part not in FUNCTION_WORDS
    )


def _word_and_parts(word: str) -> tuple[str, ...]:
    parts = word.split("-")
    if parts[0] == _NEGATING_PREFIX:
        return (word,)
    return (word, *parts)


def _shared_words(names: Iterable[str]) -> frozenset[str]:
    words = [_evidence_words(name) for name in names]
    return frozenset.intersection(*words) if words else frozenset()


def _names_bound_code(variable_text: str, bound_codes: Sequence[str]) -> bool:
    return any(holds_words(variable_text, name) for name in _also_called(bound_codes))


def _also_called(bound_codes: Iterable[str]) -> Iterator[str]:
    index = get_index()
    for dcid in bound_codes:
        if (row := index.code_by_dcid(dcid)) is not None:
            yield from row.also_called


def reading_inputs(
    spec: Spec, *, measure_noun: str
) -> tuple[ReadingEvidence, tuple[str, ...], tuple[str, ...]]:
    """The evidence, bound codes and exact publisher codes of `spec`, read only from what a Spec
    states, so a response rebuilt with its sentence facts gives the same.
    """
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
    evidence, bound_codes, series_codes = reading_inputs(spec, measure_noun=measure_noun)
    return closest_match_fact(
        variable_text=variable_text,
        evidence=evidence,
        bound_codes=bound_codes,
        series_codes=series_codes,
    )


def shows_measure_asked(spec: Spec, *, variable_text: str, measure_noun: str) -> bool:
    """Whether `spec` is the measure asked for, so an answer the binder was unsure of does not need
    a note.

    Stricter than `spec_closest_match_fact` for words naming no declared measure: "health aid" is
    ODA and "food aid" is not.
    """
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
    """A default's synonyms can be wider than the measure: "spending" is one for disbursements, and
    "health spending" is not aid.
    """
    for declaration in get_index().declarations.values():
        for default in declaration.defaults:
            if any(holds_words(noun, name) for name in bound_code_names((default.code,))):
                yield from default.when_named


def _country_words(spec: Spec, variable_text: str) -> frozenset[str]:
    """Only a whole adjective counts: "African" is not South Africa's."""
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
    if isinstance(binding, BindingValue):
        return [binding.value]
    if isinstance(binding, BindingSet):
        return list(binding.values)
    return []


def substituted_measure_fact(*, variable_text: str | None, measure_noun: str) -> DepartureFact:
    """`variable_text` is None on a door without request text, such as a resubmit."""
    return DepartureFact(
        code="closest_match", binding_ref=None, asked=variable_text, shown=measure_noun
    )


def substituted_readings_fact(
    *, variable_text: str, readings: Iterable[tuple[Spec, str]]
) -> DepartureFact | None:
    """The departure of candidates offered because the elected measure has no data, or None when a
    reading shows the measure asked.
    """
    if any(
        spec_closest_match_fact(spec, variable_text=variable_text, measure_noun=noun) is None
        for spec, noun in readings
    ):
        return None
    return DepartureFact(code="closest_match", binding_ref=None, asked=variable_text, readings=True)


def bound_code_names(bound_codes: Iterable[str]) -> Iterator[str]:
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
