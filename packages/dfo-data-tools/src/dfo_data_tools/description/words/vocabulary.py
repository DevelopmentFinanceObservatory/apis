"""The words a description is worded from, and the revision that names them.

A missing word reads as `None`, never an empty string, so the composer can mark a gap. Building
reads no graph or store. The revision hashes the inputs; no snapshot is kept.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import cache
from types import MappingProxyType
from typing import Final

from dfo_data_tools.description.records.stored import DEFINITION_MAX_LENGTH, clipped
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, label_for_pairs
from dfo_data_tools.indexes.code_index.views.labels import (
    HOW_CONNECTIVES,
    ROLE_CLASS_PROPERTIES,
    bound_code_label,
    compose_measure_label,
    held_codes,
)
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from dfo_data_tools.indexes.unit_words.unit_class import (
    classify_unit,
    denominator_noun,
    is_per_head_denominator,
)
from dfo_data_tools.platform.vocabulary.roles import (
    GENERIC_ROLE_WORDING,
    ROLE_WORDING,
    FlowFamily,
    RoleWording,
)

COMPOSER_VERSION: Final = "14"
"""Raise when the composer phrases the same words differently. It moves every `voc_` revision."""

_PUBLISHERS_FILE: Final = "publishers.json"

MEASUREMENT_DENOMINATOR: Final = "measurementDenominator"


@dataclass(frozen=True, slots=True)
class SourceDocumentFacts:
    """What a source's document says today. Each field is `None` when the document gives none."""

    publisher: str | None = None
    last_downloaded: str | None = None
    next_release: str | None = None


@dataclass(frozen=True, slots=True)
class MeasureWords:
    """A definition's measure label, the constraint properties it states, and its authored
    definition.

    For a measure divided by one party's total, `amount` and `over` split the label so that a title
    can put the parties between.
    """

    label: str
    stated: frozenset[str]
    definition: str | None
    amount: str | None = None
    over: str | None = None


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """One immutable snapshot of the words a description is worded from."""

    revision: str
    index: CodeIndex
    measure_index: MeasureIndex
    labels: Mapping[str, str]
    definitions: Mapping[str, str]
    role_wording: Mapping[FlowFamily, RoleWording]
    publishers: Mapping[str, str]
    sources: Mapping[str, SourceDocumentFacts]

    def label(self, dcid: str) -> str | None:
        if (row := self.index.code_by_dcid(dcid)) is not None:
            return _word(row.label)
        for value in self.measure_index.values:
            if value.dcid == dcid:
                return _word(value.label)
        return self.labels.get(dcid)

    def definition(self, dcid: str) -> str | None:
        """The index's definition of `dcid`, else the caller's."""
        if (row := self.index.code_by_dcid(dcid)) is not None and (
            text := _definition(row.definition)
        ) is not None:
            return text
        for value in self.measure_index.values:
            if value.dcid == dcid and (text := _definition(value.definition)) is not None:
                return text
        return self.definitions.get(dcid)

    def axis_name(self, prop: str) -> str | None:
        if (declaration := self.index.declarations.get(prop)) is not None:
            return _word(declaration.plain_name)
        for axis in self.measure_index.axes:
            if axis.axis == prop:
                return _word(axis.label)
        return None

    def measure(
        self,
        *,
        shape: Mapping[str, str],
        constraints: Mapping[str, str],
        base_owner: str | None = None,
    ) -> MeasureWords | None:
        """The measure a definition names, `None` when no authored label covers it.

        `base_owner` is the noun of the party whose total a ratio divides by, `None` where unknown.
        A partition label, keyed as Search keys a partition, comes first, then a measure noun.
        """
        pairs = [
            (axis.axis, (shape if axis.kind == "shape" else constraints).get(axis.axis))
            for axis in self.measure_index.axes
        ]
        codes = held_codes(self.index, {prop: [value] for prop, value in constraints.items()})
        if (
            match := label_for_pairs(pairs, self.measure_index.partition_labels, held_codes=codes)
        ) is not None:
            match = bound_code_label(
                match, {prop: (value,) for prop, value in constraints.items()}, index=self.index
            )
            return _divided(
                MeasureWords(
                    label=compose_measure_label(match, self.measure_index.values),
                    definition=_definition(match.definition),
                    stated=frozenset(
                        axis.axis
                        for axis in self.measure_index.axes
                        if axis.kind == "constraint" and axis.axis in constraints
                    )
                    | {
                        prop for prop, value in match.named_values if constraints.get(prop) == value
                    },
                ),
                shape=shape,
                divides=True,
                base=self._base(shape),
                owner=base_owner,
            )
        noun = label_for_pairs([*shape.items(), *constraints.items()], self.measure_index.nouns)
        if noun is None:
            return None
        return _divided(
            MeasureWords(
                label=noun.label,
                definition=_definition(noun.definition),
                stated=frozenset(
                    prop
                    for prop, value in constraints.items()
                    if (prop, value) not in noun.uncovered
                ),
            ),
            shape=shape,
            divides=(MEASUREMENT_DENOMINATOR, shape.get(MEASUREMENT_DENOMINATOR)) in noun.uncovered,
            base=self._base(shape),
            owner=base_owner,
        )

    def _base(self, shape: Mapping[str, str]) -> str | None:
        """The noun of what `shape` divides by, else its label or id, so no ratio reads as its
        numerator.
        """
        denominator = shape.get(MEASUREMENT_DENOMINATOR)
        if denominator is None:
            return None
        if (noun := denominator_noun(denominator)) is not None:
            return noun
        label = self.label(denominator)
        return denominator if label is None else f"{label[:1].lower()}{label[1:]}"

    def unit_noun(self, unit: str) -> str | None:
        currency = classify_unit(unit=unit, denominator=None, currency_units={}).currency
        return CURRENCY_NOUNS.get(currency) if currency is not None else None

    def roles(self, family: FlowFamily | None) -> RoleWording:
        return self.role_wording[family] if family is not None else GENERIC_ROLE_WORDING

    def publisher(self, source: str) -> str | None:
        facts = self.sources.get(source)
        if facts is None or facts.publisher is None:
            return None
        return self.publishers.get(facts.publisher)


def named_source(source: str, *names: str | None) -> str | None:
    """The first of `names` that names `source`, else `None`.

    A name equal to the dcid names nothing, since imports and mints store the dcid for a missing
    name.
    """
    bare = source.removeprefix("dcid:")
    return next((name for name in names if name and name.removeprefix("dcid:") != bare), None)


def vocabulary_revision(
    *, index_stamp: str, graph_generation: str | None, catalogue_build: str | None
) -> str:
    """The `voc_` revision of the inputs that decide the words.

    It also covers the packaged word tables and `COMPOSER_VERSION`.
    """
    canonical = json.dumps(
        [index_stamp, graph_generation, catalogue_build, packaged_words_digest(), COMPOSER_VERSION],
        separators=(",", ":"),
    )
    return "voc_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


UNIT_PLURALS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "year": "years",
        "month": "months",
        "day": "days",
        "hour": "hours",
        "person": "people",
        "death": "deaths",
        "birth": "births",
        "kilometre": "kilometres",
        "hectare": "hectares",
        "tonne": "tonnes",
        "case": "cases",
        "project": "projects",
    }
)


@cache
def packaged_words_digest() -> str:
    """A digest of the packaged word tables, which joins the revision. Add a new table here."""
    tables = {
        "publishers": dict(publisher_names()),
        "currency_nouns": dict(CURRENCY_NOUNS),
        "currency_singular_nouns": dict(CURRENCY_SINGULAR_NOUNS),
        "unit_plurals": dict(UNIT_PLURALS),
        "role_wording": {family: asdict(wording) for family, wording in ROLE_WORDING.items()},
        "generic_role_wording": asdict(GENERIC_ROLE_WORDING),
        "how_connectives": dict(HOW_CONNECTIVES),
        "role_class_properties": dict(ROLE_CLASS_PROPERTIES),
    }
    canonical = json.dumps(tables, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@cache
def publisher_names() -> Mapping[str, str]:
    """Packaged short publisher names, only where one short name identifies the `Source`."""
    raw = (importlib.resources.files(__package__) / "data" / _PUBLISHERS_FILE).read_text("utf-8")
    return MappingProxyType(_words(json.loads(raw)))


def build_vocabulary(
    *,
    index: CodeIndex,
    measure_index: MeasureIndex,
    labels: Mapping[str, str],
    sources: Mapping[str, SourceDocumentFacts],
    graph_generation: str | None,
    catalogue_build: str | None,
    definitions: Mapping[str, str] = MappingProxyType({}),
) -> Vocabulary:
    """Build the vocabulary from in-memory inputs.

    Index labels and definitions take precedence over the caller's. Blank strings count as absent.
    """
    return Vocabulary(
        revision=vocabulary_revision(
            index_stamp=index.stamp.content_hash,
            graph_generation=graph_generation,
            catalogue_build=catalogue_build,
        ),
        index=index,
        measure_index=measure_index,
        labels=MappingProxyType(_words(labels)),
        definitions=MappingProxyType(
            {
                ref: text
                for ref, raw in definitions.items()
                if (text := _definition(raw)) is not None
            }
        ),
        role_wording=ROLE_WORDING,
        publishers=publisher_names(),
        sources=MappingProxyType(
            {
                ref: SourceDocumentFacts(
                    publisher=_word(facts.publisher),
                    last_downloaded=_word(facts.last_downloaded),
                    next_release=_word(facts.next_release),
                )
                for ref, facts in sources.items()
            }
        ),
    )


def _word(text: str | None) -> str | None:
    return clipped(text) if text is not None and text.strip() else None


def _divided(
    words: MeasureWords,
    *,
    shape: Mapping[str, str],
    divides: bool,
    base: str | None,
    owner: str | None,
) -> MeasureWords | None:
    """`words` for a measure whose denominator the matched label leaves unstated.

    A count of persons per head is a share of the population and leaves the measure unnamed.
    """
    denominator = shape.get(MEASUREMENT_DENOMINATOR)
    if denominator is None or not divides:
        return words
    if not is_per_head_denominator(denominator):
        if owner is not None:
            return _over(words, f"as a share of the {owner}'s {base}", words.definition)
        # A total without a noun can be of another kind, as emissions are to GDP.
        over = "divided by" if denominator_noun(denominator) is None else "as a share of"
        return MeasureWords(
            label=f"{words.label} {over} {base}",
            stated=words.stated,
            definition=words.definition,
        )
    counts_persons = (
        shape.get("populationType") == "Person" and shape.get("measuredProperty") == "count"
    )
    if counts_persons:
        return None
    definition = _definition(
        f"{words.definition} Per capita figures divide it by the population."
        if words.definition is not None
        else None
    )
    if owner is not None:
        return _over(words, f"per head of the {owner}'s population", definition)
    return MeasureWords(label=_per_capita(words.label), stated=words.stated, definition=definition)


def _over(words: MeasureWords, over: str, definition: str | None) -> MeasureWords:
    return MeasureWords(
        label=f"{words.label} {over}",
        stated=words.stated,
        definition=definition,
        amount=words.label,
        over=over,
    )


def _per_capita(label: str) -> str:
    """A qualifier after a comma stays at the end: "GNI per capita, PPP"."""
    head, comma, qualifier = label.partition(", ")
    return f"{head} per capita{comma}{qualifier}"


def _definition(text: str | None) -> str | None:
    return clipped(text, limit=DEFINITION_MAX_LENGTH) if text is not None and text.strip() else None


def _words(words: Mapping[str, str]) -> dict[str, str]:
    return {key: clipped(text) for key, text in words.items() if text.strip()}
