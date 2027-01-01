"""The words a description is worded from, and the revision that names them.

`build_vocabulary` joins the code index, the measure index, and the labels and source-document
facts a caller read into one `Vocabulary`. It reads no graph, store or file beyond the
packaged `data/publishers.json`. A word the vocabulary lacks reads as `None` and is never an
empty string, so the composer can mark it as a gap or fall back to the label stored as
evidence. A word longer than a served label's 512 characters is clipped to them, ending in "…",
and a definition longer than a served definition's 4096 characters is clipped to those. Code and
measure words are looked up in the indexes, so building a vocabulary costs the size of the
caller's inputs.

A description includes the vocabulary's `revision` in `built_from`. The revision hashes the
inputs that decide the words (`vocabulary_revision`). No snapshot is kept behind it.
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
"""The version of how the composer phrases sentences from the same words. Raising it moves
every `voc_` revision. An edit to the packaged word tables moves the revision on its own
(`vocabulary_revision`)."""

_PUBLISHERS_FILE: Final = "publishers.json"

MEASUREMENT_DENOMINATOR: Final = "measurementDenominator"
"""The shape property naming what a measure is divided by (`VariableFacts.shape`)."""


@dataclass(frozen=True, slots=True)
class SourceDocumentFacts:
    """What a source's document says about the source today, as the caller read it.

    `publisher` is the dcid of the `Source` that publishes it
    (`dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd`). A UN agency's provenance is
    its source (`undata/p/WHO`). `last_downloaded` is the date the DFO pipeline last
    downloaded the source (`2026-10-08`) and `next_release` the publisher's next release
    (`2026-09`), each as the document writes it. Each is `None` when the document gives none.
    """

    publisher: str | None = None
    last_downloaded: str | None = None
    next_release: str | None = None


@dataclass(frozen=True, slots=True)
class MeasureWords:
    """A definition's measure label, the constraint properties it states, which no other
    phrase repeats (the measure axes, and the codes an authored label's text names:
    "imputed multilateral ODA" names `dac2aAidType`), and the measure's authored definition,
    or `None` where the code index authors none. Where the measure is divided by the total of one
    party, `amount` is the label without the division and `over` what it is divided by, so that a
    title says it after the parties: "Net disbursements from Germany to Ukraine, as a share of the
    recipient's GNI"."""

    label: str
    stated: frozenset[str]
    definition: str | None
    amount: str | None = None
    over: str | None = None


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """One immutable snapshot of the words a description is worded from.

    `revision` is the `voc_` revision of the inputs (`vocabulary_revision`). `index` and
    `measure_index` give code and measure-value labels, axis nouns and the measure label's
    inputs, read through `label`, `axis_name` and `measure`. The remaining mappings are
    read-only copies of the caller's inputs, limited to non-empty strings. `labels` maps any
    other dcid (a place, an organisation, a variable, a source) to its current label, and
    `definitions` maps any other dcid to its current definition, read through `definition`.
    `role_wording` has the provider and recipient nouns of each flow family.
    `publishers` maps a `Source` dcid to the short name people cite it by ("OECD"). `sources`
    maps a source's provenance or dataset dcid to what its document says today.
    """

    revision: str
    index: CodeIndex
    measure_index: MeasureIndex
    labels: Mapping[str, str]
    definitions: Mapping[str, str]
    role_wording: Mapping[FlowFamily, RoleWording]
    publishers: Mapping[str, str]
    sources: Mapping[str, SourceDocumentFacts]

    def label(self, dcid: str) -> str | None:
        """The current label of `dcid`: a code's index label, then a measure value's, then the
        caller's, else `None`."""
        if (row := self.index.code_by_dcid(dcid)) is not None:
            return _word(row.label)
        for value in self.measure_index.values:
            if value.dcid == dcid:
                return _word(value.label)
        return self.labels.get(dcid)

    def definition(self, dcid: str) -> str | None:
        """The current definition of `dcid`: a code's index definition, then a measure
        value's, then the caller's, else `None`. A code or measure value whose row includes
        no definition falls through to the caller's."""
        if (row := self.index.code_by_dcid(dcid)) is not None and (
            text := _definition(row.definition)
        ) is not None:
            return text
        for value in self.measure_index.values:
            if value.dcid == dcid and (text := _definition(value.definition)) is not None:
                return text
        return self.definitions.get(dcid)

    def axis_name(self, prop: str) -> str | None:
        """The noun a sentence names a constraint property or measure axis by ("sector" for
        `crsPurpose`, "flow type" for `financialFlowType`), else `None`."""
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
        """The measure a definition names, or `None` when no authored label covers it.

        Args:
            shape: the shape's members by graph property (`populationType`,
                `measuredProperty`, `statType`, `measurementQualifier`).
            constraints: the values the definition fixes, by property.
            base_owner: the noun of the party whose total a ratio of the rows divides by
                (`ratio_base.ratio_base_owner`), `None` where no one party's is known.

        The measure is the partition label over the measure axes and the codes in `constraints`
        (`dfo_data_tools.indexes.code_index.views.labels.held_codes`), each axis read from `shape` or `constraints`
        by its kind as Search keys a partition (`measure_label_for_partition`) and worded by
        `dfo_data_tools.indexes.code_index.views.labels.compose_measure_label` ("gross disbursements"). A bound code that
        names the measure renames the partition (`dfo_data_tools.indexes.code_index.views.labels.bound_code_label`,
        "expenditure" for IATI's type 4). Without a partition label the measure is the
        measure noun (`MeasureIndex.nouns`) over the shape and constraints ("external debt
        service"), as the Graph service names a variable's measure. Its definition is the
        matched label's or noun's.

        A `measurementDenominator` in `shape` that the matched label or noun does not key on
        divides the measure, which its label then says (`_divided`): "GDP per capita", "net
        disbursements as a share of the recipient's GNI".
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
        """The noun of what the `shape` divides by, else its label in the middle of a sentence,
        else its id, so that no ratio reads as the amount it divides."""
        denominator = shape.get(MEASUREMENT_DENOMINATOR)
        if denominator is None:
            return None
        if (noun := denominator_noun(denominator)) is not None:
            return noun
        label = self.label(denominator)
        return denominator if label is None else f"{label[:1].lower()}{label[1:]}"

    def unit_noun(self, unit: str) -> str | None:
        """The plural currency noun of a unit dcid ("US dollars" for `CurrencyUSD`), or `None`
        for a unit that is no currency or a currency with no authored noun."""
        currency = classify_unit(unit=unit, denominator=None, currency_units={}).currency
        return CURRENCY_NOUNS.get(currency) if currency is not None else None

    def roles(self, family: FlowFamily | None) -> RoleWording:
        """The nouns of a flow family's two parties, or the generic provider and recipient
        when the family is unknown."""
        return self.role_wording[family] if family is not None else GENERIC_ROLE_WORDING

    def publisher(self, source: str) -> str | None:
        """The short name of the publisher of a source's provenance or dataset dcid, or `None`
        when its document names no publisher or the publisher has no short name. The
        composer then names the publisher by its label."""
        facts = self.sources.get(source)
        if facts is None or facts.publisher is None:
            return None
        return self.publishers.get(facts.publisher)


def named_source(source: str, *names: str | None) -> str | None:
    """The first of `names` that names `source`, a source's dcid, else `None`. A name equal to
    the dcid names nothing: an import may give a node its dcid as its name, and a mint
    stores the dcid where a name is missing. The comparison leaves out a `dcid:` prefix on
    either side."""
    bare = source.removeprefix("dcid:")
    return next((name for name in names if name and name.removeprefix("dcid:") != bare), None)


def vocabulary_revision(
    *, index_stamp: str, graph_generation: str | None, catalogue_build: str | None
) -> str:
    """`voc_` and the hex SHA-256, cut to 32 characters, of the inputs that decide the words.

    Args:
        index_stamp: the code index's `IndexStamp.content_hash`.
        graph_generation: the graph generation token the labels were read at, or `None` when
            unknown.
        catalogue_build: the origin catalogue build id joined to the bound release
            (`dfo_data_tools.indexes.binding.catalogue.current_words_build`), or `None` when none is served.

    The digest of the packaged word tables (`packaged_words_digest`) and `COMPOSER_VERSION`
    join them, so the same inputs, tables and composer give the same revision, and an edit to
    any of them moves it.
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
"""The countable unit nouns a number pluralises, singular to plural, in lower case."""


@cache
def packaged_words_digest() -> str:
    """The hex SHA-256 of the canonical JSON of the packaged word tables: the publisher short
    names (`publisher_names`), the currency nouns (`CURRENCY_NOUNS`) and their singulars
    (`CURRENCY_SINGULAR_NOUNS`), the plurals of countable unit nouns (`UNIT_PLURALS`), the
    role wording of each flow family (`ROLE_WORDING`) and of none (`GENERIC_ROLE_WORDING`),
    the connective before each constraint property's
    value (`HOW_CONNECTIVES`) and the properties whose values read as a role's entities
    (`ROLE_CLASS_PROPERTIES`). A code's short name is the code index's, whose stamp joins
    the revision. Computed once per process."""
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
    """The packaged short names of publishers, by `Source` dcid.

    Only publishers the platform serves and that one short name identifies are listed. A
    `Source` left out is named by its label.
    """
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

    Args:
        index: the code index. Its codes give their labels and its declarations their axis
            nouns, read on lookup, and its stamp joins the revision.
        measure_index: the measure-axis export. Its axes give their nouns and its values
            their labels, read on lookup.
        labels: the labels the caller read for places, organisations, variables and sources,
            by dcid. A code's or measure value's index label takes precedence (`Vocabulary.label`).
        sources: each source's document facts, by provenance or dataset dcid.
        graph_generation: the graph generation token the labels were read at.
        catalogue_build: the origin catalogue build id joined to the bound release
            (`dfo_data_tools.indexes.binding.catalogue.current_words_build`).
        definitions: the definitions the caller read, by dcid. A code's or measure value's
            index definition takes precedence (`Vocabulary.definition`).

    Empty and blank strings in the inputs count as absent.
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
    """Clip `text` to the label length limit. Return `None` for empty or blank input."""
    return clipped(text) if text is not None and text.strip() else None


def _divided(
    words: MeasureWords,
    *,
    shape: Mapping[str, str],
    divides: bool,
    base: str | None,
    owner: str | None,
) -> MeasureWords | None:
    """`words` for a measure whose `shape` may name a `measurementDenominator`, which
    `divides` it when the matched label leaves it unstated (`Vocabulary.measure`). A per-head
    denominator names it "per capita", or "per head of the recipient's population" where the
    `owner` of the population is known. Any other with a noun names it "as a share of" the
    `base`, the `owner`'s where that is known, as Search's family label and headings do, and one
    without a noun "divided by" its label. A count of persons
    per head, which is a share of the population, leaves the measure unnamed."""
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
    """`words` of an amount divided by the total of one party, which `over` says."""
    return MeasureWords(
        label=f"{words.label} {over}",
        stated=words.stated,
        definition=definition,
        amount=words.label,
        over=over,
    )


def _per_capita(label: str) -> str:
    """`label` per capita, with a qualifier after a comma kept at the end: "GNI, PPP" reads
    "GNI per capita, PPP"."""
    head, comma, qualifier = label.partition(", ")
    return f"{head} per capita{comma}{qualifier}"


def _definition(text: str | None) -> str | None:
    """Clip `text` to `DEFINITION_MAX_LENGTH`. Return `None` for empty or blank input."""
    return clipped(text, limit=DEFINITION_MAX_LENGTH) if text is not None and text.strip() else None


def _words(words: Mapping[str, str]) -> dict[str, str]:
    """`words` without its empty and blank values, each clipped as `_word` clips it."""
    return {key: clipped(text) for key, text in words.items() if text.strip()}
