"""What a reading shows of each declared measure a request names: one verdict per name.

The verdicts are `holds`, `some` (only some members or summary values relate), `base` (the
denominator has it), `contradicts` and `unknown`. Member evidence decides before names do.
Admissibility refuses a shape on `contradicts`; closest match departs on anything but `holds` or
`base`. Per-property evidence cannot see two keyed properties met by different members.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from dfo_apis.search.reading.matches.qualifier_lookup import NamedMeasure
from dfo_apis.search.reading.matches.qualifier_match import declared_measures_named
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, MeasurePartitionLabel

type Verdict = Literal["holds", "some", "base", "contradicts", "unknown"]

type Pairs = frozenset[tuple[str, str]]

_FIVE_TUPLE_KEYS = frozenset(
    {
        "populationType",
        "measuredProperty",
        "statType",
        "measurementQualifier",
        "measurementDenominator",
    }
)


@dataclass(frozen=True, slots=True)
class PropertyEvidence:
    """`summary_values` have no per-member declaration: they can clear a contradiction or reach
    `some`, never `holds`.
    """

    values: frozenset[str]
    every_member: bool
    summary_values: frozenset[str] = frozenset()

    @property
    def stated(self) -> frozenset[str]:
        return self.values | self.summary_values


@dataclass(frozen=True, slots=True)
class ReadingEvidence:
    """`denominator_pairs` are None when unknown, which includes empty pairs."""

    five_tuple: Pairs = frozenset()
    properties: Mapping[str, PropertyEvidence] = field(default_factory=dict)
    noun: str | None = None
    member_names: tuple[str, ...] = ()
    denominator_pairs: Pairs | None = None
    denominator_name: str | None = None

    def __post_init__(self) -> None:
        if self.denominator_pairs is not None and not self.denominator_pairs:
            object.__setattr__(self, "denominator_pairs", None)


def reading_evidence(
    *,
    population_type: str | None,
    measured_property: str | None,
    stat_type: str | None,
    measurement_qualifier: str | None,
    measurement_denominator: str | None,
    properties: Mapping[str, PropertyEvidence],
    noun: str | None,
    member_names: Sequence[str] = (),
    denominator_pairs: Iterable[tuple[str, str]] | None = None,
    denominator_name: str | None = None,
) -> ReadingEvidence:
    """The one builder both judges use, so admissibility and closest match read the same evidence."""
    return ReadingEvidence(
        five_tuple=frozenset(
            shape_pairs(
                population_type,
                measured_property,
                stat_type,
                measurement_qualifier=measurement_qualifier,
                measurement_denominator=measurement_denominator,
            )
        ),
        properties=dict(properties),
        noun=noun,
        member_names=tuple(member_names),
        denominator_pairs=None if denominator_pairs is None else frozenset(denominator_pairs),
        denominator_name=denominator_name,
    )


def property_evidence(
    members: Sequence[Mapping[str, str]], *, summary: Iterable[tuple[str, str]] = ()
) -> dict[str, PropertyEvidence]:
    """A property every member declares has `every_member`; with no known members, none has."""
    declared: dict[str, set[str]] = {}
    for member in members:
        for prop, value in member.items():
            declared.setdefault(prop, set()).add(value)
    summarised: dict[str, set[str]] = {}
    for prop, value in summary:
        summarised.setdefault(prop, set()).add(value)
    return {
        prop: PropertyEvidence(
            values=frozenset(declared.get(prop, ())),
            every_member=bool(members) and all(prop in member for member in members),
            summary_values=frozenset(summarised.get(prop, ())),
        )
        for prop in {**declared, **summarised}
    }


def shape_pairs(
    population_type: str | None,
    measured_property: str | None,
    stat_type: str | None,
    *,
    measurement_qualifier: str | None,
    measurement_denominator: str | None,
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (key, value)
        for key, value in (
            ("populationType", population_type),
            ("measuredProperty", measured_property),
            ("statType", stat_type),
            ("measurementQualifier", measurement_qualifier),
            ("measurementDenominator", measurement_denominator),
        )
        if value
    )


def measure_verdicts(names: Sequence[NamedMeasure], evidence: ReadingEvidence) -> list[Verdict]:
    """A name is contradicted only when every alternative of the reading's population type is."""
    index = get_index()
    measures = get_measure_index()
    denominator = _statvar(evidence.denominator_pairs or frozenset())
    verdicts = [
        _by_evidence(name.alternatives, evidence, denominator, measures.nouns, index)
        for name in names
    ]
    if "unknown" not in verdicts and "contradicts" not in verdicts:
        return verdicts

    def declared(text: str | None) -> set[MeasurePartitionLabel]:
        named = declared_measures_named(text or "")
        return {alternative for name in named for alternative in name.alternatives}

    shown: set[MeasurePartitionLabel] = set()
    if not _identifies(evidence, measures, index):
        members = [declared(name) for name in evidence.member_names]
        shown = declared(evidence.noun) | (set.intersection(*members) if members else set())
    based = (
        set() if _identifies(denominator, measures, index) else declared(evidence.denominator_name)
    )
    return [
        _by_names(
            verdict,
            name.alternatives,
            shown,
            based,
            pairs_known=evidence.denominator_pairs is not None,
        )
        for verdict, name in zip(verdicts, names, strict=True)
    ]


def _statvar(pairs: Pairs) -> ReadingEvidence:
    five_tuple = frozenset(pair for pair in pairs if pair[0] in _FIVE_TUPLE_KEYS)
    values: dict[str, set[str]] = {}
    for prop, value in pairs - five_tuple:
        values.setdefault(prop, set()).add(value)
    return ReadingEvidence(
        five_tuple=five_tuple,
        properties={
            prop: PropertyEvidence(values=frozenset(found), every_member=True)
            for prop, found in values.items()
        },
    )


def _by_names(
    verdict: Verdict,
    alternatives: Sequence[MeasurePartitionLabel],
    shown: set[MeasurePartitionLabel],
    based: set[MeasurePartitionLabel],
    *,
    pairs_known: bool,
) -> Verdict:
    """Apply the names: a `contradicts` becomes `base` only when the denominator's pairs are
    unknown, since known pairs already decided.
    """
    if verdict == "contradicts":
        return "base" if not pairs_known and based.intersection(alternatives) else verdict
    if verdict != "unknown":
        return verdict
    if shown.intersection(alternatives):
        return "holds"
    if based.intersection(alternatives):
        return "base"
    return "unknown"


def _by_evidence(
    alternatives: Sequence[MeasurePartitionLabel],
    evidence: ReadingEvidence,
    denominator: ReadingEvidence,
    nouns: Sequence[MeasurePartitionLabel],
    index: CodeIndex,
) -> Verdict:
    if _held(alternatives, evidence, nouns, index, every=True):
        return "holds"
    if _held(alternatives, evidence, nouns, index, every=False):
        return "some"
    if _held(alternatives, denominator, nouns, index, every=True):
        return "base"
    comparable = [
        alt
        for alt in alternatives
        if ("populationType", dict(alt.axis_values).get("populationType")) in evidence.five_tuple
    ]
    if comparable and all(_contradicts(alt.axis_values, evidence, index) for alt in comparable):
        return "contradicts"
    return "unknown"


def _held(
    alternatives: Sequence[MeasurePartitionLabel],
    stated: ReadingEvidence,
    nouns: Sequence[MeasurePartitionLabel],
    index: CodeIndex,
    *,
    every: bool,
) -> bool:
    """Also requires relating to no noun that refines the alternative: potential GDP is not "GDP"."""
    return any(
        _holds(alt.axis_values, stated, index, every=every)
        and not any(
            noun not in alternatives
            and set(alt.axis_values) < set(noun.axis_values)
            and _holds(noun.axis_values, stated, index, every=False)
            for noun in nouns
        )
        for alt in alternatives
    )


def _holds(
    axis_values: Iterable[tuple[str, str]],
    stated: ReadingEvidence,
    index: CodeIndex,
    *,
    every: bool,
) -> bool:
    """Summary values count only when `every` is false."""
    if not (stated.five_tuple or stated.properties):
        return False
    for axis, value in axis_values:
        if axis in _FIVE_TUPLE_KEYS:
            if (axis, value) not in stated.five_tuple:
                return False
            continue
        found = stated.properties.get(axis)
        if found is None:
            return False
        if every:
            if not (
                found.every_member
                and found.values
                and all(_related(held, value, index) for held in found.values)
            ):
                return False
        elif not any(_related(held, value, index) for held in found.stated):
            return False
    return True


def _contradicts(
    axis_values: Iterable[tuple[str, str]], stated: ReadingEvidence, index: CodeIndex
) -> bool:
    """Silent members or unknown members contradict nothing."""
    return any(
        (found := stated.properties.get(prop)) is not None
        and found.every_member
        and not any(_related(held, value, index) for held in found.stated)
        for prop, value in dict(axis_values).items()
        if prop not in _FIVE_TUPLE_KEYS
    )


def _identifies(stated: ReadingEvidence, measures: MeasureIndex, index: CodeIndex) -> bool:
    return any(
        _holds(measure.axis_values, stated, index, every=False)
        for measure in (*measures.partition_labels, *measures.nouns)
    )


def _related(a: str, b: str, index: CodeIndex) -> bool:
    return a in index.descendants(b) or b in index.descendants(a)
