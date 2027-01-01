"""The blocks of a description, worded from a vocabulary over a record's facts and evidence.

A member left `null` with its path in the gaps is unknown. One `null` without a gap is one the data
declares none of.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from dfo_descriptions import description_schema
from dfo_frame_grammar import STAT_VAR_COLUMN
from pydantic import MISSING

from dfo_data_tools.description.records.card_facts import CardFacts, UnitWords
from dfo_data_tools.description.records.facts import (
    CaveatFact,
    ComposedVariable,
    DescriptionRecord,
    DimensionFacts,
    DrawnSeries,
    InputVersion,
    SelectionFacts,
    SeriesFacts,
    SourceEvidence,
    Span,
    StatusCounts,
    VariableFacts,
)
from dfo_data_tools.description.records.steps import (
    ComposedUnit,
    SimpleUnit,
    Step,
    Unit,
    VariableSide,
    VersionRef,
)
from dfo_data_tools.description.text.caveats_text import caveat_text
from dfo_data_tools.description.text.steps_text import PartyCounts, PartyNouns, input_families
from dfo_data_tools.description.words.vocabulary import MeasureWords, Vocabulary, named_source
from dfo_data_tools.description.words.world_bank import world_bank_definition
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.multilaterals import COUNTRY_PREFIX
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.party_kinds import party_split
from dfo_data_tools.indexes.code_index.views.ratio_base import ratio_base_owner
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS
from dfo_data_tools.platform.vocabulary.roles import (
    COUNTRY_NOUN,
    UNNAMED,
    FlowFamily,
    RoleNoun,
    axis_for_role,
)
from dfo_data_tools.platform.wire.links import source_documentation_path

type Wire = dict[str, Any]
TOP_VALUES = 2
CAVEAT_ENTITIES_MAX = 50
"""The description schema's bound."""
CAVEATS_MAX = 50
"""The description schema's bound."""
DRAWN_VALUES_MAX = 50
"""The description schema's bound."""
SOURCE_CODES_MAX = 50
"""The description schema's bound."""
DRAWN_VALUES_BUDGET_BYTES = 256 * 1024
"""Cap on the drawn dimensions' `values` as compact UTF-8 JSON, leaving room within
`MAX_ENVELOPE_BYTES` for the component and the rest of the description.
"""

UNNAMED_SOURCE = "Unnamed source"
"""Used where nothing names the source. The description also records it in `gaps`."""

_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_PARTIAL_DATE = re.compile(r"^[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?$")


@dataclass(slots=True)
class Words:
    """The words of one description, and the paths of the members it could not fill.

    A label is today's, else the one stored at mint (marked `at_mint`), else the dcid with a gap.
    """

    vocabulary: Vocabulary
    evidence: Mapping[str, str]
    family: FlowFamily | None = None
    gaps: list[str] = field(default_factory=list)
    v2: bool = False
    parties: PartyNouns | None = None
    counts: PartyCounts = field(default_factory=dict)
    families: Mapping[str, FlowFamily] = field(default_factory=dict)

    @classmethod
    def for_record(
        cls,
        record: DescriptionRecord,
        vocabulary: Vocabulary,
        *,
        inputs: Sequence[DescriptionRecord] = (),
        v2: bool = False,
    ) -> Words:
        return cls(
            vocabulary=vocabulary,
            evidence={label.ref: label.label for label in record.evidence.labels or []},
            family=record.variables.family if record.variables is not None else None,
            v2=v2,
            families=input_families(inputs),
        )

    def gap(self, path: str) -> None:
        if path not in self.gaps:
            self.gaps.append(path)

    def known[T](self, value: T | None, path: str) -> T | None:
        if value is None:
            self.gap(path)
        return value

    def name(self, dcid: str, stored: str | None = None) -> str | None:
        """Today's label of `dcid`, else the stored or evidence one. Records no gap."""
        return self.vocabulary.label(dcid) or stored or self.evidence.get(dcid)

    def label(self, dcid: str, path: str, stored: str | None = None) -> Wire:
        if (today := self.vocabulary.label(dcid)) is not None:
            return {"label": today}
        if (kept := stored or self.evidence.get(dcid)) is not None:
            return {"label": kept, "at_mint": True}
        self.gap(f"{path}.label")
        return {"label": dcid}

    def source_name(self, source: str, stored: str | None = None) -> str | None:
        return named_source(
            source, self.vocabulary.label(source), stored, self.evidence.get(source)
        )

    def source_label(self, source: str, path: str, stored: str | None = None) -> Wire:
        if (today := named_source(source, self.vocabulary.label(source))) is not None:
            return {"label": today}
        if (kept := self.source_name(source, stored)) is not None:
            return {"label": kept, "at_mint": True}
        self.gap(f"{path}.label")
        return {"label": UNNAMED_SOURCE}

    def input_label(self, version: InputVersion, path: str) -> Wire:
        """An input without an id takes its step's stored label, else its content version with a
        gap.
        """
        stored = version.model_dump().get("label")
        if version.id is not None:
            return self.label(version.id, path, stored)
        if stored is not None:
            return {"label": stored, "at_mint": True}
        self.gap(f"{path}.label")
        return {"label": version.content_version}

    def input_ref(self, version: InputVersion, path: str) -> Wire:
        if version.id is None:
            self.gap(f"{path}.id")
        return {
            "id": version.id,
            "content_version": version.content_version,
            **self.input_label(version, path),
        }

    def ref(self, dcid: str, path: str, stored: str | None = None) -> Wire:
        return {"ref": dcid, **self.label(dcid, path, stored)}

    def defined_ref(self, dcid: str, path: str) -> Wire:
        """A reference with its definition. With no name it reads `UNNAMED`, since a definition can
        state any text as an id.
        """
        wire = self.ref(dcid, path)
        if self.name(dcid) is None:
            wire["label"] = UNNAMED
        if (text := self.vocabulary.definition(dcid)) is not None:
            wire["definition"] = text
        return wire

    def property(self, prop: str, path: str, *, values: Collection[str] = ()) -> Wire:
        """A reference to a property. Under `/v2` a place filling no flow role is a "country" when
        all its `values` are countries, else a "place".
        """
        if self.v2 and prop == PLACE_PROPERTY:
            return {"ref": prop, "label": (_place_noun(values) or _PLACE).singular}
        if (axis := axis_for_role(prop)) is not None:
            return {"ref": prop, "label": self.vocabulary.roles(self.family).noun(axis).singular}
        if (noun := self.vocabulary.axis_name(prop)) is not None:
            return {"ref": prop, "label": noun}
        return self.ref(prop, path)

    def unit(self, unit: Unit, path: str, said: UnitWords | None = None) -> Wire | None:
        """A served unit, `None` for a unit the data declares none of. `said` is the rows' words for
        it.
        """
        if unit is None:
            return None
        if not isinstance(unit, ComposedUnit):
            return self._simple_unit(unit, path, said.label if said else None)
        if said is not None and said.ratio:
            side = self._unit_side(unit.numerator, f"{path}.numerator")
            return {"numerator": side, "denominator": side}
        over, under = said.sides if said and said.sides else (None, None)
        return {
            "numerator": self._unit_side(unit.numerator, f"{path}.numerator", over),
            "denominator": self._unit_side(unit.denominator, f"{path}.denominator", under),
        }

    def _unit_side(
        self, side: SimpleUnit | VariableSide, path: str, said: str | None = None
    ) -> Wire:
        if isinstance(side, VariableSide):
            if said is not None:
                return {"stat_var": side.stat_var, "label": said}
            stored = side.model_dump().get("label")
            return {"stat_var": side.stat_var, **self.label(side.stat_var, path, stored)}
        return self._simple_unit(side, path, said)

    def _simple_unit(self, unit: SimpleUnit, path: str, said: str | None = None) -> Wire:
        held = unit.model_dump()
        ref, currency = held.get("ref"), held.get("currency")
        today = (
            said
            or (self.vocabulary.unit_noun(ref) if ref is not None else None)
            or (CURRENCY_NOUNS.get(currency) if currency is not None else None)
            or (self.vocabulary.label(ref) if ref is not None else None)
        )
        if today is not None:
            words: Wire = {"label": today}
        elif (stored := held.get("label")) is not None:
            words = {"label": stored, "at_mint": True}
        else:
            self.gap(f"{path}.label")
            words = {"label": ref or currency}
        members = {
            key: held[key]
            for key in ("ref", "currency", "prices", "base_year", "deflation_basis")
            if key in held
        }
        return {**members, **words}


def measure(variables: VariableFacts, words: Words, *, named: MeasureWords | None) -> Wire | None:
    """The measure the definition names, with its definition.

    Else the one variable it resolved, else unknown with a gap.
    """
    if named is not None:
        wire: Wire = {"label": named.label}
        definition = named.definition
    elif variables.variable is not None:
        wire = words.ref(variables.variable, "about.measure")
        definition = None
    else:
        words.gap("about.measure")
        return None
    if definition is None and (variable := variables.variable) is not None:
        definition = world_bank_definition(variable, words.vocabulary.definitions.get(variable))
    if definition is None:
        words.gap("about.measure.definition")
    return {**wire, "definition": definition}


def held_sources(record: DescriptionRecord) -> tuple[str, ...]:
    counts = record.series.by_source_unit or ()
    return tuple(dict.fromkeys(count.source for count in counts if count.source))


def defined_measure(
    variables: VariableFacts, vocabulary: Vocabulary, *, sources: Collection[str] = ()
) -> MeasureWords | None:
    return vocabulary.measure(
        shape={item.property: item.value for item in variables.shape},
        constraints={item.property: item.value for item in variables.fixed},
        base_owner=ratio_base_owner(
            sources, index=vocabulary.index, wording=vocabulary.roles(variables.family)
        ),
    )


def fixed_values(
    variables: VariableFacts, words: Words, *, named: Collection[str] = ()
) -> list[Wire]:
    fixed = [item for item in variables.fixed if item.property not in named]
    return [
        {
            "property": words.property(
                item.property, f"about.fixed.{n}.property", values=[item.value]
            ),
            "value": words.defined_ref(item.value, f"about.fixed.{n}.value"),
        }
        for n, item in enumerate(fixed)
    ]


def named_by_measure(named: MeasureWords | None) -> frozenset[str]:
    """The properties whose fixed values the measure's label or noun states, empty with no measure.

    A measure named by its variable's label need not state them, so they stay.
    """
    return named.stated if named is not None else frozenset()


def open_dimensions(
    record: DescriptionRecord, variables: VariableFacts, words: Words
) -> list[Wire]:
    """The dimensions the definition leaves open.

    One with a single value stays open, since a later version may have more. One no variable with
    data varies over is left out unless `partial`.
    """
    held = [
        dimension
        for dimension in variables.dimensions or []
        if dimension.values != [] or dimension.partial
    ]
    return [
        _open_dimension(record, dimension, words, f"about.varies.{n}")
        for n, dimension in enumerate(held)
    ]


def ranked_values(
    counts: Iterable[tuple[str, int]], *, labels: Mapping[str, str]
) -> list[tuple[str, int]]:
    """`(value, count)` pairs, highest count first, ties by label then value."""
    return sorted(counts, key=lambda pair: (-pair[1], labels[pair[0]], pair[0]))


def _open_dimension(
    record: DescriptionRecord, dimension: DimensionFacts, words: Words, path: str
) -> Wire:
    wire: Wire = {"property": words.property(dimension.property, f"{path}.property")}
    if dimension.within is not None:
        wire["within"] = words.ref(dimension.within, f"{path}.within")
    if dimension.values is None:
        wire["count"] = words.known(None, f"{path}.count")
        return wire
    ranked = ranked_values(
        [(value.value, value.variables) for value in dimension.values],
        labels={value.value: words.name(value.value) or value.value for value in dimension.values},
    )
    top = [
        {**words.ref(dcid, f"{path}.top.{n}"), "variables": variables}
        for n, (dcid, variables) in enumerate(ranked[:TOP_VALUES])
    ]
    wire["count"] = len(dimension.values)
    if dimension.partial:
        wire["partial"] = True
    if dimension.undeclared_variables:
        wire["undeclared_variables"] = dimension.undeclared_variables
    wire["top"] = top
    wire["more"] = len(dimension.values) - len(top)
    wire["values"] = version_link(record.id, record.content_version)
    if (kinds := _party_kinds(record, dimension, words, path)) is not None:
        wire["party_kinds"] = kinds
    return wire


def _party_kinds(
    record: DescriptionRecord, dimension: DimensionFacts, words: Words, path: str
) -> Wire | None:
    """How many of a flow role's values are parties, group totals and residuals, split as search
    does.

    `None` for a non-flow role and for a `partial` dimension, whose values miss members.
    """
    axis = axis_for_role(dimension.property)
    if axis is None or dimension.values is None or dimension.partial:
        return None
    parties = words.vocabulary.index.parties
    sources = held_sources(record)
    held = {value.value: value.variables for value in dimension.values}
    split = party_split(held, axis=axis, parties=parties, datasets=sources)
    listed = {*split.parties, *split.residuals}
    totals = [ref for ref in held if ref not in listed]
    kinds: Wire = {
        "party": len(split.parties),
        "total": len(totals),
        "residual": len(split.residuals),
    }
    if totals:

        def whole(ref: str) -> bool:
            row = parties.get(ref)
            return row is not None and any(row.marker_over(s) is not None for s in sources)

        example = min(
            totals,
            key=lambda ref: (whole(ref), -held[ref], words.name(ref) or ref, ref),
        )
        kinds["example_total"] = words.ref(example, f"{path}.party_kinds.example_total")
    return kinds


def variable_counts(variables: VariableFacts, words: Words) -> Wire:
    return {
        "admitted_at_mint": variables.admitted_at_mint,
        "with_data": words.known(variables.with_data, "about.variables.with_data"),
    }


def period(series: SeriesFacts, words: Words) -> Wire | None:
    if words.known(series.span, "about.period") is None:
        return None
    return span(series.span, series.grain)


def span(window: Span | None, grain: str | None) -> Wire | None:
    if window is None:
        return None
    served: Wire = {"start": window.start, "end": window.end}
    if grain is not None:
        served["grain"] = grain
    return served


def series_unit(series: SeriesFacts, words: Words, path: str = "about.unit") -> Wire | None:
    """The unit every observation group shares. A gap when unit counts are unknown or differ."""
    if series.by_source_unit is None:
        words.gap(path)
        return None
    return _one_unit([count.unit for count in series.by_source_unit], words, path)


def _one_unit(
    units: Sequence[Unit], words: Words, path: str, said: UnitWords | None = None
) -> Wire | None:
    distinct: list[Unit] = []
    for unit in units:
        if unit not in distinct:
            distinct.append(unit)
    if len(distinct) > 1:
        words.gap(path)
        return None
    return words.unit(distinct[0], path, said) if distinct else None


def drawn(record: DescriptionRecord, selection: SelectionFacts, words: Words) -> Wire:
    """What a card draws against what its version has, per open dimension, and the card's window.

    A served `values` list is complete and labels every code, else it is left out, with a gap when a
    code has no label.
    """
    recorded = {
        dimension.property: dimension
        for dimension in (record.variables.dimensions or [] if record.variables else [])
        if dimension.values is not None
    }
    held = {
        prop: {value.value for value in dimension.values or ()}
        for prop, dimension in recorded.items()
    }
    taken: dict[str, dict[str, None]] = {prop: {} for prop in held}
    for series in selection.series:
        for prop, code in _series_codes(series, words.vocabulary):
            if prop in held and code in held[prop]:
                taken[prop][code] = None
    declaring: dict[tuple[str, str], list[DrawnSeries]] = {}
    for series in selection.series:
        variable = _drawn_variable(series)
        row = words.vocabulary.index.statvar_by_dcid(variable) if variable is not None else None
        for pair in row.constraint_properties.items() if row is not None else ():
            declaring.setdefault(pair, []).append(series)
    dimensions = [prop for prop in held if taken[prop]]
    wire: Wire = {
        "dimensions": _within_budget(
            [
                _drawn_dimension(
                    prop,
                    list(taken[prop]),
                    of=len(held[prop]),
                    known=_all_values(recorded[prop]),
                    words=words,
                    path=f"about.drawn.dimensions.{n}",
                    coded={
                        code: codes
                        for code in taken[prop]
                        if (prop, code) in declaring
                        and (codes := source_codes(record, declaring[prop, code], words.vocabulary))
                    },
                )
                for n, prop in enumerate(dimensions)
            ],
            words,
        ),
        "series": len(selection.series),
    }
    wire["period"] = span(selection.window, record.series.grain)
    return wire


def _drawn_dimension(
    prop: str,
    codes: Sequence[str],
    *,
    of: int,
    known: Collection[str],
    words: Words,
    path: str,
    coded: Mapping[str, list[Wire]],
) -> Wire:
    dimension: Wire = {
        "property": words.property(prop, f"{path}.property", values=known),
        "count": len(codes),
        "of": of,
    }
    if len(codes) > DRAWN_VALUES_MAX:
        return dimension
    if any(words.name(code) is None for code in codes):
        words.gap(f"{path}.values")
        return dimension
    dimension["values"] = [
        words.defined_ref(code, f"{path}.values.{n}")
        | ({"source_codes": coded[code]} if code in coded else {})
        for n, code in enumerate(codes)
    ]
    return dimension


def _within_budget(dimensions: list[Wire], words: Words) -> list[Wire]:
    """Keep the drawn `values` within `DRAWN_VALUES_BUDGET_BYTES`.

    Definitions go first, largest list first, then whole lists, each with a gap. The outcome depends
    on the words alone.
    """
    sizes = [_values_bytes(dimension) for dimension in dimensions]
    for strip in (_without_definitions, _without_values):
        for n in sorted(range(len(dimensions)), key=lambda n: -sizes[n]):
            if sum(sizes) <= DRAWN_VALUES_BUDGET_BYTES:
                return dimensions
            if "values" in dimensions[n]:
                dimensions[n] = strip(dimensions[n], words, path=f"about.drawn.dimensions.{n}")
                sizes[n] = _values_bytes(dimensions[n])
    return dimensions


def _values_bytes(dimension: Wire) -> int:
    values = dimension.get("values")
    if values is None:
        return 0
    return len(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode())


def _without_definitions(dimension: Wire, words: Words, *, path: str) -> Wire:
    values = [
        {key: item for key, item in value.items() if key != "definition"}
        for value in dimension["values"]
    ]
    return dimension | {"values": values}


def _without_values(dimension: Wire, words: Words, *, path: str) -> Wire:
    words.gap(f"{path}.values")
    return {key: item for key, item in dimension.items() if key != "values"}


def _series_codes(series: DrawnSeries, vocabulary: Vocabulary) -> Iterator[tuple[str, str]]:
    for coordinate in series.coordinates:
        if coordinate.value is None:
            continue
        yield coordinate.column, coordinate.value
        if (row := vocabulary.index.statvar_by_dcid(coordinate.value)) is not None:
            yield from row.constraint_properties.items()


def drawn_unit(
    selection: SelectionFacts, words: Words, said: Collection[UnitWords | None] = ()
) -> Wire | None:
    return shared_unit([series.unit for series in selection.series], words, said)


def shared_unit(
    units: Sequence[Unit], words: Words, said: Collection[UnitWords | None] = ()
) -> Wire | None:
    """The one unit of `units`. Unknown when the units or their words differ."""
    if len(said) > 1:
        words.gap("about.unit")
        return None
    return _one_unit(units, words, "about.unit", next(iter(said), None))


type _Coded = tuple[frozenset[tuple[str, str]], str | None]
"""The `(provenance, code)` pairs of one series' variable, and the source it is read from."""


def source_codes(
    record: DescriptionRecord, series: Sequence[DrawnSeries], vocabulary: Vocabulary
) -> list[Wire] | None:
    """The publisher codes of `series`. A computed variable with none takes its inputs'."""
    composed = {
        variable.variable: variable
        for variable in (record.computed.composed or [] if record.computed else [])
    }
    index = vocabulary.index
    return served_codes(
        [
            (_variable_codes(_drawn_variable(one), index, composed), source)
            for one in series
            for source in one.sources or [None]
        ],
        index,
        computed=record.computed is not None,
        unit=_served_unit([one.unit for one in series]),
    )


def version_source_codes(record: DescriptionRecord, vocabulary: Vocabulary) -> list[Wire] | None:
    """The publisher codes of a dataset version's one variable, `None` for several."""
    variables = record.variables
    if variables is None or variables.variable is None:
        return None
    codes = frozenset(vocabulary.index.source_codes_of(variables.variable))
    counts = source_counts(record.series)
    sources = (list(counts) if counts is not None else []) or [None]
    return served_codes(
        [(codes, source) for source in sources],
        vocabulary.index,
        computed=False,
        unit=_served_unit([count.unit for count in record.series.by_source_unit or ()]),
    )


def served_codes(
    held: Sequence[_Coded], index: CodeIndex, *, computed: bool, unit: str | None = None
) -> list[Wire] | None:
    """The `(provenance, code)` pairs, sorted, as Search serves `stat_vars.source_codes`.

    `None` when there are none or over `SOURCE_CODES_MAX`, so a served list is complete. `exact`
    follows Search's rule (`stands_for_code`). National-currency codes and computed versions are
    never exact.
    """
    pairs = sorted({pair for codes, _ in held for pair in codes})
    if not pairs or len(pairs) > SOURCE_CODES_MAX:
        return None
    return [
        {"provenance": provenance, "code": code}
        | (
            {"exact": True}
            if not computed and _names_all(provenance, code, held, index, unit)
            else {}
        )
        for provenance, code in pairs
    ]


def _names_all(
    provenance: str, code: str, held: Sequence[_Coded], index: CodeIndex, unit: str | None
) -> bool:
    return index.code_stands_alone(provenance, code, unit) and all(
        source == provenance and (provenance, code) in codes for codes, source in held
    )


def _served_unit(units: Sequence[Unit]) -> str | None:
    """The one native unit dcid all of `units` name, else `None`."""
    refs = {
        unit.ref
        if isinstance(unit, SimpleUnit) and unit.ref is not MISSING and unit.currency is MISSING
        else None
        for unit in units
    }
    if len(refs) != 1:
        return None
    (ref,) = refs
    return ref


def _variable_codes(
    variable: str | None,
    index: CodeIndex,
    composed: Mapping[str, ComposedVariable],
    seen: frozenset[str] = frozenset(),
) -> frozenset[tuple[str, str]]:
    """The pairs naming `variable`, else those of the variables it was composed from."""
    if variable is None:
        return frozenset()
    if own := index.source_codes_of(variable):
        return frozenset(own)
    parts = composed.get(variable)
    if parts is None or variable in seen:
        return frozenset()
    return frozenset().union(
        *(
            _variable_codes(part, index, composed, seen | {variable})
            for part in [*parts.first, *parts.second]
        )
    )


def dataset_sources(record: DescriptionRecord, words: Words) -> list[Wire]:
    return [
        source_entry(
            source,
            series=_series_of(record.series, source.ref),
            words=words,
            path=f"sources.{n}",
        )
        for n, source in enumerate(record.evidence.sources)
    ]


MAX_SOURCES: Final = 64
"""The description schema's bound on `sources`."""


@dataclass(frozen=True, slots=True)
class Credit:
    """A source a computed version's inputs credit. `series` is `None` when unknown."""

    source: SourceEvidence
    series: int | None


@dataclass(frozen=True, slots=True)
class ServedSources:
    entries: list[Wire]
    cited: list[SourceEvidence]


def drawn_sources(
    record: DescriptionRecord,
    selection: SelectionFacts,
    words: Words,
    *,
    inputs: Sequence[DescriptionRecord] = (),
) -> ServedSources:
    """The sources of the groups a card draws.

    Only a computed version's card cites them here; any other's citation line names its version's.
    """
    counts: dict[str | None, int] = {}
    for series in selection.series:
        for source in series.sources or [None]:
            counts[source] = counts.get(source, 0) + 1
    credits: list[Credit] = []
    drawn: list[InputVersion] = []
    if record.computed is not None and None in counts:
        credits, drawn = drawn_credits(record, selection, inputs)
    shown = {credit.source.ref for credit in credits}
    named = recorded_sources(
        record, [ref for ref in counts if ref is not None and ref not in shown]
    )
    entries = [
        source_entry(source, series=counts[source.ref], words=words, path=f"sources.{n}")
        for n, source in enumerate(named)
    ]
    if not drawn and not credits:
        return ServedSources(entries=entries, cited=named if record.computed else [])
    served = computed_sources(credits, drawn, words, start=len(entries))
    return ServedSources(entries=[*entries, *served.entries], cited=[*named, *served.cited])


def drawn_credits(
    record: DescriptionRecord, selection: SelectionFacts, inputs: Sequence[DescriptionRecord]
) -> tuple[list[Credit], list[InputVersion]]:
    """The sources and inputs of the drawn groups that name no source. An input with no record
    credits nothing.
    """
    computed = record.computed
    assert computed is not None, "a computed version's record holds what it was computed from"
    held = {record.content_version: record for record in inputs}
    named: dict[str, int] = {}
    drawing: dict[str, int] = {}
    for series in selection.series:
        if series.sources:
            for source in series.sources:
                named[source] = named.get(source, 0) + 1
            continue
        versions = _read_inputs(record, _drawn_variable(series))
        refs = {
            source.ref
            for version in versions
            if version in held
            for source in held[version].evidence.sources
        }
        for ref in refs:
            drawing[ref] = drawing.get(ref, 0) + 1
    drawn = drawn_inputs(record, selection)
    evidence = input_evidence([held[v.content_version] for v in drawn if v.content_version in held])
    credits = [
        Credit(source=source, series=drawing[source.ref] + named.get(source.ref, 0))
        for source in evidence
        if source.ref in drawing
    ]
    return credits, drawn


def drawn_inputs(record: DescriptionRecord, selection: SelectionFacts) -> list[InputVersion]:
    computed = record.computed
    assert computed is not None, "a computed version's record holds what it was computed from"
    read: set[str] = set()
    for series in selection.series:
        if not series.sources:
            read |= _read_inputs(record, _drawn_variable(series))
    return [version for version in computed.inputs if version.content_version in read]


def _drawn_variable(series: DrawnSeries) -> str | None:
    return next((one.value for one in series.coordinates if one.column == STAT_VAR_COLUMN), None)


def _read_inputs(record: DescriptionRecord, variable: str | None) -> set[str]:
    """Content versions of the inputs `variable` was computed from, through its steps.

    A variable no step writes, unknown steps or a missing step reference read every input.
    """
    computed = record.computed
    assert computed is not None, "a computed version's record holds what it was computed from"
    every = {version.content_version for version in computed.inputs}
    steps = {step.id: step for step in record.steps or ()}
    pending = [
        step for step in steps.values() if variable is not None and step.stat_var == variable
    ]
    if not pending:
        return every
    read: set[str] = set()
    seen: set[str] = set()
    while pending:
        step = pending.pop()
        if step.id in seen:
            continue
        seen.add(step.id)
        given = [] if step.input is MISSING else [step.input]
        if step.inputs is not MISSING:
            given.extend(step.inputs.values())
        for one in given:
            if isinstance(one, VersionRef):
                read.add(one.content_version)
            elif one in steps:
                pending.append(steps[one])
            else:
                return every
    return read & every or every


def input_source(version: InputVersion, words: Words, *, path: str) -> Wire:
    source: Wire = {
        "ref": version.id,
        **words.input_label(version, path),
        "content_version": version.content_version,
    }
    if version.id is None:
        words.gap(f"{path}.ref")
    else:
        source["description"] = version_link(version.id, version.content_version)
    return source


def input_evidence(inputs: Sequence[DescriptionRecord]) -> list[SourceEvidence]:
    credited: dict[str, SourceEvidence] = {}
    for record in inputs:
        for source in record.evidence.sources:
            credited.setdefault(source.ref, source)
    return list(credited.values())


def version_credits(record: DescriptionRecord, inputs: Sequence[DescriptionRecord]) -> list[Credit]:
    """The sources a computed version's inputs credit, with series counts.

    A group naming no source counts towards every credit, since counts by source have no variable.
    Credit reaches one level.
    """
    unsourced = (source_counts(record.series) or {}).get(None, 0)
    return [
        Credit(source=source, series=None if named is None else named + unsourced)
        for source in input_evidence(inputs)
        for named in [_series_of(record.series, source.ref)]
    ]


def computed_sources(
    credits: Sequence[Credit],
    inputs: Sequence[InputVersion],
    words: Words,
    *,
    start: int = 0,
) -> ServedSources:
    """A computed version's sources: its credits, then each input. Credits are cut to `MAX_SOURCES`."""
    kept = _most_drawn(credits, room=MAX_SOURCES - start - len(inputs))
    entries = [
        source_entry(credit.source, series=credit.series, words=words, path=f"sources.{n}")
        for n, credit in enumerate(kept, start=start)
    ]
    entries.extend(
        input_source(version, words, path=f"sources.{n}")
        for n, version in enumerate(inputs, start=start + len(entries))
    )
    return ServedSources(entries=entries, cited=[credit.source for credit in kept])


def _most_drawn(credits: Sequence[Credit], *, room: int) -> list[Credit]:
    """Past `room`, keep the credits most groups draw on. Inputs are always served, since each links
    to the description that credits what is left out.
    """
    if len(credits) <= room:
        return list(credits)
    ranked = sorted(
        range(len(credits)),
        key=lambda n: -1 if credits[n].series is None else credits[n].series,
        reverse=True,
    )
    return [credits[n] for n in sorted(ranked[: max(room, 0)])]


def source_counts(series: SeriesFacts) -> dict[str | None, int] | None:
    if series.by_source_unit is None:
        return None
    counts: dict[str | None, int] = {}
    for count in series.by_source_unit:
        counts[count.source] = counts.get(count.source, 0) + count.series
    return counts


def recorded_sources(record: DescriptionRecord, refs: Sequence[str]) -> list[SourceEvidence]:
    recorded = {source.ref: source for source in record.evidence.sources}
    return [
        recorded.get(ref)
        or SourceEvidence(ref=ref, name=None, licence=None, downloaded=None, pipeline_steps=None)
        for ref in refs
    ]


def card_sources(
    record: DescriptionRecord, sources: Sequence[SourceEvidence], words: Words
) -> list[Wire]:
    return [
        source_entry(
            source, series=_series_of(record.series, source.ref), words=words, path=f"sources.{n}"
        )
        for n, source in enumerate(sources)
    ]


def source_entry(source: SourceEvidence, *, series: int | None, words: Words, path: str) -> Wire:
    return {
        "ref": source.ref,
        **words.source_label(source.ref, path, source.name),
        "publisher": words.known(_publisher(source.ref, words.vocabulary), f"{path}.publisher"),
        "licence": words.known(source.licence, f"{path}.licence"),
        "series": words.known(series, f"{path}.series"),
        "documentation": documentation_link(source.ref),
    }


PLACE_PROPERTY: Final = "observationAbout"
_PLACE = RoleNoun(singular="place", plural="places", preposition="in")


def _place_noun(places: Collection[str]) -> RoleNoun | None:
    return (
        COUNTRY_NOUN if places and all(each.startswith(COUNTRY_PREFIX) for each in places) else None
    )


def _all_values(dimension: DimensionFacts) -> list[str]:
    return [] if dimension.partial else [each.value for each in dimension.values or ()]


def party_nouns(records: Iterable[DescriptionRecord], vocabulary: Vocabulary) -> PartyNouns:
    """The noun of each role several parties fill, per content version."""
    nouns: dict[str, dict[str, RoleNoun | None]] = {}
    for record in records:
        variables = record.variables
        dimensions = () if variables is None else variables.dimensions or ()
        held = {each.property: _all_values(each) for each in dimensions}
        counts = record.series.entities_by_role
        if counts is not None:
            roles = [count.role for count in counts if count.entities > 1]
        elif held:
            roles = [prop for prop in held if prop == PLACE_PROPERTY or axis_for_role(prop)]
        else:
            continue
        wording = vocabulary.roles(None if variables is None else variables.family)
        nouns[str(record.content_version)] = {
            role: wording.noun(axis)
            if (axis := axis_for_role(role)) is not None
            else _place_noun(held.get(role, ()))
            for role in roles
        }
    return nouns


def party_counts(records: Iterable[DescriptionRecord], vocabulary: Vocabulary) -> PartyCounts:
    return {
        str(record.content_version): {
            count.role: (
                count.entities,
                vocabulary.roles(
                    None if record.variables is None else record.variables.family
                ).noun(axis),
            )
            for count in counts
            if (axis := axis_for_role(count.role)) is not None
        }
        for record in records
        if (counts := record.series.entities_by_role) is not None
    }


def documentation_link(ref: str) -> str:
    return source_documentation_path(ref)


def source_name(source: SourceEvidence, words: Words) -> str:
    return words.source_name(source.ref, source.name) or UNNAMED_SOURCE


def _publisher(source: str, vocabulary: Vocabulary) -> str | None:
    if (short := vocabulary.publisher(source)) is not None:
        return short
    facts = vocabulary.sources.get(source)
    if facts is None or facts.publisher is None:
        return None
    return named_source(facts.publisher, vocabulary.label(facts.publisher))


def _series_of(series: SeriesFacts, source: str) -> int | None:
    """How many groups `source` serves, `None` for a composite over several tables."""
    if series.by_source_unit is None:
        return None
    total = 0
    for count in series.by_source_unit:
        tables = () if count.source is None else provenance_datasets(count.source)
        if source not in tables:
            continue
        if len(tables) > 1:
            return None
        total += count.series
    return total


def dataset_freshness(record: DescriptionRecord, words: Words) -> Wire:
    """How current the version is. Over several sources a date is the earliest, and unknown when any
    is.
    """
    downloads = source_downloads(record.evidence.sources, words)
    return {
        "prepared": record.evidence.prepared.isoformat(),
        **latest(record.series, words),
        "source_release": words.known(record.evidence.source_release, "freshness.source_release"),
        **downloads.served(words),
        **status(record.series.status, words),
    }


@dataclass(frozen=True, slots=True)
class SourceDownloads:
    at_mint: str | None
    since: str | None
    next_release: str | None

    def served(self, words: Words) -> Wire:
        return {
            "source_downloaded_at_mint": words.known(
                self.at_mint, "freshness.source_downloaded_at_mint"
            ),
            "source_downloaded_since": self.since,
            "next_release": words.known(self.next_release, "freshness.next_release"),
        }


def source_downloads(sources: Sequence[SourceEvidence], words: Words) -> SourceDownloads:
    """When `sources` were downloaded, by the latest download their documents record, and their next
    release. Over several sources a date is the earliest, and unknown when any is.
    """
    documents = [words.vocabulary.sources.get(source.ref) for source in sources]
    at_mint = _earliest(
        [source.downloaded.isoformat() if source.downloaded else None for source in sources], _DATE
    )
    today = _earliest([doc.last_downloaded if doc else None for doc in documents], _DATE)
    if today is None:
        words.gap("freshness.source_downloaded_since")
    return SourceDownloads(
        at_mint=at_mint,
        since=today if today is not None and (at_mint is None or today > at_mint) else None,
        next_release=_earliest(
            [doc.next_release if doc else None for doc in documents], _PARTIAL_DATE
        ),
    )


def _earliest(dates: Sequence[str | None], form: re.Pattern[str]) -> str | None:
    known = [date for date in dates if date is not None and form.match(date)]
    if not known or len(known) < len(dates):
        return None
    return min(known)


STATES_PARTIAL_PERIODS: Final = "partial_periods" in description_schema()["$defs"]["freshness"].get(
    "properties", {}
)
"""A schema without `partial_periods` must validate every served description."""


def partial_periods(
    marked: Sequence[Mapping[str, object]] | None, record: DescriptionRecord, words: Words
) -> Wire:
    """`freshness.partial_periods`: `[]` when the record marks none, `null` when there is no record."""
    if not STATES_PARTIAL_PERIODS:
        return {}
    if marked is None:
        if words.v2:
            words.gap("freshness.partial_periods")
        return {"partial_periods": None}
    pairs = sorted(
        {
            (str(entry["source"]), str(entry["partial_period"]))
            for entry in marked
            if entry.get("status") == "partial"
        }
    )
    stored = {source.ref: source.name for source in record.evidence.sources}
    return {
        "partial_periods": [
            {
                "source": {
                    "ref": source,
                    **words.source_label(
                        source,
                        f"freshness.partial_periods.{n}.source",
                        stored.get(source),
                    ),
                },
                "period": period,
            }
            for n, (source, period) in enumerate(pairs[:MAX_SOURCES])
        ]
    }


def latest(series: SeriesFacts, words: Words) -> Wire:
    return {
        "latest_period": words.known(series.latest_period, "freshness.latest_period"),
        "series_reaching_it": words.known(
            series.series_reaching_latest, "freshness.series_reaching_it"
        ),
    }


def status(counts: StatusCounts, words: Words) -> Wire:
    return {
        "estimated_values": words.known(counts.estimated, "freshness.estimated_values"),
        "provisional_values": words.known(counts.provisional, "freshness.provisional_values"),
    }


def drawn_freshness(selection: SelectionFacts, words: Words) -> Wire:
    """The drawn groups' latest period and status counts. One unknown count makes the sum unknown."""
    ends = [series.last_period for series in selection.series if series.last_period is not None]
    newest = max(ends) if ends else None
    return {
        "latest_period": words.known(newest, "freshness.latest_period"),
        "series_reaching_it": words.known(
            sum(end == newest for end in ends) if newest is not None else None,
            "freshness.series_reaching_it",
        ),
        **status(
            StatusCounts(
                estimated=_sum([series.status.estimated for series in selection.series]),
                provisional=_sum([series.status.provisional for series in selection.series]),
            ),
            words,
        ),
    }


def _sum(counts: Sequence[int | None]) -> int | None:
    if any(count is None for count in counts):
        return None
    return sum(count for count in counts if count is not None)


def unserved(stated: Sequence[Mapping[str, Any]], served: Sequence[Wire]) -> list[Wire]:
    """Each of `stated` that is not among `served`, once."""
    fresh: list[Wire] = []
    for each in stated:
        if each not in served and each not in fresh:
            fresh.append(dict(each))
    return fresh


def caveats(
    facts: Sequence[CaveatFact],
    words: Words,
    *,
    steps: Sequence[Step],
    grain: str | None,
    drawn_entities: Collection[str] = (),
    opening: Sequence[Wire] = (),
    card: CardFacts | None = None,
    codes: Sequence[str | None] = (),
) -> list[Wire]:
    """`opening`, then each caveat with labelled references and its sentence.

    At most `CAVEATS_MAX` are served. With `card`, a caveat a warning also states is stated once.
    """
    served: list[Wire] = list(opening[:CAVEATS_MAX])
    for fact, code in zip(facts, codes or [None] * len(facts), strict=True):
        if len(served) == CAVEATS_MAX:
            break
        if card is not None and (stated := card.warnings.get(code or fact.kind)):
            served.extend(unserved(stated, served)[: CAVEATS_MAX - len(served)])
            continue
        entities, count = fact.entities, fact.count
        if len(entities) > CAVEAT_ENTITIES_MAX:
            count = max(count or 0, len(entities))
            entities = sorted(entities, key=lambda ref: ref not in drawn_entities)
            entities = entities[:CAVEAT_ENTITIES_MAX]
        # The gaps of an `/api` card count its caveats from the end of `opening`.
        path = f"caveats.{len(served) - (len(opening) if card is None else 0)}"
        caveat: Wire = {"kind": fact.kind}
        if fact.series:
            caveat["series"] = [
                words.ref(ref, f"{path}.series.{n}") for n, ref in enumerate(fact.series)
            ]
        if entities:
            caveat["entities"] = [
                words.ref(ref, f"{path}.entities.{n}") for n, ref in enumerate(entities)
            ]
        if fact.periods:
            caveat["periods"] = list(fact.periods)
        if fact.step is not None:
            caveat["step"] = fact.step
        if count is not None:
            caveat["count"] = count
        if fact.reason is not MISSING:
            caveat["reason"] = fact.reason
        caveat["text"] = caveat_text(
            caveat,
            steps=steps,
            vocabulary=words.vocabulary,
            grain=grain,
            family=words.family,
            parties=words.parties,
        )
        if card is not None:
            caveat["severity"] = card.severity(fact.kind)
        served.append(caveat)
    return served


def version_link(id: str, content_version: str) -> str:
    return f"/v2/datasets/{id}/versions/{content_version}"
