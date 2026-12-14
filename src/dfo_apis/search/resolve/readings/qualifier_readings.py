"""Choose a span's code or measure reading by the shape it is read against.

A span such as "PPP" names a CRS purpose code and a price basis (`QualifierReadings`).
Text cannot choose between them, and a shape can: the reading the shape includes is the
one the query meant for it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

from dfo_apis.search.binding.bind_repair import label_named_in_text
from dfo_apis.search.families.series_declarations import declared_measurement_qualifier
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_families import (
    MEASURE_AXIS_DRAFT_FIELDS,
    index_carries_shape,
    shape_carries_measure_value,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.qualifier_lookup import (
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    match_qualifier_readings,
)
from dfo_apis.search.resolve.readings.place_spans import place_spans, readings_outside_places
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index


def shape_carries_measure_match(shape: ShapeDraft, match: QualifierMatch) -> bool:
    """Whether `shape` includes the measure value `match` names, in any spelling of its reading.

    Index rows decide for a shape the index includes. Otherwise the shape's five-tuple
    field controls the decision, and a constraint axis, which only index rows state, is not included. A UN
    indicator asserts no measurementQualifier, so the price basis the origin registry declares
    for it stands alone (`declared_measurement_qualifier`): UNIDO's constant-2015
    indicator includes RealValue, which "constant US dollars" names.
    """
    index = get_index()
    measure_index = get_measure_index()
    (axis,) = (axis for axis in measure_index.axes if axis.axis == match.code_system)
    reading = measure_index.reading_set(match.code_dcid)
    if index_carries_shape(shape, index):
        return any(shape_carries_measure_value(shape, index, axis, value) for value in reading)
    if axis.kind != "shape":
        return False
    return _carried_measure_value(shape, axis.axis) in reading


def _carried_measure_value(shape: ShapeDraft, axis: str) -> str | None:
    """The value `shape`'s five-tuple states on the measure axis `axis`, the origin
    registry's declared price basis standing for a UN indicator' measurementQualifier
    (`declared_measurement_qualifier`), `None` when it states none."""
    carried = getattr(shape, MEASURE_AXIS_DRAFT_FIELDS[axis])
    if carried is None and axis == "measurementQualifier":
        return declared_measurement_qualifier(shape)
    return carried


def shape_reads_measure_axis(shape: ShapeDraft, axis: str) -> bool:
    """Whether `shape` states a value on the measure axis `axis` (`_carried_measure_value`).
    A shape that states none sums over the axis."""
    return _carried_measure_value(shape, axis) is not None


def bound_value_reads_measure(
    shape: ShapeDraft, match: QualifierMatch, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether a value bound on `shape` reads the measure value `match` names.

    A constraint outside the measure axes can state a measure reading: IMF WEO's
    `currencyConversionBasis = PurchasingPowerParityRate` ("purchasing power parity rate")
    is the PPP reading of an indicator whose measurementQualifier is `Nominal`. A bound value
    reads `match` when its graph label names, as whole words, the label of a value in
    `match`'s reading. Synonyms stay out because short ones such as "real" name other
    things inside a label ("real estate").
    """
    measure_index = get_measure_index()
    reading = measure_index.reading_set(match.code_dcid)
    texts = [
        row.label
        for row in measure_index.values
        if row.axis == match.code_system and row.dcid in reading
    ]
    value_labels = shape.value_labels or {}
    bound_labels = [
        label
        for binding in bindings
        if binding.kind in ("value", "set")
        for value_dcid in binding.value_dcids
        if (label := value_labels.get(value_dcid)) is not None
    ]
    return any(label_named_in_text(text, label) for text in texts for label in bound_labels)


def answer_reads_measure(
    shape: ShapeDraft, match: QualifierMatch, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether an answer of `shape` read under `bindings` includes the measure value `match`
    names: its shape includes it (`shape_carries_measure_match`) or a bound value reads it
    (`bound_value_reads_measure`)."""
    return shape_carries_measure_match(shape, match) or bound_value_reads_measure(
        shape, match, bindings
    )


def reading_for_shape(readings: QualifierReadings, shape: ShapeDraft) -> QualifierMatch | None:
    """The one reading `shape` includes, or `None` when it includes both or neither.

    The code reading is included when the shape declares its code system as a constraint
    property, the test `_admit_qualifier_matches_against_elected_shape` applies to an
    ordinary match, among them a slot a breakdown decision left out
    (`ShapeDraft.omitted_slots`). The measure reading is included per
    `shape_carries_measure_match`.
    """
    declared = {
        slot.property_dcid for slot in shape.slot_keys if slot.property_dcid
    } | shape.omitted_slots
    carried = [
        match
        for match, carries in (
            (readings.code, readings.code.code_system in declared),
            (readings.measure, shape_carries_measure_match(shape, readings.measure)),
        )
        if carries
    ]
    return carried[0] if len(carried) == 1 else None


def match_query_readings(
    variable: str,
    dropped_qualifier_phrases: Sequence[str] = (),
    *,
    query_text: str | None = None,
    places: Iterable[str] = (),
    providers: Collection[str] = (),
) -> tuple[tuple[QualifierReadings, ...], frozenset[str]]:
    """Collect two-reading spans from `variable`, `query_text` and each dropped phrase.

    Sources are matched separately, as `_match_query_qualifiers` matches them. The second
    value has the normalised phrases of `variable` and `query_text` readings, and the
    raw-text path owns dropped phrases. A reading of `query_text` naming only some of the
    words of one of `places`, the part's place names, or all of the words of one of
    `providers`, those it directs to the origin end, is left out (`place_spans`).
    """
    index = get_index()
    measure_index = get_measure_index()
    owned = match_qualifier_readings(variable, index, measure_index)
    if query_text:
        owned += readings_outside_places(
            match_qualifier_readings(query_text, index, measure_index, located=True),
            place_spans(query_text, places, providers=providers),
        )
    readings = owned
    for phrase in dropped_qualifier_phrases:
        readings += match_qualifier_readings(phrase, index, measure_index)
    return (
        tuple(dict.fromkeys(readings)),
        frozenset(normalize(r.matched_text) for r in owned),
    )
