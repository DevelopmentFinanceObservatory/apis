"""Choose between a span's code reading and measure reading by the shape it is read against.

Text cannot choose ("PPP" is a CRS purpose and a price basis), so the reading the shape includes
wins.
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
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from search.engine.region.place_spans import place_spans, readings_outside_places


def shape_carries_measure_match(shape: ShapeDraft, match: QualifierMatch) -> bool:
    """Whether `shape` includes the measure value `match` names, in any spelling.

    Index rows decide for an indexed shape, else its five-tuple, which states no constraint axis. A
    UN indicator asserts no measurementQualifier, so its declared price basis stands in.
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
    carried = getattr(shape, MEASURE_AXIS_DRAFT_FIELDS[axis])
    if carried is None and axis == "measurementQualifier":
        return declared_measurement_qualifier(shape)
    return carried


def shape_reads_measure_axis(shape: ShapeDraft, axis: str) -> bool:
    """A shape that states no value on the axis sums over it."""
    return _carried_measure_value(shape, axis) is not None


def bound_value_reads_measure(
    shape: ShapeDraft, match: QualifierMatch, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether a value bound on `shape` reads the measure value `match` names.

    Constraints outside the measure axes can state one (IMF WEO's `currencyConversionBasis` states
    PPP). Only graph labels are matched: short synonyms such as "real" name other things ("real
    estate").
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
    return shape_carries_measure_match(shape, match) or bound_value_reads_measure(
        shape, match, bindings
    )


def reading_for_shape(readings: QualifierReadings, shape: ShapeDraft) -> QualifierMatch | None:
    """The one reading `shape` includes, or None when it includes both or neither. A slot a
    breakdown decision left out still counts as declared.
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
    """Two-reading spans from `variable`, `query_text` and each dropped phrase, matched separately.

    The second value has the normalised phrases of the `variable` and `query_text` readings only,
    since the raw-text path owns dropped phrases.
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
