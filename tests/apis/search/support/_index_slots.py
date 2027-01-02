"""Slot keys of the fixture index's five-tuples. The code index decides a query's membership only
when its slot keys cover a row of one family, so test shapes and identities must have the same
keys.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.measure_election import shape_query, vocabulary_datasets
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.terms.identity import IdentityBindingUnbound, IdentitySlot
from dfo_apis.search.reading.matches.qualifier_lookup import (
    QualifierSpan,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    TextReading,
    read_by_vocabulary,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from search.engine.region.phase_rank_bind import (
    _match_query_qualifiers,
    _QueryQualifiers,
    _read_sources,
)


def index_slot_properties(
    *,
    population_type: str,
    measured_property: str,
    stat_type: str = "measuredValue",
    measurement_qualifier: str | None = None,
) -> list[str]:
    five_tuple = FiveTuple(
        population_type=population_type,
        measured_property=measured_property,
        stat_type=stat_type,
        measurement_qualifier=measurement_qualifier,
        measurement_denominator=None,
    )
    return sorted(get_index().families_by_five_tuple[five_tuple][0].properties)


def index_slot_keys(**five_tuple: str | None) -> tuple[SlotKeyDraft, ...]:
    return tuple(
        SlotKeyDraft(axis="how", property_dcid=prop, label=prop)
        for prop in index_slot_properties(**five_tuple)
    )


def crs_flow_slot_keys() -> tuple[SlotKeyDraft, ...]:
    return index_slot_keys(
        population_type="FinancialFlow", measured_property="amount", measurement_qualifier="Nominal"
    )


CRS = "provenance/OECDCreditorReportingSystem"
IATI = "dataset/InternationalAidTransparencyInitiative"


def dataset_flow_slot_keys(dataset: str) -> tuple[SlotKeyDraft, ...]:
    five_tuple = FiveTuple(
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier="Nominal",
        measurement_denominator=None,
    )
    (family,) = (
        family
        for family in get_index().families_by_five_tuple[five_tuple]
        if dataset in family.datasets
    )
    return tuple(
        SlotKeyDraft(axis="how", property_dcid=prop, label=prop)
        for prop in sorted(family.properties)
    )


def dataset_vocabulary(dataset: str) -> frozenset[str]:
    return frozenset(
        prop
        for families in get_index().families_by_five_tuple.values()
        for family in families
        if dataset in family.datasets
        for prop in family.properties
    )


def crs_vocabulary() -> frozenset[str]:
    return dataset_vocabulary(CRS)


def dataset_scopes(*datasets: str) -> dict[frozenset[str], tuple[str, ...]]:
    return {dataset_vocabulary(dataset): (dataset,) for dataset in datasets}


def unbound_index_slots(**five_tuple: str | None) -> list[IdentitySlot]:
    return [
        IdentitySlot(property=prop, binding=IdentityBindingUnbound())
        for prop in index_slot_properties(**five_tuple)
    ]


def query_for(shape: ShapeDraft, bound_values: Mapping[str, list[str]]) -> FamilyQuery:
    return shape_query(
        shape,
        [
            SlotBindingDraft(
                axis="how",
                property_dcid=prop,
                kind="value" if len(values) == 1 else "set",
                value_dcids=list(values),
            )
            for prop, values in bound_values.items()
        ],
        (),
    )


def query_qualifiers(
    variable: str,
    dropped_qualifier_phrases: Sequence[str] = (),
    *,
    query_text: str | None = None,
    qualifiers: Sequence[CodedQualifier] | None = None,
    vocabularies: Iterable[frozenset[str]],
    datasets: Mapping[frozenset[str], Collection[str]] | None = None,
) -> _QueryQualifiers:
    vocabularies = tuple(vocabularies)
    sources = _read_sources(
        variable,
        dropped_qualifier_phrases,
        query_text=query_text,
        vocabularies=vocabularies,
        datasets=datasets,
    )
    return _match_query_qualifiers(sources, qualifiers=qualifiers, vocabularies=vocabularies)


def read_text(
    text: str,
    index: CodeIndex,
    measure_index: MeasureIndex | None = None,
    *,
    vocabularies: Iterable[frozenset[str]] = (),
    datasets: Mapping[frozenset[str], Collection[str]] | None = None,
) -> TextReading:
    (reading,) = read_by_vocabulary(
        [text], index, measure_index, vocabularies=vocabularies, datasets=datasets
    )
    return reading


def own_variable_spans(
    variable: str, *shapes: ShapeDraft
) -> dict[frozenset[str], tuple[QualifierSpan, ...]]:
    scopes = vocabulary_datasets(shapes)
    reading = read_text(
        variable, get_index(), get_measure_index(), vocabularies=scopes, datasets=scopes
    )
    return {vocabulary: own.spans for vocabulary, own in reading.by_vocabulary.items()}
