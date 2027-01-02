"""How each Provenance uses the model, from the code index, the coverage index and the graph.

The code index keys datasets, so a declared dataset of several Provenances is one entry whose facets
are the union of its members'.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import replace
from typing import NamedTuple, Protocol

from dfo_apis.graph.schema.schema_models import (
    DatasetUsage,
    ProvenanceUsage,
    SchemaConstraintValues,
    SchemaFacets,
    SchemaPattern,
    SchemaValueCount,
    ShapeField,
)
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from dfo_data_tools.indexes.statvar_members.types import FiveTuple

EXAMPLES_PER_PATTERN = 3

PROVENANCE_NODE_PROPERTIES: tuple[str, ...] = ("name", "description")

type ProvenanceNodes = Mapping[str, Mapping[str, tuple[str, ...]] | None]
"""Each Provenance's `PROVENANCE_NODE_PROPERTIES` values, `None` for a node the graph lacks."""


class ProvenanceCoverage(Protocol):
    @property
    def facet_metadata(self) -> Mapping[str, FacetMetadata]: ...

    @property
    def provenance_currencies(self) -> Mapping[str, frozenset[str]]: ...


SHAPE_FIELDS: tuple[ShapeField, ...] = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
"""In `FiveTuple`'s order. Each names a field of `FiveTuple`, `StatVarRow` and `SchemaPattern`."""


class _PatternKey(NamedTuple):
    shape: FiveTuple
    constraint_properties: tuple[str, ...]
    observation_properties: tuple[str, ...]


def _pattern_order(entry: tuple[_PatternKey, list[str]]) -> tuple[object, ...]:
    """Count descending, then the fields, a missing one before any value."""
    key, dcids = entry
    return (
        -len(dcids),
        *(getattr(key.shape, name) or "" for name in SHAPE_FIELDS),
        key.shape.denominator_unresolved,
        key.constraint_properties,
        key.observation_properties,
    )


def group_patterns(
    rows: Iterable[StatVarRow], *, unresolved_denominators: AbstractSet[str] | None = None
) -> list[SchemaPattern]:
    """Group `rows`, sorted by dcid, by shape, constraint names and observation properties.

    `unresolved_denominators` names the rows whose denominator the graph cannot resolve. Those
    rows get separate patterns. `None` means every denominator is resolved, as in the code index,
    and leaves the field out of the body.
    """
    members: dict[_PatternKey, list[str]] = defaultdict(list)
    for row in rows:
        shape = row_five_tuple(row)
        if unresolved_denominators is not None and row.dcid in unresolved_denominators:
            shape = replace(shape, denominator_unresolved=True)
        key = _PatternKey(
            shape=shape,
            constraint_properties=tuple(sorted(row.constraint_properties)),
            observation_properties=tuple(sorted(row.observation_properties)),
        )
        members[key].append(row.dcid)
    return [
        SchemaPattern(
            **{name: getattr(key.shape, name) for name in SHAPE_FIELDS},
            measurement_denominator_unresolved=(
                None if unresolved_denominators is None else key.shape.denominator_unresolved
            ),
            constraint_properties=list(key.constraint_properties),
            observation_properties=list(key.observation_properties),
            stat_var_count=len(dcids),
            examples=dcids[:EXAMPLES_PER_PATTERN],
        )
        for key, dcids in sorted(members.items(), key=_pattern_order)
    ]


def count_constraint_values(rows: Iterable[StatVarRow]) -> list[SchemaConstraintValues]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        for prop, value in row.constraint_properties.items():
            counts[prop][value] += 1
    return [
        SchemaConstraintValues(
            property=prop,
            values=[
                SchemaValueCount(value=value, stat_var_count=count)
                for value, count in sorted(counts[prop].items())
            ],
        )
        for prop in sorted(counts)
    ]


def _facets_by_dataset(
    coverage: ProvenanceCoverage, *, dataset_of: Callable[[str], str]
) -> dict[str, SchemaFacets]:
    units: dict[str, set[str]] = defaultdict(set)
    scaling: dict[str, set[str]] = defaultdict(set)
    methods: dict[str, set[str]] = defaultdict(set)
    periods: dict[str, set[str]] = defaultdict(set)
    currencies: dict[str, set[str]] = defaultdict(set)
    for provenance, held_currencies in coverage.provenance_currencies.items():
        currencies[dataset_of(provenance)].update(held_currencies)
    held: set[str] = set(currencies)
    for metadata in coverage.facet_metadata.values():
        if metadata.provenance_id is None:
            continue
        provenance = dataset_of(metadata.provenance_id)
        held.add(provenance)
        for field, values in (
            (metadata.unit, units),
            (metadata.scaling_factor, scaling),
            (metadata.measurement_method, methods),
            (metadata.observation_period, periods),
        ):
            if field is not None:
                values[provenance].add(field)
    return {
        provenance: SchemaFacets(
            units=sorted(units[provenance]),
            scaling_factors=sorted(scaling[provenance]),
            measurement_methods=sorted(methods[provenance]),
            observation_periods=sorted(periods[provenance]),
            currencies=sorted(currencies[provenance]),
        )
        for provenance in held
    }


def empty_facets() -> SchemaFacets:
    return SchemaFacets(
        units=[], scaling_factors=[], measurement_methods=[], observation_periods=[], currencies=[]
    )


def build_usage(
    *, code_index: CodeIndex, coverage: ProvenanceCoverage, nodes: ProvenanceNodes
) -> DatasetUsage:
    facets = _facets_by_dataset(coverage, dataset_of=code_index.dataset_of)
    provenances: list[ProvenanceUsage] = []
    for provenance, dcids in sorted(code_index.variables_by_provenance.items()):
        rows = [row for dcid in dcids if (row := code_index.statvar_by_dcid(dcid)) is not None]
        node = nodes.get(provenance) or {}
        provenances.append(
            ProvenanceUsage(
                ref=provenance,
                label=display_name(node.get("name", ()), provenance),
                description=min(node.get("description", ()), default=None),
                stat_var_count=len(rows),
                patterns=group_patterns(rows),
                constraint_values=count_constraint_values(rows),
                facets=facets.get(provenance) or empty_facets(),
            )
        )
    return DatasetUsage(provenances=provenances)


__all__ = [
    "EXAMPLES_PER_PATTERN",
    "PROVENANCE_NODE_PROPERTIES",
    "SHAPE_FIELDS",
    "ProvenanceCoverage",
    "ProvenanceNodes",
    "build_usage",
    "count_constraint_values",
    "empty_facets",
    "group_patterns",
]
