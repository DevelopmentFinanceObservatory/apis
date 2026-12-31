"""How each base and UN System Provenance uses the model, from the resident origin catalogue.

The body has the shape `dataset_usage.build_usage` gives DFO's, with no graph read. It reads the
unscoped catalogue, so a request's source scope changes nothing. `facets` is always empty, since the
coverage index covers DFO data alone.

The body depends on the catalogue build and, through `Catalogue.held_arcs`, on the bound release, so
a cache keys it on both (`OriginUsageKey`, `CatalogueGeneration`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple

from dfo_apis.graph.schema.dataset_usage import (
    count_constraint_values,
    empty_facets,
    group_patterns,
)
from dfo_apis.graph.schema.schema_models import DatasetUsage, ProvenanceUsage, UsageTerm
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot, entry_ref
from dfo_data_tools.indexes.origin_catalogue.tables.families import VariableArcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from dfo_data_tools.platform.generation.registry import CacheRegistry, RegistrationHandle
from dfo_data_tools.platform.generation.stamp import GenerationStamp

type UsageOrigin = Literal["base", "un_system"]


class OriginUsageKey(NamedTuple):
    """`release` is the bound release's `served_content_key`. The cache stamps the catalogue build."""

    origin: UsageOrigin
    release: str


_TERM_PROPERTIES = (
    "populationType",
    "measuredProperty",
    "statType",
    "measurementQualifier",
    "measurementDenominator",
    "constraintProperties",
    "observationProperties",
)


class CatalogueGeneration:
    """A generation provider stamped with the bound catalogue's build, so a request bound to another
    build misses. `stamp` raises `CatalogueNotBound` when none is bound."""

    def __init__(self) -> None:
        self._registry = CacheRegistry()

    def stamp(self) -> GenerationStamp:
        return GenerationStamp(token=current_catalogue().build_id)

    def register(
        self,
        name: str,
        *,
        stats: Callable[[], Mapping[str, int]],
        clear: Callable[[], None],
    ) -> RegistrationHandle:
        return self._registry.register(name, stats=stats, clear=clear)

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _Read:
    """One variable. `pattern` names every declared constraint, `values` only those whose value the
    arcs resolve, and `targets` has the arcs that name the pattern's nodes."""

    pattern: StatVarRow
    values: StatVarRow
    denominator_unresolved: bool
    targets: tuple[UnArc, ...]


def _read(dcid: str, arcs: tuple[UnArc, ...]) -> _Read:
    read = VariableArcs(arcs)
    declared = sorted(set(read.declared_constraints()))
    values = {prop: read.value(prop) for prop in declared}
    resolved = {prop: found for prop, found in values.items() if found is not None}
    row = StatVarRow(
        dcid=dcid,
        population_type=read.value("populationType"),
        measured_property=read.value("measuredProperty") or "",
        stat_type=read.value("statType"),
        measurement_qualifier=read.qualifier(),
        measurement_denominator=read.value("measurementDenominator"),
        observation_properties=tuple(
            sorted(arc.dcid for arc in read.rows("observationProperties") if arc.dcid is not None)
        ),
        # The pattern reads only the names, so an unresolved constraint keeps its place there.
        constraint_properties={prop: found or "" for prop, found in values.items()},
    )
    return _Read(
        pattern=row,
        values=row
        if len(resolved) == len(values)
        else replace(row, constraint_properties=resolved),
        denominator_unresolved=read.denominator_unresolved(),
        targets=tuple(
            arc
            for prop in (*_TERM_PROPERTIES, *declared)
            for arc in read.rows(prop)
            if arc.dcid is not None
        ),
    )


type _Grouped = dict[str, list[_Read]]


def _group_base(catalogue: CatalogueSnapshot) -> _Grouped:
    grouped: _Grouped = defaultdict(list)
    for dcid, variable in sorted(catalogue.tables.base_variables.items()):
        provenances = [p for p in variable.provenances if catalogue.is_admitted(p)]
        arcs = catalogue.held_arcs(dcid) if provenances else None
        if not arcs:
            continue
        read = _read(dcid, arcs)
        for provenance in provenances:
            grouped[provenance].append(read)
    return grouped


def _group_un(catalogue: CatalogueSnapshot) -> _Grouped:
    """The UN variables under their agency's rows. `variable_provenances` scans every
    provenance row and answers alike for every variable of one id segment, so it is read once
    per segment."""
    grouped: _Grouped = defaultdict(list)
    by_segment: dict[str, list[str]] = {}
    for dcid, variable in sorted(catalogue.un.mirror.variables.items()):
        segment = dcid.removeprefix(UN_ID_PREFIX).split("/", 1)[0]
        provenances = by_segment.get(segment)
        if provenances is None:
            provenances = by_segment[segment] = [
                row.id
                for row in catalogue.variable_provenances(dcid)
                if catalogue.is_admitted(row.id)
            ]
        if not provenances:
            continue
        read = _read(dcid, variable.arcs)
        for provenance in provenances:
            grouped[provenance].append(read)
    return grouped


@dataclass(slots=True)
class _Term:
    names: list[str] = field(default_factory=list)
    types: set[str] = field(default_factory=set)


def _named_refs(usage: ProvenanceUsage) -> Iterable[str | None]:
    for pattern in usage.patterns:
        yield pattern.population_type
        yield pattern.measured_property
        yield pattern.stat_type
        yield pattern.measurement_qualifier
        yield pattern.measurement_denominator
        yield from pattern.constraint_properties
        yield from pattern.observation_properties
    for entry in usage.constraint_values:
        yield entry.property
        yield from (value.value for value in entry.values)


def _term_label(catalogue: CatalogueSnapshot, ref: str, arc_names: Iterable[str]) -> str | None:
    """The label a node read gives `ref`: from its own `name` arcs, else `arc_label`, else
    `arc_names`. `arc_label` answers the dcid for a node with no name, which is no label here."""
    variable = catalogue.un_variable(ref)
    own = variable.arcs if variable is not None else catalogue.held_arcs(ref)
    if own is not None:
        return display_name((arc.value for arc in own if arc.property == "name" and arc.value), ref)
    if catalogue.arc_target(ref) is not None:
        label = catalogue.arc_label(ref)
        return None if label == ref else label
    return display_name(arc_names, ref)


def _terms(
    catalogue: CatalogueSnapshot, provenances: list[ProvenanceUsage], reads: Iterable[_Read]
) -> list[UsageTerm]:
    named = {ref for usage in provenances for ref in _named_refs(usage) if ref}
    found: dict[str, _Term] = defaultdict(_Term)
    for read in reads:
        for arc in read.targets:
            if arc.dcid in named:
                term = found[arc.dcid]
                if arc.name:
                    term.names.append(arc.name)
                term.types.update(arc.types)
    return [
        UsageTerm(ref=ref, label=_term_label(catalogue, ref, term.names), types=sorted(term.types))
        for ref, term in sorted(found.items())
    ]


def build_origin_usage(catalogue: CatalogueSnapshot, origin: UsageOrigin) -> DatasetUsage:
    """Reads the bound graph release, and raises `ReleaseNotBound` when none is."""
    grouped = _group_base(catalogue) if origin == "base" else _group_un(catalogue)
    provenances: list[ProvenanceUsage] = []
    for ref, reads in sorted(grouped.items()):
        row = catalogue.provenance(ref)
        facts = catalogue.dataset_facts(entry_ref(row)) if row is not None else None
        provenances.append(
            ProvenanceUsage(
                ref=ref,
                label=row.name or None if row is not None else None,
                description=facts.description if facts is not None else None,
                stat_var_count=len(reads),
                patterns=group_patterns(
                    (read.pattern for read in reads),
                    unresolved_denominators={
                        read.pattern.dcid for read in reads if read.denominator_unresolved
                    },
                ),
                constraint_values=count_constraint_values(read.values for read in reads),
                facets=empty_facets(),
            )
        )
    reads = (read for group in grouped.values() for read in group)
    return DatasetUsage(provenances=provenances, terms=_terms(catalogue, provenances, reads))


__all__ = ["CatalogueGeneration", "OriginUsageKey", "UsageOrigin", "build_origin_usage"]
