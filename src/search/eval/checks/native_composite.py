"""Independent row evidence for annual composite reads with unambiguous source facets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dfo_apis.stores.specs.definition_plan import definition_plan
from dfo_apis.stores.specs.runtime import registry_projection
from dfo_data_tools.indexes.code_index.model.composites import (
    ComponentIdentity,
    component_identities,
    composite_ref,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.materialise.run.composite import (
    ComponentYears,
    bound_roles,
    component_reads,
    family_variables,
    read_table_years,
    stacked_years,
    window_include,
)
from dfo_data_tools.platform.vocabulary.roles import role_key_axis


class CompositeUnproven(ValueError):
    """The release cannot identify a unique row count for this composite."""


# Bound the amount of annual evidence retained by a single part.
_MAX_SERIES = 4096
_MAX_ROWS = 100_000

type _Cell = tuple[str, str, int]


@dataclass(frozen=True)
class _ComponentRows:
    members: frozenset[str]
    roles: tuple[str, ...]
    rows: frozenset[tuple[str, _Cell]]
    units: frozenset[str | None]
    methods: frozenset[str | None]


def _years(mask: int, epoch: int) -> Iterator[int]:
    while mask:
        first = mask & -mask
        yield epoch + first.bit_length() - 1
        mask ^= first


def _read_component(
    coverage: CoverageIndex,
    code_index: CodeIndex,
    component: ComponentIdentity,
    variables: Sequence[str],
    *,
    cut: bool,
) -> _ComponentRows:
    identity = component.identity
    bound = bound_roles(identity)
    entities = identity.get("entities", {})
    opened = identity.get("open_roles", [])
    if (
        not isinstance(entities, Mapping)
        or not isinstance(opened, list)
        or any(
            not isinstance(role, str) or role_key_axis(role) is None
            for role in (*entities, *opened)
        )
    ):
        raise CompositeUnproven("component has a dimension outside the coverage index")
    names = {coverage.role_names.get(member) for member in variables}
    if len(names) != 1 or None in names:
        raise CompositeUnproven("component members lack one proved set of dimensions")
    (role_names,) = names
    assert role_names is not None
    if (
        not role_names.declared
        or (role_names.donor is not None and role_key_axis(role_names.donor) != "origin")
        or (
            role_names.recipient is not None
            and role_key_axis(role_names.recipient) != "destination"
        )
    ):
        raise CompositeUnproven("component dimensions are not coverage parties")
    present = {"donor": role_names.donor is not None, "recipient": role_names.recipient is not None}
    if set(bound) - {role for role, exists in present.items() if exists}:
        raise CompositeUnproven("component binds a dimension its members do not declare")
    if cut and any(exists and role not in bound for role, exists in present.items()):
        raise CompositeUnproven("component party-total cut needs exact retained parties")

    window = identity.get("requested_window")
    if not isinstance(window, Mapping):
        raise CompositeUnproven("component has no readable period window")
    first = window.get("start_year")
    last = window.get("end_year")
    if any(value is not None and type(value) is not int for value in (first, last)):
        raise CompositeUnproven("component has invalid period bounds")
    pair_roles = ("recipient", "donor")
    with component_reads(identity):
        pair_count = coverage.pair_count(variables=variables, bound=bound, pair_roles=pair_roles)
        if not 0 < pair_count <= _MAX_SERIES:
            raise CompositeUnproven("component series are missing or exceed the proof limit")
        pairs = coverage.pair_facet_candidates(
            variables=variables, bound=bound, pair_roles=pair_roles
        )
        seen: dict[str, str] = {}
        units: set[str | None] = set()
        methods: set[str | None] = set()
        for (variable, (recipient, donor)), facets in pairs.items():
            if (recipient != ABSENT_ENTITY, donor != ABSENT_ENTITY) != (
                present["recipient"],
                present["donor"],
            ):
                raise CompositeUnproven("component coverage drops or pools a party dimension")
            if len(facets) != 1:
                raise CompositeUnproven("component series has competing facets")
            (facet,) = facets
            meta = coverage.facet_metadata.get(facet.facet_id)
            if (
                meta is None
                or meta.provenance_id is None
                or code_index.dataset_of(meta.provenance_id) != component.recipe.dataset
                or meta.observation_period != "P1Y"
                or not facet.year_counts
                or any(count != 1 for count in facet.year_counts.values())
                or len(facet.year_counts) != facet.n_obs
            ):
                raise CompositeUnproven("component facet does not prove one annual row per cell")
            if seen.setdefault(variable, facet.facet_id) != facet.facet_id:
                raise CompositeUnproven(
                    "component's variable does not elect one facet across parties"
                )
            units.add(meta.unit)
            methods.add(meta.measurement_method)
        if seen.keys() != set(variables):
            raise CompositeUnproven("coverage is missing a component member's source rows")
        found = coverage.series_years(
            variables=variables,
            bound=bound,
            first_year=first,
            last_year=last,
            include=window_include(identity),
            admits=lambda member, facet: seen[member] == facet,
        )
    rows = set()
    if found is not None:
        if found.rows > _MAX_ROWS:
            raise CompositeUnproven("component annual rows exceed the proof limit")
        epoch = coverage.horizon.epoch_year
        for (variable, recipient, donor), mask in zip(found.keys(), found.year_bits(), strict=True):
            rows.update((variable, (recipient, donor, year)) for year in _years(mask, epoch))
    return _ComponentRows(
        frozenset(variables),
        role_names.declared,
        frozenset(rows),
        frozenset(units),
        frozenset(methods),
    )


def composite_row_count(
    definition: Mapping[str, Any], members: Sequence[str], coverage: CoverageIndex
) -> int:
    """Count proved annual cells under the stored definition's component reads.

    The output count and years never enter the evidence. Currency requests need separate
    rate and per-party omission evidence. Missing zero-fill templates cannot certify rows.
    """
    if definition.get("unit"):
        raise CompositeUnproven("conversion requires rates and retained rows")
    if type(definition.get("identity_version")) is not int or definition["identity_version"] != 2:
        raise CompositeUnproven("composite needs a native definition")
    plan = definition_plan(registry_projection(dict(definition), "2"))
    query = plan.query
    if query.get("requested_window", {}).get("kind", "all") not in {"all", "range"}:
        raise CompositeUnproven("component period election is unproved")
    if any(key not in {"provenance"} for key in query.get("facets", {})):
        raise CompositeUnproven("component facet selection is not proved for additional bindings")
    index = get_index()
    components = component_identities(index, query)
    ref = composite_ref(query)
    declaration = index.composite(ref) if ref else None
    if not components or declaration is None:
        raise CompositeUnproven("component definitions are unavailable")

    reads: list[_ComponentRows] = []
    years: list[ComponentYears] = []
    owned: set[str] = set()
    for component in components:
        if not plan.admits_dataset(component.recipe.dataset):
            raise CompositeUnproven("definition plan does not admit a component's dataset")
        variables = family_variables(index, component.identity)
        if not variables or owned.intersection(variables):
            raise CompositeUnproven("component membership is unresolved or overlaps")
        owned.update(variables)
        read = _read_component(
            coverage, index, component, variables, cut=plan.party_totals_left_out
        )
        reads.append(read)
        if declaration.kind == "stacked":
            years.append(
                ComponentYears(
                    table=read_table_years(index, coverage, component),
                    held=None
                    if component.recipe.zero_absent
                    else frozenset(cell[2] for _, cell in read.rows),
                )
            )
    if owned != set(members) or len(members) != len(owned):
        raise CompositeUnproven("named membership does not prove every component's members")
    if len({read.roles for read in reads}) != 1:
        raise CompositeUnproven("components do not prove the same role dimensions")
    kept = stacked_years(years) if years else None
    cells: set[_Cell] = set()
    count = 0
    for component, read in zip(components, reads, strict=True):
        retained = {cell for _, cell in read.rows if kept is None or cell[2] in kept}
        cells.update(retained)
        if not component.recipe.zero_absent:
            count += sum(kept is None or cell[2] in kept for _, cell in read.rows)
    for component, read in zip(components, reads, strict=True):
        if not component.recipe.zero_absent:
            continue
        if (
            {member for member, _ in read.rows} != read.members
            or len(read.methods) != 1
            or None in read.methods
            or len(set().union(*(item.units for item in reads))) != 1
            or None in read.units
        ):
            raise CompositeUnproven("zero-fill templates or units are not proved")
        count += len(read.members) * len(cells)
    return count
