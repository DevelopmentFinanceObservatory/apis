"""Derives a composite identity's component identities.

No reader takes a composite's provenance pin as a dataset: Search, its resubmit and the Datasets
mint call `component_identities` before any read, and `pinned_refs` refuses a composite ref, so a
reader that skips the derivation fails instead of reading a node nobody publishes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.measure_basis import edit_basis, with_slot
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    BILATERAL_SOURCES,
    ODA_FLOW,
    ODA_FLOW_SYSTEM,
    RolePopulation,
    destination_side,
)
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.model.types import (
    ComponentRecipe,
    ComponentRole,
    CompositeDeclaration,
    StatVarRow,
    YearPeriod,
)
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.platform.vocabulary.roles import FlowAccount, RoleAxis

_PROVENANCE = "provenance"
_PINNED_SHAPE = "stat_var"
_DESTINATION: RoleAxis = "destination"

DECLARED_COMPOSITES: Mapping[str, CompositeDeclaration] = {
    composite.provenance: composite for composite in COMPOSITES
}
STACKED_YEARS_RULE = 2
"""The version of the rule a stacked composite's served years follow. `composite_digest` includes
it, so bump it when a change alters which years or rows a stacked composite serves for unchanged
inputs.
"""


def components_sum(composite: CompositeDeclaration) -> bool:
    """Whether a groupby that drops `stat_var` adds different components into one cell: true for a
    stacked composite, whose components are parts of one total. The mint and Search both read
    this, so they cannot disagree.
    """
    return composite.kind == "stacked"


def components_splice(composite: CompositeDeclaration) -> bool:
    """Whether a groupby that drops `stat_var` splices: each cell takes the one component serving
    that year, and values from different components are never added. The mint and Search both read
    this.
    """
    return composite.kind == "spliced"


def reads_one_line(composite: CompositeDeclaration) -> bool:
    """Whether the composite has one component. The lines of several can end in different years,
    which matters for a `latest` window.
    """
    return len(composite.components) == 1


def _jsonable(value: object) -> object:
    if isinstance(value, frozenset | set):
        return sorted(str(item) for item in value)
    raise TypeError(f"cannot digest {type(value).__name__}")


def composite_digest(composite: CompositeDeclaration, *, index: CodeIndex) -> str:
    """`sha256:` digest of what a run composes `composite` from.

    A recipe's `destinations` is left out when None, so composites without one digest as before.
    Bound destinations digest the members and total of their population in `index`, so a release
    that moves a party across sides moves the digest. Raises `PopulationUnavailable`.
    """
    declaration = dataclasses.asdict(composite)
    for component in cast("list[dict[str, object]]", declaration["components"]):
        if component["destinations"] is None:
            del component["destinations"]
    payload: dict[str, object] = {"composite": declaration}
    if composite.kind == "stacked":
        payload["stacked_years_rule"] = STACKED_YEARS_RULE
    if any(component.basis is not None for component in composite.components):
        payload["basis_measures"] = [dataclasses.asdict(row) for row in BASIS_MEASURES]
        payload["oda_flow"] = [ODA_FLOW_SYSTEM, ODA_FLOW]
    bound = sorted(
        {
            (recipe.dataset, recipe.destinations)
            for recipe in composite.components
            if recipe.destinations is not None
        }
    )
    if bound:
        populations = [
            destination_population(index, dataset, composite=composite.provenance)
            for dataset, _side in bound
        ]
        payload["destination_population"] = [
            [dataset, population.side, list(population.members), population.total]
            for (dataset, _side), population in zip(bound, populations, strict=True)
        ]
    encoded = json.dumps(payload, sort_keys=True, default=_jsonable).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def declared_composite_digest(provenance: str, *, index: CodeIndex) -> str | None:
    composite = DECLARED_COMPOSITES.get(provenance)
    return composite_digest(composite, index=index) if composite is not None else None


class CompositeNotServable(ValueError):
    """A composite identity whose components cannot be derived.

    `ref` is the composite's provenance and `pointer` the identity member at fault. `refs` names the
    destinations off the component's side and `key` their `entities` key, both empty or None for
    other refusals.
    """

    def __init__(
        self,
        message: str,
        *,
        ref: str,
        pointer: str,
        refs: tuple[str, ...] = (),
        key: str | None = None,
    ) -> None:
        self.ref = ref
        self.pointer = pointer
        self.refs = refs
        self.key = key
        super().__init__(message)


UnclassifiedIn = Literal["code_index", "coverage"]


@dataclass(frozen=True)
class UnclassifiedDestinations:
    """Destinations of `dataset` that `destination_side` cannot place, because graph types or
    declarations have drifted. The population is unavailable while any exists, since listing its
    members would silently leave them out.

    `unlisted` names variables whose recipients coverage cannot list, which also fails the
    population closed. `destinations` is then empty.
    """

    dataset: str
    destinations: tuple[str, ...]
    found_in: UnclassifiedIn
    unlisted: tuple[str, ...] = ()

    def message(self) -> str:
        if self.unlisted:
            return (
                f"coverage lists no recipients of {self.dataset} for the population variables "
                f"{list(self.unlisted)!r}"
            )
        where = "publishes" if self.found_in == "code_index" else "holds coverage of"
        return f"{self.dataset} {where} destinations on no side: {list(self.destinations)!r}"


class PopulationUnavailable(CompositeNotServable):
    """A server fault: the population a component reads is unavailable. A handler of
    `CompositeNotServable` that treats every refusal as the caller's fault must catch this first.
    """

    def __init__(self, unclassified: UnclassifiedDestinations, *, ref: str) -> None:
        self.unclassified = unclassified
        super().__init__(unclassified.message(), ref=ref, pointer=f"/facets/{_PROVENANCE}")


class CompositeProvenanceRead(ValueError):
    """A provenance pin that binds a composite was read as a dataset."""


@dataclass(frozen=True)
class ComponentIdentity:
    """One component of a composite identity. `identity` reads the component's table alone.

    `populations` maps each `entities` key bound to a population in place of the caller's named
    destinations. A reader of rows reads `identity` alone, while a reader of the names the caller
    asked for treats such a key as open within its population.
    """

    role: ComponentRole
    recipe: ComponentRecipe
    identity: Mapping[str, object]
    populations: Mapping[str, RolePopulation] = field(default_factory=dict)


@dataclass(frozen=True)
class TableIdentity:
    identity: Mapping[str, object]
    populations: Mapping[str, RolePopulation] = field(default_factory=dict)


def composite_ref(identity: Mapping[str, object]) -> str | None:
    """The declared composite `identity`'s provenance facet binds, or `None`.

    Raises `CompositeNotServable` for a composite named in a provenance set, which would read as an
    election among the set's tables.
    """
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets") or {})
    binding = facets.get(_PROVENANCE, {})
    ref = binding.get("ref")
    if isinstance(ref, str):
        return ref if ref in DECLARED_COMPOSITES else None
    refs = cast("Sequence[str]", binding.get("refs", ()))
    named = [ref for ref in refs if ref in DECLARED_COMPOSITES]
    if named:
        raise CompositeNotServable(
            f"provenance set {list(refs)!r} names the composite "
            f"{named[0]!r}, which is bound as a value alone",
            ref=named[0],
            pointer=f"/facets/{_PROVENANCE}",
        )
    return None


def binds_composite(identity: Mapping[str, object]) -> bool:
    """Includes a composite in a provenance set, which deriving its components then refuses."""
    try:
        return composite_ref(identity) is not None
    except CompositeNotServable:
        return True


def provenance_datasets(ref: str) -> tuple[str, ...]:
    composite = DECLARED_COMPOSITES.get(ref)
    if composite is None:
        return (ref,)
    return tuple(dict.fromkeys(recipe.dataset for recipe in composite.components))


def provenance_account(index: CodeIndex, ref: str) -> FlowAccount | None:
    """`None` also when the datasets of `ref` declare different accounts."""
    accounts = {
        index.datasets[dataset].account
        for dataset in provenance_datasets(ref)
        if dataset in index.datasets
    }
    return accounts.pop() if len(accounts) == 1 else None


def refuse_composite_refs(refs: Sequence[str]) -> None:
    named = [ref for ref in refs if ref in DECLARED_COMPOSITES]
    if named:
        raise CompositeProvenanceRead(
            f"provenance {named[0]!r} is a composite; read its components "
            "(dfo_data_tools.indexes.code_index.model.composites.component_identities) "
            "instead of the pin"
        )


def component_identities(
    index: CodeIndex, identity: Mapping[str, object]
) -> tuple[ComponentIdentity, ...] | None:
    """The component identities of a composite `identity` in declaration order, or `None`.

    Slots stay sorted by property. A component that binds destinations reads its dataset's
    population: an open destination binds the members, a named one passes unless published off the
    population's side, and an omitted one binds the total.

    Raises `CompositeNotServable`, including `PopulationUnavailable`.
    """
    ref = composite_ref(identity)
    if ref is None:
        return None
    declaration = index.composite(ref)
    if declaration is None:
        raise CompositeNotServable(
            f"the code index serves no component table of composite {ref!r}",
            ref=ref,
            pointer=f"/facets/{_PROVENANCE}",
        )
    shape = cast("Mapping[str, object]", identity.get("shape", {}))
    if shape.get("kind") == _PINNED_SHAPE:
        raise CompositeNotServable(
            f"composite {ref!r} composes described identities; a pinned StatVar has no components",
            ref=ref,
            pointer="/shape",
        )
    window = cast("Mapping[str, object]", identity.get("requested_window", {"kind": "all"}))
    components: list[ComponentIdentity] = []
    for recipe in declaration.components:
        clipped = clipped_window(window, recipe.periods)
        if clipped is None:
            continue
        derived, populations = _derived_identity(index, identity, recipe, ref=ref)
        components.append(
            ComponentIdentity(
                role=recipe.role,
                recipe=recipe,
                identity={**derived, "requested_window": clipped},
                populations=populations,
            )
        )
    if not components:
        raise CompositeNotServable(
            f"the requested window reaches none of composite {ref!r}'s component periods",
            ref=ref,
            pointer="/requested_window",
        )
    return tuple(components)


def table_identity(index: CodeIndex, identity: Mapping[str, object]) -> TableIdentity:
    """The identity a reader of one table's family reads: for a composite, that of its first derived
    component, and otherwise `identity` itself.

    The read includes only the first component's rows, so a party that appears only in another
    component is missing. A reader counting what the composite serves must read
    `component_identities`. Raises what `component_identities` raises.
    """
    components = component_identities(index, identity)
    if components is None:
        return TableIdentity(identity=identity)
    read = without_composite(identity)
    first = components[0]
    if first.recipe.destinations is None:
        return TableIdentity(identity=read)
    roles = ("entities", "open_roles")
    bound = {key: value for key, value in read.items() if key not in roles}
    bound.update({key: first.identity[key] for key in roles if key in first.identity})
    return TableIdentity(identity=bound, populations=first.populations)


def component_of(composite: CompositeDeclaration, row: StatVarRow) -> ComponentRole | None:
    """`None` when no component or more than one serves the row. DAC2a's inclusive composite reads
    both components from DAC2a, and only the aid type each binds tells its rows apart.
    """
    roles = [
        recipe.role
        for recipe in composite.components
        if recipe.dataset in row.datasets
        and _recipe_measure(recipe) in (None, row.measured_property)
        and all(row.constraint_properties.get(prop) == code for prop, code in recipe.bind.items())
    ]
    return roles[0] if len(roles) == 1 else None


def _recipe_measure(recipe: ComponentRecipe) -> str | None:
    return recipe.basis[0] if recipe.basis is not None else recipe.measured_property


def without_composite(identity: Mapping[str, object]) -> Mapping[str, object]:
    if composite_ref(identity) is None:
        return identity
    facets = {
        axis: binding
        for axis, binding in cast("Mapping[str, object]", identity["facets"]).items()
        if axis != _PROVENANCE
    }
    stripped = {key: value for key, value in identity.items() if key != "facets"}
    return {**stripped, "facets": facets} if facets else stripped


def _derived_identity(
    index: CodeIndex, identity: Mapping[str, object], recipe: ComponentRecipe, *, ref: str
) -> tuple[dict[str, object], Mapping[str, RolePopulation]]:
    derived = dict(without_composite(identity))
    populations = _bind_destinations(index, derived, recipe=recipe, ref=ref)
    if recipe.provenance is not None:
        facets = dict(cast("Mapping[str, object]", derived.get("facets", {})))
        facets[_PROVENANCE] = {"state": "value", "ref": recipe.provenance}
        derived["facets"] = facets
    if recipe.basis is not None:
        measured_property, netting_basis = recipe.basis
        derived = edit_basis(
            derived, measured_property=measured_property, netting_basis=netting_basis
        )
    elif recipe.measured_property is not None:
        shape = cast("Mapping[str, object]", derived["shape"])
        derived["shape"] = {**shape, "measured_property": recipe.measured_property}
    slots = list(cast("Sequence[Mapping[str, object]]", derived.get("slots", ())))
    for position, slot in enumerate(slots):
        binding = cast("Mapping[str, object]", slot["binding"])
        if slot["property"] in recipe.drop_unbound and binding.get("state") != "unbound":
            raise CompositeNotServable(
                f"composite {ref!r} serves no {slot['property']!r} binding: its "
                f"{recipe.role} component's rows do not declare it",
                ref=ref,
                pointer=f"/slots/{position}",
            )
    slots = [slot for slot in slots if slot["property"] not in recipe.drop_unbound]
    for prop, code in sorted(recipe.bind.items()):
        slots = with_slot(slots, {"property": prop, "binding": {"state": "value", "ref": code}})
    derived["slots"] = sorted(slots, key=lambda slot: cast(str, slot["property"]))
    return derived, populations


def _bound_datasets() -> frozenset[str]:
    return frozenset(
        recipe.dataset
        for composite in COMPOSITES
        for recipe in composite.components
        if recipe.destinations is not None
    )


@dataclass(frozen=True)
class _Classified:
    population: RolePopulation | None
    unclassified: tuple[str, ...]


@per_index
def _classified(index: CodeIndex) -> Mapping[str, _Classified]:
    sources = {source.dataset: source for source in BILATERAL_SOURCES}
    classified: dict[str, _Classified] = {}
    for dataset in sorted(_bound_datasets()):
        source = sources.get(dataset)
        if source is None:
            raise LookupError(
                f"a composite component binds the destinations of {dataset!r}, which no "
                "BILATERAL_SOURCES row declares"
            )
        members: list[str] = []
        named: set[str] = set()
        unclassified: list[str] = []
        for dcid, row in index.parties.items():
            if not row.publishes(_DESTINATION, (dataset,)):
                continue
            side = destination_side(row, datasets=(dataset,), index=index)
            if side is None:
                unclassified.append(dcid)
            elif side == "bilateral":
                named.add(dcid)
                if row.kind_over(_DESTINATION, (dataset,)) != "total":
                    members.append(dcid)
        classified[dataset] = (
            _Classified(population=None, unclassified=tuple(sorted(unclassified)))
            if unclassified
            else _Classified(
                population=RolePopulation(
                    side="bilateral",
                    members=tuple(sorted(members)),
                    named=frozenset(named),
                    source=source,
                ),
                unclassified=(),
            )
        )
    return classified


def destination_population(
    index: CodeIndex, dataset: str, *, composite: str | None = None
) -> RolePopulation:
    """The destinations a component reading `dataset` binds, built once per index.

    Raises `PopulationUnavailable` when `destination_side` cannot place a destination the dataset
    publishes, naming `composite` or else the first that binds the dataset. Raises `KeyError` for a
    dataset no component binds.
    """
    classified = _classified(index)[dataset]
    if classified.population is None:
        raise PopulationUnavailable(
            UnclassifiedDestinations(
                dataset=dataset, destinations=classified.unclassified, found_in="code_index"
            ),
            ref=composite if composite is not None else _first_binding(dataset),
        )
    return classified.population


def _first_binding(dataset: str) -> str:
    return next(
        composite.provenance
        for composite in COMPOSITES
        if any(
            recipe.dataset == dataset and recipe.destinations is not None
            for recipe in composite.components
        )
    )


def _bind_destinations(
    index: CodeIndex, derived: dict[str, object], *, recipe: ComponentRecipe, ref: str
) -> Mapping[str, RolePopulation]:
    """Binds `derived`'s destination role in place. A named ref the dataset does not publish as a
    destination passes and reads no rows. An omitted destination binds the population's total,
    since the dataset's total over every destination spans both sides.
    """
    if recipe.destinations is None:
        return {}
    population = destination_population(index, recipe.dataset, composite=ref)
    entities = dict(cast("Mapping[str, Sequence[str]]", derived.get("entities", {})))
    open_roles = list(cast("Sequence[str]", derived.get("open_roles", ())))
    bound_key = next((key for key in entities if role_key_axis(key) == _DESTINATION), None)
    open_key = next((key for key in open_roles if role_key_axis(key) == _DESTINATION), None)
    if bound_key is not None:
        refused = [
            dcid
            for dcid in entities[bound_key]
            if dcid not in population.named
            and (row := index.parties.get(dcid)) is not None
            and row.publishes(_DESTINATION, (recipe.dataset,))
        ]
        if refused:
            raise CompositeNotServable(
                f"composite {ref!r} reads {population.side} destinations alone, and "
                f"{refused!r} {'is' if len(refused) == 1 else 'are'} not on that side",
                ref=ref,
                pointer=f"/entities/{bound_key}",
                refs=tuple(refused),
                key=bound_key,
            )
        return {}
    populations: dict[str, RolePopulation] = {}
    if open_key is not None:
        open_roles.remove(open_key)
        entities[open_key] = list(population.members)
        populations[open_key] = population
    else:
        entities[_DESTINATION] = [population.total]
    derived["entities"] = dict(sorted(entities.items()))
    if open_roles:
        derived["open_roles"] = open_roles
    else:
        derived.pop("open_roles", None)
    return populations


@dataclass(frozen=True)
class PopulationCheck:
    """`unclassified` maps each dataset whose population is unavailable to why."""

    unclassified: Mapping[str, UnclassifiedDestinations]

    def refusal(self, composite: str) -> UnclassifiedDestinations | None:
        declaration = DECLARED_COMPOSITES.get(composite)
        if declaration is None:
            return None
        return next(
            (
                self.unclassified[recipe.dataset]
                for recipe in declaration.components
                if recipe.destinations is not None and recipe.dataset in self.unclassified
            ),
            None,
        )


class _Checks(dict[int, PopulationCheck]):
    """A subclass, since a plain `dict` cannot be weakly referenced."""


@per_index
def index_population_checks(index: CodeIndex) -> _Checks:
    return _Checks()


def _forget(
    checks: weakref.ReferenceType[_Checks], key: int, partner: list[weakref.finalize]
) -> None:
    if (held := checks()) is not None:
        held.pop(key, None)
    for finalizer in partner:
        finalizer.detach()


def population_check(index: CodeIndex, coverage: CoverageIndex) -> PopulationCheck:
    """Checks every population `index` declares against the recipients `coverage` lists, failing
    closed: a recipient the index cannot place, or a variable whose recipients coverage cannot
    list, makes the population unavailable.

    Memoised per pair of indexes with weak finalisers, each detaching the other, because a coverage
    index reused by later releases outlives the code indexes it met.
    """
    checks = index_population_checks(index)
    key = id(coverage)
    found = checks.get(key)
    if found is None:
        found = _population_check(index, coverage)
        checks[key] = found
        partner: list[weakref.finalize] = []
        forget = weakref.finalize(coverage, _forget, weakref.ref(checks), key, partner)
        partner.append(weakref.finalize(index, forget.detach))
    return found


def _population_check(index: CodeIndex, coverage: CoverageIndex) -> PopulationCheck:
    unclassified: dict[str, UnclassifiedDestinations] = {}
    for dataset, classified in _classified(index).items():
        if classified.population is None:
            unclassified[dataset] = UnclassifiedDestinations(
                dataset=dataset, destinations=classified.unclassified, found_in="code_index"
            )
            continue
        held: set[str] = set()
        unlisted: list[str] = []
        for variable in population_variables(index, dataset):
            recipients = _covered_recipients(coverage, variable, dataset)
            if recipients is None:
                unlisted.append(variable)
            else:
                held |= recipients
        if unlisted:
            unclassified[dataset] = UnclassifiedDestinations(
                dataset=dataset, destinations=(), found_in="coverage", unlisted=tuple(unlisted)
            )
            continue
        drifted = sorted(held - _published_destinations(index, dataset))
        if drifted:
            unclassified[dataset] = UnclassifiedDestinations(
                dataset=dataset, destinations=tuple(drifted), found_in="coverage"
            )
    return PopulationCheck(unclassified=unclassified)


def _covered_recipients(
    coverage: CoverageIndex, variable: str, dataset: str
) -> frozenset[str] | None:
    """None when coverage has rows of `variable` but none under provenance `dataset`, whose
    recipients it cannot attribute. Destinations absent from the coverage snapshot go unchecked
    until the next build.
    """
    summary = coverage.facet_summary.variable(variable)
    if summary is None:
        return frozenset()
    facets = [facet for facet in summary.facets if facet.metadata.provenance_id == dataset]
    if not facets:
        return None
    return frozenset().union(*(facet.parties.get("recipient", frozenset()) for facet in facets))


def _published_destinations(index: CodeIndex, dataset: str) -> frozenset[str]:
    return frozenset(
        dcid for dcid, row in index.parties.items() if row.publishes(_DESTINATION, (dataset,))
    )


def population_variables(index: CodeIndex, dataset: str) -> tuple[str, ...]:
    binds = [
        recipe.bind
        for composite in COMPOSITES
        for recipe in composite.components
        if recipe.destinations is not None and recipe.dataset == dataset
    ]
    return tuple(
        row.dcid
        for row in index.statvars
        if dataset in row.datasets
        and any(
            all(row.constraint_properties.get(prop) == code for prop, code in bind.items())
            for bind in binds
        )
    )


def clipped_window(
    window: Mapping[str, object], periods: YearPeriod | None
) -> Mapping[str, object] | None:
    """A `latest` window passes unclipped. Returns `None` when the two share no year."""
    if periods is None or window.get("kind") == "latest":
        return window
    start = cast("int | None", window.get("start_year")) if window.get("kind") == "range" else None
    end = cast("int | None", window.get("end_year")) if window.get("kind") == "range" else None
    first = _later(start, periods.first)
    last = _earlier(end, periods.last)
    if first is not None and last is not None and first > last:
        return None
    clipped: dict[str, object] = {"kind": "range"}
    if first is None and last is None:
        clipped = {"kind": "all"}
    if first is not None:
        clipped["start_year"] = first
    if last is not None:
        clipped["end_year"] = last
    if "include" in window:
        clipped["include"] = window["include"]
    return clipped


def _later(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else max(a, b)


def _earlier(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else min(a, b)


def can_be_from(source: str | None, stated: Iterable[str], *, index: CodeIndex | None) -> bool:
    """Whether rows that state the sources `stated` can be from `source`, each a bare dcid. A
    composite stands for each component's table, and with an `index` a declared dataset and its
    provenances are one source. A `None` `source`, or no stated source, matches anything.
    """
    if source is None or not (read := _datasets(stated, index)):
        return True
    return not read.isdisjoint(_datasets([source], index))


def _datasets(refs: Iterable[str], index: CodeIndex | None) -> set[str]:
    tables = {
        table
        for ref in refs
        for table in (
            [recipe.dataset for recipe in DECLARED_COMPOSITES[ref].components]
            if ref in DECLARED_COMPOSITES
            else [ref]
        )
    }
    return tables if index is None else set(map(index.dataset_of, tables))
