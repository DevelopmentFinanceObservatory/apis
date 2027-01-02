"""A grid of identities over shared five-tuples and the outcome the index rows decide, read without
`IndexFamily`, so it states what `index_family` must return.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections import defaultdict
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet

from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.indexes.statvar_members.member_groups import (
    five_tuple_from_identity,
)
from dfo_data_tools.indexes.statvar_members.role_elections import (
    elect_role_class,
)
from dfo_data_tools.indexes.statvar_members.types import (
    FiveTuple,
)

STRAY_PROPERTY = "propertyNoRowCarries"
OUTSIDE_PROVENANCE = "provenance/NotInTheIndex"
_UNBOUND = {"state": "unbound"}
_ENTITIES = {"destination": ["country/KEN"]}


def shared_five_tuples(index: CodeIndex) -> list[FiveTuple]:
    return [ft for ft, datasets in index.datasets_by_five_tuple.items() if len(datasets) > 1]


@dataclasses.dataclass(frozen=True)
class FiveTupleRows:
    rows: tuple[StatVarRow, ...]
    carried: dict[str, frozenset[str]]
    """The constraint properties each dataset's rows have."""
    by_keys: dict[frozenset[str], tuple[StatVarRow, ...]]
    """Rows by the constraint properties they declare."""


def five_tuple_rows(index: CodeIndex, five_tuple: FiveTuple) -> FiveTupleRows:
    rows = tuple(row for row in index.statvars if row_five_tuple(row) == five_tuple)
    carried: dict[str, set[str]] = defaultdict(set)
    by_keys: dict[frozenset[str], list[StatVarRow]] = defaultdict(list)
    for row in rows:
        by_keys[frozenset(row.constraint_properties)].append(row)
        for dataset in row.datasets:
            carried[dataset].update(row.constraint_properties)
    return FiveTupleRows(
        rows=rows,
        carried={dataset: frozenset(props) for dataset, props in carried.items()},
        by_keys={keys: tuple(found) for keys, found in by_keys.items()},
    )


def _key_sets(published: FiveTupleRows) -> list[frozenset[str]]:
    """Includes keys with a property no row has, and with one more or less."""
    carried = published.carried.values()
    every = frozenset().union(*carried)
    seeds = {*published.by_keys, *carried, every, every.intersection(*carried), frozenset()}
    found = set(seeds)
    for keys in seeds:
        found.add(keys | {STRAY_PROPERTY})
        found.update(keys | {prop} for prop in every - keys)
        found.update(keys - {prop} for prop in keys)
    return sorted(found, key=sorted)


def _bindings(published: FiveTupleRows, keys: frozenset[str]) -> Iterator[dict[str, str]]:
    """Includes a value no row holds."""
    yield {}
    rows, carried = published.rows, published.carried
    shared = sorted(keys.intersection(*carried.values()))
    seen: set[tuple[str, ...]] = set()
    for dataset in sorted(carried):
        first = next(row for row in rows if dataset in row.datasets)
        values = tuple(first.constraint_properties.get(prop, "") for prop in shared)
        if shared and all(values) and values not in seen:
            seen.add(values)
            yield dict(zip(shared, values, strict=True))
    if shared:
        yield {shared[0]: "ValueNoRowHolds"}
    for prop in sorted(keys - set(shared) - {STRAY_PROPERTY}):
        held = (row.constraint_properties.get(prop) for row in rows)
        yield {prop: min(value for value in held if value is not None)}


def _identity(
    five_tuple: FiveTuple, keys: AbstractSet[str], bound: dict[str, str], source: str | None
) -> dict:
    shape = {
        field: value
        for field in ("population_type", "measured_property", "stat_type", "measurement_qualifier")
        if (value := getattr(five_tuple, field)) is not None
    }
    if five_tuple.measurement_denominator is not None:
        shape["measurement_denominator"] = {"ref": five_tuple.measurement_denominator}
    identity: dict = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", **shape},
        "slots": [
            {
                "property": prop,
                "binding": {"state": "value", "ref": bound[prop]} if prop in bound else _UNBOUND,
            }
            for prop in sorted(keys)
        ],
        "entities": _ENTITIES,
        "requested_window": {"kind": "all"},
    }
    if source is not None:
        identity["facets"] = {"provenance": {"state": "value", "ref": source}}
    return identity


def grid_identities(index: CodeIndex) -> Iterator[dict]:
    """Each identity's shape reads back as its five-tuple, denominator included, so a grid over a
    five-tuple with a denominator never tests the one without.
    """
    for five_tuple in shared_five_tuples(index):
        published = five_tuple_rows(index, five_tuple)
        declared = {*index.datasets, *index.datasets_by_five_tuple[five_tuple]}
        sources = (None, *sorted(declared), OUTSIDE_PROVENANCE)
        for keys in _key_sets(published):
            for bound, source in itertools.product(_bindings(published, keys), sources):
                identity = _identity(five_tuple, keys, bound, source)
                assert five_tuple_from_identity(identity["shape"]) == five_tuple, five_tuple
                yield identity


@dataclasses.dataclass(frozen=True)
class Asked:
    refused: frozenset[str] | None = None
    """None when the query is not refused."""
    decided: bool = False
    """Whether the index decides the query's membership."""
    datasets: frozenset[str] = frozenset()
    rows: dict[str, tuple[StatVarRow, ...]] = dataclasses.field(default_factory=dict)
    """Before the role-class election."""


def _selected(
    carried: dict[str, frozenset[str]], fits: dict[str, list[StatVarRow]], keys: AbstractSet[str]
) -> frozenset[str] | None:
    """The one property set a fitting dataset has; with several or none, the one that holds every
    key and extends no other that does.
    """
    groups: dict[frozenset[str], set[str]] = defaultdict(set)
    for dataset, props in carried.items():
        groups[props].add(dataset)
    fitting = [props for props, datasets in groups.items() if any(fits[d] for d in datasets)]
    if len(fitting) != 1:
        holding = [props for props in fitting or groups if keys <= props]
        fitting = [props for props in holding if not any(other < props for other in holding)]
    return frozenset(groups[fitting[0]]) if len(fitting) == 1 else None


def asked_family(published: FiveTupleRows, query: FamilyQuery) -> Asked:
    """A dataset's rows fit when their constraint properties lie within the query's keys, less
    unbound keys no row has. A named dataset whose fitting rows have every bound property is
    served. Otherwise it is refused if the keys select other datasets, except when no dataset
    fits and its rows have every key.
    """
    carried = published.carried
    every = frozenset().union(*carried.values())
    keys = {prop for prop, bound in query.slots.items() if bound != ("unbound",) or prop in every}
    fitting = [
        row for row_keys, rows in published.by_keys.items() if row_keys <= keys for row in rows
    ]
    fits = {dataset: [row for row in fitting if dataset in row.datasets] for dataset in carried}
    selected = _selected(carried, fits, keys)
    decided = selected is not None and any(fits[dataset] for dataset in selected)
    source = query.source
    serving = selected or frozenset()
    if source is not None:
        own = carried.get(source)
        fitted = any(fits.values())
        if own is not None and query.bound <= own and (fits[source] if fitted else keys <= own):
            serving = frozenset({source})
        else:
            others = selected if selected is not None else frozenset(carried)
            if source not in others:
                return Asked(refused=others)
            serving = frozenset()
    allowed: dict[str, set[str]] = {}
    for prop, binding in query.slots.items():
        match binding:
            case ("value", ref):
                allowed[prop] = {ref}
            case ("set", refs):
                allowed[prop] = set(refs)
    return Asked(
        decided=decided,
        datasets=serving,
        rows={
            dataset: tuple(
                row
                for row in fits[dataset]
                if all(row.constraint_properties.get(p) in refs for p, refs in allowed.items())
            )
            for dataset in serving
        },
    )


def role_class_rows(
    index: CodeIndex, rows: Sequence[StatVarRow], role_keys: AbstractSet[str]
) -> frozenset[str]:
    election = elect_role_class(
        {row.dcid: row.constraint_properties for row in rows},
        {row.dcid: row.observation_properties or ("observationAbout",) for row in rows},
        [row.dcid for row in rows],
        role_keys=role_keys,
        readings={
            system: declared.absent_reading for system, declared in index.declarations.items()
        },
    )
    return frozenset(election.family)
