"""Queries and reduces `StatVarRow` members by five-tuple and slot bindings.

`MemberQuery` reads an identity document and is the one reader of the named dataset, so builds,
Search and describes elect over the same inputs. Elections run the same role-class and antichain
rules as graph enumeration.
"""

from __future__ import annotations

import hashlib
import json
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, cast

from dfo_data_tools.indexes.code_index.model.composites import composite_ref, refuse_composite_refs
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily, row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.statvar_members.enumerate import (
    group_of_arcs,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    MemberGroup,
    five_tuple_from_identity,
    slot_bindings_from_identity,
)
from dfo_data_tools.indexes.statvar_members.reverse import (
    SlotBinding,
)
from dfo_data_tools.indexes.statvar_members.role_elections import (
    RoleClass,
    RoleClassElection,
    RoleClassFacts,
    admitting_roles,
    antichain_minimal_ids,
    elect_role_class_of,
    electing_role_keys,
    role_class_covers,
    role_class_facts,
)
from dfo_data_tools.indexes.statvar_members.types import (
    AbsentReading,
    FiveTuple,
)
from dfo_data_tools.platform.vocabulary.roles import declared_role_for

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow

_SOURCE_FACET = "provenance"

_STATISTICAL_VARIABLE = "StatisticalVariable"

_SUBJECT_ROLES = ("observationAbout",)

# Per-index memos keyed by a 32-byte query digest. The slot-options memo is bounded by row
# references (`SLOT_OPTIONS_REFS`) because one menu can have tens of thousands.
_elected_pins_cache: dict[int, _LruMemo[Mapping[str, str]]] = {}
slot_options_cache: dict[int, _LruMemo[_SlotOptions]] = {}
_MEMO_SIZE = 4096
SLOT_OPTIONS_REFS = 1 << 20
_matching_rows_cache: dict[int, _LruMemo[tuple[StatVarRow, ...]]] = {}
_MATCHING_ROWS_REFS = 1 << 18
_memo_lock = threading.Lock()
# A five-tuple the index lacks is never stored, so the memo has at most one copy of the rows.
five_tuple_facts_cache: dict[
    int, dict[Hashable, tuple[RoleClassFacts, Mapping[str, StatVarRow]]]
] = {}
_declared_roles_cache: dict[int, dict[Hashable, frozenset[tuple[str, ...]]]] = {}


@dataclass(slots=True)
class _LruMemo[V]:
    budget: int
    entries: dict[bytes, V] = field(default_factory=dict)
    weights: dict[bytes, int] = field(default_factory=dict)
    weight: int = 0

    def get(self, key: bytes) -> V | None:
        with _memo_lock:
            found = self.entries.pop(key, None)
            if found is not None:
                self.entries[key] = found
            return found

    def put(self, key: bytes, value: V, weight: int) -> None:
        """A value heavier than `budget` is not kept."""
        with _memo_lock:
            self._drop(key)
            if weight > self.budget:
                return
            self.weight += weight
            self._evict()
            self.entries[key] = value
            self.weights[key] = weight

    def grow(self, key: bytes, by: int) -> None:
        with _memo_lock:
            if key in self.weights:
                self.weights[key] += by
                self.weight += by
                self._evict()

    def _evict(self) -> None:
        while self.entries and self.weight > self.budget:
            self._drop(next(iter(self.entries)))

    def _drop(self, key: bytes) -> None:
        if self.entries.pop(key, None) is not None:
            self.weight -= self.weights.pop(key)


@dataclass(frozen=True)
class _FiveTupleRows:
    rows: Mapping[FiveTuple, tuple[StatVarRow, ...]]
    carried: Mapping[tuple[str, FiveTuple], frozenset[str]]
    datasets: frozenset[str]


# A weakref finaliser removes each entry before Python can reuse its id.
five_tuple_rows_cache: dict[int, _FiveTupleRows] = {}


class SourceNotInFamily(Exception):
    """`candidates` has the datasets that do publish the five-tuple, in serving order."""

    def __init__(self, *, source: str, candidates: tuple[str, ...]) -> None:
        self.source = source
        self.candidates = candidates
        super().__init__(f"no matching row is published by {source!r}")


class ProvenanceScope(Protocol):
    """`named` says whether the question named a provenance, which lets election serve an opt-in
    one.
    """

    @property
    def allowed(self) -> frozenset[str]: ...

    @property
    def named(self) -> bool: ...


@dataclass(frozen=True)
class DatasetScope:
    allowed: frozenset[str]
    named: bool


@dataclass(frozen=True)
class FamilyQuery:
    five_tuple: FiveTuple
    slots: Mapping[str, SlotBinding]
    source: str | None
    role_keys: frozenset[str] = frozenset()
    open_role_keys: frozenset[str] = frozenset()
    """Flow axes the identity asks every member of, read softly beside `role_keys`."""
    scope: DatasetScope | None = None

    @property
    def bound(self) -> frozenset[str]:
        return frozenset(prop for prop, binding in self.slots.items() if binding != ("unbound",))


@dataclass(frozen=True)
class MemberQuery:
    """`document` is in version 1's form, which build records store and composites derive from."""

    document: Mapping[str, Any]

    @property
    def variable(self) -> str | None:
        shape = self._shape
        return shape["id"] if shape.get("kind") == "stat_var" else None

    @property
    def qualifier(self) -> str | None:
        stated = None if self.variable else self._shape.get("measurement_qualifier")
        return stated if isinstance(stated, str) else None

    @property
    def five_tuple(self) -> FiveTuple:
        return five_tuple_from_identity(self._shape)

    @property
    def slots(self) -> Sequence[Mapping[str, Any]]:
        return self.document.get("slots", ())

    @property
    def places(self) -> Mapping[str, Sequence[str]]:
        return self.document.get("entities", {})

    @property
    def open_roles(self) -> Sequence[str]:
        return self.document.get("open_roles") or ()

    @property
    def facets(self) -> Mapping[str, Mapping[str, Any]]:
        return self.document.get("facets", {})

    @property
    def window(self) -> Mapping[str, Any]:
        return self.document.get("requested_window", {"kind": "all"})

    @property
    def composite(self) -> str | None:
        return composite_ref(self.document)

    @property
    def provenances(self) -> tuple[str, ...]:
        return pinned_refs(self.facets)

    def datasets(self, index: CodeIndex) -> frozenset[str]:
        """A pin of some members elects their dataset, and the read's scope admits only those named."""
        return frozenset(map(index.dataset_of, self.provenances))

    def named_dataset(self, index: CodeIndex) -> str | None:
        """A dataset is named when the provenance facet binds one ref that `index` has rows of. A
        ref only listed rows record, as IDS is, names none: it scopes the reads alone.
        """
        datasets = self.datasets(index)
        held = len(datasets) == 1 and datasets <= _held_datasets(index)
        return next(iter(datasets)) if held else None

    def family_query(self, index: CodeIndex) -> FamilyQuery:
        """A facet binding two or more datasets scopes the election to those `index` has rows of."""
        datasets = self.datasets(index)
        held = datasets & _held_datasets(index)
        return FamilyQuery(
            five_tuple=self.five_tuple,
            slots=slot_bindings_from_identity(self.slots, widen=index.expansion),
            source=self.named_dataset(index),
            role_keys=frozenset(self.places),
            open_role_keys=frozenset(self.open_roles),
            scope=DatasetScope(allowed=held, named=True) if len(datasets) > 1 and held else None,
        )

    @property
    def _shape(self) -> Mapping[str, Any]:
        return self.document.get("shape", {})


def _held_datasets(index: CodeIndex) -> frozenset[str]:
    return five_tuple_row_index(index).datasets


def pinned_refs(facets: Mapping[str, Mapping[str, object]]) -> tuple[str, ...]:
    """Every reader of a provenance pin reads it here. Raises `CompositeProvenanceRead` for a pin
    naming a composite, whose components must be read instead.
    """
    binding = facets.get(_SOURCE_FACET, {})
    ref = binding.get("ref")
    refs = (
        (ref,)
        if isinstance(ref, str)
        else tuple(dict.fromkeys(cast("Sequence[str]", binding.get("refs", ()))))
    )
    refuse_composite_refs(refs)
    return refs


@dataclass(frozen=True)
class DatasetFamily:
    provenance: str | None
    rows: tuple[StatVarRow, ...]
    role_keys: frozenset[str] = frozenset()
    tied: bool = False
    """The caller refuses a tie."""


def index_covers_slot_keys(
    index: CodeIndex, five_tuple: FiveTuple, slot_keys: AbstractSet[str]
) -> bool:
    """Whether `slot_keys` select a family and cover one of its rows, before any binding. Otherwise
    the graph walk resolves the identity. Unresolved-denominator five-tuples are never covered.
    """
    family = index.family_of(five_tuple, slot_keys)
    return family is not None and family.covers(slot_keys)


def index_decides(index: CodeIndex, query: FamilyQuery) -> bool:
    """Every door asks this, so they resolve from the index for the same queries."""
    return _decides(index, query.five_tuple, query.slots.keys(), query.bound)


def _decides(
    index: CodeIndex, five_tuple: FiveTuple, keys: AbstractSet[str], bound: AbstractSet[str]
) -> bool:
    return index_covers_slot_keys(index, five_tuple, _deciding_keys(index, five_tuple, keys, bound))


def _deciding_keys(
    index: CodeIndex, five_tuple: FiveTuple, keys: AbstractSet[str], bound: AbstractSet[str]
) -> AbstractSet[str]:
    """An unbound slot no row of the five-tuple declares names no population, so it decides nothing."""
    if len(bound) == len(keys):
        return keys
    families = index.families_by_five_tuple.get(five_tuple, ())
    declared = frozenset().union(*(family.properties for family in families))
    return {key for key in keys if key in bound or key in declared}


def query_family(index: CodeIndex, query: FamilyQuery) -> IndexFamily | None:
    """The family `query` asks of the index. Every election, publisher list and row read resolves it
    here.

    A query naming a dataset takes that dataset's family when it includes every bound key, and
    `None` when the keys describe only another family. A query naming none takes the family its
    deciding keys select.
    """
    return _family(index, query.five_tuple, query.slots.keys(), query.bound, query.source)


def _family(
    index: CodeIndex,
    five_tuple: FiveTuple,
    keys: AbstractSet[str],
    bound: AbstractSet[str],
    source: str | None,
) -> IndexFamily | None:
    deciding = _deciding_keys(index, five_tuple, keys, bound)
    if source is None:
        return index.family_of(five_tuple, deciding)
    published = _dataset_family(index, five_tuple, source)
    if published is None or not bound <= published.properties:
        return None
    if published.covers(deciding):
        return published
    families = index.families_by_five_tuple[five_tuple]
    if deciding <= published.properties and not any(f.covers(deciding) for f in families):
        return published
    return None


def publishers(index: CodeIndex, query: FamilyQuery) -> tuple[str, ...]:
    """When the named dataset has no matching family, lists those of the selected family, so a
    dataset outside it refuses.
    """
    family = query_family(index, query)
    if family is None and query.source is not None:
        family = query_family(index, replace(query, source=None))
    if family is not None:
        return family.datasets
    return index.datasets_by_five_tuple.get(query.five_tuple, ())


def key_sets_cover[K](
    key_sets: Mapping[K, Iterable[AbstractSet[str]]], five_tuple: K, slot_keys: AbstractSet[str]
) -> bool:
    return any(keys <= slot_keys for keys in key_sets.get(five_tuple, ()))


def absent_readings(index: CodeIndex) -> Mapping[str, AbsentReading]:
    return {
        code_system: declaration.absent_reading
        for code_system, declaration in index.declarations.items()
    }


def dataset_declares_roles(
    index: CodeIndex, family: IndexFamily, dataset: str | None, role_keys: AbstractSet[str]
) -> bool:
    """Whether `dataset` declares `role_keys` in `family`, through a row or its role twin.

    Only rows admitted with no role key bound count, so a role found in outlying rows (DAC1's two
    flows to the West Bank and Gaza Strip) does not make the dataset declare it.
    """
    return any(
        role_class_covers(roles, role_keys) for roles in _declared_roles(index, family, dataset)
    )


def _declared_roles(
    index: CodeIndex, family: IndexFamily, dataset: str | None
) -> frozenset[tuple[str, ...]]:
    carried = index.families_by_five_tuple.get(family.five_tuple, ())
    position = next((at for at, found in enumerate(carried) if found is family), None)
    memo = _per_index(_declared_roles_cache, index, dict)
    key = (family.five_tuple, position, dataset)
    if position is not None and (cached := memo.get(key)) is not None:
        return cached
    rows = tuple(
        row
        for row in family.rows
        if (dataset in row.datasets if dataset is not None else not row.datasets)
    )
    declared = frozenset(
        admitting_roles(
            _rows_facts(index, family.five_tuple, rows),
            [row.dcid for row in rows],
            role_keys=(),
            readings=absent_readings(index),
        )
    )
    if position is not None:
        memo[key] = declared
    return declared


def family_declares_roles(
    index: CodeIndex,
    family: IndexFamily,
    role_keys: AbstractSet[str],
    *,
    datasets: Iterable[str],
) -> bool:
    """A family no dataset publishes is read from its unpublished rows. Beside a publisher those
    rows declare nothing.
    """
    groups = datasets if family.datasets else (None,)
    return any(dataset_declares_roles(index, family, dataset, role_keys) for dataset in groups)


def _dataset_family(index: CodeIndex, five_tuple: FiveTuple, dataset: str) -> IndexFamily | None:
    """A dataset publishes one family of each five-tuple."""
    families = index.families_by_five_tuple.get(five_tuple, ())
    return next((family for family in families if dataset in family.datasets), None)


def _declaring_datasets(
    index: CodeIndex,
    five_tuple: FiveTuple,
    datasets: Iterable[str],
    role_keys: AbstractSet[str],
) -> tuple[str, ...]:
    return tuple(
        dataset
        for dataset in datasets
        if (family := _dataset_family(index, five_tuple, dataset)) is not None
        and dataset_declares_roles(index, family, dataset, role_keys)
    )


def elect_dataset(
    index: CodeIndex,
    rows: Sequence[StatVarRow],
    query: FamilyQuery,
    *,
    among: Sequence[str] | None = None,
) -> DatasetFamily:
    """The dataset that serves `query`'s family and its rows of the elected role class.

    A named dataset is elected. Otherwise candidates are the eligible publishers, or `among` in rank
    order. A tied candidate serves only if all tie. Candidates are re-elected under only the open
    keys that joined, so asking with those alone gives the same answer. One that does not declare
    the keys drops when another does, an exact role match precedes a wider one, then the lowest
    rank. No candidate gives a family with no provenance and no rows. Raises `SourceNotInFamily`
    when the named dataset does not publish the five-tuple but another does.
    """
    _refuse_non_publisher(index, query)
    facts = _rows_facts(index, query.five_tuple, rows)
    published = {
        dataset: dataset_rows
        for dataset in (eligible_datasets(index, query) if among is None else among)
        if (dataset_rows := tuple(row for row in rows if dataset in row.datasets))
    }
    if not published:
        return DatasetFamily(provenance=None, rows=(), role_keys=query.role_keys)
    open_role_keys = query.open_role_keys - query.role_keys
    while True:
        elections = {
            dataset: _elect(
                index,
                facts,
                dataset_rows,
                role_keys=query.role_keys,
                open_role_keys=open_role_keys,
            )
            for dataset, dataset_rows in published.items()
        }
        answering = {
            dataset: election for dataset, election in elections.items() if not election.tied
        } or elections
        role_keys = _serving_role_keys(
            query.role_keys, (election.role_keys for election in answering.values())
        )
        if role_keys - query.role_keys == open_role_keys:
            break
        open_role_keys = role_keys - query.role_keys
    serving = [
        dataset for dataset, election in answering.items() if election.role_keys == role_keys
    ]
    covering = _declaring_datasets(index, query.five_tuple, serving, role_keys)
    families = {
        dataset: _family_rows(published[dataset], answering[dataset])
        for dataset in covering or serving
    }
    # `min` returns the first of equals, so ties keep rank order.
    elected = min(
        families, key=lambda dataset: not places_exactly(facts, families[dataset], role_keys)
    )
    return DatasetFamily(
        provenance=elected,
        rows=families[elected],
        role_keys=role_keys,
        tied=answering[elected].tied,
    )


def _serving_role_keys(
    role_keys: frozenset[str], elected: Iterable[frozenset[str]]
) -> frozenset[str]:
    """The largest set of keys candidates ran under. Between different sets of that size, no open
    key outranks another, and the query's `role_keys` alone stand.
    """
    distinct = set(elected)
    size = max(map(len, distinct), default=0)
    largest = [keys for keys in distinct if len(keys) == size]
    return largest[0] if len(largest) == 1 else role_keys


def _refuse_non_publisher(index: CodeIndex, query: FamilyQuery) -> None:
    serving = publishers(index, query)
    if query.source is not None and serving and query.source not in serving:
        raise SourceNotInFamily(source=query.source, candidates=serving)


def bind_slot_value(index: CodeIndex, query: FamilyQuery, prop: str, value: str) -> FamilyQuery:
    refs = index.expansion(value)
    binding: SlotBinding = ("set", refs) if len(refs) > 1 else ("value", value)
    return replace(query, slots={**query.slots, prop: binding})


def five_tuple_rows(index: CodeIndex, five_tuple: FiveTuple) -> tuple[StatVarRow, ...]:
    return five_tuple_row_index(index).rows.get(five_tuple, ())


def five_tuple_row_index(index: CodeIndex) -> _FiveTupleRows:
    key = id(index)
    cached = five_tuple_rows_cache.get(key)
    if cached is None:
        rows: dict[FiveTuple, list[StatVarRow]] = defaultdict(list)
        carried: dict[tuple[str, FiveTuple], set[str]] = defaultdict(set)
        for row in index.statvars:
            five_tuple = row_five_tuple(row)
            rows[five_tuple].append(row)
            for dataset in row.datasets:
                carried[dataset, five_tuple].update(row.constraint_properties)
        cached = _FiveTupleRows(
            rows={five_tuple: tuple(found) for five_tuple, found in rows.items()},
            carried={pair: frozenset(props) for pair, props in carried.items()},
            datasets=frozenset(dataset for dataset, _ in carried),
        )
        five_tuple_rows_cache[key] = cached
        weakref.finalize(index, five_tuple_rows_cache.pop, key, None)
    return cached


def _allowed_values(slots: Mapping[str, SlotBinding]) -> dict[str, frozenset[str]]:
    allowed: dict[str, frozenset[str]] = {}
    for prop, binding in slots.items():
        match binding:
            case ("value", ref):
                allowed[prop] = frozenset((ref,))
            case ("set", refs):
                allowed[prop] = frozenset(refs)
    return allowed


def _satisfies(row: StatVarRow, allowed: Mapping[str, AbstractSet[str]]) -> bool:
    values = row.constraint_properties
    # A loop: `all` over a generator is much slower per row here.
    for prop, refs in allowed.items():  # noqa: SIM110
        if values.get(prop) not in refs:
            return False
    return True


def _slot_open_rows(index: CodeIndex, query: FamilyQuery, prop: str) -> tuple[StatVarRow, ...]:
    others = _allowed_values({other: b for other, b in query.slots.items() if other != prop})
    keys = query.slots.keys() | {prop}
    family = _family(index, query.five_tuple, keys, query.bound | {prop}, query.source)
    if family is None:
        return ()
    class_of = five_tuple_facts(index, query.five_tuple)[0].class_of
    return tuple(
        row
        for row in family.rows
        if class_of[row.dcid].keys <= keys and (not others or _satisfies(row, others))
    )


def offers_slot(index: CodeIndex, query: FamilyQuery, prop: str) -> bool:
    """Whether a dataset that can serve `query` publishes a row including `prop`, so a menu of its
    values offers a value some election serves. It is wider than `elect_dataset`'s test. A
    five-tuple the index lacks offers every slot.
    """
    serving = eligible_datasets(index, query)
    if len(serving) > 1:
        rows = _slot_open_rows(index, query, prop)
        matching = [d for d in serving if any(d in row.datasets for row in rows)]
        facts = _rows_facts(index, query.five_tuple, rows)
        readings = absent_readings(index)
        role_keys = _serving_role_keys(
            query.role_keys,
            (
                electing_role_keys(
                    facts,
                    [row.dcid for row in rows if d in row.datasets],
                    role_keys=query.role_keys,
                    open_role_keys=query.open_role_keys,
                    readings=readings,
                )
                for d in matching
            ),
        )
        covering = [
            d
            for d in matching
            if any(
                d in row.datasets and role_class_covers(_row_roles(row), role_keys) for row in rows
            )
        ]
        serving = tuple(covering or matching or serving)
    return datasets_carry(index, serving, query.five_tuple, prop)


def datasets_carry(
    index: CodeIndex, datasets: Iterable[str], five_tuple: FiveTuple, prop: str
) -> bool:
    """A five-tuple the index lacks includes every property, since the index states nothing of it."""
    if five_tuple not in index.datasets_by_five_tuple:
        return True
    return prop in carried_properties(index, datasets, five_tuple)


def carried_properties(
    index: CodeIndex, datasets: Iterable[str], five_tuple: FiveTuple
) -> frozenset[str]:
    carried = five_tuple_row_index(index).carried
    return frozenset().union(
        *(carried.get((dataset, five_tuple), frozenset()) for dataset in datasets)
    )


def option_families(
    index: CodeIndex, query: FamilyQuery, prop: str, values: Iterable[str]
) -> dict[str, DatasetFamily] | None:
    """The family elected with `prop` bound to each of `values`, or `None` when the index does not
    decide. Memoised, since every option menu of one answer reads them. Raises
    `SourceNotInFamily`.
    """
    if not _decides(index, query.five_tuple, query.slots.keys() | {prop}, query.bound | {prop}):
        return None
    memo = _per_index(slot_options_cache, index, lambda: _LruMemo(budget=SLOT_OPTIONS_REFS))
    key, options = _slot_options(memo, index, query, prop)
    families: dict[str, DatasetFamily] = {}
    for value in values:
        family = options.families.get(value)
        if family is None:
            refs = dict.fromkeys(index.expansion(value))
            positions = sorted(p for ref in refs for p in options.buckets.get(ref, ()))
            family = options.families[value] = elect_dataset(
                index,
                [options.rows[position] for position in positions],
                bind_slot_value(index, query, prop, value),
            )
            memo.grow(key, 1 + len(family.rows))
        families[value] = family
    return families


@dataclass(frozen=True)
class _SlotOptions:
    rows: tuple[StatVarRow, ...]
    buckets: Mapping[str, tuple[int, ...]]
    families: dict[str, DatasetFamily]


def _slot_options(
    memo: _LruMemo[_SlotOptions], index: CodeIndex, query: FamilyQuery, prop: str
) -> tuple[bytes, _SlotOptions]:
    others = replace(query, slots={key: bound for key, bound in query.slots.items() if key != prop})
    key = hashlib.sha256(family_query_digest(others) + prop.encode()).digest()
    options = memo.get(key)
    if options is None:
        rows = _slot_open_rows(index, query, prop)
        buckets: dict[str, list[int]] = defaultdict(list)
        for position, row in enumerate(rows):
            if (value := row.constraint_properties.get(prop)) is not None:
                buckets[value].append(position)
        options = _SlotOptions(
            rows=rows,
            buckets={value: tuple(found) for value, found in buckets.items()},
            families={},
        )
        positions = sum(len(found) for found in buckets.values())
        memo.put(key, options, 1 + len(rows) + positions)
    return key, options


def eligible_datasets(index: CodeIndex, query: FamilyQuery) -> tuple[str, ...]:
    """Search's shape candidacy applies the same filter (`eligible_among`), so both keep one rule."""
    if query.source is not None:
        return (query.source,)
    return eligible_among(index, publishers(index, query), scope=query.scope)


def eligible_among(
    index: CodeIndex, datasets: Sequence[str], *, scope: ProvenanceScope | None
) -> tuple[str, ...]:
    """The datasets a question under `scope` elects among, in order.

    `opt_in` datasets are dropped unless no other remains. Under a scope that names no source,
    excluding a table never opens an opt-in table on a family another table publishes.
    """
    if scope is None:
        default = tuple(dataset for dataset in datasets if not is_opt_in(index, dataset))
        return default or tuple(datasets)
    pool = tuple(dataset for dataset in datasets if dataset in scope.allowed)
    default = tuple(dataset for dataset in pool if not is_opt_in(index, dataset))
    if default:
        return default
    if scope.named or all(is_opt_in(index, dataset) for dataset in datasets):
        return pool
    return ()


def is_opt_in(index: CodeIndex, dataset: str) -> bool:
    """An undeclared dataset is not opt-in."""
    declaration = index.datasets.get(dataset)
    return declaration is not None and declaration.opt_in


def places_exactly(
    facts: RoleClassFacts, rows: Sequence[StatVarRow], role_keys: frozenset[str]
) -> bool:
    for role_class in _classes(facts, rows):
        roles = role_class.roles
        placed = (
            {declared_role_for(key, roles) for key in role_keys}
            if role_keys
            else set(_SUBJECT_ROLES)
        )
        if placed != set(roles):
            return False
    return True


def _row_roles(row: StatVarRow) -> tuple[str, ...]:
    return row.observation_properties or _SUBJECT_ROLES


def _elect(
    index: CodeIndex,
    facts: RoleClassFacts,
    rows: Sequence[StatVarRow],
    *,
    role_keys: frozenset[str],
    open_role_keys: frozenset[str] = frozenset(),
) -> RoleClassElection:
    return elect_role_class_of(
        facts,
        [row.dcid for row in rows],
        role_keys=role_keys,
        open_role_keys=open_role_keys,
        readings=absent_readings(index),
    )


def _family_rows(rows: Sequence[StatVarRow], election: RoleClassElection) -> tuple[StatVarRow, ...]:
    if len(election.family) == len(rows):
        return tuple(rows)
    family = frozenset(election.family)
    return tuple(row for row in rows if row.dcid in family)


def _classes(facts: RoleClassFacts, rows: Iterable[StatVarRow]) -> set[RoleClass]:
    class_of = facts.class_of
    return {class_of[row.dcid] for row in rows}


def _rows_facts(
    index: CodeIndex, five_tuple: FiveTuple, rows: Sequence[StatVarRow]
) -> RoleClassFacts:
    facts, own = five_tuple_facts(index, five_tuple)
    if all(own.get(row.dcid) is row for row in rows):
        return facts
    return role_class_facts(
        {row.dcid: row.constraint_properties for row in rows},
        {row.dcid: _row_roles(row) for row in rows},
    )


def five_tuple_facts(
    index: CodeIndex, five_tuple: FiveTuple
) -> tuple[RoleClassFacts, Mapping[str, StatVarRow]]:
    """A five-tuple the index lacks is never stored, so a client posting arbitrary five-tuples
    cannot grow the memo.
    """
    rows = five_tuple_row_index(index).rows.get(five_tuple)
    if rows is None:
        return role_class_facts({}, {}), {}
    by_five_tuple = _per_index(five_tuple_facts_cache, index, dict)
    cached = by_five_tuple.get(five_tuple)
    if cached is None:
        facts = role_class_facts(
            {row.dcid: row.constraint_properties for row in rows},
            {row.dcid: _row_roles(row) for row in rows},
        )
        cached = by_five_tuple[five_tuple] = (facts, {row.dcid: row for row in rows})
    return cached


def family_for_five_tuple(index: CodeIndex, query: FamilyQuery) -> DatasetFamily:
    """The elected dataset's rows before reduction, in index order. Raises `SourceNotInFamily`."""
    return elect_dataset(index, _matching_rows(index, query), query)


def _matching_rows(index: CodeIndex, query: FamilyQuery) -> tuple[StatVarRow, ...]:
    """Memoised, since the steps of one answer resolve the same query again."""
    memo = _per_index(_matching_rows_cache, index, lambda: _LruMemo(_MATCHING_ROWS_REFS))
    key = family_query_digest(query)
    if (found := memo.get(key)) is not None:
        return found
    allowed = _allowed_values(query.slots)
    family = query_family(index, query)
    rows = tuple(
        row
        for row in (family.rows if family is not None else ())
        if _satisfies(row, allowed) and row.constraint_properties.keys() <= query.slots.keys()
    )
    memo.put(key, rows, max(1, len(rows)))
    return rows


def family_among(
    index: CodeIndex, query: FamilyQuery, datasets: Sequence[str]
) -> DatasetFamily | None:
    """`elect_dataset` among `datasets` alone, which publish one family, in rank order. `None` when
    the index does not decide the query's membership.
    """
    if not datasets or not index_decides(index, query):
        return None
    rows = _matching_rows(index, replace(query, source=datasets[0]))
    return elect_dataset(index, rows, query, among=datasets)


def index_family(index: CodeIndex, query: FamilyQuery) -> DatasetFamily | None:
    """`None` when the index does not decide membership. Raises `SourceNotInFamily` either way, so a
    non-publisher refuses whatever slots the identity declares.
    """
    _refuse_non_publisher(index, query)
    if not index_decides(index, query):
        return None
    return family_for_five_tuple(index, query)


def deciding_query(index: CodeIndex, query: FamilyQuery) -> FamilyQuery:
    """Resolves to the same family as `query`, so Search keys its memo of resolved families by it."""
    keys = _deciding_keys(index, query.five_tuple, query.slots.keys(), query.bound)
    if len(keys) == len(query.slots):
        return query
    return replace(query, slots={prop: query.slots[prop] for prop in query.slots if prop in keys})


def elected_pins(index: CodeIndex, query: FamilyQuery) -> dict[str, str]:
    """The pins of the dataset serving `query`'s family, or those all eligible datasets share.

    A pin is implied by the election, so no sentence states it. A later export may drop a pin, so
    identity decisions read the declared `elected_invariants` instead.
    """
    return dict(_memoised(_elected_pins_cache, index, query, _elected_pins))


def _elected_pins(index: CodeIndex, query: FamilyQuery) -> Mapping[str, str]:
    if query.source is not None and query.source not in publishers(index, query):
        return {}
    elected = family_for_five_tuple(index, query).provenance
    eligible = (elected,) if elected is not None else eligible_datasets(index, query)
    return shared_pins(index, eligible, query.five_tuple)


def elected_invariants(index: CodeIndex, query: FamilyQuery) -> dict[str, str]:
    """The declared invariants of the dataset `query` names, none where the graph walk decides
    membership, since the loader's guarantee covers index rows alone. An unnamed identity may
    elect another dataset in a later export, so nothing is implied for it.
    """
    source = query.source
    if source is None or source not in publishers(index, query):
        return {}
    if not index_decides(index, query):
        return {}
    declaration = index.datasets.get(source)
    return dict(declaration.invariants) if declaration is not None else {}


def invariant_bindings(index: CodeIndex, query: FamilyQuery) -> dict[str, str]:
    """The unbound slots the canonical identity binds to a named dataset's invariants.

    Binding one changes no member. A slot bound otherwise stays as posted. The rule is idempotent,
    so identities differing only in it share one `spec_id`.
    """
    return {
        prop: value
        for prop, value in sorted(elected_invariants(index, query).items())
        if query.slots.get(prop) == ("unbound",)
    }


def canonical_identity(index: CodeIndex, identity: Mapping[str, object]) -> Mapping[str, object]:
    """The canonical identity: invariant slots bound, and `exact` bindings to an invariant spelt as
    value bindings, which select the same rows. Returns `identity` itself when nothing changes,
    as for a pinned arm or a composite.
    """
    asked = MemberQuery(identity)
    if asked.variable is not None or asked.composite is not None:
        return identity
    query = asked.family_query(index)
    invariants = elected_invariants(index, query)
    slots = asked.slots
    bound = invariant_bindings(index, query) | {
        prop: value
        for slot in slots
        if (prop := cast(str, slot["property"])) in invariants
        and slot["binding"] == {"state": "exact", "ref": (value := invariants[prop])}
    }
    if not bound:
        return identity
    return {
        **identity,
        "slots": [
            {**slot, "binding": {"state": "value", "ref": bound[prop]}}
            if (prop := cast(str, slot["property"])) in bound
            else slot
            for slot in slots
        ],
    }


def _memoised[V](
    cache: dict[int, _LruMemo[V]],
    index: CodeIndex,
    query: FamilyQuery,
    compute: Callable[[CodeIndex, FamilyQuery], V],
) -> V:
    memo = _per_index(cache, index, lambda: _LruMemo[V](budget=_MEMO_SIZE))
    key = family_query_digest(query)
    found = memo.get(key)
    if found is None:
        found = compute(index, query)
        memo.put(key, found, 1)
    return found


def prepare_member_views(index: CodeIndex) -> None:
    """Builds the per-index views up front, so the first query does not pay for them."""
    for five_tuple in five_tuple_row_index(index).rows:
        five_tuple_facts(index, five_tuple)


def _per_index[M](cache: dict[int, M], index: CodeIndex, new: Callable[[], M]) -> M:
    memo = cache.get(id(index))
    if memo is None:
        memo = cache[id(index)] = new()
        weakref.finalize(index, cache.pop, id(index), None)
    return memo


def family_query_digest(query: FamilyQuery) -> bytes:
    """The memo key: a sha256 of the canonical JSON, since a binding set of thousands of refs would
    cost memory the budget does not count.
    """
    canonical = json.dumps(
        {
            "five_tuple": asdict(query.five_tuple),
            "slots": sorted(query.slots.items()),
            "source": query.source,
            "role_keys": sorted(query.role_keys),
            "open_role_keys": sorted(query.open_role_keys),
            "scope": (
                None
                if query.scope is None
                else {"allowed": sorted(query.scope.allowed), "named": query.scope.named}
            ),
        },
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).digest()


def shared_pins(index: CodeIndex, datasets: Iterable[str], five_tuple: FiveTuple) -> dict[str, str]:
    return _held_alike([index.dataset_pins.get((dataset, five_tuple), {}) for dataset in datasets])


def _held_alike(values: Sequence[Mapping[str, str]]) -> dict[str, str]:
    if not values:
        return {}
    return {
        prop: value
        for prop, value in values[0].items()
        if all(other.get(prop) == value for other in values[1:])
    }


def absent_member_reads_zero(index: CodeIndex, dataset: str | None) -> bool:
    """Whether a member with no observation adds zero to a sum over `dataset`'s family. `False`,
    meaning unknown, when `dataset` is `None`. The mint and Search both read this.
    Overlapping-account datasets read zero only per year (`absent_reads_zero_in`).
    """
    return dataset is not None and index.absent_observation(dataset) == "zero"


def reports_overlapping_accounts(index: CodeIndex, dataset: str | None) -> bool:
    declared = None if dataset is None else index.datasets.get(dataset)
    return declared is not None and declared.members_report_overlapping_accounts


def overlapping_reporters(codes: CodeIndex | None) -> frozenset[str]:
    """The member provenances of every overlapping-accounts dataset, whose `reporting_organisation`
    rows the engine counts. The export refuses two such datasets, so this set agrees with a
    Datasets groupby, which judges one dataset at a time.
    """
    if codes is None:
        return frozenset()
    return frozenset(
        provenance
        for dataset in codes.datasets
        if reports_overlapping_accounts(codes, dataset)
        for provenance in codes.provenances_of(dataset)
    )


def absent_reads_zero_in(
    index: CodeIndex,
    dataset: str | None,
    provenance: str | None,
    year: int | None,
    *,
    held_years: Callable[[str], AbstractSet[int]] | None,
) -> bool:
    """A dataset with overlapping accounts reads zero only in a year the member `provenance` filed
    something, since otherwise it has no account to read a zero from.
    """
    if not absent_member_reads_zero(index, dataset):
        return False
    if not reports_overlapping_accounts(index, dataset):
        return True
    return (
        provenance is not None
        and year is not None
        and held_years is not None
        and year in held_years(provenance)
    )


def absence_reads_zero_over(
    index: CodeIndex,
    dataset: str | None,
    *,
    members: Iterable[str],
    years: Iterable[int] | None,
    held_years: Callable[[str], AbstractSet[int]] | None,
) -> bool:
    """`absent_reads_zero_in` over the whole window, so Search marks a sum summable only where the
    Datasets collapse reads every missing row as zero. Empty `members` is not summable under
    overlapping accounts.
    """
    if not absent_member_reads_zero(index, dataset):
        return False
    if not reports_overlapping_accounts(index, dataset):
        return True
    if years is None or held_years is None:
        return False
    window = frozenset(years)
    held = [held_years(member) for member in members]
    return bool(held) and all(window <= member_years for member_years in held)


def listed_group(index: CodeIndex, query: FamilyQuery, *, member_cap: int) -> MemberGroup | None:
    """The graph walk's group elected from the index alone, when it has a listed row, else `None`.

    The export guarantees every `StatVar` of such a five-tuple is indexed or listed, and this avoids
    the walk's slow reads. Raises `MemberEnumerationTooLarge`, `MemberRoleDisagreement` and
    `DegenerateObservationProperties`.
    """
    arcs = listed_family_arcs(index, query)
    if arcs is None:
        return None
    group = group_of_arcs(
        query.five_tuple,
        arcs,
        slots=query.slots,
        readings=absent_readings(index),
        member_cap=member_cap,
        role_keys=query.role_keys,
        open_role_keys=query.open_role_keys,
    )
    listed = index.listed_by_five_tuple[query.five_tuple]
    if frozenset(row.dcid for row in listed).isdisjoint(group.family):
        return None
    return group


def listed_family_arcs(
    index: CodeIndex, query: FamilyQuery
) -> dict[str, dict[str, tuple[str, ...]]] | None:
    listed = index.listed_by_five_tuple.get(query.five_tuple)
    if not listed:
        return None
    keys = query.slots.keys()
    # The walk rejects a `StatVar` with a property the query has no slot for, so drop them early.
    return {
        row.dcid: _row_arcs(row)
        for row in (*five_tuple_row_index(index).rows.get(query.five_tuple, ()), *listed)
        if row.constraint_properties.keys() <= keys
    }


def _row_arcs(row: StatVarRow) -> dict[str, tuple[str, ...]]:
    return {
        "typeOf": (_STATISTICAL_VARIABLE,),
        "populationType": _arc(row.population_type),
        "measuredProperty": _arc(row.measured_property),
        "statType": _arc(row.stat_type),
        "measurementQualifier": _arc(row.measurement_qualifier),
        "measurementDenominator": _arc(row.measurement_denominator),
        "observationProperties": row.observation_properties,
        "constraintProperties": tuple(row.constraint_properties),
        **{prop: (value,) for prop, value in row.constraint_properties.items()},
    }


def _arc(value: str | None) -> tuple[str, ...]:
    return () if value is None else (value,)


def antichain_minimal_rows(index: CodeIndex, rows: Sequence[StatVarRow]) -> tuple[StatVarRow, ...]:
    order = [row.dcid for row in rows]
    keys_by_dcid = {row.dcid: frozenset(row.constraint_properties) for row in rows}
    kept_dcids = antichain_minimal_ids(keys_by_dcid, order, readings=absent_readings(index))
    rows_by_dcid = {row.dcid: row for row in rows}
    return tuple(rows_by_dcid[dcid] for dcid in kept_dcids)


__all__ = [
    "DatasetFamily",
    "FamilyQuery",
    "MemberQuery",
    "SourceNotInFamily",
    "absence_reads_zero_over",
    "absent_member_reads_zero",
    "absent_readings",
    "absent_reads_zero_in",
    "antichain_minimal_rows",
    "bind_slot_value",
    "canonical_identity",
    "carried_properties",
    "dataset_declares_roles",
    "datasets_carry",
    "deciding_query",
    "elect_dataset",
    "elected_invariants",
    "elected_pins",
    "eligible_among",
    "eligible_datasets",
    "family_among",
    "family_declares_roles",
    "family_for_five_tuple",
    "family_query_digest",
    "five_tuple_rows",
    "index_covers_slot_keys",
    "index_decides",
    "index_family",
    "invariant_bindings",
    "is_opt_in",
    "key_sets_cover",
    "listed_family_arcs",
    "listed_group",
    "offers_slot",
    "option_families",
    "pinned_refs",
    "prepare_member_views",
    "publishers",
    "query_family",
    "reports_overlapping_accounts",
    "shared_pins",
]
