from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    ConceptRelation,
    CounterpartRelation,
    DatasetDeclaration,
    DeclaredDefault,
    PartlyStatedValue,
    PartyRow,
    StatVarRow,
    declared_composite_reads,
)
from dfo_data_tools.indexes.statvar_members.types import FIVE_TUPLE_MEMBERS, FiveTuple

NO_IMPLIED: Mapping[str, str] = MappingProxyType({})


type BindingKey = frozenset[tuple[str, frozenset[str]]]


_INVERSE_RELATION: Mapping[CounterpartRelation, CounterpartRelation] = MappingProxyType(
    {"exact": "exact", "narrower": "broader", "broader": "narrower"}
)


def binding_key(bindings: Mapping[str, Collection[str]]) -> BindingKey:
    """`bindings` as a hashable key: each code system with its set of codes."""
    return frozenset((system, frozenset(codes)) for system, codes in bindings.items())


def relation_to_binding(source: ConceptRelation, target: ConceptRelation) -> CounterpartRelation:
    """The scope of a concept's `target` member against its `source` member, from each one's
    relation to the concept (`CodeIndex.counterpart`)."""
    if source == "exact":
        return target
    if target == "exact":
        return _INVERSE_RELATION[source]
    return target if target != source else "overlapping"


class DuplicateDcid(ValueError):
    """Two rows -- code or `StatVar` -- in the same index share one dcid, or
    two code rows in the same code system share one code string."""


class CyclicParent(ValueError):
    """A code row's `parent` chain, or a `value_parents` chain, revisits a
    dcid already in that chain, as a self-parent or a longer cycle does.
    `descendants`'s breadth-first walk and `value_ancestors` follow these
    relations, so a cycle here would otherwise grow their result without
    bound."""


class UnknownPartyParent(ValueError):
    """A party row's `parent` names no party row of the index. The export writes only a parent
    the index has (`PartyRow.parent`), so the chain `CodeIndex.party_ancestors` walks and the
    types a reader checks on it stay inside `parties`."""


class CrossSystemParent(ValueError):
    """A code row's `parent` names a row in a different `code_system`.
    `specializationOf` orders one code system's codes, so a parent from
    another system would walk `descendants`/`covering_roots` outside the
    vocabulary and roll that other system's members up as this one's
    siblings."""


class InvalidDeclaredDefault(ValueError):
    """A default code belongs outside its declaring system, or a `when_bound_under` code is
    missing or belongs to that system. Defaults scope over another system's slot."""


def row_five_tuple(row: StatVarRow) -> FiveTuple:
    """Returns the row's five fields as a resolved `FiveTuple`.

    Exported rows set `denominator_unresolved=False`."""
    return FiveTuple(
        population_type=row.population_type,
        measured_property=row.measured_property,
        stat_type=row.stat_type,
        measurement_qualifier=row.measurement_qualifier,
        measurement_denominator=row.measurement_denominator,
    )


def five_tuple_values(five_tuples: Collection[FiveTuple]) -> dict[str, frozenset[str]]:
    """The values `five_tuples` state for each `FiveTuple` member, by its field name."""
    return {
        field: frozenset(
            value for five_tuple in five_tuples if (value := getattr(five_tuple, field)) is not None
        )
        for field in FIVE_TUPLE_MEMBERS
    }


# The sort key of a row with no code. It sorts above every code string, so a code the publisher
# left uncoded (`CodeSystemConfig.uncoded`) follows its system's coded rows.
_UNCODED_KEY = "\U0010ffff"


def code_order(row: CodeRow) -> tuple[str, str]:
    """The order of one system's code rows: by `CodeRow.code` as a string, then the rows with
    no code by dcid. A system whose rows have no code orders by dcid alone."""
    return (_UNCODED_KEY if row.code is None else row.code, row.dcid)


def datasets_by_five_tuple(
    statvars: Iterable[StatVarRow], datasets: Mapping[str, DatasetDeclaration]
) -> dict[FiveTuple, tuple[str, ...]]:
    """Maps each five-tuple to the datasets publishing any of its rows, lowest
    `DatasetDeclaration.rank` first. A provenance no dataset declares follows the declared
    ones, and provenance breaks a tie. A row with no provenance belongs to no dataset."""
    publishers: dict[FiveTuple, set[str]] = defaultdict(set)
    for row in statvars:
        publishers[row_five_tuple(row)].update(row.datasets)

    def serving_order(provenance: str) -> tuple[bool, int, str]:
        declaration = datasets.get(provenance)
        return (declaration is None, declaration.rank if declaration else 0, provenance)

    return {
        five_tuple: tuple(sorted(provenances, key=serving_order))
        for five_tuple, provenances in publishers.items()
        if provenances
    }


def partly_stated_five_tuples(
    statvars: Iterable[StatVarRow], declared: PartlyStatedValue
) -> frozenset[FiveTuple]:
    """The five-tuples `declared` is stated partly on: those where a row of its dataset states
    the property with the declared value and another row of the dataset states nothing on the
    property. A five-tuple whose dataset rows all state the property, or none state the value,
    is not among them. The loader refuses a declaration with no such five-tuple."""
    stating: set[FiveTuple] = set()
    silent: set[FiveTuple] = set()
    for row in statvars:
        if declared.provenance not in row.datasets:
            continue
        stated = row.constraint_properties.get(declared.property_dcid)
        if stated == declared.value_dcid:
            stating.add(row_five_tuple(row))
        elif stated is None:
            silent.add(row_five_tuple(row))
    return frozenset(stating & silent)


def partly_stated_by_five_tuple(
    statvars: Iterable[StatVarRow], declared: Iterable[PartlyStatedValue]
) -> dict[FiveTuple, dict[str, frozenset[tuple[str, str]]]]:
    """Maps each five-tuple to the declared (property, value) pairs each dataset states
    partly on it (`partly_stated_five_tuples`)."""
    statvars = tuple(statvars)
    partly: dict[FiveTuple, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    for value in declared:
        for five_tuple in partly_stated_five_tuples(statvars, value):
            partly[five_tuple][value.provenance].add((value.property_dcid, value.value_dcid))
    return {
        five_tuple: {provenance: frozenset(pairs) for provenance, pairs in by_provenance.items()}
        for five_tuple, by_provenance in partly.items()
    }


@dataclass(frozen=True)
class IndexFamily:
    """The rows of one five-tuple that one property set describes, and the datasets
    publishing them.

    The datasets publishing a five-tuple form one family when their rows there include the same
    constraint properties (`properties`, the union over each dataset's rows), and separate
    families when they do not: the CRS and DAC1 both publish ODA disbursements, under
    `crs*` and `dac1AidType` codes, and so are two families. A family is what an election
    elects among (`dfo_data_tools.indexes.code_index.views.members.elect_dataset`), what a Search shape is built from,
    and what an identity's named dataset or slot keys select
    (`dfo_data_tools.indexes.code_index.views.members.query_family`). A row no dataset publishes joins the one family
    whose properties include the row's. If there is no unique match, it joins a family
    without a dataset. The identity taxonomy groups rows its way
    (`taxonomy_families_by_five_tuple`)."""

    five_tuple: FiveTuple
    properties: frozenset[str]
    """The constraint properties the family's rows carry."""
    datasets: tuple[str, ...]
    """The datasets publishing the family's rows, in serving order
    (`DatasetDeclaration.rank`)."""
    rows: tuple[StatVarRow, ...]
    """The family's rows, in index order."""
    key_sets: frozenset[frozenset[str]]
    """The distinct constraint-property sets of `rows`."""

    @cached_property
    def roles(self) -> frozenset[str]:
        """The roles any row declares."""
        return frozenset(role for row in self.rows for role in row.observation_properties)

    @cached_property
    def values(self) -> Mapping[str, tuple[str, ...]]:
        """The values the rows state on each constraint property, properties and values in
        the order the rows first state them."""
        stated: dict[str, dict[str, None]] = {}
        for row in self.rows:
            for prop, value in row.constraint_properties.items():
                stated.setdefault(prop, {})[value] = None
        return {prop: tuple(values) for prop, values in stated.items()}

    @property
    def common_properties(self) -> frozenset[str]:
        """The constraint properties every row states."""
        return frozenset.intersection(*self.key_sets)

    def covers(self, keys: AbstractSet[str]) -> bool:
        """Whether `keys` has every constraint property of one of the family's rows."""
        return any(row_keys <= keys for row_keys in self.key_sets)


def families_by_five_tuple(
    statvars: Iterable[StatVarRow], datasets: Mapping[str, DatasetDeclaration]
) -> dict[FiveTuple, tuple[IndexFamily, ...]]:
    """Groups each five-tuple's rows into its families (`IndexFamily`), in the serving order
    of each family's first dataset, a family with no dataset last."""
    rows_by_five_tuple: dict[FiveTuple, list[StatVarRow]] = defaultdict(list)
    for row in statvars:
        rows_by_five_tuple[row_five_tuple(row)].append(row)

    def serving_order(provenance: str) -> tuple[bool, int, str]:
        declaration = datasets.get(provenance)
        return (declaration is None, declaration.rank if declaration else 0, provenance)

    families: dict[FiveTuple, tuple[IndexFamily, ...]] = {}
    for five_tuple, rows in rows_by_five_tuple.items():
        carried: dict[str, set[str]] = defaultdict(set)
        unpublished: set[str] = set()
        for row in rows:
            for provenance in row.datasets:
                carried[provenance].update(row.constraint_properties)
            if not row.datasets:
                unpublished.update(row.constraint_properties)
        groups: dict[frozenset[str], list[str]] = defaultdict(list)
        for provenance, properties in carried.items():
            groups[frozenset(properties)].append(provenance)
        # Rows no dataset publishes join the one family whose properties include theirs.
        holding = [properties for properties in groups if unpublished <= properties]
        home = holding[0] if len(holding) == 1 else frozenset(unpublished)
        if any(not row.datasets for row in rows):
            groups.setdefault(home, [])
        built: list[IndexFamily] = []
        for properties, provenances in groups.items():
            members = tuple(
                row
                for row in rows
                if set(row.datasets) & set(provenances) or (not row.datasets and properties == home)
            )
            built.append(
                IndexFamily(
                    five_tuple=five_tuple,
                    properties=properties,
                    datasets=tuple(sorted(provenances, key=serving_order)),
                    rows=members,
                    key_sets=frozenset(frozenset(row.constraint_properties) for row in members),
                )
            )
        built.sort(
            key=lambda family: (
                serving_order(family.datasets[0]) if family.datasets else (True, 0, "~")
            )
        )
        families[five_tuple] = tuple(built)
    return families


def taxonomy_families_by_five_tuple(
    statvars: Iterable[StatVarRow],
    datasets: Mapping[str, DatasetDeclaration],
    *,
    declared: AbstractSet[str],
) -> dict[FiveTuple, tuple[IndexFamily, ...]]:
    """Groups every five-tuple's rows into the families of the identity taxonomy, in the
    serving order of every family's first dataset, the family of undeclared rows last.

    The rows of the `declared` provenances split into families by property set, as in
    `families_by_five_tuple`. The rows no declared provenance publishes form one family of the five-tuple whose properties are the
    union over those rows. They are the rows of
    undeclared provenances (base Data Commons) and those with no provenance (UN System
    Data Commons indicators). So every such variable sits in one family. The code index
    groups its rows by `families_by_five_tuple`."""
    rows_by_five_tuple: dict[FiveTuple, list[StatVarRow]] = defaultdict(list)
    for row in statvars:
        rows_by_five_tuple[row_five_tuple(row)].append(row)

    def serving_order(provenance: str) -> tuple[bool, int, str]:
        declaration = datasets.get(provenance)
        return (declaration is None, declaration.rank if declaration else 0, provenance)

    families: dict[FiveTuple, tuple[IndexFamily, ...]] = {}
    for five_tuple, rows in rows_by_five_tuple.items():
        carried: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            for provenance in row.datasets:
                if provenance in declared:
                    carried[provenance].update(row.constraint_properties)
        groups: dict[frozenset[str], list[str]] = defaultdict(list)
        for provenance, properties in carried.items():
            groups[frozenset(properties)].append(provenance)
        built = [
            _family(
                five_tuple,
                tuple(row for row in rows if set(row.datasets) & set(provenances)),
                tuple(sorted(provenances, key=serving_order)),
            )
            for provenances in groups.values()
        ]
        built.sort(key=lambda family: serving_order(family.datasets[0]))
        undeclared = tuple(row for row in rows if not set(row.datasets) & declared)
        if undeclared:
            provenances = {p for row in undeclared for p in row.datasets}
            built.append(_family(five_tuple, undeclared, tuple(sorted(provenances))))
        families[five_tuple] = tuple(built)
    return families


def _family(
    five_tuple: FiveTuple, rows: tuple[StatVarRow, ...], datasets: tuple[str, ...]
) -> IndexFamily:
    key_sets = frozenset(frozenset(row.constraint_properties) for row in rows)
    return IndexFamily(
        five_tuple=five_tuple,
        properties=frozenset().union(*key_sets),
        datasets=datasets,
        rows=rows,
        key_sets=key_sets,
    )


def dataset_pins(
    statvars: Iterable[StatVarRow], code_systems: Iterable[str]
) -> dict[tuple[str, FiveTuple], dict[str, str]]:
    """Maps each dataset and five-tuple it publishes to the code-system properties that
    every one of the dataset's rows of the five-tuple includes with one value, and that
    value. Measure axes are not declared code systems, so no measure axis is pinned."""
    rows_by_key: dict[tuple[str, FiveTuple], list[StatVarRow]] = defaultdict(list)
    for row in statvars:
        five_tuple = row_five_tuple(row)
        for provenance in row.datasets:
            rows_by_key[provenance, five_tuple].append(row)
    pins: dict[tuple[str, FiveTuple], dict[str, str]] = {}
    for key, rows in rows_by_key.items():
        pinned: dict[str, str] = {}
        for code_system in sorted(code_systems):
            held = {row.constraint_properties.get(code_system) for row in rows}
            if len(held) == 1 and (value := held.pop()) is not None:
                pinned[code_system] = value
        pins[key] = pinned
    return pins


PARTY_READING_VERSION = 3
"""The version of the rules that read a party's cells from its row (`PartyRow.kinds_over`,
`PartyRow.marker_over`, `PartyRow.publishes`), hashed into `CodeIndex.enrichment_digest`.
Bump it when those rules change what a row reads, so every file holding party cells
re-renders under the new reading although no row changed."""


def enrichment_digest(parties: Iterable[PartyRow]) -> str:
    """The hex SHA-256 of `PARTY_READING_VERSION`, each declared composite's component tables
    and the table and bound destination total it reads markers through
    (`declared_composite_reads`), sorted by composite, and `parties`'
    `(dcid, kind, party_class, whole markers, dataset kinds, published, parent)` rows, sorted by
    dcid,
    each marker as `(dataset, covers, years)`, each dataset kind as `(dataset, kind)` and each
    publication as `(dataset, axis)`. Neither row order nor a label or group change moves it.
    The markers are in it, windows included, because a whole total's frame cell depends on the
    row's dataset and on whether its year falls inside the window, and the dataset kinds
    because a party's kind and class cells depend on the row's dataset. The publications are
    in it because they decide which kind or marker a reader takes and which roles can have a
    total (`PartyRow.publishes`), and the composites' tables and bound totals because a
    composite provenance reads its kinds and markers through them. The parent is in it
    because a bound party reads its descendants' rows (`CodeIndex.party_closure`)."""
    rows = sorted(
        (
            party.dcid,
            party.kind,
            party.party_class,
            [(marker.dataset, sorted(marker.covers), marker.years) for marker in party.whole],
            *([list(party.dataset_kinds)] if party.dataset_kinds else []),
            list(party.published),
            party.parent,
        )
        for party in parties
    )
    composites = sorted(
        (ref, list(read.tables), read.marker_table, read.bound_total)
        for ref, read in declared_composite_reads().items()
    )
    payload = [PARTY_READING_VERSION, composites, rows]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def check_consistent_parents(codes_by_dcid: dict[str, CodeRow]) -> None:
    """Raises `CrossSystemParent` for a parent in another code system.

    Missing parent rows are left for `_root_of` to treat as chain roots."""
    for row in codes_by_dcid.values():
        if row.parent is None:
            continue
        parent_row = codes_by_dcid.get(row.parent)
        if parent_row is not None and parent_row.code_system != row.code_system:
            raise CrossSystemParent(
                f"code row {row.dcid!r} in code system {row.code_system!r} has parent "
                f"{row.parent!r} in code system {parent_row.code_system!r}"
            )


def check_acyclic_parents(parent_of: Mapping[str, str | None], *, relation: str) -> None:
    """Raises `CyclicParent` when a chain of `parent_of` revisits a dcid. Each dcid has at
    most one parent. `relation` names the relation in the error.

    Chains reaching a resolved dcid or one absent from `parent_of` terminate."""
    resolved: set[str] = set()
    for start_dcid in parent_of:
        if start_dcid in resolved:
            continue
        chain: list[str] = []
        node: str | None = start_dcid
        while node is not None and node not in resolved:
            if node in chain:
                cycle = [*chain[chain.index(node) :], node]
                raise CyclicParent(f"{relation} relation forms a cycle: {' -> '.join(cycle)}")
            chain.append(node)
            node = parent_of.get(node)
        resolved.update(chain)


def check_declared_defaults(
    declarations: Mapping[str, CodeSystemDeclaration], codes_by_dcid: dict[str, CodeRow]
) -> None:
    """Raises `InvalidDeclaredDefault` for a default code outside its system or an invalid
    `when_bound_under` dcid."""
    for declaration in declarations.values():
        for default in declaration.defaults:
            _check_declared_default(declaration, default, codes_by_dcid)


def _check_declared_default(
    declaration: CodeSystemDeclaration, default: DeclaredDefault, codes_by_dcid: dict[str, CodeRow]
) -> None:
    """One default of `declaration` checked as `check_declared_defaults` describes."""
    code_row = codes_by_dcid.get(default.code)
    if code_row is None or code_row.code_system != declaration.code_system:
        raise InvalidDeclaredDefault(
            f"code system {declaration.code_system!r} declares default code "
            f"{default.code!r}, which is not a row of that code system"
        )
    for scoping_dcid in default.when_bound_under:
        scoping_row = codes_by_dcid.get(scoping_dcid)
        if scoping_row is None:
            raise InvalidDeclaredDefault(
                f"code system {declaration.code_system!r} declares a default "
                f"when_bound_under code {scoping_dcid!r}, which this index holds no "
                "row for"
            )
        if scoping_row.code_system == declaration.code_system:
            raise InvalidDeclaredDefault(
                f"code system {declaration.code_system!r} declares a default "
                f"when_bound_under code {scoping_dcid!r} in its own code system -- a "
                "default cannot condition on the slot it defaults"
            )


CANDIDATE_HITS = 8
"""The most lexical hits one phrase's candidate menu keeps (`CodeIndex.candidate_codes`)."""


CANDIDATE_LIMIT = 24
"""The most codes one phrase's candidate menu holds (`CodeIndex.candidate_codes`)."""


@dataclass(frozen=True, slots=True)
class CandidateCodes:
    """A phrase's candidate menu (`CodeIndex.candidate_codes`): its lexical `hits`, the
    codes sharing a word of the phrase, in rank order, and every code of the menu in menu
    order, the hits first. Both are empty when no code shares a word of the phrase."""

    hits: tuple[str, ...]
    codes: tuple[str, ...]


def fold_word(word: str) -> str:
    """`word` casefolded, less one trailing "s" when it is longer than two letters.
    Candidate retrieval applies this one plural limit to query words and code text
    alike."""
    folded = word.casefold()
    return folded[:-1] if len(folded) > 2 and folded.endswith("s") else folded


def fold_text(text: str) -> str:
    """`text` casefolded, with its whitespace runs collapsed to one space and stripped: the
    fold `CodeIndex.codes_by_text` compares a query and a code's texts under."""
    return " ".join(text.casefold().split())


def dedupe_first_seen(groups: Iterable[Iterable[str]]) -> tuple[str, ...]:
    """Flattens resolved groups, keeping each dcid's first occurrence.

    Descendant expansion can return the same dcid for multiple input refs."""
    seen: set[str] = set()
    result: list[str] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.add(item)
                result.append(item)
    return tuple(result)
