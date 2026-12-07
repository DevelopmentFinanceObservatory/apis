"""`CodeIndex`: the in-memory, queryable catalogue built from parsed rows and
declarations. No graph access and no file I/O here -- `loader.parse_index`
constructs one of these from a code index document.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from dfo_data_tools.indexes.code_index.model.types import (
    ANY_AXIS,
    POPULATION_CLASS,
    AbsentObservation,
    Bound,
    BoundSet,
    BroadReading,
    CodeRow,
    CodeSystemDeclaration,
    CompositeDeclaration,
    Concept,
    ConceptMember,
    ConceptRelation,
    ConstraintQuery,
    Counterpart,
    CounterpartRelation,
    DatasetDeclaration,
    DeclaredDefault,
    HouseDefaultCase,
    ImpliedValue,
    IndexStamp,
    LevelOption,
    MeasureClassDeclaration,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyRow,
    Quantity,
    ShapeSlotDefault,
    SourceCodeRow,
    StatTypeWordDeclaration,
    StatVarRow,
    UnitPin,
    WholeTotalSet,
    declared_composite_reads,
    party_ancestors,
    party_kind,
)
from dfo_data_tools.indexes.code_index.tokens import Token, TokenLookup, word_tokens
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.vocabulary.columns import UNKNOWN_ROLE_NOUN, role_noun
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, axis_for_role

_NO_IMPLIED: Mapping[str, str] = MappingProxyType({})


type _BindingKey = frozenset[tuple[str, frozenset[str]]]

_INVERSE_RELATION: Mapping[CounterpartRelation, CounterpartRelation] = MappingProxyType(
    {"exact": "exact", "narrower": "broader", "broader": "narrower"}
)


def _binding_key(bindings: Mapping[str, Collection[str]]) -> _BindingKey:
    """`bindings` as a hashable key: each code system with its set of codes."""
    return frozenset((system, frozenset(codes)) for system, codes in bindings.items())


def _relation_to_binding(source: ConceptRelation, target: ConceptRelation) -> CounterpartRelation:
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


# The sort key of a row with no code. It sorts above every code string, so a code the publisher
# left uncoded (`CodeSystemConfig.uncoded`) follows its system's coded rows.
_UNCODED_KEY = "\U0010ffff"


def code_order(row: CodeRow) -> tuple[str, str]:
    """The order of one system's code rows: by `CodeRow.code` as a string, then the rows with
    no code by dcid. A system whose rows have no code orders by dcid alone."""
    return (_UNCODED_KEY if row.code is None else row.code, row.dcid)


def _datasets_by_five_tuple(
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


def _partly_stated_by_five_tuple(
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


@dataclass(frozen=True, slots=True)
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
    without a dataset."""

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

    def covers(self, keys: AbstractSet[str]) -> bool:
        """Whether `keys` has every constraint property of one of the family's rows."""
        return any(row_keys <= keys for row_keys in self.key_sets)


def _families_by_five_tuple(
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


def _dataset_pins(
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


def _enrichment_digest(parties: Iterable[PartyRow]) -> str:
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


def _check_consistent_parents(codes_by_dcid: dict[str, CodeRow]) -> None:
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


def _check_acyclic_parents(parent_of: Mapping[str, str | None], *, relation: str) -> None:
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


def _check_declared_defaults(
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
    """One default of `declaration` checked as `_check_declared_defaults` describes."""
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


class CodeIndex:
    """Read-only index. Lookup tables are built once in `__init__`."""

    __slots__ = (
        "__weakref__",
        "_children_by_parent",
        "_code_systems_by_dataset",
        "_codes_by_dcid",
        "_codes_by_system_code",
        "_codes_by_text",
        "_codes_by_tokens",
        "_codes_by_word",
        "_composites",
        "_concept_by_binding",
        "_concepts_by_id",
        "_dataset_by_provenance",
        "_default_families",
        "_default_families_by_five_tuple",
        "_implied_by_measure",
        "_members_by_source_code",
        "_multi_system_members",
        "_nested_within",
        "_partly_stated_by_five_tuple",
        "_party_children",
        "_provenances_by_dataset",
        "_quantity_by_dataset",
        "_source_codes_by_dcid",
        "_statvars_by_dcid",
        "_units_by_source_code",
        "_whole_sets_by_phrase",
        "_words_by_code",
        "broad_readings",
        "codes",
        "codes_by_system",
        "concepts",
        "dataset_pins",
        "datasets",
        "datasets_by_five_tuple",
        "declarations",
        "enrichment_digest",
        "families_by_five_tuple",
        "family_by_dcid",
        "implied_values",
        "listed_by_five_tuple",
        "listed_statvars",
        "measure_classes",
        "official_exclusions",
        "parties",
        "partly_stated_values",
        "party_types",
        "population_totals_by_axis",
        "quantities",
        "shape_slot_defaults",
        "side_classes",
        "slot_plain_names",
        "source_code_provenances",
        "source_codes",
        "stamp",
        "stat_type_words",
        "statvars",
        "totals_by_group",
        "value_parents",
        "variable_aliases",
        "variables_by_provenance",
        "whole_total_sets",
    )

    def __init__(
        self,
        *,
        stamp: IndexStamp,
        declarations: Iterable[CodeSystemDeclaration],
        codes: Iterable[CodeRow],
        statvars: Iterable[StatVarRow],
        datasets: Iterable[DatasetDeclaration] = (),
        dataset_members: Mapping[str, Sequence[str]] | None = None,
        party_types: Mapping[str, PartyKind | None] | None = None,
        parties: Iterable[PartyRow] = (),
        listed_statvars: Iterable[StatVarRow] = (),
        shape_slot_defaults: Iterable[ShapeSlotDefault] = (),
        broad_readings: Iterable[BroadReading] = (),
        partly_stated_values: Iterable[PartlyStatedValue] = (),
        implied_values: Iterable[ImpliedValue] = (),
        measure_classes: Iterable[MeasureClassDeclaration] = (),
        variable_aliases: Mapping[str, str] | None = None,
        slot_plain_names: Mapping[str, str] | None = None,
        stat_type_words: Iterable[StatTypeWordDeclaration] = (),
        source_codes: Iterable[SourceCodeRow] = (),
        value_parents: Mapping[str, str] | None = None,
        whole_total_sets: Iterable[WholeTotalSet] = (),
        composites: Iterable[CompositeDeclaration] = (),
        quantities: Iterable[Quantity] = (),
        concepts: Iterable[Concept] = (),
        official_exclusions: Mapping[tuple[str, str], frozenset[str]] | None = None,
    ) -> None:
        self.stamp = stamp
        self.official_exclusions: Mapping[tuple[str, str], frozenset[str]] = MappingProxyType(
            dict(official_exclusions or {})
        )
        """The private donors each `(variable, table)` of an official-finance measure leaves
        out of its donor side, recorded before the loader dropped any publication
        (`code_index.donor_classes.official_exclusions`)."""
        self._composites = {composite.provenance: composite for composite in composites}
        self.quantities = tuple(quantities)
        """The quantities several datasets publish (`Quantity`), each holding the datasets the
        index declares."""
        self._quantity_by_dataset = {
            dataset: quantity for quantity in self.quantities for dataset in quantity.datasets
        }
        self.concepts = tuple(concepts)
        """The concepts the tables state in their own codes (`Concept`), in declaration
        order."""
        self._concepts_by_id = {concept.id: concept for concept in self.concepts}
        self._concept_by_binding: dict[_BindingKey, tuple[Concept, ConceptMember]] = {
            frozenset(member.bindings().items()): (concept, member)
            for concept in self.concepts
            for member in concept.members
        }
        self._multi_system_members = tuple(
            sorted(
                (
                    member
                    for concept in self.concepts
                    for member in concept.members
                    if len(member.codes) > 1
                ),
                key=lambda member: -len(member.codes),
            )
        )
        self.shape_slot_defaults = tuple(shape_slot_defaults)
        """The open-slot defaults declared per `populationType` for properties outside the
        code systems, in declaration order."""
        self.broad_readings = tuple(broad_readings)
        """The constraint values a question's words read as a broader value unless it names
        a value on another property (`BroadReading`), in declaration order."""
        self.partly_stated_values = tuple(partly_stated_values)
        """The constraint values a dataset states on only some of its series
        (`PartlyStatedValue`), in declaration order."""
        self.implied_values = tuple(implied_values)
        """The constraint values each measure's headline series already means
        (`ImpliedValue`), in declaration order."""
        implied_by_measure: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        for implied in self.implied_values:
            implied_by_measure[(implied.population_type, implied.measured_property)][
                implied.property_dcid
            ] = implied.value_dcid
        self._implied_by_measure = {
            measure: MappingProxyType(values) for measure, values in implied_by_measure.items()
        }
        self.measure_classes = tuple(measure_classes)
        """The patterns naming each measure class, in declaration order."""
        self.variable_aliases: dict[str, str] = dict(variable_aliases or {})
        """Lowercase words recall reads as the full term each stands for, applied to the
        variable query alone."""
        self.slot_plain_names: dict[str, str] = dict(slot_plain_names or {})
        """The noun naming each constraint property no code system declares, as a question
        names its slot (`code_index.declarations.SLOT_PLAIN_NAMES`)."""
        self.stat_type_words = tuple(stat_type_words)
        """The patterns naming a statType other than `measuredValue`, in declaration order;
        the frame reads the first that matches (`search.engine.frame`)."""
        self.codes = tuple(codes)
        self.statvars = tuple(statvars)
        self.listed_statvars = tuple(listed_statvars)
        """The StatVars of the datasets no code system enumerates, World Bank IDS among
        them, listed from the release's series with the provenances they give them. They are
        member rows alone: no family, dataset election, measure axis or shape reads them,
        and `code_index.members.listed_group` elects members over them in place of the
        graph walk."""
        self.source_codes = tuple(source_codes)
        """The StatVars each publisher's series code names under each provenance holding it
        (`SourceCodeRow`). The export reads them from the `sourceIndicatorCode` arcs of
        `listed_statvars`."""
        self.value_parents: dict[str, str] = dict(value_parents or {})
        """The `specializationOf` parent of each constraint value a listed StatVar holds, for
        the values with one (`IDSDebtorTypeGG` to `IDSDebtorTypePS`)."""
        _check_acyclic_parents(self.value_parents, relation="value parent")
        self.declarations: dict[str, CodeSystemDeclaration] = {
            d.code_system: d for d in declarations
        }
        nested_within: dict[str, list[str]] = defaultdict(list)
        for declaration in self.declarations.values():
            for child, ancestor in declaration.nested_within:
                nested_within[child].append(ancestor)
        self._nested_within = {child: tuple(above) for child, above in nested_within.items()}
        self.datasets: dict[str, DatasetDeclaration] = {d.id: d for d in datasets}
        members = dataset_members or {}
        self._provenances_by_dataset: dict[str, tuple[str, ...]] = {
            dataset: tuple(sorted(members.get(dataset, (dataset,)))) for dataset in self.datasets
        }
        self._dataset_by_provenance: dict[str, str] = {}
        for dataset, provenances in self._provenances_by_dataset.items():
            for provenance in provenances:
                holder = self._dataset_by_provenance.setdefault(provenance, dataset)
                if holder != dataset:
                    raise DuplicateDcid(
                        f"provenance {provenance!r} is a member of datasets {holder!r} and "
                        f"{dataset!r}"
                    )
        self.party_types: dict[str, PartyKind | None] = dict(party_types or {})
        """The kind each graph type gives a party (`code_index.types.party_kind`), for every
        type a party of a declared dataset carries. A type mapped to `None` gives no kind of
        its own."""
        self.parties: dict[str, PartyRow] = {}
        """Every party a declared dataset publishes, by dcid, with its kind and the group a
        total holds."""
        self.totals_by_group: dict[str, PartyRow] = {}
        """The total that holds each group (`PartyRow.totals`), by the group as search names
        it, whether or not it equals the sum of the group's members (`PartyRow.sums_members`)."""
        for party in parties:
            if party.dcid in self.parties:
                raise DuplicateDcid(f"party dcid {party.dcid!r} appears more than once")
            self.parties[party.dcid] = party
            if party.totals is not None:
                if party.totals in self.totals_by_group:
                    raise DuplicateDcid(f"two totals hold the group {party.totals!r}")
                self.totals_by_group[party.totals] = party
        party_children: dict[str, list[str]] = defaultdict(list)
        for party in self.parties.values():
            if party.parent is None:
                continue
            if party.parent not in self.parties:
                raise UnknownPartyParent(
                    f"party {party.dcid!r} has parent {party.parent!r}, which no party row holds"
                )
            party_children[party.parent].append(party.dcid)
        _check_acyclic_parents(
            {dcid: party.parent for dcid, party in self.parties.items()}, relation="party parent"
        )
        self._party_children: dict[str, tuple[str, ...]] = {
            parent: tuple(sorted(children)) for parent, children in party_children.items()
        }
        side_classes: dict[tuple[RoleAxis, str], set[PartyClass]] = defaultdict(set)
        population_totals_by_axis: dict[RoleAxis, list[str]] = defaultdict(list)
        for party in self.parties.values():
            for dataset, axis in party.published:
                kind = party.kind_in(dataset)
                party_class = party.class_of(kind)
                if kind != "total" and party_class is not None:
                    side_classes[axis, dataset].add(party_class)
            if any(POPULATION_CLASS in marker.covers for marker in party.whole):
                population_totals_by_axis[party.sole_axis()].append(party.dcid)
        self.side_classes: dict[tuple[RoleAxis, str], frozenset[PartyClass]] = {
            side: frozenset(classes) for side, classes in side_classes.items()
        }
        """The classes of party, totals aside, each dataset publishes on each
        flow axis, by `(axis, dataset)`. A party counts on an axis only in the datasets that
        publish it there (`PartyRow.published`)."""
        self.population_totals_by_axis: dict[RoleAxis, tuple[str, ...]] = {
            axis: tuple(sorted(dcids)) for axis, dcids in population_totals_by_axis.items()
        }
        """The totals some dataset marks as covering the `official` class (`PartyRow.whole`),
        by the one axis each stands on, sorted by dcid."""
        self.enrichment_digest = _enrichment_digest(self.parties.values())
        """SHA-256 over `PARTY_READING_VERSION` and the rows of `parties` the
        `{role}_party_kind`, `{role}_party_class` and `{role}_party_whole` cells are read from
        (`_enrichment_digest`). A file holding such cells is linked under a key salted with it
        (`datasets_api.version_store.enriched_rendering_key`), so an export that changes no
        kind, class, whole marker, publication or composite table, under an unchanged reading,
        leaves every link in place."""
        self.whole_total_sets = tuple(whole_total_sets)
        """The unions of whole totals read as one population (`WholeTotalSet`), in declaration
        order. The loader refuses two that share a phrase (`loader._check_whole_totals`)."""
        self._whole_sets_by_phrase = {
            fold_text(whole_set.phrase): whole_set for whole_set in self.whole_total_sets
        }

        codes_by_dcid: dict[str, CodeRow] = {}
        codes_by_system_code: dict[tuple[str, str], CodeRow] = {}
        children_by_parent: dict[str, list[str]] = defaultdict(list)
        text_index: dict[str, dict[str, CodeRow]] = defaultdict(dict)
        for row in self.codes:
            if row.dcid in codes_by_dcid:
                raise DuplicateDcid(f"code dcid {row.dcid!r} appears more than once")
            codes_by_dcid[row.dcid] = row
            if row.code is not None:
                system_code = (row.code_system, row.code)
                if system_code in codes_by_system_code:
                    raise DuplicateDcid(
                        f"code system {row.code_system!r} code {row.code!r} appears more than once"
                    )
                codes_by_system_code[system_code] = row
            if row.parent is not None:
                children_by_parent[row.parent].append(row.dcid)
            for text in (row.label, *row.synonyms):
                text_index[fold_text(text)][row.dcid] = row

        _check_consistent_parents(codes_by_dcid)
        _check_acyclic_parents(
            {dcid: row.parent for dcid, row in codes_by_dcid.items()}, relation="code parent"
        )
        _check_declared_defaults(self.declarations, codes_by_dcid)

        statvars_by_dcid: dict[str, StatVarRow] = {}
        variables_by_provenance: dict[str, list[str]] = defaultdict(list)
        listed_by_five_tuple: dict[FiveTuple, list[StatVarRow]] = defaultdict(list)
        for row in self.statvars + self.listed_statvars:
            if row.dcid in statvars_by_dcid:
                raise DuplicateDcid(f"StatVar dcid {row.dcid!r} appears more than once")
            statvars_by_dcid[row.dcid] = row
            for provenance in row.datasets:
                variables_by_provenance[provenance].append(row.dcid)
        self.variables_by_provenance: dict[str, tuple[str, ...]] = {
            provenance: tuple(sorted(dcids))
            for provenance, dcids in sorted(variables_by_provenance.items())
        }
        """The dcids of the StatVars, `statvars` and `listed_statvars` alike, whose
        `StatVarRow.datasets` name each provenance, sorted. A provenance no row names is
        absent."""
        for row in self.listed_statvars:
            listed_by_five_tuple[row_five_tuple(row)].append(row)
        self.listed_by_five_tuple: dict[FiveTuple, tuple[StatVarRow, ...]] = {
            five_tuple: tuple(rows) for five_tuple, rows in listed_by_five_tuple.items()
        }
        """Each five-tuple's `listed_statvars`, in index order."""

        self.datasets_by_five_tuple: dict[FiveTuple, tuple[str, ...]] = _datasets_by_five_tuple(
            self.statvars, self.datasets
        )
        """The provenances of the datasets publishing each five-tuple's rows, in serving
        order (`DatasetDeclaration.rank`), across the five-tuple's families."""
        self.families_by_five_tuple: dict[FiveTuple, tuple[IndexFamily, ...]] = (
            _families_by_five_tuple(self.statvars, self.datasets)
        )
        """Each five-tuple's families (`IndexFamily`), in serving order."""
        code_systems_by_dataset: dict[str, set[str]] = defaultdict(set)
        for families in self.families_by_five_tuple.values():
            for family in families:
                for dataset in family.datasets:
                    code_systems_by_dataset[dataset].update(
                        family.properties & self.declarations.keys()
                    )
        self._code_systems_by_dataset = {
            dataset: frozenset(systems) for dataset, systems in code_systems_by_dataset.items()
        }
        self._default_families_by_five_tuple: dict[FiveTuple, tuple[IndexFamily, ...]] = {
            five_tuple: default
            for five_tuple, families in self.families_by_five_tuple.items()
            if (
                default := tuple(
                    family
                    for family in families
                    if any(
                        (declaration := self.datasets.get(dataset)) is None
                        or not declaration.opt_in
                        for dataset in family.datasets
                    )
                )
            )
        }
        self._default_families: dict[
            tuple[FiveTuple, frozenset[tuple[str, str]]], tuple[IndexFamily, ...]
        ] = {}
        self.family_by_dcid: dict[str, IndexFamily] = {
            row.dcid: family
            for families in self.families_by_five_tuple.values()
            for family in reversed(families)
            for row in family.rows
        }
        """The family each row belongs to, by StatVar dcid, as the row's provenances
        assign it. A row two datasets of different families publish belongs to the first
        of them in serving order. Search groups an index row under this family whatever
        its constraint properties would select (`family_of`), so a dataset's rows stay in
        its own family when another dataset's family holds fewer properties."""
        self.dataset_pins: dict[tuple[str, FiveTuple], dict[str, str]] = _dataset_pins(
            self.statvars, self.declarations
        )
        """For each dataset and five-tuple it publishes, every code-system property the
        dataset's rows of the five-tuple all carry with one value, mapped to that value. An
        identity whose family that dataset serves binds it."""

        self.codes_by_system: dict[str, tuple[CodeRow, ...]] = {
            code_system: tuple(
                sorted(
                    (row for row in self.codes if row.code_system == code_system),
                    key=code_order,
                )
            )
            for code_system in sorted({row.code_system for row in self.codes})
        }
        """Each code system's rows, ordered by `CodeRow.code` as a string, so a hierarchy
        such as `crsPurpose` reads parent before child ("100", "110", "111", "11110")."""

        self._partly_stated_by_five_tuple = _partly_stated_by_five_tuple(
            self.statvars + self.listed_statvars, self.partly_stated_values
        )
        self._statvars_by_dcid = statvars_by_dcid
        self._codes_by_dcid = codes_by_dcid
        self._codes_by_system_code = codes_by_system_code
        self._children_by_parent = {k: tuple(v) for k, v in children_by_parent.items()}
        self._codes_by_text = {k: tuple(v.values()) for k, v in text_index.items()}
        self._codes_by_tokens = TokenLookup(
            (text, row) for row in self.codes for text in (row.label, *row.synonyms)
        )
        codes_by_word: dict[str, dict[str, None]] = defaultdict(dict)
        words_by_code: dict[str, set[str]] = defaultdict(set)
        for row in self.codes:
            for text in (row.label, *row.synonyms):
                for word in word_tokens(text):
                    codes_by_word[fold_word(word.text)][row.dcid] = None
                    words_by_code[row.dcid].add(fold_word(word.text))
        self._codes_by_word = {word: tuple(dcids) for word, dcids in codes_by_word.items()}
        self._words_by_code = {dcid: frozenset(words) for dcid, words in words_by_code.items()}

        # A row's provenance reads as its declared dataset (`dataset_of`), so two members of
        # one dataset with a code are one holder and every source-code read names the
        # dataset id the rows and facets of an answer include.
        members_by_source_code: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        source_codes_by_dcid: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for row in self.source_codes:
            dataset = self.dataset_of(row.provenance)
            members_by_source_code[row.code][dataset].update(row.dcids)
            for dcid in row.dcids:
                source_codes_by_dcid[dcid].add((dataset, row.code))
        self._members_by_source_code = {
            code: MappingProxyType(
                {dataset: tuple(sorted(dcids)) for dataset, dcids in sorted(members.items())}
            )
            for code, members in members_by_source_code.items()
        }
        self._units_by_source_code = {
            (self.dataset_of(row.provenance), row.code): row.unit
            for row in self.source_codes
            if row.unit is not None
        }
        self._source_codes_by_dcid = {
            dcid: tuple(sorted(pairs)) for dcid, pairs in source_codes_by_dcid.items()
        }
        self.source_code_provenances: frozenset[str] = frozenset(
            dataset for members in self._members_by_source_code.values() for dataset in members
        )
        """The datasets (`dataset_of`) under which this index holds a series code."""

    # --- Lookup ---

    def implied_values_of(self, population_type: str, measured_property: str) -> Mapping[str, str]:
        """Each property mapped to the value the headline indicator of the measure
        (`population_type`, `measured_property`) already means (`implied_values`). Empty
        for a measure that declares none."""
        return self._implied_by_measure.get((population_type, measured_property), _NO_IMPLIED)

    def partly_stated_on(self, five_tuple: FiveTuple) -> Mapping[str, frozenset[tuple[str, str]]]:
        """Each dataset mapped to the (property, value) pairs it states partly on `five_tuple`:
        the ones it declares (`partly_stated_values`) where one of its rows on the five-tuple
        states the value and another states nothing on the property. A five-tuple where every
        row of the dataset states the property, or none states the value, has none. Empty
        for a five-tuple no declaring dataset states a value partly on."""
        return MappingProxyType(self._partly_stated_by_five_tuple.get(five_tuple, {}))

    def family_of(self, five_tuple: FiveTuple, keys: AbstractSet[str]) -> IndexFamily | None:
        """The family of `five_tuple` that constraint properties `keys` select: the one
        family one of whose rows declares only properties among `keys`. When several or
        none have such a row, it is the one of those, or of all families, whose properties
        have every key and are fewest: a family whose properties extend another's is told
        apart from it by the keys the extension adds. The constraint properties of a `StatVar`
        the index does not have and a shape's slot properties select their family through
        this method; an index row's family is `family_by_dcid`, and an identity's is
        `dfo_data_tools.indexes.code_index.views.members.query_family`, which reads the dataset it names and which of
        its slots it binds. Whether `keys` cover a row of the family, so that the index
        decides membership, is `IndexFamily.covers`.

        `None` when no family of `five_tuple` is selected, as for a debt indicator beside CRS
        flows, whose keys neither cover a CRS row nor lie among the CRS properties, and
        when `keys` fit two families neither of whose properties have the other's: no
        `StatVar` includes both families' codes, so such keys name no population the index
        describes, and the graph walk resolves them."""
        families = self.families_by_five_tuple.get(five_tuple, ())
        covered = [family for family in families if family.covers(keys)]
        if len(covered) == 1:
            return covered[0]
        holding = [family for family in covered or families if keys <= family.properties]
        fewest = [
            family
            for family in holding
            if not any(other.properties < family.properties for other in holding)
        ]
        return fewest[0] if len(fewest) == 1 else None

    def default_families_on(
        self, five_tuple: FiveTuple, measure_values: Mapping[str, str]
    ) -> tuple[IndexFamily, ...]:
        """The families of `five_tuple` that a dataset which is not opt-in publishes
        (`DatasetDeclaration.opt_in`), and one of whose rows has every property value of
        `measure_values`, in serving order. On the CRS flows' five-tuple, gross disbursements
        (`financialFlowType` Disbursement, `nettingBasis` Gross) are stored by the CRS, DAC1,
        DAC2a and DAC2b families and not by IATI's, which is opt-in. A family whose rows all
        state another value, or none, on one of the properties is left out. Empty for a
        five-tuple no such family publishes. The result is built once per five-tuple and
        set of values."""
        key = (five_tuple, frozenset(measure_values.items()))
        found = self._default_families.get(key)
        if found is None:
            found = tuple(
                family
                for family in self._default_families_by_five_tuple.get(five_tuple, ())
                if any(
                    all(row.constraint_properties.get(p) == v for p, v in key[1])
                    for row in family.rows
                )
            )
            self._default_families[key] = found
        return found

    def dataset_of(self, provenance: str) -> str:
        """The id of the declared dataset `provenance` is a member of, or `provenance` itself
        when no declared dataset has it. A plain table is its sole member. A Dataset
        node's members are the provenances that are part of it (`provenances_of`)."""
        return self._dataset_by_provenance.get(provenance, provenance)

    def provenances_of(self, dataset: str) -> tuple[str, ...]:
        """The member provenances of the declared dataset `dataset`, sorted, or `(dataset,)`
        when no declared dataset has that id."""
        return self._provenances_by_dataset.get(dataset, (dataset,))

    def code_by_dcid(self, dcid: str) -> CodeRow | None:
        """The code row for `dcid`, or `None` if this index has no such
        row."""
        return self._codes_by_dcid.get(dcid)

    def is_code_system(self, dcid: str) -> bool:
        """Whether `dcid` is a code system's graph id (`CodeSystemDeclaration.enum_dcid`)."""
        return any(d.enum_dcid == dcid for d in self.declarations.values())

    def system_of_code(self, dcid: str) -> str | None:
        """The graph id of the system the code `dcid` belongs to (its declaration's
        `enum_dcid`), or `None` when this index has no such code or its system declares no
        graph id."""
        row = self._codes_by_dcid.get(dcid)
        declaration = self.declarations.get(row.code_system) if row is not None else None
        return declaration.enum_dcid if declaration is not None else None

    def party_kind_of(self, dcid: str, types: Iterable[str]) -> PartyKind | None:
        """The kind of the party `dcid` whose graph types are `types`, read for no dataset: its
        row's kind in every dataset that publishes it when `parties` lists it
        (`PartyRow.kind_over`), `None` when that kind differs between datasets, else the kind
        its types give (`dfo_data_tools.indexes.code_index.model.types.party_kind`). A reader with a dataset in hand reads
        `PartyRow.kind_in` instead."""
        party = self.parties.get(dcid)
        if party is None:
            return party_kind(types, self.party_types)
        return party.kind_over(ANY_AXIS)

    def party_ancestors(self, dcid: str) -> tuple[str, ...]:
        """The parties above `dcid` through `PartyRow.parent`, nearest first
        (`dfo_data_tools.indexes.code_index.model.types.party_ancestors`). Empty for a party with no parent and for an
        unknown dcid."""
        return party_ancestors(dcid, parties=self.parties)

    def party_descendants(self, dcid: str) -> tuple[str, ...]:
        """`dcid` and the parties below it through `PartyRow.parent`, breadth-first and sorted
        within each level: `country/GBR` and the Foreign, Commonwealth and Development Office.
        `(dcid,)` for a party with no children and for an unknown dcid."""
        result = [dcid]
        frontier = [dcid]
        while frontier:
            frontier = [child for node in frontier for child in self._party_children.get(node, ())]
            result.extend(frontier)
        return tuple(result)

    def party_closure(
        self, dcid: str, *, axis: RoleAxis, datasets: Collection[str]
    ) -> tuple[str, ...]:
        """The parties a binding of `dcid` on `axis` reads where `datasets` answer: `dcid`
        and its descendants (`party_descendants`) that one of `datasets` publishes on `axis`
        as a `party` (`PartyRow.publishes`, `PartyRow.kind_over`), sorted. `dcid` is among
        them only where `datasets` publish it there. On IATI, where the Foreign, Commonwealth
        and Development Office files under `country/GBR`, the UK reads the office.

        `(dcid,)` where `datasets` publish no such descendant there, as on the CRS, which
        does not list any agency, and where `dcid` is a total or a residual there: a total already
        has its members (the World Bank Group beside IDA in DAC2a), and a descendant total
        or residual would count its members again. Each party names one row, so the
        closure's rows are disjoint. Search's place settling
        (`place_roles.assign_named_places`) reads a bound party through it."""
        row = self.parties.get(dcid)
        if row is not None and row.kind_over(axis, datasets) in ("total", "residual"):
            return (dcid,)
        below = [
            party
            for party in self.party_descendants(dcid)[1:]
            if self.parties[party].publishes(axis, datasets)
            and self.parties[party].kind_over(axis, datasets) == "party"
        ]
        if not below:
            return (dcid,)
        own = (dcid,) if row is not None and row.publishes(axis, datasets) else ()
        return tuple(sorted((*own, *below)))

    def reads_party_closure(self, group: str | None, refs: Collection[str]) -> bool:
        """Whether a role binding `refs` for `group` reads the group's party through its
        closure (`party_closure`): every one of `refs` is `group` or a party below it
        (`party_descendants`), and one is below it. On IATI "the UK" binds the Foreign,
        Commonwealth and Development Office. A group of countries, whose members sit under no
        party, reads no closure."""
        if group is None or group not in self.parties:
            return False
        below = frozenset(self.party_descendants(group)[1:])
        return any(ref in below for ref in refs) and all(
            ref in below or ref == group for ref in refs
        )

    def declared_role_noun(self, datasets: Collection[str], axis: RoleAxis) -> str:
        """The noun of the role the statistical variables of `datasets` declare on `axis`
        (`dfo_data_tools.platform.vocabulary.columns.role_noun`): "agency" for IATI's `financingExtender`.
        `UNKNOWN_ROLE_NOUN` where they declare no role there or more than one."""
        roles = {
            role
            for row in self.statvars
            if any(dataset in row.datasets for dataset in datasets)
            for role in row.observation_properties
            if axis_for_role(role) == axis
        }
        return role_noun(roles.pop()) if len(roles) == 1 else UNKNOWN_ROLE_NOUN

    def whole_set(self, phrase: str) -> WholeTotalSet | None:
        """The whole total set a `phrase` names, compared under `fold_text`, or `None`."""
        return self._whole_sets_by_phrase.get(fold_text(phrase))

    def statvar_by_dcid(self, dcid: str) -> StatVarRow | None:
        """The `StatVar` row for `dcid`, from `statvars` or `listed_statvars`, or `None` if
        this index has no such row."""
        return self._statvars_by_dcid.get(dcid)

    def statvar_provenances(self, dcids: Iterable[str]) -> frozenset[str]:
        """The provenances that publish the statistical variables `dcids` (`StatVarRow.datasets`), the
        datasets a reader of them serves. A `StatVar` this index does not list adds none."""
        return frozenset(
            provenance
            for dcid in dcids
            if (row := self.statvar_by_dcid(dcid)) is not None
            for provenance in row.datasets
        )

    def code_by_code(self, code_system: str, code: str) -> CodeRow | None:
        """Returns the row for `code` in `code_system`. Code strings may recur across systems,
        so pass both fields to identify the row. A system whose rows have no code
        (`CodeRow.code`) returns `None` for every code."""
        return self._codes_by_system_code.get((code_system, code))

    def codes_by_text(self, text: str) -> tuple[CodeRow, ...]:
        """Every code row whose label or synonym equals `text` under `fold_text`, across
        every code system this index includes, in index order. A row appears once, however
        many of its texts match, and the same text naming codes in different systems returns
        more than one row. The caller disambiguates. This method performs lookup only."""
        return self._codes_by_text.get(fold_text(text), ())

    def codes_by_tokens(self, tokens: Sequence[Token]) -> tuple[CodeRow, ...]:
        """Every code row whose label or synonym matches the query span `tokens`
        (`dfo_data_tools.indexes.code_index.tokens`). The words are equal casefolded, and each separator the span
        separators appear where they do in the text. A row appears once, whichever of its texts
        match, and rows of several systems are all returned."""
        return self._codes_by_tokens.get(tokens)

    def candidate_codes(
        self,
        words: Iterable[str],
        *,
        code_systems: AbstractSet[str],
        context: Iterable[str] = (),
        seeds: Sequence[str] = (),
    ) -> CandidateCodes:
        """The candidate menu (`CandidateCodes`) of a phrase whose `words` no code reads. It
        has the codes of `code_systems` whose label or synonyms share one of `words`, its
        hits, and the relatives of each.

        A word of a code's texts matches a query word when the two are equal casefolded,
        once one trailing "s" is dropped from each word longer than two letters. A hit is
        a code sharing at least one of `words`. Hits rank by how many of `words` and
        `context` (the words of the code terms beside the phrase) their texts share, then
        by how rare the shared words are (the sum, over the shared words, of one over the
        number of codes whose texts have the word), then by dcid, and the first
        `CANDIDATE_HITS` stay. The menu lists those hits, then `seeds` (the codes the terms
        beside the phrase name), then the ancestors of each hit and seed, nearest first,
        and its children, in index order, each code once and at most `CANDIDATE_LIMIT` of
        them. Empty when no code of `code_systems` shares one of `words`. "maternal"
        does not share any CRS purpose's text, while "contraceptive" shares 13030's synonym
        "contraceptive delivery".
        """
        asked = {fold_word(word) for word in words}
        shared: dict[str, set[str]] = defaultdict(set)
        for word in asked | {fold_word(word) for word in context}:
            for dcid in self._codes_by_word.get(word, ()):
                if self._codes_by_dcid[dcid].code_system in code_systems:
                    shared[dcid].add(word)

        def rank(dcid: str) -> tuple[int, Fraction, str]:
            rarity = sum(
                (Fraction(1, len(self._codes_by_word[word])) for word in shared[dcid]),
                Fraction(0),
            )
            return -len(shared[dcid]), -rarity, dcid

        hits = sorted((dcid for dcid, found in shared.items() if found & asked), key=rank)[
            :CANDIDATE_HITS
        ]
        if not hits:
            return CandidateCodes(hits=(), codes=())
        roots = [*hits, *seeds]
        menu = dict.fromkeys(roots)
        for dcid in roots:
            row = self._codes_by_dcid.get(dcid)
            while row is not None and row.parent is not None:
                menu.setdefault(row.parent)
                row = self._codes_by_dcid.get(row.parent)
            for child in self._children_by_parent.get(dcid, ()):
                menu.setdefault(child)
        return CandidateCodes(hits=tuple(hits), codes=tuple(menu)[:CANDIDATE_LIMIT])

    def names_word(self, word: str) -> bool:
        """Whether the label or a synonym of some code has `word`, compared as
        `candidate_codes` compares it (`fold_word`). "malaria" is such a word
        (CRS 12262, "Malaria control")."""
        return fold_word(word) in self._codes_by_word

    def words_shared(self, dcid: str, words: Iterable[str]) -> frozenset[str]:
        """The words of `words` present in the label or a synonym of code `dcid`, compared
        as `candidate_codes` compares them: casefolded, less one trailing "s" on a word
        longer than two letters, and returned in that form. Empty for an unknown code."""
        held = self._words_by_code.get(dcid, frozenset())
        return frozenset(folded for word in words if (folded := fold_word(word)) in held)

    # --- Source codes ---

    def source_code_members(self, code: str) -> Mapping[str, tuple[str, ...]]:
        """The statistical variables named by indicator code `code`, grouped by dataset (`dataset_of`
        for each provenance with the code. A declared dataset's members map to one
        dataset), each group sorted, with datasets in order. `code` compares upper-cased. Empty when
        no provenance has the code."""
        return self._members_by_source_code.get(code.upper(), MappingProxyType({}))

    def source_codes_of(self, dcid: str) -> tuple[tuple[str, str], ...]:
        """The `(dataset, code)` pairs naming the `StatVar` `dcid`, each holder read as its
        dataset (`dataset_of`), sorted. Empty for a `StatVar` no code names."""
        return self._source_codes_by_dcid.get(dcid, ())

    def source_code_unit(self, provenance: str, code: str) -> UnitPin | None:
        """The unit the indicator code `code` names under `provenance` (`SourceCodeRow.unit`): a
        unit dcid or a `NationalCurrency`. A member provenance reads as its dataset
        (`dataset_of`), as `shared_codes` reads it. `code` compares upper-cased. `None` for a
        code that pins no unit and for one the dataset does not have."""
        return self._units_by_source_code.get((self.dataset_of(provenance), code.upper()))

    def shared_codes(self, provenance: str, code: str) -> tuple[str, ...]:
        """The other codes the dataset `provenance` gives a `StatVar` the code `code` names
        there, sorted, across every member of the dataset (`source_code_members`). Such a
        `StatVar` answers either code, so it cannot stand for `code` alone. IDS gives one
        net-flow `StatVar` both `DT.NFL.IMFC.CD` and `DT.NFL.MIDA.CD`. `code` compares
        upper-cased. Empty for a code no `StatVar` shares, and for one the dataset does not
        list. A member provenance reads as its dataset. `code_stands_alone` says whether a
        code stands alone in its unit."""
        code = code.upper()
        dataset = self.dataset_of(provenance)
        return tuple(
            sorted(
                {
                    other
                    for dcid in self.source_code_members(code).get(dataset, ())
                    for held_by, other in self._source_codes_by_dcid[dcid]
                    if held_by == dataset and other != code
                }
            )
        )

    def code_stands_alone(self, provenance: str, code: str, unit: UnitPin | None) -> bool:
        """Whether an answer served in `unit` is the indicator `provenance` files under `code`
        and no other, so a search naming the code accepts it.

        A code that pins a unit stands alone only in that unit. A code that pins none and
        does not share any `StatVar` with another code of `provenance` stands alone in any unit. A code
        that shares one stands alone only when it pins a unit, every code sharing its
        statistical variables pins a different one, and `unit` is the code's pin:
        WEO's `NGDPD` stands alone in US dollars and `NGDP` in national currency, though both
        name one GDP `StatVar`. IDS's `DT.NFL.IMFC.CD` and `DT.NFL.MIDA.CD` pin none, so
        neither ever stands alone. `unit` is the unit the answer serves unconverted (a unit
        dcid or a `NationalCurrency`), `None` for any other unit binding or none."""
        pin = self.source_code_unit(provenance, code)
        if pin is not None and unit != pin:
            return False
        shared = self.shared_codes(provenance, code)
        if not shared:
            return True
        if pin is None:
            return False
        return all(
            (other := self.source_code_unit(provenance, sibling)) is not None and other != pin
            for sibling in shared
        )

    # --- Quantities and concepts ---

    def quantity_of(self, dataset: str, five_tuple: FiveTuple) -> Quantity | None:
        """The quantity `dataset` publishes on `five_tuple` (`Quantity`), or `None` where no
        quantity lists the dataset or the five-tuple measures none. A five-tuple with an
        unresolved denominator measures none."""
        quantity = self._quantity_by_dataset.get(dataset)
        if quantity is None or five_tuple.denominator_unresolved:
            return None
        measured = (
            five_tuple.stat_type is not None
            and five_tuple.measured_property is not None
            and five_tuple.population_type is not None
            and quantity.measures(
                stat_type=five_tuple.stat_type,
                denominator=five_tuple.measurement_denominator,
                measured_property=five_tuple.measured_property,
                population_type=five_tuple.population_type,
            )
        )
        return quantity if measured else None

    def concept(self, concept_id: str) -> Concept | None:
        """The concept declared under `concept_id`, or `None`."""
        return self._concepts_by_id.get(concept_id)

    def concept_of(
        self, bindings: Mapping[str, Collection[str]]
    ) -> tuple[Concept, ConceptMember] | None:
        """The concept a binding of exactly `bindings` (code system to codes) reads as, with
        the member it matches, or `None` where no member binds exactly those codes. A
        binding of CRS purposes 720, 730 and 740 reads as humanitarian aid; one of 720
        alone reads as no concept."""
        return self._concept_by_binding.get(_binding_key(bindings))

    def concept_bindings(
        self, bound: Mapping[str, Collection[str]]
    ) -> tuple[dict[str, frozenset[str]], ...]:
        """`bound` (code system to codes) split into the bindings `counterpart` reads one at a
        time, in code-system order: the codes of each member binding several code systems,
        where `bound` contains exactly that member's codes on each, then each remaining code
        system alone. CRS type of flow 10 bound with type of finance 100 is one binding,
        DAC2a's ODA grants. Type of flow 10 bound with type of finance 110 is two."""
        remaining = {system: frozenset(codes) for system, codes in bound.items()}
        groups: list[dict[str, frozenset[str]]] = []
        for member in self._multi_system_members:
            wanted = member.bindings()
            if all(remaining.get(system) == codes for system, codes in wanted.items()):
                groups.append(wanted)
                for system in wanted:
                    del remaining[system]
        groups.extend({system: codes} for system, codes in remaining.items())
        return tuple(sorted(groups, key=lambda group: sorted(group)))

    def counterpart(self, bindings: Mapping[str, Collection[str]], *, dataset: str) -> Counterpart:
        """What `dataset` has for a binding of exactly `bindings` (code system to codes,
        one binding of `concept_bindings`) made in another table's vocabulary.

        The binding reads as a concept (`concept_of`). Its counterpart is the concept's member
        all of whose code systems `dataset` declares (`code_systems_of`): the binding's
        member where the dataset has it, else the first in declaration order. The
        `relation` compares the counterpart's scope with the binding's: `exact` where both
        members state the concept exactly or the member matches the binding, the target
        member's relation where the binding's is exact, the inverse of the binding's where the
        target's is exact, and `overlapping` where both differ from the concept on the same
        side. With no member, the result is `absent` where the concept names one of the
        dataset's code systems in `Concept.absent`, else `undeclared`, as it is for a binding
        that reads as no concept. DAC2a has `DAC2aAidType206` for CRS type of flow 10, and
        DAC2b is `absent` for it."""
        found = self.concept_of(bindings)
        if found is None:
            return Counterpart(status="undeclared")
        concept, source = found
        held = self.code_systems_of(dataset)
        targets = [member for member in concept.members if member.code_systems <= held]
        if source in targets:
            return Counterpart(
                status="counterpart",
                concept=concept,
                source=source,
                target=source,
                relation="exact",
            )
        if targets:
            target = targets[0]
            return Counterpart(
                status="counterpart",
                concept=concept,
                source=source,
                target=target,
                relation=_relation_to_binding(source.relation, target.relation),
            )
        status = "absent" if held & set(concept.absent) else "undeclared"
        return Counterpart(status=status, concept=concept, source=source)

    def code_systems_of(self, dataset: str) -> frozenset[str]:
        """The code systems the families `dataset` publishes declare, on any five-tuple.
        Empty for a dataset the index publishes no family of."""
        return self._code_systems_by_dataset.get(dataset, frozenset())

    def is_table_local(self, code_system: str) -> bool:
        """Whether `code_system` declares its codes local to one table
        (`CodeSystemDeclaration.table_local`). False for a system the index does not declare."""
        declaration = self.declarations.get(code_system)
        return declaration is not None and declaration.table_local

    def code_within(self, code: str, ancestor: str) -> bool:
        """Whether `ancestor`'s scope has `code`'s: `ancestor` sits above `code` on the
        chain of code-row parents and declared nestings
        (`CodeSystemDeclaration.nested_within`). False where the two are one code.
        DAC2a's humanitarian aid (216) lies within its ODA (206) by declaration, its ODA
        grants (201) by the graph's parent arc."""
        seen: set[str] = set()
        frontier = [code]
        while frontier:
            node = frontier.pop()
            row = self._codes_by_dcid.get(node)
            above = [
                *(() if row is None or row.parent is None else (row.parent,)),
                *self._nested_within.get(node, ()),
            ]
            for parent in above:
                if parent == ancestor:
                    return True
                if parent not in seen:
                    seen.add(parent)
                    frontier.append(parent)
        return False

    # --- Value parents ---

    def value_ancestors(self, dcid: str) -> tuple[str, ...]:
        """The `value_parents` chain above the constraint value `dcid`, nearest first. Empty
        for a value with no parent and for one the index does not have."""
        ancestors: list[str] = []
        node = self.value_parents.get(dcid)
        while node is not None:
            ancestors.append(node)
            node = self.value_parents.get(node)
        return tuple(ancestors)

    # --- Dataset declarations ---

    def absent_observation(self, provenance: str) -> AbsentObservation:
        """Returns the dataset's declared absent-observation rule, or `unknown` when no dataset
        declares `provenance`. A composite (`composite`) reads `zero` when every one of its
        component tables does, as a sum over its frame then reads each component's absent
        member, and `unknown` otherwise."""
        composite = self._composites.get(provenance)
        if composite is not None:
            readings = {self.absent_observation(recipe.dataset) for recipe in composite.components}
            return "zero" if readings == {"zero"} else "unknown"
        dataset = self.datasets.get(provenance)
        return dataset.absent_observation if dataset is not None else "unknown"

    def composite(self, provenance: str) -> CompositeDeclaration | None:
        """The composite `provenance` declares when the index serves every one of its
        component tables (`dfo_data_tools.indexes.code_index.exchange.loader.parse_index`), else `None`."""
        return self._composites.get(provenance)

    def house_case_systems(self) -> dict[str, HouseDefaultCase]:
        """Each code system that declares a kind of question (`CodeSystemDeclaration.house_case`)
        mapped to that kind. A system declaring none is absent."""
        return {
            system: declaration.house_case
            for system, declaration in self.declarations.items()
            if declaration.house_case is not None
        }

    def house_defaults(self) -> dict[HouseDefaultCase, str]:
        """Each kind of question mapped to the provenance of its house default dataset
        (`DatasetDeclaration.house_default_for`). A kind no dataset claims is absent."""
        return {
            case: dataset.id
            for dataset in self.datasets.values()
            for case in dataset.house_default_for
        }

    # --- Descendants ---

    def has_children(self, dcid: str) -> bool:
        """Whether any row has `dcid` as its `parent`."""
        return bool(self._children_by_parent.get(dcid))

    def children(self, dcid: str) -> tuple[CodeRow, ...]:
        """The rows whose `parent` is `dcid`, in `code_order`. Empty for a leaf, a code of a
        flat system, and an unknown dcid."""
        return tuple(
            sorted(
                (self._codes_by_dcid[child] for child in self._children_by_parent.get(dcid, ())),
                key=code_order,
            )
        )

    def expansion(self, dcid: str) -> tuple[str, ...]:
        """The codes a binding of `dcid` reads: `dcid` and its descendants (`descendants`)
        in a system declared `disjoint_from_children`, whose parent-coded records are apart
        from its children's, so the parent's total spans them all; `dcid` alone in a system
        whose parent row is already the total of its children (DAC1 aid types), so a bound
        parent names its `StatVar`."""
        row = self._codes_by_dcid.get(dcid)
        declaration = self.declarations.get(row.code_system) if row is not None else None
        if declaration is not None and not declaration.disjoint_from_children:
            return (dcid,)
        return self.descendants(dcid)

    def descendants(self, dcid: str) -> tuple[str, ...]:
        """Returns `dcid` and its descendants breadth-first.

        Flat or unknown codes return `(dcid,)`. The walk tracks visited nodes to
        terminate on cyclic parent data."""
        row = self._codes_by_dcid.get(dcid)
        if row is None:
            return (dcid,)
        declaration = self.declarations.get(row.code_system)
        if declaration is None or not declaration.hierarchical:
            return (dcid,)
        result = [dcid]
        visited = {dcid}
        frontier = [dcid]
        while frontier:
            next_frontier = [
                child
                for node in frontier
                for child in self._children_by_parent.get(node, ())
                if child not in visited
            ]
            visited.update(next_frontier)
            result.extend(next_frontier)
            frontier = next_frontier
        return tuple(result)

    # --- Rollup ---

    def covering_roots(self, values: Iterable[str]) -> tuple[str, ...]:
        """Returns each value's root ancestor, deduplicated in input order.

        Flat-system and unknown values roll up to themselves."""
        result: list[str] = []
        for value in values:
            root = self._root_of(value)
            if root not in result:
                result.append(root)
        return tuple(result)

    def ancestor_at_depth(self, dcid: str, depth: int) -> str | None:
        """Returns the ancestor of `dcid` at `depth` on its parent chain, or `None` when `dcid`
        sits shallower than `depth`.

        Depth 0 is the chain's root, and `dcid`'s depth returns `dcid`. Depth counts parent
        steps, so codes of one length can sit at different depths. Flat-system and unknown codes
        are roots. A dangling parent is the root, as in `covering_roots`."""
        chain = [dcid]
        row = self._codes_by_dcid.get(dcid)
        while row is not None and row.parent is not None:
            chain.append(row.parent)
            row = self._codes_by_dcid.get(row.parent)
        if depth >= len(chain):
            return None
        return chain[-1 - depth]

    def _root_of(self, dcid: str) -> str:
        """Returns the topmost ancestor, or `dcid` when unknown. A dangling parent returns
        that missing dcid as the root."""
        row = self._codes_by_dcid.get(dcid)
        if row is None:
            return dcid
        while row.parent is not None:
            parent_row = self._codes_by_dcid.get(row.parent)
            if parent_row is None:
                return row.parent
            row = parent_row
        return row.dcid

    # --- Filter ---

    def filter(self, query: ConstraintQuery) -> tuple[StatVarRow, ...]:
        """Returns matching `StatVar` rows in index order.

        `Bound` and `BoundSet` require a declared matching property. `Open`
        and omitted properties are ignored."""
        return tuple(row for row in self.statvars if self._matches(row, query))

    @staticmethod
    def _matches(row: StatVarRow, query: ConstraintQuery) -> bool:
        for prop, binding in query.items():
            if isinstance(binding, Bound):
                if row.constraint_properties.get(prop) != binding.value:
                    return False
            elif (
                isinstance(binding, BoundSet)
                and row.constraint_properties.get(prop) not in binding.values
            ):
                return False
        return True

    # --- Level-scoped menus ---

    def value_counts(self, code_system: str) -> dict[str, int]:
        """Counts `StatVar` rows by declared value in one linear scan."""
        counts: dict[str, int] = defaultdict(int)
        for row in self.statvars:
            value = row.constraint_properties.get(code_system)
            if value is not None:
                counts[value] += 1
        return dict(counts)

    def level_scoped_options(
        self, code_system: str, bound_dcid: str | None
    ) -> tuple[LevelOption, ...]:
        """Returns the menu of values for one code-system slot.

        A flat system returns every value as a root. A valid hierarchical binding returns
        its immediate children, then its parent. A bound root has no parent, so its
        children are followed by every other root of the system, without those roots'
        children. An unbound hierarchical slot returns each root followed by that root's
        children. `hierarchical` selects the branch, so a flat system's parent fields are
        ignored. Every hierarchical option with a parent names it in `parent`.

        Unknown or foreign `bound_dcid` values act as unbound. Set bindings pass `None`.
        Siblings sort by member count descending, then dcid ascending."""
        counts = self.value_counts(code_system)
        declaration = self.declarations.get(code_system)
        hierarchical = declaration is not None and declaration.hierarchical

        def _ordered(dcids: Iterable[str]) -> list[str]:
            return sorted(dcids, key=lambda d: (-counts.get(d, 0), d))

        def _children(parent: str) -> list[LevelOption]:
            return [
                LevelOption(dcid=d, relation="child", member_count=counts.get(d, 0), parent=parent)
                for d in _ordered(self._children_by_parent.get(parent, ()))
            ]

        if not hierarchical:
            all_dcids = (row.dcid for row in self.codes if row.code_system == code_system)
            return tuple(
                LevelOption(dcid=d, relation="root", member_count=counts.get(d, 0))
                for d in _ordered(all_dcids)
            )

        def _root(dcid: str) -> LevelOption:
            return LevelOption(dcid=dcid, relation="root", member_count=counts.get(dcid, 0))

        roots = _ordered(
            r.dcid for r in self.codes if r.code_system == code_system and r.parent is None
        )
        row = self._codes_by_dcid.get(bound_dcid) if bound_dcid is not None else None
        if row is not None and row.code_system == code_system:
            options = _children(row.dcid)
            if row.parent is None:
                options.extend(_root(root) for root in roots if root != row.dcid)
            else:
                parent_row = self._codes_by_dcid.get(row.parent)
                options.append(
                    LevelOption(
                        dcid=row.parent,
                        relation="parent",
                        member_count=counts.get(row.parent, 0),
                        parent=parent_row.parent if parent_row is not None else None,
                    )
                )
            return tuple(options)

        options = []
        for root in roots:
            options.append(_root(root))
            options.extend(_children(root))
        return tuple(options)
