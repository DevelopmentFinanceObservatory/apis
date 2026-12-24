"""One summary row per five-tuple family of the variables a build includes.

Search groups recalled variables by five-tuple and role class
(`dfo_apis.search.retrieval.graph_reads.derive`). A group whose membership the code index
does not decide reads its slot keys, slot taxonomy and label from every member
of its family the catalogue has, and its members are that family's, where it would
otherwise read all of them from the recalled sample alone. The catalogue job computes that
summary once per family (`family_tables`) from the variables of the `dfo` and `base` arc
tables and, apart, from the admitted UN variables, so serving reads one row
(`FamilyTables.family`) and reads a member's arcs from the arc or UN tables.

A variable's family key is its five-tuple as search reads it from the
variable's `->*` arcs (`dfo_apis.search.families.series.facts.read_five_tuple`) and
whether it declares a role (`derive.member_group_class`): a property's first
literal, else its first node; a missing population type, measured property or
stat type reads as the empty string. A `measurementQualifier` whose every
target is typed only `ProvisionalNode` reads as none. A `measurementDenominator`
with targets but no value, or whose every target is a `ProvisionalNode`, is
unresolved. A variable declares a role when its `observationProperties` arc
names any node (`dfo_data_tools.platform.vocabulary.declared_roles.declared_roles` reads an arc naming only
`observationAbout` as degenerate, which search also files as role-bearing). A variable's
constraints are its `constraintProperties` targets less the `import_added` ones, which no
served read shows. A constraint counts as declared whether or not the variable's arcs
resolve its value, so a member with an unresolved constraint is never the family total.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, NamedTuple

from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc, UnMirror, import_added
from dfo_data_tools.indexes.statvar_members.types import FiveTuple

_PROVISIONAL_TYPES: Final[tuple[str, ...]] = ("ProvisionalNode",)


class FamilyKey(NamedTuple):
    """A five-tuple family and its role class."""

    population_type: str
    measured_property: str
    stat_type: str
    measurement_qualifier: str | None
    measurement_denominator: str | None
    denominator_unresolved: bool
    role_bearing: bool

    @classmethod
    def from_shape(cls, shape: FiveTuple, role_bearing: bool) -> FamilyKey:
        """Catalogue keys use empty strings where a required arc was absent."""
        return cls(
            shape.population_type or "",
            shape.measured_property or "",
            shape.stat_type or "",
            shape.measurement_qualifier,
            shape.measurement_denominator,
            shape.denominator_unresolved,
            role_bearing,
        )


@dataclass(frozen=True, slots=True)
class FamilySummary:
    """What a shape reads from the members of one family a build includes.

    `members` names them in table order. `values` maps each constraint property some member
    asserts to the distinct values the members assert, properties and values in first-seen
    order over the members in table order. `shared` maps the properties every member asserts
    at one value to that value. `total` is the first member declaring no constraint that has
    a name, the family total, and `total_name` its name (the last of its names), both None
    when no such member exists. `un_only` says every member is a UN variable."""

    members: tuple[str, ...]
    values: Mapping[str, tuple[str, ...]]
    shared: Mapping[str, str]
    total: str | None
    total_name: str | None
    un_only: bool


@dataclass(frozen=True, slots=True)
class FamilyTables:
    """A build's family summaries: `arcs` over the variables of the `dfo` and `base` arc
    tables and `un` over the admitted UN variables, each keyed by `FamilyKey`."""

    arcs: Mapping[FamilyKey, FamilySummary] = field(default_factory=dict)
    un: Mapping[FamilyKey, FamilySummary] = field(default_factory=dict)

    def family(
        self,
        key: FamilyKey,
        *,
        un_system_enabled: bool,
        release: ReleaseFamilies,
    ) -> FamilySummary | None:
        """The summary of every member of `key`: `release`'s arc-table part, then the build's
        UN variables, left out with the UN origin off. None when they have none."""
        return _joined(release.family(key), self.un.get(key) if un_system_enabled else None)


EMPTY_FAMILY_TABLES: Final = FamilyTables()
"""The family tables of a build holding no variable."""


@dataclass(frozen=True, slots=True)
class ReleaseFamilies:
    """The arc tables' part of each family with a graph release answering the DFO half:
    `dfo`, the release's summaries of its DFO variables
    (`dfo_data_tools.release.serving.origin.ReleaseOrigin.families`), joined to `base`, a build's summaries of
    its `base` arc table alone (`summarise_table`). `family_tables` joins the build's
    DFO and base summaries the same way, so for one import the two agree.

    `base_without_dfo` answers in place of `base` for each family a base variable the
    release lists as DFO-owned (`base_without`), so that variable is a member once,
    with the release's arcs. None there means no other base variable is left."""

    dfo: Mapping[FamilyKey, FamilySummary]
    base: Mapping[FamilyKey, FamilySummary]
    base_without_dfo: Mapping[FamilyKey, FamilySummary | None] = field(default_factory=dict)

    def family(self, key: FamilyKey) -> FamilySummary | None:
        if key in self.base_without_dfo:
            return _joined(self.dfo.get(key), self.base_without_dfo[key])
        return _joined(self.dfo.get(key), self.base.get(key))


def base_without(
    variables: Mapping[str, tuple[UnArc, ...]],
    summaries: Mapping[FamilyKey, FamilySummary],
    *,
    dropped: Iterable[str],
) -> dict[FamilyKey, FamilySummary | None]:
    """The summary of each family of `summaries`, `summarise_table(variables)`, that a
    `dropped` variable belongs to, summarised again from its other members in table order,
    or None when it has none. Families no dropped variable belongs to are left out, and so is one
    `summaries` lacks, whose every variable in `variables` is withheld from the build."""
    gone = {dcid for dcid in dropped if variables.get(dcid)}
    keys = {_VariableFacts.read(dcid, variables[dcid]).key for dcid in gone} & summaries.keys()
    resummarised: dict[FamilyKey, FamilySummary | None] = {}
    for key in keys:
        kept = [dcid for dcid in summaries[key].members if dcid not in gone]
        resummarised[key] = summarise(
            ((dcid, variables[dcid]) for dcid in kept), un_only=False
        ).get(key)
    return resummarised


def merge_summaries(first: FamilySummary, second: FamilySummary) -> FamilySummary:
    """The summary of `first`'s members followed by `second`'s."""
    values = {prop: list(found) for prop, found in first.values.items()}
    # A set beside each list answers "seen" in O(1), and the list keeps first-seen order.
    seen_values = {prop: set(found) for prop, found in values.items()}
    for prop, found in second.values.items():
        kept = values.setdefault(prop, [])
        seen = seen_values.setdefault(prop, set())
        for value in found:
            if value not in seen:
                seen.add(value)
                kept.append(value)
    return FamilySummary(
        members=first.members + second.members,
        values={prop: tuple(found) for prop, found in values.items()},
        shared={
            prop: value for prop, value in first.shared.items() if second.shared.get(prop) == value
        },
        total=first.total if first.total is not None else second.total,
        total_name=first.total_name if first.total is not None else second.total_name,
        un_only=first.un_only and second.un_only,
    )


def _joined(first: FamilySummary | None, second: FamilySummary | None) -> FamilySummary | None:
    if first is None or second is None:
        return first or second
    return merge_summaries(first, second)


def family_tables(
    *,
    dfo: Mapping[str, tuple[UnArc, ...]],
    base: Mapping[str, tuple[UnArc, ...]],
    un: UnMirror,
) -> FamilyTables:
    """The summaries of the `dfo` and `base` variables, each table in dcid order, and of
    `un`'s admitted variables in dcid order. A variable with no arcs has no family. A family's
    `arcs` summary is its `dfo` summary joined to its `base` one, which is the summary of
    both tables read in turn, since a summary's members, values and total keep the order
    its members are read in."""
    return FamilyTables(
        arcs=_merge_families(summarise_table(dfo), summarise_table(base)),
        un=summarise(
            ((dcid, un.variables[dcid].arcs) for dcid in sorted(un.variables)), un_only=True
        ),
    )


def _merge_families(
    first: Mapping[FamilyKey, FamilySummary], second: Mapping[FamilyKey, FamilySummary]
) -> dict[FamilyKey, FamilySummary]:
    """Each family of `first` or `second`, its `first` summary joined to its `second` one,
    keyed in the order `first` then `second` name them."""
    merged = dict(first)
    for key, summary in second.items():
        found = merged.get(key)
        merged[key] = summary if found is None else merge_summaries(found, summary)
    return merged


def summarise_table(variables: Mapping[str, tuple[UnArc, ...]]) -> dict[FamilyKey, FamilySummary]:
    """`summarise` over an arc table's variables in dcid order."""
    return summarise(((dcid, variables[dcid]) for dcid in sorted(variables)), un_only=False)


def summarise(
    variables: Iterable[tuple[str, tuple[UnArc, ...]]], *, un_only: bool
) -> dict[FamilyKey, FamilySummary]:
    """One summary per family key of `variables`, pairs of a dcid and its arc rows, read
    in the order given. A variable with no rows is left out."""
    builders: dict[FamilyKey, _Builder] = {}
    for dcid, arcs in variables:
        if not arcs:
            continue
        facts = _VariableFacts.read(dcid, arcs)
        builder = builders.get(facts.key)
        if builder is None:
            builder = builders[facts.key] = _Builder()
        builder.add(dcid, facts)
    return {key: builder.summary(un_only=un_only) for key, builder in builders.items()}


class VariableArcs:
    """One variable's `->*` arc rows grouped by property, read as this module's docstring
    reads a five-tuple. `dfo_data_tools.indexes.origin_catalogue.tables.families` and `dfo_apis.graph.schema.origin_usage` share it, so
    a family key and a usage pattern read a variable the same way."""

    __slots__ = ("_by_property",)

    def __init__(self, arcs: Iterable[UnArc]) -> None:
        by_property: dict[str, list[UnArc]] = {}
        for arc in arcs:
            by_property.setdefault(arc.property, []).append(arc)
        self._by_property = by_property

    def rows(self, prop: str) -> Sequence[UnArc]:
        """The rows of `prop`, in the order given."""
        return self._by_property.get(prop, ())

    def value(self, prop: str) -> str | None:
        """`prop`'s first literal, else its first node's dcid, `None` when it has neither."""
        rows = self.rows(prop)
        found = next((arc for arc in rows if arc.value is not None), None) or next(
            (arc for arc in rows if arc.dcid is not None), None
        )
        if found is None:
            return None
        return found.value if found.value is not None else found.dcid

    def provisional(self, prop: str) -> bool:
        """Whether `prop` has rows and every one targets a node typed only `ProvisionalNode`."""
        rows = self.rows(prop)
        return bool(rows) and all(arc.types == _PROVISIONAL_TYPES for arc in rows)

    def qualifier(self) -> str | None:
        """The `measurementQualifier` value, `None` when every target is provisional."""
        return (
            None if self.provisional("measurementQualifier") else self.value("measurementQualifier")
        )

    def denominator_unresolved(self) -> bool:
        """Whether `measurementDenominator` has rows but no value, or only provisional targets."""
        return (
            bool(self.rows("measurementDenominator"))
            and self.value("measurementDenominator") is None
        ) or self.provisional("measurementDenominator")

    def declared_constraints(self) -> list[str]:
        """The `constraintProperties` targets less the `import_added` ones, in the order given."""
        return [
            arc.dcid
            for arc in self.rows("constraintProperties")
            if arc.dcid is not None and not import_added(arc)
        ]


@dataclass(frozen=True, slots=True)
class _VariableFacts:
    """What a family summary reads from one variable's arcs: `constrained` says it declares
    a constraint, and `constraints` maps each declared one whose value its arcs resolve to
    that value."""

    key: FamilyKey
    constrained: bool
    constraints: Mapping[str, str]
    name: str | None

    @staticmethod
    def read(dcid: str, arcs: tuple[UnArc, ...]) -> _VariableFacts:
        read = VariableArcs(arcs)
        key = FamilyKey(
            population_type=read.value("populationType") or "",
            measured_property=read.value("measuredProperty") or "",
            stat_type=read.value("statType") or "",
            measurement_qualifier=read.qualifier(),
            measurement_denominator=read.value("measurementDenominator"),
            denominator_unresolved=read.denominator_unresolved(),
            role_bearing=any(arc.dcid is not None for arc in read.rows("observationProperties")),
        )
        declared = read.declared_constraints()
        constraints: dict[str, str] = {}
        for prop in declared:
            found = read.value(prop)
            if found is not None:
                constraints[prop] = found
        names = [arc.value for arc in read.rows("name") if arc.value]
        return _VariableFacts(
            key=key,
            constrained=bool(declared),
            constraints=constraints,
            name=label_or_self_name(names, dcid),
        )


@dataclass(slots=True)
class _Builder:
    """One family's summary as its members are read."""

    members: list[str] = field(default_factory=list)
    values: dict[str, dict[str, None]] = field(default_factory=dict)
    asserting: dict[str, int] = field(default_factory=dict)
    total: str | None = None
    total_name: str | None = None

    def add(self, dcid: str, facts: _VariableFacts) -> None:
        self.members.append(dcid)
        for prop, value in facts.constraints.items():
            self.values.setdefault(prop, {})[value] = None
            self.asserting[prop] = self.asserting.get(prop, 0) + 1
        if self.total is None and not facts.constrained and facts.name is not None:
            self.total, self.total_name = dcid, facts.name

    def summary(self, *, un_only: bool) -> FamilySummary:
        return FamilySummary(
            members=tuple(self.members),
            values={prop: tuple(found) for prop, found in self.values.items()},
            shared={
                prop: next(iter(found))
                for prop, found in self.values.items()
                if len(found) == 1 and self.asserting[prop] == len(self.members)
            },
            total=self.total,
            total_name=self.total_name,
            un_only=un_only,
        )


__all__ = [
    "EMPTY_FAMILY_TABLES",
    "FamilyKey",
    "FamilySummary",
    "FamilyTables",
    "ReleaseFamilies",
    "VariableArcs",
    "base_without",
    "family_tables",
    "merge_summaries",
    "summarise",
    "summarise_table",
]
