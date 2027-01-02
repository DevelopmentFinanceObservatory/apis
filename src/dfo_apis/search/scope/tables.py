"""The inputs compile reads: axis tables, conflicts between axes, and the engine facts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import cast

from dfo_apis.search.models.request import Operation
from dfo_apis.search.models.spec.scope import Option
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.vocab import ScopeAxis
from dfo_apis.search.scope.edits import AXIS_BINDING, PUBLISHED_BINDING, ScopeTableError
from dfo_apis.stores.specs.issued import IdentityVersion, validate_identity_version
from dfo_data_tools.indexes.binding.catalogue import current_source_scope
from dfo_data_tools.indexes.code_index.model.composites import ComponentIdentity
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.reads.series_years import KeptYears
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot


@dataclass(frozen=True, kw_only=True)
class AxisTable:
    """One axis of one part, as its rule reads it.

    `preference` is the order a default is derived in and `held` the base identity's option.
    Availability is intrinsic, before any other entry is weighed. `published` marks a published
    total, whose options may bind another total's code. `conflicts` add to `rules.CONFLICTS`.
    `whole` is the option that answers a whole request (`whole_cause` says why there is none) and
    `whole_rebind` the side option taken with it. Raises `ScopeTableError` for an inconsistent
    table.
    """

    axis: ScopeAxis
    options: tuple[Option, ...]
    preference: tuple[str, ...]
    held: str
    rules: Mapping[str, str]
    concept: str | None = None
    published: bool = False
    conflicts: tuple[Conflict, ...] = ()
    whole: str | None = None
    whole_alternatives: tuple[str, ...] = ()
    whole_cause: str = "whole_undeclared"
    whole_rebind: str | None = None

    def __post_init__(self) -> None:
        ids = [option.option_id for option in self.options]
        kinds = {AXIS_BINDING[self.axis]}
        if self.published and self.axis in PUBLISHED_BINDING:
            kinds.add(PUBLISHED_BINDING[self.axis])
        if not ids or len(set(ids)) != len(ids):
            raise ScopeTableError(f"{self.axis!r} needs distinct options, got {ids}")
        for option in self.options:
            if option.option_id.partition(":")[0] != self.axis:
                raise ScopeTableError(f"{option.option_id!r} is not an option of {self.axis!r}")
            if option.binding.kind not in kinds:
                raise ScopeTableError(f"{option.option_id!r} carries a {option.binding.kind!r}")
        if not self.preference or not set(self.preference) <= set(ids):
            raise ScopeTableError(f"{self.axis!r} preference {self.preference} names no option")
        if self.held not in ids:
            raise ScopeTableError(f"{self.axis!r} holds {self.held!r}, which it does not offer")
        if not set(self.rules) <= set(ids):
            raise ScopeTableError(f"{self.axis!r} rules {sorted(self.rules)} name no option")
        if self.held not in self.rules:
            raise ScopeTableError(f"{self.axis!r} names no rule for {self.held!r}")
        if self.whole is not None and self.whole not in ids:
            raise ScopeTableError(f"{self.axis!r} whole {self.whole!r} names no option")
        if not set(self.whole_alternatives) <= set(ids):
            raise ScopeTableError(
                f"{self.axis!r} whole alternatives {self.whole_alternatives} name no option"
            )

    @property
    def rule(self) -> str:
        return self.rules[self.held]

    def rule_of(self, option_id: str) -> str:
        return self.rules.get(option_id, self.rule)

    def option(self, option_id: str) -> Option | None:
        return next((o for o in self.options if o.option_id == option_id), None)


@dataclass(frozen=True)
class Conflict:
    first: str
    second: str
    cause: str


@dataclass(frozen=True, kw_only=True)
class CompileFacts:
    """`tables` are in default-derivation order."""

    axes: tuple[AxisTable, ...]
    conflicts: tuple[Conflict, ...] = ()


@dataclass(frozen=True, kw_only=True)
class PartFacts:
    """What the part asks beside its identity.

    Excluded sources withhold a composite that reads one. A stored definition states no group, so
    `regions_by_members` reads a region from a role with exactly its members.
    """

    operations: tuple[Operation, ...] = ()
    entity_groups: Mapping[str, EntityGroup] = field(default_factory=dict)
    datasets: tuple[str, ...] = ()
    excluded: frozenset[str] = frozenset()
    regions_by_members: bool = False


@dataclass(frozen=True)
class FamilyValues:
    """`published` lists every row of a family, `covered` those with observations."""

    published: frozenset[tuple[str | None, ...]]
    covered: frozenset[tuple[str | None, ...]]


@dataclass(frozen=True, kw_only=True)
class ScopeFacts:
    """The engine state the axis rules read, passed explicitly so a rule reads no global.

    One instance serves every scope build of one part and memoises shared reads.
    """

    identity_version: IdentityVersion
    index: CodeIndex
    coverage: CoverageSnapshot
    part: PartFacts = field(default_factory=PartFacts)
    # The years a component keeps under its unit request, None for all. Unset, no conversion is
    # read.
    kept_years: Callable[[ComponentIdentity], KeptYears | None] | None = None
    _scans: dict[tuple[int, tuple[str, ...]], tuple[IndexFamily, FamilyValues]] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    _years: dict[tuple[tuple[str, ...] | None, tuple[str, ...], str], object] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        validate_identity_version(self.identity_version)

    def remembered[T](self, key: str, read: Callable[[], T]) -> T:
        """`read()`, once per `key`, source scope and excluded sources.

        Without the last two, reads under different scopes or exclusions would share a result.
        """
        scope = current_source_scope()
        scoped = (
            None if scope is None else tuple(sorted(scope)),
            tuple(sorted(self.part.excluded)),
            key,
        )
        if scoped not in self._years:
            self._years[scoped] = read()
        return cast(T, self._years[scoped])

    def family_values(self, family: IndexFamily, properties: tuple[str, ...]) -> FamilyValues:
        """One scan per build. The memo keeps `family` alive, so its id is not reused."""
        key = (id(family), properties)
        if (held := self._scans.get(key)) is not None:
            return held[1]
        coverage = self.coverage.index
        published: set[tuple[str | None, ...]] = set()
        covered: set[tuple[str | None, ...]] = set()
        for row in family.rows:
            values = tuple(row.constraint_properties.get(p) for p in properties)
            published.add(values)
            if values not in covered and coverage.covers(row.dcid):
                covered.add(values)
        scanned = FamilyValues(published=frozenset(published), covered=frozenset(covered))
        self._scans[key] = (family, scanned)
        return scanned


def allowed_values(
    slots: Mapping[str, tuple], *, skip: str | None = None
) -> dict[str, frozenset[str]]:
    allowed: dict[str, frozenset[str]] = {}
    for prop, binding in slots.items():
        if prop == skip:
            continue
        match binding:
            case ("value", ref):
                allowed[prop] = frozenset((ref,))
            case ("set", refs):
                allowed[prop] = frozenset(refs)
    return allowed
