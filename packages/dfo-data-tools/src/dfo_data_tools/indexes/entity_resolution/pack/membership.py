"""Declared membership policy for groups and regions.

Each membership splits its members into projections by class. Its places (`countries`,
`other_states`, `territories`) are what a figure over it counts, as publishers' totals do. A single
projection is no population to sum or rank. No authority records `institutions`, so every membership
answers `NotRecorded` for them. Regions come from undated declared lists and refuse `as_of`. Raw
graph containment answers a different question (places with data) and stays with `place_scope`.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from functools import cache
from typing import TYPE_CHECKING, Literal, get_args

import resolvekit

from dfo_data_tools.indexes.entity_resolution.pack.regions import identity_to_dcid

if TYPE_CHECKING:
    from resolvekit import Resolver


MembershipKind = Literal["group", "region"]
PolicyKind = Literal["group", "continent", "subregion"]
RegionClass = Literal["geo.continent", "geo.subregion"]

SOVEREIGNTY_GROUP = "groups/UN"
COUNTRY_CLASS = "geo.country"
CONTINENT_CLASS: RegionClass = "geo.continent"
REGION_CLASSES: tuple[RegionClass, ...] = get_args(RegionClass)
GEO_DOMAIN = "geo"
MEMBERSHIP_INCOMPLETE = "membership_incomplete"
_POLICY_FILE = "membership_policy.json"
_REGIONS_FILE = "place_members.json"
# Change it with the rule `Sovereignty.classify` applies.
CLASSING_RULE = "sovereign-and-un-unended"


class Projection(StrEnum):
    """A named cut of a membership by member class."""

    COUNTRIES = "countries"
    OTHER_STATES = "other_states"
    TERRITORIES = "territories"
    FORMER_STATES = "former_states"
    INSTITUTIONS = "institutions"


DEFAULT_PROJECTION = Projection.COUNTRIES
# A former state's amounts are in the data of the countries that followed it.
PLACE_PROJECTIONS = (Projection.COUNTRIES, Projection.OTHER_STATES, Projection.TERRITORIES)
COUNTRY_PROJECTIONS = frozenset(
    {
        Projection.COUNTRIES,
        Projection.OTHER_STATES,
        Projection.TERRITORIES,
        Projection.FORMER_STATES,
    }
)


class UnknownMembership(LookupError):
    def __init__(self, ref: str) -> None:
        super().__init__(f"no membership for {ref!r}")
        self.ref = ref


class AsOfNotRecorded(ValueError):
    def __init__(self, ref: str) -> None:
        super().__init__(f"{ref!r} has an undated membership; as_of cannot select from it")
        self.ref = ref


@dataclass(frozen=True, slots=True)
class NotRecorded:
    ref: str
    projection: Projection


@dataclass(frozen=True, slots=True)
class Authority:
    """Where a membership's rows come from, with the data version that reproduces them."""

    name: str
    version: str


@dataclass(frozen=True, slots=True)
class Gap:
    code: str
    projection: Projection
    authority: Authority


@dataclass(frozen=True, slots=True)
class PolicyData:
    """`root` is the resolvekit id of the World, which is no region."""

    root: str
    other_states: frozenset[str]
    sovereign_from: Mapping[str, date]
    incomplete_region_projections: frozenset[Projection]


@cache
def policy_data() -> PolicyData:
    path = (
        importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
        / "data"
        / _POLICY_FILE
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return PolicyData(
        root=raw["root"]["region"],
        other_states=frozenset(raw["other_states"]["members"]),
        sovereign_from={
            member: date.fromisoformat(day)
            for member, day in raw["sovereign_from"]["members"].items()
        },
        incomplete_region_projections=frozenset(
            Projection(name) for name in raw["region_gaps"]["projections"]
        ),
    )


@dataclass(frozen=True, slots=True)
class Row:
    """Dates are half-open, `[valid_from, valid_until)`; `None` is unbounded."""

    member: str
    member_class: str
    valid_from: date | None = None
    valid_until: date | None = None

    def active(self, day: date) -> bool:
        return (self.valid_from is None or self.valid_from <= day) and (
            self.valid_until is None or day < self.valid_until
        )

    def unended(self, day: date) -> bool:
        return self.valid_until is None or day < self.valid_until


@dataclass(frozen=True, slots=True)
class Sovereignty:
    """Classes a country member into one of the four country projections.

    A member is a country on a day when its UN membership has not ended and the day is on or after
    its sovereign start: `starts[member]`, else its UN entry. Switzerland joined the UN in 2002 and
    is a country in 1995. The rule never reads today's date.
    """

    states: Mapping[str, tuple[Row, ...]]
    dissolved: frozenset[str]
    other_states: frozenset[str]
    starts: Mapping[str, date] = field(default_factory=dict)

    def classify(self, member: str, day: date) -> Projection:
        if member in self.dissolved:
            return Projection.FORMER_STATES
        rows = self.states.get(member, ())
        start = self.starts.get(member)
        if start is None:
            if any(row.active(day) for row in rows):
                return Projection.COUNTRIES
        elif start <= day and any(row.unended(day) for row in rows):
            return Projection.COUNTRIES
        if member in self.other_states:
            return Projection.OTHER_STATES
        return Projection.TERRITORIES


@dataclass(frozen=True, slots=True)
class Membership:
    """One group's or region's membership under its declared authority.

    `ref` is the dcid callers use and `entity_id` the authority's. `region_class` is `None` for a
    group. Raises `ValueError` for a region with no class or a group with one.
    """

    ref: str
    entity_id: str
    label: str
    kind: MembershipKind
    authority: Authority
    dated: bool
    rows: tuple[Row, ...]
    sovereignty: Sovereignty
    incomplete: frozenset[Projection] = field(default_factory=frozenset)
    member_labels: Mapping[str, str] = field(default_factory=dict)
    region_class: RegionClass | None = None

    def __post_init__(self) -> None:
        if (self.kind == "region") != (self.region_class is not None):
            raise ValueError(f"{self.ref!r}: a region names its class and a group none")

    @property
    def eligible_classes(self) -> frozenset[str]:
        return frozenset(row.member_class for row in self.rows)

    @property
    def projections(self) -> frozenset[Projection]:
        recorded = set(COUNTRY_PROJECTIONS) if COUNTRY_CLASS in self.eligible_classes else set()
        if self.eligible_classes - {COUNTRY_CLASS}:
            recorded.add(Projection.INSTITUTIONS)
        return frozenset(recorded)

    def members(
        self, projection: Projection = DEFAULT_PROJECTION, as_of: date | None = None
    ) -> tuple[str, ...] | NotRecorded:
        """Raises `AsOfNotRecorded` for `as_of` on an undated authority."""
        day = self._day(as_of)
        if projection not in self.projections:
            return NotRecorded(ref=self.ref, projection=projection)
        active = {row.member: row.member_class for row in self.rows if row.active(day)}
        if projection is Projection.INSTITUTIONS:
            return tuple(sorted(m for m, cls in active.items() if cls != COUNTRY_CLASS))
        return tuple(
            sorted(
                m
                for m, cls in active.items()
                if cls == COUNTRY_CLASS and self.sovereignty.classify(m, day) is projection
            )
        )

    def places(self, as_of: date | None = None) -> tuple[str, ...]:
        """What a figure over it counts. Empty when no country member is recorded. Raises
        `AsOfNotRecorded`.
        """
        held = (self.members(projection, as_of) for projection in PLACE_PROJECTIONS)
        return tuple(sorted(m for listed in held if isinstance(listed, tuple) for m in listed))

    @property
    def places_noun(self) -> str:
        has_territory = bool(self.member_count(Projection.TERRITORIES))
        return "countries and territories" if has_territory else "countries"

    def gap(self, projection: Projection) -> Gap | None:
        if projection not in self.incomplete:
            return None
        return Gap(code=MEMBERSHIP_INCOMPLETE, projection=projection, authority=self.authority)

    def member_count(
        self, projection: Projection = DEFAULT_PROJECTION, as_of: date | None = None
    ) -> int | NotRecorded:
        members = self.members(projection, as_of)
        return members if isinstance(members, NotRecorded) else len(members)

    def effective_date(self, as_of: date | None = None) -> date | None:
        """The latest membership change on or before `as_of`, including sovereignty and UN changes
        that move a member's projection. `None` for an undated membership.
        """
        day = self._day(as_of)
        if not self.dated:
            return None
        bounds = [bound for row in self.rows for bound in (row.valid_from, row.valid_until)]
        for row in self.rows:
            if row.member_class != COUNTRY_CLASS or not row.active(day):
                continue
            bounds.append(self.sovereignty.starts.get(row.member))
            for un_row in self.sovereignty.states.get(row.member, ()):
                bounds.extend((un_row.valid_from, un_row.valid_until))
        return max((b for b in bounds if b is not None and b <= day), default=None)

    def _day(self, as_of: date | None) -> date:
        if as_of is None:
            return date.today()
        if not self.dated:
            raise AsOfNotRecorded(self.ref)
        return as_of


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a dataset records about the membership a total used, so it can be reproduced."""

    ref: str
    kind: MembershipKind
    projection: Projection
    as_of: date | None
    authority: Authority


@dataclass(frozen=True, slots=True)
class MembershipAnswer:
    members: tuple[str, ...] | NotRecorded
    effective_date: date | None
    evidence: Evidence
    gap: Gap | None = None


class MembershipPolicy:
    """`omitted_regions` are regions with no declared country (Antarctica), refused like unknown
    ids. A reader that must tell the two apart checks `holds_region`.
    """

    def __init__(
        self, memberships: Iterable[Membership], *, omitted_regions: Iterable[str] = ()
    ) -> None:
        self.omitted_regions: frozenset[str] = frozenset(omitted_regions)
        self._by_ref: dict[str, Membership] = {}
        for membership in memberships:
            if membership.ref in self._by_ref:
                raise ValueError(f"two memberships share the id {membership.ref!r}")
            self._by_ref[membership.ref] = membership

    def get(self, ref: str) -> Membership:
        """Raises `UnknownMembership`."""
        try:
            return self._by_ref[ref]
        except KeyError:
            raise UnknownMembership(ref) from None

    def __contains__(self, ref: object) -> bool:
        """A listed ref is included with or without a graph node, on resolve and both Graph API
        routes.
        """
        return ref in self._by_ref

    def kind_of(self, ref: str) -> PolicyKind | None:
        """Graph types play no part. `None` for an unlisted ref, an omitted region included."""
        membership = self._by_ref.get(ref)
        if membership is None:
            return None
        if membership.kind == "group":
            return "group"
        return "continent" if membership.region_class == CONTINENT_CLASS else "subregion"

    def is_group(self, ref: str) -> bool:
        membership = self._by_ref.get(ref)
        return membership is not None and membership.kind == "group"

    def holds_region(self, ref: str) -> bool:
        """Whether the policy lists or omits `ref` as a region. Search keys every region path on
        this, never on graph types.
        """
        if ref in self.omitted_regions:
            return True
        membership = self._by_ref.get(ref)
        return membership is not None and membership.kind == "region"

    def __iter__(self) -> Iterator[Membership]:
        return iter(self._by_ref.values())

    def places(self, ref: str) -> tuple[str, ...]:
        """Empty for an unknown id."""
        membership = self._by_ref.get(ref)
        return () if membership is None else membership.places()

    def members(
        self,
        ref: str,
        *,
        projection: Projection = DEFAULT_PROJECTION,
        as_of: date | None = None,
    ) -> MembershipAnswer:
        """Raises `UnknownMembership` or `AsOfNotRecorded`."""
        membership = self.get(ref)
        return MembershipAnswer(
            members=membership.members(projection, as_of),
            effective_date=membership.effective_date(as_of),
            evidence=Evidence(
                ref=ref,
                kind=membership.kind,
                projection=projection,
                as_of=as_of,
                authority=membership.authority,
            ),
            gap=membership.gap(projection),
        )


def authority(resolver: Resolver, name: str) -> Authority:
    """The version covers the resolvekit data, `CLASSING_RULE` and both policy files, so it moves
    when any input to a member's class or a region's members does.
    """
    return Authority(
        name=name,
        version=(
            f"resolvekit {resolvekit.__version__}, data {resolver.data_version_summary()}, "
            f"classing {CLASSING_RULE} policy {_policy_digest()}"
        ),
    )


def policy_bytes() -> bytes:
    data = importlib.resources.files("dfo_data_tools.indexes.entity_resolution") / "data"
    return b"".join((data / name).read_bytes() for name in (_POLICY_FILE, _REGIONS_FILE))


def _policy_digest() -> str:
    return hashlib.sha256(policy_bytes()).hexdigest()[:8]


def to_dcid(entity_id: str) -> str:
    dcid = identity_to_dcid(entity_id)
    if dcid is None:
        raise ValueError(f"resolvekit id {entity_id!r} maps to no dcid")
    return dcid


def parse_date(value: str | None) -> date | None:
    return None if value is None else date.fromisoformat(value)
