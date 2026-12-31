"""Declared membership policy for groups and regions.

Every membership names its authority, whether that authority dates its rows, the entity classes
it admits, and the projections it records. A projection splits the members by class:

- `countries`, the default: countries that exist today whose United Nations membership has not
  ended by the date asked and which were sovereign by then. A country is sovereign from
  resolvekit's `valid_from` where it records one, else from the policy file's `sovereign_from`,
  else from its UN entry. Resolvekit's curated, dated UN membership is the authority for this
  class.
- `other_states`: states outside the UN, from the declared list in `data/membership_policy.json`,
  which names the source of the class.
- `territories`: every other country that exists today, which leaves dependent territories.
- `former_states`: countries resolvekit records as dissolved (`valid_until` set).
- `institutions`: members that are bodies, not countries (G20's EU and African Union). No
  authority DFO contains records them, so every membership answers `NotRecorded` for it.

The places of a group or region (`Membership.places`) are its members in the first three classes.
A figure read over a group or region counts all of them, as the sources that publish its total do:
the OECD's Middle East has Palestine, and its Oceania has Wallis and Futuna. A single projection
lists one class, and is no population to sum or rank.

Groups take their rows from resolvekit's curated membership (`groups.py`), and regions from the
declared lists (`policy_build.py`), which have no dates, so a region refuses `as_of`. The policy file
names the region projections those lists leave incomplete, whose answers include a
`membership_incomplete` gap. Raw graph containment answers a different question (places with data)
and stays with `dfo_data_tools.materialise.reads.place_scope`."""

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
from dfo_data_tools.platform.memo import membership_day

if TYPE_CHECKING:
    from resolvekit import Resolver


MembershipKind = Literal["group", "region"]
# The kind a ref the policy has takes on every route (`MembershipPolicy.kind_of`).
PolicyKind = Literal["group", "continent", "subregion"]
# The resolvekit classes a region's authority gives it.
RegionClass = Literal["geo.continent", "geo.subregion"]

# The resolvekit group whose dated rows decide which countries are sovereign states.
SOVEREIGNTY_GROUP = "groups/UN"
COUNTRY_CLASS = "geo.country"
CONTINENT_CLASS: RegionClass = "geo.continent"
REGION_CLASSES: tuple[RegionClass, ...] = get_args(RegionClass)
GEO_DOMAIN = "geo"
MEMBERSHIP_INCOMPLETE = "membership_incomplete"
_POLICY_FILE = "membership_policy.json"
_REGIONS_FILE = "place_members.json"
# Names the rule `Sovereignty.classify` applies. Change it with the rule.
CLASSING_RULE = "sovereign-and-un-unended"


class Projection(StrEnum):
    """A named cut of a membership by member class."""

    COUNTRIES = "countries"
    OTHER_STATES = "other_states"
    TERRITORIES = "territories"
    FORMER_STATES = "former_states"
    INSTITUTIONS = "institutions"


DEFAULT_PROJECTION = Projection.COUNTRIES
# The classes whose members are a group's or region's places today (`Membership.places`). A former
# state's amounts are in the figures of the countries that followed it.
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
    """No group or region in the policy has this id."""

    def __init__(self, ref: str) -> None:
        super().__init__(f"no membership for {ref!r}")
        self.ref = ref


class AsOfNotRecorded(ValueError):
    """`as_of` was asked of a membership whose authority records no dates."""

    def __init__(self, ref: str) -> None:
        super().__init__(f"{ref!r} has an undated membership; as_of cannot select from it")
        self.ref = ref


@dataclass(frozen=True, slots=True)
class NotRecorded:
    """The authority does not record this projection, so it has no member list to give."""

    ref: str
    projection: Projection


@dataclass(frozen=True, slots=True)
class Authority:
    """Where a membership's rows come from, with the data version that reproduces them."""

    name: str
    version: str


@dataclass(frozen=True, slots=True)
class Gap:
    """A projection the authority is known to have only in part. `code` is machine-readable."""

    code: str
    projection: Projection
    authority: Authority


@dataclass(frozen=True, slots=True)
class PolicyData:
    """The declared policy file: the root, other states, and incomplete projections.

    `root` is the resolvekit id of the World, which every region sits under and which is no
    region itself."""

    root: str
    other_states: frozenset[str]
    sovereign_from: Mapping[str, date]
    incomplete_region_projections: frozenset[Projection]


@cache
def policy_data() -> PolicyData:
    """The packaged `data/membership_policy.json`, read once."""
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
    """One member's row. Dates are half-open, `[valid_from, valid_until)`; `None` is unbounded."""

    member: str
    member_class: str
    valid_from: date | None = None
    valid_until: date | None = None

    def active(self, day: date) -> bool:
        """Whether the row has on `day`."""
        return (self.valid_from is None or self.valid_from <= day) and (
            self.valid_until is None or day < self.valid_until
        )

    def unended(self, day: date) -> bool:
        """Whether the row has not ended by `day`: unbounded or ending after it."""
        return self.valid_until is None or day < self.valid_until


@dataclass(frozen=True, slots=True)
class Sovereignty:
    """Classes a country member into exactly one of the four country projections.

    A member is a country on a day when its UN membership has not ended by then (some UN row has
    no `valid_until` or one after the day) and the day is on or after its sovereign start. The
    start is `starts[member]` where one is recorded, else the member's UN entry. Switzerland,
    which joined in 2002, is a country in 1995 because `starts` dates it from 1945. The rule
    never reads today's date.

    `states` has the UN rows, `dissolved` resolvekit's dissolved countries, `other_states`
    the declared states outside the UN, and `starts` the day each state became sovereign where
    that is before its UN entry."""

    states: Mapping[str, tuple[Row, ...]]
    dissolved: frozenset[str]
    other_states: frozenset[str]
    starts: Mapping[str, date] = field(default_factory=dict)

    def classify(self, member: str, day: date) -> Projection:
        """The country projection `member` falls in on `day`."""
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

    `ref` is the dcid callers use. `entity_id` is the authority's id for it. Counts follow
    the projection: the African Union's `member_count()` is 54 under `countries`, since Western
    Sahara falls under `territories`. `incomplete` names the projections whose answers include a
    `membership_incomplete` gap. `member_labels` maps each member's dcid to the authority's
    canonical name for it. `region_class` is the class the authority gives a region, a
    continent or a UN M49 subregion, and `None` for a group.

    Raises:
        ValueError: a region names no class, or a group names one.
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
        """The entity classes the authority admits as members."""
        return frozenset(row.member_class for row in self.rows)

    @property
    def projections(self) -> frozenset[Projection]:
        """The projections the authority records."""
        recorded = set(COUNTRY_PROJECTIONS) if COUNTRY_CLASS in self.eligible_classes else set()
        if self.eligible_classes - {COUNTRY_CLASS}:
            recorded.add(Projection.INSTITUTIONS)
        return frozenset(recorded)

    def members(
        self, projection: Projection = DEFAULT_PROJECTION, as_of: date | None = None
    ) -> tuple[str, ...] | NotRecorded:
        """Member dcids under `projection` at `as_of` (today when `None`), sorted.

        Raises:
            AsOfNotRecorded: `as_of` is set and the authority records no dates.
        """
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
        """The dcids of every country, state outside the UN and territory in the group or region at
        `as_of` (today when `None`), sorted (`PLACE_PROJECTIONS`): what a figure over it counts.
        Empty when the authority records no country member.

        Raises:
            AsOfNotRecorded: `as_of` is set and the authority records no dates.
        """
        held = (self.members(projection, as_of) for projection in PLACE_PROJECTIONS)
        return tuple(sorted(m for listed in held if isinstance(listed, tuple) for m in listed))

    @property
    def places_noun(self) -> str:
        """The plural noun for `places` today: "countries and territories" where one is a
        territory, else "countries"."""
        has_territory = bool(self.member_count(Projection.TERRITORIES))
        return "countries and territories" if has_territory else "countries"

    def gap(self, projection: Projection) -> Gap | None:
        """The gap an answer under `projection` includes, or `None` when the authority is whole."""
        if projection not in self.incomplete:
            return None
        return Gap(code=MEMBERSHIP_INCOMPLETE, projection=projection, authority=self.authority)

    def member_count(
        self, projection: Projection = DEFAULT_PROJECTION, as_of: date | None = None
    ) -> int | NotRecorded:
        """The authority's count of members under `projection` at `as_of`."""
        members = self.members(projection, as_of)
        return members if isinstance(members, NotRecorded) else len(members)

    def effective_date(self, as_of: date | None = None) -> date | None:
        """The latest membership change on or before `as_of` (today when `None`).

        A change is a row bound, or for a country member in the group on `as_of` its sovereign
        start or a bound of its UN rows, since those move which projection it falls in.
        `None` for an undated membership, whose composition has no date."""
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
            clock = membership_day.get()
            return date.today() if clock is None else clock()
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
    """Members under one projection, with the membership's effective date and the evidence.

    `gap` is set when the authority has this projection only in part."""

    members: tuple[str, ...] | NotRecorded
    effective_date: date | None
    evidence: Evidence
    gap: Gap | None = None


class MembershipPolicy:
    """Every group and region membership, keyed by dcid, and the regions it leaves out by rule.

    `omitted_regions` has the continents and subregions `policy_build.build_regions` leaves out
    because no list declares a country in them (Antarctica). A lookup refuses them as it refuses an id
    the policy never heard of. A reader that must tell the two apart checks `holds_region`."""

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
        """The membership for `ref`.

        Raises:
            UnknownMembership: no group or region has this id.
        """
        try:
            return self._by_ref[ref]
        except KeyError:
            raise UnknownMembership(ref) from None

    def __contains__(self, ref: object) -> bool:
        """Whether the policy lists `ref` as a group or region. The deployment includes such a ref
        with or without a graph node: resolve, the node route and the members route all read
        this rule."""
        return ref in self._by_ref

    def kind_of(self, ref: str) -> PolicyKind | None:
        """The kind of `ref` when the policy has it: `group` for a group, and for a region
        `continent` when its authority classes it a continent, else `subregion`. The graph's
        types for the node play no part. `None` for any other ref, an omitted region included.
        The resolver, on every path, and the Graph API's node route both class by this rule,
        so they give a listed ref one kind."""
        membership = self._by_ref.get(ref)
        if membership is None:
            return None
        if membership.kind == "group":
            return "group"
        return "continent" if membership.region_class == CONTINENT_CLASS else "subregion"

    def is_group(self, ref: str) -> bool:
        """Whether the policy has `ref` as a group."""
        membership = self._by_ref.get(ref)
        return membership is not None and membership.kind == "group"

    def holds_region(self, ref: str) -> bool:
        """Whether `ref` is a continent or subregion by the policy: one it lists, which answers
        its countries, or one it omits (`omitted_regions`), which answers no members. Search
        keys every region path on this, never on the node's graph types. A node the policy
        neither lists nor omits is no region, whatever its type."""
        if ref in self.omitted_regions:
            return True
        membership = self._by_ref.get(ref)
        return membership is not None and membership.kind == "region"

    def __iter__(self) -> Iterator[Membership]:
        return iter(self._by_ref.values())

    def places(self, ref: str) -> tuple[str, ...]:
        """The places a figure over the group or region `ref` counts today (`Membership.places`),
        empty when the policy has no such id."""
        membership = self._by_ref.get(ref)
        return () if membership is None else membership.places()

    def members(
        self,
        ref: str,
        *,
        projection: Projection = DEFAULT_PROJECTION,
        as_of: date | None = None,
    ) -> MembershipAnswer:
        """Members of a group or region under `projection` at `as_of`, with evidence.

        Raises:
            UnknownMembership: no group or region has this id.
            AsOfNotRecorded: `as_of` is set and the authority records no dates.
        """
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
    """An authority read from the resolver's bundled data.

    The version identifies the resolvekit data, the classing rule (`CLASSING_RULE`), and a digest of
    the bytes of `data/membership_policy.json` and `data/place_members.json`, so it moves when any
    input to a member's class or to a region's members moves."""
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
    """The dcid for a resolvekit group or member id."""
    dcid = identity_to_dcid(entity_id)
    if dcid is None:
        raise ValueError(f"resolvekit id {entity_id!r} maps to no dcid")
    return dcid


def parse_date(value: str | None) -> date | None:
    """A resolvekit relation bound as a date."""
    return None if value is None else date.fromisoformat(value)
