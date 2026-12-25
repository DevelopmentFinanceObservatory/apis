"""Which places of a frame share amounts, so that a sum over them would count some twice.

Two places overlap when a country is inside both, or when one is inside the other:

- A region or a group has the countries its list declares
  (`dfo_data_tools.indexes.entity_resolution.pack.place_members`), and Earth has every place.
  Two income groups with no level in common, such as low and high income, share no country, and
  nor do two parts of one division of the world, such as two WHO regions (`PlaceMembers.apart`).
- A country is itself. Beside a region or a group that does not list it, it is also inside every
  place its `containedInPlace` arcs lead to.
- A place inside a country, such as a province, is inside every place its arcs lead to, up to the
  country. It is apart from a second place at the level of one of those, such as a county of
  California from Texas.

A country that has left a group may still be counted in it, since a source can use the group of
each year, so the two overlap and `PlaceOverlap.in_some_years` names the group. So may one in a year
before it joined, since a source can use today's members in every year (`PlaceOverlaps.shared_in`).
A member whose day the membership policy lacks, in a group it has days for, is taken for neither.
The past members of
some groups are not all known (`PlaceMembers.may_lack`). Whether such a group overlaps a place its
lists do not reach is not known, unless the group lies within others that do not reach it either
(`PlaceMembers.within`).

A place none of these describes has no known members, and nor does a `country/` code no continent
lists, such as `country/SDN736`. Such a code overlaps every other place, and any other such place overlaps
each one it shares no level with (`dfo_analysis_engine.vocabulary.place_type.PLACE_LEVELS`), since
nothing says otherwise. Two places in one country with no shared level and no arc between them may
overlap too.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Protocol

from dfo_frame_grammar.grammar import parse_time_period

from dfo_analysis_engine.kernel.memberships import PlaceOverlap, PlacesNotTold, ReadFailed
from dfo_analysis_engine.vocabulary.place_type import PLACE_LEVELS, UNTYPED, at_one_level, levels_of
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

logger = logging.getLogger(__name__)

EARTH = "Earth"
_BATCH_REFS = 8_000
"""The most places one graph read names."""
_COUNTRY_PREFIX = "country/"
_REFS_KEPT = 4_096
"""The most places the process keeps the declared members of. The lists change with it alone."""


def first_day(period: str) -> str:
    """The first day of a `time_period` cell, an ISO date, empty where the cell is."""
    return (parse_time_period(period).start + "-01-01")[:10] if period else ""


type JoinDays = Mapping[str, str] | None
"""The day each member joined a group, without those whose day is not known, and `None` for a group
that has no days, which has its members in every year."""


def overlap_from(
    one: tuple[str, JoinDays],
    other: tuple[str, JoinDays],
    both: Collection[str],
    *,
    start: str,
    shared: str,
) -> PlaceOverlap | None:
    """How two groups, each with its days, overlap from the day `start` on by `both`, the members
    they share today: by one that is in the two from then on, `shared` before another, else by one
    that joined either later. `None` where no day tells."""
    later: PlaceOverlap | None = None
    places = one[0], other[0]
    for member in sorted(both, key=lambda ref: (ref != shared, ref)):
        since = [(ref, days.get(member)) for ref, days in (one, other) if days is not None]
        if any(day is None for _, day in since):
            continue
        joined = next((ref for ref, day in since if day is not None and day > start), None)
        if joined is None:
            return PlaceOverlap(places=places, shared=member)
        later = later or PlaceOverlap(places=places, shared=member, in_some_years=joined)
    return later


@dataclass(frozen=True, kw_only=True, slots=True)
class Group:
    """A group `ref`, its members today, the day each joined, and those that have `left`, `None`
    where others may have. `complete` says that `members` lacks none."""

    ref: str
    members: frozenset[str]
    days: JoinDays
    left: frozenset[str] | None
    complete: bool


def with_the_inner(
    overlap: PlaceOverlap | None, *, one: Group, other: Group, start: str
) -> PlaceOverlap | None:
    """`overlap`, a sure one of the two groups, with the one that lies inside the other as what they
    share: each member it has or had is in the other from the day `start` on. The members of the
    inner one are all known, while the outer one may have others. `overlap` as it is where neither
    lies so, or where the outer one's members have changed and no day says when."""
    if overlap is None or overlap.doubt or overlap.shared in overlap.places:
        return overlap
    for inner, outer in ((one, other), (other, one)):
        if not inner.complete or inner.left is None:
            continue
        if outer.days is None and outer.left != frozenset():
            continue
        if inner.members | inner.left <= in_all_from(start, outer.members, outer.days):
            return replace(overlap, shared=inner.ref)
    return overlap


def in_all_from(start: str, members: Iterable[str], *groups: JoinDays) -> set[str]:
    """Those of `members` that are in each of `groups` from the day `start` on."""
    dated = [days for days in groups if days is not None]
    return {
        ref
        for ref in members
        if all((day := days.get(ref)) is not None and day <= start for days in dated)
    }


_NO_KIND = frozenset({UNTYPED, "Place"})
"""The type cells that say nothing of what a place is."""


class PlaceReads(Protocol):
    """What the graph says of some places, as
    `dfo_data_tools.materialise.reads.enrichment.EnrichmentLookup` reads it."""

    def lookup(self, refs: Iterable[str]) -> Mapping[str, Mapping[str, str]]: ...

    def containers(self, refs: Iterable[str]) -> Mapping[str, tuple[str, ...]]: ...


@dataclass(kw_only=True)
class PlaceOverlaps:
    """`dfo_analysis_engine.kernel.memberships.PlacesOverlapping` over the declared lists and the
    graph `reads`. Countries alone are told apart by the lists, with no read. The types and arcs
    read are kept for the next call."""

    reads: PlaceReads
    _types_read: dict[str, str] = field(default_factory=dict, init=False)
    _arcs: dict[str, tuple[str, ...]] = field(default_factory=dict, init=False)
    _reached: dict[str, frozenset[str] | None] = field(default_factory=dict, init=False)
    _left: dict[tuple[str, str, frozenset[str]], frozenset[str]] = field(
        default_factory=dict, init=False
    )

    def __call__(self, places: Collection[str]) -> Iterator[PlaceOverlap | PlacesNotTold]:
        """Every two of `places` known to share a place, those the lists alone give before any
        read, then the groups of `places` not told apart. Where a read fails, those that the lists
        leave open are given as not told apart, with no two named, before the error.

        Raises:
            GraphReadError: The types or the containing places cannot be read.
        """
        refs = sorted(set(places))
        if len(refs) < 2:
            return
        if EARTH in refs:
            refs.remove(EARTH)
            for ref in refs:
                yield PlaceOverlap(places=(EARTH, ref), shared=ref)
            if len(refs) < 2:
                return
        lists = _declared(refs)
        if lists.countries.issuperset(refs):
            return
        met: set[tuple[str, str]] = set()

        def new(one: str, other: str) -> bool:
            pair = (one, other) if one < other else (other, one)
            if one == other or pair in met:
                return False
            met.add(pair)
            return True

        holders: dict[str, list[str]] = {}
        for ref in refs:
            for country in sorted(
                lists.regions.get(ref) or ({ref} & (lists.countries | lists.unlisted))
            ):
                for holder in holders.setdefault(country, []):
                    if not lists.apart(holder, ref) and new(holder, ref):
                        yield PlaceOverlap(places=(holder, ref), shared=country)
                holders[country].append(ref)
        try:
            yield from self._by_reads(refs, lists, holders, new)
        except Exception:
            yield from _in_some_years(_those_that_left(refs, lists), holders, lists, new)
            yield from _may_have_had(refs, lists)
            yield from _not_read(refs, lists)
            raise

    def _by_reads(
        self, refs: list[str], lists: _Lists, holders: Mapping[str, Sequence[str]], new: _New
    ) -> Iterator[PlaceOverlap | PlacesNotTold]:
        """The overlaps of `refs` that the lists do not settle, `holders` of each country given."""
        types = self._types(refs)
        if not (lists.regions or lists.parts or lists.unlisted) and at_one_level(
            set(types.values()), place_count=lambda: len(refs)
        ):
            return
        rest = [ref for ref in refs if ref not in lists.regions and ref not in lists.countries]
        containers = self._containers(rest, lists.parts)
        named = set(refs)
        for ref in rest:
            for container in sorted(containers[ref]):
                direct = [container] if container in named else []
                for holder in (*direct, *holders.get(container, ())):
                    if new(holder, ref):
                        yield PlaceOverlap(places=(holder, ref), shared=ref)
        # A country's own arcs can put it in a group no list has, or one whose list lacks it.
        groups = [ref for ref in rest if not any(map(is_country, containers[ref]))]
        unsure = [
            ref
            for ref in sorted(lists.countries)
            if groups or any(ref not in held for held in lists.regions.values())
        ]
        for ref, above in self._containers(unsure, {}).items():
            for container in sorted(above & named):
                if new(container, ref):
                    yield PlaceOverlap(places=(container, ref), shared=ref)
        left = _those_that_left(refs, lists)
        yield from _in_some_years(left, holders, lists, new)
        for ref in rest:
            for container in sorted(containers[ref] & left.keys()):
                for group in left[container]:
                    if new(group, ref):
                        yield PlaceOverlap(places=(group, ref), shared=ref, in_some_years=group)
        yield from self._not_told(refs, rest, lists.unlisted, types, containers)
        yield from _may_have_had(refs, lists)

    def shared_in(self, one: str, other: str, shared: str, period: str) -> PlaceOverlap | None:
        """`dfo_analysis_engine.kernel.memberships.SharedIn` for two places. The World has every
        place in every year. A region whose every country is in the other is what the two share
        (`with_the_inner`). A place inside a country, such as Metropolitan France, is in a group
        while its country is, and a former state that merged into one, such as East Germany, from
        the day it did."""
        if EARTH in (one, other):
            return PlaceOverlap(places=(one, other), shared=shared)
        days = _join_days(one), _join_days(other)
        named = functools.partial(
            with_the_inner,
            one=_group(one),
            other=_group(other),
            start=first_day(period),
        )
        if days == (None, None):
            return named(PlaceOverlap(places=(one, other), shared=shared))
        found = functools.partial(
            overlap_from, (one, days[0]), (other, days[1]), start=first_day(period)
        )
        if both := _listed(one) & _listed(other):
            return named(found(both, shared=shared))
        # The graph's arcs put the one in the other.
        above = shared, *_above(shared, self._arcs)
        if any(since > first_day(period) for since in _merged(above)):
            return None
        country = next((ref for ref in above if is_country(ref) and not _is_part(ref)), shared)
        overlap = found({country}, shared=country)
        return overlap and replace(overlap, shared=shared)

    def left_over(
        self, one: str, other: str, taken: Collection[str], period: str | None
    ) -> str | None:
        """A country in both of two places from before `period` on, or in both today with no period
        named, or that is one of them, and that none of `taken` includes, in any year, or may
        include: one of the two before another, and `None` where there is none. A region and a
        former state are no such country themselves.

        Raises:
            ReadFailed: The arcs that would tell cannot be read.
        """
        key = one, other, frozenset(taken)
        if key not in self._left:
            self._left[key] = self._outside(*key)
        left: Collection[str] = self._left[key]
        if left and period is not None:
            left = in_all_from(first_day(period), left, _join_days(one), _join_days(other))
        return min(left, key=lambda ref: (ref not in (one, other), ref), default=None)

    def read_ahead(self, one: str, other: str, taken: Collection[str]) -> None:
        """Read in one batch the containers `left_over` would read for each country in both of two
        places on its own, beside each of `taken`. One in all of `taken` needs none.

        Raises:
            ReadFailed: The containers cannot be read.
        """
        reached = [
            held
            for ref in sorted(set(taken))
            if (held := self._reached_by(ref)) is not None and held != {ref}
        ]
        if reached:
            inside = _countries_in(one) & _countries_in(other)
            self._containers_of(inside - frozenset.intersection(*reached))

    def _outside(self, one: str, other: str, taken: frozenset[str]) -> frozenset[str]:
        """The countries in both of two places today that no year of `taken` reaches."""
        reached = set[str]()
        for ref in sorted(taken):
            if (held := self._reached_by(ref)) is None:
                return frozenset()
            reached |= held
        inside = (_countries_in(one) & _countries_in(other)) - reached
        if inside and any(self._reached[ref] != {ref} for ref in taken):
            above = self._containers_of(inside)
            inside = {ref for ref in inside if above[ref].isdisjoint(taken)}
        return frozenset(inside)

    def _containers_of(
        self, refs: Collection[str], parts: Mapping[str, str] = MappingProxyType({})
    ) -> dict[str, frozenset[str]]:
        """`_containers` for `left_over`.

        Raises:
            ReadFailed: The graph cannot be read.
        """
        try:
            return self._containers(sorted(refs), parts)
        except Exception as exc:
            logger.warning("What some places are inside could not be read", exc_info=True)
            raise ReadFailed("what some places are inside could not be read") from exc

    def _reached_by(self, ref: str) -> frozenset[str] | None:
        """`_reach` of `ref`, read once."""
        if ref not in self._reached:
            self._reached[ref] = self._reach(ref)
        return self._reached[ref]

    def _reach(self, ref: str) -> frozenset[str] | None:
        """The countries `ref` includes any of in any year, `None` where it may include others."""
        lists = _declared((ref,))
        if ref == EARTH or ref in lists.may_lack or ref in lists.unlisted:
            return None
        if ref in lists.regions:
            return lists.regions[ref] | lists.past.get(ref, frozenset()) | {ref}
        if ref in lists.countries:
            return frozenset({ref})
        above = self._containers_of([ref], lists.parts)[ref]
        return frozenset(filter(is_country, above)) or None

    def _not_told(
        self,
        refs: list[str],
        rest: list[str],
        unlisted: Collection[str],
        types: Mapping[str, str],
        containers: Mapping[str, frozenset[str]],
    ) -> Iterator[PlacesNotTold]:
        """The `rest`, places no list declares, with those of `refs` that nothing here tells them
        apart from. Two at one level are apart, as are two places in countries of one type that
        names no level, such as two ZIP code areas, and two in different countries. Two regions of
        one type are not, since one can include the other. So is a place inside another place at
        the level of the second, such as a county of California and Texas. Places alike in all
        this are one class, and the classes are compared, however many places they have."""
        above = sorted({one for ref in rest for one in containers[ref] if not is_country(one)})
        types = {**self._types(above), **types}

        def alike(ref: str) -> tuple[Any, ...]:
            held = containers.get(ref, frozenset())
            inside = frozenset(filter(is_country, held))
            own = frozenset({types[ref]} if inside and types[ref] not in _NO_KIND else ())
            return (
                levels_of(types[ref]) & PLACE_LEVELS or own,
                frozenset().union(
                    *(levels_of(types[one]) & PLACE_LEVELS for one in held if one in types)
                ),
                inside,
                ref in unlisted,
            )

        firsts: dict[Any, list[str]] = {}
        others: dict[Any, list[str]] = {}
        for ref in rest:
            firsts.setdefault(alike(ref), []).append(ref)
        for ref in refs:
            others.setdefault(alike(ref), []).append(ref)
        for (levels, holding, inside, code), ones in firsts.items():
            beside = frozenset(
                ref
                for (other_levels, other_holding, other_inside, _), twos in others.items()
                if code
                or not (
                    levels & other_levels
                    or holding & other_levels
                    or other_holding & levels
                    or (inside and not inside & other_inside)
                )
                for ref in twos
            )
            if beside - {ones[0]}:
                yield PlacesNotTold(frozenset(ones), beside)

    def _types(self, refs: list[str]) -> dict[str, str]:
        """The type cell of each of `refs`, as a `{role}_type` column has it."""
        for batch in _batches([ref for ref in refs if ref not in self._types_read]):
            for ref, fields in self.reads.lookup(batch).items():
                self._types_read[ref] = fields.get("type") or UNTYPED
        return {ref: self._types_read[ref] for ref in refs}

    def _containers(
        self, refs: Iterable[str], parts: Mapping[str, str]
    ) -> dict[str, frozenset[str]]:
        """Every place each of `refs` is inside, up to its country, Earth left out. Each step up
        is one read of the places the step before met."""
        self._arcs.update({ref: (parent,) for ref, parent in parts.items()})
        refs = list(refs)
        missing = [ref for ref in refs if ref not in self._arcs]
        while missing:
            for batch in _batches(missing):
                self._arcs.update(self._read_containers(batch))
            missing = sorted(
                {
                    container
                    for ref in missing
                    for container in self._arcs[ref]
                    if container != EARTH
                    and not is_country(container)
                    and container not in self._arcs
                }
            )
        return {ref: frozenset(_above(ref, self._arcs)) for ref in refs}

    def _read_containers(self, refs: list[str]) -> dict[str, tuple[str, ...]]:
        found = dict(self.reads.containers(refs))
        if unresolved := sorted(ref for ref, held in found.items() if UNRESOLVED_NODE in held):
            raise GraphReadError(f"a place that includes {unresolved[0]} came back with no id")
        return found


@dataclass(frozen=True, slots=True)
class _Lists:
    """What the declared lists say of some places: the countries of each region, the places that
    are countries themselves, the `country/` codes no list has, the place each part of a country
    is in, empty when the places have no part, and whether two regions are known to share none. A
    former state is among its own countries, since a group can list it. `past` are the countries
    that have left each region, `may_lack` is as `PlaceMembers` has it, and `ever` has every country
    that may have been in a group of `may_lack` that lies within others."""

    regions: Mapping[str, frozenset[str]]
    countries: frozenset[str]
    unlisted: frozenset[str]
    parts: Mapping[str, str]
    apart: Callable[[str, str], bool]
    past: Mapping[str, frozenset[str]]
    may_lack: frozenset[str]
    ever: Mapping[str, frozenset[str]]

    def outside(self, ref: str, other: str) -> bool:
        """Whether the countries of `other` are known and none was ever in the group `ref`."""
        held = self.regions.get(other) or {other} & self.countries
        ever = self.ever.get(ref)
        return (
            bool(held) and ever is not None and ever.isdisjoint(held | self.past.get(other, set()))
        )


type _New = Callable[[str, str], bool]
"""Whether two places differ and their overlap was not found before."""


def _those_that_left(refs: Iterable[str], lists: _Lists) -> dict[str, list[str]]:
    """The groups of `refs` that each country has left."""
    left: dict[str, list[str]] = {}
    for ref in refs:
        for country in sorted(lists.past.get(ref, ())):
            left.setdefault(country, []).append(ref)
    return left


def _in_some_years(
    left: Mapping[str, Sequence[str]],
    holders: Mapping[str, Sequence[str]],
    lists: _Lists,
    new: _New,
) -> Iterator[PlaceOverlap]:
    for country, groups in sorted(left.items()):
        for group in groups:
            for other in (*holders.get(country, ()), *groups):
                if not lists.apart(group, other) and new(group, other):
                    yield PlaceOverlap(places=(group, other), shared=country, in_some_years=group)


def _may_have_had(refs: Sequence[str], lists: _Lists) -> Iterator[PlacesNotTold]:
    for ref in refs:
        if ref in lists.may_lack:
            others = frozenset(
                other
                for other in refs
                if other != ref and not lists.apart(ref, other) and not lists.outside(ref, other)
            )
            if others:
                yield PlacesNotTold(frozenset({ref}), others)


def _not_read(refs: Sequence[str], lists: _Lists) -> Iterator[PlacesNotTold]:
    """What the lists leave open among `refs` where the graph cannot be read: a place no list has,
    beside every other, and a country beside a region that does not list it."""
    every = frozenset(refs)
    if rest := every - lists.regions.keys() - lists.countries:
        yield PlacesNotTold(rest, every, named=False)
    for ref, held in sorted(lists.regions.items()):
        if others := lists.countries - held:
            yield PlacesNotTold(frozenset({ref}), others, named=False)


@functools.lru_cache(maxsize=16 * _REFS_KEPT)
def _apart(one: str, other: str) -> bool:
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members

    return place_members().apart(one, other)


@functools.lru_cache(maxsize=_REFS_KEPT)
def _countries_in(ref: str) -> frozenset[str]:
    """The countries in `ref` today, a country in itself, and none in a former state."""
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members

    known = place_members()
    countries = known.countries - known.regions.keys()
    if ref == EARTH:
        return countries
    return countries & ({ref} if is_country(ref) else _listed(ref))


@functools.lru_cache(maxsize=_REFS_KEPT)
def _listed(ref: str) -> frozenset[str]:
    """The countries a list has in `ref` today, a country in itself, none for another place."""
    lists = _declared((ref,))
    return lists.regions.get(ref) or lists.countries


@functools.lru_cache(maxsize=_REFS_KEPT)
def _group(ref: str) -> Group:
    """What the lists say of the countries of `ref`, not complete where none has it."""
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
        all_stated,
        all_that_left,
        place_members,
    )
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    return Group(
        ref=ref,
        members=_listed(ref),
        days=_join_days(ref),
        left=all_that_left(policy, ref),
        complete=ref in place_members().regions or all_stated(policy, ref),
    )


def _is_part(ref: str) -> bool:
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members

    return ref in place_members().parts


def _merged(refs: Iterable[str]) -> list[str]:
    """The day each of `refs` that was once apart from its country became part of it."""
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members

    since = place_members().part_since
    return [since[ref] for ref in refs if ref in since]


@functools.lru_cache(maxsize=_REFS_KEPT)
def _join_days(ref: str) -> JoinDays:
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import join_days
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    return join_days(shared_membership_policy(), ref)


def _declared(refs: Collection[str]) -> _Lists:
    """The policy is imported here, since building it loads resolvekit."""
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
        declared_countries,
        past_countries,
        place_members,
    )
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    known = place_members()
    found = {ref: declared_countries(policy, ref) for ref in refs}
    regions = {
        ref: countries | {ref} if is_country(ref) else countries
        for ref, countries in found.items()
        if countries is not None
    }
    codes = {
        ref for ref in refs if is_country(ref) and ref not in regions and ref not in known.parts
    }
    return _Lists(
        regions=regions,
        countries=frozenset(codes & known.countries),
        unlisted=frozenset(codes - known.countries),
        parts=known.parts if any(ref in known.parts for ref in refs) else {},
        apart=_apart,
        past={ref: gone for ref in refs if (gone := past_countries(policy, ref))},
        may_lack=known.may_lack,
        ever={
            ref: frozenset().union(
                *(
                    (declared_countries(policy, group) or frozenset())
                    | past_countries(policy, group)
                    for group in known.within[ref]
                )
            )
            for ref in refs
            if ref in known.within
        },
    )


def _above(ref: str, arcs: Mapping[str, tuple[str, ...]]) -> set[str]:
    met: set[str] = set()
    ahead = [ref]
    while ahead:
        for container in arcs.get(ahead.pop(), ()):
            if container != EARTH and container not in met:
                met.add(container)
                ahead.append(container)
    return met


def is_country(ref: str) -> bool:
    return ref.startswith(_COUNTRY_PREFIX)


def _batches(refs: list[str]) -> Iterable[list[str]]:
    return (refs[start : start + _BATCH_REFS] for start in range(0, len(refs), _BATCH_REFS))
