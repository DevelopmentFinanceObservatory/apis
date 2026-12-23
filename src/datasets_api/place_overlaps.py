"""Which places of a frame share amounts, so that a sum over them would count some twice.

Two places overlap when a country is inside both, or when one is inside the other:

- A region or a group has the countries its list declares
  (`entity_resolution.place_members`), and Earth has every place.
  Two income groups with no level in common, such as low and high income, share no country, and
  nor do two parts of one division of the world, such as two WHO regions (`PlaceMembers.apart`).
- A country is itself. Beside a region or a group that does not list it, it is also inside every
  place its `containedInPlace` arcs lead to.
- A place inside a country, such as a province, is inside every place its arcs lead to, up to the
  country. It is apart from a second place at the level of one of those, such as a county of
  California from Texas.

A country that has left a group may still be counted in it, since a source can use the group of
each year, so the two overlap and `PlaceOverlap.in_some_years` names the group. The past members of
some groups are not all known (`PlaceMembers.may_lack`). Whether such a group overlaps a place its
lists do not reach is not known.

A place none of these describes has no known members, and nor does a `country/` code no continent
lists, such as `country/SDN736`. Such a code overlaps every other place, and any other such place overlaps
each one it shares no level with (`dfo_analysis_engine.place_type.PLACE_LEVELS`), since
nothing says otherwise. Two places in one country with no shared level and no arc between them may
overlap too.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from dfo_frame_grammar.grammar import parse_time_period

from dc_graph.client import UNRESOLVED_NODE
from dc_graph.errors import GraphReadError
from dfo_analysis_engine.engine.memberships import PlaceOverlap, PlacesNotTold
from dfo_analysis_engine.place_type import PLACE_LEVELS, UNTYPED, at_one_level, levels_of

logger = logging.getLogger(__name__)

EARTH = "Earth"
_BATCH_REFS = 8_000
"""The most places one graph read names."""
_COUNTRY_PREFIX = "country/"


def first_day(period: str) -> str:
    """The first day of a `time_period` cell, an ISO date."""
    return (parse_time_period(period).start + "-01-01")[:10]


_NO_KIND = frozenset({UNTYPED, "Place"})
"""The type cells that say nothing of what a place is."""


class PlaceReads(Protocol):
    """What the graph says of some places, as
    `materialise.enrichment.EnrichmentLookup` reads it."""

    def lookup(self, refs: Iterable[str]) -> Mapping[str, Mapping[str, str]]: ...

    def containers(self, refs: Iterable[str]) -> Mapping[str, tuple[str, ...]]: ...


@dataclass(kw_only=True)
class PlaceOverlaps:
    """`dfo_analysis_engine.engine.memberships.PlacesOverlapping` over the declared lists and the
    graph `reads`. Countries alone are told apart by the lists, with no read. The types and arcs
    read are kept for the next call."""

    reads: PlaceReads
    _types_read: dict[str, str] = field(default_factory=dict, init=False)
    _arcs: dict[str, tuple[str, ...]] = field(default_factory=dict, init=False)
    _inside: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict, init=False)
    _reached: dict[str, frozenset[str] | None] = field(default_factory=dict, init=False)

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
        groups = [ref for ref in rest if not any(map(_is_country, containers[ref]))]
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

    def left_over(self, one: str, other: str, taken: Collection[str], period: str) -> str | None:
        """A country in both of two places from before `period` on, or that is one of them, and that
        none of `taken` includes, in any year, or may include: one of the two before another. `None`
        where there is none, or where the arcs that would tell cannot be read. A region and a former
        state are no such country themselves."""
        start = first_day(period)
        inside = self._members(one, start) & self._members(other, start)
        for ref in sorted(taken):
            if not inside:
                return None
            if ref not in self._reached:
                self._reached[ref] = self._reach(ref)
            if (held := self._reached[ref]) is None:
                return None
            inside -= held
        if inside and any(self._reached[ref] != {ref} for ref in taken):
            try:
                above = self._containers(sorted(inside), {})
            except Exception:
                logger.warning(
                    "Which groups some countries are in could not be read", exc_info=True
                )
                return None
            inside = {ref for ref in inside if above[ref].isdisjoint(taken)}
        return min(inside, key=lambda ref: (ref not in (one, other), ref), default=None)

    def _members(self, ref: str, start: str) -> frozenset[str]:
        """The countries surely in `ref` from the day `start` on, a country in itself."""
        if (ref, start) not in self._inside:
            self._inside[ref, start] = _countries_in(ref, start)
        return self._inside[ref, start]

    def _reach(self, ref: str) -> frozenset[str] | None:
        """The countries `ref` includes any of in any year, `None` where it may include others."""
        lists = _declared((ref,))
        if ref == EARTH or ref in lists.may_lack or ref in lists.unlisted:
            return None
        if ref in lists.regions:
            return lists.regions[ref] | lists.past.get(ref, frozenset()) | {ref}
        if ref in lists.countries:
            return frozenset({ref})
        try:
            above = self._containers([ref], lists.parts)[ref]
        except Exception:
            logger.warning("The country of a place could not be read", exc_info=True)
            return None
        return frozenset(filter(_is_country, above)) or None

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
        above = sorted({one for ref in rest for one in containers[ref] if not _is_country(one)})
        types = {**self._types(above), **types}

        def alike(ref: str) -> tuple[Any, ...]:
            held = containers.get(ref, frozenset())
            inside = frozenset(filter(_is_country, held))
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
                    and not _is_country(container)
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
    that have left each region, and `may_lack` is as `PlaceMembers` has it."""

    regions: Mapping[str, frozenset[str]]
    countries: frozenset[str]
    unlisted: frozenset[str]
    parts: Mapping[str, str]
    apart: Callable[[str, str], bool]
    past: Mapping[str, frozenset[str]]
    may_lack: frozenset[str]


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
                other for other in refs if other != ref and not lists.apart(ref, other)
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


def _countries_in(ref: str, start: str) -> frozenset[str]:
    from entity_resolution.place_members import joined_later, place_members
    from entity_resolution.shared import shared_membership_policy

    known = place_members()
    countries = known.countries - known.regions.keys()
    if ref == EARTH:
        return countries
    if _is_country(ref):
        return countries & {ref}
    declared = _declared((ref,)).regions.get(ref, frozenset())
    return countries & declared - joined_later(shared_membership_policy(), ref, start)


def _declared(refs: Collection[str]) -> _Lists:
    """The policy is imported here, since building it loads resolvekit."""
    from entity_resolution.place_members import (
        declared_countries,
        past_countries,
        place_members,
    )
    from entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    known = place_members()
    found = {ref: declared_countries(policy, ref) for ref in refs}
    regions = {
        ref: countries | {ref} if _is_country(ref) else countries
        for ref, countries in found.items()
        if countries is not None
    }
    codes = {
        ref for ref in refs if _is_country(ref) and ref not in regions and ref not in known.parts
    }
    return _Lists(
        regions=regions,
        countries=frozenset(codes & known.countries),
        unlisted=frozenset(codes - known.countries),
        parts=known.parts if any(ref in known.parts for ref in refs) else {},
        apart=known.apart,
        past={ref: gone for ref in refs if (gone := past_countries(policy, ref))},
        may_lack=known.may_lack,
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


def _is_country(ref: str) -> bool:
    return ref.startswith(_COUNTRY_PREFIX)


def _batches(refs: list[str]) -> Iterable[list[str]]:
    return (refs[start : start + _BATCH_REFS] for start in range(0, len(refs), _BATCH_REFS))
