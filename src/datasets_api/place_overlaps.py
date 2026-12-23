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

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from dc_graph.client import UNRESOLVED_NODE
from dc_graph.errors import GraphReadError
from dfo_analysis_engine.engine.memberships import PlaceOverlap, PlacesNotTold
from dfo_analysis_engine.place_type import PLACE_LEVELS, UNTYPED, at_one_level, levels_of

EARTH = "Earth"
_BATCH_REFS = 8_000
"""The most places one graph read names."""
_COUNTRY_PREFIX = "country/"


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

    def __call__(self, places: Collection[str]) -> Iterator[PlaceOverlap | PlacesNotTold]:
        """Every two of `places` known to share a place, those the lists alone give before any
        read, then the groups of `places` not told apart.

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
        left: dict[str, list[str]] = {}
        for ref in refs:
            for country in sorted(lists.past.get(ref, ())):
                left.setdefault(country, []).append(ref)
        for country, groups_left in sorted(left.items()):
            for group in groups_left:
                for other in (*holders.get(country, ()), *groups_left):
                    if not lists.apart(group, other) and new(group, other):
                        yield PlaceOverlap(
                            places=(group, other), shared=country, in_some_years=group
                        )
        for ref in rest:
            for container in sorted(containers[ref] & left.keys()):
                for group in left[container]:
                    if new(group, ref):
                        yield PlaceOverlap(places=(group, ref), shared=ref, in_some_years=group)
        yield from self._not_told(refs, rest, lists.unlisted, types, containers)
        for ref in refs:
            if ref in lists.may_lack:
                others = frozenset(
                    other for other in refs if other != ref and not lists.apart(ref, other)
                )
                if others:
                    yield PlacesNotTold(frozenset({ref}), others)

    def includes(self, one: str, other: str) -> bool:
        """Whether `one` is known to include all of `other`, in every year, by the lists and the
        arcs read."""
        if one in (EARTH, other):
            return True
        lists = _declared((one, other))
        held = lists.regions.get(one, frozenset())
        if other in lists.regions and other not in lists.may_lack:
            inside = lists.regions[other] | lists.past.get(other, frozenset())
            if held >= inside:
                return True
        above = _above(other, {**self._arcs, **{ref: (at,) for ref, at in lists.parts.items()}})
        return other in held or one in above or not held.isdisjoint(above)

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
