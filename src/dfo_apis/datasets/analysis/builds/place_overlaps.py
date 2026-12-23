"""Which places of a frame share amounts, so that a sum over them would count some twice.

Two places overlap when a country is inside both, or when one is inside the other:

- A region or a group has the countries its list declares
  (`dfo_data_tools.indexes.entity_resolution.pack.place_members`), and Earth has every place.
  Two income groups with no level in common, such as low and high income, share no country, and
  nor do two parts of one division of the world, such as two WHO regions (`PlaceMembers.apart`).
- A country is itself. Beside a region or a group that does not list it, it is also inside every
  place its `containedInPlace` arcs lead to.
- A place inside a country, such as a province, is inside every place its arcs lead to, up to the
  country.

A country that has left a group may still be counted in it, since a source can use the group of
each year, so the two overlap and `PlaceOverlap.in_some_years` names the group. The past members of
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

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain, combinations_with_replacement, product

from dfo_analysis_engine.kernel.memberships import PlaceOverlap
from dfo_analysis_engine.vocabulary.place_type import PLACE_LEVELS, UNTYPED, at_one_level, levels_of
from dfo_apis.datasets.serving.builds.facts import read_containers, read_entity_fields
from dfo_apis.datasets.serving.builds.files import ENRICHMENT_SLICE_ROWS
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

EARTH = "Earth"
_COUNTRY_PREFIX = "country/"


@dataclass(kw_only=True)
class PlaceOverlaps:
    """`dfo_analysis_engine.kernel.memberships.PlacesOverlapping` over the declared lists and the
    graph `enrichment` reads by `deadline`. The arcs read are kept for the next call."""

    enrichment: EnrichmentLookup
    deadline: float | None = None
    _arcs: dict[str, tuple[str, ...]] = field(default_factory=dict, init=False)

    def __call__(self, places: Collection[str]) -> Iterator[PlaceOverlap]:
        """Every two of `places` that overlap, each pair known to share a place before any that
        may. Those of which nothing says that they are apart come as one overlap for each two
        kinds of place (`PlaceOverlap.unsure`).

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
        types = self._types(refs)
        if not (lists.regions or lists.parts or lists.unlisted) and at_one_level(
            set(types.values()), place_count=lambda: len(refs)
        ):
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
        inside = {ref: set(filter(_is_country, containers[ref])) for ref in rest}
        levels = {ref: levels_of(types[ref]) & PLACE_LEVELS for ref in refs}
        # Places of one kind overlap the same others, so each two kinds are compared once.
        kinds: dict[_Kind, list[str]] = {}
        for ref in refs:
            kind = _Kind(
                levels=levels[ref],
                unlisted=ref in lists.unlisted,
                inside=frozenset(inside.get(ref, ())),
                listed=ref not in inside,
            )
            kinds.setdefault(kind, []).append(ref)
        # Each kind with the kinds it may overlap and the first two places that may, so that no
        # set of places is kept once for each two kinds.
        beside: dict[_Kind, tuple[tuple[str, str], list[_Kind]]] = {}
        for one, other in combinations_with_replacement(kinds, 2):
            if not one.may_overlap(other):
                if not other.may_overlap(one):
                    continue
                # The first place of an overlap is the one whose members are not known.
                one, other = other, one
            apart = (pair for pair in product(kinds[one], kinds[other]) if pair[0] != pair[1])
            pair = next((pair for pair in apart if tuple(sorted(pair)) not in met), None)
            if pair is not None:
                beside.setdefault(one, (pair, []))[1].append(other)
        for kind, (pair, others) in beside.items():
            yield PlaceOverlap(
                places=pair,
                shared=None,
                unsure=(
                    frozenset(kinds[kind]),
                    frozenset(chain.from_iterable(kinds[other] for other in others)),
                ),
            )
        for ref in refs:
            for other in refs if ref in lists.may_lack else ():
                if lists.apart(ref, other) or lists.outside(ref, other):
                    continue
                if new(ref, other):
                    yield PlaceOverlap(places=(ref, other), shared=None)

    def _types(self, refs: list[str]) -> dict[str, str]:
        """The type cell of each of `refs`, as a `{role}_type` column has it."""
        return {
            ref: fields.get("type") or UNTYPED
            for batch in _batches(refs)
            for ref, fields in read_entity_fields(
                self.enrichment, batch, deadline=self.deadline
            ).items()
        }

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
                self._arcs.update(read_containers(self.enrichment, batch, deadline=self.deadline))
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


@dataclass(frozen=True, slots=True)
class _Kind:
    """What tells whether a place may overlap another that no list and no arc relates it to: its
    `levels`, whether it is a `country/` code no list has, the countries it is `inside`, and
    whether it is a region or a country that a list has."""

    levels: frozenset[str]
    unlisted: bool
    inside: frozenset[str]
    listed: bool

    def may_overlap(self, other: _Kind) -> bool:
        """Whether nothing says that a place of this kind is apart from one of `other`."""
        if self.listed or self.unlisted:
            return self.unlisted
        return not self.levels & other.levels and (
            not self.inside or bool(self.inside & other.inside)
        )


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


def _is_country(ref: str) -> bool:
    return ref.startswith(_COUNTRY_PREFIX)


def _batches(refs: list[str]) -> Iterable[list[str]]:
    return (
        refs[start : start + ENRICHMENT_SLICE_ROWS]
        for start in range(0, len(refs), ENRICHMENT_SLICE_ROWS)
    )
