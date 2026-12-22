"""Which places of a frame share amounts, so that a sum over them would count some twice.

Two places overlap when a country is inside both, or when one is inside the other:

- A region or a group has the countries its list declares
  (`dfo_data_tools.indexes.entity_resolution.pack.place_members`), and Earth has every place.
- A country is itself.
- A place inside a country, such as a province, is inside every place its `containedInPlace` arcs
  lead to, up to the country.

A place none of these describes has no known members. It overlaps every place it shares no level
with (`dfo_analysis_engine.vocabulary.place_type.PLACE_LEVELS`), since nothing says otherwise.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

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

    def __call__(self, places: Collection[str]) -> PlaceOverlap | None:
        """Two of `places` that overlap, a pair known to share a place before one that may.

        Raises:
            GraphReadError: The types or the containing places cannot be read.
        """
        refs = sorted(set(places))
        if len(refs) < 2:
            return None
        if EARTH in refs:
            inside = next(ref for ref in refs if ref != EARTH)
            return PlaceOverlap(places=(EARTH, inside), shared=inside)
        countries, parts = _declared(refs)
        types = self._types(refs)
        if not (countries or parts) and at_one_level(
            set(types.values()), place_count=lambda: len(refs)
        ):
            return None
        holders: dict[str, str] = {}
        for ref in refs:
            for country in sorted(
                countries.get(ref) or ({ref} if _is_country(ref) and ref not in parts else ())
            ):
                holder = holders.setdefault(country, ref)
                if holder != ref:
                    return PlaceOverlap(places=(holder, ref), shared=country)
        rest = [
            ref for ref in refs if ref not in countries and (ref in parts or not _is_country(ref))
        ]
        containers = self._containers(rest, parts)
        for ref in rest:
            for container in sorted(containers[ref]):
                holder = container if container in refs else holders.get(container)
                if holder is not None:
                    return PlaceOverlap(places=(holder, ref), shared=ref)
        for ref in rest:
            if any(map(_is_country, containers[ref])):
                continue
            levels = levels_of(types[ref]) & PLACE_LEVELS
            for other in refs:
                if other != ref and not levels & levels_of(types[other]):
                    return PlaceOverlap(places=(ref, other), shared=None)
        return None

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


def _declared(refs: Iterable[str]) -> tuple[dict[str, frozenset[str]], Mapping[str, str]]:
    """The countries of each of `refs` a list declares, and the place each part of a country is
    in, empty when `refs` have no part. The policy is imported here, since building it loads
    resolvekit."""
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
        declared_countries,
        place_members,
    )
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    refs = list(refs)
    found = {ref: declared_countries(policy, ref) for ref in refs}
    parts = place_members().parts
    return (
        {ref: countries for ref, countries in found.items() if countries is not None},
        parts if any(ref in parts for ref in refs) else {},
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
