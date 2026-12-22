"""What a caller knows of the groups in a frame, and the refusal of a sum over places that share
an amount.

A frame can list a place beside a place that includes it, such as World beside Kenya, or two
regions that share a country. A sum or a mean over both counts the shared amounts twice, and no
column of the frame says so. `require_places_apart` asks the caller's `Memberships.places` about
the places of each result cell and refuses the first two that share one.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import pyarrow as pa

from dfo_analysis_engine.kernel.columnar import count_distinct, distinct
from dfo_analysis_engine.kernel.common import partitions_holding_several
from dfo_analysis_engine.kernel.party_totals import PartyMembers
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE


@dataclass(frozen=True, slots=True)
class PlaceOverlap:
    """Two `places` that may not be added up. `shared` is a place inside both, which is one of
    the two where the other includes it, and `None` where the members of the first are not
    known."""

    places: tuple[str, str]
    shared: str | None


type PlacesOverlapping = Callable[[Collection[str]], PlaceOverlap | None]
"""Two of the places given that share a member, or of which one has no known members, and `None`
where every two are known to be apart."""


@dataclass(frozen=True, kw_only=True, slots=True)
class Memberships:
    """What lies inside the groups of a frame: the `parties` of each group total
    (`dfo_analysis_engine.kernel.party_totals`), and which `places` overlap."""

    parties: PartyMembers
    places: PlacesOverlapping


def parties_of(memberships: Memberships | None) -> PartyMembers | None:
    return None if memberships is None else memberships.parties


class PlacesOverlapError(Exception):
    """A verb would add up the two places of `overlap`. Maps to the `place_levels_mixed`
    refusal."""

    def __init__(self, overlap: PlaceOverlap) -> None:
        self.overlap = overlap
        first, second = overlap.places
        super().__init__(f"{first!r} is summed beside {second!r}, and they may share amounts")


def require_places_apart(
    table: pa.Table, *, keys: Sequence[str], overlapping: PlacesOverlapping
) -> None:
    """Refuse when the rows of `table` that share their `keys`, which one result cell adds up,
    have two places that overlap.

    Raises:
        PlacesOverlapError: Naming the two places.
    """
    if PLACE_ROLE in keys or PLACE_ROLE not in table.column_names:
        return
    # Every cell's places are among the table's, so one reading settles most tables.
    if count_distinct(table, PLACE_ROLE) < 2 or not overlapping(_places(table)):
        return
    cells = partitions_holding_several(table, keys, [PLACE_ROLE]) if keys else [None]
    read: set[frozenset[str]] = set()
    for rows in cells:
        places = _places(table if rows is None else table.take(rows))
        if places in read:
            continue
        read.add(places)
        refuse_overlap(places, overlapping=overlapping)


def refuse_overlap(places: Collection[str], *, overlapping: PlacesOverlapping) -> None:
    """Refuse to add up `places` where two of them overlap.

    Raises:
        PlacesOverlapError: Naming the two places.
    """
    if len(places) > 1 and (found := overlapping(places)) is not None:
        raise PlacesOverlapError(found)


def _places(table: pa.Table) -> frozenset[str]:
    return frozenset(distinct(table, PLACE_ROLE))
