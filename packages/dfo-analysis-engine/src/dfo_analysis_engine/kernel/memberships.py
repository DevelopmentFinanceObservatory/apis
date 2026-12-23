"""What a caller knows of the groups in a frame, and the refusal of a sum over places that share
an amount.

A frame can list a place beside a place that includes it, such as World beside Kenya, or two
regions that share a country. A sum or a mean over both counts the shared amounts twice, and no
column of the frame says so. `require_places_apart` asks the caller's `Memberships.places` about
the places of each result cell and refuses the first two that share one.

A step that sums a place or a party away leaves no column to ask about. `Amounts` keeps what each
value adds up, so that a later sum can tell whether two values share any
(`dfo_analysis_engine.run.amounts`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass

import pyarrow as pa
from dfo_frame_grammar import Frame

from dfo_analysis_engine.kernel.columnar import count_distinct, distinct
from dfo_analysis_engine.kernel.common import partitions_holding_several
from dfo_analysis_engine.kernel.party_totals import PartyCells, PartyMembers
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE


@dataclass(frozen=True, slots=True)
class PlaceOverlap:
    """Two `places` that may not be added up. `shared` is a place inside both, which is one of
    the two where the other includes it, and `None` where the members of the first are not all
    known. `in_some_years` is the one of `places` that `shared` has left, `None` where it is in
    both. With `unsure`, no member is known, and every place of its first set may overlap every
    other place of its second, `places` being two of them: one finding stands for them all."""

    places: tuple[str, str]
    shared: str | None
    in_some_years: str | None = None
    unsure: tuple[frozenset[str], frozenset[str]] | None = None


type PlacesOverlapping = Callable[[Collection[str]], Iterable[PlaceOverlap]]
"""Every two of the places given that share a member, or of which one has no known members. The
pairs known to share one come first. Pairs of places nothing is known of can come as sets
(`PlaceOverlap.unsure`)."""


@dataclass(frozen=True, slots=True)
class Amounts:
    """What the values of a frame add up. `cells` has a row for each amount a value counts: the
    value's row number in the frame and the cells that identify the amount
    (`dfo_analysis_engine.run.amounts`), with the signed count the value has of it. A value with
    no row counts none.
    `cells` is `None` where what the values add up is not known. `own` says that each row of the
    frame still names what it counts, so a sum within the frame is checked by its columns and
    `cells` tells its values from another frame's."""

    cells: pa.Table | None
    own: bool = False


type StoredAmounts = Callable[[str, Frame], Amounts | None]
"""What the values of a root frame add up, given its content version, `None` where each row is an
amount of its own."""

type PartyDescribed = Callable[[str, str, str, str | None], PartyCells]
"""What is known of a party, given its role column, its id, and the period and provenance of a row
that names it."""


def _own_amounts(content_version: str, frame: Frame) -> Amounts | None:
    """Each row of a root is an amount of its own."""
    return None


@dataclass(frozen=True, kw_only=True, slots=True)
class Memberships:
    """What lies inside the groups of a frame: the `parties` of each group total
    (`dfo_analysis_engine.kernel.party_totals`), which `places` overlap, what is known of one
    `party`, and what the values of a `stored` frame add up. `with_result` asks an evaluation to
    state what its result adds up (`dfo_analysis_engine.run.evaluate.Evaluation.amounts`).
    `most_amounts` is the most rows an `Amounts` may have, which a caller that holds memory for
    them sets."""

    parties: PartyMembers
    places: PlacesOverlapping
    party: PartyDescribed = lambda role, ref, period, provenance: PartyCells()
    stored: StoredAmounts = _own_amounts
    with_result: bool = False
    most_amounts: int | None = None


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
    if count_distinct(table, PLACE_ROLE) < 2 or not any(True for _ in overlapping(_places(table))):
        return
    cells = partitions_holding_several(table, keys, [PLACE_ROLE]) if keys else [None]
    read: set[frozenset[str]] = set()
    for rows in cells:
        places = _places(table if rows is None else table.take(rows))
        if places in read:
            continue
        read.add(places)
        if (found := next(iter(overlapping(places)), None)) is not None:
            raise PlacesOverlapError(found)


def _places(table: pa.Table) -> frozenset[str]:
    return frozenset(distinct(table, PLACE_ROLE))
