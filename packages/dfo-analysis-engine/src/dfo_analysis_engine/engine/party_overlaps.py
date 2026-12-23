"""Which parties of a flow role can include the same amounts, given the members of each total.

A total such as DAC countries, total includes the amounts of the parties inside it. Two parties can
overlap unless something says otherwise (`_Party.can_overlap`): neither is a total, their classes
differ, the one is not a declared member of the other, or the declared members of two totals differ
throughout.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import get_args

from dfo_analysis_engine.place_type import TOTAL_KIND, PartyClass

type PartyMembers = Callable[[str], frozenset[str] | None]
"""The parties and unallocated residuals inside the total named, as role cells name them, or
`None` where none are declared."""


@dataclass(frozen=True, slots=True)
class PartyCells:
    """What is known of one party: its `kind` and `party_class`, `None` for each that is not
    known."""

    kind: str | None = None
    party_class: str | None = None


_CLASSES: frozenset[str | None] = frozenset(get_args(PartyClass))


@dataclass(frozen=True, slots=True)
class _Party:
    """One party. `classes` is empty when its class is not known, and `members` `None` for a party
    that is no total or whose members are not declared."""

    ref: str
    is_total: bool
    classes: frozenset[str | None]
    members: frozenset[str] | None

    def can_overlap(self, other: _Party) -> bool:
        """Whether the two may include the same amounts."""
        if not (self.is_total or other.is_total) or self._apart_by_class(other):
            return False
        if self.is_total and other.is_total:
            return (
                self.members is None
                or other.members is None
                or not self.members.isdisjoint(other.members)
            )
        total, party = (self, other) if self.is_total else (other, self)
        return total.members is None or party.ref in total.members

    def _apart_by_class(self, other: _Party) -> bool:
        return bool(self.classes and other.classes) and self.classes.isdisjoint(other.classes)

    def shared_with(self, other: _Party) -> str | None:
        """A party known to be inside both, which is one of the two where the other includes it."""
        inside = self.members if self.is_total else frozenset({self.ref})
        beside = other.members if other.is_total else frozenset({other.ref})
        return min((inside or frozenset()) & (beside or frozenset()), default=None)


def party_overlaps(
    parties: Mapping[str, PartyCells], *, members: PartyMembers
) -> Iterator[tuple[str, str, str | None]]:
    """Every two of `parties` that may include the same amounts, and a party inside both, `None`
    where none is known. A party of no known kind may overlap any other."""
    held = [
        _Party(
            ref=ref,
            is_total=cells.kind == TOTAL_KIND,
            classes=_CLASSES & {cells.party_class},
            members=members(ref) if cells.kind == TOTAL_KIND else None,
        )
        for ref, cells in sorted(parties.items())
    ]
    # Two parties that are no totals share nothing, so each pair has one of these.
    groups = [one for one in held if one.is_total or parties[one.ref].kind is None]
    met: set[str] = set()
    for one in groups:
        met.add(one.ref)
        for other in held:
            if other.ref in met:
                continue
            if parties[one.ref].kind is None or parties[other.ref].kind is None:
                yield one.ref, other.ref, None
            elif one.can_overlap(other):
                yield one.ref, other.ref, one.shared_with(other)
