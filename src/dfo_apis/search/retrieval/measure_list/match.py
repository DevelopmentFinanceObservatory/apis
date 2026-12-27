"""What a lookup in the measure list returns, and the interface the engine calls it through."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class MeasureMatch:
    """A measure whose name or everyday phrasing is close to the phrase searched."""

    name: str
    """The measure's published name, which can stand in place of the words searched."""
    qualifiers: tuple[str, ...]
    """The words of the phrase that narrow a measure and that `name` does not say, such as
    "women", "15 to 24", "loans" or "per person". The lookup does not apply them."""
    dcids: tuple[str, ...]
    """Every statistical variable of the measure, whatever cut it is of, and for an aid
    measure those of the narrower measures it includes."""
    pool: Literal["ours", "un_system"]
    """The Data Commons that holds every variable of `dcids`."""
    score: float


class MeasureLookup(Protocol):
    """A loaded measure list. A call takes tens of milliseconds of processor time, so an
    async caller runs it in a thread."""

    def __call__(self, phrase: str, *, places: Collection[str]) -> tuple[MeasureMatch, ...]:
        """The measures `phrase` means, best first. `places` are the dcids of the places
        the request names. One match is a clear answer, two or three are choices between
        readings of one thing, and none means nothing in the list is close enough."""
        ...
