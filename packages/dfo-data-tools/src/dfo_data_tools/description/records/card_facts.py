"""What a card of `/v2` knows of its version beside the version's record."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class UnitWords:
    """A unit's words: its `label`, its `sides` for a quotient, and whether they share one unit."""

    label: str
    sides: tuple[str, str] | None = None
    ratio: bool = False


@dataclass(frozen=True, slots=True)
class CardFacts:
    """What a `/v2` card's description states beside its version's record.

    A record caveat of a warning's kind or code is stated by every warning under it. `caveat_codes`
    follows the record's caveat order. `unit_faults` are warnings that the figures are not in the stated
    unit.
    """

    severity: Callable[[str], str]
    units: Collection[UnitWords | None] = ()
    warnings: Mapping[str, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    caveat_codes: Sequence[str | None] = ()
    unit_faults: Sequence[Mapping[str, Any]] = ()
    zero_years: Collection[str] = ()


__all__ = ["CardFacts", "UnitWords"]
