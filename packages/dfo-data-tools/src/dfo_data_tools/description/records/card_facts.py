"""What a card of `/v2` knows of its version beside the version's record."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class UnitWords:
    """The words that rows have for their unit: its `label` and, where it is a quotient whose label
    names both, those of its numerator and denominator (`sides`). `ratio` says that the two sides
    are in one unit, which the label does not name."""

    label: str
    sides: tuple[str, str] | None = None
    ratio: bool = False


@dataclass(frozen=True, slots=True)
class CardFacts:
    """What the description of a card of `/v2` states beside the record of its version.

    `units` are the words that the drawn rows have for their units, `None` for a unit with none.
    `warnings` has the caveats, each a `kind`, a `text` and a `severity`, that state the warnings of
    the version, by their code: a caveat of the record of that kind, or with that code, is stated
    by all of them.
    `caveat_codes` has the code of the warning that states the same as each caveat of the record under
    another name than its kind, in the record's order, `None` for one with no such warning, and
    nothing where none is known. `unit_faults` are those that say that the figures are not in the
    unit stated for them. `severity` is how grave any other kind of caveat is. `zero_years` are the
    ids of the record's steps that count a year without a figure as zero."""

    severity: Callable[[str], str]
    units: Collection[UnitWords | None] = ()
    warnings: Mapping[str, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    caveat_codes: Sequence[str | None] = ()
    unit_faults: Sequence[Mapping[str, Any]] = ()
    zero_years: Collection[str] = ()


__all__ = ["CardFacts", "UnitWords"]
