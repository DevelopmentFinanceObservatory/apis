"""The entries one part's binders read and the records they write back."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from dfo_apis.search.models.spec.scope import Entry, TextOrigin
from dfo_apis.search.models.terms.vocab import ChoiceProvenance, ScopeAxis

_PRECEDENCE = {"explicit": 0, "carried": 1}


@dataclass(frozen=True, kw_only=True)
class AxisRecord:
    """What a binder settled on one axis. `entry` is None for a default."""

    axis: ScopeAxis
    rule: str
    active: str
    provenance: ChoiceProvenance
    entry: Entry | None = None
    concept: str | None = None

    def __post_init__(self) -> None:
        if self.active.partition(":")[0] != self.axis:
            raise ValueError(f"record on {self.axis!r} holds option {self.active!r}")
        if (self.entry is None) != (self.provenance == "default"):
            raise ValueError("a record holds an entry exactly when it is not a default")


@dataclass(frozen=True, slots=True)
class ScopeIntake:
    """The scope a request posts for one part.

    `total` is a fact about the request, so it sits outside `entries`. `sums_providers` marks a
    provider entry read from words summing the bilateral and multilateral lines with no imputed
    share. Every text origin of the part indexes `text`.
    """

    entries: tuple[Entry, ...] = ()
    total: bool = False
    sums_providers: bool = False
    text: str = ""

    def state(self) -> ScopeState:
        return ScopeState(
            entries=self.entries,
            total=self.total,
            sums_providers=self.sums_providers,
            text=self.text,
        )


@dataclass(slots=True)
class ScopeState:
    """The entries one part resolves with, and one record for every axis its binders settle.

    Binders apply precedence themselves.
    """

    entries: tuple[Entry, ...] = ()
    records: dict[ScopeAxis, AxisRecord] = field(default_factory=dict)
    total: bool = False
    sums_providers: bool = False
    text: str = ""

    def origin_of(self, words: str) -> TextOrigin:
        """The first occurrence of `words` in `text`, ignoring case and spacing, else an empty span."""
        pattern = r"\s+".join(map(re.escape, words.split()))
        found = re.search(pattern, self.text, re.IGNORECASE) if pattern else None
        if found is None:
            return TextOrigin(text=words, start=0, end=0)
        return TextOrigin(text=found.group(), start=found.start(), end=found.end())

    def entries_on(self, axis: ScopeAxis, *, concept: str | None = None) -> tuple[Entry, ...]:
        """Explicit before included. `concept` leaves out entries made for another concept and keeps
        those made for none.
        """
        return tuple(
            sorted(
                (
                    entry
                    for entry in self.entries
                    if entry.axis == axis and entry.concept in (None, concept)
                ),
                key=lambda entry: _PRECEDENCE[entry.provenance],
            )
        )

    def write(self, record: AxisRecord) -> None:
        """Raises `ValueError` for an axis already settled."""
        if record.axis in self.records:
            raise ValueError(f"the {record.axis!r} axis is already settled")
        self.records[record.axis] = record

    def attached(self) -> tuple[Entry, ...]:
        """The entries that belong to the part, which apply or are reported as dropped.

        An entry for another axis or concept is not the part's. An explicit entry with no concept on
        an axis the part lacks still belongs to it, so it is reported.
        """
        return tuple(
            entry
            for entry in self.entries
            if (
                (record := self.records.get(entry.axis)) is not None
                and entry.concept in (None, record.concept)
            )
            or (
                bool(self.records)
                and record is None
                and entry.provenance == "explicit"
                and entry.concept is None
            )
        )
