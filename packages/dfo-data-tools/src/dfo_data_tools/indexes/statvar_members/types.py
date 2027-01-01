"""Query and graph-read types for `StatVar` member enumeration, satisfied structurally by graph
clients.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Protocol, runtime_checkable

AbsentReading = Literal["not_declared", "aggregate"]
"""`not_declared` treats a missing constraint as distinct. Defined here to avoid importing
`code_index`.
"""

EMPTY_READINGS: Final[Mapping[str, AbsentReading]] = MappingProxyType({})
"""Callers with `not_declared` properties must pass a registry-backed mapping."""


FIVE_TUPLE_MEMBERS: Final = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)


@dataclass(frozen=True)
class FiveTuple:
    population_type: str | None = None
    measured_property: str | None = None
    stat_type: str | None = None
    measurement_qualifier: str | None = None
    measurement_denominator: str | None = None
    denominator_unresolved: bool = False
    """Distinct from `measurement_denominator is None`, which means no denominator arc."""


class SubjectPage(Protocol):
    # Properties keep the protocol read-only, so frozen dataclass fields satisfy it.
    @property
    def dcids(self) -> tuple[str, ...]: ...
    @property
    def truncated(self) -> bool: ...


class MemberArcReader(Protocol):
    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        """`max_results` counts distinct subjects. `deadline` is an absolute `time.monotonic()`
        value. Transport errors raise.
        """
        ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Out-arcs in one batch. Missing nodes map to `None`, and an unresolvable target reads as
        `UNRESOLVED_NODE`, which is distinct from an absent arc.

        Unprobed dcids past `individual_probe_budget` map to `None`; with `None`, every `None` entry
        is a trusted single-dcid verdict.
        """
        ...


class KeyedArcReader(MemberArcReader, Protocol):
    def source_key(self) -> str:
        """Equal for two readers exactly when they read the same backends."""
        ...


@runtime_checkable
class CompleteArcReads(Protocol):
    def arcs_complete(self, dcid: str) -> bool:
        """An absent arc in a complete read is a verdict; a batch read of a live graph can drop one."""
        ...
