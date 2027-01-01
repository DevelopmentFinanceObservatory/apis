from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SubjectsCoverageFlag = Literal["complete", "capped", "budget_exhausted"]


@dataclass(frozen=True)
class ProvenanceRefresh:
    """A provenance's `lastDataRefreshDate`, `None` if absent.

    For a declared dataset, `members_revision` digests the member provenances and their dates
    (`None` when a date is unknown), and `member_set` the members alone.
    """

    last_data_refresh_date: str | None
    members_revision: str | None = None
    member_set: str | None = None
    declared_dataset: bool = False


@dataclass(frozen=True)
class ArcTarget:
    """One target of a node's arc: a node dcid, or a literal when `literal`.

    A target with several names has the first sorted, where `display_name` takes the greatest.
    """

    value: str
    name: str | None = None
    types: tuple[str, ...] = ()
    provenances: tuple[str, ...] = ()
    literal: bool = False


@dataclass(frozen=True)
class SubjectPage:
    """`truncated` means a subject beyond `max_results` was found."""

    dcids: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class ArcSubject:
    """One subject of a reverse arc, with its distinct names and provenances sorted."""

    dcid: str
    names: tuple[str, ...]
    provenances: tuple[str, ...]


@dataclass(frozen=True)
class ArcSubjectPage:
    subjects: tuple[ArcSubject, ...]
    truncated: bool


@dataclass(frozen=True)
class InArcSubject:
    dcid: str
    property: str
    name: str | None
    types: tuple[str, ...]
    provenances: tuple[str, ...]


@dataclass(frozen=True)
class InArcs:
    subjects: tuple[InArcSubject, ...]
    capped: frozenset[str]
