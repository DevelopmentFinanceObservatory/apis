from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

UNRESOLVED_NODE: Final[str] = "\x00unresolved-node"
"""Marker for an arc entry with neither `dcid` nor `value`. The leading NUL distinguishes it from
real DCIDs and literal arc values.
"""


SubjectsCoverageFlag = Literal["complete", "capped", "budget_exhausted"]
"""Per-lead end state from `node_subjects_many`: complete, capped, or stopped by the page budget.
"""


@dataclass(frozen=True)
class ProvenanceRefresh:
    """A provenance's `lastDataRefreshDate`, `None` if the node or the arc is absent.

    `declared_dataset` marks a declared dataset's id with member provenances, whose
    `members_revision` is a digest of its sorted member provenances, each with its date,
    so a member's move or a change of membership changes it even if the newest date stays the same.
    The revision is `None` when a member's date is unknown, as a refresh date is, and for a
    plain table, whose date is its revision. `member_set` is a digest of the member
    provenances alone, known whatever their dates, and `None` for a plain table."""

    last_data_refresh_date: str | None
    members_revision: str | None = None
    member_set: str | None = None
    declared_dataset: bool = False


@dataclass(frozen=True)
class ArcTarget:
    """One target of a node's arc as `/v2/node` answers it: its dcid, or a literal's `value`,
    and for a node target the `name` and `types` the answer includes beside the dcid. A target
    with several names includes the first of them, sorted, where `display_name` takes the
    greatest. `provenances` has the distinct `provenanceId`s of every entry declaring the
    target, sorted, `()` where no entry includes one. `literal` is true when the target is a
    literal `value` and false when it is a node `dcid`."""

    value: str
    name: str | None = None
    types: tuple[str, ...] = ()
    provenances: tuple[str, ...] = ()
    literal: bool = False


@dataclass(frozen=True)
class SubjectPage:
    """One `node_subjects` page. `truncated` means `node_subjects` found a `(max_results + 1)`th
    distinct subject. Stuck cursors raise `GraphNotAdvancingError`.
    """

    dcids: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class ArcSubject:
    """One subject of a reverse arc as `/v2/node` answers it: its `dcid`, `names`, the distinct
    names over every entry for the subject, sorted, and `provenances`, the distinct
    `provenanceId`s over every entry for the subject, sorted. `names` and `provenances` are `()` where no entry includes one. Each
    provenance can name a subject its way, so `display_name` over `names` gives one name
    whatever order the entries arrive in.
    """

    dcid: str
    names: tuple[str, ...]
    provenances: tuple[str, ...]


@dataclass(frozen=True)
class ArcSubjectPage:
    """One `node_arc_subjects` page, capped and truncated as `SubjectPage` is."""

    subjects: tuple[ArcSubject, ...]
    truncated: bool


@dataclass(frozen=True)
class InArcSubject:
    """One subject of a bracket in-arc read: its `dcid`, the `property` it points through, its
    `name` (`display_name` over the names its entries include, `None` for none), its `types`
    (distinct, in first-occurrence order) and `provenances` (distinct, sorted). A subject
    reached through two properties is two `InArcSubject`s."""

    dcid: str
    property: str
    name: str | None
    types: tuple[str, ...]
    provenances: tuple[str, ...]


@dataclass(frozen=True)
class InArcs:
    """What `node_in_arcs` read for one node: `subjects` grouped by property in the order the
    caller named the properties, each property's subjects in first-occurrence order, and
    `capped`, the properties whose listing stopped at `max_results` with more subjects behind
    it. A node with no in-arcs has `subjects=()` and `capped=frozenset()`."""

    subjects: tuple[InArcSubject, ...]
    capped: frozenset[str]
