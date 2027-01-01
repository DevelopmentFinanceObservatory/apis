"""Narrow DCP read interface for the Graph doors, independent of the Datasets `GraphReader`. The one
object also satisfies the entity resolver's `GraphLookup`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    SubjectPage,
    SubjectsCoverageFlag,
)

type NodeArcsByDcid = dict[str, dict[str, tuple[str, ...]] | None]
"""A dcid that DCP does not have maps to `None`. A property with no arc maps to `()` and is never
omitted.
"""


class GraphNodeReader(Protocol):
    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> NodeArcsByDcid:
        """With `individual_probe_budget=None` every empty answer from a batch is read again alone,
        so each `None` is the answer for an id read alone.
        """
        ...

    def child_places_batch(
        self,
        parent_dcids: Sequence[str],
        *,
        child_type: str,
        deadline: float | None = None,
    ) -> dict[str, list[str]]: ...

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]: ...

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]: ...

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage: ...

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage: ...

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]: ...

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = 0,
        cached: bool = True,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """The default budget 0 returns the first read's answer. `cached=False` leaves the client's
        cache untouched.
        """
        ...

    def node_all_arc_targets_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Each empty answer is confirmed alone, uncached. A target the graph cannot resolve is
        `UNRESOLVED_NODE`.
        """
        ...
