"""Narrow DCP read interface for the Graph doors, independent of the Datasets `GraphReader`.

`dfo_data_tools.datacommons.graph.client.GraphClient` satisfies it directly. `node_arcs_many` confirms
nodes. `child_places_batch` expands regions. `resolve_by_arc` and
`node_names_many` also make the same object satisfy
`dfo_data_tools.indexes.entity_resolution.types.GraphLookup`. `node_subjects` reads a Dataset's
Provenance children through the reverse `isPartOf` arc. `node_arc_subjects`,
`node_arc_subjects_many` and `node_arc_targets_many` read subjects and
targets with their names, types and the provenances that declared each arc,
which tell the instance's terms from base Data Commons, and
`node_all_arc_targets_many` reads every outgoing property's targets the same way. Each method
accepts an absolute monotonic deadline.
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
"""`node_arcs_many`'s own return shape: every requested dcid as a key, a
dcid DCP does not hold maps to `None`, a held dcid maps to
`{property: (value_or_dcid, ...)}` with one entry per requested property
(a property the node carries no arc for maps to `()`, never omitted).
Each property's values are distinct, in first-occurrence order."""


class GraphNodeReader(Protocol):
    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> NodeArcsByDcid:
        """Read selected arcs in one batch. Each property's values are unique and ordered. With
        `individual_probe_budget=None` every empty answer from a batch is read again alone, so
        every `None` is the answer for an id read alone. A budget first reads the empties again
        in a group, then alone up to that many ids."""
        ...

    def child_places_batch(
        self,
        parent_dcids: Sequence[str],
        *,
        child_type: str,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        """Return child-place dcids by parent dcid."""
        ...

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Support `dfo_data_tools.indexes.entity_resolution`'s fallback ladder."""
        ...

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """Allow `deps.graph` to satisfy `dfo_data_tools.indexes.entity_resolution.types.GraphLookup` structurally."""
        ...

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        """Read subjects with a matching arc, optionally filtered by their other properties."""
        ...

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage:
        """Read subjects as `node_subjects` does, each with its names and provenances."""
        ...

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
        """Read many leads' subjects in one walk, each with a coverage flag."""
        ...

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = 0,
        cached: bool = True,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Read selected arcs' targets with names, types and provenances, or `None` for an absent dcid.
        The default budget 0 returns the first read's answer. Any other budget probes an empty
        answer as `node_arcs_many` does. `cached=False` leaves the client's arc-targets cache
        untouched."""
        ...

    def node_all_arc_targets_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Read every outgoing property's targets (`->*`) as `node_arc_targets_many` reads named
        ones, each empty answer confirmed alone, uncached; `None` for a dcid the graph answers
        with no arc. A property with no visible target is left out, and a target the graph
        cannot resolve is one node target `UNRESOLVED_NODE`."""
        ...
