"""Graph read protocols for materialisation, re-exporting the graph types and errors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from dfo_data_tools.datacommons.graph.wire.facets import (
    Facet,
    FacetDefaultPolicy,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcTarget,
    SubjectPage,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import UnAvailabilityClient
from dfo_data_tools.platform.generation.stamp import GenerationStamp

__all__ = [
    "GraphReader",
    "UnObservationReader",
]


class UnObservationReader(Protocol):
    def observation_facets_batch(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]: ...


class GraphReader(Protocol):
    def un_observation_reader(self) -> UnObservationReader | None:
        """`None` when this reader cannot reach the UN deployment.

        A wrapping reader returns the wrapped reader's, so wrapping never drops the capability.
        """
        ...

    def generation_stamp(self) -> GenerationStamp:
        """No I/O. A wrapping reader returns the wrapped reader's."""
        ...

    def source_key(self) -> str:
        """Equal for two readers exactly when they read the same backends."""
        ...

    def un_availability(self) -> UnAvailabilityClient | None:
        """`None` when the UN deployment is unreachable. A wrapping reader returns the wrapped
        reader's.
        """
        ...

    def node_label(self, dcid: str) -> str | None:
        """`None` for an absent or empty node. Transport errors raise `GraphReadError`."""
        ...

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        """Absent and unlabelled nodes are left out. Transport errors raise `GraphReadError`."""
        ...

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, list[Facet]]:
        """Facets per entity, `[]` without observations; dates are empty unless `needs_dates`.

        `deadline` is absolute monotonic; an expired one raises `GraphDeadlineExceededError`.
        Transport errors raise `GraphReadError`.
        """
        ...

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        """Pairs without observations map to `[]`."""
        ...

    def child_places_batch(
        self, parent_dcids: Sequence[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """A parent with none maps to `[]`."""
        ...

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Entities with admitted data, in `entity_dcids` order."""
        ...

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        """`None` when the graph declares no default for the axis."""
        ...

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """Values are distinct in first-occurrence order, and a missing arc maps to `()`."""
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
        """Distinct subjects. A cursor left at the page bound raises `GraphReadError`, a stuck one
        `GraphNotAdvancingError`. One absolute `deadline` bounds every page.
        """
        ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]: ...

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]: ...
