"""A `GraphReader` that memoises node arcs and reverse-arc pages for one request.

Only the properties asked for at construction are memoised, so change signals such as
`lastDataRefreshDate` always reach the graph. Nothing expires: build a fresh reader per request and
per retry after revision drift.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping, Sequence

from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.graph.wire.records import ArcTarget, SubjectPage
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import UnAvailabilityClient
from dfo_data_tools.materialise.reads.graph import GraphReader, UnObservationReader
from dfo_data_tools.platform.generation.stamp import GenerationStamp

type _SubjectKey = tuple[str, str, tuple[tuple[str, str], ...], int]


class MemoGraphReader:
    """Thread-safe. The first read of any node in `batch` fetches `batch_properties` for all of
    them.
    """

    def __init__(
        self,
        reader: GraphReader,
        *,
        properties: Iterable[str],
        batch: Iterable[str] = (),
        batch_properties: Iterable[str] = (),
    ) -> None:
        self._reader = reader
        self._properties = frozenset(properties)
        self._lock = threading.Lock()
        self._nodes: dict[str, dict[str, tuple[str, ...]] | None] = {}
        self._fetched: dict[str, frozenset[str]] = {}
        self._subjects: dict[_SubjectKey, SubjectPage] = {}
        self._batch = tuple(dict.fromkeys(batch))
        self._batch_properties = tuple(dict.fromkeys(batch_properties))
        self._batch_pending = bool(self._batch and self._batch_properties)
        self._batch_lock = threading.Lock()

    def _read_batch(
        self, dcids: Sequence[str], properties: Sequence[str], deadline: float | None
    ) -> None:
        """A concurrent read waits for the batch rather than fetching its node."""
        if not self._batch_pending or set(dcids).isdisjoint(self._batch):
            return
        with self._batch_lock:
            if not self._batch_pending:
                return
            nodes = tuple(dict.fromkeys((*self._batch, *dcids)))
            union = tuple(dict.fromkeys((*self._batch_properties, *properties)))
            fetched = self._reader.node_arcs_many(nodes, properties=union, deadline=deadline)
            wanted = frozenset(union)
            with self._lock:
                for dcid in nodes:
                    self._store(dcid, wanted, fetched.get(dcid))
            self._batch_pending = False

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        wanted = frozenset(properties)
        if not wanted <= self._properties:
            return self._reader.node_arcs_many(
                dcids,
                properties=properties,
                individual_probe_budget=individual_probe_budget,
                deadline=deadline,
            )
        self._read_batch(dcids, properties, deadline)
        with self._lock:
            missing = [
                dcid
                for dcid in dict.fromkeys(dcids)
                if not wanted <= self._fetched.get(dcid, frozenset())
            ]
        if missing:
            fetched = self._reader.node_arcs_many(
                missing,
                properties=tuple(dict.fromkeys(properties)),
                individual_probe_budget=individual_probe_budget,
                deadline=deadline,
            )
            with self._lock:
                for dcid in missing:
                    self._store(dcid, wanted, fetched.get(dcid))
        with self._lock:
            return {dcid: self._view(dcid, wanted) for dcid in dcids}

    def _store(
        self, dcid: str, wanted: frozenset[str], arcs: dict[str, tuple[str, ...]] | None
    ) -> None:
        """Caller keeps the lock."""
        self._fetched[dcid] = self._fetched.get(dcid, frozenset()) | wanted
        if arcs is None:
            self._nodes.setdefault(dcid, None)
            return
        merged = dict(self._nodes.get(dcid) or {})
        merged.update(arcs)
        self._nodes[dcid] = merged

    def _view(self, dcid: str, wanted: frozenset[str]) -> dict[str, tuple[str, ...]] | None:
        """Caller keeps the lock."""
        node = self._nodes.get(dcid)
        if node is None:
            return None
        return {prop: values for prop, values in node.items() if prop in wanted}

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        if property not in self._properties:
            return self._reader.node_subjects(
                dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
            )
        key: _SubjectKey = (dcid, property, tuple(sorted((filters or {}).items())), max_results)
        with self._lock:
            cached = self._subjects.get(key)
        if cached is not None:
            return cached
        page = self._reader.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )
        with self._lock:
            return self._subjects.setdefault(key, page)

    def un_observation_reader(self) -> UnObservationReader | None:
        return self._reader.un_observation_reader()

    def generation_stamp(self) -> GenerationStamp:
        return self._reader.generation_stamp()

    def source_key(self) -> str:
        return self._reader.source_key()

    def un_availability(self) -> UnAvailabilityClient | None:
        return self._reader.un_availability()

    def node_label(self, dcid: str) -> str | None:
        return self._reader.node_label(dcid)

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        return self._reader.node_labels_batch(dcids)

    def node_arc_targets_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        return self._reader.node_arc_targets_many(dcids, properties=properties, deadline=deadline)

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, list[Facet]]:
        return self._reader.variable_facets_batch(
            stat_var=stat_var, entities=entities, needs_dates=needs_dates, deadline=deadline
        )

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        return self._reader.observation_facets_batch_many(
            stat_vars=stat_vars, entities=entities, needs_dates=needs_dates, deadline=deadline
        )

    def child_places_batch(
        self, parent_dcids: Sequence[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._reader.child_places_batch(parent_dcids, child_type, deadline=deadline)

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._reader.entities_with_data_by_variable(
            variable_dcids, entity_dcids, deadline=deadline
        )

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        return self._reader.default_facet_policy(stat_var=stat_var, axis=axis)

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        return self._reader.node_arc_values(dcid, properties=properties)

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        return self._reader.node_names_many(dcids, deadline=deadline)
