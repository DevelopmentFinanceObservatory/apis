"""Synchronous Data Commons client for `/v2/node`, `/v2/observation` and `/v2/resolve`.

It handles chunking, paging and false-empty retries. 5xx and transport errors retry, 4xx and
non-JSON bodies fail. Sized caches are off by default and store only successful reads.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Final, Self

import httpx

from dfo_data_tools.datacommons.graph.errors import (
    CapErrorFactory,
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
    ReadErrorFactory,
)
from dfo_data_tools.datacommons.graph.reads.arc_walks import ArcWalks
from dfo_data_tools.datacommons.graph.reads.node_arcs import NodeArcReads
from dfo_data_tools.datacommons.graph.reads.observations import ObservationReads
from dfo_data_tools.datacommons.graph.transport import GraphTransport
from dfo_data_tools.datacommons.graph.wire.facets import (
    Facet,
    FacetDefaultPolicy,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    InArcs,
    SubjectPage,
    SubjectsCoverageFlag,
)
from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
)
from dfo_data_tools.platform.generation.stamp import (
    GenerationStamp,
)

_RESOLVE_PATH = "/v2/resolve"
_DEFAULT_NODE_ARC_CHUNK_SIZE = 50
_DEFAULT_TYPE_ARC_CHUNK_SIZE = 250
_DEFAULT_NODE_ARC_CALL_CONCURRENCY = 16
_DEFAULT_NODE_ARC_TOTAL_CONCURRENCY = 32
_DEFAULT_NODE_ARC_MANY_TOTAL_CONCURRENCY = 32
_DEFAULT_SINGLE_ARC_BATCH_CHUNK_SIZE = 500
DEFAULT_NODE_ARC_BATCH_CHUNK_SIZE = 12
_DEFAULT_ENTITIES_WITH_DATA_VARIABLE_CHUNK_SIZE = 200

_DEFAULT_OBSERVATION_PROPERTIES_FLIGHT_TIMEOUT_S: Final[float] = 60.0
"""Deadline for a shared observation-properties read, for callers that pass none."""


class GraphClient:
    """One `httpx.Client` serves all methods and concurrent callers; async callers use
    `asyncio.to_thread`. `base_url` is the API root.

    The UN System Data Commons answers `/v2/observation` by GET only, so set
    `observation_get_url_budget_bytes` for it. Its front door refuses some requests naming certain
    places or several dcids (`is_front_door_refusal`), so reads halve them until the refused ones
    stand alone. Presence reads select no facet, and the mixer ignores `filter.domains` there.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        un_system: bool = False,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        user_agent: str | None = None,
        max_attempts: int = 3,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        timer: Callable[[], float] | None = None,
        node_arc_chunk_size: int = _DEFAULT_NODE_ARC_CHUNK_SIZE,
        type_arc_chunk_size: int = _DEFAULT_TYPE_ARC_CHUNK_SIZE,
        node_arc_call_concurrency: int = _DEFAULT_NODE_ARC_CALL_CONCURRENCY,
        node_arc_total_concurrency: int = _DEFAULT_NODE_ARC_TOTAL_CONCURRENCY,
        node_arc_many_total_concurrency: int = _DEFAULT_NODE_ARC_MANY_TOTAL_CONCURRENCY,
        single_arc_batch_chunk_size: int = _DEFAULT_SINGLE_ARC_BATCH_CHUNK_SIZE,
        node_arc_batch_chunk_size: int = DEFAULT_NODE_ARC_BATCH_CHUNK_SIZE,
        entities_with_data_variable_chunk_size: int = (
            _DEFAULT_ENTITIES_WITH_DATA_VARIABLE_CHUNK_SIZE
        ),
        label_cache_size: int = 0,
        type_cache_size: int = 0,
        arcs_cache_size: int = 0,
        obs_properties_cache_size: int = 0,
        observation_properties_flight_timeout_s: float = (
            _DEFAULT_OBSERVATION_PROPERTIES_FLIGHT_TIMEOUT_S
        ),
        obs_cache_size: int = 0,
        single_value_cache_enabled: bool = False,
        observation_get_url_budget_bytes: int | None = None,
        duplicate_lone_node_reads: bool = False,
        read_error_cls: ReadErrorFactory = GraphReadError,
        deadline_error_cls: ReadErrorFactory = GraphDeadlineExceededError,
        cap_error_cls: CapErrorFactory = GraphCapExceededError,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        if node_arc_chunk_size < 1:
            raise ValueError(f"node_arc_chunk_size must be at least 1, got {node_arc_chunk_size}")
        if type_arc_chunk_size < 1:
            raise ValueError(f"type_arc_chunk_size must be at least 1, got {type_arc_chunk_size}")
        if node_arc_call_concurrency < 1:
            raise ValueError(
                f"node_arc_call_concurrency must be at least 1, got {node_arc_call_concurrency}"
            )
        if node_arc_total_concurrency < node_arc_call_concurrency:
            raise ValueError(
                f"node_arc_total_concurrency ({node_arc_total_concurrency!r}) must be >= "
                f"node_arc_call_concurrency ({node_arc_call_concurrency!r})"
            )
        if node_arc_many_total_concurrency < 1:
            raise ValueError(
                "node_arc_many_total_concurrency must be at least 1, got "
                f"{node_arc_many_total_concurrency}"
            )
        if not (isinstance(read_error_cls, type) and issubclass(read_error_cls, GraphReadError)):
            raise TypeError(
                "read_error_cls must be a "
                f"dfo_data_tools.datacommons.graph.errors.GraphReadError subclass, got {read_error_cls!r}"
            )
        if not (
            isinstance(deadline_error_cls, type)
            and issubclass(deadline_error_cls, GraphDeadlineExceededError)
        ):
            raise TypeError(
                "deadline_error_cls must be a "
                "dfo_data_tools.datacommons.graph.errors.GraphDeadlineExceededError subclass, "
                f"got {deadline_error_cls!r}"
            )
        if not (
            isinstance(cap_error_cls, type) and issubclass(cap_error_cls, GraphCapExceededError)
        ):
            raise TypeError(
                "cap_error_cls must be a "
                "dfo_data_tools.datacommons.graph.errors.GraphCapExceededError subclass, got "
                f"{cap_error_cls!r}"
            )
        # Size the HTTP pool for both independent semaphores to saturate at once.
        _total_node_arc_slots = node_arc_total_concurrency + node_arc_many_total_concurrency
        self._transport = GraphTransport(
            un_system=un_system,
            base_url=base_url,
            token=token,
            timeout=timeout,
            transport=transport,
            user_agent=user_agent,
            max_attempts=max_attempts,
            pool_slots=_total_node_arc_slots,
            duplicate_lone_node_reads=duplicate_lone_node_reads,
            read_error_cls=read_error_cls,
            deadline_error_cls=deadline_error_cls,
            cap_error_cls=cap_error_cls,
        )
        self._generation = generation
        clock: Callable[[], float] = timer if timer is not None else time.monotonic
        self._cache_lock = threading.Lock()
        self._nodes = NodeArcReads(
            transport=self._transport,
            generation=generation,
            timer=clock,
            cache_lock=self._cache_lock,
            read_error_cls=read_error_cls,
            deadline_error_cls=deadline_error_cls,
            node_arc_chunk_size=node_arc_chunk_size,
            type_arc_chunk_size=type_arc_chunk_size,
            node_arc_call_concurrency=node_arc_call_concurrency,
            node_arc_total_concurrency=node_arc_total_concurrency,
            node_arc_many_total_concurrency=node_arc_many_total_concurrency,
            single_arc_batch_chunk_size=single_arc_batch_chunk_size,
            node_arc_batch_chunk_size=node_arc_batch_chunk_size,
            label_cache_size=label_cache_size,
            type_cache_size=type_cache_size,
            arcs_cache_size=arcs_cache_size,
            obs_properties_cache_size=obs_properties_cache_size,
            observation_properties_flight_timeout_s=observation_properties_flight_timeout_s,
        )
        self._walks = ArcWalks(
            transport=self._transport,
            generation=generation,
            timer=clock,
            cache_lock=self._cache_lock,
            read_error_cls=read_error_cls,
            single_value_cache_enabled=single_value_cache_enabled,
        )
        self._observations = ObservationReads(
            transport=self._transport,
            generation=generation,
            timer=clock,
            cache_lock=self._cache_lock,
            obs_cache_size=obs_cache_size,
            observation_get_url_budget_bytes=observation_get_url_budget_bytes,
            entities_with_data_variable_chunk_size=entities_with_data_variable_chunk_size,
            read_error_cls=read_error_cls,
        )

    def close(self) -> None:
        return self._transport.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        return self._transport.post(path=path, payload=payload, deadline=deadline)

    def post_capped_bytes(
        self, path: str, payload: dict, *, max_bytes: int | None, deadline: float | None = None
    ) -> dict:
        return self._transport.post_capped_bytes(
            path=path, payload=payload, max_bytes=max_bytes, deadline=deadline
        )

    def node_label(self, dcid: str) -> str | None:
        return self._nodes.node_label(dcid=dcid)

    def node_type(self, dcid: str) -> str | None:
        return self._nodes.node_type(dcid=dcid)

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        return self._nodes.node_labels_batch(dcids=dcids)

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._nodes.node_types_batch(dcids=dcids)

    def node_arcs(self, dcid: str) -> dict | None:
        return self._nodes.node_arcs(dcid=dcid)

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        return self._nodes.node_arcs_batch(dcids=dcids, deadline=deadline)

    def exists(self, dcid: str) -> bool:
        return self._nodes.exists(dcid=dcid)

    def exists_batch(self, dcids: list[str]) -> set[str]:
        return self._nodes.exists_batch(dcids=dcids)

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        return self._nodes.node_arc_values(dcid=dcid, properties=properties)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        return self._nodes.node_arcs_many(
            dcids=dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = 0,
        cached: bool = True,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        return self._nodes.node_arc_targets_many(
            dcids=dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            cached=cached,
            max_bytes=max_bytes,
            deadline=deadline,
        )

    def node_all_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        return self._nodes.node_all_arc_targets_many(
            dcids=dcids, max_bytes=max_bytes, deadline=deadline
        )

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        return self._nodes.node_names_many(dcids=dcids, deadline=deadline)

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Resolve all names in one request, returning distinct candidate dcids in mixer order.

        A name with no letter or digit is not sent, because the graph answers 500 to a bare `*`.
        """
        by_name: dict[str, list[str]] = {name: [] for name in names}
        asked = [name for name in names if any(char.isalnum() for char in name)]
        if not asked:
            return by_name
        body = self.post(_RESOLVE_PATH, {"nodes": asked, "property": arc}, deadline=deadline)
        for entry in body.get("entities", []):
            node = entry.get("node")
            if node not in by_name:
                continue
            by_name[node] = list(
                dict.fromkeys(
                    dcid for c in entry.get("candidates", []) if (dcid := c.get("dcid")) is not None
                )
            )
        return by_name

    def child_places_batch(
        self,
        parent_dcids: Sequence[str],
        child_type: str,
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        return self._walks.child_places_batch(
            parent_dcids=parent_dcids, child_type=child_type, deadline=deadline
        )

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        return self._walks.node_subjects(
            dcid=dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
        )

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage:
        return self._walks.node_arc_subjects(
            dcid=dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
        )

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
        return self._walks.node_subjects_many(
            dcids=dcids, property=property, max_results=max_results, deadline=deadline
        )

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
        return self._walks.node_arc_subjects_many(
            dcids=dcids, property=property, max_results=max_results, deadline=deadline
        )

    def node_in_arcs(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        max_results: int,
        max_total: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, InArcs]:
        return self._walks.node_in_arcs(
            dcids=dcids,
            properties=properties,
            max_results=max_results,
            max_total=max_total,
            max_bytes=max_bytes,
            deadline=deadline,
        )

    def node_closure(
        self,
        dcid: str,
        *,
        property: str,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> tuple[ArcTarget, ...]:
        return self._walks.node_closure(
            dcid=dcid, property=property, max_bytes=max_bytes, deadline=deadline
        )

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._nodes.node_observation_properties_batch(dcids=dcids)

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        return self._observations.observation_facets(
            stat_var=stat_var, entity=entity, needs_dates=needs_dates
        )

    def observation_facets_batch(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        domains: tuple[str, ...] | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        return self._observations.observation_facets_batch(
            stat_vars=stat_vars,
            entities=entities,
            needs_dates=needs_dates,
            max_bytes=max_bytes,
            domains=domains,
            deadline=deadline,
        )

    def observation_read_groups(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        *,
        domains: tuple[str, ...] | None = None,
    ) -> list[list[str]]:
        return self._observations.observation_read_groups(
            stat_vars=stat_vars, entities=entities, needs_dates=needs_dates, domains=domains
        )

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
        max_bytes: int | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        return self._observations.observation_facets_batch_many(
            stat_vars=stat_vars,
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
            max_bytes=max_bytes,
            domains=domains,
        )

    def blocked_observation_entities(self) -> frozenset[str]:
        return self._observations.blocked_observation_entities()

    def seed_blocked_observation_entities(self, entities: frozenset[str]) -> None:
        return self._observations.seed_blocked_observation_entities(entities=entities)

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict[str, list[Facet]]:
        return self._observations.variable_facets_batch(
            stat_var=stat_var,
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
            domains=domains,
        )

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        return self._nodes.default_facet_policy(stat_var=stat_var, axis=axis)

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        return self._nodes.default_facet_policies(stat_vars=stat_vars, deadline=deadline)

    def un_observation_reader(self) -> None:
        """Always `None`: UN rows are read through `OriginGraphClient`, which admits them."""
        return None

    def generation_stamp(self) -> GenerationStamp:
        return self._generation.stamp()

    def source_key(self) -> str:
        return self._transport.source_key()

    def un_availability(self) -> None:
        """Always `None`: the UN availability read is on `OriginGraphClient`."""
        return None

    def child_dcids(self, parent_dcid: str) -> list[str]:
        return self._walks.child_dcids(parent_dcid=parent_dcid)

    def enum_members(self, property_dcid: str) -> list[str]:
        arcs = self.node_arcs(property_dcid)
        if arcs is None:
            return []
        class_dcids = [
            n["dcid"] for n in arcs.get("rangeIncludes", {}).get("nodes", []) if "dcid" in n
        ]
        if not class_dcids:
            return []
        by_class = self._walks.typeof_members_paged(class_dcids)
        seen: set[str] = set()
        members: list[str] = []
        for class_dcid in class_dcids:
            for dcid in by_class.get(class_dcid, ()):
                if dcid not in seen:
                    seen.add(dcid)
                    members.append(dcid)
        return members

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        return self._walks.currency_units(deadline=deadline)

    def entities_with_data(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        max_bytes: int | None = None,
    ) -> list[str]:
        return self._observations.entities_with_data(
            variable_dcids=variable_dcids, entity_dcids=entity_dcids, max_bytes=max_bytes
        )

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._observations.entities_with_data_by_variable(
            variable_dcids=variable_dcids, entity_dcids=entity_dcids, deadline=deadline
        )

    def stats(self) -> Mapping[str, int]:
        flight = self._nodes.flight_stats()
        with self._cache_lock:
            return {
                **self._nodes.cache_stats(),
                **self._observations.cache_stats(),
                **flight,
                **self._walks.cache_stats(),
            }

    def clear(self) -> None:
        self._nodes.clear_flight()
        with self._cache_lock:
            self._nodes.clear_caches()
            self._observations.clear_caches()
            self._walks.clear_caches()
