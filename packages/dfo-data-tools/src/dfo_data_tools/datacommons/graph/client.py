"""Synchronous Data Commons client for `/v2/node`, `/v2/observation` and `/v2/resolve`.

The client handles chunking, paging and false-empty retries. It implements the materialisation and
Graph API reader protocols. Search adds an adapter for Search-specific result types.

By default, reads get three attempts with 0.5 s and 2.0 s backoffs. 5xx responses and transport
errors retry. 4xx responses and non-JSON 2xx bodies fail. Search configures one attempt.
Sized caches are off by default, and entries are written only after successful reads. Each
response logs one line with its path, status and milliseconds to headers, at DEBUG, or at WARNING
past `_SLOW_RESPONSE_SECONDS` (`_log_response`).

Callers can supply read, deadline and cap error subclasses with matching constructor signatures.
The read and deadline classes must inherit their corresponding `GraphReadError` types. Cap errors
must inherit `GraphCapExceededError`. The constructor raises `TypeError` for any other class.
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
"""`GraphClient`'s default deadline for a shared `node_observation_properties_batch` read, from
when it starts. Search, the only reader of observation properties, passes its own value. The
default bounds the read for every other constructor (graph_api, datasets_api, presentation_api,
the jobs)."""


class GraphClient:
    """Synchronous reader for the mixer's three `/v2` endpoints. One `httpx.Client` serves all
    methods and concurrent callers. Async callers should use `asyncio.to_thread`. `base_url` is the
    API root, with endpoint paths appended directly.

    Two process-wide pools are independent. `node_arc_total_concurrency` bounds
    `node_arcs_batch` and `node_observation_properties_batch`. `node_arc_many_total_concurrency`
    bounds `node_arcs_many` and `node_names_many` across all concurrent calls. Within one
    `node_arcs_many` call, `node_arc_chunk_size` limits dcids per POST and
    `node_arc_call_concurrency` limits in-flight chunks. A read of `typeOf` alone with no byte
    cap takes `type_arc_chunk_size` dcids per POST, since its reply holds a class or two a dcid.
    Single-dcid confirmation probes run on one process-wide pool of `_PROBE_WORKERS` (16)
    threads. `single_arc_batch_chunk_size` limits label and type batches, which run
    `node_arc_call_concurrency` chunks at a time without a pool.
    `node_arc_batch_chunk_size` limits arc and observation-property batches, which halve chunks on
    continuation.

    Sized caches default to 0 (off). `single_value_cache_enabled` gates the Earth-country and
    currency-unit memos. A `GenerationProvider` keys entries by stamp and sets their maximum age.

    `/v2/observation` reads go by POST unless `observation_get_url_budget_bytes` is set. Then they
    go by GET, one request per group of variables and entities whose encoded query string fits
    the budget, run in sequence and merged. The UN System Data Commons answers `/v2/observation`
    by GET only, and its front door refuses a query string naming certain places with HTTP 403
    and a fixed HTML page (`is_front_door_refusal`). A GET that meets that refusal halves its
    entities until each refused entity stands alone, serves the rest, and leaves the refused
    ones out of later reads under the same generation (`blocked_observation_entities`). The same
    front door refuses some `/v2/node` POSTs naming several dcids that it serves one by one, so a
    batched node read that meets the refusal halves its dcids
    (`GraphTransport.read_refused_halves`). Any other failure raises, a 403 in another shape
    included. Node and resolve reads always POST.

    A dated facet read by POST naming more than 500 entities with no byte cap goes as up to four
    requests side by side, merged into the reply one request gives
    (`ObservationReads._read_dated_parts`). At most 16 such requests are in flight in the
    process, and a read that finds too few free goes as one request. `observation_facets_batch_many`
    is one request whatever it names.

    Facet reads take `domains`, sent as `filter.domains`: the mixer then returns only facets whose
    provenance URL hostname ends with one of them. Presence reads select no facet, and the mixer
    ignores the filter there.

    A request to a `*.run.app` host includes a Cloud Run ID token (`dfo_data_tools.platform.cloud_run_auth`).

    The client builds one `GraphTransport` and three read parts over it, which share its cache
    lock: `NodeArcReads` for outgoing arcs, `ArcWalks` for paged walks and `ObservationReads`
    for `/v2/observation`. Each public read delegates to one of them with the same signature;
    `resolve_by_arc` and `enum_members` are its own.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        un_system: bool = False,
        interactive_reads: bool = False,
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
            interactive_reads=interactive_reads,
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
        """See `GraphTransport.close`."""
        return self._transport.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # Adapters use these methods for custom reads through the shared transport and retry logic.

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        """See `GraphTransport.post`."""
        return self._transport.post(path=path, payload=payload, deadline=deadline)

    def post_capped_bytes(
        self, path: str, payload: dict, *, max_bytes: int | None, deadline: float | None = None
    ) -> dict:
        """See `GraphTransport.post_capped_bytes`."""
        return self._transport.post_capped_bytes(
            path=path, payload=payload, max_bytes=max_bytes, deadline=deadline
        )

    def node_label(self, dcid: str) -> str | None:
        """See `NodeArcReads.node_label`."""
        return self._nodes.node_label(dcid=dcid)

    def node_type(self, dcid: str) -> str | None:
        """See `NodeArcReads.node_type`."""
        return self._nodes.node_type(dcid=dcid)

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        """See `NodeArcReads.node_labels_batch`."""
        return self._nodes.node_labels_batch(dcids=dcids)

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """See `NodeArcReads.node_types_batch`."""
        return self._nodes.node_types_batch(dcids=dcids)

    def node_arcs(self, dcid: str) -> dict | None:
        """See `NodeArcReads.node_arcs`."""
        return self._nodes.node_arcs(dcid=dcid)

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        """See `NodeArcReads.node_arcs_batch`."""
        return self._nodes.node_arcs_batch(dcids=dcids, deadline=deadline)

    def exists(self, dcid: str) -> bool:
        """See `NodeArcReads.exists`."""
        return self._nodes.exists(dcid=dcid)

    def exists_batch(self, dcids: list[str]) -> set[str]:
        """See `NodeArcReads.exists_batch`."""
        return self._nodes.exists_batch(dcids=dcids)

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """See `NodeArcReads.node_arc_values`."""
        return self._nodes.node_arc_values(dcid=dcid, properties=properties)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """See `NodeArcReads.node_arcs_many`."""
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
        """See `NodeArcReads.node_arc_targets_many`."""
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
        """See `NodeArcReads.node_all_arc_targets_many`."""
        return self._nodes.node_all_arc_targets_many(
            dcids=dcids, max_bytes=max_bytes, deadline=deadline
        )

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """See `NodeArcReads.node_names_many`."""
        return self._nodes.node_names_many(dcids=dcids, deadline=deadline)

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Resolve all names in one `/v2/resolve` request using the caller's property expression.
        Return distinct candidate dcids in mixer order. Names with no candidates map to `[]`. A name
        with no letter or digit is not sent, because the graph answers 500 to a bare `*`.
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
        """See `ArcWalks.child_places_batch`."""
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
        """See `ArcWalks.node_subjects`."""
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
        """See `ArcWalks.node_arc_subjects`."""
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
        """See `ArcWalks.node_subjects_many`."""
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
        """See `ArcWalks.node_arc_subjects_many`."""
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
        """See `ArcWalks.node_in_arcs`."""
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
        """See `ArcWalks.node_closure`."""
        return self._walks.node_closure(
            dcid=dcid, property=property, max_bytes=max_bytes, deadline=deadline
        )

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """See `NodeArcReads.node_observation_properties_batch`."""
        return self._nodes.node_observation_properties_batch(dcids=dcids)

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        """See `ObservationReads.observation_facets`."""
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
        """See `ObservationReads.observation_facets_batch`."""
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
        """See `ObservationReads.observation_read_groups`."""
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
        """See `ObservationReads.observation_facets_batch_many`."""
        return self._observations.observation_facets_batch_many(
            stat_vars=stat_vars,
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
            max_bytes=max_bytes,
            domains=domains,
        )

    def blocked_observation_entities(self) -> frozenset[str]:
        """See `ObservationReads.blocked_observation_entities`."""
        return self._observations.blocked_observation_entities()

    def seed_blocked_observation_entities(self, entities: frozenset[str]) -> None:
        """See `ObservationReads.seed_blocked_observation_entities`."""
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
        """See `ObservationReads.variable_facets_batch`."""
        return self._observations.variable_facets_batch(
            stat_var=stat_var,
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
            domains=domains,
        )

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        """See `NodeArcReads.default_facet_policy`."""
        return self._nodes.default_facet_policy(stat_var=stat_var, axis=axis)

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        """See `NodeArcReads.default_facet_policies`."""
        return self._nodes.default_facet_policies(stat_vars=stat_vars, deadline=deadline)

    def un_observation_reader(self) -> None:
        """Always `None`. UN System Data Commons rows are read through
        `dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient`, which admits them."""
        return None

    def generation_stamp(self) -> GenerationStamp:
        """The stamp this client's caches key on, read from its generation provider without
        I/O."""
        return self._generation.stamp()

    def source_key(self) -> str:
        """See `GraphTransport.source_key`."""
        return self._transport.source_key()

    def un_availability(self) -> None:
        """Always `None`. The UN deployment's availability read sits on
        `dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient`."""
        return None

    def child_dcids(self, parent_dcid: str) -> list[str]:
        """See `ArcWalks.child_dcids`."""
        return self._walks.child_dcids(parent_dcid=parent_dcid)

    def enum_members(self, property_dcid: str) -> list[str]:
        """Return enum instances from `->rangeIncludes` classes and their `<-typeOf` members. Return
        `[]` when the property has no range classes or the graph confirms no members.
        """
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
        """See `ArcWalks.currency_units`."""
        return self._walks.currency_units(deadline=deadline)

    def entities_with_data(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        max_bytes: int | None = None,
    ) -> list[str]:
        """See `ObservationReads.entities_with_data`."""
        return self._observations.entities_with_data(
            variable_dcids=variable_dcids, entity_dcids=entity_dcids, max_bytes=max_bytes
        )

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """See `ObservationReads.entities_with_data_by_variable`."""
        return self._observations.entities_with_data_by_variable(
            variable_dcids=variable_dcids, entity_dcids=entity_dcids, deadline=deadline
        )

    def stats(self) -> Mapping[str, int]:
        """Return cumulative process-lifetime hits/misses and current cache entry counts."""
        flight = self._nodes.flight_stats()
        with self._cache_lock:
            return {
                **self._nodes.cache_stats(),
                **self._observations.cache_stats(),
                **flight,
                **self._walks.cache_stats(),
            }

    def clear(self) -> None:
        """Clear all cached values and observation-properties in-flight bookkeeping."""
        self._nodes.clear_flight()
        with self._cache_lock:
            self._nodes.clear_caches()
            self._observations.clear_caches()
            self._walks.clear_caches()
