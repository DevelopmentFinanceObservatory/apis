from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from typing import Final

import cachetools

from dfo_data_tools.datacommons.graph.errors import (
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    ReadErrorFactory,
)
from dfo_data_tools.datacommons.graph.presence import note_presence, presence_is_checked
from dfo_data_tools.datacommons.graph.read_tally import note_probe, note_unread
from dfo_data_tools.datacommons.graph.reads.caches import CacheCounters, stamped_cache
from dfo_data_tools.datacommons.graph.transport import (
    DEADLINE_EXCEEDED_DETAIL,
    NODE_PATH,
    FrontDoorRefused,
    GraphTransport,
)
from dfo_data_tools.datacommons.graph.wire.arc_spec import arc_spec
from dfo_data_tools.datacommons.graph.wire.arcs import (
    dedup_wire_arcs,
    label_or_self_name,
    merge_node_arcs_page,
    parse_arc_targets,
    parse_arcs,
    pick_arc_values,
    pick_types,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    DEFAULT_FACET_ARCS,
    FacetDefaultPolicy,
    declared_facet_policies,
    declared_facet_policy,
)
from dfo_data_tools.datacommons.graph.wire.records import ArcTarget
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache, WaitTimeout
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

logger = logging.getLogger(__name__)

_TYPE_OF_ALONE: Final = ("typeOf",)

_OBS_PROPERTIES_FOLLOWER_TIMEOUT_DETAIL = (
    "node_observation_properties_batch: declared-role refresh deadline elapsed waiting "
    "on the shared read"
)


_NAME_PROPERTIES: Final[tuple[str, str]] = ("name", "alternateName")


# Paging limits raise on exhaustion, so a read is never silently partial.
NODE_ARCS_MANY_MAX_PAGES = 200


_OBSERVATION_PROPERTIES_FLIGHT_WORKERS: Final[int] = 32

_OBSERVATION_PROPERTIES_FLIGHTS: Final = ThreadPoolExecutor(
    max_workers=_OBSERVATION_PROPERTIES_FLIGHT_WORKERS, thread_name_prefix="obs-properties"
)
"""Runs every client's shared observation-property reads. No caller of them may run on it."""


_PROBE_WORKERS: Final[int] = 16
"""One process-wide pool bounds the probe threads however many reads confirm empties at once."""


_PROBES: Final = ThreadPoolExecutor(max_workers=_PROBE_WORKERS, thread_name_prefix="graph-probe")
"""A probe submits nothing to this pool, so its workers cannot wait on each other."""


declared_role_refresh_deadline_var: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "dc_graph_declared_role_refresh_deadline", default=None
)


@contextlib.contextmanager
def declared_role_refresh_deadline(deadline: float | None):
    """Bound how long `node_observation_properties_batch` waits, by a monotonic deadline.

    Expiry raises `TimeoutError` in this caller only; the shared read runs on and publishes.
    """
    token = declared_role_refresh_deadline_var.set(deadline)
    try:
        yield
    finally:
        declared_role_refresh_deadline_var.reset(token)


class _ChunkDeadlineExpired(Exception):
    """A chunk's semaphore wait reached its deadline. Callers convert it."""


class NodeArcReads:
    """Outgoing arcs of named nodes, by two strategies: halving chunks on a continuation, or
    following it and confirming empty answers. `cache_lock` is the client's one cache lock.
    """

    def __init__(
        self,
        *,
        transport: GraphTransport,
        generation: GenerationProvider,
        timer: Callable[[], float],
        cache_lock: threading.Lock,
        read_error_cls: ReadErrorFactory,
        deadline_error_cls: ReadErrorFactory,
        node_arc_chunk_size: int,
        type_arc_chunk_size: int,
        node_arc_call_concurrency: int,
        node_arc_total_concurrency: int,
        node_arc_many_total_concurrency: int,
        single_arc_batch_chunk_size: int,
        node_arc_batch_chunk_size: int,
        label_cache_size: int,
        type_cache_size: int,
        arcs_cache_size: int,
        obs_properties_cache_size: int,
        observation_properties_flight_timeout_s: float,
    ) -> None:
        self._transport = transport
        self._generation = generation
        self._cache_lock = cache_lock
        self._read_error_cls = read_error_cls
        self._deadline_error_cls = deadline_error_cls
        self._node_arc_chunk_size = node_arc_chunk_size
        self._type_arc_chunk_size = type_arc_chunk_size
        self._node_arc_call_concurrency = node_arc_call_concurrency
        self._single_arc_batch_chunk_size = single_arc_batch_chunk_size
        self._node_arc_batch_chunk_size = node_arc_batch_chunk_size
        self._node_arc_semaphore = threading.BoundedSemaphore(node_arc_total_concurrency)
        self._node_arc_many_semaphore = threading.BoundedSemaphore(node_arc_many_total_concurrency)
        self._label_cache: cachetools.TLRUCache[tuple[str, str], str | None] | None = stamped_cache(
            label_cache_size, timer
        )
        self._label_counters = CacheCounters()
        self._arc_targets_cache: (
            cachetools.TLRUCache[tuple[str, str, tuple[str, ...]], dict[str, tuple[ArcTarget, ...]]]
            | None
        ) = stamped_cache(label_cache_size, timer)
        self._arc_targets_counters = CacheCounters()
        self._type_cache: cachetools.TLRUCache[tuple[str, str], tuple[str, ...] | None] | None = (
            stamped_cache(type_cache_size, timer)
        )
        self._type_counters = CacheCounters()
        self._arcs_cache: cachetools.TLRUCache[tuple[str, str], dict | None] | None = stamped_cache(
            arcs_cache_size, timer
        )
        self._arcs_counters = CacheCounters()
        # Keep single-flight coalescing active at cache size 0 with a one-entry store.
        self._observation_properties_flight: SingleFlightCache[str, tuple[str, ...]] = (
            SingleFlightCache(
                maxsize=max(obs_properties_cache_size, 1),
                flight_timeout_s=observation_properties_flight_timeout_s,
                executor=_OBSERVATION_PROPERTIES_FLIGHTS,
                generation=generation,
                clock=timer,
                timeout_message=_OBS_PROPERTIES_FOLLOWER_TIMEOUT_DETAIL,
            )
        )

    def node_label(self, dcid: str) -> str | None:
        """The node's `label_or_self_name`, `None` when absent, unnamed or left out by the graph."""
        return self.node_labels_batch([dcid]).get(dcid)

    def node_type(self, dcid: str) -> str | None:
        types = self.node_types_batch([dcid]).get(dcid)
        return types[0] if types else None

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        """Each node's `label_or_self_name`, omitting those without one.

        A dcid the graph leaves out twice is logged and omitted, uncached, or raises the read error
        inside `presence_checked()`.
        """
        return self._single_arc_batch(
            dcids,
            arc_name="name",
            field="value",
            cache=self._label_cache,
            counters=self._label_counters,
            pick=label_or_self_name,
        )

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """Every `->typeOf` dcid of each node, omitting untyped ones. Omissions are treated as in
        `node_labels_batch`.
        """
        return self._single_arc_batch(
            dcids,
            arc_name="typeOf",
            field="dcid",
            cache=self._type_cache,
            counters=self._type_counters,
            pick=pick_types,
        )

    def _single_arc_batch[T](
        self,
        dcids: list[str],
        *,
        arc_name: str,
        field: str,
        cache: cachetools.TLRUCache | None,
        counters: CacheCounters,
        pick: Callable[[list[str], str], T | None],
    ) -> dict[str, T]:
        """Fetch uncached dcids' `arc_name` arc in chunks, merged with hits in input order.

        An empty entry is an absent node and caches as `None`.
        """
        if not dcids:
            return {}
        stamp = self._generation.stamp()
        unique_dcids = list(dict.fromkeys(dcids))
        hits: dict[str, T | None] = {}
        if cache is not None:
            with self._cache_lock:
                misses = []
                for dcid in unique_dcids:
                    cache_key = (stamp.key, dcid)
                    if cache_key in cache:
                        counters.hits += 1
                        hits[dcid] = cache[cache_key]
                    else:
                        counters.misses += 1
                        misses.append(dcid)
        else:
            misses = unique_dcids
            counters.misses += len(misses)

        arc_property = arc_spec([arc_name])

        def read(part: list[str]) -> dict:
            return self._fetch_arc_chunks(
                part,
                property_arc=arc_property,
                chunk_size=self._single_arc_batch_chunk_size,
                semaphore=None,
            )

        data = read(misses) if misses else {}
        left_out = [dcid for dcid in misses if dcid not in data]
        if left_out:
            data = {**data, **read(left_out)}
        fetched = {
            dcid: pick_arc_values(data[dcid], arc_name=arc_name, field=field, pick=pick, dcid=dcid)
            for dcid in misses
            if dcid in data
        }
        if cache is not None:
            with self._cache_lock:
                for dcid, picked in fetched.items():
                    cache[(stamp.key, dcid)] = picked
        omitted = [dcid for dcid in left_out if dcid not in data]
        if omitted:
            logger.warning(
                "graph /v2/node left out %d requested dcid(s) reading %s, and again on the "
                "retry: %s",
                len(omitted),
                arc_property,
                omitted[:10],
            )
            if presence_is_checked():
                error = GraphOmittedDcidsError(
                    f"graph omitted {omitted!r} from /v2/node data reading {arc_property} even "
                    "after a re-request scoped to just those dcids",
                    dcids=omitted,
                )
                raise self._read_error_cls(str(error)) from error
        known = {**fetched, **hits}
        return {dcid: value for dcid in unique_dcids if (value := known.get(dcid)) is not None}

    def _fetch_single_arc_chunk(
        self,
        dcids: list[str],
        *,
        property_arc: str,
        semaphore: threading.BoundedSemaphore | None,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict:
        """Read one `/v2/node` page, halving the chunk on a continuation or a front-door refusal.

        This mixer repeats continuation tokens for this request shape, so the response is discarded.
        A continuation for one dcid is followed only when `max_bytes` caps the read, else it raises.
        The `semaphore` is released before the recursive retries.
        """
        body, read = self._post_node_in_slot(
            {"nodes": dcids, "property": property_arc},
            semaphore=semaphore,
            deadline=deadline,
            max_bytes=max_bytes,
        )
        if body is None:
            return self._transport.read_refused_halves(
                dcids,
                lambda part: self._fetch_single_arc_chunk(
                    list(part),
                    property_arc=property_arc,
                    semaphore=semaphore,
                    deadline=deadline,
                    max_bytes=max_bytes,
                ),
            )
        data = self._checked_node_page(body, dcids)
        if body.get("nextToken") is None:
            return data
        if len(dcids) == 1:
            if max_bytes is None:
                raise self._read_error_cls(
                    f"graph /v2/node reported a continuation reading {property_arc} for "
                    f"{dcids[0]!r} alone; refusing to return a short mapping"
                )
            return self._page_single_arc(
                dcids[0],
                property_arc=property_arc,
                first=body,
                first_bytes=read,
                semaphore=semaphore,
                deadline=deadline,
                max_bytes=max_bytes,
            )
        mid = len(dcids) // 2
        left = self._fetch_single_arc_chunk(
            dcids[:mid],
            property_arc=property_arc,
            semaphore=semaphore,
            deadline=deadline,
            max_bytes=max_bytes,
        )
        right = self._fetch_single_arc_chunk(
            dcids[mid:],
            property_arc=property_arc,
            semaphore=semaphore,
            deadline=deadline,
            max_bytes=max_bytes,
        )
        return {**left, **right}

    def _checked_node_page(self, body: dict, dcids: Sequence[str]) -> dict:
        """The `data` mapping of a `/v2/node` arc page. A malformed page raises the read error."""
        if not isinstance(body, dict):
            raise self._read_error_cls("graph /v2/node returned a malformed response body")
        data = body.get("data", {})
        if not isinstance(data, dict):
            raise self._read_error_cls("graph /v2/node returned a malformed data mapping")
        for dcid in dcids:
            if dcid not in data:
                continue
            node_data = data[dcid]
            if not isinstance(node_data, dict):
                raise self._read_error_cls(
                    f"graph /v2/node returned malformed node data for {dcid!r}"
                )
            arcs = node_data.get("arcs", {})
            if not isinstance(arcs, dict) or not all(
                isinstance(arc, dict) and isinstance(arc.get("nodes", []), list)
                for arc in arcs.values()
            ):
                raise self._read_error_cls(f"graph /v2/node returned malformed arcs for {dcid!r}")
        return data

    def _post_node_in_slot(
        self,
        payload: dict,
        *,
        semaphore: threading.BoundedSemaphore | None,
        deadline: float | None,
        max_bytes: int | None,
        already_read: int = 0,
    ) -> tuple[dict | None, int]:
        count = len(payload["nodes"])
        detail = (
            f"deadline elapsed before {count} dcid(s) reached the front of "
            "the node-arc semaphore queue"
        )
        acquired = False
        if semaphore is not None:
            wait_deadline = bounded_deadline(deadline)
            timeout = None if wait_deadline is None else max(0.0, wait_deadline - time.monotonic())
            acquired = semaphore.acquire(timeout=timeout)
            if not acquired:
                if deadline is not None and time.monotonic() >= deadline:
                    raise _ChunkDeadlineExpired(detail)
                raise self._deadline_error_cls(f"{DEADLINE_EXCEEDED_DETAIL}: {detail}")
        try:
            if deadline is not None and time.monotonic() >= deadline:
                raise _ChunkDeadlineExpired(detail)
            return self._transport.post_node_counted(
                payload, deadline=deadline, max_bytes=max_bytes, already_read=already_read
            )
        finally:
            if semaphore is not None and acquired:
                semaphore.release()

    def _page_single_arc(
        self,
        dcid: str,
        *,
        property_arc: str,
        first: dict,
        first_bytes: int,
        semaphore: threading.BoundedSemaphore | None,
        deadline: float | None,
        max_bytes: int,
    ) -> dict:
        """Follow the continuation of `first` and merge the pages, which share one `max_bytes` cap."""
        merged: dict[str, dict] = {}
        body = first
        read = first_bytes
        token: str | None = None
        pages = 1
        while True:
            data = self._checked_node_page(body, [dcid])
            merge_node_arcs_page(merged, {dcid: data[dcid]} if dcid in data else {})
            next_token = body.get("nextToken")
            if next_token is None:
                return merged
            if next_token == token:
                detail = f"graph /v2/node repeated the continuation token reading {property_arc}"
            elif pages >= NODE_ARCS_MANY_MAX_PAGES:
                detail = (
                    f"graph /v2/node still reported a continuation after "
                    f"{NODE_ARCS_MANY_MAX_PAGES} pages reading {property_arc}"
                )
            else:
                detail = None
            if detail is not None:
                stuck = GraphNotAdvancingError(
                    f"{detail} for {dcid!r}", dcid=dcid, property=property_arc
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            page, page_bytes = self._post_node_in_slot(
                {"nodes": [dcid], "property": property_arc, "nextToken": token},
                semaphore=semaphore,
                deadline=deadline,
                max_bytes=max_bytes,
                already_read=read,
            )
            if page is None:
                raise self._read_error_cls(
                    f"graph front door refused a /v2/node page reading {property_arc} for {dcid!r}",
                    upstream_status=403,
                ) from FrontDoorRefused(NODE_PATH)
            read += page_bytes
            pages += 1
            body = page

    def _fetch_arc_chunks(
        self,
        dcids: list[str],
        *,
        property_arc: str,
        chunk_size: int,
        semaphore: threading.BoundedSemaphore | None,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict:
        """Fetch `property_arc` in chunks. A failure cancels pending chunks."""
        chunks = list(_chunked(dcids, chunk_size))
        if len(chunks) <= 1:
            return self._fetch_single_arc_chunk(
                dcids,
                property_arc=property_arc,
                semaphore=semaphore,
                deadline=deadline,
                max_bytes=max_bytes,
            )

        def _read_chunk(chunk: list[str]) -> dict:
            return self._fetch_single_arc_chunk(
                chunk,
                property_arc=property_arc,
                semaphore=semaphore,
                deadline=deadline,
                max_bytes=max_bytes,
            )

        merged: dict = {}
        with ThreadPoolExecutor(
            max_workers=min(len(chunks), self._node_arc_call_concurrency)
        ) as pool:
            futures = [submit_with_context(pool, _read_chunk, chunk) for chunk in chunks]
            try:
                for future in as_completed(futures):
                    merged.update(future.result())
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        return merged

    def node_arcs(self, dcid: str) -> dict | None:
        return self.node_arcs_batch([dcid]).get(dcid)

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        """Each dcid's `->*` arcs, `None` for a node confirmed empty when read alone.

        An empty answer from a group retry is returned uncached, because a `->*` batch can empty an
        entry depending on which other dcids share it. Omitted dcids are not cached.
        """
        if not dcids:
            return {}
        stamp = self._generation.stamp()
        unique_dcids = list(dict.fromkeys(dcids))
        result: dict[str, dict | None] = {}
        misses: list[str] = []
        if self._arcs_cache is not None:
            with self._cache_lock:
                for dcid in unique_dcids:
                    cache_key = (stamp.key, dcid)
                    if cache_key in self._arcs_cache:
                        self._arcs_counters.hits += 1
                        result[dcid] = self._arcs_cache[cache_key]
                    else:
                        self._arcs_counters.misses += 1
                        misses.append(dcid)
        else:
            misses = unique_dcids
            self._arcs_counters.misses += len(misses)

        if not misses:
            return result

        data = self._post_node_arcs_batch(misses, deadline=deadline)
        suspects: list[str] = []
        single_batch = len(misses) == 1
        for dcid in misses:
            present = data.get(dcid) is not None
            arcs = dedup_wire_arcs(data[dcid].get("arcs", {})) if present else {}
            if not arcs and not (present and single_batch):
                suspects.append(dcid)
                continue
            result[dcid] = arcs or None
            self._remember_arcs(stamp, dcid, result[dcid])

        if suspects:
            retry_data = self._post_node_arcs_batch(suspects, deadline=deadline)
            unanswered = [dcid for dcid in suspects if dcid not in retry_data]
            if unanswered:
                omitted = GraphOmittedDcidsError(
                    f"graph /v2/node omitted {unanswered!r} from both the initial batch "
                    "and a single-dcid retry",
                    dcids=unanswered,
                )
                raise self._read_error_cls(str(omitted)) from omitted
            read_alone = len(suspects) == 1
            for dcid in suspects:
                arcs = (
                    dedup_wire_arcs(retry_data[dcid].get("arcs", {}))
                    if retry_data[dcid] is not None
                    else {}
                )
                result[dcid] = arcs or None
                # A group retry can empty suspects too, so only a dcid read alone is trusted empty.
                if arcs or read_alone:
                    self._remember_arcs(stamp, dcid, result[dcid])

        return result

    def _remember_arcs(self, stamp: GenerationStamp, dcid: str, arcs: dict | None) -> None:
        if self._arcs_cache is not None:
            with self._cache_lock:
                self._arcs_cache[(stamp.key, dcid)] = arcs

    def _post_node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None, max_bytes: int | None = None
    ) -> dict:
        try:
            return self._fetch_arc_chunks(
                dcids,
                property_arc="->*",
                chunk_size=self._node_arc_batch_chunk_size,
                semaphore=self._node_arc_semaphore,
                deadline=deadline,
                max_bytes=max_bytes,
            )
        except _ChunkDeadlineExpired as exc:
            raise self._deadline_error_cls(f"{DEADLINE_EXCEEDED_DETAIL}: {exc}") from exc

    def exists(self, dcid: str) -> bool:
        return self.node_arcs(dcid) is not None

    def exists_batch(self, dcids: list[str]) -> set[str]:
        """Dcids with arc evidence. An unlabelled node is probed with `->*` before counting as
        absent.
        """
        unique_dcids = list(dict.fromkeys(dcids))
        if not unique_dcids:
            return set()
        known = set(self.node_labels_batch(unique_dcids))
        for dcid in unique_dcids:
            if dcid not in known and self.node_arcs(dcid) is not None:
                known.add(dcid)
        return known

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """Read the requested properties of one node, uncached, with `()` for an absent arc."""
        if not properties:
            return {}
        body = self._transport.post(NODE_PATH, {"nodes": [dcid], "property": arc_spec(properties)})
        node_data = body.get("data", {}).get(dcid) or {}
        arcs = node_data.get("arcs", {})
        return parse_arcs(arcs, properties)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Every requested dcid's `properties`, `None` for a node the graph does not have. Uncached.

        The mixer caps rows globally and paginates. An empty answer from a batch is read again alone
        (a probe). `individual_probe_budget` `None` probes all; a positive one retries the empties
        as a group, then probes up to the budget; `0` sends neither, and those `None` answers are
        unconfirmed (`note_unread`). A missing retry or probe entry raises the read error. An entry
        without `dcid` or `value` is `UNRESOLVED_NODE`, distinct from an absent arc.
        """
        if not dcids:
            return {}
        return self._node_arcs_many_batch(
            dcids,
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
        """Each dcid's `properties` with their targets' names and types, `None` when it has none.

        `individual_probe_budget` is as in `node_arcs_many`; only `None` confirms every empty
        answer. Empty answers are never cached, since a batch can empty an entry. A caller whose
        reads no other caller repeats passes `cached=False`.
        """
        if not dcids:
            return {}
        cache = self._arc_targets_cache if cached else None
        stamp = self._generation.stamp()
        wanted = tuple(sorted(properties))
        result: dict[str, dict[str, tuple[ArcTarget, ...]] | None] = {}
        misses: list[str] = []
        with self._cache_lock:
            for dcid in dict.fromkeys(dcids):
                key = (stamp.key, dcid, wanted)
                if cache is not None and key in cache:
                    self._arc_targets_counters.hits += 1
                    result[dcid] = cache[key]
                else:
                    if cache is not None:
                        self._arc_targets_counters.misses += 1
                    misses.append(dcid)
        if not misses:
            return result
        read = self._confirmed_node_arcs(
            misses,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
            max_bytes=max_bytes,
        )
        for dcid in misses:
            arcs = read[dcid]
            targets = parse_arc_targets(arcs, properties) if arcs else None
            result[dcid] = targets
            if targets is not None and cache is not None:
                with self._cache_lock:
                    cache[(stamp.key, dcid, wanted)] = targets
        return {dcid: result[dcid] for dcid in dict.fromkeys(dcids)}

    def node_all_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Every outgoing property of each dcid with its targets, `None` for a node with no arc.

        Each empty answer is confirmed alone. Properties that `dfo_visible` hides are left out.
        """
        if not dcids:
            return {}
        unique = list(dict.fromkeys(dcids))

        def read_part(part: Sequence[str]) -> dict:
            return self._post_node_arcs_batch(list(part), deadline=deadline, max_bytes=max_bytes)

        read = self._confirmed_arcs(
            unique,
            read_all=read_part,
            read_again=read_part,
            individual_probe_budget=None,
            deadline=deadline,
        )
        result: dict[str, dict[str, tuple[ArcTarget, ...]] | None] = {}
        for dcid in unique:
            arcs = read[dcid]
            targets = parse_arc_targets(arcs, sorted(arcs), mark_unresolved=True) if arcs else {}
            result[dcid] = {prop: values for prop, values in targets.items() if values} or None
        return result

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """`name` then `alternateName` values of each node, `()` when it has neither."""
        if not dcids:
            return {}
        arcs = self.node_arcs_many(dcids, properties=_NAME_PROPERTIES, deadline=deadline)
        return {
            dcid: tuple(
                dict.fromkeys(
                    value
                    for prop in _NAME_PROPERTIES
                    for value in (arcs.get(dcid) or {}).get(prop, ())
                    if value != UNRESOLVED_NODE
                )
            )
            for dcid in dict.fromkeys(dcids)
        }

    def _node_arcs_many_batch(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None,
        deadline: float | None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        confirmed = self._confirmed_node_arcs(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )
        return {
            dcid: parse_arcs(arcs, properties, mark_unresolved=True) if arcs else None
            for dcid, arcs in confirmed.items()
        }

    def _confirmed_node_arcs(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None,
        deadline: float | None,
        max_bytes: int | None = None,
    ) -> dict[str, dict | None]:
        return self._confirmed_arcs(
            dcids,
            read_all=lambda part: self._post_node_arcs_chunked(
                part, properties=properties, deadline=deadline, max_bytes=max_bytes
            ),
            read_again=lambda part: self._post_node_arcs(
                part, properties=properties, deadline=deadline, max_bytes=max_bytes
            ),
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )

    def _confirmed_arcs(
        self,
        dcids: Sequence[str],
        *,
        read_all: Callable[[Sequence[str]], dict],
        read_again: Callable[[Sequence[str]], dict],
        individual_probe_budget: int | None,
        deadline: float | None,
    ) -> dict[str, dict | None]:
        """Each dcid's wire `arcs`, `None` for none.

        Only an empty answer for a dcid read alone is kept as a confirmed `None`. Unconfirmed ones
        are recorded as unread. A dcid that a retry or probe omits raises the read error.
        """
        data = read_all(dcids)
        if individual_probe_budget == 0:
            answered = {dcid: (data.get(dcid) or {}).get("arcs") or None for dcid in dcids}
            # Only a single dcid's empty answer is confirmed. An omitted dcid never is.
            note_unread(
                dcid
                for dcid, arcs in answered.items()
                if arcs is None and not (len(dcids) == 1 and dcid in data)
            )
            return answered
        result: dict[str, dict | None] = {}
        suspects: list[str] = []
        single_dcid = len(dcids) == 1
        for dcid in dcids:
            present = dcid in data
            arcs = (data.get(dcid) or {}).get("arcs", {})
            if not arcs:
                if present and single_dcid:
                    result[dcid] = None
                    continue
                suspects.append(dcid)
                continue
            result[dcid] = arcs
        if not suspects:
            return result

        if individual_probe_budget is None:
            # Every empty is read alone, so a group retry would decide nothing.
            self._probe_alone(suspects, read_again=read_again, result=result, deadline=deadline)
            return result

        if len(suspects) == 1:
            note_probe()
        retry_data = read_again(suspects)
        still_missing = [dcid for dcid in suspects if dcid not in retry_data]
        if still_missing:
            omitted = GraphOmittedDcidsError(
                f"graph omitted {still_missing!r} from /v2/node data even after a "
                "re-request scoped to just those dcids",
                dcids=still_missing,
            )
            raise self._read_error_cls(str(omitted)) from omitted
        still_empty: list[str] = []
        for dcid in suspects:
            retry_arcs = (retry_data.get(dcid) or {}).get("arcs", {})
            if retry_arcs:
                result[dcid] = retry_arcs
            elif len(suspects) == 1:
                result[dcid] = None
            else:
                still_empty.append(dcid)

        to_probe = still_empty[:individual_probe_budget]
        unprobed = still_empty[individual_probe_budget:]
        self._probe_alone(to_probe, read_again=read_again, result=result, deadline=deadline)
        for dcid in unprobed:
            result[dcid] = None
        note_unread(unprobed)
        if unprobed:
            logger.info(
                "node_arcs_many: %d dcid(s) left unprobed beyond individual_probe_budget=%d",
                len(unprobed),
                individual_probe_budget,
            )
        return result

    def _probe_alone(
        self,
        dcids: Sequence[str],
        *,
        read_again: Callable[[Sequence[str]], dict],
        result: dict[str, dict | None],
        deadline: float | None,
    ) -> None:
        """Read each of `dcids` alone on the probe pool, into `result`.

        The first failure, or the deadline passing while probes queue or run, cancels those not yet
        sent and raises.
        """

        def probe(dcid: str) -> dict | None:
            note_probe()
            probe_data = read_again([dcid])
            if dcid not in probe_data:
                omitted = GraphOmittedDcidsError(
                    f"graph omitted {dcid!r} from /v2/node data even after an "
                    "individual re-request scoped to just that dcid",
                    dcids=[dcid],
                )
                raise self._read_error_cls(str(omitted)) from omitted
            arcs = (probe_data.get(dcid) or {}).get("arcs", {}) or None
            if arcs is None:
                note_presence([dcid], held=False)
            return arcs

        if len(dcids) <= 1:
            for dcid in dcids:
                result[dcid] = probe(dcid)
            return
        deadline = bounded_deadline(deadline)
        found: dict[str, dict | None] = {}
        futures = {submit_with_context(_PROBES, probe, dcid): dcid for dcid in dcids}
        try:
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            completed = as_completed(futures, timeout=timeout)
            while True:
                try:
                    future = next(completed)
                except StopIteration:
                    break
                except TimeoutError as exc:
                    raise self._deadline_error_cls(DEADLINE_EXCEEDED_DETAIL) from exc
                found[futures[future]] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        for dcid in dcids:
            result[dcid] = found[dcid]

    def _post_node_arcs_chunked(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None,
        max_bytes: int | None = None,
    ) -> dict:
        # `max_bytes` caps each response, so a capped read keeps the smaller chunk.
        types_alone = tuple(properties) == _TYPE_OF_ALONE and max_bytes is None
        chunk_size = self._type_arc_chunk_size if types_alone else self._node_arc_chunk_size
        chunks = list(_chunked(dcids, chunk_size))
        if len(chunks) <= 1:
            return self._post_node_arcs(
                dcids,
                properties=properties,
                deadline=deadline,
                max_bytes=max_bytes,
                halve_continued=types_alone,
            )

        def _read_chunk(chunk: Sequence[str]) -> dict:
            return self._post_node_arcs(
                chunk,
                properties=properties,
                deadline=deadline,
                max_bytes=max_bytes,
                halve_continued=types_alone,
            )

        merged: dict = {}
        with ThreadPoolExecutor(
            max_workers=min(len(chunks), self._node_arc_call_concurrency)
        ) as pool:
            futures = [submit_with_context(pool, _read_chunk, chunk) for chunk in chunks]
            try:
                for future in as_completed(futures):
                    merged.update(future.result())
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        return merged

    def _post_node_arcs(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
        max_bytes: int | None = None,
        halve_continued: bool = False,
    ) -> dict:
        """Page the arcs of `dcids` until exhaustion.

        Under `halve_continued` a continuation for a large batch discards the reply and reads two
        halves, because the mixer can repeat its token for a page of types alone. Presence is noted
        only once every page is read.
        """
        merged: dict[str, dict] = {}
        token: str | None = None
        for _ in range(NODE_ARCS_MANY_MAX_PAGES):
            payload: dict = {"nodes": list(dcids), "property": arc_spec(properties)}
            if token is not None:
                payload["nextToken"] = token
            self._acquire_node_arc_slot(deadline)
            try:
                body = self._transport.post_node(payload, deadline=deadline, max_bytes=max_bytes)
            finally:
                self._node_arc_many_semaphore.release()
            if body is None:
                return self._transport.read_refused_halves(
                    dcids,
                    lambda part: self._post_node_arcs(
                        part,
                        properties=properties,
                        deadline=deadline,
                        max_bytes=max_bytes,
                        halve_continued=halve_continued,
                    ),
                )
            page = self._checked_node_page(body, dcids)
            next_token = body.get("nextToken")
            if (
                halve_continued
                and next_token is not None
                and len(dcids) > self._node_arc_chunk_size
            ):
                middle = len(dcids) // 2
                halves = [
                    self._post_node_arcs(
                        part, properties=properties, deadline=deadline, halve_continued=True
                    )
                    for part in (dcids[:middle], dcids[middle:])
                ]
                return halves[0] | halves[1]
            merge_node_arcs_page(merged, page)
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging arcs for {list(dcids)!r} "
                    "instead of making progress",
                    dcid=", ".join(dcids),
                    property=payload["property"],
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if token is None:
                note_presence((d for d, node in merged.items() if node.get("arcs")), held=True)
                return merged
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {NODE_ARCS_MANY_MAX_PAGES} pages "
            f"reading arcs for {list(dcids)!r}",
            dcid=", ".join(dcids),
            property=arc_spec(properties),
        )
        raise self._read_error_cls(str(capped)) from capped

    def _acquire_node_arc_slot(self, deadline: float | None) -> None:
        deadline = bounded_deadline(deadline)
        if deadline is None:
            self._node_arc_many_semaphore.acquire()
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self._node_arc_many_semaphore.acquire(timeout=remaining):
            raise self._deadline_error_cls(DEADLINE_EXCEEDED_DETAIL)

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """Each node's `->observationProperties`, `()` when absent.

        Requests of one generation coalesce into a shared flight with a separate deadline, whoever
        started it. A caller stops waiting at its refresh or request deadline while the flight runs
        on and publishes. Its errors reach every waiter.

        Raises:
            TimeoutError: the refresh deadline or the flight deadline passed.
        """
        if not dcids:
            return {}
        refresh_deadline = declared_role_refresh_deadline_var.get()
        try:
            return self._observation_properties_flight.get_or_fetch_many(
                dcids, self._fetch_observation_properties_many, deadline=refresh_deadline
            )
        except WaitTimeout as exc:
            if refresh_deadline is not None and time.monotonic() >= refresh_deadline:
                raise
            raise self._deadline_error_cls(
                f"{DEADLINE_EXCEEDED_DETAIL}: waiting on the shared observation-property read"
            ) from exc

    def _fetch_observation_properties_many(
        self, dcids: list[str], deadline: float
    ) -> dict[str, tuple[str, ...]]:
        data = self._fetch_observation_property_chunks(dcids, deadline=deadline)
        absent = [dcid for dcid in dcids if dcid not in data]
        if absent:
            retry_data = self._fetch_observation_property_chunks(absent, deadline=deadline)
            unanswered = [dcid for dcid in absent if dcid not in retry_data]
            if unanswered:
                omitted = GraphOmittedDcidsError(
                    f"graph omitted {unanswered!r} from both the initial batch and "
                    "a single-dcid retry",
                    dcids=unanswered,
                )
                raise self._read_error_cls(str(omitted)) from omitted
            data = {**data, **retry_data}
        result: dict[str, tuple[str, ...]] = {}
        for dcid in dcids:
            node_data = data.get(dcid)
            arcs = node_data.get("arcs", {}) if node_data is not None else {}
            prop_nodes = dedup_wire_arcs(arcs).get("observationProperties", {}).get("nodes", [])
            result[dcid] = tuple(n["dcid"] for n in prop_nodes if n.get("dcid"))
        return result

    def _fetch_observation_property_chunks(self, dcids: list[str], *, deadline: float) -> dict:
        chunks = list(_chunked(dcids, self._node_arc_batch_chunk_size))
        if not chunks:
            return {}

        def _expired() -> bool:
            return time.monotonic() >= deadline

        def _read_chunk(chunk: list[str]) -> dict:
            return self._fetch_single_arc_chunk(
                chunk,
                property_arc=arc_spec(["observationProperties"]),
                semaphore=self._node_arc_semaphore,
                deadline=deadline,
            )

        if len(chunks) == 1:
            if _expired():
                raise TimeoutError(
                    "node_observation_properties_batch: the shared read's deadline "
                    "elapsed before its one chunk could be read"
                )
            try:
                return _read_chunk(dcids)
            except _ChunkDeadlineExpired as exc:
                raise TimeoutError(
                    "node_observation_properties_batch: the shared read's deadline "
                    "elapsed while its one chunk queued for the node-arc semaphore"
                ) from exc

        max_workers = min(len(chunks), self._node_arc_call_concurrency)
        merged: dict = {}
        chunk_iter = iter(chunks)
        budget_exhausted = False
        in_flight: dict[Future, list[str]] = {}
        pool = ThreadPoolExecutor(max_workers=max_workers)

        def _submit_more() -> None:
            nonlocal budget_exhausted
            while len(in_flight) < max_workers:
                if _expired():
                    budget_exhausted = True
                    return
                chunk = next(chunk_iter, None)
                if chunk is None:
                    return
                in_flight[submit_with_context(pool, _read_chunk, chunk)] = chunk

        try:
            _submit_more()
            while in_flight and not budget_exhausted:
                remaining = max(0.0, deadline - time.monotonic())
                done, _pending = wait(
                    list(in_flight), timeout=remaining, return_when=FIRST_COMPLETED
                )
                if not done:
                    budget_exhausted = True
                    break
                for future in done:
                    del in_flight[future]
                    try:
                        merged.update(future.result())
                    except _ChunkDeadlineExpired:
                        budget_exhausted = True
                if not budget_exhausted:
                    _submit_more()
        except Exception:
            for future in in_flight:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=not budget_exhausted, cancel_futures=budget_exhausted)

        if budget_exhausted:
            raise TimeoutError(
                "node_observation_properties_batch: the shared read's deadline elapsed "
                "with chunks left unread"
            )
        return merged

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        arc = DEFAULT_FACET_ARCS.get(axis)
        if arc is None:
            return None
        dcid = stat_var.removeprefix("dcid:")
        arcs = self.node_arcs(dcid)
        return declared_facet_policy(dcid, arc=arc, refs=parse_arcs(arcs or {}, [arc])[arc])

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        dcids = list(dict.fromkeys(stat_vars))
        return declared_facet_policies(self.node_arcs_batch(dcids, deadline=deadline))

    def cache_stats(self) -> dict[str, int]:
        """The caller has the cache lock."""
        return {
            "label_hits": self._label_counters.hits,
            "label_misses": self._label_counters.misses,
            "label_entries": 0 if self._label_cache is None else len(self._label_cache),
            "arc_targets_hits": self._arc_targets_counters.hits,
            "arc_targets_misses": self._arc_targets_counters.misses,
            "arc_targets_entries": 0
            if self._arc_targets_cache is None
            else len(self._arc_targets_cache),
            "type_hits": self._type_counters.hits,
            "type_misses": self._type_counters.misses,
            "type_entries": 0 if self._type_cache is None else len(self._type_cache),
            "arcs_hits": self._arcs_counters.hits,
            "arcs_misses": self._arcs_counters.misses,
            "arcs_entries": 0 if self._arcs_cache is None else len(self._arcs_cache),
        }

    def flight_stats(self) -> dict[str, int]:
        obs_properties_stats = self._observation_properties_flight.stats()
        return {
            "observation_properties_hits": obs_properties_stats["hits"],
            "observation_properties_misses": obs_properties_stats["misses"],
            "observation_properties_entries": obs_properties_stats["entries"],
            "observation_properties_inflight": len(
                self._observation_properties_flight._sync_inflight
            ),
        }

    def clear_caches(self) -> None:
        """The caller has the cache lock."""
        if self._label_cache is not None:
            self._label_cache.clear()
        if self._arc_targets_cache is not None:
            self._arc_targets_cache.clear()
        if self._type_cache is not None:
            self._type_cache.clear()
        if self._arcs_cache is not None:
            self._arcs_cache.clear()

    def clear_flight(self) -> None:
        self._observation_properties_flight.clear()


def _chunked(seq: Sequence[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])
