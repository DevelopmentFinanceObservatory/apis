"""Search adapter over the origin graph client, which routes each read between our mixer and the UN
System Data Commons and admits every facet against the request's catalogue.

Search uses one attempt by default. Its errors are catchable as Search and
`dfo_data_tools.datacommons.graph` errors. Separate node-arc pools keep role refresh capacity free
during large options reads. This module must not import `search.eval`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Final, Self

import cachetools
import pydantic

from dfo_apis.search.retrieval.clients.graph import (
    UN_REFUSED,
    DetectedSV,
    Detection,
    DetectLegs,
    SubjectsCoverage,
    SubjectsPage,
    UnResolve,
    admit_un_candidates,
    force_full_facets_var,
    recall_hits,
    settled_un,
    stand_candidates,
)
from dfo_apis.search.runtime.config import USER_AGENT, SearchSettings
from dfo_apis.search.runtime.config import settings as search_settings
from dfo_apis.search.runtime.errors import (
    GraphCapExceededError,
    GraphDeadlineFailure,
    GraphInfraError,
    GraphReadFailure,
    may_answer_later,
)
from dfo_data_tools.datacommons.graph.wire import facets, records
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.labels import normalize_label
from dfo_data_tools.indexes.origin_catalogue.serving.graph import (
    OriginGraphClient,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    ARCS_CACHE_SIZE,
    LABEL_TYPE_CACHE_SIZE,
    OBS_CACHE_SIZE,
    OBS_PROPERTIES_CACHE_SIZE,
    UN_BASE_URL,
    build_graph_client,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    UnAvailabilityClient,
    parse_indicator_candidates,
)
from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
)
from dfo_data_tools.platform.generation.stamp import (
    GenerationStamp,
    ttu_from_stamp_key,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, submit_detached

logger = logging.getLogger(__name__)

_ttu_from_stamp_key = ttu_from_stamp_key

_SUBJECTS_CACHE_MAXSIZE: Final[int] = ARCS_CACHE_SIZE
"""Complete subject pages kept, so a warm resubmit reads none."""

UN_RESOLVE_WORKERS: Final[int] = 16
"""Threads for UN resolves, process-wide. A queued resolve spends its deadline in the queue and
fails without a request once it has run out.
"""

_UN_RESOLVE_POOL: Final = ThreadPoolExecutor(
    max_workers=UN_RESOLVE_WORKERS, thread_name_prefix="detect-un"
)


def _log_un_leg(done: Future[UnResolve], started: float) -> None:
    """One line per UN resolve, timed from submission. `SEARCH_UN_FIRST_PASS_WAIT_S` is set from
    these times.
    """
    answered = (
        not done.cancelled() and done.exception() is None and isinstance(done.result(), tuple)
    )
    logger.info(
        "un_resolve ms=%d answered=%s", round((time.monotonic() - started) * 1000), answered
    )


def parse_detect_candidates(body: dict) -> list[DetectedSV]:
    try:
        return [
            DetectedSV(
                dcid=candidate.dcid,
                score=candidate.score,
                type_of=candidate.type_of,
                sentence=candidate.sentence,
            )
            for candidate in parse_indicator_candidates(body)
        ]
    except pydantic.ValidationError as exc:
        raise GraphInfraError(f"graph resolve returned malformed body: {exc}") from exc
    except ValueError as exc:
        raise GraphInfraError(str(exc)) from exc


def _build_dc_graph_client(
    *,
    base: str,
    token: str,
    un_base_url: str,
    timeout: float | None,
    max_attempts: int,
    generation: GenerationProvider,
    timer: Callable[[], float],
    arcs_cache_size: int,
    obs_properties_cache_size: int,
    observation_properties_flight_timeout_s: float | None,
    obs_cache_size: int,
    node_arc_total_concurrency: int | None,
    node_arc_call_concurrency: int | None,
) -> OriginGraphClient:
    """`base` is a service root, to which `/core/api` is appended. `un_base_url` is an API root.
    Settings that are None are omitted so the wrapped client's defaults apply.
    """
    kwargs: dict[str, object] = {
        "base_url": f"{base.rstrip('/')}/core/api",
        "token": token or None,
        "un_base_url": un_base_url,
        "un_availability": SdmxClient(base_url=un_base_url)
        if timeout is None
        else SdmxClient(base_url=un_base_url, timeout=timeout),
        "max_attempts": max_attempts,
        "user_agent": USER_AGENT,
        "generation": generation,
        "timer": timer,
        "label_cache_size": LABEL_TYPE_CACHE_SIZE,
        "type_cache_size": LABEL_TYPE_CACHE_SIZE,
        "arcs_cache_size": arcs_cache_size,
        "obs_properties_cache_size": obs_properties_cache_size,
        "obs_cache_size": obs_cache_size,
        "single_value_cache_enabled": True,
        "read_error_cls": GraphReadFailure,
        "deadline_error_cls": GraphDeadlineFailure,
        "cap_error_cls": GraphCapExceededError,
    }
    if timeout is not None:
        kwargs["timeout"] = timeout
    if observation_properties_flight_timeout_s is not None:
        kwargs["observation_properties_flight_timeout_s"] = observation_properties_flight_timeout_s
    if node_arc_total_concurrency is not None:
        kwargs["node_arc_total_concurrency"] = node_arc_total_concurrency
    if node_arc_call_concurrency is not None:
        kwargs["node_arc_call_concurrency"] = node_arc_call_concurrency
    return build_graph_client(**kwargs)  # ty: ignore[invalid-argument-type]


class LiveGraphClient:
    """Synchronous Search graph client. Async callers use `asyncio.to_thread`."""

    def __init__(
        self,
        *,
        base: str,
        timeout: float | None = None,
        token: str = "",
        un_base_url: str = UN_BASE_URL,
        max_attempts: int = 1,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        timer: Callable[[], float] | None = None,
        obs_cache_size: int = OBS_CACHE_SIZE,
        detect_cache_size: int = 256,
        arcs_cache_size: int = ARCS_CACHE_SIZE,
        obs_properties_cache_size: int = OBS_PROPERTIES_CACHE_SIZE,
        observation_properties_flight_timeout_s: float | None = None,
        node_arc_total_concurrency: int | None = None,
        node_arc_call_concurrency: int | None = None,
        detect_k: int = 80,
        resolve_target: str = "base_and_custom",
        un_resolve_timeout_s: float = 3.0,
    ) -> None:
        self._detect_k = detect_k
        self._resolve_target = resolve_target
        self._un_resolve_timeout_s = un_resolve_timeout_s
        self._generation = generation
        self._timer: Callable[[], float] = timer if timer is not None else time.monotonic
        self._client = _build_dc_graph_client(
            base=base,
            token=token,
            un_base_url=un_base_url,
            timeout=timeout,
            max_attempts=max_attempts,
            generation=generation,
            timer=self._timer,
            arcs_cache_size=arcs_cache_size,
            obs_properties_cache_size=obs_properties_cache_size,
            observation_properties_flight_timeout_s=observation_properties_flight_timeout_s,
            obs_cache_size=obs_cache_size,
            node_arc_total_concurrency=node_arc_total_concurrency,
            node_arc_call_concurrency=node_arc_call_concurrency,
        )
        self._detect_cache: cachetools.TLRUCache[
            tuple[str, str, bool, frozenset[str] | None, str | None, str, str, int], Detection
        ] = cachetools.TLRUCache(
            maxsize=detect_cache_size, ttu=_ttu_from_stamp_key, timer=self._timer
        )
        self._subjects_cache: cachetools.TLRUCache[tuple[str, str, int, str], SubjectsPage] = (
            cachetools.TLRUCache(
                maxsize=_SUBJECTS_CACHE_MAXSIZE, ttu=_ttu_from_stamp_key, timer=self._timer
            )
        )
        self._cache_lock = threading.Lock()
        # Concurrent detections of one query share one UN resolve.
        self._un_resolves: dict[str, Future[UnResolve]] = {}
        self._detect_hits = 0
        self._detect_misses = 0

    @classmethod
    def from_search_settings(
        cls,
        settings: SearchSettings | None = None,
        *,
        generation: GenerationProvider = UNKNOWN_GENERATION,
    ) -> LiveGraphClient:
        """A shared observation-property read gets the longest hard cap of any request that makes
        one.
        """
        s = settings if settings is not None else search_settings()
        return cls(
            base=s.graph_base,
            timeout=s.graph_timeout_s,
            token=s.graph_token,
            un_base_url=s.un_graph_base_url,
            max_attempts=1,
            generation=generation,
            obs_cache_size=s.obs_cache_size,
            detect_cache_size=s.detect_cache_size,
            arcs_cache_size=s.arcs_cache_size,
            obs_properties_cache_size=s.obs_properties_cache_size,
            observation_properties_flight_timeout_s=(
                s.resubmit_full_read_timeout_s + s.finalise_grace_s
            ),
            node_arc_total_concurrency=s.node_arc_total_concurrency,
            node_arc_call_concurrency=s.node_arc_call_concurrency,
            detect_k=s.detect_k,
            resolve_target=s.resolve_target,
            un_resolve_timeout_s=s.un_resolve_timeout_s,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def node_type(self, dcid: str) -> str | None:
        return self._client.node_type(dcid)

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._client.node_types_batch(dcids)

    def node_arcs(self, dcid: str) -> dict | None:
        return self._client.node_arcs(dcid)

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        return self._client.node_arcs_batch(dcids, deadline=deadline)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        return self._client.node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )

    def arcs_complete(self, dcid: str) -> bool:
        return self._client.arcs_complete(dcid)

    def node_arc_targets_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> dict[str, dict[str, tuple[records.ArcTarget, ...]] | None]:
        return self._client.node_arc_targets_many(dcids, properties=properties, deadline=deadline)

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        return self._client.node_names_many(dcids, deadline=deadline)

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._client.resolve_by_arc(names, arc=arc, deadline=deadline)

    def child_places_batch(
        self, parent_dcids: Sequence[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._client.child_places_batch(parent_dcids, child_type, deadline=deadline)

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._client.node_observation_properties_batch(dcids)

    def child_dcids(self, parent_dcid: str) -> list[str]:
        return self._client.child_dcids(parent_dcid)

    def enum_members(self, property_dcid: str) -> list[str]:
        return self._client.enum_members(property_dcid)

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        return self._client.currency_units(deadline=deadline)

    def entities_with_data(
        self, variable_dcids: list[str], entity_dcids: list[str], *, max_bytes: int | None = None
    ) -> list[str]:
        return self._client.entities_with_data(variable_dcids, entity_dcids, max_bytes=max_bytes)

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._client.entities_with_data_by_variable(
            variable_dcids, entity_dcids, deadline=deadline
        )

    def exists(self, dcid: str) -> bool:
        return self._client.exists(dcid)

    def exists_batch(self, dcids: list[str]) -> set[str]:
        return self._client.exists_batch(dcids)

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, list[facets.Facet]]:
        return self._client.variable_facets_batch(
            stat_var=stat_var, entities=entities, needs_dates=needs_dates, deadline=deadline
        )

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[facets.Facet]]]:
        return self._client.observation_facets_batch_many(
            stat_vars=stat_vars,
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
            max_bytes=max_bytes,
        )

    def un_observation_reader(self) -> OriginGraphClient:
        return self._client

    def un_availability(self) -> UnAvailabilityClient | None:
        return self._client.un_availability()

    def generation_stamp(self) -> GenerationStamp:
        return self._client.generation_stamp()

    def source_key(self) -> str:
        return self._client.source_key()

    def default_facet_policy(self, *, stat_var: str, axis: str) -> facets.FacetDefaultPolicy | None:
        return self._client.default_facet_policy(stat_var=stat_var, axis=axis)

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, facets.FacetDefaultPolicy]]:
        return self._client.default_facet_policies(stat_vars, deadline=deadline)

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        return self._client.node_arc_values(dcid, properties=properties)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> records.SubjectPage:
        return self._client.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )

    def node_label(self, dcid: str) -> str | None:
        raw_label = self._client.node_label(dcid)
        if raw_label is None:
            return None
        return normalize_label(dcid, raw_label, index=get_index())

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        raw = self._client.node_labels_batch(dcids)
        index = get_index()
        return {dcid: normalize_label(dcid, label, index=index) for dcid, label in raw.items()}

    def withheld_provenances(
        self, variables: Sequence[str], entities: Sequence[str], *, deadline: float | None = None
    ) -> tuple[str, ...]:
        return self._client.withheld_provenances(variables, entities, deadline=deadline)

    def detect_svs(self, query: str) -> Detection:
        """Our resolve and the UN resolve beside it, returning once ours finishes.

        The cache key covers the generation stamp, catalogue build, UN setting, source scope and
        code index hash, since admission precedes the cut. A detection is cached only once its UN
        resolve succeeds, so a failed or unfinished one is never served.
        """
        catalogue = current_catalogue()
        stamp = self._generation.stamp()
        index = get_index()
        cache_key = (
            stamp.key,
            catalogue.build_id,
            catalogue.un_system_enabled,
            catalogue.scope,
            index.stamp.content_hash,
            query,
            self._resolve_target,
            self._detect_k,
        )
        with self._cache_lock:
            if cache_key in self._detect_cache:
                self._detect_hits += 1
                return self._detect_cache[cache_key]
            self._detect_misses += 1

        resolved = self._start_un(query)
        # A running future cannot be cancelled, so a waiter that gives up (`asyncio.wrap_future`
        # cancels its source) leaves it for `settle` to finish.
        un: Future[UnResolve] = Future()
        un.set_running_or_notify_cancel()
        hits = recall_hits(
            self._resolve_ours(query), catalogue=catalogue, detect_k=self._detect_k, index=index
        )
        detection = Detection(
            candidates=stand_candidates(hits, catalogue=catalogue), un=un, hits=hits
        )

        def settle(done: Future[UnResolve]) -> None:
            try:
                admitted = admit_un_candidates(
                    done.result(), catalogue=catalogue, detect_k=self._detect_k
                )
            except Exception:
                logger.exception("UN System Data Commons resolve admission raised")
                admitted = UN_REFUSED
            if isinstance(admitted, tuple):
                with self._cache_lock:
                    self._detect_cache[cache_key] = detection
            un.set_result(admitted)

        resolved.add_done_callback(settle)
        return detection

    def detect_legs(self, query: str) -> DetectLegs:
        un = self._start_un(query)
        ours = self._resolve_ours(query)
        return DetectLegs(ours=ours, un=un.result())

    def _start_un(self, query: str) -> Future[UnResolve]:
        """Start the UN resolve without waiting, detached from the request deadline. Queries share
        an in-flight resolve since only `query` is posted, and its deadline starts at submission.
        """
        if not current_catalogue().un_system_enabled:
            return settled_un(())
        with self._cache_lock:
            resolve = self._un_resolves.get(query)
            if resolve is not None:
                return resolve
            resolve = submit_detached(
                _UN_RESOLVE_POOL,
                self._resolve_un,
                query,
                deadline=time.monotonic() + self._un_resolve_timeout_s,
            )
            self._un_resolves[query] = resolve
        started = time.monotonic()
        resolve.add_done_callback(lambda done: self._forget_un(query, done))
        resolve.add_done_callback(lambda done: _log_un_leg(done, started))
        return resolve

    def _forget_un(self, query: str, done: Future[UnResolve]) -> None:
        with self._cache_lock:
            if self._un_resolves.get(query) is done:
                del self._un_resolves[query]

    def _resolve_ours(self, query: str) -> tuple[DetectedSV, ...]:
        body = self._client.resolve_indicators(query, target=self._resolve_target)
        return tuple(parse_detect_candidates(body))

    def _resolve_un(self, query: str, *, deadline: float) -> UnResolve:
        """None when `query` may answer later, `UN_REFUSED` when it will fail again. The resolve can
        outlive the request, so an unexpected error is logged with its traceback.
        """
        try:
            body = self._client.resolve_indicators(
                query, target="custom_only", un=True, deadline=deadline
            )
            return tuple(parse_detect_candidates(body))
        except GraphInfraError as exc:
            logger.warning(
                "UN System Data Commons resolve failed: %s (status %s)",
                type(exc).__name__,
                exc.upstream_status,
            )
            return None if may_answer_later(exc) else UN_REFUSED
        except Exception:
            logger.exception("UN System Data Commons resolve raised")
            return UN_REFUSED

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        return (
            self.observation_facets_batch([stat_var], [entity], needs_dates)
            .get(stat_var, {})
            .get(entity, [])
        )

    def observation_facets_batch(
        self,
        stat_vars: list[str],
        entities: list[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        # Standard retrieval needs these facets. The request budget arrives through context, and a
        # short default would refuse the answer.
        return self._client.observation_facets_batch(
            stat_vars,
            entities,
            needs_dates or force_full_facets_var.get(),
            max_bytes=max_bytes,
            deadline=bounded_deadline(deadline),
        )

    def observation_read_groups(
        self, stat_vars: list[str], entities: list[str], needs_dates: bool = False
    ) -> list[list[str]]:
        return self._client.observation_read_groups(
            stat_vars, entities, needs_dates or force_full_facets_var.get()
        )

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, SubjectsPage]:
        """Only a `complete` page is cached, since another batch may complete a capped or budget-cut
        one.
        """
        stamp_key = self._generation.stamp().key
        with self._cache_lock:
            cached = {
                dcid: page
                for dcid in dcids
                if (page := self._subjects_cache.get((stamp_key, property, max_results, dcid)))
                is not None
            }
        missing = [dcid for dcid in dcids if dcid not in cached]
        if not missing:
            return cached
        result = self._client.node_subjects_many(
            missing, property=property, max_results=max_results, deadline=deadline
        )
        read = {
            dcid: SubjectsPage(dcids=page_dcids, coverage=SubjectsCoverage(coverage))
            for dcid, (page_dcids, coverage) in result.items()
        }
        with self._cache_lock:
            for dcid, page in read.items():
                if page.coverage is SubjectsCoverage.complete:
                    self._subjects_cache[(stamp_key, property, max_results, dcid)] = page
        return {**cached, **read}

    def stats(self) -> Mapping[str, int]:
        with self._cache_lock:
            own = {
                "detect_hits": self._detect_hits,
                "detect_misses": self._detect_misses,
                "detect_entries": len(self._detect_cache),
                "subjects_entries": len(self._subjects_cache),
                "un_resolves_in_flight": len(self._un_resolves),
            }
        return {**self._client.stats(), **own}

    def clear(self) -> None:
        with self._cache_lock:
            self._detect_cache.clear()
            self._subjects_cache.clear()
        self._client.clear()
