from __future__ import annotations

import logging
import math
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from functools import partial
from typing import Final

import cachetools
import httpx

from dfo_data_tools.datacommons.graph.errors import ReadErrorFactory
from dfo_data_tools.datacommons.graph.reads.caches import CacheCounters, stamped_cache
from dfo_data_tools.datacommons.graph.request_facets import request_facets
from dfo_data_tools.datacommons.graph.transport import FrontDoorRefused, GraphTransport
from dfo_data_tools.datacommons.graph.wire.facets import Facet, parse_ordered_facets
from dfo_data_tools.datacommons.graph.wire.observations import whole_observations
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.runtime.executor import submit_with_context

logger = logging.getLogger(__name__)

_OBSERVATION_PATH = "/v2/observation"

_DATED_PART_ENTITIES: Final = 500
"""The most entities a dated POST read names in one request while it fits in
`_DATED_MAX_PARTS` parts. Past that, the parts grow."""

_DATED_MAX_PARTS: Final = 4
"""The most requests one dated POST read is cut into."""

_DATED_REQUESTS: Final = 16
"""The most requests of cut reads in flight at once, process-wide, across every client."""


class _FreeRequests:
    """How many more requests of cut reads can be sent now. Nothing waits for one."""

    def __init__(self, count: int) -> None:
        self._count = count
        self._lock = threading.Lock()

    def take(self, count: int) -> bool:
        """Take `count`, or none and answer `False` where fewer are free."""
        with self._lock:
            if self._count < count:
                return False
            self._count -= count
            return True

    def give_back(self, count: int) -> None:
        with self._lock:
            self._count += count


_free_requests: Final = _FreeRequests(_DATED_REQUESTS)
_DATED_PARTS: Final = ThreadPoolExecutor(
    max_workers=_DATED_REQUESTS, thread_name_prefix="graph-observations"
)
"""Runs the requests of cut reads. `_free_requests` admits no more than it has threads."""


class ObservationReads:
    """`/v2/observation` reads of facets and presence, with the facet cache and the entities the
    front door refuses (`blocked_observation_entities`). `cache_lock` is the client's one cache
    lock."""

    def __init__(
        self,
        *,
        transport: GraphTransport,
        generation: GenerationProvider,
        timer: Callable[[], float],
        cache_lock: threading.Lock,
        obs_cache_size: int,
        observation_get_url_budget_bytes: int | None,
        entities_with_data_variable_chunk_size: int,
        read_error_cls: ReadErrorFactory,
    ) -> None:
        self._transport = transport
        self._read_error_cls = read_error_cls
        self._generation = generation
        self._cache_lock = cache_lock
        self._entities_with_data_variable_chunk_size = entities_with_data_variable_chunk_size
        self._observation_get_url_budget_bytes = observation_get_url_budget_bytes
        self._obs_cache: (
            cachetools.TLRUCache[tuple[str, str, str, bool, tuple[str, ...] | None], list[Facet]]
            | None
        ) = stamped_cache(obs_cache_size, timer)
        self._obs_counters = CacheCounters()
        self._blocked_observation_entities: tuple[str, frozenset[str]] = ("", frozenset())

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        """One pair's slice of `observation_facets_batch`."""
        return (
            self.observation_facets_batch([stat_var], [entity], needs_dates)
            .get(stat_var, {})
            .get(entity, [])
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
        """Return facets for every requested `StatVar` and entity pair, through the optional
        observation cache keyed `(stamp, stat_var, entity, needs_dates, domains)`. `needs_dates`
        adds per-observation dates and values. `domains` filters facets by provenance hostname.
        `None` does not send any filter. Missing pairs map to `[]`. Empty input returns `{}`.

        One read covers the statistical variables and entities of the missed pairs, in up to
        four requests when it is dated and large (`_read_dated_parts`). `max_bytes` caps that
        read's response bytes and raises the cap error while reading, and `deadline` bounds it
        as `post` does. A cache hit is returned whatever the cap and deadline.

        Within a request that binds a `RequestFacets`, every pair returned is kept there too,
        a cache hit included, since this read's other pairs can evict it from the cache. A
        pair the cache lost is served from there, except to a read with a `max_bytes`, which
        goes to the graph so that the cap judges the same reply. A read that raises keeps
        none of the pairs it asked the graph for. A client without an observation cache keeps
        nothing there either, so each of its reads sends every pair.
        """
        if not stat_vars or not entities:
            return {}
        stamp = self._generation.stamp()
        result: dict[str, dict[str, list[Facet]]] = {sv: {} for sv in stat_vars}
        miss_pairs: list[tuple[str, str]] = []
        kept = request_facets() if self._obs_cache is not None else None
        scope = (self, stamp.key, needs_dates, domains)
        cached: dict[tuple[str, str], list[Facet]] = {}
        for sv in stat_vars:
            for entity in entities:
                cache_key = (stamp.key, sv, entity, needs_dates, domains)
                if self._obs_cache is not None:
                    with self._cache_lock:
                        if cache_key in self._obs_cache:
                            self._obs_counters.hits += 1
                            result[sv][entity] = cached[sv, entity] = self._obs_cache[cache_key]
                            continue
                        self._obs_counters.misses += 1
                if kept is not None and max_bytes is None:
                    held = kept.get(scope, (sv, entity))
                    if held is not None:
                        result[sv][entity] = held
                        continue
                result[sv][entity] = []
                miss_pairs.append((sv, entity))
        if kept is not None:
            kept.keep(scope, cached)
        if not miss_pairs:
            return result

        miss_svs = list(dict.fromkeys(sv for sv, _ in miss_pairs))
        miss_entities = list(dict.fromkeys(entity for _, entity in miss_pairs))
        read = self._read_observation_facets(
            miss_svs,
            miss_entities,
            with_dates=needs_dates,
            max_bytes=max_bytes,
            deadline=deadline,
            domains=domains,
        )
        for sv in miss_svs:
            for entity in miss_entities:
                cache_key = (stamp.key, sv, entity, needs_dates, domains)
                facets = read[sv][entity]
                if self._obs_cache is not None:
                    with self._cache_lock:
                        if cache_key in self._obs_cache:
                            result[sv][entity] = self._obs_cache[cache_key]
                            continue
                        self._obs_cache[cache_key] = facets
                result[sv][entity] = facets
        if kept is not None:
            kept.keep(
                scope,
                {(sv, entity): result[sv][entity] for sv in miss_svs for entity in miss_entities},
            )
        return result

    def observation_read_groups(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        *,
        domains: tuple[str, ...] | None = None,
    ) -> list[list[str]]:
        """`stat_vars` split, in order, into the groups an `observation_facets_batch` read of
        them at `entities` sends apart. A POST read names every `StatVar` in one request, so it
        is one group. A GET read packs the statistical variables under the URL budget
        (`_pack_observation_query`), so each group is one request, or one per entity group
        when the entities need packing too. A caller that may stop reading early reads a
        group at a time. Entities the front door refuses are left out, as the read leaves
        them out. Empty `stat_vars` returns `[]`.
        """
        if not stat_vars:
            return []
        budget = self._observation_get_url_budget_bytes
        blocked = self.blocked_observation_entities()
        allowed = [entity for entity in entities if entity not in blocked]
        if budget is None or not allowed:
            return [list(stat_vars)]
        fixed = _observation_get_fixed(
            _facet_select(needs_dates), all_dates=needs_dates, domains=domains
        )
        packed = _pack_observation_query(stat_vars, allowed, fixed=fixed, budget=budget)
        # Every variable group meets every entity group, so each repeats once per entity group.
        return [list(group) for group in dict.fromkeys(tuple(group) for group, _ in packed)]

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
        """Fetch the Cartesian product of statistical variables and entities with `select=["variable", "entity",
        "facet"]`, adding `date` and `value` under `needs_dates`. Empty pairs map to `[]`. Empty
        input returns `{}`. This read is uncached, and by POST it is one request, so a caller can
        limit its requests by its reads. `deadline` follows `post`; `needs_dates`,
        `max_bytes` and `domains` follow `observation_facets_batch`.
        """
        if not stat_vars or not entities:
            return {}
        return self._read_observation_facets(
            stat_vars,
            entities,
            with_dates=needs_dates,
            whole=True,
            max_bytes=max_bytes,
            deadline=deadline,
            domains=domains,
        )

    def _read_observation_facets(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        *,
        with_dates: bool,
        whole: bool = False,
        max_bytes: int | None = None,
        deadline: float | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        """Read facets for every pair, uncached, with blocks sharing a `facet_id` merged. A dated
        POST read of many entities goes as `_read_dated_parts`, unless it is to go `whole` or too
        few requests are free, since a read never waits for one. One with `max_bytes` goes whole,
        so that the cap judges one reply."""
        read = partial(
            self._read_observations,
            stat_vars,
            select=_facet_select(with_dates),
            all_dates=with_dates,
            max_bytes=max_bytes,
            deadline=deadline,
            domains=domains,
        )
        whole = whole or max_bytes is not None or self._observation_get_url_budget_bytes is not None
        cut = with_dates and not whole and len(entities) > _DATED_PART_ENTITIES
        parts = _entity_parts(entities) if cut else []
        if parts and _free_requests.take(len(parts)):
            body = self._read_dated_parts(read, parts)
        else:
            body = read(entities)
        top_facets_map: dict = body.get("facets", {})
        by_variable = body["byVariable"]
        return {
            stat_var: {
                entity: parse_ordered_facets(
                    by_variable.get(stat_var, {})
                    .get("byEntity", {})
                    .get(entity, {})
                    .get("orderedFacets", []),
                    top_facets_map,
                    with_dates=with_dates,
                )
                for entity in entities
            }
            for stat_var in stat_vars
        }

    def _read_dated_parts(
        self, read: Callable[[Sequence[str]], dict], parts: Sequence[Sequence[str]]
    ) -> dict:
        """The body `read` gives for the entities of `parts`, from one request a part, run side by
        side. The caller took a free request for each, and each part gives its own back as it
        ends. Each follows `read`'s absolute deadline. The first part to fail fails the read at
        once, and the parts still running are left to finish unread.

        The mixer states every block per variable and entity, so the parts' `byEntity` entries
        join unchanged. The `facets` map alone spans entities. A facet id leaves the
        provenance out of its hash, so two provenances can share one, and a reply names one of
        them for all its entities. Here the first part that has the id names it.
        """

        def read_part(part: Sequence[str]) -> dict:
            try:
                return read(part)
            finally:
                _free_requests.give_back(1)

        reads: list[Future[dict]] = []
        queued = 0
        try:
            for part in parts:
                # The executor queues a part before it starts a thread, so a part whose thread
                # cannot start still runs later, on another.
                queued += 1
                reads.append(submit_with_context(_DATED_PARTS, read_part, part))
        finally:
            _free_requests.give_back(len(parts) - queued)
        for done in as_completed(reads):
            done.result()
        return _merge_parts([each.result() for each in reads])

    def _read_observations(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        *,
        select: Sequence[str],
        all_dates: bool = False,
        max_bytes: int | None = None,
        deadline: float | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict:
        """Send one `/v2/observation` read and return the mixer body. `all_dates` asks for every
        date, and `domains` sends `filter.domains`. By GET, the body merges each request's
        `byVariable` entries and `facets` map, and `max_bytes` caps the bytes of all requests
        together. A body that does not name every variable raises (`whole_observations`).
        """
        budget = self._observation_get_url_budget_bytes
        if budget is None:
            payload: dict = {
                "select": list(select),
                "variable": {"dcids": list(stat_vars)},
                "entity": {"dcids": list(entities)},
            }
            if all_dates:
                payload["date"] = ""
            if domains is not None:
                payload["filter"] = {"domains": list(domains)}
            return whole_observations(
                self._transport.post_capped_bytes(
                    _OBSERVATION_PATH, payload, max_bytes=max_bytes, deadline=deadline
                ),
                stat_vars,
                error=self._read_error_cls,
            )

        fixed = _observation_get_fixed(select, all_dates=all_dates, domains=domains)
        stamp = self._generation.stamp()
        blocked = self._blocked_observation_entities_for(stamp)
        by_variable: dict[str, dict] = {}
        facets: dict = {}
        read = 0

        allowed = [entity for entity in entities if entity not in blocked]
        groups = deque(
            _pack_observation_query(stat_vars, allowed, fixed=fixed, budget=budget)
            if allowed
            else ()
        )
        # A front-door refusal naming several entities halves them. One naming a single entity
        # records it as blocked and leaves it out.
        while groups:
            var_group, entity_group = groups.popleft()
            params = httpx.QueryParams(
                [
                    *fixed,
                    *(("variable.dcids", dcid) for dcid in var_group),
                    *(("entity.dcids", dcid) for dcid in entity_group),
                ]
            )
            try:
                if max_bytes is None:
                    body = self._transport.request(
                        "GET",
                        _OBSERVATION_PATH,
                        params=params,
                        deadline=deadline,
                        front_door_refusals=True,
                    )
                else:
                    body, size = self._transport.request_capped(
                        "GET",
                        _OBSERVATION_PATH,
                        params=params,
                        max_bytes=max_bytes,
                        already_read=read,
                        deadline=deadline,
                        front_door_refusals=True,
                    )
                    read += size
            except FrontDoorRefused:
                if len(entity_group) == 1:
                    self._record_blocked_observation_entity(stamp, entity_group[0])
                    continue
                mid = len(entity_group) // 2
                groups.extendleft(
                    [(var_group, entity_group[mid:]), (var_group, entity_group[:mid])]
                )
                continue
            whole = whole_observations(body, var_group, error=self._read_error_cls)
            for stat_var, entry in whole["byVariable"].items():
                by_entity = by_variable.setdefault(stat_var, {}).setdefault("byEntity", {})
                by_entity.update(entry.get("byEntity", {}))
            facets.update(body.get("facets", {}))
        return {"byVariable": by_variable, "facets": facets}

    def blocked_observation_entities(self) -> frozenset[str]:
        """Entities an observation GET could not name under the current generation: the front
        door refused a request naming each alone with its place-name refusal
        (`is_front_door_refusal`). Reads leave them out until the generation changes. Always
        empty for POST reads."""
        return self._blocked_observation_entities_for(self._generation.stamp())

    def seed_blocked_observation_entities(self, entities: frozenset[str]) -> None:
        """Adds `entities`, found refused by an earlier probe, to the blocked set under the
        current generation, so no GET names them and no read pays to find them again."""
        if entities:
            self._add_blocked_observation_entities(self._generation.stamp(), entities)

    def _blocked_observation_entities_for(self, stamp: GenerationStamp) -> frozenset[str]:
        with self._cache_lock:
            key, entities = self._blocked_observation_entities
            return entities if key == stamp.key else frozenset()

    def _add_blocked_observation_entities(
        self, stamp: GenerationStamp, entities: frozenset[str]
    ) -> None:
        with self._cache_lock:
            key, held = self._blocked_observation_entities
            if key != stamp.key:
                held = frozenset()
            if not entities <= held:
                self._blocked_observation_entities = (stamp.key, held | entities)

    def _record_blocked_observation_entity(self, stamp: GenerationStamp, entity: str) -> None:
        self._add_blocked_observation_entities(stamp, frozenset({entity}))
        logger.warning(
            "graph observation GET naming %r met the front door's refusal; leaving it out of "
            "reads under "
            "generation %r",
            entity,
            stamp.key,
        )

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict[str, list[Facet]]:
        """One `stat_var`'s slice of `observation_facets_batch_many`."""
        return self.observation_facets_batch_many(
            stat_vars=[stat_var],
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
            domains=domains,
        ).get(stat_var, {})

    def entities_with_data(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        max_bytes: int | None = None,
    ) -> list[str]:
        """Return entities with data for any requested `StatVar`. statistical variables are chunked by
        `entities_with_data_variable_chunk_size`. Each POST uses all entities and fetching stops
        once every entity is covered. `max_bytes` applies to each response.
        """
        if not variable_dcids or not entity_dcids:
            return []
        wanted = set(entity_dcids)
        present: set[str] = set()
        for i in range(0, len(variable_dcids), self._entities_with_data_variable_chunk_size):
            chunk = variable_dcids[i : i + self._entities_with_data_variable_chunk_size]
            body = self._read_observations(
                chunk, entity_dcids, select=["entity", "variable"], max_bytes=max_bytes
            )
            by_variable = body["byVariable"]
            for var in chunk:
                present |= set(by_variable.get(var, {}).get("byEntity", {}).keys())
            if present >= wanted:
                break
        if not present:
            return []
        return [e for e in entity_dcids if e in present]

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Return entity presence per `StatVar` in one POST under `deadline`."""
        if not variable_dcids or not entity_dcids:
            return {}
        body = self._read_observations(
            variable_dcids, entity_dcids, select=["entity", "variable"], deadline=deadline
        )
        by_variable = body["byVariable"]
        present = {var: set(by_variable.get(var, {}).get("byEntity", {})) for var in variable_dcids}
        return {var: [e for e in entity_dcids if e in present[var]] for var in variable_dcids}

    def cache_stats(self) -> dict[str, int]:
        """The facet cache's counters and entry count. The caller holds the cache lock."""
        return {
            "obs_hits": self._obs_counters.hits,
            "obs_misses": self._obs_counters.misses,
            "obs_entries": 0 if self._obs_cache is None else len(self._obs_cache),
        }

    def clear_caches(self) -> None:
        """Empty the facet cache and forget the refused entities. The caller holds the cache
        lock."""
        if self._obs_cache is not None:
            self._obs_cache.clear()
        self._blocked_observation_entities = ("", frozenset())


def _entity_parts(entities: Sequence[str]) -> list[Sequence[str]]:
    """`entities` in order, in the fewest even parts of at most `_DATED_PART_ENTITIES`, and at
    most `_DATED_MAX_PARTS` parts."""
    count = min(_DATED_MAX_PARTS, math.ceil(len(entities) / _DATED_PART_ENTITIES))
    size = math.ceil(len(entities) / count)
    return [entities[start : start + size] for start in range(0, len(entities), size)]


def _merge_parts(bodies: Sequence[dict]) -> dict:
    """One observation body from the bodies of reads that name the same variables and different
    entities. The first body with a facet id gives its metadata."""
    by_variable: dict[str, dict] = {}
    facets: dict[str, dict] = {}
    for body in bodies:
        for facet_id, metadata in body.get("facets", {}).items():
            facets.setdefault(facet_id, metadata)
        for stat_var, entry in body["byVariable"].items():
            by_entity = by_variable.setdefault(stat_var, {"byEntity": {}})["byEntity"]
            by_entity.update(entry.get("byEntity", {}))
    return {"byVariable": by_variable, "facets": facets}


def _facet_select(with_dates: bool) -> list[str]:
    """The fields a facet read selects, with each observation's date and value under
    `with_dates`."""
    if with_dates:
        return ["variable", "entity", "date", "value", "facet"]
    return ["variable", "entity", "facet"]


def _observation_get_fixed(
    select: Sequence[str], *, all_dates: bool, domains: tuple[str, ...] | None
) -> list[tuple[str, str]]:
    """The query params every request of one GET observation read includes."""
    fixed = [("select", field) for field in select]
    if all_dates:
        fixed.append(("date", ""))
    if domains is not None:
        fixed.extend(("filter.domains", domain) for domain in domains)
    return fixed


def _pack_observation_query(
    stat_vars: Sequence[str],
    entities: Sequence[str],
    *,
    fixed: Sequence[tuple[str, str]],
    budget: int,
) -> list[tuple[list[str], list[str]]]:
    """Split a GET observation read into `(variables, entities)` groups whose encoded query
    string, with the `fixed` params, fits `budget` bytes. Every requested pair lands in exactly
    one group.

    Both lists go whole when they fit. Otherwise the cheaper list goes whole when it takes at
    most half the room, and the other is packed greedily into the rest. When neither fits in
    half, each is packed into half and every variable group meets every entity group.
    """
    room = budget - len(str(httpx.QueryParams(list(fixed))))
    var_costs = [_query_param_cost("variable.dcids", dcid) for dcid in stat_vars]
    entity_costs = [_query_param_cost("entity.dcids", dcid) for dcid in entities]
    var_total, entity_total = sum(var_costs), sum(entity_costs)
    if var_total + entity_total <= room:
        return [(list(stat_vars), list(entities))]
    if min(var_total, entity_total) <= room // 2:
        if var_total <= entity_total:
            var_groups = [list(stat_vars)]
            entity_groups = _pack_by_cost(entities, entity_costs, room - var_total)
        else:
            var_groups = _pack_by_cost(stat_vars, var_costs, room - entity_total)
            entity_groups = [list(entities)]
    else:
        var_groups = _pack_by_cost(stat_vars, var_costs, room // 2)
        entity_groups = _pack_by_cost(entities, entity_costs, room - room // 2)
    return [(var_group, entity_group) for var_group in var_groups for entity_group in entity_groups]


def _query_param_cost(key: str, value: str) -> int:
    """Encoded bytes one `key=value` pair adds to a query string, with its `&` separator."""
    return len(str(httpx.QueryParams([(key, value)]))) + 1


def _pack_by_cost(dcids: Sequence[str], costs: Sequence[int], room: int) -> list[list[str]]:
    """Pack dcids greedily in input order into groups whose summed cost fits `room`."""
    groups: list[list[str]] = []
    current: list[str] = []
    used = 0
    for dcid, cost in zip(dcids, costs, strict=True):
        if cost > room:
            raise ValueError(
                f"dcid {dcid!r} alone exceeds the observation GET URL budget "
                f"({cost} bytes against {room} bytes of room)"
            )
        if current and used + cost > room:
            groups.append(current)
            current, used = [], 0
        current.append(dcid)
        used += cost
    if current:
        groups.append(current)
    return groups
