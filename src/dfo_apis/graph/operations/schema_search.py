"""Find the graph nodes a search box query reaches.

Legs run at once under one cap from the request's start: a dcid read, the entity resolver, and one
indicator resolve per origin. Hits come in that order, each ref once. A failed leg is named in
`unavailable` and the rest still answer. Only an answer with no unavailable source is cached.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, NamedTuple, Protocol

from cachetools import TLRUCache
from pydantic import StringConstraints

from dfo_apis.graph.nodes.resolve_models import RESOLVE_TEXT_MAX_LENGTH, GraphResolveRequest
from dfo_apis.graph.operations.resolve import run_resolve
from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    DcpReadExecutor,
    GraphDeps,
    run_dcp_read,
)
from dfo_apis.graph.schema.node_view import CENTRE_MAX_BYTES, NodeViewReader
from dfo_apis.graph.schema.schema_document import declared_by, resolved_entry
from dfo_apis.graph.schema.schema_models import (
    SEARCH_QUERY_MAX_LENGTH,
    DeclaredBy,
    SchemaSearch,
    SchemaSearchHit,
    SearchSource,
)
from dfo_apis.graph.wire.routing import DCID_PATTERN
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.datacommons.graph.wire.records import ArcTarget
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    IndicatorCandidate,
    is_un_dcid,
    parse_indicator_candidates,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key

logger = logging.getLogger(__name__)

SCHEMA_SEARCH_LEG_SECONDS = 6.0
"""The website's proxy sets no timeout, so the search box's caller should give up no sooner than 10
s.
"""

SCHEMA_SEARCH_TIMEOUT_SECONDS = 8.0
"""The time past the legs' cap is left for the label reads."""

SCHEMA_SEARCH_WORKERS = 16
"""One request uses at most three workers at once, so about five slow searches fill them."""

SCHEMA_SEARCH_CACHE_SIZE = 512
SCHEMA_SEARCH_NAME_LEGS = 1
"""Resolvekit has one worker and the DCP-read executor is shared, so resolve and node routes keep
the rest.
"""

INDICATOR_CANDIDATES = 10
SCHEMA_SEARCH_SCORE_FLOOR = 0.60
"""On the dev graph unrelated `StatVar`s score below 0.60 and related ones above it."""

_STATVAR = "StatisticalVariable"
_HIT_PROPERTIES = ("name", "typeOf")
_TYPE_OF = "typeOf"
_RATE_LIMITED = 429
_DCID = re.compile(DCID_PATTERN)

# Failures met in normal running are logged without a traceback.
_EXPECTED_FAILURES: tuple[type[Exception], ...] = (
    TimeoutError,
    DcpExecutorSaturated,
    GraphReadError,
    # A resolve answer whose shape the parser refuses.
    ValueError,
)

type SearchQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=SEARCH_QUERY_MAX_LENGTH),
]


class IndicatorResolver(Protocol):
    def resolve_indicators(
        self, query: str, *, target: str, un: bool = False, deadline: float | None = None
    ) -> dict: ...


class SearchKey(NamedTuple):
    """`ttu_from_stamp_key` reads the first member."""

    stamp: str
    un_stamp: str | None
    release: str
    origin_catalogue: str
    un_system_enabled: bool
    query: str
    base: bool
    un: bool


class SchemaSearchCache:
    """One lock covers every operation, since the generation provider calls `stats` and `clear` on
    its refresh thread.
    """

    def __init__(
        self,
        *,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        maxsize: int = SCHEMA_SEARCH_CACHE_SIZE,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        self._entries: TLRUCache[SearchKey, SchemaSearch] = TLRUCache(
            maxsize=maxsize, ttu=ttu_from_stamp_key, timer=timer
        )
        self._generation = generation
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, key: SearchKey) -> SchemaSearch | None:
        with self._lock:
            found = self._entries.get(key)
            if found is None:
                self._misses += 1
            else:
                self._hits += 1
            return found

    def put(self, key: SearchKey, answer: SchemaSearch) -> None:
        if self._generation.stamp().key != key.stamp:
            return
        with self._lock:
            self._entries[key] = answer

    def stats(self) -> Mapping[str, int]:
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "entries": len(self._entries)}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


@dataclass(frozen=True, slots=True)
class SchemaSearchDeps:
    """The cache uses the UN deployment's generation for results from that deployment."""

    indicators: IndicatorResolver | None
    executor: DcpReadExecutor
    cache: SchemaSearchCache
    un_generation: GenerationProvider
    names: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(SCHEMA_SEARCH_NAME_LEGS)
    )


def new_search_executor() -> DcpReadExecutor:
    return DcpReadExecutor(
        max_workers=SCHEMA_SEARCH_WORKERS, thread_name_prefix="graph-schema-search"
    )


class SchemaSearchUnavailable(Exception):
    def __init__(self, legs: Sequence[SearchSource]) -> None:
        super().__init__(f"no search leg answered ({', '.join(legs)}); retry")


class SchemaSearchRateLimited(Exception):
    """`retry_after` is the longest the answers named, `None` where none named one."""

    def __init__(self, retry_after: float | None) -> None:
        super().__init__("the graph is limiting the rate of reads; retry")
        self.retry_after = retry_after


class _LegUnavailable(Exception):
    """A leg the surface cannot run."""


@dataclass(frozen=True, slots=True)
class _Facts:
    label: str | None
    types: list[str]
    declared_by: DeclaredBy | None


@dataclass(frozen=True, slots=True)
class _Readers:
    mixer: NodeViewReader
    un: NodeViewReader | None


type _Entry = Mapping[str, Sequence[ArcTarget]]


def _facts(dcid: str, entry: _Entry, catalogue: Catalogue) -> _Facts:
    type_targets = entry.get(_TYPE_OF, ())
    provenances = {p for target in type_targets for p in target.provenances}
    return _Facts(
        label=display_name((target.value for target in entry.get("name", ())), dcid),
        types=sorted({target.value for target in type_targets}),
        declared_by=declared_by(provenances, catalogue=catalogue) if provenances else None,
    )


def _read_facts(
    reader: NodeViewReader, dcids: Sequence[str], *, catalogue: Catalogue, deadline: float
) -> dict[str, _Facts]:
    """Each empty result is retried alone."""
    if not dcids:
        return {}
    entries = reader.node_arc_targets_many(
        dcids, properties=_HIT_PROPERTIES, individual_probe_budget=None, deadline=deadline
    )
    return {
        dcid: _facts(dcid, entry, catalogue) for dcid, entry in entries.items() if entry is not None
    }


def _held_facts(
    reader: NodeViewReader, dcid: str, *, catalogue: Catalogue, deadline: float
) -> _Facts | None:
    """A node with no `name` or `typeOf` is read again for every outgoing arc, as the node view
    finds it.

    Raises:
        GraphCapExceededError: that read passed its cap, where the node view refuses too.
    """
    found = _read_facts(reader, [dcid], catalogue=catalogue, deadline=deadline).get(dcid)
    if found is not None:
        return found
    arcs = reader.node_all_arc_targets_many([dcid], max_bytes=CENTRE_MAX_BYTES, deadline=deadline)
    if resolved_entry(arcs.get(dcid)) is None:
        return None
    return _Facts(label=None, types=[], declared_by=None)


def _read_dcid(
    readers: _Readers, dcid: str, *, catalogue: Catalogue, deadline: float
) -> _Facts | None:
    if is_un_dcid(dcid):
        if readers.un is None:
            return None
        return _held_facts(readers.un, dcid, catalogue=catalogue, deadline=deadline)
    held = _held_facts(readers.mixer, dcid, catalogue=catalogue, deadline=deadline)
    if held is not None or readers.un is None:
        return held
    return _held_facts(readers.un, dcid, catalogue=catalogue, deadline=deadline)


def _kept_candidates(body: dict) -> list[IndicatorCandidate]:
    candidates = parse_indicator_candidates(body, skip_invalid=True)
    kept = [
        c
        for c in candidates
        if c.score >= SCHEMA_SEARCH_SCORE_FLOOR and (not c.types or _STATVAR in c.types)
    ]
    return kept[:INDICATOR_CANDIDATES]


def _resolve_candidates(
    indicators: IndicatorResolver, query: str, *, target: str, un: bool, deadline: float
) -> list[IndicatorCandidate]:
    body = indicators.resolve_indicators(query, target=target, un=un, deadline=deadline)
    return _kept_candidates(body)


async def _within[R](awaitable: Awaitable[R], deadline: float) -> R:
    async with asyncio.timeout(max(0.0, deadline - time.monotonic())):
        return await awaitable


def _log_failure(what: str, query: str, exc: Exception) -> None:
    expected = isinstance(exc, (*_EXPECTED_FAILURES, _LegUnavailable))
    logger.warning(
        "schema search %s failed for %r: %r", what, query, exc, exc_info=None if expected else exc
    )


def _rate_limited(exc: Exception) -> bool:
    return isinstance(exc, GraphReadError) and exc.upstream_status == _RATE_LIMITED


@dataclass(slots=True)
class _Leg:
    source: SearchSource
    run: Callable[[], Awaitable[list[SchemaSearchHit]]]


@dataclass(frozen=True, slots=True)
class _HitFacts:
    found: dict[str, _Facts]
    checked: frozenset[str]
    answered: bool


async def _read_hit_facts(
    search: SchemaSearchDeps,
    readers: _Readers,
    refs: Sequence[str],
    *,
    query: str,
    catalogue: Catalogue,
    deadline: float,
) -> _HitFacts:
    """A read that fails leaves its refs unchecked, and the other read's facts stand."""
    batches: list[tuple[NodeViewReader, list[str]]] = [
        (readers.mixer, [ref for ref in refs if not is_un_dcid(ref)])
    ]
    if readers.un is not None:
        batches.append((readers.un, [ref for ref in refs if is_un_dcid(ref)]))
    batches = [(reader, part) for reader, part in batches if part]
    outcomes = await asyncio.gather(
        *(
            _within(
                run_dcp_read(
                    search.executor,
                    _read_facts,
                    reader,
                    part,
                    catalogue=catalogue,
                    deadline=deadline,
                ),
                deadline,
            )
            for reader, part in batches
        ),
        return_exceptions=True,
    )
    found: dict[str, _Facts] = {}
    checked: set[str] = set()
    answered = True
    for (_, part), outcome in zip(batches, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            if not isinstance(outcome, Exception):
                raise outcome
            _log_failure("label read", query, outcome)
            answered = False
            continue
        found |= outcome
        checked.update(part)
    return _HitFacts(found=found, checked=frozenset(checked), answered=answered)


def _with_facts(
    hits: Mapping[str, SchemaSearchHit], facts: _HitFacts
) -> dict[str, SchemaSearchHit]:
    """An indicator hit that an answering read did not find is dropped."""
    kept: dict[str, SchemaSearchHit] = {}
    for ref, hit in hits.items():
        found = facts.found.get(ref)
        dead = found is None or (not hit.types and _STATVAR not in found.types)
        if hit.via == "indicator" and ref in facts.checked and dead:
            continue
        if found is not None and hit.via != "dcid":
            hit = hit.model_copy(
                update={
                    "label": found.label or hit.label,
                    "types": found.types or hit.types,
                    "declared_by": found.declared_by,
                }
            )
        kept[ref] = hit
    return kept


async def _search(
    deps: GraphDeps,
    search: SchemaSearchDeps,
    policy: MembershipPolicy | None,
    query: str,
    *,
    base: bool,
    un: bool,
    started: float,
) -> SchemaSearch:
    """Raises:
    SchemaSearchRateLimited: every leg failed, each on a graph read answered HTTP 429.
    SchemaSearchUnavailable: every leg failed.
    """
    leg_deadline = started + SCHEMA_SEARCH_LEG_SECONDS
    deadline = started + SCHEMA_SEARCH_TIMEOUT_SECONDS
    catalogue = current_catalogue()
    reads_un = un and catalogue.un_system_enabled
    views = deps.node_views
    readers = (
        None
        if views is None
        else _Readers(mixer=views.mixer, un=views.un_reader if reads_un else None)
    )

    async def dcid_leg() -> list[SchemaSearchHit]:
        if readers is None:
            raise _LegUnavailable("the surface has no node view reader")
        facts = await run_dcp_read(
            search.executor,
            _read_dcid,
            readers,
            query,
            catalogue=catalogue,
            deadline=leg_deadline,
        )
        if facts is None:
            return []
        return [
            SchemaSearchHit(
                ref=query,
                label=facts.label,
                types=facts.types,
                declared_by=facts.declared_by,
                via="dcid",
                score=None,
            )
        ]

    async def names_leg() -> list[SchemaSearchHit]:
        async with search.names:
            response = await run_resolve(
                deps,
                GraphResolveRequest(texts=[query]),
                policy=policy,
                deadline=leg_deadline,
                near_matches=False,
            )
        (result,) = response.results
        if result.status == "resolved" and result.entity is not None:
            entities = [result.entity]
        elif result.status == "ambiguous":
            entities = result.candidates or []
        else:
            entities = []
        return [
            SchemaSearchHit(
                ref=e.ref, label=e.label, types=[], declared_by=None, via="name", score=None
            )
            for e in entities
        ]

    def indicator_leg(
        *, target: str, un_deployment: bool
    ) -> Callable[[], Awaitable[list[SchemaSearchHit]]]:
        async def run() -> list[SchemaSearchHit]:
            if search.indicators is None:
                raise _LegUnavailable("the surface has no indicator resolver")
            candidates = await run_dcp_read(
                search.executor,
                _resolve_candidates,
                search.indicators,
                query,
                target=target,
                un=un_deployment,
                deadline=leg_deadline,
            )
            return [
                SchemaSearchHit(
                    ref=c.dcid,
                    label=None,
                    types=[_STATVAR] if c.types else [],
                    declared_by=None,
                    via="indicator",
                    score=c.score,
                )
                for c in candidates
            ]

        return run

    legs: list[_Leg] = []
    if _DCID.fullmatch(query):
        legs.append(_Leg(source="dcid", run=dcid_leg))
    if len(query) <= RESOLVE_TEXT_MAX_LENGTH:
        legs.append(_Leg(source="names", run=names_leg))
    legs.append(_Leg(source="dfo", run=indicator_leg(target="custom_only", un_deployment=False)))
    if base:
        legs.append(_Leg(source="base", run=indicator_leg(target="base_only", un_deployment=False)))
    if reads_un:
        legs.append(
            _Leg(
                source="un_system",
                run=indicator_leg(target="custom_only", un_deployment=True),
            )
        )

    outcomes = await asyncio.gather(
        *(_within(leg.run(), leg_deadline) for leg in legs), return_exceptions=True
    )
    found: list[SchemaSearchHit] = []
    scored: list[tuple[float, SchemaSearchHit]] = []
    unavailable: list[SearchSource] = []
    failures: list[Exception] = []
    for leg, outcome in zip(legs, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            if not isinstance(outcome, Exception):
                raise outcome
            _log_failure(f"leg {leg.source}", query, outcome)
            unavailable.append(leg.source)
            failures.append(outcome)
            continue
        for hit in outcome:
            if hit.score is None:
                found.append(hit)
            else:
                scored.append((hit.score, hit))
    if len(failures) == len(legs):
        if all(_rate_limited(exc) for exc in failures):
            waits = [
                exc.retry_after
                for exc in failures
                if isinstance(exc, GraphReadError) and exc.retry_after is not None
            ]
            raise SchemaSearchRateLimited(max(waits, default=None))
        raise SchemaSearchUnavailable(unavailable)

    # `sorted` is stable, so tied scores keep leg order and then the resolver's.
    found.extend(hit for _, hit in sorted(scored, key=lambda pair: -pair[0]))
    hits: dict[str, SchemaSearchHit] = {}
    for hit in found:
        kept = hits.get(hit.ref)
        if kept is None:
            hits[hit.ref] = hit
        elif hit.types and not kept.types:
            # Every source identifies the same node, so a later type applies to the kept hit, and
            # the graph check does not drop it as untyped.
            hits[hit.ref] = kept.model_copy(update={"types": hit.types})

    unread = [ref for ref, hit in hits.items() if hit.via != "dcid"]
    if unread:
        if readers is None:
            unavailable.append("labels")
        else:
            facts = await _read_hit_facts(
                search, readers, unread, query=query, catalogue=catalogue, deadline=deadline
            )
            hits = _with_facts(hits, facts)
            if not facts.answered:
                unavailable.append("labels")
    return SchemaSearch(query=query, hits=list(hits.values()), unavailable=unavailable)


def schema_search_failure(
    exc: BaseException,
) -> SchemaSearchRateLimited | SchemaSearchUnavailable | None:
    if isinstance(exc, SchemaSearchRateLimited | SchemaSearchUnavailable):
        return exc
    return None
