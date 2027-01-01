"""Build and cache the schema document, the UN terms, the usage bodies and the node views.

Each body is encoded once in the models' field order, so two builds of one graph give the same bytes
and `ETag`. Builds run in single-flight caches: a request whose deadline passes gets a retryable
refusal while the flight runs on and stores its result.

Upstream refusals that would recur, such as a listing past its cap, are cached for a short time, so
a lasting fault does not cost one build per request. Other failed builds are not kept.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import NamedTuple

from dfo_apis.graph.config import (
    GRAPH_NODE_TIMEOUT_SECONDS,
    GRAPH_SCHEMA_CHECK_CONCURRENCY,
    SCHEMA_FLIGHT_TIMEOUT_SECONDS,
)
from dfo_apis.graph.operations.node import DcidTooLong
from dfo_apis.graph.operations.resolve import ResolveFailure, resolve_failure
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.deps import (
    GraphDeps,
    GraphDepsNotSet,
    NodeViews,
    log_queue_wait,
)
from dfo_apis.graph.schema.dataset_usage import (
    PROVENANCE_NODE_PROPERTIES,
    ProvenanceCoverage,
    build_usage,
)
from dfo_apis.graph.schema.node_view import NodeNotHeldError, NodeViewReader, build_node_view
from dfo_apis.graph.schema.node_view_models import SchemaNodeView
from dfo_apis.graph.schema.origin_usage import OriginUsageKey, UsageOrigin, build_origin_usage
from dfo_apis.graph.schema.schema_check import SchemaLookup
from dfo_apis.graph.schema.schema_document import (
    Schema,
    SchemaListingTruncatedError,
    SchemaNoDfoDeclarationError,
    build_schema,
)
from dfo_apis.graph.schema.schema_models import (
    DatasetUsage,
    SchemaDocument,
    SchemaTerms,
)
from dfo_apis.graph.schema.un_terms import (
    UnTermsListingEmptyError,
    UnTermsRateLimitedError,
    build_un_terms,
)
from dfo_apis.graph.wire.routing import DCID_MAX_LENGTH
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphNotAdvancingError,
    GraphReadError,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue, CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY, GenerationStamp
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache, WaitTimeout
from dfo_data_tools.platform.web.static_response import FrozenJSON, freeze_public_json

logger = logging.getLogger(__name__)

SCHEMA_RETRY_AFTER_SECONDS = 5
CHECK_BUSY_RETRY_AFTER_SECONDS = 1
"""A worker usually frees within a second."""

SCHEMA_GENERATION_WAIT_SECONDS = 3.0
"""Past this the stamp is unknown and the request builds a second entry under `UNKNOWN_KEY`, which
costs a whole build.
"""

GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS = 5
"""Used when a 429 from the graph named no `Retry-After` in seconds."""

SCHEMA_REFUSAL_TTL_SECONDS = 60.0
"""A momentarily empty or truncated listing refuses for this long, and a lasting fault costs one
build per window.
"""

_MAX_AGE_SECONDS = 300
_RATE_LIMITED = 429


class SchemaKey(NamedTuple):
    generation: str
    code_index: str
    origin_catalogue: str


@dataclass(frozen=True, slots=True)
class FrozenSchema:
    document: FrozenJSON
    terms: FrozenJSON
    generation: str | None
    lookup: SchemaLookup


@dataclass(frozen=True, slots=True)
class RefusedSchema:
    """A build refusal that the cache keeps for `ttl_s`. `error` makes a fresh exception for each
    request.
    """

    error: Callable[[], GraphReadError]
    ttl_s: float = SCHEMA_REFUSAL_TTL_SECONDS


type SchemaEntry = FrozenSchema | RefusedSchema


class SchemaBuildPending(Exception):
    """A request's deadline passed while the build runs on."""

    def __init__(self) -> None:
        super().__init__("the schema is still being built; retry")


class SchemaBuildExpired(Exception):
    """The build outlived its flight deadline, so it stored nothing."""

    def __init__(self) -> None:
        super().__init__("the schema build passed its deadline")


class SchemaCheckBusy(Exception):
    """Every check worker has a job."""

    def __init__(self) -> None:
        super().__init__(
            f"{GRAPH_SCHEMA_CHECK_CONCURRENCY} schema checks are already running; retry"
        )


class SchemaReadFailed(Exception):
    """A graph read of the build or of the check failed with `error`."""

    def __init__(self, error: GraphReadError) -> None:
        super().__init__(f"a schema graph read failed: {error}")
        self.error = error


class UnOriginNotServed(Exception):
    """The bound catalogue does not serve the UN origin, or the surface has no UN reader."""

    def __init__(self) -> None:
        super().__init__("this deployment does not serve the UN System Data Commons origin")


class OriginUsageNotServed(Exception):
    """The bound catalogue is not a loaded `CatalogueSnapshot`, so it has no tables to build from."""

    def __init__(self, origin: UsageOrigin) -> None:
        super().__init__(f"this deployment holds no origin catalogue to serve {origin} usage from")


UN_TERMS_KEY = "un_system"
type UnTermsEntry = FrozenJSON | RefusedSchema


class NodeViewKey(NamedTuple):
    """Each cache adds its deployment's generation stamp."""

    dcid: str
    origin_catalogue: str
    un_system_enabled: bool


NODE_VIEW_CACHE_SIZE = 2_000
NODE_VIEW_CACHE_BYTES = 64 * 1024 * 1024
"""A view has no fixed upper size, so the bound is bytes, identity and gzip together. A larger body
is served and not kept. The two caches must fit beside two origin catalogue builds in the
service's memory.
"""

NODE_VIEW_MISS_CACHE_SIZE = 1_000
"""Kept apart from the views, so made-up dcids evict no view."""

UN_NODE_VIEW_MISS_TTL_SECONDS = 300.0
"""The UN deployment serves no generation token, so a node it gains shows within this time."""

NODE_VIEW_FLIGHT_WORKERS = 4
"""A miss that finds every worker busy is refused."""


class NodeViewMiss(Enum):
    """A view's refusal, kept in a miss cache apart from the views. `NOT_HELD`: the deployment
    answered the dcid with no arc. `TOO_LARGE`: the centre's `->*` answered past
    `CENTRE_MAX_BYTES`, or a closure or chain edge read past `NODE_VIEW_MAX_BYTES`. `NOT_ADVANCING`: a paged read
    repeated its continuation token or continued after its page cap
    (`dfo_data_tools.datacommons.graph.errors.GraphNotAdvancingError`), which a retry pages the same way."""

    NOT_HELD = "not_held"
    TOO_LARGE = "too_large"
    NOT_ADVANCING = "not_advancing"


type NodeViewEntry = FrozenJSON | NodeViewMiss


class NodeViewTooLarge(Exception):
    """A read passed the view's byte cap, so the node has no view."""

    def __init__(self, dcid: str) -> None:
        super().__init__(f"a graph read for the view of {dcid!r} passed its byte cap")
        self.dcid = dcid


class NodeViewNotAdvancing(Exception):
    """A paged read repeated its continuation token or passed its page cap, so the node has no view."""

    def __init__(self, dcid: str) -> None:
        super().__init__(f"a paged graph read for the view of {dcid!r} did not advance")
        self.dcid = dcid


class NodeViewTimedOut(Exception):
    def __init__(self) -> None:
        super().__init__("the node view's graph reads passed their deadline; retry")


class UsageKey(NamedTuple):
    code_index: str
    coverage_build: str


def new_schema_cache[K, V](
    *,
    entries: int,
    executor: Executor,
    generation: GenerationProvider,
    clock: Callable[[], float] = time.monotonic,
) -> SingleFlightCache[K, V]:
    """Two schema entries let a request stamped with an unknown generation keep the entry of the
    known one.
    """
    return SingleFlightCache(
        maxsize=entries,
        flight_timeout_s=SCHEMA_FLIGHT_TIMEOUT_SECONDS,
        executor=executor,
        generation=generation,
        clock=clock,
    )


def _view_bytes(entry: NodeViewEntry) -> int:
    if isinstance(entry, NodeViewMiss):
        return 0
    return len(entry.identity) + len(entry.gzip or b"")


def new_node_view_cache(
    *, executor: Executor, generation: GenerationProvider
) -> SingleFlightCache[NodeViewKey, NodeViewEntry]:
    return SingleFlightCache(
        maxsize=NODE_VIEW_CACHE_SIZE,
        flight_timeout_s=GRAPH_NODE_TIMEOUT_SECONDS,
        executor=executor,
        generation=generation,
        weigh=_view_bytes,
        max_weight=NODE_VIEW_CACHE_BYTES,
    )


def new_node_view_miss_cache(
    *, generation: GenerationProvider, ttl_s: float | None = None
) -> SingleFlightCache[NodeViewKey, NodeViewMiss]:
    """Refusals join it by `offer`, so it does not need an executor."""

    def ttl(stamp: GenerationStamp) -> float:
        return stamp.max_age_s if ttl_s is None else ttl_s

    return SingleFlightCache(
        maxsize=NODE_VIEW_MISS_CACHE_SIZE,
        flight_timeout_s=GRAPH_NODE_TIMEOUT_SECONDS,
        generation=generation,
        ttl_for_stamp=ttl,
    )


def _entry_ttl(entry: SchemaEntry | UnTermsEntry) -> float | None:
    return entry.ttl_s if isinstance(entry, RefusedSchema) else None


def freeze(model: SchemaDocument | SchemaTerms | DatasetUsage | SchemaNodeView) -> FrozenJSON:
    return freeze_public_json(model.model_dump(mode="json"), max_age=_MAX_AGE_SECONDS)


def _request_deadline(seconds: float | None = None) -> float:
    return time.monotonic() + (GRAPH_NODE_TIMEOUT_SECONDS if seconds is None else seconds)


def _build_entry(
    deps: GraphDeps,
    *,
    code_index: CodeIndex,
    catalogue: Catalogue,
    generation: str | None,
    deadline: float,
) -> SchemaEntry:
    """Under an unknown generation a refusal is raised and not kept."""
    try:
        schema = build_schema(
            reader=deps.graph,
            code_index=code_index,
            catalogue=catalogue,
            generation=generation,
            deadline=deadline,
        )
    except SchemaListingTruncatedError as exc:
        if generation is None:
            raise
        return RefusedSchema(error=partial(SchemaListingTruncatedError, str(exc)))
    except SchemaNoDfoDeclarationError as exc:
        if generation is None:
            raise
        return RefusedSchema(error=partial(SchemaNoDfoDeclarationError, exc.node_count))
    return freeze_schema(schema)


def freeze_schema(schema: Schema) -> FrozenSchema:
    started = time.monotonic()
    document = freeze(schema.document)
    document_at = time.monotonic()
    terms = freeze(schema.terms)
    ended = time.monotonic()
    logger.info(
        "schema encode took %d ms: document %d ms %d bytes; terms %d ms %d bytes",
        round((ended - started) * 1_000),
        round((document_at - started) * 1_000),
        len(document.identity),
        round((ended - document_at) * 1_000),
        len(terms.identity),
    )
    return FrozenSchema(
        document=document,
        terms=terms,
        generation=schema.document.generation,
        lookup=SchemaLookup.of(
            schema.document,
            unresolved_types=schema.unresolved_types,
            unresolved_parents=schema.unresolved_parents,
            unresolved_ranges=schema.unresolved_ranges,
            unresolved_domains=schema.unresolved_domains,
            absent=schema.absent,
            closed_ranges=schema.closed_ranges,
        ),
    )


async def frozen_schema(deps: GraphDeps, *, code_index: CodeIndex, deadline: float) -> FrozenSchema:
    """The generation is refreshed first, so the stamp is fresh after an idle gap.

    Raises:
        SchemaReadFailed: the build failed, or the entry keeps its refusal.
    """
    await deps.generation.refresh_if_stale(timeout_s=SCHEMA_GENERATION_WAIT_SECONDS)
    token = deps.generation.stamp().token
    catalogue = current_catalogue()
    key = SchemaKey(
        generation=token if token is not None else UNKNOWN_KEY,
        code_index=code_index.stamp.content_hash,
        origin_catalogue=catalogue.build_id,
    )

    def build(_keys: list[SchemaKey], flight_deadline: float) -> dict[SchemaKey, SchemaEntry]:
        entry = _build_entry(
            deps,
            code_index=code_index,
            catalogue=catalogue,
            generation=token,
            deadline=flight_deadline,
        )
        return {key: entry}

    try:
        found = await deps.schema.aget_or_fetch_many(
            [key], log_queue_wait(build), deadline=deadline, value_ttl=_entry_ttl
        )
    except WaitTimeout:
        raise SchemaBuildPending() from None
    except TimeoutError as exc:
        raise SchemaBuildExpired() from exc
    except GraphReadError as exc:
        raise SchemaReadFailed(exc) from exc
    entry = found[key]
    if isinstance(entry, RefusedSchema):
        raise SchemaReadFailed(entry.error())
    return entry


class SchemaReadKind(Enum):
    RATE_LIMITED = "rate_limited"
    EMPTY_LISTING = "empty_listing"
    TRUNCATED = "truncated"
    MISSING_DFO = "missing_dfo"
    DEADLINE = "deadline"
    UPSTREAM_CLIENT = "upstream_client"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"


def schema_read_kind(error: GraphReadError) -> SchemaReadKind:
    if error.upstream_status == 429:
        return SchemaReadKind.RATE_LIMITED
    if isinstance(error, UnTermsListingEmptyError):
        return SchemaReadKind.EMPTY_LISTING
    if isinstance(error, SchemaListingTruncatedError):
        return SchemaReadKind.TRUNCATED
    if isinstance(error, SchemaNoDfoDeclarationError):
        return SchemaReadKind.MISSING_DFO
    match resolve_failure(error):
        case ResolveFailure.DEADLINE:
            return SchemaReadKind.DEADLINE
        case ResolveFailure.UPSTREAM_CLIENT:
            return SchemaReadKind.UPSTREAM_CLIENT
        case _:
            return SchemaReadKind.UPSTREAM_UNAVAILABLE


def schema_failure(
    exc: BaseException,
) -> (
    SchemaBuildPending
    | SchemaCheckBusy
    | UnOriginNotServed
    | OriginUsageNotServed
    | NodeNotHeldError
    | NodeViewTooLarge
    | NodeViewNotAdvancing
    | NodeViewTimedOut
    | SchemaBuildExpired
    | SchemaReadFailed
    | None
):
    if isinstance(
        exc,
        SchemaBuildPending
        | SchemaCheckBusy
        | UnOriginNotServed
        | OriginUsageNotServed
        | NodeNotHeldError
        | NodeViewTooLarge
        | NodeViewNotAdvancing
        | NodeViewTimedOut
        | SchemaBuildExpired
        | SchemaReadFailed,
    ):
        return exc
    return None


def _freeze_usage(
    reader: GraphNodeReader,
    *,
    code_index: CodeIndex,
    coverage: ProvenanceCoverage,
    deadline: float,
) -> FrozenJSON:
    nodes = reader.node_arcs_many(
        sorted(code_index.variables_by_provenance),
        properties=PROVENANCE_NODE_PROPERTIES,
        individual_probe_budget=None,
        deadline=deadline,
    )
    return freeze(build_usage(code_index=code_index, coverage=coverage, nodes=nodes))


async def _frozen_usage(deps: GraphDeps) -> FrozenJSON:
    """Raises:
    SchemaBuildPending: the request's wait passed while the build runs on.
    SchemaBuildExpired: the build outlived its flight deadline.
    SchemaReadFailed: the Provenance node read failed.
    """
    await deps.generation.refresh_if_stale()
    code_index = get_index()
    snapshot = deps.coverage.snapshot()
    key = UsageKey(
        code_index=code_index.stamp.content_hash, coverage_build=snapshot.manifest.build_id
    )

    def build(_keys: list[UsageKey], flight_deadline: float) -> dict[UsageKey, FrozenJSON]:
        frozen = _freeze_usage(
            deps.graph, code_index=code_index, coverage=snapshot.index, deadline=flight_deadline
        )
        return {key: frozen}

    try:
        found = await deps.dataset_usage.aget_or_fetch_many(
            [key], build, deadline=_request_deadline()
        )
    except WaitTimeout:
        raise SchemaBuildPending() from None
    except TimeoutError as exc:
        raise SchemaBuildExpired() from exc
    except GraphReadError as exc:
        raise SchemaReadFailed(exc) from exc
    return found[key]


async def frozen_un_terms(deps: GraphDeps, *, deadline: float | None = None) -> FrozenJSON:
    """Once a body has been served, a miss or failed build answers the previous body at once, so the
    UTC rollover refuses no request.

    Raises:
        UnOriginNotServed: the UN origin is not served.
        SchemaBuildPending: the request's wait passed while the build runs on.
        SchemaBuildExpired: the build outlived its flight deadline.
        SchemaReadFailed: a listing failed, or the entry keeps the build's refusal.
    """
    catalogue = current_catalogue()
    un_terms = deps.un_terms
    # This client goes straight to the UN deployment, past the origin client's own check of the
    # gate.
    if un_terms is None or not catalogue.un_system_enabled:
        raise UnOriginNotServed()

    def build(_keys: list[str], flight_deadline: float) -> dict[str, UnTermsEntry]:
        try:
            terms = build_un_terms(
                reader=un_terms.reader,
                catalogue=catalogue,
                deadline=flight_deadline,
                stop=un_terms.stop,
            )
        except SchemaListingTruncatedError as exc:
            refusal = RefusedSchema(error=partial(SchemaListingTruncatedError, str(exc)))
        except UnTermsListingEmptyError as exc:
            refusal = _retry_refusal(
                partial(UnTermsListingEmptyError, exc.kind), ttl_s=SCHEMA_REFUSAL_TTL_SECONDS
            )
        except UnTermsRateLimitedError as exc:
            refusal = _retry_refusal(
                partial(UnTermsRateLimitedError, str(exc)),
                ttl_s=max(SCHEMA_REFUSAL_TTL_SECONDS, exc.retry_after or 0.0),
            )
        else:
            return {UN_TERMS_KEY: freeze(terms)}
        return {UN_TERMS_KEY: refusal}

    previous = un_terms.served
    if previous is not None:
        wait_until = time.monotonic()
    else:
        wait_until = deadline if deadline is not None else _request_deadline()
    try:
        found = await un_terms.cache.aget_or_fetch_many(
            [UN_TERMS_KEY], build, deadline=wait_until, value_ttl=_entry_ttl
        )
    except WaitTimeout:
        if previous is not None:
            return previous
        raise SchemaBuildPending() from None
    except (TimeoutError, GraphReadError) as exc:
        if previous is not None:
            logger.warning("UN terms build failed, serving the previous body: %s", exc)
            return previous
        if isinstance(exc, GraphReadError):
            raise SchemaReadFailed(exc) from exc
        raise SchemaBuildExpired() from exc
    entry = found[UN_TERMS_KEY]
    if isinstance(entry, RefusedSchema):
        if previous is not None:
            return previous
        raise SchemaReadFailed(entry.error())
    un_terms.served = entry
    return entry


def _retry_refusal(error: Callable[[], GraphReadError], *, ttl_s: float) -> RefusedSchema:
    """`retry_after` is the seconds left until a request builds again, one at least."""
    retry_at = time.monotonic() + ttl_s

    def make() -> GraphReadError:
        made = error()
        made.retry_after = max(1.0, retry_at - time.monotonic())
        return made

    return RefusedSchema(error=make, ttl_s=ttl_s)


async def warm_un_terms(deps: GraphDeps, *, timeout_s: float) -> None:
    """A failure or an unfinished build logs and returns."""
    if deps.un_terms is None or not current_catalogue().un_system_enabled:
        return
    started = time.monotonic()
    try:
        async with asyncio.timeout(timeout_s):
            await frozen_un_terms(deps, deadline=started + timeout_s)
    except (TimeoutError, SchemaBuildPending):
        logger.warning(
            "UN terms warm-up did not finish within %.0f s; the first request waits for it",
            timeout_s,
        )
    except Exception:
        logger.warning("UN terms warm-up failed", exc_info=True)
    else:
        logger.info("UN terms warm-up built in %.2f s", time.monotonic() - started)


def _freeze_origin_usage(
    catalogue: CatalogueSnapshot, key: OriginUsageKey, *, deadline: float
) -> FrozenJSON:
    """Raises:
    TimeoutError: `deadline` passed before the encoding.
    """
    started = time.monotonic()
    usage = build_origin_usage(catalogue, key.origin)
    built = time.monotonic()
    if built >= deadline:
        raise TimeoutError(f"the {key.origin} usage build outlived its flight deadline")
    frozen = freeze(usage)
    ended = time.monotonic()
    logger.info(
        "origin usage %s under catalogue %s and content key %s took %d ms: build %d ms; "
        "encode %d ms %d bytes",
        key.origin,
        catalogue.build_id,
        key.release,
        round((ended - started) * 1_000),
        round((built - started) * 1_000),
        round((ended - built) * 1_000),
        len(frozen.identity),
    )
    return frozen


async def _frozen_origin_usage(deps: GraphDeps, origin: UsageOrigin) -> FrozenJSON:
    """The build ignores the request's source scope and reads the release of the request that starts
    it.

    Raises:
        UnOriginNotServed: `origin` is the UN System and the catalogue does not serve it.
        OriginUsageNotServed: the catalogue has no tables to build from.
        SchemaBuildPending: the request's wait passed while the build runs on.
        SchemaBuildExpired: the build outlived its flight deadline.
    """
    catalogue = current_catalogue()
    if origin == "un_system" and not catalogue.un_system_enabled:
        raise UnOriginNotServed()
    if not isinstance(catalogue, CatalogueSnapshot):
        raise OriginUsageNotServed(origin)
    key = OriginUsageKey(origin=origin, release=served_content_key())

    def build(
        _keys: list[OriginUsageKey], flight_deadline: float
    ) -> dict[OriginUsageKey, FrozenJSON]:
        return {key: _freeze_origin_usage(catalogue, key, deadline=flight_deadline)}

    try:
        found = await deps.origin_usage.aget_or_fetch_many(
            [key], build, deadline=_request_deadline()
        )
    except WaitTimeout:
        raise SchemaBuildPending() from None
    except TimeoutError as exc:
        raise SchemaBuildExpired() from exc
    return found[key]


@dataclass(frozen=True, slots=True)
class _ViewSide:
    reader: NodeViewReader
    cache: SingleFlightCache[NodeViewKey, NodeViewEntry]
    misses: SingleFlightCache[NodeViewKey, NodeViewMiss]


def _un_side(views: NodeViews, catalogue: Catalogue) -> _ViewSide | None:
    if (
        views.un_reader is None
        or views.un is None
        or views.un_misses is None
        or not catalogue.un_system_enabled
    ):
        return None
    return _ViewSide(reader=views.un_reader, cache=views.un, misses=views.un_misses)


def _refuse(miss: NodeViewMiss, dcid: str) -> Exception:
    if miss is NodeViewMiss.TOO_LARGE:
        return NodeViewTooLarge(dcid)
    if miss is NodeViewMiss.NOT_ADVANCING:
        return NodeViewNotAdvancing(dcid)
    return NodeNotHeldError(dcid)


def _not_advancing(exc: BaseException) -> bool:
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, GraphNotAdvancingError):
            return True
        cause = cause.__cause__
    return False


async def _node_view_from(
    views: NodeViews,
    side: _ViewSide,
    *,
    key: NodeViewKey,
    catalogue: Catalogue,
    generation: str | None,
    deadline: float,
) -> FrozenJSON:
    """Raises:
    NodeNotHeldError: `side.reader` has no such node.
    NodeViewTooLarge, NodeViewNotAdvancing, NodeViewTimedOut: the view cannot be built.
    SchemaReadFailed: a read failed.
    DcpExecutorSaturated: every flight worker is busy.
    """
    if (miss := side.misses.cached_many([key]).get(key)) is not None:
        raise _refuse(miss, key.dcid)
    stamp_key = side.misses.stamp_key()

    def build(_keys: list[NodeViewKey], flight_deadline: float) -> dict[NodeViewKey, NodeViewEntry]:
        try:
            view = build_node_view(
                key.dcid,
                reader=side.reader,
                catalogue=catalogue,
                generation=generation,
                executor=views.reads,
                deadline=flight_deadline,
            )
        except NodeNotHeldError:
            return {key: NodeViewMiss.NOT_HELD}
        except GraphCapExceededError:
            return {key: NodeViewMiss.TOO_LARGE}
        except GraphReadError as exc:
            if _not_advancing(exc):
                logger.info("node view of %r: a paged read did not advance: %s", key.dcid, exc)
                return {key: NodeViewMiss.NOT_ADVANCING}
            raise
        return {key: freeze(view)}

    try:
        found = await side.cache.aget_or_fetch_many(
            [key],
            log_queue_wait(build),
            deadline=deadline,
            is_cacheable=lambda entry: not isinstance(entry, NodeViewMiss),
        )
    except TimeoutError as exc:
        raise NodeViewTimedOut() from exc
    except GraphReadError as exc:
        raise SchemaReadFailed(exc) from exc
    entry = found[key]
    if isinstance(entry, NodeViewMiss):
        side.misses.offer(key, entry, stamp_key=stamp_key)
        raise _refuse(entry, key.dcid)
    return entry


async def frozen_node_view(deps: GraphDeps, dcid: str) -> FrozenJSON:
    """A UN id is read from the UN deployment. Any other id is read from the mixer, and from the UN
    deployment when the mixer has no such node and the UN origin is served.

    Raises:
        DcidTooLong, GraphDepsNotSet, UnOriginNotServed, NodeNotHeldError, NodeViewTimedOut,
        SchemaReadFailed, DcpExecutorSaturated
    """
    if len(dcid) > DCID_MAX_LENGTH:
        raise DcidTooLong(len(dcid))
    views = deps.node_views
    if views is None:
        raise GraphDepsNotSet()
    deadline = _request_deadline()
    catalogue = current_catalogue()
    key = NodeViewKey(
        dcid=dcid,
        origin_catalogue=catalogue.build_id,
        un_system_enabled=catalogue.un_system_enabled,
    )
    un = _un_side(views, catalogue)
    if not is_un_dcid(dcid):
        await deps.generation.refresh_if_stale()
        mixer = _ViewSide(reader=views.mixer, cache=views.base, misses=views.base_misses)
        try:
            return await _node_view_from(
                views,
                mixer,
                key=key,
                catalogue=catalogue,
                generation=deps.generation.stamp().token,
                deadline=deadline,
            )
        except NodeNotHeldError:
            if un is None:
                raise
    elif un is None:
        raise UnOriginNotServed()
    return await _node_view_from(
        views, un, key=key, catalogue=catalogue, generation=None, deadline=deadline
    )


async def warm_schema(deps: GraphDeps, *, timeout_s: float) -> None:
    """A build still running at `timeout_s` runs on and lands for the request that joins it. A
    failure logs and returns.
    """
    started = time.monotonic()
    try:
        async with asyncio.timeout(timeout_s):
            await frozen_schema(deps, code_index=get_index(), deadline=started + timeout_s)
    except (TimeoutError, SchemaBuildPending):
        logger.warning(
            "Graph schema warm-up did not finish within %.0f s; the first request waits for it",
            timeout_s,
        )
    except Exception:
        logger.warning("Graph schema warm-up failed", exc_info=True)
    else:
        logger.info("Graph schema warm-up built in %.2f s", time.monotonic() - started)
