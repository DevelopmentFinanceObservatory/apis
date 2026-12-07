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

import contextlib
import contextvars
import json
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter
from types import MappingProxyType
from typing import Final, Literal, Self

import cachetools
import httpx

from dfo_data_tools.datacommons.graph.errors import (
    CapErrorFactory,
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
    ReadErrorFactory,
)
from dfo_data_tools.datacommons.graph.presence import presence_is_checked
from dfo_data_tools.datacommons.graph.read_tally import (
    note_answered,
    note_probe,
    note_sent,
    note_unread,
)
from dfo_data_tools.datacommons.graph.visible_arcs import dfo_visible
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth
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
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache, WaitTimeout
from dfo_data_tools.platform.telemetry.timings import count

logger = logging.getLogger(__name__)

_TOKEN_HEADER = "x-graph-token"
# The request extension `_count_request` stamps with the `perf_counter` time it sent the request,
# a clock kept apart from the `time.monotonic` deadlines.
_SENT_AT = "dfo_sent_at"
# The request extension `_count_request` stamps with the read tally and phase it counted the
# request on (`read_tally.note_sent`), for `_log_response` to add its time to.
_TALLIED = "dfo_read_tally"
NODE_PATH: Final[str] = "/v2/node"

NAME_ARC: Final[str] = "->[name]"
"""The property spec that reads a node's `name` arc alone, as `_arc_spec` writes it."""
_OBSERVATION_PATH = "/v2/observation"
_RESOLVE_PATH = "/v2/resolve"
_DEADLINE_EXCEEDED_DETAIL = "the graph read exceeded its absolute caller deadline"
_ERROR_BODY_SNIPPET_BYTES = 4096
_FRONT_DOOR_REFUSAL_PAGE_MARKER = "<title>403</title>403 Forbidden"
_OBS_PROPERTIES_FOLLOWER_TIMEOUT_DETAIL = (
    "node_observation_properties_batch: declared-role refresh deadline elapsed waiting "
    "on the shared read"
)

_UNSAFE_FILTER_CHARS = frozenset(",:{}<>")
# Bracket-list arc specs reserve `[` and `]` as delimiters.
_UNSAFE_PROPERTY_CHARS = _UNSAFE_FILTER_CHARS | frozenset("[]")

UNRESOLVED_NODE: Final[str] = "\x00unresolved-node"
"""Marker for an arc entry with neither `dcid` nor `value`. The leading NUL distinguishes it from
real DCIDs and literal arc values.
"""

_NAME_PROPERTIES: Final[tuple[str, str]] = ("name", "alternateName")

DEFAULT_FACET_ARCS: Final[Mapping[str, str]] = MappingProxyType(
    {"measurementMethod": "defaultMeasurementMethod"}
)
"""The StatVar arc that declares each facet axis's default (`declared_facet_policy`). An axis
absent here has no graph-declared default."""

_GRAPH_DECLARED_POLICY_VERSION: Final[str] = "1"
"""`FacetDefaultPolicy.policy_version` of every arc-declared default."""

_GRAPH_DECLARED_SELECTION_REASON: Final[str] = "graph_declared"
"""`FacetDefaultPolicy.selection_reason` of every arc-declared default."""

_CONFLICTING_DECLARATIONS_LOGGED: Final[LruMemo[tuple[str, str], bool]] = LruMemo(4_096)
"""The `(stat_var, arc)` pairs `declared_facet_policy` has logged as declaring several values,
the most recent kept, so each logs once per process however often it is read."""

CURRENCY_UNIT_OF_MEASURE_ISO_CODES: Final[Mapping[str, str]] = MappingProxyType(
    {"USDollar": "USD", "Euro": "EUR", "CanadianDollar": "CAD", "IndianRupee": "INR"}
)
"""ISO 4217 codes for the four plain currencies base Data Commons types `CurrencyUnitOfMeasure`.

The graph gives these nodes no `iso4217AlphaCode` and no `CurrencyUnit` type, so the
`currency_units` read never sees them, yet base Data Commons facets report units in them. Their
`shortDisplayName` is display text ("USD/hr" on a sibling), so it cannot stand in for the code.
`currency_units` merges this map under the graph's own codes; an ontology overlay that gives
these nodes an `iso4217AlphaCode` can replace it.
"""

_CURRENCY_CLASS: Final[str] = "Currency"
_ISO_4217_SHAPE: Final = re.compile(r"[A-Z]{3}")
"""A `Currency` member's dcid is its ISO 4217 code. A few legacy members carry four letters
(`MYAD`), which no ISO code has."""

# Paging limits raise on exhaustion, preserving complete reads.
_NODE_ARCS_MANY_MAX_PAGES = 200
_ARC_SPEC_MAX_PAGES = 200
_NODE_SUBJECTS_MAX_PAGES = 200
_NODE_SUBJECTS_STUCK_PAGE_LIMIT: Final[int] = 3
_NODE_SUBJECTS_MANY_MAX_PAGES = 200
_ENUM_MEMBERS_TYPEOF_MAX_PAGES = 200

SubjectsCoverageFlag = Literal["complete", "capped", "budget_exhausted"]
"""Per-lead end state from `node_subjects_many`: complete, capped, or stopped by the page budget.
"""

# Fixed backoffs make waits deterministic. Index 0 is the first retry.
_RETRY_BACKOFF_SECONDS: Final[tuple[float, ...]] = (0.5, 2.0)
# A response slower than this logs at WARNING instead of DEBUG (`_log_response`).
_SLOW_RESPONSE_SECONDS: Final[float] = 2.0

_DEFAULT_NODE_ARC_CHUNK_SIZE = 50
_DEFAULT_NODE_ARC_CALL_CONCURRENCY = 16
_DEFAULT_NODE_ARC_TOTAL_CONCURRENCY = 32
_DEFAULT_NODE_ARC_MANY_TOTAL_CONCURRENCY = 32
_DEFAULT_SINGLE_ARC_BATCH_CHUNK_SIZE = 500
_DEFAULT_NODE_ARC_BATCH_CHUNK_SIZE = 12
_DEFAULT_ENTITIES_WITH_DATA_VARIABLE_CHUNK_SIZE = 200

_DEFAULT_OBSERVATION_PROPERTIES_FLIGHT_TIMEOUT_S: Final[float] = 60.0
"""`GraphClient`'s default deadline for a shared `node_observation_properties_batch` read, from
when it starts. Search, the only reader of observation properties, passes its own value. The
default bounds the read for every other constructor (graph_api, datasets_api, presentation_api,
the jobs)."""

_OBSERVATION_PROPERTIES_FLIGHT_WORKERS: Final[int] = 32
"""Threads that run shared observation-property reads, process-wide, one per concurrent read.
Each holds its thread mostly waiting on chunk POSTs, which the
node-arc semaphore bounds."""

_OBSERVATION_PROPERTIES_FLIGHTS: Final = ThreadPoolExecutor(
    max_workers=_OBSERVATION_PROPERTIES_FLIGHT_WORKERS, thread_name_prefix="obs-properties"
)
"""Runs every client's shared observation-property reads. No caller of them runs on it."""

_PROBE_WORKERS: Final[int] = 16
"""Threads that run single-dcid confirmation probes, process-wide, across every client and
call. On the dev mixer 16 probes in flight read 41 absent ids in 0.55 to 0.59 s, and per-probe
latency rose by 40 to 100 ms at 41 in flight. One pool keeps the thread count at 16 however many
reads confirm empty answers at once."""

_PROBES: Final = ThreadPoolExecutor(max_workers=_PROBE_WORKERS, thread_name_prefix="graph-probe")
"""Runs every client's confirmation probes (`NodeArcReads._probe_alone`). A probe sends one
paged read and submits nothing to this pool, so its workers cannot wait on each other."""

_declared_role_refresh_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "dc_graph_declared_role_refresh_deadline", default=None
)


def is_front_door_refusal(*, status: int, content_type: str | None, body: str) -> bool:
    """Whether a response is the UN front door's refusal: HTTP 403 with the Cloud Armor default
    HTML page, whose body includes `<title>403</title>403 Forbidden`. It refuses observation GETs
    naming certain places, and some `/v2/node` POSTs whose dcids it accepts one by one. A 403 in
    any other shape comes from somewhere else and is an upstream error."""
    return (
        status == 403
        and (content_type or "").startswith("text/html")
        and _FRONT_DOOR_REFUSAL_PAGE_MARKER in body
    )


def _retry_after_seconds(header: str | None) -> float | None:
    """The non-negative seconds a `Retry-After` header names, `None` for none or an HTTP date."""
    if header is None:
        return None
    try:
        seconds = float(header.strip())
    except ValueError:
        return None
    return seconds if 0 <= seconds < float("inf") else None


class FrontDoorRefused(Exception):
    """A request met the front door's refusal (`is_front_door_refusal`). `post` attaches it as the
    `__cause__` of the `GraphReadError` it raises, so an adapter reading through `post` recognises
    the refusal with `isinstance(exc.__cause__, FrontDoorRefused)`. Observation GETs catch it
    inside the client."""


@contextlib.contextmanager
def declared_role_refresh_deadline(deadline: float | None):
    """Bound how long `node_observation_properties_batch` waits, by an absolute monotonic
    deadline. Expiry raises `TimeoutError` in this caller only. The shared read runs on under its
    deadline and publishes. `None` means no deadline beyond the bound request deadline.
    """
    token = _declared_role_refresh_deadline.set(deadline)
    try:
        yield
    finally:
        _declared_role_refresh_deadline.reset(token)


@dataclass(frozen=True)
class Facet:
    """One facet for a `(stat_var, entity)` pair. Reads by this client report `obs_count` as the
    mixer's `obsCount`, or 0 when it is absent.

    `dates` and `values` are index-aligned and have one entry per dated observation. Both are
    empty unless the read selected dates. `dates_complete` is `False` only when a dated read
    returned fewer dated observations than `obs_count`.

    `reads_annual` is whether the facet's dates are evidence that it is annual. A facet as
    read judges its dates (`_reads_annual`). Merging facets of one id
    (`_merge_facets_by_id`, `dfo_data_tools.materialise.facets.candidates.merge_facets`) stores the AND of the merged
    facets' evidence in `annual_evidence`, never a judgement of the widened bounds, so one
    place dated by month keeps the merged facet from reading as annual. A coverage facet
    states no evidence, so a merge reads the other facets' alone. `annual_evidence` is
    `None` on a facet no merge built, and on a merge of coverage facets alone
    (`dfo_data_tools.materialise.facets.candidates.merge_facets`).

    `first_series_end` is the earliest of the observation groups' end dates.
    A merge across places or statistical variables retains the earliest of
    the input facets' group ends (`dfo_data_tools.materialise.facets.candidates.merge_facets`). A coverage
    facet uses the earliest group end in its rows. The field is `None` when
    every group ends at `latest_date`, including a facet for a single group
    (`earliest_series_end`).

    `dataset_id` is the id of the declared dataset the facet's provenance is a member of
    (`dfo_data_tools.indexes.code_index.model.query.CodeIndex.dataset_of`), set where a mint reads the facet
    (`dfo_data_tools.materialise.facets.candidates.read_as_datasets`), and the value the facet continues the
    provenance axis (`dfo_data_tools.materialise.facets.facets.facet_axis_value`). `None` on a facet as read, and
    on a plain table's, whose provenance is its dataset.
    """

    obs_count: int
    earliest_date: str | None
    latest_date: str | None
    facet_id: str | None = None
    provenance_id: str | None = None
    measurement_method: str | None = None
    unit: str | None = None
    scaling_factor: str | None = None
    observation_period: str | None = None
    dates: tuple[str, ...] = ()
    values: tuple[float | None, ...] = ()
    dates_complete: bool = True
    # True when the dates are coverage's years rather than the graph's dates: they are bare
    # years whatever the facet's cadence (`dfo_data_tools.materialise.facets.candidates._facet_from_coverage_candidate`,
    # `search.engine.retrieval.role_scope.facet_from_coverage`).
    dates_coarsened: bool = False
    annual_evidence: bool | None = None
    first_series_end: str | None = None
    dataset_id: str | None = None

    @property
    def earliest_series_end(self) -> str | None:
        """The latest date of the indicator that ends first (`first_series_end`), or
        `latest_date` on a facet of one indicator."""
        return self.first_series_end if self.first_series_end is not None else self.latest_date

    @property
    def reads_annual(self) -> bool:
        """The merged evidence, or this facet's dates' (`_reads_annual`)."""
        return self.annual_evidence if self.annual_evidence is not None else _reads_annual(self)


def _reads_annual(facet: Facet) -> bool:
    """Whether `facet`'s dates are evidence that it is annual. With a complete date list
    (`dates_complete`), every listed date and each known bound must be a bare year, so a
    month inside bare-year bounds is caught. Without one, both bounds, as the graph reports
    them, must be bare years. A coverage facet's years are coverage's whatever its cadence
    (`dates_coarsened`), so they are no evidence."""
    if facet.dates_coarsened:
        return False
    bounds = tuple(date for date in (facet.earliest_date, facet.latest_date) if date is not None)
    if facet.dates and facet.dates_complete:
        dates = (*bounds, *facet.dates)
    elif len(bounds) == 2:
        dates = bounds
    else:
        return False
    return all(len(date) == 4 and date.isdigit() for date in dates)


@dataclass(frozen=True)
class FacetDefaultPolicy:
    """Declared default-facet policy and resolved value for one axis."""

    resolved_ref: str
    policy_node: str
    policy_version: str
    selection_reason: str


def _count_request(request: httpx.Request) -> None:
    """Count each request this client sends, retries included, on the calling door's timings
    as `graph_requests` and on the bound read tally (`read_tally`), and note when it was sent
    for `_log_response`."""
    count("graph_requests")
    request.extensions[_TALLIED] = note_sent()
    request.extensions[_SENT_AT] = perf_counter()


def _log_response(response: httpx.Response) -> None:
    """Log each response with its method, path, status and the milliseconds from sending the
    request to its response headers, retries each on their line. The line is DEBUG, or
    WARNING with the threshold when the response took longer than `_SLOW_RESPONSE_SECONDS`.
    The milliseconds also add to the read tally `_count_request` counted the request on."""
    request = response.request
    elapsed_ms = (perf_counter() - request.extensions[_SENT_AT]) * 1000
    if (tallied := request.extensions.get(_TALLIED)) is not None:
        note_answered(tallied, elapsed_ms)
    threshold_ms = _SLOW_RESPONSE_SECONDS * 1000
    if elapsed_ms > threshold_ms:
        logger.warning(
            "graph %s %s answered %d in %.0f ms, past the %.0f ms slow-response threshold",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            threshold_ms,
        )
    else:
        logger.debug(
            "graph %s %s answered %d in %.0f ms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )


@dataclass(frozen=True)
class ProvenanceRefresh:
    """A provenance's `lastDataRefreshDate`, `None` if the node or the arc is absent.

    `declared_dataset` marks a declared dataset's id with member provenances, whose
    `members_revision` is a digest of its sorted member provenances, each with its date,
    so a member's move or a change of membership changes it even if the newest date stays the same.
    The revision is `None` when a member's date is unknown, as a refresh date is, and for a
    plain table, whose date is its revision. `member_set` is a digest of the member
    provenances alone, known whatever their dates, and `None` for a plain table."""

    last_data_refresh_date: str | None
    members_revision: str | None = None
    member_set: str | None = None
    declared_dataset: bool = False


@dataclass(frozen=True)
class ArcTarget:
    """One target of a node's arc as `/v2/node` answers it: its dcid, or a literal's `value`,
    and for a node target the `name` and `types` the answer includes beside the dcid. A target
    with several names includes the first of them, sorted, where `display_name` takes the
    greatest. `provenances` has the distinct `provenanceId`s of every entry declaring the
    target, sorted, `()` where no entry includes one. `literal` is true when the target is a
    literal `value` and false when it is a node `dcid`."""

    value: str
    name: str | None = None
    types: tuple[str, ...] = ()
    provenances: tuple[str, ...] = ()
    literal: bool = False


@dataclass(frozen=True)
class SubjectPage:
    """One `node_subjects` page. `truncated` means `node_subjects` found a `(max_results + 1)`th
    distinct subject. Stuck cursors raise `GraphNotAdvancingError`.
    """

    dcids: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class ArcSubject:
    """One subject of a reverse arc as `/v2/node` answers it: its `dcid`, `names`, the distinct
    names over every entry for the subject, sorted, and `provenances`, the distinct
    `provenanceId`s over every entry for the subject, sorted. `names` and `provenances` are `()` where no entry includes one. Each
    provenance can name a subject its way, so `display_name` over `names` gives one name
    whatever order the entries arrive in.
    """

    dcid: str
    names: tuple[str, ...]
    provenances: tuple[str, ...]


@dataclass(frozen=True)
class ArcSubjectPage:
    """One `node_arc_subjects` page, capped and truncated as `SubjectPage` is."""

    subjects: tuple[ArcSubject, ...]
    truncated: bool


@dataclass(frozen=True)
class InArcSubject:
    """One subject of a bracket in-arc read: its `dcid`, the `property` it points through, its
    `name` (`display_name` over the names its entries include, `None` for none), its `types`
    (distinct, in first-occurrence order) and `provenances` (distinct, sorted). A subject
    reached through two properties is two `InArcSubject`s."""

    dcid: str
    property: str
    name: str | None
    types: tuple[str, ...]
    provenances: tuple[str, ...]


@dataclass(frozen=True)
class InArcs:
    """What `node_in_arcs` read for one node: `subjects` grouped by property in the order the
    caller named the properties, each property's subjects in first-occurrence order, and
    `capped`, the properties whose listing stopped at `max_results` with more subjects behind
    it. A node with no in-arcs has `subjects=()` and `capped=frozenset()`."""

    subjects: tuple[InArcSubject, ...]
    capped: frozenset[str]


@dataclass
class _CacheCounters:
    """Process-lifetime hit and miss counters for one cache. `clear()` leaves them unchanged."""

    hits: int = 0
    misses: int = 0


def stamped_cache(size: int, timer: Callable[[], float]) -> cachetools.TLRUCache | None:
    """A cache of `size` entries keyed by generation stamp, each entry living as long as its
    stamp's lifetime (`ttu_from_stamp_key`) on `timer`, or `None` when `size` is 0."""
    if size <= 0:
        return None
    return cachetools.TLRUCache(maxsize=size, ttu=ttu_from_stamp_key, timer=timer)


class _ChunkDeadlineExpired(Exception):
    """Internal signal when a chunk's semaphore wait reaches or outlasts its deadline.
    `node_observation_properties_batch` converts it to `TimeoutError`, and `node_arcs_batch`
    to the configured deadline error.
    """


class GraphTransport:
    """The one `httpx.Client` a `GraphClient` reads through, and the rules every request
    follows: retries, deadlines, byte caps, the lone-read doubling (`_sent_payload`) and the
    front door's refusal (`is_front_door_refusal`). It knows nothing of arcs or caches.
    `pool_slots` sizes the connection pool."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None,
        timeout: float,
        transport: httpx.BaseTransport | None,
        user_agent: str | None,
        max_attempts: int,
        pool_slots: int,
        duplicate_lone_node_reads: bool,
        read_error_cls: ReadErrorFactory,
        deadline_error_cls: ReadErrorFactory,
        cap_error_cls: CapErrorFactory,
    ) -> None:
        _base = base_url.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if user_agent:
            headers["User-Agent"] = user_agent
        if token:
            headers[_TOKEN_HEADER] = token
        self._client = httpx.Client(
            base_url=_base,
            headers=headers,
            auth=cloud_run_auth(),
            timeout=timeout,
            transport=transport,
            limits=httpx.Limits(
                max_connections=pool_slots * 6,
                max_keepalive_connections=pool_slots * 2,
            ),
            event_hooks={"request": [_count_request], "response": [_log_response]},
        )
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._duplicate_lone_node_reads = duplicate_lone_node_reads
        self._read_error_cls = read_error_cls
        self._deadline_error_cls = deadline_error_cls
        self._cap_error_cls = cap_error_cls

    def close(self) -> None:
        """Close the underlying httpx client. Safe to call more than once."""
        self._client.close()

    def source_key(self) -> str:
        """The API root this client reads, which identifies its backend."""
        return str(self._client.base_url)

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        """POST with retries for 5xx responses and transport errors, using `_RETRY_BACKOFF_SECONDS`
        up to `max_attempts`. 4xx responses and non-JSON 2xx bodies fail immediately.

        An absolute monotonic `deadline` bounds each request timeout and retry wait. An exhausted
        budget fails before the request. A timeout raises the deadline error when the deadline bound
        the attempt or expired before the exception arrived. Otherwise, it remains retryable.
        """
        return self.request("POST", path, payload=payload, deadline=deadline)

    def post_node(
        self, payload: dict, *, deadline: float | None, max_bytes: int | None = None
    ) -> dict | None:
        """POST a `/v2/node` read through `post`, or through `post_capped_bytes`'s one streamed
        attempt when `max_bytes` caps the decoded body. Returns `None` when the front door
        refuses it (`is_front_door_refusal`), which `request` records as the read error's
        cause."""
        return self.post_node_counted(payload, deadline=deadline, max_bytes=max_bytes)[0]

    def post_node_counted(
        self,
        payload: dict,
        *,
        deadline: float | None,
        max_bytes: int | None,
        already_read: int = 0,
    ) -> tuple[dict | None, int]:
        """`post_node` with the decoded bytes of its body, `0` when `max_bytes` is `None`. The
        cap error fires once `already_read` plus the body's bytes pass `max_bytes`, so pages
        of one read share one cap (`request_capped`)."""
        if max_bytes is not None:
            try:
                return self.request_capped(
                    "POST",
                    NODE_PATH,
                    payload=payload,
                    max_bytes=max_bytes,
                    already_read=already_read,
                    deadline=deadline,
                    front_door_refusals=True,
                )
            except FrontDoorRefused:
                return None, 0
        try:
            return self.post(NODE_PATH, payload, deadline=deadline), 0
        except GraphReadError as exc:
            if isinstance(exc.__cause__, FrontDoorRefused):
                return None, 0
            raise

    def read_refused_halves(
        self, dcids: Sequence[str], read: Callable[[Sequence[str]], dict]
    ) -> dict:
        """Read `dcids` as two halves with `read` after the front door refused a `/v2/node` POST
        naming them all, and merge the per-dcid results. A refusal naming one dcid raises the
        read error."""
        if len(dcids) == 1:
            raise self._read_error_cls(
                f"graph front door refused a /v2/node read naming {dcids[0]!r}",
                upstream_status=403,
            )
        mid = len(dcids) // 2
        return {**read(dcids[:mid]), **read(dcids[mid:])}

    def post_capped_bytes(
        self, path: str, payload: dict, *, max_bytes: int | None, deadline: float | None = None
    ) -> dict:
        """Stream the decoded body and raise the cap error as soon as it exceeds `max_bytes`.
        `None` delegates to `post`. The streamed path makes one attempt, so oversized bodies and
        5xx responses fail immediately.
        """
        if max_bytes is None:
            return self.post(path, payload, deadline=deadline)
        body, _ = self.request_capped(
            "POST", path, payload=payload, max_bytes=max_bytes, deadline=deadline
        )
        return body

    def request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        payload: dict | None = None,
        params: httpx.QueryParams | None = None,
        deadline: float | None = None,
        front_door_refusals: bool = False,
    ) -> dict:
        """Send one request with `post`'s retry and deadline rules. With `front_door_refusals`,
        the front door's refusal raises `FrontDoorRefused`; without it, the read error it raises
        has a `FrontDoorRefused` cause (`post_node`). A bound request deadline narrows
        `deadline` (`dfo_data_tools.platform.runtime.request_deadline`). A read `_sent_payload` doubled whose answer
        includes a `nextToken` is read again as given, and that answer stands. The reread counts
        as an attempt of the same `max_attempts` budget, and always runs once, so a failed
        reread is retried only while attempts remain."""
        deadline = bounded_deadline(deadline)
        sent = self._sent(path, payload)
        attempt = 0
        while True:
            attempt += 1
            request_timeout: float | None = None
            deadline_bound_attempt = False
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._deadline_error_cls(_DEADLINE_EXCEEDED_DETAIL)
                request_timeout = min(self._timeout, remaining)
                deadline_bound_attempt = remaining <= self._timeout
            try:
                send = (
                    partial(self._client.post, path, json=sent)
                    if method == "POST"
                    else partial(self._client.get, path, params=params)
                )
                response = send() if request_timeout is None else send(timeout=request_timeout)
            except httpx.TimeoutException as exc:
                if deadline is not None and (
                    deadline_bound_attempt or time.monotonic() >= deadline
                ):
                    raise self._deadline_error_cls(
                        f"{_DEADLINE_EXCEEDED_DETAIL} calling {path!r}: {exc}"
                    ) from exc
                if self._await_retry(attempt, deadline):
                    continue
                raise self._read_error_cls(
                    f"graph transport error calling {path!r}: {exc}"
                ) from exc
            except httpx.RequestError as exc:
                if self._await_retry(attempt, deadline):
                    continue
                raise self._read_error_cls(
                    f"graph transport error calling {path!r}: {exc}"
                ) from exc
            if not response.is_success:
                if 500 <= response.status_code < 600 and self._await_retry(attempt, deadline):
                    continue
                refused = is_front_door_refusal(
                    status=response.status_code,
                    content_type=response.headers.get("content-type"),
                    body=response.text,
                )
                if refused and front_door_refusals:
                    raise FrontDoorRefused(path)
                error = self._read_error_cls(
                    f"graph returned HTTP {response.status_code} for {path!r}",
                    upstream_status=response.status_code,
                )
                if isinstance(error, GraphReadError):
                    error.retry_after = _retry_after_seconds(response.headers.get("retry-after"))
                if refused:
                    raise error from FrontDoorRefused(path)
                raise error
            try:
                body = response.json()
            except ValueError as exc:
                raise self._read_error_cls(
                    f"graph returned a non-JSON body for {path!r}: {exc}",
                    upstream_status=response.status_code,
                ) from exc
            if sent is not payload and _carries_token(body):
                sent = payload
                continue
            return body

    def request_capped(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        payload: dict | None = None,
        params: httpx.QueryParams | None = None,
        max_bytes: int,
        already_read: int = 0,
        deadline: float | None = None,
        front_door_refusals: bool = False,
    ) -> tuple[dict, int]:
        """Send one streamed request and return its body with its byte count. The cap error fires
        once `already_read` plus this body's bytes exceed `max_bytes`, so split reads share one cap.
        `front_door_refusals`, the bound request deadline and the reread as given of a doubled
        read whose answer includes a `nextToken` follow `request`. The discarded doubled answer
        counts towards no cap, and only the reread's bytes are returned.
        """
        deadline = bounded_deadline(deadline)
        sent = self._sent(path, payload)
        body, total = self._stream_capped(
            method,
            path,
            sent=sent,
            params=params,
            max_bytes=max_bytes,
            already_read=already_read,
            deadline=deadline,
            front_door_refusals=front_door_refusals,
        )
        if sent is payload or not _carries_token(body):
            return body, total
        del body
        return self._stream_capped(
            method,
            path,
            sent=payload,
            params=params,
            max_bytes=max_bytes,
            already_read=already_read,
            deadline=deadline,
            front_door_refusals=front_door_refusals,
        )

    def _stream_capped(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        sent: dict | None,
        params: httpx.QueryParams | None,
        max_bytes: int,
        already_read: int,
        deadline: float | None,
        front_door_refusals: bool,
    ) -> tuple[dict, int]:
        """One streamed request of `request_capped`, sending `sent` as the POST body."""
        request_timeout = self._timeout
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._deadline_error_cls(_DEADLINE_EXCEEDED_DETAIL)
            request_timeout = min(self._timeout, remaining)
        try:
            open_stream = (
                partial(self._client.stream, "POST", path, json=sent)
                if method == "POST"
                else partial(self._client.stream, "GET", path, params=params)
            )
            with open_stream(timeout=request_timeout) as resp:
                if resp.status_code != 200:
                    snippet = bytearray()
                    for chunk in resp.iter_bytes():
                        snippet.extend(chunk)
                        if len(snippet) >= _ERROR_BODY_SNIPPET_BYTES:
                            break
                    if front_door_refusals and is_front_door_refusal(
                        status=resp.status_code,
                        content_type=resp.headers.get("content-type"),
                        body=bytes(snippet).decode("utf-8", errors="replace"),
                    ):
                        raise FrontDoorRefused(path)
                    raise self._read_error_cls(
                        f"graph returned HTTP {resp.status_code} for {path!r}: "
                        f"{bytes(snippet[:_ERROR_BODY_SNIPPET_BYTES])!r}",
                        upstream_status=resp.status_code,
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if already_read + total > max_bytes:
                        raise self._cap_error_cls(
                            f"graph read from {path!r} exceeded the byte cap of "
                            f"{max_bytes} (observed {already_read + total} bytes before "
                            "aborting)",
                            cap_kind="bytes",
                            cap=max_bytes,
                            observed=already_read + total,
                        )
                    chunks.append(chunk)
        except httpx.TimeoutException as exc:
            raise self._deadline_error_cls(
                f"{_DEADLINE_EXCEEDED_DETAIL} calling {path!r}: {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise self._read_error_cls(f"graph transport error calling {path!r}: {exc}") from exc
        try:
            return json.loads(b"".join(chunks)), total
        except ValueError as exc:
            raise self._read_error_cls(
                f"graph returned a non-JSON body for {path!r}: {exc}"
            ) from exc

    def _sent(self, path: str, payload: dict | None) -> dict | None:
        """`payload` as this client sends it: `_sent_payload` with `duplicate_lone_node_reads`,
        as given without."""
        return _sent_payload(path, payload) if self._duplicate_lone_node_reads else payload

    def _await_retry(self, attempt: int, deadline: float | None) -> bool:
        if attempt >= self._max_attempts:
            return False
        backoff = _RETRY_BACKOFF_SECONDS[min(attempt - 1, len(_RETRY_BACKOFF_SECONDS) - 1)]
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= backoff:
                return False
        time.sleep(backoff)
        return True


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
    ) -> None:
        self._transport = transport
        self._generation = generation
        self._cache_lock = cache_lock
        self._entities_with_data_variable_chunk_size = entities_with_data_variable_chunk_size
        self._observation_get_url_budget_bytes = observation_get_url_budget_bytes
        self._obs_cache: (
            cachetools.TLRUCache[tuple[str, str, str, bool, tuple[str, ...] | None], list[Facet]]
            | None
        ) = stamped_cache(obs_cache_size, timer)
        self._obs_counters = _CacheCounters()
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

        One read covers the statistical variables and entities of the missed pairs. `max_bytes` caps that
        read's response bytes and raises the cap error while reading, and `deadline` bounds it
        as `post` does. A cache hit is returned whatever the cap and deadline.
        """
        if not stat_vars or not entities:
            return {}
        stamp = self._generation.stamp()
        result: dict[str, dict[str, list[Facet]]] = {sv: {} for sv in stat_vars}
        miss_pairs: list[tuple[str, str]] = []
        for sv in stat_vars:
            for entity in entities:
                cache_key = (stamp.key, sv, entity, needs_dates, domains)
                if self._obs_cache is not None:
                    with self._cache_lock:
                        if cache_key in self._obs_cache:
                            self._obs_counters.hits += 1
                            result[sv][entity] = self._obs_cache[cache_key]
                            continue
                        self._obs_counters.misses += 1
                result[sv][entity] = []
                miss_pairs.append((sv, entity))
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
        input returns `{}`. This read is uncached. `deadline` follows `post`; `needs_dates`,
        `max_bytes` and `domains` follow `observation_facets_batch`.
        """
        if not stat_vars or not entities:
            return {}
        return self._read_observation_facets(
            stat_vars,
            entities,
            with_dates=needs_dates,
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
        max_bytes: int | None = None,
        deadline: float | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        """Read facets for every pair, uncached, with blocks sharing a `facet_id` merged."""
        body = self._read_observations(
            stat_vars,
            entities,
            select=_facet_select(with_dates),
            all_dates=with_dates,
            max_bytes=max_bytes,
            deadline=deadline,
            domains=domains,
        )
        top_facets_map: dict = body.get("facets", {})
        by_variable = body.get("byVariable", {})
        return {
            stat_var: {
                entity: _parse_ordered_facets(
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
        together.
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
            return self._transport.post_capped_bytes(
                _OBSERVATION_PATH, payload, max_bytes=max_bytes, deadline=deadline
            )

        fixed = _observation_get_fixed(select, all_dates=all_dates, domains=domains)
        stamp = self._generation.stamp()
        blocked = self._blocked_observation_entities_for(stamp)
        by_variable: dict[str, dict] = {}
        facets: dict = {}
        read = 0

        def send(var_group: list[str], entity_group: list[str]) -> None:
            """GET one group and merge its body. A front-door refusal naming several entities
            halves them. One naming a single entity records it as blocked and leaves it out."""
            nonlocal read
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
                    return
                mid = len(entity_group) // 2
                send(var_group, entity_group[:mid])
                send(var_group, entity_group[mid:])
                return
            for stat_var, entry in body.get("byVariable", {}).items():
                by_entity = by_variable.setdefault(stat_var, {}).setdefault("byEntity", {})
                by_entity.update(entry.get("byEntity", {}))
            facets.update(body.get("facets", {}))

        allowed = [entity for entity in entities if entity not in blocked]
        if allowed:
            for var_group, entity_group in _pack_observation_query(
                stat_vars, allowed, fixed=fixed, budget=budget
            ):
                send(var_group, entity_group)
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
            by_variable = body.get("byVariable", {})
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
        by_variable = body.get("byVariable", {})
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


class ArcWalks:
    """Reads that follow `nextToken` to exhaustion over one arc expression: containment,
    reverse arcs, closures and rosters, with the Earth-country and currency-unit memos that
    `single_value_cache_enabled` gates. `cache_lock` is the client's one cache lock."""

    def __init__(
        self,
        *,
        transport: GraphTransport,
        generation: GenerationProvider,
        timer: Callable[[], float],
        cache_lock: threading.Lock,
        read_error_cls: ReadErrorFactory,
        single_value_cache_enabled: bool,
    ) -> None:
        self._transport = transport
        self._generation = generation
        self._timer = timer
        self._cache_lock = cache_lock
        self._read_error_cls = read_error_cls
        self._single_value_cache_enabled = single_value_cache_enabled
        self._earth_countries_cache: tuple[GenerationStamp, float, list[str]] | None = None
        self._earth_countries_counters = _CacheCounters()
        self._currency_units_cache: tuple[GenerationStamp, float, dict[str, str]] | None = None
        self._currency_units_counters = _CacheCounters()

    def child_places_batch(
        self,
        parent_dcids: Sequence[str],
        child_type: str,
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        """Query `<-containedInPlace+{typeOf:<child_type>}` for each parent. The mixer times out
        when one request names two or more non-trivial parents, so parents are fetched separately
        and in order. `child_type` accepts positional or keyword form.

        Empty results map to `[]`. Pages follow top-level `nextToken` up to
        `_ARC_SPEC_MAX_PAGES`. A non-empty `Earth`/`Country` result is memoised when
        `single_value_cache_enabled` is true. An empty one is read again on the next call: Earth
        has every country, so a listing naming none is a failed read. Other calls are uncached.
        """
        if not parent_dcids:
            return {}
        stamp = self._generation.stamp()
        is_earth_countries = (
            self._single_value_cache_enabled
            and list(parent_dcids) == ["Earth"]
            and child_type == "Country"
        )
        if is_earth_countries:
            with self._cache_lock:
                cached = self._earth_countries_cache
                if (
                    cached is not None
                    and cached[0].key == stamp.key
                    and self._timer() - cached[1] < cached[0].max_age_s
                ):
                    self._earth_countries_counters.hits += 1
                    return {"Earth": list(cached[2])}
                self._earth_countries_counters.misses += 1
        reject_unsafe_filter_token(child_type)
        prop = f"<-containedInPlace+{{typeOf:{child_type}}}"
        result = {
            parent: self._child_places_for_one_parent(parent, prop, child_type, deadline=deadline)
            for parent in parent_dcids
        }
        if is_earth_countries and result["Earth"]:
            with self._cache_lock:
                self._earth_countries_cache = (stamp, self._timer(), list(result["Earth"]))
        return result

    def _child_places_for_one_parent(
        self, parent: str, prop: str, child_type: str, *, deadline: float | None = None
    ) -> list[str]:
        children: list[str] = []
        seen: set[str] = set()
        token: str | None = None
        for _ in range(_ARC_SPEC_MAX_PAGES):
            payload: dict = {"nodes": [parent], "property": prop}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload, deadline=deadline)
            node_data = body.get("data", {}).get(parent)
            if node_data is not None:
                for n in node_data.get("arcs", {}).get("containedInPlace+", {}).get("nodes", []):
                    child_dcid = n.get("dcid")
                    if child_dcid is not None and child_dcid not in seen:
                        seen.add(child_dcid)
                        children.append(child_dcid)
            next_token = body.get("nextToken")
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging child places for {parent!r} "
                    f"via {child_type!r} instead of making progress",
                    dcid=parent,
                    property=prop,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if token is None:
                return children
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {_ARC_SPEC_MAX_PAGES} pages "
            f"paging child places for {parent!r} via {child_type!r}",
            dcid=parent,
            property=prop,
        )
        raise self._read_error_cls(str(capped)) from capped

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        """Return distinct subjects pointing to `dcid` via `property`, in first-occurrence order.
        Follow `nextToken` until exhaustion or the `(max_results + 1)`th subject confirms
        truncation.
        More than `_NODE_SUBJECTS_MAX_PAGES` pages raises the read error. A token the walk has
        already followed, or `_NODE_SUBJECTS_STUCK_PAGE_LIMIT` consecutive fresh-token pages with
        no entry, raises `GraphNotAdvancingError`. A page of entries advances the walk even when
        every entry repeats a subject read before, as a listing that names a subject once per
        declaring provenance does. `filters` narrows subjects by value-bound arcs. One absolute
        `deadline` bounds every page. The walk has only the subjects' dcids.
        """
        dcids, truncated = self._walk_subjects(
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
            fold=None,
        )
        return SubjectPage(dcids=dcids, truncated=truncated)

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage:
        """`node_subjects` with each subject's names and declaring provenances
        (`ArcSubject`), folded over every entry for the subject on the pages read. Paging,
        cap, truncation, guards and `deadline` are `node_subjects`'s."""
        facts = _ArcSubjectFold()
        dcids, truncated = self._walk_subjects(
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
            fold=facts,
        )
        return ArcSubjectPage(subjects=tuple(map(facts.subject, dcids)), truncated=truncated)

    def _walk_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None,
        max_results: int,
        deadline: float | None,
        fold: Callable[[str, dict], None] | None,
    ) -> tuple[tuple[str, ...], bool]:
        """The reverse-arc walk `node_subjects` documents: the distinct subject dcids in
        first-occurrence order, capped at `max_results`, and whether the walk proved
        truncation. `fold`, where given, receives each subject's dcid and wire entry as the
        page arrives. The walk itself does not keep any entry."""
        spec = _reverse_arc_spec(property, filters)
        dcids: list[str] = []
        seen: set[str] = set()
        tokens: set[str] = set()
        token: str | None = None
        empty_pages = 0
        for _ in range(_NODE_SUBJECTS_MAX_PAGES):
            payload: dict = {"nodes": [dcid], "property": spec}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload, deadline=deadline)
            node_data = body.get("data", {}).get(dcid) or {}
            arcs = node_data.get("arcs", {})
            entries = 0
            for entry in arcs.get(property, {}).get("nodes", []):
                entry_dcid = entry.get("dcid")
                if entry_dcid is None:
                    continue
                entries += 1
                if entry_dcid not in seen:
                    seen.add(entry_dcid)
                    dcids.append(entry_dcid)
                if fold is not None:
                    fold(entry_dcid, entry)
            next_token = body.get("nextToken")
            if next_token is not None and next_token in tokens:
                raise GraphNotAdvancingError(
                    f"graph repeated a nextToken paging subjects for {dcid!r} via "
                    f"{property!r} instead of making progress",
                    dcid=dcid,
                    property=property,
                )
            if next_token is not None and not entries:
                empty_pages += 1
                if empty_pages >= _NODE_SUBJECTS_STUCK_PAGE_LIMIT:
                    raise GraphNotAdvancingError(
                        f"graph reported a fresh nextToken paging subjects for {dcid!r} via "
                        f"{property!r} without an entry across {empty_pages} consecutive pages",
                        dcid=dcid,
                        property=property,
                    )
            else:
                empty_pages = 0
            if next_token is not None:
                tokens.add(next_token)
            token = next_token
            if len(dcids) > max_results or token is None:
                break
        else:
            capped = GraphNotAdvancingError(
                f"graph still reported a nextToken after {_NODE_SUBJECTS_MAX_PAGES} pages "
                f"paging subjects for {dcid!r} via {property!r}",
                dcid=dcid,
                property=property,
            )
            raise self._read_error_cls(str(capped)) from capped
        if len(dcids) > max_results:
            return tuple(dcids[:max_results]), True
        return tuple(dcids), token is not None

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
        """Read incoming `<-{property}` subjects for each lead dcid in one or more `/v2/node` POSTs.
        Return every input dcid with `(subjects, coverage)`. Subjects are distinct, ordered, capped
        at `max_results`, and deduplicated across provenances. A missing lead or empty reverse arc
        returns `((), "complete")`. An extra confirmed subject gives `"capped"`.

        Pages share one `nextToken` walk. Capped leads leave later page requests while the rest
        continue. A repeated token raises the read error. After `_NODE_SUBJECTS_MANY_MAX_PAGES`,
        uncapped leads return `"budget_exhausted"`. Capped leads retain `"capped"`.

        Empty reverse arcs are ordinary leaf results. One absolute `deadline` bounds every page.
        The walk has only the subjects' dcids.
        """
        return self._walk_subjects_many(
            dcids, property=property, max_results=max_results, deadline=deadline, fold=None
        )

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
        """`node_subjects_many` with each subject's names and declaring provenances
        (`ArcSubject`), folded over every entry for the subject on the pages read for its
        lead. Paging, per-lead cap, coverage flags, guards and `deadline` are
        `node_subjects_many`'s."""
        facts: dict[str, _ArcSubjectFold] = {}

        def fold(lead: str, subject: str, entry: dict) -> None:
            lead_facts = facts.get(lead)
            if lead_facts is None:
                lead_facts = facts[lead] = _ArcSubjectFold()
            lead_facts(subject, entry)

        walked = self._walk_subjects_many(
            dcids, property=property, max_results=max_results, deadline=deadline, fold=fold
        )
        return {
            lead: (tuple(map(facts[lead].subject, subjects)) if subjects else (), flag)
            for lead, (subjects, flag) in walked.items()
        }

    def _walk_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None,
        fold: Callable[[str, str, dict], None] | None,
    ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
        """The shared-token walk `node_subjects_many` documents: for each distinct lead, its
        distinct subject dcids in first-occurrence order, capped at `max_results`, with the
        lead's coverage flag. `fold`, where given, receives the lead, the subject's dcid and
        its wire entry as the page arrives. The walk itself does not keep any entry."""
        if not dcids:
            return {}
        unique_dcids = list(dict.fromkeys(dcids))
        reject_unsafe_property_token(property)
        arc_spec = f"<-{property}"
        seen: dict[str, set[str]] = {dcid: set() for dcid in unique_dcids}
        collected: dict[str, list[str]] = {dcid: [] for dcid in unique_dcids}
        capped: set[str] = set()
        token: str | None = None

        def result(
            uncapped: SubjectsCoverageFlag,
        ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
            return {
                dcid: (
                    (tuple(collected[dcid][:max_results]), "capped")
                    if dcid in capped
                    else (tuple(collected[dcid]), uncapped)
                )
                for dcid in unique_dcids
            }

        for _ in range(_NODE_SUBJECTS_MANY_MAX_PAGES):
            pending = [dcid for dcid in unique_dcids if dcid not in capped]
            payload: dict = {"nodes": pending, "property": arc_spec}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload, deadline=deadline)
            data = body.get("data", {})
            for dcid in pending:
                node_data = data.get(dcid) or {}
                for entry in node_data.get("arcs", {}).get(property, {}).get("nodes", []):
                    subject_dcid = entry.get("dcid")
                    if subject_dcid is None:
                        continue
                    if subject_dcid not in seen[dcid]:
                        seen[dcid].add(subject_dcid)
                        collected[dcid].append(subject_dcid)
                        if len(collected[dcid]) > max_results:
                            capped.add(dcid)
                            break
                    if fold is not None:
                        fold(dcid, subject_dcid, entry)
            next_token = body.get("nextToken")
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging subjects for {unique_dcids!r} "
                    f"via {property!r} instead of making progress",
                    dcid=", ".join(unique_dcids),
                    property=arc_spec,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if token is None or len(capped) == len(unique_dcids):
                return result("complete")
        return result("budget_exhausted")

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
        """Read the incoming arcs of every `dcids` node through every one of `properties` with
        the bracket form `<-[p]`, one walk per property, the properties in turn. Return every
        input dcid with its `InArcs`. Each subject includes its name, types and provenances. A
        subject is distinct within a property and capped at `max_results` per node and property.
        A further subject marks the property in `InArcs.capped`. A missing node or one with no
        in-arcs maps to an empty `InArcs`. `max_total` caps a property's subjects summed over
        every node: once a walk has that many, it does not send any further page and marks the
        property capped for each node whose listing it may not have finished.

        A property's pages share one `nextToken` walk, which ends once the token is gone or
        every node is capped under that property, and a capped node leaves the walk's later
        requests. So one property with many subjects pages no further than its cap, whatever
        values the other properties contain. A repeated token or more than
        `_NODE_SUBJECTS_MANY_MAX_PAGES` pages in one walk raises the read error. A front-door
        refusal walks the property again over two halves of the dcids. `max_bytes` caps each
        decoded response, and one absolute `deadline` bounds every page.
        """
        if not dcids:
            return {}
        if not properties:
            raise ValueError("node_in_arcs needs at least one property")
        unique_dcids = list(dict.fromkeys(dcids))
        unique_properties = list(dict.fromkeys(properties))
        for prop in unique_properties:
            reject_unsafe_property_token(prop)
        folds: dict[tuple[str, str], _InArcFold] = {}
        capped: set[tuple[str, str]] = set()
        for prop in unique_properties:
            walked = self._walk_in_arcs(
                unique_dcids,
                property=prop,
                max_results=max_results,
                max_total=max_total,
                max_bytes=max_bytes,
                deadline=deadline,
            )
            for dcid, (fold, prop_capped) in walked.items():
                folds[dcid, prop] = fold
                if prop_capped:
                    capped.add((dcid, prop))
        return {
            dcid: InArcs(
                subjects=tuple(
                    subject
                    for prop in unique_properties
                    for subject in folds[dcid, prop].subjects(prop)
                ),
                capped=frozenset(prop for prop in unique_properties if (dcid, prop) in capped),
            )
            for dcid in unique_dcids
        }

    def _walk_in_arcs(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        max_total: int | None,
        max_bytes: int | None,
        deadline: float | None,
    ) -> dict[str, tuple[_InArcFold, bool]]:
        """One `<-[property]` walk of `node_in_arcs`: each dcid's fold and whether its listing
        stopped at `max_results`, or may not have finished when the walk stopped at
        `max_total` subjects. A front-door refusal of any page walks the dcids again as two
        halves (`read_refused_halves`)."""
        spec = f"<-[{property}]"
        folds = {dcid: _InArcFold() for dcid in dcids}
        capped: set[str] = set()
        token: str | None = None
        total = 0
        full = False
        for _ in range(_NODE_SUBJECTS_MANY_MAX_PAGES):
            pending = [dcid for dcid in dcids if dcid not in capped]
            payload: dict = {"nodes": pending, "property": spec}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post_node(payload, deadline=deadline, max_bytes=max_bytes)
            if body is None:
                return self._transport.read_refused_halves(
                    dcids,
                    lambda part: self._walk_in_arcs(
                        part,
                        property=property,
                        max_results=max_results,
                        max_total=max_total,
                        max_bytes=max_bytes,
                        deadline=deadline,
                    ),
                )
            data = body.get("data", {})
            for dcid in pending:
                arcs = (data.get(dcid) or {}).get("arcs", {})
                fold = folds[dcid]
                for entry in arcs.get(property, {}).get("nodes", []):
                    if entry.get("dcid") is None:
                        continue
                    if full and not fold.holds(entry):
                        capped.add(dcid)
                        break
                    before = fold.count
                    if not fold.add(entry, limit=max_results):
                        capped.add(dcid)
                        break
                    total += fold.count - before
                    full = max_total is not None and total >= max_total
            next_token = body.get("nextToken")
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging {spec!r} for "
                    f"{list(dcids)!r} instead of making progress",
                    dcid=", ".join(dcids),
                    property=spec,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if full and token is not None:
                capped.update(pending)
            if token is None or len(capped) == len(folds):
                return {dcid: (fold, dcid in capped) for dcid, fold in folds.items()}
        exhausted = GraphNotAdvancingError(
            f"graph still reported a nextToken after {_NODE_SUBJECTS_MANY_MAX_PAGES} pages "
            f"reading {spec!r} for {list(dcids)!r}",
            dcid=", ".join(dcids),
            property=spec,
        )
        raise self._read_error_cls(str(exhausted)) from exhausted

    def node_closure(
        self,
        dcid: str,
        *,
        property: str,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> tuple[ArcTarget, ...]:
        """Read the transitive targets of `dcid` through `property` with `->{property}+`: every
        node reachable by following the arc one or more times, each with its name, types and
        provenances (`ArcTarget`), in the order the graph answers. A missing node or one with
        no such arc returns `()`. Paging, repeated-token and page-bound errors, `max_bytes` and
        `deadline` are `_post_arc_spec_paged`'s."""
        reject_unsafe_property_token(property)
        key = f"{property}+"
        merged = self._post_arc_spec_paged(
            [dcid], f"->{key}", max_bytes=max_bytes, deadline=deadline
        )
        arcs = (merged.get(dcid) or {}).get("arcs", {})
        return parse_arc_targets(arcs, [key])[key]

    def child_dcids(self, parent_dcid: str) -> list[str]:
        """dcids of nodes whose `->isPartOf` points to `parent_dcid`,
        distinct, first-occurrence order. `[]` when the parent is absent or
        has no children.
        """
        body = self._transport.post(NODE_PATH, {"nodes": [parent_dcid], "property": "<-isPartOf"})
        node_data = body.get("data", {}).get(parent_dcid)
        arcs = (node_data or {}).get("arcs", {}) if node_data is not None else {}
        if not arcs:
            return []
        return list(
            dict.fromkeys(
                n["dcid"] for n in arcs.get("isPartOf", {}).get("nodes", []) if "dcid" in n
            )
        )

    def typeof_members_paged(self, class_dcids: list[str]) -> dict[str, list[str]]:
        """Page `<-typeOf` members to exhaustion. Repeated tokens or more than
        `_ENUM_MEMBERS_TYPEOF_MAX_PAGES` pages raise the read error. Reverse-arc fan-out requires
        paging.
        """
        seen_per_class: dict[str, set[str]] = {dcid: set() for dcid in class_dcids}
        members: dict[str, list[str]] = {dcid: [] for dcid in class_dcids}
        tokens_seen: set[str] = set()
        token: str | None = None
        for _ in range(_ENUM_MEMBERS_TYPEOF_MAX_PAGES):
            payload: dict = {"nodes": class_dcids, "property": "<-typeOf"}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload)
            data = body.get("data", {})
            for class_dcid in class_dcids:
                node_data = data.get(class_dcid)
                if node_data is None:
                    continue
                for n in node_data.get("arcs", {}).get("typeOf", {}).get("nodes", []):
                    dcid = n.get("dcid")
                    if dcid and dcid not in seen_per_class[class_dcid]:
                        seen_per_class[class_dcid].add(dcid)
                        members[class_dcid].append(dcid)
            next_token = body.get("nextToken")
            if next_token is None:
                return members
            if next_token in tokens_seen:
                stuck = GraphNotAdvancingError(
                    f"graph repeated a nextToken paging <-typeOf members for "
                    f"{class_dcids!r} instead of making progress",
                    dcid=", ".join(class_dcids),
                    property="<-typeOf",
                )
                raise self._read_error_cls(str(stuck)) from stuck
            tokens_seen.add(next_token)
            token = next_token
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {_ENUM_MEMBERS_TYPEOF_MAX_PAGES} pages "
            f"reading <-typeOf members for {class_dcids!r}",
            dcid=", ".join(class_dcids),
            property="<-typeOf",
        )
        raise self._read_error_cls(str(capped)) from capped

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        """Map currency unit dcids to ISO 4217 alpha-3 codes, from three sources in rising
        precedence: `CURRENCY_UNIT_OF_MEASURE_ISO_CODES`. The base Data Commons `Currency`
        members, which the graph names by their code (`INR`, `KES`) but does not give an
        `iso4217AlphaCode`, each mapped to its dcid when it is three capital letters; and
        the `CurrencyUnit` members' `->iso4217AlphaCode`. One paged `<-typeOf` read lists both
        classes. Drop and log `CurrencyUnit` members with other than one code. An empty
        `CurrencyUnit` roster raises the read error. Cache one generation-scoped value when
        `single_value_cache_enabled`. An absolute monotonic `deadline` bounds every page, and
        expiry raises the deadline error before the next one. Only a complete read is cached.
        """
        stamp = self._generation.stamp()
        if self._single_value_cache_enabled:
            with self._cache_lock:
                cached = self._currency_units_cache
                if (
                    cached is not None
                    and cached[0].key == stamp.key
                    and self._timer() - cached[1] < cached[0].max_age_s
                ):
                    self._currency_units_counters.hits += 1
                    return dict(cached[2])
                self._currency_units_counters.misses += 1

        hop1 = self._post_arc_spec_paged(
            ["CurrencyUnit", _CURRENCY_CLASS], "<-typeOf", deadline=deadline
        )

        def class_members(class_dcid: str) -> list[str]:
            entry = hop1.get(class_dcid) or {}
            nodes = entry.get("arcs", {}).get("typeOf", {}).get("nodes", [])
            return list(dict.fromkeys(dcid for n in nodes if (dcid := n.get("dcid"))))

        member_dcids = class_members("CurrencyUnit")
        named_by_code = {
            dcid: dcid for dcid in class_members(_CURRENCY_CLASS) if _ISO_4217_SHAPE.fullmatch(dcid)
        }

        if not member_dcids:
            raise self._read_error_cls(
                "graph reported no CurrencyUnit members under <-typeOf; a graph with no "
                "currency units is a fault, not an empty roster"
            )

        hop2 = self._post_arc_spec_paged(
            member_dcids, _arc_spec(["iso4217AlphaCode"]), deadline=deadline
        )
        result: dict[str, str] = {**CURRENCY_UNIT_OF_MEASURE_ISO_CODES, **named_by_code}
        for dcid in member_dcids:
            node_entry = hop2.get(dcid)
            values = (
                [
                    v
                    for n in node_entry.get("arcs", {}).get("iso4217AlphaCode", {}).get("nodes", [])
                    if (v := n.get("value"))
                ]
                if node_entry is not None
                else []
            )
            if len(values) != 1:
                logger.warning(
                    "CurrencyUnit %r carries %d iso4217AlphaCode value(s), expected exactly 1; "
                    "dropped from currency_units()",
                    dcid,
                    len(values),
                )
                continue
            result[dcid] = values[0]

        if self._single_value_cache_enabled:
            with self._cache_lock:
                self._currency_units_cache = (stamp, self._timer(), dict(result))
        return result

    def _post_arc_spec_paged(
        self,
        dcids: Sequence[str],
        arc_spec: str,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict:
        """Page a composed arc expression until exhaustion, merging nodes by dcid and property in
        page order. Repeated tokens or more than `_ARC_SPEC_MAX_PAGES` pages raise the read
        error. Every page's POST takes the absolute monotonic `deadline`, and `max_bytes` caps
        each page (`post_capped_bytes`).
        """
        merged: dict[str, dict] = {}
        token: str | None = None
        for _ in range(_ARC_SPEC_MAX_PAGES):
            payload: dict = {"nodes": list(dcids), "property": arc_spec}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post_capped_bytes(
                NODE_PATH, payload, max_bytes=max_bytes, deadline=deadline
            )
            _merge_node_arcs_page(merged, body.get("data", {}))
            next_token = body.get("nextToken")
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging {arc_spec!r} for "
                    f"{list(dcids)!r} instead of making progress",
                    dcid=", ".join(dcids),
                    property=arc_spec,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if token is None:
                return merged
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {_ARC_SPEC_MAX_PAGES} pages "
            f"reading {arc_spec!r} for {list(dcids)!r}",
            dcid=", ".join(dcids),
            property=arc_spec,
        )
        raise self._read_error_cls(str(capped)) from capped

    def cache_stats(self) -> dict[str, int]:
        """The two memos' counters and entry counts. The caller holds the cache lock."""
        return {
            "earth_countries_hits": self._earth_countries_counters.hits,
            "earth_countries_misses": self._earth_countries_counters.misses,
            "earth_countries_entries": 0 if self._earth_countries_cache is None else 1,
            "currency_units_hits": self._currency_units_counters.hits,
            "currency_units_misses": self._currency_units_counters.misses,
            "currency_units_entries": 0 if self._currency_units_cache is None else 1,
        }

    def clear_caches(self) -> None:
        """Forget both memos. The caller holds the cache lock."""
        self._earth_countries_cache = None
        self._currency_units_cache = None


class NodeArcReads:
    """Outgoing arcs of named nodes, by both read strategies: chunks halved on a continuation
    (`node_arcs_batch`, the label, type and observation-property batches) and continuations
    followed with empty answers confirmed (`node_arcs_many` and its kin). It holds their caches,
    the two node-arc semaphores and the shared observation-property read. `cache_lock` is the
    client's one cache lock."""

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
        self._node_arc_call_concurrency = node_arc_call_concurrency
        self._single_arc_batch_chunk_size = single_arc_batch_chunk_size
        self._node_arc_batch_chunk_size = node_arc_batch_chunk_size
        self._node_arc_semaphore = threading.BoundedSemaphore(node_arc_total_concurrency)
        self._node_arc_many_semaphore = threading.BoundedSemaphore(node_arc_many_total_concurrency)
        self._label_cache: cachetools.TLRUCache[tuple[str, str], str | None] | None = stamped_cache(
            label_cache_size, timer
        )
        self._label_counters = _CacheCounters()
        # `node_arc_targets_many` answers, sized as the label cache, since they name nodes.
        self._arc_targets_cache: (
            cachetools.TLRUCache[tuple[str, str, tuple[str, ...]], dict[str, tuple[ArcTarget, ...]]]
            | None
        ) = stamped_cache(label_cache_size, timer)
        self._arc_targets_counters = _CacheCounters()
        self._type_cache: cachetools.TLRUCache[tuple[str, str], tuple[str, ...] | None] | None = (
            stamped_cache(type_cache_size, timer)
        )
        self._type_counters = _CacheCounters()
        self._arcs_cache: cachetools.TLRUCache[tuple[str, str], dict | None] | None = stamped_cache(
            arcs_cache_size, timer
        )
        self._arcs_counters = _CacheCounters()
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
        """Return the node's `label_or_self_name`, or `None` for an absent or unnamed node, or
        for one the graph leaves out of the read and its retry. It reads through
        `node_labels_batch` and shares its cache.
        """
        return self.node_labels_batch([dcid]).get(dcid)

    def node_type(self, dcid: str) -> str | None:
        """Return the first `->typeOf` dcid, or `None`. It reads through `node_types_batch` and
        shares its cache, which has every type.
        """
        types = self.node_types_batch([dcid]).get(dcid)
        return types[0] if types else None

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        """Fetch each node's `label_or_self_name` with `->[name]`, in chunks of at most
        `single_arc_batch_chunk_size`, halving a chunk that reports a continuation. Results
        share `node_label`'s cache, and omit dcids with no name.

        A dcid the graph leaves out of the read is read once more with the others it left out.
        One it leaves out again is logged and omitted, uncached. Inside
        `dfo_data_tools.datacommons.graph.presence.presence_checked()` it raises the configured read error, after the
        dcids read correctly are cached. A failed request raises the read error.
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
        """Fetch every distinct `->typeOf` dcid, in the graph's order, with `->[typeOf]`, in
        chunks of at most `single_arc_batch_chunk_size`, halving a chunk that reports a
        continuation. Results share `node_type`'s cache, and omit nodes with no type.

        A dcid the graph leaves out is retried, logged and omitted, or raises inside
        `presence_checked()`, as in `node_labels_batch`. A failed request raises the read error.
        """
        return self._single_arc_batch(
            dcids,
            arc_name="typeOf",
            field="dcid",
            cache=self._type_cache,
            counters=self._type_counters,
            pick=_pick_types,
        )

    def _single_arc_batch[T](
        self,
        dcids: list[str],
        *,
        arc_name: str,
        field: str,
        cache: cachetools.TLRUCache | None,
        counters: _CacheCounters,
        pick: Callable[[list[str], str], T | None],
    ) -> dict[str, T]:
        """Fetch uncached dcids' `arc_name` arc in chunks and merge hits with results in
        first-occurrence input order. `cache=None` treats every dcid as a miss.

        The read sends the bracketed `->[arc_name]` (`_arc_spec`). An empty entry is an absent
        node and caches as `None`, alone or in a group. Omitted dcids follow `node_labels_batch`.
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

        arc_property = _arc_spec([arc_name])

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
            dcid: _pick_arc_values(data[dcid], arc_name=arc_name, field=field, pick=pick, dcid=dcid)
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
        """Read one `/v2/node` page. This mixer repeats continuation tokens for this request shape,
        so discard the whole response and halve the dcid chunk into fresh requests. A front-door
        refusal halves the chunk the same way (`read_refused_halves`). A continuation for one
        dcid is followed page by page when `max_bytes` caps the read, every page counting
        against that one cap (`_page_single_arc`), and raises the read error otherwise.

        Acquire `semaphore` for this POST and release it before recursive retries. `deadline`
        bounds the wait and raises `_ChunkDeadlineExpired` when time expires. A bound request
        deadline (`dfo_data_tools.platform.runtime.request_deadline`) also bounds the wait and raises the configured
        deadline error when it is the one that expires. `max_bytes` caps each decoded response
        (`post_node`).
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
        """The `data` mapping of a `/v2/node` arc page naming `dcids`, after checking that it,
        each named node's data and that node's `arcs` are mappings. A malformed page raises
        the read error."""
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
            if "arcs" in node_data and not isinstance(node_data["arcs"], dict):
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
        """`post_node_counted` with a `semaphore` slot for the POST when one is given.
        `deadline` bounds the wait and raises `_ChunkDeadlineExpired` when time expires. A bound
        request deadline that expires first raises the configured deadline error."""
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
                raise self._deadline_error_cls(f"{_DEADLINE_EXCEEDED_DETAIL}: {detail}")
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
        """Follow the continuation of `first`, the answer for `dcid` read alone, page by page,
        and merge every page's arcs in page order. The pages share one `max_bytes` cap,
        `first_bytes` of it spent on `first`, so the read raises the cap error once their sum
        passes it. A repeated token or a continuation on page `_NODE_ARCS_MANY_MAX_PAGES` raises
        the read error from `GraphNotAdvancingError` without sending another page. A refused or
        malformed page raises the read error. Each page has a `semaphore` slot."""
        merged: dict[str, dict] = {}
        body = first
        read = first_bytes
        token: str | None = None
        pages = 1
        while True:
            data = self._checked_node_page(body, [dcid])
            _merge_node_arcs_page(merged, {dcid: data[dcid]} if dcid in data else {})
            next_token = body.get("nextToken")
            if next_token is None:
                return merged
            if next_token == token:
                detail = f"graph /v2/node repeated the continuation token reading {property_arc}"
            elif pages >= _NODE_ARCS_MANY_MAX_PAGES:
                detail = (
                    f"graph /v2/node still reported a continuation after "
                    f"{_NODE_ARCS_MANY_MAX_PAGES} pages reading {property_arc}"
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
                )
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
        """Fetch `property_arc` in chunks of at most `chunk_size`. Multiple chunks run in a
        per-call pool sized by `node_arc_call_concurrency`, each with a `semaphore` slot for
        its POST when one is given. A failure cancels pending futures. One absolute `deadline`
        bounds every chunk's semaphore wait and request, and `max_bytes` caps each response.
        """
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
        """Return the full `->*` arcs dict, or `None` for an absent node. Delegates to
        `node_arcs_batch`, so both entry points share one code path and cache.
        """
        return self.node_arcs_batch([dcid]).get(dcid)

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        """Fetch each dcid's `->*` arcs in chunks of `node_arc_batch_chunk_size`. This mixer repeats
        continuation tokens for this shape, so chunks halve on continuation. An absent or empty
        result is retried once as a group, except for a single-dcid request. Missing retry results
        raise the configured read error. A node the graph answered with empty arcs when read alone
        (a single-dcid request or a single-suspect retry) caches as `None` under the stamp. An empty
        answer from a multi-dcid group retry is returned uncached, because a `->*` batch can empty
        an entry depending on which other dcids share it. A dcid the response omitted caches
        nothing. Results are deduplicated in
        first-occurrence order. They share the optional cache with `node_arcs`. One absolute
        `deadline` bounds every request and semaphore wait. Past it the configured deadline error
        raises.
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
            arcs = _dedup_wire_arcs(data[dcid].get("arcs", {})) if present else {}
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
                    _dedup_wire_arcs(retry_data[dcid].get("arcs", {}))
                    if retry_data[dcid] is not None
                    else {}
                )
                result[dcid] = arcs or None
                # A group retry can empty several suspects together for the same composition
                # reason as the first batch, so only a dcid read alone is trusted empty.
                if arcs or read_alone:
                    self._remember_arcs(stamp, dcid, result[dcid])

        return result

    def _remember_arcs(self, stamp: GenerationStamp, dcid: str, arcs: dict | None) -> None:
        """Cache a read the graph answered: the arcs, or `None` for a node it confirmed empty."""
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
            raise self._deadline_error_cls(f"{_DEADLINE_EXCEEDED_DETAIL}: {exc}") from exc

    def exists(self, dcid: str) -> bool:
        """`True` if the node has any arcs. Duck-types `search.eval.graph.
        GraphClient`."""
        return self.node_arcs(dcid) is not None

    def exists_batch(self, dcids: list[str]) -> set[str]:
        """Return dcids with arc evidence. Batch-fetch labels first, then probe unlabeled nodes with
        `->*` before classifying them as absent.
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
        """Read every requested property in one `/v2/node` call. Return distinct values in
        first-occurrence order and `()` for an absent arc. Empty `properties` returns `{}`. This
        caller-specified single-node read is uncached.
        """
        if not properties:
            return {}
        body = self._transport.post(NODE_PATH, {"nodes": [dcid], "property": _arc_spec(properties)})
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
        """Return every requested dcid. Missing graph nodes map to `None`. Present nodes map each
        property to distinct values in first-occurrence order, using `()` for an absent arc.

        The mixer caps rows globally and paginates with top-level `nextToken`. Pages merge by dcid
        and property. Repeated tokens or a token beyond `_NODE_ARCS_MANY_MAX_PAGES` raise the read
        error. Initial reads use `node_arc_chunk_size`, `node_arc_call_concurrency` and
        `node_arc_many_total_concurrency`.

        An empty result from a multi-dcid batch is read again alone (a probe). With
        `individual_probe_budget=None` every such dcid is probed. A positive budget first reads
        the empties again as a group and probes those still empty up to the budget, which covers
        the whole call; a group retry of one dcid reads that dcid alone, so it is itself the
        dcid's probe, sent once and counted as one on the bound read tally (`note_probe`). A
        budget of 0 sends neither: the first read's answer stands, and a dcid it omits maps to
        `None`. Probes run on the process-wide probe pool, 16 at a time across all calls, each
        with a `node_arc_many_total_concurrency` slot. Missing retry or probe entries raise the read
        error, and a failed probe raises after cancelling the probes not yet sent. Unprobed
        entries map to `None` and are counted in one log message and, with a budget of 0's
        unconfirmed `None` entries, recorded as unread on the bound read tally (`note_unread`). A
        single-dcid empty result is trusted.

        One absolute `deadline` bounds every request. An entry without `dcid` or `value` contributes
        `UNRESOLVED_NODE`, distinct from an absent arc. This method is uncached.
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
        """Each distinct dcid's `properties` with their targets (`parse_arc_targets`), so a
        target's name and types do not need any separate read, or `None` for a node the graph
        answers with none of them. The dcids are read as `node_arcs_many` reads them, in its
        chunks and pages bounded by `deadline`, and `individual_probe_budget` has its meaning
        there. The default 0 returns the first read's answer, an empty one included. `None`
        reads each empty answer again alone, so `None` for a dcid is the graph's answer for that
        dcid read alone.

        With `cached`, the cache (sized `label_cache_size`) answers the cached dcids under the
        generation stamp, and a node answered with arcs joins it. An empty answer does not,
        since a batch can empty an entry depending on which other dcids share it. A caller
        whose reads no other caller repeats passes `cached=False`, which leaves the cache
        untouched. `max_bytes` caps each decoded response."""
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
        """Each distinct dcid's every outgoing property (`->*`) with its targets
        (`parse_arc_targets`, an unresolvable target marked `UNRESOLVED_NODE`), or `None` for a
        node the graph answers with no arc. The dcids are read as `node_arcs_batch` reads them,
        in its chunks, each halved when the mixer answers a continuation, and an empty answer
        is confirmed as `node_arc_targets_many` confirms it with `individual_probe_budget=None`:
        read again alone, so `None` for a dcid is the graph's answer for that dcid read alone.
        A property every entry of which `dfo_visible` hides is left out. Uncached. One absolute
        `deadline` bounds every request, and `max_bytes` caps each decoded response."""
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
        """Return deduplicated `name` then `alternateName` values in first-occurrence order. Missing
        nodes and nodes without either arc map to `()`. Filter `UNRESOLVED_NODE`. `deadline` follows
        `node_arcs_many`.
        """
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
        """`_confirmed_arcs` over `properties`, the dcids read in `_post_node_arcs_chunked`'s
        chunks and each retry and probe in one paged `_post_node_arcs`, each response capped at
        `max_bytes`."""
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
        """Each of `dcids`' wire `arcs`, `None` for none. `read_all` reads the dcids, and
        `read_again` each retry and probe. An empty answer from a batch of several dcids is
        read again alone (a probe). With `individual_probe_budget=None` every such dcid is
        probed. With a budget, the empties are first read again as a group, and each still
        empty is probed up to the budget. A group of one is that read alone. Probes run on the
        process-wide probe pool. Only an empty answer for a dcid read alone is
        kept as `None`, beside the unprobed ones, which one log message counts and the bound
        read tally records as unread (`note_unread`). A dcid a retry
        or probe omits raises the read error, and a failed probe raises its error after
        cancelling the probes not yet sent. A budget of 0 does not send any retry or probe and returns
        the first read's answers, `None` for a dcid it omits, each `None` but a single dcid's
        empty answer recorded as unread. Each read includes the caller's
        deadline, and the wait for the probes ends at it (`_probe_alone`), so a read past it
        raises and stops the probes."""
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
            # A group retry of one dcid reads it alone, as a probe does.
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
                # The group retry read this dcid alone, as a probe would.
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
        """Read each of `dcids` alone, on the process-wide probe pool, into `result`:
        its arcs, or `None` when the read answers it empty. A read that omits its dcid raises
        the read error. The first failure cancels the reads not yet sent and raises. The wait
        ends at `deadline`, narrowed by a bound request deadline, whether the probes still
        queue behind other callers' or are in flight: it cancels the probes not yet sent and
        raises the deadline error. Each probe's read includes the same deadline and counts on
        the bound read tally (`note_probe`)."""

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
            return (probe_data.get(dcid) or {}).get("arcs", {}) or None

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
                    raise self._deadline_error_cls(_DEADLINE_EXCEEDED_DETAIL) from exc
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
        chunks = list(_chunked(dcids, self._node_arc_chunk_size))
        if len(chunks) <= 1:
            return self._post_node_arcs(
                dcids, properties=properties, deadline=deadline, max_bytes=max_bytes
            )

        def _read_chunk(chunk: Sequence[str]) -> dict:
            return self._post_node_arcs(
                chunk, properties=properties, deadline=deadline, max_bytes=max_bytes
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
    ) -> dict:
        """Page the arcs of `dcids` until exhaustion, each page capped at `max_bytes`. A
        front-door refusal on any page reads the dcids again as two halves
        (`read_refused_halves`)."""
        merged: dict[str, dict] = {}
        token: str | None = None
        for _ in range(_NODE_ARCS_MANY_MAX_PAGES):
            payload: dict = {"nodes": list(dcids), "property": _arc_spec(properties)}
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
                        part, properties=properties, deadline=deadline, max_bytes=max_bytes
                    ),
                )
            _merge_node_arcs_page(merged, body.get("data", {}))
            next_token = body.get("nextToken")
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
                return merged
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {_NODE_ARCS_MANY_MAX_PAGES} pages "
            f"reading arcs for {list(dcids)!r}",
            dcid=", ".join(dcids),
            property=_arc_spec(properties),
        )
        raise self._read_error_cls(str(capped)) from capped

    def _acquire_node_arc_slot(self, deadline: float | None) -> None:
        """Acquire a `node_arcs_many` slot, with `deadline` and a bound request deadline
        (`dfo_data_tools.platform.runtime.request_deadline`) bounding the wait."""
        deadline = bounded_deadline(deadline)
        if deadline is None:
            self._node_arc_many_semaphore.acquire()
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self._node_arc_many_semaphore.acquire(timeout=remaining):
            raise self._deadline_error_cls(_DEADLINE_EXCEEDED_DETAIL)

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """Fetch `->observationProperties` in chunks of `node_arc_batch_chunk_size`, halving on
        continuation. Return distinct targets in first-occurrence order. Absent arcs and nodes map
        to `()`. An empty response is trusted, while an omitted dcid gets one retry.

        A `SingleFlightCache` stores results with capacity at least 1 and coalesces same-generation
        requests. Misses are read in a shared flight whose deadline is
        `observation_properties_flight_timeout_s` from when it starts, whichever caller started
        it. The flight stops scheduling chunks at that deadline and raises `TimeoutError` to every
        caller still waiting. An in-flight chunk finishes and its result is dropped.

        Each caller, the one that started the flight included, stops waiting at the earlier of
        its `declared_role_refresh_deadline` and its bound request deadline, while the flight runs
        on and publishes. A passed refresh deadline raises `TimeoutError`. Otherwise the passed
        request deadline raises the configured deadline error, as every other read does. An error
        the flight raises reaches every waiter unchanged.
        """
        if not dcids:
            return {}
        refresh_deadline = _declared_role_refresh_deadline.get()
        try:
            return self._observation_properties_flight.get_or_fetch_many(
                dcids, self._fetch_observation_properties_many, deadline=refresh_deadline
            )
        except WaitTimeout as exc:
            if refresh_deadline is not None and time.monotonic() >= refresh_deadline:
                raise
            raise self._deadline_error_cls(
                f"{_DEADLINE_EXCEEDED_DETAIL}: waiting on the shared observation-property read"
            ) from exc

    def _fetch_observation_properties_many(
        self, dcids: list[str], deadline: float
    ) -> dict[str, tuple[str, ...]]:
        """Fetch owned misses by the flight's `deadline` and parse target tuples. Raise the read
        error for dcids missing from both the batch and the single-dcid retry.
        """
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
            prop_nodes = _dedup_wire_arcs(arcs).get("observationProperties", {}).get("nodes", [])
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
                property_arc=_arc_spec(["observationProperties"]),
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
        """The default `stat_var` declares for `axis` on its `DEFAULT_FACET_ARCS` arc, read
        from its `->*` arcs through `node_arcs` and its cache (`declared_facet_policy`). An axis
        without an arc reads nothing. `stat_var` may include the `dcid:` prefix materialise
        requests use."""
        arc = DEFAULT_FACET_ARCS.get(axis)
        if arc is None:
            return None
        dcid = stat_var.removeprefix("dcid:")
        arcs = self.node_arcs(dcid)
        return declared_facet_policy(dcid, arc=arc, refs=parse_arcs(arcs or {}, [arc])[arc])

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        """The defaults each of `stat_vars`, bare dcids, declares (`declared_facet_policies`),
        read in one `node_arcs_batch` by `deadline`, which shares its cache with
        `default_facet_policy`."""
        dcids = list(dict.fromkeys(stat_vars))
        return declared_facet_policies(self.node_arcs_batch(dcids, deadline=deadline))

    def cache_stats(self) -> dict[str, int]:
        """The label, arc-target, type and arc caches' counters and entry counts. The caller holds
        the cache lock."""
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
        """The shared observation-property read's counters, entry count and reads in flight. The
        flight guards these with its own lock."""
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
        """Empty the label, arc-target, type and arc caches. The caller holds the cache lock."""
        if self._label_cache is not None:
            self._label_cache.clear()
        if self._arc_targets_cache is not None:
            self._arc_targets_cache.clear()
        if self._type_cache is not None:
            self._type_cache.clear()
        if self._arcs_cache is not None:
            self._arcs_cache.clear()

    def clear_flight(self) -> None:
        """Forget the shared observation-property read's entries and in-flight bookkeeping."""
        self._observation_properties_flight.clear()


class GraphClient:
    """Synchronous reader for the mixer's three `/v2` endpoints. One `httpx.Client` serves all
    methods and concurrent callers. Async callers should use `asyncio.to_thread`. `base_url` is the
    API root, with endpoint paths appended directly.

    Two process-wide pools are independent. `node_arc_total_concurrency` bounds
    `node_arcs_batch` and `node_observation_properties_batch`. `node_arc_many_total_concurrency`
    bounds `node_arcs_many` and `node_names_many` across all concurrent calls. Within one
    `node_arcs_many` call, `node_arc_chunk_size` limits dcids per POST and
    `node_arc_call_concurrency` limits in-flight chunks. Single-dcid confirmation probes run on
    one process-wide pool of `_PROBE_WORKERS` (16) threads. `single_arc_batch_chunk_size` limits label
    and type batches, which run `node_arc_call_concurrency` chunks at a time without a pool.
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
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        user_agent: str | None = None,
        max_attempts: int = 3,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        timer: Callable[[], float] | None = None,
        node_arc_chunk_size: int = _DEFAULT_NODE_ARC_CHUNK_SIZE,
        node_arc_call_concurrency: int = _DEFAULT_NODE_ARC_CALL_CONCURRENCY,
        node_arc_total_concurrency: int = _DEFAULT_NODE_ARC_TOTAL_CONCURRENCY,
        node_arc_many_total_concurrency: int = _DEFAULT_NODE_ARC_MANY_TOTAL_CONCURRENCY,
        single_arc_batch_chunk_size: int = _DEFAULT_SINGLE_ARC_BATCH_CHUNK_SIZE,
        node_arc_batch_chunk_size: int = _DEFAULT_NODE_ARC_BATCH_CHUNK_SIZE,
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
                f"read_error_cls must be a dc_graph.GraphReadError subclass, got {read_error_cls!r}"
            )
        if not (
            isinstance(deadline_error_cls, type)
            and issubclass(deadline_error_cls, GraphDeadlineExceededError)
        ):
            raise TypeError(
                "deadline_error_cls must be a dc_graph.GraphDeadlineExceededError subclass, "
                f"got {deadline_error_cls!r}"
            )
        if not (
            isinstance(cap_error_cls, type) and issubclass(cap_error_cls, GraphCapExceededError)
        ):
            raise TypeError(
                "cap_error_cls must be a dc_graph.GraphCapExceededError subclass, got "
                f"{cap_error_cls!r}"
            )
        # Size the HTTP pool for both independent semaphores to saturate at once.
        _total_node_arc_slots = node_arc_total_concurrency + node_arc_many_total_concurrency
        self._transport = GraphTransport(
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
        Return distinct candidate dcids in mixer order. Names with no candidates map to `[]`. Empty
        input returns `{}`.
        """
        if not names:
            return {}
        body = self.post(_RESOLVE_PATH, {"nodes": list(names), "property": arc}, deadline=deadline)
        by_name: dict[str, list[str]] = {name: [] for name in names}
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


def _pick_arc_values[T](
    node_data: dict,
    *,
    arc_name: str,
    field: str,
    pick: Callable[[list[str], str], T | None],
    dcid: str,
) -> T | None:
    """`pick` over the non-empty `field` values of `node_data`'s `arc_name` arc nodes, a
    `/v2/node` entry that `_checked_node_page` has checked."""
    arcs = node_data.get("arcs", {})
    values = [n.get(field) for n in arcs.get(arc_name, {}).get("nodes", []) if n.get(field)]
    return pick(values, dcid)


def _pick_types(values: list[str], dcid: str) -> tuple[str, ...] | None:
    """The distinct non-empty `values` in first-occurrence order, `None` for none."""
    return tuple(dict.fromkeys(value for value in values if value)) or None


def _arc_entries(arcs: dict, prop: str) -> list[dict]:
    """Return the wire entries of `prop` that `dfo_visible` keeps. Both forward-arc parsers read
    through it."""
    return [e for e in arcs.get(prop, {}).get("nodes", []) if dfo_visible(prop, e.get("dcid"))]


def _dedup_wire_arcs(arcs: dict) -> dict:
    """Keep the first arc node for each `dcid` or `value`, preserving order. Keep one unresolved
    entry per property, keyed by `None`. Entries are read through `_arc_entries`.
    """
    deduped: dict = {}
    for prop in arcs:
        seen: set[str | None] = set()
        kept = []
        for entry in _arc_entries(arcs, prop):
            key = entry.get("dcid") or entry.get("value")
            if key in seen:
                continue
            seen.add(key)
            kept.append(entry)
        deduped[prop] = {"nodes": kept}
    return deduped


def _merge_node_arcs_page(merged: dict[str, dict], page_data: dict) -> None:
    """Append each page's nodes to the existing `(dcid, property)` entry in page order."""
    for dcid, node_data in page_data.items():
        node_entry = merged.setdefault(dcid, {"arcs": {}})
        page_arcs = (node_data or {}).get("arcs", {})
        for prop, prop_data in page_arcs.items():
            nodes = node_entry["arcs"].setdefault(prop, {"nodes": []})["nodes"]
            nodes.extend(prop_data.get("nodes", []))


def declared_facet_policy(
    stat_var: str, *, arc: str, refs: Sequence[str]
) -> FacetDefaultPolicy | None:
    """The default facet policy `stat_var` declares through `refs`, the distinct targets of its
    `arc` (`DEFAULT_FACET_ARCS`). The policy names `arc` as its `policy_node`, so a trace
    records which declaration chose the facet. `None` when the `StatVar` has no target, and
    `None` with an error log, once per process for each `StatVar` and arc, when it includes
    several, since two defaults decide nothing and the unbound axis takes the deployment
    ranking, as it does without a declaration."""
    if not refs:
        return None
    if len(refs) > 1:
        if _CONFLICTING_DECLARATIONS_LOGGED.get((stat_var, arc)) is None:
            _CONFLICTING_DECLARATIONS_LOGGED.put((stat_var, arc), True)
            logger.error(
                "%s declares %d values on %s, so no default applies: %s",
                stat_var,
                len(refs),
                arc,
                list(refs),
            )
        return None
    return FacetDefaultPolicy(
        resolved_ref=refs[0],
        policy_node=arc,
        policy_version=_GRAPH_DECLARED_POLICY_VERSION,
        selection_reason=_GRAPH_DECLARED_SELECTION_REASON,
    )


def declared_facet_policies(
    arcs_by_dcid: Mapping[str, dict | None],
) -> dict[str, dict[str, FacetDefaultPolicy]]:
    """The default each `StatVar` of `arcs_by_dcid`, its `->*` arcs, declares on each facet
    axis (`DEFAULT_FACET_ARCS`, `declared_facet_policy`), by `StatVar` and then by axis. Omit
    a `StatVar` or axis without a declaration."""
    declared: dict[str, dict[str, FacetDefaultPolicy]] = {}
    for dcid, arcs in arcs_by_dcid.items():
        axes = {
            axis: policy
            for axis, arc in DEFAULT_FACET_ARCS.items()
            if (
                policy := declared_facet_policy(
                    dcid, arc=arc, refs=parse_arcs(arcs or {}, [arc])[arc]
                )
            )
            is not None
        }
        if axes:
            declared[dcid] = axes
    return declared


def parse_arcs(
    arcs: dict, properties: Sequence[str], *, mark_unresolved: bool = False
) -> dict[str, tuple[str, ...]]:
    """Return distinct values for each requested property in first-occurrence order. Missing
    properties map to `()`. Entries without `dcid` or `value` are dropped unless
    `mark_unresolved=True`, which inserts `UNRESOLVED_NODE` to distinguish an unresolvable target
    from an absent arc. Entries are read through `_arc_entries`.
    """

    def resolved_value(entry: dict) -> str | None:
        value = entry.get("dcid") or entry.get("value")
        if value is not None:
            return value
        return UNRESOLVED_NODE if mark_unresolved else None

    return {
        prop: tuple(
            dict.fromkeys(
                value
                for entry in _arc_entries(arcs, prop)
                if (value := resolved_value(entry)) is not None
            )
        )
        for prop in properties
    }


def parse_arc_targets(
    arcs: dict, properties: Sequence[str], *, mark_unresolved: bool = False
) -> dict[str, tuple[ArcTarget, ...]]:
    """Each of `properties` with its distinct targets in first-occurrence order, `()` for a
    missing property. A target is a node `dcid` or a literal `value`, so a node and a literal
    with the same text are two targets, each with the provenances of its entries. A
    target's name and types come from its first entry, its provenances from all of them. An
    entry with neither `dcid` nor `value` is dropped, or with `mark_unresolved` is one node
    target `UNRESOLVED_NODE` per property. Entries are read through `_arc_entries`."""
    parsed: dict[str, tuple[ArcTarget, ...]] = {}
    for prop in properties:
        entries: dict[tuple[bool, str], list[dict]] = {}
        for entry in _arc_entries(arcs, prop):
            is_node = bool(entry.get("dcid"))
            value = entry.get("dcid") or entry.get("value")
            if value is None and mark_unresolved:
                is_node, value = True, UNRESOLVED_NODE
            if value is not None:
                entries.setdefault((is_node, value), []).append(entry)
        targets: list[ArcTarget] = []
        for (is_node, value), value_entries in entries.items():
            first = value_entries[0]
            targets.append(
                ArcTarget(
                    value=value,
                    name=first.get("name") if is_node else None,
                    types=tuple(first.get("types", ())) if is_node else (),
                    provenances=_entry_provenances(value_entries),
                    literal=not is_node,
                )
            )
        parsed[prop] = tuple(targets)
    return parsed


class _ArcSubjectFold:
    """Each subject's facts, folded from the wire entries of a reverse-arc walk as they
    arrive: every distinct name and every `provenanceId`."""

    def __init__(self) -> None:
        self._names: dict[str, set[str]] = {}
        self._provenances: dict[str, set[str]] = {}

    def __call__(self, dcid: str, entry: dict) -> None:
        if dcid not in self._names:
            self._names[dcid] = set()
            self._provenances[dcid] = set()
        if (name := entry.get("name")) is not None:
            self._names[dcid].add(name)
        if provenance := entry.get("provenanceId"):
            self._provenances[dcid].add(provenance)

    def subject(self, dcid: str) -> ArcSubject:
        """`dcid` as an `ArcSubject` over the entries folded for it."""
        return ArcSubject(
            dcid=dcid,
            names=tuple(sorted(self._names[dcid])),
            provenances=tuple(sorted(self._provenances[dcid])),
        )


class _InArcFold:
    """One `(node, property)` listing of a bracket in-arc read: its distinct subjects in
    first-occurrence order, each with the names, types and provenances of every entry read for it."""

    def __init__(self) -> None:
        self._entries: dict[str, list[dict]] = {}

    @property
    def count(self) -> int:
        """The distinct subjects folded."""
        return len(self._entries)

    def holds(self, entry: dict) -> bool:
        """Whether `entry` names a subject already folded."""
        return entry["dcid"] in self._entries

    def add(self, entry: dict, *, limit: int) -> bool:
        """Fold `entry`. False once it names a subject beyond the `limit`th, which it leaves
        out."""
        dcid = entry["dcid"]
        if dcid not in self._entries and len(self._entries) >= limit:
            return False
        self._entries.setdefault(dcid, []).append(entry)
        return True

    def subjects(self, prop: str) -> Iterator[InArcSubject]:
        for dcid, entries in self._entries.items():
            yield InArcSubject(
                dcid=dcid,
                property=prop,
                name=display_name((n for e in entries if (n := e.get("name"))), dcid),
                types=tuple(dict.fromkeys(t for e in entries for t in e.get("types", ()))),
                provenances=_entry_provenances(entries),
            )


def _entry_provenances(entries: Iterable[dict]) -> tuple[str, ...]:
    """The distinct `provenanceId`s of `entries`, sorted and interned, so cached
    targets share one string per provenance. Entries without one add nothing."""
    return tuple(sorted({sys.intern(p) for entry in entries if (p := entry.get("provenanceId"))}))


def display_name(names: Iterable[str], dcid: str) -> str | None:
    """The one display name of node `dcid` among its `name` values: the greatest by code point,
    `None` where it has none. The graph keys arcs on provenance, so a node can include several names
    in an order the read does not fix. Taking the greatest gives the same name whatever the order.
    A name equal to the dcid, which some imports assert, an empty name, and `UNRESOLVED_NODE` are
    no name."""
    return max(
        (name for name in names if name and name not in (dcid, UNRESOLVED_NODE)), default=None
    )


def label_or_self_name(names: Collection[str], dcid: str) -> str | None:
    """The `display_name` of node `dcid`, or the dcid itself for a node named only by its
    dcid. `node_label` answers this, and `exists_batch` reads the self-name as evidence the
    node exists."""
    return display_name(names, dcid) or (dcid if dcid in names else None)


def _sent_payload(path: str, payload: dict | None) -> dict | None:
    """`payload` with a lone dcid named twice when it is a one-hop outgoing `/v2/node` read
    naming one dcid (a property of `->*`, `->p` or `->[p1,p2,...]`) with no `limit` and no
    `nextToken`; every other body as given. api.datacommons.org, which the dev and UN mixers
    forward base-graph reads to, serves truncated answers from a response cache keyed on the
    exact request bytes for some lone reads (no `name` for `country/JPN`, only `typeOf` from
    its `->*`), and naming the dcid twice changes the key and returns the whole answer under
    that dcid once.

    A mixer pages a doubled list counting each edge once per copy, so a doubled read is kept
    only when it is complete in one page (`_carries_token`). A paged or limited read goes as
    given, and so does every page after the first."""
    if path != NODE_PATH or payload is None:
        return payload
    if "limit" in payload or "nextToken" in payload:
        return payload
    nodes = payload.get("nodes")
    prop = payload.get("property")
    if not isinstance(nodes, list) or len(nodes) != 1:
        return payload
    if not isinstance(prop, str) or not _ONE_HOP_OUT_ARC.fullmatch(prop):
        return payload
    return {**payload, "nodes": [nodes[0], nodes[0]]}


_ONE_HOP_OUT_ARC: Final = re.compile(r"->(\*|[^\[\]{}+*,<>-]+|\[[^\[\]{}+*<>-]+\])")
"""One outgoing hop with no transitive `+`, no `{...}` filter and no chained `->` or `<-`:
`->*`, `->p` or `->[p1,p2,...]` (`_sent_payload`)."""


def _carries_token(body: object) -> bool:
    """Whether a `/v2/node` answer names a further page."""
    return isinstance(body, dict) and bool(body.get("nextToken"))


def _arc_spec(properties: Sequence[str]) -> str:
    """`"->[p1,p2,...]"`, bracketed for one property too. The dev mixer answers a one-node
    `->name` read with an empty entry for nodes that have a name (`country/NGA`), and answers
    `->[name]` with the name, alone and grouped."""
    for prop in properties:
        reject_unsafe_property_token(prop)
    return f"->[{','.join(properties)}]"


def _reverse_arc_spec(property: str, filters: Mapping[str, str] | None) -> str:
    """`"<-prop"` bare, or `"<-prop{k:v,...}"` with `filters` applied,
    sorted by key for a deterministic request."""
    reject_unsafe_property_token(property)
    if not filters:
        return f"<-{property}"
    for key, value in filters.items():
        reject_unsafe_filter_token(key)
        reject_unsafe_filter_token(value)
    pairs = ",".join(f"{key}:{value}" for key, value in sorted(filters.items()))
    return f"<-{property}{{{pairs}}}"


def reject_unsafe_property_token(token: str) -> None:
    """Validate a property token for `->prop`, `<-prop` or `->[p1,p2,...]` syntax. Raise
    `ValueError` for reserved delimiters or whitespace.
    """
    _reject_unsafe_token(token, _UNSAFE_PROPERTY_CHARS)


def reject_unsafe_filter_token(token: str) -> None:
    """Validate a filter key or value for `<-prop{k:v,...}` syntax. Raise `ValueError` for
    reserved delimiters or whitespace.
    """
    _reject_unsafe_token(token, _UNSAFE_FILTER_CHARS)


def _reject_unsafe_token(token: str, unsafe_chars: frozenset[str]) -> None:
    if any(char in unsafe_chars or char.isspace() for char in token):
        raise ValueError(
            f"token {token!r} cannot be safely embedded in the graph's inline expression syntax"
        )


def _chunked(seq: Sequence[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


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


def _parse_ordered_facets(
    ordered_facets: list[dict], top_facets_map: dict, *, with_dates: bool
) -> list[Facet]:
    """Build one pair's `orderedFacets` blocks and merge those sharing a `facet_id`.
    `with_dates` says whether the read selected dates.
    """
    return _merge_facets_by_id(
        [_build_facet(raw, top_facets_map, with_dates=with_dates) for raw in ordered_facets]
    )


def _build_facet(raw: dict, top_facets_map: dict, *, with_dates: bool) -> Facet:
    """Build one `orderedFacets` block, joining its metadata from the top-level `facets` map.
    Observations without a date are left out of `dates` and `values`.
    """
    facet_id = raw.get("facetId")
    facet_meta = top_facets_map.get(facet_id, {}) if facet_id else {}
    obs_count = raw.get("obsCount", 0)
    dated = [(o["date"], o.get("value")) for o in raw.get("observations", []) if o.get("date")]
    return Facet(
        facet_id=facet_id,
        provenance_id=facet_meta.get("provenanceId"),
        measurement_method=facet_meta.get("measurementMethod"),
        unit=facet_meta.get("unit"),
        scaling_factor=facet_meta.get("scalingFactor"),
        obs_count=obs_count,
        earliest_date=raw.get("earliestDate"),
        latest_date=raw.get("latestDate"),
        observation_period=facet_meta.get("observationPeriod"),
        dates=tuple(date for date, _ in dated),
        values=tuple(value for _, value in dated),
        dates_complete=not with_dates or len(dated) >= obs_count,
    )


def _merge_facets_by_id(facets: list[Facet]) -> list[Facet]:
    """Merge blocks by `facet_id` in first-seen order, summing counts, widening date bounds and
    concatenating dated observations. Keep id-less blocks separate.
    """
    result: list[Facet] = []
    index_by_id: dict[str, int] = {}
    for facet in facets:
        if facet.facet_id is None:
            result.append(facet)
            continue
        existing_index = index_by_id.get(facet.facet_id)
        if existing_index is None:
            index_by_id[facet.facet_id] = len(result)
            result.append(facet)
        else:
            existing = result[existing_index]
            result[existing_index] = replace(
                existing,
                obs_count=existing.obs_count + facet.obs_count,
                earliest_date=earliest_date(existing.earliest_date, facet.earliest_date),
                latest_date=latest_date(existing.latest_date, facet.latest_date),
                dates=existing.dates + facet.dates,
                values=existing.values + facet.values,
                dates_complete=existing.dates_complete and facet.dates_complete,
                annual_evidence=existing.reads_annual and facet.reads_annual,
            )
    return result


def earliest_date(a: str | None, b: str | None) -> str | None:
    """The merge rule for two facets sharing one identity's `earliest_date`."""
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def latest_date(a: str | None, b: str | None) -> str | None:
    """The merge rule for two facets sharing one identity's `latest_date`."""
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)
