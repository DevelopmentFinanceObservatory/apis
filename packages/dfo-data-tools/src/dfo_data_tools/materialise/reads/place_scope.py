"""The default place scope: the places a `StatVar` covers in a request that names no place.

It is every place `/availability` lists with observations, at every level, checked against the
graph's nodes, else Earth's countries with data (or Earth). Search and the datasets mint both read
it through `read_default_presence`, so they agree. A fallback taken for time or a transient failure
is for one request only and is listed in `DefaultPresence.unsettled`. A settling read waits for each
read to end, so it takes one only when that read ends unsettled.

Availability counts observations under every provenance and origin admission applies later, so a
scope can have a place that serves no row. The countries fallback counts admitted facets only.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import threading
import time
import weakref
from collections import deque
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Final, NamedTuple, Protocol

from cachetools import TLRUCache

from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.presence import recording_presence
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxClientError,
)
from dfo_data_tools.datacommons.sdmx.query import (
    EntityFilter,
)
from dfo_data_tools.datacommons.sdmx.slots import (
    GetClaim,
)
from dfo_data_tools.platform.generation.stamp import GenerationStamp, ttu_from_stamp_key
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import log_event

logger = logging.getLogger(__name__)

DEFAULT_SCOPE_PARENT: Final = "Earth"
"""Earth's total; a scope of it alone is worldwide."""

DEFAULT_SCOPE_CHILD_TYPE: Final = "Country"
SETTLE_SECONDS: Final = 15.0
"""How long an unfiltered read runs, from when it has its GET slot, before it ends unsettled. The
slowest full answers and server errors on dev take up to 14 s.
"""

PLACE_CHECK_SECONDS: Final = 4.0
"""The window for a call's node check; a batch past it gives its variables their countries."""

CHECK_AGAIN_RESERVE_SECONDS: Final = 30.0
"""Time the deadline must leave after a second node check, for the reads that follow."""

AVAILABILITY_WORKERS: Final = 16
"""Availability reads running at once, past which only a read that a call waits for starts. Equals
the ordinary slots of Search's SDMX GET cap at the default total (`SDMX_TOTAL_SEMAPHORE`).
"""

AWAITED_RESERVE: Final = 4
"""Settle threads kept free of reads no call waits for, so slow abandoned reads cannot hold every
thread past a later call's `EVERY_PLACE_SECONDS`.
"""

SETTLE_THREADS: Final = 2 * AVAILABILITY_WORKERS
"""Reads past `AVAILABILITY_WORKERS` start only for a call waiting on them. Search's GET slots
(`ClaimedSlots`) apply the same reserve rule.
"""

MEMO_MAX_PLACES: Final = 2_000_000
"""The memo's bound in places, a fallback marker counting one."""

CHECKED_MAX_PLACES: Final = 200_000
"""Past this many checked places under one key, the answers are dropped and read again."""

CHECKED_MAX_SOURCES: Final = 4
SUBJECT_ROLE: Final = "observationAbout"
_NODE_PROBE: Final = ("typeOf",)
"""Every place node has this arc."""
FELL_BACK_EVENT: Final = "place_scope_fell_back"
LOGGED_STAT_VARS: Final = 5
SERVER_ERROR: Final = 500
GATEWAY_STATUSES: Final = frozenset({502, 503, 504})
"""A later read can answer differently, so a fallback on these is not memoised."""
READ_FAILURES: Final = (SdmxClientError, GraphReadError, ValueError)
"""Besides any error with an `upstream_status`."""


class DefaultScopeUnknownError(GraphReadError):
    """Earth's containment read named no country.

    Treated as "no country", it would serve Earth's worldwide total in place of every country, so
    both doors refuse it as a retryable upstream failure.
    """


class PlaceScopeReadError(GraphReadError):
    """A `StatVar`'s availability read failed in a way the countries fallback does not cover.

    `upstream_status` is `None` when no response arrived. Both doors refuse it as retryable.
    """


class PlaceScopeDeadlineError(TimeoutError):
    """The request's deadline ran out before the scope was read; both doors answer 504 `timeout`."""

    def __init__(self, stat_vars: Sequence[str]) -> None:
        super().__init__(
            f"the request's deadline ran out before the default place scope of "
            f"{list(stat_vars)!r} was read"
        )
        self.stat_vars = tuple(stat_vars)


class AvailabilityReader(Protocol):
    """The SDMX `/availability` read.

    `max_values` and `max_bytes` raise `SdmxCapExceededError`. `deadline` bounds the read and
    `read_seconds` bounds it from when it has its GET slot; either expiry raises `TimeoutError`. A
    failed read raises an error with the response's `upstream_status`.
    """

    def source_key(self) -> str:
        """Equal for two readers exactly when they read the same backend. The memo keys on it."""
        ...

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]: ...


class PresenceReader(Protocol):
    def generation_stamp(self) -> GenerationStamp:
        """Without I/O."""
        ...

    def source_key(self) -> str:
        """Equal for two clients exactly when they read the same backends. The memo keys on it."""
        ...

    def un_availability(self) -> AvailabilityReader | None:
        """`None` when the client reaches no UN deployment. UN variables are absent from our mixer's
        SDMX.
        """
        ...

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> Mapping[str, Mapping[str, tuple[str, ...]] | None]:
        """Arcs by dcid, `None` for a dcid with no node.

        Raises `GraphReadError`, or `GraphDeadlineExceededError` when `deadline` ends the read.
        """
        ...

    def child_places_batch(
        self, parent_dcids: list[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]: ...

    def entities_with_data_by_variable(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]: ...


@dataclass(frozen=True)
class DefaultPlaceScope:
    """A default scope, in `scope_places` order.

    `every_place` is false for countries or Earth, taken when the full list was too large or
    unavailable. `settled` is false for a fallback taken for this request only; equality ignores it.
    """

    places: tuple[str, ...]
    every_place: bool
    settled: bool = field(default=True, compare=False)


NO_DEFAULT_SCOPE: Final = DefaultPlaceScope(places=(), every_place=True)
"""Also the scope of a request that binds a place."""


@dataclass(frozen=True)
class DefaultPresence:
    """The default scopes of a set of `StatVar`s.

    `unsettled` names those whose countries fallback is for this request only. `cold_read` names the
    probes whose read this request waited for, counted against `MAX_COLD_READS_PER_REQUEST`.
    `unsettled_keys` is the memo key each of `unsettled` was read under, for `current_scope`.
    `probed` names the variables read outside `consulted`.
    """

    countries: tuple[str, ...]
    scopes: Mapping[str, DefaultPlaceScope]
    unsettled: frozenset[str] = field(default_factory=frozenset)
    cold_read: frozenset[str] = field(default_factory=frozenset)
    unsettled_keys: Mapping[str, MemoKey] = field(default_factory=dict, compare=False, repr=False)
    probed: frozenset[str] = field(default_factory=frozenset, compare=False, repr=False)

    @property
    def cold_reads(self) -> int:
        return len(self.cold_read)

    def scope(self, stat_var: str) -> DefaultPlaceScope:
        """Raises `AssertionError` for a `StatVar` the read did not cover."""
        scope = self.scopes.get(stat_var)
        if scope is None:
            raise AssertionError(f"no default-scope presence was read for {stat_var!r}")
        return replace(scope, settled=False) if stat_var in self.unsettled else scope

    def current_scope(self, stat_var: str) -> DefaultPlaceScope:
        """`scope`, marked settled when the memo has since settled it to the same scope.

        A definite fallback settles with no comparison: under the same memo key its countries scope
        is the same read that gave the scope here.
        """
        scope = self.scope(stat_var)
        if scope.settled or (key := self.unsettled_keys.get(stat_var)) is None:
            return scope
        with lock:
            memoised = memo.get(key)
        if memoised is Fallback.DEFINITE or memoised == scope:
            return replace(scope, settled=True)
        return scope

    def facet_entities(self, stat_vars: Iterable[str]) -> list[str]:
        """One facet read at these places covers every member's scope."""
        return list(self.union_scope(stat_vars).places)

    def union_scope(self, stat_vars: Iterable[str]) -> DefaultPlaceScope:
        return union_of_scopes(self.scope(stat_var) for stat_var in dict.fromkeys(stat_vars))

    def merged(self, other: DefaultPresence) -> DefaultPresence:
        """This presence plus what only `other` covers, preferring a settled scope over an unsettled
        one.
        """
        theirs = frozenset(
            sv
            for sv in other.scopes
            if sv not in self.scopes or (sv in self.unsettled and sv not in other.unsettled)
        )
        source = {**dict.fromkeys(self.scopes, self), **dict.fromkeys(theirs, other)}
        return DefaultPresence(
            countries=self.countries or other.countries,
            scopes={sv: side.scopes[sv] for sv, side in source.items()},
            unsettled=frozenset(sv for sv, side in source.items() if sv in side.unsettled),
            cold_read=self.cold_read | other.cold_read,
            unsettled_keys={
                sv: side.unsettled_keys[sv]
                for sv, side in source.items()
                if sv in side.unsettled_keys
            },
            probed=frozenset(sv for sv, side in source.items() if sv in side.probed),
        )


@dataclass(frozen=True, slots=True)
class Listed:
    """Not yet checked against the graph's nodes."""

    places: tuple[str, ...]


class Fallback(Enum):
    """An availability read that answers with countries. `DEFINITE` is memoised. `TRANSIENT`
    applies only to the current request. `OVER_CAP` is a definite outcome whose list passed a
    cap: the read alone gives it (`default_presence.every_place`), and it is memoised as
    `DEFINITE`."""

    OVER_CAP = "over cap"
    DEFINITE = "definite"
    TRANSIENT = "transient"


type Outcome = Listed | Fallback


class MemoKey(NamedTuple):
    """A memo and flight key.

    `stamp` leads because `ttu_from_stamp_key` reads it first. Readers of different backends never
    share an entry. `scope` digests the source scope, as the countries fallback counts only the
    facets it admits. `read_default_presence` applies no unit filter.
    """

    stamp: str
    availability: str
    graph: str
    stat_var: str
    scope: str | None


def scope_digest(scope: frozenset[str] | None) -> str | None:
    """Keeps keys small, as the memo's budget counts places alone."""
    if scope is None:
        return None
    return hashlib.sha256("\n".join(sorted(scope)).encode()).hexdigest()


type _Memoised = DefaultPlaceScope | Listed | Fallback


def _memo_size(value: _Memoised) -> int:
    return 1 if isinstance(value, Fallback) else max(1, len(value.places))


lock = threading.Lock()
memo: TLRUCache[MemoKey, _Memoised] = TLRUCache(
    maxsize=MEMO_MAX_PLACES, ttu=ttu_from_stamp_key, getsizeof=_memo_size
)
"""Settled scopes, and definite availability outcomes awaiting a node check or countries. Guarded by
`lock`.
"""
flights: dict[MemoKey, Future[Outcome]] = {}
"""Unfinished availability reads, one per key. Guarded by `lock`."""
on_pool: set[Future[Outcome]] = set()
"""Flights submitted to `pool`; the rest wait in `lanes`. Guarded by `lock`."""
waiters: dict[Future[Outcome], int] = {}
"""Calls waiting on each flight; a flight with none has no entry. Guarded by `lock`."""
_claims: weakref.WeakKeyDictionary[Future[Outcome], GetClaim] = weakref.WeakKeyDictionary()


class RequestWaits(weakref.WeakSet[Future[Outcome]]):
    """`logged` is set once the request's missed wait has its log line."""

    logged: bool = False


request_waits: contextvars.ContextVar[RequestWaits | None] = contextvars.ContextVar(
    "place_scope_request_waits", default=None
)
"""The reads this request has waited its window for (`waiting_once`). Guarded by `lock`."""
lanes: deque[deque[Read]] = deque()
"""Each call's lane of unsubmitted reads, served round-robin. Guarded by `lock`."""
check_pool = ThreadPoolExecutor(max_workers=AVAILABILITY_WORKERS, thread_name_prefix="place-check")
"""For the probe node check that runs beside the consulted one."""


class ChecksKey(NamedTuple):
    """`stamp` leads because `ttu_from_stamp_key` reads it first."""

    stamp: str
    graph: str


@dataclass(slots=True)
class _PlaceChecks:
    """`held` maps a checked place to whether it has a node, `reading` a place to the future of its
    read, and `consulted` has the reads a consulted batch owns.
    """

    held: dict[str, bool] = field(default_factory=dict)
    reading: dict[str, Future[frozenset[str]]] = field(default_factory=dict)
    consulted: set[Future[frozenset[str]]] = field(default_factory=set)


_checks: TLRUCache[ChecksKey, _PlaceChecks] = TLRUCache(
    maxsize=CHECKED_MAX_SOURCES, ttu=ttu_from_stamp_key
)
"""Guarded by `lock`."""


class SeriesList(NamedTuple):
    stat_var: str
    backend: str


class PassedCaps(Protocol):
    """Neither method raises, and each bounds the time it takes."""

    def listed(self, series: Collection[SeriesList]) -> Collection[SeriesList]:
        """None when the store cannot say."""
        ...

    def record(self, series: SeriesList) -> None:
        """Does not wait for the store."""
        ...


_passed_caps: list[PassedCaps] = []
"""Newest last. Guarded by `lock`."""


@contextlib.contextmanager
def use_passed_caps(store: PassedCaps) -> Generator[None]:
    """The memo is process-wide, so apps sharing a process share the store opened last."""
    with lock:
        _passed_caps.append(store)
    try:
        yield
    finally:
        with lock:
            _passed_caps.remove(store)


def passed_caps() -> PassedCaps | None:
    with lock:
        return _passed_caps[-1] if _passed_caps else None


def clear_memo() -> None:
    """Reads still running memoise under their previous key."""
    with lock:
        memo.clear()
        _checks.clear()


def memo_stats() -> Mapping[str, int]:
    with lock:
        return {"entries": len(memo), "places": int(memo.currsize), "in_flight": len(flights)}


def earth_countries(graph: PresenceReader, *, deadline: float | None = None) -> tuple[str, ...]:
    """Raises `DefaultScopeUnknownError` on none."""
    countries = tuple(
        graph.child_places_batch(
            [DEFAULT_SCOPE_PARENT], DEFAULT_SCOPE_CHILD_TYPE, deadline=deadline
        ).get(DEFAULT_SCOPE_PARENT, [])
    )
    if not countries:
        raise DefaultScopeUnknownError(
            f"the containment read of {DEFAULT_SCOPE_PARENT!r} named no "
            f"{DEFAULT_SCOPE_CHILD_TYPE!r}, so the default place scope is unknown"
        )
    return countries


def scope_places(places: Iterable[str]) -> tuple[str, ...]:
    """The one order every door states a scope in: by dcid, then Earth last."""
    distinct = set(places)
    earth = (DEFAULT_SCOPE_PARENT,) if DEFAULT_SCOPE_PARENT in distinct else ()
    return (*sorted(distinct - {DEFAULT_SCOPE_PARENT}), *earth)


def scope_of_places(places: Iterable[str], *, every_place: bool) -> DefaultPlaceScope:
    """An empty scope keeps `every_place`, so an empty countries fallback still reads as a fallback."""
    return DefaultPlaceScope(places=scope_places(places), every_place=every_place)


def union_of_scopes(scopes: Iterable[DefaultPlaceScope]) -> DefaultPlaceScope:
    scopes = list(scopes)
    union = scope_of_places(
        (place for scope in scopes for place in scope.places),
        every_place=all(scope.every_place for scope in scopes),
    )
    return replace(union, settled=all(scope.settled for scope in scopes))


def is_worldwide(places: Sequence[str]) -> bool:
    return tuple(places) == (DEFAULT_SCOPE_PARENT,)


class Read(NamedTuple):
    """The read runs in `context`, the queuing call's, whichever thread submits it."""

    key: MemoKey
    reader: AvailabilityReader
    flight: Future[Outcome]
    context: contextvars.Context


def next_read() -> Read | None:
    """Take the next read off its lane, or `None`. The caller has `lock`.

    A read no call waits on starts only below `AVAILABILITY_WORKERS - AWAITED_RESERVE` such reads
    and `AVAILABILITY_WORKERS` running. A waited read also starts within `AWAITED_RESERVE` beyond
    the unwaited ones, up to `SETTLE_THREADS`.
    """
    running = len(on_pool)
    unawaited = sum(1 for flight in on_pool if flight not in waiters)
    awaited_open = running < min(
        SETTLE_THREADS, max(AVAILABILITY_WORKERS, unawaited + AWAITED_RESERVE)
    )
    if not awaited_open:
        return None
    unawaited_open = (
        running < AVAILABILITY_WORKERS and unawaited < AVAILABILITY_WORKERS - AWAITED_RESERVE
    )
    for _ in range(len(lanes)):
        lane = lanes.popleft()
        read = None
        while lane and read is None:
            candidate = lane[0]
            flight = candidate.flight
            if flights.get(candidate.key) is not flight or flight.done() or flight in on_pool:
                lane.popleft()
            elif flight in waiters or unawaited_open:
                read = lane.popleft()
            else:
                break
        if lane:
            lanes.append(lane)
        if read is not None:
            return read
    return None


def unwaited_backlog() -> int:
    """The caller has `lock`."""
    return sum(1 for flight in flights.values() if flight not in on_pool and flight not in waiters)


@contextlib.contextmanager
def waiting_once() -> Generator[None]:
    """Make a request wait `EVERY_PLACE_SECONDS` for each read at most once.

    A call outside this context waits for each read it joins.
    """
    if request_waits.get() is not None:
        yield
        return
    token = request_waits.set(RequestWaits())
    try:
        yield
    finally:
        request_waits.reset(token)


def waited_out(key: MemoKey | None, waited: RequestWaits | None) -> bool:
    """The caller has `lock`."""
    return (
        key is not None
        and waited is not None
        and (flight := flights.get(key)) is not None
        and flight in waited
    )


def log_missed_wait(missed: Sequence[str], request: RequestWaits | None) -> None:
    """Log once per request that reads outran a call's window. The caller does not have `lock`."""
    with lock:
        if request is not None:
            if request.logged:
                return
            request.logged = True
        running = len(on_pool)
        queued = sum(1 for flight in flights.values() if flight not in on_pool)
        unwaited = unwaited_backlog() + sum(1 for flight in on_pool if flight not in waiters)
    log_event(
        logger,
        logging.WARNING,
        FELL_BACK_EVENT,
        limit="wait",
        stat_vars=len(missed),
        stat_var_ids=list(missed[:LOGGED_STAT_VARS]),
        reads_running=running,
        reads_queued=queued,
        reads_unwaited=unwaited,
    )


def join_wait(flight: Future[Outcome]) -> None:
    """The caller has `lock`."""
    waiters[flight] = waiters.get(flight, 0) + 1
    claim_of(flight).waited = True


def end_wait(flight: Future[Outcome]) -> None:
    """The caller has `lock`."""
    if (count := waiters.get(flight, 0) - 1) > 0:
        waiters[flight] = count
        return
    waiters.pop(flight, None)
    claim_of(flight).waited = False


def claim_of(flight: Future[Outcome]) -> GetClaim:
    """The flight's `GetClaim`. A GET slot's admission reads its `waited` flag without `lock`."""
    claim = _claims.get(flight)
    if claim is None:
        claim = _claims[flight] = GetClaim()
    return claim


def fallback(stat_var: str, outcome: Fallback, cause: str) -> Fallback:
    logger.warning(
        "The default place scope of %r falls back to its countries (%s): %s",
        stat_var,
        outcome.value,
        cause,
    )
    return outcome


def check_lists(
    listed: Mapping[str, Sequence[str]],
    *,
    consulted: Collection[str],
    tolerant: bool,
    graph: PresenceReader,
    key: ChecksKey,
    deadline: float | None,
) -> dict[str, frozenset[str] | None]:
    """Each list's places that have a graph node, `None` where the check failed or ran too long.

    Consulted and probe lists are checked in separate batches under one window, so the consulted
    batch never waits on the probe batch. With `tolerant`, a probe batch's graph read failure or
    deadline leaves its lists unchecked; otherwise it propagates. A deadline the consulted batch
    meets raises `PlaceScopeDeadlineError`.
    """
    deciding = {sv: places for sv, places in listed.items() if sv in consulted}
    probes = {sv: places for sv, places in listed.items() if sv not in consulted}
    window = time.monotonic() + PLACE_CHECK_SECONDS
    if not deciding or not probes:
        try:
            known = graph_places(
                listed,
                graph=graph,
                key=key,
                deadline=deadline,
                window=window,
                consulted=bool(deciding),
            )
        except GraphReadError as exc:
            if deciding or not tolerant:
                raise
            places = len({place for places in listed.values() for place in places})
            _check_fallback(listed, places=places, cause=exc)
            known = None
        return dict.fromkeys(listed, known)
    consulted_places = frozenset(place for places in deciding.values() for place in places)
    probe_only = {
        sv: [place for place in places if place not in consulted_places]
        for sv, places in probes.items()
    }

    def check_probes() -> frozenset[str] | None:
        return graph_places(
            probe_only, graph=graph, key=key, deadline=deadline, window=window, consulted=False
        )

    probe_check = submit_with_context(check_pool, check_probes)
    try:
        consulted_known = graph_places(
            deciding, graph=graph, key=key, deadline=deadline, window=window, consulted=True
        )
        probe_known = _probe_outcome(probe_check, probe_only, window=window, tolerant=tolerant)
    finally:
        probe_check.cancel()
    checked: dict[str, frozenset[str] | None] = dict.fromkeys(deciding, consulted_known)
    for sv, places in probes.items():
        if probe_known is None or (
            consulted_known is None and consulted_places.intersection(places)
        ):
            checked[sv] = None
        else:
            checked[sv] = probe_known | (consulted_known or frozenset())
    return checked


def _probe_outcome(
    probe_check: Future[frozenset[str] | None],
    probe_only: Mapping[str, Sequence[str]],
    *,
    window: float,
    tolerant: bool,
) -> frozenset[str] | None:
    """`None` when the probe check ran past `window`, or, with `tolerant`, failed on a read or
    deadline.
    """
    try:
        return probe_check.result(timeout=max(0.0, window - time.monotonic()))
    except Exception as exc:
        # The check's error is the one its future contains. Any other is the wait's timeout.
        own = probe_check.done() and not probe_check.cancelled() and probe_check.exception() is exc
        if not own:
            cause: Exception = GraphDeadlineExceededError(
                "the probe node check ran past its window"
            )
        elif tolerant and isinstance(exc, GraphReadError | PlaceScopeDeadlineError):
            cause = exc
        else:
            raise
    places = len({place for places in probe_only.values() for place in places})
    _check_fallback(probe_only, places=places, cause=cause)
    return None


def graph_places(
    listed: Mapping[str, Sequence[str]],
    *,
    graph: PresenceReader,
    key: ChecksKey,
    deadline: float | None,
    window: float,
    consulted: bool,
) -> frozenset[str] | None:
    """The places of `listed` with a graph node, memoised and read once across concurrent checks.

    `None` (with a warning) when a read runs past `window` or fails with status 500 or more. Raises
    `PlaceScopeDeadlineError` when the request's deadline ends it. A check starting after `window`
    reads nothing. A `consulted` check past its window runs once more when time is left.
    """
    distinct = list(dict.fromkeys(place for places in listed.values() for place in places))
    if not distinct:
        return frozenset()
    if past(deadline):
        raise PlaceScopeDeadlineError(list(listed))
    if past(window):
        cause = GraphDeadlineExceededError("the node check's window ended before it started")
        _check_fallback(listed, places=len(distinct), cause=cause)
        return None

    def check(until: float) -> set[str]:
        bound = until if deadline is None else min(until, deadline)
        held, expired = _check_places(key, distinct, graph=graph, bound=bound, consulted=consulted)
        if expired:
            # Another check's deadline ended the read of `expired`. This check's bound may not.
            if past(bound):
                raise expired[0]
            again, expired_again = _check_places(
                key, expired[1], graph=graph, bound=bound, consulted=consulted
            )
            if expired_again:
                raise expired_again[0]
            held |= again
        return held

    try:
        try:
            held = check(window)
        except GraphDeadlineExceededError as exc:
            if not consulted or not _time_to_check_again(deadline):
                raise
            logger.info(
                "The node check of %d places for %r ran past its window and checks once more: %s",
                len(distinct),
                list(listed),
                exc,
            )
            held = check(time.monotonic() + PLACE_CHECK_SECONDS)
    except GraphDeadlineExceededError as exc:
        if past(deadline):
            raise PlaceScopeDeadlineError(list(listed)) from exc
        _check_fallback(listed, places=len(distinct), cause=exc)
        return None
    except GraphReadError as exc:
        if not isinstance(exc.upstream_status, int) or exc.upstream_status < SERVER_ERROR:
            raise
        _check_fallback(listed, places=len(distinct), cause=exc)
        return None
    return frozenset(place for place in distinct if place in held)


def _time_to_check_again(deadline: float | None) -> bool:
    bound = bounded_deadline(deadline)
    needed = PLACE_CHECK_SECONDS + CHECK_AGAIN_RESERVE_SECONDS
    return bound is None or bound - time.monotonic() >= needed


type _Expired = tuple[GraphDeadlineExceededError, list[str]]


def _check_places(
    key: ChecksKey,
    places: Sequence[str],
    *,
    graph: PresenceReader,
    bound: float,
    consulted: bool,
) -> tuple[set[str], _Expired | None]:
    """Also returns the places whose waited read its owner's deadline ended, with that error.

    Raises `GraphDeadlineExceededError` when a wait passes `bound`.
    """
    held, waiting, unread = claim_places(key, places, consulted=consulted)
    if unread is not None:
        held |= _read_places(key, unread, graph=graph, deadline=bound)
    if not waiting:
        return held, None
    _done, running = wait(waiting, timeout=max(0.0, bound - time.monotonic()))
    if running:
        raise GraphDeadlineExceededError(
            "the node check of places another check is reading ran past its window"
        )
    expired: list[str] = []
    error: GraphDeadlineExceededError | None = None
    for read, its_places in waiting.items():
        try:
            held |= read.result()
        except GraphDeadlineExceededError as exc:
            error = exc
            expired.extend(its_places)
    return held, None if error is None else (error, expired)


type _Unread = tuple[list[str], Future[frozenset[str]]]


def claim_places(
    key: ChecksKey, places: Sequence[str], *, consulted: bool
) -> tuple[set[str], dict[Future[frozenset[str]], list[str]], _Unread | None]:
    """Split `places` into those answered, those another check is reading and those to read.

    A `consulted` caller claims a place a probe batch is reading and reads it itself, so a slow or
    failing probe read cannot unsettle it.
    """
    held: set[str] = set()
    waiting: dict[Future[frozenset[str]], list[str]] = {}
    unread: list[str] = []
    with lock:
        checks = _checks.get(key)
        if checks is None:
            checks = _checks[key] = _PlaceChecks()
        for place in places:
            answer = checks.held.get(place)
            if answer is not None:
                if answer:
                    held.add(place)
            elif (read := checks.reading.get(place)) is not None and (
                not consulted or read in checks.consulted
            ):
                waiting.setdefault(read, []).append(place)
            else:
                unread.append(place)
        if not unread:
            return held, waiting, None
        own: Future[frozenset[str]] = Future()
        own.set_running_or_notify_cancel()
        checks.reading.update(dict.fromkeys(unread, own))
        if consulted:
            checks.consulted.add(own)
    return held, waiting, (unread, own)


def _read_places(
    key: ChecksKey, unread: _Unread, *, graph: PresenceReader, deadline: float
) -> frozenset[str]:
    """Memoise and publish the answers of one `typeOf` read.

    A failed read fails the future, so waiters fall back too, and memoises the requests that
    finished.
    """
    places, own = unread
    recorded: dict[str, bool] = {}
    try:
        with recording_presence() as recorded:
            arcs = graph.node_arcs_many(places, properties=_NODE_PROBE, deadline=deadline)
    except BaseException as exc:
        answered = dict(recorded)
        _settle_places(key, places, own, answers={p: answered[p] for p in places if p in answered})
        own.set_exception(exc)
        raise
    answers = {place: arcs.get(place) is not None for place in places}
    _settle_places(key, places, own, answers=answers)
    held = frozenset(place for place, is_held in answers.items() if is_held)
    own.set_result(held)
    return held


def _settle_places(
    key: ChecksKey,
    places: Sequence[str],
    own: Future[frozenset[str]],
    *,
    answers: Mapping[str, bool],
) -> None:
    with lock:
        checks = _checks.get(key)
        if checks is None:
            return
        for place in places:
            if checks.reading.get(place) is own:
                del checks.reading[place]
        checks.consulted.discard(own)
        if len(checks.held) + len(answers) > CHECKED_MAX_PLACES:
            checks.held.clear()
        checks.held.update(answers)


def _check_fallback(listed: Mapping[str, Sequence[str]], *, places: int, cause: Exception) -> None:
    log_event(
        logger,
        logging.WARNING,
        FELL_BACK_EVENT,
        limit="node_check",
        stat_vars=len(listed),
        stat_var_ids=list(listed)[:LOGGED_STAT_VARS],
        places=places,
        cause=str(cause),
    )


def memoise(key: MemoKey, scope: DefaultPlaceScope) -> None:
    with lock:
        memo[key] = scope


def past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline
