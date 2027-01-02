from __future__ import annotations

import contextlib
import sys
import time
from collections import deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor, wait
from typing import Final

from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.datacommons.sdmx.slots import ClaimRefusedError, claiming
from dfo_data_tools.indexes.binding.catalogue import current_source_scope, unit_lifted_reads
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.materialise.reads.place_scope import (
    DEFAULT_SCOPE_PARENT,
    GATEWAY_STATUSES,
    READ_FAILURES,
    SERVER_ERROR,
    SETTLE_SECONDS,
    SETTLE_THREADS,
    SUBJECT_ROLE,
    AvailabilityReader,
    ChecksKey,
    DefaultPlaceScope,
    DefaultPresence,
    Fallback,
    Listed,
    MemoKey,
    Outcome,
    PlaceScopeDeadlineError,
    PlaceScopeReadError,
    PresenceReader,
    Read,
    SeriesList,
    check_lists,
    claim_of,
    earth_countries,
    end_wait,
    fallback,
    flights,
    join_wait,
    lanes,
    lock,
    log_missed_wait,
    logger,
    memo,
    memoise,
    next_read,
    on_pool,
    passed_caps,
    past,
    request_waits,
    scope_digest,
    scope_places,
    unwaited_backlog,
    waited_out,
    waiters,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.runtime.request_deadline import detached_context

MAX_EVERY_PLACE: Final = 5_000
"""The most places a scope lists before it falls back to countries. 40 members at this size fit
`MAX_COLLECTION_PROBE_PAIRS`. A row of `datasets.capped_place_list` does not name the cap its list
passed, so raising this or `MAX_EVERY_PLACE_BYTES` means emptying that table.
"""


MAX_EVERY_PLACE_BYTES: Final = MAX_EVERY_PLACE * 64
"""Bounds the download, at 64 bytes a place."""


EVERY_PLACE_SECONDS: Final = 2.0
"""How long a request waits before it takes the countries; the read runs on to `SETTLE_SECONDS`.
Reads that take longer on dev list hundreds of thousands of places or fail.
"""


SETTLE_DEADLINE_SECONDS: Final = 30.0
"""From submission to the settle pool, so no read ties up a thread or delays process exit longer."""


MAX_QUEUED_SETTLES: Final = 1_000
"""Bounds the queued reads no call waits for. A read a call waits for is always queued."""


MAX_COLD_READS_PER_REQUEST: Final = 100
"""Bounds one request's wait; the rest take their countries and queue to settle. On dev this many
light reads finish within `EVERY_PLACE_SECONDS`.
"""


pool = ThreadPoolExecutor(max_workers=SETTLE_THREADS, thread_name_prefix="place-scope")


def read_default_presence(
    *,
    graph: PresenceReader,
    availability: AvailabilityReader,
    stat_vars: Iterable[str],
    consulted: Iterable[str],
    known: DefaultPresence | None = None,
    deadline: float | None = None,
    settle: bool = False,
) -> DefaultPresence:
    """The default scopes of `consulted` and `stat_vars`, added to `known`.

    `consulted` variables decide the caller's answer and are waited for outside the per-request cap.
    `settle` waits for every read to end. Reads lift the catalogue's unit restriction, so a
    unit-limited Search answer covers the places its mint covers. Raises `MaterialisationUsageError`
    without a UN reader for a UN variable, `DefaultScopeUnknownError` for no countries,
    `PlaceScopeDeadlineError` and `PlaceScopeReadError`.
    """
    with unit_lifted_reads():
        return _read_default_presence(
            graph=graph,
            availability=availability,
            stat_vars=stat_vars,
            consulted=consulted,
            known=known,
            deadline=deadline,
            settle=settle,
        )


def _read_default_presence(
    *,
    graph: PresenceReader,
    availability: AvailabilityReader,
    stat_vars: Iterable[str],
    consulted: Iterable[str],
    known: DefaultPresence | None,
    deadline: float | None,
    settle: bool,
) -> DefaultPresence:
    stat_vars = list(stat_vars)
    deciding = dict.fromkeys(consulted)
    waited_before = request_waits.get()
    # A consulted countries fallback is read again, unless the request already waited for that read.
    with lock:
        missing = [
            sv
            for sv in dict.fromkeys([*deciding, *stat_vars])
            if known is None
            or sv not in known.scopes
            or (
                sv in deciding
                and sv in known.unsettled
                and not waited_out(known.unsettled_keys.get(sv), waited_before)
            )
        ]
    if not missing:
        return known if known is not None else DefaultPresence(countries=(), scopes={})
    readers = {sv: _un_reader(sv, graph) if is_un_dcid(sv) else availability for sv in missing}
    if past(deadline):
        raise PlaceScopeDeadlineError(missing)
    stamp_key = graph.generation_stamp().key
    graph_source = graph.source_key()
    source_scope = scope_digest(current_source_scope())
    keys = {
        sv: MemoKey(stamp_key, reader.source_key(), graph_source, sv, source_scope)
        for sv, reader in readers.items()
    }
    _recall_passed_caps(keys.values())
    cold_read = set(known.cold_read) if known is not None else set()
    context = detached_context()

    settled: dict[str, DefaultPlaceScope] = {}
    outcomes: dict[str, Outcome] = {}
    waiting: dict[str, Future[Outcome]] = {}
    lane: deque[Read] = deque()
    unawaited: deque[Read] = deque()
    capped = 0
    with lock:
        backlog = unwaited_backlog()
        for sv in missing:
            key = keys[sv]
            memoised = memo.get(key)
            flight = flights.get(key)
            # A read off the pool takes a settle thread for this call, so a probe counts it.
            costs = flight is None or flight not in on_pool
            waits = settle or sv in deciding or len(cold_read) < MAX_COLD_READS_PER_REQUEST
            if isinstance(memoised, DefaultPlaceScope):
                settled[sv] = memoised
            elif memoised is not None:
                outcomes[sv] = memoised
            elif not settle and waited_before is not None and flight in waited_before:
                outcomes[sv] = Fallback.TRANSIENT
            elif not costs or waits:
                if flight is None:
                    flight = _register(key)
                waiting[sv] = flight
                if costs:
                    lane.append(Read(key, readers[sv], flight, context))
                    if sv not in deciding:
                        cold_read.add(sv)
            else:
                capped += 1
                if flight is None and backlog < MAX_QUEUED_SETTLES:
                    unawaited.append(Read(key, readers[sv], _register(key), context))
                    backlog += 1
                outcomes[sv] = Fallback.TRANSIENT
        for flight in waiting.values():
            join_wait(flight)
        # Awaited reads lead the lane, so `dispatch` meets an unawaited one only once no other
        # remains.
        lane.extend(unawaited)
        if lane:
            lanes.appendleft(lane)
    if capped:
        logger.debug(
            "The per-request cap of %d probe reads is spent: %d StatVars take their countries "
            "for this request, which has waited for %d probe reads",
            MAX_COLD_READS_PER_REQUEST,
            capped,
            len(cold_read),
        )
    window = SETTLE_DEADLINE_SECONDS if settle else EVERY_PLACE_SECONDS
    try:
        dispatch()
        outcomes |= await_outcomes(
            waiting,
            window=window,
            deadline=deadline,
            probes=() if settle else frozenset(waiting).difference(deciding),
        )
        # A read this call leaves may be dropped, which ends its flight, so count only flights still
        # open.
        missed = [sv for sv, flight in waiting.items() if not flight.done()]
        if missed and not settle:
            log_missed_wait(missed, waited_before)
    finally:
        _leave({keys[sv]: flight for sv, flight in waiting.items()})
    if waited_before is not None:
        with lock:
            waited_before.update(flight for flight in waiting.values() if not flight.done())
    listed = {sv: out.places for sv, out in outcomes.items() if isinstance(out, Listed)}
    checked = check_lists(
        listed,
        consulted=deciding,
        tolerant=not settle,
        graph=graph,
        key=ChecksKey(stamp_key, graph_source),
        deadline=deadline,
    )
    for sv, places in listed.items():
        if (known_places := checked[sv]) is None:
            outcomes[sv] = Fallback.TRANSIENT
            continue
        settled[sv] = DefaultPlaceScope(
            places=tuple(place for place in places if place in known_places),
            every_place=True,
        )
        memoise(keys[sv], settled[sv])

    fallback = [sv for sv in missing if isinstance(outcomes.get(sv), Fallback)]
    countries = known.countries if known is not None else ()
    if fallback:
        countries = countries or _countries(graph, stat_vars=fallback, deadline=deadline)
        for sv, scope in _countries_scopes(fallback, countries, graph, deadline=deadline).items():
            settled[sv] = scope
            if outcomes[sv] is Fallback.DEFINITE:
                memoise(keys[sv], scope)

    unsettled = frozenset(sv for sv in fallback if outcomes[sv] is Fallback.TRANSIENT)
    read = frozenset(missing)
    earlier = known if known is not None else DefaultPresence(countries=(), scopes={})
    return DefaultPresence(
        countries=countries,
        scopes={**earlier.scopes, **settled},
        unsettled=(earlier.unsettled - read) | unsettled,
        cold_read=frozenset(cold_read),
        unsettled_keys={
            **{sv: key for sv, key in earlier.unsettled_keys.items() if sv not in read},
            **{sv: keys[sv] for sv in unsettled},
        },
        probed=(earlier.probed - read) | frozenset(sv for sv in missing if sv not in deciding),
    )


def _recall_passed_caps(keys: Iterable[MemoKey]) -> None:
    if (store := passed_caps()) is None:
        return
    with lock:
        unknown = {
            SeriesList(key.stat_var, key.availability): key for key in keys if key not in memo
        }
    if not unknown:
        return
    listed = store.listed(unknown.keys())
    with lock:
        for series in listed:
            if (key := unknown[series]) not in memo:
                memo[key] = Fallback.DEFINITE


def default_place_scope(
    stat_var: str,
    *,
    graph: PresenceReader,
    availability: AvailabilityReader,
    deadline: float | None = None,
    settle: bool = False,
) -> DefaultPlaceScope:
    return read_default_presence(
        graph=graph,
        availability=availability,
        stat_vars=[stat_var],
        consulted=[stat_var],
        deadline=deadline,
        settle=settle,
    ).scope(stat_var)


def dispatch() -> None:
    """Submit lane reads round-robin while a settle thread is free, new lanes first.

    Skips flights no longer registered or already on the pool. It loops, not nests, when a read ends
    at submission.
    """
    while True:
        with lock:
            read = next_read()
            if read is None:
                return
            on_pool.add(read.flight)
        submit(read)
        if not read.flight.done():
            read.flight.add_done_callback(lambda _: dispatch())


def _leave(waited: Mapping[MemoKey, Future[Outcome]]) -> None:
    """End a call's wait. Reads left without a waiter count against the unawaited budget, and past
    `MAX_QUEUED_SETTLES` are dropped unmemoised.
    """
    dropped: list[Future[Outcome]] = []
    with lock:
        for flight in waited.values():
            end_wait(flight)
        excess = unwaited_backlog() - MAX_QUEUED_SETTLES
        for key, flight in reversed(list(waited.items())):
            if excess <= 0:
                break
            if flights.get(key) is flight and flight not in on_pool and flight not in waiters:
                del flights[key]
                dropped.append(flight)
                excess -= 1
    if dropped:
        logger.debug("Dropped %d queued availability reads no call waits for", len(dropped))
    for flight in dropped:
        with contextlib.suppress(InvalidStateError):
            flight.set_result(Fallback.TRANSIENT)
    dispatch()


def _register(key: MemoKey) -> Future[Outcome]:
    """The caller has `lock`."""
    flight: Future[Outcome] = Future()
    flight.add_done_callback(lambda done: _on_cancel(key, done) if done.cancelled() else None)
    flights[key] = flight
    return flight


def _on_cancel(key: MemoKey, flight: Future[Outcome]) -> None:
    """`Future.cancel` alone leaves `concurrent.futures.wait` blind until its timeout, so notify
    waiters.
    """
    flight.set_running_or_notify_cancel()
    end_flight(key, flight)


def submit(read: Read) -> None:
    """The caller must not hold `lock`, so an executor running the read inline cannot deadlock."""
    key, reader, flight, context = read
    deadline = time.monotonic() + SETTLE_DEADLINE_SECONDS
    try:
        task = pool.submit(context.copy().run, _settle, key, reader, flight, deadline=deadline)
    except BaseException as exc:
        end_flight(key, flight)
        with contextlib.suppress(InvalidStateError):
            flight.set_exception(exc)
        return
    task.add_done_callback(lambda done: flight.cancel() if done.cancelled() else None)


def _settle(
    key: MemoKey, reader: AvailabilityReader, flight: Future[Outcome], *, deadline: float
) -> None:
    """The flight ends before it resolves, so a later request finds the memo or no flight, and it
    resolves outside `lock`.
    """
    try:
        with lock:
            claim = claim_of(flight)
        with claiming(claim):
            outcome = every_place(key.stat_var, reader, deadline=deadline)
    except BaseException as exc:
        if isinstance(exc, Exception):
            logger.warning(
                "The availability read of %r under stamp %r ended in an error: %s",
                key.stat_var,
                key.stamp,
                exc,
            )
        end_flight(key, flight)
        with contextlib.suppress(InvalidStateError):
            flight.set_exception(exc)
        return
    if over_cap := outcome is Fallback.OVER_CAP:
        outcome = Fallback.DEFINITE
    end_flight(key, flight, outcome=outcome)
    # A flight cancelled while its read ran stays cancelled.
    with contextlib.suppress(InvalidStateError):
        flight.set_result(outcome)
    if over_cap and (store := passed_caps()) is not None:
        store.record(SeriesList(key.stat_var, key.availability))


def end_flight(key: MemoKey, flight: Future[Outcome], *, outcome: Outcome | None = None) -> None:
    with lock:
        on_pool.discard(flight)
        if flights.get(key) is flight:
            del flights[key]
        if outcome is not None and outcome is not Fallback.TRANSIENT and key not in memo:
            memo[key] = outcome


def every_place(stat_var: str, reader: AvailabilityReader, *, deadline: float) -> Outcome:
    """The unfiltered read under the caps and deadlines.

    Past a cap is `OVER_CAP`. A server error or oversized other body is `DEFINITE`. A gateway
    status, time bound or unclaimed read is `TRANSIENT`. Other read failures raise
    `PlaceScopeReadError`.
    """
    if past(deadline):
        return fallback(stat_var, Fallback.TRANSIENT, "its settle deadline passed before the read")
    try:
        places = reader.availability_values(
            variables=[stat_var],
            component=SUBJECT_ROLE,
            max_values=MAX_EVERY_PLACE,
            max_bytes=MAX_EVERY_PLACE_BYTES,
            deadline=deadline,
            read_seconds=SETTLE_SECONDS,
        )
    except SdmxCapExceededError as exc:
        if exc.cap_kind == "values" or exc.list_open:
            return fallback(stat_var, Fallback.OVER_CAP, f"the list passed a cap: {exc}")
        return fallback(
            stat_var, Fallback.DEFINITE, f"a body that shows no list passed a cap: {exc}"
        )
    except ClaimRefusedError as exc:
        return fallback(stat_var, Fallback.TRANSIENT, f"its callers left mid-read: {exc}")
    except TimeoutError as exc:
        return fallback(stat_var, Fallback.TRANSIENT, f"the read ran past a time bound: {exc}")
    except Exception as exc:
        if not hasattr(exc, "upstream_status") and not isinstance(exc, READ_FAILURES):
            raise
        status = getattr(exc, "upstream_status", None)
        if not isinstance(status, int) or status < SERVER_ERROR:
            raise PlaceScopeReadError(
                f"the availability read of {stat_var!r} failed: {exc}",
                upstream_status=status if isinstance(status, int) else None,
            ) from exc
        outcome = Fallback.TRANSIENT if status in GATEWAY_STATUSES else Fallback.DEFINITE
        return fallback(stat_var, outcome, f"the read failed with HTTP {status}: {exc}")
    return Listed(tuple(sys.intern(place) for place in scope_places(places)))


def await_outcomes(
    waiting: Mapping[str, Future[Outcome]],
    *,
    window: float,
    deadline: float | None,
    probes: Collection[str],
) -> dict[str, Outcome]:
    """A read still running or, for a probe, failed answers `TRANSIENT`. Raises
    `PlaceScopeDeadlineError` when `deadline` ends the wait for a consulted read.
    """
    if not waiting:
        return {}
    cut_by_deadline = False
    if deadline is not None:
        remaining = max(0.0, deadline - time.monotonic())
        cut_by_deadline = remaining <= window
        window = min(window, remaining)
    done, running = wait(waiting.values(), timeout=window)
    if cut_by_deadline and (
        cut := [sv for sv, flight in waiting.items() if flight in running and sv not in probes]
    ):
        raise PlaceScopeDeadlineError(cut)
    return {
        sv: Fallback.TRANSIENT
        if flight not in done
        or flight.cancelled()
        or (sv in probes and isinstance(flight.exception(), PlaceScopeReadError))
        else flight.result()
        for sv, flight in waiting.items()
    }


def _countries(
    graph: PresenceReader, *, stat_vars: Sequence[str], deadline: float | None
) -> tuple[str, ...]:
    try:
        return earth_countries(graph, deadline=deadline)
    except GraphDeadlineExceededError as exc:
        if past(deadline):
            raise PlaceScopeDeadlineError(stat_vars) from exc
        raise


def _countries_scopes(
    stat_vars: Sequence[str],
    countries: Sequence[str],
    graph: PresenceReader,
    *,
    deadline: float | None,
) -> dict[str, DefaultPlaceScope]:
    """Each variable's countries with data, else Earth if only it has data."""
    try:
        read = graph.entities_with_data_by_variable(
            list(stat_vars), [*countries, DEFAULT_SCOPE_PARENT], deadline=deadline
        )
    except GraphDeadlineExceededError as exc:
        if past(deadline):
            raise PlaceScopeDeadlineError(stat_vars) from exc
        raise
    scopes: dict[str, DefaultPlaceScope] = {}
    for sv in stat_vars:
        present = frozenset(read.get(sv, ()))
        places = scope_places(country for country in countries if country in present)
        if not places and DEFAULT_SCOPE_PARENT in present:
            places = (DEFAULT_SCOPE_PARENT,)
        scopes[sv] = DefaultPlaceScope(places=places, every_place=False)
    return scopes


def _un_reader(stat_var: str, graph: PresenceReader) -> AvailabilityReader:
    reader = graph.un_availability()
    if reader is None:
        raise MaterialisationUsageError(
            f"the UN System Data Commons variable {stat_var!r} needs a graph client that "
            f"reaches the UN deployment for its default place scope; {type(graph).__name__} "
            "reaches none"
        )
    return reader
