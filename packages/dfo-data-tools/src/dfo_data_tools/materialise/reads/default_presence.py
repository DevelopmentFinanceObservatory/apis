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
"""The most places a StatVar's unfiltered read returns before its scope falls back to countries.
It admits GDP (1,996 places on dev) and life expectancy (1,846). A group's facet probe
counts each member's own places against `facets._MAX_COLLECTION_PROBE_PAIRS` (200,000), so 40
members at a full 5,000-place scope fit. A row of `datasets.capped_place_list` does not name the
cap its list passed, so raising this cap or `MAX_EVERY_PLACE_BYTES` means emptying that table."""


MAX_EVERY_PLACE_BYTES: Final = MAX_EVERY_PLACE * 64
"""The most body bytes the unfiltered read downloads before its scope falls back to countries,
as it does past `MAX_EVERY_PLACE`. It allows 64 bytes a place, and a listed place costs its dcid
plus 3 bytes of quoting and separator: on dev GDP's 1,996 places arrive in 46,215 bytes (23 a
place) and `Count_Person_Female`'s 701,813 in 23.8 MB (34 a place). The cap, 320,000 bytes,
stops that read after its first 1.3 percent."""


EVERY_PLACE_SECONDS: Final = 2.0
"""How long a request waits for a StatVar's unfiltered read before it takes the StatVar's
countries for that request. The read runs on to `SETTLE_SECONDS`. On dev a light read takes 0.5
to 1.0 s cold, and 1.0 s at the median beside dense reads 16 at once. Every read past 2 s
listed hundreds of thousands of places or failed."""


SETTLE_DEADLINE_SECONDS: Final = 30.0
"""How long an unfiltered read may take from when it is submitted to the settle pool: its wait
for a settle thread and a GET slot, plus its own `SETTLE_SECONDS`. A read past it ends unsettled
and is not memoised, and a queued read whose bound has passed ends without a request, so no read
holds a settle thread, or delays process exit, longer than this after its submission."""


MAX_QUEUED_SETTLES: Final = 1_000
"""The most queued reads no call waits for: probe reads past `MAX_COLD_READS_PER_REQUEST`,
and reads whose calls' waits have all ended. At the dev rate of 100 light reads in 1.7 s a full
queue drains in about 17 s. A probe read past the cap that arrives at a full queue is not
queued, and a call whose wait ends past the bound drops its queued reads no other call waits
for; either starts when a later request needs it. A read a call waits for is always queued."""


MAX_COLD_READS_PER_REQUEST: Final = 100
"""The most probe reads one request waits for off the settle pool, counted across the calls
that share its presence (`known`) in the order they probe: reads it starts, and reads it joins
that wait in another call's lane. A call waits `EVERY_PLACE_SECONDS` for each of them however
many reads the pool runs. A request probing more StatVars takes their countries for the rest
and queues their reads to settle. The StatVars a call consults are waited for outside the cap.
On dev 100 light reads take 1.7 s 16 at once."""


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
    """The default scopes of `consulted` and `stat_vars` by the module's rule, added to
    `known`.

    `consulted` names the statistical variables whose scopes decide the caller's answer, and the rest of
    `stat_vars` are the statistical variables it probes. The presence covers both, and a `StatVar` in both is
    consulted. Every caller names its consulted statistical variables, empty when its answer rests on none,
    so a call that passes many statistical variables probes them under the per-request cap unless it says
    its answer reads each. The call waits `EVERY_PLACE_SECONDS` for every
    consulted `StatVar`'s read, outside `MAX_COLD_READS_PER_REQUEST`, and for probe reads up to
    the cap, in the order given. Consulted reads lead the call's lane.

    `availability` reads our mixer's `/availability`. A UN variable reads the one
    `graph.un_availability()` returns, and a graph that reaches none raises
    `MaterialisationUsageError` before any read. statistical variables `known` covers are not read again,
    and `known.cold_reads` counts towards `MAX_COLD_READS_PER_REQUEST`. With nothing to read it
    does not make any request, and an empty `stat_vars` without `known` returns an empty presence.
    Earth's countries come from `known.countries`, else from one `earth_countries` read when a
    `StatVar` falls back. A listing naming none raises `DefaultScopeUnknownError`. `deadline`,
    the request's, bounds every wait and graph read, and one it ends raises
    `PlaceScopeDeadlineError`. A failed availability read the countries fallback does not cover
    raises `PlaceScopeReadError` for a consulted `StatVar`, or any `StatVar` with `settle`, and
    leaves a probe unsettled. Any other error propagates. With `settle`, it waits for every
    `StatVar`'s read to end, past `EVERY_PLACE_SECONDS` and the per-request cap.

    Every read bypasses the bound catalogue's unit restriction (`dfo_data_tools.indexes.binding.catalogue.unit_lifted_reads`),
    so the countries fallback counts every unit, as a Datasets mint's scope does, and a
    Search answer limited to a unit covers the places its mint covers.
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
    """`read_default_presence`'s read, under the catalogue it binds."""
    stat_vars = list(stat_vars)
    deciding = dict.fromkeys(consulted)
    waited_before = request_waits.get()
    # A consulted `StatVar` the request has as a countries fallback is read again, unless the
    # request already waited its window for the read, which still runs.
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
        # The reads the call waits for lead its lane, so `dispatch` meets a read no call
        # waits for only once the lane has no other.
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
        # A read this call leaves may be dropped, which ends its flight, so the missed ones
        # are the flights still open here.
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
    """Memoise the definite outcome of each of `keys` the memo lacks whose list the store of
    passed caps names (`place_scope.PassedCaps`), from one lookup."""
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
    """The default scope of `stat_var` (`read_default_presence`)."""
    return read_default_presence(
        graph=graph,
        availability=availability,
        stat_vars=[stat_var],
        consulted=[stat_var],
        deadline=deadline,
        settle=settle,
    ).scope(stat_var)


def dispatch() -> None:
    """Submit lane reads while a settle thread is free, one read from each lane in turn: a lane that
    gave a read goes to the back of `lanes`, and a new lane enters at the front, so it takes
    the next free thread. Runs when a call queues its lane and when a submitted read ends. A
    lane entry is taken only while its flight is still the key's registered flight, unfinished
    and off the pool. `end_flight` removes it from `flights` under `lock` before it resolves,
    so a read cancelled while it waited, or one another lane with the same flight already ran
    or is running, is skipped. `next_read` decides which reads may take a thread. A lane whose
    next read may not waits at the back of `lanes`. Runs too when a call's wait ends, as a
    running read that loses its last waiter frees capacity for reads a call waits for. A read
    that ends at its submission, failed or run inline, frees its thread at once, so the loop
    goes on rather than nest."""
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
    """End a call's wait on the flights of `waited`, in the order it queued them. A flight it
    was the last call waiting on is not waited for when a thread frees, and counts, while it
    runs, against the reads no call waits for (`next_read`), so the call dispatches again.
    While more queued reads than `MAX_QUEUED_SETTLES` have no waiter, the call's such reads are
    dropped, last queued first. Each leaves `flights` and resolves `TRANSIENT`, unmemoised,
    and its lane entries are skipped."""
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
    """A new single flight for `key`, which `submit` starts. The caller has `lock`. A
    flight leaves `flights` on every end: resolved by `_settle`, failed to submit, its pool
    task cancelled, or itself cancelled."""
    flight: Future[Outcome] = Future()
    flight.add_done_callback(lambda done: _on_cancel(key, done) if done.cancelled() else None)
    flights[key] = flight
    return flight


def _on_cancel(key: MemoKey, flight: Future[Outcome]) -> None:
    """End a cancelled flight. `Future.cancel` alone leaves `concurrent.futures.wait` blind to
    the cancellation until its timeout, so notify its waiters first."""
    flight.set_running_or_notify_cancel()
    end_flight(key, flight)


def submit(read: Read) -> None:
    """Submit `read` to `pool` in a copy of its context, as reads of one lane run at once,
    under a deadline `SETTLE_DEADLINE_SECONDS` from now. The caller does not have `lock`, so
    an executor that runs the read inline cannot deadlock on it. A failed submission ends the
    flight with its error, and a pool task cancelled before it runs, as a pool shutdown cancels
    queued tasks, cancels the flight."""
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
    """One `StatVar`'s unfiltered availability read under `deadline`, memoised under `key` when
    definite, resolving `flight`. The flight ends before it resolves, so a later request finds
    the memo or no flight. `flight` resolves outside `lock`, so its waiters' callbacks never
    run under it. A read that ends in an error logs it once, whether or not a request still
    waits for it. A list that passed a cap goes to the store of passed caps last, once every
    waiter has its outcome."""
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
    # A flight cancelled while its read ran stays cancelled. The outcome is memoised above.
    with contextlib.suppress(InvalidStateError):
        flight.set_result(outcome)
    if over_cap and (store := passed_caps()) is not None:
        store.record(SeriesList(key.stat_var, key.availability))


def end_flight(key: MemoKey, flight: Future[Outcome], *, outcome: Outcome | None = None) -> None:
    """Remove `flight` from `flights` and `on_pool` and memoise its definite `outcome`, under
    `lock`."""
    with lock:
        on_pool.discard(flight)
        if flights.get(key) is flight:
            del flights[key]
        if outcome is not None and outcome is not Fallback.TRANSIENT and key not in memo:
            memo[key] = outcome


def every_place(stat_var: str, reader: AvailabilityReader, *, deadline: float) -> Outcome:
    """The unfiltered read under the caps, `SETTLE_SECONDS` and `deadline`. A list past a cap
    answers `OVER_CAP`: one counted past the cap of places, or one still open where the byte cap
    cut an availability answer (`SdmxCapExceededError.list_open`). A server error answers
    `DEFINITE`, as does any other body past the byte cap, such as an error or an HTML page sent
    with status 200. A gateway status, either time bound, or a `deadline` already past
    before the read answers `TRANSIENT`, as does a GET refused because no call waits on the read
    (`ClaimRefusedError`). Each fallback logs a warning. Any other read failure,
    an error with `upstream_status` or one of `READ_FAILURES`, raises
    `PlaceScopeReadError`. Any other error is a defect and propagates as itself."""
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
    """The outcome of each read in `waiting` that ends within `window` seconds, else
    `TRANSIENT`. A wait the request's `deadline` ends first raises `PlaceScopeDeadlineError`
    for the reads still running of statistical variables outside `probes`. A probe still running answers
    `TRANSIENT`. A read's error propagates, except a failed read (`PlaceScopeReadError`) of
    a `StatVar` in `probes`, which answers `TRANSIENT`; `_settle` has logged it."""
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
    """`earth_countries`, with a read the request's deadline ends raising
    `PlaceScopeDeadlineError` for `stat_vars`."""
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
    """Each of `stat_vars`' countries with admitted data, else Earth when only it has
    data, else nothing, from one presence read over `countries` and Earth."""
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
