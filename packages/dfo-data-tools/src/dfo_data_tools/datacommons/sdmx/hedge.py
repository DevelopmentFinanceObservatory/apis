from __future__ import annotations

import contextvars
import math
import threading
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import contextmanager, suppress
from functools import partial
from typing import Any

import httpx

from dfo_data_tools.datacommons.sdmx.concurrency import ActiveRequests, TotalSlotLease
from dfo_data_tools.datacommons.sdmx.deadline import DeadlineGuard, ReadStoppedError
from dfo_data_tools.datacommons.sdmx.response import is_csv
from dfo_data_tools.platform.runtime.executor import hold_thread
from dfo_data_tools.platform.telemetry.timings import count

DATA_HEDGE_AFTER_SECONDS = 0.5
"""Seconds after which a `/data` request with no response headers is sent once more
(`SdmxClient(hedge_after=...)`, whose docstring gives the rule). Dev's mixer answers `/data`
in 0.09 s at p50 and 0.39 s at p95 server-side, and 2.8% of requests take over 1 s, so half a
second hedges about one request in twenty and cuts the tail beyond it."""


# A mixer slow on every request would see each one sent twice. Two undecided races per client
# cover the 3% tail across a mint's fetch workers and cap the extra load.
HEDGE_SLOTS = 2


# Losers run on after their race until their timeout, as do sends whose read gave up at its
# deadline or on a sibling's failure, and each running duplicate has a place from its launch.
# While this many are still running the mixer is answering slowly, so the client does not send any new
# duplicate until one of them settles. The cap also bounds the sends beyond the total slots.
HEDGE_LOSER_CAP = 4


# Request Timeout and Too Many Requests may clear on a resend, and so may Unauthorized and
# Forbidden, since a token refresh can fail one send alone. Any other 4xx would repeat.
TRANSIENT_CLIENT_ERRORS = frozenset({401, 403, 408, 429})


class HedgedSender:
    """Send a `/data` request once more when it has no response headers after `hedge_after`
    seconds, for one `SdmxClient`, whose docstring gives the rule that decides a race.

    Both requests run on their threads, so a slow loser has no caller's thread. The
    request has its read's total-concurrency slot and the duplicate a loser place. A request
    that loses a decided race trades its slot for the winner's place, so the total limit
    governs live reads and the loser cap the sends left running. The sends running at once
    never exceed the slots plus `HEDGE_LOSER_CAP`. A loser ends at its httpx timeout, which a
    guarded read caps at the time its deadline left when the request was sent, and its
    response is closed unread. Each send counts as an active request, so `SdmxClient.close()`
    waits for a loser to settle.

    At most `HEDGE_SLOTS` races are undecided per instance. No duplicate is sent while
    `HEDGE_LOSER_CAP` sends are still running after their reads returned or raised, or when
    the read's deadline has less than `hedge_after` left, and a request that cannot hedge
    waits for its answer. A read counts the duplicates it sends as `sdmx_hedges` and those
    whose 2xx SDMX-CSV response wins as `sdmx_hedge_wins` (`dfo_data_tools.platform.telemetry.timings.count`), and
    `sdmx_requests` counts the duplicates too.
    """

    def __init__(
        self, *, hedge_after: float | None, timeout: float, requests: ActiveRequests
    ) -> None:
        self._hedge_after = hedge_after
        self._timeout = timeout
        self._requests = requests
        # Undecided races and running losers, each bounded by its cap under `_hedge_lock`.
        self._hedge_lock = threading.Lock()
        self._undecided_races = 0
        self._running_losers = 0

    @property
    def hedge_after(self) -> float | None:
        """Seconds without response headers before a duplicate is sent, or None to send once."""
        return self._hedge_after

    @contextmanager
    def send(
        self,
        send: Callable[[float], httpx.Response],
        *,
        timeout: float,
        guard: DeadlineGuard | None,
        slot: TotalSlotLease,
    ) -> Generator[httpx.Response]:
        """`send()`'s deciding response: the request alone, or the request and one duplicate
        when it has no response after `self._hedge_after` seconds, the read's deadline has at
        least that long left, fewer than `HEDGE_LOSER_CAP` losers are running, and fewer than
        `HEDGE_SLOTS` races are undecided. The duplicate's timeout is the time left.

        What decides the race, and what waits for the other send, is the rule in the
        `SdmxClient` docstring. When both sends fail, the request's outcome reaches the
        caller. Every wait for the request, with or without a duplicate, ends with
        `TimeoutError` when the read's deadline passes and with `ReadStoppedError` when the
        read is stopped. The race leaves the undecided count as soon as it ends.

        Each send runs on its thread and has a place until it settles. The request has
        a lease on the read's total-concurrency slot (`slot`), and the duplicate a loser place
        reserved when it launches. When the duplicate wins while the request still runs, the
        request releases its lease and takes over the winner's place, so a straggler has no
        slot a live read could use, and the read's lease covers the winner. A request still
        running when its read gave up on it keeps its lease and also takes a loser place, which
        stops new duplicates while it runs. A send settles when it fails, when its response
        arrives after it lost or was abandoned (the response is closed unread, even while the
        caller still reads the winner's body), or, for the winner, when this block exits. So
        the sends running against the mixer never exceed the total-concurrency slots plus
        `HEDGE_LOSER_CAP`.

        When no thread can be started for the request, it is sent on the caller's thread and
        not hedged. When none can be started for the duplicate, the read waits on the request.
        """
        try:
            primary = self._send_on_own_thread(partial(send, timeout))
        except RuntimeError:
            primary = None
        if primary is None:
            response = send(timeout)
            try:
                yield response
            finally:
                response.close()
            return

        # Each launched send, with its slot lease and whether it has a loser place.
        holds: dict[Future[httpx.Response], tuple[TotalSlotLease | None, bool]] = {
            primary: (slot.retain(), False)
        }
        try:
            if _wait_for_sends((primary,), guard=guard, timeout=self._hedge_after):
                winner = primary
            else:
                winner = self._hedge(primary, send, holds=holds, guard=guard)
        except BaseException:
            self._settle_losers(primary, holds=holds, winner=None)
            raise
        winner_lease, winner_place = self._settle_losers(primary, holds=holds, winner=winner)
        try:
            yield winner.result()
        finally:
            winner.add_done_callback(
                partial(self._settle_send, lease=winner_lease, place=winner_place)
            )
            # A failed send's error holds this frame through its traceback, so a reference back
            # would keep what the callers read in memory until a garbage collection.
            del primary, winner, holds

    def _settle_losers(
        self,
        primary: Future[httpx.Response],
        *,
        holds: dict[Future[httpx.Response], tuple[TotalSlotLease | None, bool]],
        winner: Future[httpx.Response] | None,
    ) -> tuple[TotalSlotLease | None, bool]:
        """Have each send in `holds` other than `winner` settle as soon as it ends, with a
        loser place while it runs, and return the winner's slot lease and place, which the
        caller frees when its block exits. `winner` is None when the read gave up on every
        send. The slot and loser-place accounting is described in `send`. When a
        duplicate wins while `primary` still runs, `primary` gives back its slot and takes
        over the duplicate's loser place. When `primary` has settled, the place is freed here,
        so a winner has no loser place while its body is read."""
        if winner is not None and winner is not primary:
            holds[winner] = (None, False)
            if primary.done():
                self._free_loser_place()
            else:
                primary_lease, _ = holds[primary]
                holds[primary] = (None, True)
                if primary_lease is not None:
                    primary_lease.release()
        for sent, (lease, place) in holds.items():
            if sent is winner:
                continue
            if not place and not sent.done():
                self._take_loser_place()
                place = True
            sent.add_done_callback(partial(self._settle_send, lease=lease, place=place))
        return (None, False) if winner is None else holds[winner]

    def _hedge(
        self,
        primary: Future[httpx.Response],
        send: Callable[[float], httpx.Response],
        *,
        holds: dict[Future[httpx.Response], tuple[TotalSlotLease | None, bool]],
        guard: DeadlineGuard | None,
    ) -> Future[httpx.Response]:
        """The send that decides `primary`'s race, after sending one duplicate if a hedge is
        allowed (`send`), or `primary` when every send fails. The duplicate is added to
        `holds` with its loser place."""
        hedge_timeout = self._hedge_timeout(guard)
        if hedge_timeout is None or not self._reserve_hedge(primary):
            race_sends((primary,), guard=guard)
            return primary
        hedge: Future[httpx.Response] | None = None
        try:
            try:
                hedge = self._send_on_own_thread(partial(send, hedge_timeout))
            except RuntimeError:
                # With no thread for the duplicate, the read waits on its request alone.
                self._free_loser_place()
            except BaseException:
                self._free_loser_place()
                raise
            if hedge is None:
                winner = race_sends((primary,), guard=guard)
            else:
                holds[hedge] = (None, True)
                count("sdmx_hedges")
                winner = race_sends((primary, hedge), guard=guard)
        finally:
            self._end_race()
        if winner is not None and winner is hedge and winner.result().is_success:
            count("sdmx_hedge_wins")
        return primary if winner is None else winner

    def _reserve_hedge(self, primary: Future[httpx.Response]) -> bool:
        """Count an undecided race and take a loser place for a duplicate of `primary`, unless
        `primary` has settled, the losers still running reach `HEDGE_LOSER_CAP`, or
        `HEDGE_SLOTS` races are undecided. Both are taken under the lock that checks them, so
        concurrent races never exceed either cap."""
        with self._hedge_lock:
            if (
                primary.done()
                or self._running_losers >= HEDGE_LOSER_CAP
                or self._undecided_races >= HEDGE_SLOTS
            ):
                return False
            self._undecided_races += 1
            self._running_losers += 1
            return True

    def _end_race(self) -> None:
        with self._hedge_lock:
            self._undecided_races -= 1

    def _settle_send(
        self, sent: Future[httpx.Response], *, lease: TotalSlotLease | None, place: bool
    ) -> None:
        """Close a settled send's response and free the slot lease and loser place it had."""
        try:
            close_sent_response(sent)
        finally:
            if lease is not None:
                lease.release()
            if place:
                self._free_loser_place()

    def _take_loser_place(self) -> None:
        with self._hedge_lock:
            self._running_losers += 1

    def _free_loser_place(self) -> None:
        with self._hedge_lock:
            self._running_losers -= 1

    def _hedge_timeout(self, guard: DeadlineGuard | None) -> float | None:
        """The duplicate's timeout, or None when the read is stopped or has less than
        `self._hedge_after` left."""
        if guard is None:
            return self._timeout
        if guard.stopped.is_set():
            return None
        try:
            remaining = guard.remaining()
        except TimeoutError:
            return None
        if self._hedge_after is not None and remaining < self._hedge_after:
            return None
        return min(self._timeout, remaining)

    def _send_on_own_thread(self, send: Callable[[], httpx.Response]) -> Future[httpx.Response]:
        """`send()` on a new daemon thread under the caller's context, so a request that loses a
        hedge occupies no pool worker while it runs out its timeout. The send counts as an
        active request until it settles, and its future goes to the bound thread holder
        (`executor.hold_thread`)."""
        future: Future[httpx.Response] = Future()
        context = contextvars.copy_context()

        def run(sent: Future[httpx.Response]) -> None:
            try:
                sent.set_running_or_notify_cancel()
                try:
                    sent.set_result(context.run(send))
                except BaseException as exc:
                    sent.set_exception(exc)
            finally:
                # The send's error holds this frame through its traceback (`send`).
                del sent
                self._requests.end()

        self._requests.retain()
        try:
            threading.Thread(target=run, args=(future,), name="sdmx-send", daemon=True).start()
        except BaseException:
            self._requests.end()
            raise
        hold_thread(future)
        return future


def race_sends(
    sends: tuple[Future[httpx.Response], ...], *, guard: DeadlineGuard | None
) -> Future[httpx.Response] | None:
    """The first of `sends` to settle with a deciding response, or None when every one fails.
    With a guard, the wait ends as `_wait_for_sends` describes."""
    pending = set(sends)
    while pending:
        done = _wait_for_sends(pending, guard=guard, timeout=None)
        pending -= done
        winner = next((sent for sent in sends if sent in done and _decides(sent)), None)
        if winner is not None:
            return winner
    return None


def _wait_for_sends(
    sends: Iterable[Future[httpx.Response]],
    *,
    guard: DeadlineGuard | None,
    timeout: float | None,
) -> set[Future[httpx.Response]]:
    """The sends that have settled once one settles or `timeout` seconds pass (`None` waits
    for one).

    With a guard, the wait also wakes the moment the read is stopped, raising
    `ReadStoppedError`, and ends by the read's deadline, raising `TimeoutError`
    once it passes.
    """
    sends = set(sends)
    if guard is None:
        return wait(sends, timeout=timeout, return_when=FIRST_COMPLETED).done
    _raise_if_read_ended(guard)
    remaining = guard.remaining()
    if remaining != math.inf:
        timeout = remaining if timeout is None else min(timeout, remaining)
    waited: set[Future[Any]] = {*sends, guard.ended}
    done = wait(waited, timeout=timeout, return_when=FIRST_COMPLETED).done
    settled = {sent for sent in sends if sent in done}
    if not settled:
        _raise_if_read_ended(guard)
    return settled


def _raise_if_read_ended(guard: DeadlineGuard) -> None:
    guard.check()
    if guard.stopped.is_set():
        raise ReadStoppedError()


def _decides(sent: Future[httpx.Response]) -> bool:
    """Whether a settled send has a 2xx SDMX-CSV response or a client error a resend would
    repeat."""
    if sent.exception() is not None:
        return False
    response = sent.result()
    if response.is_success:
        return is_csv(response)
    return response.is_client_error and response.status_code not in TRANSIENT_CLIENT_ERRORS


def close_sent_response(sent: Future[httpx.Response]) -> None:
    """Close a settled send's response, if it has one."""
    if sent.exception() is None:
        # The set `DeadlineGuard._abort` expects from `close()`. This runs in Future
        # done-callbacks, where an escaping error is only logged.
        with suppress(OSError, httpx.HTTPError, RuntimeError, ValueError):
            sent.result().close()
