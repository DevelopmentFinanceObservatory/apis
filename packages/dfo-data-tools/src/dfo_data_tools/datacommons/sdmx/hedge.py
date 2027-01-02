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
"""Seconds after which a `/data` request with no response headers is sent once more.

It is above the mixer's p95, so only the tail is hedged.
"""


# Caps undecided races, since a mixer slow on every request would see each sent twice.
HEDGE_SLOTS = 2


# Losers run on until their timeout. While this many run, the mixer is slow, so no new duplicate is
# sent. It also bounds the sends beyond the total slots.
HEDGE_LOSER_CAP = 4


# These may clear on a resend (a token refresh can fail one send alone); other 4xx would repeat.
TRANSIENT_CLIENT_ERRORS = frozenset({401, 403, 408, 429})


class HedgedSender:
    """Hedge the `/data` requests of one `SdmxClient`.

    A request that loses a decided race trades its total-concurrency slot for the winner's loser
    place, so sends never exceed the slots plus `HEDGE_LOSER_CAP`. A loser's response is closed
    unread, and `close()` waits for it to settle.
    """

    def __init__(
        self, *, hedge_after: float | None, timeout: float, requests: ActiveRequests
    ) -> None:
        self._hedge_after = hedge_after
        self._timeout = timeout
        self._requests = requests
        self._hedge_lock = threading.Lock()
        self._undecided_races = 0
        self._running_losers = 0

    @property
    def hedge_after(self) -> float | None:
        """Seconds before a duplicate is sent, or `None` to send once."""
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
        """Yield the deciding response of the request, or of the request and one duplicate.

        When both fail, the request's outcome reaches the caller. Each send has a slot lease or a
        loser place until it settles. If no thread can start, there is no hedge.

        Raises:
            TimeoutError: the read's deadline passed.
            ReadStoppedError: the read was stopped.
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
            # A failed send's error references this frame, which would keep the read's data in
            # memory.
            del primary, winner, holds

    def _settle_losers(
        self,
        primary: Future[httpx.Response],
        *,
        holds: dict[Future[httpx.Response], tuple[TotalSlotLease | None, bool]],
        winner: Future[httpx.Response] | None,
    ) -> tuple[TotalSlotLease | None, bool]:
        """Have every send other than `winner` settle with a loser place while it runs.

        Returns the winner's lease and place, which the caller frees when its block exits.
        """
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
        """The send that decides the race, after one duplicate if a hedge is allowed."""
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
        """Count a race and take a loser place, both under the lock that checks the caps."""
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
        """Send on a new daemon thread, so a losing request occupies no pool worker."""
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
                # The send's error references this frame through its traceback.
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
    """The first of `sends` with a deciding response, or `None` when every one fails."""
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
    """Wait for a send to settle. With a guard, a stopped or expired read raises."""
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
    """A 2xx SDMX-CSV response, or a client error that a resend would repeat."""
    if sent.exception() is not None:
        return False
    response = sent.result()
    if response.is_success:
        return is_csv(response)
    return response.is_client_error and response.status_code not in TRANSIENT_CLIENT_ERRORS


def close_sent_response(sent: Future[httpx.Response]) -> None:
    if sent.exception() is None:
        # This runs in Future done-callbacks, where an escaping error is only logged.
        with suppress(OSError, httpx.HTTPError, RuntimeError, ValueError):
            sent.result().close()
