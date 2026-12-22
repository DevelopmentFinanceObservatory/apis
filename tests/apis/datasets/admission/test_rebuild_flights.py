"""`admission.RebuildFlights`: how long a caller waits on a running rebuild, and what a rebuild
that raises, or a waiter that gives up, leaves for the others."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.admission import admission
from dfo_apis.datasets.admission.admission import RebuildFlights
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure

_SUBJECT = "spec_" + "a" * 32
_SHORT = 0.05


class _Rebuild:
    """A caller holding its turn on another thread, under the test's bound release as a request
    runs, until `finish` is set. `raising` is what its rebuild raises on the way out."""

    def __init__(
        self,
        flights: RebuildFlights,
        *,
        deadline: float | None = None,
        raising: BaseException | None = None,
    ) -> None:
        self.entered = threading.Event()
        self.finish = threading.Event()
        self.error: BaseException | None = None
        self._flights = flights
        self._deadline = deadline
        self._raising = raising
        self._thread = threading.Thread(target=contextvars.copy_context().run, args=(self._run,))
        self._thread.start()

    def _run(self) -> None:
        try:
            with self._flights.turn(_SUBJECT, deadline=self._deadline, wait_seconds=_SHORT):
                self.entered.set()
                assert self.finish.wait(timeout=5.0)
                if self._raising is not None:
                    raise self._raising
        except BaseException as exc:
            self.error = exc

    def end(self) -> None:
        self.finish.set()
        self._thread.join(timeout=5.0)
        assert not self._thread.is_alive()


def test_a_waiter_waits_until_its_own_deadline_not_the_materialise_wait():
    flights = RebuildFlights()
    leader = _Rebuild(flights)
    assert leader.entered.wait(timeout=5.0)
    waiter = _Rebuild(flights, deadline=time.monotonic() + 5.0)

    # Longer than `wait_seconds`, which bounds only a caller with no deadline.
    assert not waiter.entered.wait(timeout=4 * _SHORT)
    leader.end()

    assert waiter.entered.wait(timeout=5.0)
    waiter.end()
    assert (leader.error, waiter.error) == (None, None)


@pytest.mark.parametrize("deadline_in", [None, _SHORT], ids=["no-deadline", "deadline-passed"])
def test_a_waiter_that_gives_up_leaves_the_rebuild_running_for_the_others(
    deadline_in: float | None,
):
    flights = RebuildFlights()
    leader = _Rebuild(flights)
    assert leader.entered.wait(timeout=5.0)
    deadline = None if deadline_in is None else time.monotonic() + deadline_in

    with (
        pytest.raises(MintBackpressure),
        flights.turn(_SUBJECT, deadline=deadline, wait_seconds=_SHORT),
    ):
        pytest.fail("entered while the rebuild was running")

    # The rebuild is still the one a later caller waits on, and it ends normally.
    later = _Rebuild(flights, deadline=time.monotonic() + 5.0)
    assert not later.entered.wait(timeout=2 * _SHORT)
    leader.end()
    assert later.entered.wait(timeout=5.0)
    later.end()
    assert (leader.error, later.error) == (None, None)


@pytest.mark.parametrize(
    "raised",
    [RuntimeError("upstream fell over"), asyncio.CancelledError()],
    ids=["failed", "cancelled"],
)
def test_a_rebuild_that_raises_strands_no_waiter_and_the_first_one_takes_its_place(
    raised: BaseException,
):
    flights = RebuildFlights()
    leader = _Rebuild(flights, raising=raised)
    assert leader.entered.wait(timeout=5.0)
    deadline = time.monotonic() + 5.0
    first, second = _Rebuild(flights, deadline=deadline), _Rebuild(flights, deadline=deadline)
    assert not first.entered.wait(timeout=_SHORT)

    leader.end()

    # Both waiters enter together: each rebuilds as it would have alone.
    assert first.entered.wait(timeout=5.0)
    assert second.entered.wait(timeout=5.0)
    assert leader.error is raised
    # One of them is the rebuild a later caller waits on.
    later = _Rebuild(flights, deadline=deadline)
    assert not later.entered.wait(timeout=_SHORT)
    first.end()
    second.end()
    assert later.entered.wait(timeout=5.0)
    later.end()
    assert (first.error, second.error, later.error) == (None, None, None)


def test_every_waiter_that_rebuilds_after_a_failed_rebuild_counts_as_an_ended_turn():
    """Two waiters rebuild at once after a failed rebuild, and later arrivals wait on one of
    them. The other's end must move the count too, since it can advance the head."""
    flights = RebuildFlights()
    leader = _Rebuild(flights, raising=RuntimeError("upstream fell over"))
    assert leader.entered.wait(timeout=5.0)
    ends = time.monotonic() + 5.0
    waiters = [_Rebuild(flights, deadline=ends) for _ in range(2)]
    # Long enough for both to be waiting. One that starts later takes its turn after the
    # other, which counts the same.
    time.sleep(_SHORT)
    leader.end()
    for waiter in waiters:
        waiter.entered.wait(timeout=10 * _SHORT)

    for waiter in waiters:
        waiter.finish.set()
    for waiter in waiters:
        waiter.end()

    assert [waiter.error for waiter in waiters] == [None, None]
    assert flights.ended == 3


def test_a_lapsed_answer_stays_readable_until_newer_ones_push_it_out(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(admission, "KEPT_ANSWERS_MAX", 2)
    flights = RebuildFlights()
    at = datetime(2026, 1, 1, tzinfo=UTC)

    def keep(key: str, value: int) -> int:
        return flights.kept(
            key,
            lambda: value,
            now=lambda: at,
            lasts=timedelta(minutes=1),
            deadline=None,
            wait_seconds=_SHORT,
        )

    assert (keep("a", 1), keep("b", 2)) == (1, 2)
    at += timedelta(hours=1)
    assert flights.last_kept("a", 0) == 1
    # Stored again, "a" is newer than "b", which the third key then pushes out.
    assert (keep("a", 3), keep("c", 4)) == (3, 4)
    assert [flights.last_kept(key, 0) for key in "abc"] == [3, 0, 4]
