"""The byte ledger bounds concurrent mint and options-route work. A barrier-controlled SDMX
transport makes overlap observable without timing assumptions.
"""

from __future__ import annotations

import contextvars
import math
import threading
import time
from collections.abc import Callable
from typing import cast

import pytest

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import (
    STALE_CHECK_SECONDS,
    bounded_materialise_slot,
    limiting_materialise_waits,
)
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass, Reservation
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.release.serving.service import Release
from tests.apis.datasets._deps_doubles import BUILD_CHARGE, ledger_of

_CHARGE = BUILD_CHARGE
_ledger = ledger_of


def _hold(ledger: ByteLedger) -> Reservation | None:
    return ledger.try_reserve(_CHARGE, caller=CallerClass.outside)


# Required by the composed app lifespan through `DatasetsSettings.from_env()`.


# Past the serve-stale ceiling and the maximum age, so a GET rematerialises in the request. This
# fixture has no snapshot reader.


def test_bounded_materialise_slot_caps_the_wait_at_the_nearer_deadline() -> None:
    semaphore = _ledger(1)
    held = _hold(semaphore)
    try:
        deadline = time.monotonic() + 0.1
        start = time.monotonic()
        with (
            pytest.raises(MintBackpressure),
            bounded_materialise_slot(
                semaphore,
                charge=pricing.build(semaphore.build_charge),
                wait_seconds=10,
                deadline=deadline,
            ),
        ):
            pass
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
    finally:
        assert held is not None
        held.release()


@pytest.mark.parametrize(("seconds", "until"), [(0.1, 60.0), (60.0, 0.1)], ids=["bound", "until"])
def test_a_limited_wait_ends_at_the_nearer_of_its_bound_and_its_end(
    seconds: float, until: float
) -> None:
    ledger = _ledger(1)
    held = _hold(ledger)
    assert held is not None
    started = time.monotonic()
    try:
        with (
            pytest.raises(MintBackpressure) as refused,
            limiting_materialise_waits(seconds, until=started + until),
            bounded_materialise_slot(
                ledger, charge=pricing.build(ledger.build_charge), wait_seconds=30
            ),
        ):
            pass
    finally:
        held.release()
    assert time.monotonic() - started < 10
    assert refused.value.for_swap is False


def test_a_refusal_keeps_a_swap_as_its_cause_after_the_swap_has_failed() -> None:
    ledger = _ledger(1)
    holding, end = threading.Event(), threading.Event()

    def swap() -> None:
        with ledger.exclusive():
            holding.set()
            end.wait(30)

    swapper = threading.Thread(target=swap)
    swapper.start()
    try:
        assert holding.wait(30)
        with (
            pytest.raises(MintBackpressure) as refused,
            bounded_materialise_slot(
                ledger, charge=pricing.build(ledger.build_charge), wait_seconds=0.05
            ),
        ):
            pass
    finally:
        end.set()
        swapper.join()
    assert (ledger.swapping(), refused.value.for_swap) == (False, True)


def test_bounded_materialise_slot_with_no_deadline_waits_the_full_setting() -> None:
    semaphore = _ledger(1)
    held = _hold(semaphore)
    try:
        start = time.monotonic()
        with (
            pytest.raises(MintBackpressure),
            bounded_materialise_slot(
                semaphore,
                charge=pricing.build(semaphore.build_charge),
                wait_seconds=0.1,
                deadline=None,
            ),
        ):
            pass
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
    finally:
        assert held is not None
        held.release()


def test_a_release_swap_takes_the_whole_ledger_under_a_stream_of_arrivals() -> None:
    permits = _ledger(2)
    stop = threading.Event()

    def _arrive() -> None:
        while not stop.is_set():
            try:
                with bounded_materialise_slot(
                    permits, charge=pricing.build(permits.build_charge), wait_seconds=0.5
                ):
                    time.sleep(0.005)
            except MintBackpressure:
                pass

    arrivals = [
        threading.Thread(target=contextvars.copy_context().run, args=(_arrive,)) for _ in range(6)
    ]
    for arrival in arrivals:
        arrival.start()
    swapped = threading.Event()

    def _swap() -> None:
        with permits.exclusive():
            swapped.set()

    swap = threading.Thread(target=_swap, daemon=True)
    try:
        time.sleep(0.05)
        swap.start()
        assert swapped.wait(timeout=3)
    finally:
        stop.set()
        for arrival in arrivals:
            arrival.join(timeout=5)
    swap.join(timeout=5)


def test_two_concurrent_drains_run_one_after_the_other() -> None:
    permits = _ledger(2)
    held = _hold(permits)
    assert held is not None
    inside = 0
    overlapped: list[bool] = []
    done: list[int] = []

    def _drain(position: int) -> None:
        nonlocal inside
        with permits.exclusive():
            inside += 1
            overlapped.append(inside > 1)
            time.sleep(0.02)
            inside -= 1
            done.append(position)

    drains = [threading.Thread(target=_drain, args=(n,), daemon=True) for n in range(2)]
    for drain in drains:
        drain.start()
    time.sleep(0.05)
    assert done == []
    held.release()
    for drain in drains:
        drain.join(timeout=3)
    assert sorted(done) == [0, 1]
    assert overlapped == [False, False]
    assert _hold(permits) is not None
    assert _hold(permits) is not None


def test_a_release_swap_drains_callers_already_past_the_gate() -> None:
    permits = _ledger(1)
    first = _hold(permits)
    assert first is not None
    outcomes: list[str] = []
    order: list[str] = []

    def _wait_past_the_gate() -> None:
        try:
            with bounded_materialise_slot(
                permits, charge=pricing.build(permits.build_charge), wait_seconds=1.0
            ):
                time.sleep(0.02)
        except MintBackpressure:
            outcomes.append("gave_up")
        else:
            outcomes.append("took")

    waiters = [
        threading.Thread(target=contextvars.copy_context().run, args=(_wait_past_the_gate,))
        for _ in range(2)
    ]
    for waiter in waiters:
        waiter.start()
    # The gate is open, so both pass it at once and wait on the held permit.
    time.sleep(0.1)
    swapped = threading.Event()

    def _swap() -> None:
        with permits.exclusive():
            order.append("swap")
            swapped.set()

    def _arrive_late() -> None:
        late_held = permits.reserve(_CHARGE, caller=CallerClass.outside, timeout=3)
        assert late_held is not None
        order.append("late")
        late_held.release()

    swap = threading.Thread(target=_swap, daemon=True)
    swap.start()
    deadline = time.monotonic() + 2
    while permits.queued() < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    late = threading.Thread(target=_arrive_late)
    late.start()

    assert permits.reserve(_CHARGE, caller=CallerClass.outside, timeout=0.1) is None
    first.release()
    assert swapped.wait(timeout=3)
    for thread in (*waiters, late, swap):
        thread.join(timeout=3)
    assert len(outcomes) == 2
    assert order == ["swap", "late"]


def _within(condition: Callable[[], bool], *, seconds: float = 3.0) -> bool:
    ends = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= ends:
            return False
        time.sleep(0.01)
    return True


class _ServedRelease:
    def __init__(self, *, swapped_after: int | None = None) -> None:
        self.serving = True
        self.looks: list[float] = []
        self._swapped_after = swapped_after

    @property
    def served(self) -> bool:
        self.looks.append(time.monotonic())
        if self._swapped_after is not None and len(self.looks) > self._swapped_after:
            return False
        return self.serving


def _bound_to(release: _ServedRelease, work: Callable[[], None]) -> threading.Thread:
    def run() -> None:
        with bound_release(cast(Release, release)):
            work()

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_a_request_waiting_for_a_permit_refuses_within_a_wait_slice_of_a_swap() -> None:
    permits = _ledger(2)
    held = [_hold(permits), _hold(permits)]
    release = _ServedRelease()
    outcomes: list[str] = []

    def work() -> None:
        try:
            with bounded_materialise_slot(
                permits, charge=pricing.build(permits.build_charge), wait_seconds=10
            ):
                outcomes.append("built")
        except MintBackpressure:
            outcomes.append("refused")

    waiter = _bound_to(release, work)
    try:
        # The second look is the one made as the wait for a permit starts.
        assert _within(lambda: len(release.looks) >= 2)
        release.serving = False

        assert _within(lambda: outcomes == ["refused"], seconds=30 * STALE_CHECK_SECONDS)
    finally:
        for reservation in held:
            assert reservation is not None
            reservation.release()
        waiter.join(timeout=5)
    assert _hold(permits) is not None and _hold(permits) is not None


def test_a_swap_that_lands_as_a_request_takes_its_permit_gives_the_permit_back() -> None:
    permits = _ledger(1)
    release = _ServedRelease(swapped_after=1)
    ran: list[bool] = []

    with (
        bound_release(cast(Release, release)),
        pytest.raises(MintBackpressure),
        bounded_materialise_slot(
            permits, charge=pricing.build(permits.build_charge), wait_seconds=1
        ),
    ):
        ran.append(True)

    assert ran == []
    assert len(release.looks) == 2
    assert _hold(permits) is not None


def test_a_request_at_the_gate_during_a_swap_refuses_without_taking_a_permit() -> None:
    permits = _ledger(1)
    release = _ServedRelease()
    swapping, may_end = threading.Event(), threading.Event()
    outcomes: list[str] = []

    def swap() -> None:
        with permits.exclusive():
            swapping.set()
            may_end.wait(timeout=5)

    def work() -> None:
        try:
            with bounded_materialise_slot(
                permits, charge=pricing.build(permits.build_charge), wait_seconds=10
            ):
                outcomes.append("built")
        except MintBackpressure:
            outcomes.append("refused")

    swapper = threading.Thread(target=swap)
    swapper.start()
    try:
        assert swapping.wait(timeout=5)
        waiter = _bound_to(release, work)
        # The look made before the wait, which the swap's hold makes.
        assert _within(lambda: len(release.looks) >= 1)
        release.serving = False
    finally:
        may_end.set()
        swapper.join(timeout=5)
    waiter.join(timeout=5)

    assert outcomes == ["refused"]
    assert _hold(permits) is not None


def test_a_sliced_wait_ends_at_its_bound_and_looks_once_a_slice() -> None:
    permits = _ledger(1)
    held = _hold(permits)
    assert held is not None
    release = _ServedRelease()

    wait_seconds = 2.5 * STALE_CHECK_SECONDS
    started = time.monotonic()
    try:
        with (
            bound_release(cast(Release, release)),
            pytest.raises(MintBackpressure),
            bounded_materialise_slot(
                permits, charge=pricing.build(permits.build_charge), wait_seconds=wait_seconds
            ),
        ):
            pass
        elapsed = time.monotonic() - started
    finally:
        held.release()
    assert wait_seconds <= elapsed < 5.0
    # One look before the wait and one per slice begun after it. A stalled thread begins fewer
    # slices, never more.
    assert 2 <= len(release.looks) <= math.ceil(wait_seconds / STALE_CHECK_SECONDS) + 2
