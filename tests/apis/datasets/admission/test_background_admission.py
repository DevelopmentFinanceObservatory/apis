"""Background mint admission (`dfo_apis.datasets.admission.background_admission`): a mint posted with
`X-DFO-Mint-Admission: background` is admitted as the background caller class, only without
waiting and within its seats and its ledger cap, and is refused 503 `mint_background_declined`
otherwise. Once admitted it runs as a foreground mint does, so a foreground caller of the same
subject joins it. A foreground caller takes every limit as usual.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import cast

import pytest

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import RebuildFlights, bounded_materialise_slot
from dfo_apis.datasets.admission.background_admission import HeadroomSemaphore
from dfo_apis.datasets.admission.class_executor import ClassSeats, build_class_executor
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, OperationBacklogFull
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined, MintBackpressure
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.release.serving.service import Release
from tests.apis.datasets._deps_doubles import (
    BUILD_CHARGE,
    ledger_of,
)
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets.test_materialise_semaphore import _ServedRelease


@pytest.mark.parametrize(
    ("units", "held", "headroom", "taken"),
    [
        pytest.param(2, 0, 1, True, id="spare-unit"),
        pytest.param(2, 1, 1, False, id="last-unit-kept"),
        pytest.param(1, 0, 1, False, id="single-unit-kept"),
        pytest.param(1, 0, 0, True, id="no-headroom-takes-the-last"),
    ],
)
def test_acquire_leaving_takes_a_unit_only_above_the_headroom(units, held, headroom, taken):
    semaphore = HeadroomSemaphore(units)
    for _ in range(held):
        assert semaphore.acquire(blocking=False)

    assert semaphore.acquire_leaving(headroom) is taken
    # A refused attempt takes nothing, so the units it left are still there to take.
    free = units - held - (1 if taken else 0)
    assert [semaphore.acquire(blocking=False) for _ in range(free)] == [True] * free
    assert semaphore.acquire(blocking=False) is False


@pytest.mark.parametrize(("held", "admitted"), [(0, True), (1, False)])
def test_the_work_executor_seats_a_background_job_only_within_its_background_seats(held, admitted):
    """With one background seat of three threads and `held` background jobs seated, a
    background job runs only while its seat is free and is refused at once, never submitted,
    otherwise. A foreground job takes a seat either way."""
    executor = build_class_executor(3, "background", seats=ClassSeats(outside=2, background=1))
    seats = [executor.take_seat(CallerClass.background) for _ in range(held)]
    ran: list[bool] = []

    async def _run() -> None:
        with admitting_as(CallerClass.background):
            await executor.run(
                lambda: ran.append(True), refuse=MintBackgroundDeclined, wait_seconds=10
            )

    try:
        started = time.monotonic()
        if admitted:
            asyncio.run(_run())
        else:
            with pytest.raises(MintBackgroundDeclined):
                asyncio.run(_run())
        assert time.monotonic() - started < 1.0
        assert ran == ([True] if admitted else [])
        asyncio.run(executor.run(lambda: ran.append(True), refuse=MintBackpressure))
    finally:
        for seat in seats:
            assert seat is not None
            seat.release()
        executor.executor.shutdown(wait=True)


@pytest.mark.parametrize(
    ("caller", "held_background", "outcome"),
    [
        pytest.param(CallerClass.background, 0, None, id="background-within-its-cap"),
        pytest.param(CallerClass.background, 1, MintBackgroundDeclined, id="background-cap-full"),
        pytest.param(CallerClass.outside, 1, None, id="foreground-beside-a-full-cap"),
    ],
)
def test_the_ledger_admits_a_background_mint_only_within_the_background_cap(
    caller, held_background, outcome
):
    """Of a ledger of two builds whose background cap is one, with `held_background` held by
    background work, a background mint enters only within the cap, and its refusal comes at
    once although the wait setting is ten seconds. A foreground mint takes the other build."""
    ledger = ledger_of(2)
    held = [
        ledger.try_reserve(BUILD_CHARGE, caller=CallerClass.background)
        for _ in range(held_background)
    ]
    entered: list[bool] = []
    started = time.monotonic()
    with admitting_as(caller):
        if outcome is None:
            with bounded_materialise_slot(
                ledger, charge=pricing.build(ledger.build_charge), wait_seconds=10
            ):
                entered.append(True)
        else:
            with (
                pytest.raises(outcome),
                bounded_materialise_slot(
                    ledger, charge=pricing.build(ledger.build_charge), wait_seconds=10
                ),
            ):
                entered.append(True)
    assert time.monotonic() - started < 1.0
    assert entered == ([True] if outcome is None else [])
    for reservation in held:
        assert reservation is not None
        reservation.release()
    # The slot gave back what it took, so the whole ledger is free.
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


@pytest.mark.parametrize(
    ("swapped_after", "looks"),
    [pytest.param(0, 1, id="before-the-reservation"), pytest.param(1, 2, id="once-it-is-held")],
)
def test_a_replaced_release_declines_a_background_mint(swapped_after, looks):
    """A background mint whose bound release is replaced, seen before it reserves or once it
    holds its bytes, answers the background refusal, takes nothing and gives back what it
    took."""
    ledger = ledger_of(2)
    release = _ServedRelease(swapped_after=swapped_after)
    with (
        bound_release(cast(Release, release)),
        admitting_as(CallerClass.background),
        pytest.raises(MintBackgroundDeclined),
        bounded_materialise_slot(
            ledger, charge=pricing.build(ledger.build_charge), wait_seconds=10
        ),
    ):
        pytest.fail("entered under a replaced release")
    assert len(release.looks) == looks
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


_SUBJECT = "spec_" + "b" * 32


def test_a_background_mint_declines_at_once_while_another_rebuild_of_the_subject_runs():
    """A background mint waits for no rebuild: while one runs it is declined at once although
    its deadline is ten seconds out, and the running rebuild remains the one a foreground
    caller joins. With no rebuild running it takes the turn as any caller does."""
    flights = RebuildFlights()
    with flights.turn(_SUBJECT, deadline=None, wait_seconds=10):
        started = time.monotonic()
        with (
            admitting_as(CallerClass.background),
            pytest.raises(MintBackgroundDeclined),
            flights.turn(_SUBJECT, deadline=time.monotonic() + 10, wait_seconds=10),
        ):
            pytest.fail("entered while the rebuild ran")
        assert time.monotonic() - started < 1.0
        assert flights._running[_SUBJECT] is not None
    with (
        admitting_as(CallerClass.background),
        flights.turn(_SUBJECT, deadline=None, wait_seconds=10) as waited,
    ):
        assert waited is False


def _operation_store(*, backlog_max: int) -> LiveOperationStore:
    return LiveOperationStore(
        store=FakeOperationDatasetStore(),
        now=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        backlog_max=backlog_max,
    )


def _create(store: LiveOperationStore, spec_id: str, *, headroom: int):
    return store.create_or_get(
        request_identity={"input": {"spec_id": spec_id}},
        options={"format": "csv"},
        coverage_stamp="stamp",
        origin_catalogue_build_id="build",
        estimate=Estimate(rows=1, requests=1),
        headroom=headroom,
    )


def test_a_new_operation_leaves_headroom_places_of_the_backlog_free():
    """Of a backlog of two holding one live row, a new operation that must leave one place
    free is refused, a foreground one takes the last place, and a live operation is returned
    to either at a full backlog."""
    store = _operation_store(backlog_max=2)
    first = _create(store, "spec_a", headroom=0)

    with pytest.raises(OperationBacklogFull):
        _create(store, "spec_b", headroom=1)
    _create(store, "spec_b", headroom=0)
    assert _create(store, "spec_a", headroom=1).id == first.id
