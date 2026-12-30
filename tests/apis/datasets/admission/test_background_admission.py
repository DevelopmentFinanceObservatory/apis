"""Background mint admission (`dfo_apis.datasets.admission.background_admission`): a mint posted with
`X-DFO-Mint-Admission: background` is admitted as the background caller class, only without
waiting and within its seats and its ledger cap, and is refused 503 `mint_background_declined`
otherwise. Once admitted it runs as a foreground mint does, so a foreground caller of the same
subject joins it. A foreground caller takes every limit as usual.
"""

from __future__ import annotations

import asyncio
import time
from typing import cast

import pytest

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.background_admission import HeadroomSemaphore
from dfo_apis.datasets.admission.class_executor import build_class_executor
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined, MintBackpressure
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.release.serving.service import Release
from tests.apis.datasets._deps_doubles import (
    BUILD_CHARGE,
    ledger_of,
)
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
def test_an_executor_seats_a_background_job_only_on_its_background_threads(held, admitted):
    """With one background thread beside three others and `held` background jobs seated, a
    background job runs only while that thread is free and is refused at once, never submitted,
    otherwise. A foreground job takes a seat either way."""
    background = build_class_executor(1, "background")
    executor = build_class_executor(3, "build", background=background)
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
        background.executor.shutdown(wait=True)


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
