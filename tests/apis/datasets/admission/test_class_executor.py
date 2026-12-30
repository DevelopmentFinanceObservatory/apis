"""Tests pin the executor and bounded semaphore created for each door, and their shutdown drain."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor

import pytest

from dfo_apis.datasets.admission.class_executor import ClassSeats, build_class_executor
from dfo_apis.datasets.admission.ledger import CallerClass
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget


def test_build_class_executor_sizes_both_to_pool_size() -> None:
    class_executor = build_class_executor(3, "exemplar")

    assert isinstance(class_executor.executor, ThreadPoolExecutor)
    assert isinstance(class_executor.semaphore, threading.BoundedSemaphore)
    acquired = [class_executor.semaphore.acquire(blocking=False) for _ in range(3)]
    assert acquired == [True, True, True]
    assert class_executor.semaphore.acquire(blocking=False) is False


def test_build_class_executor_names_its_threads_from_name() -> None:
    class_executor = build_class_executor(1, "exemplar")

    assert class_executor.executor._thread_name_prefix == "datasets-exemplar"


def test_build_class_executor_surface_qualifies_the_name() -> None:
    class_executor = build_class_executor(1, "exemplar", surface="presentation")

    assert class_executor.name == "presentation-exemplar"
    assert class_executor.executor._thread_name_prefix == "presentation-exemplar"


def test_drain_waits_for_a_held_permit_and_leaves_capacity_unchanged() -> None:
    class_executor = build_class_executor(2, "exemplar")
    class_executor.semaphore.acquire()
    threading.Timer(0.1, class_executor.semaphore.release).start()

    class_executor.drain(ShutdownBudget(total_seconds=5.0))

    acquired = [class_executor.semaphore.acquire(blocking=False) for _ in range(2)]
    assert acquired == [True, True]
    assert class_executor.semaphore.acquire(blocking=False) is False


def test_drain_logs_the_permits_still_held_when_the_budget_expires(caplog) -> None:
    class_executor = build_class_executor(2, "exemplar")
    class_executor.semaphore.acquire()

    with caplog.at_level(logging.WARNING, logger="dfo_apis.datasets.admission.class_executor"):
        class_executor.drain(ShutdownBudget(total_seconds=0.05))

    assert "datasets-exemplar executor's shutdown drain timed out with 1/2" in caplog.text
    # The drain released what it took: one permit is still free.
    assert class_executor.semaphore.acquire(blocking=False) is True
    assert class_executor.semaphore.acquire(blocking=False) is False


def test_build_class_executor_semaphore_is_bounded() -> None:
    class_executor = build_class_executor(1, "exemplar")
    class_executor.semaphore.acquire()
    class_executor.semaphore.release()

    with pytest.raises(ValueError):
        class_executor.semaphore.release()


class _Refused(Exception):
    pass


def _free_permits(class_executor, pool_size: int) -> int:
    """Count the free permits, polling briefly since a done callback releases on a worker thread."""
    deadline = time.monotonic() + 2
    while True:
        free = 0
        while class_executor.semaphore.acquire(blocking=False):
            free += 1
        for _ in range(free):
            class_executor.semaphore.release()
        if free == pool_size or time.monotonic() > deadline:
            return free
        time.sleep(0.01)


def test_run_returns_the_job_result_under_the_callers_context_and_releases_the_permit() -> None:
    class_executor = build_class_executor(1, "exemplar")
    marker = contextvars.ContextVar[str]("marker")

    async def call() -> str:
        marker.set("request")
        return await class_executor.run(marker.get, refuse=_Refused)

    assert asyncio.run(call()) == "request"
    assert _free_permits(class_executor, 1) == 1
    class_executor.executor.shutdown()


def test_a_job_submitted_straight_to_the_executor_runs_under_the_submitters_context() -> None:
    """A door that submits to the executor itself, as publish does, keeps the request's bound
    state, so no call site has to remember to copy it."""
    class_executor = build_class_executor(1, "exemplar")
    marker = contextvars.ContextVar[str]("marker")

    def submit() -> str:
        marker.set("request")
        return class_executor.executor.submit(marker.get).result(timeout=5)

    assert contextvars.copy_context().run(submit) == "request"
    class_executor.executor.shutdown()


def test_run_refuses_at_capacity_and_frees_the_permit_when_the_running_job_ends() -> None:
    class_executor = build_class_executor(1, "exemplar")
    started = threading.Event()
    release = threading.Event()

    def blocked() -> str:
        started.set()
        release.wait(5)
        return "done"

    async def call() -> str:
        first = asyncio.ensure_future(class_executor.run(blocked, refuse=_Refused))
        await asyncio.to_thread(started.wait, 5)
        try:
            with pytest.raises(_Refused):
                await class_executor.run(lambda: "unreached", refuse=_Refused)
        finally:
            release.set()
        return await first

    assert asyncio.run(call()) == "done"
    assert _free_permits(class_executor, 1) == 1
    class_executor.executor.shutdown()


def test_run_releases_the_permit_when_the_job_fails() -> None:
    class_executor = build_class_executor(1, "exemplar")

    def failing() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(class_executor.run(failing, refuse=_Refused))

    assert _free_permits(class_executor, 1) == 1
    class_executor.executor.shutdown()


def test_run_refuses_after_shutdown_and_releases_the_permit() -> None:
    class_executor = build_class_executor(1, "exemplar")
    class_executor.executor.shutdown()
    done: list[str] = []

    with pytest.raises(_Refused):
        asyncio.run(
            class_executor.run(
                lambda: "unreached", refuse=_Refused, on_done=lambda: done.append("done")
            )
        )

    assert _free_permits(class_executor, 1) == 1
    assert done == ["done"]


@pytest.mark.parametrize("worker", ["none", "busy", "takes-the-job"])
def test_a_job_whose_thread_cannot_start_never_runs_once_refused(
    monkeypatch: pytest.MonkeyPatch, worker: str
) -> None:
    """It is refused whether or not the pool has a worker, unless a worker has it by then."""
    class_executor = build_class_executor(2, "exemplar")
    pool = class_executor.executor
    ran: list[str] = []
    finish, taken = threading.Event(), threading.Event()

    def job() -> None:
        ran.append("job")
        taken.set()

    def no_thread(_thread: threading.Thread) -> None:
        if worker == "takes-the-job":
            finish.set()
            assert taken.wait(5)
        raise RuntimeError("can't start new thread")

    if worker != "none":
        pool.submit(finish.wait, 5)
    seat = class_executor.take_seat(CallerClass.studio)
    assert seat is not None
    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", no_thread)
        if worker == "takes-the-job":
            class_executor.submit_seated(seat, job, refuse=_Refused).result(timeout=5)
        else:
            with pytest.raises(_Refused):
                class_executor.submit_seated(seat, job, refuse=_Refused)
    finish.set()
    pool.submit(ran.append, "next").result(timeout=5)
    pool.shutdown()

    assert ran == (["job", "next"] if worker == "takes-the-job" else ["next"])
    assert _free_permits(class_executor, 2) == 2


def test_run_calls_on_done_when_the_job_ends_after_its_caller_stopped_waiting() -> None:
    """A caller that stops waiting leaves `on_done` to the job's end, and a caller refused a
    permit has it called at once."""
    class_executor = build_class_executor(1, "exemplar")
    started, release = threading.Event(), threading.Event()
    done: list[str] = []

    def blocked() -> str:
        started.set()
        release.wait(5)
        return "done"

    async def call() -> None:
        waiting = asyncio.ensure_future(
            class_executor.run(blocked, refuse=_Refused, on_done=lambda: done.append("job"))
        )
        await asyncio.to_thread(started.wait, 5)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        with pytest.raises(_Refused):
            await class_executor.run(
                lambda: "unreached", refuse=_Refused, on_done=lambda: done.append("refused")
            )

    asyncio.run(call())
    assert done == ["refused"]
    release.set()
    assert _free_permits(class_executor, 1) == 1
    assert done == ["refused", "job"]
    class_executor.executor.shutdown()


def test_run_logs_a_broken_executor_and_reraises(monkeypatch, caplog) -> None:
    class_executor = build_class_executor(1, "exemplar")

    def broken(*_args, **_kwargs):
        raise BrokenExecutor("pool is broken")

    monkeypatch.setattr(class_executor.executor, "submit", broken)

    with (
        caplog.at_level(logging.ERROR, logger="dfo_apis.datasets.admission.class_executor"),
        pytest.raises(BrokenExecutor),
    ):
        asyncio.run(class_executor.run(lambda: "unreached", refuse=_Refused))

    assert "datasets-exemplar executor pool is permanently broken" in caplog.text
    assert _free_permits(class_executor, 1) == 1


def test_a_seat_whose_class_seat_give_raises_still_frees_its_thread() -> None:
    """Giving back a class seat that is no longer held raises, and the semaphore unit goes back
    anyway, so an accounting error costs the executor no thread."""
    executor = build_class_executor(2, "seated", seats=ClassSeats(outside=1, background=1))
    seat = executor.take_seat(CallerClass.outside)
    assert seat is not None
    assert executor.seats is not None
    executor.seats.give(CallerClass.outside)  # the class seat is given back early, once

    with pytest.raises(ValueError, match="no outside seat is held"):
        seat.release()

    assert executor.semaphore.acquire_leaving(executor.pool_size - 1)
    executor.semaphore.release()
    executor.executor.shutdown(wait=True)
