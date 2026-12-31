"""Class admission shares the expected capacities and leases across request work."""

import asyncio
import logging
import threading
from collections.abc import AsyncGenerator
from contextlib import ExitStack, asynccontextmanager

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission import classes
from dfo_apis.datasets.admission.class_executor import ClassExecutor
from dfo_apis.datasets.admission.classes import (
    ClassAdmission,
    WorkClass,
    build_class_executors,
    current_classes,
    install_class_admission,
    using_classes,
)
from dfo_apis.datasets.admission.ledger import CallerClass, Tier, caller_class
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.problems import install_problem_handlers
from dfo_apis.v2.work import blocking, wait_slot
from dfo_data_tools.platform.web.app import Surface, create_app


def test_shared_classes_enforce_the_build_reserve_and_background_has_its_own_seats(monkeypatch):
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 2)
    admission = ClassAdmission(build_class_executors())
    try:
        assert {work: executor.pool_size for work, executor in admission.executors.items()} == {
            WorkClass.answer: 50,
            WorkClass.stream: 50,
            WorkClass.build: 2,
            WorkClass.wait: 50,
            WorkClass.page: 8,
            WorkClass.background: 2,
        }
        with ExitStack() as held:
            for work, tier in (
                (WorkClass.build, Tier.ANONYMOUS),
                (WorkClass.background, Tier.SIGNED_IN),
            ):
                seat = admission.take(work, tier)
                assert seat is not None
                held.callback(seat.release)
                assert seat.caller is (
                    CallerClass.outside if work is WorkClass.build else CallerClass.background
                )
            assert admission.take(WorkClass.build, Tier.ANONYMOUS) is None
            background = admission.executors[WorkClass.build].take_seat(CallerClass.background)
            assert background is not None
            held.callback(background.release)
            assert background.executor is admission.executors[WorkClass.background]
            assert admission.take(WorkClass.background, Tier.FIRST_PARTY) is None
            studio = admission.take(WorkClass.build, Tier.FIRST_PARTY)
            assert studio is not None and studio.caller is CallerClass.studio
            held.callback(studio.release)
    finally:
        asyncio.run(admission.close())


def test_a_caller_with_every_wait_open_gets_no_other_and_no_error():
    caller = V2Caller(Tier.SIGNED_IN, "account")
    admission = ClassAdmission(build_class_executors())
    try:
        with using_classes(admission), ExitStack() as waits:
            assert all(waits.enter_context(wait_slot(caller)) for _ in range(3))
            with wait_slot(caller) as fourth:
                assert not fourth
            assert waits.enter_context(wait_slot(V2Caller(Tier.SIGNED_IN, "another")))
        with using_classes(admission), wait_slot(caller) as admitted:
            assert admitted
    finally:
        asyncio.run(admission.close())


def test_class_lifespan_seats_requests_and_returns_retry_after_without_running_the_job(monkeypatch):
    monkeypatch.setattr("dfo_apis.v2.work.PAGE_WAIT_SECONDS", 0.0)
    app = FastAPI()
    install_problem_handlers(app)
    install_class_admission(app)

    @app.get("/page")
    async def page() -> dict[str, str]:
        assert current_classes() is app.state.class_admission
        caller, worker = await blocking(
            lambda: (caller_class().value, threading.current_thread().name), tier=Tier.SIGNED_IN
        )
        return {"caller": caller, "worker": worker}

    for _ in range(2):
        with TestClient(app) as client:
            admitted = client.get("/page")
            assert admitted.status_code == 200 and admitted.json()["caller"] == "studio"
            assert admitted.json()["worker"].startswith("class-page")
            classes = app.state.class_admission
            with ExitStack() as held:
                for _ in range(8):
                    seat = classes.take(WorkClass.page, Tier.ANONYMOUS)
                    assert seat is not None
                    held.callback(seat.release)
                refused = client.get("/page")
                assert refused.status_code == 503
                assert refused.json()["code"] == "capacity_exhausted"
                assert refused.headers["retry-after"] == "1"
            assert client.get("/page").status_code == 200
        assert app.state.class_admission is None


def test_a_page_read_waits_for_a_seat_that_comes_free():
    admission = ClassAdmission(build_class_executors())

    async def read_while_full() -> str:
        with using_classes(admission), ExitStack() as held:
            for _ in range(8):
                seat = admission.take(WorkClass.page, Tier.ANONYMOUS)
                assert seat is not None
                held.callback(seat.release)
            waiting = asyncio.create_task(blocking(lambda: "read"))
            await asyncio.sleep(0.05)
            assert not waiting.done()
            held.close()
            return await waiting

    try:
        assert asyncio.run(read_while_full()) == "read"
    finally:
        asyncio.run(admission.close())


def test_a_failed_startup_drains_every_class_and_raises_its_own_error(monkeypatch):
    """The platform's pool is shut down before the classes close, so their drains do not run
    on it."""
    drained: list[str] = []
    monkeypatch.setattr(ClassExecutor, "drain", lambda self, _budget: drained.append(self.name))

    @asynccontextmanager
    async def failing_lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        raise ValueError("the surface failed to start")
        yield  # pragma: no cover

    surface = Surface(
        name="failing",
        prefix="/api/failing",
        router=APIRouter(),
        capability_version="v1",
        codes={},
        lifespan=failing_lifespan,
    )
    app = create_app([surface])
    install_class_admission(app)

    with pytest.raises(ValueError, match="the surface failed to start"), TestClient(app):
        pass
    assert len(drained) == len(WorkClass)


def _shut_down_over_a_running_job(
    monkeypatch: pytest.MonkeyPatch, *, release_when_draining: bool
) -> tuple[list[str], set[int], int]:
    """Shut an app down while a build job runs. With `release_when_draining` each drain asks the
    event loop to release the job, so it ends only if the loop runs while the drain waits.
    Returns the job's end and the surface's close in the order they came, the threads the drains
    ran on, and the event loop's thread."""
    order: list[str] = []
    drained_on: set[int] = set()
    entered, release = threading.Event(), threading.Event()
    drain = ClassExecutor.drain

    def job() -> None:
        entered.set()
        assert release.wait(timeout=5.0), "the event loop stalled while the drain waited"
        order.append("job")

    @asynccontextmanager
    async def surface(_app: FastAPI) -> AsyncGenerator[None]:
        yield
        order.append("closed")

    async def drive() -> int:
        loop = asyncio.get_running_loop()

        def recording_drain(executor: ClassExecutor, budget: ShutdownBudget) -> None:
            drained_on.add(threading.get_ident())
            if release_when_draining:
                loop.call_soon_threadsafe(release.set)
            drain(executor, budget)

        monkeypatch.setattr(ClassExecutor, "drain", recording_drain)
        app = FastAPI(lifespan=surface)
        install_class_admission(app)
        async with app.router.lifespan_context(app):
            build = current_classes().executors[WorkClass.build]
            call = asyncio.ensure_future(build.run(job, refuse=lambda: RuntimeError("full")))
            await asyncio.to_thread(entered.wait, 5.0)
        release.set()
        await call
        return threading.get_ident()

    loop_thread = asyncio.run(drive())
    return order, drained_on, loop_thread


def test_shutdown_drains_running_work_off_the_event_loop_before_a_surface_closes(monkeypatch):
    order, drained_on, loop_thread = _shut_down_over_a_running_job(
        monkeypatch, release_when_draining=True
    )

    assert order == ["job", "closed"]
    assert drained_on and loop_thread not in drained_on


def test_shutdown_closes_a_surface_once_the_budget_expires_and_logs_the_held_seats(
    monkeypatch, caplog
):
    monkeypatch.setattr(classes, "ShutdownBudget", lambda: ShutdownBudget(total_seconds=0.05))

    with caplog.at_level(logging.WARNING):
        order, _, _ = _shut_down_over_a_running_job(monkeypatch, release_when_draining=False)

    assert order == ["closed", "job"]
    assert "class-build executor's shutdown drain timed out" in caplog.text
