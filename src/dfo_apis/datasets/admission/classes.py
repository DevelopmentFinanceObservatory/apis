"""One instance's concurrency admission, shared by the enabled API surfaces."""

from __future__ import annotations

import asyncio
import os
import threading
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from enum import StrEnum
from typing import Any

from fastapi import FastAPI
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.datasets.admission.class_executor import ClassExecutor, Seat, build_class_executor
from dfo_apis.datasets.admission.ledger import (
    CallerClass,
    Tier,
    caller_class,
    class_for_tier,
    class_seating,
)
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_data_tools.platform.runtime.executor import run_in_executor_with_context

ANSWER_LIMIT = 50
STREAM_LIMIT = 50
WAIT_LIMIT = 50
WAIT_CALLER_LIMIT = 3
PAGE_LIMIT = 8
BACKGROUND_LIMIT = 2


class WorkClass(StrEnum):
    """The work competing for this instance's threads or open requests."""

    answer = "answer"
    stream = "stream"
    build = "build"
    wait = "wait"
    page = "page"
    background = "background"


def instance_vcpus() -> int:
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return len(affinity(0))
    return os.cpu_count() or 1


def build_class_executors() -> Mapping[WorkClass, ClassExecutor]:
    background = build_class_executor(BACKGROUND_LIMIT, "background", surface="class", no_wait=True)
    vcpus = instance_vcpus()
    return {
        WorkClass.answer: build_class_executor(ANSWER_LIMIT, "answer", surface="class"),
        WorkClass.stream: build_class_executor(STREAM_LIMIT, "stream", surface="class"),
        WorkClass.build: build_class_executor(
            vcpus, "build", surface="class", studio_reserve=int(vcpus >= 2), background=background
        ),
        WorkClass.wait: build_class_executor(WAIT_LIMIT, "wait", surface="class"),
        WorkClass.page: build_class_executor(PAGE_LIMIT, "page", surface="class"),
        WorkClass.background: background,
    }


def class_for_work(work: WorkClass, tier: Tier | None) -> CallerClass:
    if work is WorkClass.background:
        return CallerClass.background
    return caller_class() if tier is None else class_for_tier(tier)


class WorkClaims:
    """Keep a seat until the request and its detached futures have completed."""

    def __init__(self, release: Callable[[], None]) -> None:
        self._release = release
        self._claims = 1
        self._lock = threading.Lock()

    def hold(self, work: asyncio.Future[Any] | Future[Any]) -> None:
        with self._lock:
            if self._claims == 0:
                return
            self._claims += 1
        work.add_done_callback(self._ended)

    def _ended(self, _work: object) -> None:
        self.drop()

    def drop(self) -> None:
        with self._lock:
            self._claims -= 1
            if self._claims:
                return
        self._release()


class ClassAdmission:
    def __init__(self, executors: Mapping[WorkClass, ClassExecutor]) -> None:
        self.executors = executors
        self._waits: Counter[str] = Counter()
        self._wait_lock = threading.Lock()

    def take(self, work: WorkClass, tier: Tier | None = None) -> Seat | None:
        """The caller owns the seat's release."""
        return self.executors[work].take_seat(class_for_work(work, tier))

    def has_seat(self, work: WorkClass, tier: Tier | None = None) -> bool:
        return self.executors[work].has_thread(class_for_work(work, tier))

    def busy(self, work: WorkClass) -> int:
        return self.executors[work].busy

    @contextmanager
    def waiting(self, key: str, tier: Tier) -> Generator[bool]:
        with self._wait_lock:
            seat = self.take(WorkClass.wait, tier) if self._waits[key] < WAIT_CALLER_LIMIT else None
            if seat is not None:
                self._waits[key] += 1
        try:
            yield seat is not None
        finally:
            if seat is not None:
                with self._wait_lock:
                    self._waits[key] -= 1
                    if self._waits[key] == 0:
                        del self._waits[key]
                seat.release()

    async def close(self) -> None:
        """The drains wait on a separate thread, since the loop's default executor is shut down by
        the time a failed startup closes the classes.
        """
        budget = ShutdownBudget()
        for executor in self.executors.values():
            executor.executor.shutdown(wait=False, cancel_futures=True)
        waiter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="class-drain")
        try:
            for executor in self.executors.values():
                await run_in_executor_with_context(waiter, executor.drain, budget)
        finally:
            waiter.shutdown(wait=False)


_current: ContextVar[ClassAdmission] = ContextVar("class_admission")


def current_classes() -> ClassAdmission:
    admission = _current.get(None)
    if admission is None:
        raise RuntimeError("no class admission is bound: install_class_admission binds one")
    return admission


@contextmanager
def using_classes(admission: ClassAdmission) -> Generator[None]:
    token = _current.set(admission)
    try:
        with class_seating():
            yield
    finally:
        _current.reset(token)


class _BindAdmission:
    def __init__(self, app: ASGIApp, *, owner: FastAPI) -> None:
        self.app = app
        self.owner = owner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        admission = self.owner.state.class_admission
        if scope["type"] != "http" or admission is None:
            await self.app(scope, receive, send)
        else:
            with using_classes(admission):
                await self.app(scope, receive, send)


def install_class_admission(app: FastAPI) -> None:
    outer = app.router.lifespan_context
    app.state.class_admission = None

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        admission = ClassAdmission(build_class_executors())
        started = False
        with using_classes(admission):
            try:
                async with outer(application):
                    started = True
                    application.state.class_admission = admission
                    try:
                        yield
                    finally:
                        application.state.class_admission = None
                        await admission.close()
            finally:
                if not started:
                    await admission.close()

    app.router.lifespan_context = lifespan
    app.add_middleware(_BindAdmission, owner=app)
