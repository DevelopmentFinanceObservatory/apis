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
from typing import Any, Literal

from fastapi import FastAPI
from pydantic_settings import BaseSettings, SettingsConfigDict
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


class AdmissionSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    admission: Literal["modules", "classes"] = "modules"


def instance_vcpus() -> int:
    """The process's available vCPUs, using affinity where the platform exposes it."""
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return len(affinity(0))
    return os.cpu_count() or 1


def build_class_executors(settings: AdmissionSettings) -> Mapping[WorkClass, ClassExecutor]:
    """Build the six class executors when class admission is enabled."""
    if settings.admission == "modules":
        return {}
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
    """Map a work class and verified tier to the byte ledger's charging classes."""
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
    """Async request seats and bounded workers of one app."""

    def __init__(self, executors: Mapping[WorkClass, ClassExecutor]) -> None:
        self.executors = executors
        self._waits: Counter[str] = Counter()
        self._wait_lock = threading.Lock()

    def take(self, work: WorkClass, tier: Tier | None = None) -> Seat | None:
        """Take a seat without waiting. The caller owns its eventual release."""
        return self.executors[work].take_seat(class_for_work(work, tier))

    def has_seat(self, work: WorkClass, tier: Tier | None = None) -> bool:
        """Whether `take` would find a seat now. It takes none, so another request may have the
        seat first."""
        return self.executors[work].has_thread(class_for_work(work, tier))

    @contextmanager
    def waiting(self, key: str, tier: Tier) -> Generator[bool]:
        """Take one instance wait seat while the caller has fewer than three."""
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
        """Cancel queued work and drain every class within a shared shutdown budget. The drains
        wait on a thread of their own, since the loop's default executor is shut down by the
        time a failed startup closes the classes."""
        budget = ShutdownBudget()
        for executor in self.executors.values():
            executor.executor.shutdown(wait=False, cancel_futures=True)
        waiter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="class-drain")
        try:
            for executor in self.executors.values():
                await run_in_executor_with_context(waiter, executor.drain, budget)
        finally:
            waiter.shutdown(wait=False)


_current: ContextVar[ClassAdmission | None] = ContextVar("class_admission", default=None)


def current_classes() -> ClassAdmission | None:
    """The shared class admission enabled in the current app's request scope."""
    return _current.get()


@contextmanager
def using_classes(admission: ClassAdmission) -> Generator[None]:
    """Bind class admission to a lifespan or request and its child work."""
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
    """Run the executors around the app's lifespan and bind them to each request."""
    settings = AdmissionSettings()
    if settings.admission == "modules":
        return
    outer = app.router.lifespan_context
    app.state.class_admission = None

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        admission = ClassAdmission(build_class_executors(settings))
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
