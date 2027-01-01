from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager

from tests.apis.stores.specs.conftest import FakeRegistryState, FakeTransaction


class PoolBoundedFakeDatasetStore:
    """Concurrent overuse raises. Sequential registry writes hold one transaction at a time."""

    def __init__(self, *, pool_size: int) -> None:
        self.state = FakeRegistryState()
        self._semaphore = threading.Semaphore(pool_size)

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[FakeTransaction, None, None]:
        if not self._semaphore.acquire(blocking=False):
            raise RuntimeError(
                "PoolBoundedFakeDatasetStore: no free connection -- more transactions "
                "were opened concurrently than the configured pool size allows"
            )
        try:
            with self.state.lock:
                yield FakeTransaction(self.state)
        finally:
            self._semaphore.release()


class _ExplodingTransaction:
    def __init__(self, *, message: str) -> None:
        self._message = message

    def execute(self, sql: str, params: object = ()) -> None:
        raise RuntimeError(self._message)

    def fetch_one(self, sql: str, params: object = ()) -> object:
        raise RuntimeError(self._message)

    def fetch_all(self, sql: str, params: object = ()) -> object:
        raise RuntimeError(self._message)


class DriverExplodingFakeDatasetStore:
    def __init__(self, *, message: str) -> None:
        self._message = message

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_ExplodingTransaction, None, None]:
        yield _ExplodingTransaction(message=self._message)


class _SqlstateExplodingTransaction:
    def __init__(self, *, sqlstate: str) -> None:
        self._sqlstate = sqlstate

    def _raise(self) -> None:
        raise RuntimeError({"C": self._sqlstate})

    def execute(self, sql: str, params: object = ()) -> None:
        self._raise()

    def fetch_one(self, sql: str, params: object = ()) -> object:
        self._raise()

    def fetch_all(self, sql: str, params: object = ()) -> object:
        self._raise()


class SqlstateExplodingFakeDatasetStore:
    def __init__(self, *, sqlstate: str) -> None:
        self._sqlstate = sqlstate

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_SqlstateExplodingTransaction, None, None]:
        yield _SqlstateExplodingTransaction(sqlstate=self._sqlstate)


class BlockingFakeDatasetStore:
    def __init__(self) -> None:
        self.state = FakeRegistryState()
        self.entered = threading.Event()
        self.release = threading.Event()

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[FakeTransaction, None, None]:
        self.entered.set()
        self.release.wait(timeout=5.0)
        with self.state.lock:
            yield FakeTransaction(self.state)
