"""How `CappedPlaceLists` answers a request when the database is slow or down."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from dfo_apis.stores.database import capped_place_lists
from dfo_apis.stores.database.capped_place_lists import (
    LOOKUP_SECONDS,
    RETRY_S,
    CappedPlaceLists,
)
from dfo_data_tools.materialise.reads.place_scope import SeriesList

_LISTED = SeriesList("Count_Student", "https://graph.example/core/api/")


class _Database:
    """`down` refuses each transaction, and `held` keeps one open until it is set."""

    def __init__(self) -> None:
        self.down = False
        self.held: threading.Event | None = None
        self.transactions = 0

    @contextmanager
    def transaction(self, *, deadline: float, bound_io: bool) -> Iterator[None]:
        assert bound_io
        self.transactions += 1
        if self.held is not None:
            assert self.held.wait(5)
        if self.down:
            raise ConnectionError("secret-host refused")
        yield None


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> _Database:
    database = _Database()
    monkeypatch.setattr(capped_place_lists, "shared_pool", lambda: None)
    monkeypatch.setattr(capped_place_lists, "close_shared_pool", lambda: None)
    monkeypatch.setattr(capped_place_lists, "LiveDatasetStore", lambda connections: database)
    monkeypatch.setattr(capped_place_lists, "bound_statement", lambda tx, deadline: None)
    monkeypatch.setattr(capped_place_lists, "listed_series", lambda tx, series: frozenset(series))
    return database


def test_a_failed_lookup_lists_nothing_and_the_next_waits(
    database: _Database, caplog: pytest.LogCaptureFixture
) -> None:
    clock = SimpleNamespace(now=100.0)
    lists = CappedPlaceLists(clock=lambda: clock.now)
    database.down = True
    assert lists.listed([_LISTED]) == frozenset()
    database.down = False
    clock.now += RETRY_S - 0.1
    assert lists.listed([_LISTED]) == frozenset()
    assert database.transactions == 1
    clock.now += 0.1
    assert lists.listed([_LISTED]) == {_LISTED}
    lists.close()
    assert lists.listed([_LISTED]) == frozenset()
    assert caplog.messages == ["capped_place_lists_read_failed error=ConnectionError"]


def test_a_slow_lookup_holds_a_request_for_its_bound_alone(database: _Database) -> None:
    lists = CappedPlaceLists()
    database.held = threading.Event()
    started = time.monotonic()
    assert lists.listed([_LISTED]) == frozenset()
    waited = time.monotonic() - started
    database.held.set()
    lists.close()
    # The database holds the transaction for 5 s unless released.
    assert LOOKUP_SECONDS <= waited < 4


def test_a_request_waits_a_tenth_of_a_second_for_a_lookup(
    database: _Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float | None] = []

    class _Unanswered(Future):
        def result(self, timeout: float | None = None) -> object:
            waits.append(timeout)
            raise TimeoutError

    lists = CappedPlaceLists()
    monkeypatch.setattr(lists._lookups, "submit", lambda *_: _Unanswered())
    assert lists.listed([_LISTED]) == frozenset()
    lists.close()
    assert waits == [0.1]


def test_a_failed_write_is_logged_and_raises_nothing(
    database: _Database, caplog: pytest.LogCaptureFixture
) -> None:
    lists = CappedPlaceLists()
    database.down = True
    lists.record(_LISTED)
    lists._writes.shutdown(wait=True)
    lists.close()
    lists.record(_LISTED)
    assert caplog.messages == ["capped_place_lists_write_failed error=ConnectionError"]
