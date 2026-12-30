"""The process's set of withdrawn datasets (`stores.database.withdrawn_datasets`)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from dfo_apis.stores.database import withdrawn_datasets
from dfo_apis.stores.database.v2_versions import WithdrawnDataset
from dfo_apis.stores.database.withdrawn_datasets import (
    COLD_BUDGET_S,
    KEPT_S,
    READ_BUDGET_S,
    RETRY_S,
    STALE_S,
    USABLE_S,
    WithdrawnDatasets,
)
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

_A, _B = frozenset({"spec_a"}), frozenset({"spec_b"})
_ROW = WithheldRows(version_id="cv_a", stat_var="SV")


def _ids(held: tuple[WithdrawnDataset, ...]) -> frozenset[str]:
    return frozenset().union(*(each.ids for each in held))


class _Database:
    """What each read finds: `ids`, or a refusal while it is None. `held` keeps a read open."""

    def __init__(self) -> None:
        self.ids: frozenset[str] | None = _A
        self.rows: frozenset[WithheldRows] = frozenset()
        self.reads = 0
        self.held: threading.Event | None = None
        self.budgets: list[float] = []

    def held_now(self) -> tuple[WithdrawnDataset, ...]:
        assert self.ids is not None
        return tuple(WithdrawnDataset(id=each, ids=frozenset({each})) for each in self.ids)

    @contextmanager
    def transaction(self, *, deadline: float, bound_io: bool) -> Iterator[None]:
        assert bound_io
        self.reads += 1
        self.budgets.append(round(deadline - time.monotonic(), 1))
        if self.held is not None:
            assert self.held.wait(5)
        if self.ids is None:
            raise ConnectionError("secret-host refused")
        yield None


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> _Database:
    database = _Database()
    monkeypatch.setattr(withdrawn_datasets, "shared_pool", lambda: None)
    monkeypatch.setattr(withdrawn_datasets, "close_shared_pool", lambda: None)
    monkeypatch.setattr(withdrawn_datasets, "LiveDatasetStore", lambda connections: database)
    monkeypatch.setattr(withdrawn_datasets, "bound_statement", lambda tx, deadline: None)
    monkeypatch.setattr(
        withdrawn_datasets, "read_withdrawn_datasets", lambda tx: database.held_now()
    )
    monkeypatch.setattr(withdrawn_datasets, "standing", lambda tx: database.rows)
    return database


def test_a_set_serves_for_30_seconds_and_the_next_answer_reads_again(database: _Database) -> None:
    clock = SimpleNamespace(now=100.0)

    async def run() -> None:
        reader = WithdrawnDatasets(named=_ids, clock=lambda: clock.now)
        assert (await reader.current(), reader.rows()) == (_A, frozenset())
        database.ids, database.rows = _B, frozenset({_ROW})
        clock.now += KEPT_S - 0.1
        assert await reader.current() == _A
        assert (database.reads, reader.rows()) == (1, frozenset())
        clock.now += 0.1
        assert (await reader.current(), reader.rows()) == (_B, {_ROW})
        assert database.reads == 2
        await reader.aclose()

    asyncio.run(run())


def test_the_last_set_serves_for_ten_minutes_of_failed_reads(
    database: _Database, caplog: pytest.LogCaptureFixture
) -> None:
    clock = SimpleNamespace(now=100.0)

    async def run() -> None:
        reader = WithdrawnDatasets(named=_ids, clock=lambda: clock.now)
        assert await reader.current() == _A
        database.ids = None
        clock.now += KEPT_S
        assert [await reader.current() for _ in range(3)] == [_A] * 3
        # One failed read, and none again before the retry is due.
        assert database.reads == 2
        clock.now += RETRY_S
        assert await reader.current() == _A
        assert database.reads == 3
        clock.now = 100.0 + USABLE_S
        assert await reader.current() is None
        database.ids = _B
        assert await reader.current() == _B
        await reader.aclose()

    asyncio.run(run())

    failures = [m for m in caplog.messages if m.startswith("withdrawn_datasets_read_failed")]
    assert failures == ["withdrawn_datasets_read_failed error=ConnectionError"] * 3


@pytest.mark.parametrize("had_a_set", [True, False])
def test_two_minutes_of_failed_reads_log_the_line_the_alert_reads(
    database: _Database, caplog: pytest.LogCaptureFixture, had_a_set: bool
) -> None:
    clock = SimpleNamespace(now=100.0)

    def stale() -> int:
        fields = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
        return sum(line.get("event") == "withdrawn_datasets_stale" for line in fields)

    async def run() -> None:
        reader = WithdrawnDatasets(named=_ids, clock=lambda: clock.now)
        if had_a_set:
            await reader.current()
        database.ids = None
        clock.now += KEPT_S
        await reader.current()
        clock.now += STALE_S - 1
        await reader.current()
        assert stale() == 0
        clock.now += RETRY_S
        assert await reader.current() == (_A if had_a_set else None)
        assert stale() == 1
        # A read that succeeds starts the two minutes again.
        database.ids = _B
        clock.now += RETRY_S
        assert await reader.current() == _B
        database.ids = None
        clock.now += KEPT_S
        await reader.current()
        assert stale() == 1
        await reader.aclose()

    asyncio.run(run())


def test_a_read_takes_two_seconds_unless_a_set_can_serve_in_its_place(
    database: _Database,
) -> None:
    """An instance quiet for ten minutes dials again, and so does one whose last read failed."""
    clock = SimpleNamespace(now=100.0)

    async def run() -> None:
        reader = WithdrawnDatasets(named=_ids, clock=lambda: clock.now)
        await reader.current()
        clock.now += KEPT_S
        await reader.current()
        clock.now += USABLE_S
        await reader.current()
        database.ids = None
        clock.now += KEPT_S
        await reader.current()
        clock.now += RETRY_S
        await reader.current()
        await reader.aclose()

    asyncio.run(run())
    assert (READ_BUDGET_S, COLD_BUDGET_S) == (0.5, 2.0)
    assert database.budgets == [2.0, 0.5, 2.0, 0.5, 2.0]


def test_an_answer_with_no_set_waits_for_a_dial_slower_than_the_warm_bound(
    database: _Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(withdrawn_datasets, "READ_BUDGET_S", 0.01)
    database.held = threading.Event()

    async def run() -> frozenset[str] | None:
        reader = WithdrawnDatasets(named=_ids)
        asyncio.get_running_loop().call_later(0.1, database.held.set)
        known = await reader.current()
        await reader.aclose()
        return known

    assert asyncio.run(run()) == _A


def test_closing_leaves_a_read_that_does_not_end_and_opens_no_pool_after(
    database: _Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(withdrawn_datasets, "COLD_BUDGET_S", 0.05)
    database.held = threading.Event()

    async def run() -> None:
        reader = WithdrawnDatasets(named=_ids)
        reader.begin()
        await asyncio.sleep(0.01)
        async with asyncio.timeout(1):
            await reader.aclose()
        database.held.set()
        assert await reader.current() == _A
        reader.prime()
        await reader.aclose()
        assert database.reads == 1

    asyncio.run(run())


def test_with_no_set_the_datasets_are_unknown(database: _Database) -> None:
    database.ids = None

    async def run() -> frozenset[str] | None:
        reader = WithdrawnDatasets(named=_ids)
        known = await reader.current()
        await reader.aclose()
        return known

    assert asyncio.run(run()) is None


def test_concurrent_answers_share_one_read_and_a_slow_one_leaves_the_last_set(
    database: _Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(withdrawn_datasets, "READ_BUDGET_S", 0.05)
    clock = SimpleNamespace(now=100.0)

    async def run() -> None:
        reader = WithdrawnDatasets(named=_ids, clock=lambda: clock.now)
        assert await asyncio.gather(*(reader.current() for _ in range(5))) == [_A] * 5
        assert database.reads == 1
        clock.now += KEPT_S
        database.ids, database.held = _B, threading.Event()
        assert await asyncio.gather(*(reader.current() for _ in range(5))) == [_A] * 5
        assert database.reads == 2
        database.held.set()
        await reader.aclose()
        assert await reader.current() == _B
        assert database.reads == 2

    asyncio.run(run())


def test_an_answer_is_withheld_while_the_contents_taken_down_cannot_be_named(
    database: _Database, caplog: pytest.LogCaptureFixture
) -> None:
    """The names depend on the release the answer is served from, so each call asks for them."""
    named = iter((_B, None, _A))

    def names(held: tuple[WithdrawnDataset, ...]) -> frozenset[str]:
        assert _ids(held) == _A
        if (found := next(named)) is None:
            raise LookupError("no release")
        return found

    async def run() -> None:
        reader = WithdrawnDatasets(named=names)
        assert [await reader.current() for _ in range(3)] == [_B, None, _A]
        assert database.reads == 1
        await reader.aclose()

    asyncio.run(run())
    fields = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    assert "withdrawn_datasets_unnamed" in {each.get("event") for each in fields}
