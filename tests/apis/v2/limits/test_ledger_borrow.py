"""The spend ledger (`dfo_apis.v2.limits.ledger`) cuts its pool borrow to the count's
deadline, narrowed by the bound request deadline, through `LiveDatasetStore.transaction`."""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime

import pytest

from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import SpendLedger
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.apis.stores.database.conftest import RecordingConnection

_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)
_NOON = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


class _ExhaustedSource:
    """Record each borrow timeout and refuse the borrow, as an exhausted pool does."""

    connect_timeout = 30.0

    def __init__(self) -> None:
        self.borrow_timeouts: list[float | None] = []

    @contextmanager
    def borrow(self, *, timeout: float | None = 30.0) -> Generator[RecordingConnection]:
        self.borrow_timeouts.append(timeout)
        raise PoolTimeoutError("no connection")
        yield RecordingConnection()


@pytest.mark.parametrize(
    ("count_in_s", "request_in_s", "cut_s"),
    [(2.0, None, 2.0), (10.0, 0.5, 0.5)],
    ids=["count-deadline", "request-deadline-narrows"],
)
def test_a_count_borrows_no_longer_than_its_deadline_leaves(count_in_s, request_in_s, cut_s):
    source = _ExhaustedSource()
    ledger = SpendLedger(
        store=LiveDatasetStore(connections=source, borrow_timeout=12.5),
        settings=SpendSettings(),
    )
    started = time.monotonic()
    with request_deadline(started + request_in_s) if request_in_s else nullcontext():
        assert ledger.count(_SIGNED_IN, 1, now=_NOON, deadline=started + count_in_s) is None

    [timeout] = source.borrow_timeouts
    assert timeout is not None
    assert cut_s - 0.5 < timeout <= cut_s
