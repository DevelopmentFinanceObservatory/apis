"""The payload reads that judge the titles of listed pages: the request deadline they keep, the
connection they give back, the batches an instance holds, and a payload that does not come back."""

from __future__ import annotations

import threading
import time

import pytest

from dfo_apis.presentation.shares import mapped_titles, withdrawn_cards
from dfo_apis.stores.database.definition_rows import DeadlinePassed
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.runtime.request_deadline import request_deadline

_SHARES = {f"page{n}": {"id": f"share{n}", "kind": "card", "title": "A title"} for n in range(3)}


class _Connection:
    """One small payload per share, over the driver interface. `asked` lists the reads, and `after`
    runs once `last` of them have."""

    def __init__(self, *, last=0, after=None, missing=()) -> None:
        self.asked: list[str] = []
        self.busy = False
        self._last, self._after, self._missing = last, after, missing
        self.description, self._rows = [], []

    def cursor(self):
        return self

    def execute(self, sql, params=()):
        self.busy = True
        if "presentation.share" not in sql:
            self.description, self._rows = [("set_config",)], [("",)]
            return
        column = "size" if "AS size" in sql else "payload"
        self.asked.append(column)
        [ids] = params
        self.description = [("id",), (column,)]
        self._rows = [
            (share_id, 10 if column == "size" else {})
            for share_id in ids
            if column == "size" or share_id not in self._missing
        ]
        if len(self.asked) == self._last:
            self._after()

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def commit(self):
        self.busy = False

    rollback = commit

    def close(self):
        """A cursor closes before its transaction ends."""


def _store(connection: _Connection) -> LiveDatasetStore:
    """A store over a pool of `connection` alone."""
    return LiveDatasetStore(connections=ConnectionPool(connect=lambda: connection, size=1))


@pytest.mark.parametrize(
    "statements",
    [["size"], ["size", "size"], ["size", "size", "payload"]],
    ids=["before-a-measure", "before-the-first-batch", "before-the-second-batch"],
)
def test_no_payload_is_asked_for_once_the_request_deadline_has_passed(monkeypatch, statements):
    """Each share is a batch of its own. The read ends with an error, so no title is returned, and
    the one connection is free again."""
    monkeypatch.setattr(mapped_titles, "_PAYLOAD_BYTES", 10)
    clock = time.monotonic
    late = []
    monkeypatch.setattr(time, "monotonic", lambda: clock() + sum(late))
    connection = _Connection(last=len(statements), after=lambda: late.append(120))
    store = _store(connection)

    with request_deadline(time.monotonic() + 60), pytest.raises(PoolTimeoutError):
        mapped_titles._readings(store, list(_SHARES.values()))

    assert connection.asked == statements
    with store.transaction(deadline=time.monotonic() + 1):
        pass


def test_payloads_are_searched_while_the_connection_is_free(monkeypatch):
    connection = _Connection()
    searched = []
    read_payload = mapped_titles.read_payload

    def spied(payload, **options):
        searched.append(connection.busy)
        return read_payload(payload, **options)

    monkeypatch.setattr(mapped_titles, "read_payload", spied)
    mapped_titles._readings(_store(connection), list(_SHARES.values()))

    assert searched == [False] * len(_SHARES)


def test_a_batch_waits_for_its_turn_no_longer_than_the_request_deadline(monkeypatch):
    held = threading.BoundedSemaphore(1)
    monkeypatch.setattr(mapped_titles, "_BATCHES_HELD", held)
    connection = _Connection()
    store, shares = _store(connection), list(_SHARES.values())

    with held, request_deadline(time.monotonic() + 0.05), pytest.raises(DeadlinePassed):
        mapped_titles._readings(store, shares)
    assert "payload" not in connection.asked

    monkeypatch.setattr(mapped_titles, "read_payload", lambda *_, **__: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        mapped_titles._readings(store, shares)
    assert held.acquire(blocking=False), "a batch that failed keeps its turn"


def test_a_payload_that_does_not_come_back_costs_its_page_the_title(monkeypatch):
    monkeypatch.setattr(mapped_titles, "shares_without_title", lambda readings, reads: set())
    store = _store(_Connection(missing={"share1"}))

    assert mapped_titles._without_title(_SHARES, presentation=store, datasets=store) == {"page1"}


def test_a_page_with_words_is_known_by_its_first_entry_that_has_them(monkeypatch):
    """The page with its notices is a second copy of it, so the search for words builds none."""
    replaced = []
    message = withdrawn_cards._wordless_message
    monkeypatch.setattr(
        withdrawn_cards,
        "_wordless_message",
        lambda each, suggested: replaced.append(each) or message(each, suggested),
    )
    page = {"messages": [{"role": "user", "text": "Hi"}, *({"role": "bot", "text": "Hi"},) * 3]}

    assert withdrawn_cards.read_payload(page, kind="conversation").worded
    assert replaced == page["messages"][:2]
