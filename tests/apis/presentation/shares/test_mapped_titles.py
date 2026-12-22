"""The payload reads that judge the titles of listed pages, and the request deadline they keep."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from dfo_apis.presentation.shares import mapped_titles
from dfo_apis.stores.database.definition_rows import DeadlinePassed
from dfo_data_tools.platform.runtime.request_deadline import request_deadline

_SHARES = [{"id": f"share{n}", "kind": "card", "title": "A title"} for n in range(3)]


class _Tx:
    """Holds one small payload per share, and calls `after` once `last` statements have run."""

    def __init__(self, *, last: int, after) -> None:
        self.asked: list[str] = []
        self._last, self._after = last, after

    def fetch_all(self, sql, args):
        self.asked.append("size" if "AS size" in sql else "payload")
        if len(self.asked) == self._last:
            self._after()
        [ids] = args
        return [{"id": share_id, "size": 10, "payload": {}} for share_id in ids]


@pytest.mark.parametrize(
    "statements",
    [["size"], ["size", "size"], ["size", "size", "payload"]],
    ids=["before-a-measure", "before-the-first-batch", "before-the-second-batch"],
)
def test_no_payload_is_asked_for_once_the_request_deadline_has_passed(monkeypatch, statements):
    """Each share is a batch of its own. The read ends with an error, so no title is returned."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(mapped_titles, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(mapped_titles, "_PAYLOAD_BYTES", 10)
    deadline = time.monotonic() + 60
    tx = _Tx(last=len(statements), after=lambda: setattr(clock, "now", deadline))

    with request_deadline(deadline), pytest.raises(DeadlinePassed):
        mapped_titles._readings(tx, _SHARES)

    assert tx.asked == statements
