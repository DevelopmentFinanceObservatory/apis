"""Pins `VirtualRequests`'s stand-in for `dfo_data_tools.platform.runtime.executor.map_in_threads`."""

from __future__ import annotations

from contextvars import ContextVar

import pytest

import dfo_data_tools.indexes.statvar_members.role_elections as role_elections
from tests.apis.search.support._virtual_clock import VirtualRequests

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SEEN: ContextVar[str] = ContextVar("_SEEN", default="unset")


class _Reads:
    """One request per item; `fail` names the items whose read raises."""

    def __init__(self, fail: frozenset[int] = frozenset()) -> None:
        self.fail = fail
        self.contexts: list[str] = []

    def read(self, item: int) -> int:
        self.contexts.append(_SEEN.get())
        _SEEN.set(f"item {item}")
        if item in self.fail:
            raise LookupError(item)
        return item


@pytest.mark.parametrize(
    ("items", "max_workers", "fail", "depth", "read"),
    [
        (9, 8, frozenset(), 2, 9),
        (3, 1, frozenset(), 3, 3),
        (4, 1, frozenset({1}), 2, 2),
        (4, 2, frozenset({0, 1}), 1, 2),
    ],
    ids=["past-the-workers", "one-worker", "stops-after-a-failure", "earliest-failure-raises"],
)
def test_map_in_threads_runs_max_workers_items_at_once(
    monkeypatch: pytest.MonkeyPatch,
    items: int,
    max_workers: int,
    fail: frozenset[int],
    depth: int,
    read: int,
) -> None:
    """Each worker slot takes the next item once its last ends, each item under a copy of
    the caller's context. Once an item fails no later item starts, the started ones finish,
    and the earliest failed item's error raises."""
    requests = VirtualRequests()
    requests.install(monkeypatch, doubles=(_Reads,), pools=())
    reads = _Reads(fail)
    _SEEN.set("caller")

    def run() -> list[int]:
        return role_elections.map_in_threads(
            reads.read, list(range(items)), max_workers=max_workers, thread_name_prefix="t"
        )

    if fail:
        with pytest.raises(LookupError) as excinfo:
            run()
        assert excinfo.value.args == (min(fail),)
    else:
        assert run() == list(range(items))
    assert requests.serial_depth() == depth
    assert len(requests.spans) == read
    assert reads.contexts == ["caller"] * read
    assert _SEEN.get() == "caller"
