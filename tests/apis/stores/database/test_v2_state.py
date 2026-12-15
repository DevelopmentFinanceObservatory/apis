"""Test the v2-state latch (`v2_state.V2StateLatch`, `v2_state_exists`) with a scripted
reader and clock. `test_keeping_live.py` reads `any_v2_version` against Postgres."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import pytest

from dfo_apis.stores.database import v2_state
from dfo_apis.stores.database.v2_state import V2StateLatch


class _Reads:
    """A reader answering the scripted values in turn, or raising an exception value."""

    def __init__(self, *answers: bool | Exception) -> None:
        self.answers = list(answers)
        self.calls = 0

    def __call__(self) -> bool:
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_false_answer_is_read_again_only_after_the_recheck_and_a_true_one_never():
    reads, clock = _Reads(False, True), _Clock()
    latch = V2StateLatch(reads, recheck_seconds=10.0, clock=clock)

    assert latch() is False
    clock.now = 9.9
    assert latch() is False
    assert reads.calls == 1

    clock.now = 10.0
    assert latch() is True
    clock.now = 1_000.0
    assert latch() is True
    assert reads.calls == 2


def test_a_read_that_raises_records_nothing_so_the_next_call_reads_again():
    reads = _Reads(ConnectionError("down"), False)
    latch = V2StateLatch(reads, recheck_seconds=10.0, clock=_Clock())

    with pytest.raises(ConnectionError):
        latch()
    assert latch() is False
    assert reads.calls == 2


class _Store:
    """A dataset store whose `datasets.v2_version` holds `found`, counting its transactions."""

    def __init__(self, *, found: bool) -> None:
        self.found = found
        self.transactions = 0

    @contextmanager
    def transaction(self) -> Generator[_Store]:
        self.transactions += 1
        yield self

    def fetch_one(self, sql: str, params=()) -> dict[str, object]:
        assert "datasets.v2_version" in sql
        return {"found": self.found}


def test_each_store_latches_its_own_answer_over_its_own_table():
    with_rows, without_rows = _Store(found=True), _Store(found=False)

    assert v2_state.v2_state_exists(with_rows) is True
    assert v2_state.v2_state_exists(with_rows) is True
    assert v2_state.v2_state_exists(without_rows) is False

    assert (with_rows.transactions, without_rows.transactions) == (1, 1)


def test_a_bound_latch_answers_in_place_of_the_store_s_table():
    store = _Store(found=True)
    v2_state.bind_latch(store, V2StateLatch(_Reads(False)))

    assert v2_state.v2_state_exists(store) is False
    assert store.transactions == 0
