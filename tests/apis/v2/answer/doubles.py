"""Doubles of route 4's stores: the definition rows it writes and the spend ledger it reserves
from. Their live stores are tested in `tests/apis/stores/database/test_definition_rows_live.py`
and `tests/apis/v2/limits/test_ledger_live.py`."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from typing import Any, cast

from dfo_apis.stores.database.definition_rows import lock_key
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Share


class Definitions:
    """A Datasets store double for route 4's definition rows: each transaction records the
    rows its one statement writes, by id, and the transaction numbered `fail_on` (from 0)
    fails as a store fault. `quarantined` are the ids the identity quarantine holds, and a
    quarantine read waits for `read_gate` when one is set. `timeouts` has the
    `statement_timeout`, in milliseconds, each write set before its statement, and
    `read_timeouts` each quarantine read's. `locks` has the advisory lock keys each write took
    before its insert (`definition_rows.lock_key`), and an insert of an id whose key its
    transaction has not locked fails."""

    def __init__(
        self,
        fail_on: int | None = None,
        quarantined: Sequence[str] = (),
        read_gate: threading.Event | None = None,
    ) -> None:
        self.quarantined = set(quarantined)
        self.calls: list[list[str]] = []
        self.rows: dict[str, dict[str, Any]] = {}
        self.timeouts: list[int] = []
        self.read_timeouts: list[int] = []
        self.fail_on = fail_on
        self.read_gate = read_gate
        self.locks: list[list[int]] = []
        self._timeout: int | None = None
        self._locked: set[int] = set()

    @contextmanager
    def transaction(self, *, deadline: float | None = None) -> Iterator[Definitions]:
        self._locked = set()
        yield self

    def fetch_all(self, sql: str, params: Sequence[object]) -> list[dict[str, Any]]:
        assert "datasets.identity_quarantine" in sql
        if self._timeout is not None:
            self.read_timeouts.append(self._timeout)
            self._timeout = None
        if self.read_gate is not None:
            self.read_gate.wait(30)
        return [{"subject_id": i} for i in sorted(self.quarantined & {str(p) for p in params})]

    def execute(self, sql: str, params: Sequence[object]) -> None:
        if "set_config('statement_timeout'" in sql:
            self._timeout = int(str(params[0]).removesuffix("ms"))
            return
        if "pg_advisory_xact_lock" in sql:
            keys = [int(cast(int, key)) for key in cast(Sequence[object], params[1])]
            assert keys == sorted(keys), "definition row locks are taken in key order"
            self.locks.append(keys)
            self._locked |= set(keys)
            return
        assert "INSERT INTO datasets.memo" in sql
        if self._timeout is not None:
            self.timeouts.append(self._timeout)
            self._timeout = None
        if len(self.calls) == self.fail_on:
            self.calls.append([])
            raise PoolTimeoutError("pool timed out")
        payloads = json.loads(str(params[1]))
        assert {lock_key(spec_id) for spec_id in payloads} <= self._locked, (
            "a definition row is inserted before its id's lock is taken"
        )
        self.calls.append(sorted(payloads))
        self.rows |= payloads

    @property
    def written(self) -> set[str]:
        return {spec_id for call in self.calls for spec_id in call}


class Ledger:
    """A `SpendLedger` double that grants every reservation in full, or refuses with
    `refusal`. It records the parts each reservation counts in `reserved_parts`, the answer
    counts made without one in `counted`, the parts taken back in `released`, and the other
    daily counts by class in `daily`. `charged` is the answer count that remains."""

    def __init__(self, refusal: Exception | None = None) -> None:
        self.refusal = refusal
        self.reserved = 0
        self.reserved_parts: list[int] = []
        self.counted: list[int] = []
        self.released: list[int] = []
        self.daily: dict[str, int] = {}

    @property
    def charged(self) -> int:
        return sum(self.reserved_parts) + sum(self.counted) - sum(self.released)

    def reserve(
        self, caller: V2Caller, max_cost_micros: int, *, parts: int = 0, **_: object
    ) -> Reservation:
        if self.refusal is not None:
            raise self.refusal
        self.reserved += 1
        if parts:
            self.reserved_parts.append(parts)
        return Reservation(
            share=Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=max_cost_micros
        )

    def settle(self, reservation: Reservation, actual_cost_micros: int) -> None:
        pass

    def count(
        self, caller: V2Caller, amount: int, *, metered_class: str = "answer", **_: object
    ) -> None:
        if metered_class == "answer":
            self.counted.append(amount)
        else:
            self.daily[metered_class] = self.daily.get(metered_class, 0) + amount

    def count_parts(self, caller: V2Caller, parts: int, **_: object) -> date:
        self.counted.append(parts)
        return date(2026, 12, 14)

    def release_parts(self, caller: V2Caller, parts: int, *, day: date) -> None:
        self.released.append(parts)
