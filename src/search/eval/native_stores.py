"""In-memory doubles for the definition rows, spend ledger and dataset store behind the offline
`/v2` routes.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from typing import Any, cast

from dfo_apis.stores.database.definition_rows import lock_key
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Share


class Definitions:
    """Write number `fail_on` (from 0) fails as a store fault, and an insert of an id whose advisory
    lock its transaction has not taken fails.
    """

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
    def transaction(self, *, deadline: float | None = None) -> Generator[Definitions]:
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
    """A `SpendLedger` double that grants every reservation, or refuses with `refusal`."""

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

    def settle(
        self, reservation: Reservation, actual_cost_micros: int, *, failed_micros: int = 0
    ) -> None:
        pass

    def take(
        self, caller: V2Caller, amount: int, *, metered_class: str = "answer", **_: object
    ) -> date:
        if metered_class == "answer":
            self.counted.append(amount)
        else:
            self.daily[metered_class] = self.daily.get(metered_class, 0) + amount
        return date(2026, 12, 14)

    def give_back(self, caller: V2Caller, parts: int, *, day: date) -> None:
        self.released.append(parts)


_CREATED = datetime(2026, 1, 1, tzinfo=UTC)


class _Transaction:
    def __init__(self, store: StoredDatasets) -> None:
        self._store = store

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        if "set_config('statement_timeout'" in sql:
            return
        if "pg_advisory_xact_lock" in sql:
            return
        if "INSERT INTO datasets.memo" in sql:
            payloads = json.loads(str(params[1]))
            for dataset_id, payload in payloads.items():
                self._store.rows.setdefault(dataset_id, payload)
            return
        if "INSERT INTO datasets.spec_definition" in sql:
            spec_id, schema_version, _ = params
            if str(spec_id) in self._store.stored:
                return  # ON CONFLICT DO NOTHING
            registered = self._store.registered[str(spec_id)]
            self._store.stored[str(spec_id)] = StoredDefinition(
                spec_id=str(spec_id),
                schema_version=int(cast(int, schema_version)),
                identity=json.loads(registered["identity_bytes"]),
                identity_bytes=registered["identity_bytes"],
                identity_digest=registered["identity_digest"],
                identity_version=registered["identity_version"],
            )
            return
        raise AssertionError(f"route 7 writes nothing but a promotion: {sql}")

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        key = str(params[0]) if params else ""
        if "FROM datasets.id_map" in sql:
            new_id = self._store.id_map.get(key)
            if new_id is None:
                return None
            return {"old_id": key, "new_id": new_id, "kind": "spec_v1", "support": "single"}
        if "FROM datasets.v2_dataset" in sql:
            found = self._store.stored.get(key)
            if key not in self._store.datasets and (found is None or found.identity_version != "2"):
                return None
            return {
                "dataset_id": key,
                "identity_version": "2",
                "latest_version": None,
                "head_release_read_at": None,
                "head_read_at": None,
                "checked_at": None,
                "last_used_at": _CREATED,
                "stale_at": None,
                "created_at": _CREATED,
                "head_sources_read_at": None,
                **({"sources": []} if "AS sources" in sql else {}),
            }
        if any(
            f"FROM datasets.{table}" in sql
            for table in ("v2_version", "withdrawal", "pinned_version_map")
        ):
            return None
        if "FROM datasets.memo" in sql:
            row = self._store.rows.get(key)
            return None if row is None else {"payload": json.dumps(row)}
        if "INSERT INTO datasets.v2_dataset" in sql:
            if key in self._store.datasets:
                return None
            self._store.datasets.add(key)
            return {"dataset_id": key}
        if "INSERT INTO datasets.spec_registry" in sql:
            if key in self._store.stored or key in self._store.registered:
                return None
            _, version, identity_bytes, digest, _ = params
            self._store.registered[key] = {
                "identity_version": version,
                "identity_bytes": identity_bytes,
                "identity_digest": digest,
            }
            return {"spec_id": key}
        if "SELECT identity_bytes FROM datasets.spec_registry" in sql:
            found = self._store.stored.get(key)
            return None if found is None else {"identity_bytes": found.identity_bytes}
        if "FROM datasets.identity_quarantine" in sql:
            return {"?column?": 1} if str(params[1]) in self._store.quarantined else None
        assert "identity_version FROM datasets.spec_registry" in sql, sql
        found = self._store.stored.get(key)
        return None if found is None else {"identity_version": found.identity_version}

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        ids = [p for p in params if isinstance(p, str) and p.startswith("spec_")]
        if "identity_quarantine" in sql:
            return [{"subject_id": i} for i in ids if i in self._store.quarantined]
        if "JOIN datasets.withdrawal" in sql:
            return []
        found = [self._store.stored[i] for i in ids if i in self._store.stored]
        if "FROM datasets.spec_registry" in sql:
            return [
                {
                    "spec_id": s.spec_id,
                    "identity_bytes": s.identity_bytes,
                    "identity_digest": s.identity_digest,
                    "identity_version": s.identity_version,
                }
                for s in found
            ]
        assert "FROM datasets.spec_definition" in sql, sql
        return [
            {
                "spec_id": s.spec_id,
                "schema_version": s.schema_version,
                "definition": {"identity": dict(s.identity)},
            }
            for s in found
        ]


class StoredDatasets:
    """`id_map` maps old ids to their identity version 2 ids."""

    def __init__(
        self, stored: Mapping[str, StoredDefinition], *, quarantined: set[str] | None = None
    ) -> None:
        self.stored = dict(stored)
        self.quarantined = quarantined or set()
        self.rows: dict[str, dict[str, Any]] = {}
        self.registered: dict[str, dict[str, Any]] = {}
        self.id_map: dict[str, str] = {}
        self.datasets = {k for k, s in self.stored.items() if s.identity_version == "2"}
        self.transactions = 0

    @contextmanager
    def transaction(self, *, deadline: float | None = None) -> Generator[_Transaction]:
        self.transactions += 1
        yield _Transaction(self)
