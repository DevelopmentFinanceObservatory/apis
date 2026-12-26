"""Doubles for route 7's tests: stored definitions behind a fake dataset store, and a model
that fails when called."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

from dfo_spec_kit import identity

from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.fixtures import FakeGraph


def stored_definition(document: Mapping[str, Any]) -> StoredDefinition:
    """The registry's record of the spec1 identity `document`, under the id it hashes to."""
    projection = identity.build_projection(dict(document))
    identity_bytes = json.dumps(projection, sort_keys=True).encode()
    return StoredDefinition(
        spec_id=identity.spec_id_from_value(projection),
        schema_version=1,
        identity=projection,
        identity_bytes=identity_bytes,
        identity_digest="sha256:test",
        identity_version=str(document["identity_version"]),
    )


_CREATED = datetime(2026, 1, 1, tzinfo=UTC)


class _Transaction:
    """Answers the registry reads `stored_dataset` and `read_stored_definitions` make, the
    definition rows an answer writes (`definition_rows`), and the registration that promotes
    one (`LiveSpecRegistry.register_definition`)."""

    def __init__(self, store: StoredDatasets) -> None:
        self._store = store

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        if "set_config('statement_timeout'" in sql:
            # A definition-row write under a bound request deadline sets its timeout first.
            return
        if "pg_advisory_xact_lock" in sql:
            # A definition-row write locks the ids it writes first; nothing here contends.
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
            # Every stored identity version 2 dataset has its dataset row, with no version built.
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
                # The head's recorded sources, which `v2_versions.get_head` reads beside the
                # row: none with no build.
                **({"sources": []} if "AS sources" in sql else {}),
            }
        if any(
            f"FROM datasets.{table}" in sql
            for table in ("v2_version", "withdrawal", "pinned_version_map")
        ):
            # No dataset has a version built or kept.
            return None
        if "FROM datasets.memo" in sql:
            row = self._store.rows.get(key)
            return None if row is None else {"payload": json.dumps(row)}
        if "INSERT INTO datasets.v2_dataset" in sql:
            # A stored definition's dataset row, which route 5 writes beside the registry's.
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
            # No version is withdrawn, itself or through its inputs.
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
    """A dataset store holding `stored`, counting its transactions. `rows` holds the
    definition rows written to it, by id, and `datasets` the ids of the dataset rows: each
    stored identity version 2 dataset's and each route 5 wrote. `id_map` maps old ids to their identity version 2 ids."""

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
    def transaction(self, *, deadline: float | None = None) -> Iterator[_Transaction]:
        self.transactions += 1
        yield _Transaction(self)

    def runtime(self, *, graph: Any = None) -> Any:
        """A stand-in for the Datasets runtime: this store, the member route 7 reads, the
        request scope route 6 reads the serving release under, the dependencies route 5
        and the edit checks read: the bound release's code index and `graph`, empty when
        omitted, and an anonymous caller for a download."""
        graph = FakeGraph() if graph is None else graph
        return SimpleNamespace(
            store=self,
            request_scope=nullcontext,
            definition_deps=lambda: SimpleNamespace(code_index=get_index(), graph=graph),
            caller_of=lambda _request: V2Caller(Tier.ANONYMOUS, "unresolved"),
        )


class FailingLLM:
    """A model that records each call and fails it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate_structured(self, *, prompt: str, system: str, schema: type) -> Any:
        self.calls.append(schema.__name__)
        raise AssertionError(f"route 7 called the model for {schema.__name__}")


def edit_of(item: dict, change: str = "set", *, prices: str | None = None) -> dict | None:
    """The edit `item` offers that makes `change`, at `prices` where it offers one for each
    price basis."""
    found = [
        offer["edit"]
        for offer in item["edits"]
        if offer["change"] == change and prices in (None, offer.get("prices"))
    ]
    assert len(found) <= 1, item
    return found[0] if found else None


def changes(item: dict) -> list[str]:
    """What each edit of `item` does, in its order."""
    return [offer["change"] for offer in item["edits"]]
