"""Doubles for route 7's tests: stored definitions behind a fake dataset store, and a model
that fails when called."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.stores.specs.reader import StoredDefinition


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


class _Transaction:
    """Answers the registry reads `known_dataset` and `read_stored_definitions` make."""

    def __init__(self, stored: Mapping[str, StoredDefinition], quarantined: set[str]) -> None:
        self._stored = stored
        self._quarantined = quarantined

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        raise AssertionError(f"route 7 writes nothing: {sql}")

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        assert "identity_version FROM datasets.spec_registry" in sql, sql
        found = self._stored.get(str(params[0]))
        return None if found is None else {"identity_version": found.identity_version}

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        ids = [p for p in params if isinstance(p, str) and p.startswith("spec_")]
        if "identity_quarantine" in sql:
            return [{"subject_id": i} for i in ids if i in self._quarantined]
        found = [self._stored[i] for i in ids if i in self._stored]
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
    """A dataset store holding `stored`, counting its transactions."""

    def __init__(
        self, stored: Mapping[str, StoredDefinition], *, quarantined: set[str] | None = None
    ) -> None:
        self.stored = dict(stored)
        self.quarantined = quarantined or set()
        self.transactions = 0

    @contextmanager
    def transaction(self) -> Iterator[_Transaction]:
        self.transactions += 1
        yield _Transaction(self.stored, self.quarantined)

    def runtime(self) -> Any:
        """A stand-in for the Datasets runtime, with this store as its only member route 7
        reads."""
        return SimpleNamespace(store=self)


class FailingLLM:
    """A model that records each call and fails it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate_structured(self, *, prompt: str, system: str, schema: type) -> Any:
        self.calls.append(schema.__name__)
        raise AssertionError(f"route 7 called the model for {schema.__name__}")
