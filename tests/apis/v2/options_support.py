"""Doubles for route 7's tests: stored definitions behind a fake dataset store, and a model
that fails when called."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.eval import native_stores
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


class StoredDatasets(native_stores.StoredDatasets):
    """The replay's dataset store, with a runtime over it."""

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
