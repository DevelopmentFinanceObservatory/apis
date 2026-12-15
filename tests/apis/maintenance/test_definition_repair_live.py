"""`datasets-maintenance admin repair-definition-rows` against a migrated Postgres clone."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from dfo_apis.maintenance import definition_repair
from dfo_apis.stores.database.definition_rows import (
    DefinitionRow,
    read_definition_row,
    write_definition_rows,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.v2 import prepare_definition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _V2_DEFINITION, _enable_v2_identity

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

# Search's engine form of `_V2_DEFINITION`, which route 8 cannot read.
_ENGINE_FORM = {
    "identity_version": 2,
    "shape": {"kind": "stat_var", "id": "MalariaGrantDisbursements"},
    "slots": [],
    "entities": {"destination": ["country/KEN"]},
    "requested_window": {"kind": "all"},
    "facets": {
        "measurementMethod": {"state": "value", "ref": "GrantEquivalent"},
        "provenance": {"state": "value", "ref": "OECD_DAC2A"},
        "unit": {"state": "value", "ref": "USD"},
    },
}


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def test_the_repair_deletes_the_version_2_rows_route_8_cannot_read(store, monkeypatch, request):
    """An engine-form row, a public row keyed by another definition's id and an expired
    engine-form row go. A good public row and a version 1 row stay. A second run deletes
    nothing."""
    _enable_v2_identity(monkeypatch, request)
    good, _ = prepare_definition(_V2_DEFINITION, rules=identity_runtime.enabled_rules())
    engine = "spec_" + "1" * 32
    expired = "spec_" + "2" * 32
    misnamed = "spec_" + "3" * 32
    version_1 = "spec_" + "4" * 32
    rows = {
        good: DefinitionRow(identity_version=2, definition=_V2_DEFINITION),
        engine: DefinitionRow(identity_version=2, definition=_ENGINE_FORM),
        expired: DefinitionRow(identity_version=2, definition=_ENGINE_FORM),
        misnamed: DefinitionRow(identity_version=2, definition=_V2_DEFINITION),
        version_1: DefinitionRow(identity_version="spec1", definition={"identity_version": "x"}),
    }
    with store.transaction() as tx:
        write_definition_rows(tx, rows)
        tx.execute("UPDATE datasets.memo SET expires_at = now() WHERE key_hash = %s", (expired,))
    monkeypatch.setattr(definition_repair, "BATCH", 2)

    first = definition_repair.repair_definition_rows(store)
    second = definition_repair.repair_definition_rows(store)

    assert first == (4, 3)
    assert second == (1, 0)
    with store.transaction() as tx:
        left = tx.fetch_all(
            "SELECT key_hash FROM datasets.memo WHERE kind = 'definition' ORDER BY key_hash"
        )
        assert read_definition_row(tx, good) == rows[good]
    assert [row["key_hash"] for row in left] == sorted([good, version_1])


def test_the_repair_command_refuses_while_identity_version_2_is_off(monkeypatch):
    monkeypatch.delenv("DFO_V2_IDENTITY", raising=False)
    identity_runtime.mint_version.cache_clear()
    try:
        assert definition_repair.repair_definition_rows_command() == 1
    finally:
        identity_runtime.mint_version.cache_clear()
