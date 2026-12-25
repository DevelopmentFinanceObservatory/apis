"""`datasets-maintenance admin repair-definition-rows` against a migrated Postgres clone."""

from __future__ import annotations

import json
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


_TWO = {**_V2_DEFINITION, "roles": {"recipient": ["country/SEN", "country/KEN"]}}
"""A definition whose recipients are out of order: the rules canonicalise it to the id of its
canonical form, and its own bytes hash to another."""


def test_the_repair_rewrites_rows_it_can_and_deletes_those_that_define_no_dataset(
    store, monkeypatch, request
):
    """A row out of order whose canonical form hashes to its key is rewritten to that form, as
    is. An expired engine-form row and a public row keyed by another definition's id go. A good public row and a version 1 row stay. A dry run first counts the same and
    writes nothing, and a second run rewrites and deletes nothing."""
    _enable_v2_identity(monkeypatch, request)
    rules = identity_runtime.enabled_rules()
    good, _ = prepare_definition(_V2_DEFINITION, rules=rules)
    reordered, canonical = prepare_definition(_TWO, rules=rules)
    engine = "spec_" + "1" * 32
    misnamed = "spec_" + "3" * 32
    version_1 = "spec_" + "4" * 32
    rows = {
        good: DefinitionRow(identity_version=2, definition=_V2_DEFINITION),
        reordered: DefinitionRow(identity_version=2, definition=_TWO),
        engine: DefinitionRow(identity_version=2, definition=_ENGINE_FORM),
        misnamed: DefinitionRow(identity_version=2, definition=_V2_DEFINITION),
        version_1: DefinitionRow(identity_version="spec1", definition={"identity_version": "x"}),
    }
    with store.transaction() as tx:
        write_definition_rows(tx, rows)
        tx.execute("UPDATE datasets.memo SET expires_at = now() WHERE key_hash = %s", (engine,))
    monkeypatch.setattr(definition_repair, "BATCH", 2)

    dry = definition_repair.repair_definition_rows(store, dry_run=True)
    first = definition_repair.repair_definition_rows(store)
    second = definition_repair.repair_definition_rows(store)

    found = definition_repair.Repaired(checked=4, rewritten=1, deleted=2, derived_out_of_bounds=0)
    assert (dry, first) == (found, found)
    assert second == definition_repair.Repaired(
        checked=2, rewritten=0, deleted=0, derived_out_of_bounds=0
    )
    with store.transaction() as tx:
        left = tx.fetch_all(
            "SELECT key_hash FROM datasets.memo WHERE kind = 'definition' ORDER BY key_hash"
        )
        assert read_definition_row(tx, good) == rows[good]
        assert read_definition_row(tx, reordered) == DefinitionRow(
            identity_version=2, definition=json.loads(canonical)
        )
    assert [row["key_hash"] for row in left] == sorted([good, reordered, version_1])


def test_the_repair_counts_stored_derived_definitions_out_of_bounds(store, monkeypatch, request):
    """A derived definition stored before the window bound, in a row or in the registry, is
    counted once per dataset, and one within the bounds is not."""
    _enable_v2_identity(monkeypatch, request)
    good, _ = prepare_definition(_V2_DEFINITION, rules=identity_runtime.enabled_rules())

    def derived(last: int) -> dict:
        return {
            "identity_version": 2,
            "inputs": {"aid": good},
            "steps": [
                {
                    "as": "top",
                    "by": "value",
                    "input": "aid",
                    "limit": 10,
                    "op": "rank",
                    "order": "desc",
                    "period": {"last": last},
                }
            ],
        }

    within, past, registered = ("spec_" + c * 32 for c in "567")
    with store.transaction() as tx:
        write_definition_rows(
            tx,
            {
                within: DefinitionRow(identity_version=2, definition=derived(5)),
                past: DefinitionRow(identity_version=2, definition=derived(20000)),
                registered: DefinitionRow(identity_version=2, definition=derived(20000)),
            },
        )
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, '2', %s, 'digest')",
            (registered, json.dumps(derived(20000)).encode()),
        )

    repaired = definition_repair.repair_definition_rows(store, dry_run=True)

    assert repaired.derived_out_of_bounds == 2


def test_the_repair_deletes_nothing_that_defines_a_dataset_with_identity_version_2_off(
    store, monkeypatch, request
):
    """A reader that skipped version 2 rows would have it delete every one."""
    _enable_v2_identity(monkeypatch, request)
    good, _ = prepare_definition(_V2_DEFINITION, rules=identity_runtime.enabled_rules())
    reordered, _ = prepare_definition(_TWO, rules=identity_runtime.enabled_rules())
    with store.transaction() as tx:
        write_definition_rows(
            tx,
            {
                good: DefinitionRow(identity_version=2, definition=_V2_DEFINITION),
                reordered: DefinitionRow(identity_version=2, definition=_TWO),
            },
        )
    monkeypatch.delenv("DFO_V2_IDENTITY")
    identity_runtime.opens_new_definitions.cache_clear()

    repaired = definition_repair.repair_definition_rows(store)

    assert repaired == definition_repair.Repaired(
        checked=2, rewritten=1, deleted=0, derived_out_of_bounds=0
    )
