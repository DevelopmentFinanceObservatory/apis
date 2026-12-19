"""`python -m dfo_apis.stores.specs.held_digests` against a migrated Postgres clone."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator

import pytest

from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.definition_rows import DefinitionRow, write_definition_rows
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import held_digests
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.registry import store_v2_definition
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_apis.stores.specs.v2 import prepare_definition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
    live_params,
)
from tests.apis.v2.test_versions_live import _V2_DEFINITION, _enable_v2_identity

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_STALE = "0" * 64


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    """The migrator's connection, as the migration job runs the check."""
    pool = ConnectionPool(connect=connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def test_a_record_under_another_digest_is_named_beside_the_serving_digest(
    store: LiveDatasetStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    serving = runtime_rules().import_digest
    with store.transaction() as tx:
        v2.put_held_id(tx, "spec_" + "a" * 32, v2.HeldId("no_family", serving))
    assert held_digests.main([]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert (checked["stale_digests"], checked["stale_ids"]) == ([], 0)

    with store.transaction() as tx:
        v2.put_held_id(tx, "spec_" + "b" * 32, v2.HeldId("merge_unverified", _STALE))
        v2.put_held_id(tx, "spec_" + "c" * 32, v2.HeldId("no_family", _STALE))

    assert held_digests.main([]) == held_digests.STALE_EXIT
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["severity"]) for line in lines] == [
        ("datasets_held_digest_stale", "WARNING"),
        ("datasets_held_digests_checked", "WARNING"),
    ]
    assert (lines[0]["held_digest"], lines[0]["serving_digest"], lines[0]["held_ids"]) == (
        _STALE,
        serving,
        2,
    )
    assert (lines[1]["stale_digests"], lines[1]["stale_ids"]) == ([_STALE], 2)


def test_an_unreadable_store_is_unchecked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("DATASET_STORE_MIGRATOR_DB_PASSWORD", "not-the-password")

    assert held_digests.main([]) == held_digests.UNCHECKED_EXIT
    (line,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert line["error"]


_UGANDA = {**_V2_DEFINITION, "roles": {"recipient": ["country/UGA"]}}


@pytest.mark.parametrize(
    ("aliases", "held"),
    [
        pytest.param({}, None, id="empty-table"),
        pytest.param({"country/KEN_NEW": "country/KEN"}, None, id="new-name-for-a-first-name"),
        pytest.param({"country/KEN": "country/KEN_FIRST"}, "registry", id="registry-name"),
        pytest.param({"country/UGA": "country/UGA_FIRST"}, "row", id="definition-row-name"),
    ],
)
def test_an_alias_table_keyed_by_a_stored_name_refuses_the_image(
    store: LiveDatasetStore,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    aliases: dict[str, str],
    held: str | None,
):
    """A first name never changes, so the check refuses an alias table one of whose keys a
    registry definition or a definition row contains, naming the key and the documents, and
    passes a table that only maps new names to first names."""
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    _enable_v2_identity(monkeypatch, request)
    rules = identity_runtime.enabled_rules()
    registered, canonical = prepare_definition(_V2_DEFINITION, rules=rules)
    row_id, _ = prepare_definition(_UGANDA, rules=rules)
    with store.transaction() as tx:
        store_v2_definition(tx, dataset_id=registered, canonical=canonical, schema_version=1)
        write_definition_rows(tx, {row_id: DefinitionRow(identity_version=2, definition=_UGANDA)})
    candidate = dataclasses.replace(identity_runtime.runtime_rules(), aliases=aliases)
    monkeypatch.setattr(held_digests, "runtime_rules", lambda: candidate)

    code = held_digests.main([])

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    refused = [line for line in lines if line["event"] == "datasets_alias_key_held"]
    if held is None:
        assert (code, refused) == (0, [])
        return
    ((key, first),) = aliases.items()
    assert code == held_digests.ALIAS_KEY_HELD_EXIT
    assert [(r["code"], r["alias_key"], r["first_name"], r["ids"]) for r in refused] == [
        ("alias_key_held", key, first, [registered if held == "registry" else row_id])
    ]
    assert lines[-1]["alias_keys_held"] == [key]
