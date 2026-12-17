"""`python -m dfo_apis.stores.specs.held_digests` against a migrated Postgres clone."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import held_digests
from dfo_apis.stores.specs.runtime import runtime_rules
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
    live_params,
)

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


@pytest.mark.parametrize(
    ("argv", "exit_status"),
    [([], held_digests.REFUSED_EXIT), (["--allow-stale"], 0)],
    ids=["refused", "override"],
)
def test_a_record_under_another_digest_is_named_beside_the_serving_digest(
    store: LiveDatasetStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    exit_status: int,
):
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    serving = runtime_rules().import_digest
    with store.transaction() as tx:
        v2.put_held_id(tx, "spec_" + "a" * 32, v2.HeldId("no_family", serving))
    assert held_digests.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["stale_digests"] == []

    with store.transaction() as tx:
        v2.put_held_id(tx, "spec_" + "b" * 32, v2.HeldId("merge_unverified", _STALE))
        v2.put_held_id(tx, "spec_" + "c" * 32, v2.HeldId("no_family", _STALE))

    assert held_digests.main(argv) == exit_status
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["severity"]) for line in lines] == [
        ("datasets_held_digest_stale", "ERROR"),
        ("datasets_held_digests_checked", "ERROR"),
    ]
    assert (lines[0]["held_digest"], lines[0]["serving_digest"], lines[0]["held_ids"]) == (
        _STALE,
        serving,
        2,
    )
    assert lines[1]["stale_digests"] == [_STALE]


def test_an_unreadable_store_is_unchecked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("DATASET_STORE_MIGRATOR_DB_PASSWORD", "not-the-password")

    assert held_digests.main([]) == held_digests.UNCHECKED_EXIT
    (line,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert line["error"]
