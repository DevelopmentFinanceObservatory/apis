"""Route 8 after a takedown (`builds.takedown`, `dfo_apis.v2.builds`), in process over a
migrated Postgres clone: a dataset whose latest version was withdrawn builds once, and a build
of the same bytes answers the `410`, uploads nothing and ends the stale mark."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _built, _rig, _sql

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_REPLACEMENT = "cv_" + "1" * 32


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.mark.parametrize(
    ("replaced_by", "code"), [(None, "version_withdrawn"), (_REPLACEMENT, "version_replaced")]
)
def test_a_withdrawn_latest_builds_once_then_answers_its_410(
    store, tmp_path: Path, replaced_by, code
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs) SELECT %s, dataset_id, built_at, "
        "read_at - interval '1 hour', release, release_read_at - interval '1 hour', facts, "
        "'{}', '{}' FROM datasets.v2_version WHERE id = %s",
        _REPLACEMENT,
        cv,
    )
    buckets = {
        Tier.working: DirectoryObjects(tmp_path / "bucket"),
        Tier.pinned: DirectoryObjects(tmp_path / "pinned"),
    }
    outcome = take_down(
        store,
        buckets,
        version_id=cv,
        reason="licence withdrawn",
        withdrawn_by="ops",
        replaced_by=replaced_by,
    )
    assert outcome.stale == [rig.dataset]
    assert buckets[Tier.working].names() == []

    rebuilt = rig.post()
    again = rig.post()

    expected_next = (
        None
        if replaced_by is None
        else [
            {
                "tool": "get_data",
                "method": "GET",
                "href": f"/v2/datasets/{rig.dataset}/versions/{replaced_by}",
            }
        ]
    )
    for response in (rebuilt, again):
        assert response.status_code == 410, response.text
        assert response.json()["code"] == code
        assert response.json().get("next") == expected_next
    # The first request built the same bytes, refused them before uploading, and ended the
    # stale mark.
    assert buckets[Tier.working].names() == []
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(2,)]
    assert _sql(
        "SELECT stale_at IS NULL, checked_at IS NOT NULL, latest_version "
        "FROM datasets.v2_dataset WHERE dataset_id = %s",
        rig.dataset,
    ) == [(True, True, cv)]
