"""Test a share's named reads and history on a frame only `datasets.v2_version` records, with
the v1 records and the v2 row in the same live dataset store and `DFO_V2_KEEPING` off."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_data_tools.assembler.core.ports import FrameUnavailable
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry
from tests.apis.presentation.shares.operation_support import ShareOperations, serving_shares
from tests.apis.presentation.shares.support import STORED
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run"),
]


@pytest.fixture
def door(
    release_registry: FakeReleaseRegistry, monkeypatch
) -> Iterator[tuple[ShareOperations, LiveDatasetStore]]:
    """The shares door reading retention through a live snapshot reader over a dataset store
    whose v1 records hold no version, with every v2 setting off."""
    for name in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS", "DFO_V2_LIVE_SLOT_PASS"):
        monkeypatch.delenv(name, raising=False)
    pool = ConnectionPool(connect=connect_live, size=2)
    try:
        store = LiveDatasetStore(connections=pool)
        with serving_shares(release_registry) as served:
            deps = served.deps
            deps.snapshot_reader = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS)
            yield served, store
    finally:
        pool.close_all()


def _v2_version(
    store: LiveDatasetStore, *, kept: bool, expires_at: datetime | None, withdrawn: bool = False
) -> None:
    """Write `STORED` as a v2 version, kept or not, with `expires_at`, withdrawn or not."""
    now = datetime.now(UTC)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec2', %s, '')",
            (STORED.spec_id, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=STORED.spec_id, identity_version="spec2")
        assert v2.insert_version(
            tx,
            v2.Version(
                version_id=STORED.content_version,
                dataset_id=STORED.spec_id,
                built_at=now,
                read_at=now,
                release="0" * 64,
                release_read_at=now,
                facts=facts_of(),
                files={},
                expires_at=expires_at,
            ),
        )
        if kept:
            tx.execute(
                "UPDATE datasets.v2_version SET kept_at = now() WHERE id = %s",
                (STORED.content_version,),
            )
        if withdrawn:
            v2.insert_withdrawal(
                tx,
                version_id=STORED.content_version,
                withdrawn_by="test",
                reason="taken down",
                replaced_by=None,
            )


def _named(operations: ShareOperations, route: str, share_id: str):
    read = operations.data if route == "data" else operations.slot_card
    return read(share_id, spec_id=STORED.spec_id, content_version=STORED.content_version)


_HELD_UNTIL = datetime.now(UTC) + timedelta(days=20)


def _instants(retention: dict[str, object]) -> dict[str, object]:
    """`retention` with `held_until` as an instant, since the text has the UTC offset of the
    database server's time zone."""
    return {
        name: datetime.fromisoformat(str(value)) if name == "held_until" else value
        for name, value in retention.items()
    }


@pytest.mark.parametrize(
    ("kept", "expires_at", "retention"),
    [
        (True, None, {"pinned": True}),
        (
            False,
            _HELD_UNTIL,
            {"pinned": False, "held_until": _HELD_UNTIL},
        ),
    ],
    ids=["kept", "released"],
)
@pytest.mark.parametrize("route", ["data", "card"])
def test_a_named_read_and_the_history_of_a_v2_frame_state_its_v2_retention(
    door, route, kept, expires_at, retention
):
    served, store = door
    _v2_version(store, kept=kept, expires_at=expires_at)
    share = served.share(served.card(), latest=True)
    assert served.data(share["id"]).status_code == 200

    named = _named(served, route, share["id"])
    history = served.history(share["id"]).json()

    assert named.status_code == 200, named.json()
    if route == "card":
        assert _instants(named.json()["retention"]) == retention
    (entry,) = history["served"]
    assert (_instants(entry["retention"]), entry["fetchable"]) == (retention, True)


@pytest.mark.parametrize("route", ["data", "card"])
def test_a_named_read_of_a_withdrawn_v2_frame_says_it_was_withdrawn(door, route):
    served, store = door
    _v2_version(store, kept=True, expires_at=None, withdrawn=True)
    share = served.share(served.card(), latest=True)
    assert served.data(share["id"]).status_code == 200

    with pytest.raises(FrameUnavailable) as refusal:
        _named(served, route, share["id"])
    assert refusal.value.reason == "revoked"
    history = served.history(share["id"]).json()
    (entry,) = history["served"]
    assert (entry["retention"], entry["fetchable"]) == (None, False)
