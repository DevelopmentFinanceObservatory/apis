"""Live smoke tests against a real reachable Postgres, either CI's
ephemeral service container or a developer's local/proxied instance.
Skipped by default. Set DFO_DATASET_STORE_LIVE_DSN
(postgresql://user:pass@host:port/db) to run these.
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import uuid4

import pg8000.exceptions
import pytest

from dfo_apis.datasets.admission.allowance import (
    UNFINISHED_KEEP_RETRY_SECONDS,
    AllowanceExhausted,
    AllowanceKind,
    LiveAllowanceLedger,
    Spend,
)
from dfo_apis.datasets.analysis.recipes.forms import (
    RecipeRecord,
    recipe_hashes,
)
from dfo_apis.datasets.analysis.recipes.store import (
    LiveRecipeStore,
    RunWarnings,
)
from dfo_apis.datasets.models.manifest import FactsKey
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.jobs import JOB_KINDS
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import (
    delete_terminal_operations,
    fail_abandoned_operations,
)
from dfo_apis.datasets.versions.storage.reference_store import (
    PIN_REFERENCE_KIND,
    LiveArtifactReferenceWriter,
)
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    lock_version_links,
)
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
)
from dfo_apis.stores.artifacts.inventory import (
    LiveArtifactInventory,
)
from dfo_apis.stores.artifacts.store import (
    Tier,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.migrate import MIGRATIONS_DIR, apply_pending
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.version_facts import (
    VERSION_FACT_COLUMNS,
    FrameLineage,
    VersionFactsMissing,
)
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    NO_FACTS,
    ArtifactNotFound,
    LiveSnapshotReader,
    SnapshotRevoked,
    read_servable_version,
)
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
)
from dfo_apis.stores.specs.identity import (
    recompute_identity,
)
from dfo_apis.stores.specs.reader import (
    LiveSpecReader,
)
from dfo_apis.stores.specs.registry import (
    LiveSpecRegistry,
)
from dfo_data_tools.platform.wire.caller import Caller
from tests.apis.datasets._legacy_conversion_trace import (
    LEGACY_CONVERSION,
    LEGACY_DEFLATED_CONVERSION,
    MIGRATED_CONVERSION,
    MIGRATED_DEFLATED_CONVERSION,
)
from tests.apis.datasets._v1_rows import (
    V1Version,
    facts_row,
    link_file,
    link_file_in,
    store_version,
)
from tests.apis.datasets._v1_runs import store_recipe, store_run_warnings
from tests.apis.stores.database._dev_warning_model import DevWarningModel
from tests.apis.stores.database.live_database import (  # noqa: F401  (`live_database` is a fixture)
    SERVER_DSN,
    cluster_lock,
    connect_live,
    connect_live_as,
    connect_to,
    live_database,
)
from tests.apis.stores.specs.conftest import minimal_identity, shape_for
from tests.apis.v2.support import facts_of

# The server DSN gates the live tests. Each runs against `live_database`, a copy of the
# database it names.
_DSN = SERVER_DSN

# The default settings the operation deadline comes from.
_DEFAULT_SETTINGS = DatasetsBuildSettings()
_OPERATION_DEADLINE = timedelta(seconds=_DEFAULT_SETTINGS.operation_deadline_seconds)


pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not _DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live dataset_store tests"
    ),
]


def _pool(*, size: int = 2) -> ConnectionPool:
    return ConnectionPool(connect=connect_live, size=size)


@pytest.fixture
def live_store():
    pool = _pool()
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def test_transaction_commits_and_reads_back(live_store):
    with live_store.transaction() as tx:
        tx.execute("CREATE TABLE IF NOT EXISTS dataset_store_live_probe (id INTEGER PRIMARY KEY)")
        tx.execute(
            "INSERT INTO dataset_store_live_probe (id) VALUES (%s) ON CONFLICT (id) DO NOTHING",
            (1,),
        )
    with live_store.transaction() as tx:
        row = tx.fetch_one("SELECT id FROM dataset_store_live_probe WHERE id = %s", (1,))
    assert row == {"id": 1}


def test_rollback_on_exception(live_store):
    # Table created and committed separately. Postgres DDL is transactional,
    # so creating it inside the rolled-back transaction would erase it too.
    with live_store.transaction() as tx:
        tx.execute(
            "CREATE TABLE IF NOT EXISTS dataset_store_live_rollback_probe (id INTEGER PRIMARY KEY)"
        )

    with pytest.raises(ValueError), live_store.transaction() as tx:
        tx.execute("INSERT INTO dataset_store_live_rollback_probe (id) VALUES (2)")
        raise ValueError("deliberate")

    with live_store.transaction() as tx:
        row = tx.fetch_one("SELECT id FROM dataset_store_live_rollback_probe WHERE id = %s", (2,))
    assert row is None


def test_a_parameter_that_cannot_be_encoded_leaves_the_connection_in_step():
    pool = _pool(size=1)
    store = LiveDatasetStore(connections=pool)
    session = "SELECT pg_backend_pid() AS pid, %s::int AS n"
    try:
        with store.transaction() as tx:
            before = tx.fetch_one(session, (1,))
        assert before is not None
        with pytest.raises(UnicodeEncodeError), store.transaction() as tx:
            tx.fetch_one("SELECT %s::text", ("bad \ud800 text",))
        with store.transaction() as tx:
            assert tx.fetch_one(session, (2,)) == {**before, "n": 2}
    finally:
        pool.close_all()


@pytest.mark.parametrize(
    ("sql", "param", "sqlstate"),
    [
        ("SELEC %s", 1, "42601"),
        ("SELECT %s::int", "abc", "22P02"),
        ("SELECT 1 / %s::int", 0, "22012"),
        ("INSERT INTO one_trip VALUES (%s)", 1, "23505"),
    ],
    ids=["parse", "bind", "execute", "constraint"],
)
def test_a_failed_statement_keeps_its_sqlstate_and_fails_its_transaction(sql, param, sqlstate):
    conn = connect_live()
    try:
        cursor = conn.cursor()
        cursor.execute("CREATE TEMP TABLE one_trip (id int PRIMARY KEY)")
        cursor.execute("INSERT INTO one_trip VALUES (%s)", (1,))
        # A statement that returns nothing counts its rows and has no columns.
        assert (cursor.rowcount, cursor.description) == (1, None)
        conn.commit()

        with pytest.raises(pg8000.exceptions.DatabaseError) as failed:
            cursor.execute(sql, (param,))
        assert failed.value.args[0]["C"] == sqlstate
        with pytest.raises(pg8000.exceptions.DatabaseError) as refused:
            cursor.execute("SELECT %s::int", (1,))
        assert refused.value.args[0]["C"] == "25P02"

        conn.rollback()
        cursor.execute("SELECT id, %s::int FROM one_trip", (5,))
        assert [tuple(row) for row in cursor.fetchall()] == [(1, 5)]
    finally:
        conn.close()


def test_a_parameter_and_a_reply_larger_than_the_socket_buffers_both_arrive(live_store):
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT length(%s::text) AS sent, repeat('y', 2000000) AS reply", ("x" * 3_000_000,)
        )
    assert row == {"sent": 3_000_000, "reply": "y" * 2_000_000}


def test_ddl_is_transactional_unlike_the_sqlite_fake(live_store):
    # Postgres DDL is transactional (unlike the sqlite3 fake in conftest.py).
    # A table created then rolled back doesn't exist afterward.
    with pytest.raises(ValueError), live_store.transaction() as tx:
        tx.execute("CREATE TABLE dataset_store_live_ddl_probe (id INTEGER PRIMARY KEY)")
        raise ValueError("deliberate")
    with live_store.transaction() as tx:
        row = tx.fetch_one("SELECT to_regclass('dataset_store_live_ddl_probe') AS reg")
    assert row == {"reg": None}


def test_artifact_inventory_tables_exist_after_migration(live_store):
    # migrations.yml applies every pending migration (including
    # 0003_artifact_inventory.sql) before running this file, so this is a
    # live-gated DDL assertion rather than something test_migrate.py (a
    # synthetic-only file) could check.
    with live_store.transaction() as tx:
        inventory_reg = tx.fetch_one("SELECT to_regclass('datasets.artifact_inventory') AS reg")
        location_reg = tx.fetch_one("SELECT to_regclass('datasets.artifact_location') AS reg")
    assert inventory_reg == {"reg": "datasets.artifact_inventory"}
    assert location_reg == {"reg": "datasets.artifact_location"}


def test_artifact_inventory_and_location_round_trip(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
            ("sha256:test-live-probe", 5),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (artifact_digest, tier) DO NOTHING",
            ("sha256:test-live-probe", "working", "test-bucket", "sha256:test-live-probe"),
        )
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT bucket, object_name FROM datasets.artifact_location "
            "WHERE artifact_digest = %s AND tier = %s",
            ("sha256:test-live-probe", "working"),
        )
    assert row == {"bucket": "test-bucket", "object_name": "sha256:test-live-probe"}


def test_artifact_location_upsert_refreshes_stored_at_only_on_a_matching_upload(live_store):
    # LiveArtifactInventory.record()'s stored_at refresh against real
    # Postgres. A dedup hit (uploaded=False) leaves the existing row's
    # stored_at untouched, and a fresh landing (uploaded=True) with a
    # matching bucket/object_name advances it.
    digest = "sha256:test-live-upsert-refresh"
    bucket = "test-live-upsert-bucket"
    first_landing = datetime(2020, 1, 1, tzinfo=UTC)
    dedup_hit = datetime(2020, 2, 1, tzinfo=UTC)
    fresh_landing = datetime(2020, 3, 1, tzinfo=UTC)

    def _stored_at() -> datetime:
        with live_store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT stored_at FROM datasets.artifact_location "
                "WHERE artifact_digest = %s AND tier = %s",
                (digest, "working"),
            )
        assert row is not None
        return row["stored_at"]

    LiveArtifactInventory(store=live_store, now=lambda: first_landing).record(
        digest=digest,
        tier=Tier.working,
        bucket=bucket,
        object_name=digest,
        size_bytes=5,
        uploaded=True,
    )
    assert _stored_at() == first_landing

    LiveArtifactInventory(store=live_store, now=lambda: dedup_hit).record(
        digest=digest,
        tier=Tier.working,
        bucket=bucket,
        object_name=digest,
        size_bytes=5,
        uploaded=False,
    )
    assert _stored_at() == first_landing

    LiveArtifactInventory(store=live_store, now=lambda: fresh_landing).record(
        digest=digest,
        tier=Tier.working,
        bucket=bucket,
        object_name=digest,
        size_bytes=5,
        uploaded=True,
    )
    assert _stored_at() == fresh_landing


def test_artifact_location_tier_check_constraint_rejects_an_invalid_tier(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
            ("sha256:test-live-tier-check", 1),
        )
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name) VALUES (%s, %s, %s, %s)",
            ("sha256:test-live-tier-check", "bogus-tier", "b", "sha256:test-live-tier-check"),
        )


def test_artifact_location_fk_rejects_an_unknown_digest(live_store):
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name) VALUES (%s, %s, %s, %s)",
            (
                "sha256:does-not-exist-in-inventory",
                "working",
                "b",
                "sha256:does-not-exist-in-inventory",
            ),
        )


def test_artifact_location_primary_key_rejects_a_duplicate_digest_tier_pair(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
            ("sha256:test-live-pk-check", 1),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (artifact_digest, tier) DO NOTHING",
            ("sha256:test-live-pk-check", "working", "b", "sha256:test-live-pk-check"),
        )
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name) VALUES (%s, %s, %s, %s)",
            (
                "sha256:test-live-pk-check",
                "working",
                "different-bucket",
                "sha256:test-live-pk-check",
            ),
        )


def test_percent_escaping_only_matters_outside_a_quoted_literal():
    # With no params, pg8000 sends SQL verbatim (no %-processing). With
    # params, it scans for a bare % outside quoted literals only.
    pool = _pool(size=1)
    store = LiveDatasetStore(connections=pool)
    try:
        with store.transaction() as tx:
            row = tx.fetch_one("SELECT 'a%' AS v")
        assert row == {"v": "a%"}

        with store.transaction() as tx:
            row = tx.fetch_one("SELECT 'a%' AS v WHERE %s = %s", ("x", "x"))
        assert row == {"v": "a%"}

        with pytest.raises(pg8000.exceptions.Error), store.transaction() as tx:
            tx.fetch_one("SELECT %s AS v WHERE 1 = 1 % 2", ("x",))

        with store.transaction() as tx:
            row = tx.fetch_one("SELECT %s AS v WHERE 10 %% 3 = %s", ("x", 1))
        assert row == {"v": "x"}
    finally:
        pool.close_all()


def test_version_record_tables_exist_after_migration(live_store):
    # migrations.yml applies every pending migration (including
    # 0004_version_records.sql) before running this file, mirroring
    # test_artifact_inventory_tables_exist_after_migration's own approach.
    with live_store.transaction() as tx:
        record_reg = tx.fetch_one("SELECT to_regclass('datasets.version_record') AS reg")
        member_reg = tx.fetch_one("SELECT to_regclass('datasets.version_member') AS reg")
        artifact_reg = tx.fetch_one("SELECT to_regclass('datasets.version_artifact') AS reg")
    assert record_reg == {"reg": "datasets.version_record"}
    # 0021_drop_collections.sql drops the collection member table.
    assert member_reg == {"reg": None}
    assert artifact_reg == {"reg": "datasets.version_artifact"}


def test_version_record_write_once_and_a_repeat_is_a_no_op(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            ("spec:test-live-version", "spec", "cv1", 1, {"revision": "first"}),
        )
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            ("spec:test-live-version", "spec", "cv1", 1, {"revision": "second"}),
        )
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec:test-live-version", "cv1"),
        )
    assert row == {"immutable_body": {"revision": "first"}}


def test_version_artifact_links_are_enumerable(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
            ("sha256:test-live-version-artifact", 7),
        )
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            ("spec:test-live-artifact-link", "spec", "cv1", 1, {}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact "
            "(subject_id, content_version, artifact_digest, rendering_key, rendering, "
            "media_type) VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (subject_id, content_version, rendering_key) DO NOTHING",
            (
                "spec:test-live-artifact-link",
                "cv1",
                "sha256:test-live-version-artifact",
                "rk-test-live-artifact-link",
                {"format": "csv"},
                "text/csv",
            ),
        )
    with live_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec:test-live-artifact-link", "cv1"),
        )
    assert [row["artifact_digest"] for row in rows] == ["sha256:test-live-version-artifact"]


_RELINK_RENDERING = {"format": "csv", "bundle": True}


def _seed_linked_artifact(
    live_store, *, subject_id: str, digests: tuple[str, str], location: tuple[str, datetime]
) -> None:
    """Record `subject_id` at cv1 linking `digests[0]`, stored at `location` (tier, stored_at).
    `digests[1]` is in the inventory, ready for a re-render to link."""
    with live_store.transaction() as tx:
        for digest in digests:
            tx.execute(
                "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
                "VALUES (%s, %s)",
                (digest, 7),
            )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) VALUES (%s, %s, %s, %s, %s)",
            (digests[0], location[0], "bucket", digests[0], location[1]),
        )
    store_version(
        live_store,
        V1Version(
            subject_id=subject_id,
            content_version="cv1",
            facts=FrameLineage(input_content_versions=[]),
            artifacts=(
                ArtifactRecord(
                    artifact_digest=digests[0],
                    rendering=_RELINK_RENDERING,
                    media_type="application/zip",
                ),
            ),
        ),
    )


def _linked_digests(live_store, subject_id: str) -> list[str]:
    with live_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, "cv1"),
        )
    return [cast(str, row["artifact_digest"]) for row in rows]


def _an_advisory_lock_is_blocked(live_store) -> bool:
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT count(*) AS n FROM pg_stat_activity "
            "WHERE datname = current_database() "
            "AND wait_event_type = 'Lock' AND wait_event = 'advisory' "
            "AND query LIKE 'SELECT pg_advisory_xact_lock%'"
        )
    return row is not None and row["n"] > 0


def test_a_pin_blocked_behind_an_uncommitted_rerender_refuses_once_it_commits(live_store):
    """The race the link lock closes. A re-render replaces the link of an expired working copy
    under the lock, as version 1 did, and holds its transaction open. The pin then commits
    its pinned location and starts its reference write, which still reads the old link unless
    it waits for the re-render's lock. Once the re-render commits, the pin must refuse rather
    than succeed for a digest the version no longer links."""
    now = datetime.now(UTC)
    suffix = uuid4().hex
    subject_id = f"spec:test-live-pin-race-{suffix}"
    old = f"sha256:test-live-pin-race-old-{suffix}"
    new = f"sha256:test-live-pin-race-new-{suffix}"
    _seed_linked_artifact(
        live_store,
        subject_id=subject_id,
        digests=(old, new),
        location=("working", now - timedelta(days=29)),
    )
    rerender_pool = _pool(size=1)
    pin_pool = _pool(size=1)
    holder = _HoldBeforeCommitStore(
        LiveDatasetStore(connections=rerender_pool),
        hold_when=lambda sql: sql.upper().startswith("INSERT INTO DATASETS.VERSION_ARTIFACT"),
    )

    def relink() -> None:
        with holder.transaction() as tx:
            lock_version_links(tx, subject_id=subject_id, content_version="cv1")
            link_file_in(
                tx,
                subject_id=subject_id,
                content_version="cv1",
                artifact=ArtifactRecord(
                    artifact_digest=new, rendering=_RELINK_RENDERING, media_type="application/zip"
                ),
            )

    try:
        rerender = _Call(relink)
        assert holder.held.wait(timeout=5), "the re-render never reached its commit"
        LiveArtifactInventory(store=live_store).record(
            digest=old,
            tier=Tier.pinned,
            bucket="pinned-bucket",
            object_name=old,
            size_bytes=7,
            uploaded=True,
        )
        pin = _Call(
            lambda: LiveArtifactReferenceWriter(
                store=LiveDatasetStore(connections=pin_pool)
            ).claim_reference_unless_revoked(
                principal="first-party",
                artifact_digest=old,
                subject_id=subject_id,
                content_version="cv1",
                reference_kind=PIN_REFERENCE_KIND,
                now=now,
            )
        )
        blocked = False
        deadline = time.monotonic() + 5
        while not blocked and not pin.done() and time.monotonic() < deadline:
            blocked = _an_advisory_lock_is_blocked(live_store)
            time.sleep(0.02)
        holder.release.set()
        rerender.join()

        with pytest.raises(ArtifactNotFound):
            pin.join()
    finally:
        holder.release.set()
        rerender_pool.close_all()
        pin_pool.close_all()

    assert blocked, "the reference write never waited for the re-render's link lock"
    assert _linked_digests(live_store, subject_id) == [new]
    with live_store.transaction() as tx:
        references = tx.fetch_all(
            "SELECT 1 FROM datasets.artifact_reference WHERE subject_id = %s", (subject_id,)
        )
    assert references == []


def test_version_artifact_fk_rejects_an_unknown_digest(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            ("spec:test-live-artifact-fk", "spec", "cv1", 1, {}),
        )
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_artifact "
            "(subject_id, content_version, artifact_digest, rendering_key, rendering, "
            "media_type) VALUES (%s, %s, %s, %s, %s, %s)",
            (
                "spec:test-live-artifact-fk",
                "cv1",
                "sha256:does-not-exist-in-inventory",
                "rk-test-live-artifact-fk",
                {"format": "csv"},
                "text/csv",
            ),
        )


def test_version_revocation_and_artifact_reference_tables_exist_after_migration(live_store):
    with live_store.transaction() as tx:
        revocation_reg = tx.fetch_one("SELECT to_regclass('datasets.version_revocation') AS reg")
        reference_reg = tx.fetch_one("SELECT to_regclass('datasets.artifact_reference') AS reg")
    assert revocation_reg == {"reg": "datasets.version_revocation"}
    assert reference_reg == {"reg": "datasets.artifact_reference"}


def test_version_revocation_round_trip(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            ("spec:test-live-revocation", "spec", "cv1", 1, {}),
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, now())",
            ("spec:test-live-revocation", "cv1", "takedown"),
        )
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT reason FROM datasets.version_revocation "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec:test-live-revocation", "cv1"),
        )
    assert row == {"reason": "takedown"}


@pytest.mark.parametrize(
    ("revoked", "revoked_under_other"),
    [
        ("cv_base", False),
        (None, False),
        ("cv_collapsed", True),
        ("cv_base", True),
    ],
    ids=["base-revoked", "live", "own-revoked-under-other-id", "base-revoked-under-other-id"],
)
def test_read_version_state_reads_the_base_revocation_and_links_in_one_transaction(
    live_store, revoked, revoked_under_other
):
    """A collapsed version reads as revoked when its base version is, or when either is
    revoked under another id the read names (`revoked_under`), beside its linked locations,
    from one `read_version_state` call."""
    subject_id = f"spec:test-live-version-state-{uuid4().hex}"
    other_id = f"spec:test-live-version-state-other-{uuid4().hex}"
    digest = f"sha256:test-live-version-state-{uuid4().hex}"
    with live_store.transaction() as tx:
        for recorded_under in (subject_id, other_id):
            for content_version, base in (("cv_base", None), ("cv_collapsed", "cv_base")):
                tx.execute(
                    "INSERT INTO datasets.version_record "
                    "(subject_id, subject_kind, content_version, schema_version, "
                    "immutable_body, recorded_at, base_content_version) "
                    "VALUES (%s, %s, %s, %s, %s, now(), %s)",
                    (recorded_under, "spec", content_version, 1, _LINEAGE_BODY, base),
                )
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, %s)",
            (digest, 7),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) "
            "VALUES (%s, %s, %s, %s, now())",
            (digest, "working", "b", digest),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact "
            "(subject_id, content_version, artifact_digest, rendering_key, rendering, "
            "media_type) VALUES (%s, %s, %s, %s, %s, %s)",
            (subject_id, "cv_collapsed", digest, "rk", {"format": "csv"}, "text/csv"),
        )
        if revoked is not None:
            tx.execute(
                "INSERT INTO datasets.version_revocation "
                "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, now())",
                (other_id if revoked_under_other else subject_id, revoked, "takedown"),
            )
    reader = LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW)

    state = reader.read_version_state(subject_id, "cv_collapsed", revoked_under=[other_id])

    assert state is not None
    assert state.version.base_content_version == "cv_base"
    assert (state.revocation.reason if state.revocation else None) == (
        "takedown" if revoked else None
    )
    assert [location.artifact_digest for location in state.locations] == [digest]
    assert reader.read_version_state(subject_id, "cv_x") is None
    unnamed = reader.read_version_state(subject_id, "cv_collapsed")
    assert unnamed is not None
    assert (unnamed.revocation is not None) is (revoked is not None and not revoked_under_other)
    assert reader.artifact_inventoried(digest)
    assert not reader.artifact_inventoried(f"sha256:never-stored-{uuid4().hex}")


def test_list_head_versions_reads_each_link_with_every_head_a_write_named(live_store):
    """`list_head_versions` returns the subject's versions recorded
    from the head or linking a file a write from it named, newest first, each with every link
    under it and the heads that link records, whether or not the file has a location. A link
    holding a head cannot be deleted."""
    subject_id = f"spec:test-live-head-{uuid4().hex}"
    other_id = f"spec:test-live-head-other-{uuid4().hex}"
    digests = {name: f"sha256:test-live-head-{name}-{uuid4().hex}" for name in "abcde"}
    groupby = {"format": "csv", "bundle": False, "groupby": {"by": ["recipient"]}}
    cut = {**groupby, "without_party_totals": True}
    plain = {"format": "csv", "bundle": False}
    started = datetime.now(UTC)
    with live_store.transaction() as tx:
        for name, digest in digests.items():
            tx.execute(
                "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
                "VALUES (%s, %s)",
                (digest, 7),
            )
            if name != "e":
                tx.execute(
                    "INSERT INTO datasets.artifact_location "
                    "(artifact_digest, tier, bucket, object_name, stored_at) "
                    "VALUES (%s, %s, %s, %s, now())",
                    (digest, "working", "b", digest),
                )

    def write(
        offset: int,
        content_version: str,
        base: str | None,
        *links: tuple[str, dict[str, object]],
        subject: str = subject_id,
    ) -> None:
        store_version(
            live_store,
            V1Version(
                subject_id=subject,
                content_version=content_version,
                facts=FrameLineage(input_content_versions=[]),
                artifacts=tuple(
                    ArtifactRecord(
                        artifact_digest=digests[name], rendering=rendering, media_type="text/csv"
                    )
                    for name, rendering in links
                ),
                base_content_version=base,
                frame_summed=None if base is None else True,
            ),
            recorded_at=started + timedelta(seconds=offset),
        )

    def link_from(head: str, content_version: str, *links: tuple[str, dict[str, object]]) -> None:
        for name, rendering in links:
            link_file(
                live_store,
                subject_id=subject_id,
                content_version=content_version,
                artifact=ArtifactRecord(
                    artifact_digest=digests[name], rendering=rendering, media_type="text/csv"
                ),
                head_content_version=head,
            )

    write(0, "cv_h1", None, ("a", plain))
    write(1, "cv_d1", "cv_h1", ("a", groupby))
    # h2 made cv_d1 again: the groupby link names h1 and h2, the cut link h2, while the record
    # keeps base h1.
    link_from("cv_h2", "cv_d1", ("b", groupby), ("c", cut))
    write(3, "cv_d2", "cv_h2", ("d", groupby))
    write(4, "cv_d3", "cv_h2", ("b", cut))
    link_from("cv_h1", "cv_d3", ("c", groupby))
    write(6, "cv_d4", "cv_h1", ("e", groupby))
    write(7, "cv_d9", "cv_h1", ("a", groupby), subject=other_id)
    with live_store.transaction() as tx:
        # A link written before links named a head.
        tx.execute(
            "DELETE FROM datasets.version_artifact_head "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, "cv_d4"),
        )
    lister = LiveVersionLister(store=live_store)

    def listed(head: str) -> list[tuple[str, str | None, list[tuple[str, list[str]]]]]:
        return [
            (
                version.content_version,
                version.base_content_version,
                sorted(
                    (json.dumps(link.rendering, sort_keys=True), sorted(link.heads))
                    for link in version.links
                ),
            )
            for version in lister.list_head_versions(subject_id, head_content_version=head)
        ]

    def links(*pairs: tuple[dict[str, object], list[str]]) -> list[tuple[str, list[str]]]:
        return sorted((json.dumps(rendering, sort_keys=True), heads) for rendering, heads in pairs)

    d1 = ("cv_d1", "cv_h1", links((groupby, ["cv_h1", "cv_h2"]), (cut, ["cv_h2"])))
    d3 = ("cv_d3", "cv_h2", links((cut, ["cv_h2"]), (groupby, ["cv_h1"])))
    assert listed("cv_h1") == [("cv_d4", "cv_h1", links((groupby, []))), d3, d1]
    assert listed("cv_h2") == [d3, ("cv_d2", "cv_h2", links((groupby, ["cv_h2"]))), d1]
    assert lister.list_head_versions(subject_id, head_content_version="cv_none") == []
    with live_store.transaction() as tx:
        raw = tx.fetch_all(
            "SELECT head_content_version FROM datasets.version_artifact_head "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, "cv_h1"),
        )
    assert raw == []
    # The rule for links naming no head rests on no link being deleted.
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.version_artifact WHERE subject_id = %s AND content_version = %s",
            (subject_id, "cv_d1"),
        )


def test_version_revocation_fk_rejects_an_unknown_version(live_store):
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, revoked_at) VALUES (%s, %s, now())",
            ("spec:does-not-exist", "cv1"),
        )


def test_a_file_s_move_facts_rows_read_with_its_links(live_store):
    """A version read lists each of its files with every move facts row of it, whichever link
    names the file."""
    suffix = uuid4().hex
    digest = f"sha256:test-live-move-facts-{suffix}"
    subject_id = f"spec_{suffix}"
    rendering = {"format": "parquet", "bundle": False, "layout": "frame"}
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, %s)",
            (digest, 7),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) "
            "VALUES (%s, %s, %s, %s, now())",
            (digest, "working", "bucket", digest),
        )
    store_version(
        live_store,
        V1Version(
            subject_id=subject_id,
            content_version="cv1",
            facts=FrameLineage(input_content_versions=[]),
        ),
    )

    def row(stamp: str, judged: str, facts: object) -> dict[str, object]:
        return facts_row(
            artifact_digest=digest, key=FactsKey(stamp=stamp, judged=judged), facts=facts
        )

    def link(move_facts: dict[str, object] | None, *, key: str = "rk-frame") -> None:
        link_file(
            live_store,
            subject_id=subject_id,
            content_version="cv1",
            artifact=ArtifactRecord(
                artifact_digest=digest,
                rendering={**rendering, "key": key},
                media_type="application/vnd.apache.parquet",
                move_facts=move_facts,
            ),
        )

    first = row("stamp-a", "judged-a", {"rows": 1})
    link(first)
    link(row("stamp-b", "judged-a", {"rows": 2}))
    link(row("stamp-a", "judged-b", {"rows": 3}))
    link(None, key="rk-sibling")

    locations = LiveSnapshotReader(
        store=live_store, facts_stamp=EVERY_FACTS_ROW
    ).read_artifact_locations(subject_id, "cv1")
    state = LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW).read_version_state(
        subject_id, "cv1"
    )

    expected = (
        first,
        row("stamp-a", "judged-b", {"rows": 3}),
        row("stamp-b", "judged-a", {"rows": 2}),
    )
    assert len({location.rendering_key for location in locations}) == 2
    assert [location.move_facts for location in locations] == [expected, expected]
    assert state is not None
    assert [location.move_facts for location in state.locations] == [expected, expected]
    # A reader given the serving stamp loads the rows of that stamp and of the derived stamps
    # built on it, and none of another stamp, one the serving stamp is a prefix of included.
    derived = row("stamp-a+answer", "", {"rows": 4})
    for stored in (derived, row("stamp-ab", "judged-a", {"rows": 5})):
        link(stored)
    serving = LiveSnapshotReader(store=live_store, facts_stamp="stamp-a")
    served = (first, row("stamp-a", "judged-b", {"rows": 3}), derived)
    assert [loc.move_facts for loc in serving.read_artifact_locations(subject_id, "cv1")] == [
        served,
        served,
    ]
    served_state = serving.read_version_state(subject_id, "cv1")
    assert served_state is not None
    assert [location.move_facts for location in served_state.locations] == [served, served]
    # A reader of no move facts, as Presentation's, loads no row.
    unfacted = LiveSnapshotReader(store=live_store, facts_stamp=NO_FACTS)
    assert [loc.move_facts for loc in unfacted.read_artifact_locations(subject_id, "cv1")] == [
        (),
        (),
    ]


def test_the_reference_gate_reader_reads_a_servable_version_with_its_move_facts(live_store):
    """`datasets-maintenance reference-gate` reads each referenced version as
    `read_servable_version` does, as the role `reference_gate_reader` and with its grants alone
    (`0054_reference_gate_reader.sql`): the version, its revocation, its links, each linked
    file's move facts rows, and its v2 version row and withdrawal (1002_v2_versions.sql). For an
    analysis frame it also reads the withdrawals of what the frame was computed from
    (1028_reference_gate_pinned_map.sql)."""
    suffix = uuid4().hex
    digest = f"sha256:test-live-gate-{suffix}"
    subject_id = f"spec_{suffix}"
    computed = (f"ops_{suffix}", f"ocv_{suffix}")
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, %s)",
            (digest, 7),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) "
            "VALUES (%s, %s, %s, %s, now())",
            (digest, "pinned", "bucket", digest),
        )
    facts = facts_row(
        artifact_digest=digest, key=FactsKey(stamp="stamp", judged="judged"), facts={"rows": 1}
    )
    for (subject, version), inputs in (((subject_id, "cv1"), []), (computed, ["cv1"])):
        store_version(
            live_store,
            V1Version(
                subject_id=subject,
                content_version=version,
                facts=FrameLineage(input_content_versions=inputs),
                artifacts=(
                    ArtifactRecord(
                        artifact_digest=digest,
                        rendering={"format": "parquet", "bundle": False, "layout": "frame"},
                        media_type="application/vnd.apache.parquet",
                        move_facts=facts,
                    ),
                ),
            ),
        )
    pool = ConnectionPool(connect=connect_live_as("reference_gate_reader"), size=1)
    try:
        gate = LiveDatasetStore(connections=pool)
        assert LiveSpecReader(store=gate).read_served_spec_ids("spec_" + "0" * 32) is None
        with gate.transaction() as tx:
            role = tx.fetch_one("SELECT current_user AS role", ())
            v2_row = v2_versions.get_version(tx, "cv1")
            withdrawal = v2_versions.get_withdrawal(tx, "cv1")
        dataset, analysis = (
            read_servable_version(
                LiveSnapshotReader(store=gate, facts_stamp=EVERY_FACTS_ROW),
                subject_id=subject,
                content_version=version,
                now=datetime.now(UTC),
            )
            for subject, version in ((subject_id, "cv1"), computed)
        )
    finally:
        pool.close_all()

    assert role is not None and role["role"] == "reference_gate_reader"
    for served in (dataset, analysis):
        assert [location.move_facts for location in served.servable] == [(facts,)]
    # The gate also reads each pair's v2 version row and its withdrawal (1002_v2_versions.sql).
    assert (v2_row, withdrawal) == (None, None)


def _canonical_record(subject_id: str, *, dataset_version: str) -> RecipeRecord:
    """A recipe for `subject_id`@`ocv1` in the canonical form the store keeps, a sum over the
    root `dataset_version`, under the hashes it gives. Two pairs given one `dataset_version`
    share its replay key."""
    dataset = {"spec_id": "spec_" + "a" * 32, "content_version": dataset_version}
    body: dict[str, Any] = {
        "schema_version": 2,
        "execution_identity": "engine-3|grammar-1.0.0|reduction-2",
        "tree": {
            "op_spec": {
                "identity_version": 1,
                "verb": "aggregate",
                "frame_ref": dataset,
                "parameters": {"aggregation": "sum"},
            },
            "inputs": {"frame_ref": {"root": 0}},
        },
        "roots": [
            {
                "schema_version": 1,
                "frame": dataset,
                "dataset": dataset,
                "options": {"format": "parquet", "bundle": False, "layout": "frame"},
                "scope": {},
            }
        ],
        "anchor": None,
    }
    normal, key = recipe_hashes(body)
    return RecipeRecord(
        spec_id=subject_id,
        content_version="ocv1",
        normal_form_hash=normal,
        replay_key=key,
        body={**body, "normal_form_hash": normal, "replay_key": key},
    )


def test_a_superseded_recipe_gives_its_replay_key_to_another_pair(live_store):
    """The replay index holds the key once among recipes not superseded, so a second pair
    takes it once the first is superseded, and the first keeps its recipe."""
    old, new = f"ops_{uuid4().hex}", f"ops_{uuid4().hex}"
    with live_store.transaction() as tx:
        for subject_id in (old, new):
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
                (subject_id, "spec", "ocv1", 1, {"prepared_at": "2026-01-01T00:00:00Z"}),
            )
    recipes = LiveRecipeStore(store=live_store)
    record = functools.partial(_canonical_record, dataset_version=f"cv_{uuid4().hex}")
    replay_key = record(old).replay_key

    def held() -> list[object]:
        with live_store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT subject_id FROM datasets.frame_recipe "
                "WHERE replay_key = %s AND superseded_at IS NULL",
                (replay_key,),
            )
        return [row["subject_id"] for row in rows]

    store_recipe(live_store, record(old).body, spec_id=old, content_version="ocv1")
    assert held() == [old]
    store_recipe(live_store, record(new).body, spec_id=new, content_version="ocv1")

    assert held() == [new]
    assert recipes.read_recipe(spec_id=old, content_version="ocv1") == record(old)


def _recipe_frame(live_store) -> str:
    """A fresh `ops_` pair's version row, which a recipe row needs."""
    subject_id = f"ops_{uuid4().hex}"
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
            (subject_id, "spec", "ocv1", 1, {"prepared_at": "2026-01-01T00:00:00Z"}),
        )
    return subject_id


_SUMMED_WARNING = {"code": "reporters_summed", "severity": "warn", "message": "Summed."}


def test_a_run_warning_row_holds_its_reporter_count_beside_warnings_the_dev_image_reads(
    live_store,
):
    """A run warning row stores the `reporting_organisation_count` of its `reporters_summed`
    warning in a column of its own, so its `warnings` hold only fields the `dev` image's
    `WarningModel` reads and a rollback serves the row. A read gives the warning its count
    back."""
    subject_id = _recipe_frame(live_store)
    recipes = LiveRecipeStore(store=live_store)
    recipe = _canonical_record(subject_id, dataset_version=f"cv_{uuid4().hex}").body
    store_recipe(live_store, recipe, spec_id=subject_id, content_version="ocv1")
    counted = {**_SUMMED_WARNING, "reporting_organisation_count": 3}
    warned = RunWarnings(
        policy_key="c" * 64,
        overlapping_reporters=frozenset({"provenance/North", "provenance/South"}),
        summed_reporters=frozenset({frozenset({"provenance/North", "provenance/South"})}),
        warnings=(counted, {**_SUMMED_WARNING, "code": "other"}),
    )

    store_run_warnings(live_store, warned, spec_id=subject_id, content_version="ocv1")

    with live_store.transaction() as tx:
        (row,) = tx.fetch_all(
            "SELECT warnings FROM datasets.frame_run_warning WHERE subject_id = %s",
            (subject_id,),
        )
    for stored in row["warnings"]:
        DevWarningModel.model_validate(stored)
    assert recipes.read_run_warnings(spec_id=subject_id, content_version="ocv1") == [warned]

    # The dev image's upsert under the same key replaces `warnings` and leaves the count the
    # new image wrote; the warnings it wrote carry no count, so the read attaches none.
    rewritten = [{**_SUMMED_WARNING, "message": "Rewritten."}]
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.frame_run_warning "
            "(subject_id, content_version, policy_key, overlapping_reporters, summed_reporters, "
            "warnings, recorded_at) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, now()) "
            "ON CONFLICT (subject_id, content_version, policy_key) DO UPDATE SET "
            "warnings = EXCLUDED.warnings, "
            "overlapping_reporters = EXCLUDED.overlapping_reporters, "
            "summed_reporters = EXCLUDED.summed_reporters, "
            "recorded_at = EXCLUDED.recorded_at",
            (
                subject_id,
                "ocv1",
                warned.policy_key,
                json.dumps(sorted(warned.overlapping_reporters)),
                json.dumps([sorted(each) for each in warned.summed_reporters]),
                json.dumps(rewritten),
            ),
        )
    reread = recipes.read_run_warnings(spec_id=subject_id, content_version="ocv1")
    assert [run.warnings for run in reread] == [tuple(rewritten)]


def test_subject_head_table_exists_after_migration(live_store):
    # migrations.yml applies every pending migration (including
    # 0009_subject_head.sql) before running this file, mirroring
    # test_version_record_tables_exist_after_migration's own approach.
    with live_store.transaction() as tx:
        head_reg = tx.fetch_one("SELECT to_regclass('datasets.subject_head') AS reg")
    assert head_reg == {"reg": "datasets.subject_head"}


def test_subject_head_fk_rejects_an_unknown_version(live_store):
    with pytest.raises(pg8000.exceptions.Error), live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.subject_head "
            "(subject_id, content_version, confirmed_at, materialised_at, signal) "
            "VALUES (%s, %s, now(), now(), %s)",
            ("spec:does-not-exist", "cv1", {"members": []}),
        )


def test_operation_insert_predating_submitted_at_still_succeeds(live_store):
    """An insert without `submitted_at` receives the database's `now()` default.

    An older worker image can run this insert during a rollout or rollback.
    """
    run_id = uuid4().hex
    op_id = f"op_test-live-legacy-insert-{run_id}"
    synthetic_created_at = datetime(2026, 1, 1, tzinfo=UTC)

    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.operation "
            "(id, request_identity, options, coverage_stamp, state, estimate_rows, "
            "estimate_requests, rows_written, attempt_count, created_at, updated_at) "
            "VALUES (%s, %s, %s, %s, 'pending', %s, %s, 0, 0, %s, %s) "
            "ON CONFLICT (id) DO NOTHING",
            (
                op_id,
                {"input": {"spec_id": f"spec-test-live-legacy-insert-{run_id}"}},
                {"format": "csv"},
                f"cov-test-live-legacy-insert-{run_id}",
                1,
                1,
                synthetic_created_at,
                synthetic_created_at,
            ),
        )

    with live_store.transaction() as tx:
        row = tx.fetch_one("SELECT submitted_at FROM datasets.operation WHERE id = %s", (op_id,))
    assert row is not None
    # DEFAULT now() stamps the real insert time, not the synthetic
    # created_at this test wrote, and not NULL (which SET NOT NULL would
    # have refused outright).
    assert row["submitted_at"] is not None
    assert row["submitted_at"] > synthetic_created_at


class _HoldingTransaction:
    """Forwards to a real transaction, noting whether any statement matched
    `_HoldBeforeCommitStore.hold_when`."""

    def __init__(self, inner, *, hold_when) -> None:
        self._inner = inner
        self._hold_when = hold_when
        self.matched = False

    def _note(self, sql: str) -> None:
        if self._hold_when(sql):
            self.matched = True

    def execute(self, sql: str, params=()) -> None:
        self._note(sql)
        self._inner.execute(sql, params)

    def fetch_one(self, sql: str, params=()):
        self._note(sql)
        return self._inner.fetch_one(sql, params)

    def fetch_all(self, sql: str, params=()):
        self._note(sql)
        return self._inner.fetch_all(sql, params)


class _HoldBeforeCommitStore:
    """Holds matching real transactions before commit so a second connection waits on their row locks."""

    def __init__(self, inner, *, hold_when=lambda sql: sql.startswith("UPDATE")) -> None:
        self._inner = inner
        self.bounds = inner.bounds
        self._hold_when = hold_when
        self.held = threading.Event()
        self.release = threading.Event()

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        with self._inner.transaction() as tx:
            holding = _HoldingTransaction(tx, hold_when=self._hold_when)
            yield holding
            if holding.matched:
                self.held.set()
                if not self.release.wait(timeout=10):
                    raise TimeoutError("test never released the held transaction")


class _Call:
    """Runs a callable on a thread and re-raises its exception after join."""

    def __init__(self, fn) -> None:
        self.result: object = None
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(fn,))
        self._thread.start()

    def _run(self, fn) -> None:
        try:
            self.result = fn()
        # surfaced on the main thread by join()
        except BaseException as exc:
            self.error = exc

    def done(self) -> bool:
        return not self._thread.is_alive()

    def join(self):
        self._thread.join(timeout=10)
        assert not self._thread.is_alive(), "call never finished"
        if self.error is not None:
            raise self.error
        return self.result


def _v1_operation(store, run_id: str, label: str, *, at: datetime) -> str:
    """Write the pending row v1 wrote for an operation submitted at `at`, which has no `kind`."""
    operation_id = f"op_test_live_{run_id}_{label}"
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.operation (id, request_identity, options, coverage_stamp, "
            "state, estimate_rows, estimate_requests, created_at, updated_at, submitted_at) "
            "VALUES (%s, '{}', '{}', 'cov', 'pending', 1, 1, %s, %s, %s)",
            (operation_id, at, at, at),
        )
    return operation_id


def _v1_claim(
    store,
    operation_id: str,
    *,
    at: datetime,
    lease_seconds: int = 30,
    final_delivery: bool = False,
) -> int:
    """Take the row for its next attempt at `at` as v1's worker did, and return the attempt."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "UPDATE datasets.operation SET state = 'running', claimed_at = %s, updated_at = %s, "
            "lease_seconds = %s, final_delivery = %s, attempt_count = attempt_count + 1 "
            "WHERE id = %s RETURNING attempt_count",
            (at, at, lease_seconds, final_delivery, operation_id),
        )
    assert row is not None
    return cast(int, row["attempt_count"])


def _operation_state(store, operation_id: str) -> str | None:
    with store.transaction() as tx:
        row = tx.fetch_one("SELECT state FROM datasets.operation WHERE id = %s", (operation_id,))
    return None if row is None else cast(str, row["state"])


def _fail_abandoned(store, *, at: datetime) -> None:
    fail_abandoned_operations(
        store=store, deadline=_OPERATION_DEADLINE, kinds=JOB_KINDS, now=lambda: at
    )


@pytest.mark.parametrize("clock", ["injected", "database"])
def test_operation_ageing_fails_abandoned_rows_and_deletes_terminal_ones(live_store, clock: str):
    """The ageing statements read the store's clock in SQL on PostgreSQL: a pending row past
    the deadline fails, and a failed row older than the window is deleted."""
    run_id = uuid4().hex
    t0 = datetime.now(UTC) - timedelta(days=3)
    operation_id = _v1_operation(live_store, run_id, "ageing", at=t0)
    later = t0 + timedelta(days=2)
    if clock == "injected":
        failed = fail_abandoned_operations(
            store=live_store, deadline=timedelta(days=1), kinds=JOB_KINDS, now=lambda: later
        )
        deleted = delete_terminal_operations(
            store=live_store, older_than=timedelta(hours=1), now=lambda: later + timedelta(hours=2)
        )
    else:
        failed = fail_abandoned_operations(
            store=live_store, deadline=timedelta(days=1), kinds=JOB_KINDS
        )
        deleted = delete_terminal_operations(store=live_store, older_than=timedelta(0))

    assert failed >= 1 and deleted >= 1
    assert _operation_state(live_store, operation_id) is None


def test_delete_terminal_keeps_a_failed_file_job_while_its_version_row_exists(live_store):
    """A failed xlsx or bundle job is the only record of the file's refusal, so the delete
    leaves it while `datasets.v2_version` holds its version, and removes it after."""
    run_id = uuid4().hex
    live_cv, gone_cv = f"cv_{run_id}", f"cv_{uuid4().hex}"
    dataset = f"spec_{run_id}"
    rows = [
        (f"job_{run_id}_kept_xlsx", "failed", "xlsx", f"{live_cv}:xlsx"),
        (f"job_{run_id}_kept_bundle", "failed", "bundle", f"{live_cv}:bundle"),
        (f"job_{run_id}_gone_xlsx", "failed", "xlsx", f"{gone_cv}:xlsx"),
        (f"job_{run_id}_build", "failed", "build", f"{live_cv}:build"),
    ]
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec2', %s, '')",
            (dataset, b"{}"),
        )
        tx.execute(
            "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, 'spec2')",
            (dataset,),
        )
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files) "
            "VALUES (%s, %s, now(), now(), 'rel', now(), %s, '{}')",
            (live_cv, dataset, facts_of()),
        )
        for id, state, kind, fingerprint in rows:
            tx.execute(
                "INSERT INTO datasets.operation (id, request_identity, options, coverage_stamp, "
                "state, estimate_rows, estimate_requests, created_at, updated_at, submitted_at, "
                "kind, dataset, fingerprint) "
                "VALUES (%s, '{}', '{}', 'cov', %s, 1, 1, now() - interval '9 days', "
                "now() - interval '9 days', now() - interval '9 days', %s, %s, %s)",
                (id, state, kind, dataset, fingerprint),
            )

    deleted = delete_terminal_operations(store=live_store, older_than=timedelta(days=1))

    with live_store.transaction() as tx:
        left = {
            r["id"]
            for r in tx.fetch_all(
                "SELECT id FROM datasets.operation WHERE dataset = %s", (dataset,)
            )
        }
    assert deleted >= 2
    assert left == {f"job_{run_id}_kept_xlsx", f"job_{run_id}_kept_bundle"}


@pytest.mark.parametrize("final_delivery", [True, False], ids=["final", "delivery-due"])
def test_a_v1_run_past_its_lease_is_failed_once_no_delivery_is_due(
    live_store, final_delivery: bool
):
    """The ageing leaves a running row inside `claimed_at + lease_seconds`, the interval
    arithmetic `make_interval` does in Postgres. Past the lease it fails the row at once when no
    later delivery is due, else at the operation deadline."""
    run_id = uuid4().hex
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    operation_id = _v1_operation(live_store, run_id, "backlog", at=t0)
    _v1_claim(live_store, operation_id, at=t0, lease_seconds=60, final_delivery=final_delivery)

    _fail_abandoned(live_store, at=t0 + timedelta(seconds=60))
    assert _operation_state(live_store, operation_id) == "running"
    _fail_abandoned(live_store, at=t0 + timedelta(seconds=61))
    if final_delivery:
        assert _operation_state(live_store, operation_id) == "failed"
        return
    assert _operation_state(live_store, operation_id) == "running"
    at_deadline = t0 + _OPERATION_DEADLINE
    _fail_abandoned(live_store, at=at_deadline)
    assert _operation_state(live_store, operation_id) == "running"
    _fail_abandoned(live_store, at=at_deadline + timedelta(seconds=1))
    assert _operation_state(live_store, operation_id) == "failed"


def test_artifact_reference_write_once_per_principal_and_the_pk_matches_decision_8(live_store):
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
            ("sha256:test-live-reference", 5),
        )
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            ("spec:test-live-reference", "spec", "cv1", 1, {}),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_reference "
            "(principal, artifact_digest, subject_id, content_version, reference_kind, "
            "created_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (principal, artifact_digest, subject_id, content_version, "
            "reference_kind) DO NOTHING",
            ("first-party", "sha256:test-live-reference", "spec:test-live-reference", "cv1", "pin"),
        )
    with live_store.transaction() as tx:
        # Repeating the same pin key leaves one row.
        tx.execute(
            "INSERT INTO datasets.artifact_reference "
            "(principal, artifact_digest, subject_id, content_version, reference_kind, "
            "created_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (principal, artifact_digest, subject_id, content_version, "
            "reference_kind) DO NOTHING",
            ("first-party", "sha256:test-live-reference", "spec:test-live-reference", "cv1", "pin"),
        )
    with live_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT removed_at FROM datasets.artifact_reference WHERE principal = %s "
            "AND artifact_digest = %s AND subject_id = %s AND content_version = %s "
            "AND reference_kind = %s",
            ("first-party", "sha256:test-live-reference", "spec:test-live-reference", "cv1", "pin"),
        )
    assert len(rows) == 1
    assert rows[0]["removed_at"] is None


# The body of a seeded version nothing reads back. It holds a lineage, so the row stores facts.
_LINEAGE_BODY = {"input_content_versions": ["cv_input"]}


def _seed_reference_fk_targets(live_store, *, digest: str, subject_id: str) -> None:
    """Seed the rows a reference names, and the link the guarded writer requires."""
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
            (digest, 5),
        )
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, now()) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            (subject_id, "spec", "cv1", 1, _LINEAGE_BODY),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact "
            "(subject_id, content_version, artifact_digest, rendering_key, rendering, "
            "media_type) VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (subject_id, content_version, rendering_key) DO NOTHING",
            (subject_id, "cv1", digest, f"rk-{digest}", {"format": "csv"}, "text/csv"),
        )


def test_artifact_reference_upsert_inserts_a_fresh_pin(live_store):
    # Postgres parses the full upsert on insert, so this exercises SQLSTATE 42702.
    # The unseeded revocation table also checks that the writer inserts an active version.
    digest = "sha256:test-live-reference-upsert-fresh"
    subject_id = "spec:test-live-reference-upsert-fresh"
    _seed_reference_fk_targets(live_store, digest=digest, subject_id=subject_id)
    now = datetime(2026, 1, 1, tzinfo=UTC)

    writer = LiveArtifactReferenceWriter(store=live_store)
    write = writer.claim_reference_unless_revoked
    returned = write(
        principal="first-party",
        artifact_digest=digest,
        subject_id=subject_id,
        content_version="cv1",
        reference_kind=PIN_REFERENCE_KIND,
        now=now,
    )

    assert returned.created_at == now
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT created_at, removed_at FROM datasets.artifact_reference "
            "WHERE principal = %s AND artifact_digest = %s AND subject_id = %s "
            "AND content_version = %s AND reference_kind = %s",
            ("first-party", digest, subject_id, "cv1", PIN_REFERENCE_KIND),
        )
    assert row is not None
    assert row["created_at"] == now
    assert row["removed_at"] is None


def test_artifact_reference_upsert_repeat_pin_of_a_live_row_keeps_the_original_created_at(
    live_store,
):
    digest = "sha256:test-live-reference-upsert-repeat"
    subject_id = "spec:test-live-reference-upsert-repeat"
    _seed_reference_fk_targets(live_store, digest=digest, subject_id=subject_id)
    first_pin = datetime(2026, 1, 1, tzinfo=UTC)
    later = datetime(2026, 2, 1, tzinfo=UTC)

    writer = LiveArtifactReferenceWriter(store=live_store)
    write = writer.claim_reference_unless_revoked
    kwargs = {
        "principal": "first-party",
        "artifact_digest": digest,
        "subject_id": subject_id,
        "content_version": "cv1",
        "reference_kind": PIN_REFERENCE_KIND,
    }
    first = write(now=first_pin, **kwargs)
    second = write(now=later, **kwargs)

    assert first.created_at == second.created_at == first_pin
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT created_at, removed_at FROM datasets.artifact_reference "
            "WHERE principal = %s AND artifact_digest = %s AND subject_id = %s "
            "AND content_version = %s AND reference_kind = %s",
            ("first-party", digest, subject_id, "cv1", PIN_REFERENCE_KIND),
        )
    assert row is not None
    assert row["created_at"] == first_pin  # never bumped by the repeat pin
    assert row["removed_at"] is None


@pytest.mark.parametrize("together", [False, True], ids=["allowance", "budget-and-allowance"])
def test_concurrent_allowance_spends_stop_at_the_limit(live_store, together: bool):
    """Spends racing on one caller's day pass the limit by none, under Postgres row locking. A
    pin's budget and allowance spent together stop at the tighter limit, and a refused pin
    spends neither."""
    caller = Caller(kind="address", key="ip:" + uuid4().hex)
    budget = Spend(f"test-budget-{uuid4().hex}", AllowanceKind.open_pin_budget)
    ledger = LiveAllowanceLedger(
        store=live_store, limits={AllowanceKind.pin: 3, AllowanceKind.open_pin_budget: 3}
    )
    now = datetime.now(UTC)
    outcomes: list[str] = []

    def spend() -> None:
        try:
            if together:
                ledger.spend_units(
                    [budget, Spend(caller.key, AllowanceKind.pin)], clock=lambda: now
                )
            else:
                ledger.spend(caller, AllowanceKind.pin, now)
            outcomes.append("spent")
        except AllowanceExhausted:
            outcomes.append("refused")

    threads = [threading.Thread(target=spend) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert sorted(outcomes) == ["refused"] * 3 + ["spent"] * 3
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT day, count FROM datasets.caller_allowance WHERE caller_key = %s",
            (caller.key,),
        )
    assert row == {"day": now.date(), "count": 3}
    if together:
        with live_store.transaction() as tx:
            spent = tx.fetch_one(
                "SELECT count FROM datasets.caller_allowance WHERE caller_key = %s",
                (budget.key,),
            )
        assert spent == {"count": 3}


def test_a_share_unit_refund_takes_one_back_and_deletes_a_day_left_at_zero(live_store):
    caller = Caller(kind="address", key="ip:" + uuid4().hex)
    ledger = LiveAllowanceLedger(store=live_store, limits={AllowanceKind.share: 2})
    now = datetime.now(UTC)

    def held() -> object:
        with live_store.transaction() as tx:
            return tx.fetch_one(
                "SELECT count FROM datasets.caller_allowance WHERE caller_key = %s AND kind = %s",
                (caller.key, AllowanceKind.share.value),
            )

    ledger.spend(caller, AllowanceKind.share, now)
    ledger.spend(caller, AllowanceKind.share, now)
    ledger.refund(caller, AllowanceKind.share, now)
    after_one = held()
    ledger.refund(caller, AllowanceKind.share, now)
    ledger.refund(caller, AllowanceKind.share, now)

    assert after_one == {"count": 1}
    assert held() is None


_CHARGED_AT = datetime(2026, 6, 1, 12, 0, 0, 123456, tzinfo=UTC)


def test_a_unit_an_unfinished_keep_charged_reads_as_held_until_it_is_kept_under_real_postgres(
    live_store, monkeypatch
):
    # A limit reads unfinished keeps.
    ledger = LiveAllowanceLedger(store=live_store, limits={AllowanceKind.pin: 1})
    spend = Spend(f"ip:{uuid4().hex}", AllowanceKind.pin)
    dataset, version = f"spec_{uuid4().hex}", f"cv_{uuid4().hex}"
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec2', %s, '')",
            (dataset, b"{}"),
        )
        tx.execute(
            "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, 'spec2')",
            (dataset,),
        )
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files) "
            "VALUES (%s, %s, now(), now(), 'rel', now(), %s, '{}')",
            (version, dataset, facts_of()),
        )
        charged_at = ledger.spend_units_in(tx, [spend], clock=lambda: _CHARGED_AT)
        tx.execute(
            "INSERT INTO datasets.hold (version_id, holder_kind, holder_id, charge, charged_at) "
            "VALUES (%s, 'pin', 'someone', %s, %s)",
            (version, {spend.kind.value: spend.key}, charged_at),
        )
    caller = Caller(kind="address", key=spend.key)

    with pytest.raises(AllowanceExhausted) as unkept:
        ledger.spend(caller, spend.kind, _CHARGED_AT + timedelta(minutes=2))
    with live_store.transaction() as tx:
        tx.execute("UPDATE datasets.v2_version SET kept_at = now() WHERE id = %s", (version,))
    with pytest.raises(AllowanceExhausted) as kept:
        ledger.spend(caller, spend.kind, _CHARGED_AT + timedelta(minutes=2))

    assert (unkept.value.held_for, kept.value.held_for) == (UNFINISHED_KEEP_RETRY_SECONDS, None)


def test_a_refund_racing_a_spend_takes_its_unit_back(live_store):
    """A refund that reads the day's last unit while a spend holds the row uncommitted waits for
    the spend, then takes one from the count the spend leaves."""
    caller = Caller(kind="address", key="ip:" + uuid4().hex)
    limits = {AllowanceKind.share: 5}
    now = datetime.now(UTC)
    LiveAllowanceLedger(store=live_store, limits=limits).spend(caller, AllowanceKind.share, now)
    spend_pool = _pool(size=1)
    refund_pool = _pool(size=1)
    try:
        holder = _HoldBeforeCommitStore(
            LiveDatasetStore(connections=spend_pool),
            hold_when=lambda sql: sql.startswith("INSERT INTO datasets.caller_allowance"),
        )
        spender = LiveAllowanceLedger(store=holder, limits=limits)
        refunder = LiveAllowanceLedger(
            store=LiveDatasetStore(connections=refund_pool), limits=limits
        )

        spend = _Call(lambda: spender.spend(caller, AllowanceKind.share, now))
        assert holder.held.wait(timeout=5), "the spend never reached its commit"
        refund = _Call(lambda: refunder.refund(caller, AllowanceKind.share, now))
        deadline = time.monotonic() + 5
        while not _waits_on_a_lock(live_store, table="datasets.caller_allowance"):
            assert time.monotonic() < deadline, "the refund never waited on the spend's row"
            time.sleep(0.02)
        holder.release.set()
        spend.join()
        refund.join()
    finally:
        spend_pool.close_all()
        refund_pool.close_all()

    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT count FROM datasets.caller_allowance WHERE caller_key = %s AND kind = %s",
            (caller.key, AllowanceKind.share.value),
        )
    assert row == {"count": 1}


def _waits_on_a_lock(store, *, table: str) -> bool:
    """Whether another session waits on a lock in a statement naming `table`."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT count(*) AS n FROM pg_stat_activity "
            "WHERE datname = current_database() "
            "AND wait_event_type = 'Lock' AND strpos(query, %s) > 0 "
            "AND pid <> pg_backend_pid()",
            (table,),
        )
    return row is not None and row["n"] > 0


def test_artifact_reference_upsert_reactivates_a_soft_deleted_row(live_store):
    digest = "sha256:test-live-reference-upsert-reactivate"
    subject_id = "spec:test-live-reference-upsert-reactivate"
    _seed_reference_fk_targets(live_store, digest=digest, subject_id=subject_id)
    first_pin = datetime(2026, 1, 1, tzinfo=UTC)
    removed_at = datetime(2026, 2, 1, tzinfo=UTC)
    reactivated_at = datetime(2026, 3, 1, tzinfo=UTC)

    writer = LiveArtifactReferenceWriter(store=live_store)
    writer.claim_reference_unless_revoked(
        principal="first-party",
        artifact_digest=digest,
        subject_id=subject_id,
        content_version="cv1",
        reference_kind=PIN_REFERENCE_KIND,
        now=first_pin,
    )
    # Soft-delete directly because this test covers the store write path.
    with live_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_reference SET removed_at = %s "
            "WHERE principal = %s AND artifact_digest = %s AND subject_id = %s "
            "AND content_version = %s AND reference_kind = %s",
            (removed_at, "first-party", digest, subject_id, "cv1", PIN_REFERENCE_KIND),
        )

    returned = writer.claim_reference_unless_revoked(
        principal="first-party",
        artifact_digest=digest,
        subject_id=subject_id,
        content_version="cv1",
        reference_kind=PIN_REFERENCE_KIND,
        now=reactivated_at,
    )

    assert returned.created_at == reactivated_at
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT created_at, removed_at FROM datasets.artifact_reference "
            "WHERE principal = %s AND artifact_digest = %s AND subject_id = %s "
            "AND content_version = %s AND reference_kind = %s",
            ("first-party", digest, subject_id, "cv1", PIN_REFERENCE_KIND),
        )
    assert row is not None
    assert row["created_at"] == reactivated_at  # a repin is a genuinely new reference
    assert row["removed_at"] is None


@pytest.mark.parametrize(
    ("revoked_version", "revoked_under_other"),
    [("cv1", False), ("cv_base", False), ("cv1", True), ("cv_base", True)],
    ids=["own", "base", "own-under-other-id", "base-under-other-id"],
)
def test_claim_reference_refuses_a_revoked_version_or_base(
    live_store, revoked_version, revoked_under_other
):
    """A revocation of the version or its base version, under the subject id or another id
    the write names (`revoked_under`), refuses the write."""
    case = f"{revoked_version}-{revoked_under_other}-{uuid4().hex}"
    digest = f"sha256:test-live-reference-unless-revoked-{case}"
    subject_id = f"spec:test-live-reference-unless-revoked-{case}"
    other_id = f"spec:test-live-reference-unless-revoked-other-{case}"
    _seed_reference_fk_targets(live_store, digest=digest, subject_id=subject_id)
    with live_store.transaction() as tx:
        for recorded_under, content_version in (
            (subject_id, "cv_base"),
            (other_id, "cv1"),
            (other_id, "cv_base"),
        ):
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
                (recorded_under, "spec", content_version, 1, _LINEAGE_BODY),
            )
        tx.execute(
            "UPDATE datasets.version_record SET base_content_version = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ("cv_base", subject_id, "cv1"),
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, now())",
            (other_id if revoked_under_other else subject_id, revoked_version, "takedown"),
        )

    with pytest.raises(SnapshotRevoked, match="takedown"):
        LiveArtifactReferenceWriter(store=live_store).claim_reference_unless_revoked(
            principal="first-party",
            artifact_digest=digest,
            subject_id=subject_id,
            content_version="cv1",
            reference_kind=PIN_REFERENCE_KIND,
            now=datetime(2026, 1, 1, tzinfo=UTC),
            revoked_under=[other_id],
        )

    with live_store.transaction() as tx:
        references = tx.fetch_all(
            "SELECT 1 FROM datasets.artifact_reference WHERE subject_id = %s", (subject_id,)
        )
    assert references == []


def test_0002_spec_registry_migration_creates_tables_and_constraints():
    # The schema-qualified PostgreSQL DDL uses types and foreign keys that SQLite cannot exercise.
    runtime_user = urlsplit(_DSN).username

    apply_pending(
        connect=connect_live,
        migrations_dir=MIGRATIONS_DIR,
        substitutions={"RUNTIME_DB_USER": runtime_user},
    )

    pool = _pool()
    try:
        store = LiveDatasetStore(connections=pool)

        expected_tables = {"spec_registry", "spec_definition", "identity_quarantine"}
        # 0021_drop_collections.sql drops the two collection tables 0002 creates.
        dropped_tables = {"collection_registry", "collection_member"}
        with store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'datasets' AND table_name = ANY(%s)",
                (list(expected_tables | dropped_tables),),
            )
        assert {row["table_name"] for row in rows} == expected_tables

        with store.transaction() as tx:
            check_row = tx.fetch_one(
                "SELECT pg_get_constraintdef(oid) AS def FROM pg_constraint "
                "WHERE conrelid = 'datasets.identity_quarantine'::regclass AND contype = 'c'"
            )
        assert check_row is not None
        assert "id_kind" in check_row["def"]

        with store.transaction() as tx:
            fk_rows = tx.fetch_all(
                "SELECT conrelid::regclass::text AS table_name "
                "FROM pg_constraint "
                "WHERE contype = 'f' "
                "AND conrelid = 'datasets.spec_definition'::regclass"
            )
        assert {row["table_name"] for row in fk_rows} == {"datasets.spec_definition"}
    finally:
        pool.close_all()


@contextmanager
def _scratch_database():
    """A database of its own, dropped on exit, for a migration test that must start from a
    schema older than the shared database's. Yields its connect callable. Creating it and its
    roles holds the cluster lock, since roles are shared by every worker's scratch database."""
    name = f"dataset_store_scratch_{uuid4().hex[:12]}"
    with cluster_lock() as admin:
        admin.run(f"CREATE DATABASE {name}")
        for role in ("dataset-store-scratch-runtime", "dataset-store-scratch-worker"):
            admin.run(
                f'DO $$ BEGIN CREATE ROLE "{role}" NOLOGIN; '
                "EXCEPTION WHEN duplicate_object THEN NULL; END $$"
            )
    try:
        yield connect_to(name)
    finally:
        with cluster_lock() as admin:
            admin.run(f"DROP DATABASE {name} WITH (FORCE)")


def test_0024_leaves_an_in_flight_old_worker_run_to_its_heartbeat():
    """A run the image before 0024 claimed keeps renewing `updated_at` after the migration. The
    ageing leaves it while that heartbeat is fresh, and fails it once `updated_at` is
    `LEASE_SECONDS` old."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    substitutions = {
        "RUNTIME_DB_USER": "dataset-store-scratch-runtime",
        "WORKER_DB_USER": "dataset-store-scratch-worker",
    }
    with _scratch_database() as scratch_connect:
        with tempfile.TemporaryDirectory() as before_0024:
            copied = 0
            for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
                if path.name < "0024":
                    shutil.copy(path, before_0024)
                    copied += 1
            assert copied == 22
            apply_pending(
                connect=scratch_connect,
                migrations_dir=Path(before_0024),
                substitutions=substitutions,
            )
        pool = ConnectionPool(connect=scratch_connect, size=2)
        try:
            store = LiveDatasetStore(connections=pool)
            with store.transaction() as tx:
                tx.execute(
                    "INSERT INTO datasets.operation (id, request_identity, options, "
                    "coverage_stamp, state, estimate_rows, estimate_requests, attempt_count, "
                    "lease_until, created_at, updated_at, submitted_at, dispatch_count, "
                    "dispatch_confirmed, dispatched_at) VALUES "
                    "(%s, %s, %s, 's', 'running', 1, 1, 1, %s, %s, %s, %s, 1, 1, %s)",
                    ("op_in_flight", {}, {}, t0 + timedelta(seconds=60), t0, t0, t0, t0),
                )
            assert "0024_operation_attempt_fencing.sql" in apply_pending(
                connect=scratch_connect, substitutions=substitutions
            )
            # One heartbeat of the old worker, which renews `lease_until` and `updated_at`.
            heartbeat = t0 + timedelta(seconds=20)
            with store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.operation SET lease_until = %s, updated_at = %s "
                    "WHERE id = 'op_in_flight'",
                    (heartbeat + timedelta(seconds=60), heartbeat),
                )
            _fail_abandoned(store, at=heartbeat + timedelta(seconds=120))
            assert _operation_state(store, "op_in_flight") == "running"

            _fail_abandoned(store, at=heartbeat + timedelta(seconds=LEASE_SECONDS + 1))
            assert _operation_state(store, "op_in_flight") == "failed"
        finally:
            pool.close_all()


def _manifest_of(body: dict[str, object]):
    """The manifest a migrated body's facts assemble once 0031 backfills them."""
    from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
    from dfo_apis.stores.dataset_records.snapshot import StoredVersion
    from tests.apis.datasets._version_facts import facts_from_body

    return stored_manifest(
        StoredVersion(
            subject_id="spec_migrated",
            subject_kind="spec",
            content_version=cast(str, body["content_version"]),
            schema_version=1,
            facts=facts_from_body(body),
        )
    )


def _rerun_migration(live_store, version: str) -> list[str]:
    """Drops `version`'s bookkeeping row and applies pending migrations, which reruns only it."""
    with live_store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.dataset_store_schema_migrations WHERE version = %s",
            (version,),
        )
    return apply_pending(
        connect=connect_live,
        migrations_dir=MIGRATIONS_DIR,
        substitutions={},
    )


_CONVERSION_FALLBACK = {"count": 3, "examples": [["KEN", "2019"]], "truncated": False}
_CONVERSION_PROJECTED = {"count": 0, "examples": [], "truncated": False}

# Stored `trace.conversion` values and what each migration leaves in their place. An object
# loses `native_facets` and gains `members`, sorted by `stat_var` under COLLATE "C"
# (code-point order, so upper case and `_` sort before lower case); every other key is kept,
# present or absent. A list, a JSON null and a trace with no conversion are left alone.
_STORED_CONVERSIONS: dict[str, tuple[object, object]] = {
    "legacy": (LEGACY_CONVERSION, MIGRATED_CONVERSION),
    "deflated": (LEGACY_DEFLATED_CONVERSION, MIGRATED_DEFLATED_CONVERSION),
    "code-point-order": (
        {
            "recipe": "ConversionRecipeDAC",
            "rate_table_version": "r1",
            "deflator_table_version": "d1",
            "native_facets": {
                "oda_b": "CurrencyGBP",
                "Oda_c": "CurrencyEUR",
                "ODA_a": "CurrencyUSD",
                "oda_A": "CurrencyJPY",
            },
            "fallback": _CONVERSION_FALLBACK,
            "projected": _CONVERSION_PROJECTED,
        },
        [
            {
                "recipe": "ConversionRecipeDAC",
                "rate_table_version": "r1",
                "deflator_table_version": "d1",
                "members": [
                    {"stat_var": "ODA_a", "native_unit": "CurrencyUSD"},
                    {"stat_var": "Oda_c", "native_unit": "CurrencyEUR"},
                    {"stat_var": "oda_A", "native_unit": "CurrencyJPY"},
                    {"stat_var": "oda_b", "native_unit": "CurrencyGBP"},
                ],
                "fallback": _CONVERSION_FALLBACK,
                "projected": _CONVERSION_PROJECTED,
            }
        ],
    ),
    "no-fallback-or-projected": (
        {
            "recipe": "ConversionRecipeDAC",
            "rate_table_version": "r1",
            "native_facets": {"b": "CurrencyEUR", "a": "CurrencyUSD"},
        },
        [
            {
                "recipe": "ConversionRecipeDAC",
                "rate_table_version": "r1",
                "members": [
                    {"stat_var": "a", "native_unit": "CurrencyUSD"},
                    {"stat_var": "b", "native_unit": "CurrencyEUR"},
                ],
            }
        ],
    ),
    "no-native-facets": (
        {"recipe": "ConversionRecipeDAC", "rate_table_version": "r1"},
        [{"recipe": "ConversionRecipeDAC", "rate_table_version": "r1", "members": []}],
    ),
    "list": (MIGRATED_CONVERSION, MIGRATED_CONVERSION),
    "null": (None, None),
}


def _conversion_body(spec_id: str, trace: dict[str, object] | None) -> dict[str, object]:
    body: dict[str, object] = {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": {}},
        "content_version": "cv1",
        "prepared_at": "2026-01-01T00:00:00Z",
        "coverage": {"rows": 1, "dimensions": []},
        "citation": {"text": "", "sources": []},
        "warnings": [],
    }
    if trace is not None:
        body["trace"] = trace
    return body


@pytest.mark.parametrize(
    "migration",
    ["0017_trace_conversion_entries.sql", "0020_trace_conversion_entries_after_deploy.sql"],
)
def test_trace_conversion_migrations_rewrite_object_shapes_into_one_entry_lists(
    live_store, migration
):
    """Object-shaped `trace.conversion` bodies become one-entry lists with sorted `members`
    and decode as manifests; every other key in the body and trace is kept, a list, null or
    absent conversion and a body with no trace are left alone, and a rerun changes nothing."""

    suffix = uuid4().hex
    trace: dict[str, object] = {
        "graph_revision": "rev",
        "source_revisions": [],
        "facets": [{"axis": "unit"}],
    }
    seeded: dict[str, dict[str, object]] = {}
    expected: dict[str, dict[str, object]] = {}
    for case, (stored, migrated) in _STORED_CONVERSIONS.items():
        spec_id = f"spec_conv_{case}_{suffix}"
        seeded[spec_id] = _conversion_body(spec_id, {**trace, "conversion": stored})
        expected[spec_id] = _conversion_body(spec_id, {**trace, "conversion": migrated})
    for case, case_trace in (("no-conversion", trace), ("no-trace", None)):
        spec_id = f"spec_conv_{case}_{suffix}"
        seeded[spec_id] = expected[spec_id] = _conversion_body(spec_id, case_trace)

    def _bodies() -> dict[str, object]:
        with live_store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT subject_id, immutable_body FROM datasets.version_record "
                "WHERE subject_id = ANY(%s)",
                (list(seeded),),
            )
        return {cast(str, row["subject_id"]): row["immutable_body"] for row in rows}

    with live_store.transaction() as tx:
        for subject_id, body in seeded.items():
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, 'spec', 'cv1', 1, %s, now())",
                (subject_id, body),
            )
    try:
        assert _rerun_migration(live_store, migration) == [migration]
        assert _bodies() == expected

        assert _rerun_migration(live_store, migration) == [migration]
        bodies = _bodies()
        assert bodies == expected

        for body in bodies.values():
            body = cast(dict[str, object], body)
            if "trace" not in body:
                continue
            assert _manifest_of(body).trace == body["trace"]
    finally:
        with live_store.transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.version_record WHERE subject_id = ANY(%s)", (list(seeded),)
            )


_BACKFILL_MIGRATION = "0018_backfill_prepared_at.sql"


def _old_manifest_body(*, spec_id: str, content_version: str) -> dict[str, object]:
    """A definition body as stored before `prepared_at` and the citation's licence and
    documentation fields existed."""
    return {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": {}},
        "content_version": content_version,
        "coverage": {"rows": 2, "dimensions": []},
        "citation": {
            "text": "OECD DAC2a",
            "sources": [
                {
                    "ref": "OECD_DAC2A",
                    "label": "OECD DAC2a",
                    "processing_level": None,
                    "license": "Creative Commons Attribution License",
                    "url": None,
                    "source": None,
                    "data_commons": None,
                }
            ],
        },
        "trace": {"graph_revision": "rev"},
        "warnings": [],
    }


def test_0018_backfills_prepared_at_and_keeps_every_link(live_store):
    """Old bodies gain `prepared_at` from `recorded_at`, a collapsed record its base's, and
    collection members their own record's `prepared_at` and cited refs, a first member with no
    record the collection trace's provenance facet; a definition body decodes with the current models,
    every artifact link stays, `ops_` subjects are untouched, and a rerun changes nothing."""
    from dfo_apis.datasets.versions.storage.version_store import rendering_key

    suffix = uuid4().hex
    definition = f"spec_backfill_def_{suffix}"
    member_a = f"spec_backfill_a_{suffix}"
    member_b = f"spec_backfill_b_{suffix}"
    collection = f"col_backfill_{suffix}"
    first_unrecorded = f"col_backfill_first_{suffix}"
    derived = f"ops_backfill_{suffix}"
    subjects = [definition, member_a, collection, first_unrecorded, derived]
    first_mint = datetime(2026, 9, 1, 8, 30, 15, 987654, tzinfo=UTC)
    recorded = {
        member_a: first_mint,
        definition: first_mint + timedelta(days=1),
        collection: first_mint + timedelta(days=2),
        first_unrecorded: first_mint + timedelta(days=2),
        derived: first_mint + timedelta(days=3),
    }
    # A head-hit groupby on the definition, recorded days after its base.
    collapsed_recorded = first_mint + timedelta(days=5)
    provenance_facets = [
        {"axis": "stat_var", "ref": "dcid:x"},
        {"axis": "provenance", "ref": "OECD_DAC2A"},
    ]

    def _collection_body(collection_id: str, members: tuple[str, ...]) -> dict[str, object]:
        return {
            **_old_manifest_body(spec_id=members[0], content_version="cv_col"),
            "definition": None,
            "collection": {
                "collection_id": collection_id,
                "members": [
                    {
                        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": {}},
                        "content_version": f"cv_{spec_id}",
                        "coverage": {"rows": 1, "dimensions": []},
                        "series_count": 1,
                        "output_profile": None,
                    }
                    for spec_id in members
                ],
            },
            "trace": {"graph_revision": "rev", "facets": provenance_facets},
        }

    collection_body = _collection_body(collection, (member_a, member_b))
    derived_body = {"spec_id": derived, "input_content_versions": ["cv_x"]}
    member_a_body = _old_manifest_body(spec_id=member_a, content_version=f"cv_{member_a}")
    member_a_citation = cast(dict, member_a_body["citation"])
    (oecd_source,) = member_a_citation["sources"]
    imf_source = {**oecd_source, "ref": "dc/base/IMF", "label": "IMF"}
    # A repeated ref (here under a second processing level) counts once, at its first place.
    member_a_citation["sources"] = [
        imf_source,
        oecd_source,
        {**imf_source, "processing_level": "minor"},
    ]
    rows = [
        (
            definition,
            "spec",
            "cv_def",
            _old_manifest_body(spec_id=definition, content_version="cv_def"),
        ),
        (member_a, "spec", f"cv_{member_a}", member_a_body),
        (collection, "collection", "cv_col", collection_body),
        (first_unrecorded, "collection", "cv_col", _collection_body(first_unrecorded, (member_b,))),
        (derived, "spec", "cv_ops", derived_body),
    ]
    csv = {"format": "csv", "bundle": False}
    bundle = {"format": "csv", "bundle": True}
    pinned_bundle = {"format": "xlsx", "bundle": True}
    links = [
        (definition, "cv_def", f"sha256:def-csv-{suffix}", csv),
        (definition, "cv_def", f"sha256:def-bundle-{suffix}", bundle),
        (definition, "cv_def", f"sha256:def-pinned-{suffix}", pinned_bundle),
        (collection, "cv_col", f"sha256:col-bundle-{suffix}", bundle),
        (derived, "cv_ops", f"sha256:ops-bundle-{suffix}", bundle),
    ]
    digests = [digest for _subject, _cv, digest, _rendering in links]

    def _links() -> set[tuple[str, str]]:
        with live_store.transaction() as tx:
            found = tx.fetch_all(
                "SELECT subject_id, artifact_digest FROM datasets.version_artifact "
                "WHERE subject_id = ANY(%s)",
                (subjects,),
            )
        return {(cast(str, row["subject_id"]), cast(str, row["artifact_digest"])) for row in found}

    def _bodies() -> dict[str, dict]:
        with live_store.transaction() as tx:
            found = tx.fetch_all(
                "SELECT subject_id, immutable_body FROM datasets.version_record "
                "WHERE subject_id = ANY(%s)",
                (subjects,),
            )
        return {cast(str, row["subject_id"]): cast(dict, row["immutable_body"]) for row in found}

    with live_store.transaction() as tx:
        for subject_id, kind, content_version, body in rows:
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, %s, %s, 1, %s, %s)",
                (subject_id, kind, content_version, body, recorded[subject_id]),
            )
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at, base_content_version) VALUES (%s, 'spec', 'cv_collapsed', 1, %s, %s, "
            "'cv_def')",
            (
                definition,
                _old_manifest_body(spec_id=definition, content_version="cv_collapsed"),
                collapsed_recorded,
            ),
        )
        for subject_id, content_version, digest, rendering in links:
            tx.execute(
                "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
                "VALUES (%s, 10)",
                (digest,),
            )
            tx.execute(
                "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                "artifact_digest, rendering_key, rendering, media_type) "
                "VALUES (%s, %s, %s, %s, %s, 'application/zip')",
                (subject_id, content_version, digest, rendering_key(rendering), rendering),
            )
        tx.execute(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) VALUES (%s, %s, %s, %s, %s, now())",
            ("site", f"sha256:def-pinned-{suffix}", definition, "cv_def", PIN_REFERENCE_KIND),
        )
    try:
        assert _rerun_migration(live_store, _BACKFILL_MIGRATION) == [_BACKFILL_MIGRATION]
        bodies = _bodies()
        remaining = _links()
        assert _rerun_migration(live_store, _BACKFILL_MIGRATION) == [_BACKFILL_MIGRATION]

        assert _bodies() == bodies
        assert _links() == remaining == {(subject, digest) for subject, _cv, digest, _r in links}
        manifest = _manifest_of(bodies[definition])
        assert manifest.prepared_at == datetime(2026, 9, 2, 8, 30, 15, tzinfo=UTC)
        assert bodies[definition]["prepared_at"] == "2026-09-02T08:30:15Z"
        with live_store.transaction() as tx:
            collapsed = tx.fetch_one(
                "SELECT immutable_body FROM datasets.version_record "
                "WHERE subject_id = %s AND content_version = 'cv_collapsed'",
                (definition,),
            )
        assert collapsed is not None
        assert cast(dict, collapsed["immutable_body"])["prepared_at"] == "2026-09-02T08:30:15Z"
        assert "documentation" not in bodies[definition]["citation"]["sources"][0]

        # Collection bodies stay stored after Datasets stopped serving them, so their raw
        # JSON is checked.
        assert bodies[collection]["prepared_at"] == "2026-09-03T08:30:15Z"
        members = bodies[collection]["collection"]["members"]
        assert [member["prepared_at"] for member in members] == [
            "2026-09-01T08:30:15Z",
            "2026-09-03T08:30:15Z",
        ]
        assert [member["provenance_refs"] for member in members] == [
            ["dc/base/IMF", "OECD_DAC2A"],
            [],
        ]
        members = bodies[first_unrecorded]["collection"]["members"]
        assert [member["provenance_refs"] for member in members] == [["OECD_DAC2A"]]
        assert bodies[derived] == derived_body
    finally:
        with live_store.transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.artifact_reference WHERE subject_id = ANY(%s)", (subjects,)
            )
            tx.execute(
                "DELETE FROM datasets.version_artifact WHERE subject_id = ANY(%s)", (subjects,)
            )
            tx.execute(
                "DELETE FROM datasets.version_record WHERE subject_id = ANY(%s)", (subjects,)
            )
            tx.execute(
                "DELETE FROM datasets.artifact_inventory WHERE artifact_digest = ANY(%s)",
                (digests,),
            )


_REPEAT_BACKFILL_MIGRATION = "0019_backfill_prepared_at_after_deploy.sql"


def test_0019_fills_rows_the_previous_revision_wrote_after_0018(live_store):
    """A body and a collection member written without the new keys once 0018 had run take the
    same values 0018 gives, a body that carries its keys keeps them, and a rerun changes
    nothing."""

    suffix = uuid4().hex
    definition = f"spec_window_def_{suffix}"
    unrecorded = f"spec_window_none_{suffix}"
    collection = f"col_window_{suffix}"
    current = f"spec_window_current_{suffix}"
    subjects = [definition, collection, current]
    minted = datetime(2026, 10, 1, 7, 45, 30, 123456, tzinfo=UTC)
    definition_body = _old_manifest_body(spec_id=definition, content_version="cv_def")
    collection_body = {
        **_old_manifest_body(spec_id=definition, content_version="cv_col"),
        "definition": None,
        "collection": {
            "collection_id": collection,
            "members": [
                {
                    "definition": {"schema_version": 1, "spec_id": spec_id, "identity": {}},
                    "content_version": content_version,
                    "coverage": {"rows": 1, "dimensions": []},
                    "series_count": 1,
                    "output_profile": None,
                }
                for spec_id, content_version in ((definition, "cv_def"), (unrecorded, "cv_none"))
            ],
        },
    }
    current_body = {
        **_old_manifest_body(spec_id=current, content_version="cv_current"),
        "prepared_at": "2020-01-02T03:04:05Z",
    }
    rows = [
        (definition, "spec", "cv_def", definition_body, minted),
        (collection, "collection", "cv_col", collection_body, minted + timedelta(days=1)),
        (current, "spec", "cv_current", current_body, minted + timedelta(days=2)),
    ]

    def _bodies() -> dict[str, dict]:
        with live_store.transaction() as tx:
            found = tx.fetch_all(
                "SELECT subject_id, immutable_body FROM datasets.version_record "
                "WHERE subject_id = ANY(%s)",
                (subjects,),
            )
        return {cast(str, row["subject_id"]): cast(dict, row["immutable_body"]) for row in found}

    with live_store.transaction() as tx:
        for subject_id, kind, content_version, body, recorded_at in rows:
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, %s, %s, 1, %s, %s)",
                (subject_id, kind, content_version, body, recorded_at),
            )
    try:
        assert _rerun_migration(live_store, _REPEAT_BACKFILL_MIGRATION) == [
            _REPEAT_BACKFILL_MIGRATION
        ]
        bodies = _bodies()
        assert _rerun_migration(live_store, _REPEAT_BACKFILL_MIGRATION) == [
            _REPEAT_BACKFILL_MIGRATION
        ]
        assert _bodies() == bodies

        manifest = _manifest_of(bodies[definition])
        assert manifest.prepared_at == datetime(2026, 10, 1, 7, 45, 30, tzinfo=UTC)
        assert bodies[current] == current_body

        assert bodies[collection]["prepared_at"] == "2026-10-02T07:45:30Z"
        members = bodies[collection]["collection"]["members"]
        assert [member["prepared_at"] for member in members] == [
            "2026-10-01T07:45:30Z",
            "2026-10-02T07:45:30Z",
        ]
        assert [member["provenance_refs"] for member in members] == [["OECD_DAC2A"], []]
    finally:
        with live_store.transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.version_record WHERE subject_id = ANY(%s)", (subjects,)
            )


_NULL_COLLECTION_MIGRATION = "0022_drop_null_collection.sql"


def _null_collection_body(spec_id: str) -> dict[str, object]:
    """A definition body in the shape an earlier `encode_version_body` wrote, with `collection`
    stored as null and every optional field and nested field set. The identity is the
    projection of the `spec-kit` repository's `shape-statvar-schema-all-five-members`
    identity vector."""
    return {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": spec_id,
            "identity": {
                "identity_version": "spec1",
                "shape": {
                    "kind": "statvar_schema",
                    "population_type": "DevelopmentFinance",
                    "measured_property": "developmentFinanceFlow",
                    "stat_type": "measuredValue",
                    "measurement_qualifier": "Nominal",
                    "measurement_denominator": {"ref": "Count_Person"},
                },
                "slots": [
                    {
                        "property": "DevelopmentFinancePurpose",
                        "binding": {"state": "value", "ref": "Malaria"},
                    }
                ],
                "entities": {"origin": ["country/FRA"], "destination": ["country/TGO"]},
                "requested_window": {"kind": "range", "start_year": 2015, "end_year": 2024},
                "facets": {
                    "provenance": {"state": "value", "ref": "OECD_DAC2A"},
                    "unit": {
                        "state": "value",
                        "request": {"currency": "EUR", "prices": "constant", "base_year": 2023},
                    },
                },
            },
        },
        "collection": None,
        "content_version": "cv_dev",
        "prepared_at": "2026-09-30T12:00:00Z",
        "coverage": {
            "rows": 2,
            "dimensions": [{"label": "recipient", "count": 1, "axis": "destination"}],
            "window": {"kind": "range", "start_year": 2015, "end_year": 2016, "origin": "query"},
        },
        "citation": {
            "text": "OECD DAC2a",
            "sources": [
                {
                    "ref": "OECD_DAC2A",
                    "label": "OECD DAC2a",
                    "processing_level": "minor",
                    "license": "Creative Commons Attribution License",
                    "license_type": "CCBY4",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "url": "https://data-explorer.oecd.org",
                    "source": {"ref": "dc/base/OECD", "label": "OECD"},
                    "data_commons": {"id": "dfo", "label": "DFO Data Commons"},
                    "documentation": {
                        "publisher": "OECD",
                        "description": "Aid disbursements by donor and recipient.",
                        "source_data_url": "https://data-explorer.oecd.org/dac2a",
                        "attribution": "OECD (2026), DAC2a.",
                        "update_cadence": "Quarterly",
                        "last_update": "2026-09-01",
                        "years_covered": "1960-2024",
                        "granularity": "Annual, by provider and recipient",
                        "currencies": ["USD"],
                        "transformation_log": [
                            {"transformation": "Pivot", "description": "Long to wide."}
                        ],
                        "version_history": [
                            {
                                "date": "2026-09-01",
                                "title": "September refresh",
                                "changes": [{"kind": "added", "note": "2024 data."}],
                            }
                        ],
                    },
                }
            ],
        },
        "trace": {
            "graph_revision": "rev",
            "facets": [{"axis": "provenance", "ref": "OECD_DAC2A"}],
        },
        "warnings": [
            {
                "code": "stat_vars_summed",
                "severity": "info",
                "message": "Summed 2 StatVars.",
                "contributing_member_count": 2,
                "stat_var_ref": f"dcid:{spec_id}",
                "stat_var_label": "Gross ODA",
            }
        ],
        "series_count": 1,
        "series_coverage_stamp": "sha256:coverage",
        "output_profile": {
            "schema_version": 1,
            "rows": 2,
            "columns": [
                {"name": "recipient", "kind": "role", "droppable": False, "distinct": 1},
                {"name": "value", "kind": "value", "droppable": False, "distinct": None},
            ],
            "pivots": [
                {
                    "index": "recipient",
                    "columns": "time_period",
                    "duplicate_keys": True,
                    "homogeneous": False,
                    "unique": False,
                    "width": 3,
                    "cells": 3,
                    "varying": [["unit", 2]],
                }
            ],
            "enrichments": [
                {
                    "column": "recipient",
                    "field": "iso3",
                    "entities": 2,
                    "covered": 1,
                    "missing": [["country/XKX", "Kosovo"]],
                    "truncated": False,
                }
            ],
        },
        "series_conversions": [
            {
                "stat_var": "Oda_a",
                "roles": [["recipient", "country/KEN"]],
                "recipe_id": "ConversionRecipeDAC",
                "table_provenance_id": "dc/base/IMF",
                "exchange_rate_table_version": "r1",
                "deflator_table_version": "d1",
                "fallback_count": 1,
                "fallback_examples": [["country/KEN", "2015"]],
                "projected_count": 1,
                "projected_examples": ["2016"],
            }
        ],
        "default_scope_plural": True,
    }


def test_0022_drops_a_null_collection_so_the_body_decodes(live_store):
    """0022 drops a body's `"collection": null`, with every other key kept, so the body's
    facts assemble a manifest. A non-null `collection` and a body without the key stay as
    stored, and a rerun changes nothing."""

    suffix = uuid4().hex
    definition = f"spec_null_collection_{suffix}"
    collection = f"col_null_collection_{suffix}"
    derived = f"ops_null_collection_{suffix}"
    subjects = [definition, collection, derived]
    definition_body = _null_collection_body(definition)
    collection_body = {
        **_old_manifest_body(spec_id=definition, content_version="cv_col"),
        "definition": None,
        "collection": {"collection_id": collection, "members": []},
    }
    derived_body = {"spec_id": derived, "input_content_versions": ["cv_x"]}
    rows = [
        (definition, "spec", definition_body),
        (collection, "collection", collection_body),
        (derived, "spec", derived_body),
    ]

    def _bodies() -> dict[str, dict]:
        with live_store.transaction() as tx:
            found = tx.fetch_all(
                "SELECT subject_id, immutable_body FROM datasets.version_record "
                "WHERE subject_id = ANY(%s)",
                (subjects,),
            )
        return {cast(str, row["subject_id"]): cast(dict, row["immutable_body"]) for row in found}

    with live_store.transaction() as tx:
        for subject_id, kind, body in rows:
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, %s, 'cv1', 1, %s, now())",
                (subject_id, kind, body),
            )
    try:
        assert _rerun_migration(live_store, _NULL_COLLECTION_MIGRATION) == [
            _NULL_COLLECTION_MIGRATION
        ]
        bodies = _bodies()
        assert _rerun_migration(live_store, _NULL_COLLECTION_MIGRATION) == [
            _NULL_COLLECTION_MIGRATION
        ]
        assert _bodies() == bodies

        expected = {key: value for key, value in definition_body.items() if key != "collection"}
        assert bodies == {
            definition: expected,
            collection: collection_body,
            derived: derived_body,
        }
        manifest = _manifest_of(bodies[definition])
        assert manifest.definition.spec_id == definition
        assert manifest.series_coverage_stamp == "sha256:coverage"
    finally:
        with live_store.transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.version_record WHERE subject_id = ANY(%s)", (subjects,)
            )


_PRINCIPAL_LABEL_MIGRATION = MIGRATIONS_DIR / "0026_artifact_reference_principal_label.sql"


def _principal_label(secret: str) -> str:
    return f"secret-sha256:{hashlib.sha256(secret.encode()).hexdigest()[:16]}"


def test_raw_pin_principals_become_their_labels_and_fold_into_a_labelled_twin():
    pool = _pool()
    store = LiveDatasetStore(connections=pool)
    suffix = uuid4().hex
    subject_id = f"spec:test-live-principal-label-{suffix}"
    digest = f"sha256:test-live-principal-label-{suffix}"
    _seed_reference_fk_targets(store, digest=digest, subject_id=subject_id)
    lone, twinned = f"lone-secret-{suffix}", f"twinned-secret-é-{suffix}"
    earlier = datetime(2026, 1, 1, tzinfo=UTC)
    later = earlier + timedelta(days=3)
    rows = [
        (lone, "pin", earlier, None),
        (twinned, "pin", earlier, later),
        (_principal_label(twinned), "pin", later, None),
        (f"presentation:component-{suffix}", "presentation_draft", earlier, None),
    ]
    try:
        with store.transaction() as tx:
            for principal, kind, created_at, removed_at in rows:
                tx.execute(
                    "INSERT INTO datasets.artifact_reference (principal, artifact_digest, "
                    "subject_id, content_version, reference_kind, created_at, removed_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (principal, digest, subject_id, "cv1", kind, created_at, removed_at),
                )
        with pool.borrow() as conn:
            cursor = conn.cursor()
            cursor.execute(_PRINCIPAL_LABEL_MIGRATION.read_text())
            cursor.close()
            conn.commit()
        with store.transaction() as tx:
            stored = tx.fetch_all(
                "SELECT principal, created_at, removed_at FROM datasets.artifact_reference "
                "WHERE subject_id = %s ORDER BY principal",
                (subject_id,),
            )
    finally:
        pool.close_all()

    assert {row["principal"]: (row["created_at"], row["removed_at"]) for row in stored} == {
        _principal_label(lone): (earlier, None),
        _principal_label(twinned): (earlier, None),
        f"presentation:component-{suffix}": (earlier, None),
    }


@pytest.mark.parametrize("own_under_other", [True, False], ids=["own-other", "own-subject"])
def test_a_version_revocation_wins_over_a_base_revocation_under_another_id(
    live_store, own_under_other
):
    """A collapsed version revoked under one id while its base version is revoked under the
    other reads and refuses with the version's own revocation, in `read_version_state` and in
    the guarded reference write."""
    case = uuid4().hex
    digest = f"sha256:test-live-revocation-precedence-{case}"
    subject_id = f"spec:test-live-revocation-precedence-{case}"
    other_id = f"spec:test-live-revocation-precedence-other-{case}"
    _seed_reference_fk_targets(live_store, digest=digest, subject_id=subject_id)
    own, base = (other_id, subject_id) if own_under_other else (subject_id, other_id)
    with live_store.transaction() as tx:
        for recorded_under, content_version in (
            (subject_id, "cv_base"),
            (other_id, "cv1"),
            (other_id, "cv_base"),
        ):
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
                (recorded_under, "spec", content_version, 1, _LINEAGE_BODY),
            )
        tx.execute(
            "UPDATE datasets.version_record "
            "SET base_content_version = %s, input_content_versions = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ("cv_base", json.dumps(["cv_input"]), subject_id, "cv1"),
        )
        for revoked_under, content_version, reason in (
            (own, "cv1", "own takedown"),
            (base, "cv_base", "base takedown"),
        ):
            tx.execute(
                "INSERT INTO datasets.version_revocation "
                "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, now())",
                (revoked_under, content_version, reason),
            )

    state = LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW).read_version_state(
        subject_id, "cv1", revoked_under=[other_id]
    )
    with pytest.raises(SnapshotRevoked) as refused:
        LiveArtifactReferenceWriter(store=live_store).claim_reference_unless_revoked(
            principal="first-party",
            artifact_digest=digest,
            subject_id=subject_id,
            content_version="cv1",
            reference_kind=PIN_REFERENCE_KIND,
            now=datetime(2026, 1, 1, tzinfo=UTC),
            revoked_under=[other_id],
        )

    assert state is not None and state.revocation is not None
    assert state.revocation.reason == "own takedown"
    assert refused.value.reason == "own takedown"


def test_0028_spec_alias_binds_a_posted_id_to_eachserved_id_once():
    """`register_served_definition` and `read_served_spec_ids` against the real table: one
    row per pair, newest binding first, both ids held to the registry by foreign key, and a
    quarantined served id refusing the read and a later resolution under the posted id."""
    substitutions = {
        "RUNTIME_DB_USER": "dataset-store-scratch-runtime",
        "WORKER_DB_USER": "dataset-store-scratch-worker",
    }
    with _scratch_database() as scratch_connect:
        apply_pending(
            connect=scratch_connect, migrations_dir=MIGRATIONS_DIR, substitutions=substitutions
        )
        pool = ConnectionPool(connect=scratch_connect, size=1)
        try:
            store = LiveDatasetStore(connections=pool)
            registry, reader = LiveSpecRegistry(store=store), LiveSpecReader(store=store)
            posted, earlier, later = (
                recompute_identity(minimal_identity(shape=shape_for(name)))
                for name in ("alias_posted", "alias_earlier", "alias_later")
            )
            registry.register_definition(
                identity_definition=posted.identity,
                schema_version=1,
                supplied_spec_id=posted.spec_id,
            )
            assert reader.read_served_spec_ids(posted.spec_id) == ()
            assert reader.read_served_spec_ids(earlier.spec_id) is None

            for served in (earlier, earlier, later):
                stored = registry.register_served_definition(
                    served=served, schema_version=1, posted_spec_id=posted.spec_id
                )
                assert stored == reader.read_definition(served.spec_id)

            with store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT served_spec_id FROM datasets.spec_alias WHERE posted_spec_id = %s",
                    (posted.spec_id,),
                )
            assert sorted(row["served_spec_id"] for row in rows) == sorted(
                [earlier.spec_id, later.spec_id]
            )
            assert reader.read_served_spec_ids(posted.spec_id) == (
                later.spec_id,
                earlier.spec_id,
            )

            with pytest.raises(SpecRegistryStoreError):
                registry.register_served_definition(
                    served=later, schema_version=1, posted_spec_id="spec_never_registered"
                )

            with store.transaction() as tx:
                tx.execute(
                    "INSERT INTO datasets.identity_quarantine "
                    "(id_kind, subject_id, held_bytes, incoming_bytes) VALUES (%s, %s, %s, %s)",
                    ("spec", earlier.spec_id, b"held", b"incoming"),
                )
            for read in (reader.read_served_spec_ids, reader.read_definition):
                with pytest.raises(IdentityQuarantined) as excinfo:
                    read(posted.spec_id)
                assert excinfo.value.subject_id == earlier.spec_id
            assert reader.read_definition(later.spec_id) is not None
            with pytest.raises(IdentityQuarantined) as excinfo:
                registry.register_served_definition(
                    served=later, schema_version=1, posted_spec_id=posted.spec_id
                )
            assert excinfo.value.subject_id == earlier.spec_id
        finally:
            pool.close_all()


_VERSION_FACTS_MIGRATION = "0031_version_record_facts_backfill.sql"
_STORED_FACT_COLUMNS = (*VERSION_FACT_COLUMNS, "frame_grammar_version")


def _insert_as_the_previous_image(
    live_store, *, subject_id: str, content_version: str, body: object, base: str | None = None
) -> None:
    """Insert a version row naming only the columns the previous image's writer names."""
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, "
            "immutable_body, trace_id, recorded_at, base_content_version) "
            "VALUES (%s, 'spec', %s, 1, %s, NULL, now(), %s) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING "
            "RETURNING subject_id",
            (subject_id, content_version, body, base),
        )


def _clear_stored_facts(live_store, subjects: list[str]) -> None:
    """Leave `subjects`' rows as rows inserted before migration 0030 are: a body, no fact and no
    grammar version."""
    assignments = ", ".join(f"{column} = NULL" for column in _STORED_FACT_COLUMNS)
    with live_store.transaction() as tx:
        tx.execute(
            f"UPDATE datasets.version_record SET {assignments} WHERE subject_id = ANY(%s)",
            (subjects,),
        )


def _stored_fact_columns(
    live_store, subject_id: str, content_version: str = "cv1"
) -> dict[str, object]:
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            f"SELECT {', '.join(_STORED_FACT_COLUMNS)} FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    assert row is not None
    return dict(row)


def _delete_versions(live_store, subjects: list[str]) -> None:
    with live_store.transaction() as tx:
        tx.execute("DELETE FROM datasets.version_record WHERE subject_id = ANY(%s)", (subjects,))


def test_0031_backfills_frame_grammar_version_from_the_stored_trace(live_store):
    """A body whose trace names its grammar version gains the column, a body with no trace (a
    derived `ops_` frame) keeps NULL, and a rerun changes nothing."""
    suffix = uuid4().hex
    traced = f"spec_fgv_traced_{suffix}"
    derived = f"ops_fgv_{suffix}"
    seeded = {
        traced: {
            "prepared_at": "2026-09-02T08:30:15Z",
            "trace": {"graph_revision": "rev", "frame_grammar_version": "1.0.0"},
        },
        derived: {"op_spec_hash": derived, "input_content_versions": ["cv_x"]},
    }

    def _columns() -> dict[str, tuple[object, object]]:
        with live_store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT subject_id, content_version, frame_grammar_version "
                "FROM datasets.version_record WHERE subject_id = ANY(%s)",
                ([traced, derived],),
            )
        return {
            cast(str, row["subject_id"]): (row["content_version"], row["frame_grammar_version"])
            for row in rows
        }

    for subject_id, body in seeded.items():
        _insert_as_the_previous_image(
            live_store,
            subject_id=subject_id,
            content_version="cv_0123456789abcdef0123456789abcdef",
            body=body,
        )
    _clear_stored_facts(live_store, list(seeded))
    try:
        assert _rerun_migration(live_store, _VERSION_FACTS_MIGRATION) == [_VERSION_FACTS_MIGRATION]
        expected = {
            traced: ("cv_0123456789abcdef0123456789abcdef", "1.0.0"),
            derived: ("cv_0123456789abcdef0123456789abcdef", None),
        }
        assert _columns() == expected
        assert _rerun_migration(live_store, _VERSION_FACTS_MIGRATION) == [_VERSION_FACTS_MIGRATION]
        assert _columns() == expected
    finally:
        _delete_versions(live_store, [traced, derived])


def test_0031_backfills_each_fact_from_the_stored_body(live_store):
    """Every golden body (`tests/apis/datasets/version_facts_golden.json`) inserted before 0030
    gains the facts it holds, which assemble the manifest the body rendered, and a rerun changes
    nothing."""
    from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
    from tests.apis.datasets._version_facts import facts_from_body, golden_cases

    suffix = uuid4().hex
    cases = golden_cases()
    subjects = {name: f"{case['subject_id']}_{suffix}" for name, case in cases.items()}
    reader = LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW)

    def _read(name: str):
        stored = reader.read_version(subjects[name], cast(str, cases[name]["content_version"]))
        assert stored is not None
        return stored

    def _facts() -> dict[str, object]:
        return {name: _read(name).facts for name in cases}

    for name, case in cases.items():
        _insert_as_the_previous_image(
            live_store,
            subject_id=subjects[name],
            content_version=case["content_version"],
            body=case["body"],
            base=case["base_content_version"],
        )
    _clear_stored_facts(live_store, list(subjects.values()))
    try:
        with pytest.raises(VersionFactsMissing):
            _read("definition")

        assert _rerun_migration(live_store, _VERSION_FACTS_MIGRATION) == [_VERSION_FACTS_MIGRATION]
        facts = _facts()
        assert facts == {name: facts_from_body(case["body"]) for name, case in cases.items()}
        assert _rerun_migration(live_store, _VERSION_FACTS_MIGRATION) == [_VERSION_FACTS_MIGRATION]
        assert _facts() == facts

        for name, case in cases.items():
            if "manifest" not in case["expected"]:
                continue
            assert (
                stored_manifest(_read(name)).model_dump(mode="json") == case["expected"]["manifest"]
            )
    finally:
        _delete_versions(live_store, list(subjects.values()))


def test_0031_fails_and_fills_nothing_while_a_body_holds_no_facts(live_store):
    """A row whose body has neither `prepared_at` nor `input_content_versions` fails 0031 with
    the raise of its closing check (SQLSTATE P0001): the migration is not recorded as applied
    and the row it would have filled keeps no facts. Without that row it applies."""
    from tests.apis.datasets._version_facts import golden_cases

    suffix = uuid4().hex
    definition = golden_cases()["definition"]
    fillable = f"spec_0031_fillable_{suffix}"
    factless = f"spec_0031_factless_{suffix}"
    empty = dict.fromkeys(_STORED_FACT_COLUMNS)

    def _applied() -> bool:
        with live_store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT 1 AS applied FROM datasets.dataset_store_schema_migrations "
                "WHERE version = %s",
                (_VERSION_FACTS_MIGRATION,),
            )
        return row is not None

    _insert_as_the_previous_image(
        live_store,
        subject_id=fillable,
        content_version=definition["content_version"],
        body=definition["body"],
    )
    _insert_as_the_previous_image(
        live_store, subject_id=factless, content_version="cv1", body={"revision": "first"}
    )
    _clear_stored_facts(live_store, [fillable])
    try:
        assert _stored_fact_columns(live_store, factless) == empty
        with pytest.raises(pg8000.exceptions.DatabaseError) as refused:
            _rerun_migration(live_store, _VERSION_FACTS_MIGRATION)
        assert cast(dict, refused.value.args[0])["C"] == "P0001"
        assert not _applied()
        assert _stored_fact_columns(live_store, fillable, definition["content_version"]) == empty
    finally:
        _delete_versions(live_store, [factless])
        try:
            assert _rerun_migration(live_store, _VERSION_FACTS_MIGRATION) in (
                [_VERSION_FACTS_MIGRATION],
                [],
            )
            assert (
                _stored_fact_columns(live_store, fillable, definition["content_version"])[
                    "prepared_at"
                ]
                is not None
            )
        finally:
            _delete_versions(live_store, [fillable])


def test_a_row_the_previous_image_inserts_stores_the_facts_of_its_body(live_store):
    """With every migration applied, a row inserted with only `immutable_body`, as the previous
    image inserts it, reads through `LiveSnapshotReader.read_version` with the facts its body
    holds and stores its body trace's `frame_grammar_version`."""
    from tests.apis.datasets._version_facts import facts_from_body, golden_cases

    suffix = uuid4().hex
    cases = golden_cases()
    subjects = {name: f"{case['subject_id']}_{suffix}" for name, case in cases.items()}
    reader = LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW)
    try:
        for name, case in cases.items():
            _insert_as_the_previous_image(
                live_store,
                subject_id=subjects[name],
                content_version=case["content_version"],
                body=case["body"],
                base=case["base_content_version"],
            )
        for name, case in cases.items():
            stored = reader.read_version(subjects[name], case["content_version"])
            assert stored is not None
            assert stored.facts == facts_from_body(case["body"]), name
            assert stored.frame_sha256 is None, name
            assert stored.frame_summed is None, name
            stored_columns = _stored_fact_columns(
                live_store, subjects[name], case["content_version"]
            )
            assert stored_columns["frame_grammar_version"] == (
                case["body"].get("trace", {}).get("frame_grammar_version")
            ), name
    finally:
        _delete_versions(live_store, list(subjects.values()))


def test_a_row_inserted_with_facts_is_stored_as_written(live_store):
    """The insert trigger leaves a row that arrives with facts alone: a dataset version and a
    published frame whose bodies hold other values, and a grammar version the body's trace
    contradicts, keep every column as inserted."""
    suffix = uuid4().hex
    prepared_at = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
    decoy = {
        "prepared_at": "1999-01-01T00:00:00Z",
        "definition": {"from": "body"},
        "coverage": {"from": "body"},
        "citation": {"from": "body"},
        "trace": {"frame_grammar_version": "9.9.9"},
        "warnings": [{"from": "body"}],
        "series_count": 99,
        "series_coverage_stamp": "body",
        "output_profile": {"from": "body"},
        "series_conversions": [{"from": "body"}],
        "default_scope_plural": True,
        "input_content_versions": ["cv_body"],
        "composed_stat_vars": [{"from": "body"}],
    }
    written: dict[str, dict[str, object]] = {
        f"spec_trigger_manifest_{suffix}": {
            **dict.fromkeys(_STORED_FACT_COLUMNS),
            "prepared_at": prepared_at,
            "definition": {"from": "column"},
            "frame_grammar_version": "1.1.0",
        },
        f"ops_trigger_lineage_{suffix}": {
            **dict.fromkeys(_STORED_FACT_COLUMNS),
            "input_content_versions": [],
        },
    }
    try:
        with live_store.transaction() as tx:
            for subject_id, columns in written.items():
                tx.execute(
                    "INSERT INTO datasets.version_record "
                    "(subject_id, subject_kind, content_version, schema_version, "
                    f"immutable_body, recorded_at, {', '.join(columns)}) "
                    f"VALUES (%s, 'spec', 'cv1', 1, %s, now(), {', '.join(['%s'] * len(columns))})",
                    (
                        subject_id,
                        decoy,
                        *(
                            json.dumps(value) if isinstance(value, dict | list) else value
                            for value in columns.values()
                        ),
                    ),
                )
        for subject_id, columns in written.items():
            assert _stored_fact_columns(live_store, subject_id) == columns
    finally:
        _delete_versions(live_store, list(written))


_STRIP_DOCUMENTATION_MIGRATION = "0035_strip_backfilled_documentation.sql"


def test_0035_strips_documentation_from_bodies_prepared_before_the_cutoff(live_store):
    """The migration drops `documentation` from each cited source of a body prepared before
    2026-10-04T09:22:14Z, keeps every other member and the `citation` column equal to the
    body, and leaves a body prepared at that instant and a body with no citation as stored. A
    rerun changes nothing."""

    suffix = uuid4().hex
    before = f"spec_0035_before_{suffix}"
    at_cutoff = f"spec_0035_at_cutoff_{suffix}"
    no_citation = f"spec_0035_no_citation_{suffix}"
    subjects = [before, at_cutoff, no_citation]
    documented = _null_collection_body(before)
    undocumented = {"ref": "OECD_CRS", "label": "OECD CRS", "processing_level": "minor"}
    citation = cast(dict, documented["citation"])
    (source,) = citation["sources"]
    documented["citation"] = {**citation, "sources": [source, undocumented]}
    documented["prepared_at"] = "2026-10-04T09:22:13Z"
    cutoff_body = {**documented, "prepared_at": "2026-10-04T09:22:14Z"}
    no_citation_body = {key: value for key, value in documented.items() if key != "citation"}
    stripped = {
        **documented,
        "citation": {
            **citation,
            "sources": [
                {key: value for key, value in source.items() if key != "documentation"},
                undocumented,
            ],
        },
    }
    stored = {before: documented, at_cutoff: cutoff_body, no_citation: no_citation_body}
    expected = {before: stripped, at_cutoff: cutoff_body, no_citation: no_citation_body}

    def _rows() -> dict[str, tuple[dict, dict | None]]:
        with live_store.transaction() as tx:
            found = tx.fetch_all(
                "SELECT subject_id, immutable_body, citation FROM datasets.version_record "
                "WHERE subject_id = ANY(%s)",
                (subjects,),
            )
        return {
            cast(str, row["subject_id"]): (
                cast(dict, row["immutable_body"]),
                cast("dict | None", row["citation"]),
            )
            for row in found
        }

    for subject_id, body in stored.items():
        _insert_as_the_previous_image(
            live_store, subject_id=subject_id, content_version="cv1", body=body
        )
    try:
        assert _rerun_migration(live_store, _STRIP_DOCUMENTATION_MIGRATION) == [
            _STRIP_DOCUMENTATION_MIGRATION
        ]
        rows = _rows()
        assert {subject_id: body for subject_id, (body, _) in rows.items()} == expected
        assert {subject_id: citation for subject_id, (_, citation) in rows.items()} == {
            subject_id: body.get("citation") for subject_id, body in expected.items()
        }

        assert _rerun_migration(live_store, _STRIP_DOCUMENTATION_MIGRATION) == [
            _STRIP_DOCUMENTATION_MIGRATION
        ]
        assert _rows() == rows
    finally:
        _delete_versions(live_store, subjects)


_PARTY_KIND_MIGRATION = "0033_output_profile_party_kind.sql"


def _profile(*fields: str) -> dict[str, object]:
    """An output profile with one role column and one enrichment entry per field, in order."""
    return {
        "schema_version": 1,
        "rows": 2,
        "columns": [{"name": "recipient", "kind": "role", "droppable": True, "distinct": 2}],
        "pivots": [],
        "enrichments": [
            {
                "column": "recipient",
                "field": field,
                "entities": 2,
                "covered": 2,
                "missing": [],
                "truncated": False,
            }
            for field in fields
        ],
    }


def _store_profile_past_the_trigger(live_store, subject_id: str, profile: object) -> None:
    """Set `subject_id`'s `output_profile` column and body member to `profile` by UPDATE, which
    0033's insert trigger does not see, as a row stored before 0033 holds it."""
    with live_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET output_profile = %s::jsonb, "
            "immutable_body = jsonb_set(immutable_body, '{output_profile}', %s::jsonb) "
            "WHERE subject_id = %s",
            (json.dumps(profile), json.dumps(profile), subject_id),
        )


def _stored_profiles(live_store, subjects: list[str]) -> dict[str, tuple[object, object]]:
    """Each subject's `output_profile` column and body member."""
    with live_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, output_profile, immutable_body -> 'output_profile' AS body "
            "FROM datasets.version_record WHERE subject_id = ANY(%s)",
            (subjects,),
        )
    return {cast(str, row["subject_id"]): (row["output_profile"], row["body"]) for row in rows}


def test_0033_renames_the_kind_enrichment_in_the_column_and_the_body(live_store):
    """A profile stored with a `kind` entry before 0033 has it renamed `party_kind` in the
    `output_profile` column and the body, in place, with its other entries and the column's
    own `kind` kept. A profile with no `kind` entry and a version with no profile stay as
    stored, and a rerun changes nothing."""
    suffix = uuid4().hex
    seeded = f"spec_party_kind_seeded_{suffix}"
    renamed = f"spec_party_kind_renamed_{suffix}"
    bare = f"spec_party_kind_bare_{suffix}"
    bodies = {
        seeded: {"prepared_at": "2026-10-01T00:00:00Z", "output_profile": None},
        renamed: {"prepared_at": "2026-10-01T00:00:00Z", "output_profile": _profile("party_kind")},
        bare: {"prepared_at": "2026-10-01T00:00:00Z", "output_profile": None},
    }

    for subject_id, body in bodies.items():
        _insert_as_the_previous_image(
            live_store, subject_id=subject_id, content_version="cv1", body=body
        )
    legacy = _profile("label", "kind", "iso3")
    _store_profile_past_the_trigger(live_store, seeded, legacy)
    try:
        assert _stored_profiles(live_store, [seeded]) == {seeded: (legacy, legacy)}
        assert _rerun_migration(live_store, _PARTY_KIND_MIGRATION) == [_PARTY_KIND_MIGRATION]
        stored = _stored_profiles(live_store, list(bodies))
        assert _rerun_migration(live_store, _PARTY_KIND_MIGRATION) == [_PARTY_KIND_MIGRATION]
        assert _stored_profiles(live_store, list(bodies)) == stored

        expected = _profile("label", "party_kind", "iso3")
        assert stored == {
            seeded: (expected, expected),
            renamed: (_profile("party_kind"), _profile("party_kind")),
            bare: (None, None),
        }
    finally:
        _delete_versions(live_store, list(bodies))


def test_a_kind_enrichment_inserted_after_0033_is_stored_as_party_kind(live_store):
    """The previous image keeps writing `kind` after 0033 runs. A row it inserts with only
    `immutable_body`, whose profile column 0030's trigger copies from the body, and a row it
    inserts with its facts both store `party_kind` in the column and the body."""
    suffix = uuid4().hex
    body_only = f"spec_party_kind_body_only_{suffix}"
    with_facts = f"spec_party_kind_with_facts_{suffix}"
    legacy = _profile("label", "kind", "iso3")
    body = {"prepared_at": "2026-10-01T00:00:00Z", "output_profile": legacy}
    try:
        _insert_as_the_previous_image(
            live_store, subject_id=body_only, content_version="cv1", body=body
        )
        with live_store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
                "recorded_at, prepared_at, output_profile) "
                "VALUES (%s, 'spec', 'cv1', 1, %s::jsonb, now(), %s, %s::jsonb)",
                (
                    with_facts,
                    json.dumps(body),
                    datetime(2026, 10, 1, tzinfo=UTC),
                    json.dumps(legacy),
                ),
            )

        expected = _profile("label", "party_kind", "iso3")
        assert _stored_profiles(live_store, [body_only, with_facts]) == {
            body_only: (expected, expected),
            with_facts: (expected, expected),
        }
    finally:
        _delete_versions(live_store, [body_only, with_facts])
