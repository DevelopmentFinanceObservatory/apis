"""The fixture states the retention harness runs schedules over, and the database and bucket
copies each schedule starts from.

A world is built once per test in the test's database clone, with the pin rig of
`test_pin_migration_live` (a dataset built through route 8, a v1 pin of its rows, buckets in
directories). Every pool is then closed and the database becomes the template each schedule
clones, so every schedule of a test starts from the same rows and objects.
"""

from __future__ import annotations

import shutil
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.maintenance import cited_frames
from dfo_apis.maintenance.conversation_export import ConversationExport, ExportedPair, Role
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.datasets.serving.builds._support import DirectoryCopies, DirectoryObjects
from tests.apis.maintenance.test_pin_migration_live import (
    _OLD,
    _other_dataset,
    _pin,
    staged_name,
)
from tests.apis.stores.database import live_database as live
from tests.apis.v2.test_versions_live import _rig, _sql, inline_builds_left

# The holder a kept fixture version is held by, and the holder the keep operation uses.
FIXTURE_HOLDER = Holder(kind="component", id="cmp_fixture")
# The v1 pin's holders, as `_pin` writes them.
PIN_HOLDERS = (("presentation_draft", "presentation:cmp_a"), ("pin", "secret-sha256:" + "a" * 16))
# The version a fixture derives from the target, and the one publication derives.
DERIVED = "cv_" + "d" * 32
PUBLISHED = "cv_" + "e" * 32

STATES = (
    "unkept",
    "kept_held",
    "kept_expired_marked",
    "derived",
    "mapped_expired",
    "cited_kept_expired",
    "pin_kept_expired_marked",
)


@dataclass(frozen=True)
class World:
    """One fixture state: the template database and bucket directory each schedule copies, the
    version every operation names (`target`), its dataset, the v1 pair mapped to it, a
    dataset with no versions for publication to build in, the version derived from the target
    and its dataset when the state has one, the conversation export the backfill reads, and
    the name a migration stages the target's CSV under when the state has a migration to
    run."""

    state: str
    template: str
    root: Path
    target: str
    dataset: str
    pair: tuple[str, str]
    other_dataset: str
    derived: str | None
    derived_dataset: str | None
    export: ConversationExport | None
    pinned_by_v1: bool
    staged_csv: str | None = None


def _store() -> tuple[ConnectionPool, LiveDatasetStore]:
    pool = ConnectionPool(connect=live.connect_live, size=4)
    return pool, LiveDatasetStore(connections=pool)


def build_world(state: str, tmp_path: Path) -> World:
    """Build `state` in the running test's database, close every connection to it, and
    return the world naming it as the template."""
    pool, store = _store()
    try:
        rig = _rig(store, tmp_path)
        working, pinned = rig.files.objects, rig.files.pinned
        copies = DirectoryCopies(working, pinned.root)
        export: ConversationExport | None = None
        derived: str | None = None
        derived_dataset: str | None = None
        staged_csv: str | None = None
        other = _other_dataset(rig)
        if state == "mapped_expired":
            old, target = _pin(store, rig, target=rig.dataset)
            staged_csv = staged_name(store, rig, old, target)
            _expire(target)
            export = _export((_OLD, old))
        elif state == "pin_kept_expired_marked":
            # A built version a live v1 pin's rows mint, kept once, released, past its expiry
            # and marked, with no map row yet.
            old, target = _pin(store, rig, target=rig.dataset)
            keeping.keep(store, copies, version_id=target, holder=FIXTURE_HOLDER)
            keeping.release(store, version_id=target, holder=FIXTURE_HOLDER)
            _expire(target)
            _mark(target)
        elif state == "cited_kept_expired":
            old, target = _pin(store, rig, target=other, principals=(), pinned=True)
            action, _, _ = cited_frames._import(
                store,
                (_OLD, old),
                snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
                pinned=pinned,
                working=working,
                working_writes=working,
                ai_frames=DirectoryObjects(tmp_path / "ai"),
                dry_run=False,
            )
            assert action is cited_frames.Action.IMPORTED, action
            keeping.keep(store, copies, version_id=target, holder=FIXTURE_HOLDER)
            keeping.release(store, version_id=target, holder=FIXTURE_HOLDER)
            _expire(target)
            _mark(target)
            export = _export((_OLD, old))
            other = _other_dataset(rig)
        else:
            old, target = _pin(store, rig, target=rig.dataset, principals=())
            if state in ("kept_held", "kept_expired_marked"):
                keeping.keep(store, copies, version_id=target, holder=FIXTURE_HOLDER)
            if state == "kept_expired_marked":
                keeping.release(store, version_id=target, holder=FIXTURE_HOLDER)
                _expire(target)
                _mark(target)
            if state == "derived":
                derived, derived_dataset = DERIVED, other
                _derive(target, derived, dataset=other)
                other = _other_dataset(rig)
        dataset = _sql("SELECT dataset_id FROM datasets.v2_version WHERE id = %s", target)[0][0]
        left = inline_builds_left()
        assert not left, left
    finally:
        pool.close_all()
    return World(
        state=state,
        template=live.database_name(),
        root=tmp_path,
        target=target,
        dataset=dataset,
        pair=(_OLD, old),
        other_dataset=other,
        derived=derived,
        derived_dataset=derived_dataset,
        export=export,
        pinned_by_v1=state in ("mapped_expired", "pin_kept_expired_marked"),
        staged_csv=staged_csv,
    )


def _export(pair: tuple[str, str]) -> ConversationExport:
    """A conversation export that cites `pair` as served and as a member."""
    return ConversationExport(
        object_name="exports/conversation-frames/v1/20261215T090000Z.jsonl",
        generated_at=_sql("SELECT now()")[0][0],
        pairs=(ExportedPair(*pair, frozenset({Role.SERVED, Role.MEMBER})),),
    )


def _expire(version_id: str) -> None:
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        version_id,
    )


def _mark(version_id: str) -> None:
    """Mark the kept version's pinned objects for delete a day ago, as `mark_expired` would."""
    _sql(
        "UPDATE datasets.v2_version SET delete_marked_at = now() - interval '1 day' WHERE id = %s",
        version_id,
    )


def _derive(base: str, derived: str, *, dataset: str) -> None:
    """Insert `derived`, a version of `dataset` whose input is `base`, with no files and no
    keep, in a dataset unused for three years, so definition expiry may delete it."""
    _sql(
        "INSERT INTO datasets.v2_dataset (dataset_id, identity_version, last_used_at) "
        "SELECT %s, d.identity_version, now() - interval '3 years' FROM datasets.v2_dataset d "
        "JOIN datasets.v2_version v ON v.dataset_id = d.dataset_id WHERE v.id = %s "
        "ON CONFLICT (dataset_id) DO UPDATE SET last_used_at = EXCLUDED.last_used_at",
        dataset,
        base,
    )
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs, expires_at) SELECT %s, %s, built_at, read_at, "
        "release, release_read_at, facts, '{}', %s::jsonb, now() + interval '1 day' "
        "FROM datasets.v2_version WHERE id = %s",
        derived,
        dataset,
        f'{{"x": "{base}"}}',
        base,
    )
    _sql(
        "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
        derived,
        dataset,
    )


@contextmanager
def schedule_copy(world: World, tmp_path: Path) -> Generator[Path]:
    """A database cloned from the world's template, made the one `connect_live` reaches, and a
    copy of the world's buckets; both are removed when the block exits."""
    name = f"{world.template}_s{uuid4().hex[:8]}"
    with live.cluster_lock() as admin:
        admin.run(f'CREATE DATABASE "{name}" TEMPLATE "{world.template}"')
    root = tmp_path / name
    shutil.copytree(world.root, root, ignore=shutil.ignore_patterns("datasets_t*"))
    previous = live._active
    live._active = name
    try:
        yield root
    finally:
        live._active = previous
        with live.cluster_lock() as admin:
            admin.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        shutil.rmtree(root, ignore_errors=True)
