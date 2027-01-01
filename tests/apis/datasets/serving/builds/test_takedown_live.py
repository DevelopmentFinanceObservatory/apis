"""Taking a v2 version down (`builds.takedown`), proving its objects tombstones, and what
publication does with a withdrawn `cv_` (`builds.publication`), against a migrated Postgres
clone with both buckets in directories."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from google.api_core.exceptions import Forbidden

from dfo_apis.datasets.identities import dataset_ids
from dfo_apis.datasets.identities.import_v1 import V2Ids
from dfo_apis.datasets.serving.builds import keeping, publication
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.serving.builds.takedown import (
    Takedown,
    TakedownRefused,
    finish_search,
    reconcile_withdrawn,
    take_down,
)
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.versions.manifests.stored_description import input_record
from dfo_apis.datasets.versions.storage.matching_versions import Matches
from dfo_apis.maintenance import takedown_command, takedown_reports, upkeep
from dfo_apis.maintenance.takedown_command import OnUnread
from dfo_apis.presentation.components.withdraw import TakedownImpact
from dfo_apis.presentation.shares.withdrawn_cards import AffectedShares
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database import write_grants
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.v2.versions import version_problem
from tests.apis.datasets.serving.builds._support import (
    BoundThread,
    DirectoryCopies,
    DirectoryObjects,
    build_deps,
    grant_for,
    publish_registered,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import (
    _built,
    _claimed,
    _dataset,
    _described,
    _descriptions,
    _sql,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_BASE = "cv_" + "a" * 32
_DERIVED = "cv_" + "b" * 32
_TWICE_DERIVED = "cv_" + "c" * 32
_REPLACEMENT = "cv_" + "d" * 32
# How long a test lets a blocked transaction sit before it releases the one holding the lock.
_BLOCKED = 0.5


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def jobs(store) -> LiveJobStore:
    return LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600)


@pytest.fixture
def buckets(tmp_path: Path) -> dict[Tier, DirectoryObjects]:
    return {tier: DirectoryObjects(tmp_path / tier.value, tier=tier.value) for tier in Tier}


def _publish(store, jobs, buckets, dataset: str, version_id: str, **fields) -> Published:
    """Publish `version_id` with one CSV in both buckets, plus a losing attempt's object in the
    working bucket."""
    name = f"{version_id}/job.1/data.csv"
    for bucket in buckets.values():
        with bucket.create(name, grant=grant_for(bucket, name), content_type="text/csv") as sink:
            sink.write(b"x")
    with buckets[Tier.working].create(
        f"{version_id}/job.0/data.csv",
        grant=grant_for(buckets[Tier.working], f"{version_id}/job.0/data.csv"),
        content_type="",
    ) as sink:
        sink.write(b"y")
    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(
            dataset,
            version_id=version_id,
            read_at=datetime.now(UTC),
            files={"csv": RecordedFile(object_name=name, bytes=1, sha256="0")},
            **fields,
        ),
        serving=None,
    )
    assert isinstance(outcome, Published) and outcome.latest
    return outcome


def _live(buckets: Mapping[Tier, DirectoryObjects]) -> dict[Tier, list[str]]:
    """The names in each bucket that are not tombstones."""
    return {tier: bucket.live_names() for tier, bucket in buckets.items()}


_EMPTY = {Tier.working: [], Tier.pinned: []}


def _withdrawals() -> list[tuple]:
    return _sql(
        "SELECT version_id, withdrawn_by, reason, replaced_by, withdrawn_at "
        "FROM datasets.withdrawal ORDER BY version_id"
    )


def _copy_version(version_id: str, *, of: str = _BASE, inputs: str = "{}") -> None:
    """Insert `version_id` as a copy of the version `of`, with no files and `inputs`."""
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs) SELECT %s, dataset_id, built_at, "
        "read_at - interval '1 hour', release, release_read_at - interval '1 hour', facts, "
        "'{}', %s::jsonb FROM datasets.v2_version WHERE id = %s",
        version_id,
        inputs,
        of,
    )


def _take_down(store, buckets, version_id: str = _BASE, **options):
    """`take_down`, and the end of a search that found no other version."""
    outcome = take_down(
        store,
        buckets,
        version_id=version_id,
        reason="licence withdrawn",
        withdrawn_by="ops",
        **options,
    )
    finish_search(store, outcome)
    return outcome


def test_a_takedown_withdraws_the_derived_chain_deletes_its_objects_and_marks_stale(
    store, jobs, buckets
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    _publish(store, jobs, buckets, derived_dataset, _DERIVED, inputs={"x": _BASE})
    # A version derived from the derived one, which is not its dataset's latest.
    _copy_version(_TWICE_DERIVED, of=_DERIVED, inputs='{"y": "' + _DERIVED + '"}')
    _copy_version(_REPLACEMENT)
    unrelated = "cv_" + "e" * 32
    with buckets[Tier.working].create(
        f"{unrelated}/job.1/data.csv",
        grant=grant_for(buckets[Tier.working], f"{unrelated}/job.1/data.csv"),
        content_type="",
    ) as sink:
        sink.write(b"z")
    with store.transaction() as tx:
        # A keep whose copy has not finished: the takedown ends its hold.
        v2.insert_hold(tx, version_id=_DERIVED, holder_kind="component", holder_id="cmp_a")

    outcome = _take_down(store, buckets, replaced_by=_REPLACEMENT)

    assert outcome.withdrawn == [_BASE, _DERIVED, _TWICE_DERIVED]
    assert sorted(outcome.stale) == sorted([base_dataset, derived_dataset])
    assert (outcome.failed, outcome.withdrawing) == ([], [])
    assert [row[:4] for row in _withdrawals()] == [
        (_BASE, "ops", "licence withdrawn", _REPLACEMENT),
        (_DERIVED, f"lineage:{_BASE}", "licence withdrawn", None),
        (_TWICE_DERIVED, f"lineage:{_BASE}", "licence withdrawn", None),
    ]
    assert _live(buckets) == {Tier.working: [f"{unrelated}/job.1/data.csv"], Tier.pinned: []}
    assert buckets[Tier.working].is_tombstone(f"{_BASE}/job.0/data.csv")
    assert _purges() == [
        (version, "admin takedown", True) for version in (_BASE, _DERIVED, _TWICE_DERIVED)
    ]
    with store.transaction() as tx:
        assert v2.live_holds(tx, _DERIVED) == []
    for dataset, latest in ((base_dataset, _BASE), (derived_dataset, _DERIVED)):
        head = _dataset(store, dataset)
        assert head.stale_at is not None
        assert head.latest_version == latest


def test_a_second_takedown_changes_nothing(store, jobs, buckets):
    deps = build_deps(store)
    dataset = register_definition(deps)
    _publish(store, jobs, buckets, dataset, _BASE)
    _copy_version(_REPLACEMENT)
    _take_down(store, buckets, replaced_by=_REPLACEMENT)
    withdrawals = _withdrawals()
    # The dataset's next build cleared the mark; a repeat must not set it again.
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL")

    again = _take_down(store, buckets, replaced_by=_REPLACEMENT)

    assert (again.withdrawn, again.already, again.stale) == ([], [_BASE], [])
    assert (again.tombstoned, again.failed) == ([], [])
    assert _withdrawals() == withdrawals
    assert _dataset(store, dataset).stale_at is None


@pytest.fixture(autouse=True)
def imports_to_no_other_id(monkeypatch) -> None:
    """The definition these tests register over a fake graph names a role no version 2 definition
    has, so a run would report it as not covered. `test_unmapped_takedown_live` tests the ids a
    definition imports to, and that report."""
    monkeypatch.setattr(
        dataset_ids, "_computed", lambda *_: V2Ids(imported=frozenset(), possible=frozenset())
    )


# The commit of the image that runs a takedown and serves.
_COMMIT = "a" * 40


def leave_rows_uncompared(monkeypatch) -> None:
    """The rows of a command count as rows of its version, and the search finds no version with one and
    leaves none unread, for a test whose files hold no frame."""
    monkeypatch.setattr(takedown_command, "rows_checked", lambda *_, **__: {})
    monkeypatch.setattr(
        takedown_command, "find_matches", lambda *_, **__: Matches(found={}, unread={}, compared=0)
    )


def stored_file(buckets: Mapping[Tier, object]) -> Callable[..., bytes]:
    """`LiveArtifactStore.get` over directories, which keep a v1 file under its digest."""

    def get(*, artifact_digest: str, tier: Tier) -> bytes:
        path = cast(DirectoryObjects, buckets[tier]).root / artifact_digest
        if not path.exists():
            raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)
        return path.read_bytes()

    return get


ROWS = (WithheldRows(version_id="", stat_var="Aid"),)
"""The rows of a command whose test is about something else."""


@pytest.fixture
def command(monkeypatch, store) -> Callable[..., tuple[int, list[dict[str, object]]]]:
    """`takedown_command` over `store` and the buckets each call names, returning its exit
    status and the lines it emitted."""
    leave_rows_uncompared(monkeypatch)
    lines: list[dict[str, object]] = []
    current: dict[Tier, object] = {}
    monkeypatch.setenv("DFO_BUILD_COMMIT", _COMMIT)
    monkeypatch.setattr(
        takedown_command,
        "MaintenanceSettings",
        lambda: SimpleNamespace(artifact_bucket_working="w", artifact_bucket_pinned="p"),
    )
    monkeypatch.setattr(takedown_command, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(takedown_command, "LiveArtifactInventory", lambda store: None)
    monkeypatch.setattr(takedown_command, "shared_pool", lambda: None)
    monkeypatch.setattr(takedown_command, "close_shared_pool", lambda: None)
    # These takedowns have no Presentation store, so nothing is drawn on their versions and no
    # share shows them.
    monkeypatch.setattr(takedown_command, "presentation_shared_pool", lambda: None)
    monkeypatch.setattr(takedown_command, "close_presentation_pool", lambda: None)
    monkeypatch.setattr(
        takedown_command,
        "withdraw_drawn_on",
        lambda *, versions, **_: TakedownImpact(tuple(versions)),
    )
    monkeypatch.setattr(takedown_command, "configured_purge", lambda: None)
    monkeypatch.setattr(takedown_command, "_purge_edge", lambda versions, edge: 0)
    monkeypatch.setattr(takedown_command, "drawn_components", lambda store, versions: 0)
    monkeypatch.setattr(takedown_reports, "_drawn_rows", lambda versions: [])
    monkeypatch.setattr(takedown_reports, "_require_presentation_user", lambda: None)
    monkeypatch.setattr(
        takedown_reports, "shares_showing", lambda store, versions: AffectedShares()
    )
    monkeypatch.setattr(takedown_reports, "old_cards_on", lambda store, versions: [])
    monkeypatch.setattr(takedown_command, "versions_shown", lambda store: {})

    def run(
        buckets: Mapping[Tier, object],
        version: str = _BASE,
        replaced_by: str | None = None,
        *,
        dry_run: bool = False,
        serving: str = _COMMIT,
        components: bool = True,
        rows: Sequence[WithheldRows] = ROWS,
        matches: int | str | None = None,
        unread: str | OnUnread | None = None,
        **options: object,
    ) -> tuple[int, list[dict[str, object]]]:
        """`matches`, a count, and `unread`, an action, stand for the approval of the list that a dry
        run names now, when it has that many matches."""
        if isinstance(matches, int) or isinstance(unread, str):
            _, planned = run(buckets, version, replaced_by, dry_run=True, rows=rows, **options)
            codes = next((each["approvals"] for each in planned if "approvals" in each), {})
            if isinstance(matches, int):
                code = codes.get("matches")
                approves = code is not None and code.startswith(f"{matches}-")
                matches = code if approves else f"{matches}-00000000"
            if isinstance(unread, str):
                unread = OnUnread(unread, codes.get("unread") or "1-00000000")
        current.clear()
        current.update(buckets)
        lines.clear()
        # Set on each call, since the `recover` fixture sets them too.
        monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", str(components))
        monkeypatch.setattr(
            takedown_command,
            "LiveArtifactStore",
            lambda buckets, inventory: SimpleNamespace(
                named_objects=current.__getitem__, get=stored_file(current)
            ),
        )
        for module in (takedown_command, takedown_reports):
            monkeypatch.setattr(
                module, "emit", lambda event, **fields: lines.append(fields | {"event": event})
            )
        status = takedown_command.takedown_command(
            version=version,
            reason="licence withdrawn",
            replaced_by=replaced_by,
            by="ops",
            serving=serving,
            dry_run=dry_run,
            rows=rows,
            matches=matches,
            unread=unread,
            **options,
        )
        return status, list(lines)

    return run


@pytest.mark.parametrize(
    ("version", "replaced_by", "setup", "error"),
    [
        pytest.param(_TWICE_DERIVED, None, None, "has no version row", id="unknown-cv"),
        pytest.param(_BASE, _REPLACEMENT, None, "has no version row", id="unknown-replacement"),
        pytest.param(_BASE, _REPLACEMENT, "withdrawn", "is withdrawn", id="withdrawn-replacement"),
        pytest.param(_BASE, _REPLACEMENT, "derived", "is derived from", id="derived-replacement"),
        pytest.param(
            _BASE, _REPLACEMENT, "taken-down", "replaced_by=None", id="new-replaced-by-on-rerun"
        ),
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_takedown_the_checks_refuse_writes_nothing_and_exits_1(
    store, jobs, buckets, command, version, replaced_by, setup, error, dry_run
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    match setup:
        case "withdrawn":
            _copy_version(_REPLACEMENT)
            with store.transaction() as tx:
                v2.insert_withdrawal(
                    tx, version_id=_REPLACEMENT, withdrawn_by="ops", reason="earlier"
                )
        case "derived":
            _copy_version(_REPLACEMENT, inputs='{"x": "' + _BASE + '"}')
        case "taken-down":
            _copy_version(_REPLACEMENT)
            _take_down(store, buckets)
            _sql("UPDATE datasets.v2_dataset SET stale_at = NULL")
    withdrawals = _withdrawals()
    names = {tier: bucket.names() for tier, bucket in buckets.items()}

    status, lines = command(buckets, version=version, replaced_by=replaced_by, dry_run=dry_run)

    assert status == 1
    assert [(line["event"], line["severity"]) for line in lines] == [
        ("datasets_maintenance_failed", "ERROR")
    ]
    assert error in str(lines[0]["error"])
    assert _withdrawals() == withdrawals
    assert _dataset(store, dataset).stale_at is None
    assert {tier: bucket.names() for tier, bucket in buckets.items()} == names


class _ForbiddenOn:
    """A bucket whose tombstone of `name` is forbidden; every other call reaches `bucket`."""

    def __init__(self, bucket: DirectoryObjects, name: str) -> None:
        self._bucket = bucket
        self._name = name
        self.bucket = bucket.bucket

    def names(self, prefix: str) -> list[str]:
        return self._bucket.names(prefix)

    def delete(self, object_name: str) -> bool:
        return self._bucket.delete(object_name)

    def is_tombstone(self, object_name: str) -> bool:
        return self._bucket.is_tombstone(object_name)

    def tombstone(self, object_name: str) -> bool:
        if object_name == self._name:
            raise Forbidden("no storage.objects.delete")
        return self._bucket.tombstone(object_name)


def test_a_failed_tombstone_is_listed_exits_1_and_a_rerun_writes_it(store, jobs, buckets, command):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    kept = f"{_BASE}/job.1/data.csv"
    failing = {
        Tier.working: buckets[Tier.working],
        Tier.pinned: _ForbiddenOn(buckets[Tier.pinned], kept),
    }

    status, lines = command(failing)

    assert status == 1
    assert lines[0]["event"] == "datasets_version_taken_down"
    assert lines[0]["severity"] == "ERROR"
    assert lines[0]["failed_writes"] == [f"pinned:{kept}"]
    assert (lines[0]["state"], lines[0]["withdrawing"]) == ("withdrawing", [_BASE])
    assert _live(buckets) == {Tier.working: [], Tier.pinned: [kept]}
    assert _purges() == []

    status, lines = command(buckets)

    assert status == 0
    assert (lines[0]["failed_writes"], lines[0]["tombstoned_objects"]) == ([], 1)
    assert (lines[0]["state"], lines[0]["withdrawing"]) == ("purged", [])
    # The pinned bucket keeps the replaced generation in soft delete for the operator.
    assert lines[0]["soft_deleted_pinned"] == [f"pinned:{kept}"]
    assert _live(buckets) == _EMPTY


def test_rows_that_no_block_could_keep_in_force_are_refused(store, jobs, buckets, command):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    command(buckets)
    # The withdrawal outlives the version's row, and no row then names its dataset.
    _sql("DELETE FROM datasets.dataset_block")
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL")
    _sql("DELETE FROM datasets.version_source")
    _sql("DELETE FROM datasets.operation")
    _sql("DELETE FROM datasets.v2_version")

    status, (line,) = command(buckets, again=True)

    assert (status, line["event"]) == (1, "datasets_maintenance_failed")
    assert "names the dataset" in line["error"]


def test_a_derived_publication_holding_the_input_lock_first_ends_withdrawn(
    store, jobs, buckets, monkeypatch
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    locked, release = threading.Event(), threading.Event()
    insert = publication.insert_file_jobs

    def paused(tx, **kwargs):
        # Inside the publication transaction, after the input lock and the version row.
        locked.set()
        assert release.wait(10)
        return insert(tx, **kwargs)

    monkeypatch.setattr(publication, "insert_file_jobs", paused)
    derived_file = f"{_DERIVED}/job.1/data.csv"
    with buckets[Tier.working].create(
        derived_file, grant=grant_for(buckets[Tier.working], derived_file), content_type="text/csv"
    ) as sink:
        sink.write(b"x")
    published: list[object] = []
    publishing = BoundThread(
        target=lambda: published.append(
            publish_registered(
                store,
                job=_claimed(jobs, derived_dataset),
                built=_built(
                    derived_dataset,
                    version_id=_DERIVED,
                    read_at=datetime.now(UTC),
                    inputs={"x": _BASE},
                    files={"csv": RecordedFile(object_name=derived_file, bytes=1, sha256="0")},
                ),
                serving=None,
            )
        )
    )
    publishing.start()
    assert locked.wait(10)
    outcomes: list[object] = []
    taking_down = BoundThread(target=lambda: outcomes.append(_take_down(store, buckets)))
    taking_down.start()
    time.sleep(_BLOCKED)
    release.set()
    publishing.join(10)
    taking_down.join(10)

    assert isinstance(published[0], Published)
    assert [row[0] for row in _withdrawals()] == [_BASE, _DERIVED]
    [taken] = outcomes
    assert isinstance(taken, Takedown) and taken.failed == []
    assert _live(buckets) == _EMPTY


def test_a_derived_publication_after_the_takedown_locked_its_input_is_refused(
    store, jobs, buckets, monkeypatch
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    job = _claimed(jobs, derived_dataset)
    locked, release = threading.Event(), threading.Event()
    mark = v2.mark_stale_where_latest

    def paused(tx, version_id, **also):
        # Inside the takedown's transaction, after the row lock and the withdrawal row.
        locked.set()
        assert release.wait(10)
        return mark(tx, version_id, **also)

    monkeypatch.setattr(v2, "mark_stale_where_latest", paused)
    outcomes: list[object] = []
    taking_down = BoundThread(target=lambda: outcomes.append(_take_down(store, buckets)))
    taking_down.start()
    assert locked.wait(10)
    published: list[object] = []
    publishing = BoundThread(
        target=lambda: published.append(
            publish_registered(
                store,
                job=job,
                built=_built(
                    derived_dataset,
                    version_id=_DERIVED,
                    read_at=datetime.now(UTC),
                    inputs={"x": _BASE},
                ),
                serving=None,
            )
        )
    )
    publishing.start()
    time.sleep(_BLOCKED)
    release.set()
    taking_down.join(10)
    publishing.join(10)

    assert isinstance(published[0], Refused)
    assert published[0].problem["code"] == "version_withdrawn"
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE id = %s", _DERIVED) == [(0,)]
    assert [row[0] for row in _withdrawals()] == [_BASE]


def test_a_refused_latest_build_of_a_withdrawn_cv_counts_as_the_check(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _sql("UPDATE datasets.v2_dataset SET checked_at = now() - interval '1 day'")
    before = _dataset(store, dataset)
    _take_down(store, buckets)

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=datetime.now(UTC)),
        serving=None,
    )

    assert isinstance(outcome, Refused)
    after = _dataset(store, dataset)
    assert after.stale_at is None
    assert before.checked_at is not None and after.checked_at is not None
    assert after.checked_at > before.checked_at
    assert after.checked_at == after.head_read_at
    assert after.latest_version == _BASE


def test_a_refused_latest_build_of_an_inherited_withdrawal_leaves_the_head(store, jobs, buckets):
    """A version that inherits its input's withdrawal says nothing about the sources a build
    of it read, so a refused `latest` build of it leaves an available head, its check and its
    stale mark as they were."""
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    other_base, head = "cv_" + "5" * 32, "cv_" + "6" * 32
    _publish(store, jobs, buckets, base_dataset, _BASE)
    _publish(store, jobs, buckets, derived_dataset, _DERIVED, inputs={"x": _BASE})
    _publish(store, jobs, buckets, base_dataset, other_base)
    _publish(store, jobs, buckets, derived_dataset, head, inputs={"x": other_base})
    _take_down(store, buckets)
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", derived_dataset)
    before = _dataset(store, derived_dataset)

    outcome = publish_registered(
        store,
        job=_claimed(jobs, derived_dataset),
        built=_built(
            derived_dataset,
            version_id=_DERIVED,
            read_at=datetime.now(UTC),
            inputs={"x": _BASE},
        ),
        serving=None,
    )

    assert isinstance(outcome, Refused)
    assert outcome.problem["code"] == "version_withdrawn"
    assert _dataset(store, derived_dataset) == before
    assert before.latest_version == head


def test_a_replaced_cv_names_its_replacement_as_next(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _copy_version(_REPLACEMENT)
    # The dataset stays open, so the build is refused for its own `cv_` and not by the block.
    _take_down(store, buckets, replaced_by=_REPLACEMENT, source_corrected=True)

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=datetime.now(UTC) + timedelta(minutes=1)),
        serving=None,
    )

    assert isinstance(outcome, Refused)
    assert outcome.problem["code"] == "version_replaced"
    assert outcome.problem["next"] == [
        {
            "method": "GET",
            "href": f"/v2/datasets/{dataset}/versions/{_REPLACEMENT}",
        }
    ]


def test_a_refresh_waiting_on_a_takedown_that_commits_is_refused(store, jobs, buckets, monkeypatch):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day'")
    files = _sql("SELECT files FROM datasets.v2_version WHERE id = %s", _BASE)
    job = _claimed(jobs, dataset)
    # The refresh uploaded its file before it publishes.
    with buckets[Tier.working].create(
        f"{_BASE}/job.2/data.csv",
        grant=grant_for(buckets[Tier.working], f"{_BASE}/job.2/data.csv"),
        content_type="",
    ) as sink:
        sink.write(b"x")
    locked, release = threading.Event(), threading.Event()
    mark = v2.mark_stale_where_latest

    def paused(tx, version_id, **also):
        # Inside the takedown's transaction, holding the version row and its withdrawal row.
        locked.set()
        assert release.wait(10)
        return mark(tx, version_id, **also)

    monkeypatch.setattr(v2, "mark_stale_where_latest", paused)
    outcomes: list[object] = []
    taking_down = BoundThread(target=lambda: outcomes.append(_take_down(store, buckets)))
    taking_down.start()
    assert locked.wait(10)
    published: list[object] = []
    publishing = BoundThread(
        target=lambda: published.append(
            publish_registered(
                store,
                job=job,
                built=_built(
                    dataset,
                    version_id=_BASE,
                    read_at=datetime.now(UTC),
                    files={
                        "csv": RecordedFile(
                            object_name=f"{_BASE}/job.2/data.csv", bytes=1, sha256="0"
                        )
                    },
                ),
                serving=None,
            )
        )
    )
    publishing.start()
    time.sleep(_BLOCKED)
    release.set()
    taking_down.join(10)
    publishing.join(10)

    assert isinstance(published[0], Refused)
    assert published[0].problem["code"] == "version_withdrawn"
    assert _sql("SELECT files FROM datasets.v2_version WHERE id = %s", _BASE) == files
    failed = jobs.get(job.id)
    assert failed is not None and failed.status == "failed"
    assert _live(buckets) == _EMPTY


def test_a_rebuild_of_an_expired_version_records_the_new_release_and_reads(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    first_read = datetime.now(UTC) - timedelta(days=40)
    publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=first_read),
        serving=None,
    )
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day'")
    second_read = datetime.now(UTC)

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(
            dataset,
            version_id=_BASE,
            read_at=second_read,
            release="e" * 64,
            release_read_at=second_read - timedelta(minutes=5),
        ),
        serving=None,
    )

    assert isinstance(outcome, Published) and outcome.refreshed
    with store.transaction() as tx:
        version = v2.get_version(tx, _BASE)
    assert version is not None
    assert (version.release, version.release_read_at, version.read_at) == (
        "e" * 64,
        second_read - timedelta(minutes=5),
        second_read,
    )


def test_a_replacement_that_cannot_be_read_leaves_next_out(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _copy_version(_REPLACEMENT)
    # The dataset stays open, so the build is refused for its own `cv_` and not by the block.
    _take_down(store, buckets, replaced_by=_REPLACEMENT, source_corrected=True)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 second' WHERE id = %s",
        _REPLACEMENT,
    )

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=datetime.now(UTC) + timedelta(minutes=1)),
        serving=None,
    )

    assert isinstance(outcome, Refused)
    assert outcome.problem["code"] == "version_replaced"
    assert "next" not in outcome.problem


def _copies(buckets: Mapping[Tier, DirectoryObjects]) -> DirectoryCopies:
    """Copies from the working bucket into the pinned bucket's directory."""
    return DirectoryCopies(buckets[Tier.working], buckets[Tier.pinned].root)


def test_a_takedown_deletes_the_copies_of_a_kept_version_and_those_a_repair_replaced(
    store, jobs, buckets
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    # The version's own file is in the working bucket alone until the keep copies it.
    buckets[Tier.pinned].delete(f"{_BASE}/job.1/data.csv")
    keeping.keep(
        store, _copies(buckets), version_id=_BASE, holder=keeping.Holder("component", "cmp_a")
    )
    old, new = f"{_BASE}/job.1/data.csv", f"{_BASE}/job.2/data.csv"
    assert buckets[Tier.pinned].names() == [old]
    working = buckets[Tier.working]
    with working.create(new, grant=grant_for(working, new), content_type="text/csv") as sink:
        sink.write(b"z")
    repaired = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(
            dataset,
            version_id=_BASE,
            read_at=datetime.now(UTC),
            files={"csv": RecordedFile(object_name=new, bytes=1, sha256="1")},
        ),
        serving=None,
        copies=_copies(buckets),
        lost={"csv": RecordedFile(object_name=old, bytes=1, sha256="0")},
    )
    assert isinstance(repaired, Published) and repaired.repaired
    assert buckets[Tier.pinned].live_names() == [old, new]

    outcome = _take_down(store, buckets)

    assert outcome.failed == []
    assert _live(buckets) == _EMPTY
    assert buckets[Tier.pinned].names() == [old, new]


@pytest.fixture
def recover(monkeypatch, store, jobs) -> Callable[..., tuple[int, list[dict[str, object]]]]:
    """`run_recover` over `store`, `jobs` and the buckets each call names, returning its
    failure count and the lines it emitted."""
    lines: list[dict[str, object]] = []

    class _Artifacts:
        def __init__(self, buckets: Mapping[Tier, DirectoryObjects]) -> None:
            self._buckets = buckets

        def named_objects(self, tier: Tier) -> DirectoryObjects:
            return self._buckets[tier]

        def named_copies(self, *, source: Tier, target: Tier) -> DirectoryCopies:
            return DirectoryCopies(self._buckets[source], self._buckets[target].root)

    def run(buckets: Mapping[Tier, DirectoryObjects]) -> tuple[int, list[dict[str, object]]]:
        lines.clear()
        monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "false")
        # These tests hold only the Dataset store, whatever the caller's environment names.
        monkeypatch.delenv("PRESENTATION_STORE_RUNTIME_DB_USER", raising=False)
        monkeypatch.setattr(upkeep, "LiveArtifactStore", _Artifacts)
        monkeypatch.setattr(
            upkeep, "emit", lambda event, **fields: lines.append(fields | {"event": event})
        )
        failures = upkeep.run_recover(
            store=store,
            artifact_store=_Artifacts(buckets),  # ty: ignore[invalid-argument-type]
            task_client=FakeTaskClient(),
            job_store=jobs,
        )
        return failures, [line for line in lines if line["event"] != "datasets_recovered"]

    return run


def _purges() -> list[tuple]:
    return _sql(
        "SELECT version_id, verified_by, listed_at >= withdrawn_at "
        "FROM datasets.withdrawal_purge ORDER BY version_id"
    )


def _register(
    store, version_id: str, tier: write_grants.WriteTier, name: str, *, inputs: tuple[str, ...] = ()
) -> WriteGrant:
    """Register `name` as a writer does, and return its grant."""
    with store.transaction() as tx:
        grant = write_grants.register(tx, version_id, tier, [name], inputs=inputs)
    assert isinstance(grant, WriteGrant)
    return grant


def test_an_upload_in_flight_at_the_takedown_fails_when_it_finalises(store, jobs, buckets, recover):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    name = f"{_BASE}/job.2/data.xlsx"
    grant = _register(store, _BASE, "working", name)

    # The writer registered and started its upload, and stalls; the takedown runs to the end.
    with (
        pytest.raises(ObjectNameTaken),
        buckets[Tier.working].create(name, grant=grant, content_type="") as sink,
    ):
        sink.write(b"late bytes")
        outcome = _take_down(store, buckets)
        assert (outcome.withdrawing, outcome.failed) == ([], [])
        assert _purges() == [(_BASE, "admin takedown", True)]

    assert buckets[Tier.working].is_tombstone(name)
    assert _live(buckets) == _EMPTY
    assert recover(buckets) == (0, [])


def test_a_copy_in_flight_at_the_takedown_fails_and_the_keep_ends_withdrawn(
    store, jobs, buckets, recover
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    name = f"{_BASE}/job.1/data.csv"
    buckets[Tier.pinned].delete(name)
    copies = _copies(buckets)
    copy = copies.copy

    def taken_down_mid_copy(object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        # The keep registered the name; the takedown commits and tombstones it before the
        # copy's object lands in the pinned bucket.
        outcome = _take_down(store, buckets)
        assert outcome.withdrawn == [_BASE]
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    copies.copy = taken_down_mid_copy

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(store, copies, version_id=_BASE, holder=keeping.Holder("component", "cmp_a"))

    with store.transaction() as tx:
        version = v2.get_version(tx, _BASE)
        assert v2.live_holds(tx, _BASE) == []
    assert version is not None and version.kept_at is None
    assert buckets[Tier.pinned].is_tombstone(name)
    assert _live(buckets) == _EMPTY
    assert recover(buckets) == (0, [])


def test_a_registration_committing_while_the_takedown_waits_is_tombstoned(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    name = f"{_BASE}/job.2/data.xlsx"
    registered, release = threading.Event(), threading.Event()
    grants: list[object] = []

    def register() -> None:
        with store.transaction() as tx:
            grants.append(write_grants.register(tx, _BASE, "working", [name]))
            registered.set()
            assert release.wait(10)

    registering = BoundThread(target=register)
    registering.start()
    assert registered.wait(10)
    outcomes: list[object] = []
    taking_down = BoundThread(target=lambda: outcomes.append(_take_down(store, buckets)))
    taking_down.start()
    time.sleep(_BLOCKED)
    release.set()
    registering.join(10)
    taking_down.join(10)

    [grant] = grants
    assert isinstance(grant, WriteGrant)
    assert buckets[Tier.working].is_tombstone(name)
    with (
        pytest.raises(ObjectNameTaken),
        buckets[Tier.working].create(name, grant=grant, content_type="") as sink,
    ):
        sink.write(b"late")
    assert _purges() == [(_BASE, "admin takedown", True)]


def test_registered_names_are_tombstoned_unwritten_and_under_a_derived_attempt(
    store, jobs, buckets
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    unwritten = f"{_BASE}/job.2/data.xlsx"
    _register(store, _BASE, "working", unwritten)
    # A derived attempt with no version row: one registered pinned copy that landed, and an
    # object no registration names, which the listing of its prefix finds.
    attempt = "cv_" + "9" * 32
    copied = f"{attempt}/job.1/data.csv"
    grant = _register(store, attempt, "pinned", copied, inputs=(_BASE,))
    with buckets[Tier.pinned].create(copied, grant=grant, content_type="") as sink:
        sink.write(b"derived")
    stray = f"{attempt}/job.0/data.csv"
    with buckets[Tier.working].create(
        stray, grant=grant_for(buckets[Tier.working], stray), content_type=""
    ) as sink:
        sink.write(b"stray")

    outcome = _take_down(store, buckets)

    assert outcome.withdrawn == [_BASE]
    assert buckets[Tier.working].is_tombstone(unwritten)
    assert buckets[Tier.pinned].is_tombstone(copied)
    assert buckets[Tier.working].is_tombstone(stray)
    assert outcome.soft_deleted == [f"pinned:{copied}", f"pinned:{_BASE}/job.1/data.csv"]
    assert _live(buckets) == _EMPTY
    assert _purges() == [(_BASE, "admin takedown", True)]


def test_a_registered_name_with_no_tombstone_leaves_the_version_unpurged(
    store, jobs, buckets, recover
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    unwritten = f"{_BASE}/job.2/data.xlsx"
    _register(store, _BASE, "working", unwritten)
    failing = {
        Tier.working: _ForbiddenOn(buckets[Tier.working], unwritten),
        Tier.pinned: buckets[Tier.pinned],
    }

    outcome = _take_down(store, failing)

    # Every listed object is a tombstone; the registered name has none.
    assert _live(buckets) == _EMPTY
    assert outcome.failed == [f"working:{unwritten}"]
    assert outcome.withdrawing == [_BASE]
    assert _purges() == []

    failures, lines = recover(buckets)

    assert failures == 0
    assert [(line["event"], line["severity"], line["versions"]) for line in lines] == [
        ("datasets_withdrawals_unpurged", "WARNING", [_BASE])
    ]
    assert lines[0]["overdue"] == []
    assert _purges() == []

    _sql(
        "UPDATE datasets.withdrawal SET withdrawn_at = withdrawn_at - interval '25 hours' "
        "WHERE version_id = %s",
        _BASE,
    )
    failures, lines = recover(buckets)

    assert failures == 1
    assert [(line["event"], line["severity"], line["overdue"]) for line in lines] == [
        ("datasets_withdrawals_unpurged", "ERROR", [_BASE])
    ]
    assert _purges() == []


def test_a_purge_needs_every_bucket(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    working = {Tier.working: buckets[Tier.working]}

    with pytest.raises(ValueError, match="pinned"):
        _take_down(store, working)
    # The `lineage:` prefix marks an inherited withdrawal, so no operator takes it.
    with pytest.raises(ValueError, match="another one brought"):
        take_down(store, buckets, version_id=_BASE, reason="r", withdrawn_by=f"lineage:{_BASE}")
    assert _withdrawals() == []

    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=_BASE, withdrawn_by="ops", reason="licence")
    with pytest.raises(ValueError, match="pinned"):
        reconcile_withdrawn(store, working, tombstone=True, verified_by="test")
    assert _purges() == []


def test_a_takedown_killed_inside_its_transaction_writes_nothing_and_a_rerun_withdraws_the_tree(
    store, jobs, buckets, recover, monkeypatch
):
    """Takedown withdraws the named version and every version derived from it in one
    transaction, so a process killed inside it leaves no withdrawal, and a rerun withdraws
    the whole tree at once."""
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    _publish(store, jobs, buckets, derived_dataset, _DERIVED, inputs={"x": _BASE})
    _copy_version(_TWICE_DERIVED, of=_DERIVED, inputs='{"y": "' + _DERIVED + '"}')
    release = v2.release_unkept_holds

    def killed_at_the_derived(tx, version_id):
        if version_id == _DERIVED:
            raise RuntimeError("process killed")
        return release(tx, version_id)

    monkeypatch.setattr(v2, "release_unkept_holds", killed_at_the_derived)
    with pytest.raises(RuntimeError):
        _take_down(store, buckets)
    monkeypatch.setattr(v2, "release_unkept_holds", release)

    assert _withdrawals() == []

    rerun = _take_down(store, buckets)

    assert (rerun.withdrawn, rerun.already) == ([_BASE, _DERIVED, _TWICE_DERIVED], [])
    # From the commit of the named version's withdrawal, every version derived from it reads
    # as withdrawn, and a build over one of them is refused.
    with store.transaction() as tx:
        problems = [
            version_problem(
                tx, dataset_id=derived_dataset, version_id=v, version=v2.get_version(tx, v)
            )
            for v in (_DERIVED, _TWICE_DERIVED)
        ]
        listed = v2.list_versions(tx, derived_dataset, limit=10)
    assert [(p.code, p.detail) for p in problems if p is not None] == [
        ("version_withdrawn", f"Version {_DERIVED} was withdrawn."),
        ("version_withdrawn", f"Version {_TWICE_DERIVED} was withdrawn."),
    ]
    assert listed == []
    grandchild = publish_registered(
        store,
        job=_claimed(jobs, derived_dataset),
        built=_built(
            derived_dataset,
            version_id="cv_" + "e" * 32,
            read_at=datetime.now(UTC),
            inputs={"y": _DERIVED},
        ),
        serving=None,
    )
    assert isinstance(grandchild, Refused)
    assert grandchild.problem["code"] == "version_withdrawn"
    assert _live(buckets) == _EMPTY
    assert _purges() == [
        (version, "admin takedown", True) for version in (_BASE, _DERIVED, _TWICE_DERIVED)
    ]
    assert recover(buckets) == (0, [])


def test_a_takedown_waiting_past_its_time_limit_writes_nothing_and_a_rerun_withdraws_the_tree(
    store, jobs, buckets, command
):
    """The takedown's transaction is bounded as a whole, a row lock after the retention lock
    included: a version row another transaction holds fails the run within the limit, with
    nothing written and the lock named, and a rerun after the holder ends goes on."""
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    _publish(store, jobs, buckets, derived_dataset, _DERIVED, inputs={"x": _BASE})
    holder = connect_live()
    try:
        holder.cursor().execute(
            "SELECT id FROM datasets.v2_version WHERE id = %s FOR UPDATE", (_DERIVED,)
        )
        started = time.monotonic()
        status, lines = command(buckets, time_limit=1)
        waited = time.monotonic() - started
    finally:
        holder.rollback()
        holder.close()

    assert status == 1
    assert [(line["event"], line["severity"]) for line in lines] == [
        ("datasets_maintenance_failed", "ERROR")
    ]
    assert str(lines[0]["waited_on"]).startswith("the version rows of ")
    assert _DERIVED in str(lines[0]["waited_on"])
    assert waited < 10
    assert _withdrawals() == []

    rerun = _take_down(store, buckets)

    assert rerun.withdrawn == [_BASE, _DERIVED]


def test_a_takedown_locks_the_closure_s_dataset_rows_in_id_order(store, jobs, buckets):
    """Route 5 and the daily delete take dataset rows in `dataset_id` order, and so does the
    takedown's stale mark: a transaction holding the lower dataset row that then takes the
    higher one commits while the takedown waits, where the order of the closure's versions
    would deadlock the two."""
    deps = build_deps(store)
    low, high = sorted(
        [register_definition(deps), register_definition(deps, window={"kind": "latest"})]
    )
    # The root's head is in the higher dataset, so the closure's order takes it first.
    _publish(store, jobs, buckets, high, _BASE)
    _publish(store, jobs, buckets, low, _DERIVED, inputs={"x": _BASE})
    holder = connect_live()
    outcomes: list[object] = []
    try:
        cursor = holder.cursor()
        cursor.execute(
            "UPDATE datasets.v2_dataset SET last_used_at = now() WHERE dataset_id = %s", (low,)
        )
        taking_down = BoundThread(
            target=lambda: outcomes.append(_take_down(store, buckets)), daemon=True
        )
        taking_down.start()
        deadline = time.monotonic() + 10
        while not _sql("SELECT 1 FROM pg_locks WHERE NOT granted LIMIT 1"):
            assert time.monotonic() < deadline, "the takedown never waited on the dataset row"
            time.sleep(0.02)
        cursor.execute(
            "UPDATE datasets.v2_dataset SET last_used_at = now() WHERE dataset_id = %s", (high,)
        )
        holder.commit()
    finally:
        holder.rollback()
        holder.close()
    taking_down.join(30)

    assert len(outcomes) == 1 and not isinstance(outcomes[0], BaseException)
    assert sorted(outcomes[0].stale) == [low, high]


@pytest.mark.parametrize(
    "takedown_first", [True, False], ids=["takedown-first", "publication-first"]
)
def test_a_takedown_and_a_publication_reading_a_derived_id_below_its_input_both_commit(
    store, jobs, buckets, monkeypatch, takedown_first
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    # The input sorts above the version derived from it, so a publication reading both locks
    # the derived row first.
    base, derived, reader = "cv_" + "e" * 32, _DERIVED, _TWICE_DERIVED
    _publish(store, jobs, buckets, base_dataset, base)
    _copy_version(derived, of=base, inputs='{"x": "' + base + '"}')
    job = _claimed(jobs, derived_dataset)
    locked, release = threading.Event(), threading.Event()
    if takedown_first:
        mark = v2.mark_stale_where_latest

        def paused_takedown(tx, version_id, **also):
            # Inside the named version's transaction, holding its row lock.
            locked.set()
            assert release.wait(10)
            return mark(tx, version_id, **also)

        monkeypatch.setattr(v2, "mark_stale_where_latest", paused_takedown)
    else:
        insert = publication.insert_file_jobs

        def paused_publication(tx, **kwargs):
            # Inside the publication transaction, holding both input rows `FOR SHARE`.
            locked.set()
            assert release.wait(10)
            return insert(tx, **kwargs)

        monkeypatch.setattr(publication, "insert_file_jobs", paused_publication)
    outcomes: dict[str, object] = {}

    def run(key: str, call: Callable[[], object]) -> None:
        try:
            outcomes[key] = call()
        except Exception as exc:
            outcomes[key] = exc

    taking_down = BoundThread(
        target=run, args=("takedown", lambda: _take_down(store, buckets, version_id=base))
    )
    publishing = BoundThread(
        target=run,
        args=(
            "publication",
            lambda: publish_registered(
                store,
                job=job,
                built=_built(
                    derived_dataset,
                    version_id=reader,
                    read_at=datetime.now(UTC),
                    inputs={"x": base, "y": derived},
                ),
                serving=None,
            ),
        ),
    )
    first, second = (taking_down, publishing) if takedown_first else (publishing, taking_down)
    first.start()
    assert locked.wait(10)
    second.start()
    time.sleep(_BLOCKED)
    release.set()
    first.join(20)
    second.join(20)

    assert isinstance(outcomes["takedown"], Takedown), outcomes["takedown"]
    published = outcomes["publication"]
    withdrawn = [row[0] for row in _withdrawals()]
    if takedown_first:
        assert isinstance(published, Refused) and published.problem["code"] == "version_withdrawn"
        assert withdrawn == sorted([base, derived])
    else:
        assert isinstance(published, Published)
        assert withdrawn == sorted([base, derived, reader])


@pytest.mark.parametrize("tier", list(Tier))
def test_an_unregistered_write_under_a_purged_version_fails_recover_until_a_rerun(
    store, jobs, buckets, recover, command, tier
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)

    status, lines = command(buckets)

    assert (status, lines[0]["state"]) == (0, "purged")
    assert _purges() == [(_BASE, "admin takedown", True)]
    assert recover(buckets) == (0, [])
    # An instance of an older image writes with no registration after the purge.
    late = f"{_BASE}/job.2/data.csv"
    with buckets[tier].create(late, grant=grant_for(buckets[tier], late), content_type="") as sink:
        sink.write(b"late")

    failures, lines = recover(buckets)

    assert failures == 1
    assert [(line["event"], line["severity"]) for line in lines] == [
        ("datasets_withdrawn_objects_found", "ERROR")
    ]
    assert (lines[0]["versions"], lines[0]["objects"]) == ([_BASE], [f"{tier.value}:{late}"])

    status, lines = command(buckets)

    assert (status, lines[0]["state"], lines[0]["tombstoned_objects"]) == (0, "purged", 1)
    assert recover(buckets) == (0, [])


def test_a_rerun_tombstones_a_late_object_of_a_withdrawn_version_whose_row_is_gone(
    store, jobs, buckets, recover
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _take_down(store, buckets)
    late = f"{_BASE}/job.2/data.csv"
    with buckets[Tier.pinned].create(
        late, grant=grant_for(buckets[Tier.pinned], late), content_type="text/csv"
    ) as sink:
        sink.write(b"late")
    # The row is gone, as retention deletes it; the withdrawal stays for good.
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL WHERE dataset_id = %s", dataset)
    _sql("UPDATE datasets.operation SET result_version = NULL WHERE result_version = %s", _BASE)
    _sql("DELETE FROM datasets.version_source WHERE version_id = %s", _BASE)
    _sql("DELETE FROM datasets.hold WHERE version_id = %s", _BASE)
    _sql("DELETE FROM datasets.v2_version WHERE id = %s", _BASE)
    withdrawals = _withdrawals()

    failures, found = recover(buckets)

    assert failures == 1
    assert "row is gone" in str(found[0]["action"])

    rerun = _take_down(store, buckets)

    assert (rerun.withdrawn, rerun.already, rerun.stale) == ([], [_BASE], [])
    assert (rerun.tombstoned, rerun.failed) == ([f"pinned:{late}"], [])
    assert _withdrawals() == withdrawals
    assert recover(buckets) == (0, [])


def test_a_rerun_after_its_replacement_was_withdrawn_resumes_and_another_is_refused(
    store, jobs, buckets
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _copy_version(_REPLACEMENT)
    other = "cv_" + "e" * 32
    _copy_version(other)
    _take_down(store, buckets, replaced_by=_REPLACEMENT)
    _take_down(store, buckets, version_id=_REPLACEMENT)
    late = f"{_BASE}/job.3/data.csv"
    with buckets[Tier.working].create(
        late, grant=grant_for(buckets[Tier.working], late), content_type=""
    ) as sink:
        sink.write(b"late")

    resumed = _take_down(store, buckets, replaced_by=_REPLACEMENT)

    assert (resumed.withdrawn, resumed.already) == ([], [_BASE])
    assert resumed.tombstoned == [f"working:{late}"]
    with pytest.raises(TakedownRefused, match=f"replaced_by={_REPLACEMENT}"):
        _take_down(store, buckets, replaced_by=other)
    assert _withdrawals()[0][:4] == (_BASE, "ops", "licence withdrawn", _REPLACEMENT)


def test_two_takedowns_naming_other_replacements_one_wins_and_the_other_names_it(
    store, jobs, buckets, monkeypatch
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _copy_version(_REPLACEMENT)
    other = "cv_" + "e" * 32
    _copy_version(other)
    locked, release = threading.Event(), threading.Event()
    mark = v2.mark_stale_where_latest

    def paused(tx, version_id, **also):
        # Inside the first takedown's transaction, after it inserted the withdrawal.
        locked.set()
        assert release.wait(10)
        return mark(tx, version_id, **also)

    monkeypatch.setattr(v2, "mark_stale_where_latest", paused)
    outcomes: dict[str, object] = {}

    def run(replaced_by: str) -> None:
        try:
            outcomes[replaced_by] = _take_down(store, buckets, replaced_by=replaced_by)
        except TakedownRefused as exc:
            outcomes[replaced_by] = exc

    first = BoundThread(target=run, args=(_REPLACEMENT,))
    first.start()
    assert locked.wait(10)
    second = BoundThread(target=run, args=(other,))
    second.start()
    time.sleep(_BLOCKED)
    release.set()
    first.join(10)
    second.join(10)

    assert isinstance(outcomes[_REPLACEMENT], Takedown)
    assert isinstance(outcomes[other], TakedownRefused)
    assert f"replaced_by={_REPLACEMENT}" in str(outcomes[other])
    assert [(row[0], row[3]) for row in _withdrawals()] == [(_BASE, _REPLACEMENT)]


def test_the_database_refuses_a_purge_row_listed_before_the_withdrawal(store, jobs, buckets):
    from dfo_apis.stores.database import withdrawals

    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=_BASE, withdrawn_by="ops", reason="licence")
    [(withdrawn_at,)] = _sql("SELECT withdrawn_at FROM datasets.withdrawal")

    with pytest.raises(Exception, match="withdrawal_purge"), store.transaction() as tx:
        withdrawals.insert_purge(
            tx,
            version_id=_BASE,
            withdrawn_at=withdrawn_at,
            listed_at=withdrawn_at - timedelta(seconds=1),
            verified_by="test",
        )


def test_a_failed_listing_writes_no_purge_row(store, jobs, buckets, recover):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)

    class _Unlistable(DirectoryObjects):
        def names(self, prefix: str = "") -> list[str]:
            raise Forbidden("no storage.objects.list")

    unlistable = {
        Tier.working: buckets[Tier.working],
        Tier.pinned: _Unlistable(buckets[Tier.pinned].root, tier="pinned"),
    }

    outcome = _take_down(store, unlistable)

    assert f"pinned:{_BASE}/" in outcome.failed
    assert outcome.withdrawing == [_BASE]
    failures, lines = recover(unlistable)
    assert failures == 1
    assert lines[0]["failed_listings"] == [f"pinned:{_BASE}/"]
    assert _purges() == []


def test_a_takedown_takes_the_figures_out_of_the_facts(store, jobs, buckets, command):
    """The row of a withdrawn version stays for good, and the reason can be a licence."""
    dataset = register_definition(build_deps(store))
    for version in (_BASE, _REPLACEMENT):
        _publish(store, jobs, buckets, dataset, version)
    figures = {"preview": [{"value": 1}], "series": [{"latest": 1}], "sentence": "It is 1."}
    _sql("UPDATE datasets.v2_version SET facts = facts || %s::jsonb", json.dumps(figures))
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(jsonb_set(facts, "
        """'{build,names}', '{"a": "b"}'), '{build,units}', '[{"stat_var": "a"}]')"""
    )

    for dry_run, kept in ((True, {_BASE, _REPLACEMENT}), (False, {_REPLACEMENT})):
        command(buckets, dry_run=dry_run)
        for words in ("names", "units"):
            rows = _sql("SELECT id FROM datasets.v2_version WHERE facts -> 'build' ? %s", words)
            assert {version for (version,) in rows} == kept
        for fact in figures:
            rows = _sql("SELECT id FROM datasets.v2_version WHERE facts ? %s", fact)
            assert {version for (version,) in rows} == kept
    [(facts,)] = _sql(
        "SELECT facts ->> 'rows_sha256' FROM datasets.v2_version WHERE id = %s", _BASE
    )
    assert facts


def test_a_takedown_drops_the_description_of_every_version_over_the_withdrawn_one(
    store, jobs, buckets, command
):
    """The description of a calculation names the base datasets under it, at any depth."""
    deps = build_deps(store)
    base, over, twice, other = (
        register_definition(deps, window=window)
        for window in (
            {"kind": "all"},
            {"kind": "latest"},
            {"kind": "range", "start_year": 2001},
            {"kind": "range", "start_year": 2002},
        )
    )
    described = _described(base, _BASE, "Secret figures")
    under = input_record(described.record)
    chain = {
        _BASE: (base, {}, described),
        _DERIVED: (over, {"x": _BASE}, _described(over, _DERIVED, "A sum", under)),
        _TWICE_DERIVED: (
            twice,
            {"y": _DERIVED},
            _described(twice, _TWICE_DERIVED, "A share of a sum", under),
        ),
        _REPLACEMENT: (other, {}, _described(other, _REPLACEMENT, "Sound figures")),
    }
    for version, (dataset, inputs, description) in chain.items():
        _publish(store, jobs, buckets, dataset, version, inputs=inputs, description=description)
    named = "SELECT id FROM datasets.v2_version WHERE description::text LIKE %s ORDER BY id"
    assert [version for (version,) in _sql(named, "%Secret figures%")] == list(chain)[:3]
    assert set(_descriptions(store, *chain)) == set(chain)

    command(buckets, dry_run=False)

    assert set(_descriptions(store, *chain)) == {_REPLACEMENT}
    kept = _sql("SELECT id FROM datasets.v2_version WHERE description IS NOT NULL")
    assert kept == [(_REPLACEMENT,)]
    for word in ("Secret figures", base, _BASE):
        assert _sql(named, f"%{word}%") == []

    # A build of the withdrawn rows fills none of them again.
    for version in list(chain)[:3]:
        dataset, inputs, description = chain[version]
        built = _built(
            dataset,
            version_id=version,
            read_at=datetime.now(UTC),
            inputs=inputs,
            description=description,
        )
        refused = publish_registered(store, job=_claimed(jobs, dataset), built=built, serving=None)
        assert isinstance(refused, Refused)
    assert _sql("SELECT id FROM datasets.v2_version WHERE description IS NOT NULL") == kept


def test_no_description_of_a_withdrawn_version_is_read(store, jobs, buckets):
    """An image without the column withdraws a version and leaves its description."""
    dataset = register_definition(build_deps(store))
    _publish(
        store, jobs, buckets, dataset, _BASE, description=_described(dataset, _BASE, "A title")
    )
    assert set(_descriptions(store, _BASE)) == {_BASE}

    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=_BASE, withdrawn_by="ops", reason="r")

    assert _descriptions(store, _BASE) == {}
