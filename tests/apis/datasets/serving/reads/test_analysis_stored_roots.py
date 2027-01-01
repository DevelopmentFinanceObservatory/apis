"""`POST /api/datasets/analysis` with `latest: "stored"` over `LiveRootSource`: each root reads
the version its dataset's stored head names, from records alone, keyed as the pinned request
naming that version (the 0.6.0 client's, a cut version pinned from a head GET) is keyed.

The fixture is `test_analysis_cut_sums`'s: a flow dataset of two StatVars on one summable axis,
whose providers are France and the DAC total, minted bare and with the party-totals cut, so the
head names the raw version and the cut is a version of its own recorded from it."""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import dfo_client_contract.analysis_summary as analysis_summary
import httpx
import pytest
from dfo_client_contract.analysis_summary import envelope_kind

import dfo_apis.datasets.analysis.roots.source as analysis_roots
import dfo_apis.datasets.analysis.runner.requests as analysis
import dfo_apis.datasets.doors.computed.analysis as analysis_door
import dfo_apis.datasets.doors.computed.derived as derived_door
import dfo_apis.datasets.models.manifest as manifest_models
import dfo_apis.datasets.serving.reads.frame_rendering as current
from dfo_analysis_engine.run import checked_calls
from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.roots import heads as roots_heads
from dfo_apis.datasets.analysis.roots import version_facts
from dfo_apis.datasets.analysis.runner import computing
from dfo_apis.datasets.analysis.runner import runtime as analysis_runtime
from dfo_apis.datasets.doors.computed import analysis_routes
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.models.manifest import DERIVED_JUDGED, FactsKey, facts_row
from dfo_apis.datasets.render.bundle import stored_artifact_entry
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.heads import head_freshness
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.renewal import RENEW_MARKER
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreatePool
from dfo_apis.datasets.serving.reads import serve
from dfo_apis.datasets.serving.reads.move_facts_refill import (
    RefillOutcome,
    RefillTarget,
    queue_served_refills,
    refill_due,
    refill_move_facts,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.manifests import contributors
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.datasets.wire.records.versions import SubjectHead
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.database import withdrawals
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.timings import count
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._operation_fixture import _operation
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
    block_dataset,
)
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_definition_door_currency import _PAST_INTERVAL
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.test_analysis_cut_sums import (
    _BARE,
    _CSV,
    _IDENTITY,
    _code_index,
    _coverage_service,
    _graph,
    _mint,
)
from tests.apis.datasets.test_legacy_renew_on_read import _answer_frame, _renewals
from tests.apis.datasets.test_renew_on_read import _INSIDE_THE_MARGIN

_PATH = "/api/datasets/analysis"
_CUT = {"without_party_totals": True}
# A rank by provider sums the root's two StatVars; an aggregate that groups by `stat_var`
# reads the cut root unsummed.
_SUMMED = {"verb": "rank", "arguments": {"rank_by": ["provider"], "aggregation": "sum"}}
_UNSUMMED = {
    "verb": "aggregate",
    "arguments": {"group_by": ["time_period", "stat_var"], "aggregation": "sum"},
}


def _count_transactions(monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    """Add each transaction of `store` to the call's `db_transactions` count, as
    `LiveDatasetStore` does."""
    transaction = store.transaction

    @contextmanager
    def counted(**kwargs: Any) -> Iterator[Any]:
        count("db_transactions")
        with transaction(**kwargs) as tx:
            yield tx

    monkeypatch.setattr(store, "transaction", counted)


def _state_revocations(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the rig's heads state whether their version is revoked, as `LiveHeadStore` reads it."""
    read_head = rig.heads.read_head

    def stated(subject_id: str) -> SubjectHead | None:
        head = read_head(subject_id)
        if head is None:
            return None
        with rig.store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT 1 AS revoked FROM datasets.version_revocation "
                "WHERE subject_id = %s AND content_version = %s",
                (subject_id, head.content_version),
            )
        return dataclasses.replace(head, revoked=row is not None)

    monkeypatch.setattr(rig.heads, "read_head", stated)


class _Rig:
    """The fixture dataset minted bare and cut, and the client, stores and doubles over it.
    With `counted`, every transaction of the version and spec stores counts on the call's
    `db_transactions` (`_count_transactions`)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, counted: bool = False) -> None:
        self.store = FakeVersionRecordDatasetStore()
        definitions = FakeDatasetStore()
        if counted:
            _count_transactions(monkeypatch, self.store)
            _count_transactions(monkeypatch, definitions)
        self.heads = _FakeHeadStore()
        self.tasks = FakeTaskClient()
        # The pool the lifespan would build, held so a test waits for the head checks' task
        # creates a stored read hands off.
        self.task_creates = TaskCreatePool()
        self.operations = LiveOperationStore(store=self.store)
        self.artifacts = _InventoryRecordingArtifactStore(
            inventory=LiveArtifactInventory(store=self.store)
        )
        self.client = _client(
            graph=_graph(),
            store=definitions,
            artifact_store=self.artifacts,
            sdmx_transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    text=_CSV,
                    headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
                )
            ),
            version_store=self.store,
            code_index=_code_index(),
            coverage=_coverage_service(),
            head_writer=self.heads,
            recipe_store=LiveRecipeStore(store=self.store),
            version_lister=LiveVersionLister(store=self.store),
            operation_store=self.operations,
            task_client=self.tasks,
            task_creates=self.task_creates,
        )
        self.spec_id = recompute_identity(_IDENTITY).spec_id
        sidecar = {"schema_version": 1, "spec_id": self.spec_id, "identity": _IDENTITY}
        self.raw = _mint(self.client, spec_id=self.spec_id, sidecar=sidecar, options=_BARE)[
            "content_version"
        ]
        self.cut = _mint(
            self.client, spec_id=self.spec_id, sidecar=sidecar, options={**_BARE, **_CUT}
        )["content_version"]
        assert self.cut != self.raw
        self.keys: list[str] = []
        prepare = analysis_door.prepare_analysis

        def keyed(*args: Any, **kwargs: Any) -> Any:
            prepared = prepare(*args, **kwargs)
            self.keys.append(prepared.key)
            return prepared

        monkeypatch.setattr(analysis_door, "prepare_analysis", keyed)
        monkeypatch.setattr(analysis_routes, "prepare_analysis", keyed)
        self.renders = 0
        render = current.render_stored_rendering

        def counted(*args: Any, **kwargs: Any) -> Any:
            self.renders += 1
            return render(*args, **kwargs)

        monkeypatch.setattr(current, "render_stored_rendering", counted)

    def pinned(self, step: dict[str, Any]) -> httpx.Response:
        """The 0.6.0 client's post: the cut version a head GET in the cut rendering answered,
        pinned, with `latest` false."""
        root = {"spec_id": self.spec_id, "content_version": self.cut, "rendering": _CUT}
        return self.client.post(_PATH, json={"tree": {**step, "inputs": {"data": root}}})

    def stored(self, step: dict[str, Any], **members: Any) -> httpx.Response:
        root = {"spec_id": self.spec_id, "rendering": _CUT}
        return self.client.post(
            _PATH,
            json={"tree": {**step, "inputs": {"data": root}}, "latest": "stored", **members},
        )

    def age_rendered_files(self) -> None:
        """Age the frame-layout files of every version rendered from the raw version, the cut
        and any sum, past working retention, as when they are gone; their records and links
        stand."""
        with self.store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT content_version FROM datasets.version_record "
                "WHERE subject_id = %s AND content_version != %s",
                (self.spec_id, self.raw),
            )
        reader = LiveSnapshotReader(store=self.store, facts_stamp=EVERY_FACTS_ROW)
        files = [
            location.artifact_digest
            for row in rows
            for location in reader.read_artifact_locations(
                self.spec_id, str(row["content_version"])
            )
            if location.rendering.get("layout") == "frame"
        ]
        assert files
        with self.store.transaction() as tx:
            for digest in files:
                tx.execute(
                    "UPDATE datasets.artifact_location SET stored_at = %s "
                    "WHERE artifact_digest = %s",
                    ("2000-01-01T00:00:00+00:00", digest),
                )

    def version_count(self) -> int:
        with self.store.transaction() as tx:
            row = tx.fetch_one("SELECT COUNT(*) AS n FROM datasets.version_record", ())
        assert row is not None
        return int(str(row["n"]))


@pytest.mark.parametrize("step", [_SUMMED, _UNSUMMED], ids=["summed", "unsummed-cut"])
def test_a_stored_request_shares_the_pinned_cut_requests_key_and_answer(
    monkeypatch: pytest.MonkeyPatch, step: dict[str, Any]
) -> None:
    rig = _Rig(monkeypatch)
    pinned = rig.pinned(step)
    versions, renders = rig.version_count(), rig.renders
    stored = rig.stored(step)

    assert pinned.status_code == 200, pinned.text
    assert stored.status_code == 200, stored.text
    (pinned_key, stored_key) = rig.keys
    assert stored_key == pinned_key
    body = stored.json()
    assert body.pop("resolved_roots") == [
        {"spec_id": rig.spec_id, "content_version": rig.raw, "freshness": "current"}
    ]
    assert body == pinned.json()
    assert (rig.version_count(), rig.renders) == (versions, renders)


# The request key of each step over a newest root of the fixture's cut, by step and root. Stored
# answers are filed under these keys, so a change to one recomputes every such answer once. A
# Spec root's is the pinned cut request's key; `latest: true` is a member of its own key.
_NEWEST_CUT_KEYS = {
    ("summed", "spec_root"): "d5dd545a17dca0e8ce0379817f189392a64f400e0c6bdade397e134f85c37758",
    ("summed", "latest"): "55809f5a121047e7d58e2655768f6f4f4f76d067b764c5d5410977c72a7d374d",
    ("unsummed-cut", "spec_root"): (
        "27c77d9a51ac93f5ca0d50d911427e9eabba1a8031342140226ac6fce8d9a2a9"
    ),
    ("unsummed-cut", "latest"): "9862b198263dd187b4b915f61211a36afc389df1529c8c796de0425d742e3f06",
}


@pytest.mark.parametrize("newest", ["spec_root", "latest"])
@pytest.mark.parametrize("step", [_SUMMED, _UNSUMMED], ids=["summed", "unsummed-cut"])
def test_a_newest_root_over_the_recorded_cut_keeps_its_request_key(
    monkeypatch: pytest.MonkeyPatch, step: dict[str, Any], newest: str
) -> None:
    """A Spec root, and a dataset root under `latest: true`, over the recorded cut keys to the
    key its stored answers are filed under. A Spec root shares the pinned cut request's key and
    stored answer, and renders nothing."""
    rig = _Rig(monkeypatch)
    pinned = rig.pinned(step)
    renders = rig.renders
    root = {"spec_id": rig.spec_id, "rendering": _CUT}
    if newest == "latest":
        root = {**root, "content_version": rig.raw}

    response = rig.client.post(
        _PATH, json={"tree": {**step, "inputs": {"data": root}}, "latest": newest == "latest"}
    )

    assert pinned.status_code == 200, pinned.text
    assert response.status_code == 200, response.text
    step_id = "summed" if step is _SUMMED else "unsummed-cut"
    assert rig.keys[-1] == _NEWEST_CUT_KEYS[step_id, newest]
    if newest == "spec_root":
        assert rig.keys[0] == rig.keys[-1]
        assert response.json() == pinned.json()
        assert rig.renders == renders


@pytest.mark.parametrize("step", [_SUMMED, _UNSUMMED], ids=["summed", "unsummed-cut"])
def test_a_stored_hit_whose_rendered_files_are_gone_renders_nothing(
    monkeypatch: pytest.MonkeyPatch, step: dict[str, Any]
) -> None:
    """The files of the cut and of the sum are past retention. The stored request resolves its
    root from the records, keys it, and answers the stored answer with no rendering made."""
    rig = _Rig(monkeypatch)
    pinned = rig.pinned(step)
    rig.age_rendered_files()
    renders = rig.renders
    stored = rig.stored(step, include=[])

    assert pinned.status_code == 200, pinned.text
    assert stored.status_code == 200, stored.text
    assert rig.renders == renders
    assert rig.keys[0] == rig.keys[1]
    assert stored.json()["ref"] == pinned.json()["ref"]


def test_a_stored_miss_whose_cut_file_is_gone_renders_it_on_the_analysis_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no stored answer the root renders when it is located, and the run answers the
    frame the pinned request computes."""
    rig = _Rig(monkeypatch)
    rig.age_rendered_files()
    stored = rig.stored(_UNSUMMED)
    pinned = rig.pinned(_UNSUMMED)

    assert stored.status_code == 200, stored.text
    assert rig.renders >= 1
    assert stored.json()["ref"] == pinned.json()["ref"]
    assert rig.keys[0] == rig.keys[1]


def test_a_render_stating_every_fact_unknown_drops_the_facts_its_records_stated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root resolved from records carries the facts they state until its rendering is made.
    A render whose file states facts, each of them unknown, replaces them all, so the run
    carries none of the facts the records stated and the file does not support."""
    rig = _Rig(monkeypatch)
    rig.age_rendered_files()
    source = analysis_roots.LiveRootSource
    made, rendered = source._made, source._rendered

    def unknown_facts(self: Any, *args: Any, **kwargs: Any) -> Any:
        return dataclasses.replace(made(self, *args, **kwargs), carried=CarriedFacts())

    stale = CarriedFacts(
        additive_across_entities=True, dimensionless=False, complete_through="2022"
    )
    carried: list[object] = []

    def recording(self: Any, root: Any, deferred: Any) -> Any:
        # The records state facts the file rendered now does not.
        made = rendered(self, dataclasses.replace(root, carried=stale), deferred)
        carried.append(made.carried)
        return made

    monkeypatch.setattr(source, "_made", unknown_facts)
    monkeypatch.setattr(source, "_rendered", recording)

    response = rig.stored(_UNSUMMED)

    assert response.status_code == 200, response.text
    assert carried == [CarriedFacts()]


def test_an_answer_whose_record_its_keyed_roots_contradict_is_computed_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The render at locate reads facts other than those the records state. The answer states
    the facts the render read, which the run writes as the frame's record, and is stored under
    the request key, which keys no facts. The next request under that key carries the facts the
    records state while it keys, which the record does not stand against, so the stored body is
    a miss: the run computes again, reading the file the first run rendered, and states the
    facts that file's link carries."""
    rig = _Rig(monkeypatch)
    rig.age_rendered_files()
    source = analysis_roots.LiveRootSource
    rendered = source._rendered
    read = CarriedFacts(additive_across_entities=True, dimensionless=True, complete_through=None)

    def other_facts(self: Any, root: Any, deferred: Any) -> Any:
        made = rendered(self, root, deferred)
        assert made.carried != read
        return dataclasses.replace(made, carried=read)

    monkeypatch.setattr(source, "_rendered", other_facts)
    first = rig.stored(_UNSUMMED)
    evaluations: list[object] = []
    evaluate = computing.evaluate
    monkeypatch.setattr(
        computing, "evaluate", lambda *a, **k: evaluations.append(a) or evaluate(*a, **k)
    )
    second = rig.stored(_UNSUMMED)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["summary"]["move_facts"]["dimensionless"] is True
    with rig.store.transaction() as tx:
        rows = tx.fetch_all("SELECT request_key FROM datasets.analysis_answer", ())
    assert [row["request_key"] for row in rows] == rig.keys[:1] == rig.keys[1:]
    assert len(evaluations) == 1
    assert second.json()["ref"] == first.json()["ref"]
    assert second.json()["summary"]["move_facts"]["dimensionless"] is False


def test_a_stored_miss_refuses_a_head_revoked_after_keying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The head's version is taken down once the request has keyed and before its run reads
    the root: the run, on its analysis thread, reads the version as it stands then and refuses
    `snapshot_revoked`, though keying read it live."""
    rig = _Rig(monkeypatch)
    rig.age_rendered_files()
    key_job = analysis_routes.key_job

    def keyed_then_revoked(**kwargs: Any) -> Any:
        keyed = key_job(**kwargs)
        assert keyed.prepared is not None
        assert keyed.answer is None
        _revoke_head(rig, monkeypatch)
        return keyed

    monkeypatch.setattr(analysis_routes, "key_job", keyed_then_revoked)
    response = rig.stored(_UNSUMMED)

    assert response.status_code == 410, response.text
    assert response.json()["code"] == "snapshot_revoked"
    assert rig.renders == 0


@pytest.mark.parametrize("create", ["settled", "in_flight"])
def test_a_stale_head_resolves_pending_and_submits_one_check(
    monkeypatch: pytest.MonkeyPatch, create: str
) -> None:
    """Past the recheck window, inside the serve-stale ceiling: the dataset's two roots read
    the head as it stands from one read of it per resolution, the keying's and, for a root
    rendered at locate, the analysis thread's, and its check is submitted once. The run's read
    meets the submission the keying's read inserted, undispatched while its task create runs
    (`in_flight`), and states it `pending` as the keying did."""
    rig = _Rig(monkeypatch)
    rig.heads.age_head(rig.spec_id, age=_PAST_INTERVAL)
    reads: list[str] = []
    head_version = roots_heads.stored_head_version
    # In flight, the create waits until the request has read the head a second time. The
    # timeout only stops a hung run: a create released by it is recorded and fails the test
    # here, where an assert in the create would be swallowed as a failed create.
    read_twice = threading.Event()
    released: list[bool] = []
    if create == "in_flight":
        enqueue = rig.tasks.enqueue

        def gated(**kwargs: Any) -> None:
            released.append(read_twice.wait(60))
            enqueue(**kwargs)

        monkeypatch.setattr(rig.tasks, "enqueue", gated)

    def reading(stored: Any, **kwargs: Any) -> Any:
        reads.append(threading.current_thread().name)
        try:
            return head_version(stored, **kwargs)
        finally:
            if len(reads) == 2:
                read_twice.set()

    monkeypatch.setattr(roots_heads, "stored_head_version", reading)
    root = {"spec_id": rig.spec_id, "rendering": _CUT}
    tree = {
        "verb": "sum_of",
        "arguments": {"on": ["provider", "recipient"]},
        "inputs": {"data": root, "other": {**root, "rendering": {**_CUT, "columns": []}}},
    }
    response = rig.client.post(_PATH, json={"tree": tree, "latest": "stored"})

    assert response.status_code == 200, response.text
    assert response.json()["resolved_roots"] == [
        {"spec_id": rig.spec_id, "content_version": rig.raw, "freshness": "pending"}
    ]
    assert reads
    assert len(set(reads)) == len(reads)
    assert rig.task_creates.wait_idle(5)
    assert released == ([True] if create == "in_flight" else [])
    assert len(rig.tasks.enqueued) == 1


def test_a_stale_heads_check_is_created_before_the_answer_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check keying submits for a stale head is created on the pool beside the rest of the
    run, and the answer leaves only once that create has finished, timed as `head_check_join`."""
    rig = _Rig(monkeypatch)
    rig.heads.age_head(rig.spec_id, age=_PAST_INTERVAL)
    entered, gate = threading.Event(), threading.Event()
    enqueue = rig.tasks.enqueue

    def gated(**kwargs: Any) -> None:
        entered.set()
        assert gate.wait(5)
        enqueue(**kwargs)

    monkeypatch.setattr(rig.tasks, "enqueue", gated)

    def release_once_waiting() -> None:
        assert entered.wait(5)
        time.sleep(0.2)
        gate.set()

    threading.Thread(target=release_once_waiting, daemon=True).start()
    response = rig.stored(_UNSUMMED)

    assert response.status_code == 200, response.text
    assert response.json()["resolved_roots"][0]["freshness"] == "pending"
    assert len(rig.tasks.enqueued) == 1
    assert "head_check_join;dur=" in response.headers["server-timing"]


def test_a_dataset_with_no_head_answers_202_naming_its_queued_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _Rig(monkeypatch)
    rig.heads._heads.clear()
    response = rig.stored(_UNSUMMED)

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "pending"
    assert len(body["operations"]) == 1
    assert len(rig.tasks.enqueued) == 1
    assert response.headers["retry-after"]


def test_a_rebuild_joining_a_lost_create_answers_202_when_the_retry_claim_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dataset with no head joins its check row, pending with its first create lost and old
    enough to claim the retry. A store that cannot answer the claim leaves the request answering
    202 for the row as read."""
    rig = _Rig(monkeypatch)
    rig.heads._heads.clear()

    def lost(**kwargs: Any) -> None:
        raise TimeoutError("create_task deadline exceeded")

    monkeypatch.setattr(rig.tasks, "enqueue", lost)
    first = rig.stored(_UNSUMMED)
    assert first.status_code == 202, first.text
    (operation,) = first.json()["operations"]
    aged = datetime.now(UTC) - timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)
    with rig.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.operation SET submitted_at = %s, updated_at = %s "
            "WHERE dispatched_at IS NULL",
            (aged, aged),
        )

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise DatasetsStoreUnavailable("claiming the task create retry failed: connection reset")

    monkeypatch.setattr(rig.operations, "claim_dispatch_retry", unavailable)
    response = rig.stored(_UNSUMMED)

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "pending"
    assert body["operations"] == [operation]
    assert rig.tasks.enqueued == []


def test_a_head_past_the_serve_stale_ceiling_answers_202(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _Rig(monkeypatch)
    ceiling = DatasetsBuildSettings().head_serve_stale_max_age_seconds
    rig.heads.age_head(rig.spec_id, age=timedelta(seconds=ceiling, days=1))
    response = rig.stored(_UNSUMMED)

    assert response.status_code == 202, response.text
    assert len(response.json()["operations"]) == 1


@pytest.mark.parametrize(
    ("age", "status"),
    [
        (_PAST_INTERVAL, 200),
        (timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds), 410),
        (timedelta(seconds=DatasetsBuildSettings().head_serve_stale_max_age_seconds), 410),
    ],
    ids=["past-the-window", "past-the-maximum-age", "past-the-ceiling"],
)
def test_a_stored_root_of_a_blocked_dataset_reads_its_head_until_a_rebuild_is_due(
    monkeypatch: pytest.MonkeyPatch, age: timedelta, status: int
) -> None:
    """No rebuild can run under a takedown's block, so none is queued: a head due for one
    refuses, and a younger one is read as it stands."""
    rig = _Rig(monkeypatch)
    block_dataset(rig.store, rig.spec_id)
    rig.heads.age_head(rig.spec_id, age=age)

    response = rig.stored(_UNSUMMED)

    assert response.status_code == status, response.text
    if status == 200:
        assert response.json()["resolved_roots"][0]["freshness"] == "stale"
    else:
        assert response.json()["code"] == "snapshot_revoked"
    assert rig.tasks.enqueued == []


@pytest.mark.parametrize("files_read", [True, False], ids=["files-read", "files-unread"])
def test_a_build_of_withdrawn_rows_runs_once_a_recheck_window(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, files_read: bool
) -> None:
    """With the block lifted and the source as it was, one build finds the withdrawn rows, and a
    log line names the files it stored, or the error when they cannot be read. Later reads refuse
    from the head, with no build and no queued job. Past the recheck window one post builds
    again, although the source shows no change, and a build that finds corrected rows stores
    them, so every read serves them."""
    rig = _Rig(monkeypatch)
    _state_revocations(rig, monkeypatch)
    builds: list[str] = []
    build_version = serve.build_version

    def counted(**kwargs: Any) -> Any:
        builds.append(kwargs["stored"].spec_id)
        return build_version(**kwargs)

    monkeypatch.setattr(serve, "build_version", counted)
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT frame_sha256 FROM datasets.version_record WHERE content_version = %s",
            (rig.raw,),
        )
        assert row is not None
        rows = str(row["frame_sha256"])
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
            "VALUES (%s, 'ops', 'licence', '2026-01-01')",
            (base_version_id(dataset_id=rig.spec_id, rows_sha256=rows),),
        )
    ceiling = timedelta(seconds=DatasetsBuildSettings().head_serve_stale_max_age_seconds)
    rig.heads.age_head(rig.spec_id, age=ceiling)
    assert rig.stored(_UNSUMMED).status_code == 202
    assert len(rig.tasks.enqueued) == 1
    mint = {
        "schema_version": 1,
        "input": {
            "kind": "spec_id",
            "spec_id": rig.spec_id,
            "definition": {
                "schema_version": 1,
                "spec_id": rig.spec_id,
                "identity": _IDENTITY,
            },
        },
        "options": _BARE,
    }

    def refused() -> list[tuple[int, str]]:
        answers = (
            rig.stored(_UNSUMMED),
            rig.client.get(f"/api/datasets/{rig.spec_id}"),
            rig.client.post("/api/datasets", json=mint),
        )
        return [(answer.status_code, answer.json()["code"]) for answer in answers]

    if not files_read:

        def unread(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("no answer")

        monkeypatch.setattr(withdrawals, "api_objects", unread)
    # The worker's build and a caller's take the same path (`current.serve_current`).
    caplog.clear()
    first = rig.client.post("/api/datasets", json=mint)
    (left,) = (
        fields
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event")
        == "datasets_takedown_files_left"
    )
    assert left["version"] == f"{rig.spec_id}@{rig.raw}"
    if files_read:
        assert left["linked_elsewhere"] is False
        assert left["objects"]
    else:
        assert (left["objects"], left["objects_unread"]) == (None, "RuntimeError")
    assert (first.status_code, first.json()["code"]) == (410, "snapshot_revoked")
    assert refused() == refused() == [(410, "snapshot_revoked")] * 3
    rig.heads.age_head(rig.spec_id, age=_PAST_INTERVAL)
    assert refused() == refused() == [(410, "snapshot_revoked")] * 3
    assert (len(builds), len(rig.tasks.enqueued)) == (2, 1)

    header, *lines = _CSV.splitlines()
    value = header.split(",").index("OBS_VALUE")
    corrected = [header]
    for line in lines:
        cells = line.split(",")
        cells[value] = str(float(cells[value]) + 1)
        corrected.append(",".join(cells))
    monkeypatch.setitem(globals(), "_CSV", "\r\n".join([*corrected, ""]))
    rig.heads.age_head(rig.spec_id, age=_PAST_INTERVAL)
    built = rig.client.post("/api/datasets", json=mint)

    assert built.status_code == 200, built.text
    assert built.json()["content_version"] != rig.raw
    assert len(builds) == 3
    assert rig.stored(_UNSUMMED).status_code == 200
    assert rig.client.get(f"/api/datasets/{rig.spec_id}").status_code == 200


@pytest.mark.parametrize("served", [True, False], ids=["served", "file-gone"])
def test_a_stored_read_of_a_recorded_cut_marks_its_read(
    monkeypatch: pytest.MonkeyPatch, served: bool
) -> None:
    """A stored request reading the cut marks the cut's read from the head, whether its file
    is served or gone and the hit renders nothing, so render ahead keeps rendering it."""
    rig = _Rig(monkeypatch)
    assert rig.pinned(_UNSUMMED).status_code == 200
    if not served:
        rig.age_rendered_files()
    with rig.store.transaction() as tx:
        tx.execute("UPDATE datasets.version_artifact_head SET read_at = NULL")
    renders = rig.renders

    assert rig.stored(_UNSUMMED).status_code == 200
    assert rig.renders == renders

    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT read_at FROM datasets.version_artifact_head "
            "WHERE subject_id = %s AND content_version = %s AND head_content_version = %s",
            (rig.spec_id, rig.cut, rig.raw),
        )
    assert rows
    assert any(row["read_at"] is not None for row in rows)


def test_a_stored_root_whose_trace_counts_no_observations_reads_no_frame_while_keying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trace minted before traces counted observations names its sum's StatVars only in the
    stored frame. Keying reads no frame: the first request resolves the root on its analysis
    thread, where the frame is read and its StatVars recorded on the version's records, and a
    request under `"stored"` then keys from those records, reading no frame, under the pinned
    request's key and answer."""
    rig = _Rig(monkeypatch)
    monkeypatch.setattr(contributors, "counts_recorded", lambda trace: False)
    monkeypatch.setattr(version_facts, "counts_recorded", lambda trace: False)
    threads: list[str] = []
    read = version_facts.VersionFacts.stored_stat_vars

    def reading(self: Any, *args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread().name)
        return read(self, *args, **kwargs)

    monkeypatch.setattr(version_facts.VersionFacts, "stored_stat_vars", reading)
    pinned = rig.pinned(_SUMMED)
    read_by_pinned = list(threads)
    threads.clear()
    stored = rig.stored(_SUMMED)

    assert pinned.status_code == 200, pinned.text
    assert stored.status_code == 200, stored.text
    assert rig.keys[0] == rig.keys[-1]
    assert stored.json()["ref"] == pinned.json()["ref"]
    assert read_by_pinned
    assert not [n for n in read_by_pinned if n.startswith("datasets-analysis-key")], read_by_pinned
    assert threads == []


def _revoke_head(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    with rig.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, trace_id, revoked_at) "
            "VALUES (%s, %s, %s, %s, %s)",
            (rig.spec_id, rig.raw, "taken down", None, "2026-10-30"),
        )


def _fail_head_check(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The head past its recheck window, and its check failed for good."""
    rig.heads.age_head(rig.spec_id, age=_PAST_INTERVAL)
    monkeypatch.setattr(
        head_freshness,
        "request_head_check",
        lambda **_: (
            "failed",
            _operation(id="op_check", state="failed", refusal_code="over_ceiling"),
        ),
    )


@pytest.mark.parametrize(
    ("setup", "status", "code"),
    [
        pytest.param(_revoke_head, 410, "snapshot_revoked", id="revoked"),
        pytest.param(_fail_head_check, 500, "internal_error", id="check-failed"),
    ],
)
def test_a_stored_root_refuses_a_head_the_head_get_refuses(
    monkeypatch: pytest.MonkeyPatch, setup: Any, status: int, code: str
) -> None:
    """A head whose version is taken down refuses `snapshot_revoked`, and one whose check failed
    for good refuses as a dataset root whose queued rebuild failed refuses under `latest:
    true` (`RefreshRebuildFailed`)."""
    rig = _Rig(monkeypatch)
    setup(rig, monkeypatch)
    response = rig.stored(_UNSUMMED)

    assert response.status_code == status, response.text
    assert response.json()["code"] == code


def _age_file(rig: _Rig, digest: str, *, by: timedelta) -> None:
    """Move the working location of `digest` `by` into the past."""
    with rig.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s "
            "WHERE artifact_digest = %s AND tier = 'working'",
            ((datetime.now(UTC) - by).isoformat(), digest),
        )


def _renewal_threads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The thread each stored-answer hit's renewal ran on (`renew_on_hit`)."""
    threads: list[str] = []
    renew_on_hit = analysis_door.renew_on_hit

    def recording(current_deps: Any) -> Any:
        renew = renew_on_hit(current_deps)

        def on_hit(*args: Any) -> None:
            threads.append(threading.current_thread().name)
            renew(*args)

        return on_hit

    monkeypatch.setattr(analysis_door, "renew_on_hit", recording)
    monkeypatch.setattr(analysis_routes, "renew_on_hit", recording)
    return threads


def test_a_stored_hit_on_the_key_executor_queues_one_renewal_of_its_answers_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer's frame file inside the renewal margin: the stored request's hit, answered
    on the key executor, queues one renewal of it under the answer's `ops_` pair, and answers
    the pinned request's body."""
    rig = _Rig(monkeypatch)
    pinned = rig.pinned(_UNSUMMED)
    assert pinned.status_code == 200, pinned.text
    spec_id, digest = _answer_frame(pinned.json())
    _age_file(rig, digest, by=_INSIDE_THE_MARGIN)
    threads = _renewal_threads(monkeypatch)
    queued = len(rig.tasks.enqueued)

    stored = rig.stored(_UNSUMMED)

    assert stored.status_code == 200, stored.text
    body = stored.json()
    body.pop("resolved_roots")
    assert body == pinned.json()
    assert len(threads) == 1
    assert threads[0].startswith("datasets-analysis-key")
    renewals = _renewals(rig.operations, rig.tasks)
    assert len(rig.tasks.enqueued) == queued + 1
    assert [(r["subject_id"], r[RENEW_MARKER]) for r in renewals] == [(spec_id, digest)]


def test_a_recorded_rendering_whose_file_is_gone_renews_its_served_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cut's Parquet file past retention and its stored frame inside the renewal margin:
    a stored request reads the cut from records, renders nothing, and queues one renewal of
    the stored frame a later render of the cut reads."""
    rig = _Rig(monkeypatch)
    assert rig.pinned(_UNSUMMED).status_code == 200
    reader = LiveSnapshotReader(store=rig.store, facts_stamp=EVERY_FACTS_ROW)
    by_rendering = {
        tuple(sorted(location.rendering.items())): location.artifact_digest
        for location in reader.read_artifact_locations(rig.spec_id, rig.cut)
    }
    frame = by_rendering[(("format", "frame"),)]
    (rendered,) = [
        digest for rendering, digest in by_rendering.items() if ("layout", "frame") in rendering
    ]
    _age_file(rig, rendered, by=timedelta(days=3650))
    _age_file(rig, frame, by=_INSIDE_THE_MARGIN)
    renders = rig.renders

    stored = rig.stored(_UNSUMMED)

    assert stored.status_code == 200, stored.text
    assert rig.renders == renders
    renewals = [
        (r["subject_id"], r["content_version"], r[RENEW_MARKER])
        for r in _renewals(rig.operations, rig.tasks)
    ]
    assert renewals == [(rig.spec_id, rig.cut, frame)]


def _db_transactions(response: httpx.Response) -> int:
    """The call's `db_transactions` count its `Server-Timing` states."""
    (entry,) = [
        part.strip()
        for part in response.headers["server-timing"].split(",")
        if part.strip().startswith("db_transactions;")
    ]
    return int(entry.removeprefix("db_transactions;desc="))


@pytest.mark.parametrize(
    ("step", "transactions"),
    [
        # The definition, the head version's state, the answer, the answer's frame state, the
        # frame's move facts record under the serving stamp, and the answer's recipe with its run
        # warnings. The roots' records, the frame's retention and the derived manifest's frame
        # state come from the states read.
        pytest.param(_UNSUMMED, 6, id="plain"),
        # Adds the recorded versions listed from the head and the recorded sum's state.
        pytest.param(_SUMMED, 8, id="groupby-implied"),
    ],
)
def test_a_stored_hit_reads_each_record_once(
    monkeypatch: pytest.MonkeyPatch, step: dict[str, Any], transactions: int
) -> None:
    """A stored hit with `include: ["manifest"]` over a root in its plain rendering reads each
    record once (`SharedVersionReads`). The head store is in memory, so its read counts
    nothing. No write is due: the requests before it marked the root's reads, its files are
    fresh, so no renewal is due, and its head was confirmed this second, so no head check is
    due; the hit writes nothing."""
    rig = _Rig(monkeypatch, counted=True)
    root = {"spec_id": rig.spec_id}
    request = {
        "tree": {**step, "inputs": {"data": root}},
        "latest": "stored",
        "include": ["manifest"],
    }
    for _ in range(2):
        assert rig.client.post(_PATH, json=request).status_code == 200
    queued, changes = len(rig.tasks.enqueued), rig.store.total_changes

    hit = rig.client.post(_PATH, json=request)

    assert hit.status_code == 200, hit.text
    body = hit.json()
    assert body["resolved_roots"][0]["freshness"] == "current"
    assert body["manifest"]["content_version"] == body["ref"]["members"][0]["content_version"]
    assert (len(rig.tasks.enqueued), rig.store.total_changes) == (queued, changes)
    assert _db_transactions(hit) == transactions


def _derived(rig: _Rig, member: dict[str, Any]) -> httpx.Response:
    return rig.client.get(
        f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
    )


def _frame_link(rig: _Rig, subject_id: str, content_version: str) -> dict[str, Any]:
    """The link row of the frame-layout Parquet file of `{subject_id, content_version}`, its
    `move_facts` the newest move facts row stored for that file (`datasets.move_facts`),
    `None` when none is stored."""
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT * FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    (row,) = [
        row
        for row in rows
        if cast("dict[str, Any]", row["rendering"]).get("layout") == "frame"
        and cast("dict[str, Any]", row["rendering"]).get("format") == "parquet"
    ]
    with rig.store.transaction() as tx:
        record = tx.fetch_one(
            "SELECT move_facts FROM datasets.move_facts "
            "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s "
            "ORDER BY written_at DESC LIMIT 1",
            (subject_id, content_version, row["artifact_digest"]),
        )
    return {**row, "move_facts": None if record is None else record["move_facts"]}


def _pair_link(rig: _Rig, member: dict[str, Any]) -> dict[str, Any]:
    """The link row of the frame file of the derived pair `member` names, its `move_facts`
    the record the pair stores for that file (`_frame_link`)."""
    return _frame_link(rig, member["spec"]["spec_id"], member["content_version"])


def _plant(rig: _Rig, row: dict[str, Any], facts: dict[str, Any]) -> None:
    """Store `facts` as the derived record of the file of the pair's link `row`, under the
    serving stamp, in place of every record the pair stores."""
    stamp = computing.derived_facts_stamp(serving_facts_stamp(_code_index()))
    _store_link(
        rig,
        row,
        facts_row(
            artifact_digest=row["artifact_digest"],
            key=FactsKey(stamp=stamp, judged=DERIVED_JUDGED),
            facts=facts,
        ),
    )


def test_facts_planted_on_the_derived_frames_link_are_stated_by_a_repeat_and_the_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One record serves every door: facts planted on the derived frame's link under the
    serving stamp, differing from the stored body's in `rows`, which no hit rule reads, are
    the facts a repeat POST states in its summary and embedded manifest and the facts the
    derived GET states."""
    rig = _Rig(monkeypatch)
    first = rig.pinned(_UNSUMMED)
    assert first.status_code == 200, first.text
    member = first.json()["ref"]["members"][0]
    facts = first.json()["summary"]["move_facts"]
    planted = {**facts, "rows": facts["rows"] + 1000}
    _plant(rig, _pair_link(rig, member), planted)

    root = {"spec_id": rig.spec_id, "content_version": rig.cut, "rendering": _CUT}
    repeat = rig.client.post(
        _PATH,
        json={
            "tree": {**_UNSUMMED, "inputs": {"data": root}},
            "include": ["summary", "manifest"],
        },
    )
    stated = _derived(rig, member)

    assert repeat.status_code == stated.status_code == 200, repeat.text
    assert repeat.json()["ref"] == first.json()["ref"]
    assert repeat.json()["summary"]["move_facts"] == planted
    assert repeat.json()["manifest"]["move_facts"] == planted
    assert stated.json()["move_facts"] == planted


@pytest.mark.parametrize("gone", ["bytes", "location"], ids=["bytes-gone", "aged-out"])
def test_relinking_the_derived_frame_file_keeps_its_record(
    monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    """A frame file rendered and linked again from the stored frame, the same bytes, as the
    derived file route does once its bytes or its location are gone, links them with no facts,
    and the link keeps the record it stores."""
    rig = _Rig(monkeypatch)
    first = rig.pinned(_UNSUMMED)
    assert first.status_code == 200, first.text
    member = first.json()["ref"]["members"][0]
    row = _pair_link(rig, member)
    _plant(rig, row, {**first.json()["summary"]["move_facts"], "rows": 7})
    planted = _pair_link(rig, member)["move_facts"]
    digest = row["artifact_digest"]
    if gone == "bytes":
        for key in [key for key in rig.artifacts._objects if key[0] == digest]:
            del rig.artifacts._objects[key]
    else:
        with rig.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
                ("2000-01-01T00:00:00+00:00", digest),
            )

    response = rig.client.get(
        f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}/file",
        params={"format": "parquet", "bundle": "false", "layout": "frame"},
    )

    assert response.status_code == 200, response.text
    assert any(key[0] == digest for key in rig.artifacts._objects)
    relinked = _pair_link(rig, member)
    assert relinked["artifact_digest"] == digest
    assert relinked["move_facts"] == planted


def test_no_refill_path_touches_the_derived_frames_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """A derived frame's link holds the record its computing run wrote, which no file read can
    state: a served read that lists the file queues no refill and writes nothing on the link,
    and a refill operation naming the link reads nothing and leaves it as it is."""
    rig = _Rig(monkeypatch)
    first = rig.pinned(_UNSUMMED)
    assert first.status_code == 200, first.text
    member = first.json()["ref"]["members"][0]
    pair = (member["spec"]["spec_id"], member["content_version"])
    _plant(rig, _pair_link(rig, member), first.json()["summary"]["move_facts"])
    row = _pair_link(rig, member)
    index = _code_index()
    reader = LiveSnapshotReader(store=rig.store, facts_stamp=EVERY_FACTS_ROW)
    location = next(
        location
        for location in reader.read_artifact_locations(*pair)
        if location.artifact_digest == row["artifact_digest"]
    )
    entry = stored_artifact_entry(
        location,
        subject_id=pair[0],
        content_version=pair[1],
        enrichment_digest=index.enrichment_digest,
        facts_key=FactsKey(stamp=serving_facts_stamp(index), judged=DERIVED_JUDGED),
    )
    assert refill_due(entry)
    queued = len(rig.tasks.enqueued)
    deps = SimpleNamespace(
        settings=DatasetsBuildSettings.from_env(),
        operation_store=rig.operations,
        task_client=rig.tasks,
        snapshot_reader=reader,
        version_writer=LiveVersionRecordWriter(store=rig.store),
        code_index=index,
        facts_stamp=serving_facts_stamp(index),
    )

    queue_served_refills(
        cast("Any", deps),
        subject_id=pair[0],
        content_version=pair[1],
        artifacts=[entry],
        stamp=serving_facts_stamp(index),
        enrichment_digest=index.enrichment_digest,
    )
    outcome = refill_move_facts(
        subject_id=pair[0],
        content_version=pair[1],
        target=RefillTarget(
            rendering_key=row["rendering_key"],
            artifact_digest=row["artifact_digest"],
            stamp=serving_facts_stamp(index),
        ),
        deps=cast("Any", deps),
    )

    assert len(rig.tasks.enqueued) == queued
    assert outcome is RefillOutcome.NOTHING
    assert _pair_link(rig, member)["move_facts"] == row["move_facts"]


def _evaluations(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Each engine evaluation from here on, by its arguments."""
    evaluations: list[object] = []
    evaluate = computing.evaluate
    monkeypatch.setattr(
        computing, "evaluate", lambda *a, **k: evaluations.append(a) or evaluate(*a, **k)
    )
    return evaluations


def _post(rig: _Rig, step: dict[str, Any] = _UNSUMMED, **members: Any) -> httpx.Response:
    """The pinned cut request of `step` with `include` naming the summary and the manifest."""
    root = {"spec_id": rig.spec_id, "content_version": rig.cut, "rendering": _CUT}
    return rig.client.post(
        _PATH,
        json={
            "tree": {**step, "inputs": {"data": root}},
            "include": ["summary", "manifest"],
            **members,
        },
    )


def _states_one_record(rig: _Rig, response: httpx.Response) -> dict[str, Any] | None:
    """Assert that `response`, an analysis answer, its embedded manifest and the derived GET of
    its pair state one set of facts, and return them. A summary cut to its minimal envelope
    states none, and so does the manifest embedded beside it."""
    assert response.status_code == 200, response.text
    body = response.json()
    stated = _derived(rig, body["ref"]["members"][0])
    assert stated.status_code == 200, stated.text
    facts = stated.json()["move_facts"]
    if envelope_kind(body["summary"]) == "minimal":
        assert "move_facts" not in body["summary"]
        assert body["manifest"]["move_facts"] is None
    else:
        assert body["summary"].get("move_facts") == facts
        assert body["manifest"]["move_facts"] == facts
    return facts


def _root_link(rig: _Rig) -> dict[str, Any]:
    """The link row of the cut version's bare frame-layout Parquet file, the file the pinned
    cut root reads."""
    return _frame_link(rig, rig.spec_id, rig.cut)


def _store_link(rig: _Rig, row: dict[str, Any], move_facts: dict[str, Any] | None) -> None:
    """Make `move_facts` the one move facts row stored for the file of the link `row`, under
    the key it names (`datasets.move_facts`); `None` stores none, as for a file a render left
    unread."""
    with rig.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.move_facts "
            "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s",
            (row["subject_id"], row["content_version"], row["artifact_digest"]),
        )
        if move_facts is None:
            return
        tx.execute(
            "INSERT INTO datasets.move_facts (subject_id, content_version, "
            "artifact_digest, stamp, judged, move_facts, written_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                row["subject_id"],
                row["content_version"],
                row["artifact_digest"],
                move_facts["stamp"],
                move_facts.get("judged", DERIVED_JUDGED),
                move_facts,
                datetime.now(UTC),
            ),
        )


@pytest.mark.parametrize(
    "case",
    [
        "fresh",
        "repeat",
        "unread-then-refilled",
        "stamp-moved",
        "file-restored",
        "minimal",
        "minimal-manifest-only",
        "second-key",
        "no-facts",
        "unchecked",
    ],
)
def test_every_door_states_the_record_the_last_computing_run_stored(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A POST with its summary and manifest, and the derived GET of its pair, state one record:
    the one the last run that computed the pair wrote on the frame file's link. After a refill
    the GET states the record as it was until a repeat recomputes; after the stamp moves it
    states none until then."""
    rig = _Rig(monkeypatch)
    if case.startswith("minimal"):
        monkeypatch.setattr(
            analysis,
            "fit_summary",
            # A hit fits the stored summary again, which is already the minimal envelope.
            lambda summary: (
                summary
                if envelope_kind(summary) == "minimal"
                else analysis_summary._minimal_header(analysis_summary._omitted(summary))
            ),
        )
    if case == "no-facts":
        monkeypatch.setattr(checked_calls, "result_facts", lambda *a, **k: None)
    if case == "unchecked":
        monkeypatch.setattr(checked_calls, "RESULT_FACTS_MAX_CELLS", 0)
    root = _root_link(rig)
    if case == "unread-then-refilled":
        _store_link(rig, root, None)

    first = _post(rig)
    facts = _states_one_record(rig, first)
    member = first.json()["ref"]["members"][0]

    if case == "fresh":
        assert facts is not None and facts["dimensionless"] is False
    elif case == "repeat":
        evaluations = _evaluations(monkeypatch)
        assert _states_one_record(rig, _post(rig)) == facts
        assert evaluations == []
    elif case == "unread-then-refilled":
        assert facts is not None and facts["dimensionless"] is None
        _store_link(rig, root, root["move_facts"])
        assert _derived(rig, member).json()["move_facts"] == facts
        again = _states_one_record(rig, _post(rig))
        assert again is not None and again["dimensionless"] is False
    elif case == "stamp-moved":
        row = _pair_link(rig, member)
        _store_link(rig, row, {**row["move_facts"], "stamp": "an-earlier-stamp"})
        assert _derived(rig, member).json()["move_facts"] is None
        assert _states_one_record(rig, _post(rig)) == facts
    elif case == "file-restored":
        digest = _pair_link(rig, member)["artifact_digest"]
        for key in [key for key in rig.artifacts._objects if key[0] == digest]:
            del rig.artifacts._objects[key]
        restored = rig.client.get(
            f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}/file",
            params={"format": "parquet", "bundle": "false", "layout": "frame"},
        )
        assert restored.status_code == 200, restored.text
        assert _derived(rig, member).json()["move_facts"] == facts
    elif case == "minimal":
        assert "move_facts" not in first.json()["summary"]
        assert facts is not None
    elif case == "minimal-manifest-only":
        only = _post(rig, include=["manifest"])
        assert only.status_code == 200, only.text
        assert "summary" not in only.json()
        assert only.json()["manifest"]["move_facts"] is None
        assert facts is not None
    elif case == "second-key":
        newest = rig.client.post(
            _PATH,
            json={
                "tree": {
                    **_UNSUMMED,
                    "inputs": {
                        "data": {
                            "spec_id": rig.spec_id,
                            "content_version": rig.raw,
                            "rendering": _CUT,
                        }
                    },
                },
                "latest": True,
                "include": ["summary", "manifest"],
            },
        )
        assert newest.json()["ref"]["members"][0]["content_version"] == member["content_version"]
        assert rig.keys[-1] != rig.keys[0]
        assert _states_one_record(rig, newest) == facts
    elif case == "no-facts":
        assert facts is None
        assert _pair_link(rig, member)["move_facts"]["facts"] is None
    else:
        assert facts is not None and facts["checked"] is False


def test_a_record_that_no_longer_stands_is_recomputed_and_rewritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Facts settled on a root's link that move the result's additivity leave the stored record
    standing no longer, so a repeat computes the answer again, the link holds the new record,
    and the GET states it."""
    rig = _Rig(monkeypatch)
    first = _post(rig)
    facts = _states_one_record(rig, first)
    assert facts is not None and facts["additive_across_entities"] is None
    root = _root_link(rig)
    record = root["move_facts"]
    _store_link(
        rig,
        root,
        {**record, "facts": {**record["facts"], "additive_across_entities": True}},
    )
    evaluations = _evaluations(monkeypatch)

    again = _post(rig)

    assert len(evaluations) == 1
    stated = _states_one_record(rig, again)
    assert stated is not None and stated["additive_across_entities"] is True
    link = _pair_link(rig, first.json()["ref"]["members"][0])
    assert link["move_facts"]["facts"] == stated


@pytest.mark.parametrize(
    ("root", "outcome", "unread"),
    [
        ("read", "full", 0),
        ("unread", "weak", 1),
        ("other-stamp", "weak", 1),
        ("other-judged", "weak", 1),
        ("stamped-null", "full", 0),
        ("unlinked", "unwritten", 0),
    ],
)
def test_each_record_write_logs_whether_a_root_may_yet_be_read(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    root: str,
    outcome: str,
    unread: int,
) -> None:
    """A run that writes its record logs one `datasets_analysis_facts_record` line: `weak`,
    with the count of roots whose file has no move facts row under the serving key, as one
    whose row is under another stamp or judged record, facts a later run may read; `full`
    when every root's file has a row under the serving key, one stating none among them; and `unwritten` when the write finds no link of the
    frame file to update."""
    rig = _Rig(monkeypatch)
    link = _root_link(rig)
    stamp = serving_facts_stamp(_code_index())
    assert link["move_facts"] is not None and link["move_facts"]["stamp"] == stamp
    if root == "unread":
        _store_link(rig, link, None)
    elif root == "other-stamp":
        _store_link(rig, link, {**link["move_facts"], "stamp": "an-earlier-stamp"})
    elif root == "other-judged":
        _store_link(rig, link, {**link["move_facts"], "judged": "an-earlier-judgement"})
    elif root == "stamped-null":
        _store_link(rig, link, {**link["move_facts"], "facts": None})
    elif root == "unlinked":
        write = LiveVersionRecordWriter.store_derived_facts

        def unlinked(self: LiveVersionRecordWriter, **kwargs: Any) -> Any:
            return write(self, **{**kwargs, "artifact_digest": "sha256:no-such-file"})

        monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", unlinked)
    caplog.set_level(logging.INFO, logger="dfo_apis.datasets.analysis.runner.requests")

    assert _post(rig).status_code == 200

    (fields,) = [
        fields
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, None))
        and fields.get("event") == "datasets_analysis_facts_record"
    ]
    assert (fields["outcome"], fields["unread"]) == (outcome, unread)


def test_a_failed_record_write_over_an_older_record_states_none_in_summary_and_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run whose record write fails while the link holds an older run's record under the
    same stamp states no move facts in its summary, and its embedded manifest states the same
    rather than reading the older record again; the GET states the older record."""
    rig = _Rig(monkeypatch)
    first = _post(rig)
    older = _states_one_record(rig, first)
    assert older is not None
    member = first.json()["ref"]["members"][0]
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.analysis_answer", ())

    def failing(self: LiveVersionRecordWriter, **kwargs: Any) -> Any:
        raise DatasetsStoreUnavailable("the store is down")

    monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", failing)

    again = _post(rig)

    assert again.status_code == 200, again.text
    assert "move_facts" not in again.json()["summary"]
    assert again.json()["manifest"]["move_facts"] is None
    assert _derived(rig, member).json()["move_facts"] == older


def test_a_write_between_a_hits_keying_and_its_manifest_read_does_not_split_its_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A concurrent run writes another record after a hit read the record its summary states
    and before the hit reads the derived manifest it embeds: the embedded manifest states the
    record the summary states, and the GET the one written since."""
    rig = _Rig(monkeypatch)
    first = _post(rig)
    stated = _states_one_record(rig, first)
    assert stated is not None
    member = first.json()["ref"]["members"][0]
    written = {**stated, "rows": stated["rows"] + 1}
    manifest = analysis_door.derived_manifest_model

    def written_before(**kwargs: Any) -> Any:
        _plant(rig, _pair_link(rig, member), written)
        return manifest(**kwargs)

    monkeypatch.setattr(analysis_door, "derived_manifest_model", written_before)
    evaluations = _evaluations(monkeypatch)

    again = _post(rig)

    assert evaluations == []
    assert again.json()["summary"]["move_facts"] == stated
    assert again.json()["manifest"]["move_facts"] == stated
    assert _derived(rig, member).json()["move_facts"] == written


def _unreadable_derived_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every derived frame's record unreadable to this build, as one whose facts the
    engine writes in a shape the build's models do not read."""
    read = manifest_models.stored_move_facts

    def unreadable(stored: object, *, row: str, **kwargs: Any) -> Any:
        if "subject_id=ops_" in row and isinstance(stored, dict):
            stored = {key: value for key, value in stored.items() if key != "sum_all"}
        return read(stored, row=row, **kwargs)

    monkeypatch.setattr(manifest_models, "stored_move_facts", unreadable)


def test_a_record_the_run_read_back_unreadable_stands_while_its_roots_do(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A run whose own record reads back unreadable, as when the engine writes facts this
    build's models do not read, logs it once as a warning and stores the answer marked so. A
    repeat over the same roots computes nothing, its reads logging at debug only. Once a root
    gains facts under the same stamp, the repeat computes again."""
    _unreadable_derived_records(monkeypatch)
    rig = _Rig(monkeypatch)
    root = _unread_root_link(rig)
    caplog.set_level(logging.DEBUG, logger="dfo_apis.datasets.wire.models.manifest")

    first = _post(rig)
    assert first.status_code == 200, first.text
    evaluations = _evaluations(monkeypatch)
    again = _post(rig)

    assert evaluations == []
    assert "move_facts" not in again.json()["summary"]
    assert again.json()["manifest"]["move_facts"] is None
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "subject_id=ops_" in record.getMessage()
    ]
    assert len(warnings) == 1
    caplog.set_level(logging.INFO, logger="dfo_apis.datasets.analysis.runner.requests")
    _store_link(rig, root, root["move_facts"])
    _post(rig)
    assert len(evaluations) == 1
    assert set(_miss_reasons(caplog)) == {"moved"}


def _miss_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The reasons of the `datasets_analysis_facts_miss` lines `caplog` holds, in order."""
    return [
        message.split("reason=")[1].split()[0]
        for record in caplog.records
        if (message := record.getMessage()).startswith("datasets_analysis_facts_miss")
    ]


def test_a_record_damaged_after_its_run_is_recomputed_once_and_then_stands(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A record that turns unreadable after the run that wrote it read it back, as one
    truncated since, is a miss: the next request computes once and writes the record again,
    and the request after it computes nothing."""
    rig = _Rig(monkeypatch)
    first = _post(rig)
    facts = _states_one_record(rig, first)
    assert facts is not None
    link = _pair_link(rig, first.json()["ref"]["members"][0])
    record = link["move_facts"]
    truncated = {k: v for k, v in record["facts"].items() if k != "sum_all"}
    _store_link(rig, link, {**record, "facts": truncated})
    evaluations = _evaluations(monkeypatch)
    caplog.set_level(logging.INFO, logger="dfo_apis.datasets.analysis.runner.requests")

    again = _post(rig)
    assert len(evaluations) == 1
    assert set(_miss_reasons(caplog)) == {"unreadable"}
    assert _states_one_record(rig, again) == facts
    _post(rig)
    assert len(evaluations) == 1


def test_a_frame_file_linked_under_two_keys_has_one_record_whichever_link_is_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derived frame's file linked under a second rendering key has one record, keyed by the
    file's digest and the stamp, so whichever link a reader lists states it, and the run
    answers stating it."""
    rig = _Rig(monkeypatch)
    first = _post(rig)
    facts = _states_one_record(rig, first)
    member = first.json()["ref"]["members"][0]
    link = _pair_link(rig, member)
    sibling = {
        **{key: value for key, value in link.items() if key != "move_facts"},
        "rendering_key": f"{link['rendering_key']}-sibling",
    }
    with rig.store.transaction() as tx:
        tx.execute(
            f"INSERT INTO datasets.version_artifact ({', '.join(sibling)}) "
            f"VALUES ({', '.join(['%s'] * len(sibling))})",
            tuple(sibling.values()),
        )
        tx.execute("DELETE FROM datasets.analysis_answer", ())

    again = _post(rig)

    assert again.status_code == 200, again.text
    assert again.json()["summary"]["move_facts"] == facts
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT move_facts FROM datasets.move_facts WHERE artifact_digest = %s",
            (link["artifact_digest"],),
        )
    assert [row["move_facts"]["facts"] for row in rows] == [facts]


def test_a_record_write_that_fails_answers_without_facts_and_the_repeat_writes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store failure writing the record after the frame is stored leaves the answer standing:
    the POST answers 200 stating no move facts, as the GET does. The repeat finds no record
    and computes again, writing the record the GET then states."""
    rig = _Rig(monkeypatch)
    store_derived_facts = LiveVersionRecordWriter.store_derived_facts
    failures = iter([DatasetsStoreUnavailable("the store is down")])

    def failing_once(self: LiveVersionRecordWriter, **kwargs: Any) -> Any:
        if (failure := next(failures, None)) is not None:
            raise failure
        return store_derived_facts(self, **kwargs)

    monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", failing_once)

    first = _post(rig)

    assert _states_one_record(rig, first) is None
    assert "move_facts" not in first.json()["summary"]
    evaluations = _evaluations(monkeypatch)
    again = _post(rig)
    assert len(evaluations) == 1
    stated = _states_one_record(rig, again)
    assert stated is not None
    assert _pair_link(rig, first.json()["ref"]["members"][0])["move_facts"]["facts"] == stated


def _unread_root_link(rig: _Rig) -> dict[str, Any]:
    """Remove the move facts row of the cut file, as a render that left them unread stores
    none, and return the link as it was."""
    root = _root_link(rig)
    _store_link(rig, root, None)
    return root


def _beside_a_sibling(rig: _Rig) -> None:
    """Link the cut file under a sibling rendering key too: both links share the one move
    facts row of its bytes."""
    root = {key: value for key, value in _root_link(rig).items() if key != "move_facts"}
    sibling = {**root, "rendering_key": f"{root['rendering_key']}-sibling"}
    with rig.store.transaction() as tx:
        tx.execute(
            f"INSERT INTO datasets.version_artifact ({', '.join(sibling)}) "
            f"VALUES ({', '.join(['%s'] * len(sibling))})",
            tuple(sibling.values()),
        )


@pytest.mark.parametrize(
    ("step", "aged", "stored", "sibling"),
    [
        (_UNSUMMED, False, False, False),
        (_SUMMED, False, False, False),
        (_UNSUMMED, True, True, False),
        (_SUMMED, True, True, False),
        (_UNSUMMED, False, False, True),
        (_UNSUMMED, True, True, True),
    ],
    ids=[
        "pinned",
        "summed",
        "deferred-at-keying",
        "summed-deferred-at-keying",
        "beside-sibling",
        "beside-sibling-deferred-at-keying",
    ],
)
def test_a_repeat_computes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    step: dict[str, Any],
    aged: bool,
    stored: bool,
    sibling: bool,
) -> None:
    """Keying resolves roots with renders deferred and the run resolves them as it reads them,
    so the record a run writes must stand against the roots a repeat keys, or every repeat
    computes again: for a pinned root, a summed root, a root whose file aged out, kept
    deferred at keying, and a root whose file is linked under a sibling key too."""
    rig = _Rig(monkeypatch)
    if sibling:
        _beside_a_sibling(rig)
    if aged:
        rig.age_rendered_files()
    first = rig.stored(step) if stored else rig.pinned(step)
    assert first.status_code == 200, first.text
    evaluations = _evaluations(monkeypatch)

    again = rig.stored(step) if stored else rig.pinned(step)

    assert again.status_code == 200, again.text
    assert evaluations == []
    assert again.json()["summary"]["move_facts"] == first.json()["summary"]["move_facts"]


def test_two_serving_stamps_each_compute_once_and_then_both_serve_from_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While a graph-index reload rolls out, instances serve two derived stamps. Requests of one
    answer alternating between them compute once under each stamp, and then each stamp's record
    stands beside the other's, so every later request under either serves from storage."""
    rig = _Rig(monkeypatch)
    serving = ["old"]
    stamp = computing.derived_facts_stamp

    def alternating(index: Any) -> str:
        return f"{stamp(index)}+{serving[0]}"

    monkeypatch.setattr(analysis_runtime, "derived_facts_stamp", alternating)
    monkeypatch.setattr(derived_door, "derived_facts_stamp", alternating)
    evaluations = _evaluations(monkeypatch)

    for generation in ("old", "new", "old", "new", "old", "new"):
        serving[0] = generation
        assert _states_one_record(rig, _post(rig)) is not None

    assert len(evaluations) == 2
