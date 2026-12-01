"""The refill of deferred move facts (`datasets_api.operations.move_facts_refill`): a render left
too little time links its file with a deferred read and queues one refill; the worker reads the
facts from the stored frame and the file, with no render, and stores them with the link, so a
later analysis states them; a read deferred on every attempt settles a stamped null."""

from __future__ import annotations

import contextvars
import dataclasses
import math
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import pyarrow.parquet as pq
import pytest

from artifact_store import Tier
from datasets_api import analysis, current, render, serve
from datasets_api.manifest_models import deferred_move_facts
from datasets_api.operation_store import LiveOperationStore, OperationBacklogFull
from datasets_api.operations import derived_facts_refresh, move_facts_refill
from datasets_api.operations.derived_facts_refresh import REFRESH_MARKER
from datasets_api.operations.move_facts_refill import (
    MAX_REFILL_ATTEMPTS,
    REFILL_MARKER,
    RefillOutcome,
    queue_move_facts_refill,
    refill_move_facts,
    refill_target,
)
from datasets_api.operations.task_client import FakeTaskClient
from datasets_api.operations.task_create_pool import InlineTaskCreates, TaskCreates
from datasets_api.operations.worker import OperationTransientFailure, run_operation
from datasets_api.recipe_store import LiveRecipeStore
from datasets_api.render import FileMoveFacts, RenderedDefinition, render_and_store
from datasets_api.versions import ArtifactRecord
from materialise import formats

from ._version_record_store import FakeVersionRecordDatasetStore
from .test_analysis_summed_roots import _aggregate, _post, _rig
from .test_render_ahead import _captured_deps


def _deferred_rig(
    monkeypatch: pytest.MonkeyPatch, *, task_creates: TaskCreates | None = None
) -> tuple[Any, ...]:
    """A summed root's client whose first analysis rendered the root's file with too little
    time for its facts, its version store, the tree, the first answer, the deps the analysis
    ran with, its operation store and task client. Its task creates run inline unless
    `task_creates` is given."""
    stores: list[LiveOperationStore] = []

    def operation_store(store: FakeVersionRecordDatasetStore) -> LiveOperationStore:
        stores.append(LiveOperationStore(store=store, backlog_max=20))
        return stores[-1]

    tasks = FakeTaskClient()
    client, store, root = _rig(
        operation_store=operation_store,
        task_client=tasks,
        task_creates=task_creates if task_creates is not None else InlineTaskCreates(),
    )
    tree = _aggregate(root, group_by=["recipient"])
    with monkeypatch.context() as short:
        short.setattr(render, "move_facts_deadline", lambda _deadline, *, subject_id: None)
        captured = _captured_deps(short)
        first = _post(client, tree)
    assert first.status_code == 200, first.text
    deps = dataclasses.replace(captured[-1], deadline=None)
    return client, store, tree, first.json(), deps, stores[0], tasks


def _refills(operations: LiveOperationStore, tasks: FakeTaskClient) -> list[Any]:
    claimed = []
    for operation_id, submission in tasks.enqueued:
        operation = operations.get(operation_id)
        assert operation is not None
        if REFILL_MARKER in operation.request_identity and operation.state == "pending":
            claimed.append((operation_id, submission))
    return claimed


def _claim(operations: LiveOperationStore, tasks: FakeTaskClient, *, final: bool) -> Any:
    (operation_id, submission), *_ = _refills(operations, tasks)
    operation = operations.claim(
        operation_id, submission_count=submission, lease_seconds=60, final_delivery=final
    )
    assert operation is not None
    return operation


def _stored_envelopes(store: FakeVersionRecordDatasetStore) -> list[dict[str, Any]]:
    """The move facts each link of the root's summed file stores: the file of a `groupby`,
    which the analysis rendered, apart from the mint's own file."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT rendering, move_facts FROM datasets.version_artifact "
            "WHERE move_facts IS NOT NULL",
            (),
        )
    return [row["move_facts"] for row in rows if "groupby" in row["rendering"]]


def _counting_evaluations(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Each tree the analysis runner computes from now on."""
    evaluations: list[object] = []
    evaluate = analysis.evaluate

    def counted(*args: Any, **kwargs: Any) -> Any:
        evaluations.append(args[0])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(analysis, "evaluate", counted)
    return evaluations


def _counting_renders(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    renders: list[object] = []

    def recorded(**kwargs: Any) -> RenderedDefinition:
        renders.append(kwargs["options"])
        return render_and_store(**kwargs)

    for module in (current, serve, render):
        monkeypatch.setattr(module, "render_and_store", recorded)
    return renders


def test_a_deferred_link_gains_its_facts_through_the_refill_with_no_file_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deferred read queues one refill. The worker stores the facts with the link from the
    stored frame and the file, rendering nothing, and queues the refresh of the frame the
    analysis computed from the root, which the worker runs, so the next analysis over the root
    states the facts its root now carries from the refreshed record, computing nothing."""
    client, store, tree, first, deps, operations, tasks = _deferred_rig(monkeypatch)
    deps = dataclasses.replace(deps, recipe_reader=LiveRecipeStore(store=store))
    assert [envelope.get("deferred") for envelope in _stored_envelopes(store)] == [
        {"attempts": 0, "graph": False}
    ]
    # The root's file stated no facts, so the answer carries none of its measure.
    assert first["summary"]["move_facts"]["dimensionless"] is None
    claimed = _claim(operations, tasks, final=False)
    renders = _counting_renders(monkeypatch)

    run_operation(operation=claimed, deps=deps, operation_store=operations)

    assert renders == []
    (envelope,) = _stored_envelopes(store)
    assert envelope["facts"] is not None
    done = operations.get(claimed.id)
    assert done is not None and done.state == "done"
    queued = [
        (operations.get(operation_id), submission) for operation_id, submission in tasks.enqueued
    ]
    (refresh,) = [
        (operation.id, submission)
        for operation, submission in queued
        if operation is not None and REFRESH_MARKER in operation.request_identity
    ]
    pair = first["ref"]["members"][0]
    refreshing = operations.claim(
        refresh[0], submission_count=refresh[1], lease_seconds=60, final_delivery=False
    )
    assert refreshing is not None
    assert refreshing.request_identity["content_version"] == pair["content_version"]
    run_operation(operation=refreshing, deps=deps, operation_store=operations)
    refreshed = operations.get(refreshing.id)
    assert refreshed is not None and refreshed.state == "done"
    evaluations = _counting_evaluations(monkeypatch)
    again = _post(client, tree)
    assert again.status_code == 200, again.text
    # The refreshed record stands against the facts the root carries now, so the stored
    # answer answers, computing nothing, with those facts.
    assert evaluations == []
    assert again.json()["ref"] == first["ref"]
    assert again.json()["summary"]["move_facts"]["dimensionless"] is False
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.analysis_answer", ())
    recomputed = _post(client, tree)
    assert recomputed.status_code == 200, recomputed.text
    assert len(evaluations) == 1
    assert again.json() == recomputed.json()


def _refresh_queues(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Each root version a write queues the refresh of its derived readers for, from here on."""
    queued: list[tuple[str, str]] = []
    monkeypatch.setattr(
        derived_facts_refresh,
        "queue_derived_refreshes",
        lambda _deps, *, spec_id, content_version: queued.append((spec_id, content_version)),
    )
    return queued


def _queueing_rig() -> tuple[Any, ...]:
    """A summed root's client, version store and root, whose writes queue operations."""
    return _rig(
        operation_store=lambda store: LiveOperationStore(store=store, backlog_max=20),
        task_client=FakeTaskClient(),
        task_creates=InlineTaskCreates(),
    )


def _reads_stating_carried_facts(store: FakeVersionRecordDatasetStore) -> set[tuple[str, str]]:
    """Each version a link of which stores a read stating facts a root carries."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, move_facts FROM datasets.version_artifact "
            "WHERE move_facts IS NOT NULL",
            (),
        )
    return {
        (row["subject_id"], row["content_version"])
        for row in rows
        if derived_facts_refresh.states_carried(row["move_facts"].get("facts"))
    }


@pytest.mark.parametrize("path", ["mint", "head_hit", "head_hit_derived"])
def test_each_render_that_links_a_read_of_facts_queues_the_refresh_of_its_version(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A mint's render (`serve`), a head hit's render of a rendering of the version itself, and
    a head hit's render of a version derived from it (`current`) each queue the refresh of the
    derived frames computed from the version whose link now stores the read, once per write."""
    queued = _refresh_queues(monkeypatch)
    client, store, root = _queueing_rig()
    spec_id = root["spec_id"]
    if path == "mint":
        assert queued == [(spec_id, root["content_version"])]
    elif path == "head_hit":
        queued.clear()
        with store.transaction() as tx:
            (minted,) = [
                row
                for row in tx.fetch_all(
                    "SELECT artifact_digest, rendering FROM datasets.version_artifact", ()
                )
                if row["rendering"].get("layout") == "frame"
            ]
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
                ("2000-01-01T00:00:00+00:00", minted["artifact_digest"]),
            )
        served = client.get(f"/api/datasets/{spec_id}?format=parquet&bundle=false&layout=frame")
        assert served.status_code == 200, served.text
        assert queued == [(spec_id, root["content_version"])]
    else:
        queued.clear()
        assert _post(client, _aggregate(root, group_by=[])).status_code == 200
        ((subject_id, content_version),) = queued
        assert subject_id == spec_id
        assert content_version != root["content_version"]
    assert set(queued) <= _reads_stating_carried_facts(store)


def test_a_render_whose_read_the_link_did_not_keep_queues_no_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A link that kept its servable bytes stores none of a write of other bytes, so that write
    queues no refresh; once the bytes age out, the same write replaces them and queues one."""
    _client, store, _tree, _first, deps, _operations, _tasks = _deferred_rig(monkeypatch)
    queued = _refresh_queues(monkeypatch)
    ((subject_id, content_version), *_) = sorted(_reads_stating_carried_facts(store))
    (location,) = [
        location
        for location in deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
        if location.rendering.get("layout") == "frame"
    ]
    digest = deps.artifact_store.put(b"other bytes", tier=Tier.working).digest
    link = ArtifactRecord(
        artifact_digest=digest,
        rendering=location.rendering,
        media_type=location.media_type,
        enrichment_digest=deps.code_index.enrichment_digest,
        move_facts={**location.move_facts, "artifact_digest": digest},
    )

    def write() -> None:
        deps.version_writer.record_artifact(
            subject_id=subject_id, content_version=content_version, artifact=link
        )
        queue_move_facts_refill(
            deps, subject_id=subject_id, content_version=content_version, artifact=link
        )

    write()
    assert queued == []
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
            ("2000-01-01T00:00:00+00:00", location.artifact_digest),
        )
    write()
    assert queued == [(subject_id, content_version)]


def test_the_refill_reads_the_facts_the_render_would_have_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The facts the refill stores are those a render with time to read them states."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )
    (refilled,) = _stored_envelopes(store)
    fresh_client, fresh_store, fresh_root = _rig()
    assert _post(fresh_client, _aggregate(fresh_root, group_by=["recipient"])).status_code == 200
    (rendered,) = _stored_envelopes(fresh_store)

    assert refilled["facts"] == rendered["facts"]


def test_a_read_deferred_on_every_attempt_settles_a_stamped_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each deferred attempt counts on the link and hands the row back to Cloud Tasks; the
    last one allowed settles a stamped null, so the link states none for good under its
    index and no further refill is due."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    monkeypatch.setattr(
        move_facts_refill,
        "file_move_facts",
        lambda *_args, **_kwargs: FileMoveFacts(facts=None, deferred=True),
    )
    (identity,) = [
        operation.request_identity
        for operation_id, _ in tasks.enqueued
        if (operation := operations.get(operation_id)) is not None
        and REFILL_MARKER in operation.request_identity
    ]

    target = refill_target(identity)
    assert target is not None

    def attempt() -> RefillOutcome:
        return refill_move_facts(
            subject_id=identity["subject_id"],
            content_version=identity["content_version"],
            target=target,
            deps=deps,
            final=False,
        )

    outcomes = [attempt() for _ in range(MAX_REFILL_ATTEMPTS + 1)]

    assert outcomes == [
        *[RefillOutcome.DEFERRED] * (MAX_REFILL_ATTEMPTS - 1),
        RefillOutcome.SETTLED,
        RefillOutcome.NOTHING,
    ]
    (envelope,) = _stored_envelopes(store)
    assert ("facts" in envelope, envelope.get("facts")) == (True, None)


def test_a_deferred_attempt_hands_the_row_back_and_the_last_delivery_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    monkeypatch.setattr(
        move_facts_refill,
        "file_move_facts",
        lambda *_args, **_kwargs: FileMoveFacts(facts=None, deferred=True),
    )

    with pytest.raises(OperationTransientFailure):
        run_operation(
            operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
        )
    (envelope,) = _stored_envelopes(store)
    assert envelope["deferred"]["attempts"] == 1
    final = _claim(operations, tasks, final=True)
    run_operation(operation=final, deps=deps, operation_store=operations, is_final_attempt=True)

    (envelope,) = _stored_envelopes(store)
    assert ("facts" in envelope, envelope.get("facts")) == (True, None)
    done = operations.get(final.id)
    assert done is not None and done.state == "done"


def test_a_refill_taken_by_a_worker_of_another_index_runs_again_once_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During a deploy a worker may serve another code index than the render that queued the
    refill, so its facts stamp is not the row's. The worker reads nothing and fails the row
    retryable, leaving the deferred read on the link, so the next serve of the file queues the
    refill again and a worker of the row's index stores the facts."""
    client, store, tree, _first, deps, operations, tasks = _deferred_rig(monkeypatch)
    claimed = _claim(operations, tasks, final=False)

    with monkeypatch.context() as skew:
        skew.setattr(move_facts_refill, "facts_stamp", lambda _index: "another-index-stamp")
        run_operation(operation=claimed, deps=deps, operation_store=operations)

    failed = operations.get(claimed.id)
    assert failed is not None and (failed.state, failed.retryable) == ("failed", True)
    (envelope,) = _stored_envelopes(store)
    assert envelope.get("deferred") == {"attempts": 0, "graph": False}
    assert _post(client, tree).status_code == 200
    operation_id, submission = _refills(operations, tasks)[-1]
    assert (operation_id, submission) == (claimed.id, claimed.submission_count + 1)
    again = operations.claim(
        operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
    )
    assert again is not None
    run_operation(operation=again, deps=deps, operation_store=operations)
    (envelope,) = _stored_envelopes(store)
    assert envelope["facts"] is not None


def test_a_refill_whose_frame_left_every_tier_settles_a_stamped_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    monkeypatch.setattr(move_facts_refill, "linked_stored_frame", lambda *_a, **_k: None)

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    (envelope,) = _stored_envelopes(store)
    assert ("facts" in envelope, envelope.get("facts")) == (True, None)


def test_a_refill_whose_own_frame_left_every_tier_reads_the_base_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The summed root's file links to the version its groupby derives, whose own frame and
    its base version's frame both serve it (`recorded_rendering.serving_frames`). With its own
    frame gone from every tier, the refill reads the base frame, as a render of the version
    would, and stores the facts a render with time to read them states."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    identity, _target = _refill_target(operations, tasks)
    subject_id, content_version = identity["subject_id"], identity["content_version"]
    version = deps.snapshot_reader.read_version(subject_id, content_version)
    assert version is not None and version.base_content_version is not None
    own_frames = [
        location
        for location in deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
        if render.is_canonical_frame_rendering(location.rendering)
    ]
    assert own_frames
    for location in own_frames:
        del deps.artifact_store._objects[(location.artifact_digest, location.tier)]

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    (refilled,) = _stored_envelopes(store)
    fresh_client, fresh_store, fresh_root = _rig()
    assert _post(fresh_client, _aggregate(fresh_root, group_by=["recipient"])).status_code == 200
    (rendered,) = _stored_envelopes(fresh_store)
    assert refilled["facts"] is not None
    assert refilled["facts"] == rendered["facts"]


def _mint_links(store: FakeVersionRecordDatasetStore) -> list[dict[str, Any]]:
    """The move facts the mint's own frame file's link stores, apart from the record the
    analysis wrote on its derived frame's file."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT rendering, move_facts FROM datasets.version_artifact "
            "WHERE move_facts IS NOT NULL AND subject_id NOT LIKE 'ops_%'",
            (),
        )
    return [row["move_facts"] for row in rows if "groupby" not in row["rendering"]]


def _deferred_mint(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    """The version store, the deps, the operation store and the claimed refill of a rig whose
    mint, left too little time, deferred the facts of its file of two StatVars."""
    stores: list[LiveOperationStore] = []

    def operation_store(store: FakeVersionRecordDatasetStore) -> LiveOperationStore:
        stores.append(LiveOperationStore(store=store, backlog_max=20))
        return stores[-1]

    tasks = FakeTaskClient()
    with monkeypatch.context() as short:
        short.setattr(render, "move_facts_deadline", lambda _deadline, *, subject_id: None)
        captured = _captured_deps(short)
        client, store, root = _rig(
            operation_store=operation_store, task_client=tasks, task_creates=InlineTaskCreates()
        )
        assert _post(client, _aggregate(root, group_by=["recipient"])).status_code == 200
    (deferred,) = _mint_links(store)
    assert "facts" not in deferred
    deps = dataclasses.replace(captured[-1], deadline=None)
    operations = stores[0]
    # The mint's file is linked to the version the root names; the root's sum to its own.
    refill = next(
        operation
        for operation_id, submission in tasks.enqueued
        if (
            operation := operations.claim(
                operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
            )
        )
        is not None
        and operation.request_identity["content_version"] == root["content_version"]
    )
    return store, deps, operations, refill


def test_a_mint_that_deferred_its_facts_gains_its_summed_read_through_the_refill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mint left too little time queues the refill of its file of two StatVars. The worker
    runs the summed read over the stored frame and stores the facts a mint with time states."""
    store, deps, operations, refill = _deferred_mint(monkeypatch)
    renders = _counting_renders(monkeypatch)

    run_operation(operation=refill, deps=deps, operation_store=operations)

    assert renders == []
    (refilled,) = _mint_links(store)
    _fresh_client, fresh_store, _fresh_root = _rig()
    (minted,) = _mint_links(fresh_store)
    assert refilled["facts"] is not None
    assert refilled["facts"]["summed_read"] == {"refusal": None, "stat_vars": 2}
    assert refilled["facts"] == minted["facts"]


def _refill_identities(operations: LiveOperationStore, tasks: FakeTaskClient) -> list[Any]:
    return [
        operation.request_identity
        for operation_id, _ in tasks.enqueued
        if (operation := operations.get(operation_id)) is not None
        and REFILL_MARKER in operation.request_identity
    ]


def test_a_link_re_rendered_to_new_bytes_queues_a_refill_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the refill has read the facts of the summed file, its file ages out and a render
    links new bytes with a deferred read: those bytes queue a refill of their own, which the
    refill of the old bytes does not answer. A write the link did not keep queues nothing."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )
    (identity,) = _refill_identities(operations, tasks)
    subject_id, content_version = identity["subject_id"], identity["content_version"]
    reader = deps.snapshot_reader
    (location,) = [
        location
        for location in reader.read_artifact_locations(subject_id, content_version)
        if location.rendering_key == identity[REFILL_MARKER]
    ]

    def write(digest: str) -> None:
        link = ArtifactRecord(
            artifact_digest=digest,
            rendering=location.rendering,
            media_type=location.media_type,
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts=deferred_move_facts(
                artifact_digest=digest, stamp=identity["stamp"], attempts=0, graph=False
            ),
        )
        deps.version_writer.record_artifact(
            subject_id=subject_id, content_version=content_version, artifact=link
        )
        queue_move_facts_refill(
            deps, subject_id=subject_id, content_version=content_version, artifact=link
        )

    def stored(data: bytes) -> str:
        return deps.artifact_store.put(data, tier=Tier.working).digest

    # The old bytes are servable, so the link keeps them and the stored facts.
    write(stored(b"other bytes"))
    assert len(_refill_identities(operations, tasks)) == 1
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
            ("2000-01-01T00:00:00+00:00", location.artifact_digest),
        )
    replaced = stored(b"new bytes")
    write(replaced)

    old, new = _refill_identities(operations, tasks)
    assert (old["artifact_digest"], new["artifact_digest"]) == (location.artifact_digest, replaced)
    old_target = refill_target(old)
    assert old_target is not None
    assert (
        refill_move_facts(
            subject_id=subject_id,
            content_version=content_version,
            target=old_target,
            deps=deps,
            final=False,
        )
        is RefillOutcome.NOTHING
    )


def _summed_links(store: FakeVersionRecordDatasetStore) -> list[tuple[str, dict[str, Any]]]:
    """The digest and the stored move facts of each link of the root's summed file."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering, move_facts FROM datasets.version_artifact "
            "WHERE move_facts IS NOT NULL",
            (),
        )
    return [
        (row["artifact_digest"], row["move_facts"]) for row in rows if "groupby" in row["rendering"]
    ]


def test_a_refill_whose_first_queue_failed_is_queued_by_the_next_serve_of_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The render's queue finds the backlog full, so no refill row is written and the link
    keeps its deferred read. The next analysis serves the same linked file, which queues the
    refill, and the worker stores the facts with that link, whose bytes stay the ones served."""

    def full(*_args: object, **_kwargs: object) -> object:
        raise OperationBacklogFull(in_flight=20, limit=20)

    with monkeypatch.context() as admission:
        admission.setattr(LiveOperationStore, "create_or_get", full)
        client, store, tree, _first, deps, operations, tasks = _deferred_rig(admission)
    assert _refill_identities(operations, tasks) == []
    ((digest, deferred),) = _summed_links(store)
    assert deferred.get("deferred") == {"attempts": 0, "graph": False}
    renders = _counting_renders(monkeypatch)

    served = _post(client, tree)

    assert served.status_code == 200, served.text
    assert renders == []
    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest
    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )
    ((refilled_digest, refilled),) = _summed_links(store)
    assert refilled_digest == digest
    assert refilled["facts"] is not None
    # A served link storing a read queues nothing more.
    assert _post(client, tree).status_code == 200
    assert len(_refill_identities(operations, tasks)) == 1


class _HeldCreates:
    """Holds each create it is offered, for the test to run once the response has left, as
    the surface's pool runs one on its own thread in an empty context."""

    def __init__(self) -> None:
        self.held: list[Callable[[], object]] = []

    def offer[T](self, create: Callable[[], T]) -> Future[T]:
        self.held.append(create)
        return Future()


def test_a_stored_answer_queues_its_refill_off_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The render's queue finds the backlog full, so the link keeps its deferred read. The next
    analysis answers from its stored answer having read no link and written no refill row,
    and hands the queue to the task create pool, whose run, in an empty context, queues the
    refill of the served file."""
    creates = _HeldCreates()

    def full(*_args: object, **_kwargs: object) -> object:
        raise OperationBacklogFull(in_flight=20, limit=20)

    with monkeypatch.context() as admission:
        admission.setattr(LiveOperationStore, "create_or_get", full)
        client, store, tree, _first, _deps, operations, tasks = _deferred_rig(
            admission, task_creates=creates
        )
    creates.held.clear()
    ((digest, _deferred),) = _summed_links(store)
    evaluations = _counting_evaluations(monkeypatch)

    served = _post(client, tree)

    assert served.status_code == 200, served.text
    assert evaluations == []
    assert _refill_identities(operations, tasks) == []
    (queue,) = creates.held
    contextvars.Context().run(queue)
    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest


def _refill_target(operations: LiveOperationStore, tasks: FakeTaskClient) -> tuple[Any, Any]:
    """The identity of the one refill queued and the target it names."""
    (identity,) = _refill_identities(operations, tasks)
    target = refill_target(identity)
    assert target is not None
    return identity, target


def test_a_refill_whose_deadline_passes_mid_file_reads_no_later_row_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refill reads the file's row groups with the columns the facts keep, and checks its
    deadline before each: once it passes after the first group, no later group is decoded and
    the read is deferred."""
    monkeypatch.setattr(formats, "_PARQUET_ROW_GROUP_ROWS", 1)
    _store, deps, _operations, refill = _deferred_mint(monkeypatch)
    identity = refill.request_identity
    target = refill_target(identity)
    assert target is not None
    read: list[tuple[int, list[str]]] = []
    read_row_group = pq.ParquetFile.read_row_group

    def timed_out_after(self: pq.ParquetFile, *args: Any, **kwargs: Any) -> Any:
        group = read_row_group(self, *args, **kwargs)
        read.append((self.num_row_groups, group.column_names))
        monkeypatch.setattr(render, "_monotonic", lambda: math.inf)
        return group

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", timed_out_after)

    outcome = refill_move_facts(
        subject_id=identity["subject_id"],
        content_version=identity["content_version"],
        target=target,
        deps=deps,
        final=False,
    )

    assert outcome is RefillOutcome.DEFERRED
    ((groups, columns),) = read
    assert groups > 1
    # The facts' growth reads the values; `status` no root reads.
    assert "status" not in columns and {"value", "stat_var"} <= set(columns)


def test_a_refill_whose_pinned_copy_is_gone_reads_the_working_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The link's pinned location names an object its tier no longer holds, while the working
    tier holds the bytes intact: the refill reads them there and stores the facts."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    ((digest, _deferred),) = _summed_links(store)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
            "VALUES (%s, %s, %s, %s)",
            (digest, "pinned", "pinned-bucket", f"artifacts/{digest}"),
        )

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    ((_digest, refilled),) = _summed_links(store)
    assert refilled["facts"] is not None


def test_a_refill_stores_nothing_over_a_link_written_while_it_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the refill reads, a render under a later code index stores its own read with the
    link. The refill's facts, read under the earlier stamp, leave that read in place."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    identity, target = _refill_target(operations, tasks)
    ((digest, _deferred),) = _summed_links(store)
    (location,) = [
        location
        for location in deps.snapshot_reader.read_artifact_locations(
            identity["subject_id"], identity["content_version"]
        )
        if location.rendering_key == target.rendering_key
    ]
    later = {"artifact_digest": digest, "stamp": "stamp-later", "facts": None}
    file_move_facts = move_facts_refill.file_move_facts

    def raced(*args: Any, **kwargs: Any) -> FileMoveFacts:
        read = file_move_facts(*args, **kwargs)
        deps.version_writer.record_artifact(
            subject_id=identity["subject_id"],
            content_version=identity["content_version"],
            artifact=ArtifactRecord(
                artifact_digest=digest,
                rendering=location.rendering,
                media_type=location.media_type,
                enrichment_digest=deps.code_index.enrichment_digest,
                move_facts=later,
            ),
        )
        return read

    monkeypatch.setattr(move_facts_refill, "file_move_facts", raced)

    outcome = refill_move_facts(
        subject_id=identity["subject_id"],
        content_version=identity["content_version"],
        target=target,
        deps=deps,
        final=False,
    )

    assert outcome is RefillOutcome.NOTHING
    assert _summed_links(store) == [(digest, later)]


def _stale(envelope: dict[str, Any], kind: str) -> dict[str, Any] | None:
    """`envelope`, a link's read under the serving index, as a link written earlier stores
    it: read under the facts' previous format or another code index, or not read at all."""
    stamp = envelope["stamp"]
    if kind == "previous_format":
        index_hash, _format = stamp.rsplit(".", 1)
        return {**envelope, "stamp": f"{index_hash}.3"}
    if kind == "other_index":
        return {**envelope, "stamp": "earlier-index-hash+" + stamp.split("+", 1)[1]}
    return None


def _stale_rig(monkeypatch: pytest.MonkeyPatch, kind: str) -> tuple[Any, ...]:
    """A summed root's client whose first analysis read the facts of the root's file, with
    its link then made stale (`_stale`): the client, the version store, the tree, the deps
    the analysis ran with, its operation store and task client, the file's digest and the
    read its link stored."""
    stores: list[LiveOperationStore] = []

    def operation_store(store: FakeVersionRecordDatasetStore) -> LiveOperationStore:
        stores.append(LiveOperationStore(store=store, backlog_max=20))
        return stores[-1]

    tasks = FakeTaskClient()
    client, store, root = _rig(
        operation_store=operation_store, task_client=tasks, task_creates=InlineTaskCreates()
    )
    tree = _aggregate(root, group_by=["recipient"])
    captured = _captured_deps(monkeypatch)
    assert _post(client, tree).status_code == 200
    deps = dataclasses.replace(captured[-1], deadline=None)
    ((digest, current_read),) = _summed_links(store)
    assert current_read["facts"] is not None
    _store_link_facts(store, digest, _stale(current_read, kind))
    return client, store, tree, deps, stores[0], tasks, digest, current_read


def _store_link_facts(
    store: FakeVersionRecordDatasetStore, digest: str, move_facts: dict[str, Any] | None
) -> None:
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_artifact SET move_facts = %s WHERE artifact_digest = %s",
            (move_facts, digest),
        )


@pytest.mark.parametrize("kind", ["previous_format", "other_index", "unread"])
def test_a_served_link_whose_facts_are_stale_queues_one_refill_and_gains_them(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A link that stores facts read under the facts' previous format or another code index,
    or none, and no deferred read, states none on serve and queues one refill, which stores
    the facts under the serving index with no render. A serve while the row is live, and a
    serve after the refill, queue nothing more."""
    client, store, tree, deps, operations, tasks, digest, current_read = _stale_rig(
        monkeypatch, kind
    )
    assert _refill_identities(operations, tasks) == []
    renders = _counting_renders(monkeypatch)

    served = _post(client, tree)
    again = _post(client, tree)

    assert served.status_code == again.status_code == 200, served.text
    assert renders == []
    # Facts read under another stamp state none, so the answer carries none of its measure.
    assert served.json()["summary"]["move_facts"]["dimensionless"] is None
    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest
    assert identity["stamp"] == current_read["stamp"]
    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )
    assert _summed_links(store) == [(digest, current_read)]
    assert _post(client, tree).status_code == 200
    assert len(_refill_identities(operations, tasks)) == 1


def test_a_stale_link_refill_leaves_a_read_written_under_another_index_since(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between the serve that queued a stale link's refill and the refill, a render under
    another code index stores its read with the link. The refill, whose row names the stamp
    the link stored when served, leaves that read in place."""
    client, store, tree, deps, operations, tasks, digest, _read = _stale_rig(
        monkeypatch, "previous_format"
    )
    assert _post(client, tree).status_code == 200
    identity, target = _refill_target(operations, tasks)
    later = {"artifact_digest": digest, "stamp": "stamp-later", "facts": None}
    _store_link_facts(store, digest, later)

    outcome = refill_move_facts(
        subject_id=identity["subject_id"],
        content_version=identity["content_version"],
        target=target,
        deps=deps,
        final=False,
    )

    assert outcome is RefillOutcome.NOTHING
    assert _summed_links(store) == [(digest, later)]


class _FreedWithinSeconds:
    """The facts' fold permits as another render's facts hold them, freeing one within
    `seconds`: a wait at least that long takes it, a shorter one does not."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def acquire(self, timeout: float) -> bool:
        return timeout >= self.seconds

    def release(self) -> None:
        pass


def test_a_refill_waits_for_the_facts_fold_permit_up_to_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off the request, the refill's summed read waits for a facts' fold permit until its own
    deadline, well past a render's `_FACTS_PERMIT_WAIT_S`, so a permit another render frees
    within a few seconds lets the first attempt store the facts in place of a stamped null."""
    store, deps, _operations, refill = _deferred_mint(monkeypatch)
    target = refill_target(refill.request_identity)
    assert target is not None
    monkeypatch.setattr(render, "_facts_fold_permits", lambda: _FreedWithinSeconds(5.0))

    outcomes = [
        refill_move_facts(
            subject_id=refill.request_identity["subject_id"],
            content_version=refill.request_identity["content_version"],
            target=target,
            deps=deps,
            final=False,
        )
        for _ in range(MAX_REFILL_ATTEMPTS)
    ]

    assert outcomes == [
        RefillOutcome.STORED,
        *[RefillOutcome.NOTHING] * (MAX_REFILL_ATTEMPTS - 1),
    ]
    (refilled,) = _mint_links(store)
    assert refilled["facts"] is not None
    assert refilled["facts"]["summed_read"] == {"refusal": None, "stat_vars": 2}


def test_a_deferral_after_a_refill_that_found_nothing_is_queued_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refill runs while the link stores another read, finds nothing to refill and
    completes. A later render links the same bytes with a deferred read under the same
    stamp, so the next serve of the file queues the completed row again and the worker
    stores the facts."""
    client, store, tree, _first, deps, operations, tasks = _deferred_rig(monkeypatch)
    ((digest, deferred),) = _summed_links(store)
    _store_link_facts(
        store, digest, {"artifact_digest": digest, "stamp": "stamp-later", "facts": None}
    )
    claimed = _claim(operations, tasks, final=False)
    run_operation(operation=claimed, deps=deps, operation_store=operations)
    done = operations.get(claimed.id)
    assert done is not None and done.state == "done"
    _store_link_facts(store, digest, deferred)

    assert _post(client, tree).status_code == 200

    *_, (operation_id, submission) = _refills(operations, tasks)
    assert (operation_id, submission) == (claimed.id, claimed.submission_count + 1)
    again = operations.claim(
        operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
    )
    assert again is not None
    run_operation(operation=again, deps=deps, operation_store=operations)
    ((_digest, refilled),) = _summed_links(store)
    assert refilled["facts"] is not None


def test_a_stale_link_refill_deferred_again_stays_one_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale link's refill defers and leaves a deferred read on the link. The next serve of
    the file finds the row for the link, the file and the stamp live and queues no second
    operation."""
    client, _store, tree, deps, operations, tasks, _digest, _read = _stale_rig(
        monkeypatch, "previous_format"
    )
    assert _post(client, tree).status_code == 200
    identity, target = _refill_target(operations, tasks)
    monkeypatch.setattr(
        move_facts_refill,
        "file_move_facts",
        lambda *_args, **_kwargs: FileMoveFacts(facts=None, deferred=True),
    )
    assert (
        refill_move_facts(
            subject_id=identity["subject_id"],
            content_version=identity["content_version"],
            target=target,
            deps=deps,
            final=False,
        )
        is RefillOutcome.DEFERRED
    )

    assert _post(client, tree).status_code == 200

    assert _refill_identities(operations, tasks) == [identity]
