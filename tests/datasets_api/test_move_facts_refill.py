"""The refill of deferred move facts (`datasets_api.operations.move_facts_refill`): a render left
too little time links its file with a deferred read and queues one refill; the worker reads the
facts from the stored frame and the file, with no render, and stores them with the link, so a
later analysis states them; a read deferred on every attempt settles a stamped null."""

from __future__ import annotations

import contextvars
import dataclasses
import logging
import math
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, cast

import pyarrow.parquet as pq
import pytest

from artifact_store import Tier
from datasets_api import analysis, current, ledger, move_facts, pricing, render
from datasets_api.manifest_models import deferred_move_facts
from datasets_api.operation_store import LiveOperationStore, OperationBacklogFull
from datasets_api.operations import move_facts_refill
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
from datasets_api.render import FileMoveFacts, RenderedDefinition, render_and_store
from datasets_api.versions import ArtifactRecord
from dc_graph import GraphCapExceededError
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
    """The options of each file rendered from now on of a version an analysis did not compute:
    a run that computes stores its own frame's file (`doors.publish.store_published_frame`),
    which no root reads, so it is left out."""
    renders: list[object] = []

    def recorded(**kwargs: Any) -> RenderedDefinition:
        if not str(kwargs["spec"]["spec_id"]).startswith("ops_"):
            renders.append(kwargs["options"])
        return render_and_store(**kwargs)

    for module in (current, render):
        monkeypatch.setattr(module, "render_and_store", recorded)
    return renders


def test_a_deferred_link_gains_its_facts_through_the_refill_with_no_file_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deferred read queues one refill. The worker stores the facts with the link from the
    stored frame and the file, rendering nothing, and the next analysis over the root, whose
    stored record no longer stands against them, computes again and states the facts its root
    now carries."""
    client, store, tree, first, deps, operations, tasks = _deferred_rig(monkeypatch)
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
    evaluations = _counting_evaluations(monkeypatch)
    again = _post(client, tree)
    assert again.status_code == 200, again.text
    # The record written while the root's facts were absent does not stand against them.
    assert len(evaluations) == 1
    assert again.json()["ref"] == first["ref"]
    assert again.json()["summary"]["move_facts"]["dimensionless"] is False
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.analysis_answer", ())
    recomputed = _post(client, tree)
    assert recomputed.status_code == 200, recomputed.text
    assert len(evaluations) == 2
    assert again.json() == recomputed.json()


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


def _derived_frames(deps: Any, identity: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """The canonical frame links of the derived version the refill names and of its base."""
    subject_id, content_version = identity["subject_id"], identity["content_version"]
    version = deps.snapshot_reader.read_version(subject_id, content_version)
    assert version is not None and version.base_content_version is not None

    def frames(content: str) -> list[Any]:
        return [
            location
            for location in deps.snapshot_reader.read_artifact_locations(subject_id, content)
            if render.is_canonical_frame_rendering(location.rendering)
        ]

    own, base = frames(content_version), frames(version.base_content_version)
    assert own and base
    return own, base


def _states_the_rendered_facts(store: FakeVersionRecordDatasetStore) -> None:
    """The summed file's link stores the facts a render with time to read them states."""
    (refilled,) = _stored_envelopes(store)
    fresh_client, fresh_store, fresh_root = _rig()
    assert _post(fresh_client, _aggregate(fresh_root, group_by=["recipient"])).status_code == 200
    (rendered,) = _stored_envelopes(fresh_store)
    assert refilled["facts"] is not None
    assert refilled["facts"] == rendered["facts"]


@pytest.mark.parametrize(
    ("past", "asked_base"),
    [
        pytest.param("base", [False], id="base-past-reads-own"),
        pytest.param("own", [False, True], id="own-past-reads-base"),
    ],
)
def test_a_refill_prices_each_frame_before_it_reads_it(
    monkeypatch: pytest.MonkeyPatch, past: str, asked_base: list[bool]
) -> None:
    """The summed root's file links to the version its groupby derives, served by its own
    frame and then its base version's. The refill prices each frame alone, in that order, just
    before it reads it: with the base frame priced past the worker's ledger it reads its own
    frame and never prices the base; with its own frame past the ledger it passes over it and
    reads the base. Either way it stores the facts a render with time to read them states."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    identity, _target = _refill_target(operations, tasks)
    own, base = _derived_frames(deps, identity)
    priced_past = {location.artifact_digest for location in (base if past == "base" else own)}
    base_digests = {location.artifact_digest for location in base}
    asked: list[bool] = []
    priced = pricing.facts_refill

    def one_past_the_ledger(copies: Any, **kwargs: Any) -> pricing.Price:
        asked.append(any(copy.artifact_digest in base_digests for copy in copies))
        over = any(copy.artifact_digest in priced_past for copy in copies)
        return priced(copies, **{**kwargs, "rows": 10**12 if over else kwargs["rows"]})

    monkeypatch.setattr(pricing, "facts_refill", one_past_the_ledger)

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    assert asked == asked_base
    _states_the_rendered_facts(store)


def test_a_refill_whose_own_frame_is_left_as_a_frame1_past_the_decode_bound_reads_the_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The derived version's canonical frame left every tier and its one other copy is a frame1
    document recorded past the decode bound, which `render.linked_stored_frame` refuses
    (`Frame1PastDecodeBound`). The refill counts that frame as gone and reads the base
    version's frame, as a render of the version would."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    identity, _target = _refill_target(operations, tasks)
    own, _base = _derived_frames(deps, identity)
    for location in own:
        del deps.artifact_store._objects[(location.artifact_digest, location.tier)]
    own_digests = {location.artifact_digest for location in own}
    frame1 = dataclasses.replace(
        own[0],
        media_type=formats.FRAME1_MEDIA_TYPE,
        rendering={},
        size_bytes=deps.settings.frame1_decode_max_bytes + 1,
    )
    refused: list[str] = []
    linked = move_facts_refill.linked_stored_frame

    def with_frame1(links: Any, **kwargs: Any) -> Any:
        if not any(link.artifact_digest in own_digests for link in links):
            return linked(links, **kwargs)
        try:
            return linked([*links, frame1], **kwargs)
        except render.Frame1PastDecodeBound:
            refused.append("own")
            raise

    monkeypatch.setattr(move_facts_refill, "linked_stored_frame", with_frame1)

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    assert refused == ["own"]
    _states_the_rendered_facts(store)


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


def _deferred_mint(monkeypatch: pytest.MonkeyPatch, *, by: str = "time") -> tuple[Any, ...]:
    """`_deferred_mint_rig`'s version store, deps, operation store and claimed refill."""
    return _deferred_mint_rig(monkeypatch, by=by)[:4]


def _deferred_mint_rig(monkeypatch: pytest.MonkeyPatch, *, by: str = "time") -> tuple[Any, ...]:
    """The version store, the deps, the operation store and the claimed refill of a rig whose
    mint deferred the facts of its file of two StatVars: left too little time (`by="time"`),
    or priced without the summed read's fold (`by="price"`), the fold priced past any class
    cap so the render's price with it passes the ledger's cap and the render alone fits
    (`pricing.render_with_facts`). The refill is priced as the worker prices it."""
    stores: list[LiveOperationStore] = []

    def operation_store(store: FakeVersionRecordDatasetStore) -> LiveOperationStore:
        stores.append(LiveOperationStore(store=store, backlog_max=20))
        return stores[-1]

    tasks = FakeTaskClient()
    with monkeypatch.context() as short:
        if by == "time":
            short.setattr(render, "move_facts_deadline", lambda _deadline, *, subject_id: None)
        else:
            short.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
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
    return store, deps, operations, refill, client, root, tasks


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
        # The other render writes from its own thread, holding no reservation of the refill's.
        writer = threading.Thread(
            target=deps.version_writer.record_artifact,
            kwargs={
                "subject_id": identity["subject_id"],
                "content_version": identity["content_version"],
                "artifact": ArtifactRecord(
                    artifact_digest=digest,
                    rendering=location.rendering,
                    media_type=location.media_type,
                    enrichment_digest=deps.code_index.enrichment_digest,
                    move_facts=later,
                ),
            },
        )
        writer.start()
        writer.join()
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


def test_a_mint_whose_price_cannot_hold_the_summed_read_defers_it_to_the_refill(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A mint whose render priced with the summed read's fold passes its class's cap renders
    priced alone and runs no summed read: its file of two StatVars links a deferred read,
    logged as skipped, and queues the refill. The worker, under a reservation of its own
    priced for the fold (`pricing.facts_refill`), states the facts a mint whose price holds
    the fold states at once."""
    caplog.set_level(logging.INFO, logger=move_facts.__name__)
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")
    assert any(
        "the render's reservation did not price the summed read" in record.getMessage()
        for record in caplog.records
    )
    asked: list[pricing.Price] = []
    priced = pricing.facts_refill

    def asking(*args: Any, **kwargs: Any) -> pricing.Price:
        asked.append(priced(*args, **kwargs))
        return asked[-1]

    monkeypatch.setattr(pricing, "facts_refill", asking)

    run_operation(operation=refill, deps=deps, operation_store=operations)

    (refilled,) = _mint_links(store)
    _fresh_client, fresh_store, _fresh_root = _rig()
    (minted,) = _mint_links(fresh_store)
    assert minted["facts"]["summed_read"] == {"refusal": None, "stat_vars": 2}
    assert refilled["facts"] == minted["facts"]
    ((kind, held),) = [(price.kind, price.bytes) for price in asked]
    assert kind is pricing.PriceKind.facts_refill
    assert held <= deps.materialise_ledger.cap(ledger.CallerClass.background)


def test_a_refill_the_ledger_declines_is_released_for_a_later_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refill reserves as the background class with no wait. While other holders leave it
    no room, the ledger declines it, the row goes back to Cloud Tasks and the link keeps its
    deferred read; a later delivery, once the bytes are free, states the facts."""
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")
    held_ledger = deps.materialise_ledger
    holding = held_ledger.reserve(
        held_ledger.cap(ledger.CallerClass.outside), caller=ledger.CallerClass.outside, timeout=0
    )
    assert holding is not None
    try:
        with pytest.raises(OperationTransientFailure):
            run_operation(operation=refill, deps=deps, operation_store=operations)
    finally:
        holding.release()
    (still,) = _mint_links(store)
    assert "facts" not in still

    again = operations.claim(
        refill.id,
        submission_count=refill.submission_count,
        lease_seconds=60,
        final_delivery=False,
    )
    assert again is not None
    run_operation(operation=again, deps=deps, operation_store=operations)
    (refilled,) = _mint_links(store)
    assert refilled["facts"]["summed_read"] == {"refusal": None, "stat_vars": 2}


def _naming(monkeypatch: pytest.MonkeyPatch) -> tuple[list[object], list[tuple[bool, object]]]:
    """Make the facts of each refill pass read a name their cells lack, `country/R0001`,
    through the lookup the refill hands `render.file_move_facts`, from inside the tap's read
    (`move_facts.MoveFactsTap.facts`), as its type read does. Returns the lookup each pass was
    handed and, for each read past that name, whether a reservation was held and its answer."""
    lookups: list[object] = []
    answered: list[tuple[bool, object]] = []
    file_move_facts = move_facts_refill.file_move_facts

    def handed(*args: Any, **kwargs: Any) -> FileMoveFacts:
        lookups.append(kwargs["enrichment"])
        return file_move_facts(*args, **kwargs)

    facts = move_facts.MoveFactsTap._facts

    def naming(self: move_facts.MoveFactsTap, deadline: float) -> Any:
        answer = cast("Any", lookups[-1]).lookup(["country/R0001"])
        answered.append((ledger.holding(), answer))
        return facts(self, deadline)

    monkeypatch.setattr(move_facts_refill, "file_move_facts", handed)
    monkeypatch.setattr(move_facts.MoveFactsTap, "_facts", naming)
    return lookups, answered


def test_a_refill_reads_the_names_its_facts_need_holding_no_reservation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The refill reads a name the facts ask for from the graph between two reservations,
    never under one (`pricing`, rule 3). The first pass ends at that name, reading no more of
    facts it would discard and logging no failed read; the second reads the facts with it."""
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")
    graph_reads: list[bool] = []
    lookup = deps.enrichment.lookup

    def watched(refs: Any, **kwargs: Any) -> Any:
        graph_reads.append(ledger.holding())
        return lookup(refs, **kwargs)

    monkeypatch.setattr(deps.enrichment, "lookup", watched)
    lookups, answered = _naming(monkeypatch)
    caplog.set_level(logging.INFO, logger=move_facts.__name__)

    run_operation(operation=refill, deps=deps, operation_store=operations)

    assert graph_reads == [False]
    assert len(lookups) == 2
    assert answered == [(True, lookup(["country/R0001"]))]
    assert not any(
        move_facts.MOVE_FACTS_FAILED_MARKER in record.getMessage() for record in caplog.records
    )
    (refilled,) = _mint_links(store)
    assert refilled["facts"] is not None


def test_a_refill_whose_name_read_passes_its_byte_cap_counts_a_deferred_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name read that raises anything, here a response past its byte cap, defers the read:
    the link counts one attempt and the row goes back to Cloud Tasks, so the link settles
    after `MAX_REFILL_ATTEMPTS` as any deferred read does."""
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")

    def capped(refs: Any, **_kwargs: Any) -> Any:
        raise GraphCapExceededError("past the cap", cap_kind="bytes", cap=1, observed=2)

    monkeypatch.setattr(deps.enrichment, "lookup", capped)
    _naming(monkeypatch)

    with pytest.raises(OperationTransientFailure):
        run_operation(operation=refill, deps=deps, operation_store=operations)

    (still,) = _mint_links(store)
    assert "facts" not in still and still["deferred"]["attempts"] == 1


def test_a_refill_priced_past_the_ledger_settles_a_stamped_null(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A refill whose price passes the cap of the worker's one-holder ledger fits no worker of
    these settings: it reads nothing, logs `over_ledger`, settles a stamped null and completes
    the row on its first delivery. A price within the cap that the ledger declines while
    another holder takes its room is released instead
    (`test_a_refill_the_ledger_declines_is_released_for_a_later_delivery`)."""
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")
    monkeypatch.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
    caplog.set_level(logging.WARNING, logger=move_facts_refill.__name__)

    run_operation(operation=refill, deps=deps, operation_store=operations)

    (settled,) = _mint_links(store)
    assert ("facts" in settled, settled.get("facts")) == (True, None)
    assert settled["stamp"] == refill.request_identity["stamp"]
    done = operations.get(refill.id)
    assert done is not None and done.state == "done"
    assert [record.getMessage().endswith("(over_ledger)") for record in caplog.records] == [True]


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


def test_an_over_ledger_null_is_read_again_once_the_worker_ledger_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refill priced past the worker's ledger settles a null that records the ledger it
    passed (`single_holder_bytes`). A root read under the same ledger queues nothing more;
    once the deployment's one-holder ledger is larger, here by a larger
    `DATASETS_ASYNC_MAX_ROWS`, the next root read treats the null as unread and queues the
    refill, which states the facts."""
    client, store, tree, _first, deps, operations, tasks = _deferred_rig(monkeypatch)
    with monkeypatch.context() as past:
        past.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
        run_operation(
            operation=_claim(operations, tasks, final=False),
            deps=deps,
            operation_store=operations,
        )
    ((digest, settled),) = _summed_links(store)
    assert settled["facts"] is None
    assert settled["over_ledger"] == {"ledger_bytes": deps.settings.single_holder_bytes}

    assert _post(client, tree).status_code == 200
    assert _refills(operations, tasks) == []

    monkeypatch.setenv("DATASETS_ASYNC_MAX_ROWS", str(deps.settings.async_max_rows * 2))
    assert _post(client, tree).status_code == 200
    *_, (operation_id, submission) = _refills(operations, tasks)
    again = operations.claim(
        operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
    )
    assert again is not None
    run_operation(operation=again, deps=deps, operation_store=operations)

    ((same, refilled),) = _summed_links(store)
    assert same == digest
    assert refilled["facts"] is not None
