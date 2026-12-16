"""The refill of unread move facts (`dfo_apis.datasets.serving.reads.move_facts_refill`): a render left
too little time stores no row for its file's facts and queues one refill; the worker reads the
facts from the stored frame and the file, with no render, and inserts their row under the
serving key, so a later analysis states them. A refill that ends unread goes back to Cloud
Tasks, one that no delivery reads completes with nothing stored, and a completed refill is
tried once more under the next catalogue build."""

from __future__ import annotations

import ast
import contextvars
import dataclasses
import functools
import inspect
import json
import logging
import math
import sys
import threading
import time
import typing
from collections.abc import Callable
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts

from dfo_apis.datasets.admission import ledger, pricing
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.runner import computing
from dfo_apis.datasets.doors.worker.runner import OperationTransientFailure, run_operation
from dfo_apis.datasets.frames import move_facts
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.render import render_and_store as render_render_and_store
from dfo_apis.datasets.render import renditions, streaming
from dfo_apis.datasets.render import reshape as render
from dfo_apis.datasets.render.render_and_store import (
    FileMoveFacts,
    RenderedDefinition,
    render_and_store,
)
from dfo_apis.datasets.render.renditions import (
    artifact_rendering,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.operations import move_facts_sweep
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, OperationBacklogFull
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import (
    InlineTaskCreates,
    TaskCreatePool,
    TaskCreates,
    offering_creates,
)
from dfo_apis.datasets.serving.reads import frame_rendering as current
from dfo_apis.datasets.serving.reads import move_facts_refill
from dfo_apis.datasets.serving.reads.move_facts_refill import (
    REFILL_MARKER,
    FactsUnread,
    RefillOutcome,
    RefillQueueDeps,
    ensure_refill,
    queue_move_facts_refill,
    refill_move_facts,
    refill_target,
)
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    enriched_rendering_key,
)
from dfo_apis.datasets.wire.models.manifest import ArtifactEntryModel, FactsKey, Manifest, facts_row
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.records.versions import NO_PARTY_ROLE, ArtifactRecord
from dfo_apis.datasets.wire.schema import OperationResource
from dfo_apis.maintenance.recipes import replay as recipe_replay
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records import snapshot as snapshot_module
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    StoredArtifactLocation,
)
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.output import formats
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY
from dfo_data_tools.release.serving.service import Release
from tests.apis.datasets import test_analysis_summed_roots as summed_roots
from tests.apis.datasets._deps_doubles import fake_deps
from tests.apis.datasets._description_doubles import _FakeHeadStore
from tests.apis.datasets._operation_store import CutInOperationStore, cut_in_task_client, cutting_in
from tests.apis.datasets._release_doubles import IndexServingRelease
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.computed import test_exports
from tests.apis.datasets.test_analysis_summed_roots import _aggregate, _post, _rig
from tests.apis.datasets.test_render_ahead import _captured_deps
from tests.apis.search.support._fake_coverage import build_coverage_index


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
        short.setattr(
            render_render_and_store, "move_facts_deadline", lambda _deadline, *, subject_id: None
        )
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


def _facts_rows(store: FakeVersionRecordDatasetStore, *, summed: bool) -> list[Any]:
    """The digest and the move facts row of each file of a dataset version linked under a
    rendering that names a `groupby` (`summed`) or none, in the order the rows were stored."""
    with store.transaction() as tx:
        links = tx.fetch_all(
            "SELECT subject_id, content_version, artifact_digest, rendering "
            "FROM datasets.version_artifact WHERE subject_id NOT LIKE 'ops_%'",
            (),
        )
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, artifact_digest, move_facts "
            "FROM datasets.move_facts ORDER BY written_at, stamp, judged",
            (),
        )
    files = {
        (link["subject_id"], link["content_version"], link["artifact_digest"])
        for link in links
        if ("groupby" in link["rendering"]) is summed
    }
    return [
        (row["artifact_digest"], row["move_facts"])
        for row in rows
        if (row["subject_id"], row["content_version"], row["artifact_digest"]) in files
    ]


def _summed_links(store: FakeVersionRecordDatasetStore) -> list[tuple[str, dict[str, Any]]]:
    """The digest and the move facts row of the root's summed file, one per key stored."""
    return _facts_rows(store, summed=True)


def _stored_envelopes(store: FakeVersionRecordDatasetStore) -> list[dict[str, Any]]:
    """The move facts rows of the root's summed file: the file of a `groupby`, which the
    analysis rendered, apart from the mint's own file."""
    return [row for _digest, row in _summed_links(store)]


def _mint_links(store: FakeVersionRecordDatasetStore) -> list[dict[str, Any]]:
    """The move facts rows of the mint's own frame file, apart from the root's summed file and
    the record the analysis wrote for its derived frame's file."""
    return [row for _digest, row in _facts_rows(store, summed=False)]


def _summed_digest(store: FakeVersionRecordDatasetStore) -> str:
    """The digest of the root's summed frame-layout file, stored with facts or not."""
    with store.transaction() as tx:
        links = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id NOT LIKE 'ops_%'",
            (),
        )
    (digest,) = {
        link["artifact_digest"]
        for link in links
        if "groupby" in link["rendering"] and link["rendering"].get("layout") == "frame"
    }
    return digest


def _store_link_facts(
    store: FakeVersionRecordDatasetStore, digest: str, move_facts: dict[str, Any] | None
) -> None:
    """Make `move_facts` the one move facts row of the file of `digest`; `None` leaves it
    with none."""
    with store.transaction() as tx:
        (link, *_) = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_artifact "
            "WHERE artifact_digest = %s",
            (digest,),
        )
        tx.execute("DELETE FROM datasets.move_facts WHERE artifact_digest = %s", (digest,))
        if move_facts is None:
            return
        tx.execute(
            "INSERT INTO datasets.move_facts (subject_id, content_version, artifact_digest, "
            "stamp, judged, move_facts, written_at) VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                link["subject_id"],
                link["content_version"],
                digest,
                move_facts["stamp"],
                move_facts["judged"],
                move_facts,
                "2026-01-01T00:00:00+00:00",
            ),
        )


def _counting_evaluations(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Each tree the analysis runner computes from now on."""
    evaluations: list[object] = []
    evaluate = computing.evaluate

    def counted(*args: Any, **kwargs: Any) -> Any:
        evaluations.append(args[0])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(computing, "evaluate", counted)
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

    for module in (current, render_render_and_store):
        monkeypatch.setattr(module, "render_and_store", recorded)
    return renders


def test_an_unread_file_gains_its_facts_through_the_refill_with_no_file_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A render that left the facts unread stores no row and queues one refill. The worker
    inserts the facts' row from the stored frame and the file, rendering nothing, and the next
    analysis over the root, whose stored record no longer stands against them, computes again
    and states the facts its root now carries."""
    client, store, tree, first, deps, operations, tasks = _deferred_rig(monkeypatch)
    assert _stored_envelopes(store) == []
    # The root's file stated no facts, so the answer carries none of its measure.
    assert first["summary"]["move_facts"]["dimensionless"] is None
    claimed = _claim(operations, tasks, final=False)
    renders = _counting_renders(monkeypatch)

    run_operation(operation=claimed, deps=deps, operation_store=operations)

    assert renders == []
    (envelope,) = _stored_envelopes(store)
    assert envelope["facts"] is not None
    assert (envelope["stamp"], envelope["judged"]) == (
        claimed.request_identity["stamp"],
        claimed.request_identity["judged"],
    )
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


def test_a_read_left_unread_stores_nothing_on_any_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read that ends unread, as one past its time, raises `FactsUnread` and stores nothing
    on every attempt, so no attempt count or null is kept for the file; the operation row is
    the only work state."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    monkeypatch.setattr(
        move_facts_refill,
        "file_move_facts",
        lambda *_args, **_kwargs: FileMoveFacts(facts=None, deferred=True),
    )
    (identity,) = _refill_identities(operations, tasks)
    target = refill_target(identity)
    assert target is not None

    for _attempt in range(4):
        with pytest.raises(FactsUnread):
            refill_move_facts(
                subject_id=identity["subject_id"],
                content_version=identity["content_version"],
                target=target,
                deps=deps,
            )

    assert _stored_envelopes(store) == []


def test_an_unread_attempt_hands_the_row_back_and_the_last_delivery_completes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delivery whose read ends unread hands the row back to Cloud Tasks; the last delivery
    completes it with nothing stored."""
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
    assert _stored_envelopes(store) == []
    final = _claim(operations, tasks, final=True)
    run_operation(operation=final, deps=deps, operation_store=operations, is_final_attempt=True)

    assert _stored_envelopes(store) == []
    done = operations.get(final.id)
    assert done is not None and done.state == "done"


def test_a_refill_taken_by_a_worker_of_another_index_runs_again_once_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During a deploy a worker may serve another code index or release than the render that
    queued the refill, so its facts stamp is not the row's. The worker reads nothing and fails
    the row retryable, so the next serve of the file queues the refill again and a worker of
    the row's index stores the facts."""
    client, store, tree, _first, deps, operations, tasks = _deferred_rig(monkeypatch)
    claimed = _claim(operations, tasks, final=False)

    skewed = dataclasses.replace(deps, facts_coverage="another-release")
    run_operation(operation=claimed, deps=skewed, operation_store=operations)

    failed = operations.get(claimed.id)
    assert failed is not None and (failed.state, failed.retryable) == ("failed", True)
    assert _stored_envelopes(store) == []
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


@pytest.mark.parametrize("reason", ["gone", "over_ledger", "fold_ceiling"])
def test_a_refill_no_delivery_reads_completes_on_its_first_delivery_with_nothing_stored(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    """Three reads end for good, and each completes the row on its first delivery with no row
    stored for the file, logged with its reason: every stored frame left every tier (`gone`),
    every serving frame priced past the worker's ledger (`over_ledger`), and the summed read
    folding past the worker's own fold ceiling (`fold_ceiling`)."""
    _store, deps, operations, refill = _deferred_mint(monkeypatch)
    store = _store
    if reason == "gone":
        monkeypatch.setattr(move_facts_refill, "linked_stored_frame", lambda *_a, **_k: None)
    elif reason == "over_ledger":
        monkeypatch.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
    else:
        deps = dataclasses.replace(
            deps, settings=deps.settings.model_copy(update={"groupby_fold_max_rows": 1})
        )
    caplog.set_level(logging.WARNING)

    run_operation(operation=refill, deps=deps, operation_store=operations)

    assert _mint_links(store) == []
    done = operations.get(refill.id)
    assert done is not None and done.state == "done"
    assert any(
        f"move facts unreadable ({reason})" in record.getMessage() for record in caplog.records
    )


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
        if renditions.is_canonical_frame_rendering(location.rendering)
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
            if renditions.is_canonical_frame_rendering(location.rendering)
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
        except renditions.Frame1PastDecodeBound:
            refused.append("own")
            raise

    monkeypatch.setattr(move_facts_refill, "linked_stored_frame", with_frame1)

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    assert refused == ["own"]
    _states_the_rendered_facts(store)


def _deferred_mint(monkeypatch: pytest.MonkeyPatch, *, by: str = "time") -> tuple[Any, ...]:
    """`_deferred_mint_rig`'s version store, deps, operation store and claimed refill."""
    return _deferred_mint_rig(monkeypatch, by=by)[:4]


def _deferred_mint_rig(monkeypatch: pytest.MonkeyPatch, *, by: str = "time") -> tuple[Any, ...]:
    """The version store, the deps, the operation store and the claimed refill of a rig whose
    mint left the facts of its file of two StatVars unread: left too little time (`by="time"`),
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
            short.setattr(
                render_render_and_store,
                "move_facts_deadline",
                lambda _deadline, *, subject_id: None,
            )
        else:
            short.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
        captured = _captured_deps(short)
        client, store, root = _rig(
            operation_store=operation_store, task_client=tasks, task_creates=InlineTaskCreates()
        )
        assert _post(client, _aggregate(root, group_by=["recipient"])).status_code == 200
    assert _mint_links(store) == []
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
    links new bytes, leaving their facts unread: those bytes queue a refill of their own,
    which the refill of the old bytes does not answer. A write the link did not keep queues
    nothing."""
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
        )
        deps.version_writer.record_artifact(
            subject_id=subject_id, content_version=content_version, artifact=link
        )
        queue_move_facts_refill(
            deps,
            subject_id=subject_id,
            content_version=content_version,
            artifact=link,
            judged=identity["judged"],
        )

    def stored(data: bytes) -> str:
        return deps.artifact_store.put(data, tier=Tier.working).digest

    # The old bytes are servable, so the link keeps them and their stored facts.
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
        )
        is RefillOutcome.NOTHING
    )


def test_a_refill_whose_first_queue_failed_is_queued_by_the_next_serve_of_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The render's queue finds the backlog full, so no refill row is written and no move
    facts row is stored. The next analysis serves the same linked file, which queues the
    refill, and the worker stores the facts for that file, whose bytes stay the ones served."""

    def full(*_args: object, **_kwargs: object) -> object:
        raise OperationBacklogFull(in_flight=20, limit=20)

    with monkeypatch.context() as admission:
        admission.setattr(LiveOperationStore, "create_or_join", full)
        client, store, tree, _first, deps, operations, tasks = _deferred_rig(admission)
    assert _refill_identities(operations, tasks) == []
    assert _summed_links(store) == []
    digest = _summed_digest(store)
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
    # A served file whose row is stored queues nothing more.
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
    """The render's queue finds the backlog full, so the file's facts stay unread. The next
    analysis answers from its stored answer having read no link and written no refill row,
    and hands the queue to the task create pool, whose run, in an empty context, queues the
    refill of the served file."""
    creates = _HeldCreates()

    def full(*_args: object, **_kwargs: object) -> object:
        raise OperationBacklogFull(in_flight=20, limit=20)

    with monkeypatch.context() as admission:
        admission.setattr(LiveOperationStore, "create_or_join", full)
        client, store, tree, _first, _deps, operations, tasks = _deferred_rig(
            admission, task_creates=creates
        )
    creates.held.clear()
    digest = _summed_digest(store)
    evaluations = _counting_evaluations(monkeypatch)

    served = _post(client, tree)

    assert served.status_code == 200, served.text
    assert evaluations == []
    assert _refill_identities(operations, tasks) == []
    # The refill queue, then the sweep's recovery and the read mark, which no door joins.
    queue, *_unjoined = creates.held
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
    the read ends unread."""
    monkeypatch.setattr(formats, "PARQUET_ROW_GROUP_ROWS", 1)
    _store, deps, _operations, refill = _deferred_mint(monkeypatch)
    identity = refill.request_identity
    target = refill_target(identity)
    assert target is not None
    read: list[tuple[int, list[str]]] = []
    read_row_group = pq.ParquetFile.read_row_group

    def timed_out_after(self: pq.ParquetFile, *args: Any, **kwargs: Any) -> Any:
        group = read_row_group(self, *args, **kwargs)
        read.append((self.num_row_groups, group.column_names))
        monkeypatch.setattr(render_render_and_store, "monotonic", lambda: math.inf)
        monkeypatch.setattr(render, "monotonic", lambda: math.inf)
        monkeypatch.setattr(streaming, "monotonic", lambda: math.inf)
        return group

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", timed_out_after)

    with pytest.raises(FactsUnread):
        refill_move_facts(
            subject_id=identity["subject_id"],
            content_version=identity["content_version"],
            target=target,
            deps=deps,
        )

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
    digest = _summed_digest(store)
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


def test_a_row_a_render_wrote_while_the_refill_read_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the refill reads, a render of the same bytes under the same key inserts its row.
    A row is final for its key, so the refill's insert keeps it, and the refill completes."""
    _client, store, _tree, _, deps, operations, tasks = _deferred_rig(monkeypatch)
    identity, target = _refill_target(operations, tasks)
    digest = _summed_digest(store)
    (location,) = [
        location
        for location in deps.snapshot_reader.read_artifact_locations(
            identity["subject_id"], identity["content_version"]
        )
        if location.rendering_key == target.rendering_key
    ]
    rendered = facts_row(
        artifact_digest=digest,
        key=FactsKey(stamp=identity["stamp"], judged=identity["judged"]),
        facts=None,
    )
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
                    move_facts=rendered,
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
    )

    assert outcome is RefillOutcome.STORED
    assert _summed_links(store) == [(digest, rendered)]


def _stale(envelope: dict[str, Any], kind: str) -> dict[str, Any] | None:
    """`envelope`, a file's row under the serving key, as a row an earlier read stored: read
    under the facts' previous format, another code index or another judged record, or not
    read at all; `fresh` keeps it as it is."""
    stamp = envelope["stamp"]
    if kind == "previous_format":
        index_hash, _format = stamp.rsplit(".", 1)
        return {**envelope, "stamp": f"{index_hash}.3"}
    if kind == "other_index":
        return {**envelope, "stamp": "earlier-index-hash+" + stamp.split("+", 1)[1]}
    if kind == "other_judged":
        return {**envelope, "judged": "an-earlier-judgement"}
    if kind == "fresh":
        return envelope
    return None


def _stale_rig(
    monkeypatch: pytest.MonkeyPatch, kind: str, *, task_creates: Any = None
) -> tuple[Any, ...]:
    """A summed root's client whose first analysis read the facts of the root's file, with
    its row then made stale (`_stale`): the client, the version store, the tree, the deps the
    analysis ran with, its operation store and task client, the file's digest and the row
    under the serving key."""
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
    captured = _captured_deps(monkeypatch)
    assert _post(client, tree).status_code == 200
    deps = dataclasses.replace(captured[-1], deadline=None)
    ((digest, current_read),) = _summed_links(store)
    assert current_read["facts"] is not None
    _store_link_facts(store, digest, _stale(current_read, kind))
    return client, store, tree, deps, stores[0], tasks, digest, current_read


@pytest.mark.parametrize("kind", ["previous_format", "other_index", "other_judged", "unread"])
def test_a_served_file_whose_facts_are_stale_queues_one_refill_and_gains_them(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A file whose only row was read under the facts' previous format, another code index or
    another judged record, or that has none, states none on serve and queues one refill,
    which inserts the facts under the serving key with no render, beside the stale row. The
    refill's identity names the key and no graph flag: the refill reads whether the facts read
    the graph from the link's rendering, so it stores the facts the render stored. A serve
    while the row is live, and a serve after the refill, queue nothing more."""
    client, store, tree, deps, operations, tasks, digest, current_read = _stale_rig(
        monkeypatch, kind
    )
    assert _refill_identities(operations, tasks) == []
    renders = _counting_renders(monkeypatch)

    served = _post(client, tree)
    again = _post(client, tree)

    assert served.status_code == again.status_code == 200, served.text
    assert renders == []
    # Facts read under another key state none, so the answer carries none of its measure.
    assert served.json()["summary"]["move_facts"]["dimensionless"] is None
    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest
    assert (identity["stamp"], identity["judged"]) == (
        current_read["stamp"],
        current_read["judged"],
    )
    assert "graph" not in identity
    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )
    stale = _stale(current_read, kind)
    assert [row for _digest, row in _summed_links(store)] == [
        *([] if stale is None else [stale]),
        current_read,
    ]
    assert _post(client, tree).status_code == 200
    assert len(_refill_identities(operations, tasks)) == 1


class _EmptyContextTaskCreates:
    """Runs each create at once in an empty context, as `TaskCreatePool` runs it on its
    thread: no release, catalogue or request binding reaches it."""

    def offer(self, create: Callable[[], Any]) -> Future[Any]:
        future: Future[Any] = Future()
        future.set_result(contextvars.Context().run(create))
        return future


def test_a_refill_queued_off_the_request_names_the_request_s_stamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pool runs a served file's refill queue in an empty context, where no release is
    bound. The queue still reads the file's links and records the refill under the stamp the
    request served, so the worker reads it."""
    client, _store, tree, _deps, operations, tasks, digest, current_read = _stale_rig(
        monkeypatch, "unread", task_creates=_EmptyContextTaskCreates()
    )

    assert _post(client, tree).status_code == 200

    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest
    assert (identity["stamp"], identity["judged"]) == (
        current_read["stamp"],
        current_read["judged"],
    )


def test_a_row_under_another_stamp_written_since_leaves_the_refill_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between the serve that queued a stale file's refill and the refill, a render under
    another code index stores its row. Each stamp keeps its own row: the refill inserts the
    row of the serving key beside it."""
    client, store, tree, deps, operations, tasks, digest, current_read = _stale_rig(
        monkeypatch, "previous_format"
    )
    assert _post(client, tree).status_code == 200
    identity, target = _refill_target(operations, tasks)
    later = {**current_read, "stamp": "stamp-later", "facts": None}
    _store_link_facts(store, digest, later)

    outcome = refill_move_facts(
        subject_id=identity["subject_id"],
        content_version=identity["content_version"],
        target=target,
        deps=deps,
    )

    assert outcome is RefillOutcome.STORED
    assert _summed_links(store) == [(digest, later), (digest, current_read)]


def test_a_re_judged_version_reads_its_files_facts_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer judgement of the version states the runs it holds back, none served, where the
    version stated none and its partial years were unknown: its row stored under the earlier
    judgement no longer answers, so the next serve queues the refill under the new judged
    digest, which reads `complete_through` from the version as it now stands, its last year
    complete, beside the earlier row."""
    client, store, tree, deps, operations, tasks, digest, current_read = _stale_rig(
        monkeypatch, "fresh"
    )
    identity_version = _summed_version(store, digest)
    last = current_read["facts"]["periods"]["last"]
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT coverage FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            identity_version,
        )
        assert row is not None
        coverage = {
            **row["coverage"],
            "held_back": [
                {
                    "kind": "partial",
                    "served": False,
                    "source": "OECD_DAC2A",
                    "start_year": int(last[:4]),
                    "end_year": int(last[:4]),
                }
            ],
        }
        tx.execute(
            "UPDATE datasets.version_record SET coverage = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (coverage, *identity_version),
        )

    assert _post(client, tree).status_code == 200

    (identity,) = _refill_identities(operations, tasks)
    assert identity["stamp"] == current_read["stamp"]
    assert identity["judged"] != current_read["judged"]
    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )
    (earlier, rejudged) = [row for _digest, row in _summed_links(store)]
    assert earlier == current_read
    assert rejudged["judged"] == identity["judged"]
    assert (
        rejudged["facts"]["periods"]["complete_through"]
        != (current_read["facts"]["periods"]["complete_through"])
    )


def _summed_version(store: FakeVersionRecordDatasetStore, digest: str) -> tuple[str, str]:
    """The subject and version that link the root's summed file of `digest`."""
    with store.transaction() as tx:
        (link, *_) = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_artifact "
            "WHERE artifact_digest = %s",
            (digest,),
        )
    return link["subject_id"], link["content_version"]


def test_a_mint_whose_price_cannot_hold_the_summed_read_defers_it_to_the_refill(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A mint whose render priced with the summed read's fold passes its class's cap renders
    priced alone and runs no summed read: its file of two StatVars leaves its facts unread,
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
    no room, the ledger declines it, the row goes back to Cloud Tasks and nothing is stored; a
    later delivery, once the bytes are free, states the facts."""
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
    assert _mint_links(store) == []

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


def test_a_refill_whose_name_read_passes_its_byte_cap_goes_back_to_cloud_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name read that raises anything, here a response past its byte cap, ends the read
    unread: nothing is stored and the row goes back to Cloud Tasks, whose last delivery
    completes it."""
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")

    def capped(refs: Any, **_kwargs: Any) -> Any:
        raise GraphCapExceededError("past the cap", cap_kind="bytes", cap=1, observed=2)

    monkeypatch.setattr(deps.enrichment, "lookup", capped)
    _naming(monkeypatch)

    with pytest.raises(OperationTransientFailure):
        run_operation(operation=refill, deps=deps, operation_store=operations)

    assert _mint_links(store) == []


def test_a_refill_priced_past_the_ledger_completes_with_nothing_stored(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A refill whose price passes the cap of the worker's one-holder ledger fits no worker of
    these settings: it reads nothing, logs `over_ledger`, stores no row and completes the row
    on its first delivery. A price within the cap that the ledger declines while another
    holder takes its room is released instead
    (`test_a_refill_the_ledger_declines_is_released_for_a_later_delivery`)."""
    store, deps, operations, refill = _deferred_mint(monkeypatch, by="price")
    monkeypatch.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
    caplog.set_level(logging.WARNING, logger=move_facts_refill.__name__)

    run_operation(operation=refill, deps=deps, operation_store=operations)

    assert _mint_links(store) == []
    done = operations.get(refill.id)
    assert done is not None and done.state == "done"
    assert [
        record.getMessage().endswith("(over_ledger)")
        for record in caplog.records
        if record.name == move_facts_refill.__name__
    ] == [True]


@pytest.mark.parametrize("ended", ["last_delivery", "over_ledger"])
def test_a_completed_refill_is_terminal_until_the_next_catalogue_build(
    monkeypatch: pytest.MonkeyPatch, ended: str
) -> None:
    """A refill that completed with nothing stored, on its last delivery or for good
    (`over_ledger`), is terminal for its id, which hashes the catalogue build it was queued
    under: serves under that build queue nothing more, even once the worker's ledger is
    larger. The first serve under the next build queues one fresh operation, which stores the
    facts."""
    client, store, tree, _first, deps, operations, tasks = _deferred_rig(monkeypatch)
    claimed = _claim(operations, tasks, final=ended == "last_delivery")
    with monkeypatch.context() as failing:
        if ended == "over_ledger":
            failing.setattr(pricing, "facts_fold_bytes", lambda _rows, **_kwargs: sys.maxsize)
        else:
            failing.setattr(
                move_facts_refill,
                "file_move_facts",
                lambda *_args, **_kwargs: FileMoveFacts(facts=None, deferred=True),
            )
        run_operation(
            operation=claimed,
            deps=deps,
            operation_store=operations,
            is_final_attempt=ended == "last_delivery",
        )
    done = operations.get(claimed.id)
    assert done is not None and done.state == "done"
    assert _stored_envelopes(store) == []

    assert _post(client, tree).status_code == 200
    assert _refills(operations, tasks) == []

    build = move_facts_refill.catalogue_build_id()
    monkeypatch.setattr(move_facts_refill, "catalogue_build_id", lambda: f"{build}-next")
    assert _post(client, tree).status_code == 200
    ((operation_id, submission),) = _refills(operations, tasks)
    assert operation_id != claimed.id
    again = operations.claim(
        operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
    )
    assert again is not None
    run_operation(operation=again, deps=deps, operation_store=operations)
    ((_digest, refilled),) = _summed_links(store)
    assert refilled["facts"] is not None


def test_a_stale_file_refill_handed_back_stays_one_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale file's refill ends unread and goes back to Cloud Tasks. The next serve of the
    file finds the row for the link, the file and the key live and queues no second
    operation."""
    client, _store, tree, deps, operations, tasks, _digest, _read = _stale_rig(
        monkeypatch, "previous_format"
    )
    assert _post(client, tree).status_code == 200
    identity, _target = _refill_target(operations, tasks)
    monkeypatch.setattr(
        move_facts_refill,
        "file_move_facts",
        lambda *_args, **_kwargs: FileMoveFacts(facts=None, deferred=True),
    )
    with pytest.raises(OperationTransientFailure):
        run_operation(
            operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
        )

    assert _post(client, tree).status_code == 200

    assert _refill_identities(operations, tasks) == [identity]


def test_a_render_that_relinks_the_file_leaves_the_queued_refill_to_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the refill is queued, a render of the same bytes, as a Studio render past the
    serving fold ceiling, leaves the facts unread and relinks the file: it stores no row and
    queues no second operation, so nothing it writes stands between the refill and the
    facts, which the refill then stores."""
    _client, store, _tree, _first, deps, operations, tasks = _deferred_rig(monkeypatch)
    (identity,) = _refill_identities(operations, tasks)
    subject_id, content_version = identity["subject_id"], identity["content_version"]
    (location,) = [
        location
        for location in deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
        if location.rendering_key == identity[REFILL_MARKER]
    ]
    link = ArtifactRecord(
        artifact_digest=location.artifact_digest,
        rendering=location.rendering,
        media_type=location.media_type,
        enrichment_digest=deps.code_index.enrichment_digest,
    )
    deps.version_writer.record_artifact(
        subject_id=subject_id, content_version=content_version, artifact=link
    )
    queue_move_facts_refill(
        deps,
        subject_id=subject_id,
        content_version=content_version,
        artifact=link,
        judged=identity["judged"],
    )
    assert _refill_identities(operations, tasks) == [identity]
    assert _stored_envelopes(store) == []

    run_operation(
        operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
    )

    (refilled,) = _stored_envelopes(store)
    assert refilled["facts"] is not None


_PARTY_KIND_FILE = artifact_rendering(
    MintOptions.model_validate(
        {"format": "parquet", "layout": "frame", "bundle": False, "columns": ["donor_party_kind"]}
    ),
    site=recipe_replay.NO_SITE,
)
_SERVING_DIGEST = "d" * 64
_FILE_DIGEST = "sha256:" + "f" * 64


def _party_kind_link(salt: str) -> StoredArtifactLocation:
    """A link of a bare frame-layout file whose columns name a party kind, keyed under `salt`:
    the serving digest for a frame with a party role, `NO_PARTY_ROLE` for one without."""
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return StoredArtifactLocation(
        artifact_digest=_FILE_DIGEST,
        rendering_key=enriched_rendering_key(_PARTY_KIND_FILE, salt),
        rendering=_PARTY_KIND_FILE,
        media_type="application/vnd.apache.parquet",
        size_bytes=10,
        created_at=now,
        stored_at=now,
        tier="working",
        bucket="bucket",
        object_name="object",
    )


@pytest.mark.parametrize("salt", [_SERVING_DIGEST, NO_PARTY_ROLE])
def test_a_party_kind_file_is_refilled_under_either_current_key(
    monkeypatch: pytest.MonkeyPatch, salt: str
) -> None:
    """A file whose columns name a party kind is linked under the serving digest's key, or under
    `NO_PARTY_ROLE`'s when its frame holds no party role (`current_rendering_keys`). The serve
    queues the refill of a link under either key, and the worker reads the link it names."""
    link = _party_kind_link(salt)
    queued: list[str] = []
    monkeypatch.setattr(
        move_facts_refill,
        "ensure_refill",
        lambda _deps, *, rendering_key, **_: queued.append(rendering_key),
    )
    reader = SimpleNamespace(read_artifact_locations=lambda *_: [link])
    deps = SimpleNamespace(
        settings=SimpleNamespace(site=recipe_replay.NO_SITE),
        operation_store=object(),
        snapshot_reader=reader,
    )
    listed = SimpleNamespace(
        artifact_digest=_FILE_DIGEST,
        rendering=_PARTY_KIND_FILE,
        move_facts_stamp=None,
        move_facts_judged="judged",
    )

    move_facts_refill.queue_served_refills(
        cast(Any, deps),
        subject_id="spec_" + "a" * 32,
        content_version="cv_" + "1" * 32,
        artifacts=[cast(Any, listed)],
        stamp="stamp",
        enrichment_digest=_SERVING_DIGEST,
    )
    target = move_facts_refill.RefillTarget(
        rendering_key=link.rendering_key, artifact_digest=_FILE_DIGEST, stamp="stamp"
    )
    worker = SimpleNamespace(code_index=SimpleNamespace(enrichment_digest=_SERVING_DIGEST))

    assert queued == [link.rendering_key]
    assert move_facts_refill.refill_link(cast(Any, worker), [link], target=target) is link


class _SwappedReleases(IndexServingRelease):
    """A release service serving `release`, swapped by `serve_release` as a graph release swap
    does."""

    def __init__(self, release: Release) -> None:
        super().__init__(release.views.code_index)
        self._release = release

    def serve_release(self, release: Release) -> None:
        self._release = release


def test_a_file_read_under_another_coverage_release_is_read_again_under_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The facts of a file are keyed by the coverage of the release they were read under
    (`move_facts.coverage_key`), since the summed read's reporter check reads it. Once a release
    serving other coverage data is served, a serve of the file finds no row under its key and
    queues a refill, which reads the facts again against the new release's coverage and
    stores them beside the earlier release's row."""
    first, later = _later_coverage_release()
    releases = _SwappedReleases(first)
    operation_stores: list[LiveOperationStore] = []

    def operation_store(store: FakeVersionRecordDatasetStore) -> LiveOperationStore:
        operation_stores.append(LiveOperationStore(store=store, backlog_max=20))
        return operation_stores[-1]

    tasks = FakeTaskClient()
    client, store, root = _rig(
        operation_store=operation_store,
        task_client=tasks,
        task_creates=InlineTaskCreates(),
        release=releases,
    )
    tree = _aggregate(root, group_by=["recipient"])
    captured = _captured_deps(monkeypatch)
    assert _post(client, tree).status_code == 200
    ((digest, earlier_read),) = _summed_links(store)
    assert earlier_read["facts"] is not None
    assert _refill_identities(operation_stores[0], tasks) == []

    releases.serve_release(later)
    served = _post(client, tree)

    assert served.status_code == 200, served.text
    assert served.json()["summary"]["move_facts"]["dimensionless"] is None
    (identity,) = _refill_identities(operation_stores[0], tasks)
    assert identity["artifact_digest"] == digest
    assert identity["stamp"] != earlier_read["stamp"]
    coverage_reads: list[object] = []
    member_coverage = move_facts_refill.member_coverage

    def read_coverage(index: Any, **kwargs: Any) -> Any:
        coverage_reads.append(index())
        return member_coverage(index, **kwargs)

    monkeypatch.setattr(move_facts_refill, "member_coverage", read_coverage)
    deps = dataclasses.replace(captured[-1], deadline=None)
    with bound_release(later):
        run_operation(
            operation=_claim(operation_stores[0], tasks, final=False),
            deps=deps,
            operation_store=operation_stores[0],
        )

    assert coverage_reads == [later.views.coverage]
    rows = [row for _digest, row in _summed_links(store)]
    assert [row["stamp"] for row in rows] == [earlier_read["stamp"], identity["stamp"]]
    assert rows[0] == earlier_read
    assert rows[1]["facts"] is not None


def _flow_frame_rig(
    monkeypatch: pytest.MonkeyPatch, *, task_creates: TaskCreates | None = None
) -> tuple[Any, LiveOperationStore, FakeTaskClient, _SwappedReleases, Release, Any]:
    """A client over the DAC2a flow of `test_exports`, two providers' flows to Kenya, whose
    release service `_SwappedReleases` serves the first release, with its operation store,
    task client, release service, a later release serving other coverage data
    (`_later_coverage_release`), the deps its analysis ran with and the mint dfo-ai makes of
    the flow's frame: a bare frame-layout Parquet file with the default enrichment.
    `task_creates` runs the client's task creates, inline by default."""
    first, later = _later_coverage_release()
    releases = _SwappedReleases(first)
    operation_stores: list[LiveOperationStore] = []

    def operation_store(store: FakeVersionRecordDatasetStore) -> LiveOperationStore:
        operation_stores.append(LiveOperationStore(store=store, backlog_max=20))
        return operation_stores[-1]

    tasks = FakeTaskClient()
    store = FakeVersionRecordDatasetStore()
    client = summed_roots._client(
        graph=test_exports._graph(),
        sdmx_transport=test_exports._sdmx_transport(),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=test_exports._code_index(),
        coverage=test_exports._coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        operation_store=operation_store(store),
        task_client=tasks,
        task_creates=task_creates or InlineTaskCreates(),
        release=releases,
    )
    captured = _captured_deps(monkeypatch)
    mint = test_exports._DATASETS["flow"].mint
    minted = mint(client, _DEFAULT_FLOW_MINT)
    root = {
        "spec_id": minted["definition"]["spec_id"],
        "content_version": minted["content_version"],
    }
    assert _post(client, _aggregate(root, group_by=["time_period"])).status_code == 200
    deps = dataclasses.replace(captured[-1], deadline=None)
    return client, operation_stores[0], tasks, releases, later, (minted, deps)


# The mint dfo-ai's `get_data` makes of every public frame (`place_types`).
_DEFAULT_FLOW_MINT = {
    "format": "parquet",
    "bundle": False,
    "layout": "frame",
    "enrichment": "default",
}


def _later_coverage_release() -> tuple[Release, Release]:
    """The bound release, and a later one serving other coverage data, whose facts stamp
    differs (`move_facts.coverage_key`)."""
    first = dataclasses.replace(current_release(), service=None)
    manifest = dataclasses.replace(first.loaded.manifest, import_execution_id="import-later")
    later = dataclasses.replace(
        first,
        loaded=dataclasses.replace(first.loaded, manifest=manifest),
        views=dataclasses.replace(first.views, coverage=build_coverage_index([], role_names={})),
    )
    assert later.imported_data != first.imported_data
    return first, later


def _frame_entry(manifest: dict[str, Any]) -> dict[str, Any]:
    (entry,) = (
        artifact
        for artifact in manifest["artifacts"]
        if artifact["rendering"].get("layout") == "frame"
    )
    return entry


def _done_operation(operations: LiveOperationStore, *, spec_id: str, content_version: str) -> str:
    """The id of a done mint operation of `{spec_id, content_version}`, as the worker completes
    a mint answered 202, which the operations poll serves."""
    row = operations.create_or_get(
        request_identity={"subject_id": spec_id, "member_dcids": ["dc/flow"]},
        options=MintOptions.model_validate(_DEFAULT_FLOW_MINT).model_dump(mode="json"),
        coverage_stamp="cov",
        origin_catalogue_build_id="catalogue",
        estimate=Estimate(rows=1, requests=1),
    )
    claimed = operations.claim(
        row.id, submission_count=row.submission_count, lease_seconds=60, final_delivery=False
    )
    assert claimed is not None
    done = operations.complete(
        row.id,
        attempt=claimed.attempt_count,
        subject_id=spec_id,
        content_version=content_version,
        confirmed_at=datetime.now(UTC),
        family=UNKNOWN_FAMILY,
        basis="basis",
    )
    assert done is not None and done.state == "done"
    return row.id


# The dataset GET of the flow's frame file. The GET query takes no `enrichment` key, so the
# file the default enrichment mint lists is named by its columns.
_FLOW_FRAME_GET = (
    "format=parquet&bundle=false&layout=frame&columns="
    "financingProvider_type,financingRecipient_type,party_class,party_kind,party_whole"
)


def _door_reader(
    door: str, client: Any, operations: LiveOperationStore, minted: dict[str, Any]
) -> Callable[[], tuple[str, Any]]:
    """A read of the flow's frame file through `door`, a Datasets door that answers a
    manifest, returning the file's digest and the move facts the manifest states for it: the
    file's own, or the manifest's shared ones where the door narrows it to one rendering."""
    spec_id, content_version = minted["definition"]["spec_id"], minted["content_version"]
    if door == "poll":
        operation_id = _done_operation(operations, spec_id=spec_id, content_version=content_version)
        path = f"/api/datasets/operations/{operation_id}"
    elif door == "definition_get":
        path = f"/api/datasets/{spec_id}?{_FLOW_FRAME_GET}"
    else:
        path = f"/api/datasets/{spec_id}/{content_version}"

    def read() -> tuple[str, Any]:
        if door == "mint":
            manifest = test_exports._DATASETS["flow"].mint(client, _DEFAULT_FLOW_MINT)
        else:
            answered = client.get(path)
            assert answered.status_code == 200, answered.text
            manifest = answered.json()
            manifest = manifest["manifest"] if door == "poll" else manifest
        entry = _frame_entry(manifest)
        return entry["artifact_digest"], entry.get("move_facts", manifest.get("move_facts"))

    return read


_MANIFEST_DOORS = ["snapshot", "mint", "poll", "definition_get"]


@pytest.mark.parametrize("door", _MANIFEST_DOORS)
def test_a_flow_frame_file_whose_facts_stamp_moved_regains_its_facts_through_the_datasets_doors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    """A DAC2a flow frame file minted as dfo-ai mints it states its move facts. Once a release
    serving other coverage data moves the facts stamp, the file has no row under the serving
    key: each Datasets door that answers a manifest lists it with no facts, reads no file for
    them, logs why once and queues its refill, as an analysis root's read does. The door
    answers at its usual cost, so a slow refill cannot time a mint out. A reader that reads
    facts from these doors alone gains them once the refill runs."""
    client, operations, tasks, releases, later, (minted, deps) = _flow_frame_rig(monkeypatch)
    read = _door_reader(door, client, operations, minted)
    digest, stated = read()
    assert stated == minted["move_facts"]
    assert stated["roles"]
    assert _refill_identities(operations, tasks) == []

    releases.serve_release(later)
    file_reads = _file_reads(monkeypatch)
    with caplog.at_level(logging.INFO, logger=move_facts_refill.logger.name):
        unread = read()

    assert unread == (digest, None)
    assert file_reads == []
    # One line, logged once the queue was offered and joined.
    (line,) = [record.getMessage() for record in caplog.records if digest in record.getMessage()]
    assert line.startswith(move_facts_refill.MOVE_FACTS_UNREAD_MARKER)
    assert f"offer={move_facts_refill.RefillOffer.JOINED}:" in line
    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest
    # The worker serves the later release, so its deps read its stamp.
    deps = dataclasses.replace(deps, facts_coverage=move_facts.coverage_key(later))
    with bound_release(later):
        run_operation(
            operation=_claim(operations, tasks, final=False), deps=deps, operation_store=operations
        )
    assert read() == (digest, stated)


def _file_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The digests the refill's reads of a file's bytes ask for, from the call on."""
    reads: list[str] = []
    real = move_facts_refill.file_bytes

    def spy(deps: Any, locations: Any, *, artifact_digest: str) -> bytes | None:
        reads.append(artifact_digest)
        return real(deps, locations, artifact_digest=artifact_digest)

    monkeypatch.setattr(move_facts_refill, "file_bytes", spy)
    return reads


def _export(client: Any, minted: dict[str, Any]) -> None:
    """A prepare of the flow's newest version by its bare id, which reads it as an analysis
    root does (`exports.resolve_export_frame`). Its answer is not the point here."""
    client.post(
        "/api/datasets/exports",
        json={"frame": {"spec_id": minted["definition"]["spec_id"]}},
        headers=test_exports._CALLER_HEADERS,
    )


@pytest.mark.parametrize("door", [*_MANIFEST_DOORS, "export"])
def test_a_door_answers_once_the_refill_queue_it_offered_has_run(
    monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    """Each Datasets door that lists a stamp-moved file, the four manifest doors and the
    export of a bare id, joins the refill queue it offers on the task create pool before it
    answers, so the queue's task create runs while the request holds the CPU."""
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", test_exports._HMAC_KEY)
    pool = TaskCreatePool(workers=1, capacity=4)
    try:
        client, operations, tasks, releases, later, (minted, _deps) = _flow_frame_rig(
            monkeypatch, task_creates=pool
        )
        read = None if door == "export" else _door_reader(door, client, operations, minted)
        assert pool.wait_idle(5.0)
        releases.serve_release(later)
        real = move_facts_refill.queue_served_refills

        def slow(*args: Any, **kwargs: Any) -> None:
            # Longer than the door's own work, shorter than its join.
            time.sleep(move_facts_refill.REFILL_OFFER_JOIN_SECONDS / 2)
            real(*args, **kwargs)

        monkeypatch.setattr(move_facts_refill, "queue_served_refills", slow)

        if read is None:
            _export(client, minted)
        else:
            read()

        (identity,) = _refill_identities(operations, tasks)
        assert identity["artifact_digest"] == _frame_entry(minted)["artifact_digest"]
    finally:
        pool.shutdown(ShutdownBudget(total_seconds=1.0))


def test_a_mint_whose_render_queued_the_refill_offers_it_no_more(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A mint whose render left its file's facts unread queues their refill once: its
    delivery finds the request already queued the file and offers nothing more, so it logs no
    unread line and waits on no second queue."""
    monkeypatch.setattr(
        render_render_and_store, "move_facts_deadline", lambda _deadline, *, subject_id: None
    )
    queued: list[str] = []
    real = move_facts_refill.ensure_refill

    def counted(*args: Any, **kwargs: Any) -> None:
        queued.append(kwargs["artifact_digest"])
        real(*args, **kwargs)

    monkeypatch.setattr(move_facts_refill, "ensure_refill", counted)
    store = FakeVersionRecordDatasetStore()
    operations = LiveOperationStore(store=store, backlog_max=20)
    tasks = FakeTaskClient()
    client = summed_roots._client(
        graph=test_exports._graph(),
        sdmx_transport=test_exports._sdmx_transport(),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=test_exports._code_index(),
        coverage=test_exports._coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        operation_store=operations,
        task_client=tasks,
        task_creates=InlineTaskCreates(),
    )

    with caplog.at_level(logging.INFO, logger=move_facts_refill.logger.name):
        minted = test_exports._DATASETS["flow"].mint(client, _DEFAULT_FLOW_MINT)

    digest = _frame_entry(minted)["artifact_digest"]
    assert "move_facts" not in minted
    assert queued == [digest]
    assert not any(
        record.getMessage().startswith(move_facts_refill.MOVE_FACTS_UNREAD_MARKER)
        for record in caplog.records
    )
    (identity,) = _refill_identities(operations, tasks)
    assert identity["artifact_digest"] == digest


def _deliver_outside_join(_monkeypatch: pytest.MonkeyPatch) -> None:
    move_facts_refill.deliver_manifest(cast("Any", None), deps=cast("Any", None))


def _due_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LiveOperationStore, FakeTaskClient, Any, dict[str, Any], ArtifactEntryModel, Release]:
    """The rig's operation store and task client, the deps of a request under the later
    release, the minted flow, its frame file as the snapshot door lists it once the facts
    stamp moved, which `refill_due` names under a judged digest of its own, and the later
    release."""
    client, operations, tasks, releases, later, (minted, deps) = _flow_frame_rig(monkeypatch)
    releases.serve_release(later)
    spec_id, content_version = minted["definition"]["spec_id"], minted["content_version"]
    listed = _frame_entry(client.get(f"/api/datasets/{spec_id}/{content_version}").json())
    # The judged digest the listing read stays off the wire.
    due = ArtifactEntryModel.model_validate(listed).model_copy(
        update={"move_facts_judged": "judged"}
    )
    assert move_facts_refill.refill_due(due)
    deps = dataclasses.replace(deps, facts_coverage=move_facts.coverage_key(later))
    return operations, tasks, deps, minted, due, later


def _offer(deps: Any, minted: dict[str, Any], due: ArtifactEntryModel) -> None:
    move_facts_refill.offer_served_refills(
        deps,
        task_creates=InlineTaskCreates(),
        subject_id=minted["definition"]["spec_id"],
        content_version=minted["content_version"],
        artifacts=[due],
    )


def _offer_outside_join(monkeypatch: pytest.MonkeyPatch) -> None:
    _operations, _tasks, deps, minted, due, _later = _due_listing(monkeypatch)
    _offer(deps, minted, due)


@pytest.mark.parametrize("offer", [_deliver_outside_join, _offer_outside_join])
def test_a_refill_offered_with_no_join_open_refuses(
    monkeypatch: pytest.MonkeyPatch, offer: Callable[[pytest.MonkeyPatch], None]
) -> None:
    """A manifest delivered, or a due file's refill offered, outside any `joining_creates`
    block refuses (`OfferedOutsideJoin`), so a door that forgot its join fails on its first
    such call, before it offers a queue that could stall once the response leaves."""
    with pytest.raises(move_facts_refill.OfferedOutsideJoin):
        offer(monkeypatch)


def test_a_refill_offered_after_its_door_s_join_started_is_queued_unjoined(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An executor job that outlived its door's join, after a timeout or a client disconnect,
    still queues a due file's refill and goes on: the scope records nothing more, so no join
    waits for it, and nothing refuses the job's work for an optional refill. The file's unread
    line says the offer went unjoined."""
    operations, tasks, deps, minted, due, later = _due_listing(monkeypatch)
    before = _refill_identities(operations, tasks)
    with (
        caplog.at_level(logging.INFO, logger=move_facts_refill.logger.name),
        offering_creates() as offered,
    ):
        offered.close()
        with bound_release(later):
            _offer(deps, minted, due)

    (identity,) = [
        identity for identity in _refill_identities(operations, tasks) if identity not in before
    ]
    assert (identity["artifact_digest"], identity["judged"]) == (due.artifact_digest, "judged")
    (line,) = [
        record.getMessage()
        for record in caplog.records
        if due.artifact_digest in record.getMessage()
    ]
    assert line.startswith(move_facts_refill.MOVE_FACTS_UNREAD_MARKER)
    assert f"offer={move_facts_refill.RefillOffer.UNJOINED}:" in line


def test_every_listing_of_a_frame_file_records_its_read_once_an_hour_a_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each door that lists a frame-layout file records its read (`datasets.file_read`), the
    read a move facts sweep selects by, whether or not its facts are stored: the mint that made
    it, then a snapshot read an hour later. A read within the hour writes nothing."""
    move_facts_refill.forget_read_marks()
    marks: list[tuple[str, str, tuple[str, ...]]] = []
    mark = LiveVersionLister.mark_files_read

    def recorded(self: LiveVersionLister, subject_id: str, **kwargs: Any) -> None:
        marks.append((subject_id, kwargs["content_version"], tuple(kwargs["artifact_digests"])))
        mark(self, subject_id, **kwargs)

    monkeypatch.setattr(LiveVersionLister, "mark_files_read", recorded)
    now = [0.0]
    monkeypatch.setattr(move_facts_refill, "monotonic", lambda: now[0])
    client, _operations, _tasks, _releases, _later, (minted, _deps) = _flow_frame_rig(monkeypatch)
    spec_id, content_version = minted["definition"]["spec_id"], minted["content_version"]
    digest = _frame_entry(minted)["artifact_digest"]

    within = client.get(f"/api/datasets/{spec_id}/{content_version}")
    now[0] += move_facts_refill.READ_MARK_INTERVAL.total_seconds()
    after = client.get(f"/api/datasets/{spec_id}/{content_version}")

    assert (within.status_code, after.status_code) == (200, 200)
    assert "move_facts" in _frame_entry(within.json())
    assert marks == [(spec_id, content_version, (digest,))] * 2


# The modules that may call `delivery.record_manifest`: its own, and `deliver_manifest`'s.
_RECORD_MANIFEST_CALLERS = {
    "dfo_apis/datasets/runtime/delivery.py",
    "dfo_apis/datasets/serving/reads/move_facts_refill.py",
}

# The response models of a route that answers a manifest: the manifest itself, or a poll's
# resource that carries it.
_MANIFEST_MODELS = (Manifest, OperationResource)


def _sources() -> list[tuple[str, ast.Module]]:
    """Each module of the API surfaces, by its path under `src`, parsed. The Search eval
    harness under dfo_apis/search/eval is not one: its own `record_manifest` records an eval run.
    """
    src = Path(move_facts_refill.__file__).parents[4]
    return [
        (relative, ast.parse(path.read_text()))
        for package in ("dfo_apis",)
        for path in sorted((src / package).rglob("*.py"))
        if not (relative := path.relative_to(src).as_posix()).startswith("dfo_apis/search/eval/")
    ]


def _names(tree: ast.AST) -> set[str]:
    return {
        node.id
        if isinstance(node, ast.Name)
        else node.attr
        if isinstance(node, ast.Attribute)
        else node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Name | ast.Attribute | ast.alias)
    }


def _models(model: object) -> set[object]:
    """`model` and the members of a union of models."""
    return {model, *typing.get_args(model)}


def manifest_routes(app: FastAPI) -> dict[str, ModuleType]:
    """Each route of `app` whose response model, or a model of its `responses=`, is in
    `_MANIFEST_MODELS`, as `METHODS path`, with the module of its endpoint."""
    found: dict[str, ModuleType] = {}
    for context in iter_route_contexts(app.routes):
        route = context.original_route
        if not isinstance(route, APIRoute):
            continue
        models = _models(route.response_model)
        for response in route.responses.values():
            models |= _models(response.get("model"))
        if any(model in models for model in _MANIFEST_MODELS):
            module = inspect.getmodule(route.endpoint)
            assert module is not None, route.path
            found[f"{','.join(sorted(route.methods or ()))} {context.path}"] = module
    return found


def undelivered_manifest_routes(app: FastAPI) -> list[str]:
    """The routes of `manifest_routes` whose endpoint's module never names
    `move_facts_refill.deliver_manifest`."""
    return [
        route
        for route, module in manifest_routes(app).items()
        if "deliver_manifest" not in _names(ast.parse(inspect.getsource(module)))
    ]


def test_every_door_delivers_its_manifest_through_deliver_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every route of the built Datasets app that answers a `Manifest` or an
    `OperationResource`, as its response model or one of its `responses=` models, has an
    endpoint whose module calls `move_facts_refill.deliver_manifest`, and no module of the API
    surfaces names `delivery.record_manifest` outside `_RECORD_MANIFEST_CALLERS`. A manifest
    route, today's or a later one, offers the refills it lists and cannot deliver around
    them."""
    client, *_rest = _flow_frame_rig(monkeypatch)
    app = cast("FastAPI", client.app)

    routes = manifest_routes(app)

    assert {module.__name__ for module in routes.values()} == {
        "dfo_apis.datasets.doors.meta",
        "dfo_apis.datasets.doors.minting.definition",
        "dfo_apis.datasets.doors.minting.mint",
        "dfo_apis.datasets.doors.stored.snapshot",
    }
    assert undelivered_manifest_routes(app) == []
    assert [
        relative
        for relative, tree in _sources()
        if relative not in _RECORD_MANIFEST_CALLERS and "record_manifest" in _names(tree)
    ] == []


def test_a_door_reads_only_the_serving_stamp_s_rows_of_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file holds move facts rows under two stamps. Every door reads versions through the
    request's snapshot reader, which reads the serving stamp's rows alone: the snapshot door,
    the definition door and the analysis read all ask for that stamp, and none asks for every
    row."""
    client, store, tree, _deps, _operations, _tasks, digest, current_read = _stale_rig(
        monkeypatch, "fresh"
    )
    _store_link_facts(store, digest, {**current_read, "stamp": "earlier-stamp"})
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.move_facts (subject_id, content_version, artifact_digest, "
            "stamp, judged, move_facts, written_at) SELECT subject_id, content_version, "
            "artifact_digest, %s, %s, %s, written_at FROM datasets.move_facts "
            "WHERE artifact_digest = %s",
            (current_read["stamp"], current_read["judged"], json.dumps(current_read), digest),
        )
    root = tree["inputs"]["data"]
    asked: list[object] = []
    rows_of = snapshot_module.move_facts_rows

    def recorded(tx: Any, **kwargs: Any) -> Any:
        asked.append(kwargs["stamp"])
        return rows_of(tx, **kwargs)

    monkeypatch.setattr(snapshot_module, "move_facts_rows", recorded)

    snapshot = client.get(f"/api/datasets/{root['spec_id']}/{root['content_version']}")
    analysed = _post(client, tree)

    assert snapshot.status_code == analysed.status_code == 200, snapshot.text
    assert asked
    assert set(asked) == {current_read["stamp"]}


@pytest.mark.parametrize("helper", ["analysis_stores", "derived_reads"])
def test_the_analysis_and_derived_stores_read_the_serving_stamp_of_a_raw_bundle(
    helper: str,
) -> None:
    """The stores an analysis run and a derived read take stamp their snapshot reader with the
    serving stamp themselves, so a bundle read unserved (`DepsCell.bundle`) reads no row of
    another stamp through them."""
    from dfo_apis.datasets.doors.computed import analysis as analysis_door
    from dfo_apis.datasets.doors.computed import derived as derived_door

    store = FakeVersionRecordDatasetStore()
    bundle = fake_deps(snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW))
    build = getattr(analysis_door if helper == "analysis_stores" else derived_door, helper)

    reader = build(bundle).snapshot_reader

    assert isinstance(reader, LiveSnapshotReader)
    assert reader.facts_stamp == serving_facts_stamp(get_index())


@pytest.mark.parametrize("row", ["lost_create", "done"])
def test_a_queue_before_anothers_create_leaves_one_create(row: str) -> None:
    """Queue A records the refill after queue B started and before B's create, and A's create
    is lost or its operation is done by then: B joins the row A wrote, a done one included,
    and creates no second task."""
    operation_store = CutInOperationStore()
    tasks = cut_in_task_client(row)
    deps = SimpleNamespace(
        settings=DatasetsBuildSettings(), operation_store=operation_store, task_client=tasks
    )
    queue = functools.partial(
        ensure_refill,
        cast("RefillQueueDeps", deps),
        subject_id="spec_a",
        content_version="cv_a",
        rendering_key="rk",
        artifact_digest="sha256:" + "0" * 64,
        key=FactsKey(stamp="stamp_a", judged="judged_a"),
    )
    operation_store.cut_in = cutting_in(operation_store, tasks, queue, row=row)

    queue()

    assert len(tasks.enqueued) == 1
    ((operation_id, _submission),) = tasks.enqueued
    stored = operation_store.get(operation_id)
    assert stored is not None
    assert (stored.state, stored.submission_count) == (
        ("done", 0) if row == "done" else ("pending", 0)
    )


@pytest.mark.parametrize("due", [True, False], ids=["due", "stored"])
def test_a_door_joins_a_listing_s_refill_queue_and_none_of_its_bookkeeping(
    monkeypatch: pytest.MonkeyPatch, due: bool
) -> None:
    """The sweep's recovery and the read mark each run in a pool job no door waits for,
    offered after the refill queue; the door joins the queue alone, and a listing with
    nothing due joins nothing."""
    _operations, _tasks, deps, minted, artifact, later = _due_listing(monkeypatch)
    move_facts_refill.forget_read_marks()
    move_facts_sweep.forget_ensured_stamps()
    if not due:
        monkeypatch.setattr(move_facts_refill, "refill_due", lambda _artifact: False)
    done: list[str] = []
    monkeypatch.setattr(move_facts_refill, "recover_sweep", lambda _deps: done.append("recovered"))
    monkeypatch.setattr(
        move_facts_refill,
        "mark_listed_read",
        lambda _deps, **kwargs: done.append(f"marked {kwargs['digests'][0]}"),
    )
    creates = _HeldCreates()
    joined: list[Future[Any]] = []
    listing = {
        "task_creates": cast("Any", creates),
        "subject_id": minted["definition"]["spec_id"],
        "content_version": minted["content_version"],
        "artifacts": [artifact],
    }

    with offering_creates() as offered, bound_release(later):
        monkeypatch.setattr(
            offered, "add", lambda future, *, timeout: joined.append(future) or True
        )
        move_facts_refill.offer_served_refills(deps, **listing)
        move_facts_refill.offer_listed_reads(deps, **listing)
        offered.close()
    held = list(creates.held)
    if due:
        held.pop(0)()
        queued_alone = list(done)
    for create in held:
        create()

    assert len(joined) == (1 if due else 0)
    assert len(creates.held) == (3 if due else 1)
    if due:
        assert queued_alone == []
    assert done == [*(["recovered"] if due else []), f"marked {artifact.artifact_digest}"]


def test_the_read_marks_a_process_remembers_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past `_READ_MARKS_MAX` the least recently marked file is forgotten, so the memory stays
    bounded however few of its marks are an hour old."""
    move_facts_refill.forget_read_marks()
    monkeypatch.setattr(move_facts_refill, "READ_MARKS_MAX", 3)
    deps = cast("Any", SimpleNamespace(version_lister=object()))

    def mark(subject_id: str) -> list[str]:
        return move_facts_refill.reads_to_mark(
            deps, subject_id=subject_id, content_version="cv_1", digests=["sha256:a"]
        )

    first = [mark(f"spec_{index}") for index in range(5)]
    remembered = len(move_facts_refill.read_marks)

    assert first == [["sha256:a"]] * 5
    assert remembered == 3
    assert (mark("spec_4"), mark("spec_0")) == ([], ["sha256:a"])


def test_a_process_offers_a_stamp_s_sweep_recovery_at_most_once_a_minute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every due listing after a stamp move would read the sweep's row; a process offers the
    recovery once per `SWEEP_RECOVER_INTERVAL_SECONDS` a stamp, whatever it knows of the row."""
    _operations, _tasks, deps, minted, artifact, later = _due_listing(monkeypatch)
    move_facts_sweep.forget_ensured_stamps()
    clock = [0.0]
    monkeypatch.setattr(move_facts_sweep, "monotonic", lambda: clock[0])
    recovered: list[str] = []
    monkeypatch.setattr(
        move_facts_refill, "recover_sweep", lambda queue: recovered.append(queue.facts_stamp)
    )

    def list_once() -> None:
        with offering_creates() as offered, bound_release(later):
            move_facts_refill.offer_served_refills(
                deps,
                task_creates=_EmptyContextTaskCreates(),
                subject_id=minted["definition"]["spec_id"],
                content_version=minted["content_version"],
                artifacts=[artifact],
            )
            offered.close()

    list_once()
    clock[0] += move_facts_sweep.SWEEP_RECOVER_INTERVAL_SECONDS - 1
    list_once()
    clock[0] += 1
    list_once()

    assert recovered == [deps.facts_stamp] * 2
