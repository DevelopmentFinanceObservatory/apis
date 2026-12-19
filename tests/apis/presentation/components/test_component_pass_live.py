"""Publish real heads and switch subscribers without any legacy share slots."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from time import monotonic
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_apis.datasets.serving.builds.keeping import KeepUnfinished, VersionExpired
from dfo_apis.datasets.serving.builds.publication import Published
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore, pass_cursor
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.maintenance.upkeep import run_refresh_live_components
from dfo_apis.presentation.components import component_pass
from dfo_apis.presentation.components.component_pass import PassDeps, run_component_pass
from dfo_apis.presentation.components.write import Edit
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.artifacts.named import SourceObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.serving.builds._support import grant_for, publish_registered
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed
from tests.apis.datasets.test_component_retention_live import _DATASET, _holders
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

copies = dataset_fixtures.copies
store = dataset_fixtures.store
presentation = writer_fixtures.presentation

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both live store DSNs",
    ),
]

_A, _B, _C, _D, _E = ("cv_" + letter * 32 for letter in "abcde")
_NOW = datetime.now(UTC) - timedelta(hours=2)
_OLD_KINDS = ("build", "xlsx", "bundle", "pass")


def _publish(store, copies, jobs, version_id, *, series="region", groups=1, step=0):
    data = io.BytesIO()
    # Each row carries the canonical columns a served frame row requires.
    frame = {
        STAT_VAR_COLUMN: ["Amount_ODA"] * groups,
        TIME_PERIOD_COLUMN: ["2024"] * groups,
        VALUE_COLUMN: list(range(groups)),
        series: [str(n) for n in range(groups)],
    }
    pq.write_table(pa.table(frame), data)
    payload = data.getvalue()
    object_name = f"{version_id}/job_1.1/parquet"
    with copies.source.create(
        object_name, grant=grant_for(copies.source, object_name), content_type="application/parquet"
    ) as sink:
        sink.write(payload)
    built = _built(
        _DATASET,
        read_at=_NOW + timedelta(minutes=step),
        version_id=version_id,
        files={
            "parquet": v2.RecordedFile(
                object_name, len(payload), hashlib.sha256(payload).hexdigest()
            )
        },
    )
    result = publish_registered(store, job=_claimed(jobs, _DATASET), built=built, serving=None)
    assert isinstance(result, Published)
    return result


def _component(presentation, store, copies, owner, *, drawn_on=_A, series="region"):
    return writer_fixtures._write(
        presentation,
        store,
        copies,
        Edit(
            actor_key="mcp:ip" if owner is None else owner.subject,
            dedup_key="live",
            owner=owner,
            address_key="ip" if owner is None else None,
            editing_state={"kind": "line", "published": True, "select": {"series": series}},
            source_dataset=_DATASET,
            drawn_on=drawn_on,
        ),
    )


class _NoLabels:
    """An `EnrichmentLookup` that knows no node, so every label cell is empty."""

    def lookup(self, refs, *, deadline=None):
        return {ref: {} for ref in refs}


PASS_LABELS = SimpleNamespace(enrichment=_NoLabels(), code_index=None, deadline=None)
"""The label read a test pass projects rows through (`PassDeps.definition`)."""


def _run(presentation, store, copies, jobs, published):
    assert published.pass_job is None
    pending = published.component_pass_job
    assert pending is not None
    job = jobs.claim(pending.id, submission_count=pending.submission_count)
    assert job is not None
    deps = PassDeps(
        presentation,
        store,
        copies,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        definition=PASS_LABELS,
    )
    assert run_component_pass(job=job, deps=deps)
    assert jobs.get(job.id).status == "succeeded"


@pytest.mark.parametrize(
    ("owner", "held"),
    [
        (Owner(kind="user", subject="account"), True),
        (Owner(kind="guest", subject="visitor"), False),
        (None, False),
        (None, True),
    ],
    ids=["account", "guest", "tokenless", "ownerless-held"],
)
def test_independent_publication_switches_twice_and_records_fallback(
    presentation, store, copies, owner, held, monkeypatch
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "false")
    jobs = LiveJobStore(store=store, backlog_max=20)
    assert _publish(store, copies, jobs, _A).component_pass_job is None
    item = _component(presentation, store, copies, owner)
    if owner is None and held:
        # A card mapped from a share keeps its drawing without an owner.
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
                "VALUES (%s, 'component', %s)",
                (_A, item.component_id),
            )
            tx.execute(
                "UPDATE datasets.component_hold SET drawn = ARRAY[%s] WHERE component_id = %s",
                (_A, item.component_id),
            )
    _run(presentation, store, copies, jobs, _publish(store, copies, jobs, _B, step=1))
    _run(presentation, store, copies, jobs, _publish(store, copies, jobs, _C, step=2))
    row = writer_fixtures._component(presentation, item.component_id)
    assert row["drawn_on"] == _C
    assert row["current_revision"] == 1
    assert [entry["version"] for entry in row["history"]] == [_C, _B, _A]
    assert _holders(store, _A) == _holders(store, _B) == set()
    expected = {("component", item.component_id)} if held else set()
    assert _holders(store, _C) == expected

    _run(
        presentation,
        store,
        copies,
        jobs,
        _publish(store, copies, jobs, _D, series="sector", step=3),
    )
    row = writer_fixtures._component(presentation, item.component_id)
    assert row["fallback"] == {"wanted": _D, "reason": "version_incompatible"}
    assert row["drawn_on"] == _C
    assert [entry["version"] for entry in row["history"]] == [_C, _B, _A]
    _run(presentation, store, copies, jobs, _publish(store, copies, jobs, _E, groups=9, step=4))
    row = writer_fixtures._component(presentation, item.component_id)
    assert row["fallback"] == {"wanted": _E, "reason": "limit_exceeded"}
    assert _holders(store, _C) == expected
    assert _holders(store, _D) == _holders(store, _E) == set()


def test_daily_refresh_and_old_worker_compatibility(presentation, store, copies, monkeypatch):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "false")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "false")
    jobs = LiveJobStore(store=store, backlog_max=20)
    old_worker = LiveJobStore(store=store, backlog_max=20, kinds=_OLD_KINDS)
    _publish(store, copies, jobs, _A)
    item = _component(presentation, store, copies, Owner(kind="guest", subject="visitor"))
    assert _publish(store, copies, jobs, _B, step=1).component_pass_job is None
    tasks = FakeTaskClient()
    assert run_refresh_live_components(store=store, task_client=tasks, job_store=jobs) == (0, 0)
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    with store.transaction() as tx:
        v2.mark_stale(tx, _DATASET)
    assert run_refresh_live_components(store=store, task_client=tasks, job_store=jobs) == (1, 0)
    refresh = jobs.get(tasks.enqueued[0][0])
    assert refresh.kind == "build" and refresh.priority == "background"
    assert refresh.dataset == _DATASET and refresh.mode == "latest"

    publication = _publish(store, copies, jobs, _C, step=2)
    pending = publication.component_pass_job
    assert pending is not None
    assert old_worker.get(pending.id).kind == "component_pass"
    assert old_worker.claim(pending.id, submission_count=pending.submission_count) is None
    assert pending.id not in {
        job.id
        for job in old_worker.recoverable_jobs(
            retry_after=timedelta(seconds=-1),
            limit=100,
        )
    }
    assert pending.id in {
        job.id
        for job in jobs.recoverable_jobs(
            retry_after=timedelta(seconds=-1),
            limit=100,
        )
    }
    _run(presentation, store, copies, jobs, publication)
    row = writer_fixtures._component(presentation, item.component_id)
    assert row["drawn_on"] == _C
    assert _holders(store, _C) == set()


def test_an_old_pass_cannot_move_a_later_drawing_backwards(
    presentation, store, copies, monkeypatch
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    item = _component(presentation, store, copies, None)
    old = _publish(store, copies, jobs, _B, step=1)
    latest = _publish(store, copies, jobs, _C, step=2)
    _run(presentation, store, copies, jobs, latest)
    _run(presentation, store, copies, jobs, old)
    row = writer_fixtures._component(presentation, item.component_id)
    assert row["drawn_on"] == _C
    assert [entry["version"] for entry in row["history"]] == [_C, _A]


def test_rollback_precondition_requires_draining_component_passes(
    presentation, store, copies, monkeypatch
):
    from dfo_apis.stores.database.migrate import (
        MIGRATIONS_DIR,
        migration_manifest,
        verify_compatible,
    )
    from tests.apis.stores.database.live_database import connect_live

    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    name = "1021_v2_live_components.sql"
    # The older image lacks the file and every later one.
    other = {
        held: digest for held, digest in migration_manifest(MIGRATIONS_DIR).items() if held < name
    }

    def refusals():
        return [
            (r.code, r.subject, r.count)
            for r in verify_compatible(connect=connect_live, other=other)
        ]

    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    _component(presentation, store, copies, None)
    publication = _publish(store, copies, jobs, _B, step=1)
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "false")
    assert refusals() == [("precondition_rows", name, 1)]
    _run(presentation, store, copies, jobs, publication)
    assert refusals() == []


def test_pass_skips_expired_fallback_and_updates_later_subscription(
    presentation, store, copies, monkeypatch, caplog
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    expired = _component(presentation, store, copies, Owner(kind="guest", subject="visitor"))
    _publish(store, copies, jobs, _B, series="sector", step=1)
    later = _component(
        presentation,
        store,
        copies,
        Owner(kind="user", subject="account"),
        drawn_on=_B,
        series="sector",
    )
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            (_A,),
        )
    with caplog.at_level(logging.INFO, logger="dfo_apis.presentation.components.component_pass"):
        _run(
            presentation,
            store,
            copies,
            jobs,
            _publish(store, copies, jobs, _C, series="sector", step=2),
        )
    assert (
        f"component={expired.component_id} target={_C} outcome=expired version={_A}" in caplog.text
    )
    assert writer_fixtures._component(presentation, expired.component_id)["drawn_on"] == _A
    assert writer_fixtures._component(presentation, later.component_id)["drawn_on"] == _C

    _run(presentation, store, copies, jobs, _publish(store, copies, jobs, _D, step=3))
    assert writer_fixtures._component(presentation, expired.component_id)["drawn_on"] == _D


def test_a_fallback_keeps_the_frame_it_draws_after_an_input_expires(
    presentation, store, copies, monkeypatch
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    item = _component(presentation, store, copies, Owner(kind="user", subject="account"))
    with store.transaction() as tx:
        # The input's own row went after it expired.
        tx.execute(
            "UPDATE datasets.v2_version SET inputs = %s WHERE id = %s",
            ({"member": "cv_" + "f" * 32}, _A),
        )
    _run(
        presentation,
        store,
        copies,
        jobs,
        _publish(store, copies, jobs, _B, series="sector", step=1),
    )
    row = writer_fixtures._component(presentation, item.component_id)
    assert (row["drawn_on"], row["fallback"]["wanted"]) == (_A, _B)
    assert _holders(store, _A) == {("component", item.component_id)}


def test_pass_retries_transient_keep_without_advancing_cursor(
    presentation, store, copies, monkeypatch
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    item = _component(presentation, store, copies, Owner(kind="user", subject="account"))
    pending = _publish(store, copies, jobs, _B, step=1).component_pass_job
    assert pending is not None
    job = jobs.claim(pending.id, submission_count=pending.submission_count)
    assert job is not None
    deps = PassDeps(
        presentation,
        store,
        copies,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        definition=PASS_LABELS,
    )

    def interrupted(*args, **kwargs):
        raise OSError("the object store is unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(type(copies), "copy", interrupted)
        with pytest.raises(KeepUnfinished):
            run_component_pass(job=job, deps=deps)
    with store.transaction() as tx:
        assert pass_cursor(tx, job.id) == 0
    assert writer_fixtures._component(presentation, item.component_id)["drawn_on"] == _A

    assert run_component_pass(job=job, deps=deps)
    assert writer_fixtures._component(presentation, item.component_id)["drawn_on"] == _B


class _FailingOnce(_NoLabels):
    """A label reader whose first read raises `error`, and that records each read's
    deadline."""

    def __init__(self, error: GraphReadError) -> None:
        self.error: GraphReadError | None = error
        self.deadlines: list[float | None] = []

    @property
    def reads(self) -> int:
        return len(self.deadlines)

    def lookup(self, refs, *, deadline=None):
        self.deadlines.append(deadline)
        if (error := self.error) is not None:
            self.error = None
            raise error
        return super().lookup(refs, deadline=deadline)


def _two_cards(presentation, store, copies, monkeypatch):
    """A job claimed for the pass to `_B` over two live components drawn on `_A`, one per
    batch: the first owned by a guest, the second ownerless."""
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setattr(component_pass, "_BATCH", 1)
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    first = _component(presentation, store, copies, Owner(kind="guest", subject="visitor"))
    later = _component(presentation, store, copies, None)
    pending = _publish(store, copies, jobs, _B, step=1).component_pass_job
    assert pending is not None
    job = jobs.claim(pending.id, submission_count=pending.submission_count)
    assert job is not None
    return jobs, job, first, later


def _labelled(presentation, store, copies, labels, *, timeout=None):
    return PassDeps(
        presentation,
        store,
        copies,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        definition=SimpleNamespace(enrichment=labels, code_index=None, deadline=None),
        label_timeout_seconds=timeout,
    )


@pytest.mark.parametrize("failure", ["frame", "graph_down"])
def test_pass_retries_failed_draw_after_visiting_later_batches(
    presentation, store, copies, monkeypatch, caplog, failure
):
    """A frame read that fails on the first component, or a label read that finds the graph
    down, leaves it on its old drawing with no fallback recorded and retries it. A graph that
    is down holds the later card too, without another read, and the run names the cause
    once. Each label read stops at the pass's label timeout."""
    jobs, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    labels = _FailingOnce(GraphDeadlineExceededError("the graph read timed out"))
    deps = (
        replace(_labelled(presentation, store, copies, labels), definition=PASS_LABELS)
        if failure == "frame"
        else _labelled(presentation, store, copies, labels, timeout=5)
    )
    later_held = failure == "graph_down"
    original = component_pass._check_draw

    def interrupted(row, target, deps):
        if failure == "frame" and row["id"] == first.component_id:
            raise OSError("the frame store is unavailable")
        return original(row, target, deps)

    started = monotonic()
    with monkeypatch.context() as patch:
        patch.setattr(component_pass, "_check_draw", interrupted)
        with pytest.raises(OSError if failure == "frame" else GraphReadError):
            run_component_pass(job=job, deps=deps)
    outcome = "failed" if failure == "frame" else "held"
    assert f"component={first.component_id} target={_B} outcome={outcome}" in caplog.text
    for component, held in ((first, True), (later, later_held)):
        drawn = writer_fixtures._component(presentation, component.component_id)
        assert (drawn["drawn_on"], drawn["fallback"]) == (_A if held else _B, None)
    if later_held:
        (deadline,) = labels.deadlines
        assert deadline is not None and started < deadline <= monotonic() + 5
        assert caplog.text.count("graph=unavailable cause=") == 1
        reasons = re.findall(r"outcome=held reason=(\S+)", caplog.text)
        assert reasons == ["graph_unavailable"] * 2
    assert jobs.get(job.id).status == "running"
    with store.transaction() as tx:
        assert pass_cursor(tx, job.id) == 0

    caplog.clear()
    caplog.set_level(logging.INFO, logger=component_pass.logger.name)
    monkeypatch.setattr(component_pass, "NEAR_BOUND_BYTES", 0)
    assert run_component_pass(job=job, deps=deps)
    for component in (first, later):
        drawn = writer_fixtures._component(presentation, component.component_id)
        assert drawn["drawn_on"] == _B
    near = {
        component
        for component, _ in re.findall(
            r"component=(\S+) target=\S+ near_bound bytes=(\d+)", caplog.text
        )
    }
    switched = {first.component_id, later.component_id} if later_held else {first.component_id}
    assert near == switched
    assert re.search(rf"component_pass_report .* near_bound={len(switched)} ", caplog.text)
    assert jobs.get(job.id).status == "succeeded"


@pytest.mark.parametrize(
    "fault",
    [
        GraphReadError("the graph refused the read", upstream_status=400),
        GraphOmittedDcidsError("left out", dcids=["country/KEN"]),
        GraphNotAdvancingError("stuck", dcid="country/KEN", property="->name"),
    ],
    ids=["refused", "omitted", "not_advancing"],
)
def test_a_cards_own_label_fault_falls_back_and_the_pass_completes(
    presentation, store, copies, monkeypatch, caplog, fault
):
    """A label read that fails for the first card's own rows records that card's fallback
    with the fault named, switches the later card, and completes the job, so nothing
    retries a fault that recurs."""
    jobs, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    labels = _FailingOnce(fault)

    assert run_component_pass(job=job, deps=_labelled(presentation, store, copies, labels))
    assert jobs.get(job.id).status == "succeeded"
    assert labels.reads == 2
    fallen = writer_fixtures._component(presentation, first.component_id)
    assert (fallen["drawn_on"], fallen["fallback"]) == (
        _A,
        {"wanted": _B, "reason": "version_incompatible"},
    )
    assert writer_fixtures._component(presentation, later.component_id)["drawn_on"] == _B
    assert f"component={first.component_id} target={_B} label_fault={type(fault).__name__}" in (
        caplog.text
    )
    assert "outcome=held" not in caplog.text


def test_pass_does_not_skip_an_expired_target_after_validating_its_frame(
    presentation, store, copies, monkeypatch
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    item = _component(presentation, store, copies, Owner(kind="user", subject="account"))
    pending = _publish(store, copies, jobs, _B, step=1).component_pass_job
    assert pending is not None
    job = jobs.claim(pending.id, submission_count=pending.submission_count)
    assert job is not None
    deps = PassDeps(
        presentation,
        store,
        copies,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        definition=PASS_LABELS,
    )

    def missing_copy(_, object_name, **kwargs):
        raise SourceObjectMissing(bucket="working", object_name=object_name)

    with monkeypatch.context() as patch:
        patch.setattr(type(copies), "copy", missing_copy)
        with pytest.raises(VersionExpired) as failure:
            run_component_pass(job=job, deps=deps)
    assert failure.value.version_id == _B
    assert writer_fixtures._component(presentation, item.component_id)["drawn_on"] == _A
    assert jobs.get(job.id).status == "running"
    with store.transaction() as tx:
        assert pass_cursor(tx, job.id) == 0

    assert run_component_pass(job=job, deps=deps)
    assert writer_fixtures._component(presentation, item.component_id)["drawn_on"] == _B
