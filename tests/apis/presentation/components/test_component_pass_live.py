"""Publish real heads and switch subscribers without any legacy share slots."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from time import monotonic
from types import SimpleNamespace

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.minting import definition as definition_module
from dfo_apis.datasets.serving.builds.keeping import KeepUnfinished, VersionExpired
from dfo_apis.datasets.serving.builds.publication import Published
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_LEASE_SECONDS,
    JOB_MAX_ATTEMPTS,
    LiveJobStore,
    pass_cursor,
)
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.maintenance.upkeep import run_refresh_live_components
from dfo_apis.presentation.components import component_pass
from dfo_apis.presentation.components.component_pass import PassDeps, run_component_pass
from dfo_apis.presentation.components.write import Edit
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.artifacts.named import SourceObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import dataset_blocks
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.datacommons.graph import transport as transport_module
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError
from dfo_data_tools.datacommons.graph.reads import node_arcs as node_arcs_module
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError
from dfo_data_tools.platform.telemetry.job_output import key_digest
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.serving.builds._support import grant_for, publish_registered
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed
from tests.apis.datasets.test_component_retention_live import _DATASET, _holders
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _Files, _rig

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


def test_a_block_leaves_a_card_on_a_version_that_stands_as_it_was(
    presentation, store, copies, monkeypatch, tmp_path
):
    """The head is taken down with a pass to it queued, which blocks the dataset. The pass ends,
    the card stays on the earlier version, and its card and rows read as before."""
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "false")
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    owner = Owner(kind="guest", subject="visitor")
    item = writer_fixtures._write(
        presentation,
        store,
        copies,
        Edit(
            actor_key=owner.subject,
            dedup_key="read",
            owner=owner,
            editing_state={
                "kind": "line",
                "published": True,
                "source": {"dataset": _DATASET},
                "select": {"series": "region"},
            },
            source_dataset=_DATASET,
            drawn_on=_A,
        ),
    )
    client = TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=replace(_rig(store, tmp_path / "rig").runtime, files=_Files(copies.source)),
            component_store=presentation,
        )
    )

    def reads() -> list[tuple[int, bytes]]:
        path = f"/v2/components/{item.component_id}"
        return [(r.status_code, r.content) for r in map(client.get, (path, f"{path}?format=csv"))]

    before = reads()
    assert [status for status, _ in before] == [200, 200]
    published = _publish(store, copies, jobs, _B, step=1)
    take_down(
        store,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        version_id=_B,
        reason="licence",
        withdrawn_by="ops",
    )

    _run(presentation, store, copies, jobs, published)

    with store.transaction() as tx:
        assert dataset_blocks.blocked_datasets(tx, [_DATASET]) == {_DATASET}
    assert writer_fixtures._component(presentation, item.component_id)["drawn_on"] == _A
    # With its latest version withdrawn the dataset has none to compare the drawing with.
    (status, body), rows = before
    assert b',"stale":false' in body
    assert reads() == [(status, body.replace(b',"stale":false', b"")), rows]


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
        f"component_digest={key_digest('component', expired.component_id)} target={_C} outcome=expired version={_A}"
        in caplog.text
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


def _cards(presentation, store, copies, monkeypatch, *, owners):
    """A job claimed for the pass to `_B` over a live component drawn on `_A` for each of
    `owners`, one per batch."""
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setattr(component_pass, "_BATCH", 1)
    jobs = LiveJobStore(store=store, backlog_max=20)
    _publish(store, copies, jobs, _A)
    cards = [_component(presentation, store, copies, owner) for owner in owners]
    pending = _publish(store, copies, jobs, _B, step=1).component_pass_job
    assert pending is not None
    job = jobs.claim(pending.id, submission_count=pending.submission_count)
    assert job is not None
    return jobs, job, cards


def _two_cards(presentation, store, copies, monkeypatch):
    """`_cards` for two components: the first owned by a guest, the second ownerless."""
    owners = (Owner(kind="guest", subject="visitor"), None)
    jobs, job, (first, later) = _cards(presentation, store, copies, monkeypatch, owners=owners)
    return jobs, job, first, later


def _labelled(presentation, store, copies, labels, *, timeout=None):
    return PassDeps(
        presentation,
        store,
        copies,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        definition=SimpleNamespace(
            enrichment=labels,
            code_index=None,
            deadline=None,
            graph=labels._graph if isinstance(labels, EnrichmentLookup) else None,
        ),
        label_timeout_seconds=timeout,
    )


def test_pass_retries_failed_draw_after_visiting_later_batches(
    presentation, store, copies, monkeypatch, caplog
):
    """A frame read that fails on the first component leaves it on its old drawing with no
    fallback recorded, switches the later one, and retries the first."""
    jobs, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    deps = _labelled(presentation, store, copies, _NoLabels())
    original = component_pass._check_draw

    def interrupted(row, target, deps):
        if row["id"] == first.component_id:
            raise OSError("the frame store is unavailable")
        return original(row, target, deps)

    with monkeypatch.context() as patch:
        patch.setattr(component_pass, "_check_draw", interrupted)
        with pytest.raises(OSError):
            run_component_pass(job=job, deps=deps)
    assert (
        f"component_digest={key_digest('component', first.component_id)} target={_B} outcome=failed"
        in caplog.text
    )
    for component, drawn_on in ((first, _A), (later, _B)):
        drawn = writer_fixtures._component(presentation, component.component_id)
        assert (drawn["drawn_on"], drawn["fallback"]) == (drawn_on, None)
    assert jobs.get(job.id).status == "running"
    with store.transaction() as tx:
        assert pass_cursor(tx, job.id) == 0

    caplog.clear()
    caplog.set_level(logging.INFO, logger=component_pass.logger.name)
    monkeypatch.setattr(component_pass, "NEAR_BOUND_BYTES", 0)
    assert run_component_pass(job=job, deps=deps)
    for component in (first, later):
        assert writer_fixtures._component(presentation, component.component_id)["drawn_on"] == _B
    near = re.findall(r"component_digest=(\S+) target=\S+ near_bound bytes=\d+", caplog.text)
    assert near == [key_digest("component", first.component_id)]
    assert re.search(r"component_pass_report .* near_bound=1 ", caplog.text)
    assert jobs.get(job.id).status == "succeeded"


class _Graph:
    """A graph's `/v2/node` endpoint, for `httpx.MockTransport`: it answers each label request
    with the next of `faults`, then names every node a request asks for, as it does for a
    fault that is `None`. It answers every
    confirming read with `confirming`, or as a graph that is up when that is `None`."""

    def __init__(self, *faults, confirming=None) -> None:
        self.faults = list(faults)
        self.confirming = confirming
        self.requests = 0
        self.confirms = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        if nodes == [component_pass.CONFIRMING_DCID]:
            self.confirms += 1
            if self.confirming is not None:
                return self.confirming(request)
        else:
            self.requests += 1
            fault = self.faults.pop(0) if self.faults else None
            if fault is not None:
                return fault(request)
        return httpx.Response(
            200,
            json={
                "data": {
                    node: {"arcs": {"name": {"nodes": [{"value": f"{node} name"}]}}}
                    for node in nodes
                }
            },
        )


def _graph_labels(graph: _Graph, **options) -> EnrichmentLookup:
    """The worker's label lookup over a real `GraphClient` that reads `graph`, with one
    attempt per request unless `options` say otherwise."""
    client_options = {"max_attempts": 1, **options}
    return EnrichmentLookup(
        GraphClient(
            base_url="http://graph.test", transport=httpx.MockTransport(graph), **client_options
        )
    )


def _status(code: int):
    return lambda request: httpx.Response(code, json={"message": f"HTTP {code}"})


def _omitted(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"data": {}})


def _stuck(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"data": {}, "nextToken": "again"})


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _timed_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("no answer", request=request)


def _unminted(request: httpx.Request) -> httpx.Response:
    raise CloudRunAuthError("cannot mint an ID token", request=request)


def _front_door(request: httpx.Request) -> httpx.Response:
    page = f"<html>{transport_module._FRONT_DOOR_REFUSAL_PAGE_MARKER}</html>"
    return httpx.Response(403, text=page, headers={"content-type": "text/html"})


def _unreadable(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="<html>maintenance</html>")


class _CapOnce(_NoLabels):
    """A label lookup whose first read passes its byte cap. `EnrichmentLookup` reads with no
    cap, so no graph answer reaches this fault through it."""

    def __init__(self) -> None:
        self.requests = 0

    def lookup(self, refs, *, deadline=None):
        self.requests += 1
        if self.requests == 1:
            raise GraphCapExceededError("past the cap", cap_kind="bytes", cap=1024, observed=2048)
        return super().lookup(refs, deadline=deadline)


def _count_opened(monkeypatch, copies) -> list[str]:
    """The objects the working tier opens for reading from now on."""
    opened: list[str] = []
    reads = type(copies.source)
    original = reads.open_reader

    def counting(self, object_name, *args, **kwargs):
        opened.append(object_name)
        return original(self, object_name, *args, **kwargs)

    monkeypatch.setattr(reads, "open_reader", counting)
    return opened


_CARD, _DOWN, _HOLD = "card", "graph_down", "hold"
_FAULTS = [
    pytest.param(_CARD, (_status(400),), id="400"),
    pytest.param(_CARD, (_status(413),), id="413"),
    pytest.param(_CARD, (_status(422),), id="422"),
    pytest.param(_CARD, (_omitted, _omitted), id="omitted"),
    pytest.param(_CARD, (_stuck, _stuck), id="not_advancing"),
    pytest.param(_CARD, None, id="byte_cap"),
    pytest.param(_DOWN, (_status(401),), id="401"),
    pytest.param(_DOWN, (_status(403),), id="403"),
    pytest.param(_DOWN, (_status(408),), id="408"),
    pytest.param(_DOWN, (_status(429),), id="429"),
    pytest.param(_DOWN, (_status(500),), id="500"),
    pytest.param(_DOWN, (_status(503),), id="503"),
    pytest.param(_DOWN, (_unreachable,), id="transport"),
    pytest.param(_DOWN, (_unminted,), id="mint_failed"),
    pytest.param(_HOLD, (_status(404),), id="404"),
    pytest.param(_HOLD, (_unreadable,), id="unreadable_2xx"),
    # The batch is refused, then the first of its halves alone.
    pytest.param(_HOLD, (_front_door, _front_door), id="front_door_403"),
]


@pytest.mark.parametrize(("expected", "faults"), _FAULTS)
def test_a_failed_label_read_is_classed_by_what_it_proves(
    presentation, store, copies, monkeypatch, caplog, request, expected, faults
):
    """The worker's label read fails on the first card, through `GraphClient`. A fault proven
    the card's own falls back as `labels_unreadable` and the job completes. A fault an outage
    gives, which the confirming read meets too, holds both cards with one label read, opens no
    frame for the later one and defers the job, and a refused credential logs an error line
    naming the job and the refusal. Any other fault holds the first card alone, by name, and the
    attempt ends retryable: the next one switches that card once its read answers. The later
    card is visited in each."""
    caplog.set_level(logging.INFO, logger=component_pass.logger.name)
    jobs, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    confirming = faults[0] if expected == _DOWN else None
    graph = _CapOnce() if faults is None else _Graph(*faults, confirming=confirming)
    labels = graph if faults is None else _graph_labels(graph)
    deps = _labelled(presentation, store, copies, labels)
    opened = _count_opened(monkeypatch, copies)

    if expected == _HOLD:
        with pytest.raises(component_pass.LabelsHeld):
            run_component_pass(job=job, deps=deps)
    else:
        assert run_component_pass(job=job, deps=deps) is (expected == _CARD)

    fallen = writer_fixtures._component(presentation, first.component_id)
    later_row = writer_fixtures._component(presentation, later.component_id)
    held = re.findall(r"component_digest=(\S+) target=\S+ outcome=held reason=(\S+)", caplog.text)
    report = re.search(r"component_pass_report .* label_reads=(\d+) graph=(\w+)", caplog.text)
    assert report is not None
    with store.transaction() as tx:
        cursor = pass_cursor(tx, job.id)
    current = jobs.get(job.id)
    if expected == _CARD:
        assert (fallen["drawn_on"], fallen["fallback"]) == (
            _A,
            {"wanted": _B, "reason": "labels_unreadable"},
        )
        assert later_row["drawn_on"] == _B
        assert (
            f"component_digest={key_digest('component', first.component_id)} target={_B} label_fault="
            in caplog.text
        )
        assert held == []
        assert report.groups() == ("2", "ok")
        assert current.status == "succeeded"
    elif expected == _DOWN:
        assert (fallen["drawn_on"], fallen["fallback"]) == (_A, None)
        assert later_row["drawn_on"] == _A
        assert held == [
            (key_digest("component", first.component_id), "graph_unavailable"),
            (key_digest("component", later.component_id), "graph_unavailable"),
        ]
        assert caplog.text.count("graph=unavailable cause=") == 1
        assert (graph.requests, graph.confirms, len(opened)) == (1, 1, 1)
        assert report.groups() == ("1", "unavailable")
        assert (current.state, cursor) == ("pending", 0)
        assert current.attempt_count - current.deferrals == 0
        refused = re.findall(
            r"component_pass_graph_credential_refused job=(\S+) target=\S+ status=(\w+) "
            r"deferrals=(\d+)",
            caplog.text,
        )
        fault = request.node.callspec.id
        credential = {"401", "403", "mint_failed"}
        assert refused == ([(job.id, fault, "1")] if fault in credential else [])
    else:
        assert (fallen["drawn_on"], fallen["fallback"]) == (_A, None)
        assert later_row["drawn_on"] == _B
        assert held == [(key_digest("component", first.component_id), "label_read_failed")]
        assert report.groups() == ("2", "ok")
        assert (current.state, cursor) == ("running", 0)
        assert graph.confirms == 0
        assert run_component_pass(job=job, deps=deps)
        assert writer_fixtures._component(presentation, first.component_id)["drawn_on"] == _B


@pytest.mark.parametrize(
    "fault", [_timed_out, _status(500), _status(403)], ids=["timeout", "500", "403"]
)
@pytest.mark.parametrize(("reuse_seconds", "confirms"), [(None, 1), (0, 2)], ids=["reuse", "each"])
def test_a_card_whose_read_fails_as_an_outage_does_is_held_alone_while_the_graph_answers(
    presentation, store, copies, monkeypatch, caplog, fault, reuse_seconds, confirms
):
    """The first two of three cards fail their label read as an outage does while the graph
    answers the confirming read: they are held by name, the third switches, and the attempt is
    counted. The next attempt reads the held cards alone and switches the one whose read
    answers, and the last switches the other. An answered confirming read stands for
    `CONFIRMATION_REUSE_SECONDS`, so two failures in a row send one."""
    caplog.set_level(logging.INFO, logger=component_pass.logger.name)
    if reuse_seconds is not None:
        monkeypatch.setattr(component_pass, "CONFIRMATION_REUSE_SECONDS", reuse_seconds)
    owners = (Owner(kind="guest", subject="visitor"), Owner(kind="user", subject="account"), None)
    jobs, job, cards = _cards(presentation, store, copies, monkeypatch, owners=owners)

    def run(graph):
        caplog.clear()
        labels = _graph_labels(graph)
        return run_component_pass(job=job, deps=_labelled(presentation, store, copies, labels))

    def drawn():
        rows = [writer_fixtures._component(presentation, card.component_id) for card in cards]
        assert [row["fallback"] for row in rows] == [None] * 3
        return [row["drawn_on"] for row in rows]

    def held():
        return re.findall(
            r"component_digest=(\S+) target=\S+ outcome=held reason=label_read_failed "
            r".*the graph answered the confirming read",
            caplog.text,
        )

    graph = _Graph(fault, fault)
    with pytest.raises(component_pass.LabelsHeld):
        run(graph)
    assert drawn() == [_A, _A, _B]
    assert held() == [key_digest("component", card.component_id) for card in cards[:2]]
    assert (graph.requests, graph.confirms) == (3, confirms)
    assert "graph=unavailable" not in caplog.text
    assert "component_pass_graph_credential_refused" not in caplog.text
    current = jobs.get(job.id)
    assert (current.state, current.attempt_count, current.deferrals) == ("running", 1, 0)

    graph = _Graph(fault)
    with pytest.raises(component_pass.LabelsHeld):
        run(graph)
    assert drawn() == [_A, _B, _B]
    assert held() == [key_digest("component", cards[0].component_id)]
    assert graph.requests == 2

    graph = _Graph()
    assert run(graph)
    assert drawn() == [_B, _B, _B]
    assert graph.requests == 1
    assert jobs.get(job.id).status == "succeeded"


def test_a_graph_down_past_the_attempt_cap_leaves_the_job_queued_until_it_answers(
    presentation, store, copies, monkeypatch
):
    """Each attempt that finds the graph down returns the job to the queue with no attempt
    counted, where the `recover` task finds it, so an outage longer than `JOB_MAX_ATTEMPTS`
    attempts ends with every card switched once the graph answers."""
    jobs, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    graph = _Graph(*[_status(503)] * (JOB_MAX_ATTEMPTS + 1), confirming=_status(503))
    labels = _graph_labels(graph)
    for _ in range(JOB_MAX_ATTEMPTS + 1):
        assert not run_component_pass(job=job, deps=_labelled(presentation, store, copies, labels))
        queued = jobs.get(job.id)
        assert queued.state == "pending" and queued.attempt_count - queued.deferrals == 0
        # An outage is no release swap.
        assert (queued.swap_deferrals, queued.swap_deferred_since) == (0, None)
        recoverable = jobs.recoverable_jobs(retry_after=timedelta(seconds=-1), limit=100)
        assert job.id in {listed.id for listed in recoverable}
        job = jobs.claim(job.id, submission_count=queued.submission_count)
        assert job is not None

    graph.confirming = None
    assert run_component_pass(job=job, deps=_labelled(presentation, store, copies, labels))
    assert jobs.get(job.id).status == "succeeded"
    for component in (first, later):
        assert writer_fixtures._component(presentation, component.component_id)["drawn_on"] == _B


class _Clock:
    """A `time.monotonic` the test moves: a request that hangs moves it by its timeout, and
    a retry's back-off by its wait."""

    def __init__(self) -> None:
        self.now = monotonic()

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _hangs(monkeypatch):
    """A `_Clock` the pass and its graph client read, a fault that hangs until the request's
    timeout on it, and the timeouts of the requests that hung, in order."""
    clock = _Clock()
    fake_time = SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
    for module in (transport_module, node_arcs_module, definition_module):
        monkeypatch.setattr(module, "time", fake_time)
    monkeypatch.setattr(component_pass, "monotonic", clock.monotonic)
    timeouts: list[float] = []

    def hang(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        clock.now += timeouts[-1]
        raise httpx.ReadTimeout("no answer", request=request)

    return clock, hang, timeouts


def test_label_reads_are_cut_short_after_two_hang_while_the_graph_answers(
    presentation, store, copies, monkeypatch, caplog
):
    """Of four cards the first, third and fourth hang while the graph answers the confirming
    read. The third still gets the full label timeout after one hung read, and the fourth gets
    `SHORT_LABEL_READ_SECONDS` after two, though the second card's read succeeded."""
    caplog.set_level(logging.INFO, logger=component_pass.logger.name)
    owners = [Owner(kind="guest", subject=f"visitor-{n}") for n in range(4)]
    _, job, cards = _cards(presentation, store, copies, monkeypatch, owners=owners)
    # The cards name the same nodes, so a cached answer would spare the later reads.
    monkeypatch.setattr(EnrichmentLookup, "_store", lambda *args: None)
    _, hang, timeouts = _hangs(monkeypatch)
    timeout = component_pass.LiveComponentPass()._label_timeout_seconds()
    labels = _graph_labels(_Graph(hang, hang, None, hang, hang, hang), max_attempts=3)

    with pytest.raises(component_pass.LabelsHeld):
        run_component_pass(
            job=job, deps=_labelled(presentation, store, copies, labels, timeout=timeout)
        )

    # A 30 s attempt, a 0.5 s back-off and an 8.5 s attempt, twice, then one 9 s attempt: a
    # read ends 1 s before its limit (`sdmx_deadline`).
    assert timeouts == pytest.approx([30, 8.5, 30, 8.5, 9])
    drawn = [writer_fixtures._component(presentation, c.component_id)["drawn_on"] for c in cards]
    assert drawn == [_A, _B, _A, _A]
    assert re.search(r"component_pass_report .* graph=ok .*hung_reads=3", caplog.text)


def test_a_reader_that_cannot_confirm_an_outage_holds_the_card_by_name(
    presentation, store, copies, monkeypatch, caplog
):
    _, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    deps = _labelled(presentation, store, copies, _graph_labels(_Graph(_status(503))))
    deps.definition.graph = None
    with pytest.raises(component_pass.LabelsHeld):
        run_component_pass(job=job, deps=deps)
    assert (
        f"component_digest={key_digest('component', first.component_id)} target={_B} outcome=held reason=no_confirming_read"
        in (caplog.text)
    )
    assert writer_fixtures._component(presentation, later.component_id)["drawn_on"] == _B


def test_a_hanging_graph_reads_as_unavailable_within_the_label_deadline(
    presentation, store, copies, monkeypatch, caplog
):
    """A graph that never answers, through the worker's `GraphClient` (30 s requests, three
    attempts), shows as `graph=unavailable` within the pass's label timeout and the confirming
    read's 10 s, on a clock the test moves, though the label read's three attempts would take
    92.5 s unbounded. A card drawn at the end of a batch's third of the job's lease so ends
    inside the lease, after the 29 s a saved card's frame load may take."""
    caplog.set_level(logging.INFO, logger=component_pass.logger.name)
    jobs, job, first, later = _two_cards(presentation, store, copies, monkeypatch)
    clock, hang, _ = _hangs(monkeypatch)
    timeout = component_pass.LiveComponentPass()._label_timeout_seconds()

    graph = _Graph(*[hang] * 3, confirming=hang)
    started = clock.now
    labels = _graph_labels(graph, max_attempts=3)
    deps = _labelled(presentation, store, copies, labels, timeout=timeout)
    assert not run_component_pass(job=job, deps=deps)
    assert clock.now - started <= JOB_LEASE_SECONDS * 2 / 3 - 29
    assert caplog.text.count("graph=unavailable cause=") == 1
    assert re.search(r"component_pass_report .* graph=unavailable", caplog.text)
    held = re.findall(r"component_digest=(\S+) target=\S+ outcome=held reason=(\S+)", caplog.text)
    assert held == [
        (key_digest("component", first.component_id), "graph_unavailable"),
        (key_digest("component", later.component_id), "graph_unavailable"),
    ]
    # A 30 s attempt, a 0.5 s back-off, then an attempt the deadline cuts at 8.5 s. The
    # confirming read's one attempt is cut at 10 s.
    assert (graph.requests, graph.confirms) == (2, 1)
    assert jobs.get(job.id).state == "pending"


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
