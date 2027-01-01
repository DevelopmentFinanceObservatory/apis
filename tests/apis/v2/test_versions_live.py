"""Routes 8 to 12 (`dfo_apis.v2.datasets`, `dfo_apis.v2.jobs`) in process, over a migrated
Postgres clone: the build core over a fake graph and SDMX feed, files in a directory bucket,
and the worker played by the test where a build goes there."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import html
import json
import logging
import os
import threading
import time
from collections.abc import AsyncGenerator, Callable, Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO
from urllib.parse import parse_qs, urlsplit

import httpx
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import frame_sha256
from fastapi.testclient import TestClient

from dfo_apis.contract import code_rules
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.execution.definition import resolve_spec_requests
from dfo_apis.datasets.execution.v2_jobs import run_build_job
from dfo_apis.datasets.identities.adapter import SpecNotExportable
from dfo_apis.datasets.identities.import_v1 import Reference, import_base
from dfo_apis.datasets.runtime import delivery
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds import build, later_files
from dfo_apis.datasets.serving.builds.build import BuildServices, release_read_time
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    legacy_build_definition,
)
from dfo_apis.datasets.serving.heads.kinds import spec_id
from dfo_apis.datasets.serving.heads.kinds.spec_id import WindowOverCap
from dfo_apis.datasets.serving.operations import jobs as jobs_module
from dfo_apis.datasets.serving.operations.dispatch import RECOVER_PERIOD, recover_jobs
from dfo_apis.datasets.serving.operations.jobs import (
    GUEST_BACKLOG_FULL,
    GUEST_QUEUE_FULL,
    CallerQueueFull,
    Job,
    LiveJobStore,
)
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.task_client import (
    ENQUEUE_TIMEOUT_SECONDS,
    FakeTaskClient,
)
from dfo_apis.datasets.serving.reads import other_amounts
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.manifests import excluded_series
from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.artifacts.store import Tier as StorageTier
from dfo_apis.stores.database import definition_rows
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.definition_rows import DefinitionRow, write_definition_rows
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.stored_facts import BUILD_RULES
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecRegistryStoreError,
)
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.registry import InputMissing, InputWithdrawn
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2 import builds
from dfo_apis.v2 import datasets as datasets_routes
from dfo_apis.v2.api_keys import ApiKeyVerifier, KeyedAccount
from dfo_apis.v2.callers import Tier
from dfo_apis.v2.deliveries import VERSION_REQUEST
from dfo_apis.v2.limits.ledger import BUILD_CLASS, FILE_CLASS, daily_limit
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import DEFAULT_RETRY_AFTER_SECONDS
from dfo_apis.v2.runtime import DatasetsRuntime, InlineSlots
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.facets.candidates import FacetBinding, UnitRequest
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.run import dependencies
from dfo_data_tools.materialise.vocabulary import window as materialisation_window
from dfo_data_tools.materialise.vocabulary.window import LatestYear
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from search.engine.definition_rows import definitions_first
from search.engine.events import SentenceEvent
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._un_sidecar import _sidecar
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    build_deps,
    register_definition,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors
from tests.apis.v2.test_api_keys import SECRET, SITE_KEY, Issuer
from tests.apis.v2.token_support import ADDRESS, install_signer
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.release.support import release_with

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_CONTRACT = Path(__file__).resolve().parents[3] / "contract" / "identity-v2"
_FIRST_PARTY = {"x-dfo-principal": "first-party-secret"}
_SIGNED_IN = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "user:" + "a" * 32}
_JSON = {"Content-Type": "application/json"}
_BACKGROUND = '{"priority": "background"}'


def _rebuild(version_id: str) -> str:
    """The version request body that rebuilds `version_id`."""
    return json.dumps({"rebuild": version_id})


_NO_WAIT = {**_JSON, "Prefer": "wait=0"}


class _Files:
    """Version files in a directory per tier, signed as a URL naming the tier, the object and
    the download name. Signing a name the directory has no file under raises `ObjectMissing`,
    as the bucket read does."""

    def __init__(self, objects: DirectoryObjects) -> None:
        self.objects = objects
        self.pinned = DirectoryObjects(objects.root.parent / "pinned", tier="pinned")

    def _root(self, tier: StorageTier) -> Path:
        return (self.pinned if tier is StorageTier.pinned else self.objects).root

    def signed_url(
        self,
        tier: StorageTier,
        object_name: str,
        *,
        sha256: str,
        content_type: str,
        filename: str,
        method: str = "GET",
    ) -> str:
        if not (self._root(tier) / object_name).exists():
            raise ObjectMissing(bucket=tier.value, object_name=object_name)
        return (
            f"https://storage.test/{tier.value}/{object_name}"
            f"?ttl=300&filename={filename}&sha256={sha256}"
        )

    @contextmanager
    def open(
        self, tier: StorageTier, object_name: str, size: int | None = None
    ) -> Iterator[BinaryIO]:
        path = self._root(tier) / object_name
        if not path.exists():
            raise ObjectMissing(bucket=tier.value, object_name=object_name)
        with path.open("rb") as source:
            yield source


@dataclass
class _Rig:
    client: TestClient
    runtime: DatasetsRuntime
    store: LiveDatasetStore
    tasks: FakeTaskClient
    deps: DefinitionDeps
    dataset: str

    def post(self, query: str = "", headers: dict[str, str] | None = None, body: str = "{}"):
        return self.client.post(
            f"/v2/datasets/{self.dataset}/versions{query}",
            content=body,
            headers={**_JSON, **(headers or {})},
        )

    @property
    def files(self) -> _Files:
        files = self.runtime.files
        assert isinstance(files, _Files)
        return files

    def run_worker(self, job_id: str) -> Job:
        """Claim the queued job as the worker's delivery would, and build it."""
        job = self.runtime.job_store.get(job_id)
        assert job is not None
        claimed = self.runtime.job_store.claim(job_id, submission_count=job.submission_count)
        assert claimed is not None
        run_build_job(
            job=claimed,
            job_store=self.runtime.job_store,
            deps=self.deps,
            services=self.runtime.build_services,
        )
        final = self.runtime.job_store.get(job_id)
        assert final is not None
        return final


# The longest a test's inline builds may run on once it ends.
_INLINE_BUILD_JOIN_SECONDS = 10.0


def inline_builds_left(timeout: float = _INLINE_BUILD_JOIN_SECONDS) -> list[str]:
    """Join the inline build threads route 8 started (`builds._start_inline`, named
    `build-<job id>`) for up to `timeout` seconds in all, and return the names of those
    still running, so a test that leaves one is named at its own teardown, before the thread
    reads the database of the next test."""
    deadline = time.monotonic() + timeout
    for thread in threading.enumerate():
        if thread.name.startswith("build-"):
            thread.join(max(0.0, deadline - time.monotonic()))
    return [
        thread.name
        for thread in threading.enumerate()
        if thread.name.startswith("build-") and thread.is_alive()
    ]


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
        left = inline_builds_left()
    finally:
        pool.close_all()
    assert not left, f"inline builds still running after the test: {left}"


def _rig(
    store: LiveDatasetStore,
    tmp_path: Path,
    *,
    sync_budget_rows: int = 100_000,
    slots: int = 4,
    dataset: str | None = None,
    graph: OriginGraphClient | None = None,
    deps: DefinitionDeps | None = None,
) -> _Rig:
    objects = DirectoryObjects(tmp_path / "bucket")
    if deps is None:
        deps = build_deps(store)
    if graph is not None:
        deps = replace(deps, graph=graph, enrichment=EnrichmentLookup(graph))
    settings = DatasetsBuildSettings().model_copy(
        update={
            "sync_budget_rows": sync_budget_rows,
            "caller": CallerSettings.model_construct(
                caller_principal=_secret("caller-secret"),
                caller_hmac_key=_secret(""),
                trusted_proxy_hops=0,
            ),
        }
    )
    tasks = FakeTaskClient()
    files = _Files(objects)
    runtime = DatasetsRuntime(
        store=store,
        job_store=LiveJobStore(store=store, backlog_max=50, deadline_seconds=3_600),
        definition_deps=lambda: deps,
        build_services=BuildServices(
            store=store,
            objects=objects,
            reads={StorageTier.working: objects, StorageTier.pinned: files.pinned},
            copies=DirectoryCopies(objects, files.pinned.root),
            site_url="https://site.test",
        ),
        files=files,
        task_client=tasks,
        request_scope=nullcontext,
        settings=settings,
        principals=Principals(
            header="x-dfo-principal",
            secrets=(
                ("first-party-secret", Grant.publish),
                ("refresh-secret", Grant.refresh),
            ),
        ),
        slots=InlineSlots(slots),
        # A frozen clock: no bucket refills mid-test, so a refusal's Retry-After is exact.
        buckets=MinuteBuckets(clock=lambda: 1_000 * 10**9),
    )
    app = build_v2_app(
        [RouteGroup.DATASETS, RouteGroup.JOBS],
        datasets=runtime,
        allowed_origins=["https://developmentfinance.org"],
    )
    return _Rig(
        client=TestClient(app, follow_redirects=False),
        runtime=runtime,
        store=store,
        tasks=tasks,
        deps=deps,
        dataset=dataset or register_definition(deps),
    )


# The public version 2 form of the definition `register_definition` registers.
_V2_DEFINITION = {
    "facets": {"measurement_method": "GrantEquivalent", "provenance": "OECD_DAC2A", "unit": "USD"},
    "identity_version": 2,
    "roles": {"recipient": ["country/KEN"]},
    "shape": {"variable": "MalariaGrantDisbursements"},
    "window": {"kind": "all"},
}


@pytest.fixture
def v2_identity(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Callable[[], None]:
    """Turn identity version 2 on, over the contract's fixture taxonomy. Tests call it after
    `_rig`, whose definition is a version 1 mint."""

    def enable() -> None:
        _enable_v2_identity(monkeypatch, request)

    return enable


def _enable_v2_identity(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    taxonomy = identity_runtime.Taxonomy.model_validate_json(
        (_CONTRACT / "taxonomy.fixture.json").read_bytes()
    )
    rules = identity_runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: rules)
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    identity_runtime.opens_new_definitions.cache_clear()
    request.addfinalizer(identity_runtime.opens_new_definitions.cache_clear)


def _promotable() -> tuple[str, dict]:
    dataset_id, _ = prepare_definition(_V2_DEFINITION, rules=identity_runtime.enabled_rules())
    return dataset_id, _V2_DEFINITION


def _store_definition(store: LiveDatasetStore, dataset_id: str, definition: dict) -> None:
    """Store the definition row an answer naming `dataset_id` writes."""
    with store.transaction() as tx:
        write_definition_rows(
            tx,
            {
                dataset_id: DefinitionRow(
                    identity_version=definition["identity_version"], definition=definition
                )
            },
        )


def _secret(value: str):
    from pydantic import SecretStr

    return SecretStr(value)


def _sql(statement: str, *params: object) -> list[tuple]:
    connection = connect_live()
    try:
        cursor = connection.cursor()
        cursor.execute(statement, params)
        rows = cursor.fetchall() if cursor.description else []
        connection.commit()
        return [tuple(row) for row in rows]
    finally:
        connection.close()


def _built(rig: _Rig) -> dict:
    """Build the dataset's first version inline and return its facts."""
    response = rig.post()
    assert response.status_code == 201, response.text
    return response.json()


def _estimate(monkeypatch: pytest.MonkeyPatch, rows: int, requests: int = 1) -> None:
    monkeypatch.setattr(
        v2_jobs, "sync_estimate", lambda *a, **k: Estimate(rows=rows, requests=requests)
    )


# Route 8


def _requested(caplog: pytest.LogCaptureFixture) -> list[tuple[object, ...]]:
    """The delivery lines of version requests since the last call."""
    lines = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    caplog.clear()
    return [
        (line["content_version"], line["rows_served"], bool(line["measures"]))
        for line in lines
        if line.get("door") == VERSION_REQUEST
    ]


def test_an_inline_build_answers_201_then_the_stored_version_200(store, tmp_path, caplog):
    caplog.set_level("INFO", logger=delivery.logger.name)
    rig = _rig(store, tmp_path)

    created = rig.post()

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    cv = facts["id"]
    assert created.headers["location"] == f"/v2/datasets/{rig.dataset}/versions/{cv}"
    assert created.headers["preference-applied"] == "wait=25"
    assert created.headers["cache-control"] == "no-store"
    assert facts["dataset"] == {"id": rig.dataset, "href": f"/v2/datasets/{rig.dataset}"}
    assert facts["retention"] == "temporary"
    assert facts["expires_at"].endswith("Z")
    assert facts["files"]["csv"]["state"] == "stored"
    assert facts["files"]["csv"]["href"] == (
        f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=csv"
    )
    assert rig.runtime.slots.busy == 0

    stored = rig.post()

    assert stored.status_code == 200
    assert stored.headers["content-location"] == f"/v2/datasets/{rig.dataset}/versions/{cv}"
    assert stored.json() == facts
    assert _requested(caplog) == [(cv, 0, True)] * 2
    assert rig.post(body=_BACKGROUND, headers=_SIGNED_IN).status_code == 200
    assert _requested(caplog) == []
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(1,)]
    listed = rig.client.get(f"/v2/datasets/{rig.dataset}/versions").json()
    assert [item["id"] for item in listed["items"]] == [cv]
    assert not schema_errors("VersionPage", listed), schema_errors("VersionPage", listed)


@pytest.mark.parametrize("unelected", [False, True], ids=["elected-facet", "unelected-facet"])
def test_a_composite_answer_and_a_version_state_the_same_held_back_runs(
    store, tmp_path, monkeypatch, bind_catalogue, unelected
):
    from search.engine import core
    from search.engine.app import search_documents
    from search.engine.deps import SearchDepsCell, search_deps
    from tests.apis.datasets import _composite_doubles as composite
    from tests.apis.search.scope.test_basis import _member_node
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.apis.search.test_held_back_agreement import (
        _composite_coverage,
        _composite_identity,
        _composite_rows,
        _composite_sdmx,
    )
    from tests.apis.v2.answer.test_route import Definitions, Ledger, _services
    from tests.apis.v2.options_support import FailingLLM
    from tests.apis.v2.support import fake_graph_checks
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
        dev_provenance_nodes,
        documenting,
    )
    from tests.data_tools.indexes.source_facts import test_held_back as sources
    from tests.fixtures import FakeGraph, make_resolver

    bind_catalogue(documenting({sources.CRS: dev_provenance_nodes()[sources.CRS]}))
    rows = _composite_rows(unelected=unelected)
    coverage = _composite_coverage(rows)
    labels = {composite._PROVIDER: "France", composite._RECIPIENT: "Kenya"}
    mint_graph = FakeMintGraphReader(labels=labels)
    deps = replace(
        build_deps(store),
        graph=mint_graph,
        enrichment=EnrichmentLookup(mint_graph),
        coverage=coverage,
        sdmx=SdmxClient(
            base_url="https://sdmx.invalid/core/api",
            transport=httpx.MockTransport(lambda request: _composite_sdmx(rows, request)),
        ),
    )
    identity = recompute_identity(_composite_identity())
    deps.registry.register_definition(
        identity_definition=identity.identity,
        schema_version=1,
        supplied_spec_id=identity.spec_id,
    )
    rig = _rig(store, tmp_path, dataset=identity.spec_id, deps=deps)
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": label, "type": "Country"} for dcid, label in labels.items()},
            **{dcid: _member_node(dcid) for dcid in {row[0] for row in rows}},
        }
    )
    monkeypatch.setattr(core, "get_coverage_service", lambda: coverage)
    cell = SearchDepsCell()
    cell.set(
        search_deps(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FailingLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            documents=search_documents(),
        ),
        request_scope=nullcontext,
    )
    app = build_v2_app(
        [RouteGroup.SEARCH, RouteGroup.DATASETS, RouteGroup.JOBS],
        datasets=rig.runtime,
        search_deps=cell,
        search_answers=_services(Definitions(), Ledger()),
        edit_checks=fake_graph_checks(graph),
    )
    rig.client = TestClient(app)

    answer = rig.client.post("/v2/search/resolve", json={"base": identity.spec_id})
    assert answer.status_code == 200, answer.text
    (part,) = answer.json()["parts"]
    assert part["status"] == "definite"
    assert part["dataset"]["id"] == identity.spec_id
    built = _built(rig)
    assert built["dataset"]["id"] == identity.spec_id
    [(manifest,)] = _sql("SELECT manifest FROM datasets.v2_version WHERE id = %s", built["id"])
    expected = (
        []
        if unelected
        else [
            {
                "kind": "partial",
                "served": False,
                "source": sources.CRS,
                "start_year": 2025,
                "end_year": 2025,
            }
        ]
    )
    recorded = manifest["coverage"].get("held_back") or []
    keys = ("kind", "served", "source", "start_year", "end_year")
    assert [{key: run[key] for key in keys} for run in recorded] == expected
    stated = part["coverage"].get("held_back_runs", [])
    of_version = built["coverage"].get("held_back_runs", [])
    # Only a build reads the amounts that a share is of.
    assert [run.pop("reported_share") for run in of_version] == [
        {"basis": "value", "share": 1.0, "against": 2024} for _ in expected
    ]
    assert of_version == stated
    assert stated == [
        {
            "partial": run["kind"] == "partial",
            "served": run["served"],
            "source": run["source"],
            "start_year": run["start_year"],
            "end_year": run["end_year"],
            "source_name": run["source_name"],
        }
        for run in recorded
    ]
    phrases = [] if unelected else ["2025 (partial)"]
    assert (
        part["coverage"].get("held_back", []) == built["coverage"].get("held_back", []) == phrases
    )


def test_class_mode_builds_in_the_bounded_worker_and_gets_a_class_page(
    store, tmp_path, monkeypatch
):
    from dfo_apis.datasets.admission import classes
    from dfo_apis.datasets.admission.ledger import Tier

    monkeypatch.setenv("DFO_ADMISSION", "classes")
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 2)
    observed = []
    original = builds.run_build_job

    def record_build(**kwargs):
        observed.append(threading.current_thread().name)
        return original(**kwargs)

    monkeypatch.setattr(builds, "run_build_job", record_build)
    rig = _rig(store, tmp_path, slots=0)
    with rig.client as client:
        ready = rig.post()
        assert ready.status_code == 201, ready.text
        assert observed and observed[0].startswith("class-build")
        assert rig.runtime.slots.busy == 0
        href = ready.json()["files"]["csv"]["href"]
        assert client.get(href).status_code == 302
        class_admission = client.app.state.class_admission
        with ExitStack() as held:
            for _ in range(classes.PAGE_LIMIT):
                seat = class_admission.take(classes.WorkClass.page, Tier.SIGNED_IN)
                assert seat is not None
                held.callback(seat.release)
            monkeypatch.setattr("dfo_apis.v2.work.PAGE_WAIT_SECONDS", 0.0)
            unavailable = client.get(href)
            assert unavailable.status_code == 503
            assert unavailable.headers["retry-after"] == "1"
            assert unavailable.json()["code"] == "capacity_exhausted"


def test_a_stalled_read_in_an_inline_build_ends_at_the_wait_deadline_and_is_handed_off(
    store, tmp_path
):
    rig = _rig(store, tmp_path)
    release = threading.Event()

    def stalled(request: httpx.Request) -> httpx.Response:
        # A server that never answers: the read ends when its timeout does, as httpx's would.
        timeout = request.extensions["timeout"]["read"]
        release.wait(timeout)
        raise httpx.ReadTimeout("no answer", request=request)

    rig.deps.sdmx = SdmxClient(
        base_url="https://datacommons.one.org/core/api", transport=httpx.MockTransport(stalled)
    )
    started = time.monotonic()
    try:
        accepted = rig.post(headers={"Prefer": "wait=1"})
        # The stopped thread frees its slot once its read ends, at most
        # `builds.INLINE_STOP_SECONDS` past the wait.
        while rig.runtime.slots.busy and time.monotonic() - started < 15:
            time.sleep(0.01)
        elapsed = time.monotonic() - started
        job = rig.client.get(accepted.headers["location"]).json()
    finally:
        release.set()

    assert accepted.status_code == 202, accepted.text
    # The build hands its job to the worker when its read fails past the wait.
    assert job["status"] == "queued"
    # The SDMX client's own timeout is 30 s; the wait deadline ends the read well before it.
    assert elapsed < 15
    assert rig.runtime.slots.busy == 0
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


def _last_used(dataset_id: str):
    [(last_used,)] = _sql(
        "SELECT last_used_at FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id
    )
    return last_used


def _unused_for_two_days(dataset_id: str) -> None:
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '2 days' "
        "WHERE dataset_id = %s",
        dataset_id,
    )


def test_a_version_request_writes_last_used_at_at_most_once_a_day(store, tmp_path):
    rig = _rig(store, tmp_path)
    _built(rig)
    _unused_for_two_days(rig.dataset)
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", rig.dataset)

    built = rig.post()
    after_build = _last_used(rig.dataset)
    _unused_for_two_days(rig.dataset)
    served = rig.post()
    after_serve = _last_used(rig.dataset)
    again = rig.post()

    assert built.status_code in (200, 201), built.text
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(2,)]
    assert served.status_code == again.status_code == 200
    now = _sql("SELECT now()")[0][0]
    assert now - after_build < timedelta(minutes=1)
    assert now - after_serve < timedelta(minutes=1)
    assert _last_used(rig.dataset) == after_serve

    # A request answered with the latest version's 410 is a use too.
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "SELECT latest_version, 'test', 'test' FROM datasets.v2_dataset WHERE dataset_id = %s",
        rig.dataset,
    )
    _unused_for_two_days(rig.dataset)
    withdrawn = rig.post()

    assert withdrawn.status_code == 410, withdrawn.text
    assert _sql("SELECT now()")[0][0] - _last_used(rig.dataset) < timedelta(minutes=1)


def test_format_answers_303_to_the_data_link(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]

    response = rig.post("?format=parquet")

    assert response.status_code == 303
    assert response.headers["location"] == (
        f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=parquet"
    )
    # The redirect is the caller's second version request.
    assert tuple(
        response.headers.get(f"x-ratelimit-{name}") for name in ("limit", "remaining", "reset")
    ) == ("60", "58", "2")


@pytest.mark.parametrize(
    ("headers", "body", "code"),
    [
        ({"Content-Type": "text/plain"}, "{}", "unsupported_media_type"),
        ({}, '{"rebuild": true}', "request_invalid"),
        ({"Origin": "https://elsewhere.example"}, "{}", "forbidden"),
    ],
)
def test_route_8_runs_the_request_checks(store, tmp_path, headers, body, code):
    rig = _rig(store, tmp_path)
    response = rig.client.post(
        f"/v2/datasets/{rig.dataset}/versions", content=body, headers={**_JSON, **headers}
    )
    assert response.json()["code"] == code


@pytest.mark.parametrize(
    ("method", "query", "member", "named"),
    [
        ("POST", "?rebuild=bad", "parameter", "rebuild"),
        ("POST", "?priority=background", "parameter", "priority"),
        ("GET", "?page_size=501", "parameter", "page_size"),
    ],
    ids=["route-8-rebuild", "route-8-priority", "route-9-page-size"],
)
def test_a_query_parameter_the_route_refuses_is_named(
    store, tmp_path, method, query, member, named
):
    rig = _rig(store, tmp_path)
    response = rig.client.request(
        method, f"/v2/datasets/{rig.dataset}/versions{query}", content="{}", headers=_JSON
    )
    assert response.status_code == 400, response.text
    assert (response.json()["code"], response.json()[member]) == ("request_invalid", named)


@pytest.mark.parametrize("stored", [None, "spec1"], ids=["no-row", "version-1-row"])
def test_an_unregistered_dataset_answers_dataset_unknown_naming_the_definition_post(
    store, tmp_path, v2_identity, stored
):
    rig = _rig(store, tmp_path)
    v2_identity()
    dataset_id, definition = _promotable()
    if stored is not None:
        # A version 2 document under a `spec1` row does not hash to its id, so it registers
        # nothing.
        _store_definition(store, dataset_id, dict(definition, identity_version=stored))
    response = rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=_JSON)
    assert response.status_code == 404
    assert _sql("SELECT 1 FROM datasets.spec_registry WHERE spec_id = %s", dataset_id) == []
    problem = response.json()
    assert (problem["code"], problem["action"]) == ("dataset_unknown", "fix")
    assert problem["next"] == [
        {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
    ]


def _imported(rig: _Rig) -> tuple[str, str, dict]:
    """Register the version 1 query of `_V2_DEFINITION` and return its id, and the version 2
    id and canonical definition the importer gives it."""
    rules = identity_runtime.enabled_rules()
    _, canonical = prepare_definition(_V2_DEFINITION, rules=rules)
    query = identity_runtime.legacy_member_document(
        identity_runtime.registry_projection(json.loads(canonical), "2")
    )
    source = recompute_identity(query)
    rig.deps.registry.register_definition(
        identity_definition=source.identity, schema_version=1, supplied_spec_id=source.spec_id
    )
    reference = Reference(key="source", definition=dict(source.identity), spec_id=source.spec_id)
    imported = json.loads(import_base(reference, rules.baseline, rules.working, {}))
    dataset_id, _ = prepare_definition(imported, rules=rules)
    return source.spec_id, dataset_id, imported


def test_a_stored_definition_row_is_promoted_and_built_like_its_version_1_source(
    store, tmp_path, v2_identity
):
    rig = _rig(store, tmp_path)
    v2_identity()
    source_id, dataset_id, definition = _imported(rig)
    assert definition == _V2_DEFINITION
    v1 = rig.client.post(f"/v2/datasets/{source_id}/versions", content="{}", headers=_JSON)
    assert v1.status_code == 201, v1.text
    v1_facts = v1.json()
    _store_definition(store, dataset_id, definition)

    created = rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=_JSON)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert facts["dataset"]["id"] == dataset_id
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
    ) == [("2",)]
    # The same rows under another dataset id give another version.
    assert facts["rows_sha256"] == v1_facts["rows_sha256"]
    assert facts["id"] != v1_facts["id"]
    # The v1 manifest records the member query v1 readers parse, under the version 2 id, and
    # no served definition.
    [(manifest,)] = _sql("SELECT manifest FROM datasets.v2_version WHERE id = %s", facts["id"])
    recorded = manifest["definition"]
    assert recorded["spec_id"] == dataset_id
    stored = rig.deps.spec_reader.read_definition(dataset_id)
    assert stored is not None
    assert recorded["identity"] == legacy_build_definition(stored).identity
    assert _sql("SELECT 1 FROM datasets.spec_alias WHERE posted_spec_id = %s", dataset_id) == []
    # The v1 doors still refuse the version 2 id.
    with pytest.raises(SpecNotExportable, match="v2 data path"):
        resolve_spec_requests(spec_id=dataset_id, deps=rig.deps)


def _rows_search_writes(definition: Mapping[str, object]) -> dict[str, DefinitionRow]:
    """The rows `definitions_first` writes for the Spec Search mints from the version 1 query of
    `definition`."""
    _, canonical = prepare_definition(definition, rules=identity_runtime.enabled_rules())
    query = identity_runtime.legacy_member_document(
        identity_runtime.registry_projection(json.loads(canonical), "2")
    )
    written: dict[str, DefinitionRow] = {}

    class _Recorder:
        async def write(self, rows: Mapping[str, DefinitionRow]) -> None:
            written.update(rows)

        async def confirm(self, dataset_ids: Collection[str]) -> set[str]:
            return set()

    async def events() -> AsyncGenerator[SentenceEvent]:
        source = recompute_identity(query)
        spec_id, _ = mint_identity(identity_runtime.import_search_query(source.identity))
        yield SentenceEvent(variable_index=0, spec_id=spec_id, sentence_plan=[], slots=[])

    async def run() -> None:
        async for _ in definitions_first(events(), _Recorder()):
            pass

    asyncio.run(run())
    return written


def test_the_row_search_writes_for_a_minted_spec_is_built_by_route_8(store, tmp_path, v2_identity):
    """Search mints an identity version 2 Spec from the version 1 query of a public definition,
    and `definitions_first` writes its row. Route 8 on the Spec's id promotes the row and
    builds it."""
    rig = _rig(store, tmp_path)
    v2_identity()
    dataset_id, _ = _promotable()
    rows = _rows_search_writes(_V2_DEFINITION)
    assert rows.keys() == {dataset_id}
    with store.transaction() as tx:
        write_definition_rows(tx, rows)

    created = rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=_JSON)

    assert created.status_code == 201, created.text
    assert created.json()["dataset"]["id"] == dataset_id
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
    ) == [("2",)]


def test_a_definition_the_build_cannot_read_refuses_at_the_estimate(store, tmp_path, v2_identity):
    rig = _rig(store, tmp_path)
    v2_identity()
    definition = dict(_V2_DEFINITION, facets={**_V2_DEFINITION["facets"], "provenance": None})
    dataset_id, _ = prepare_definition(definition, rules=identity_runtime.enabled_rules())
    _store_definition(store, dataset_id, definition)

    refused = rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=_JSON)

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "requested_option_unavailable"
    assert _sql("SELECT count(*) FROM datasets.operation") == [(0,)]


def _asked_in_us_dollars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the checks of the unit asked for read each definition as one that asks for GDP in
    purchasing-power dollars as current US dollars. The rows a build reads stay as they are."""
    unit = FacetBinding(state="request", request=UnitRequest(currency="USD", prices="current"))

    def asked(requests):
        return [
            replace(
                each,
                stat_var="dcid:worldBank/NY_GDP_MKTP_PP_CD",
                facet_bindings={**each.facet_bindings, "unit": unit},
            )
            for each in requests
        ]

    for module, name in ((other_amounts, "refuse_other_amounts"), (build, "other_amounts_caution")):
        checks = getattr(other_amounts, name)
        monkeypatch.setattr(
            module, name, lambda requests, *shape, checks=checks: checks(asked(requests), *shape)
        )


def test_purchasing_power_dollars_asked_for_as_us_dollars_refuse_at_the_estimate(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    _asked_in_us_dollars(monkeypatch)

    refused = rig.post()

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "recipe_not_declared"
    assert "read worldBank/NY_GDP_MKTP_CD for current US dollars" in refused.json()["detail"]
    assert _sql("SELECT count(*) FROM datasets.operation") == [(0,)]


@pytest.mark.parametrize("expired", [False, True], ids=["refreshed", "expired"])
def test_a_dataset_that_has_a_version_keeps_its_figures_and_says_what_unit_they_are_in(
    store, tmp_path, monkeypatch, expired
):
    rig = _rig(store, tmp_path)
    first = rig.post()
    assert first.status_code == 201, first.text
    stored = first.json()["id"]
    _asked_in_us_dollars(monkeypatch)
    if expired:
        _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day'")
    else:
        _sql("UPDATE datasets.v2_dataset SET stale_at = now()")

    again = rig.post(body=json.dumps({"rebuild": stored})) if expired else rig.post()

    assert again.status_code in (200, 201), again.text
    assert again.json()["id"] == stored
    [caution] = [each for each in again.json()["warnings"] if each["code"] == "unit_not_as_stated"]
    assert "purchasing-power dollars at current prices" in caution["detail"]
    assert "read worldBank/NY_GDP_MKTP_CD" in caution["detail"]
    assert not schema_errors("VersionFacts", again.json())


def test_a_dataset_says_which_places_have_no_figure_for_a_newer_year(store, tmp_path, monkeypatch):
    """What is the latest Gini index of France and of 16 more countries, all but France's being of
    2022?"""
    rig = _rig(store, tmp_path)
    places = tuple(f"country/{number}" for number in range(16))
    late = LatestYear(elected=2022, served=2022, newer=("2023", places))
    reads = build.materialise_definition

    def read(**asked):
        found = reads(**asked)
        given = replace(found.result.dependencies, latest_years=(("dcid:Gini", late),))
        return replace(found, result=replace(found.result, dependencies=given))

    monkeypatch.setattr(build, "materialise_definition", read)
    first = _built(rig)
    again = rig.post(body=_rebuild(first["id"])).json()

    [caution] = [each for each in first["warnings"] if each["code"] == "date_coverage_partial"]
    assert "country/4, and 11 more have no figure for 2023" in caution["detail"]
    assert [each["id"] for each in caution["params"]["members"]] == [*places]
    assert caution["params"]["count"] == 16
    assert not schema_errors("VersionFacts", first)
    assert (again["id"], again["warnings"]) == (first["id"], first["warnings"])


def test_a_refresh_with_the_same_rows_names_the_places_that_lack_the_newer_year_today(
    store, tmp_path, monkeypatch
):
    """Two places lack 2023, then one of them reports it, then the other's row has no newer year
    beside it. The rows of 2022 stay the same."""
    rig = _rig(store, tmp_path)
    reads = build.materialise_definition
    lacking: list[tuple[str, ...]] = []

    def read(**asked):
        found = reads(**asked)
        newer = ("2023", lacking[-1]) if lacking[-1] else None
        late = LatestYear(elected=2022, served=2022, newer=newer)
        given = replace(found.result.dependencies, latest_years=(("dcid:Gini", late),))
        return replace(found, result=replace(found.result, dependencies=given))

    monkeypatch.setattr(build, "materialise_definition", read)
    seen = []
    for places in (("country/KEN", "country/UGA"), ("country/UGA",), ()):
        lacking.append(places)
        _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
        answer = rig.post()
        assert answer.is_success, answer.text
        seen.append(answer.json())
        named = [
            tuple(member["id"] for member in each["params"]["members"])
            for each in seen[-1].get("warnings") or []
            if each["code"] == "date_coverage_partial"
        ]
        assert named == ([places] if places else [])
        # A rebuild reads under these, so it names the same places.
        [(periods,)] = _sql("SELECT resolved_periods FROM datasets.v2_version")
        assert tuple((periods["latest_years"][0].get("newer") or {}).get("without", ())) == places
    assert len({facts["id"] for facts in seen}) == 1


def test_each_refresh_leaves_one_warning_of_the_unit_in_todays_words(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    stored = rig.post().json()["id"]
    [(before,)] = _sql("SELECT files FROM datasets.v2_version")
    _asked_in_us_dollars(monkeypatch)
    says = build.other_amounts_caution

    def refreshed() -> list[str]:
        _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
        again = rig.post()
        assert again.is_success and again.json()["id"] == stored, again.text
        warnings = again.json().get("warnings") or []
        assert "unit_conversion_unavailable" not in [each["code"] for each in warnings]
        return [each["detail"] for each in warnings if each["code"] == "unit_not_as_stated"]

    _sql("UPDATE datasets.v2_version SET description = NULL")
    first = refreshed()
    assert len(first) == 1
    assert _sql("SELECT description IS NOT NULL FROM datasets.v2_version") == [(True,)]
    assert refreshed() == first
    # A version from before the code has the warning under another one.
    _sql(
        "UPDATE datasets.v2_version SET facts = replace(facts::text, 'unit_not_as_stated', "
        "'unit_conversion_unavailable')::jsonb"
    )
    assert refreshed() == first
    monkeypatch.setattr(
        build,
        "other_amounts_caution",
        lambda *asked: {**(says(*asked) or {}), "detail": "Reworded."},
    )
    assert refreshed() == ["Reworded."]
    monkeypatch.setattr(build, "other_amounts_caution", lambda *_asked: None)
    assert refreshed() == []
    assert _sql("SELECT files FROM datasets.v2_version") == [(before,)]
    assert _sql("SELECT 1 FROM datasets.operation WHERE state = 'failed'") == []


def test_a_dataset_whose_one_version_is_withdrawn_builds_no_figures_in_a_wrong_unit(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    stored = rig.post().json()["id"]
    _asked_in_us_dollars(monkeypatch)
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'operator', 'takedown')",
        stored,
    )
    _sql("UPDATE datasets.v2_dataset SET stale_at = now()")

    refused = rig.post()

    assert (refused.status_code, refused.json()["code"]) == (422, "recipe_not_declared")
    assert _sql("SELECT id FROM datasets.v2_version") == [(stored,)]


def test_a_stored_version_2_row_is_built_with_identity_version_2_off(
    store, tmp_path, v2_identity, monkeypatch
):
    rig = _rig(store, tmp_path)
    v2_identity()
    dataset_id, definition = _promotable()
    _store_definition(store, dataset_id, definition)
    monkeypatch.delenv("DFO_V2_IDENTITY")
    identity_runtime.opens_new_definitions.cache_clear()

    response = rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=_JSON)

    assert response.status_code == 201, response.text
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
    ) == [("2",)]


def test_a_spec1_definition_row_is_promoted_and_built(store, tmp_path, v2_identity):
    rig = _rig(store, tmp_path)
    v2_identity()
    rules = identity_runtime.enabled_rules()
    _, canonical = prepare_definition(_V2_DEFINITION, rules=rules)
    query = identity_runtime.legacy_member_document(
        identity_runtime.registry_projection(json.loads(canonical), "2")
    )
    source = recompute_identity(query)
    _store_definition(store, source.spec_id, dict(source.identity))

    created = rig.client.post(
        f"/v2/datasets/{source.spec_id}/versions", content="{}", headers=_JSON
    )

    assert created.status_code == 201, created.text
    assert created.json()["dataset"]["id"] == source.spec_id
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", source.spec_id
    ) == [("spec1",)]


def _raise(exc: Exception):
    def raising(*_args, **_kwargs):
        raise exc

    return raising


@pytest.mark.parametrize(
    ("target", "exc", "code"),
    [
        (
            (builds, "store_v2_definition"),
            IdentityQuarantined(subject_id="spec", id_kind="spec"),
            "identity_quarantined",
        ),
        (
            (builds, "store_v2_definition"),
            IdentityCollision(subject_id="spec"),
            "identity_quarantined",
        ),
        (
            (builds, "store_v2_definition"),
            SpecRegistryStoreError("store down", transient=True),
            "service_unavailable",
        ),
        (
            (definition_rows, "read_definition_row"),
            PoolTimeoutError("no connection free"),
            "service_unavailable",
        ),
        (
            (builds, "store_v2_definition"),
            InputMissing(name="a", input_id="spec_" + "0" * 32),
            "dataset_unknown",
        ),
        (
            (builds, "store_v2_definition"),
            InputMissing(name="a", input_id="cv_" + "0" * 32, member="version"),
            "version_unknown",
        ),
        (
            # A fixed input withdrawn after the checks, read under the store's lock on it.
            (builds, "store_v2_definition"),
            InputWithdrawn(
                name="a",
                input_id="cv_" + "0" * 32,
                withdrawal=v2.Withdrawal(
                    version_id="cv_" + "0" * 32,
                    withdrawn_by="ops",
                    reason="licence",
                    withdrawn_at=datetime.now(UTC),
                    replaced_by=None,
                ),
            ),
            "version_withdrawn",
        ),
    ],
    ids=[
        "quarantined",
        "collision",
        "registry-store",
        "pool-timeout",
        "input-missing",
        "input-version-missing",
        "input-withdrawn",
    ],
)
def test_a_promotion_the_registry_refuses_answers_its_problem(
    store, tmp_path, v2_identity, monkeypatch, target, exc, code
):
    rig = _rig(store, tmp_path)
    v2_identity()
    dataset_id, definition = _promotable()
    _store_definition(store, dataset_id, definition)
    monkeypatch.setattr(*target, _raise(exc))

    response = rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=_JSON)

    rule = code_rules()[code]
    assert (response.status_code, response.json()["code"]) == (rule.status, code), response.text
    if code == "service_unavailable":
        # The registry's refusal and the pool's timeout ask for one wait.
        assert response.headers["retry-after"] == str(DEFAULT_RETRY_AFTER_SECONDS)


def test_two_concurrent_promotions_register_once_and_join_one_job(store, tmp_path, v2_identity):
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    v2_identity()
    dataset_id, definition = _promotable()
    _store_definition(store, dataset_id, definition)
    barrier = threading.Barrier(2)
    answers: list[dict] = []

    def request() -> None:
        barrier.wait()
        answers.append(
            rig.client.post(
                f"/v2/datasets/{dataset_id}/versions",
                content="{}",
                headers={**_NO_WAIT, **_SIGNED_IN},
            ).json()
        )

    threads = [
        threading.Thread(target=contextvars.copy_context().run, args=(request,)) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert {answer.get("id") for answer in answers} == {answers[0]["id"]}, answers
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE spec_id = %s", dataset_id) == [
        (1,)
    ]
    assert _sql("SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id) == [
        (1,)
    ]
    assert _sql("SELECT count(*) FROM datasets.operation") == [(1,)]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v2/datasets/spec_nonsense/versions"),
        ("GET", "/v2/datasets/spec_nonsense/versions"),
        ("GET", f"/v2/datasets/spec_nonsense/versions/cv_{'0' * 32}"),
        ("GET", f"/v2/datasets/spec_nonsense/versions/cv_{'0' * 32}/data"),
    ],
)
def test_a_malformed_dataset_id_is_not_found(store, tmp_path, method, path):
    rig = _rig(store, tmp_path)
    response = rig.client.request(method, path, content="{}", headers=_JSON)
    assert response.status_code == 404
    problem = response.json()
    assert (problem["code"], problem["action"]) == ("not_found", "stop")
    assert "next" not in problem


def test_a_worker_build_answers_202_and_the_job_read_waits_for_its_success(store, tmp_path, caplog):
    caplog.set_level("INFO", logger=delivery.logger.name)
    rig = _rig(store, tmp_path, sync_budget_rows=1)

    accepted = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})
    at_once = rig.client.get(accepted.headers["location"], headers={"Prefer": "wait=0"})

    assert accepted.status_code == 202, accepted.text
    # `wait=0` asks for no wait: route 8 says it applied it, route 12 says nothing.
    assert accepted.headers["preference-applied"] == "wait=0"
    assert "preference-applied" not in at_once.headers
    job = accepted.json()
    assert job["status"] == "queued"
    assert accepted.headers["location"] == f"/v2/jobs/{job['id']}"
    assert int(accepted.headers["retry-after"]) > 0
    assert rig.tasks.enqueued == [(job["id"], 0)]

    # The worker thread runs under the test's bound release, as the worker binds one.
    worker = threading.Thread(
        target=contextvars.copy_context().run, args=(rig.run_worker, job["id"])
    )
    worker.start()
    read = rig.client.get(f"/v2/jobs/{job['id']}", headers={"Prefer": "wait=20"})
    worker.join()

    assert read.status_code == 200
    body = read.json()
    assert body["status"] == "succeeded", body
    cv = body["result"]["version"]
    assert body["result"]["href"] == f"/v2/datasets/{rig.dataset}/versions/{cv}"
    assert read.headers["preference-applied"] == "wait=20"
    # The version request had no version to tell of, so the read that names it writes the line.
    assert _requested(caplog) == [(cv, 0, True)]
    assert rig.client.get(body["result"]["href"]).status_code == 200


def test_a_job_whose_definition_the_build_cannot_read_fails_with_its_422_and_a_log_line(
    store, tmp_path, monkeypatch, caplog
):
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    job = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json()
    monkeypatch.setattr(
        v2_jobs, "resolve_build_requests", _raise(DefinitionNotBuildable("Not buildable."))
    )

    with caplog.at_level("WARNING", logger=v2_jobs.__name__):
        final = rig.run_worker(job["id"])

    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (
        422,
        "requested_option_unavailable",
    )
    assert any(
        record.name == v2_jobs.__name__ and job["id"] in record.getMessage()
        for record in caplog.records
    )


def test_a_full_instance_answers_both_waits_at_once(store, tmp_path):
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    rig.runtime.waits.instance_limit = 0

    accepted = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=20"})
    read = rig.client.get(accepted.headers["location"], headers={"Prefer": "wait=20"})

    assert accepted.status_code == 202, accepted.text
    assert read.json()["status"] == "queued"
    assert "preference-applied" not in accepted.headers
    assert "preference-applied" not in read.headers


@dataclass
class _SlowEnqueue:
    """A Cloud Tasks create that takes `seconds`, or times out at the timeout it is given."""

    seconds: float
    timeouts: list[float]
    running: int = 0


def _slow_enqueue(
    monkeypatch: pytest.MonkeyPatch, tasks: FakeTaskClient, seconds: float
) -> _SlowEnqueue:
    slow = _SlowEnqueue(seconds=seconds, timeouts=[])
    enqueue = tasks.enqueue

    def slowed(**kwargs):
        timeout = kwargs.get("timeout", seconds)
        slow.timeouts.append(timeout)
        slow.running += 1
        try:
            time.sleep(min(seconds, timeout))
            if timeout < seconds:
                raise TimeoutError("the task create timed out")
            return enqueue(**kwargs)
        finally:
            slow.running -= 1

    monkeypatch.setattr(tasks, "enqueue", slowed)
    return slow


def test_a_job_read_whose_recovery_outlasts_the_wait_answers_after_it_with_no_wait_claimed(
    store, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """The job's task create was lost, so the read recovers it, and the create takes 1.3 s:
    the recovery runs once under the full Cloud Tasks budget and has ended when the route
    answers, which, past the wait, claims none."""
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    job = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json()
    _sql(
        "UPDATE datasets.operation SET dispatched_at = NULL, "
        "updated_at = now() - interval '1 hour' WHERE id = %s",
        job["id"],
    )
    slow = _slow_enqueue(monkeypatch, rig.tasks, 1.3)

    # One event loop for the request, as a served instance has.
    with rig.client:
        read = rig.client.get(f"/v2/jobs/{job['id']}", headers={"Prefer": "wait=1"})
        running = slow.running
        enqueued = list(rig.tasks.enqueued)

    assert read.status_code == 200, read.text
    assert read.json()["status"] == "queued"
    assert "preference-applied" not in read.headers
    assert running == 0
    # One create, given what is left of the recovery's Cloud Tasks budget, well past the wait.
    [timeout] = slow.timeouts
    assert ENQUEUE_TIMEOUT_SECONDS - 1 < timeout <= ENQUEUE_TIMEOUT_SECONDS
    # The route 8 dispatch, then the recovery's create of the same submission.
    assert enqueued == [(job["id"], 0), (job["id"], 0)]


def test_a_build_request_whose_dispatch_outlasts_the_wait_answers_once_dispatched(
    store, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """The dispatch finishes before the route answers, and having ended past the wait's
    deadline, the answer claims no wait."""
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    slow = _slow_enqueue(monkeypatch, rig.tasks, 1.3)

    with rig.client:
        accepted = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=1"})
        running = slow.running
        enqueued = list(rig.tasks.enqueued)

    assert accepted.status_code == 202, accepted.text
    job = accepted.json()
    assert job["status"] == "queued"
    assert "preference-applied" not in accepted.headers
    assert running == 0
    assert enqueued == [(job["id"], 0)]


def test_two_concurrent_requests_join_one_job(store, tmp_path):
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    answers: list[dict] = []

    def request() -> None:
        answers.append(rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json())

    # Each thread carries the test's bound release, as a request carries its scope's.
    threads = [
        threading.Thread(target=contextvars.copy_context().run, args=(request,)) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert {answer["id"] for answer in answers} == {answers[0]["id"]}
    assert _sql("SELECT count(*) FROM datasets.operation") == [(1,)]


def test_the_ceiling_refuses_every_caller_before_the_anonymous_cap(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    _estimate(monkeypatch, rows=2_000_001)
    for headers in ({}, _FIRST_PARTY):
        response = rig.post(headers=headers)
        assert (response.status_code, response.json()["code"]) == (422, "too_many_rows")

    _estimate(monkeypatch, rows=300_001)
    anonymous = rig.post()
    assert (anonymous.status_code, anonymous.json()["code"]) == (401, "unauthenticated")
    assert anonymous.json()["next"] == [
        {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
    ]
    assert (anonymous.json()["cause"], anonymous.json()["params"]) == (
        "build_over_anonymous_cap",
        {"rows_estimated": 300_001, "cap": 300_000},
    )
    assert _sql("SELECT count(*) FROM datasets.operation") == [(0,)]


def test_anonymous_background_is_unauthenticated_and_signed_in_background_answers_202(
    store, tmp_path
):
    rig = _rig(store, tmp_path)

    anonymous = rig.post(body=_BACKGROUND)
    signed_in = rig.post(body=_BACKGROUND, headers=_SIGNED_IN)

    assert (anonymous.status_code, anonymous.json()["code"]) == (401, "unauthenticated")
    assert signed_in.status_code == 202
    assert signed_in.json()["status"] == "queued"
    assert "preference-applied" not in signed_in.headers
    assert rig.tasks.queues == ["background"]


def test_a_foreground_request_joining_a_queued_background_build_moves_it_to_the_default_queue(
    store, tmp_path
):
    """The joined build stays queued for the worker, inline budget or not."""
    rig = _rig(store, tmp_path)
    background = rig.post(body=_BACKGROUND, headers=_SIGNED_IN)

    joined = rig.post(headers={**_FIRST_PARTY, "Prefer": "wait=0"})

    assert joined.status_code == 202, joined.text
    assert (joined.json()["id"], joined.json()["status"]) == (background.json()["id"], "queued")
    assert rig.tasks.queues == ["background", "default"]
    assert [count for _id, count in rig.tasks.enqueued] == [0, 1]


def test_the_eleventh_anonymous_build_in_a_minute_is_rate_limited_and_a_signed_in_one_passes(
    store, tmp_path
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    # Stored versions and refusals take no build token.
    assert [rig.post().status_code for _ in range(10)] == [200] * 10
    assert rig.post(body=_rebuild("cv_" + "0" * 32)).status_code == 404
    rebuilds = [rig.post(body=_rebuild(cv)) for _ in range(9)]
    assert {response.status_code for response in rebuilds} == {201}

    refused = rig.post(body=_rebuild(cv))
    served = rig.post()

    assert refused.status_code == 429
    problem = refused.json()
    assert (problem["code"], problem["action"]) == ("rate_limited", "retry")
    assert refused.headers["retry-after"] == str(problem["retry_after"]) == "6"
    counts = [
        tuple(response.headers[f"x-ratelimit-{name}"] for name in ("limit", "remaining", "reset"))
        for response in (rebuilds[-1], refused, served)
    ]
    assert counts == [("60", "39", "21"), ("10", "0", "60"), ("60", "37", "23")]
    assert served.status_code == 200
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(10,)]
    assert _counted("build") == [10]
    assert _counted("read-heavy") == []
    assert rig.post(body=_rebuild(cv), headers=_SIGNED_IN).status_code == 201


def _counted(metered_class: str) -> list[int]:
    """Each caller key's daily count of `metered_class`, the least first."""
    rows = _sql(
        "SELECT count FROM datasets.daily_count WHERE class = %s ORDER BY count", metered_class
    )
    return [count for (count,) in rows]


def test_the_daily_build_count_adds_the_builds_a_request_starts_and_nothing_else(store, tmp_path):
    rig = _rig(store, tmp_path)
    unbuilt = replace(rig, dataset=register_definition(rig.deps, window={"kind": "latest"}))

    built = rig.post()
    assert (built.status_code, _counted("build")) == (201, [1])
    assert rig.post().status_code == 200
    assert unbuilt.post(headers={"Prefer": "wait=0"}).status_code == 401
    assert _counted("build") == [1]
    assert rig.post(body=_rebuild(built.json()["id"])).status_code in (200, 201)
    assert _counted("build") == [2]


def test_a_caller_at_the_daily_build_limit_reads_and_joins_and_starts_nothing(store, tmp_path):
    rig = _rig(store, tmp_path)
    unbuilt = replace(rig, dataset=register_definition(rig.deps, window={"kind": "latest"}))
    cv = rig.post().json()["id"]
    limit = daily_limit(Tier.ANONYMOUS, BUILD_CLASS)
    _sql("UPDATE datasets.daily_count SET count = %s WHERE class = 'build'", limit)

    served, refused = rig.post(), unbuilt.post()

    assert (served.status_code, served.json()["id"]) == (200, cv)
    assert served.headers["x-ratelimit-limit"] == "60"
    assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
    assert refused.headers["x-ratelimit-limit"] == str(limit)
    assert refused.headers["x-ratelimit-remaining"] == "0"
    assert refused.headers["retry-after"] == refused.headers["x-ratelimit-reset"]
    started = "SELECT count(*) FROM datasets.operation WHERE dataset = %s"
    assert _sql(started, unbuilt.dataset) == [(0,)]
    assert rig.runtime.slots.busy == 0

    queued = unbuilt.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})
    # A slot is free, so this request would build inline were there no job to join.
    joined = unbuilt.post(headers={"Prefer": "wait=1"})
    assert (joined.status_code, joined.json()["id"]) == (202, queued.json()["id"])
    assert _counted("build") == [1, limit]


def test_a_request_that_joins_a_job_inserted_since_its_look_gives_its_build_back(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    monkeypatch.setattr(LiveJobStore, "join_live", lambda self, **kwargs: None)
    first, second = (rig.post(body=_BACKGROUND, headers=_SIGNED_IN) for _ in range(2))
    assert first.json()["id"] == second.json()["id"]
    assert _counted("build") == [1]


def test_an_anonymous_build_meets_the_kept_slot_and_queues_and_a_signed_in_one_takes_it(
    store, tmp_path
):
    rig = _rig(store, tmp_path, slots=2)
    assert rig.runtime.slots.try_acquire(Tier.SIGNED_IN)

    anonymous = rig.post(headers={"Prefer": "wait=1"})

    assert (anonymous.status_code, anonymous.json()["status"]) == (202, "queued"), anonymous.text
    assert rig.tasks.queues == ["background"]
    other = replace(rig, dataset=register_definition(rig.deps, window={"kind": "latest"}))
    assert other.post(headers=_FIRST_PARTY).status_code == 201


def test_an_anonymous_request_with_no_slot_joins_the_inline_build_in_flight(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path, slots=1)
    started, joined, release = threading.Event(), threading.Event(), threading.Event()
    build_and_publish = v2_jobs.build_and_publish
    join_live = LiveJobStore.join_live

    def held(**kwargs):
        started.set()
        assert release.wait(30)
        return build_and_publish(**kwargs)

    def joining(self, **kwargs):
        found = join_live(self, **kwargs)
        joined.set()
        return found

    monkeypatch.setattr(v2_jobs, "build_and_publish", held)
    monkeypatch.setattr(LiveJobStore, "join_live", joining)
    answers: dict[str, httpx.Response] = {}

    def post(name: str, headers: dict[str, str]) -> None:
        answers[name] = rig.post(headers=headers)

    # Each thread carries the test's bound release, as a request carries its scope's.
    first = threading.Thread(
        target=contextvars.copy_context().run, args=(post, "first", _SIGNED_IN)
    )
    anonymous = threading.Thread(target=contextvars.copy_context().run, args=(post, "joined", {}))
    try:
        first.start()
        assert started.wait(30)
        anonymous.start()
        assert joined.wait(30)
    finally:
        release.set()
        first.join()
        anonymous.join()

    assert answers["first"].status_code == 201, answers["first"].text
    assert answers["joined"].status_code == 201, answers["joined"].text
    assert answers["joined"].json()["id"] == answers["first"].json()["id"]
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(1,)]


def test_an_anonymous_build_past_the_sync_budget_that_does_not_wait_joins_or_is_refused(
    store, tmp_path
):
    rig = _rig(store, tmp_path, sync_budget_rows=1)

    refused = rig.post(headers={"Prefer": "wait=0"})

    assert refused.status_code == 401, refused.text
    assert refused.json()["code"] == "unauthenticated"
    assert _sql("SELECT count(*) FROM datasets.operation") == [(0,)]
    assert rig.tasks.enqueued == []
    queued = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})
    joined = rig.post(headers={"Prefer": "wait=0"})
    assert (queued.status_code, joined.status_code) == (202, 202), joined.text
    assert joined.json()["id"] == queued.json()["id"]
    assert _sql("SELECT count(*) FROM datasets.operation") == [(1,)]


@pytest.mark.parametrize(
    ("headers", "queue", "options"),
    [
        pytest.param({}, "background", {"tier": "anonymous"}, id="guest"),
        pytest.param(_SIGNED_IN, "default", {}, id="signed-in"),
    ],
)
def test_a_waiting_build_past_the_sync_budget_goes_to_the_worker_and_is_joined_when_asked_again(
    store, tmp_path, monkeypatch, caplog, headers, queue, options
):
    """300,000 rows and 150 source requests are the most a guest may build. The read of the job
    writes the delivery line of the version it built, whichever queue it ran on."""
    caplog.set_level("INFO", logger=delivery.logger.name)
    rig = _rig(store, tmp_path)
    _estimate(monkeypatch, rows=300_000, requests=150)
    waiting = {**headers, "Prefer": "wait=1"}

    queued, again = rig.post(headers=waiting), rig.post(headers=waiting)

    assert (queued.status_code, queued.json()["status"]) == (202, "queued"), queued.text
    assert (again.status_code, again.json()["id"]) == (202, queued.json()["id"])
    assert rig.tasks.queues == [queue]
    assert _sql("SELECT options FROM datasets.operation WHERE kind = 'build'") == [(options,)]
    built = rig.run_worker(queued.json()["id"]).result_version
    assert _requested(caplog) == []
    assert rig.client.get(f"/v2/jobs/{queued.json()['id']}").json()["status"] == "succeeded"
    assert _requested(caplog) == [(built, 0, True)]


def _copies_of_the_queued_build(rig: _Rig, count: int) -> None:
    """Replace the one queued build with `count` of other datasets, alike in every other way."""
    _sql(
        "INSERT INTO datasets.operation SELECT (jsonb_populate_record(o, jsonb_build_object("
        "'id', o.id || n, 'dataset', o.dataset || n))).* "
        "FROM datasets.operation AS o, generate_series(1, %s) AS n WHERE state = 'pending'",
        count,
    )
    _sql("DELETE FROM datasets.operation WHERE dataset = %s AND state = 'pending'", rig.dataset)


_GUEST_WAITS = {"Prefer": "wait=1"}


@pytest.mark.parametrize("first", ["token", "address"])
@pytest.mark.parametrize("second", ["token", "address"])
def test_a_fifth_queued_build_from_one_address_is_refused_whoever_asked_for_the_others(
    store, tmp_path, monkeypatch, first, second
):
    """A guest token counts by its own subject and by the address it comes from."""
    signed = install_signer(tmp_path, monkeypatch)
    rig = _rig(store, tmp_path)
    _estimate(monkeypatch, rows=300_000, requests=150)

    def guest(kind: str, letter: str) -> dict[str, str]:
        if kind == "address":
            return _GUEST_WAITS
        return _GUEST_WAITS | signed(
            tier="guest", sub="guest_" + letter * 26, scope="components", adr=ADDRESS
        )

    assert rig.post(headers=guest(first, "a")).status_code == 202
    _copies_of_the_queued_build(rig, 4)

    refused = rig.post(headers=guest(second, "b"))

    assert (refused.status_code, refused.json()["code"]) == (429, "rate_limited"), refused.text
    assert refused.json()["detail"] == GUEST_QUEUE_FULL["detail"]
    assert _sql("SELECT count(*) FROM datasets.operation") == [(4,)]


def _guests_at_their_share(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two builds of two other guests, in a backlog of four."""
    monkeypatch.setattr(rig.runtime.job_store, "_backlog_max", 4)
    with monkeypatch.context() as patched:
        _estimate(patched, rows=300_000, requests=150)
        assert rig.post(headers=_GUEST_WAITS).status_code == 202
    _copies_of_the_queued_build(rig, 2)
    _sql("UPDATE datasets.operation SET caller = 'ip:' || id WHERE state = 'pending'")


def test_guests_at_their_share_of_the_backlog_leave_places_for_a_signed_in_build(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    _guests_at_their_share(rig, monkeypatch)
    _estimate(monkeypatch, rows=300_000, requests=150)

    refused = rig.post(headers=_GUEST_WAITS)
    signed_in = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})

    assert (refused.status_code, refused.json()["code"]) == (503, "capacity_exhausted")
    assert refused.headers["retry-after"] == "60"
    assert refused.json()["detail"] == GUEST_BACKLOG_FULL["detail"]
    assert signed_in.status_code == 202, signed_in.text
    # The guest's refused build is given back: one build each.
    assert _counted("build") == [1, 1]


def test_guests_at_their_share_of_the_backlog_leave_a_place_for_a_repair(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL WHERE dataset_id = %s", rig.dataset)
    _guests_at_their_share(rig, monkeypatch)
    _sql(
        "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s", cv, rig.dataset
    )
    _shorten(rig.dataset)

    served = rig.post()

    assert (served.status_code, served.json()["id"]) == (200, cv), served.text
    assert _sql(
        "SELECT caller FROM datasets.operation WHERE state = 'pending' AND dataset = %s",
        rig.dataset,
    ) == [(None,)]


def test_an_anonymous_join_with_every_slot_busy_moves_a_queued_background_build_forward(
    store, tmp_path
):
    rig = _rig(store, tmp_path, slots=2)
    assert rig.runtime.slots.try_acquire(Tier.SIGNED_IN)
    background = rig.post(body=_BACKGROUND, headers=_SIGNED_IN)

    joined = rig.post(headers={"Prefer": "wait=0"})

    assert joined.status_code == 202, joined.text
    assert (joined.json()["id"], joined.json()["status"]) == (background.json()["id"], "queued")
    assert rig.tasks.queues == ["background", "default"]
    assert [count for _id, count in rig.tasks.enqueued] == [0, 1]
    [(priority,)] = _sql("SELECT priority FROM datasets.operation WHERE kind = 'build'")
    assert priority == "foreground"


@pytest.mark.parametrize("sync_budget_rows", [100_000, 1], ids=["inline", "queued"])
def test_a_party_totals_cut_over_the_class_cap_is_refused_before_any_job(
    store, tmp_path, monkeypatch, sync_budget_rows
):
    """An inline build is priced against this process's ledger, a queued one against the
    worker's one-holder ledger the settings size."""
    from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass, CapacityOverCeiling

    rig = _rig(store, tmp_path, sync_budget_rows=sync_budget_rows)
    api_ledger = ByteLedger.single(1)
    monkeypatch.setattr(rig.deps, "materialise_ledger", api_ledger)
    caps: list[int] = []

    def over_cap(stored, *, rows, deps, ledger):
        caps.append(ledger.cap(CallerClass.outside))
        detail = "leaving party totals out holds too many bytes"
        raise CapacityOverCeiling(detail, detail=detail, ceiling_kind="bytes", count=2, cap=1)

    monkeypatch.setattr(builds, "build_charge", over_cap)

    refused = rig.post(headers=_SIGNED_IN)

    assert (refused.status_code, refused.json()["code"]) == (422, "too_many_rows"), refused.text
    worker_cap = rig.runtime.settings.single_holder_bytes
    assert caps == [1 if sync_budget_rows > 1 else worker_cap]
    assert _sql("SELECT count(*) FROM datasets.operation") == [(0,)]


def test_the_id_check_of_a_version_request_runs_off_the_event_loop(store, tmp_path, monkeypatch):
    import asyncio

    from dfo_apis.v2.problems import ProblemError

    rig = _rig(store, tmp_path)
    loops: list[bool] = []

    def check(runtime, dataset_id, *, version_id=None):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            loops.append(False)
        else:
            loops.append(True)
        raise ProblemError("not_found", detail="No dataset.")

    monkeypatch.setattr(datasets_routes, "_check_dataset_id", check)

    response = rig.client.post(
        "/v2/datasets/ops_" + "0" * 32 + "/versions", content="{}", headers=_JSON
    )

    assert response.status_code == 404
    assert loops == [False]


def test_following_next_of_an_expired_version_under_a_moved_dataset_rebuilds_it(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 second' WHERE id = %s", cv
    )
    moved_to = "spec_" + "7" * 32
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=rig.dataset, new_id=moved_to, kind="spec_v1", support="single")
        )
    expired = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}")
    assert expired.status_code == 410, expired.text
    (follow,) = expired.json()["next"]

    rebuilt = rig.client.post(follow["href"], content=json.dumps(follow["body"]), headers=_JSON)
    after_move = rig.client.post(
        f"/v2/datasets/{moved_to}/versions", content=_rebuild(cv), headers=_JSON
    )

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == cv
    assert after_move.status_code == 201, after_move.text
    assert after_move.json()["id"] == cv
    assert _sql("SELECT DISTINCT dataset FROM datasets.operation WHERE kind = 'build'") == [
        (rig.dataset,)
    ]


def test_a_caller_at_the_queue_cap_joins_a_live_job_and_is_refused_a_new_one(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    monkeypatch.setattr(builds, "within_sync_budget", lambda *a, **k: False)
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", rig.dataset)
    headers = {**_SIGNED_IN, "Prefer": "wait=0"}
    first = rig.post(headers=headers)
    assert first.status_code == 202, first.text
    for n in range(3):
        _sql(
            "INSERT INTO datasets.operation (id, kind, dataset, fingerprint, request_identity, "
            "options, coverage_stamp, state, estimate_rows, estimate_requests, rows_written, "
            "attempt_count, priority, caller, created_at, updated_at) VALUES (%s, 'build', %s, "
            "%s, %s, '{}', '', 'pending', 1, 1, 0, 0, 'foreground', %s, now(), now())",
            f"job_{n:026d}",
            f"spec_{n:032d}",
            "f",
            '{"mode": "latest", "build_rule": "r"}',
            _SIGNED_IN["x-dfo-caller"],
        )
    assert rig.runtime.job_store.queued_jobs(_SIGNED_IN["x-dfo-caller"]) == 4

    joined = rig.post(headers=headers)
    refused = rig.post(body=_rebuild(cv), headers=headers)

    assert joined.status_code == 202, joined.text
    assert joined.json()["id"] == first.json()["id"]
    assert refused.status_code == 429
    assert (refused.json()["code"], refused.json()["action"]) == ("rate_limited", "retry")
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(5,)]


def test_a_head_read_past_its_sources_window_builds_again(store, tmp_path):
    rig = _rig(store, tmp_path)
    _built(rig)
    # The rig's one source is known by its refresh date, fresh for a day after the head's read.
    _sql(
        "UPDATE datasets.v2_dataset SET head_read_at = now() - interval '8 days', "
        "head_sources_read_at = now() - interval '8 days' WHERE dataset_id = %s",
        rig.dataset,
    )

    assert rig.post().is_success
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(2,)]
    assert _sql(
        "SELECT head_read_at > now() - interval '1 hour' FROM datasets.v2_dataset "
        "WHERE dataset_id = %s",
        rig.dataset,
    ) == [(True,)]


def _shorten(dataset: str) -> None:
    """Mark the head as built 20 minutes ago while the full list of places could not be read."""
    _sql(
        "UPDATE datasets.v2_dataset SET head_read_at = t.at, head_sources_read_at = t.at, "
        "head_activation_read_at = t.at, head_scope_unsettled_read_at = t.at "
        "FROM (SELECT now() - interval '20 minutes' AS at) AS t WHERE dataset_id = %s",
        dataset,
    )


def _refuse(exc: Exception) -> Callable[..., None]:
    def refuse(*_args, **_kwargs) -> None:
        raise exc

    return refuse


@pytest.mark.parametrize(
    ("headers", "body", "broken", "queued"),
    [
        pytest.param({}, "{}", None, 1, id="anonymous"),
        pytest.param({"Prefer": "wait=0"}, "{}", None, 1, id="anonymous-no-wait"),
        pytest.param({}, _BACKGROUND, None, 1, id="anonymous-background"),
        pytest.param(_SIGNED_IN, "{}", CallerQueueFull(limit=4, queued=4), 0, id="caller-limit"),
        pytest.param(_SIGNED_IN, "{}", OperationBacklogFull(in_flight=1, limit=1), 0, id="full"),
        pytest.param(
            _SIGNED_IN, "{}", DatasetsStoreUnavailable("the store is down"), 0, id="store-down"
        ),
    ],
)
def test_a_short_head_is_served_at_once_whatever_its_repair_meets(
    store, tmp_path, monkeypatch, headers, body, broken, queued
):
    """The repair is one background job under no caller, which the requests after it join, and
    neither the estimate nor the synchronous budget is read for it."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _shorten(rig.dataset)
    monkeypatch.setattr(builds, "within_sync_budget", lambda *_a, **_k: False)
    monkeypatch.setattr(builds, "tree_estimate", _refuse(GraphReadError("the graph is down")))
    if broken is not None:
        monkeypatch.setattr(LiveJobStore, "create_or_join", _refuse(broken))

    responses = [rig.post(headers=headers, body=body) for _ in range(2)]

    assert [(r.status_code, r.json()["id"]) for r in responses] == [(200, cv)] * 2
    assert (
        _sql(
            "SELECT priority, caller FROM datasets.operation WHERE kind = 'build' AND state = 'pending'"
        )
        == [("background", None)] * queued
    )
    assert rig.tasks.queues == ["background"] * queued


_DOWN = GraphReadError("the graph is down")


@pytest.mark.parametrize(
    ("stale", "failure", "kept"),
    [
        pytest.param("window", _DOWN, True, id="window"),
        pytest.param("window", RuntimeError("a fault of the build"), False, id="own-fault"),
        pytest.param("marked", _DOWN, False, id="marked"),
        pytest.param("expired", _DOWN, False, id="expired"),
    ],
)
@pytest.mark.parametrize("fails", ["estimate", "build"])
def test_a_source_that_is_down_leaves_the_stored_figures_with_a_warning(
    store, tmp_path, monkeypatch, stale, failure, kept, fails
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "UPDATE datasets.v2_dataset SET head_read_at = t.at, head_sources_read_at = t.at, "
        "head_activation_read_at = t.at FROM (SELECT timestamptz '2026-01-02 12:00Z' AS at) AS t"
    )
    if stale == "marked":
        _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    if stale == "expired":
        _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute'")
    warned = [("not_refreshed", "Not updated with newer data since 2026-01-02.")]

    def warnings(response) -> list[tuple[str, str]]:
        return [
            (each["code"], each["detail"])
            for each in response.json().get("warnings", ())
            if each["code"] == "not_refreshed"
        ]

    with monkeypatch.context() as down:
        if fails == "estimate":
            down.setattr(builds, "tree_estimate", _refuse(failure))
        else:
            down.setattr(v2_jobs, "build_and_publish", _refuse(failure))
        if not kept and fails == "estimate" and isinstance(failure, RuntimeError):
            with pytest.raises(RuntimeError):
                rig.post()
            return
        first = rig.post()
        if not kept:
            assert first.status_code >= 500
            return
        again = rig.post()

    assert [(r.is_success, r.json()["id"], warnings(r)) for r in (first, again)] == [
        (True, cv, warned)
    ] * 2
    assert not schema_errors("VersionFacts", first.json())
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [
        (1 if fails == "estimate" else 2,)
    ]

    _sql("UPDATE datasets.v2_dataset SET head_kept_at = now() - interval '16 minutes'")
    refreshed = rig.post()
    assert (refreshed.status_code, warnings(refreshed)) == (201, [])


def _block(dataset_id: str) -> None:
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        dataset_id,
        "cv_" + "8" * 32,
    )


def test_a_blocked_short_head_is_served_with_no_repair_until_the_block_is_lifted(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _shorten(rig.dataset)
    _block(rig.dataset)

    blocked = rig.post()
    queued = len(rig.tasks.enqueued)
    _sql(
        "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', lift_reason = 'x'"
    )
    lifted = rig.post()

    assert [(r.status_code, r.json()["id"]) for r in (blocked, lifted)] == [(200, cv)] * 2
    assert (queued, len(rig.tasks.enqueued)) == (0, 1)


def test_a_repair_moves_the_short_head_and_a_failed_one_waits_with_its_staleness_told(
    store, tmp_path, monkeypatch
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _shorten(rig.dataset)
    build = v2_jobs.build_and_publish

    def repair() -> Job:
        assert rig.post().status_code == 200
        return rig.run_worker(rig.tasks.enqueued[-1][0])

    monkeypatch.setattr(v2_jobs, "build_and_publish", _refuse(RuntimeError("the build failed")))
    failed = repair()
    served = rig.post()
    told = rig.client.get(f"/v2/datasets/{rig.dataset}").json()["latest_version"]["stale"]

    assert (failed.status, failed.result_version) == ("succeeded", cv)
    assert (served.status_code, told, len(rig.tasks.enqueued)) == (200, True, 1)

    _sql("UPDATE datasets.v2_dataset SET head_kept_at = now() - interval '16 minutes'")
    monkeypatch.setattr(v2_jobs, "build_and_publish", build)
    assert repair().status == "succeeded"
    assert _sql(
        "SELECT coalesce(head_scope_unsettled_read_at = head_read_at, false) "
        "FROM datasets.v2_dataset"
    ) == [(False,)]
    assert rig.client.get(f"/v2/datasets/{rig.dataset}").json()["latest_version"]["stale"] is False


@pytest.mark.parametrize(
    "reason", ["test", "lineage:cv_" + "3" * 32], ids=["own-withdrawal", "inherited"]
)
def test_a_withdrawn_version_with_no_block_builds_once_a_window(
    store, tmp_path, monkeypatch, reason
):
    """No release, source revision or age asks for the build. One that finds the withdrawn rows
    and one that fails each start a window of 410s, and corrected rows are served."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'test', %s)",
        cv,
        reason,
    )

    def window_passes() -> None:
        _sql(
            "UPDATE datasets.v2_dataset SET head_read_at = t.at, head_sources_read_at = t.at, "
            "head_activation_read_at = t.at, head_kept_at = t.at "
            "FROM (SELECT now() - interval '16 minutes' AS at) AS t WHERE dataset_id = %s",
            rig.dataset,
        )

    def ask() -> tuple[int, str, int]:
        """The answer's status and code, and the builds started so far."""
        answer = rig.post()
        ((builds_so_far,),) = _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'")
        return answer.status_code, answer.json().get("code", ""), builds_so_far

    fresh = ask()
    window_passes()
    refused = [ask(), ask()]
    window_passes()
    with monkeypatch.context() as broken:
        broken.setattr(v2_jobs, "build_and_publish", _refuse(RuntimeError("the source is down")))
        failed = [ask(), ask()]
    waiting = ask()
    window_passes()
    _sql("DELETE FROM datasets.withdrawal")
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, expires_at) SELECT %s, dataset_id, built_at, read_at, "
        "release, release_read_at, facts, files, expires_at FROM datasets.v2_version WHERE id = %s",
        (earlier := "cv_" + "e" * 32),
        cv,
    )
    _sql("UPDATE datasets.v2_dataset SET latest_version = %s", earlier)
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'test', 'test')",
        earlier,
    )
    corrected = rig.post()

    assert fresh == (410, "version_withdrawn", 1)
    assert refused == [(410, "version_withdrawn", 2)] * 2
    assert failed[0][0] >= 500
    assert failed[0][2] == 3
    assert failed[1] == waiting == (410, "version_withdrawn", 3)
    assert (corrected.status_code, corrected.json()["id"]) == (201, cv)


def test_a_short_head_that_expired_builds_as_any_other(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _shorten(rig.dataset)
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute'")

    built = rig.post()

    assert (built.status_code, built.json()["id"]) == (201, cv)


def test_a_release_that_left_the_rows_unchanged_rebuilds_once_then_serves(
    store, tmp_path, monkeypatch
):
    # The build knows its one source by the bound release's import, as for a DFO source.
    monkeypatch.setattr(
        dependencies,
        "run_imported_data",
        lambda *, stat_vars, provenances: current_release().imported_data,
    )
    rig = _rig(store, tmp_path)
    first = current_release()
    cv = _built(rig)["id"]
    assert _sql(
        "SELECT known_by, revision FROM datasets.version_source WHERE version_id = %s", cv
    ) == [("release", first.imported_data)]
    later = release_read_time(first) + timedelta(days=1)
    assert first.activation is not None
    second = release_with(
        read_timestamp=later.isoformat(),
        import_execution_id="exec-2",
        activation=first.activation + 1,
    )
    assert second.imported_data != first.imported_data

    with bound_release(second):
        rebuilt = rig.post()
        served = rig.post()

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == cv
    assert served.status_code == 200, served.text
    assert served.json()["id"] == cv
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(2,)]
    assert _sql(
        "SELECT latest_version, head_release_read_at FROM datasets.v2_dataset "
        "WHERE dataset_id = %s",
        rig.dataset,
    ) == [(cv, later)]


def test_route_8_reads_the_serving_release_before_its_transaction(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    _built(rig)
    read = builds.serving_release
    in_transaction: list[bool] = []

    def serving_release(runtime: DatasetsRuntime):
        in_transaction.append(getattr(store._local, "in_transaction", False))
        return read(runtime)

    monkeypatch.setattr(builds, "serving_release", serving_release)

    assert rig.post().status_code == 200
    assert in_transaction == [False]


def test_a_rebuild_of_the_same_rows_returns_the_same_version(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]

    rebuilt = rig.post(body=_rebuild(cv))

    assert rebuilt.status_code == 201
    body = rebuilt.json()
    assert body["id"] == cv
    assert "requested" not in body and "changed" not in body


def test_an_open_range_keeps_its_identity_and_version_across_a_clock_rollover(
    store, tmp_path, monkeypatch, v2_identity
):
    """The feed ends in 2016, before either clock year that closes the read."""
    rig = _rig(store, tmp_path, dataset="unset")
    v2_identity()
    window = {"kind": "range", "from": 2015}
    definition = {**_V2_DEFINITION, "window": window}
    rig.dataset, canonical = prepare_definition(definition, rules=identity_runtime.enabled_rules())
    _store_definition(store, rig.dataset, json.loads(canonical))
    ends: list[int | None] = []
    original = build.materialise_definition

    def record_read(**kwargs):
        (request,) = kwargs["requests"]
        ends.append(request.window.end_year)
        return original(**kwargs)

    monkeypatch.setattr(build, "materialise_definition", record_read)
    monkeypatch.setattr(materialisation_window, "current_year", lambda: 2026)
    first = _built(rig)
    monkeypatch.setattr(materialisation_window, "current_year", lambda: 2027)
    # A recorded rebuild repeats its original read window. Request a fresh head instead.
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", rig.dataset)
    response = rig.post()

    assert response.status_code == 201, response.text
    assert ends == [2026, 2027]
    again = response.json()
    assert again["id"] == first["id"]
    coverage = first["coverage"]
    assert (coverage["from"], coverage["to"], coverage["rows"]) == (2015, 2016, 2)
    assert again["coverage"] == coverage
    held = rig.client.get(f"/v2/datasets/{rig.dataset}")
    assert held.status_code == 200, held.text
    assert (held.json()["id"], held.json()["definition"]["window"]) == (rig.dataset, window)


@pytest.mark.parametrize(
    ("rules", "changed"),
    [(BUILD_RULES, {}), (BUILD_RULES - 1, {"changed": ["build_rule"]})],
    ids=["no-recorded-cause", "other-build-rules"],
)
def test_a_rebuild_that_returns_another_version_says_what_changed(store, tmp_path, rules, changed):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    # Give the stored version another id and digest, as one built from other rows.
    old = "cv_" + "e" * 32
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL WHERE dataset_id = %s", rig.dataset)
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, expires_at) "
        "SELECT %s, dataset_id, built_at, read_at, release, release_read_at, "
        "facts || '{\"rows_sha256\": \"other\"}' || jsonb_build_object('build', "
        "facts->'build' || jsonb_build_object('rules', %s::int)), files, expires_at "
        "FROM datasets.v2_version WHERE id = %s",
        old,
        rules,
        cv,
    )
    _sql(
        "INSERT INTO datasets.version_source (version_id, source, revision, known_by) "
        "SELECT %s, source, revision, known_by FROM datasets.version_source WHERE version_id = %s",
        old,
        cv,
    )

    rebuilt = rig.post(body=_rebuild(old))

    assert rebuilt.status_code == 201
    body = rebuilt.json()
    assert body["id"] == cv
    assert {
        name: body[name] for name in ("requested", "rows_changed", "changed") if name in body
    } == {
        "requested": old,
        "rows_changed": True,
        **changed,
    }
    assert not schema_errors("VersionFacts", body), schema_errors("VersionFacts", body)


@pytest.mark.parametrize("case", ["served-blocked", "posted-blocked", "bound-by-the-build"])
def test_a_v1_dataset_does_not_build_under_the_id_a_takedown_did_not_name(
    store, tmp_path, monkeypatch, case
):
    """A posted v1 id resolves to a canonical one and builds the same rows. A takedown under one
    refuses route 8 under the other with no job, and a posted id with no alias yet is refused by
    the build that stores the alias."""
    rig = _rig(store, tmp_path)
    served = rig.dataset
    posted = register_definition(rig.deps, window={"kind": "latest"})
    stored = rig.deps.spec_reader.read_definition(served)
    assert stored is not None
    canonical = recompute_identity(stored.identity)
    monkeypatch.setattr(spec_id, "served_identity", lambda *_, **__: canonical)
    if case != "bound-by-the-build":
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            posted,
            served,
        )
    blocked, asked = (posted, served) if case == "posted-blocked" else (served, posted)
    withdrawn = "cv_" + "8" * 32
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        blocked,
        withdrawn,
    )

    answer = rig.client.post(f"/v2/datasets/{asked}/versions", content="{}", headers=_JSON)

    assert (answer.status_code, answer.json()["code"]) == (410, "version_withdrawn"), answer.text
    assert withdrawn in answer.json()["detail"]
    assert _sql("SELECT id FROM datasets.v2_version") == []
    assert _sql("SELECT posted_spec_id, served_spec_id FROM datasets.spec_alias") == [
        (posted, served)
    ]
    if case != "bound-by-the-build":
        assert _sql("SELECT id FROM datasets.operation") == []


def test_a_rebuild_under_a_quarantined_dataset_is_refused_with_409(store, tmp_path):
    """The definition read of route 8's estimate refuses the quarantined id."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
        "incoming_bytes) VALUES ('spec', %s, %s, %s)",
        rig.dataset,
        b"held",
        b"incoming",
    )

    response = rig.post(body=_rebuild(cv))

    assert (response.status_code, response.json()["code"]) == (409, "identity_quarantined")
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(1,)]


def test_a_rebuild_of_a_version_with_no_row_is_version_unknown(store, tmp_path):
    rig = _rig(store, tmp_path)
    response = rig.post(body=_rebuild("cv_" + "f" * 32))
    problem = response.json()
    assert (response.status_code, problem["code"]) == (404, "version_unknown")
    assert problem["pointer"] == "/rebuild"


@pytest.mark.parametrize(
    "path",
    [
        "/v/{cv}",
        "/v/{cv}/data",
        "/v2/datasets/{dataset}/versions/{cv}",
        "/v2/datasets/{dataset}/versions/{cv}/data",
        "/v2/datasets/{dataset}/versions?since={cv}",
    ],
)
def test_a_read_of_a_version_with_no_row_is_version_unknown(store, tmp_path, path):
    rig = _rig(store, tmp_path)
    response = rig.client.get(path.format(dataset=rig.dataset, cv="cv_" + "f" * 32))
    assert (response.status_code, response.json()["code"]) == (404, "version_unknown")


# Routes 10 and 11


def test_version_tags_survive_build_reuse_and_conditional_reads(store, tmp_path):
    rig = _rig(store, tmp_path)
    built = rig.post()
    assert built.status_code == 201
    cv = built.json()["id"]
    assert built.headers["cache-tag"] == cv
    reused = rig.post()
    assert reused.status_code == 200
    assert reused.headers["cache-tag"] == cv

    base = f"/v2/datasets/{rig.dataset}"
    for path in ("", "/versions", f"/versions/{cv}", f"/versions/{cv}/data?format=json"):
        read = rig.client.get(base + path)
        assert read.status_code == 200
        assert read.headers["cache-tag"] == cv
        again = rig.client.get(base + path, headers={"If-None-Match": read.headers["etag"]})
        assert again.status_code == 304
        assert again.headers["cache-tag"] == cv


def test_route_10_serves_route_8_s_facts_with_a_strong_etag_and_cache_tag(store, tmp_path):
    rig = _rig(store, tmp_path)
    live = _built(rig)
    cv = live["id"]
    href = f"/v2/datasets/{rig.dataset}/versions/{cv}"

    response = rig.client.get(href)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "public, max-age=0, must-revalidate, s-maxage=60"
    assert response.headers["cache-tag"] == cv
    etag = response.headers["etag"]
    assert etag.startswith('"')
    facts = response.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert (facts["retention"], facts["expires_at"]) == (live["retention"], live["expires_at"])
    assert facts["files"]["csv"]["state"] == "stored"
    assert facts["cite_as"] == f"https://site.example/v/{cv}"
    assert facts["files"]["csv"]["sha256"] == live["files"]["csv"]["sha256"]
    not_modified = rig.client.get(href, headers={"If-None-Match": etag})
    assert (not_modified.status_code, not_modified.content) == (304, b"")
    assert not_modified.headers["cache-tag"] == cv


def test_route_10_pages_series_past_500_with_a_token_bound_to_the_version(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    point = {"period": "2020", "value": 1.0}
    points = dict.fromkeys(("first", "latest", "lowest", "highest"), point)
    series = [{"label": f"Series {n}", **points} for n in range(501)]
    _sql(
        "UPDATE datasets.v2_version SET facts = facts || %s::jsonb WHERE id = %s",
        json.dumps({"series": series, "series_total": 501}),
        cv,
    )
    other = "cv_" + "e" * 32
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, expires_at) "
        "SELECT %s, dataset_id, built_at, read_at, release, release_read_at, facts, files, "
        "expires_at FROM datasets.v2_version WHERE id = %s",
        other,
        cv,
    )
    href = f"/v2/datasets/{rig.dataset}/versions/{cv}"

    first = rig.client.get(href).json()
    second = rig.client.get(href, params={"page_token": first["next_page_token"]}).json()
    foreign = rig.client.get(
        f"/v2/datasets/{rig.dataset}/versions/{other}",
        params={"page_token": first["next_page_token"]},
    )

    assert not schema_errors("VersionFacts", first), schema_errors("VersionFacts", first)
    assert first["series"] == series[:500]
    assert first["series_total"] == 501
    assert second["series"] == series[500:]
    assert "next_page_token" not in second
    assert (foreign.status_code, foreign.json()["code"]) == (400, "request_invalid")
    live = rig.post()
    assert live.status_code == 200
    assert live.json()["series"] == series[:500]
    assert live.json()["next_page_token"] == first["next_page_token"]


def test_an_expired_version_answers_410_with_the_rebuild_request(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 second' WHERE id = %s", cv
    )

    for path in ("", "/data?format=csv"):
        response = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}{path}")
        assert response.status_code == 410
        problem = response.json()
        assert (problem["code"], problem["action"]) == ("version_expired", "fix")
        assert problem["next"][0] == {
            "method": "POST",
            "href": f"/v2/datasets/{rig.dataset}/versions",
            "body": {"rebuild": cv},
        }

    # The citation page says so and links nothing that answers 410.
    page = rig.client.get(f"/v/{cv}", headers={"Accept": "text/html"})
    assert page.status_code == 200
    assert "expired" in page.text and "/data?format=" not in page.text
    assert html.escape(json.dumps({"rebuild": cv})) in page.text

    # Route 8 builds again, and unchanged rows return the same version.
    assert rig.post().status_code == 201
    page = rig.client.get(f"/v/{cv}", headers={"Accept": "text/html"})
    assert "expired" not in page.text and "/data?format=csv" in page.text


_REPLACEMENT = "cv_" + "1" * 32


@pytest.mark.parametrize(
    ("replacement", "code"),
    [
        pytest.param(None, "version_withdrawn", id="withdrawn"),
        pytest.param("stored", "version_replaced", id="replaced-from-another-dataset"),
        pytest.param("missing", "version_replaced", id="replacement-has-no-row"),
        pytest.param("withdrawn", "version_replaced", id="replacement-withdrawn"),
        pytest.param("expired", "version_replaced", id="replacement-expired"),
        pytest.param("lineage", "version_withdrawn", id="input-lineage-withdrawn"),
    ],
)
def test_a_withdrawn_or_replaced_version_answers_its_410(store, tmp_path, replacement, code):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    if replacement == "lineage":
        # A version derived from a withdrawn one, with the withdrawal it inherits, as the
        # takedown of its input writes it.
        root = "cv_" + "3" * 32
        _sql(
            "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
            f'{{"x": "{root}"}}',
            cv,
        )
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'test'), (%s, %s, 'test')",
            root,
            cv,
            f"lineage:{root}",
        )
    if replacement in ("stored", "withdrawn", "expired"):
        # The replacement is a version of another dataset.
        other = register_definition(rig.deps, window={"kind": "latest"})
        with store.transaction() as tx:
            identity_version = v2.registered_identity_version(tx, other)
            assert identity_version is not None
            v2.insert_dataset(tx, dataset_id=other, identity_version=identity_version)
        _sql(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files, expires_at) SELECT %s, %s, built_at, read_at, "
            "release, release_read_at, facts, files, expires_at FROM datasets.v2_version "
            "WHERE id = %s",
            _REPLACEMENT,
            other,
            cv,
        )
    if replacement == "withdrawn":
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'test')",
            _REPLACEMENT,
        )
    if replacement == "expired":
        _sql(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 second' WHERE id = %s",
            _REPLACEMENT,
        )
    if replacement != "lineage":
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
            "VALUES (%s, 'test', 'test', %s)",
            cv,
            None if replacement is None else _REPLACEMENT,
        )

    # Route 6 leaves the withdrawn head out of `latest_version`, and route 9 lists none.
    dataset = rig.client.get(f"/v2/datasets/{rig.dataset}").json()
    listed = rig.client.get(f"/v2/datasets/{rig.dataset}/versions").json()
    assert dataset.get("latest_version") is None
    assert listed["items"] == []
    for path in ("", "/data?format=csv"):
        response = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}{path}")

        assert response.status_code == 410
        problem = response.json()
        assert (problem["code"], problem["action"]) == (code, code_rules()[code].action)
        if replacement != "stored":
            assert "next" not in problem
            continue
        [following] = problem["next"]
        assert following["href"] == f"/v2/datasets/{other}/versions/{_REPLACEMENT}"
        followed = rig.client.get(following["href"])
        assert followed.status_code == 200
        assert followed.json()["id"] == _REPLACEMENT

    page = rig.client.get(f"/v/{cv}", headers={"Accept": "text/html"})
    assert (page.status_code, page.headers["content-type"]) == (410, "text/html; charset=utf-8")
    assert (page.headers["cache-control"], page.headers["vary"]) == ("no-store", "Accept")
    assert cv in page.text and ("href=" in page.text) is (replacement == "stored")
    assert rig.client.get(f"/v/{cv}").json()["code"] == code


def test_no_dataset_route_states_the_stored_description(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    dataset = f"/v2/datasets/{rig.dataset}"
    reads = (dataset, f"{dataset}/versions", f"{dataset}/versions/{cv}")
    reads = (*reads, f"{dataset}/versions/{cv}/data?format=json")
    with store.transaction() as tx:
        assert v2.get_descriptions(tx, [cv])[cv]["record"]
    before = [rig.client.get(path).json() for path in reads]
    with store.transaction() as tx:
        v2.put_description(tx, cv, {"record": "words of the description"})

    after = [rig.client.get(path) for path in reads]

    assert [each.status_code for each in after] == [200] * len(reads)
    assert [each.json() for each in after] == before
    assert not any("words of the description" in each.text for each in after)
    assert "words of the description" not in rig.post().text


def test_route_11_redirects_a_stored_file_and_pages_json_rows(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    base = f"/v2/datasets/{rig.dataset}/versions/{cv}/data"

    redirect = rig.client.get(f"{base}?format=parquet")

    assert redirect.status_code == 302
    assert redirect.headers["cache-control"] == "no-store"
    query = parse_qs(urlsplit(redirect.headers["location"]).query)
    assert query["filename"] == [f"{cv}.parquet"]
    assert query["ttl"] == ["300"]
    assert rig.client.get(base).headers["location"].startswith("https://storage.test/")

    first = rig.client.get(f"{base}?format=json&page_size=1")

    assert first.status_code == 200
    assert first.headers["cache-control"] == "public, max-age=0, must-revalidate, s-maxage=60"
    assert first.headers["cache-tag"] == cv
    page = first.json()
    assert len(page["items"]) == 1
    assert not schema_errors("RowPage", page), schema_errors("RowPage", page)
    second = rig.client.get(f"{base}?format=json&page_size=1&page_token={page['next_page_token']}")
    named = pq.read_table(rig.files.objects.root / _version(store, cv).files["data"].object_name)
    assert [*page["items"], *second.json()["items"]] == named.to_pylist()
    assert named.num_rows == 2
    assert second.json()["items"] != page["items"]
    assert "next_page_token" not in second.json()

    # A token is bound to the version that issued it.
    other = "cv_" + "e" * 32
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, expires_at) SELECT %s, dataset_id, built_at, read_at, "
        "release, release_read_at, facts, files, "
        "expires_at FROM datasets.v2_version WHERE id = %s",
        other,
        cv,
    )
    foreign = rig.client.get(
        f"/v2/datasets/{rig.dataset}/versions/{other}/data?format=json&page_size=1"
        f"&page_token={page['next_page_token']}"
    )
    assert (foreign.status_code, foreign.json()["code"]) == (400, "request_invalid")


@pytest.mark.parametrize(
    ("stored", "query"),
    [("data", "json"), ("data", "parquet"), ("parquet", "frame"), ("csv", "csv")],
)
def test_route_11_answers_a_recorded_object_that_is_gone_as_expired(store, tmp_path, stored, query):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    (rig.files.objects.root / _version(store, cv).files[stored].object_name).unlink()

    response = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={query}")

    assert response.status_code == 410
    problem = response.json()
    assert (problem["code"], problem["action"]) == ("version_expired", "fix")
    assert problem["next"][0] == {
        "method": "POST",
        "href": f"/v2/datasets/{rig.dataset}/versions",
        "body": {"rebuild": cv},
    }


def test_a_version_s_rows_and_names_stay_as_built_when_the_graph_changes_or_fails(
    store, tmp_path, monkeypatch
):
    """Every format states the names the build read, so a JSON page reads no graph."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    before = _data(rig, cv, "json")

    def failing(self, refs, *, deadline=None):
        raise GraphReadError("the graph is down")

    monkeypatch.setattr(EnrichmentLookup, "lookup", failing)
    after = _data(rig, cv, "json")

    assert (before.status_code, after.status_code) == (200, 200)
    assert after.json() == before.json()
    assert {row["recipient_label"] for row in after.json()["items"]} == {"Kenya"}


def test_the_frame_format_reproduces_the_version_s_id(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]

    redirect = _data(rig, cv, "frame")

    assert redirect.status_code == 302
    location = urlsplit(redirect.headers["location"])
    assert parse_qs(location.query)["filename"] == [f"{cv}.frame.parquet"]
    served = rig.files.objects.root / location.path.removeprefix("/working/")
    rows_sha256 = frame_sha256(read_canonical_frame(served.read_bytes()))
    assert base_version_id(dataset_id=rig.dataset, rows_sha256=rows_sha256) == cv


def test_a_version_with_no_named_parquet_answers_not_ready_until_one_is_written(store, tmp_path):
    """Such a version, as one built before the named Parquet, has its frame and its CSV. Its
    `parquet`, `json` and `xlsx` are not ready, an xlsx prepared before included, and no file
    job starts for the xlsx."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    (job_id, _) = _newest_file_job(cv, "xlsx")
    _sql("UPDATE datasets.v2_version SET files = files - 'data' WHERE id = %s", cv)

    def not_ready(file_format: str) -> None:
        waiting = _data(rig, cv, file_format)
        assert (waiting.status_code, waiting.json()["cause"], waiting.json()["action"]) == (
            503,
            "file_pending",
            "retry",
        ), file_format
        assert int(waiting.headers["retry-after"]) > 0

    for file_format in ("parquet", "json", "xlsx"):
        not_ready(file_format)
    for file_format in ("csv", "frame"):
        assert _data(rig, cv, file_format).status_code == 302
    files = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}").json()["files"]
    assert files["parquet"] == {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=parquet",
        "state": "pending",
    }
    assert files["frame"]["state"] == files["csv"]["state"] == "stored"

    # The job the publication left fails for a retry, and no other is written.
    claimed = rig.runtime.job_store.claim(job_id, submission_count=0)
    assert claimed is not None
    v2_jobs.run_file_job(
        job=claimed,
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )
    failed = rig.runtime.job_store.get(job_id)
    assert failed is not None and failed.problem is not None
    assert (failed.status, failed.problem["action"]) == ("failed", "retry")
    assert _data(rig, cv, "xlsx").json()["cause"] == "file_pending"
    _sql("DELETE FROM datasets.operation WHERE kind <> 'build'")
    recover_jobs(job_store=rig.runtime.job_store, task_client=rig.tasks)
    assert (_file_job_count(cv, "xlsx"), _file_job_count(cv, "bundle")) == (0, 1)

    _sql(
        "UPDATE datasets.v2_version "
        "SET files = files || jsonb_build_object('xlsx', files -> 'csv') WHERE id = %s",
        cv,
    )
    not_ready("xlsx")
    files = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}").json()["files"]
    assert files["xlsx"] == {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=xlsx",
        "state": "pending",
    }


def _keep_by_hand(store: LiveDatasetStore, rig: _Rig, cv: str) -> None:
    """Move the version's files to the pinned bucket and mark it kept, as a finished keep
    leaves it."""
    files = rig.files
    for recorded in _version(store, cv).files.values():
        target = files.pinned.root / recorded.object_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((files.objects.root / recorded.object_name).read_bytes())
        (files.objects.root / recorded.object_name).unlink()
    _sql("UPDATE datasets.v2_version SET kept_at = now(), expires_at = NULL WHERE id = %s", cv)


@pytest.mark.parametrize("kept", [False, True], ids=["working", "kept"])
@pytest.mark.parametrize("stored", ["parquet", "data", "csv"])
def test_following_route_11_s_rebuild_for_a_gone_object_serves_the_file_again(
    store, tmp_path, kept, stored
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    if kept:
        _keep_by_hand(store, rig, cv)
    before = _version(store, cv)
    tier = rig.files.pinned if kept else rig.files.objects
    (tier.root / before.files[stored].object_name).unlink()
    public = {key: name for name, key in v2.STORED_KEYS.items()}[stored]
    base = f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={public}"
    gone = rig.client.get(base)
    assert gone.status_code == 410
    (follow,) = gone.json()["next"]

    rebuilt = rig.client.post(follow["href"], content=json.dumps(follow["body"]), headers=_JSON)

    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, cv)
    served = rig.client.get(base)
    assert served.status_code == 302
    after = _version(store, cv)
    assert after.files[stored].object_name != before.files[stored].object_name
    assert served.headers["location"].startswith(
        f"https://storage.test/{'pinned' if kept else 'working'}/{after.files[stored].object_name}?"
    )
    assert (after.kept_at, after.expires_at, after.facts) == (
        before.kept_at,
        before.expires_at,
        before.facts,
    )
    assert after.built_at > before.built_at


@pytest.mark.parametrize("during_the_build", [False, True], ids=["before", "during"])
def test_a_rebuild_replaces_no_lost_file_of_a_blocked_dataset(
    store, tmp_path, monkeypatch, during_the_build
):
    """The block refuses the rebuild at once, or, set once the build has found the file lost, at
    publication."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    before = _version(store, cv)
    lost = before.files["data"].object_name
    (rig.files.objects.root / lost).unlink()
    real_exists = rig.files.objects.exists
    found_lost: list[str] = []

    def block_once_lost(object_name: str) -> bool:
        there = real_exists(object_name)
        if not there:
            found_lost.append(object_name)
            _block(rig.dataset)
        return there

    if during_the_build:
        monkeypatch.setattr(rig.files.objects, "exists", block_once_lost)
    else:
        _block(rig.dataset)

    refused = rig.post(body=_rebuild(cv))

    assert (refused.status_code, refused.json()["code"]) == (410, "version_withdrawn")
    assert found_lost == ([lost] if during_the_build else [])
    assert _version(store, cv) == before


def test_a_rebuild_whose_file_lookup_fails_fails_its_job_for_a_retry(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]

    def unreachable(object_name: str) -> bool:
        raise OSError("the bucket read timed out")

    monkeypatch.setattr(rig.files.objects, "exists", unreachable)

    rig.post(body=_rebuild(cv))

    ((state, problem),) = _sql(
        "SELECT state, problem FROM datasets.operation WHERE kind = 'build' "
        "AND request_identity->>'mode' = %s",
        f"rebuild:{cv}",
    )
    assert (state, problem["code"], problem["action"]) == ("failed", "internal_error", "retry")


def test_a_rebuild_of_an_expired_version_looks_up_none_of_its_files(
    store, tmp_path, monkeypatch, caplog
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", cv)
    looked_up: list[str] = []
    real_exists = rig.files.objects.exists

    def recorded(object_name: str) -> bool:
        looked_up.append(object_name)
        return real_exists(object_name)

    monkeypatch.setattr(rig.files.objects, "exists", recorded)

    with caplog.at_level(logging.WARNING, logger=v2_jobs.__name__):
        rebuilt = rig.post(body=_rebuild(cv))

    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, cv)
    assert looked_up == []
    assert [r for r in caplog.records if r.name == v2_jobs.__name__] == []


def test_a_rebuild_of_a_whole_version_leaves_its_files(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    before = _version(store, cv)

    assert rig.post(body=_rebuild(cv)).status_code == 201

    assert _version(store, cv) == before


def test_a_kept_version_serves_route_11_from_the_pinned_bucket(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    version = _version(store, cv)
    files = rig.files
    for recorded in version.files.values():
        target = files.pinned.root / recorded.object_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((files.objects.root / recorded.object_name).read_bytes())
        (files.objects.root / recorded.object_name).unlink()
    _sql("UPDATE datasets.v2_version SET kept_at = now(), expires_at = NULL WHERE id = %s", cv)
    base = f"/v2/datasets/{rig.dataset}/versions/{cv}/data"

    for file_format in ("csv", "parquet", "frame"):
        redirect = rig.client.get(f"{base}?format={file_format}")
        assert redirect.status_code == 302
        location = redirect.headers["location"]
        assert location.startswith(
            f"https://storage.test/pinned/{version.files[v2.STORED_KEYS[file_format]].object_name}?"
        )

    rows = rig.client.get(f"{base}?format=json&page_size=1")

    assert rows.status_code == 200
    assert len(rows.json()["items"]) == 1


@pytest.mark.parametrize("file_format", ["xlsx", "bundle"])
def test_a_file_not_yet_written_is_pending_on_route_8_and_answers_file_pending(
    store, tmp_path, file_format
):
    rig = _rig(store, tmp_path)
    facts = _built(rig)
    cv = facts["id"]
    assert facts["files"][file_format] == {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}",
        "state": "pending",
        "ready_in": 8,
    }
    response = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}")
    assert response.status_code == 503
    problem = response.json()
    assert (problem["code"], problem["cause"], problem["action"]) == (
        "service_unavailable",
        "file_pending",
        "retry",
    )
    assert response.headers["retry-after"] == str(problem["retry_after"]) == "8"
    (job_id,) = _sql(
        "SELECT id FROM datasets.operation WHERE kind = %s AND fingerprint = %s",
        file_format,
        f"{cv}:{file_format}",
    )[0]
    # A file queued for longer than a running worker takes waits for one to start.
    _sql(
        "UPDATE datasets.operation SET submitted_at = submitted_at - interval '20 seconds' "
        "WHERE id = %s RETURNING id",
        job_id,
    )
    starting = _data(rig, cv, file_format)
    assert 20 <= int(starting.headers["retry-after"]) <= 30
    rig.runtime.job_store.claim(job_id, submission_count=0)
    claimed = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}")
    assert claimed.headers["retry-after"] == "3"
    # A file job is no caller's job: route 12 does not serve it.
    assert rig.client.get(f"/v2/jobs/{job_id}").status_code == 404


def _run_file_jobs(rig: _Rig, cv: str) -> None:
    for (job_id,) in _sql(
        "SELECT id FROM datasets.operation WHERE kind <> 'build' AND fingerprint LIKE %s",
        f"{cv}:%",
    ):
        job = rig.runtime.job_store.claim(job_id, submission_count=0)
        assert job is not None
        v2_jobs.run_file_job(
            job=job,
            job_store=rig.runtime.job_store,
            deps=rig.deps,
            services=rig.runtime.build_services,
        )


def test_a_written_file_is_stored_on_route_8_without_digests_and_redirects(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]

    _run_file_jobs(rig, cv)

    facts = rig.post().json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    for file_format in ("xlsx", "bundle"):
        assert facts["files"][file_format] == {
            "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}",
            "state": "stored",
        }
        redirect = rig.client.get(
            f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}"
        )
        assert redirect.status_code == 302
        extension = {"xlsx": "xlsx", "bundle": "zip"}[file_format]
        assert f"filename={cv}.{extension}&" in redirect.headers["location"]
    stored = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}").json()
    assert stored["files"]["xlsx"] == {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=xlsx",
        "state": "stored",
    }


def test_an_xlsx_over_the_ceiling_answers_too_many_rows_on_route_11(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    monkeypatch.setattr(later_files, "XLSX_MAX_ROWS", 1)

    _run_file_jobs(rig, cv)

    response = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=xlsx")
    assert response.status_code == 422
    assert response.json()["code"] == "too_many_rows"
    assert response.json()["next"] == [
        {
            "method": "GET",
            "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=parquet",
        }
    ]
    # A format the version can make with no file and no running job is pending, with no
    # ready_in, on routes 8 and 10.
    unmade = {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=xlsx",
        "state": "pending",
    }
    assert rig.post().json()["files"]["xlsx"] == unmade
    stored = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}").json()
    assert set(stored["files"]) == {"csv", "parquet", "frame", "xlsx", "bundle"}
    assert stored["files"]["xlsx"] == unmade
    assert _file_job_count(cv, "xlsx") == 1


def _file_job_count(cv: str, file_format: str) -> int:
    return _sql(
        "SELECT count(*) FROM datasets.operation WHERE kind = %s AND fingerprint = %s",
        file_format,
        f"{cv}:{file_format}",
    )[0][0]


def _newest_file_job(cv: str, file_format: str) -> tuple[str, str]:
    return _sql(
        "SELECT id, state FROM datasets.operation WHERE kind = %s AND fingerprint = %s "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        file_format,
        f"{cv}:{file_format}",
    )[0]


_RECOVER_SECONDS = str(int(RECOVER_PERIOD.total_seconds()))


def test_route_11_counts_each_file_an_anonymous_caller_is_sent_up_to_the_daily_limit(
    store, tmp_path
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    first_party = {"x-dfo-principal": "first-party-secret"}
    data = f"/v2/datasets/{rig.dataset}/versions/{cv}/data"

    assert _data(rig, cv, "json").status_code == 200
    assert rig.client.get(data.replace(cv, "cv_" + "0" * 32)).status_code == 404
    assert rig.client.get(data, headers=first_party).status_code == 302
    assert rig.client.get(data, headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    assert _counted("file") == []
    assert _data(rig, cv, "csv").status_code == 302
    assert rig.client.get(data, headers={"If-None-Match": "*"}).status_code == 302
    assert _counted("file") == [2]

    limit = daily_limit(Tier.ANONYMOUS, FILE_CLASS)
    assert limit is not None
    _sql(f"UPDATE datasets.daily_count SET count = {limit - 1} WHERE class = 'file'")
    assert _data(rig, cv, "parquet").status_code == 302
    refused = _data(rig, cv, "csv")

    assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
    assert refused.headers["x-ratelimit-limit"] == str(limit)
    assert refused.headers["x-ratelimit-remaining"] == "0"
    assert refused.headers["retry-after"] == refused.headers["x-ratelimit-reset"]
    assert "location" not in refused.headers
    assert _data(rig, cv, "json").status_code == 200
    assert rig.client.get(data, headers=first_party).status_code == 302
    assert _counted("file") == [limit]


def _data(rig: _Rig, cv: str, file_format: str):
    return rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}")


def _queue_of(rig: _Rig, job_id: str) -> str:
    """The queue the last task of `job_id` was created on."""
    ids = [enqueued for enqueued, _ in rig.tasks.enqueued]
    return dict(zip(ids, rig.tasks.queues, strict=True))[job_id]


def test_route_11_writes_no_file_job(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql("DELETE FROM datasets.operation WHERE kind <> 'build'")

    answer = _data(rig, cv, "xlsx")

    assert answer.status_code == 503
    assert answer.headers["retry-after"] == _RECOVER_SECONDS
    assert _file_job_count(cv, "xlsx") == 0


@pytest.mark.parametrize("file_format", ["xlsx", "bundle"])
def test_recover_starts_the_file_job_of_a_version_that_has_none(store, tmp_path, file_format):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql("DELETE FROM datasets.operation WHERE kind <> 'build'")
    unmade = {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}",
        "state": "pending",
    }
    assert rig.post().json()["files"][file_format] == unmade
    stored = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}").json()
    assert set(stored["files"]) == {"csv", "parquet", "frame", "xlsx", "bundle"}
    assert stored["files"][file_format] == unmade
    waiting = _data(rig, cv, file_format)
    assert (waiting.status_code, waiting.json()["cause"]) == (503, "file_pending")
    assert waiting.headers["retry-after"] == _RECOVER_SECONDS

    recovered = recover_jobs(job_store=rig.runtime.job_store, task_client=rig.tasks)

    assert (recovered.inserted, recovered.retried) == (2, 0)
    job_id, state = _newest_file_job(cv, file_format)
    assert state == "pending"
    # A file job is inserted at background priority and still takes the default queue.
    assert _queue_of(rig, job_id) == "default"
    # Route 8 lists the file as pending once its job exists.
    assert rig.post().json()["files"][file_format] == {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format={file_format}",
        "state": "pending",
        "ready_in": 8,
    }
    assert _data(rig, cv, file_format).headers["retry-after"] == "8"
    again = recover_jobs(job_store=rig.runtime.job_store, task_client=rig.tasks)
    assert again.inserted == 0
    assert _file_job_count(cv, file_format) == 1


def test_recover_restarts_a_file_job_that_failed_with_action_retry(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    failed_id, _ = _newest_file_job(cv, "xlsx")
    claimed = rig.runtime.job_store.claim(failed_id, submission_count=0)
    assert claimed is not None
    rig.runtime.job_store.fail(
        failed_id, attempt=claimed.attempt_count, problem=jobs_module.BUILD_INTERRUPTED
    )
    assert rig.post().json()["files"]["xlsx"] == {
        "href": f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=xlsx",
        "state": "pending",
    }
    waiting = _data(rig, cv, "xlsx")
    assert (waiting.status_code, waiting.json()["cause"]) == (503, "file_pending")
    assert waiting.headers["retry-after"] == _RECOVER_SECONDS
    assert _newest_file_job(cv, "xlsx") == (failed_id, "failed")

    recovered = recover_jobs(job_store=rig.runtime.job_store, task_client=rig.tasks)

    assert recovered.retried == 1
    assert _newest_file_job(cv, "xlsx") == (failed_id, "pending")
    assert _file_job_count(cv, "xlsx") == 1
    submission = dict(rig.tasks.enqueued)[failed_id]
    assert submission == 1
    assert _queue_of(rig, failed_id) == "default"
    assert rig.post().json()["files"]["xlsx"]["state"] == "pending"
    rerun = rig.runtime.job_store.claim(failed_id, submission_count=submission)
    assert rerun is not None and rerun.attempt_count == 2
    v2_jobs.run_file_job(
        job=rerun,
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )
    assert _data(rig, cv, "xlsx").status_code == 302


def test_a_file_job_failed_at_the_cap_is_replaced_once_the_backoff_passes(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    failed_id, _ = _newest_file_job(cv, "xlsx")
    for attempt in range(1, jobs_module.JOB_MAX_ATTEMPTS + 1):
        _sql("UPDATE datasets.operation SET state = 'pending' WHERE id = %s", failed_id)
        claimed = rig.runtime.job_store.claim(failed_id, submission_count=0)
        assert claimed is not None and claimed.attempt_count == attempt
        rig.runtime.job_store.fail(
            failed_id, attempt=attempt, problem=jobs_module.BUILD_INTERRUPTED
        )
    # The last attempt failed 23 hours ago, an hour before the backoff ends.
    _sql(
        "UPDATE datasets.operation SET updated_at = now() - interval '23 hours' WHERE id = %s",
        failed_id,
    )

    waiting = _data(rig, cv, "xlsx")
    before = recover_jobs(job_store=rig.runtime.job_store, task_client=rig.tasks)

    assert (waiting.status_code, waiting.json()["cause"]) == (503, "file_pending")
    hour_and_period = 3_600 + RECOVER_PERIOD.total_seconds()
    assert hour_and_period - 60 < int(waiting.headers["retry-after"]) <= hour_and_period
    assert before.inserted == 0
    assert _newest_file_job(cv, "xlsx") == (failed_id, "failed")

    _sql(
        "UPDATE datasets.operation SET updated_at = now() - interval '25 hours' WHERE id = %s",
        failed_id,
    )
    due = _data(rig, cv, "xlsx")
    after = recover_jobs(job_store=rig.runtime.job_store, task_client=rig.tasks)

    assert due.headers["retry-after"] == _RECOVER_SECONDS
    assert after.inserted == 1
    fresh_id, state = _newest_file_job(cv, "xlsx")
    assert (fresh_id != failed_id, state) == (True, "pending")
    assert fresh_id in dict(rig.tasks.enqueued)
    fresh = rig.runtime.job_store.claim(fresh_id, submission_count=0)
    assert fresh is not None and fresh.attempt_count == 1


def test_a_bundle_of_a_source_on_the_deny_list_answers_403(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    monkeypatch.setattr(datasets_routes, "restricted_sources", lambda: {"OECD_DAC2A": "x"})

    response = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=bundle")

    assert response.status_code == 403
    assert (response.json()["code"], response.json()["action"]) == (
        "licence_not_redistributable",
        "stop",
    )


def test_a_link_checker_reaches_a_cited_version_with_head(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    for path in (f"/v/{cv}", f"/v/{cv}/data"):
        cited = rig.client.head(path, follow_redirects=False)
        assert (cited.status_code, cited.content) == (303, b"")
        assert rig.client.head(cited.headers["location"], follow_redirects=False).status_code in {
            200,
            302,
            303,
            307,
        }


def test_a_post_to_the_data_link_is_not_allowed(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    response = rig.client.post(f"/v2/datasets/{rig.dataset}/versions/{cv}/data")
    assert response.status_code == 405
    assert response.headers["allow"] == "GET, HEAD"
    assert response.json()["code"] == "method_not_allowed"


# Route 9


def test_route_9_large_pages_fit_the_purge_header_without_losing_versions(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, expires_at) "
        "SELECT 'cv_' || md5(n::text), dataset_id, built_at - make_interval(days => n), "
        "read_at, release, release_read_at, facts, files, expires_at "
        "FROM datasets.v2_version CROSS JOIN generate_series(1, 500) AS n WHERE id = %s",
        cv,
    )
    href = f"/v2/datasets/{rig.dataset}/versions?page_size=500"
    versions = []
    for _ in range(10):
        page = rig.client.get(href)
        assert page.status_code == 200
        tags = page.headers["cache-tag"]
        assert len(tags) < 8192
        assert tags.split(",") == [item["id"] for item in page.json()["items"]]
        versions.extend(tags.split(","))
        if "next" not in page.links:
            break
        href = page.links["next"]["url"]
    assert "next" not in page.links
    assert versions[0] == cv
    assert len(versions) == len(set(versions)) == 501


def test_route_9_lists_versions_newest_first_in_pages(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    older = ["cv_" + str(n) * 32 for n in range(1, 4)]
    for n, version_id in enumerate(older, start=1):
        _sql(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, "
            "files, expires_at) SELECT %s, dataset_id, built_at - make_interval(days => %s), "
            "read_at, release, release_read_at, facts, files, expires_at "
            "FROM datasets.v2_version WHERE id = %s",
            version_id,
            n,
            cv,
        )
    href = f"/v2/datasets/{rig.dataset}/versions"

    first = rig.client.get(f"{href}?page_size=2")

    assert first.status_code == 200
    assert first.headers["cache-control"] == "public, max-age=0, must-revalidate, s-maxage=60"
    page = first.json()
    assert [item["id"] for item in page["items"]] == [cv, older[0]]
    assert {"retention", "expires_at", "href"} <= page["items"][0].keys()
    assert 'rel="next"' in first.headers["link"]
    rest = rig.client.get(f"{href}?page_size=2&page_token={page['next_page_token']}").json()
    assert [item["id"] for item in rest["items"]] == older[1:]
    assert "next_page_token" not in rest

    since = rig.client.get(f"{href}?since={older[1]}").json()
    assert [item["id"] for item in since["items"]] == [cv, older[0]]
    # A token is bound to the dataset and the since that issued it.
    other = "spec_" + "1" * 32
    for query in (f"{href}?since={older[2]}&", f"/v2/datasets/{other}/versions?"):
        foreign = rig.client.get(f"{query}page_size=2&page_token={page['next_page_token']}")
        assert (foreign.status_code, foreign.json()["code"]) == (400, "request_invalid")
    one = rig.client.get(f"{href}?version={older[2]}")
    assert (one.status_code, one.json()["code"], one.json()["parameter"]) == (
        400,
        "request_invalid",
        "version",
    )
    assert page["items"][0]["expires_at"].endswith("Z")
    # A kept version is `kept` and its item leaves `expires_at` out.
    _sql("UPDATE datasets.v2_version SET kept_at = now() WHERE id = %s", older[2])
    kept = rig.client.get(f"{href}?page_size=10").json()["items"][-1]
    assert (kept["id"], kept["retention"]) == (older[2], "kept")
    assert "expires_at" not in kept
    etag = first.headers["etag"]
    assert rig.client.get(f"{href}?page_size=2", headers={"If-None-Match": etag}).status_code == 304


# Route 12


def test_a_failed_job_renders_its_problem_from_the_registry(store, tmp_path):
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    job = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json()
    claimed = rig.runtime.job_store.claim(job["id"], submission_count=0)
    assert claimed is not None
    # A stored body whose status and action disagree with the registry.
    rig.runtime.job_store.fail(
        job["id"],
        attempt=claimed.attempt_count,
        problem={"status": 500, "code": "too_many_rows", "action": "retry", "detail": "Big."},
    )

    body = rig.client.get(f"/v2/jobs/{job['id']}").json()

    assert body["status"] == "failed"
    rule = code_rules()["too_many_rows"]
    assert (body["problem"]["status"], body["problem"]["action"]) == (rule.status, rule.action)
    assert body["problem"]["detail"] == "Big."
    # A failed job is not joined: a repeat starts a new one.
    again = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})
    assert again.status_code == 202
    assert again.json()["id"] != job["id"]


@pytest.mark.parametrize(
    ("exc", "status", "code", "pointer"),
    [
        pytest.param(
            WindowOverCap(
                pointer="/input/scope/window",
                start_year=1960,
                end_year=2060,
                too_long=WindowTooLong(
                    read=TimeWindow(start_year=1960, end_year=2060),
                    years=101,
                    cap=80,
                    first_year=1960,
                    last_year=2087,
                ),
            ),
            400,
            "request_invalid",
            "/input/scope/window",
            id="window",
        ),
        pytest.param(
            GraphDeadlineExceededError("deadline"), 504, "deadline_exceeded", None, id="graph"
        ),
    ],
)
def test_a_refused_inline_build_answers_route_8_and_route_12_with_one_problem(
    store, tmp_path, monkeypatch, exc, status, code, pointer
):
    rig = _rig(store, tmp_path)

    def refuse(**_kwargs):
        raise exc

    monkeypatch.setattr(v2_jobs, "build_and_publish", refuse)

    response = rig.post()

    assert response.status_code == status, response.text
    problem = response.json()
    assert (problem["code"], problem.get("pointer")) == (code, pointer)
    [(job_id,)] = _sql("SELECT id FROM datasets.operation")
    job = rig.client.get(f"/v2/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert {**job["problem"], "trace_id": None} == {**problem, "trace_id": None}


def test_a_build_of_a_series_excluded_under_its_provenance_is_refused(
    store, tmp_path, bind_catalogue
):
    """The graph has the series only under an admitted provenance the registry excludes it
    under, and the catalogue build still lists it."""
    provenance, variable = "dc/base/WorldBankDatasets", "worldBank/GE_EST"

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/v2/node"):
            arcs = {"typeOf": "StatisticalVariable", "measuredProperty": "value"}
            node = {"arcs": {arc: {"nodes": [{"dcid": value}]} for arc, value in arcs.items()}}
            return httpx.Response(
                200, json={"data": {n: node if n == variable else {} for n in body["nodes"]}}
            )
        held = {"orderedFacets": [{"facetId": "f", "obsCount": 1}]}
        by_entity = dict.fromkeys(body["entity"]["dcids"], held)
        return httpx.Response(
            200,
            json={
                "byVariable": {v: {"byEntity": by_entity} for v in body["variable"]["dcids"]},
                "facets": {"f": {"provenanceId": provenance}},
            },
        )

    graph = build_graph_client(
        base_url="https://ours.example.org/core/api",
        token=None,
        transport=httpx.MockTransport(answer),
        max_attempts=1,
    )
    with graph:
        rig = _rig(store, tmp_path, dataset="unset", graph=graph)
        sidecar = _sidecar(graph, variable, ("country/KEN",))
        rig.deps.registry.register_definition(
            identity_definition=sidecar["identity"],
            schema_version=1,
            supplied_spec_id=sidecar["spec_id"],
        )
        bind_catalogue(
            restrictive_catalogue(
                provenances=[provenance_row(provenance, BASE)],
                base_variables={variable: ([provenance], [])},
            )
        )

        refused = rig.client.post(
            f"/v2/datasets/{sidecar['spec_id']}/versions", content="{}", headers=_JSON
        )

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "excluded_by_registry"
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


def test_an_empty_version_waits_for_a_successful_registry_check(store, tmp_path):
    """A failed eligibility reread leaves no objects, version or head."""
    variable, place = "Count_Person", "country/KEN"

    class EmptyGraph(FakeMintGraphReader):
        fail_reread = True
        rereads = 0

        def withheld_at(self, variables, entities, *, deadline=None, max_bytes=None):
            assert (tuple(variables), tuple(entities)) == ((variable,), (place,))
            self.rereads += 1
            if self.fail_reread:
                raise GraphReadError("registry reread failed", upstream_status=503)
            return {}

    graph = EmptyGraph(
        arcs={
            variable: {"typeOf": ("StatisticalVariable",), "measuredProperty": ("count",)},
            place: {"typeOf": ("Country",), "name": ("Kenya",)},
        }
    )
    rig = _rig(store, tmp_path, dataset="unset", graph=graph)
    sidecar = _sidecar(graph, variable, (place,))
    rig.dataset = sidecar["spec_id"]
    rig.deps.registry.register_definition(
        identity_definition=sidecar["identity"], schema_version=1, supplied_spec_id=rig.dataset
    )

    refused = rig.post()

    assert (refused.status_code, refused.json()["code"], refused.json()["action"]) == (
        502,
        "upstream_error",
        "retry",
    )
    assert graph.rereads >= 1
    assert rig.files.objects.names() == rig.files.pinned.names() == []
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]
    assert (
        _sql("SELECT latest_version FROM datasets.v2_dataset WHERE latest_version IS NOT NULL")
        == []
    )

    graph.fail_reread = False
    before = graph.rereads
    built = _built(rig)

    assert graph.rereads > before
    assert built["coverage"]["rows"] == 0
    assert "empty_result" in {warning["code"] for warning in built["warnings"]}
    assert _sql(
        "SELECT latest_version FROM datasets.v2_dataset WHERE dataset_id = %s", rig.dataset
    ) == [(built["id"],)]
    assert _sql("SELECT id FROM datasets.v2_version") == [(built["id"],)]


def test_a_version_built_before_its_series_was_excluded_is_not_the_latest_answer(
    store, tmp_path, monkeypatch
):
    """The version recorded its variable and provenance. Once the registry excludes the pair, a
    version request inside its freshness window builds, and gets the build's refusal, while the
    version still answers at its own id."""
    rig = _rig(store, tmp_path)
    built = rig.post()
    assert built.status_code == 201, built.text
    assert rig.post().status_code == 200
    version = built.json()["id"]

    def refuse(**_kwargs):
        raise ExcludedByRegistry(
            variables=("MalariaGrantDisbursements",), provenances=("OECD_DAC2A",)
        )

    monkeypatch.setattr(build, "materialise_definition", refuse)
    assert rig.post().status_code == 200
    monkeypatch.setattr(
        excluded_series,
        "base_series_exclusions",
        lambda: {"MalariaGrantDisbursements": frozenset({"OECD_DAC2A"})},
    )

    refused = rig.post()

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "excluded_by_registry"
    dataset = rig.client.get(f"/v2/datasets/{rig.dataset}").json()
    assert (dataset["latest_version"]["id"], dataset["latest_version"]["stale"]) == (version, True)
    assert rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{version}").status_code == 200


def test_an_unknown_or_old_job_is_not_found(store, tmp_path):
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    job = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json()
    assert rig.client.get("/v2/jobs/job_" + "0" * 26).status_code == 404
    assert rig.client.get("/v2/jobs/nonsense").status_code == 404
    _sql(
        "UPDATE datasets.operation SET created_at = now() - interval '31 days' WHERE id = %s",
        job["id"],
    )
    assert rig.client.get(f"/v2/jobs/{job['id']}").json()["code"] == "not_found"


@pytest.mark.parametrize("replaced_by", [None, "cv_" + "1" * 32])
def test_route_9_leaves_a_withdrawn_or_replaced_version_out(store, tmp_path, replaced_by):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    older = "cv_" + "2" * 32
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, expires_at) SELECT %s, dataset_id, "
        "built_at - interval '1 day', read_at, release, release_read_at, facts, files, "
        "expires_at FROM datasets.v2_version WHERE id = %s",
        older,
        cv,
    )
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
        "VALUES (%s, 'test', 'test', %s)",
        cv,
        replaced_by,
    )
    href = f"/v2/datasets/{rig.dataset}/versions"

    listed = rig.client.get(href).json()
    one = rig.client.get(f"{href}/{cv}")

    assert [item["id"] for item in listed["items"]] == [older]
    expected = "version_withdrawn" if replaced_by is None else "version_replaced"
    assert (one.status_code, one.json()["code"]) == (410, expected)
    # A withdrawn version still anchors `since=`, so its holder can find newer data.
    since = rig.client.get(f"{href}?since={cv}")
    assert (since.status_code, since.json()["items"]) == (200, [])


def test_route_11_answers_capacity_exhausted_past_the_instance_page_reads(store, tmp_path):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    url = f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=json"
    reads = rig.runtime.page_reads

    with ExitStack() as held:
        assert all(held.enter_context(reads.holding()) for _ in range(reads.limit))
        refused = rig.client.get(url)

    assert refused.status_code == 503
    assert refused.json()["code"] == "capacity_exhausted"
    assert int(refused.headers["retry-after"]) >= 1
    assert rig.client.get(url).status_code == 200


@pytest.mark.parametrize("route", ["versions", "data"])
def test_a_deeply_nested_page_token_answers_400(store, tmp_path, route):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    token = base64.urlsafe_b64encode(b"[" * 2_000 + b"]" * 2_000).decode().rstrip("=")
    path = "" if route == "versions" else f"/{cv}/data?format=json&"
    href = f"/v2/datasets/{rig.dataset}/versions{path or '?'}page_token={token}"

    response = rig.client.get(href)

    assert (response.status_code, response.json()["code"]) == (400, "request_invalid")


def _version(store: LiveDatasetStore, version_id: str) -> v2.Version:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
    assert version is not None
    return version


def test_an_anonymous_caller_is_refused_before_joining_a_signed_in_visitors_worker_build(
    store, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)
    rig = _rig(store, tmp_path)
    _estimate(monkeypatch, rows=300_001)
    queued = rig.post(headers={**headers(), "Prefer": "wait=0"})
    assert queued.status_code == 202, queued.text

    def unexpected_join(*args, **kwargs):
        pytest.fail("the anonymous caller reached a job before its build limit was checked")

    monkeypatch.setattr(LiveJobStore, "create_or_join", unexpected_join)
    monkeypatch.setattr(LiveJobStore, "join_live", unexpected_join)
    refused = rig.post(headers={"Prefer": "wait=0"})
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
    assert refused.headers["x-ratelimit-remaining"] == "59"
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(1,)]


def test_counted_dataset_routes_report_the_unspent_address_window_on_a_bad_token(
    store, tmp_path, v2_identity
):
    rig = _rig(store, tmp_path)
    v2_identity()
    client = TestClient(build_v2_app([RouteGroup.DATASETS], datasets=rig.runtime))
    invalid = {"Authorization": "Bearer invalid"}
    for call, limit in (
        (lambda: client.post("/v2/datasets", json={}, headers=invalid), "20"),
        (lambda: rig.post(headers=invalid), "60"),
    ):
        refused = call()
        assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
        assert [refused.headers[f"x-ratelimit-{s}"] for s in ("limit", "remaining", "reset")] == [
            limit,
            limit,
            "0",
        ]
    assert _sql("SELECT count(*) FROM datasets.daily_count") == [(0,)]


def test_the_search_and_datasets_groups_take_an_accounts_calls_from_one_bucket(store, tmp_path):
    from search.engine.deps import SearchDepsCell
    from tests.apis.v2.support import fake_graph_checks

    rig = _rig(store, tmp_path)
    account = KeyedAccount(key_id="k", account="website-user", rate_limit=1)
    app = build_v2_app(
        [RouteGroup.SEARCH, RouteGroup.DATASETS],
        datasets=rig.runtime,
        search_deps=SearchDepsCell(),
        edit_checks=fake_graph_checks(),
        api_keys=ApiKeyVerifier((SECRET,), Issuer(account)),
    )
    client, headers = TestClient(app), {"X-API-Key": SITE_KEY}
    path = f"/v2/datasets/{rig.dataset}/versions"
    built = client.post(path, content="{}", headers={**_JSON, **headers})
    assert built.status_code in (200, 201), built.text
    refused = client.get(f"/v2/datasets/{rig.dataset}/options?axis=place", headers=headers)
    assert (refused.status_code, refused.json()["code"]) == (429, "rate_limited")
    assert refused.headers["X-RateLimit-Limit"] == "1"
