"""Tests health, schema, capabilities, and operation routes through the composed app.
Schema and capability checks cover document validity, stable ids, model agreement, and caching.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import jsonschema
import pytest
from fastapi.responses import JSONResponse
from pydantic import SecretStr

from dfo_apis.datasets.doors.meta import (
    OperationFailed,
    OperationNotFound,
    build_meta_door,
    resolve_operation,
)
from dfo_apis.datasets.doors.minting.operation_response import (
    operation_submitted_resource,
    retry_after_headers,
)
from dfo_apis.datasets.identities.adapter import family_basis
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.renditions import artifact_rendering
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, Operation
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_POLL_MAX_MS,
    OPERATION_SUBMIT_RETRY_AFTER_MS,
    OperationSubmitted,
    poll_interval_ms,
)
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS, FakeTaskClient
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import enriched_rendering_key, rendering_key
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.records.versions import NullVersionRecordWriter, RenderingName
from dfo_apis.datasets.wire.schema import (
    Manifest,
    MintRequest,
    OperationEnvelope,
    OperationResource,
    PinRequest,
    PinResponse,
    build_schema_document,
)
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import Revocation, StoredArtifactLocation
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.materialise.vocabulary.trace import (
    UNKNOWN_FAMILY,
    StatedFamily,
    parse_recorded_family,
)
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.runtime.config import CallerSettings, PublicSiteSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.problem import Alternative, Cause, ProblemIssue, ProblemSpec
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import fake_deps_cell, settings_with
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
    FakeSpecReader,
    _store_and_locate,
    _version,
    version_body,
)
from tests.apis.datasets._version_facts import facts_from_body
from tests.apis.datasets._version_record_store import TEST_BASIS
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.doors.worker.test_worker_app import _client as _worker_client
from tests.apis.datasets.doors.worker.test_worker_app import _run_path, _task_body
from tests.apis.datasets.serving.heads.test_head_freshness import _redeployed
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)

# An operation poll reads the release its request scope binds alone, as in production.
_SCOPE_RELEASE = pytest.mark.usefixtures("release_from_request_scope")


_CONFIRMED_AT = datetime(2026, 1, 1, tzinfo=UTC)
_OP_NOW = datetime(2026, 6, 1, tzinfo=UTC)
_DEFAULT_ESTIMATE = Estimate(rows=1_000_000, requests=40)
# `bundle` defaults to true, so a plain parquet mint is a bundle.
_PARQUET_BUNDLE = MintOptions(format="parquet")


class _FixedOperationStore:
    """Returns operations from a fixed map for route tests."""

    def __init__(self, operations: dict[str, Operation]) -> None:
        self._operations = operations

    def create_or_get(self, **kwargs):
        raise NotImplementedError

    def mark_dispatched(self, id: str, *, submission_count: int):
        return None

    def claim(self, id: str, *, submission_count: int, lease_seconds: int, final_delivery: bool):
        return None

    def progress(self, id: str, *, attempt: int, rows_written: int):
        return None

    def record_estimate(self, id: str, *, attempt: int, estimate: Estimate):
        return None

    def complete(
        self,
        id: str,
        *,
        attempt: int,
        subject_id: str,
        content_version: str,
        confirmed_at,
        family,
        basis,
    ):
        return None

    def fail(self, id: str, *, attempt: int, refusal_code: str, retryable: bool, refusal=None):
        return None

    def release(self, id: str, *, attempt: int):
        return None

    def abandon(self, id: str, *, attempt: int):
        return None

    def fail_unservable_done(self, id: str, *, attempt: int):
        return None

    def get(self, id: str) -> Operation | None:
        return self._operations.get(id)


def _operation(
    *,
    id: str = "op_1",
    state: str,
    rows_written: int = 0,
    estimate: Estimate = _DEFAULT_ESTIMATE,
    subject_id: str | None = None,
    content_version: str | None = None,
    refusal_code: str | None = None,
    retryable: bool | None = None,
    refusal: ProblemSpec | None = None,
    created_at: datetime = _OP_NOW,
    options: MintOptions = _PARQUET_BUNDLE,
    confirmed_at: datetime | None = None,
    family: dict[str, object] | None = None,
    read_at: datetime | None = None,
) -> Operation:
    """A row as a store read it at `read_at`, the wall clock when the call runs by default."""
    return Operation(
        id=id,
        request_identity={"input": {"spec_id": "spec_a"}},
        options=options.model_dump(mode="json"),
        coverage_stamp="cov_stamp_1",
        state=state,
        estimate=estimate,
        rows_written=rows_written,
        subject_id=subject_id,
        content_version=content_version,
        refusal_code=refusal_code,
        attempt_count=1,
        claimed_at=_OP_NOW if state == "running" else None,
        lease_seconds=1_500 if state == "running" else None,
        created_at=created_at,
        updated_at=_OP_NOW,
        submission_count=0,
        retryable=retryable,
        dispatched_at=created_at,
        submitted_at=created_at,
        origin_catalogue_build_id="fake-catalogue",
        refusal=refusal,
        confirmed_at=confirmed_at,
        family=parse_recorded_family(family),
        read_at=read_at if read_at is not None else datetime.now(UTC),
    )


def test_healthz_is_contract_shaped() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/healthz")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "build": build_commit(),
        "capability_version": DATASETS_CAPABILITY_VERSION,
    }


def test_capabilities_carries_the_real_computed_version() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/capabilities")

    assert resp.status_code == 200
    body = resp.json()
    assert body["capability_version"] == DATASETS_CAPABILITY_VERSION
    assert body["capability_version"].startswith("dset_")
    assert body["build"] == build_commit()


def test_schema_route_serves_the_built_schema_document() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/json-schema")

    assert resp.status_code == 200
    assert resp.json() == build_schema_document()


def test_schema_document_validates_against_each_model_and_is_stable() -> None:
    body = build_schema_document()

    assert body["schema_version"] == 1
    assert body["capabilities"] == "/api/datasets/capabilities"

    # Every schema this document carries must itself be a syntactically
    # valid JSON Schema document (Draft 2020-12, pydantic v2's default).
    for key in (
        "mint_request",
        "manifest",
        "pin_request",
        "pin_response",
        "operation_resource",
        "problem_details_extensions",
    ):
        jsonschema.Draft202012Validator.check_schema(body[key])
    jsonschema.Draft202012Validator.check_schema(body["register_response"])

    # Published schema ids are fixed contract values.
    assert (
        body["mint_request"]["$id"] == "https://schemas.dfo.one.org/datasets/v1/mint-request.json"
    )
    assert body["manifest"]["$id"] == "https://schemas.dfo.one.org/datasets/v1/manifest.json"
    assert body["pin_request"]["$id"] == "https://schemas.dfo.one.org/datasets/v1/pin-request.json"
    assert (
        body["pin_response"]["$id"] == "https://schemas.dfo.one.org/datasets/v1/pin-response.json"
    )
    assert (
        body["operation_resource"]["$id"]
        == "https://schemas.dfo.one.org/datasets/v1/operation-resource.json"
    )


def test_schema_document_matches_the_live_pydantic_models() -> None:
    body = build_schema_document()

    assert body["mint_request"] == MintRequest.model_json_schema()
    assert body["manifest"] == Manifest.model_json_schema(mode="serialization")
    assert body["pin_request"] == PinRequest.model_json_schema()
    assert body["pin_response"] == PinResponse.model_json_schema(mode="serialization")
    assert body["operation_resource"] == OperationResource.model_json_schema(mode="serialization")


@_SCOPE_RELEASE
def test_operation_not_found_when_the_door_lifespan_never_ran() -> None:
    """Without lifespan startup, `operation_store` is `None` and the poll route returns
    `operation_not_found`.
    """
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/operations/op_whatever")

    assert resp.status_code == 404
    body = resp.json()
    assert body["code"] == "operation_not_found"
    assert body["retryable"] is False
    assert "op_whatever" in body["detail"]


@_SCOPE_RELEASE
def test_unknown_operation_id_against_a_real_store_refuses_operation_not_found() -> None:
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore({}),
    )

    resp = client.get("/api/datasets/operations/op_never_created")

    assert resp.status_code == 404
    assert resp.json()["code"] == "operation_not_found"


@_SCOPE_RELEASE
def test_a_move_facts_sweep_s_id_refuses_operation_not_found() -> None:
    """A sweep is the worker's own work, which names no version, so its poll finds nothing."""
    sweep = dataclasses.replace(
        _operation(state="done"), request_identity={"sweep_move_facts": "stamp"}
    )
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore({"op_1": sweep}),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 404
    assert resp.json()["code"] == "operation_not_found"


@_SCOPE_RELEASE
def test_a_v2_job_s_id_refuses_operation_not_found() -> None:
    """A succeeded v2 job shares `datasets.operation` and names no v1 subject, so the v1 poll
    reads it as unknown."""
    store = FakeOperationDatasetStore()
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.operation (id, kind, priority, request_identity, options, "
            "coverage_stamp, state, estimate_rows, estimate_requests, attempt_count, "
            "created_at, updated_at, submitted_at) "
            "VALUES ('job_1', 'build', 'foreground', %s, %s, '', 'done', 1, 1, 1, %s, %s, %s)",
            ({"dataset": "spec_a"}, {}, _OP_NOW, _OP_NOW, _OP_NOW),
        )
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=LiveOperationStore(store=store, now=lambda: _OP_NOW),
    )

    resp = client.get("/api/datasets/operations/job_1")

    assert resp.status_code == 404
    assert resp.json()["code"] == "operation_not_found"


@_SCOPE_RELEASE
def test_pending_operation_reports_progress() -> None:
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore({"op_1": _operation(state="pending", rows_written=0)}),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 200
    body = resp.json()
    assert body["operation"]["operation_id"] == "op_1"
    assert body["operation"]["status"] == "pending"
    assert body["operation"]["progress"] == {"rows_written": 0, "estimate_rows": 1_000_000}
    assert "manifest" not in body
    assert "error" not in body


@_SCOPE_RELEASE
def test_running_operation_reports_progress_against_the_estimate() -> None:
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore(
            {"op_1": _operation(state="running", rows_written=250_000)}
        ),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 200
    body = resp.json()
    assert body["operation"]["status"] == "running"
    assert body["operation"]["progress"] == {
        "rows_written": 250_000,
        "estimate_rows": 1_000_000,
    }


@pytest.mark.parametrize("state", ["pending", "running"])
@_SCOPE_RELEASE
def test_an_unfinished_poll_paces_the_caller_in_the_body_and_the_header(state: str) -> None:
    """The row is months old, so the pacing sits at its cap."""
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore({"op_1": _operation(state=state)}),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 200
    assert resp.json()["operation"]["retry_after_ms"] == OPERATION_POLL_MAX_MS
    assert resp.headers["retry-after"] == str(OPERATION_POLL_MAX_MS // 1000)


@pytest.mark.parametrize("state", ["pending", "running"])
def test_an_unfinished_poll_paces_by_the_age_of_the_operation(state: str) -> None:
    """The age is the row's on the store's clock when the store read it."""
    operation_store = _FixedOperationStore(
        {"op_1": _operation(state=state, read_at=_OP_NOW + timedelta(seconds=20))}
    )
    now_box = {"t": _OP_NOW + timedelta(seconds=20)}

    resource = resolve_operation(
        operation_id="op_1",
        operation_store=operation_store,
        task_client=None,
        spec_reader=None,
        snapshot_reader=None,
        now=lambda: now_box["t"],
        settings=DatasetsBuildSettings(),
        enrichment_digest=get_index().enrichment_digest,
        serving_basis=lambda: TEST_BASIS,
        version_writer=NullVersionRecordWriter(),
        deliver=lambda _manifest: None,
        code_index=get_index(),
    )

    assert resource.operation.retry_after_ms == 5_000


@pytest.mark.parametrize(
    ("age_seconds", "expected_ms"),
    [
        pytest.param(-5, OPERATION_SUBMIT_RETRY_AFTER_MS, id="clock-skew-floors"),
        pytest.param(0, OPERATION_SUBMIT_RETRY_AFTER_MS, id="new-floors"),
        pytest.param(6, OPERATION_SUBMIT_RETRY_AFTER_MS, id="floor-edge"),
        pytest.param(8, 2_000, id="just-above-the-floor"),
        pytest.param(20, 5_000, id="a-quarter-of-the-age"),
        pytest.param(32, OPERATION_POLL_MAX_MS, id="cap-edge"),
        pytest.param(3_600, OPERATION_POLL_MAX_MS, id="old-caps"),
    ],
)
@_SCOPE_RELEASE
def test_poll_interval_is_a_quarter_of_the_age_between_the_floor_and_the_cap(
    age_seconds: int, expected_ms: int
) -> None:
    operation = _operation(state="running")

    interval = poll_interval_ms(operation, now=_OP_NOW + timedelta(seconds=age_seconds))

    assert interval == expected_ms


@pytest.mark.parametrize(
    ("fails_first", "resubmit_after_s", "expected_ms"),
    [
        pytest.param(True, 3_600, OPERATION_SUBMIT_RETRY_AFTER_MS, id="restarted-build-floors"),
        pytest.param(False, 20, 5_000, id="join-keeps-the-running-builds-age"),
    ],
)
def test_a_resubmission_is_paced_from_its_current_submission(
    fails_first: bool, resubmit_after_s: int, expected_ms: int
) -> None:
    """A failed operation resubmitted an hour after its creation restarts its build, so its
    first 202 answers the floor. A resubmission that joins a running build keeps that build's
    age-derived wait."""
    now_box = {"t": _OP_NOW}
    store = LiveOperationStore(store=FakeOperationDatasetStore(), now=lambda: now_box["t"])
    submission = {
        "request_identity": {"input": {"spec_id": "spec_a"}},
        "options": _PARQUET_BUNDLE.model_dump(mode="json"),
        "coverage_stamp": "cov_stamp_1",
        "origin_catalogue_build_id": "fake-catalogue",
        "estimate": _DEFAULT_ESTIMATE,
    }
    created = store.create_or_get(**submission)
    assert store.claim(
        created.id, submission_count=0, lease_seconds=LEASE_SECONDS, final_delivery=True
    )
    if fails_first:
        assert store.fail(created.id, attempt=1, refusal_code="internal_error", retryable=True)
    now_box["t"] += timedelta(seconds=resubmit_after_s)

    resubmitted = store.create_or_get(**submission)
    resource = operation_submitted_resource(OperationSubmitted(operation=resubmitted))

    assert resubmitted.created_at == _OP_NOW
    assert resource.operation.retry_after_ms == expected_ms


@_SCOPE_RELEASE
def test_a_failed_operation_is_paced_at_the_floor_whatever_its_age() -> None:
    operation = _operation(state="failed")

    interval = poll_interval_ms(operation, now=_OP_NOW + timedelta(hours=1))

    assert interval == OPERATION_SUBMIT_RETRY_AFTER_MS


@pytest.mark.parametrize(
    ("retry_after_ms", "expected"),
    [
        pytest.param(1_500, {"Retry-After": "2"}, id="rounds-up"),
        pytest.param(2_000, {"Retry-After": "2"}, id="whole-second-stays"),
        pytest.param(2_001, {"Retry-After": "3"}, id="one-millisecond-over-rounds-up"),
        pytest.param(8_000, {"Retry-After": "8"}, id="cap"),
        pytest.param(None, {}, id="no-pacing-no-header"),
    ],
)
def test_retry_after_header_is_whole_seconds_rounded_up(
    retry_after_ms: int | None, expected: dict[str, str]
) -> None:
    envelope = OperationEnvelope(
        operation_id="op_1", status="pending", retry_after_ms=retry_after_ms
    )

    assert retry_after_headers(envelope) == expected


@_SCOPE_RELEASE
def test_failed_operation_refuses_operation_failed_at_the_registrys_own_status() -> None:
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore(
            {"op_1": _operation(state="failed", refusal_code="excel_limit")}
        ),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["retryable"] is False
    assert "excel_limit" in body["detail"]


@_SCOPE_RELEASE
def test_failed_operation_poll_names_its_stored_refusal_code_and_retryable_flag() -> None:
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore(
            {
                "op_1": _operation(
                    state="failed", refusal_code="default_facet_undefined", retryable=True
                )
            }
        ),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["retryable"] is True
    assert body["cause"] == {"code": "default_facet_undefined", "entities": [], "truncated": False}


_STORED_REFUSALS = {
    "facet_not_available": ProblemSpec(
        status=422,
        code="facet_not_available",
        retryable=False,
        detail="member dcid:sv_a has no facet in the requested unit; choose one of the listed",
        pointer="/input/scope/facets",
        alternatives=[Alternative(ref="top", label="Top")],
        truncated=True,
        issues=[
            ProblemIssue(
                pointer="/input/scope/facets/0",
                member="dcid:sv_a",
                axis="unit",
                alternatives=[
                    Alternative(ref="USD", label="US dollars"),
                    Alternative(ref="EUR", label="Euros"),
                ],
                truncated=False,
            )
        ],
        constraint_id="unit_required",
        headers={"Retry-After": "1"},
    ),
    "over_ceiling": ProblemSpec(
        status=422,
        code="over_ceiling",
        retryable=False,
        detail="the candidate window was crossed",
        ceiling_kind="candidate_window",
        count=4000,
        cap=4000,
    ),
}


def _poll_failed(refusal: ProblemSpec | None, *, refusal_code: str):
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=_FixedOperationStore(
            {"op_1": _operation(state="failed", refusal_code=refusal_code, refusal=refusal)}
        ),
    )
    return client.get("/api/datasets/operations/op_1")


@_SCOPE_RELEASE
def test_failed_operation_poll_carries_the_stored_refusals_detail_pointer_and_issues() -> None:
    stored = _STORED_REFUSALS["facet_not_available"]

    resp = _poll_failed(stored, refusal_code="facet_not_available")

    # The outer status, code and retryable flag are the operation's own.
    assert resp.status_code == 500
    assert "retry-after" not in resp.headers
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["type"] == "/codes/operation_failed"
    assert body["status"] == 500
    assert body["retryable"] is False
    assert body["cause"] == {"code": "facet_not_available", "entities": [], "truncated": False}
    assert body["detail"] == stored.detail
    assert body["pointer"] == "/input/scope/facets"
    assert body["alternatives"] == [{"ref": "top", "label": "Top"}]
    assert body["truncated"] is True
    assert body["issues"] == [
        {
            "pointer": "/input/scope/facets/0",
            "member": "dcid:sv_a",
            "axis": "unit",
            "alternatives": [
                {"ref": "USD", "label": "US dollars"},
                {"ref": "EUR", "label": "Euros"},
            ],
            "truncated": False,
        }
    ]
    assert body["constraint_id"] == "unit_required"


@_SCOPE_RELEASE
def test_failed_operation_poll_carries_the_stored_refusals_ceiling_fields() -> None:
    stored = _STORED_REFUSALS["over_ceiling"]

    resp = _poll_failed(stored, refusal_code="over_ceiling")

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["cause"]["code"] == "over_ceiling"
    assert body["detail"] == stored.detail
    assert (body["ceiling_kind"], body["count"], body["cap"]) == ("candidate_window", 4000, 4000)


@_SCOPE_RELEASE
def test_failed_operation_poll_keeps_the_stored_causes_entities_under_the_refusal_code() -> None:
    stored = ProblemSpec(
        status=422,
        code="rate_coverage_gap",
        retryable=False,
        detail="no rate covers two entities",
        cause=Cause(code="rate_missing", entities=["country/KEN@2020"], truncated=True),
    )

    resp = _poll_failed(stored, refusal_code="rate_coverage_gap")

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["cause"] == {
        "code": "rate_coverage_gap",
        "entities": ["country/KEN@2020"],
        "truncated": True,
    }


@pytest.mark.parametrize("corruption", [{"severity": "high"}, {"count": "many"}])
@_SCOPE_RELEASE
def test_failed_operation_poll_with_an_unparseable_stored_refusal_names_the_code_alone(
    corruption: dict[str, object],
) -> None:
    fake = FakeOperationDatasetStore()
    try:
        operation_store = LiveOperationStore(store=fake, now=lambda: _OP_NOW)
        op = operation_store.create_or_get(
            request_identity={"subject_id": "spec_a"},
            options={"format": "parquet"},
            coverage_stamp="cov_stamp_1",
            origin_catalogue_build_id="fake-catalogue",
            estimate=_DEFAULT_ESTIMATE,
        )
        operation_store.claim(op.id, submission_count=0, lease_seconds=1_500, final_delivery=False)
        stored = _STORED_REFUSALS["over_ceiling"]
        operation_store.fail(
            op.id, attempt=1, refusal_code="over_ceiling", retryable=False, refusal=stored
        )
        with fake.transaction() as tx:
            tx.execute(
                "UPDATE datasets.operation SET refusal = %s WHERE id = %s",
                ({**stored.to_canonical_data(), **corruption}, op.id),
            )
        client = make_client(
            registry=LiveSpecRegistry(store=FakeDatasetStore()), operation_store=operation_store
        )

        resp = client.get(f"/api/datasets/operations/{op.id}")
    finally:
        fake.close()

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["cause"] == {"code": "over_ceiling", "entities": [], "truncated": False}
    assert body["detail"] == f"operation {op.id!r} did not complete successfully: over_ceiling"
    assert "ceiling_kind" not in body


@_SCOPE_RELEASE
def test_failed_operation_poll_with_no_stored_refusal_names_the_code_alone() -> None:
    resp = _poll_failed(None, refusal_code="facet_not_available")

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["detail"] == "operation 'op_1' did not complete successfully: facet_not_available"
    assert body["cause"] == {"code": "facet_not_available", "entities": [], "truncated": False}
    assert not body.keys() & {"pointer", "alternatives", "issues", "constraint_id", "count"}


@_SCOPE_RELEASE
def test_failed_operation_poll_keeps_its_own_detail_when_the_stored_refusal_has_none() -> None:
    stored = ProblemSpec(status=404, code="spec_not_found", retryable=False)

    resp = _poll_failed(stored, refusal_code="spec_not_found")

    assert resp.status_code == 500
    body = resp.json()
    assert body["detail"] == "operation 'op_1' did not complete successfully: spec_not_found"
    assert body["cause"]["code"] == "spec_not_found"


_CONFIRMED_CURRENCY = {"served_from": "materialise", "confirmed_at": "2026-01-01T00:00:00+00:00"}
_EARLIER_COMPLETION = "2025-12-31T00:00:00+00:00"
_UNKNOWN_FAMILY_FIELDS = {"family_member_digest": None, "family_member_count": None}
# The stored version keeps its first mint's family, which a poll never states.
_FIRST_MINT_VERSION = _version(
    facts=facts_from_body(
        {
            **version_body("cv1"),
            "trace": {
                "family_member_digest": "f" * 64,
                "family_member_count": 9,
                "stub_candidates": ["dcid:Stub_A"],
            },
        }
    )
)


def _serving_basis() -> str:
    """The basis the poll serves under (`adapter.family_basis` of the test app's deps)."""
    return family_basis(SimpleNamespace(code_index=get_index(), materialiser_build=build_commit()))


def _basis_before_a_redeploy() -> str:
    """The basis a run resolved its family under before the graph release moved."""
    with bound_release(_redeployed()):
        return _serving_basis()


def _store_unavailable(*args: object, **kwargs: object) -> None:
    raise DatasetsStoreUnavailable("operation store unavailable")


class _UnwritableOperationStore(_FixedOperationStore):
    """A store whose reads answer and whose every write raises, as a store mid-fault does."""

    create_or_get = mark_dispatched = claim = progress = record_estimate = complete = fail = (
        release
    ) = abandon = fail_unservable_done = staticmethod(_store_unavailable)


def _delivery_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    return [
        fields
        for record in caplog.records
        if record.name == "dfo_apis.datasets.runtime.delivery"
        and (fields := getattr(record, JSON_FIELDS_ATTR, None))
    ]


def test_each_poll_of_a_done_operation_logs_a_line_under_its_own_caller_and_admission(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A poll that serves the done manifest is a read, so each caller's poll logs its own line,
    and nothing it does writes to the operation store. A poll of a pending row logs none."""
    artifact_store = FakeArtifactStore()
    location = _stored_rendering(artifact_store, _PARQUET_BUNDLE, data=b"a,b\n1,2\n")
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=settings_with(
            _SITE_SETTINGS,
            update={"caller": CallerSettings(caller_principal=SecretStr("website-secret"))},
        ),
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _FIRST_MINT_VERSION},
            locations={("spec_a", "cv1"): [location]},
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=NullVersionRecordWriter(),
        operation_store=_UnwritableOperationStore(
            {
                "op_done": _operation(
                    id="op_done", state="done", subject_id="spec_a", content_version="cv1"
                ),
                # Submitted now, so the poll finds it inside its deadline and writes nothing.
                "op_pending": _operation(
                    id="op_pending", state="pending", created_at=datetime.now(UTC)
                ),
            }
        ),
    )
    website = "ip:" + "ab" * 16
    conversation = "conversation:" + "cd" * 16
    vouched = {"x-dfo-caller-principal": "website-secret"}

    with caplog.at_level(logging.INFO, logger="dfo_apis.datasets.runtime.delivery"):
        polls = [
            client.get(
                "/api/datasets/operations/op_done",
                headers={**vouched, "x-dfo-caller": website, "X-DFO-Mint-Admission": "background"},
            ),
            client.get(
                "/api/datasets/operations/op_done",
                headers={**vouched, "x-dfo-caller": conversation},
            ),
        ]
        pending = client.get(
            "/api/datasets/operations/op_pending", headers={**vouched, "x-dfo-caller": website}
        )

    assert [poll.status_code for poll in polls] == [200, 200]
    assert pending.status_code == 200, pending.text
    assert pending.json()["operation"]["status"] == "pending"
    lines = _delivery_lines(caplog)
    assert [(line["door"], line["caller"], line["admission"]) for line in lines] == [
        ("operations", website, "background"),
        ("operations", conversation, "foreground"),
    ]
    for line in lines:
        assert (line["spec_id"], line["content_version"], line["rows_served"]) == (
            "spec_a",
            "cv1",
            0,
        )


@pytest.mark.parametrize(
    ("confirmed_at", "family", "currency"),
    [
        pytest.param(
            _CONFIRMED_AT,
            {
                "family_member_digest": "b" * 64,
                "family_member_count": 4,
                "confirmed_at": _CONFIRMED_CURRENCY["confirmed_at"],
                "basis": _serving_basis,
            },
            {
                **_CONFIRMED_CURRENCY,
                "family_member_digest": "b" * 64,
                "family_member_count": 4,
            },
            id="confirmed",
        ),
        # The graph release moved after the run completed, so its family may not hold now.
        pytest.param(
            _CONFIRMED_AT,
            {
                "family_member_digest": "b" * 64,
                "family_member_count": 4,
                "confirmed_at": _CONFIRMED_CURRENCY["confirmed_at"],
                "basis": _basis_before_a_redeploy,
            },
            {**_CONFIRMED_CURRENCY, **_UNKNOWN_FAMILY_FIELDS},
            id="release-moved-since-completion",
        ),
        pytest.param(
            _CONFIRMED_AT,
            {
                "family_member_digest": None,
                "family_member_count": None,
                "confirmed_at": _CONFIRMED_CURRENCY["confirmed_at"],
                "basis": _serving_basis,
            },
            {**_CONFIRMED_CURRENCY, "family_member_digest": None, "family_member_count": None},
            id="run-stating-no-family",
        ),
        # An older image reset the row and completed it again without writing the column, so
        # the family recorded at the earlier completion is left behind and stated unknown.
        pytest.param(
            _CONFIRMED_AT,
            {
                "family_member_digest": "b" * 64,
                "family_member_count": 4,
                "confirmed_at": _EARLIER_COMPLETION,
                "basis": _serving_basis,
            },
            {**_CONFIRMED_CURRENCY, **_UNKNOWN_FAMILY_FIELDS},
            id="family-of-an-earlier-completion",
        ),
        pytest.param(
            _CONFIRMED_AT,
            None,
            {**_CONFIRMED_CURRENCY, **_UNKNOWN_FAMILY_FIELDS},
            id="completed-before-families-were-recorded",
        ),
        pytest.param(
            None, None, _UNKNOWN_FAMILY_FIELDS, id="completed-by-an-image-recording-no-instant"
        ),
    ],
)
def test_done_operation_serves_the_manifest_with_a_freshly_signed_url_without_a_principal(
    confirmed_at: datetime | None, family: dict[str, object] | None, currency: dict[str, object]
) -> None:
    """A row the run completed states the run's currency and the family it served in place of
    the stored version's first-mint family (`Operation.family`). A row that recorded no family
    at its `confirmed_at` under the serving basis states the family unknown, with no stub
    candidates. A row family's `basis` is a function, called under the test's bound release."""
    if family is not None:
        family = {key: value() if callable(value) else value for key, value in family.items()}
    artifact_store = FakeArtifactStore()
    location = _stored_rendering(artifact_store, _PARQUET_BUNDLE, data=b"a,b\n1,2\n")
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _FIRST_MINT_VERSION},
            locations={("spec_a", "cv1"): [location]},
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=NullVersionRecordWriter(),
        operation_store=_FixedOperationStore(
            {
                "op_1": _operation(
                    state="done",
                    subject_id="spec_a",
                    content_version="cv1",
                    confirmed_at=confirmed_at,
                    family=family,
                )
            }
        ),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 200
    body = resp.json()
    assert body["operation"] == {"operation_id": "op_1", "status": "done"}
    assert "retry-after" not in resp.headers
    trace = body["manifest"]["trace"]
    stated = (
        "served_from",
        "confirmed_at",
        "family_member_digest",
        "family_member_count",
        "stub_candidates",
    )
    assert {key: trace[key] for key in stated if key in trace} == currency
    assert body["manifest"]["content_version"] == "cv1"
    assert body["manifest"]["definition"]["spec_id"] == "spec_a"
    assert len(body["manifest"]["artifacts"]) == 1
    assert body["manifest"]["artifacts"][0]["artifact_digest"] == location.artifact_digest
    assert "error" not in body


_WORKER_BUILD = "catalogue-the-worker-binds"


def test_a_worker_run_records_its_family_under_the_basis_the_poll_serves():
    """The worker binds the operation's catalogue and the served release around its run
    (`operations.worker_app`), and the API binds its own around the poll (`request_scope`).
    A family the run recorded under its bindings is the one the poll states, so neither side
    reads its basis outside its bindings. The test's ambient catalogue is another build."""
    assert current_catalogue().build_id != _WORKER_BUILD
    catalogue = FakeCatalogue(build_id=_WORKER_BUILD)
    operation_store = LiveOperationStore(store=FakeOperationDatasetStore())
    operation = operation_store.create_or_get(
        request_identity={"input": {"spec_id": "spec_a"}},
        options=_PARQUET_BUNDLE.model_dump(mode="json"),
        coverage_stamp="cov_1",
        origin_catalogue_build_id=_WORKER_BUILD,
        estimate=_DEFAULT_ESTIMATE,
    )
    served = StatedFamily(members=MemberFamily(digest="b" * 64, count=4))

    def run(*, operation, operation_store, **_) -> None:
        # The basis `run_operation` records: `family_basis` of the run's deps, in the run.
        basis = family_basis(
            SimpleNamespace(code_index=get_index(), materialiser_build=build_commit())
        )
        operation_store.complete(
            operation.id,
            attempt=operation.attempt_count,
            subject_id="spec_a",
            content_version="cv1",
            confirmed_at=_CONFIRMED_AT,
            family=served,
            basis=basis,
        )

    worker = _worker_client(
        operation_store=operation_store,
        run_in_thread=run,
        catalogue=fake_catalogue_service(catalogue),
    )
    ran = worker.post(
        _run_path(operation.id), json=_task_body(), headers={"Authorization": "Bearer t"}
    )
    assert ran.status_code == 200, ran.text
    artifact_store = FakeArtifactStore()
    location = _stored_rendering(artifact_store, _PARQUET_BUNDLE, data=b"a,b\n1,2\n")
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _FIRST_MINT_VERSION},
            locations={("spec_a", "cv1"): [location]},
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=NullVersionRecordWriter(),
        operation_store=operation_store,
        catalogue=fake_catalogue_service(catalogue),
    )

    polled = client.get(f"/api/datasets/operations/{operation.id}")

    assert polled.status_code == 200, polled.text
    trace = polled.json()["manifest"]["trace"]
    assert (trace["family_member_digest"], trace["family_member_count"]) == ("b" * 64, 4)


class _QuarantinedSpecReader(FakeSpecReader):
    def read_definition(self, spec_id: str, *, schema_version: int | None = None):
        raise IdentityQuarantined(subject_id=spec_id, id_kind="spec")


@pytest.mark.parametrize(
    "failure", ["spec_not_found", "snapshot_not_found", "snapshot_revoked", "identity_quarantined"]
)
@_SCOPE_RELEASE
def test_a_done_operation_whose_manifest_cannot_be_read_answers_internal_error(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Each snapshot failure of a done operation's subject answers the route's
    `internal_error`, classified by the door without the platform's fallback."""
    spec_reader = {
        "spec_not_found": FakeSpecReader(),
        "identity_quarantined": _QuarantinedSpecReader(),
    }.get(failure, FakeSpecReader(spec_ids=["spec_a"]))
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=spec_reader,
        snapshot_reader=FakeSnapshotReader(
            versions={} if failure == "snapshot_not_found" else {("spec_a", "cv1"): _version()},
            revocations=(
                {("spec_a", "cv1"): Revocation(reason=None, revoked_at=_OP_NOW)}
                if failure == "snapshot_revoked"
                else {}
            ),
        ),
        artifact_store=FakeArtifactStore(),
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=NullVersionRecordWriter(),
        operation_store=_FixedOperationStore(
            {"op_1": _operation(state="done", subject_id="spec_a", content_version="cv1")}
        ),
    )

    with caplog.at_level(logging.ERROR):
        resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 500, resp.text
    assert resp.json()["code"] == "internal_error"
    assert not [r for r in caplog.records if r.funcName == "_classify_and_envelope"]


# A site other than the test environment's, so a key derived under any other settings misses.
_SITE_SETTINGS = DatasetsBuildSettings(
    site=PublicSiteSettings(public_site_url="https://data.example.org")
)
_BARE_PARQUET = MintOptions(format="parquet", bundle=False)
_GROUPBY = MintOptions(
    format="parquet", bundle=False, groupby=GroupbyOptions(by=["stat_var"], op="sum")
)
_STATISTICS = {"statistics": "series"}
_MEDIA_TYPES = {"csv": "text/csv", "parquet": "application/vnd.apache.parquet"}


def _stored_rendering(
    artifact_store: FakeArtifactStore,
    options: MintOptions,
    *,
    data: bytes,
    enrichment_digest: str | None = None,
) -> StoredArtifactLocation:
    """A pinned location (so retention against the real clock never applies) stored under the
    rendering and key the mint links `options` under, rendered under `enrichment_digest`, which
    defaults to the serving code index's."""
    if enrichment_digest is None:
        enrichment_digest = get_index().enrichment_digest
    rendering = artifact_rendering(options, site=_SITE_SETTINGS.site)
    return _store_and_locate(
        artifact_store,
        data,
        tier=Tier.pinned,
        rendering=rendering,
        rendering_key=enriched_rendering_key(rendering, enrichment_digest),
        media_type="application/zip" if options.bundle else _MEDIA_TYPES[options.format],
    )


def _stored_statistics(artifact_store: FakeArtifactStore, *, data: bytes) -> StoredArtifactLocation:
    return _store_and_locate(
        artifact_store,
        data,
        tier=Tier.pinned,
        rendering=_STATISTICS,
        rendering_key=rendering_key(_STATISTICS),
        media_type="application/vnd.apache.parquet",
    )


class _NameRecordingWriter(NullVersionRecordWriter):
    def __init__(self) -> None:
        self.recorded: list[RenderingName] = []

    def record_rendering_names(self, names: Sequence[RenderingName]) -> None:
        self.recorded.extend(names)


@pytest.mark.parametrize(
    "renderings",
    [
        pytest.param((_BARE_PARQUET, _GROUPBY), id="bare-parquet-vs-groupby"),
        pytest.param((MintOptions(), _GROUPBY), id="bundle-vs-groupby"),
    ],
)
def test_a_done_operation_lists_only_its_own_rendering_and_statistics(
    renderings: tuple[MintOptions, ...],
) -> None:
    """#1172: two renderings and statistics stored under one `(subject_id, content_version)`.
    Each done operation's poll lists the artifacts of the rendering its request posted plus
    statistics, the list the synchronous mint answers with, and records the name of the data
    file it lists (`rendering_names`), so a file linked before names were recorded gains one."""
    artifact_store = FakeArtifactStore()
    names = _NameRecordingWriter()
    own: dict[int, set[str]] = {}
    locations: list[StoredArtifactLocation] = []
    for index, options in enumerate(renderings):
        stored = _stored_rendering(artifact_store, options, data=f"{index}".encode())
        own[index] = {stored.artifact_digest}
        locations.append(stored)
    statistics = _stored_statistics(artifact_store, data=b"stats")
    locations.append(statistics)
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): locations}
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=names,
        operation_store=_FixedOperationStore(
            {
                f"op_{index}": _operation(
                    id=f"op_{index}",
                    state="done",
                    subject_id="spec_a",
                    content_version="cv1",
                    options=options,
                )
                for index, options in enumerate(renderings)
            }
        ),
    )

    for index in own:
        names.recorded.clear()
        resp = client.get(f"/api/datasets/operations/op_{index}")

        assert resp.status_code == 200, resp.json()
        listed = {artifact["artifact_digest"] for artifact in resp.json()["manifest"]["artifacts"]}
        assert listed == own[index] | {statistics.artifact_digest}
        assert [name.artifact_digest or name.frame_version for name in names.recorded] == [
            next(iter(own[index])) if renderings[index].groupby is not None else "cv1"
        ]


@pytest.mark.parametrize(
    ("rendered_under", "status"),
    [
        pytest.param(lambda digest: digest, 200, id="current-digest"),
        pytest.param(lambda digest: f"{digest}-before-a-rotation", 500, id="older-digest"),
    ],
)
def test_a_done_operations_kind_column_file_is_served_only_under_the_current_digest(
    rendered_under, status: int
) -> None:
    """A rendering with a party-kind column is found under the key salted with the serving code
    index's digest; a file linked under an older digest is a rendering that is gone."""
    options = MintOptions(format="parquet", bundle=False, layout="frame", columns=["party_kind"])
    artifact_store = FakeArtifactStore()
    location = _stored_rendering(
        artifact_store,
        options,
        data=b"frame",
        enrichment_digest=rendered_under(get_index().enrichment_digest),
    )
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): [location]}
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=NullVersionRecordWriter(),
        operation_store=_FixedOperationStore(
            {
                "op_1": _operation(
                    state="done", subject_id="spec_a", content_version="cv1", options=options
                )
            }
        ),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == status, resp.text
    if status == 200:
        (listed,) = resp.json()["manifest"]["artifacts"]
        assert listed["artifact_digest"] == location.artifact_digest


def test_a_done_operation_whose_rendering_is_gone_fails_retryable_and_a_resubmit_resets_it() -> (
    None
):
    """Only another rendering is stored under the operation's version. The poll fails the row
    retryable `internal_error` and answers `operation_failed`, and a resubmit resets the row."""
    artifact_store = FakeArtifactStore()
    locations = [
        _stored_rendering(artifact_store, _GROUPBY, data=b"groupby"),
        _stored_statistics(artifact_store, data=b"stats"),
    ]
    operation_store = LiveOperationStore(store=FakeOperationDatasetStore(), now=lambda: _OP_NOW)
    submission = {
        "request_identity": {"input": {"spec_id": "spec_a"}},
        "options": _BARE_PARQUET.model_dump(mode="json"),
        "coverage_stamp": "cov_stamp_1",
        "origin_catalogue_build_id": "fake-catalogue",
        "estimate": _DEFAULT_ESTIMATE,
    }
    op = operation_store.create_or_get(**submission)
    assert (
        operation_store.claim(op.id, submission_count=0, lease_seconds=1_500, final_delivery=False)
        is not None
    )
    assert operation_store.complete(
        op.id,
        attempt=1,
        subject_id="spec_a",
        content_version="cv1",
        confirmed_at=_CONFIRMED_AT,
        family=UNKNOWN_FAMILY,
        basis=TEST_BASIS,
    )
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): locations}
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        version_writer=NullVersionRecordWriter(),
        operation_store=operation_store,
    )

    resp = client.get(f"/api/datasets/operations/{op.id}")

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "operation_failed"
    assert body["retryable"] is True
    assert body["cause"]["code"] == "internal_error"
    failed = operation_store.get(op.id)
    assert failed is not None
    assert (failed.state, failed.refusal_code, failed.retryable) == (
        "failed",
        "internal_error",
        True,
    )

    resubmitted = operation_store.create_or_get(**submission)

    assert resubmitted.id == op.id
    assert resubmitted.state == "pending"
    assert resubmitted.submission_count == 1


class _RacedOperationStore(_FixedOperationStore):
    """Reads a done row first, then `current`, as when a concurrent poll or resubmit moves the
    row before this poll's `fail_unservable_done`, which therefore returns `None`."""

    def __init__(self, done: Operation, current: Operation | None) -> None:
        super().__init__({})
        self._reads = [done, current]

    def get(self, id: str) -> Operation | None:
        return self._reads.pop(0)


@pytest.mark.parametrize(
    ("current", "status", "refusal_code"),
    [
        pytest.param(
            _operation(state="failed", refusal_code="upstream_unavailable", retryable=True),
            None,
            "upstream_unavailable",
            id="failed",
        ),
        pytest.param(_operation(state="pending"), "pending", None, id="pending"),
        pytest.param(_operation(state="running"), "running", None, id="running"),
        pytest.param(None, None, None, id="missing"),
        pytest.param(
            _operation(state="done", subject_id="spec_a", content_version="cv2"),
            None,
            "internal_error",
            id="done-again",
        ),
    ],
)
def test_a_poll_that_loses_the_demotion_race_answers_from_the_rows_current_state(
    current: Operation | None, status: str | None, refusal_code: str | None
) -> None:
    artifact_store = FakeArtifactStore()
    locations = [_stored_rendering(artifact_store, _GROUPBY, data=b"groupby")]
    done = _operation(
        state="done", subject_id="spec_a", content_version="cv1", options=_BARE_PARQUET
    )

    def _poll() -> OperationResource:
        return resolve_operation(
            operation_id=done.id,
            operation_store=_RacedOperationStore(done, current),
            task_client=None,
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=FakeSnapshotReader(
                versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): locations}
            ),
            now=lambda: _OP_NOW,
            settings=_SITE_SETTINGS,
            enrichment_digest=get_index().enrichment_digest,
            serving_basis=lambda: TEST_BASIS,
            version_writer=NullVersionRecordWriter(),
            deliver=lambda _manifest: None,
            code_index=get_index(),
        )

    if current is None:
        with pytest.raises(OperationNotFound):
            _poll()
    elif status is not None:
        assert _poll().operation.status == status
    else:
        with pytest.raises(OperationFailed) as excinfo:
            _poll()
        assert (excinfo.value.refusal_code, excinfo.value.retryable) == (refusal_code, True)


def _stale_operation_store(now_box: dict[str, datetime]) -> LiveOperationStore:
    return LiveOperationStore(store=FakeOperationDatasetStore(), now=lambda: now_box["t"])


def _create(operation_store: LiveOperationStore) -> Operation:
    return operation_store.create_or_get(
        request_identity={"input": {"spec_id": "spec_a"}},
        options={"format": "csv"},
        coverage_stamp="cov_stamp_1",
        origin_catalogue_build_id="fake-catalogue",
        estimate=Estimate(rows=1_000_000, requests=40),
    )


def _poll_at(operation_store: LiveOperationStore, operation_id: str, at: datetime):
    return resolve_operation(
        operation_id=operation_id,
        operation_store=operation_store,
        task_client=None,
        spec_reader=None,
        snapshot_reader=None,
        now=lambda: at,
        settings=DatasetsBuildSettings(),
        enrichment_digest=get_index().enrichment_digest,
        serving_basis=lambda: TEST_BASIS,
        version_writer=NullVersionRecordWriter(),
        deliver=lambda _manifest: None,
        code_index=get_index(),
    )


class TestAbandonedRun:
    """A poll fails a row nothing will finish: a running row whose lease ended with no later
    delivery due, and any unfinished row past the operation deadline."""

    def test_a_final_delivery_s_row_past_its_lease_fails_retryable_and_persists(self) -> None:
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        assert operation_store.claim(
            op.id, submission_count=0, lease_seconds=60, final_delivery=True
        )
        now_box["t"] = _OP_NOW + timedelta(seconds=61)

        with pytest.raises(OperationFailed) as excinfo:
            _poll_at(operation_store, op.id, now_box["t"])

        assert (excinfo.value.refusal_code, excinfo.value.retryable) == ("internal_error", True)
        stored = operation_store.get(op.id)
        assert stored is not None
        assert (stored.state, stored.refusal_code, stored.retryable) == (
            "failed",
            "internal_error",
            True,
        )

    def test_a_running_row_at_its_lease_end_still_reports_running(self) -> None:
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        assert operation_store.claim(
            op.id, submission_count=0, lease_seconds=60, final_delivery=False
        )
        now_box["t"] = _OP_NOW + timedelta(seconds=60)

        assert _poll_at(operation_store, op.id, now_box["t"]).operation.status == "running"
        assert operation_store.get(op.id).state == "running"

    def test_a_poll_past_the_lease_leaves_the_row_to_the_delivery_still_due(self) -> None:
        """The first delivery dies holding its claim. The queue's retry lands 1,680 s after it,
        past the 1,620 s lease, and a poll between the two leaves the row for it."""
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        assert operation_store.mark_dispatched(op.id, submission_count=0)
        claimed = operation_store.claim(
            op.id, submission_count=0, lease_seconds=LEASE_SECONDS, final_delivery=False
        )
        assert claimed is not None

        now_box["t"] = _OP_NOW + timedelta(seconds=LEASE_SECONDS + 1)
        assert _poll_at(operation_store, op.id, now_box["t"]).operation.status == "running"
        assert operation_store.get(op.id) == claimed

        now_box["t"] = _OP_NOW + timedelta(seconds=1_680)
        retried = operation_store.claim(
            op.id, submission_count=0, lease_seconds=LEASE_SECONDS, final_delivery=False
        )
        assert retried is not None
        assert (retried.state, retried.attempt_count) == ("running", 2)

    @pytest.mark.parametrize(
        "history", ["never-claimed", "released", "never-dispatched", "claimed-delivery-due"]
    )
    @pytest.mark.parametrize("past_deadline", [0, 1])
    def test_an_unfinished_row_past_the_operation_deadline_fails_retryable(
        self, history: str, past_deadline: int
    ) -> None:
        """The deadline runs from the dispatch, or from the submission when the task create
        never returned. It ends the wait of a pending row and of a running row whose lease
        ended with a later delivery due."""
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        if history != "never-dispatched":
            assert operation_store.mark_dispatched(op.id, submission_count=0)
        if history in ("released", "claimed-delivery-due"):
            assert operation_store.claim(
                op.id, submission_count=0, lease_seconds=60, final_delivery=False
            )
        if history == "released":
            assert operation_store.release(op.id, attempt=1)
        waiting = "running" if history == "claimed-delivery-due" else "pending"
        status = "failed" if past_deadline else waiting
        deadline = DatasetsBuildSettings().operation_deadline_seconds
        now_box["t"] = _OP_NOW + timedelta(seconds=deadline + past_deadline)

        if status == waiting:
            assert _poll_at(operation_store, op.id, now_box["t"]).operation.status == waiting
        else:
            with pytest.raises(OperationFailed) as excinfo:
                _poll_at(operation_store, op.id, now_box["t"])
            assert (excinfo.value.refusal_code, excinfo.value.retryable) == (
                "internal_error",
                True,
            )
        stored = operation_store.get(op.id)
        assert stored is not None and stored.state == status

    @pytest.mark.parametrize(("idle", "status"), [(0, "running"), (1, "failed")])
    def test_a_running_row_with_no_claim_time_ends_its_lease_when_its_heartbeat_stops(
        self, idle: int, status: str
    ) -> None:
        """An image that renewed its lease through `updated_at` and recorded no delivery
        claimed the row, so the row is abandoned once `updated_at` is `LEASE_SECONDS` old."""
        now_box = {"t": _OP_NOW}
        fake = FakeOperationDatasetStore()
        operation_store = LiveOperationStore(store=fake, now=lambda: now_box["t"])
        op = _create(operation_store)
        assert operation_store.claim(
            op.id, submission_count=0, lease_seconds=60, final_delivery=False
        )
        with fake.transaction() as tx:
            tx.execute(
                "UPDATE datasets.operation SET claimed_at = NULL, lease_seconds = NULL, "
                "final_delivery = NULL WHERE id = %s",
                (op.id,),
            )
        now_box["t"] = _OP_NOW + timedelta(seconds=LEASE_SECONDS + idle)

        if status == "running":
            assert _poll_at(operation_store, op.id, now_box["t"]).operation.status == "running"
        else:
            with pytest.raises(OperationFailed):
                _poll_at(operation_store, op.id, now_box["t"])
        stored = operation_store.get(op.id)
        assert stored is not None and stored.state == status


def test_capabilities_says_the_operation_envelope_is_active() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/capabilities")

    body = resp.json()
    assert body["operation_envelope_active"] is True
    assert body["caps"]["operation_retention_days"] > 0


def test_schema_route_carries_cache_headers() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/json-schema", headers={"accept-encoding": "identity"})

    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "public, max-age=300"
    assert resp.headers["vary"] == "Accept-Encoding, Origin"
    assert "etag" in resp.headers


def test_schema_route_serves_gzip_when_accepted() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/json-schema", headers={"accept-encoding": "gzip"})

    assert resp.status_code == 200
    assert resp.headers["content-encoding"] == "gzip"
    # httpx decodes `.content`. The `content-encoding` header confirms the gzip wire response.
    assert resp.content == JSONResponse(build_schema_document()).body


def test_schema_route_304s_on_if_none_match() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))
    etag = client.get("/api/datasets/json-schema", headers={"accept-encoding": "identity"}).headers[
        "etag"
    ]

    resp = client.get(
        "/api/datasets/json-schema",
        headers={"accept-encoding": "identity", "if-none-match": etag},
    )

    assert resp.status_code == 304
    assert resp.content == b""


def test_capabilities_route_carries_cache_headers() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))

    resp = client.get("/api/datasets/capabilities", headers={"accept-encoding": "identity"})

    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "public, max-age=300"
    assert resp.headers["vary"] == "Accept-Encoding, Origin"
    assert "etag" in resp.headers


def test_capabilities_route_serves_gzip_when_accepted() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))
    expected = JSONResponse(
        build_capabilities(
            capability_version=DATASETS_CAPABILITY_VERSION,
            build=build_commit(),
            code_index_stamp=get_index().stamp,
            exported_at=current_release().exported_at,
            declarations=get_index().declarations,
            settings=DatasetsBuildSettings(),
        ).model_dump(mode="json")
    ).body

    resp = client.get("/api/datasets/capabilities", headers={"accept-encoding": "gzip"})

    assert resp.status_code == 200
    assert resp.headers["content-encoding"] == "gzip"
    assert resp.content == expected


def test_capabilities_route_304s_on_if_none_match() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))
    etag = client.get(
        "/api/datasets/capabilities", headers={"accept-encoding": "identity"}
    ).headers["etag"]

    resp = client.get(
        "/api/datasets/capabilities",
        headers={"accept-encoding": "identity", "if-none-match": etag},
    )

    assert resp.status_code == 304
    assert resp.content == b""


def test_capabilities_route_identity_bytes_match_the_builder() -> None:
    client = make_client(registry=LiveSpecRegistry(store=FakeDatasetStore()))
    expected = JSONResponse(
        build_capabilities(
            capability_version=DATASETS_CAPABILITY_VERSION,
            build=build_commit(),
            code_index_stamp=get_index().stamp,
            exported_at=current_release().exported_at,
            declarations=get_index().declarations,
            settings=DatasetsBuildSettings(),
        ).model_dump(mode="json")
    ).body

    resp = client.get("/api/datasets/capabilities", headers={"accept-encoding": "identity"})

    assert resp.content == expected


def test_schema_document_not_built_when_the_route_is_gated_off(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "dfo_apis.datasets.doors.meta.build_schema_document",
        lambda: calls.append(1) or {},
    )
    monkeypatch.setattr("dfo_apis.datasets.doors.meta.SCHEMA_ROUTE_LIVE", False)

    build_meta_door(deps=fake_deps_cell(), settings=DatasetsBuildSettings.from_env())

    assert calls == []


class _RaisingTaskClient:
    def __init__(self) -> None:
        self.calls = 0

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        self.calls += 1
        raise TimeoutError("create_task deadline exceeded")


def _poll(
    operation_store: LiveOperationStore,
    operation_id: str,
    task_client,
    now_box: dict[str, datetime],
) -> OperationResource:
    return resolve_operation(
        operation_id=operation_id,
        operation_store=operation_store,
        task_client=task_client,
        spec_reader=None,
        snapshot_reader=None,
        now=lambda: now_box["t"],
        settings=DatasetsBuildSettings(),
        enrichment_digest=get_index().enrichment_digest,
        serving_basis=lambda: TEST_BASIS,
        version_writer=NullVersionRecordWriter(),
        deliver=lambda _manifest: None,
        code_index=get_index(),
    )


class TestPollEnqueueRecovery:
    """A poll creates the task for an undispatched pending row past the recovery window."""

    def test_a_poll_recovers_an_undispatched_row_only_past_the_window(self) -> None:
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        task_client = FakeTaskClient()

        now_box["t"] = _OP_NOW + timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)
        assert _poll(operation_store, op.id, task_client, now_box).operation.status == "pending"
        assert task_client.enqueued == []

        now_box["t"] += timedelta(seconds=1)
        assert _poll(operation_store, op.id, task_client, now_box).operation.status == "pending"
        assert task_client.enqueued == [(op.id, 0)]
        stored = operation_store.get(op.id)
        assert stored is not None and stored.dispatched_at == now_box["t"]

    def test_a_poll_never_recreates_a_recorded_dispatch(self) -> None:
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        assert operation_store.mark_dispatched(op.id, submission_count=0) is not None
        task_client = FakeTaskClient()

        now_box["t"] += timedelta(hours=2)
        _poll(operation_store, op.id, task_client, now_box)

        assert task_client.enqueued == []

    def test_an_enqueue_failure_on_a_poll_still_answers_the_poll(self) -> None:
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        task_client = _RaisingTaskClient()
        now_box["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)

        resource = _poll(operation_store, op.id, task_client, now_box)

        assert task_client.calls == 1
        assert resource.operation.status == "pending"
        stored = operation_store.get(op.id)
        assert stored is not None and stored.dispatched_at is None

    def test_polls_in_one_recovery_interval_retry_the_create_once(self) -> None:
        """Every poll past the window claims the retry first, so polls in one interval, and the
        reads that share the row, make one create between them."""
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        task_client = _RaisingTaskClient()
        now_box["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)

        for _ in range(3):
            _poll(operation_store, op.id, task_client, now_box)
            now_box["t"] += timedelta(seconds=1)

        assert task_client.calls == 1
        assert (
            operation_store.claim_dispatch_retry(
                op.id,
                submission_count=0,
                retry_after=timedelta(seconds=ENQUEUE_RECOVERY_SECONDS),
            )
            is None
        )
        now_box["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)
        _poll(operation_store, op.id, task_client, now_box)
        assert task_client.calls == 2

    @pytest.mark.parametrize(
        ("lease_left", "status"),
        [pytest.param(30, "running", id="lease_live"), pytest.param(-5, "failed", id="abandoned")],
    )
    def test_a_poll_judges_the_row_on_the_stores_clock_whatever_its_own(
        self, lease_left: int, status: str
    ) -> None:
        """A poll judges a claim's lease at the instant the store read the row, so an instance
        whose clock is 35 s ahead or behind gives the verdict an instance in step gives."""

        def poll(skew: timedelta) -> str:
            store_box = {"t": _OP_NOW}
            operation_store = _stale_operation_store(store_box)
            op = _create(operation_store)
            assert operation_store.mark_dispatched(op.id, submission_count=0)
            assert operation_store.claim(
                op.id, submission_count=0, lease_seconds=60, final_delivery=True
            )
            store_box["t"] += timedelta(seconds=60 - lease_left)
            door_clock = {"t": store_box["t"] + skew}
            try:
                return _poll(operation_store, op.id, FakeTaskClient(), door_clock).operation.status
            except OperationFailed:
                return "failed"

        verdicts = [poll(timedelta(seconds=skew)) for skew in (0, 35, -35)]

        assert verdicts == [status] * 3

    def test_a_poll_paces_the_row_it_answers_at_that_rows_own_read(self) -> None:
        """The poll reads the row 31 s after submission, claims its lost create 10 s later and
        records the dispatch 10 s after that: it answers the recorded row, paced from its age
        when the store recorded it."""
        database = {"t": _OP_NOW, "step": timedelta(0)}

        def clock() -> datetime:
            now = database["t"]
            database["t"] = now + database["step"]
            return now

        operation_store = LiveOperationStore(store=FakeOperationDatasetStore(clock=clock))
        op = _create(operation_store)
        database["t"] = _OP_NOW + timedelta(seconds=31)
        database["step"] = timedelta(seconds=10)
        task_client = FakeTaskClient()

        resource = _poll(operation_store, op.id, task_client, {"t": _OP_NOW})

        assert task_client.enqueued == [(op.id, 0)]
        assert resource.operation.retry_after_ms == poll_interval_ms(
            op, now=_OP_NOW + timedelta(seconds=51)
        )
        assert resource.operation.retry_after_ms != poll_interval_ms(
            op, now=_OP_NOW + timedelta(seconds=31)
        )

    def test_a_poll_answers_progress_when_the_retry_claim_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The store fails the claim of a lost create's retry: the poll still answers the row's
        progress, and a later poll retries the create."""
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        now_box["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)

        def unavailable(*_args: object, **_kwargs: object) -> None:
            raise DatasetsStoreUnavailable("claiming the task create retry failed")

        monkeypatch.setattr(operation_store, "claim_dispatch_retry", unavailable)
        task_client = FakeTaskClient()

        resource = _poll(operation_store, op.id, task_client, now_box)

        assert resource.operation.status == "pending"
        assert resource.operation.retry_after_ms is not None
        assert task_client.enqueued == []

    def test_a_running_operation_is_never_dispatched_by_a_poll(self) -> None:
        now_box = {"t": _OP_NOW}
        operation_store = _stale_operation_store(now_box)
        op = _create(operation_store)
        assert operation_store.claim(
            op.id, submission_count=0, lease_seconds=600, final_delivery=False
        )
        task_client = FakeTaskClient()
        now_box["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)

        resource = _poll(operation_store, op.id, task_client, now_box)

        assert resource.operation.status == "running"
        assert task_client.enqueued == []


@_SCOPE_RELEASE
def test_the_composed_poll_route_reconciles_through_the_surfaces_task_client() -> None:
    # Submitted past the recovery interval before the poll, so the enqueue is overdue.
    now_box = {"t": _OP_NOW}
    operation_store = LiveOperationStore(
        store=FakeOperationDatasetStore(), now=lambda: now_box["t"]
    )
    op = operation_store.create_or_get(
        request_identity={"input": {"spec_id": "spec_a"}},
        options={"format": "csv"},
        coverage_stamp="cov_stamp_1",
        origin_catalogue_build_id="fake-catalogue",
        estimate=Estimate(rows=1_000_000, requests=40),
    )
    task_client = FakeTaskClient()
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        operation_store=operation_store,
        task_client=task_client,
    )
    now_box["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)

    resp = client.get(f"/api/datasets/operations/{op.id}")

    assert resp.status_code == 200
    assert resp.json()["operation"]["status"] == "pending"
    assert task_client.enqueued == [(op.id, 0)]
