"""The meta door serves health, schema, capabilities, and operation polling.

Its static routes mount before other doors. Subject routes accept only `spec_`
ids, which occupy a separate route shape.

`GET /api/datasets/operations/{operation_id}` reads `datasets.operation`.
Unknown ids return `operation_not_found` (404). Pending and running operations
return progress (200), with rows written against the estimate. Failed operations
return `operation_failed` (500) as RFC 9457 problem details, with the stored
refusal code in `cause.code`. A deterministic failure also stores the refusal the
worker classified, and the body carries its detail, pointer, alternatives, issues,
ceiling fields and cause entities, as `GET /api/datasets/{id}` renders them for
the same failure.
A done operation returns the mint manifest narrowed to the rendering its request
posted, each artifact under its stable download link. The rendering keys are
`resolved_rendering_keys` of the row's stored `options` under this service's site
settings, the keys the synchronous definition door narrows by, so the poll lists
that rendering's artifact plus statistics artifacts, as the synchronous mint does.
Its `trace` carries `served_from: materialise` and the `confirmed_at` the row
recorded at completion, the currency pair a synchronous mint that materialised
reports, and the family fields the run served (`Operation.family`) in place of the
stored version's, or the family stated unknown when the row recorded none at its
`confirmed_at` under the serving basis (`adapter.family_basis`). A row an image
recording no `confirmed_at` completed carries neither currency field and states the
family unknown.
When the snapshot lists no artifact under that key (a bundle the worker could not
link, a bundle of a superseded rendition, an expired working-tier artifact), the
poll calls `OperationStore.fail_unservable_done` and answers retryable
`operation_failed` with `cause.code` `internal_error`. A resubmit resets the row and
re-runs it. Other snapshot errors keep their `datasets.snapshot` wire codes, so this
route maps a revoked version and an unknown version to the platform's `internal_error`
catch-all, as it does stored options that fail
`MintOptions` validation.

Before a done poll answers, it records the frame name of each data file the manifest lists
(`rendering_names.record_rendering_names`), as the synchronous mint does, so a file linked before
`datasets.rendering_name` existed gains its name. A failed write answers
`datasets_store_unavailable` (503), retryable.

The operations poll checks no caller, as the public mint and snapshot reads
check none.

A poll of an abandoned row calls `OperationStore.abandon`, fenced on the attempt it read, and
answers the retryable `operation_failed` with `cause.code` `internal_error`; a resubmit resets
the row under a new task. A lease that has ended (`claimed_at + lease_seconds` before now) means
the attempt has stopped owning the row. The row is abandoned (`Operation.abandoned`) only when
nothing will finish it:

- `running` with its lease ended, claimed by the task's final delivery (`final_delivery` true),
  so no delivery is left;
- `running` with no `claimed_at` and an `updated_at` `LEASE_SECONDS` old, so the earlier image
  that claimed it and renewed its lease through `updated_at` has stopped, and the row records
  no delivery to wait for;
- `running` with its lease ended, claimed by an earlier delivery (`final_delivery` false), or
  `pending`, once `operation_deadline_seconds` have passed since its dispatch, or its submission
  when no dispatch is recorded.

A `running` row whose lease has ended while a later delivery is due polls as `running`, and the
poll writes nothing: the task's next delivery claims the row.

A poll of a `pending` row whose submission records no dispatch recovers the enqueue once the row
has waited `ENQUEUE_RECOVERY_SECONDS`: it claims the retry in the store
(`claim_dispatch_retry`), which one poll or read per interval wins across instances, and
`dispatch_if_due` creates the task again under the same name, `AlreadyExists` counting as
success, and records `dispatched_at`. A failed create is logged, and a poll past the next
interval tries again.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Path, Request, Response
from fastapi.responses import JSONResponse

from code_index.query import CodeIndex
from code_index.shared import per_index_read
from dataset_store.clock import Clock
from dataset_store.snapshot import SnapshotNotFound, SnapshotReader, SnapshotRevoked
from datasets_api.adapter import family_basis
from datasets_api.backpressure import Backpressure
from datasets_api.capabilities import Capabilities, build_capabilities
from datasets_api.codes_snapshot import (
    SpecNotFound,
)
from datasets_api.config import (
    DatasetsBuildSettings,
)
from datasets_api.current import served_trace
from datasets_api.delivery import record_manifest
from datasets_api.deps import DepsCell, index_source
from datasets_api.doors.snapshot import read_snapshot_manifest
from datasets_api.headers import no_store_headers
from datasets_api.manifest_models import Manifest
from datasets_api.mint_models import MintOptions
from datasets_api.move_facts import serving_facts_stamp
from datasets_api.operation_store import (
    Operation,
    OperationBacklogFull,
    OperationStore,
)
from datasets_api.operations.dispatch import claim_and_dispatch
from datasets_api.operations.submit import poll_interval_ms, retry_after_headers
from datasets_api.operations.task_client import (
    TaskClient,
)
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.render import (
    is_statistics_rendering,
    rendition_token,
    resolved_rendering_keys,
)
from datasets_api.rendering_names import record_rendering_names
from datasets_api.retention import with_retention
from datasets_api.schema import (
    OperationEnvelope,
    OperationProgress,
    OperationResource,
    build_schema_document,
    schema_document_response_schema,
)
from datasets_api.timings import door_call, run_with_timings
from datasets_api.version import DATASETS_CAPABILITY_VERSION
from datasets_api.versions import VersionRecordWriter
from dfo_platform import HealthResponse, ProblemSpec, health_response
from dfo_platform.build import build_commit
from dfo_platform.doors import DoorContribution, path_registry_endpoints
from dfo_platform.problem import PROBLEM_JSON, Cause, Refusal
from dfo_platform.static_response import FrozenJSON, freeze_public_json
from graph_release.context import current_release
from materialise.trace import family_stated_at, with_family
from spec_registry import IdentityQuarantined
from spec_registry.reader import SpecReader

logger = logging.getLogger(__name__)


class OperationNotFound(Refusal):
    """An unknown operation id. Maps to non-retryable `operation_not_found` (404)."""

    code = "operation_not_found"

    def __init__(self, *, operation_id: str) -> None:
        self.operation_id = operation_id
        super().__init__(f"no operation exists with id {operation_id!r}")


class OperationFailed(Exception):
    """A failed operation. Maps to `operation_failed` (500) with the stored refusal code as
    `cause.code` and the stored `retryable` flag. `refusal` is the classified refusal a
    deterministic failure stored, whose detail, pointer, alternatives, issues, ceiling fields
    and cause entities the problem body carries. Without one the detail names the refusal
    code alone."""

    def __init__(
        self,
        *,
        operation_id: str,
        refusal_code: str | None,
        retryable: bool | None = None,
        refusal: ProblemSpec | None = None,
    ) -> None:
        self.operation_id = operation_id
        self.refusal_code = refusal_code
        self.retryable = bool(retryable)
        self.refusal = refusal
        detail = f"operation {operation_id!r} did not complete successfully"
        if refusal_code is not None:
            detail = f"{detail}: {refusal_code}"
        super().__init__(detail)


class OperationBackpressure(Backpressure):
    """A full operations-read semaphore maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the operations door is at its concurrent-read capacity right now; retry"


def classify_meta_exception(exc: BaseException) -> ProblemSpec | None:
    """Map a failed operation, replaying its stored refusal, then any refusal. Return `None` for
    every other type."""
    if isinstance(exc, OperationFailed):
        problem = ProblemSpec(
            status=500,
            code="operation_failed",
            detail=str(exc),
            retryable=exc.retryable,
            cause=None if exc.refusal_code is None else Cause(code=exc.refusal_code),
        )
        stored = exc.refusal
        if stored is None:
            return problem
        # The status, code and retryable flag stay the operation's. The stored refusal's code
        # is `cause.code`, beside the entities its own cause names. Its status and its own
        # cause code are not rendered.
        cause = problem.cause
        if cause is not None and stored.cause is not None:
            cause = cause.model_copy(
                update={"entities": stored.cause.entities, "truncated": stored.cause.truncated}
            )
        return problem._replace(
            cause=cause,
            detail=stored.detail if stored.detail is not None else problem.detail,
            pointer=stored.pointer,
            alternatives=stored.alternatives,
            truncated=stored.truncated,
            issues=stored.issues,
            constraint_id=stored.constraint_id,
            ceiling_kind=stored.ceiling_kind,
            count=stored.count,
            cap=stored.cap,
        )
    return classify_datasets_refusal(exc)


SCHEMA_ROUTE_LIVE = True
"""Whether `GET /api/datasets/json-schema` is mounted on this deployment. The
schemas it serves carry `$id`s that are immutable once published."""


def _load_done_manifest(
    *,
    operation: Operation,
    spec_reader: SpecReader,
    snapshot_reader: SnapshotReader,
    now: Clock,
    settings: DatasetsBuildSettings,
    enrichment_digest: str,
    code_index: CodeIndex,
    serving_basis: Callable[[], str],
    move_facts_stamp: str | None = None,
) -> Manifest | None:
    """The done operation's manifest, narrowed to the rendering its request posted.

    Its `trace` carries the currency pair a synchronous mint that materialised reports:
    `served_from: materialise` and the `confirmed_at` the row recorded, with the member family
    the row recorded in place of the stored version's while it was recorded at that
    `confirmed_at` under the basis `serving_basis` returns (`adapter.family_basis`), read only
    for a done row, and the family stated unknown otherwise
    (`materialise.trace.family_stated_at`). It carries the version's `retention`
    (`datasets_api.retention`).

    The rendering keys are `resolved_rendering_keys` of the row's `options` under this
    service's `settings.site` and the serving code index's `enrichment_digest`, the keys the
    synchronous definition door narrows by. A kind-column file linked under an older digest
    matches none of them. The read lists that rendering's artifact plus statistics artifacts.
    Returns `None` when it lists no artifact other than statistics, as for a bundle the worker
    could not link, a bundle of a superseded rendition or an expired working-tier artifact.

    Stored options that fail `MintOptions` validation raise `ValidationError`, and snapshot
    failures raise `RuntimeError`. This route maps both to `internal_error`.
    """
    assert operation.subject_id is not None and operation.content_version is not None
    # The worker resolved any default enrichment against the version it built.
    keys = resolved_rendering_keys(
        MintOptions.model_validate(operation.options),
        site=settings.site,
        enrichment_digest=enrichment_digest,
    )
    try:
        manifest = read_snapshot_manifest(
            id=operation.subject_id,
            content_version=operation.content_version,
            spec_reader=spec_reader,
            snapshot_reader=snapshot_reader,
            now=now,
            settings=settings,
            rendering_keys=keys,
            enrichment_digest=enrichment_digest,
            move_facts_stamp=move_facts_stamp,
            code_index=code_index,
        )
    except (
        SpecNotFound,
        SnapshotNotFound,
        SnapshotRevoked,
        IdentityQuarantined,
    ) as exc:
        # Snapshot failures map to this route's `internal_error` catch-all.
        logger.error(
            "Datasets operations door: operation %r is done (subject_id=%r, "
            "content_version=%r) but its own manifest could not be re-read: %r",
            operation.id,
            operation.subject_id,
            operation.content_version,
            exc,
        )
        raise RuntimeError(
            f"operation {operation.id!r} completed but its own manifest is no longer servable"
        ) from exc
    if not any(not is_statistics_rendering(artifact.rendering) for artifact in manifest.artifacts):
        logger.warning(
            "Datasets operations door: operation %r is done (subject_id=%r, "
            "content_version=%r) but the snapshot lists no artifact under its rendering "
            "keys %r at rendition %r",
            operation.id,
            operation.subject_id,
            operation.content_version,
            keys(manifest),
            rendition_token(settings.site),
        )
        return None
    manifest = with_retention(
        manifest, subject_id=operation.subject_id, reader=snapshot_reader, now=now()
    )
    stated = family_stated_at(
        operation.family, confirmed_at=operation.confirmed_at, basis=serving_basis()
    )
    trace = with_family(manifest.trace, stated)
    if operation.confirmed_at is not None:
        trace = served_trace(trace, served_from="materialise", confirmed_at=operation.confirmed_at)
    return manifest.model_copy(update={"trace": trace})


def _failed(operation: Operation) -> OperationFailed:
    return OperationFailed(
        operation_id=operation.id,
        refusal_code=operation.refusal_code,
        retryable=operation.retryable,
        refusal=operation.refusal,
    )


def _progress(operation: Operation, *, now: datetime) -> OperationResource:
    return OperationResource(
        operation=OperationEnvelope(
            operation_id=operation.id,
            status=operation.state,
            poll=f"/api/datasets/operations/{operation.id}",
            retry_after_ms=poll_interval_ms(operation, now=now),
            progress=OperationProgress(
                rows_written=operation.rows_written,
                estimate_rows=operation.estimate.rows,
            ),
        )
    )


def _resolve_operation(
    *,
    operation_id: str,
    operation_store: OperationStore | None,
    task_client: TaskClient | None,
    spec_reader: SpecReader | None,
    snapshot_reader: SnapshotReader | None,
    now: Clock,
    settings: DatasetsBuildSettings,
    enrichment_digest: str,
    code_index: CodeIndex,
    serving_basis: Callable[[], str],
    version_writer: VersionRecordWriter,
    move_facts_stamp: str | None = None,
) -> OperationResource:
    if operation_store is None:
        # Requests before lifespan setup follow the unknown-id path.
        raise OperationNotFound(operation_id=operation_id)
    operation = operation_store.get(operation_id)
    if operation is None:
        raise OperationNotFound(operation_id=operation_id)
    # Each row is judged on the store's clock when the store read it (`Operation.read_at`),
    # the clock that stamped it, so a poll on an instance whose clock is skewed answers as every
    # other.
    if operation.abandoned(
        operation.read_at, deadline=timedelta(seconds=settings.operation_deadline_seconds)
    ):
        operation = operation_store.abandon(
            operation.id, attempt=operation.attempt_count
        ) or operation_store.get(operation_id)
        if operation is None:
            raise OperationNotFound(operation_id=operation_id)
    if task_client is not None:
        # One caller per recovery interval retries a lost create, across polls and the reads
        # that share the row (`operations.head_check`), so the claim goes first.
        retried = claim_and_dispatch(
            operation, operation_store=operation_store, task_client=task_client
        )
        if retried is not None:
            operation = retried

    if operation.state in ("pending", "running"):
        return _progress(operation, now=operation.read_at)
    if operation.state == "failed":
        raise _failed(operation)

    if spec_reader is None or snapshot_reader is None:
        # Lifespan supplies the readers the done manifest is read through.
        raise RuntimeError(
            f"operation {operation.id!r} is done but this door holds no live "
            "spec_reader/snapshot_reader to read its manifest"
        )
    manifest = _load_done_manifest(
        operation=operation,
        spec_reader=spec_reader,
        snapshot_reader=snapshot_reader,
        now=now,
        settings=settings,
        enrichment_digest=enrichment_digest,
        code_index=code_index,
        serving_basis=serving_basis,
        move_facts_stamp=move_facts_stamp,
    )
    if manifest is not None:
        # The repair the mint door makes for a mint answered at once: a file linked before
        # `datasets.rendering_name` existed gains its name when a poll lists it.
        record_rendering_names(manifest, writer=version_writer)
        # A mint answered 202 logs nothing, so each poll that serves the manifest logs a line
        # under its own caller, as a manifest read does.
        record_manifest(manifest)
        return OperationResource(
            operation=OperationEnvelope(operation_id=operation.id, status="done"),
            manifest=manifest.model_dump(mode="json", exclude_none=True),
        )

    # The rendering is gone: fail the row retryable so a resubmit re-runs it.
    failed = operation_store.fail_unservable_done(operation.id, attempt=operation.attempt_count)
    if failed is not None:
        raise _failed(failed)
    # A concurrent poll or resubmit moved the row first. Answer from its current state.
    current = operation_store.get(operation.id)
    if current is None:
        raise OperationNotFound(operation_id=operation.id)
    if current.state in ("pending", "running"):
        return _progress(current, now=current.read_at)
    if current.state == "failed":
        raise _failed(current)
    # Done again after a resubmit re-ran it: the next poll reads the new completion.
    raise OperationFailed(operation_id=operation.id, refusal_code="internal_error", retryable=True)


def build_meta_door(
    *, deps: DepsCell, settings: DatasetsBuildSettings, code_index: CodeIndex | None = None
) -> DoorContribution:
    """Build the meta door over the surface's dependency cell. `settings` sets the published
    capability limits. The capabilities document reads the serving code index as a request
    does (`datasets_api.deps.index_source`): `code_index` when given, else `get_index()`. It
    reads no lifespan dependency, so it answers before the lifespan opens them. Operation
    polls run on the read executor.
    """
    router = APIRouter()
    serving_index = index_source(code_index)

    @router.get(
        "/api/datasets/healthz",
        response_model=HealthResponse,
        summary="Check the Datasets API is up",
        description=(
            "Return the service status, the commit the service was built from, and the "
            "capability version of the Datasets API. Compare `capability_version` with the "
            "value in `GET /api/datasets/capabilities` to see whether the capability set has "
            "changed."
        ),
        response_description="The service status, build commit and capability version.",
    )
    async def get_health() -> HealthResponse:
        return health_response(capability_version=DATASETS_CAPABILITY_VERSION)

    if SCHEMA_ROUTE_LIVE:
        schema_document = freeze_public_json(build_schema_document(), max_age=300)

        @router.get(
            "/api/datasets/json-schema",
            summary="Get the Datasets JSON Schema",
            description=(
                "Return the JSON Schema of each Datasets request and response body (mint, "
                "register, options, members, pin, operation, description values and problem "
                "details), with the path of the capabilities document under `capabilities`. "
                "The schemas change only when the contract changes. Use "
                "`GET /api/datasets/capabilities` for the limits and options a deployment "
                "sets. Clients can cache the response for five minutes."
            ),
            response_description="The Datasets JSON Schema document.",
            responses={
                200: {
                    "content": {"application/json": {"schema": schema_document_response_schema()}}
                }
            },
        )
        async def get_json_schema(request: Request) -> Response:
            return schema_document.respond(request)

    @per_index_read
    def capabilities_document(index: CodeIndex) -> FrozenJSON:
        payload = build_capabilities(
            capability_version=DATASETS_CAPABILITY_VERSION,
            build=build_commit(),
            code_index_stamp=index.stamp,
            exported_at=current_release().exported_at,
            declarations=index.declarations,
            settings=settings,
        )
        return freeze_public_json(payload.model_dump(mode="json"), max_age=300)

    # Built at construction, so a build failure stops startup.
    capabilities_document(serving_index())

    @router.get(
        "/api/datasets/capabilities",
        response_model=Capabilities,
        summary="Get the Datasets capabilities",
        description=(
            "Return what this deployment of the Datasets API accepts and enforces: the "
            "request kinds, output formats and enrichments it serves, the row and request "
            "budgets that decide whether a build runs inline or as a background operation, "
            "the pivot and groupby caps, and how long an operation stays pollable. Read it "
            "before a large request to see whether the request will run inline (`200`), run "
            "in the background (`202`), or be refused with code `over_ceiling` (`422`). The "
            "document carries a `capability_version` token that changes when the capability "
            "set changes. Clients can cache the response for five minutes."
        ),
        response_description="The deployment's capabilities document.",
    )
    async def get_capabilities(request: Request) -> Response:
        # The document carries the serving code index's stamp and the bound release's read
        # time, so it is frozen per index and read time.
        return capabilities_document(serving_index()).respond(request)

    @router.get(
        "/api/datasets/operations/{operation_id}",
        response_model=OperationResource,
        summary="Poll a background operation",
        description=(
            "Return the state of a build that `POST /api/datasets` or "
            "`GET /api/datasets/{id}` accepted with `202`. A `pending` or `running` "
            "operation returns its progress and `retry_after_ms`; wait that long before the "
            "next poll. A `done` operation returns the manifest beside the `operation` "
            "object, with each artifact under its download link. A response is never cached.\n\n"
            "A finished operation stays pollable for the retention period that "
            "`GET /api/datasets/capabilities` publishes as `operation_retention_days`. An "
            "unknown or expired id answers `404` with code `operation_not_found`. A failed "
            "operation answers `500` with code `operation_failed`, and `cause.code` holds "
            "the reason. A retryable failure can be fixed by posting the request again, "
            "which restarts the build."
        ),
        response_description="The operation's progress, or the manifest of a finished build.",
        responses={
            404: {
                "description": "Operation not found",
                "content": {
                    PROBLEM_JSON: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}
                },
            },
            500: {
                "description": "The operation ran and did not complete successfully",
                "content": {
                    PROBLEM_JSON: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}
                },
            },
        },
    )
    async def get_operation(
        operation_id: Annotated[
            str,
            Path(
                description="the id from `operation.operation_id` in the `202` response that "
                "accepted the request"
            ),
        ],
    ) -> JSONResponse:
        current = deps.get()
        with door_call("operations", logger=logger, delivers=True) as call:
            resource = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    _resolve_operation,
                    call.timings,
                    operation_id=operation_id,
                    operation_store=current.operation_store,
                    task_client=current.task_client,
                    spec_reader=current.spec_reader,
                    snapshot_reader=current.snapshot_reader,
                    now=current.now,
                    settings=current.settings,
                    enrichment_digest=current.code_index.enrichment_digest,
                    code_index=current.code_index,
                    serving_basis=functools.partial(family_basis, current),
                    version_writer=current.version_writer,
                    move_facts_stamp=serving_facts_stamp(current.code_index),
                ),
                refuse=OperationBackpressure,
            )
        return call.delivered(
            JSONResponse(
                resource.model_dump(mode="json", exclude_none=True),
                headers={
                    **no_store_headers(server_timing=call.server_timing),
                    **retry_after_headers(resource.operation),
                },
            )
        )

    return DoorContribution(
        router=router,
        classify=classify_meta_exception,
        # Surface-level store classification handles failures this door can raise.
        exception_types=(
            OperationNotFound,
            OperationFailed,
            OperationBackpressure,
            OperationBacklogFull,
        ),
        endpoint_exemplars={
            "datasets.operations": (
                OperationNotFound(operation_id="op_exemplar"),
                OperationFailed(operation_id="op_exemplar", refusal_code="excel_limit"),
                OperationBackpressure(),
                OperationBacklogFull(in_flight=1, limit=1),
            )
        },
        registry_endpoints=path_registry_endpoints(
            router, {"/api/datasets/operations/{operation_id}": "datasets.operations"}
        ),
    )
