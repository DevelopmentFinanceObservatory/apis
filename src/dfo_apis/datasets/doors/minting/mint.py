"""The mint door: `POST /api/datasets`.

Mints run on the surface's work executor (`dfo_apis.datasets.execution.deps`), whose non-blocking semaphore
is sized by `DATASETS_WORK_MAX_CONCURRENCY`. A full executor returns retryable 503
`MintBackpressure`. A mint's deadline is `DATASETS_MINT_TIMEOUT_SECONDS` from its arrival, less
an unwind margin, and is bound as the request deadline (`dfo_data_tools.platform.runtime.request_deadline`), so every
SDMX, graph and metadata read of the work takes it. `asyncio.wait_for` stops waiting at the
timeout itself and maps it to retryable 504. Cancelling a queued future releases its permit. A
running thread continues after request cancellation and has its permit until it returns, and
each of its reads stops at the deadline.

Every link identifies its frame in the transaction that writes it (`version_store.insert_artifact`).
A mint that answers a manifest also records the frame name of each data artefact it lists before
it answers (`dfo_apis.datasets.versions.storage.rendering_names.named`), on the work executor, whether it rendered the
artefact, linked it under a version already on record, or served it from the store, so a file
linked before `datasets.rendering_name` existed gains its row. The operations poll makes the
same repair for a mint answered 202. A failed write refuses the mint as
a store failure does. A mint that answers a manifest delivers it through
`move_facts_refill.deliver_manifest`, which offers the refill of each listed file with no read of
its move facts under the serving key; the mint answers without those facts, and the door joins
the offer's task create before it answers.

A mint posted with `X-DFO-Mint-Admission: background` is admitted only without waiting and
only while foreground callers keep a place (`dfo_apis.datasets.admission.background_admission`), and answers
503 `MintBackgroundDeclined` at once otherwise.
Any other value, or none, admits it as above.

The door reads its clients and stores from the surface's `Deps` and builds none. Exception
mapping is in `dfo_apis.datasets.wire.refusals.mint` and its inventory in
`dfo_apis.datasets.doors.minting.mint_inventory`.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from dfo_apis.datasets.admission.background_admission import BACKGROUND_HEADER, BACKGROUND_VALUE
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as
from dfo_apis.datasets.doors.examples import MINT_BODY
from dfo_apis.datasets.doors.headers import no_store_headers
from dfo_apis.datasets.doors.minting.definition import (
    OPERATION_SUBMITTED_RESPONSES,
    ROUTE_EXCEPTION_EXEMPLARS,
    ROUTE_EXCEPTION_TYPES,
)
from dfo_apis.datasets.doors.minting.mint_inventory import (
    MINT_EXCEPTION_EXEMPLARS,
    MINT_EXCEPTION_TYPES,
)
from dfo_apis.datasets.doors.minting.operation_response import (
    operation_submitted_resource,
    retry_after_headers,
)
from dfo_apis.datasets.execution.deps import MATERIALISE_RAW_FETCH_GUARD_ROWS, Deps, DepsCell
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.render.reshape import check_options_supported
from dfo_apis.datasets.render.retention import retaining
from dfo_apis.datasets.runtime.timings import door_call, run_with_timings
from dfo_apis.datasets.serving.heads.kinds.spec_id import mint_spec_id
from dfo_apis.datasets.serving.heads.kinds.statvar_set import mint_statvar_set
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted
from dfo_apis.datasets.serving.operations.task_create_pool import joining_creates
from dfo_apis.datasets.serving.reads.move_facts_refill import deliver_manifest
from dfo_apis.datasets.versions.storage.rendering_names import named
from dfo_apis.datasets.wire.models.mint import MintRequest, StatVarSetInput
from dfo_apis.datasets.wire.refusals.mint import (
    MintBackgroundDeclined,
    MintBackpressure,
    classify_mint_exception,
)
from dfo_apis.datasets.wire.schema import OperationResource
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints

logger = logging.getLogger(__name__)


def _sdmx_deadline(timeout: float) -> float:
    """The work deadline of a mint answered within `timeout` from now: up to one second, or 10%
    of the timeout, is left for `wait_for` to unwind."""
    grace = min(1.0, timeout * 0.1)
    return time.monotonic() + max(0.0, timeout - grace)


def mint_deps(deps: Deps, *, deadline: float | None) -> MintDeps:
    """The mint's view of the surface's `Deps`, with this request's SDMX deadline."""
    return MintDeps(
        registry=deps.registry,
        spec_reader=deps.spec_reader,
        sdmx=deps.sdmx,
        graph=deps.graph,
        artifact_store=deps.artifact_store,
        materialiser_build=deps.materialiser_build,
        capability_version=DATASETS_CAPABILITY_VERSION,
        ceiling=MATERIALISE_RAW_FETCH_GUARD_ROWS,
        member_concurrency=deps.settings.mint_member_max_concurrency,
        enumerator=shared_enumerator(),
        enrichment=deps.enrichment,
        code_index=deps.code_index,
        rate_cache=deps.rate_cache,
        coverage=deps.coverage,
        version_writer=deps.version_writer,
        snapshot_reader=deps.snapshot_reader,
        head_store=deps.head_store,
        materialise_ledger=deps.materialise_ledger,
        deadline=deadline,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
        settings=deps.settings,
        now=deps.now,
        rebuilds=deps.rebuilds,
        variable_breadth=deps.variable_breadth,
        version_lister=deps.version_lister,
    )


async def _mint_response(body: MintRequest, *, deps: Deps, background: bool) -> JSONResponse:
    """Run a mint on the work executor and return its manifest, or 202 when work is deferred.

    Reject unsupported render options before resolution, writes, or SDMX reads. A `background`
    mint is admitted as the background class (`ledger.admitting_as`) and answers
    `MintBackgroundDeclined` where a foreground mint would find its work seat, its ledger bytes
    or the operation backlog full.
    """
    trace_id = get_trace_id()
    settings = deps.settings
    deadline = _sdmx_deadline(settings.mint_timeout_seconds)
    request_deps = mint_deps(deps, deadline=deadline)
    check_options_supported(body.options, code_index=request_deps.code_index)
    input_ = body.input
    if isinstance(input_, StatVarSetInput):
        mint = functools.partial(
            mint_statvar_set,
            statvars=input_.statvars,
            scope=input_.scope,
            options=body.options,
            deps=request_deps,
            trace_id=trace_id,
        )
    else:
        mint = functools.partial(
            mint_spec_id,
            spec_id=input_.spec_id,
            definition=input_.definition,
            scope=input_.scope,
            options=body.options,
            deps=request_deps,
            trace_id=trace_id,
        )
    admitted = admitting_as(CallerClass.background) if background else contextlib.nullcontext()
    submitted_resource: OperationResource | None = None
    with (
        door_call("mint", logger=logger, delivers=True) as call,
        request_deadline(deadline),
        admitted,
    ):
        # The head check and move facts refill creates the mint offers run before the response.
        async with joining_creates(call.timings):
            try:
                manifest = await asyncio.wait_for(
                    deps.work_executor.run(
                        functools.partial(
                            run_with_timings,
                            named(
                                retaining(mint, reader=deps.snapshot_reader, now=deps.now),
                                writer=deps.version_writer,
                            ),
                            call.timings,
                        ),
                        refuse=MintBackgroundDeclined if background else MintBackpressure,
                        timings=call.timings,
                    ),
                    timeout=settings.mint_timeout_seconds,
                )
                deliver_manifest(manifest, deps=deps)
            except OperationBacklogFull:
                if background:
                    raise MintBackgroundDeclined() from None
                raise
            except OperationSubmitted as submitted:
                # A deferred 202 is a successful outcome, not a refusal.
                submitted_resource = operation_submitted_resource(submitted)
    if submitted_resource is not None:
        assert submitted_resource.operation.poll is not None
        return JSONResponse(
            submitted_resource.model_dump(mode="json", exclude_none=True),
            status_code=202,
            headers={
                **no_store_headers(server_timing=call.server_timing),
                "Location": submitted_resource.operation.poll,
                **retry_after_headers(submitted_resource.operation),
            },
        )
    return call.delivered(
        JSONResponse(
            manifest.model_dump(mode="json", exclude_none=True),
            headers=no_store_headers(server_timing=call.server_timing),
        )
    )


def build_mint_door(*, deps: DepsCell) -> DoorContribution:
    """Build the mint door over the surface's dependency cell."""
    router = APIRouter()

    @router.post("/api/datasets", response_model=Manifest, responses=OPERATION_SUBMITTED_RESPONSES)
    async def mint(
        body: Annotated[MintRequest, Body(openapi_examples=MINT_BODY)], request: Request
    ) -> JSONResponse:
        admission = request.headers.get(BACKGROUND_HEADER, "")
        return await _mint_response(
            body, deps=deps.get(), background=admission.strip().lower() == BACKGROUND_VALUE
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.mint"),
        classify=classify_mint_exception,
        # The worker runs the operations a mint queues on the definition route's serving path and
        # classifies their failures under this endpoint (`dfo_apis.datasets.doors.worker.runner`).
        exception_types=tuple(
            dict.fromkeys((*MINT_EXCEPTION_TYPES, *ROUTE_EXCEPTION_TYPES["datasets.definition"]))
        ),
        endpoint_exemplars={
            "datasets.mint": tuple(
                dict.fromkeys(
                    (*MINT_EXCEPTION_EXEMPLARS, *ROUTE_EXCEPTION_EXEMPLARS["datasets.definition"])
                )
            )
        },
    )
