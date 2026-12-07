"""The mint door: `POST /api/datasets`.

Mints run on the surface's work executor (`datasets_api.deps`), whose non-blocking semaphore
is sized by `DATASETS_WORK_MAX_CONCURRENCY`. A full executor returns retryable 503
`MintBackpressure`. A mint's deadline is `DATASETS_MINT_TIMEOUT_SECONDS` from its arrival, less
an unwind margin, and is bound as the request deadline (`dfo_platform.request_deadline`), so every
SDMX, graph and metadata read of the work takes it. `asyncio.wait_for` stops waiting at the
timeout itself and maps it to retryable 504. Cancelling a queued future releases its permit. A
running thread continues after request cancellation and has its permit until it returns, and
each of its reads stops at the deadline.

Every link identifies its frame in the transaction that writes it (`version_store._insert_artifact`).
A mint that answers a manifest also records the frame name of each data artefact it lists before
it answers (`datasets_api.rendering_names.named`), on the work executor, whether it rendered the
artefact, linked it under a version already on record, or served it from the store, so a file
linked before `datasets.rendering_name` existed gains its row. The operations poll makes the
same repair for a mint answered 202. A failed write refuses the mint as
a store failure does. A mint that answers a manifest reads inline the move facts of
each listed file with no read under the serving key, and offers the refill of any it cannot
read (`_reading_unread_facts`).

A mint posted with `X-DFO-Mint-Admission: background` is admitted only without waiting and
only while foreground callers keep a place (`datasets_api.background_admission`), and answers
503 `MintBackgroundDeclined` at once otherwise.
Any other value, or none, admits it as above.

The door reads its clients and stores from the surface's `Deps` and builds none. Exception
mapping is in `datasets_api.doors.mint_errors` and its inventory in
`datasets_api.doors.mint_inventory`.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import time
from collections.abc import Callable
from typing import Annotated, cast

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from datasets_api.background_admission import BACKGROUND_HEADER, BACKGROUND_VALUE
from datasets_api.current import DefinitionDeps
from datasets_api.delivery import record_manifest
from datasets_api.deps import MATERIALISE_RAW_FETCH_GUARD_ROWS, Deps, DepsCell
from datasets_api.doors.definition import (
    OPERATION_SUBMITTED_RESPONSES,
    ROUTE_EXCEPTION_EXEMPLARS,
    ROUTE_EXCEPTION_TYPES,
    definition_deps,
)
from datasets_api.doors.mint_errors import (
    MintBackgroundDeclined,
    MintBackpressure,
    classify_mint_exception,
)
from datasets_api.doors.mint_inventory import MINT_EXCEPTION_EXEMPLARS, MINT_EXCEPTION_TYPES
from datasets_api.headers import no_store_headers
from datasets_api.kinds.spec_id import mint_spec_id
from datasets_api.kinds.statvar_set import mint_statvar_set
from datasets_api.ledger import CallerClass, admitting_as
from datasets_api.manifest_models import ArtifactEntryModel, Manifest
from datasets_api.mint_deps import MintDeps
from datasets_api.mint_models import MintRequest, StatVarSetInput
from datasets_api.move_facts import serving_facts_stamp
from datasets_api.openapi_examples import MINT_BODY
from datasets_api.operation_store import OperationBacklogFull
from datasets_api.operations.move_facts_refill import (
    MOVE_FACTS_INLINE_BUDGET_S,
    MOVE_FACTS_INLINE_FLOOR_S,
    REFILL_OFFER_JOIN_SECONDS,
    ServedRefillQueue,
    offer_served_refills,
    read_listed_facts,
    refill_due,
)
from datasets_api.operations.submit import (
    OperationSubmitted,
    operation_submitted_resource,
    retry_after_headers,
)
from datasets_api.operations.task_create_pool import joining_creates
from datasets_api.render import check_options_supported, noting_facts_left_unread
from datasets_api.rendering_names import named
from datasets_api.retention import retaining
from datasets_api.schema import OperationResource
from datasets_api.timings import door_call, run_with_timings
from datasets_api.version import DATASETS_CAPABILITY_VERSION
from dfo_platform.doors import DoorContribution, route_registry_endpoints
from dfo_platform.request_deadline import request_deadline
from dfo_platform.trace import get_trace_id
from statvar_members import shared_enumerator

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


def _reading_unread_facts[T](
    fn: Callable[..., T], *, deps: Deps, deadline: float
) -> Callable[..., T]:
    """`fn`, whose `Manifest` results state the move facts of each listed file that has no
    read of them under the serving key (`move_facts_refill.refill_due`), as a mint served
    from a version on record lists once the code index or the release coverage has moved the
    facts stamp, and that no render of this mint left unread
    (`render.noting_facts_left_unread`), which is left to the refill its render queued.

    Such files of a version of at most `DATASETS_ASYNC_MAX_ROWS` rows have their facts read
    inline and stored as the refill stores them
    (`move_facts_refill.read_listed_facts`), all of them by one deadline: the earlier of
    `MOVE_FACTS_INLINE_BUDGET_S` from now and the mint's `deadline` less
    `REFILL_OFFER_JOIN_SECONDS`, which the door's join of the offer takes. With less than
    `MOVE_FACTS_INLINE_FLOOR_S` left no read starts. A file read without facts, for any
    reason including a store failure, is answered without them, and its refill is offered
    with the reason, which is logged (`move_facts_refill.offer_served_refills`); the mint
    itself never fails for it. A manifest whose files all state a read under the serving
    key, as a head hit's do while the stamp holds, reads nothing more. Other results pass
    through unchanged. It runs on the work executor, under the request's release, which
    the serving stamp reads."""

    def call(*args: object, **kwargs: object) -> T:
        with noting_facts_left_unread() as left_unread:
            result = fn(*args, **kwargs)
        if not isinstance(result, Manifest):
            return result
        due = {
            artifact.artifact_digest
            for artifact in result.artifacts
            if refill_due(artifact) and artifact.artifact_digest not in left_unread
        }
        if not due:
            return result
        subject_id, content_version = result.definition.spec_id, result.content_version
        code_index = deps.code_index
        queue = ServedRefillQueue(
            settings=deps.settings,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            snapshot_reader=deps.snapshot_reader,
            code_index=code_index,
            facts_stamp=serving_facts_stamp(code_index),
        )
        artifacts, reasons = _read_inline(
            result, due=due, deps=deps, deadline=deadline, subject_id=subject_id
        )
        offer_served_refills(
            queue,
            task_creates=deps.task_creates,
            subject_id=subject_id,
            content_version=content_version,
            artifacts=[artifact for artifact in artifacts if artifact.artifact_digest in due],
            reasons=reasons,
        )
        return cast("T", result.model_copy(update={"artifacts": artifacts}))

    return call


def _read_inline(
    manifest: Manifest, *, due: set[str], deps: Deps, deadline: float, subject_id: str
) -> tuple[list[ArtifactEntryModel], dict[str, str]]:
    """`manifest`'s artifacts with the facts of each file of `due` read inline
    (`_reading_unread_facts`), and the reason, by digest, of each read that ended without."""
    max_rows = deps.settings.async_max_rows
    ends = min(deadline - REFILL_OFFER_JOIN_SECONDS, time.monotonic() + MOVE_FACTS_INLINE_BUDGET_S)
    read_deps: DefinitionDeps | None = None
    # The version's own frame records its rows and a base version's frame records more, so
    # past `max_rows` no frame that serves it is read (`move_facts_refill._serving_links`).
    if manifest.coverage.rows > max_rows:
        unread = f"the version's frame records more than {max_rows} rows"
    else:
        unread = "too little of the mint's time is left for an inline read"
        try:
            read_deps = dataclasses.replace(
                definition_deps(deps, deadline=ends), work_deadline=ends
            )
        except Exception as failed:
            unread = f"the inline read failed: {type(failed).__name__}: {failed}"
    artifacts: list[ArtifactEntryModel] = []
    reasons: dict[str, str] = {}
    for artifact in manifest.artifacts:
        if artifact.artifact_digest not in due:
            artifacts.append(artifact)
            continue
        reason: str | None = unread
        if read_deps is not None and ends - time.monotonic() >= MOVE_FACTS_INLINE_FLOOR_S:
            artifact, reason = read_listed_facts(
                read_deps,
                subject_id=subject_id,
                content_version=manifest.content_version,
                artifact=artifact,
                max_rows=max_rows,
            )
        if reason is not None:
            reasons[artifact.artifact_digest] = reason
        artifacts.append(artifact)
    return artifacts, reasons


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
        # A listing with unread facts offers its refill queue, which runs before the response.
        async with joining_creates(call.timings):
            try:
                manifest = await asyncio.wait_for(
                    deps.work_executor.run(
                        functools.partial(
                            run_with_timings,
                            _reading_unread_facts(
                                named(
                                    retaining(mint, reader=deps.snapshot_reader, now=deps.now),
                                    writer=deps.version_writer,
                                ),
                                deps=deps,
                                deadline=deadline,
                            ),
                            call.timings,
                        ),
                        refuse=MintBackgroundDeclined if background else MintBackpressure,
                        timings=call.timings,
                    ),
                    timeout=settings.mint_timeout_seconds,
                )
                record_manifest(manifest)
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
        # classifies their failures under this endpoint (`datasets_api.operations.worker`).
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
