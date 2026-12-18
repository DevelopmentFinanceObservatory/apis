"""The frames door serves a structural frame view, one dimension's values, or values
filtered by query. It checks `spec_id` and `content_version` formats before calling
`dfo_data_tools.assembler.pipeline.describe_frame.get_frame_view`. Frames are shared, so the door does not take any caller or session.

`GET /api/presentation/frames/{spec_id}` names a dataset id alone and reads the version the
analysis runner reads for a Spec root of that id
(`dfo_apis.presentation.reads.newest_frames.resolve_bare_spec`), answering the pair route's body, read from
that version's canonical frame, with the `spec_id` and `content_version` it resolved. Only a `spec_` id of 32 hex digits resolves. A
derived `ops_` id identifies its version.

Its executor and non-blocking semaphore are independent of the components door. Saturation
returns retryable 503. Each permit covers the pipeline call and JSON encoding. The bare route
can rebuild a dataset, so it runs on a smaller, dedicated executor and semaphore, shared with a
component create's bare resolve, and bare reads of stale datasets refuse among themselves while
pair reads keep their permits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import APIRouter, FastAPI, Path, Query
from fastapi.responses import JSONResponse

from dfo_apis.datasets.admission.class_executor import ClassExecutor, build_class_executor
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.operations.task_create_pool import joining_creates
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.config import (
    PRESENTATION_FRAMES_MAX_CONCURRENCY,
    PRESENTATION_FRAMES_TIMEOUT_SECONDS,
    PresentationSettings,
)
from dfo_apis.presentation.frames.frame_store import frame_reads_bounded_by
from dfo_apis.presentation.reads.live import build_live_frame_store
from dfo_apis.presentation.reads.newest_frames import (
    NewestFrames,
    NewestNotReady,
    newest_not_ready_spec,
    resolve_bare_spec,
)
from dfo_apis.presentation.wire.codes import retryable_for
from dfo_apis.presentation.wire.models import FrameViewResponse, NewestFrameViewResponse
from dfo_apis.presentation.wire.openapi_examples import (
    CONTENT_VERSION,
    FRAME_DIMENSION,
    FRAME_QUERY,
    SPEC_ID,
)
from dfo_apis.presentation.wire.path_params import (
    PathParamInvalid,
    require_content_version,
    require_spec_id,
)
from dfo_apis.presentation.wire.refusals import (
    FRAME_UNAVAILABLE_EXEMPLARS,
    binding_invalid_spec,
    frame_unavailable_spec,
)
from dfo_apis.presentation.wire.routes import (
    BARE_FRAME_PATH,
    FRAME_PATH,
    FRAMES_ENDPOINT,
    door_registry_endpoints,
)
from dfo_apis.stores.database.provider import close_shared_pool as close_dataset_pool
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.ports import FrameRef, FrameStore, FrameUnavailable
from dfo_data_tools.assembler.pipeline.describe_frame import get_frame_view
from dfo_data_tools.assembler.pipeline.write import BARE_SPEC_ID
from dfo_data_tools.platform.telemetry.timings import PhaseTimings
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.wire.problem import ProblemSpec, refused
from dfo_data_tools.platform.wire.store_errors import store_failure_is_permanent


class FramesBackpressure(Exception):
    """Raised when the frames semaphore is full."""


def classify_frames_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, PathParamInvalid):
        return refused(
            "request_invalid",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, BindingInvalid):
        return binding_invalid_spec(exc)
    if isinstance(exc, FrameUnavailable):
        return frame_unavailable_spec(exc)
    if isinstance(exc, NewestNotReady):
        return newest_not_ready_spec(exc)
    if isinstance(exc, FramesBackpressure):
        return refused(
            "service_unavailable",
            detail="the frames door is at its concurrent-read capacity right now; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, (SpecRegistryUnavailable, SpecRegistryStoreError)):
        # A frame load reads the registry to scope its revocation check, and fails closed.
        return refused(
            "service_unavailable",
            log=f"Spec registry read scoping a frame load's revocation check failed: {exc}",
            detail="the spec registry could not scope a frame's revocation check; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, DatasetsStoreUnavailable):
        if store_failure_is_permanent(exc.sqlstate):
            return refused(
                "internal_error",
                log=f"Datasets store call underlying a frame load failed with a permanent cause: {exc}",
                detail="a frame store call failed with a non-retryable cause",
                retryable=retryable_for("internal_error"),
            )
        return refused(
            "service_unavailable",
            log=f"Datasets store call underlying a frame load failed: {exc}",
            detail="a frame store call failed; retry",
            retryable=retryable_for("service_unavailable"),
        )
    return None


@dataclass
class FramesDeps:
    frame_store: FrameStore


_VIEW_DESCRIPTION = (
    "Neither `dimension` nor `query` given returns the frame's structural view. `dimension` "
    "alone returns that one dimension's full value list. `query` alone returns every dimension "
    "filtered to values matching the query. `dimension` and `query` together return that one "
    "dimension's values filtered to the query."
)


def build_frames_door(
    *,
    frame_store: FrameStore | None = None,
    newest: NewestFrames | None = None,
    bare_reads: ClassExecutor,
    pool_size: int | None = None,
    budget: ShutdownBudget | None = None,
) -> DoorContribution:
    """Build a live frame store in this door's lifespan when none is injected. `newest`
    resolves a bare `spec_id`; with none, the bare route refuses `frame_unavailable`.
    `bare_reads` runs the bare route and the components door's bare resolve, and this door's
    lifespan shuts it down."""
    _budget = budget if budget is not None else ShutdownBudget()
    effective_pool_size = (
        pool_size if pool_size is not None else PRESENTATION_FRAMES_MAX_CONCURRENCY
    )
    class_executor = build_class_executor(effective_pool_size, "frames", surface="presentation")

    deps = FramesDeps(frame_store=cast(FrameStore, frame_store))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        opened_dataset_pool = False
        owned_graph = None

        def _close_live_clients_built_here() -> None:
            if owned_graph is not None:
                owned_graph.close()
            if opened_dataset_pool:
                close_dataset_pool()

        try:
            if frame_store is None:
                settings = PresentationSettings.from_env()
                # No frames route pins.
                live = build_live_frame_store(settings=settings, allowances=None)
                opened_dataset_pool = True
                owned_graph = live.graph
                deps.frame_store = live.frame_store
        except BaseException:
            _close_live_clients_built_here()
            raise

        try:
            yield
        finally:
            class_executor.executor.shutdown(wait=False, cancel_futures=True)
            bare_reads.executor.shutdown(wait=False, cancel_futures=True)
            await asyncio.to_thread(class_executor.drain, _budget)
            await asyncio.to_thread(bare_reads.drain, _budget)
            _close_live_clients_built_here()

    async def _run(
        job: Callable[[], JSONResponse], /, *, on: ClassExecutor = class_executor
    ) -> JSONResponse:
        # A bare id's newest version offers the refill queue of any file whose move facts
        # are unread, which runs before the response.
        async with joining_creates(PhaseTimings()):
            with frame_reads_bounded_by(timeout_seconds=PRESENTATION_FRAMES_TIMEOUT_SECONDS):
                return await asyncio.wait_for(
                    on.run(job, refuse=FramesBackpressure),
                    timeout=PRESENTATION_FRAMES_TIMEOUT_SECONDS,
                )

    router = APIRouter()

    @router.get(
        FRAME_PATH,
        responses={200: {"model": FrameViewResponse, "description": _VIEW_DESCRIPTION}},
    )
    async def get_frame(
        spec_id: Annotated[str, Path(openapi_examples=SPEC_ID)],
        content_version: Annotated[str, Path(openapi_examples=CONTENT_VERSION)],
        dimension: Annotated[str | None, Query(openapi_examples=FRAME_DIMENSION)] = None,
        query: Annotated[str | None, Query(openapi_examples=FRAME_QUERY)] = None,
    ) -> JSONResponse:
        require_spec_id(spec_id)
        require_content_version(content_version)

        def job() -> JSONResponse:
            document = get_frame_view(
                frame_ref=FrameRef(spec_id=spec_id, content_version=content_version),
                dimension=dimension,
                query=query,
                frame_store=deps.frame_store,
            )
            return JSONResponse(document, status_code=200)

        return await _run(job)

    @router.get(
        BARE_FRAME_PATH,
        responses={
            200: {
                "model": NewestFrameViewResponse,
                "description": f"{_VIEW_DESCRIPTION} The frame is the newest version of the "
                "dataset `spec_id` names, the version the analysis runner reads for a Spec "
                "root; `spec_id` and `content_version` name it. The view reads that version's "
                "canonical frame, as the pair route does, so it holds no default enrichment "
                "column, and a `dimension` naming one refuses `binding_invalid`.",
            }
        },
    )
    async def get_newest_frame(
        spec_id: Annotated[str, Path(openapi_examples=SPEC_ID)],
        dimension: Annotated[str | None, Query(openapi_examples=FRAME_DIMENSION)] = None,
        query: Annotated[str | None, Query(openapi_examples=FRAME_QUERY)] = None,
    ) -> JSONResponse:
        if not BARE_SPEC_ID.fullmatch(spec_id):
            raise PathParamInvalid(name="spec_id", value=spec_id)

        def job() -> JSONResponse:
            frame_ref = resolve_bare_spec(spec_id, newest=newest)
            document = get_frame_view(
                frame_ref=frame_ref,
                dimension=dimension,
                query=query,
                frame_store=deps.frame_store,
            )
            return JSONResponse(
                {
                    **document,
                    "spec_id": frame_ref.spec_id,
                    "content_version": frame_ref.content_version,
                },
                status_code=200,
            )

        return await _run(job, on=bare_reads)

    return DoorContribution(
        router=router,
        registry_endpoints=door_registry_endpoints(router),
        classify=classify_frames_exception,
        exception_types=(
            PathParamInvalid,
            BindingInvalid,
            FrameUnavailable,
            NewestNotReady,
            FramesBackpressure,
            DatasetsStoreUnavailable,
            SpecRegistryUnavailable,
            SpecRegistryStoreError,
        ),
        endpoint_exemplars={
            FRAMES_ENDPOINT: (
                PathParamInvalid(name="spec_id", value="exemplar"),
                BindingInvalid(
                    pointer="/dimension",
                    dimension="exemplar",
                    legal_values=("recipient",),
                    truncated=False,
                    detail="exemplar",
                ),
                *FRAME_UNAVAILABLE_EXEMPLARS,
                NewestNotReady("exemplar", retry_after_s=1.0),
                FramesBackpressure(),
                DatasetsStoreUnavailable("exemplar"),
                DatasetsStoreUnavailable("exemplar", sqlstate="23503"),
                SpecRegistryUnavailable(),
                SpecRegistryStoreError("exemplar"),
            )
        },
        lifespan=lifespan,
    )
