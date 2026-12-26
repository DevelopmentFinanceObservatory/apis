"""The frame refresh door serves `POST /api/datasets/frames/refresh`.

The body names a dataset frame by `spec_id` and `content_version`. The door answers whether
that frame is still the current rendering of its dataset, rebuilding the dataset when its data
moved or its head is too old:

- `current`: the named frame is the current frame of its rendering.
- `moved`: the current frame of the same rendering has another `content_version`, whether this
  call rebuilt the dataset or an earlier one did.
- `pending`: the rebuild is over the inline budget and runs as a queued operation. The caller
  calls again after `retry_after_s`. A call made while the operation is queued or running names
  the same operation and enqueues nothing.

The dataset and rendering come from stored records. A version record
with no `base_content_version` is the dataset's default rendering. A derived version, a groupby
collapse or a party-totals cut (`without_party_totals`) or both, is stored under a separate
`content_version` and names the raw version in `base_content_version`. Its minting options
(`recorded_rendering.MintingOptions`) are read from the requested-format file linked under the
derived version, since the stored frame's rendering is the same for every frame
(`dfo_apis.datasets.render.recorded_rendering`). A derived version with no such file refuses
`rendering_not_recorded` (422). An unregistered `spec_id`
refuses `spec_not_found` (404), an unknown version of a registered one `snapshot_not_found`
(404), and a derived (`ops_`) frame `frame_not_refreshable` (422). Resolution does not check
the named version's revocation, so a frame taken down still refreshes to a newer current frame.

A groupby sum that leaves the frame unchanged, as over a dataset with one contributing `StatVar`,
and a party-totals cut that leaves nothing out have no separate version: their file is
linked under the raw version. Renderings that produce the same rows share one version, so a
version can be recorded under several renderings: a raw version under the plain rendering and
such files, a derived version under a groupby and a groupby with a cut that left nothing out.
The refresh makes each of them from the head with the current code index (`rendering_frame`)
and answers with the one frame they make, linking a file of each under it, so the caller's
frame is that frame whichever rendering it was made as. Once they differ it refuses
`rendering_not_recorded` (422). A head whose stored frame has expired, so that a rendering
cannot be made from it, rebuilds or answers `pending` as for any other frame. With the plain
rendering among them the head is that rendering's frame, so a servable head that cannot make
another rendering refuses `rendering_not_recorded` at once. After a
rebuild the renderings are made from the raw version it materialised, whether or not that
became the head: one that cannot be made, and renderings that make one frame other than the
one the rebuild served, refuse `rendering_not_recorded`. The frame
refreshes, and rebuilds, as the plain rendering when that is recorded, and otherwise as the
first of its minting options by `recorded_rendering.ordered_mintings`, so the order the files
were linked in moves nothing.

Freshness is the definition door's (`current.serve_current` through `serve_spec`): a head
confirmed within `head_recheck_seconds` answers with no read, a later call compares the head's
dependency fingerprint in one graph read, and a changed fingerprint, a newly imported release,
or a head older than its maximum age (`head_max_age_seconds`, or
`head_imported_data_max_age_seconds` for a head keyed on an import) rebuilds. A rebuild mints the options `ai` mints a frame with (bare
parquet in the frame layout) plus the frame's minting options, so it writes the canonical frame
Presentation reads, and a frame minted without party totals is minted without them again.
Concurrent refreshes and definition reads of one dataset share one rebuild
(`admission.RebuildFlights`).

For a derived frame the answer is the derived version under the current head with the same
minting options. The door looks it up among the dataset's stored versions and, when none is
recorded yet, mints it from the head's stored frame as a head-hit groupby read does. A version
record keeps the base it was first recorded from, and a render from another head that makes
the same version links its file there, so the door counts a stored version V as minting m made
from raw head H in three cases only:

1. V is H and a file recording m is linked under H. Cutting cut rows leaves them, and
   collapsing collapsed rows leaves them, so an m that made H's rows from any frame makes them
   from H.
2. A file recording m is linked under V and names H among the heads it was made from
   (`datasets.version_artifact_head`).
3. V's record names H as its base and every file of minting options linked under V records
   the one minting m. A version's record and its first link are written in one transaction,
   and no code path deletes a link (`datasets.version_artifact`), so m made V from its base.

With none on record the door renders m from H's stored frame, which records case 1 or 2. The
code index is outside the rule: a record stands until the raw head moves. Among the versions
on record the named frame answers, and otherwise the newest.

A stored frame answers only while its stored frame file (`render.servable_frame_location`) is
servable, for the plain rendering and a derived one alike, since Presentation loads the frame
from that file. When a derived version's frame file has expired the door renders it again from
the head's stored frame and records it. It replays the party-totals cut the version's trace
records when the version's record identifies the head as its base, since that trace has the cut
its base computed, and derives the cut afresh at any other head. When that cannot be done, or
the head's frame file has expired, the door rebuilds the dataset.

A rebuild over the inline budget submits the request's operation
(`operations.submit.submit_over_budget`). The submission resets a done operation, so the door
answers `pending` for it, and the worker's run serves through `serve_current`, which advances
the head, so a later refresh answers from that head. An operation that failed and will not be
retried refuses non-retryable `internal_error` (500).

The door reads the surface's `Deps`, so it shares the definition door's clients, byte
ledger, and `RebuildFlights`. Refreshes run on the work executor beside mints and rebuilds, so
they do not take any thread from the read executor's head hits. A call arriving when every work thread is
busy refuses retryable `service_unavailable` (503). Only `LIVE_REFRESH_PRINCIPAL` may call it
(`dfo_apis.datasets.admission.live_refresh`). The route class checks the caller before FastAPI reads the body.
The door records no reference and pins nothing.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.datasets.admission.principals import (
    Grant,
    Principals,
    RefreshNotPermitted,
    granted_route_class,
)
from dfo_apis.datasets.doors.examples import REFRESH_BODY
from dfo_apis.datasets.doors.headers import no_store_headers
from dfo_apis.datasets.doors.minting.definition import (
    SERVING_EXCEPTION_EXEMPLARS,
    SERVING_EXCEPTION_TYPES,
    request_definition_deps,
    run_retrieval,
)
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import door_call
from dfo_apis.datasets.serving.heads import refresh
from dfo_apis.datasets.serving.heads.refresh import FrameCurrent as FrameCurrent
from dfo_apis.datasets.serving.heads.refresh import FrameMoved as FrameMoved
from dfo_apis.datasets.serving.heads.refresh import FrameNotRefreshable as FrameNotRefreshable
from dfo_apis.datasets.serving.heads.refresh import FramePair as FramePair
from dfo_apis.datasets.serving.heads.refresh import FramePending as FramePending
from dfo_apis.datasets.serving.heads.refresh import RenderingNotRecorded as RenderingNotRecorded
from dfo_apis.datasets.serving.heads.refresh import StoredRendering as StoredRendering
from dfo_apis.datasets.serving.heads.refresh import agreed_frame as agreed_frame
from dfo_apis.datasets.serving.heads.refresh import answer_frame_refresh as answer_frame_refresh
from dfo_apis.datasets.serving.heads.refresh import refresh_can_answer as refresh_can_answer
from dfo_apis.datasets.serving.heads.refresh import rendering_frame as rendering_frame
from dfo_apis.datasets.serving.heads.refresh import servable_frame as servable_frame
from dfo_apis.datasets.serving.heads.refresh import stored_rendering as stored_rendering
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.datasets.wire.refusals.refresh import RefreshRebuildFailed
from dfo_apis.stores.dataset_records.snapshot import SnapshotNotFound
from dfo_data_tools.materialise.output.formats import ParquetSizeBoundError
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints
from dfo_data_tools.platform.wire.problem import ProblemSpec

logger = logging.getLogger(__name__)

_DERIVED_SPEC_ID_PREFIX = "ops_"


class RefreshBackpressure(Backpressure):
    """The refresh door's executor is full. Maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    def __init__(self) -> None:
        super().__init__("the frame refresh door is at its concurrent capacity right now; retry")


def classify_refresh_exception(exc: BaseException) -> ProblemSpec | None:
    return classify_datasets_refusal(exc)


class RefreshFrameRequest(BaseModel):
    """The frame to refresh. An `ops_` id is accepted by the grammar and refused
    `frame_not_refreshable`."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^(?:spec|ops)_[^/\s]+$", max_length=200)
    content_version: str = Field(pattern=r"^(?:cv|ocv)_[^/\s]+$", max_length=200)


FrameRefreshResponse = Annotated[
    FrameCurrent | FrameMoved | FramePending, Field(discriminator="status")
]


def build_refresh_door(
    *,
    deps: DepsCell,
    settings: DatasetsBuildSettings,
    principal_header: str | None = None,
    principal: str | None = None,
) -> DoorContribution:
    """Build the frame refresh door over the surface's dependency cell. The route admits the
    `refresh` grant alone, granted to `principal`, which defaults to
    `settings.live_refresh_principal`. An empty principal refuses every caller.
    """
    require_refresh = Principals.resolve(
        settings=settings,
        principal_header=principal_header,
        refresh=None if principal is None else frozenset({principal}),
    ).require(Grant.refresh)
    router = APIRouter(route_class=granted_route_class(require_refresh))

    @router.post("/api/datasets/frames/refresh", response_model=FrameRefreshResponse)
    async def refresh_frame(
        body: Annotated[RefreshFrameRequest, Body(openapi_examples=REFRESH_BODY)],
    ) -> JSONResponse:
        """Whether the named dataset frame is still its rendering's current frame. Answers
        `current`, `moved` with the current frame, or `pending` with the queued rebuild."""
        if body.spec_id.startswith(_DERIVED_SPEC_ID_PREFIX):
            raise FrameNotRefreshable(spec_id=body.spec_id)
        current = deps.get()
        with door_call("frame_refresh", logger=logger) as call:
            answer = await run_retrieval(
                current.work_executor,
                refresh.answer_frame_refresh,
                deps=request_definition_deps(current),
                timings=call.timings,
                refuse=RefreshBackpressure,
                spec_id=body.spec_id,
                content_version=body.content_version,
                trace_id=get_trace_id(),
            )
        return JSONResponse(
            answer.model_dump(mode="json"),
            headers=no_store_headers(server_timing=call.server_timing),
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.refresh"),
        classify=classify_refresh_exception,
        # `answer_frame_refresh` serves the frame's dataset as the definition door serves a
        # registered id, rendering the frame's parquet and its groupby sum.
        exception_types=(
            *SERVING_EXCEPTION_TYPES,
            ParquetSizeBoundError,
            RollupNotSummableError,
            FrameNotRefreshable,
            RenderingNotRecorded,
            RefreshRebuildFailed,
            RefreshBackpressure,
            RefreshNotPermitted,
            # `stored_rendering` reads the frame's version, which may not exist.
            SnapshotNotFound,
        ),
        endpoint_exemplars={
            "datasets.refresh": (
                *SERVING_EXCEPTION_EXEMPLARS,
                ParquetSizeBoundError("exemplar"),
                RollupNotSummableError(
                    "exemplar", axis="exemplar-axis", precondition="exemplar-precondition"
                ),
                FrameNotRefreshable(spec_id="ops_exemplar"),
                RenderingNotRecorded(spec_id="spec_exemplar", content_version="cv_exemplar"),
                RefreshRebuildFailed(operation_id="op_exemplar", refusal_code="over_ceiling"),
                RefreshBackpressure(),
                RefreshNotPermitted(presented=False),
                SnapshotNotFound(id="ops_exemplar", content_version="ocv_exemplar"),
            )
        },
    )


__all__ = [
    "FrameCurrent",
    "FrameMoved",
    "FrameNotRefreshable",
    "FramePair",
    "FramePending",
    "RefreshBackpressure",
    "RefreshFrameRequest",
    "RenderingNotRecorded",
    "StoredRendering",
    "answer_frame_refresh",
    "build_refresh_door",
    "classify_refresh_exception",
    "refresh_can_answer",
    "stored_rendering",
]
