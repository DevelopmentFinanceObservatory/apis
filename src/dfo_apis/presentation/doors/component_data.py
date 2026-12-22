"""The component data route serves the frame rows behind one component revision's shown values
as CSV, XLSX, or Parquet, bundled by default, through
`dfo_data_tools.assembler.pipeline.export_component.export_component_data`.

The route belongs to the components door: `build_components_door` registers it on its router, and
it shares that door's executor, semaphore, timeout, and stores. The file of the card's shown values
is bounded by the chart limits the release serves (`dfo_data_tools.assembler.catalogue.limits.chart_limits`): the number of observation groups a component resolves, the points in each group, and a table's rows. A bundle of a card
whose `select` lists the members of one dimension, when the frame has one the card leaves out,
also has `data/<card-slug>-all-members.<format>`, the frame's rows at the periods the card shows
for every member with a value there, totals included (`dfo_data_tools.assembler.pipeline.export_component`). The
frame bounds that file, since the frame store loads at most `PUBLISH_MAX_ROWS` (250,000) rows
(`dfo_apis.presentation.frames.frame_store`). The route builds either file in memory and serves the bytes
directly. A revision is immutable, and its stored creation time fixes its file name. Its bytes
match from one request to the next while the graph's labels and source documentation behind its
frame are unchanged, so the caller may cache the response for an hour. Bundle links sit under the
public site origin, `DFO_PUBLIC_SITE_URL`, which the door reads in its lifespan.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

from fastapi import APIRouter, Query
from fastapi.responses import Response

from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.presentation.wire.codes import retryable_for
from dfo_apis.presentation.wire.openapi_examples import (
    BUNDLE,
    FORMAT,
    ComponentIdPath,
    RevisionPath,
)
from dfo_apis.presentation.wire.path_params import require_component_id
from dfo_apis.presentation.wire.routes import COMPONENT_DATA_PATH
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
    export_component_data,
)
from dfo_data_tools.materialise.output.formats import ExcelIllegalCharacterError
from dfo_data_tools.platform.wire.problem import ProblemSpec, refused

if TYPE_CHECKING:
    from dfo_apis.presentation.doors.components import ComponentsDeps

COMPONENT_DATA_MEDIA_TYPES = (
    "application/zip",
    "text/csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.apache.parquet",
)
# A takedown closes the export, so a browser asks again before it shows a stored copy.
_CACHE_CONTROL = "private, no-cache"


def classify_component_data_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, ComponentHoldsNoData):
        return refused(
            "not_found",
            detail=exc.detail,
            retryable=retryable_for("not_found"),
        )
    if isinstance(exc, ComponentExportMismatch):
        return refused(
            "internal_error",
            log=f"Component data export refused: {exc}",
            detail="the frame rows behind this revision do not match the values it shows",
            retryable=retryable_for("internal_error"),
        )
    if isinstance(exc, ExcelIllegalCharacterError):
        # The writer's detail tells the caller to request csv or parquet instead.
        return refused(
            "request_invalid",
            detail=exc.detail or str(exc),
            retryable=False,
        )
    return None


COMPONENT_DATA_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    ComponentHoldsNoData,
    ComponentExportMismatch,
    ExcelIllegalCharacterError,
)
COMPONENT_DATA_EXCEPTION_EXEMPLARS: tuple[BaseException, ...] = (
    ComponentHoldsNoData(component_id="cmp_exemplar", revision=1, detail="exemplar"),
    ComponentExportMismatch(component_id="cmp_exemplar", revision=1, detail="exemplar"),
    ExcelIllegalCharacterError("exemplar", row=0, column=0),
)


def add_component_data_route(
    router: APIRouter,
    *,
    deps: ComponentsDeps,
    run: Callable[[Callable[[], Response]], Awaitable[Response]],
) -> None:
    """Register the export route on the components door's router, run through its `run`."""

    @router.get(
        COMPONENT_DATA_PATH,
        response_class=Response,
        responses={
            200: {
                "description": "The rows behind every value the revision shows. "
                "`bundle=true` serves a zip holding the file under `data/` with "
                "`data/codes.csv`, `datapackage.json`, `CITATION.cff`, `README.md`, and "
                "`SOURCES.md`. When the revision's `select` lists the members of one "
                "dimension and the frame holds one the card leaves out, the zip also holds "
                "`data/{slug}-all-members.{format}`: the frame's rows at the periods the card "
                "shows for every member with a value there, totals included. Its description "
                "names a party role's kind column where a row is a total, and the place "
                "role's type column where the rows' places sit at more than one level. The frame "
                "bounds that file, at most 250,000 rows.",
                "content": {media_type: {} for media_type in COMPONENT_DATA_MEDIA_TYPES},
            }
        },
    )
    async def read_component_data(
        component_id: ComponentIdPath,
        revision: RevisionPath,
        format_: Literal["csv", "xlsx", "parquet"] = Query(
            "csv", alias="format", openapi_examples=FORMAT
        ),
        bundle: bool = Query(True, openapi_examples=BUNDLE),
    ) -> Response:
        require_component_id(component_id)

        def job() -> Response:
            exported = export_component_data(
                component_id=component_id,
                revision=revision,
                format=format_,
                bundle=bundle,
                revision_store=deps.revision_store,
                frame_store=deps.frame_store,
                site_url=deps.site.public_site_url,
            )
            return Response(
                content=exported.data,
                media_type=exported.media_type,
                headers={
                    "Content-Disposition": artifact_content_disposition(exported.file_name),
                    "Cache-Control": _CACHE_CONTROL,
                },
            )

        return await run(job)
