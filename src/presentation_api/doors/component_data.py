"""The component data route serves the frame rows behind one component revision's shown values
as CSV, XLSX, or Parquet, bundled by default, through
`assembler.pipeline.export_component.export_component_data`.

The route belongs to the components door: `build_components_door` registers it on its router, and
it shares that door's executor, semaphore, timeout, and stores. The file of the card's shown values
is bounded by the chart limits the release serves (`assembler.limits.chart_limits`): the series a
component resolves, the points of each series, and a table's rows. A bundle of a card
whose `select` lists the members of one dimension, when the frame holds one the card leaves out,
also holds `data/<card-slug>-all-members.<format>`, the frame's rows at the periods the card shows
for every member with a value there, totals included (`assembler.pipeline.export_component`). The
frame bounds that file, since the frame store loads at most `PUBLISH_MAX_ROWS` (250,000) rows
(`presentation_store.frame_store`). The route builds either file in memory and serves the bytes
directly. A revision is immutable, and its stored creation time fixes its file name. Its bytes
match from one request to the next while the graph's labels and source documentation behind its
frame are unchanged, so the caller may cache the response for an hour. Bundle links sit under the
public site origin, `DFO_PUBLIC_SITE_URL`, which the door reads in its lifespan.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Path, Query
from fastapi.responses import Response

from assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
    export_component_data,
)
from datasets_api.artifact_delivery import artifact_content_disposition
from dfo_platform import ProblemSpec, refused
from materialise.formats import ExcelIllegalCharacterError
from presentation_api.codes import retryable_for
from presentation_api.path_params import require_component_id
from presentation_api.routes import COMPONENT_DATA_PATH

if TYPE_CHECKING:
    from presentation_api.doors.components import ComponentsDeps

COMPONENT_DATA_MEDIA_TYPES = (
    "application/zip",
    "text/csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.apache.parquet",
)
_CACHE_CONTROL = "private, max-age=3600"
COMPONENT_ID_DESCRIPTION = "the card's `cmp_` id, as its create returned it"
REVISION_DESCRIPTION = "the card revision, counted from 1"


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
        summary="Download a card's data",
        description=(
            "Return the rows behind every value a card revision shows, as a CSV, Excel or "
            "Parquet file. By default the file comes in a zip with the codes, a data package "
            "descriptor, the citation, and the sources; `bundle=false` returns the bare "
            "file. The rows are those of the frame the revision was stored on.\n\n"
            "Use `GET /api/presentation/components/{component_id}` for the card itself. A "
            "share's slot has its own data route, `GET "
            "/api/presentation/shares/{share_id}/slots/{slot}/data`.\n\n"
            "The reply is cacheable by the caller for one hour. The all-members file a zip can "
            "hold has at most 250,000 rows.\n\n"
            "Errors to handle:\n\n"
            "- An unknown card or revision answers `404` with code `not_found`, as does a card "
            "that shows no data, such as a note.\n"
            "- A frame DFO no longer holds answers `404` with code `frame_unavailable`.\n"
            "- An Excel file cannot hold some control characters, and a card whose values "
            "carry one answers `400` with code `request_invalid`. Ask for CSV or "
            "Parquet."
        ),
        response_description="The card's data file, zipped unless `bundle=false`.",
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
        component_id: Annotated[str, Path(description=COMPONENT_ID_DESCRIPTION)],
        revision: int = Path(ge=1, description=REVISION_DESCRIPTION),
        format_: Literal["csv", "xlsx", "parquet"] = Query(
            "csv",
            alias="format",
            description="the file format: `csv`, `xlsx` or `parquet`. `csv` when left out",
        ),
        bundle: bool = Query(
            True,
            description="true to wrap the file in a zip with the codes, data package "
            "descriptor, citation and sources, false for the bare file. True when left out",
        ),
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
