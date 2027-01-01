"""The datasets and versions route group: routes 6 and 8 to 11, mounted with the Datasets surface.

A GET registers nothing and writes no file job: route 8 promotes a definition row, and publication
and the `recover` task are responsible for file jobs. An old id the id map has answers `308` on a
dataset route. A version is read by its row, served under the path's dataset even when that dataset
has moved, and answers `410` once withdrawn, replaced or expired.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from datetime import datetime, timedelta
from typing import Annotated, Any, BinaryIO, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import APIRouter, Depends, Query, Request, Response

from dfo_analysis_engine.definition.as_input import as_input
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.analysis.builds.base_definitions import variables_between_parties
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, dataset_lines
from dfo_apis.datasets.analysis.builds.variable_names import variable_count
from dfo_apis.datasets.execution.licences import restricted_sources
from dfo_apis.datasets.runtime.delivery import Delivery
from dfo_apis.datasets.serving.builds.files import NAMED_MEDIA_TYPE
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    dataset_stale_reason,
    not_refreshed,
)
from dfo_apis.datasets.serving.builds.version_units import version_units
from dfo_apis.datasets.serving.operations.dispatch import RECOVER_PERIOD
from dfo_apis.datasets.serving.operations.jobs import (
    file_restart_at,
    problem_for,
    ready_in,
)
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database import saved_frames, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import (
    AnsweredVersion,
    PublicFormat,
    RecordedFile,
    Version,
    VersionCursor,
)
from dfo_apis.stores.specs.runtime import unread_members
from dfo_apis.v2.builds import (
    Served,
    end_inline,
    quarantined,
    request_version,
    serving_release,
)
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.codes import stored_problem
from dfo_apis.v2.deliveries import delivered, note_version, version_requested
from dfo_apis.v2.frame_timing import frame_timing
from dfo_apis.v2.head import read_method
from dfo_apis.v2.jobs import (
    job_body,
    job_href,
    job_retry_after,
    json_response,
    prefer_wait,
    wait_deadline,
    wait_for_job,
)
from dfo_apis.v2.known import (
    DefinitionQuarantined,
    KnownDefinition,
    Relocated,
    check_moved,
    known_definition,
    moved_derived_version,
    registered_dataset,
    resolve_version,
)
from dfo_apis.v2.latest_ends import read_traces, with_latest_ends
from dfo_apis.v2.limits.ledger import READ_HEAVY_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.saved_recipe import read_saved_recipe
from dfo_apis.v2.selected_columns import ColumnsStream, asked_columns, selected_csv
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.versions import (
    available_version,
    data_href,
    decode_page_token,
    encode_page_token,
    later_files,
    rebuild_changes,
    rebuild_request,
    saved_frame_replacement_problem,
    series_offset,
    version_facts,
    version_href,
    version_ref,
    version_unknown,
    wire_time,
)
from dfo_apis.v2.work import blocking, page_handler, wait_slot
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.telemetry.timings import phase

DEFAULT_WAIT_SECONDS = 25
FILE_PENDING_RETRY_AFTER_SECONDS = 30
PAGE_SIZE_DEFAULT = 50
PAGE_SIZE_MAX = 500

# A version reference needs a purge tag, and this keeps the header below 8 KiB. The next link
# retains the requested page size.
_VERSION_REFS_PER_PAGE = 200

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_DERIVED_VERSION_ID = r"^ocv_[0-9a-f]{32}$"
_VERSION_ID = r"^cv_[0-9a-f]{32}$"
_EXTENSIONS = {
    "csv": "csv",
    "parquet": "parquet",
    "frame": "frame.parquet",
    "xlsx": "xlsx",
    "bundle": "zip",
}
_MEDIA_TYPES = {
    "csv": "text/csv",
    "parquet": NAMED_MEDIA_TYPE,
    "frame": CANONICAL_FRAME_MEDIA_TYPE,
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "bundle": "application/zip",
}

FileFormat = Literal["csv", "parquet", "xlsx", "bundle"]
DataFormat = Literal["csv", "parquet", "frame", "xlsx", "bundle", "json"]


def _dumps(body: object) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str).encode()


def _registered_dataset(runtime: DatasetsRuntime, dataset_id: str) -> None:
    """Raises `DatasetMoved`."""
    with phase("pg_version"), runtime.store.transaction() as tx:
        registered_dataset(tx, dataset_id)


def _check_dataset_id(
    runtime: DatasetsRuntime, dataset_id: str, *, version_id: str | None = None
) -> None:
    """Pass a `spec_` id, and a `cv_` under an `ops_` id, which `known.resolve_version` answers.

    Raises `DatasetMoved`, `Relocated` (an `ocv_` under a mapped `ops_` id) and `ProblemError` (`410
    dataset_not_carried_over`, or `404 not_found`).
    """
    if re.fullmatch(_SPEC_ID, dataset_id):
        return
    if not re.fullmatch(_OPS_ID, dataset_id):
        raise ProblemError("not_found", detail=f"No dataset {dataset_id}.")
    if version_id is not None and re.fullmatch(_VERSION_ID, version_id):
        return
    if version_id is None or re.fullmatch(_DERIVED_VERSION_ID, version_id):
        with phase("pg_version"), runtime.store.transaction() as tx:
            if version_id is None:
                check_moved(tx, dataset_id)
            elif (moved := moved_derived_version(tx, dataset_id, version_id)) is not None:
                raise moved
    raise ProblemError("not_found", detail=f"No dataset {dataset_id}.")


def _check_version_id(dataset_id: str, version_id: str) -> None:
    if not re.fullmatch(_VERSION_ID, version_id):
        raise ProblemError("not_found", detail=f"No version {version_id} of {dataset_id}.")


def _version_response(
    runtime: DatasetsRuntime,
    version: Version,
    *,
    status_code: int,
    file_format: FileFormat | None,
    requested: Version | None,
    headers: dict[str, str],
    site: str,
    latest: bool,
) -> Response:
    """The `200` or `201` with the live facts, or the `303` to the data link with `format`.

    The version is read again in the transaction that reads its facts, so that one withdrawn since
    the caller read it answers its `410`.
    """
    location = version_href(version.dataset_id, version.version_id)
    serving = serving_release(runtime) if latest else None
    with phase("pg_version"), runtime.store.transaction() as tx:
        version = available_version(
            tx, dataset_id=version.dataset_id, version_id=version.version_id
        )
        if file_format is not None:
            return Response(
                status_code=303,
                headers={
                    **headers,
                    "Location": data_href(version.dataset_id, version.version_id, file_format),
                    "Cache-Control": CacheClass.NO_STORE.cache_control,
                },
            )
        body = _facts_body(tx, version, site=site)
        traces = read_traces(tx, version)
        if requested is not None:
            body.update(rebuild_changes(tx, requested, built=version))
        warning = not_refreshed(tx, version, serving=serving) if latest else None
    if warning is not None:
        body["warnings"] = [*body.get("warnings", ()), warning]
    body = with_latest_ends(body, traces, runtime=runtime)
    headers["Cache-Tag"] = version.version_id
    headers["Content-Location" if status_code == 200 else "Location"] = location
    return json_response(body, status_code=status_code, headers=headers)


def _facts_body(
    tx: Transaction, version: AnsweredVersion, *, site: str, series_from: int = 0
) -> dict[str, Any]:
    """`latest_ends.with_latest_ends` completes the body once `tx` is closed."""
    return version_facts(
        version,
        sources=v2_versions.version_sources(tx, version.version_id),
        later=later_files(tx, version),
        data_built_at=v2_versions.data_built_at(tx, version),
        site=site,
        series_from=series_from,
    )


def version_request(body: object) -> tuple[str | None, bool]:
    """Raises `ProblemError` (`400 request_invalid`)."""
    if not isinstance(body, dict):
        raise ProblemError(
            "request_invalid", detail="A version request body is a JSON object.", pointer=""
        )
    for name in body:
        if name not in ("rebuild", "priority"):
            raise ProblemError(
                "request_invalid",
                detail=f"A version request has no member {name!r}.",
                pointer="/" + name.replace("~", "~0").replace("/", "~1"),
            )
    rebuild = body.get("rebuild")
    if "rebuild" in body and not (isinstance(rebuild, str) and re.fullmatch(_VERSION_ID, rebuild)):
        raise ProblemError(
            "request_invalid", detail="rebuild names a cv_ version id.", pointer="/rebuild"
        )
    if "priority" in body and body["priority"] != "background":
        raise ProblemError(
            "request_invalid", detail='priority is "background".', pointer="/priority"
        )
    return rebuild, "priority" in body


def _stored_version(runtime: DatasetsRuntime, version_id: str) -> Version | None:
    with phase("pg_version"), runtime.store.transaction() as tx:
        return v2_versions.get_version(tx, version_id)


def datasets_router(
    cell: RuntimeCell | None = None, *, allowed_origins: frozenset[str] = frozenset()
) -> APIRouter:
    """Without a cell the group declares no route."""
    router = APIRouter()
    if cell is None:
        return router
    checked_body = json_body(allowed_origins=allowed_origins)
    site = PublicSiteSettings().public_site_url

    @router.get("/v2/datasets/{dataset_id}")
    @page_handler
    def get_dataset(dataset_id: str, request: Request) -> Response:
        runtime = cell.get()
        _check_dataset_id(runtime, dataset_id)
        serving = serving_release(runtime)
        observed_between_parties = between_parties(runtime)
        event = Delivery(spec_id=dataset_id, rows_served=0)
        with phase("pg_version"), runtime.store.transaction() as tx:
            body = dataset_body(
                tx,
                served_definition(tx, dataset_id),
                serving=serving,
                observed_between_parties=observed_between_parties,
                delivery=event,
            )
        latest = body["latest_version"]
        tags = (latest["id"],) if latest is not None else ()
        response = cached_response(request, _dumps(body), CacheClass.SHORT, tags=tags)
        return delivered(response, door="definition", event=event)

    @router.post("/v2/datasets/{dataset_id}/versions")
    async def post_version(
        dataset_id: str,
        request: Request,
        format: Annotated[FileFormat | None, Query()] = None,
        # A default, not `Annotated`: the module's postponed annotations cannot name this function's
        # local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        rebuild, background = version_request(body)
        # The id map comes before admission, so a mapped old id answers 308 without a token. Reads
        # stay off the event loop. A rebuild reads its named version first, so a moved dataset does
        # not hide it.
        await blocking(_check_dataset_id, runtime, dataset_id)
        if rebuild is None:
            await blocking(_registered_dataset, runtime, dataset_id)
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS, count_daily=False)
        caller = admitted.caller
        # Read before the request, so a malformed wait starts no build. The deadline counts
        # admission, the build's start, its dispatch and every poll.
        wait = prefer_wait(request, default=DEFAULT_WAIT_SECONDS)
        deadline = wait_deadline(wait) if wait else None
        waiting = ExitStack()
        held = False

        def hold_wait() -> float | None:
            # The wait opens before the job exists, so only a request that waits builds inline. The
            # build of a request with no free wait goes to the worker.
            nonlocal held
            if not background and deadline is not None and time.monotonic() < deadline:
                held = waiting.enter_context(wait_slot(caller))
            return deadline if held else None

        try:
            outcome = await request_version(
                runtime,
                dataset_id=dataset_id,
                caller=caller,
                priority="background" if background else "foreground",
                rebuild=rebuild,
                hold_wait=hold_wait,
                wait_declined=not background and wait == 0,
                disconnected=request.is_disconnected,
            )
        except BaseException:
            waiting.close()
            raise
        if isinstance(outcome, Served):
            response = await blocking(
                _version_response,
                runtime,
                outcome.version,
                status_code=200,
                file_format=format,
                requested=None,
                headers=admitted.window.headers(),
                site=site,
                latest=rebuild is None,
            )
            if not background:
                version_requested(outcome.version)
            return response
        job = outcome.job
        headers = admitted.window.headers()
        with waiting:
            try:
                if held:
                    assert deadline is not None
                    # Past the deadline the job answers without `Preference-Applied`.
                    if time.monotonic() < deadline:
                        run = outcome.inline
                        ended = None if run is None else run.ended_event()
                        job = await wait_for_job(runtime, job, deadline=deadline, ended=ended)
                        headers["Preference-Applied"] = f"wait={wait}"
                elif not background and deadline is None:
                    # `wait=0` takes an open wait only to say it applied it.
                    with wait_slot(caller) as admitted_wait:
                        if admitted_wait:
                            headers["Preference-Applied"] = "wait=0"
            finally:
                if outcome.inline is not None:
                    # Off the event loop: it waits for the build.
                    job = await asyncio.to_thread(end_inline, runtime, outcome.inline, job)
        if job.status == "succeeded" and job.result_version is not None:
            built = await blocking(_stored_version, runtime, job.result_version)
            if built is not None:
                response = await blocking(
                    _version_response,
                    runtime,
                    built,
                    status_code=201,
                    file_format=format,
                    requested=outcome.requested,
                    headers=headers,
                    site=site,
                    latest=rebuild is None,
                )
                if not background:
                    version_requested(built)
                return response
        if job.status == "failed":
            raise stored_problem(problem_for(job, caller.key), job_id=job.id)
        body_out = await blocking(job_body, runtime, job, caller=caller.key)
        headers |= {"Location": job_href(job.id), "Retry-After": str(job_retry_after(job))}
        return json_response(body_out, status_code=202, headers=headers)

    @router.get("/v2/datasets/{dataset_id}/versions")
    @page_handler
    def list_versions(
        dataset_id: str,
        request: Request,
        since: Annotated[str | None, Query(pattern=_VERSION_ID)] = None,
        page_size: Annotated[int, Query(ge=1, le=PAGE_SIZE_MAX)] = PAGE_SIZE_DEFAULT,
        page_token: Annotated[str | None, Query()] = None,
    ) -> Response:
        runtime = cell.get()
        _check_dataset_id(runtime, dataset_id)
        after: VersionCursor | None = None
        if page_token is not None:
            decoded = decode_page_token(page_token)
            if (
                not isinstance(decoded, dict)
                or decoded.get("d") != dataset_id
                or decoded.get("s") != since
            ):
                raise _token_invalid()
            try:
                after = VersionCursor(datetime.fromisoformat(decoded["b"]), str(decoded["v"]))
            except (KeyError, TypeError, ValueError):
                raise _token_invalid() from None
        with phase("pg_version"), runtime.store.transaction() as tx:
            # A dataset known only by its definition row has no version row, so its page is empty. A
            # quarantined dataset lists the versions it has.
            with contextlib.suppress(DefinitionQuarantined):
                known_definition(tx, dataset_id)
            floor: VersionCursor | None = None
            if since is not None:
                anchor = v2_versions.get_version(tx, since)
                if anchor is None or anchor.dataset_id != dataset_id:
                    raise version_unknown(since, dataset_id)
                floor = VersionCursor(anchor.built_at, anchor.version_id)
            page_size = min(page_size, _VERSION_REFS_PER_PAGE)
            found = v2_versions.list_versions(
                tx, dataset_id, limit=page_size + 1, after=after, since=floor
            )
            items, more = found[:page_size], len(found) > page_size
            data_built = v2_versions.data_built_ats(tx, items)
        page: dict[str, Any] = {
            "items": [
                version_ref(item, data_built_at=data_built[item.version_id], stale=None)
                for item in items
            ]
        }
        headers: dict[str, str] = {}
        if more:
            last = items[-1]
            token = encode_page_token(
                {"d": dataset_id, "s": since, "b": last.built_at.isoformat(), "v": last.version_id}
            )
            page["next_page_token"] = token
            query = request.url.include_query_params(page_token=token)
            headers["Link"] = f'<{query.path}?{query.query}>; rel="next"'
        response = cached_response(
            request, _dumps(page), CacheClass.SHORT, tags=(item.version_id for item in items)
        )
        response.headers.update(headers)
        return response

    @router.get("/v2/datasets/{dataset_id}/versions/{version_id}")
    @page_handler
    def get_version(
        dataset_id: str,
        version_id: str,
        request: Request,
        page_token: Annotated[str | None, Query()] = None,
    ) -> Response:
        runtime = cell.get()
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
        _check_version_id(dataset_id, version_id)
        with phase("pg_version"), runtime.store.transaction() as tx:
            found = resolve_version(tx, dataset_id=dataset_id, version_id=version_id)
            offset = 0 if page_token is None else series_offset(page_token, found)
            body = _facts_body(tx, found, site=site, series_from=offset)
            traces = read_traces(tx, found)
        body = with_latest_ends(body, traces, runtime=runtime)
        response = cached_response(
            request, _dumps(body), CacheClass.SHORT, tags=(found.version_id,)
        )
        event = Delivery(spec_id=found.dataset_id, rows_served=0)
        note_version(event, found, measures=True)
        return delivered(response, door="snapshot", event=event)

    @router.get("/v2/datasets/{dataset_id}/versions/{version_id}/data")
    @page_handler
    def get_data(
        dataset_id: str,
        version_id: str,
        request: Request,
        format: Annotated[DataFormat, Query()] = "csv",
        columns: Annotated[str | None, Query()] = None,
        page_size: Annotated[int, Query(ge=1, le=PAGE_SIZE_MAX)] = PAGE_SIZE_DEFAULT,
        page_token: Annotated[str | None, Query()] = None,
    ) -> Response:
        runtime = cell.get()
        caller = runtime.caller_of(request)
        asked = None if columns is None else asked_columns(columns, file_format=format)
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
        _check_version_id(dataset_id, version_id)
        with phase("pg_version"), runtime.store.transaction() as tx:
            found = resolve_version(tx, dataset_id=dataset_id, version_id=version_id)
            if format == "bundle":
                _check_licences(tx, found)
        if format != "json" and not v2_versions.can_make(
            found.files, v2_versions.STORED_KEYS[format]
        ):
            raise _cannot_make(found, format)
        if v2_versions.names_pending(found.files, format):
            raise _file_pending(found, format, FILE_PENDING_RETRY_AFTER_SECONDS)
        if format == "json":
            return _json_rows(runtime, request, found, page_size=page_size, page_token=page_token)
        stored_key = v2_versions.STORED_KEYS[format]
        recorded = found.files.get(stored_key)
        if recorded is None:
            raise _unwritten(runtime, found, format)
        event = Delivery(spec_id=found.dataset_id)
        note_version(event, found)
        # Each file has every row of its version.
        event.rows_served = event.rows_available
        try:
            if asked is None:
                response = _file_link(runtime, found, format, recorded)
                if read_method() == "GET":
                    runtime.admission.count_file(caller)
            else:
                response = selected_csv(runtime, found, recorded, caller=caller, asked=asked)
        except ObjectMissing:
            raise _expired(found, what=f"{format} file") from None
        try:
            return delivered(response, door="file_selector", event=event)
        except BaseException:
            if isinstance(response, ColumnsStream):
                response.release()
            raise

    return router


DRAWING_PATH = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/drawing"
REFERENCE_PATH = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/reference"
RECIPE_PATH = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/recipe"


def _certified_frame(tx: Transaction, dataset_id: str, version_id: str) -> saved_frames.SavedFrame:
    found = saved_frames.resolve_saved_frame(tx, dataset_id=dataset_id, version_id=version_id)
    if found is None:
        raise ProblemError("version_unknown", detail="No saved frame is available.")
    if isinstance(found, saved_frames.SavedFrameRefusal):
        if found.code == "identity_quarantined":
            raise quarantined(dataset_id)
        if found.code == "version_replaced":
            raise saved_frame_replacement_problem(tx, found)
        next_requests = None if found.target is None else [rebuild_request(*found.target)]
        raise ProblemError(found.code, next_requests=next_requests)
    return found


def version_drawing(
    runtime: DatasetsRuntime,
    request: Request,
    *,
    dataset_id: str,
    version_id: str,
    dimension: str | None,
    query: str | None,
    site: str,
) -> Response:
    """An `ocv_` under a mapped `ops_` id has no successor version to draw, so it answers `404
    version_unknown`. Raises `Relocated` and `ProblemError`.
    """
    try:
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
    except Relocated as moved:
        raise version_unknown(version_id, dataset_id, moved_to=moved.new_dataset_id) from None
    _check_version_id(dataset_id, version_id)
    with phase("pg_version"), runtime.store.transaction() as tx:
        found = resolve_version(tx, dataset_id=dataset_id, version_id=version_id)
        body = _facts_body(tx, found, site=site)
        traces = read_traces(tx, found)
    body = with_latest_ends(body, traces, runtime=runtime)
    body.pop("next_page_token", None)
    body["presentation"] = _frame_view(runtime, found, dimension=dimension, query=query)
    return cached_response(request, _dumps(body), CacheClass.NO_STORE, tags=(found.version_id,))


def drawing_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    """A caller is admitted before the request is read, as for every first-party operation."""
    router = APIRouter(route_class=first_party_route_class(principals))
    site = PublicSiteSettings().public_site_url

    @router.get(REFERENCE_PATH)
    @page_handler
    def get_saved_reference(
        dataset_id: str, version_id: str, request: Request, expand: Literal["timing"] | None = None
    ) -> Response:
        with cell.get().store.transaction() as tx:
            found = _certified_frame(tx, dataset_id, version_id)
            body: dict[str, object] = {"dataset": found.dataset, "version": found.version}
            if expand == "timing":
                body["timing"] = frame_timing(tx, found)
        return cached_response(request, _dumps(body), CacheClass.NO_STORE)

    @router.get(RECIPE_PATH)
    @page_handler
    def get_saved_frame_recipe(dataset_id: str, version_id: str, request: Request) -> Response:
        if not re.fullmatch(_OPS_ID, dataset_id) or not re.fullmatch(
            _DERIVED_VERSION_ID, version_id
        ):
            raise ProblemError("version_unknown", detail="No saved frame is available.")
        with cell.get().store.transaction() as tx:
            tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            _certified_frame(tx, dataset_id, version_id)
            recipe = read_saved_recipe(tx, dataset_id=dataset_id, version_id=version_id)
        body = {"dataset": dataset_id, "version": version_id, "recipe": recipe}
        return cached_response(request, _dumps(body), CacheClass.NO_STORE)

    @router.get(DRAWING_PATH)
    @page_handler
    def get_drawing(
        dataset_id: str,
        version_id: str,
        request: Request,
        dimension: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
        q: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
    ) -> Response:
        return version_drawing(
            cell.get(),
            request,
            dataset_id=dataset_id,
            version_id=version_id,
            dimension=dimension,
            query=q,
            site=site,
        )

    return router


def served_definition(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """Raises `ProblemError` (`409 identity_quarantined`, `dataset_unknown`) and `DatasetMoved`."""
    try:
        return known_definition(tx, dataset_id)
    except DefinitionQuarantined:
        raise quarantined(dataset_id) from None


def stored_definition(known: KnownDefinition) -> dict[str, Any] | None:
    """`None` for a version 1 definition, which has no public form, and for a registered version 2
    dataset this process does not read.
    """
    if known.dataset.identity_version == "2" and known.stored is not None:
        return json.loads(known.stored.identity_bytes)
    return None


def _input_facts(
    tx: Transaction,
    known: KnownDefinition,
    definition: Mapping[str, Any] | None,
    *,
    observed_between_parties: Callable[[str], bool],
) -> dict[str, Any] | None:
    """`None` for a dataset this process does not read, one no version of can build, or one with a
    definition under it that is gone.
    """
    if definition is None:
        if known.stored is None:
            return None
        definition = json.loads(known.stored.identity_bytes)
    elif "steps" not in definition and unread_members(definition):
        return None
    try:
        read = dataset_lines(tx, definition, between_parties=observed_between_parties)
    except InputUnreadable:
        return None
    return as_input(read.lines, depth=read.depth)


def between_parties(runtime: DatasetsRuntime) -> Callable[[str], bool]:
    """Routes take it before their store transaction opens."""
    with runtime.request_scope():
        return variables_between_parties(runtime.definition_deps().code_index)


def dataset_body(
    tx: Transaction,
    known: KnownDefinition,
    *,
    serving: ServingRelease,
    observed_between_parties: Callable[[str], bool],
    delivery: Delivery | None = None,
) -> dict[str, Any]:
    """Route 6's body for `known`.

    `title` and `sentence` are left out for a calculation, whose versions each have a different one.
    `latest_version.stale` is also true while route 8 leaves the next build for later.
    """
    dataset_id = known.dataset.id
    body: dict[str, Any] = {"id": dataset_id}
    definition = stored_definition(known)
    derived = definition is not None and ("inputs" in definition or "steps" in definition)
    body["kind"] = "derived" if derived else "base"
    head = v2_versions.get_head(tx, dataset_id)
    dataset = None if head is None else head.dataset
    latest = None
    if dataset is not None and dataset.latest_version is not None:
        latest = v2_versions.get_version(tx, dataset.latest_version)
        if latest is not None and v2_versions.get_withdrawal(tx, latest.version_id) is not None:
            latest = None
    if latest is not None and not latest.inputs:
        body |= {
            member: text
            for member in ("title", "sentence")
            if isinstance(text := latest.facts.get(member), str)
        }
    if definition is not None:
        body["definition"] = definition
    facts = _input_facts(tx, known, definition, observed_between_parties=observed_between_parties)
    if facts is not None:
        body["as_input"] = facts
    if latest is not None and (variables := variable_count(latest)) is not None:
        body["variables"] = variables
    if latest is not None and delivery is not None:
        note_version(delivery, latest, measures=True)
    if head is None or latest is None:
        body["latest_version"] = None
    else:
        stale = dataset_stale_reason(
            tx,
            head,
            serving=serving,
            now=v2_versions.database_now(tx),
            version=latest,
        )
        body["latest_version"] = version_ref(
            latest, data_built_at=v2_versions.data_built_at(tx, latest), stale=stale is not None
        )
    if dataset is not None and dataset.checked_at is not None:
        body["checked_at"] = wire_time(dataset.checked_at)
    body["links"] = {"versions": f"/v2/datasets/{dataset_id}/versions"}
    return body


def _check_licences(tx: Transaction, version: Version) -> None:
    """Refuse the bundle of a version with a source on the licence deny-list, read on every request,
    so that a newly listed source withdraws its bundles' links.
    """
    restricted = restricted_sources()
    listed = [
        f"{source.source} ({restricted[source.source]})"
        for source in v2_versions.version_sources(tx, version.version_id)
        if source.source in restricted
    ]
    if listed:
        raise ProblemError(
            "licence_not_redistributable",
            detail=f"The licence of {', '.join(listed)} does not allow redistribution, so "
            f"{version.version_id} has no bundle.",
        )


def _cannot_make(version: Version, file_format: PublicFormat) -> ProblemError:
    made = [
        made
        for made, stored_key in v2_versions.STORED_KEYS.items()
        if v2_versions.can_make(version.files, stored_key)
    ]
    return ProblemError(
        "not_found",
        detail=f"{version.version_id} has no {file_format} file and cannot make one. Its "
        f"files: {', '.join(made)}.",
    )


def _unwritten(
    runtime: DatasetsRuntime, version: Version, file_format: PublicFormat
) -> ProblemError:
    """The problem of a prepared file `version` can write and has not stored, read from its newest
    file job without writing. `Retry-After` is when the file can be ready.
    """
    with phase("pg_version"), runtime.store.transaction() as tx:
        newest = later_files(tx, version).get(file_format)
    if newest is not None and newest.status in ("queued", "running"):
        return _file_pending(version, file_format, ready_in(newest))
    wait = RECOVER_PERIOD
    if newest is not None and newest.status == "failed":
        restart_at = file_restart_at(newest)
        if restart_at is None:
            return stored_problem(newest.problem, job_id=newest.id)
        wait += max(restart_at - newest.read_at, timedelta(0))
    return _file_pending(version, file_format, math.ceil(wait.total_seconds()))


def _file_pending(version: Version, file_format: str, retry_after: int) -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail=f"The {file_format} file of {version.version_id} is not written yet.",
        cause="file_pending",
        retry_after=retry_after,
    )


def _frame_view(
    runtime: DatasetsRuntime, version: Version, *, dimension: str | None, query: str | None
) -> Mapping[str, object]:
    from dfo_apis.presentation.components.chart import frame_view
    from dfo_apis.presentation.components.selection import (
        FrameDiffers,
        FrameUnread,
        SelectionRejected,
    )

    if "parquet" not in version.files:
        raise _cannot_make(version, "frame")
    tier, name = file_location(version, "parquet")
    size = version.files["parquet"].bytes
    try:
        with runtime.request_scope(), runtime.files.open(tier, name, size=size) as stream:
            return frame_view(
                stream,
                version=version,
                dimension=dimension,
                query=query,
                datasets=runtime.store,
                enrichment=runtime.enrichment,
                units=version_units(version),
            )
    except ObjectMissing:
        raise _expired(version, what="frame") from None
    except MemoryError:
        raise ProblemError(
            "service_unavailable", detail="Component frame readers are busy."
        ) from None
    except (FrameUnread, FrameDiffers) as exc:
        raise ProblemError("service_unavailable", detail=str(exc)) from exc
    except SelectionRejected as exc:
        # `frame_view` names its arguments by pointer; here they are the query's `dimension` and
        # `q`.
        parameter = {"/dimension": "dimension", "/query": "q"}.get(exc.pointer)
        raise ProblemError("request_invalid", detail=exc.detail, parameter=parameter) from None


def _file_link(
    runtime: DatasetsRuntime, version: Version, file_format: PublicFormat, recorded: RecordedFile
) -> Response:
    tier, object_name = file_location(version, v2_versions.STORED_KEYS[file_format])
    url = runtime.files.signed_url(
        tier,
        object_name,
        sha256=recorded.sha256,
        content_type=_MEDIA_TYPES[file_format],
        filename=f"{version.version_id}.{_EXTENSIONS[file_format]}",
        method=read_method(),
    )
    return Response(
        status_code=302,
        headers={"Location": url, "Cache-Control": CacheClass.NO_STORE.cache_control},
    )


def _expired(version: Version, *, what: str) -> ProblemError:
    return ProblemError(
        "version_expired",
        detail=f"Storage no longer holds the {what} of {version.version_id}. Rebuild the "
        "version to read it again.",
        next_requests=[rebuild_request(version.dataset_id, version.version_id)],
    )


def _token_invalid() -> ProblemError:
    return ProblemError("request_invalid", detail="The page_token is not one this route issued.")


def _row_offset(page_token: str | None, version: Version) -> int:
    """Raises `ProblemError` (`400 request_invalid`)."""
    if page_token is None:
        return 0
    decoded = decode_page_token(page_token)
    if not isinstance(decoded, dict) or decoded.get("v") != version.version_id:
        raise _token_invalid()
    offset = decoded.get("o")
    if type(offset) is not int or offset < 0:
        raise _token_invalid()
    return offset


def page_table(source: BinaryIO, *, offset: int, page_size: int) -> tuple[pa.Table, int]:
    """Only the row groups that contain the page are read."""
    parquet = pq.ParquetFile(source)
    metadata = parquet.metadata
    groups: list[int] = []
    first_row = 0
    start = 0
    for index in range(metadata.num_row_groups):
        rows = metadata.row_group(index).num_rows
        if start + rows > offset and start < offset + page_size:
            if not groups:
                first_row = start
            groups.append(index)
        start += rows
    if not groups:
        return parquet.schema_arrow.empty_table(), metadata.num_rows
    return parquet.read_row_groups(groups).slice(offset - first_row, page_size), metadata.num_rows


def _json_rows(
    runtime: DatasetsRuntime,
    request: Request,
    version: Version,
    *,
    page_size: int,
    page_token: str | None,
) -> Response:
    """Rows come from the named Parquet, so no page reads the graph."""
    offset = _row_offset(page_token, version)
    tier, object_name = file_location(version, "data")
    size = version.files["data"].bytes
    try:
        with (
            runtime.request_scope(),
            runtime.files.open(tier, object_name, size=size) as source,
        ):
            table, total = page_table(source, offset=offset, page_size=page_size)
            rows = table.to_pylist()
    except ObjectMissing:
        raise _expired(version, what="rows") from None
    page: dict[str, Any] = {"items": rows}
    if offset + page_size < total:
        page["next_page_token"] = encode_page_token(
            {"v": version.version_id, "o": offset + page_size}
        )
    response = cached_response(request, _dumps(page), CacheClass.SHORT, tags=(version.version_id,))
    event = Delivery(spec_id=version.dataset_id, rows_served=len(rows))
    note_version(event, version)
    event.rows_available = total
    return delivered(response, door="observations", event=event)


__all__ = [
    "DEFAULT_WAIT_SECONDS",
    "DRAWING_PATH",
    "PAGE_SIZE_MAX",
    "between_parties",
    "dataset_body",
    "datasets_router",
    "drawing_router",
    "page_table",
    "served_definition",
    "stored_definition",
    "version_request",
]
