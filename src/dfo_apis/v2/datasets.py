"""The datasets and versions route group: routes 6 and 8 to 11, mounted by
`DFO_V2_MOUNT_DATASETS`.

- Route 6, `GET /v2/datasets/{id}`, serves the dataset in the `short` class: its `id`, `kind`,
  the canonical public definition of an identity version 2 dataset, its latest version as a
  route 9 item with `stale`, or `null` when it has none or the latest is withdrawn, the
  `sentence` of that latest version's facts, the number of its `variables`, `as_input`, what a
  calculation over the dataset reads (`stored_inputs.dataset_lines`), `checked_at` once a build
  confirmed it, and the link to its versions, with `Cache-Tag` naming the latest version.
  `stale` is `true` when the head is stale (`staleness.dataset_stale_reason`). A
  quarantined id answers `409 identity_quarantined`. The dataset is looked up read-only
  (`known.known_definition`). A dataset known only through a definition row an answer stored
  is served from that row while it hashes to the id, with `latest_version` `null`. The GET
  registers nothing, and route 8 promotes it.
- Route 8, `POST /v2/datasets/{id}/versions`, runs the request checks (`checks.json_body`), takes
  a `VersionRequest` body (`version_request`): `{}` for the latest version, `rebuild` naming a
  `cv_` to rebuild and `priority: "background"` for a build nobody waits on. `rebuild=` or
  `priority=` in the query answers `400 request_invalid` naming the parameter. It answers the
  stored latest version (`200`), a version built inside the wait (`201`) or the job (`202`),
  as `builds.request_version` decides. `format=` turns a `200` or
  `201` into a `303` to the data link. `Prefer: wait=N` waits up to N seconds (25 without it,
  at most 60) from the request's arrival. Admission and the job's dispatch finish first, each
  bounded by its own timeouts, and when they end past the deadline the route answers the job
  with no `Preference-Applied`. `Prefer: wait=0` asks for no wait: the route answers the job
  once it is dispatched, with `Preference-Applied: wait=0`. A failed job answers its problem.
  A build runs inline only while the request waits, and one still running as the wait ends, on
  any exit of the route, goes to the worker (`builds.end_inline`). A build that finds no slot free
  goes there too, and a request with no open wait left answers its job at once.
  Before any of that past the dataset id and the caller, it admits the request as `read-heavy`
  (`admission.Admission.admit`), taking a token of the caller's per-minute rate or answering
  `429 rate_limited` with `Retry-After`, and adding nothing to its daily count. The `build`
  limits, by the minute and by the day, count only the builds the request starts
  (`builds.request_version`). Every response from there on has the `X-RateLimit-*` headers of the
  `read-heavy` window, except a `429` of a `build` limit, which has that limit's.
- Route 9, `GET /v2/datasets/{id}/versions`, lists versions newest first in the `short` class,
  an empty page for a dataset known only by its definition row:
  `since=` lists later ones, paged by `page_size` and `page_token`. A token is bound to the
  dataset and the `since` that issued it. A withdrawn or replaced version is left out, since
  nothing more is published about it. `since=` of one still lists the versions built after it.
  `version=` answers `400 request_invalid` naming the parameter: route 10 reads one version.
- Route 10, `GET /v2/datasets/{id}/versions/{cv}`, serves route 8's body
  (`versions.version_facts`) in the `short` class with its strong ETag and
  `Cache-Tag: cv_...`. `page_token` pages `series` past the first `SERIES_PAGE_SIZE` entries,
  and a token of another version answers `400 request_invalid`. `view=`, `dimension=` or `q=`
  answers `400 request_invalid` naming the parameter: the drawing operation
  (`drawing_router`) serves the frame view.
- Route 11, `GET /v2/datasets/{id}/versions/{cv}/data`, answers a stored file by `302` to a
  storage URL signed for 5 minutes (`no-store`), and `format=json` by a page of rows read from
  the row groups of the version's named Parquet that contain them (`page_table`), the CSV's
  columns and cells with the names they were written with, in the `short` class, with
  a `page_token` bound to the version and the order. `order=newest` reads the file whole and
  sorts it (`newest_page`), a large one in its turn (`_sorting`). Each `302` of an anonymous
  caller adds one to its daily
  count of files (`admission.Admission.count_file`), and past the limit the file answers `429
  allowance_exhausted`. A page of rows and a refusal add nothing. A recorded object missing
  from the bucket answers
  `410 version_expired` with the rebuild request before any URL is signed, and a page past the
  instance's open page reads (`runtime.PageReads`) `503 capacity_exhausted`. Each format is read
  from the stored file `v2_versions.STORED_KEYS` names: `parquet` is the named Parquet, and `frame`
  the canonical frame whose rows the version id is computed from. `parquet`, `json` and `xlsx` of a
  version with no named Parquet answer `503 service_unavailable` with cause `file_pending`
  (`v2_versions.names_pending`). A file is signed
  under the name `{cv}.{extension}`, `.zip` for the bundle. A format the version cannot make
  (`v2_versions.can_make`) answers `404 not_found` naming the formats it can. An xlsx or bundle the version can make but has
  not stored is read from its newest file job, and the route writes nothing: publication and
  the `recover` task are responsible for every file job (`dispatch.recover_jobs`). A live job answers `503
  service_unavailable` with cause `file_pending` and the `Retry-After` the job gives
  (`jobs.ready_in`). No job answers the same with the `Retry-After` of the `recover` period
  (`dispatch.RECOVER_PERIOD`), and a failed job `recover` starts again or replaces answers it
  with the wait until `recover` may (`jobs.file_restart_at`) plus that period: a job that
  failed with action `retry` at the attempt cap waits `jobs.FILE_RESTART_BACKOFF`. A file whose
  newest job failed for good answers that job's problem, such as `422
  too_many_rows` for an xlsx of too many rows. A bundle of a version with a source on the
  licence deny-list answers `403 licence_not_redistributable` first. It takes `GET` alone, so
  a `POST` answers `405` with `Allow: GET`. With `columns=`, the CSV is streamed by this service
  with its other columns left out (`selected_columns`), after the checks a `302` has.

`GET /internal/presentation/datasets/{id}/versions/{cv}/drawing` (`drawing_router`) serves a
first-party drawing of a version to a caller with the `refresh` grant, `no-store`: route 10's
body with `presentation`, the frame's dimensions and available values, or with `dimension=`
the values of that dimension matching `q=`. It is not paged. It resolves a version as route 10
does, so an old `cv_` the pinned map has answers `308`, `no-store`, to the drawing of its kept
version, and an `ocv_` under a mapped `ops_` id, which has no version to draw, `404
version_unknown` with `next` naming the new dataset.

Routes 6 and 9 look the dataset id up read-only (`known.known_definition`), and route 8
promotes a dataset known only by its definition row (`builds.stored_dataset`). Routes 10 and 11
read the version by its row (`known.resolve_version`) and answer a withdrawn, replaced or
expired version with its `410`. A token of another query answers `400 request_invalid`.

An old id the id map has moves. On routes 6, 8 and 9 it answers `308` to the same path on its
identity version 2 dataset, with the query kept (`known.DatasetMoved`). On routes 10 and 11 a
version with a row under the path's dataset is served there, moved dataset or not. An old `cv_`
the pinned map maps under the path's dataset answers `308` to the kept version under its
dataset. Any other version of a moved dataset answers `404 version_unknown` with `next` naming
the new dataset. An `ops_` id is an old id alone: mapped, it answers `308` on routes 6, 8 and 9
as above, a `cv_` under it answers as under any moved dataset, and an `ocv_` under it answers
`308` to the new dataset alone. A dataset id outside the `spec_` grammar, an `ops_` id the map
does not have, or a version id outside the `cv_` grammar answers `404 not_found` on every route.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import re
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack
from datetime import datetime, timedelta
from typing import Annotated, Any, BinaryIO, Literal, cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN, parse_time_period
from dfo_frame_grammar.columnar import array_kernel
from fastapi import APIRouter, Depends, Query, Request, Response

from dfo_analysis_engine.definition.as_input import as_input
from dfo_apis.datasets.admission.classes import current_classes
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.analysis.builds.base_definitions import variables_between_parties
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, dataset_lines
from dfo_apis.datasets.analysis.builds.variable_names import variable_count
from dfo_apis.datasets.execution.licences import restricted_sources
from dfo_apis.datasets.runtime.delivery import Delivery
from dfo_apis.datasets.serving.builds.files import NAMED_MEDIA_TYPE
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.price_basis import version_price_basis
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    dataset_stale_reason,
    not_refreshed,
)
from dfo_apis.datasets.serving.operations.dispatch import RECOVER_PERIOD
from dfo_apis.datasets.serving.operations.jobs import (
    file_restart_at,
    problem_for,
    ready_in,
)
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database import saved_frames, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import PublicFormat, RecordedFile, Version, VersionCursor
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
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.timings import phase

DEFAULT_WAIT_SECONDS = 25
FILE_PENDING_RETRY_AFTER_SECONDS = 30
PAGE_SIZE_DEFAULT = 50
PAGE_SIZE_MAX = 500

# A version reference needs a purge tag. Keep the header below 8 KiB even for a
# request for 500 references. The next link retains the requested page size.
_VERSION_REFS_PER_PAGE = 200
PAGE_READS_RETRY_AFTER_SECONDS = 1
LARGE_SORTS_RETRY_AFTER_SECONDS = 5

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
RowOrder = Literal["file", "newest"]

LARGE_SORT_BYTES = 1 << 20
"""The stored size past which a sorted page waits for its turn. A smaller file, of about 100,000
rows at most, sorts in about 0.15 s."""


def _dumps(body: object) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str).encode()


def _registered_dataset(runtime: DatasetsRuntime, dataset_id: str) -> None:
    """Read the id map and the registry for `dataset_id` (`known.registered_dataset`).

    Raises:
        DatasetMoved: the id map has `dataset_id`.
    """
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        registered_dataset(tx, dataset_id)


def _check_dataset_id(
    runtime: DatasetsRuntime, dataset_id: str, *, version_id: str | None = None
) -> None:
    """Pass a `spec_` id, and a `cv_` (`version_id`) under an `ops_` id, which
    `known.resolve_version` answers as under any dataset id: a `308` for an old `cv_` the pinned
    map maps under it, and `404 version_unknown` with `next` naming the dataset a mapped `ops_`
    moved to. An `ops_` id the id map has moves: a dataset route answers `308` to the same path
    on its new id, and an `ocv_` of it `308` to the new dataset alone.

    Raises:
        DatasetMoved: a mapped `ops_` id on a dataset route.
        Relocated: an `ocv_` under a mapped `ops_` id.
        ProblemError: `404 not_found` for any other id.
    """
    if re.fullmatch(_SPEC_ID, dataset_id):
        return
    if not re.fullmatch(_OPS_ID, dataset_id):
        raise ProblemError("not_found", detail=f"No dataset {dataset_id}.")
    if version_id is not None and re.fullmatch(_VERSION_ID, version_id):
        return
    if version_id is None or re.fullmatch(_DERIVED_VERSION_ID, version_id):
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    """The `200` or `201` with the live facts, which for a request for the `latest` version warn of
    newer data that could not be checked (`staleness.not_refreshed`), or the `303` to the data link with `format`,
    each with `headers`, the request's rate count among them. The version is read again
    through `available_version` in the transaction that reads its facts, so a version
    withdrawn since the caller read it answers its `410`."""
    location = version_href(version.dataset_id, version.version_id)
    serving = serving_release(runtime) if latest else None
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    tx: Transaction, version: Version, *, site: str, series_from: int = 0
) -> dict[str, Any]:
    """Routes 8 and 10's body for `version` (`versions.version_facts`), read in `tx`, which
    `latest_ends.with_latest_ends` completes once `tx` is closed."""
    return version_facts(
        version,
        sources=v2_versions.version_sources(tx, version.version_id),
        later=later_files(tx, version),
        data_built_at=v2_versions.data_built_at(tx, version),
        site=site,
        series_from=series_from,
    )


def version_request(body: object) -> tuple[str | None, bool]:
    """The `rebuild` version and whether `priority` is `background` of a `VersionRequest`
    body: `{}`, or an object of `rebuild`, a `cv_` id, and `priority`, `background`.

    Raises:
        ProblemError: `400 request_invalid` at the member at fault for any other body.
    """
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
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        return v2_versions.get_version(tx, version_id)


def datasets_router(
    cell: RuntimeCell | None = None, *, allowed_origins: frozenset[str] = frozenset()
) -> APIRouter:
    """Routes 8 to 11, reading the runtime in `cell`. `allowed_origins` is the first-party
    allow-list route 8's `Origin` check reads. Without a cell the group declares no route."""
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
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
        # A default, not `Annotated`: the module's postponed annotations cannot name this
        # function's local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        rebuild, background = version_request(body)
        # An `ops_` id reads the id map, and the id map comes before admission, so a mapped old
        # id answers 308 without a token: off the event loop, as every store read here. A
        # rebuild reads its named version first (`builds.request_version`), so a dataset the
        # id map moved does not hide the version.
        await blocking(_check_dataset_id, runtime, dataset_id)
        if rebuild is None:
            await blocking(_registered_dataset, runtime, dataset_id)
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS, count_daily=False)
        caller = admitted.caller
        # Read before the request, so a malformed wait starts no build. The wait's deadline
        # counts admission, the build's start, its dispatch and every poll.
        wait = prefer_wait(request, default=DEFAULT_WAIT_SECONDS)
        deadline = wait_deadline(wait) if wait else None
        waiting = ExitStack()
        held = False

        def hold_wait() -> float | None:
            # The wait opens before the job exists, so only a request that waits builds inline.
            # The build of a request with no free wait goes to the worker.
            nonlocal held
            if not background and deadline is not None and time.monotonic() < deadline:
                held = waiting.enter_context(wait_slot(runtime.waits, caller))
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
                    # When admission and the dispatch end past the deadline, the route does
                    # not wait, and the job answers without `Preference-Applied`.
                    if time.monotonic() < deadline:
                        run = outcome.inline
                        ended = None if run is None else run.ended_event()
                        job = await wait_for_job(runtime, job, deadline=deadline, ended=ended)
                        headers["Preference-Applied"] = f"wait={wait}"
                elif not background and deadline is None:
                    # `wait=0` holds an open wait only to say it applied it.
                    with wait_slot(runtime.waits, caller) as admitted_wait:
                        if admitted_wait:
                            headers["Preference-Applied"] = "wait=0"
            finally:
                if outcome.inline is not None:
                    # Off the event loop: it waits up to `builds.INLINE_STOP_SECONDS` for the build.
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
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            # A dataset known only by its definition row has no version row, so its page
            # is empty. A quarantined dataset lists the versions it has.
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
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
        order: Annotated[RowOrder, Query()] = "file",
    ) -> Response:
        runtime = cell.get()
        caller = runtime.caller_of(request)
        if order != "file" and format != "json":
            raise ProblemError(
                "request_invalid",
                detail=f"format={format} has the order of the file. Choose an order with "
                "format=json.",
                parameter="order",
            )
        asked = None if columns is None else asked_columns(columns, file_format=format)
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
        _check_version_id(dataset_id, version_id)
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
            return _json_rows(
                runtime, request, found, page_size=page_size, page_token=page_token, order=order
            )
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
    """The drawing operation's answer for `version_id` of `dataset_id`: route 10's body with
    `presentation` (`chart.frame_view`), `no-store`, for a caller `drawing_router` has admitted.
    A version is resolved and refused as route 10 resolves it, and a mapped old version answers
    `308` to the drawing of its kept version. An `ocv_` under a mapped `ops_` id has no
    successor version to draw, so it answers `404 version_unknown` with `next` naming the
    dataset the id moved to.

    Raises:
        Relocated: a pinned version the map has (`known.resolve_version`).
        ProblemError: route 10's refusals, and the `404` for an `ocv_` of a moved `ops_` id.
    """
    try:
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
    except Relocated as moved:
        raise version_unknown(version_id, dataset_id, moved_to=moved.new_dataset_id) from None
    _check_version_id(dataset_id, version_id)
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        found = resolve_version(tx, dataset_id=dataset_id, version_id=version_id)
        body = _facts_body(tx, found, site=site)
        traces = read_traces(tx, found)
    body = with_latest_ends(body, traces, runtime=runtime)
    body.pop("next_page_token", None)
    body["presentation"] = _frame_view(runtime, found, dimension=dimension, query=query)
    return cached_response(request, _dumps(body), CacheClass.NO_STORE, tags=(found.version_id,))


def drawing_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    """The dataset drawing operation (`DRAWING_PATH`), reading the runtime in `cell`. It admits
    a caller of `principals` with the `refresh` grant (`LIVE_REFRESH_PRINCIPAL`), which ai and
    the website send, before the request is read, as every first-party operation does
    (`service.first_party_route_class`). A request with no principal proof answers `401
    unauthenticated` and a proof without the grant `403 forbidden`, whatever its query."""
    router = APIRouter(route_class=first_party_route_class(principals))
    site = PublicSiteSettings().public_site_url

    @router.get(REFERENCE_PATH)
    @page_handler
    def get_saved_reference(
        dataset_id: str, version_id: str, request: Request, expand: Literal["timing"] | None = None
    ) -> Response:
        with cell.get().store.transaction(deadline=bounded_deadline(None)) as tx:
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
        with cell.get().store.transaction(deadline=bounded_deadline(None)) as tx:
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
    """The dataset `dataset_id` as route 6 serves it (`known.known_definition`).

    Raises:
        ProblemError: `409 identity_quarantined` for a quarantined id, and `dataset_unknown`
            for one neither the registry nor a definition row records.
        DatasetMoved: the id map has `dataset_id`.
    """
    try:
        return known_definition(tx, dataset_id)
    except DefinitionQuarantined:
        raise quarantined(dataset_id) from None


def stored_definition(known: KnownDefinition) -> dict[str, Any] | None:
    """The canonical public definition of `known`: the identity version 2 bytes its id hashes
    (`runtime.registry_bytes`), the registry's or those of the definition row it is known by.
    `None` for a version 1 definition, which has no public form, and for a registered identity
    version 2 dataset this process does not read."""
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
    """What a calculation over the dataset `known` reads (`stored_inputs.dataset_lines`), whose
    public form is `definition`. `None` for a dataset this process does not read, one that no
    version of can build (`unread_members`), and one with a definition under it that is gone."""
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
    """Whether the code index of the bound release observes a statistical variable between parties
    (`base_definitions.variables_between_parties`). Routes take it before their store transaction
    opens, as they take `builds.serving_release`."""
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
    """Route 6's body for `known`. Only an identity version 2 dataset has a `definition`
    (`stored_definition`), since a version 1 definition has no public form in the contract's
    schema. A dataset known only by its definition row has no dataset row, so no latest version.
    `title` and `sentence` are those of the latest version of a base dataset, and are left out while the
    dataset has none, and for a calculation, whose versions each have their own.
    `latest_version.stale` is whether the head is stale (`staleness.dataset_stale_reason`)
    under the serving release `serving`, also while route 8 leaves its next build for later.
    `as_input` is what a calculation over the dataset reads (`_input_facts`), with
    `observed_between_parties` from `between_parties`, and `variables` how many variables its
    latest version has."""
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
    """Refuse the bundle of a version one of whose sources is on the licence deny-list
    (`licences.restricted_sources`), read on every request, so a source added to the list
    withdraws its bundles' links.

    Raises:
        ProblemError: `403 licence_not_redistributable`.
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
    """`404 not_found` for a format `version` cannot make (`v2_versions.can_make`), naming
    the formats it can."""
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
    """The problem of a prepared file (`FILE_KINDS`) `version` can write and has not stored, read
    from its newest file job and writing nothing. A live job answers `503
    service_unavailable` with cause `file_pending` and its wait (`jobs.ready_in`). No job
    answers the same with the `recover` period. A failed job that `recover` starts again or
    replaces answers it with the wait until `recover` may (`jobs.file_restart_at`) plus the
    period, so the caller asks again once the file can be ready. A job that failed for good
    answers its problem."""
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    pages = (
        runtime.page_reads.holding() if current_classes() is None else contextlib.nullcontext(True)
    )
    try:
        with pages as admitted:
            if not admitted:
                raise ProblemError(
                    "capacity_exhausted",
                    detail="Every frame reader is busy.",
                    retry_after=PAGE_READS_RETRY_AFTER_SECONDS,
                )
            with runtime.request_scope(), runtime.files.open(tier, name, size=size) as stream:
                return frame_view(
                    stream,
                    version=version,
                    dimension=dimension,
                    query=query,
                    datasets=runtime.store,
                    enrichment=runtime.enrichment,
                    price_basis=version_price_basis(version),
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
        # `frame_view` names its arguments by pointer; here they are the query's `dimension`
        # and `q`.
        parameter = {"/dimension": "dimension", "/query": "q"}.get(exc.pointer)
        raise ProblemError("request_invalid", detail=exc.detail, parameter=parameter) from None


def _file_link(
    runtime: DatasetsRuntime, version: Version, file_format: PublicFormat, recorded: RecordedFile
) -> Response:
    """The `302` to a signed URL of `version`'s `recorded` file."""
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
    """`410 version_expired` with the rebuild request, for a recorded object of `version` that is
    missing from the bucket. `what` names the object, as "rows"."""
    return ProblemError(
        "version_expired",
        detail=f"Storage no longer holds the {what} of {version.version_id}. Rebuild the "
        "version to read it again.",
        next_requests=[rebuild_request(version.dataset_id, version.version_id)],
    )


def _token_invalid() -> ProblemError:
    return ProblemError("request_invalid", detail="The page_token is not one this route issued.")


def _row_offset(page_token: str | None, version: Version, order: RowOrder) -> int:
    """The first row the `page_token` of `version`'s rows in `order` names, 0 without a token.

    Raises:
        ProblemError: `400 request_invalid` for a token of another version or order, or a
            malformed one.
    """
    if page_token is None:
        return 0
    decoded = decode_page_token(page_token)
    if not isinstance(decoded, dict) or decoded.get("v") != version.version_id:
        raise _token_invalid()
    if decoded.get("order", "file") != order:
        raise _token_invalid()
    offset = decoded.get("o")
    if type(offset) is not int or offset < 0:
        raise _token_invalid()
    return offset


def page_table(source: BinaryIO, *, offset: int, page_size: int) -> tuple[pa.Table, int]:
    """The rows `offset` to `offset + page_size` of the Parquet file `source` as stored, and the
    file's row count. Only the row groups that contain those rows are read, so a page of a large
    file reads its footer and a few row groups."""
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


def newest_page(source: BinaryIO, *, offset: int, page_size: int) -> tuple[pa.Table, int]:
    """The rows `offset` to `offset + page_size` of the Parquet file `source` with the period that
    ends last first and the largest value first within one, and the file's row count. Equal rows
    keep the file's order, and a row without a value is the last of its period.

    It reads two columns whole to place the rows, then the row groups that have the page one at a
    time. On 2 million rows that is 2 to 3 s of processor time and about 150 MiB.
    """
    parquet = pq.ParquetFile(source)
    metadata = parquet.metadata
    keys = parquet.read(columns=[TIME_PERIOD_COLUMN, VALUE_COLUMN], use_threads=False)
    periods = keys.column(TIME_PERIOD_COLUMN).combine_chunks().dictionary_encode()
    spelled = cast("list[str]", periods.dictionary.to_pylist())
    ends = [(cell.end, cell.start) for cell in map(parse_time_period, spelled)]
    rank = {end: at for at, end in enumerate(sorted(ends))}
    period = pa.array([rank[end] for end in ends], pa.int32()).take(periods.indices)
    placed = array_kernel(
        "sort_indices",
        pa.table({"period": period, "value": keys.column(VALUE_COLUMN)}),
        sort_keys=[("period", "descending"), ("value", "descending")],
    )
    wanted = cast("list[int]", placed.slice(offset, page_size).to_pylist())
    del keys, periods, period, placed
    in_file = sorted(wanted)
    found = [parquet.schema_arrow.empty_table()]
    start = 0
    for index in range(metadata.num_row_groups):
        end = start + metadata.row_group(index).num_rows
        held = [row - start for row in in_file if start <= row < end]
        if held:
            group = parquet.read_row_group(index, use_threads=False)
            found.append(group.take(pa.array(held)))
        start = end
    place = {row: at for at, row in enumerate(in_file)}
    page = pa.concat_tables(found).take(pa.array([place[row] for row in wanted], pa.int64()))
    return page, metadata.num_rows


@contextlib.contextmanager
def _sorting(runtime: DatasetsRuntime, size: int) -> Generator[None]:
    """The turn of a sort of a file of `size` bytes, for the block. Large ones run one at a time
    with one waiting, so they leave the instance's other page reads free.

    Raises:
        ProblemError: `503 capacity_exhausted` for a large sort past the one that waits.
    """
    if size <= LARGE_SORT_BYTES:
        yield
        return
    with runtime.large_sorts.holding() as admitted:
        if not admitted:
            raise ProblemError(
                "capacity_exhausted",
                detail="Two large versions are being sorted on this instance.",
                retry_after=LARGE_SORTS_RETRY_AFTER_SECONDS,
            )
        with runtime.sorting_turn:
            yield


def _json_rows(
    runtime: DatasetsRuntime,
    request: Request,
    version: Version,
    *,
    page_size: int,
    page_token: str | None,
    order: RowOrder,
) -> Response:
    """A page of the version's rows, read from the row groups of its named Parquet that contain
    them, so every page states the names the file has and no page reads the graph. A Parquet
    object missing from the bucket answers `410 version_expired` with the rebuild request, and a
    read past the instance's open page reads (`PageReads`) answers `503 capacity_exhausted`."""
    offset = _row_offset(page_token, version, order)
    tier, object_name = file_location(version, "data")
    size = version.files["data"].bytes
    try:
        pages = (
            runtime.page_reads.holding()
            if current_classes() is None
            else contextlib.nullcontext(True)
        )
        with pages as admitted:
            if not admitted:
                raise ProblemError(
                    "capacity_exhausted",
                    detail="Every row-page read on this instance is busy.",
                    retry_after=PAGE_READS_RETRY_AFTER_SECONDS,
                )
            with (
                runtime.request_scope(),
                runtime.files.open(tier, object_name, size=size) as source,
            ):
                if order == "file":
                    table, total = page_table(source, offset=offset, page_size=page_size)
                else:
                    with _sorting(runtime, size):
                        whole = io.BytesIO(source.read())
                        table, total = newest_page(whole, offset=offset, page_size=page_size)
                rows = table.to_pylist()
    except ObjectMissing:
        raise _expired(version, what="rows") from None
    page: dict[str, Any] = {"items": rows}
    if offset + page_size < total:
        following: dict[str, Any] = {"v": version.version_id, "o": offset + page_size}
        if order != "file":
            following["order"] = order
        page["next_page_token"] = encode_page_token(following)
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
    "newest_page",
    "page_table",
    "served_definition",
    "stored_definition",
    "version_request",
]
