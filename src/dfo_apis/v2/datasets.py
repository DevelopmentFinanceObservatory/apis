"""The datasets and versions route group: routes 6 and 8 to 11, mounted by
`DFO_V2_MOUNT_DATASETS`.

- Route 6, `GET /v2/datasets/{id}`, serves the dataset in the `short` class: its `id`, `kind`,
  the canonical public definition of an identity version 2 dataset, its latest version as a
  route 9 item with `stale`, or `null` when it has none or the latest is withdrawn, the
  `sentence` of that latest version's facts, `checked_at` once a build confirmed it, and the
  link to its versions, with `Cache-Tag` naming the latest version. `stale` is `true` when
  the head is stale by the rule route 8 builds by (`staleness.dataset_stale_reason`). A
  quarantined id answers `409 identity_quarantined`. A dataset known only by the definition row an answer
  stored (`known.Defined`) is served from that row with `latest_version` `null`, and the
  route writes nothing: route 8 promotes it.
- Route 8, `POST /v2/datasets/{id}/versions`, runs the request checks (`checks.json_body`), takes
  the body `{}`, and answers the stored latest version (`200`), a version built inside the wait
  (`201`) or the job (`202`), as `builds.request_version` decides. `format=` turns a `200` or
  `201` into a `303` to the data link. `Prefer: wait=N` waits up to N seconds (25 without it,
  at most 60). A failed job answers its problem. Before any of that past the dataset id and
  the caller, it takes a token of the caller's per-minute `build` rate (`rates.CallerRates.meter`)
  or answers `429 rate_limited` with `Retry-After`, and every response from there on has the
  count's `X-RateLimit-*` headers.
- Route 9, `GET /v2/datasets/{id}/versions`, lists versions newest first in the `short` class,
  an empty page for a dataset known only by its definition row:
  `since=` lists later ones, `version=` that one, paged by `page_size` and `page_token`. A
  token is bound to the dataset and the `since` that issued it. A withdrawn or replaced version
  is left out, and `version=` of one answers `404 not_found`, since nothing more is published
  about it. `since=` of one still lists the versions built after it.
- Route 10, `GET /v2/datasets/{id}/versions/{cv}`, serves the stored facts in the `stored`
  class with `Cache-Tag: cv_...`. `page_token` pages `series` past the first
  `SERIES_PAGE_SIZE` entries, and a token of another version answers `400 request_invalid`.
- Route 11, `GET /v2/datasets/{id}/versions/{cv}/data`, answers a stored file by `302` to a
  storage URL signed for 5 minutes (`no-store`), and `format=json` by a page of rows read from
  the row groups of the stored Parquet that contain them (`page_rows`), in the `short` class, with
  a `page_token` bound to the version. A recorded object missing from the bucket answers
  `410 version_expired` with the rebuild request before any URL is signed, and a page past the
  instance's open page reads (`runtime.PageReads`) `503 capacity_exhausted`. A file is signed
  under the name `{cv}.{extension}`, `.zip` for the bundle. A format the version cannot make
  (`v2_versions.can_make`) answers `404 not_found` naming the formats it can. An xlsx or bundle the version can make but has
  not stored is read from its newest file job, and the route writes nothing: publication and
  the `recover` task are responsible for every file job (`dispatch.recover_jobs`), apart from the
  one the route queues and dispatches for a prepared file whose recorded object the bucket
  lost, which it forgets in the same transaction (`_requeued_lost_file`). A live job answers `503
  service_unavailable` with cause `file_pending` and the `Retry-After` the job gives
  (`jobs.ready_in`). No job answers the same with the `Retry-After` of the `recover` period
  (`dispatch.RECOVER_PERIOD`), and a failed job `recover` starts again or replaces answers it
  with the wait until `recover` may (`jobs.file_restart_at`) plus that period: a job that
  failed with action `retry` at the attempt cap waits `jobs.FILE_RESTART_BACKOFF`. A file whose
  newest job failed for good answers that job's problem, such as `422
  too_many_rows` for an xlsx of too many rows. A bundle of a version with a source on the
  licence deny-list answers `403 licence_not_redistributable` first. It takes `GET` alone, so
  a `POST` answers `405` with `Allow: GET`.

Routes 6, 8 and 9 resolve the dataset id (`known.resolve_dataset`). Routes 10 and 11 read the
version by its row (`known.resolve_version`) and answer a withdrawn, replaced or expired
version with its `410`. A token of another query answers `400 request_invalid`.

An old id the id map has moves. On routes 6, 8 and 9 it answers `308` to the same path on its
identity version 2 dataset, with the query kept (`known.DatasetMoved`). On routes 10 and 11 a
version with a row under the path's dataset is served there, moved dataset or not. An old
`cv_` the pinned map maps under the path's dataset answers `308` to the kept version under its
dataset. Any other
version of a moved dataset answers `404 not_found` with `next` naming the new dataset. An `ops_`
id is an old id alone: mapped, it answers `308` on routes 6, 8 and 9 as above, a `cv_` under
it answers as under any moved dataset, and an `ocv_` under it answers `308` to the new dataset
alone. A dataset id outside the `spec_` grammar, or an
`ops_` id the map does not have, answers `404 not_found` on every route.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import datetime, timedelta
from typing import Annotated, Any, BinaryIO, Literal, cast

import pyarrow.parquet as pq
from fastapi import APIRouter, Depends, Query, Request, Response

from dfo_apis.datasets.doors.computed.export_files import restricted_sources
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.staleness import ServingRelease, dataset_stale_reason
from dfo_apis.datasets.serving.operations.dispatch import RECOVER_PERIOD, dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import (
    FILE_KINDS,
    FileKind,
    file_restart_at,
    insert_file_job,
    ready_in,
)
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import FileFormat as StoredFormat
from dfo_apis.stores.database.v2_versions import RecordedFile, Version, VersionCursor
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.v2.builds import Served, quarantined, request_version, serving_release
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.callers import v2_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.codes import stored_problem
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
    Defined,
    Registered,
    check_moved,
    moved_derived_version,
    resolve_dataset,
    resolve_version,
)
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.rates import RateClass
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.versions import (
    available_version,
    data_href,
    decode_page_token,
    encode_page_token,
    later_files,
    live_facts,
    rebuild_changes,
    rebuild_request,
    series_offset,
    stored_facts,
    version_href,
    version_ref,
    wire_time,
)

DEFAULT_WAIT_SECONDS = 25
FILE_PENDING_RETRY_AFTER_SECONDS = 30
PAGE_SIZE_DEFAULT = 50
PAGE_SIZE_MAX = 500
PAGE_READS_RETRY_AFTER_SECONDS = 1

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_DERIVED_VERSION_ID = r"^ocv_[0-9a-f]{32}$"
_VERSION_ID = r"^cv_[0-9a-f]{32}$"
_EXTENSIONS = {"csv": "csv", "parquet": "parquet", "xlsx": "xlsx", "bundle": "zip"}
_MEDIA_TYPES = {
    "csv": "text/csv",
    "parquet": "application/vnd.apache.parquet",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "bundle": "application/zip",
}

FileFormat = Literal["csv", "parquet", "xlsx", "bundle"]
DataFormat = Literal["csv", "parquet", "xlsx", "bundle", "json"]


def _dumps(body: object) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str).encode()


def _check_dataset_id(
    runtime: DatasetsRuntime, dataset_id: str, *, version_id: str | None = None
) -> None:
    """Pass a `spec_` id, and a `cv_` (`version_id`) under an `ops_` id, which
    `known.resolve_version` answers as under any dataset id: a `308` for an old `cv_` the
    pinned map maps under it, and `404 not_found` with `next` naming the dataset a mapped `ops_` moved to. An
    `ops_` id the id map has moves: a dataset route answers `308` to the same path on its new
    id, and an `ocv_` of it `308` to the new dataset alone.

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
        with runtime.store.transaction() as tx:
            if version_id is None:
                check_moved(tx, dataset_id)
            elif (moved := moved_derived_version(tx, dataset_id)) is not None:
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
) -> Response:
    """The `200` or `201` with the live facts, or the `303` to the data link with `format`.
    The version is read again through `available_version` in the transaction that reads its
    facts, so a version withdrawn since the caller read it answers its `410`."""
    location = version_href(version.dataset_id, version.version_id)
    with runtime.store.transaction() as tx:
        version = available_version(
            tx, dataset_id=version.dataset_id, version_id=version.version_id
        )
        if file_format is not None:
            return Response(
                status_code=303,
                headers={
                    "Location": data_href(version.dataset_id, version.version_id, file_format),
                    "Cache-Control": CacheClass.NO_STORE.cache_control,
                },
            )
        body = live_facts(version, later=later_files(tx, version))
        if requested is not None:
            body.update(rebuild_changes(tx, requested, built=version))
    headers["Content-Location" if status_code == 200 else "Location"] = location
    return json_response(body, status_code=status_code, headers=headers)


def _stored_version(runtime: DatasetsRuntime, version_id: str) -> Version | None:
    with runtime.store.transaction() as tx:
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

    @router.get("/v2/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, request: Request) -> Response:
        runtime = cell.get()
        _check_dataset_id(runtime, dataset_id)
        serving = serving_release(runtime)
        with runtime.store.transaction() as tx:
            body = dataset_body(tx, resolve_dataset(tx, dataset_id), serving=serving)
        response = cached_response(request, _dumps(body), CacheClass.SHORT)
        if body["latest_version"] is not None:
            response.headers["Cache-Tag"] = body["latest_version"]["version"]
        return response

    @router.post("/v2/datasets/{dataset_id}/versions")
    async def post_version(
        dataset_id: str,
        request: Request,
        format: Annotated[FileFormat | None, Query()] = None,
        priority: Annotated[Literal["background"] | None, Query()] = None,
        rebuild: Annotated[str | None, Query(pattern=_VERSION_ID)] = None,
        # A default, not `Annotated`: the module's postponed annotations cannot name this
        # function's local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        if body != {}:
            raise ProblemError(
                "request_invalid",
                detail="A version request sends the body {}. Its options are query parameters.",
                pointer="",
            )
        # An `ops_` id reads the id map: off the event loop, as every store read here.
        await asyncio.to_thread(_check_dataset_id, runtime, dataset_id)
        caller = v2_caller(request, principals=runtime.principals, caller=runtime.settings.caller)
        count = runtime.rates.meter(request, caller, RateClass.BUILD)
        # Read before the request, so a malformed wait starts no build. The wait's deadline
        # counts admission, the build's start and every poll.
        wait = prefer_wait(request, default=DEFAULT_WAIT_SECONDS)
        deadline = wait_deadline(wait)
        outcome = await request_version(
            runtime,
            dataset_id=dataset_id,
            caller=caller,
            priority="background" if priority else "foreground",
            rebuild=rebuild,
        )
        if isinstance(outcome, Served):
            return await asyncio.to_thread(
                _version_response,
                runtime,
                outcome.version,
                status_code=200,
                file_format=format,
                requested=None,
                headers=count.headers,
            )
        job = outcome.job
        headers = count.headers
        if priority is None:
            with runtime.waits.holding(caller.key) as admitted:
                if admitted:
                    job = await wait_for_job(runtime, job, deadline=deadline)
                    headers["Preference-Applied"] = f"wait={wait}"
        if job.status == "succeeded" and job.result_version is not None:
            built = await asyncio.to_thread(_stored_version, runtime, job.result_version)
            if built is not None:
                return await asyncio.to_thread(
                    _version_response,
                    runtime,
                    built,
                    status_code=201,
                    file_format=format,
                    requested=outcome.requested,
                    headers=headers,
                )
        if job.status == "failed":
            raise stored_problem(job.problem)
        body_out = await asyncio.to_thread(job_body, runtime, job)
        headers |= {"Location": job_href(job.id), "Retry-After": str(job_retry_after(job))}
        return json_response(body_out, status_code=202, headers=headers)

    @router.get("/v2/datasets/{dataset_id}/versions")
    def list_versions(
        dataset_id: str,
        request: Request,
        since: Annotated[str | None, Query(pattern=_VERSION_ID)] = None,
        version: Annotated[str | None, Query(pattern=_VERSION_ID)] = None,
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
        with runtime.store.transaction() as tx:
            # A dataset known only by its definition row has no version row, so its page
            # is empty.
            resolve_dataset(tx, dataset_id)
            if version is not None:
                one = v2_versions.get_version(tx, version)
                if (
                    one is None
                    or one.dataset_id != dataset_id
                    or v2_versions.get_withdrawal(tx, version) is not None
                ):
                    raise ProblemError("not_found", detail=f"No version {version} of {dataset_id}.")
                items, more = [one], False
            else:
                floor: VersionCursor | None = None
                if since is not None:
                    anchor = v2_versions.get_version(tx, since)
                    if anchor is None or anchor.dataset_id != dataset_id:
                        raise ProblemError(
                            "not_found", detail=f"No version {since} of {dataset_id}."
                        )
                    floor = VersionCursor(anchor.built_at, anchor.version_id)
                found = v2_versions.list_versions(
                    tx, dataset_id, limit=page_size + 1, after=after, since=floor
                )
                items, more = found[:page_size], len(found) > page_size
        page: dict[str, Any] = {"items": [version_ref(item, stale=None) for item in items]}
        headers: dict[str, str] = {}
        if more:
            last = items[-1]
            token = encode_page_token(
                {"d": dataset_id, "s": since, "b": last.built_at.isoformat(), "v": last.version_id}
            )
            page["next_page_token"] = token
            query = request.url.include_query_params(page_token=token)
            headers["Link"] = f'<{query.path}?{query.query}>; rel="next"'
        response = cached_response(request, _dumps(page), CacheClass.SHORT)
        response.headers.update(headers)
        return response

    @router.get("/v2/datasets/{dataset_id}/versions/{version_id}")
    def get_version(
        dataset_id: str,
        version_id: str,
        request: Request,
        page_token: Annotated[str | None, Query()] = None,
    ) -> Response:
        runtime = cell.get()
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
        _check_version_id(dataset_id, version_id)
        with runtime.store.transaction() as tx:
            found = resolve_version(tx, dataset_id=dataset_id, version_id=version_id)
        offset = 0 if page_token is None else series_offset(page_token, found)
        body = stored_facts(found, series_from=offset)
        response = cached_response(request, _dumps(body), CacheClass.STORED)
        response.headers["Cache-Tag"] = version_id
        return response

    @router.get("/v2/datasets/{dataset_id}/versions/{version_id}/data")
    def get_data(
        dataset_id: str,
        version_id: str,
        request: Request,
        format: Annotated[DataFormat, Query()] = "csv",
        page_size: Annotated[int, Query(ge=1, le=PAGE_SIZE_MAX)] = PAGE_SIZE_DEFAULT,
        page_token: Annotated[str | None, Query()] = None,
    ) -> Response:
        runtime = cell.get()
        _check_dataset_id(runtime, dataset_id, version_id=version_id)
        _check_version_id(dataset_id, version_id)
        with runtime.store.transaction() as tx:
            found = resolve_version(tx, dataset_id=dataset_id, version_id=version_id)
            if format == "bundle":
                _check_licences(tx, found)
        if format == "json":
            return _json_rows(runtime, request, found, page_size=page_size, page_token=page_token)
        if not v2_versions.can_make(found.files, format):
            raise _cannot_make(found, format)
        recorded = found.files.get(format)
        if recorded is None:
            raise _unwritten(runtime, found, format)
        tier, object_name = file_location(found, format)
        try:
            url = runtime.files.signed_url(
                tier,
                object_name,
                sha256=recorded.sha256,
                content_type=_MEDIA_TYPES[format],
                filename=f"{version_id}.{_EXTENSIONS[format]}",
            )
        except ObjectMissing:
            if format in FILE_KINDS and _requeued_lost_file(runtime, found, format, recorded):
                raise _unwritten(runtime, found, format) from None
            raise _expired(found, what=f"{format} file") from None
        return Response(
            status_code=302,
            headers={"Location": url, "Cache-Control": CacheClass.NO_STORE.cache_control},
        )

    return router


def dataset_body(
    tx: Transaction, known: Registered | Defined, *, serving: ServingRelease
) -> dict[str, Any]:
    """Route 6's body for `known`. Only an identity version 2 dataset has a `definition`: a
    version 1 definition has no public form in the contract's schema. A `Defined` dataset's
    is the canonical definition its row hashes, and it has no dataset row, so no latest
    version. `sentence` is the latest version's, and is left out while the dataset has none.
    `latest_version.stale` is route 8's rule (`staleness.dataset_stale_reason`) under the
    serving release `serving`.

    Raises:
        ProblemError: `identity_quarantined` for a quarantined id.
    """
    body: dict[str, Any] = {"id": known.id}
    definition = stored_definition(tx, known)
    derived = definition is not None and ("inputs" in definition or "steps" in definition)
    body["kind"] = "derived" if derived else "base"
    head = v2_versions.get_head(tx, known.id)
    dataset = None if head is None else head.dataset
    latest = None
    if dataset is not None and dataset.latest_version is not None:
        latest = v2_versions.get_version(tx, dataset.latest_version)
        if latest is not None and v2_versions.get_withdrawal(tx, latest.version_id) is not None:
            latest = None
    sentence = None if latest is None else latest.facts.get("sentence")
    if isinstance(sentence, str):
        body["sentence"] = sentence
    if definition is not None:
        body["definition"] = definition
    if head is None or latest is None:
        body["latest_version"] = None
    else:
        stale = dataset_stale_reason(
            tx,
            head,
            serving=serving,
            now=v2_versions.database_now(tx),
        )
        body["latest_version"] = version_ref(latest, stale=stale is not None)
    if dataset is not None and dataset.checked_at is not None:
        body["checked_at"] = wire_time(dataset.checked_at)
    body["links"] = {"versions": f"/v2/datasets/{known.id}/versions"}
    return body


def stored_definition(tx: Transaction, known: Registered | Defined) -> dict[str, Any] | None:
    """The canonical public definition of `known`: a `Defined` dataset's, which its row
    hashes to, or the registry's identity version 2 bytes, which the id hashes
    (`runtime.registry_bytes`). `None` for a version 1 definition, which has no public form.

    Raises:
        ProblemError: `identity_quarantined` for a quarantined id.
    """
    quarantined_ids, stored = read_stored_definitions(tx, [known.id])
    if quarantined_ids:
        raise quarantined(known.id)
    if isinstance(known, Defined):
        return json.loads(known.canonical)
    if known.identity_version == "2" and known.id in stored:
        return json.loads(stored[known.id].identity_bytes)
    return None


def _check_licences(tx: Transaction, version: Version) -> None:
    """Refuse the bundle of a version one of whose sources is on the licence deny-list
    (`export_files.restricted_sources`), read on every request, so a source added to the list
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


def _cannot_make(version: Version, file_format: FileFormat) -> ProblemError:
    """`404 not_found` for a format `version` cannot make (`v2_versions.can_make`), naming
    the formats it can."""
    formats: tuple[FileFormat, ...] = ("parquet", "csv", "xlsx", "bundle")
    made = [made for made in formats if v2_versions.can_make(version.files, made)]
    return ProblemError(
        "not_found",
        detail=f"{version.version_id} has no {file_format} file and cannot make one. Its "
        f"files: {', '.join(made)}.",
    )


class _NoFileJob(Exception):
    """The file job of a dropped record could not be inserted, so the drop is rolled back."""


def _requeued_lost_file(
    runtime: DatasetsRuntime, version: Version, file_format: FileFormat, recorded: RecordedFile
) -> bool:
    """Whether `version`'s prepared `file_format` file, whose object the bucket lost, is queued
    to be written again. It is when every object the file is written from is in the bucket
    (`_read_objects_present`): one transaction then drops the record (`v2_versions.forget_file`)
    and inserts the file job (`insert_file_job`), and a record is never dropped without a live
    job to write it. A transaction whose job insert returns none rolls back and answers False.
    The job is dispatched once committed, as a build's publication does."""
    if not _read_objects_present(runtime, version, file_format):
        return False
    try:
        with runtime.store.transaction() as tx:
            # Takedown writes a withdrawal under this lock, so a withdrawn version answers its
            # problem here and forgets nothing, and a takedown after it waits for this commit.
            v2_versions.lock_version(tx, version.version_id)
            available_version(tx, dataset_id=version.dataset_id, version_id=version.version_id)
            if not v2_versions.forget_file(
                tx, version_id=version.version_id, file_format=file_format, file=recorded
            ):
                return False
            job = insert_file_job(
                tx,
                dataset=version.dataset_id,
                version_id=version.version_id,
                kind=cast(FileKind, file_format),
            )
            if job is None:
                raise _NoFileJob
    except _NoFileJob:
        return False
    dispatch_job_if_due(job, job_store=runtime.job_store, task_client=runtime.task_client)
    return True


def _read_objects_present(
    runtime: DatasetsRuntime, version: Version, file_format: FileFormat
) -> bool:
    """Whether the objects a file job reads to write `file_format` are in the bucket: its
    sources (`v2_versions.written_from`) and the Parquet footer that prices and shapes it."""
    sources: list[StoredFormat] = ["parquet", *v2_versions.written_from(file_format)]
    for source in dict.fromkeys(sources):
        recorded = version.files.get(source)
        if recorded is None:
            return False
        tier, object_name = file_location(version, source)
        try:
            runtime.files.signed_url(
                tier,
                object_name,
                sha256=recorded.sha256,
                content_type=_MEDIA_TYPES.get(source, "application/octet-stream"),
                filename=object_name.rsplit("/", 1)[-1],
            )
        except ObjectMissing:
            return False
    return True


def _unwritten(runtime: DatasetsRuntime, version: Version, file_format: FileFormat) -> ProblemError:
    """The problem of a file `version` has not stored, read from the newest file job of a
    prepared file (`FILE_KINDS`) and writing nothing. A live job answers `503
    service_unavailable` with cause `file_pending` and its wait (`jobs.ready_in`). No job
    answers the same with the `recover` period. A failed job that `recover` starts again or
    replaces answers it with the wait until `recover` may (`jobs.file_restart_at`) plus the
    period, so the caller asks again once the file can be ready. A job that failed for good
    answers its problem."""
    if file_format not in FILE_KINDS:
        return _file_pending(version, file_format, FILE_PENDING_RETRY_AFTER_SECONDS)
    with runtime.store.transaction() as tx:
        newest = later_files(tx, version).get(file_format)
    if newest is not None and newest.status in ("queued", "running"):
        return _file_pending(version, file_format, ready_in(newest))
    wait = RECOVER_PERIOD
    if newest is not None and newest.status == "failed":
        restart_at = file_restart_at(newest)
        if restart_at is None:
            return stored_problem(newest.problem)
        wait += max(restart_at - newest.read_at, timedelta(0))
    return _file_pending(version, file_format, math.ceil(wait.total_seconds()))


def _file_pending(version: Version, file_format: str, retry_after: int) -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail=f"The {file_format} file of {version.version_id} is not written yet.",
        cause="file_pending",
        retry_after=retry_after,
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


def _row_offset(page_token: str | None, version: Version) -> int:
    """The first row the `page_token` of `version`'s rows names, 0 without a token.

    Raises:
        ProblemError: `400 request_invalid` for a token of another version or a malformed one.
    """
    if page_token is None:
        return 0
    decoded = decode_page_token(page_token)
    if not isinstance(decoded, dict) or decoded.get("v") != version.version_id:
        raise _token_invalid()
    offset = decoded.get("o")
    if type(offset) is not int or offset < 0:
        raise _token_invalid()
    return offset


def page_rows(source: BinaryIO, *, offset: int, page_size: int) -> tuple[list[dict[str, Any]], int]:
    """The rows `offset` to `offset + page_size` of the Parquet file `source`, and the file's
    row count. Only the row groups that contain those rows are read, so a page of a large file
    reads its footer and a few row groups."""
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
        return [], metadata.num_rows
    table = parquet.read_row_groups(groups)
    return table.slice(offset - first_row, page_size).to_pylist(), metadata.num_rows


def _json_rows(
    runtime: DatasetsRuntime,
    request: Request,
    version: Version,
    *,
    page_size: int,
    page_token: str | None,
) -> Response:
    """A page of the version's rows, read from the row groups of its stored Parquet that contain
    them. A Parquet object missing from the bucket answers `410 version_expired` with the
    rebuild request, and a read past the instance's open page reads (`PageReads`) answers
    `503 capacity_exhausted`."""
    offset = _row_offset(page_token, version)
    recorded = version.files.get("parquet")
    if recorded is None:
        raise ProblemError(
            "service_unavailable",
            detail=f"The rows of {version.version_id} are not written yet.",
            cause="file_pending",
            retry_after=FILE_PENDING_RETRY_AFTER_SECONDS,
        )
    tier, object_name = file_location(version, "parquet")
    try:
        with runtime.page_reads.holding() as admitted:
            if not admitted:
                raise ProblemError(
                    "capacity_exhausted",
                    detail="Every row-page read on this instance is busy.",
                    retry_after=PAGE_READS_RETRY_AFTER_SECONDS,
                )
            with runtime.files.open(tier, object_name) as source:
                rows, total = page_rows(source, offset=offset, page_size=page_size)
    except ObjectMissing:
        raise _expired(version, what="rows") from None
    page: dict[str, Any] = {"items": rows}
    if offset + page_size < total:
        page["next_page_token"] = encode_page_token(
            {"v": version.version_id, "o": offset + page_size}
        )
    response = cached_response(request, _dumps(page), CacheClass.SHORT)
    response.headers["Cache-Tag"] = version.version_id
    return response


__all__ = [
    "DEFAULT_WAIT_SECONDS",
    "PAGE_SIZE_MAX",
    "dataset_body",
    "datasets_router",
    "page_rows",
    "stored_definition",
]
