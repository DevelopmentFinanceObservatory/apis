"""Version bodies and version states, as routes 8 to 12 serve them.

A version row's `facts` are an opaque object frozen at build. Every body here is those facts
with the row's `id`, `dataset`, `built_at` and `release` over them, and `files` built from the
row's recorded files: an `href` to the version's data link per format, with the bytes and
SHA-256 of the file the winning attempt wrote. A version kept from a pinned frame records no
release (`release` is `None`), and its bodies leave `release` out.

- Route 10 serves that body (`stored_facts`) and nothing that changes after the build.
- Both routes list at most `SERIES_PAGE_SIZE` entries of `series`. A version with more has a
  `next_page_token`, bound to that version, for route 10 to serve the next entries
  (`series_offset`).
- Route 10 lists the links of the xlsx and the bundle of every version that can make them
  (`v2_versions.can_make`), with no bytes or SHA-256. It lists them whatever their file jobs'
  state, since its body is cached for as long as the version exists. Route 11 answers a link
  with the file, its pending state or its refusal, and with `404 not_found` for a format the
  version cannot make.
- Route 8 adds the members that change after the build (`live_facts`): `kept`, `permanent`,
  `expires_at` and each file's `state`. It lists the xlsx and the bundle once a file job
  for them exists (`jobs.file_jobs_of`): `stored` once `files` records the file, `pending`
  with `ready_in` (`jobs.ready_in`) while the newest job is live, and left out while the
  newest job has failed.
- Route 9 lists `version_ref` items: id, `built_at`, `release`, `kept`, `permanent`,
  `expires_at` and the version's `href`.

`kept` is true once something keeps the version (`kept_at`) or a citation made it permanent
(`cited_at`), which also sets `permanent`. A permanent or kept version has no `expires_at`.

`version_problem` names a version's state as its `410`: a withdrawal record answers
`version_withdrawn`, or `version_replaced` with `next` reading its successor under the
successor's dataset, read from the successor's row, and a version past its `expires_at` on
the database clock answers `version_expired` with `next` the rebuild request. A successor with
no row, or one that is withdrawn or expired itself, leaves `next` out.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from dfo_apis.datasets.serving.operations.jobs import (
    FILE_KINDS,
    FileKind,
    Job,
    file_jobs_of,
    ready_in,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.v2.problems import ProblemError

# The members a route takes from the row, over any of the same name in the stored facts.
_ROW_MEMBERS = ("id", "dataset", "built_at", "release", "files")

# The `series` entries one body lists.
SERIES_PAGE_SIZE = 500


def encode_page_token(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")


PAGE_TOKEN_MAX_LENGTH = 512
"""The longest `page_token` a route reads. The tokens the routes issue are under 300
characters."""


def decode_page_token(token: str) -> Any:
    """The JSON value `token` encodes.

    Raises:
        ProblemError: `400 request_invalid` for a token longer than `PAGE_TOKEN_MAX_LENGTH` or
            one that is not base64 of JSON the parser reads.
    """
    if len(token) > PAGE_TOKEN_MAX_LENGTH:
        raise _token_invalid()
    try:
        return json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    except (binascii.Error, ValueError, RecursionError):
        # RecursionError covers JSON nested deeper than the parser allows.
        raise _token_invalid() from None


def _token_invalid() -> ProblemError:
    return ProblemError("request_invalid", detail="The page_token is not one this route issued.")


def _series(version: Version) -> list[Any]:
    series = version.facts.get("series")
    return series if isinstance(series, list) else []


def series_offset(page_token: str, version: Version) -> int:
    """The first `series` entry the `page_token` of `version`'s facts names.

    Raises:
        ProblemError: `400 request_invalid` for a token of another version, or one naming no
            later entry of this version's `series`.
    """
    decoded = decode_page_token(page_token)
    if not isinstance(decoded, dict) or decoded.get("v") != version.version_id:
        raise _token_invalid()
    offset = decoded.get("s")
    if type(offset) is not int or not 0 < offset < len(_series(version)):
        raise _token_invalid()
    return offset


def wire_time(value: datetime) -> str:
    """A timestamp as the contract writes it: UTC, whole seconds, `Z`."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def version_href(dataset_id: str, version_id: str) -> str:
    return f"/v2/datasets/{dataset_id}/versions/{version_id}"


def data_href(dataset_id: str, version_id: str, file_format: str) -> str:
    return f"{version_href(dataset_id, version_id)}/data?format={file_format}"


def rebuild_request(dataset_id: str, version_id: str) -> dict[str, Any]:
    """The ready request that rebuilds `version_id`."""
    return {
        "tool": "get_data",
        "method": "POST",
        "href": f"/v2/datasets/{dataset_id}/versions?rebuild={version_id}",
        "body": {},
    }


def _stored_files(version: Version) -> dict[str, dict[str, Any]]:
    """Route 10's `files`: each recorded file but the internal ones
    (`v2_versions.INTERNAL_FORMATS`) with its bytes and SHA-256, and the link of each
    prepared file (`FILE_KINDS`) the version can make (`v2_versions.can_make`). A link is listed
    whatever its job's state, since route 10's body is cached for as long as the version
    exists."""
    files: dict[str, dict[str, Any]] = {}
    prepared = [kind for kind in FILE_KINDS if v2_versions.can_make(version.files, kind)]
    for file_format in sorted({*version.files, *prepared} - v2_versions.INTERNAL_FORMATS):
        entry: dict[str, Any] = {
            "href": data_href(version.dataset_id, version.version_id, file_format)
        }
        recorded = version.files.get(file_format)
        if recorded is not None and file_format not in FILE_KINDS:
            entry |= {"bytes": recorded.bytes, "sha256": recorded.sha256}
        files[file_format] = entry
    return files


def _live_files(version: Version, *, later: Mapping[FileKind, Job]) -> dict[str, dict[str, Any]]:
    """Route 8's `files`: each recorded file but the internal ones `stored`, and each prepared
    file whose newest job is live `pending` with its `ready_in`."""
    files: dict[str, dict[str, Any]] = {}
    for file_format in sorted({*version.files, *later} - v2_versions.INTERNAL_FORMATS):
        recorded = version.files.get(file_format)
        job = later.get(file_format)
        if recorded is None and job is not None and job.status == "failed":
            continue
        entry: dict[str, Any] = {
            "href": data_href(version.dataset_id, version.version_id, file_format)
        }
        if recorded is not None and file_format not in FILE_KINDS:
            entry |= {"bytes": recorded.bytes, "sha256": recorded.sha256}
        if recorded is not None or job is None:
            entry["state"] = "stored"
        else:
            entry |= {"state": "pending", "ready_in": ready_in(job)}
        files[file_format] = entry
    return files


def later_files(tx: Transaction, version: Version) -> dict[FileKind, Job]:
    """The newest file job of each file `version`'s publication left (`jobs.file_jobs_of`)."""
    return file_jobs_of(tx, dataset=version.dataset_id, version_id=version.version_id)


def stored_facts(version: Version, *, series_from: int = 0) -> dict[str, Any]:
    """The facts route 10 serves, listing `SERIES_PAGE_SIZE` entries of `series` from the
    entry `series_from`, with the `next_page_token` of the next entries when there are more."""
    body: dict[str, Any] = {
        "id": version.version_id,
        "dataset": version.dataset_id,
        "built_at": wire_time(version.built_at),
    }
    if version.release is not None:
        body["release"] = version.release
    body.update((k, v) for k, v in version.facts.items() if k not in _ROW_MEMBERS)
    if "series" in body:
        series = _series(version)
        end = series_from + SERIES_PAGE_SIZE
        body["series"] = series[series_from:end]
        if end < len(series):
            body["next_page_token"] = encode_page_token({"v": version.version_id, "s": end})
    body["files"] = _stored_files(version)
    return body


def retention(version: Version) -> dict[str, Any]:
    """`kept`, `permanent` and `expires_at` of a version. A version is kept while it is
    permanent, or kept with a live `hold` row: `kept_at` set and no `released_at`, since the last
    `hold` row to end sets `released_at` and a keep clears it (`v2_versions.end_keep`, `mark_kept`).
    A set `expires_at` is always reported."""
    permanent = version.cited_at is not None
    kept = permanent or (version.kept_at is not None and version.released_at is None)
    expires = None if version.expires_at is None else wire_time(version.expires_at)
    return {"kept": kept, "permanent": permanent, "expires_at": expires}


def live_facts(version: Version, *, later: Mapping[FileKind, Job]) -> dict[str, Any]:
    """The facts route 8 serves: route 10's, with the members that change after the build. A
    version with no expiry leaves `expires_at` out. `later` are the version's file jobs
    (`later_files`)."""
    body = stored_facts(version)
    body["files"] = _live_files(version, later=later)
    for key, value in retention(version).items():
        if value is not None:
            body[key] = value
    return body


def version_ref(version: Version, *, stale: bool | None) -> dict[str, Any]:
    """One item of route 9, and route 6's `latest_version`. `stale` is whether the version is
    the dataset's head and that head is stale (`staleness.dataset_stale_reason`), and is left
    out when `None`: route 6 sets it, route 9 does not. A version with no expiry leaves
    `expires_at` out, as route 8 does."""
    return {
        "version": version.version_id,
        "built_at": wire_time(version.built_at),
        **({} if version.release is None else {"release": version.release}),
        **({} if stale is None else {"stale": stale}),
        **{key: value for key, value in retention(version).items() if value is not None},
        "href": version_href(version.dataset_id, version.version_id),
    }


def withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, pointer: str | None = None
) -> ProblemError:
    """The `410` of a withdrawn version, as the module docstring describes, at `pointer`
    when a request member named the version."""
    if withdrawal.replaced_by is None:
        return ProblemError(
            "version_withdrawn",
            detail=f"Version {withdrawal.version_id} was withdrawn.",
            pointer=pointer,
        )
    replacement = v2_versions.readable_replacement(tx, withdrawal.replaced_by)
    return ProblemError(
        "version_replaced",
        detail=f"Version {withdrawal.version_id} was replaced by {withdrawal.replaced_by}.",
        pointer=pointer,
        next_requests=None
        if replacement is None
        else [
            {
                "tool": "get_data",
                "method": "GET",
                "href": version_href(replacement.dataset_id, replacement.version_id),
            }
        ],
    )


def version_problem(
    tx: Transaction, *, dataset_id: str, version_id: str, version: Version | None
) -> ProblemError | None:
    """The `410` the version's state answers, or `None` for an available version. A version
    with no row and no withdrawal record answers `None`, for the caller to refuse."""
    withdrawal = v2_versions.get_withdrawal(tx, version_id)
    if withdrawal is not None:
        return withdrawal_problem(tx, withdrawal)
    if version is None:
        return None
    if version.expires_at is not None and version.expires_at <= v2_versions.database_now(tx):
        return ProblemError(
            "version_expired",
            detail=f"Version {version_id} expired. Rebuild it to read it again.",
            next_requests=[rebuild_request(dataset_id, version_id)],
        )
    return None


def available_version(tx: Transaction, *, dataset_id: str, version_id: str) -> Version:
    """The version `version_id` of `dataset_id` when it is available.

    Raises:
        ProblemError: `410` for a withdrawn, replaced or expired version, and `404 not_found`
            for an id with no row of this dataset.
    """
    version = v2_versions.get_version(tx, version_id)
    if version is not None and version.dataset_id != dataset_id:
        version = None
    problem = version_problem(tx, dataset_id=dataset_id, version_id=version_id, version=version)
    if problem is not None:
        raise problem
    if version is None:
        raise ProblemError("not_found", detail=f"No version {version_id} of {dataset_id}.")
    return version


def rebuild_changes(
    tx: Transaction, requested: Version | None, *, built: Version
) -> Mapping[str, Any]:
    """`requested`, `rows_changed` and `changed` of a rebuild that returned `built` in place of
    `requested`, or nothing when it returned the same `cv_`. `rows_changed` is left out when
    either digest is unknown. `changed` names `source_revision` when the two versions recorded
    another revision for any source. Neither the build rule nor the code index is recorded on
    a version yet, so `changed` never names them."""
    if requested is None or requested.version_id == built.version_id:
        return {}
    out: dict[str, Any] = {"requested": requested.version_id}
    old, new = requested.facts.get("rows_sha256"), built.facts.get("rows_sha256")
    if isinstance(old, str) and isinstance(new, str):
        out["rows_changed"] = old != new
    before = v2_versions.version_sources(tx, requested.version_id)
    after = v2_versions.version_sources(tx, built.version_id)
    out["changed"] = ["source_revision"] if before != after else []
    return out


__all__ = [
    "SERIES_PAGE_SIZE",
    "available_version",
    "data_href",
    "decode_page_token",
    "encode_page_token",
    "later_files",
    "live_facts",
    "rebuild_changes",
    "rebuild_request",
    "retention",
    "series_offset",
    "stored_facts",
    "version_href",
    "version_problem",
    "version_ref",
    "wire_time",
    "withdrawal_problem",
]
