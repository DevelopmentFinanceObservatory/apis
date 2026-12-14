"""Version bodies and version states, as routes 8 to 12 serve them.

A version row's `facts` are an opaque object frozen at build. Every body here is those facts
with the row's `id`, `dataset`, `built_at` and `release` over them, and `files` built from the
row's recorded files: an `href` to the version's data link per format, with the bytes and
SHA-256 of the file the winning attempt wrote.

- Route 10 serves that body (`stored_facts`) and nothing that changes after the build.
- Route 8 adds the members that change after the build (`live_facts`): `kept`, `permanent`,
  `expires_at` and each file's `state`. A version's recorded files are stored, so every entry
  has `state: stored`.
- Route 9 lists `version_ref` items: id, `built_at`, `release`, `kept`, `permanent`,
  `expires_at` and the version's `href`.

`kept` is true once something keeps the version (`kept_at`) or a citation made it permanent
(`cited_at`), which also sets `permanent`. A permanent or kept version has no `expires_at`.

`version_problem` names a version's state as its `410`: a withdrawal record answers
`version_withdrawn`, or `version_replaced` with `next` naming its successor, and a version
past its `expires_at` on the database clock answers `version_expired` with `next` the rebuild
request.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.v2.problems import ProblemError

# The members a route takes from the row, over any of the same name in the stored facts.
_ROW_MEMBERS = ("id", "dataset", "built_at", "release", "files")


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


def _files(version: Version, *, live: bool) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for file_format, recorded in sorted(version.files.items()):
        entry: dict[str, Any] = {
            "href": data_href(version.dataset_id, version.version_id, file_format),
            "bytes": recorded.bytes,
            "sha256": recorded.sha256,
        }
        if live:
            entry["state"] = "stored"
        files[file_format] = entry
    return files


def stored_facts(version: Version) -> dict[str, Any]:
    """The facts route 10 serves."""
    body: dict[str, Any] = {
        "id": version.version_id,
        "dataset": version.dataset_id,
        "built_at": wire_time(version.built_at),
        "release": version.release,
    }
    body.update((k, v) for k, v in version.facts.items() if k not in _ROW_MEMBERS)
    body["files"] = _files(version, live=False)
    return body


def retention(version: Version) -> dict[str, Any]:
    """`kept`, `permanent` and `expires_at` of a version."""
    permanent = version.cited_at is not None
    kept = permanent or version.kept_at is not None
    expires = None if kept or version.expires_at is None else wire_time(version.expires_at)
    return {"kept": kept, "permanent": permanent, "expires_at": expires}


def live_facts(version: Version) -> dict[str, Any]:
    """The facts route 8 serves: route 10's, with the members that change after the build. A
    version with no expiry leaves `expires_at` out."""
    body = stored_facts(version)
    body["files"] = _files(version, live=True)
    for key, value in retention(version).items():
        if value is not None:
            body[key] = value
    return body


def version_ref(version: Version) -> dict[str, Any]:
    """One item of route 9."""
    return {
        "version": version.version_id,
        "built_at": wire_time(version.built_at),
        "release": version.release,
        **retention(version),
        "href": version_href(version.dataset_id, version.version_id),
    }


def withdrawal_problem(withdrawal: v2_versions.Withdrawal, *, dataset_id: str) -> ProblemError:
    if withdrawal.replaced_by is not None:
        return ProblemError(
            "version_replaced",
            detail=f"Version {withdrawal.version_id} was replaced by {withdrawal.replaced_by}.",
            next_requests=[
                {
                    "tool": "get_data",
                    "method": "GET",
                    "href": version_href(dataset_id, withdrawal.replaced_by),
                }
            ],
        )
    return ProblemError(
        "version_withdrawn", detail=f"Version {withdrawal.version_id} was withdrawn."
    )


def version_problem(
    tx: Transaction, *, dataset_id: str, version_id: str, version: Version | None
) -> ProblemError | None:
    """The `410` the version's state answers, or `None` for an available version. A version
    with no row and no withdrawal record answers `None`, for the caller to refuse."""
    withdrawal = v2_versions.get_withdrawal(tx, version_id)
    if withdrawal is not None:
        return withdrawal_problem(withdrawal, dataset_id=dataset_id)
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
    "available_version",
    "data_href",
    "live_facts",
    "rebuild_changes",
    "rebuild_request",
    "retention",
    "stored_facts",
    "version_href",
    "version_problem",
    "version_ref",
    "wire_time",
    "withdrawal_problem",
]
