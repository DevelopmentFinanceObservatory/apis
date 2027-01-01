"""Render version bodies and judge version states, as routes 8 to 12 serve them.

Routes 8 and 10 serve one body (`version_facts`): the row's public facts with members rendered at
read. A version kept from a pinned frame records no release, so its bodies leave out `release` and
`trace`.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from dfo_apis import contract
from dfo_apis.citations import cite_as
from dfo_apis.datasets.serving.builds.facts import trace_facts
from dfo_apis.datasets.serving.operations.jobs import (
    FILE_KINDS,
    FileKind,
    Job,
    file_jobs_of,
    ready_in,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.saved_frames import SavedFrameRefusal
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import build_facts, public_facts, served_periods
from dfo_apis.stores.database.v2_versions import AnsweredVersion, Version, VersionSource
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.description.text.citation import citation_line
from dfo_data_tools.platform.wire import json_text

# The writers also store `release` and `files` in the facts, and the route serves the row's.
_ROW_MEMBERS = ("id", "dataset", "built_at", v2_versions.DATA_BUILT_AT, "release", "files")

SERIES_PAGE_SIZE = 500


def encode_page_token(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")


PAGE_TOKEN_MAX_LENGTH = 512
"""The issued tokens are under 300 characters."""


def decode_page_token(token: str) -> Any:
    """Raises `ProblemError` (`400 request_invalid`) for an overlong or unreadable token."""
    if len(token) > PAGE_TOKEN_MAX_LENGTH:
        raise _token_invalid()
    try:
        return json_text.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    except (binascii.Error, ValueError):
        raise _token_invalid() from None


def _token_invalid() -> ProblemError:
    return ProblemError("request_invalid", detail="The page_token is not one this route issued.")


def _series(version: Version) -> list[Any]:
    series = version.facts.get("series")
    return series if isinstance(series, list) else []


def series_offset(page_token: str, version: Version) -> int:
    """Raises `ProblemError` (`400 request_invalid`) for a token of another version, or one naming
    no later entry of `series`.
    """
    decoded = decode_page_token(page_token)
    if not isinstance(decoded, dict) or decoded.get("v") != version.version_id:
        raise _token_invalid()
    offset = decoded.get("s")
    if type(offset) is not int or not 0 < offset < len(_series(version)):
        raise _token_invalid()
    return offset


def wire_time(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def dataset_href(dataset_id: str) -> str:
    return f"/v2/datasets/{dataset_id}"


def dataset_ref(dataset_id: str, *, stored: str | None = None) -> dict[str, str]:
    """`stored` is given where the importer set the dataset aside: the dataset answers `410` while
    its stored version stays served, so the reference is to the version.
    """
    href = dataset_href(dataset_id) if stored is None else version_href(dataset_id, stored)
    return {"id": dataset_id, "href": href}


def version_href(dataset_id: str, version_id: str) -> str:
    return f"{dataset_href(dataset_id)}/versions/{version_id}"


def version_dataset_ref(version: AnsweredVersion) -> dict[str, str]:
    return dataset_ref(version.dataset_id, stored=version.version_id if version.set_aside else None)


def data_href(dataset_id: str, version_id: str, file_format: str) -> str:
    return f"{version_href(dataset_id, version_id)}/data?format={file_format}"


def version_unknown(
    version_id: str,
    dataset_id: str | None = None,
    *,
    moved_to: str | None = None,
    pointer: str | None = None,
) -> ProblemError:
    """The `404 version_unknown` problem. `moved_to` is where the id map moved `dataset_id`, which
    `next` then reads.
    """
    detail = f"No version {version_id}"
    if dataset_id is not None:
        detail += f" of {dataset_id}"
    if moved_to is not None:
        detail += f", which moved to {moved_to}"
    return ProblemError(
        "version_unknown",
        detail=f"{detail}.",
        pointer=pointer,
        next_requests=None
        if moved_to is None
        else [{"method": "GET", "href": dataset_href(moved_to)}],
    )


def rebuild_request(dataset_id: str, version_id: str) -> dict[str, Any]:
    return {
        "method": "POST",
        "href": f"{dataset_href(dataset_id)}/versions",
        "body": {"rebuild": version_id},
    }


def version_files(version: Version, *, later: Mapping[FileKind, Job]) -> dict[str, dict[str, Any]]:
    """The body's `files`: every public format the version can make.

    A version with no named Parquet states `parquet` and xlsx as `pending` with no `ready_in`, even
    where it records an xlsx.
    """
    files: dict[str, dict[str, Any]] = {}
    for file_format, stored_key in sorted(v2_versions.STORED_KEYS.items()):
        if not v2_versions.can_make(version.files, stored_key):
            continue
        waiting = v2_versions.names_pending(version.files, file_format)
        recorded = None if waiting else version.files.get(stored_key)
        job = None if waiting else later.get(file_format)
        entry: dict[str, Any] = {
            "href": data_href(version.dataset_id, version.version_id, file_format)
        }
        if recorded is not None and file_format not in FILE_KINDS:
            entry |= {"bytes": recorded.bytes, "sha256": recorded.sha256}
        if recorded is not None:
            entry["state"] = "stored"
        elif job is not None and job.status in ("queued", "running"):
            entry |= {"state": "pending", "ready_in": ready_in(job)}
        else:
            entry["state"] = "pending"
        files[file_format] = entry
    return files


def later_files(tx: Transaction, version: Version) -> dict[FileKind, Job]:
    return file_jobs_of(tx, dataset=version.dataset_id, version_id=version.version_id)


def version_facts(
    version: AnsweredVersion,
    *,
    sources: Sequence[VersionSource],
    later: Mapping[FileKind, Job],
    data_built_at: datetime | None,
    site: str,
    series_from: int = 0,
) -> dict[str, Any]:
    """The body routes 8 and 10 serve, with `series` entries from `series_from`.

    Raises:
        StoredFactsError: the stored facts are not in the form this service writes.
    """
    facts = public_facts(version.facts)
    body: dict[str, Any] = {
        "id": version.version_id,
        "dataset": version_dataset_ref(version),
        "built_at": wire_time(version.built_at),
        **_data_built_at(data_built_at),
    }
    if version.release is not None:
        body["release"] = version.release
    body.update((k, v) for k, v in facts.items() if k not in _ROW_MEMBERS)
    if (periods := served_periods(version.resolved_periods)) is not None:
        body["resolved_periods"] = dict(periods)
    if "warnings" in body:
        body["warnings"] = stated_warnings(body["warnings"])
    if "series" in body:
        series = _series(version)
        end = series_from + SERIES_PAGE_SIZE
        body["series"] = series[series_from:end]
        if end < len(series):
            body["next_page_token"] = encode_page_token({"v": version.version_id, "s": end})
    trace = version.record.trace
    if version.release is not None and trace is not None:
        body["trace"] = trace_facts(
            trace,
            release=version.release,
            sources=sources,
            window=None if version.window_end is None else version.window_end.get("window"),
        )
    if version.inputs:
        body["inputs"] = dict(version.inputs)
    body["files"] = version_files(version, later=later)
    body |= retention(version)
    body["cite_as"] = cite_as(version.version_id, site=site)
    if (text := cite_text(version, data_built_at=data_built_at)) is not None:
        body["cite_text"] = text
    return body


def cite_text(version: Version, *, data_built_at: datetime | None) -> str | None:
    """None where the version states no citation."""
    if not version.inputs:
        citation = version.record.citation
        return None if citation is None else citation.get("text")
    if not (cited := cast("Sequence[Mapping[str, str]]", version.facts.get("citation") or ())):
        return None
    return citation_line(
        retrieved=None if data_built_at is None else data_built_at.date(),
        sources=list(dict.fromkeys(entry["source"] for entry in cited)),
        processed=True,
    )


def stated_warnings(warnings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The stored `warnings`, each in the severity the contract declares for its code, whatever was
    stored. An undeclared code keeps the stored one.
    """
    declared = contract.warning_codes()
    return [
        {**warning, "severity": contract.warning_severity(warning["code"])}
        if warning["code"] in declared
        else dict(warning)
        for warning in warnings
    ]


def _data_built_at(value: datetime | None) -> dict[str, str]:
    return {} if value is None else {"data_built_at": wire_time(value)}


def is_kept(version: Version) -> bool:
    """Whether a citation or a live `hold` row keeps `version`. A live hold shows as `kept_at` with
    no `released_at`.
    """
    return version.cited_at is not None or (
        version.kept_at is not None and version.released_at is None
    )


def retention(version: Version) -> dict[str, Any]:
    """`expires_at` is stated only when the retention is temporary and the row has one."""
    if version.cited_at is not None:
        return {"retention": "permanent"}
    if is_kept(version):
        return {"retention": "kept"}
    if version.expires_at is None:
        return {"retention": "temporary"}
    return {"retention": "temporary", "expires_at": wire_time(version.expires_at)}


def version_ref(
    version: Version, *, data_built_at: datetime | None, stale: bool | None
) -> dict[str, Any]:
    """One item of route 9, and route 6's `latest_version`. `stale` None leaves it out, as route 9
    does.
    """
    return {
        "id": version.version_id,
        "built_at": wire_time(version.built_at),
        **_data_built_at(data_built_at),
        **({} if version.release is None else {"release": version.release}),
        **({} if stale is None else {"stale": stale}),
        **retention(version),
        "href": version_href(version.dataset_id, version.version_id),
    }


def saved_frame_replacement_problem(tx: Transaction, found: SavedFrameRefusal) -> ProblemError:
    if found.withdrawal is None:
        return ProblemError("version_unknown")
    return withdrawal_problem(tx, found.withdrawal)


def withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, pointer: str | None = None
) -> ProblemError:
    replacement = (
        None
        if withdrawal.replaced_by is None
        else v2_versions.readable_replacement(tx, withdrawal.replaced_by)
    )
    return _withdrawn(withdrawal, replacement, pointer=pointer)


def _withdrawn(
    withdrawal: v2_versions.Withdrawal, replacement: Version | None, *, pointer: str | None = None
) -> ProblemError:
    if withdrawal.replaced_by is None:
        return ProblemError(
            "version_withdrawn",
            detail=f"Version {withdrawal.version_id} was withdrawn.",
            pointer=pointer,
        )
    return ProblemError(
        "version_replaced",
        detail=f"Version {withdrawal.version_id} was replaced by {withdrawal.replaced_by}.",
        pointer=pointer,
        next_requests=None
        if replacement is None
        else [
            {
                "method": "GET",
                "href": version_href(replacement.dataset_id, replacement.version_id),
            }
        ],
    )


def version_problem(
    tx: Transaction, *, dataset_id: str, version_id: str, version: Version | None
) -> ProblemError | None:
    """None for an available version, and for one with no row and no withdrawal record, which the
    caller refuses.
    """
    withdrawal = v2_versions.get_withdrawal(tx, version_id)
    if withdrawal is not None:
        return withdrawal_problem(tx, withdrawal)
    if version is None:
        return None
    if version.expires_at is not None and version.expires_at <= v2_versions.database_now(tx):
        return _expired(dataset_id, version_id)
    return None


def _expired(dataset_id: str, version_id: str) -> ProblemError:
    return ProblemError(
        "version_expired",
        detail=f"Version {version_id} expired. Rebuild it to read it again.",
        next_requests=[rebuild_request(dataset_id, version_id)],
    )


def available_version(
    tx: Transaction, *, dataset_id: str, version_id: str, require_record: bool = False
) -> AnsweredVersion:
    """The version `version_id` of `dataset_id` when it is available.

    Raises:
        ProblemError: `410` for a withdrawn, replaced or expired version, and `404
            version_unknown` for an id with no row of this dataset.
    """
    version = v2_versions.get_answered_version(tx, version_id)
    # A takedown can close an equivalent id before it is built. Public reads honour that withdrawal.
    # Record inspection needs a proven owner.
    if (version is None and require_record) or (
        version is not None and version.dataset_id != dataset_id
    ):
        raise version_unknown(version_id, dataset_id)
    problem = version_problem(tx, dataset_id=dataset_id, version_id=version_id, version=version)
    if problem is not None:
        raise problem
    if version is None:
        raise version_unknown(version_id, dataset_id)
    return version


@dataclass(frozen=True, slots=True)
class VersionStates:
    versions: Mapping[str, AnsweredVersion]
    _withdrawals: Mapping[str, v2_versions.Withdrawal]
    _replacements: Mapping[str, Version]
    _now: datetime | None

    def available(self, *, dataset_id: str, version_id: str) -> AnsweredVersion:
        """Raises as `available_version` does."""
        version = self.versions.get(version_id)
        if version is not None and version.dataset_id != dataset_id:
            raise version_unknown(version_id, dataset_id)
        if (withdrawal := self._withdrawals.get(version_id)) is not None:
            raise _withdrawn(withdrawal, self._replacements.get(withdrawal.replaced_by or ""))
        if version is None:
            raise version_unknown(version_id, dataset_id)
        if version.expires_at is not None and self._now and version.expires_at <= self._now:
            raise _expired(dataset_id, version_id)
        return version


def version_states(tx: Transaction, version_ids: Collection[str]) -> VersionStates:
    """Reads a fixed number of times, however many ids."""
    if not version_ids:
        return VersionStates({}, {}, {}, None)
    versions = v2_versions.get_answered_versions(tx, sorted(set(version_ids)))
    withdrawals = v2_versions.withdrawals_of(tx, sorted(set(version_ids)))
    replaced_by = {found.replaced_by for found in withdrawals if found.replaced_by is not None}
    expires = any(version.expires_at is not None for version in versions.values())
    return VersionStates(
        versions,
        {found.version_id: found for found in withdrawals},
        v2_versions.readable_replacements(tx, replaced_by),
        v2_versions.database_now(tx) if expires else None,
    )


def rebuild_changes(
    tx: Transaction, requested: Version | None, *, built: Version
) -> Mapping[str, Any]:
    """`requested`, `rows_changed` and `changed` of a rebuild that returned another `cv_`.

    `changed` is left out when neither source revision nor build rule moved: a source with no
    revision can change unseen, and no version records its code index.
    """
    if requested is None or requested.version_id == built.version_id:
        return {}
    out: dict[str, Any] = {"requested": requested.version_id}
    old, new = requested.facts.get("rows_sha256"), built.facts.get("rows_sha256")
    if isinstance(old, str) and isinstance(new, str):
        out["rows_changed"] = old != new
    before = v2_versions.version_sources(tx, requested.version_id)
    after = v2_versions.version_sources(tx, built.version_id)
    old, new = build_facts(requested.facts), build_facts(built.facts)
    moved = {
        "source_revision": before != after,
        "build_rule": (old.rules, old.declared) != (new.rules, new.declared),
    }
    changed = [name for name, differs in moved.items() if differs]
    if changed or not out.get("rows_changed"):
        out["changed"] = changed
    return out


__all__ = [
    "SERIES_PAGE_SIZE",
    "VersionStates",
    "available_version",
    "data_href",
    "dataset_href",
    "dataset_ref",
    "decode_page_token",
    "encode_page_token",
    "is_kept",
    "later_files",
    "rebuild_changes",
    "rebuild_request",
    "retention",
    "series_offset",
    "version_dataset_ref",
    "version_facts",
    "version_files",
    "version_href",
    "version_problem",
    "version_ref",
    "version_states",
    "version_unknown",
    "wire_time",
    "withdrawal_problem",
]
