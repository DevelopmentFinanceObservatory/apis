"""Render version bodies and judge version states, as routes 8 to 12 serve them.

Routes 8 and 10 serve one body (`version_facts`): the public members of the version row's `facts`
(`stored_facts.public_facts`) with the row's `id`, `built_at` and
`release` over them, `dataset` as a reference (`dataset_ref`), and the members rendered at
read:

- `data_built_at`, when the data were built (`v2_versions.data_built_at`): `built_at` on a base
  version, and on a derived one the oldest `built_at` of the versions under it. Left out where
  that is not known.
- `trace`, from the row's manifest, window end and recorded sources (`facts.trace_facts`), on
  a version a release built from a manifest; `inputs`, the input versions by input name, on a
  derived version.
- `retention`: `permanent` once a citation made the version permanent (`cited_at`), `kept`
  while something keeps it (`kept_at` with no `released_at`), else `temporary` with its
  `expires_at` when the row has one.
- `cite_as`, the version's citation link outside the API major (`citations.cite_as`), under
  the public site origin, and `cite_text`, its citation in one line.
- `files`: each file the version has or can make (`version_files`) with its link and `state`.
  A recorded file but the internal ones is `stored`, with its bytes and SHA-256 unless it is a
  prepared file (`jobs.FILE_KINDS`). A prepared file still to be made is `pending`, with its
  `ready_in` (`jobs.ready_in`) while its newest job is queued or running.
- At most `SERIES_PAGE_SIZE` entries of `series`. A version with more has a
  `next_page_token`, bound to that version, for route 10 to serve the next entries
  (`series_offset`).

On a version with `one_year_members` the routes then state `end_is_latest` on each entry, by the
release that serves the request (`latest_ends`).

A version kept from a pinned frame records no release (`release` is `None`), and its bodies
leave `release` and `trace` out. Route 9 lists `version_ref` items: id, `built_at`,
`data_built_at`, `release`, `retention`, `expires_at` and the version's `href`.

`version_problem` names a version's state as its `410`. A withdrawal record answers
`version_withdrawn`, or `version_replaced` with `next` reading the successor under the
successor's dataset, read from the successor's row. A version past its `expires_at` on the
database clock answers `version_expired` with `next` the rebuild request (`rebuild_request`). A
successor with no row, or one that is withdrawn or expired itself, leaves `next` out.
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

# The members a route takes from the row or renders at read. The writers also store `release`
# and `files` in the facts (`facts.files_facts`), and the route serves the row's.
_ROW_MEMBERS = ("id", "dataset", "built_at", v2_versions.DATA_BUILT_AT, "release", "files")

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
            one that is not base64 of JSON the parser reads (`json_text.loads`).
    """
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


def dataset_href(dataset_id: str) -> str:
    return f"/v2/datasets/{dataset_id}"


def dataset_ref(dataset_id: str, *, stored: str | None = None) -> dict[str, str]:
    """The reference every response states a dataset by. `stored` is the version that the answer is
    about where the importer set the dataset aside: the dataset answers `410` while its stored
    version stays served, so the address is the version's."""
    href = dataset_href(dataset_id) if stored is None else version_href(dataset_id, stored)
    return {"id": dataset_id, "href": href}


def version_href(dataset_id: str, version_id: str) -> str:
    return f"{dataset_href(dataset_id)}/versions/{version_id}"


def version_dataset_ref(version: AnsweredVersion) -> dict[str, str]:
    """The reference to `version`'s dataset (`dataset_ref`)."""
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
    """The `404 version_unknown` problem of a request that names `version_id`, which no row
    records under `dataset_id`, the dataset the request names if it names one. `moved_to` is
    the dataset the id map moved `dataset_id` to, which `next` then reads."""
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
    """The ready request that rebuilds `version_id`: a version request whose body names it."""
    return {
        "method": "POST",
        "href": f"{dataset_href(dataset_id)}/versions",
        "body": {"rebuild": version_id},
    }


def version_files(version: Version, *, later: Mapping[FileKind, Job]) -> dict[str, dict[str, Any]]:
    """The body's `files`: every public format (`v2_versions.STORED_KEYS`) the version can make
    (`v2_versions.can_make`). The `parquet` and the xlsx of a version with no named Parquet are
    `pending` with no `ready_in`, even where the version records an xlsx
    (`v2_versions.names_pending`). Any other recorded file is `stored`, one whose newest job is
    queued or running `pending` with its `ready_in`, and the rest `pending` with none."""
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
    """The newest file job of each file `version`'s publication left (`jobs.file_jobs_of`)."""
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
    """The body routes 8 and 10 serve, as the module docstring describes, listing
    `SERIES_PAGE_SIZE` entries of `series` from the entry `series_from`, with the
    `next_page_token` of the next entries when there are more. `sources` are the version's
    recorded sources (`v2_versions.version_sources`), `later` its file jobs (`later_files`),
    `data_built_at` when its data were built (`v2_versions.data_built_at`)
    and `site` the public site origin `cite_as` starts with.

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
    manifest_trace = None if version.manifest is None else version.manifest.get("trace")
    if version.release is not None and isinstance(manifest_trace, Mapping):
        body["trace"] = trace_facts(
            manifest_trace,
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
    """The citation of `version` in one line: as the manifest of its build has it, or for a
    calculation, over the sources of its inputs. `None` where it states no citation."""
    if not version.inputs:
        citation = (version.manifest or {}).get("citation")
        return cast("str | None", citation.get("text")) if isinstance(citation, Mapping) else None
    if not (cited := cast("Sequence[Mapping[str, str]]", version.facts.get("citation") or ())):
        return None
    return citation_line(
        retrieved=None if data_built_at is None else data_built_at.date(),
        sources=list(dict.fromkeys(entry["source"] for entry in cited)),
        processed=True,
    )


def stated_warnings(warnings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The `warnings` of a version's stored facts, each in the severity that the contract declares
    for its code, whatever the build or the `/api` record it was kept from stored. A code that the
    contract does not declare keeps the stored one."""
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
    """Whether something keeps `version`: a citation made it permanent, or it has a live `hold`
    row. A live `hold` row shows as `kept_at` set with no `released_at`, because the last `hold` row
    to end sets `released_at` and a keep clears it (`v2_versions.end_keep`, `mark_kept`)."""
    return version.cited_at is not None or (
        version.kept_at is not None and version.released_at is None
    )


def retention(version: Version) -> dict[str, Any]:
    """`retention` of a version, `permanent`, `kept` or `temporary` (`is_kept`), and its
    `expires_at`, stated exactly when it is temporary and the row has one."""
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
    """One item of route 9, and route 6's `latest_version`. `data_built_at` is when its data were
    built (`v2_versions.data_built_ats`). `stale` is whether the version is
    the dataset's head and that head is stale (`staleness.dataset_stale_reason`), and is left
    out when `None`: route 6 sets it, route 9 does not."""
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
    """Use the canonical withdrawal response for an exact saved-frame replacement."""
    if found.withdrawal is None:
        return ProblemError("version_unknown")
    return withdrawal_problem(tx, found.withdrawal)


def withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, pointer: str | None = None
) -> ProblemError:
    """The `410` of a withdrawn version, as the module docstring describes, at `pointer`
    when a request member named the version."""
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
    """The `410` the version's state answers, or `None` for an available version. A version
    with no row and no withdrawal record answers `None`, for the caller to refuse."""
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
    # A takedown can close an equivalent id before it is built. Public reads
    # honour that withdrawal. Record inspection needs a proven owner.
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
    """The stored rows of several versions, with what says whether each is available."""

    versions: Mapping[str, AnsweredVersion]
    _withdrawals: Mapping[str, v2_versions.Withdrawal]
    _replacements: Mapping[str, Version]
    _now: datetime | None

    def available(self, *, dataset_id: str, version_id: str) -> AnsweredVersion:
        """The `available_version` of a version that was read.

        Raises:
            ProblemError: as `available_version` does.
        """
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
    """The rows and the state of `version_ids`, in a number of reads that does not grow with the
    ids."""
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
    """`requested`, `rows_changed` and `changed` of a rebuild that returned `built` in place of
    `requested`, or nothing when it returned the same `cv_`. `rows_changed` is left out when
    either digest is unknown. `changed` names `source_revision` when the two versions recorded
    another revision for any source, and `build_rule` when they were made under other build rules
    or declared tables (`stored_facts.BuildFacts`). It is left out when the rows differ and neither
    moved: a source without a revision of its own (`VersionSource.known_by`) can change unseen, and
    no version records its code index."""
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
