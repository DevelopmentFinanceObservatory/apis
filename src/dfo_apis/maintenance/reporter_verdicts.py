"""Give stored dataset versions the reporter warning a fresh mint of their frame stores.

A change to which datasets are declared `members_report_overlapping_accounts` changes the overlap
policy, so versions counted under another policy, or none, are counted again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import cast

import pyarrow as pa

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_apis.datasets.render.collapse import reporter_warnings
from dfo_apis.datasets.render.recorded_rendering import own_frame_mode
from dfo_apis.datasets.render.renditions import stored_frame_location
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key, overlapping_reporters
from dfo_apis.datasets.render.reshape import FrameMode
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, DatasetsConfigError
from dfo_apis.datasets.store_errors import stored_frame_distinct, stored_frame_row_count
from dfo_apis.datasets.wire.warnings import REPORTER_CODES, REPORTERS_SUMMED, with_verdict_in_place
from dfo_apis.maintenance.job_budget import (
    check_one_holder,
    frame1_past_budget,
    job_decode_rows,
)
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, failure_trace
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN
from dfo_data_tools.release.serving.service import get_release_service


class ReportersCombinedOutcome(StrEnum):
    """What `run_backfill_reporters_combined` found for one version row it selected
    (`reporter_candidates`)."""

    ADDED = "added"
    RESTATED = "restated"
    REMOVED = "removed"
    UNCHANGED = "unchanged"
    """A profile counting fewer than two reporters gives the verdict with no frame read."""
    FRAME_GONE = "frame_gone"
    PAST_DECODE_BUDGET = "past_decode_budget"
    DERIVED_LEFT = "derived_left"
    """A collapse's stored frame nulls the reporter cell of a total adding two reporters, so it
    cannot give the verdict. It is also left when the record cannot say whether it is a collapse.
    """
    CHANGED_UNDER_RUN = "changed_under_run"


_LEFT = frozenset(
    {
        ReportersCombinedOutcome.FRAME_GONE,
        ReportersCombinedOutcome.PAST_DECODE_BUDGET,
    }
)

_SKIPPED = frozenset(
    {
        ReportersCombinedOutcome.DERIVED_LEFT,
    }
)

_WRITTEN = frozenset(
    {
        ReportersCombinedOutcome.ADDED,
        ReportersCombinedOutcome.RESTATED,
        ReportersCombinedOutcome.REMOVED,
    }
)

REPORTERS_COMBINED_PAGE = 100


@dataclass(frozen=True)
class _ReporterCandidate:
    subject_id: str
    content_version: str
    derived: bool
    warnings: list[Mapping[str, object]]
    warnings_null: bool
    body_warnings: list[Mapping[str, object]] | None
    profile: Mapping[str, object]


@dataclass
class Transfer:
    """Bytes by recorded size; rows by Parquet count or a frame1 document's record."""

    frame_bytes: int = 0
    frame_rows: int = 0


def _profile_counts_reporters(profile: Mapping[str, object]) -> bool:
    """A null cell counts as a value, so the profile selects a row and the frame gives the count."""
    columns = cast("Sequence[Mapping[str, object]]", profile.get("columns") or ())
    return any(
        column.get("name") == REPORTING_ORGANISATION_COLUMN
        and isinstance(column.get("distinct"), int)
        and cast(int, column["distinct"]) >= 2
        for column in columns
    )


def reporter_candidates(
    store: DatasetStore, *, policy_key: str, after: tuple[str, str]
) -> tuple[list[_ReporterCandidate], tuple[str, str] | None]:
    """One page of version rows counted under no policy or another than `policy_key`.

    Collapses and `reporters_summed` rows are excluded, since no stored frame can give their verdict
    and they would be read again on every run.
    """
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, base_content_version, output_profile, "
            "warnings, immutable_body -> 'warnings' AS body_warnings "
            "FROM datasets.version_record "
            "WHERE output_profile IS NOT NULL AND trace IS NOT NULL "
            "AND (reporter_policy_key IS NULL OR reporter_policy_key <> %s) "
            "AND (base_content_version IS NULL OR frame_summed IS NOT TRUE) "
            "AND NOT (COALESCE(warnings, '[]'::jsonb) @> %s::jsonb) "
            "AND (subject_id, content_version) > (%s, %s) "
            "ORDER BY subject_id, content_version LIMIT %s",
            (
                policy_key,
                json.dumps([{"code": REPORTERS_SUMMED}]),
                *after,
                REPORTERS_COMBINED_PAGE,
            ),
        )
    candidates = [
        _ReporterCandidate(
            subject_id=str(row["subject_id"]),
            content_version=str(row["content_version"]),
            derived=row["base_content_version"] is not None,
            warnings=cast("list[Mapping[str, object]]", row["warnings"] or []),
            warnings_null=row["warnings"] is None,
            body_warnings=cast("list[Mapping[str, object]] | None", row["body_warnings"]),
            profile=cast("Mapping[str, object]", row["output_profile"]),
        )
        for row in rows
    ]
    last = rows[-1] if len(rows) == REPORTERS_COMBINED_PAGE else None
    return candidates, None if last is None else (
        str(last["subject_id"]),
        str(last["content_version"]),
    )


def held_bytes(
    artifact_store: ArtifactStore, location: StoredArtifactLocation | None
) -> bytes | None:
    """Any store failure other than a missing object raises, so an outage is not read as missing
    data.
    """
    if location is None:
        return None
    try:
        return artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        return None


def _recorded_frame_rows(version: StoredVersion) -> int | None:
    if not isinstance(version.facts, ManifestFacts):
        return None
    rows = version.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None


def frame_reporters(
    location: StoredArtifactLocation,
    *,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    recorded_rows: int | None,
    transfer: Transfer,
) -> int | ReportersCombinedOutcome:
    """Count the members of `overlapping` in the stored frame's `reporting_organisation` column, or
    say why it is not read.

    The decode bound is judged before any cell is decoded, and on recorded size before fetching when
    a frame records no rows, since the store serves only whole objects.
    """
    max_rows = job_decode_rows(budget)
    if location.media_type == FRAME1_MEDIA_TYPE:
        if frame1_past_budget(location, budget=budget):
            return ReportersCombinedOutcome.PAST_DECODE_BUDGET
    elif (recorded_rows is not None and recorded_rows > max_rows) or (
        recorded_rows is None and location.size_bytes > budget
    ):
        return ReportersCombinedOutcome.PAST_DECODE_BUDGET
    data = held_bytes(artifact_store, location)
    if data is None:
        return ReportersCombinedOutcome.FRAME_GONE
    transfer.frame_bytes += location.size_bytes
    rows = stored_frame_row_count(
        data, media_type=location.media_type, digest=location.artifact_digest
    )
    if rows is not None and rows > max_rows:
        return ReportersCombinedOutcome.PAST_DECODE_BUDGET
    transfer.frame_rows += rows if rows is not None else recorded_rows or 0
    cells = stored_frame_distinct(
        data,
        media_type=location.media_type,
        digest=location.artifact_digest,
        column=REPORTING_ORGANISATION_COLUMN,
    )
    return len(named_reporters(pa.array(cells, pa.string()), overlapping))


def _verdict(
    candidate: _ReporterCandidate,
    *,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    transfer: Transfer,
) -> list[MaterialisationWarning] | ReportersCombinedOutcome:
    subject_id, content_version = candidate.subject_id, candidate.content_version
    state = reader.read_version_state(subject_id, content_version)
    if state is None:
        return ReportersCombinedOutcome.FRAME_GONE
    location = stored_frame_location(reader.read_artifact_locations(subject_id, content_version))
    if location is None:
        return ReportersCombinedOutcome.FRAME_GONE
    counted = frame_reporters(
        location,
        artifact_store=artifact_store,
        overlapping=overlapping,
        budget=budget,
        recorded_rows=_recorded_frame_rows(state.version),
        transfer=transfer,
    )
    if isinstance(counted, ReportersCombinedOutcome):
        return counted
    return reporter_warnings(summed=0, framed=counted)


def _skipped(
    candidate: _ReporterCandidate, *, reader: LiveSnapshotReader
) -> ReportersCombinedOutcome | None:
    """Only a party-totals cut (`FrameMode.CUT`) is counted among derived versions: it folds nothing
    and keeps every reporter cell.
    """
    if candidate.derived:
        renderings = [
            location.rendering
            for location in reader.read_artifact_locations(
                candidate.subject_id, candidate.content_version
            )
        ]
        state = reader.read_version_state(candidate.subject_id, candidate.content_version)
        if (
            state is None
            or own_frame_mode(state.version, renderings=renderings) is not FrameMode.CUT
        ):
            return ReportersCombinedOutcome.DERIVED_LEFT
    return None


def backfill_reporters_combined_of(
    candidate: _ReporterCandidate,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    dry_run: bool,
    transfer: Transfer,
) -> ReportersCombinedOutcome:
    """Count one candidate's verdict and, unless `dry_run`, stamp the row, replacing the warning
    only when it differs.

    The write is limited to the warnings the row was read with, so a row another writer changed
    stays (`CHANGED_UNDER_RUN`). An uncounted row takes no stamp.
    """
    skipped = _skipped(candidate, reader=reader)
    if skipped is not None:
        return skipped
    held = [w for w in candidate.warnings if w.get("code") in REPORTER_CODES]
    if not held and not _profile_counts_reporters(candidate.profile):
        verdict: list[MaterialisationWarning] | ReportersCombinedOutcome = []
    else:
        verdict = _verdict(
            candidate,
            reader=reader,
            artifact_store=artifact_store,
            overlapping=overlapping,
            budget=budget,
            transfer=transfer,
        )
    if isinstance(verdict, ReportersCombinedOutcome):
        return verdict
    outcome = (
        ReportersCombinedOutcome.UNCHANGED
        if [dict(w) for w in held] == [dict(w) for w in verdict]
        else ReportersCombinedOutcome.ADDED
        if not held
        else ReportersCombinedOutcome.RESTATED
        if verdict
        else ReportersCombinedOutcome.REMOVED
    )
    if dry_run:
        return outcome
    assignments = ["reporter_policy_key = %s"]
    values: list[object] = [overlap_policy_key(overlapping)]
    condition = ["warnings IS NULL" if candidate.warnings_null else "warnings = %s::jsonb"]
    read: list[object] = [] if candidate.warnings_null else [json.dumps(candidate.warnings)]
    if outcome is not ReportersCombinedOutcome.UNCHANGED:
        assignments.append("warnings = %s::jsonb")
        values.append(json.dumps(with_verdict_in_place(candidate.warnings, verdict)))
        if candidate.body_warnings is not None:
            assignments.append(
                "immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb)"
            )
            condition.append("immutable_body -> 'warnings' = %s::jsonb")
            values.append(json.dumps(with_verdict_in_place(candidate.body_warnings, verdict)))
            read.append(json.dumps(candidate.body_warnings))
    with store.transaction() as tx:
        written = tx.fetch_one(
            f"UPDATE datasets.version_record SET {', '.join(assignments)} "
            "WHERE subject_id = %s AND content_version = %s "
            f"AND {' AND '.join(condition)} RETURNING subject_id",
            (*values, candidate.subject_id, candidate.content_version, *read),
        )
    return outcome if written is not None else ReportersCombinedOutcome.CHANGED_UNDER_RUN


def run_backfill_reporters_combined(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    dry_run: bool,
) -> int:
    """Backfill the reporter warning and policy stamp, and return the number of versions that
    failed.

    Only rows whose stamp is missing or names another policy are read, so a second run reads none.
    """
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    policy_key = overlap_policy_key(overlapping)
    counts = dict.fromkeys(ReportersCombinedOutcome, 0)
    transfer = Transfer()
    failed = 0
    after: tuple[str, str] | None = ("", "")
    while after is not None:
        candidates, after = reporter_candidates(store, policy_key=policy_key, after=after)
        for candidate in candidates:
            try:
                outcome = backfill_reporters_combined_of(
                    candidate,
                    store=store,
                    reader=reader,
                    artifact_store=artifact_store,
                    overlapping=overlapping,
                    budget=budget,
                    dry_run=dry_run,
                    transfer=transfer,
                )
            except Exception as exc:
                failed += 1
                emit(
                    "datasets_reporters_combined_backfill_failed",
                    severity="ERROR",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    error=failure_text(exc),
                    traceback=failure_trace(exc),
                )
                continue
            counts[outcome] += 1
            if outcome in _LEFT:
                emit(
                    "datasets_reporters_combined_backfill_left",
                    severity="WARNING",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    outcome=outcome.value,
                )
            elif outcome in _SKIPPED:
                emit(
                    "datasets_reporters_combined_backfill_skipped",
                    severity="INFO",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    reason=outcome.value,
                )
            elif outcome in _WRITTEN:
                emit(
                    "datasets_reporters_combined_backfill_row",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    outcome=outcome.value,
                    dry_run=dry_run,
                )
    emit(
        "datasets_reporters_combined_backfilled",
        **{outcome.value: count for outcome, count in counts.items()},
        frame_bytes=transfer.frame_bytes,
        frame_rows=transfer.frame_rows,
        policy_key=policy_key,
        failed=failed,
        dry_run=dry_run,
    )
    return failed


def backfill_reporters_combined(dry_run: bool) -> int:
    try:
        build = DatasetsBuildSettings.from_env()
        check_one_holder(build, task="backfill-reporters-combined")
    except (DatasetsConfigError, ValueError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-reporters-combined",
            error=failure_text(exc),
        )
        return 1
    with bound_served_release(get_release_service()):
        code_index = get_index()
        return run_over_artifacts(
            "backfill-reporters-combined",
            partial(
                run_backfill_reporters_combined,
                overlapping=overlapping_reporters(code_index),
                budget=build.single_holder_bytes,
                dry_run=dry_run,
            ),
        )
