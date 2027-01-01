from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import Frame

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_apis.datasets.frames.party_totals import TRACE_KEY as PARTY_TOTALS_TRACE_KEY
from dfo_apis.datasets.frames.party_totals import PartyTotalsCut, cut_frame
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.collapse import (
    member_coverage,
    reporter_warnings,
)
from dfo_apis.datasets.render.recorded_rendering import own_frame_mode, recorded_mintings
from dfo_apis.datasets.render.renditions import (
    stored_frame_location,
)
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key, overlapping_reporters
from dfo_apis.datasets.render.reshape import (
    FoldPastCeiling,
    FrameMode,
    entity_roles,
    refuse_past_fold_ceiling,
)
from dfo_apis.datasets.render.streaming import (
    groupby_collapse_sha256,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, DatasetsConfigError
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.datasets.store_errors import (
    stored_frame_distinct,
    stored_frame_row_count,
)
from dfo_apis.datasets.versions.storage.version_store import lock_version_links
from dfo_apis.datasets.wire.warnings import REPORTER_CODES, REPORTERS_SUMMED, with_verdict_in_place
from dfo_apis.maintenance.descriptions import held_bytes, stored_frame
from dfo_apis.maintenance.frame1_backfill import (
    check_one_holder,
    frame1_unconvertible,
    job_decode_rows,
)
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.materialise.frames.content_version import mint_version_from_digest
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE, frame_entity_columns
from dfo_data_tools.materialise.output.profile import OutputProfile, with_party_kind_coverage
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, failure_trace
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN
from dfo_data_tools.release.serving.service import get_release_service


class FrameSummedOutcome(StrEnum):
    """Outcome for a derived version missing `frame_summed`. The backfill writes to the
    row only for `SUMMED` or `CUT`."""

    SUMMED = "summed"
    """The version's frame is its recorded groupby's collapse of the cut (`_is_own_frame`)."""
    CUT = "cut"
    """The version's frame is its base frame less its recorded cut (`_is_own_frame`)."""
    UNMATCHED = "unmatched"
    """Neither frame is the version's own, as when the code index changed since the mint."""
    BASE_FRAME_GONE = "base_frame_gone"
    """No tier holds the bytes of the base version's stored frame."""
    OWN_FRAME_KNOWN = "own_frame_known"
    """The record already says what the version's own frame holds
    (`recorded_rendering.own_frame_mode`), so the row is left alone."""
    PAST_FOLD_CEILING = "past_fold_ceiling"
    """The cut frame is not the version's own, and the base frame a recorded groupby would be
    tried on holds more rows than the job folds, its fold ceiling, by its recorded count or its
    decoded rows, so no collapse is tried (`matched_frame_summed`)."""


FRAME_SUMMED_PAGE = 100
"""Derived version rows `run_backfill_frame_summed` reads per query."""


def _derived_versions_without_frame_summed(
    store: DatasetStore, *, after: tuple[str, str]
) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of up to `FRAME_SUMMED_PAGE` derived version rows
    with no `frame_summed`, past `after` in key order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE base_content_version IS NOT NULL AND frame_summed IS NULL "
            "AND (subject_id, content_version) > (%s, %s) "
            "ORDER BY subject_id, content_version LIMIT %s",
            (*after, FRAME_SUMMED_PAGE),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _is_own_frame(version: StoredVersion, *, frame_sha256: str) -> bool:
    """Whether the frame hashing to `frame_sha256` matches the derived `version`'s stored frame. The hash it
    records, or the hash its `content_version` was minted from, alone."""
    if version.frame_sha256 is not None and frame_sha256 == version.frame_sha256:
        return True
    return mint_version_from_digest(frame_sha256) == version.content_version


def matched_frame_summed(
    version: StoredVersion,
    *,
    renderings: Sequence[Mapping[str, object]],
    base_frame: Frame,
    code_index: CodeIndex,
    recorded_rows: int | None,
    fold_max_rows: int,
) -> FrameSummedOutcome:
    """Match `version`'s frame (`_is_own_frame`) against `base_frame` less the party cut its
    trace records (`CUT`), else against a groupby its files record collapsing the cut frame
    (`SUMMED`), else `UNMATCHED`. The cut replays the trace's entries, so a party classified
    otherwise since the mint cuts as it did then. The collapse reads `dfo_data_tools.indexes.code_index`.

    A cut matches without a fold, regardless of the base frame contents. The collapse folds
    beside the whole base frame, and the job's ledger prices one frame of up to `fold_max_rows`
    rows, its fold ceiling: a base whose rows, the more of `recorded_rows`, its record's count,
    and its decoded rows, pass the ceiling is tried for no collapse (`PAST_FOLD_CEILING`) and
    logs one `datasets_frame_summed_past_fold_ceiling` line. Measured locally, the collapse of
    a 2,000,000-row base cut to 1,999,500 rows, one group a row, peaks at 2,126 to 2,167 MiB
    above idle, within the 3,341 MiB `single_holder_bytes` has at the defaults."""
    # Only a dataset version identifies a base.
    assert isinstance(version.facts, ManifestFacts)
    trace = version.facts.trace
    entity_columns = entity_roles(frame_entity_columns(base_frame.columns))
    cut = cut_frame(
        lambda: iter((base_frame,)),
        PartyTotalsCut.of_trace_entries(
            cast("list[Mapping[str, object]]", trace[PARTY_TOTALS_TRACE_KEY])
        ),
        role_columns=entity_columns,
    )
    if _is_own_frame(version, frame_sha256=cut.frame_sha256):
        return FrameSummedOutcome.CUT
    groupbys: list[GroupbyOptions] = []
    for minting in recorded_mintings(renderings):
        if minting.groupby is not None and minting.groupby not in groupbys:
            groupbys.append(minting.groupby)
    held = max(recorded_rows or 0, base_frame.num_rows)
    if groupbys and _past_fold_ceiling(version, rows=held, fold_max_rows=fold_max_rows):
        return FrameSummedOutcome.PAST_FOLD_CEILING
    for groupby in groupbys:
        try:
            collapsed = groupby_collapse_sha256(
                cut.frame_chunks,
                options=MintOptions(groupby=groupby, without_party_totals=True),
                code_index=code_index,
                entity_columns=entity_columns,
                resolved_stat_var_refs=refs_from_resolved_stat_vars(
                    cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars", []))
                ),
                provenance_refs=provenance_refs_of(
                    cast("list[Mapping[str, object]]", trace.get("facets", []))
                ),
                subject_id=version.subject_id,
                member_coverage=member_coverage(
                    get_coverage_service().current,
                    identity=cast(
                        "Mapping[str, object]", version.facts.definition.get("identity", {})
                    ),
                    code_index=code_index,
                ),
            )
        except RollupNotSummableError:
            # Under `dfo_data_tools.indexes.code_index` the groupby does not sum this frame.
            continue
        if collapsed is not None and _is_own_frame(version, frame_sha256=collapsed):
            return FrameSummedOutcome.SUMMED
    return FrameSummedOutcome.UNMATCHED


def _recorded_frame_rows(version: StoredVersion) -> int | None:
    """The frame rows `version`'s record counts (`coverage.rows`), `None` where it counts
    none."""
    if not isinstance(version.facts, ManifestFacts):
        return None
    rows = version.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None


def _past_fold_ceiling(version: StoredVersion, *, rows: int, fold_max_rows: int) -> bool:
    """Whether a base frame of `rows` rows passes `fold_max_rows`, logging one
    `datasets_frame_summed_past_fold_ceiling` line for derived `version` when it does."""
    try:
        refuse_past_fold_ceiling(rows, cap=fold_max_rows)
    except FoldPastCeiling:
        emit(
            "datasets_frame_summed_past_fold_ceiling",
            severity="WARNING",
            subject_id=version.subject_id,
            content_version=version.content_version,
            rows=rows,
            cap=fold_max_rows,
        )
        return True
    return False


def _backfill_frame_summed_of(
    subject_id: str,
    content_version: str,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
    fold_max_rows: int,
) -> FrameSummedOutcome | None:
    """Set `frame_summed` on one derived version row when its frame hash matches
    (`matched_frame_summed`, which bounds the collapse by `fold_max_rows`), and return the
    outcome, `None` for a row missing from the records. The base frame is decoded whole: within the
    raw-fetch guard, about 3,000,000 rows at about 160 bytes a row, it fits beside the idle
    process."""
    state = reader.read_version_state(subject_id, content_version)
    if state is None:
        return None
    version = state.version
    renderings = [location.rendering for location in state.locations]
    if own_frame_mode(version, renderings=renderings) is not None:
        return FrameSummedOutcome.OWN_FRAME_KNOWN
    assert version.base_content_version is not None
    base = reader.read_version_state(subject_id, version.base_content_version)
    recorded = _recorded_frame_rows(base.version) if base is not None else None
    base_frame = stored_frame(
        artifact_store,
        reader.read_artifact_locations(subject_id, version.base_content_version),
    )
    if base_frame is None:
        return FrameSummedOutcome.BASE_FRAME_GONE
    outcome = matched_frame_summed(
        version,
        renderings=renderings,
        base_frame=base_frame,
        code_index=code_index,
        recorded_rows=recorded,
        fold_max_rows=fold_max_rows,
    )
    if outcome in (FrameSummedOutcome.SUMMED, FrameSummedOutcome.CUT):
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.version_record SET frame_summed = %s "
                "WHERE subject_id = %s AND content_version = %s AND frame_summed IS NULL",
                (outcome is FrameSummedOutcome.SUMMED, subject_id, content_version),
            )
    return outcome


def run_backfill_frame_summed(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
    fold_max_rows: int,
) -> int:
    """Set `frame_summed` on every derived version row with none whose frame hash a re-cut
    of its base frame, or a collapse of that cut, reproduces, emit the count of each
    `FrameSummedOutcome`, and return the number of versions that failed.

    Rows are read `FRAME_SUMMED_PAGE` at a time in key order. The update matches the row only under
    `frame_summed IS NULL`, so a second run, or a row the previous image left, changes no value
    already set. A version that fails is logged with its traceback and left NULL. A version
    whose cut does not match, and whose base frame, by its recorded count or its decoded rows,
    has more than `fold_max_rows` rows, the job's fold ceiling, is tried for no collapse,
    logged and left NULL (`PAST_FOLD_CEILING`)."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    counts = dict.fromkeys(FrameSummedOutcome, 0)
    failed = 0
    after = ("", "")
    while True:
        page = _derived_versions_without_frame_summed(store, after=after)
        for subject_id, content_version in page:
            try:
                outcome = _backfill_frame_summed_of(
                    subject_id,
                    content_version,
                    store=store,
                    reader=reader,
                    artifact_store=artifact_store,
                    code_index=code_index,
                    fold_max_rows=fold_max_rows,
                )
            except Exception as exc:
                # A version that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_frame_summed_backfill_failed",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    error=failure_text(exc),
                    traceback=failure_trace(exc),
                )
                continue
            if outcome is not None:
                counts[outcome] += 1
        if len(page) < FRAME_SUMMED_PAGE:
            break
        after = page[-1]
    emit(
        "datasets_frame_summed_backfilled",
        **{outcome.value: count for outcome, count in counts.items()},
        failed=failed,
        code_index=code_index.stamp.content_hash,
    )
    return failed


def backfill_frame_summed() -> int:
    try:
        build = DatasetsBuildSettings.from_env()
        check_one_holder(build, task="backfill-frame-summed")
    except (DatasetsConfigError, ValueError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-frame-summed",
            error=failure_text(exc),
        )
        return 1
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return run_over_artifacts(
            "backfill-frame-summed",
            partial(
                run_backfill_frame_summed,
                code_index=get_index(),
                fold_max_rows=build.one_holder_fold_max_rows(),
            ),
        )


class PartyKindOutcome(StrEnum):
    """Outcome of backfilling party-kind coverage for a version with an output profile."""

    REFRESHED = "refreshed"
    """The profile's `party_kind` coverage differed from the per-row count and was rewritten,
    or would be on a dry run."""
    UNCHANGED = "unchanged"
    """The profile already holds the per-row count."""
    FRAME_GONE = "frame_gone"
    """No tier holds the bytes of the version's stored frame, so the row is left alone."""
    CHANGED_UNDER_RUN = "changed_under_run"
    """The row's profile changed between the read and the write, so the row is left alone."""
    COPIES_DIFFER = "copies_differ"
    """The row's `output_profile` column and the `output_profile` of its `immutable_body`
    differ, so no copy is counted from and the row is left alone. No trigger keeps the two
    equal after insert, so this needs a hand repair. The run logs it at `ERROR` and exits 1."""


PARTY_KIND_PAGE = 100
"""Version rows `run_backfill_party_kind_coverage` reads per query."""


def _versions_with_profile(store: DatasetStore, *, after: tuple[str, str]) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of up to `PARTY_KIND_PAGE` version rows with an
    output profile, past `after` in key order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE output_profile IS NOT NULL "
            "AND (subject_id, content_version) > (%s, %s) "
            "ORDER BY subject_id, content_version LIMIT %s",
            (*after, PARTY_KIND_PAGE),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _stored_profile(
    tx: Transaction, subject_id: str, content_version: str
) -> tuple[dict[str, object], object] | None:
    """The `output_profile` column of one version row and the `output_profile` of its
    `immutable_body`, `None` for a row missing from the records or with no profile."""
    row = tx.fetch_one(
        "SELECT output_profile, immutable_body -> 'output_profile' AS body_profile "
        "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
        (subject_id, content_version),
    )
    if row is None or row["output_profile"] is None:
        return None
    return cast("dict[str, object]", row["output_profile"]), row["body_profile"]


def _backfill_party_kind_of(
    subject_id: str,
    content_version: str,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    parties: Mapping[str, PartyRow],
    dry_run: bool,
) -> PartyKindOutcome | None:
    """Count one version's `party_kind` coverage again from its stored frame
    (`profile.with_party_kind_coverage`) and, unless `dry_run`, write it to the row's
    `output_profile` column and to the `output_profile` of its `immutable_body` while the row
    still has the profile it was counted from. The update compares the stored profile with
    it, so a profile any writer changed meanwhile stays. The write takes the version's link
    lock (`version_store.lock_version_links`), as the coverage fill does, and sets the body's
    `output_profile` key alone, so it keeps every other writer's change to the body. Both
    copies are compared, as `warning_backfill` compares its two, and a row whose copies
    differ is refused (`PartyKindOutcome.COPIES_DIFFER`). A new entry takes its place by the
    profile's role columns. `None` for a row missing from the records."""
    with store.transaction() as tx:
        stored = _stored_profile(tx, subject_id, content_version)
    if stored is None:
        return None
    profile_json, body_profile = stored
    if body_profile != profile_json:
        return PartyKindOutcome.COPIES_DIFFER
    frame = stored_frame(
        artifact_store, reader.read_artifact_locations(subject_id, content_version)
    )
    if frame is None:
        return PartyKindOutcome.FRAME_GONE
    refreshed = with_party_kind_coverage(
        OutputProfile.from_json(profile_json),
        lambda: iter((frame,)),
        parties=parties,
    ).to_json()
    if OutputProfile.from_json(refreshed) == OutputProfile.from_json(profile_json):
        return PartyKindOutcome.UNCHANGED
    if dry_run:
        return PartyKindOutcome.REFRESHED
    with store.transaction() as tx:
        lock_version_links(tx, subject_id=subject_id, content_version=content_version)
        written = tx.fetch_one(
            "UPDATE datasets.version_record SET output_profile = %s::jsonb, "
            "immutable_body = jsonb_set(immutable_body, '{output_profile}', %s::jsonb, false) "
            "WHERE subject_id = %s AND content_version = %s AND output_profile = %s::jsonb "
            "AND immutable_body -> 'output_profile' = %s::jsonb "
            "RETURNING subject_id",
            (
                json.dumps(refreshed),
                json.dumps(refreshed),
                subject_id,
                content_version,
                json.dumps(profile_json),
                json.dumps(profile_json),
            ),
        )
    return PartyKindOutcome.REFRESHED if written is not None else PartyKindOutcome.CHANGED_UNDER_RUN


def run_backfill_party_kind_coverage(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    parties: Mapping[str, PartyRow],
    dry_run: bool,
) -> int:
    """Count the `party_kind` coverage of every version row's output profile again with the
    rule and fold a mint counts it by (`profile.with_party_kind_coverage`), rewrite the rows
    that differ unless `dry_run`, emit the count of each `PartyKindOutcome`, and return the
    number of versions that failed or whose two profile copies differ.

    Rows are read `PARTY_KIND_PAGE` at a time in key order. A row already with the count is
    left alone, so a second run changes nothing. A version that fails is logged with its
    traceback and left as it is, and one whose copies differ is logged at `ERROR`
    (`datasets_party_kind_backfill_copies_differ`) and left as it is."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    counts = dict.fromkeys(PartyKindOutcome, 0)
    failed = 0
    after = ("", "")
    while True:
        page = _versions_with_profile(store, after=after)
        for subject_id, content_version in page:
            try:
                outcome = _backfill_party_kind_of(
                    subject_id,
                    content_version,
                    store=store,
                    reader=reader,
                    artifact_store=artifact_store,
                    parties=parties,
                    dry_run=dry_run,
                )
            except Exception as exc:
                # A version that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_party_kind_backfill_failed",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    error=failure_text(exc),
                    traceback=failure_trace(exc),
                )
                continue
            if outcome is PartyKindOutcome.COPIES_DIFFER:
                emit(
                    "datasets_party_kind_backfill_copies_differ",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                )
            if outcome is not None:
                counts[outcome] += 1
        if len(page) < PARTY_KIND_PAGE:
            break
        after = page[-1]
    emit(
        "datasets_party_kind_backfilled",
        **{outcome.value: count for outcome, count in counts.items()},
        failed=failed,
        dry_run=dry_run,
    )
    return failed + counts[PartyKindOutcome.COPIES_DIFFER]


def backfill_party_kind_coverage(dry_run: bool) -> int:
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return run_over_artifacts(
            "backfill-party-kind-coverage",
            partial(run_backfill_party_kind_coverage, parties=get_index().parties, dry_run=dry_run),
        )


class ReportersCombinedOutcome(StrEnum):
    """What `run_backfill_reporters_combined` found for one version row it selected
    (`reporter_candidates`)."""

    ADDED = "added"
    """The row held no reporter warning and its frame's verdict is one, which the row gets, or
    would on a dry run."""
    RESTATED = "restated"
    """The row's reporter warning differs from its frame's verdict under the current policy,
    which replaces it, or would on a dry run."""
    REMOVED = "removed"
    """The row's reporter warning no longer holds under the current policy, so it is removed,
    or would be on a dry run."""
    UNCHANGED = "unchanged"
    """The row already states its verdict, none included: read from its frame, or, for a row
    holding no reporter warning whose output profile counts fewer than two reporters, known
    with no read. The row takes the policy stamp alone."""
    FRAME_GONE = "frame_gone"
    """No tier holds the bytes of the frame the verdict is counted from, so the row is left as
    it is."""
    PAST_DECODE_BUDGET = "past_decode_budget"
    """The frame's decode passes the job's bound, so it is not read and the row is left as it
    is."""
    DERIVED_LEFT = "derived_left"
    """A collapse, or a derived version whose record cannot say whether it is one, left as it
    is with no frame read: a collapse's stored frame nulls the reporter cell of a total adding
    two reporters, so it cannot give the verdict its mint stores, and a collapse whose stored
    warnings hold no reporter verdict states none until it is minted again."""
    CHANGED_UNDER_RUN = "changed_under_run"
    """The row's warnings changed between the read and the write, so the row is left as it
    is."""


_LEFT = frozenset(
    {
        ReportersCombinedOutcome.FRAME_GONE,
        ReportersCombinedOutcome.PAST_DECODE_BUDGET,
    }
)
"""The outcomes that leave a row whose frame the run meant to read, each logged as a
`WARNING`."""


_SKIPPED = frozenset(
    {
        ReportersCombinedOutcome.DERIVED_LEFT,
    }
)
"""The outcomes that leave a row the run does not count, each logged as `INFO` with its
reason."""


_WRITTEN = frozenset(
    {
        ReportersCombinedOutcome.ADDED,
        ReportersCombinedOutcome.RESTATED,
        ReportersCombinedOutcome.REMOVED,
    }
)
"""The outcomes that change a row's reporter warning."""


REPORTERS_COMBINED_PAGE = 100
"""Version rows `run_backfill_reporters_combined` reads per query."""


@dataclass(frozen=True)
class _ReporterCandidate:
    """A version row `run_backfill_reporters_combined` selected: its key, whether it is a
    derived version, its `warnings` column as read, empty where the column is NULL
    (`warnings_null`), the `warnings` of its `immutable_body`, `None` where the body has none,
    and its output profile."""

    subject_id: str
    content_version: str
    derived: bool
    warnings: list[Mapping[str, object]]
    warnings_null: bool
    body_warnings: list[Mapping[str, object]] | None
    profile: Mapping[str, object]


@dataclass
class Transfer:
    """The bytes of the stored frames a run fetches, by their recorded size, and the rows it
    reads of them, by their Parquet row count or, for a frame1 document, its recorded rows."""

    frame_bytes: int = 0
    frame_rows: int = 0


def _profile_counts_reporters(profile: Mapping[str, object]) -> bool:
    """Whether an output profile counts two or more distinct `reporting_organisation` cells. A
    null cell counts as a value, so the profile selects a row and the frame gives the count."""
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
    """Up to `REPORTERS_COMBINED_PAGE` dataset version rows with an output profile whose
    reporter verdict was counted under no policy or another than `policy_key`
    (`datasets.version_record.reporter_policy_key`), past `after` in key order, and the key of
    the page's last row, `None` on the last page. A row stamped with `policy_key` already
    states the verdict a fresh mint stores, so it is not read. Nor are the rows no count of a
    stored frame can give a verdict for, which stay unstamped and so would be read again on
    every run: a derived version recorded as a collapse (`frame_summed`), and a row whose
    `warnings` have `reporters_summed`."""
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


def frame_reporters(
    location: StoredArtifactLocation,
    *,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    recorded_rows: int | None,
    transfer: Transfer,
) -> int | ReportersCombinedOutcome:
    """How many members of `overlapping` the `reporting_organisation` column of the stored frame
    at `location` names (`named_reporters`), or why it is not read, adding what it fetches and
    reads to `transfer`. The artefact store serves whole objects, so the frame's bytes are
    fetched whole and that column alone is decoded (`store_errors.stored_frame_distinct`). A
    frame1 document whose decode passes `budget` (`pricing.frame1_decode_bytes`), or a canonical
    frame whose recorded or Parquet row count passes the rows a decode within `budget` has
    (`job_decode_rows`), is `PAST_DECODE_BUDGET`, judged before any cell is decoded. A
    canonical frame whose record counts no rows is judged first by its recorded size, before
    its bytes are fetched: the store serves no part of an object, so its Parquet row count is
    read only from bytes already reserved, and an object larger than `budget` has more than the
    ledger whatever its rows."""
    max_rows = job_decode_rows(budget)
    if location.media_type == FRAME1_MEDIA_TYPE:
        if frame1_unconvertible(location, budget=budget):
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
    """The reporter warning a fresh mint of `candidate`'s frame stores under `overlapping`, a
    raw version's or a party-totals cut's: the count of the version's stored frame
    (`frame_reporters`), as the mint's tap counts it (`reporter_counts.FramedReporters`); or
    why it is not counted."""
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
    """Why the run does not count `candidate`, or `None` when it counts it. A derived version
    is counted only as a party-totals cut (`FrameMode.CUT`), which folds nothing and keeps
    every reporter cell. A version recorded with no `frame_summed` whose record indicates it is a
    collapse, or cannot say, is `DERIVED_LEFT`. The selection passes over every version
    recorded as a collapse and every row with `reporters_summed` (`reporter_candidates`)."""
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
    """Count the reporter warning a fresh mint of one candidate's frame stores (`_verdict`)
    and, unless `dry_run`, stamp the row with the key of `overlapping`
    (`reporter_counts.overlap_policy_key`), replacing the stored warning only when the verdict differs. It writes the replacement to the row's `warnings` column and to the `warnings` of
    its `immutable_body`. The write is limited to the warnings the row was read with, so a row
    any writer changed meanwhile stays (`CHANGED_UNDER_RUN`). A body with no `warnings` is
    left as it is. A row with no reporter warning whose output profile counts fewer than
    two reporters has no verdict, known with no read, and takes the stamp alone. A row the run
    does not count (`_skipped`) is left as it is, with no stamp."""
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
    """Give every raw dataset version row, and every party-totals cut, the reporter warning a
    fresh mint of its frame stores under `overlapping`, the served overlap policy
    (`dfo_data_tools.indexes.code_index.views.members.overlapping_reporters`), and that policy's stamp
    (`datasets.version_record.reporter_policy_key`), unless `dry_run`; emit the count of each
    `ReportersCombinedOutcome`, with the bytes of the stored frames the run fetches and the
    rows it reads of them, and return the number of versions that failed.

    Only rows whose stamp is missing or names another policy are read
    (`reporter_candidates`), `REPORTERS_COMBINED_PAGE` at a time in key order, so a run after
    the overlap policy changes reads exactly the rows counted under the old one, and a second
    run reads none. Update the warning only when the verdict differs, and stamp the row.
    A row with `reporters_combined`, or neither reporter warning and a stored
    output profile counting two or more reporters, is counted from its stored frame; a row
    with neither and a profile counting fewer has no verdict and takes the stamp with no
    read. A row with `reporters_summed` and a version recorded as a collapse are never
    selected, so a later run passes them with no read. A derived version recorded without
    `frame_summed` and not known to be a party-totals cut is left unstamped with one `INFO`
    `datasets_reporters_combined_backfill_skipped` line naming the reason: a collapse's stored
    frame cannot give its verdict, so a collapse whose stored warnings have no reporter verdict
    states none until it is minted again. A row
    whose frame no tier has or whose decode passes `budget`, the job's one-holder ledger, is
    left as it is with one `WARNING` `datasets_reporters_combined_backfill_left` line naming
    the outcome. A version that fails is logged with its traceback and left as it is."""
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
                # A version that fails is skipped and the run continues with the others.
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
    # The run reads one code index, the served graph release's.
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
