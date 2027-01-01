from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import pg8000.exceptions
import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import Frame
from google.api_core.exceptions import RetryError, ServerError, TooManyRequests
from google.auth.exceptions import TransportError
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.render.recorded_rendering import derived_version_sums, own_frame_mode
from dfo_apis.datasets.render.renditions import (
    stored_frame_location,
)
from dfo_apis.datasets.render.reshape import FrameMode
from dfo_apis.datasets.runtime.config import DatasetsConfigError, DatasetsSettings
from dfo_apis.datasets.serving.operations.store import Clock, utc_now
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable, read_stored_frame
from dfo_apis.datasets.versions.manifests.description_facts import (
    unrecorded_sets,
)
from dfo_apis.datasets.versions.manifests.description_record import (
    backfill_record,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    computed_inputs,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import mint_title
from dfo_apis.datasets.versions.storage.description_store import (
    fill_late_fields,
    insert_description,
    read_description,
    validated_record,
)
from dfo_apis.datasets.wire.records.lineage_continuations import (
    derived_continuations,
    lineage_inputs,
)
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.maintenance.warning_backfill import (
    Readers,
    emit_nothing_backfilled,
    run_backfill_warnings,
    select_rows,
)
from dfo_apis.stores.artifacts.errors import ArtifactInventoryError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.connection import default_is_broken
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
    select_servable_locations,
)
from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.description.records.facts import (
    SCHEMA_VERSION,
    DescriptionRecord,
    VariableFacts,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.materialise.frames.statistics import (
    SERIES_STATISTICS_SCHEMA,
    SeriesFigures,
    SeriesStatisticsSink,
)
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continued_series_of_trace,
)
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, failure_trace, key_digest
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, store_failure_is_permanent
from dfo_data_tools.release.serving.service import get_release_service

if TYPE_CHECKING:
    from dfo_apis.presentation.frames.deps import DescriptionReader
    from dfo_data_tools.assembler.core.ports import (
        FrameStore,
        ReleaseRegistry,
        RevisionStore,
        VocabularySource,
    )


# The datasets maintenance Job's timeout is 3600 seconds. A backfill starts no version after
# this long, leaving the rest of the hour to the version in hand.
BACKFILL_DESCRIPTIONS_BUDGET = timedelta(minutes=45)


def clears_on_retry(exc: BaseException) -> bool:
    """Whether a later run can get past `exc`. Only these can: the store unreachable (a broken
    connection, `default_is_broken`), its pool exhausted, a SQLSTATE `store_failure_is_permanent`
    treats as transient, the artefact inventory's lookup failing in the store
    (`ArtifactInventoryError`, which wraps only a store failure), and the artefact store's
    transport failing, timing out or answering 429 or 5xx. Anything else, such as an object
    whose bytes hash to a different digest, is permanent."""
    if default_is_broken(exc) or isinstance(exc, PoolTimeoutError | ArtifactInventoryError):
        return True
    if isinstance(exc, DatasetsStoreUnavailable):
        return not store_failure_is_permanent(exc.sqlstate)
    if isinstance(exc, pg8000.exceptions.DatabaseError):
        sqlstate = extract_sqlstate(exc)
        return sqlstate is not None and not store_failure_is_permanent(sqlstate)
    return isinstance(exc, ServerError | TooManyRequests | RetryError | TransportError)


# Description rows checked for validity per query of `_invalid_record_versions`.
_RECORD_SCAN_PAGE = 500


def unrecorded_versions(store: DatasetStore) -> list[tuple[str, str, datetime]]:
    """`(subject_id, content_version, recorded_at)` of every dataset or frame version row that
    has no description record, or one that fails validation, those that collapse no other
    version first, each group recorded last first."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version, "
            "v.recorded_at AS recorded_at, v.base_content_version AS base_content_version "
            "FROM datasets.version_record v "
            "WHERE v.subject_kind = 'spec' AND NOT EXISTS ("
            "SELECT 1 FROM datasets.description_record d "
            "WHERE d.subject_id = v.subject_id AND d.content_version = v.content_version)"
        )
    versions = [*rows, *_invalid_record_versions(store)]
    versions.sort(key=lambda row: (str(row["subject_id"]), str(row["content_version"])))
    versions.sort(key=lambda row: cast(datetime, row["recorded_at"]), reverse=True)
    versions.sort(key=lambda row: row["base_content_version"] is not None)
    return [
        (str(row["subject_id"]), str(row["content_version"]), cast(datetime, row["recorded_at"]))
        for row in versions
    ]


def _invalid_record_versions(store: DatasetStore) -> list[Mapping[str, object]]:
    """The version rows whose description record, of this image's schema version or an
    earlier one, fails validation, each logged by `validated_record`, read
    `_RECORD_SCAN_PAGE` records at a time. A record of a later schema version is a later
    image's, which this image leaves alone."""
    invalid: list[Mapping[str, object]] = []
    after = ("", "")
    while True:
        with store.transaction() as tx:
            page = tx.fetch_all(
                "SELECT d.subject_id AS subject_id, d.content_version AS content_version, "
                "d.schema_version AS schema_version, d.record AS record, "
                "v.recorded_at AS recorded_at, "
                "v.base_content_version AS base_content_version "
                "FROM datasets.description_record d JOIN datasets.version_record v "
                "ON v.subject_id = d.subject_id AND v.content_version = d.content_version "
                "WHERE (d.subject_id, d.content_version) > (%s, %s) "
                "AND d.schema_version <= %s "
                "ORDER BY d.subject_id, d.content_version LIMIT %s",
                (*after, SCHEMA_VERSION, _RECORD_SCAN_PAGE),
            )
        invalid.extend(
            row
            for row in page
            if validated_record(
                row["record"],
                schema_version=cast(int, row["schema_version"]),
                id=str(row["subject_id"]),
                content_version=str(row["content_version"]),
            )
            is None
        )
        if len(page) < _RECORD_SCAN_PAGE:
            return invalid
        after = (str(page[-1]["subject_id"]), str(page[-1]["content_version"]))


def held_bytes(
    artifact_store: ArtifactStore, location: StoredArtifactLocation | None
) -> bytes | None:
    """The bytes at `location`, or `None` when there is none or its object is gone. Any other
    artefact store failure raises, so a passing outage stays distinguishable from missing data."""
    if location is None:
        return None
    try:
        return artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        return None


def _statistics_figures(data: bytes, *, continuing: Sequence[ContinuedSeries]) -> SeriesFigures:
    sink = SeriesStatisticsSink(continuing=continuing)
    sink.write(pq.read_table(pa.BufferReader(data), schema=SERIES_STATISTICS_SCHEMA))
    return sink.finish().figures


def _inline_statistics_figures(
    store: DatasetStore,
    *,
    subject_id: str,
    content_version: str,
    continuing: Sequence[ContinuedSeries],
) -> SeriesFigures | None:
    """Counts from the per-group `statistics` list a body stored before the
    statistics artefact existed, or `None` when the body has no such list."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    body = None if row is None else row["immutable_body"]
    entries = body.get("statistics") if isinstance(body, Mapping) else None
    if not isinstance(entries, list):
        return None
    sink = SeriesStatisticsSink(continuing=continuing)
    sink.write(
        pa.Table.from_pylist(
            [_statistics_row(cast("Mapping[str, object]", entry)) for entry in entries],
            schema=SERIES_STATISTICS_SCHEMA,
        )
    )
    return sink.finish().figures


def _statistics_row(entry: Mapping[str, object]) -> dict[str, object]:
    """One inline statistics entry as a `series-statistics/1` row."""
    points = {
        name: cast("Mapping[str, object]", entry[name])
        for name in ("first", "latest", "minimum", "maximum")
    }
    change = cast("Mapping[str, object] | None", entry.get("change")) or {}
    return {
        "stat_var": entry["stat_var"],
        "entities": entry["entities"],
        "facet": json.dumps(entry["facet"], sort_keys=True, separators=(",", ":")),
        "observations": entry["observations"],
        **{f"{name}_value": point["value"] for name, point in points.items()},
        **{f"{name}_period": point["period"] for name, point in points.items()},
        "change_absolute": change.get("absolute"),
        "change_percent": change.get("percent"),
    }


def stored_frame(
    artifact_store: ArtifactStore, servable: Sequence[StoredArtifactLocation]
) -> Frame | None:
    """The version's stored frame, its canonical frame or its frame1 document, while a tier
    has it."""
    location = stored_frame_location(servable)
    data = held_bytes(artifact_store, location)
    if location is None or data is None:
        return None
    return read_stored_frame(data, media_type=location.media_type, digest=location.artifact_digest)


def run_backfill_continuations(*, store: DatasetStore, deadline: datetime, now: Clock) -> None:
    """Fill `continuations` on every published frame's version row with none, oldest
    first, starting none once `deadline` has passed, and emit the counts.

    Each version's continuations derive as its publish derives them
    (`lineage_continuations.derived_continuations`): from the versions its record's `retrieve`
    steps name, else from those its stored lineage lists. An older version is filled before the
    versions computed from it, which then take its entries as stored. The update has the row
    to `continuations IS NULL`, so a second run, or a row a publish filled meanwhile, changes
    nothing. A version that fails is logged with its traceback and tried again on the next run.
    """
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE input_content_versions IS NOT NULL AND continuations IS NULL "
            "ORDER BY recorded_at, subject_id, content_version"
        )
    filled = failed = remaining = 0
    for position, row in enumerate(rows):
        if now() >= deadline:
            remaining = len(rows) - position
            break
        subject_id, content_version = str(row["subject_id"]), str(row["content_version"])
        try:
            version = reader.read_version(subject_id, content_version)
            if version is None or not isinstance(version.facts, FrameLineage):
                continue
            with store.transaction() as tx:
                record = read_description(tx, id=subject_id, content_version=content_version)
            steps = None if record is None else record.steps
            entries = derived_continuations(
                lineage_inputs(
                    steps_inputs=None if steps is None else computed_inputs(steps),
                    lineage=version.facts,
                ),
                reader=reader,
            )
            with store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.version_record SET continuations = %s "
                    "WHERE subject_id = %s AND content_version = %s AND continuations IS NULL",
                    (json.dumps(entries), subject_id, content_version),
                )
        except Exception as exc:
            # One version that fails is skipped. The run continues with the others.
            failed += 1
            emit(
                "datasets_continuations_backfill_failed",
                severity="ERROR",
                subject_id=subject_id,
                content_version=content_version,
                error=failure_text(exc),
                traceback=failure_trace(exc),
            )
            continue
        filled += 1
    emit("datasets_continuations_backfilled", filled=filled, failed=failed, remaining=remaining)


def run_backfill_descriptions(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
    now: Clock = utc_now,
    budget: timedelta = BACKFILL_DESCRIPTIONS_BUDGET,
) -> int:
    """Write a backfilled description record for every version with none, starting none
    once `budget` has passed, emit the counts, and return the number of versions that failed
    transiently when it read none, else 0.

    A version fails transiently when a later run can get past its failure (`clears_on_retry`):
    the store or the artefact store unreachable, timing out or overloaded. Every other failure
    is permanent: building its record raises, or a stored row or object it reads is damaged.
    Each failure is logged with its traceback, and the
    version is skipped and tried again on the next run. Only a run that read no version and
    met a transient failure exits non-zero, so an outage fails it and versions that can never be
    described do not. A collapse whose base has no record, as when the base failed earlier in
    the run, is logged with both content versions and counted as a permanent failure, so a
    later run derives it from the base's record."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    deadline = now() + budget
    run_backfill_continuations(store=store, deadline=deadline, now=now)
    versions = unrecorded_versions(store)
    backfilled = failed = transient = read = remaining = 0
    for position, (subject_id, content_version, recorded_at) in enumerate(versions):
        if now() >= deadline:
            remaining = len(versions) - position
            break
        try:
            state = reader.read_version_state(subject_id, content_version)
            if state is None:
                read += 1
                continue
            base = _base_record(store, state.version)
            if state.version.base_content_version is not None and base is None:
                failed += 1
                emit(
                    "datasets_description_backfill_base_unrecorded",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    base_content_version=state.version.base_content_version,
                )
                continue
            backfilled_at = now()
            servable = select_servable_locations(state.locations, now=backfilled_at)
            statistics = frame = None
            if isinstance(state.version.facts, FrameLineage):
                frame = stored_frame(artifact_store, servable)
            else:
                data = held_bytes(
                    artifact_store,
                    next((loc for loc in servable if is_statistics_rendering(loc.rendering)), None),
                )
                continuing = continued_series_of_trace(state.version.facts.trace)
                statistics = (
                    _statistics_figures(data, continuing=continuing)
                    if data is not None
                    else _inline_statistics_figures(
                        store,
                        subject_id=subject_id,
                        content_version=content_version,
                        continuing=continuing,
                    )
                )
            record, unstated_warnings = backfill_record(
                state.version,
                statistics=statistics,
                frame=frame,
                code_index=code_index,
                recorded_at=recorded_at,
                backfilled_at=backfilled_at,
                base=base,
                summed=_version_sums(state),
            )
            with store.transaction() as tx:
                written = insert_description(tx, record, recorded_at=backfilled_at)
        except Exception as exc:
            # One version that fails is skipped. The run continues so every other version is
            # backfilled.
            failed += 1
            outage = clears_on_retry(exc)
            if outage:
                transient += 1
            emit(
                "datasets_description_backfill_failed",
                severity="ERROR",
                subject_id=subject_id,
                content_version=content_version,
                transient=outage,
                error=failure_text(exc),
                traceback=failure_trace(exc),
            )
            continue
        read += 1
        if not written:
            continue
        backfilled += 1
        for code in unstated_warnings:
            emit(
                "datasets_description_backfill_warning_unstated",
                severity="WARNING",
                subject_id=subject_id,
                content_version=content_version,
                warning_code=code,
            )
    emit(
        "datasets_descriptions_backfilled",
        backfilled=backfilled,
        failed=failed,
        transient=transient,
        remaining=remaining,
        code_index=code_index.stamp.content_hash,
    )
    return 0 if read else transient


def _version_sums(state: VersionState) -> bool:
    """Whether the version in `state` sums its definition's variables, as a backfilled
    record states it: a published frame always, a derived version as the frames that serve it
    read its frame (`recorded_rendering.own_frame_mode`), and one whose record cannot say
    as the files linked under it read (`recorded_rendering.derived_version_sums`)."""
    version = state.version
    if isinstance(version.facts, FrameLineage) or version.base_content_version is None:
        return True
    renderings = [location.rendering for location in state.locations]
    mode = own_frame_mode(version, renderings=renderings)
    if mode is not None:
        return mode is FrameMode.SUMMED
    return derived_version_sums(version.facts.trace, renderings)


def _base_record(store: DatasetStore, version: StoredVersion) -> DescriptionRecord | None:
    """The record of the version `version` collapses, `None` when it collapses none or its
    base has no record."""
    if version.base_content_version is None:
        return None
    with store.transaction() as tx:
        return read_description(
            tx, id=version.subject_id, content_version=version.base_content_version
        )


def backfill_descriptions() -> int:
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return run_over_artifacts(
            "backfill-descriptions", partial(run_backfill_descriptions, code_index=get_index())
        )


class WarningBackfillSettings(BaseSettings):
    """The graph token and SDMX timeout a mint reads with, under the API's own names.
    `DatasetsBuildSettings` holds both but also reads `DFO_PUBLIC_SITE_URL`, which the job does
    not set."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    graph_token: str = ""
    sdmx_timeout_seconds: int = Field(default=90, ge=1)


def backfill_warnings(dry_run: bool) -> int:
    """Run `warning_backfill.run_backfill_warnings` over the rows it rewrites, and with
    `dry_run` the rows in the new format. With none it opens no release and builds no client."""
    deadline = utc_now() + BACKFILL_DESCRIPTIONS_BUDGET
    try:
        backfill = WarningBackfillSettings()
    except ValidationError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-warnings",
            error=failure_text(exc),
        )
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        rows = select_rows(store, new_format=dry_run)
        if not rows:
            emit_nothing_backfilled(store, dry_run=dry_run)
            return 0
        try:
            settings = DatasetsSettings.from_env()
        except DatasetsConfigError as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-warnings",
                error=failure_text(exc),
            )
            return 1
        with ExitStack() as stack:
            stack.enter_context(bound_served_release(get_release_service()))
            stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
            graph = build_graph_client(
                base_url=settings.graph_base_url,
                token=backfill.graph_token,
                un_base_url=settings.un_graph_base_url,
                un_availability=SdmxClient(
                    base_url=settings.un_graph_base_url, timeout=backfill.sdmx_timeout_seconds
                ),
                **settings.graph_cache_options(),
            )
            stack.callback(graph.close)
            sdmx = SdmxClient(
                base_url=settings.sdmx_base_url,
                token=backfill.graph_token,
                timeout=backfill.sdmx_timeout_seconds,
            )
            stack.callback(sdmx.close)
            unfinished = run_backfill_warnings(
                rows,
                store=store,
                readers=Readers(
                    graph=graph,
                    availability=sdmx,
                    code_index=get_index(),
                    coverage=get_coverage_service().snapshot().index,
                ),
                dry_run=dry_run,
                deadline=deadline,
                now=utc_now,
                clears_on_retry=clears_on_retry,
            )
    finally:
        close_shared_pool()
    return 1 if unfinished else 0


def run_backfill_within_sets(
    *, store: DatasetStore, code_index: CodeIndex, apply: bool = False, now: Clock = utc_now
) -> int:
    """Fill `within_set` on every stored `spec_` record whose definition binds a set its
    dimension does not include, emit one line per record with its title before and after, and
    the counts, and return how many records failed.

    A record is selected when a slot of its version's stored definition is bound to a set of
    two or more codes, the record has that slot's dimension, and the dimension has neither
    `within` nor `within_set` (`description_record.unrecorded_sets`), which marks a record written before
    sets were recorded. The set is read from the definition as a mint reads it, and each title
    is the one a mint composes (`version_descriptions.mint_title`), over today's code index and
    the labels the record has. Without `apply` the run writes nothing. With it each record
    is filled through `description_store.fill_late_fields`, with basis `backfill`, and a
    record with a title composed at mint (`evidence.title`) takes the new one with it. A
    filled record has its set, so a second run selects nothing. A record of a later schema
    version, or one failing validation, is left to `backfill-descriptions`.

    A summed collapse made before sets were recorded summed the set's dimension away, which
    no fill restores. Each is logged as `datasets_within_set_backfill_dropped` and counted.
    """
    selected = filled = dropped = failed = 0
    after = ("", "")
    while True:
        with store.transaction() as tx:
            page = tx.fetch_all(
                "SELECT d.subject_id AS subject_id, d.content_version AS content_version, "
                "d.schema_version AS schema_version, d.record AS record, "
                "v.definition AS definition "
                "FROM datasets.description_record d JOIN datasets.version_record v "
                "ON v.subject_id = d.subject_id AND v.content_version = d.content_version "
                "WHERE v.subject_kind = 'spec' AND v.definition IS NOT NULL "
                "AND (d.subject_id, d.content_version) > (%s, %s) "
                "AND d.schema_version <= %s "
                "ORDER BY d.subject_id, d.content_version LIMIT %s",
                (*after, SCHEMA_VERSION, _RECORD_SCAN_PAGE),
            )
        for row in page:
            subject_id, content_version = str(row["subject_id"]), str(row["content_version"])
            try:
                record = validated_record(
                    row["record"],
                    schema_version=cast(int, row["schema_version"]),
                    id=subject_id,
                    content_version=content_version,
                )
                if record is None:
                    continue
                found = unrecorded_sets(
                    record,
                    definition=cast("Mapping[str, object]", row["definition"]),
                    code_index=code_index,
                )
                if found.dropped:
                    dropped += 1
                    emit(
                        "datasets_within_set_backfill_dropped",
                        severity="WARNING",
                        subject_id=subject_id,
                        content_version=content_version,
                        properties=found.dropped,
                    )
                if not found.fills:
                    continue
                selected += 1
                old_title = _mint_title(record, code_index)
                new_title = _mint_title(_with_sets(record, found.fills), code_index)
                if apply:
                    with store.transaction() as tx:
                        written = fill_late_fields(
                            tx,
                            id=subject_id,
                            content_version=content_version,
                            values={
                                f"variables.dimensions.{position}.within_set": [*refs]
                                for position, refs in found.fills.items()
                            },
                            arrived=now(),
                            basis="backfill",
                            derived=(
                                {"evidence.title": new_title}
                                if record.evidence.title is not None and new_title is not None
                                else None
                            ),
                        )
                    if not written:
                        # A concurrent filler won. Its run reports the record.
                        continue
                    filled += 1
            except Exception as exc:
                # One record that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_within_set_backfill_failed",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    error=failure_text(exc),
                    traceback=failure_trace(exc),
                )
                continue
            emit(
                "datasets_within_set_backfill_filled"
                if apply
                else "datasets_within_set_backfill_planned",
                subject_id=subject_id,
                content_version=content_version,
                old_title=old_title,
                new_title=new_title,
            )
        if len(page) < _RECORD_SCAN_PAGE:
            break
        after = (str(page[-1]["subject_id"]), str(page[-1]["content_version"]))
    emit(
        "datasets_within_sets_backfilled",
        severity="ERROR" if failed else "INFO",
        applied=apply,
        selected=selected,
        filled=filled,
        dropped=dropped,
        failed=failed,
        code_index=code_index.stamp.content_hash,
    )
    return failed


def _with_sets(record: DescriptionRecord, fills: Mapping[int, list[str]]) -> DescriptionRecord:
    """`record` with each dimension at a position in `fills` narrowed to its set."""
    variables = cast("VariableFacts", record.variables)
    dimensions = [
        dimension.model_copy(update={"within_set": fills[position]})
        if position in fills
        else dimension
        for position, dimension in enumerate(variables.dimensions or ())
    ]
    return record.model_copy(
        update={"variables": variables.model_copy(update={"dimensions": dimensions})}
    )


def _mint_title(record: DescriptionRecord, code_index: CodeIndex) -> str | None:
    """The title a mint composes for `record`, using labels from the record and `dfo_data_tools.indexes.code_index`."""
    untitled = record.model_copy(
        update={"evidence": record.evidence.model_copy(update={"title": None})}
    )
    labels = {label.ref: label.label for label in record.evidence.labels or ()}
    return mint_title(untitled, labels=labels, code_index=code_index)


def backfill_within_sets(apply: bool) -> int:
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        store = LiveDatasetStore(connections=shared_pool())
        try:
            failed = run_backfill_within_sets(store=store, code_index=get_index(), apply=apply)
        finally:
            close_shared_pool()
    return 1 if failed else 0


_WITHIN_SET_FIELD = re.compile(r"variables\.dimensions\.\d+\.within_set")
"""The late field `run_backfill_within_sets` fills."""


def _sets_filled(records: Iterable[DescriptionRecord]) -> bool:
    """Whether `run_backfill_within_sets` filled a set in any of `records`."""
    return any(
        late.basis == "backfill" and _WITHIN_SET_FIELD.fullmatch(late.field)
        for record in records
        for late in record.late_fields
    )


def run_remint_card_descriptions(
    *,
    presentation: DatasetStore,
    revision_store: RevisionStore,
    frame_store: FrameStore,
    release_registry: ReleaseRegistry,
    vocabulary_source: VocabularySource,
    descriptions: DescriptionReader,
    apply: bool = False,
    every: bool = False,
) -> int:
    """Revise each card whose head revision includes a description and is composed from a record
    `run_backfill_within_sets` filled a set in, or with `every` each card whose head includes a
    description, emit one line per card and the counts, and return how many cards failed.

    Without `every`, a card is selected when its head revision includes a description and the record of the
    version its frame names, or of an input that record names
    (`dfo_apis.presentation.frames.frame_store.input_versions`), has a `within_set` late field with
    basis `backfill`. These are the records the frame store composes its description from. Selection
    reads no time, since a Presentation instance that cached a record before the fill keeps
    composing from it until it restarts, so a card written after the fill can still include the
    old words. Each is revised through `dfo_data_tools.assembler.pipeline.write.remint_component`, an owner's revise
    with an empty patch. Without `apply` the revision is minted and not appended. A card whose
    revision is unchanged in everything a reader sees is a no-op, logged as
    `presentation_card_remint_unchanged`, so a card already worded from today's records,
    including one this task revised, stays selected and writes nothing. `every` selects each
    described head without reading a record, for a run after the composer's words change
    (`dfo_data_tools.description.words.vocabulary.COMPOSER_VERSION`), and relies on that no-op for the cards the
    change leaves as they were. A card whose mapped v2 component is withdrawn takes no revision, so
    it is logged as `presentation_card_remint_skipped` and counted as skipped, which is not a
    failure. Heads are read a page at a time (`described_heads`).
    """
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.frames.frame_store import input_versions
    from dfo_apis.presentation.store.revisions import described_heads
    from dfo_data_tools.assembler.core.ports import DraftNotFound, EditConflict, FrameUnavailable
    from dfo_data_tools.assembler.pipeline.write import changed_members, remint_component

    filled: dict[tuple[str, str], bool] = {}

    def frame_filled(spec_id: str, content_version: str) -> bool:
        key = (spec_id, content_version)
        if key not in filled:
            record = descriptions.read_description(id=spec_id, content_version=content_version)
            records = [] if record is None else [record]
            if record is not None and (versions := input_versions(record)):
                records += descriptions.read_descriptions(versions=versions).values()
            filled[key] = _sets_filled(records)
        return filled[key]

    selected = revised = unchanged = skipped = failed = 0
    for head in described_heads(presentation):
        try:
            if not every and not frame_filled(head.spec_id, head.content_version):
                continue
            selected += 1
            old = revision_store.read_revision(
                component_id=head.component_id, revision=head.revision
            )
            reply = remint_component(
                component_id=head.component_id,
                frame_store=frame_store,
                revision_store=revision_store,
                release_registry=release_registry,
                vocabulary_source=vocabulary_source,
                apply=apply,
            )
        except EditConflict:
            # The components door answers this error's message, which names the card by its id.
            failed += 1
            emit(
                "presentation_card_remint_failed",
                severity="ERROR",
                component_digest=key_digest("component", head.component_id),
                revision=head.revision,
                error="EditConflict",
            )
            continue
        except Exception as exc:
            # The head was read from the store, so the card exists, and its component or the
            # version it draws is withdrawn.
            if isinstance(exc, DraftNotFound) or (
                isinstance(exc, FrameUnavailable) and exc.reason == "revoked"
            ):
                skipped += 1
                emit(
                    "presentation_card_remint_skipped",
                    component_digest=key_digest("component", head.component_id),
                    revision=head.revision,
                    reason="withdrawn",
                )
                continue
            # One card that fails is skipped and the run continues with the others.
            failed += 1
            emit(
                "presentation_card_remint_failed",
                severity="ERROR",
                component_digest=key_digest("component", head.component_id),
                revision=head.revision,
                error=failure_text(exc),
                traceback=failure_trace(exc),
            )
            continue
        if reply.revision == head.revision:
            unchanged += 1
            emit(
                "presentation_card_remint_unchanged",
                component_digest=key_digest("component", head.component_id),
                revision=head.revision,
            )
            continue
        revised += 1
        old_payload = old.resolved_payload if old is not None else {}
        old_words = _card_words(old_payload)
        new_words = _card_words(reply.resolved_payload)
        emit(
            "presentation_card_reminted" if apply else "presentation_card_remint_planned",
            component_digest=key_digest("component", head.component_id),
            revision=head.revision,
            new_revision=reply.revision,
            changed=list(changed_members(reply.resolved_payload, old_payload)),
            **{f"old_{name}": word for name, word in old_words.items()},
            **{f"new_{name}": word for name, word in new_words.items()},
        )
    emit(
        "presentation_card_descriptions_reminted",
        severity="ERROR" if failed else "INFO",
        applied=apply,
        selected=selected,
        revised=revised,
        unchanged=unchanged,
        skipped=skipped,
        failed=failed,
    )
    return failed


def _card_words(payload: Mapping[str, object]) -> dict[str, str | None]:
    """The `title`, `cite.text` and `about.measure.label` of the description `payload`
    includes."""
    description = cast("Mapping[str, Any]", payload.get("description") or {})
    measure = (description.get("about") or {}).get("measure") or {}
    return {
        "title": description.get("title"),
        "cite": (description.get("cite") or {}).get("text"),
        "measure": measure.get("label"),
    }


def remint_card_descriptions(apply: bool, every: bool) -> int:
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
    from dfo_apis.presentation.config import PresentationSettings
    from dfo_apis.presentation.reads.live import build_live_frame_store
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry

    # Each card's frame loads as the Presentation service loads it, under one catalogue
    # snapshot and the served graph release.
    with (
        bound_catalogue(get_catalogue_service().snapshot()),
        bound_served_release(get_release_service()),
    ):
        # The datasets pool is borrowed twice, once by the frame store and once for the
        # description reads, so each borrow has its `close_shared_pool()` below.
        live = build_live_frame_store(settings=PresentationSettings.from_env(), allowances=None)
        try:
            datasets = LiveDatasetStore(connections=shared_pool())
            presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
            try:
                failed = run_remint_card_descriptions(
                    presentation=presentation,
                    revision_store=LivePresentationStore(
                        store=presentation, check=refusing_withdrawn(datasets)
                    ),
                    frame_store=live.frame_store,
                    release_registry=BakedReleaseRegistry(),
                    vocabulary_source=LiveVocabularySource(),
                    descriptions=LiveDescriptionStore(store=datasets),
                    apply=apply,
                    every=every,
                )
            finally:
                presentation_provider.close_shared_pool()
                close_shared_pool()
        finally:
            live.graph.close()
            close_shared_pool()
    return 1 if failed else 0
