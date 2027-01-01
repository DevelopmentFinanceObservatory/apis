from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from enum import StrEnum
from functools import cache, partial
from typing import TYPE_CHECKING, Any, cast

from dfo_frame_grammar import Frame, frame_sha256

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis.roots.version_facts import frame_stat_vars, stat_vars_frame
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import (
    CANONICAL_FRAME_RENDERING,
    is_canonical_frame_rendering,
)
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    DatasetsConfigError,
    Frame1DecodeSettings,
    refuse_ledger_past_memory,
    stored_render_rows_fitting,
)
from dfo_apis.datasets.serving.operations.store import Clock, utc_now
from dfo_apis.datasets.store_errors import (
    DatasetsStoreUnavailable,
    StoredFrameUnreadable,
    read_stored_frame,
    stored_frame_row_count,
)
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
    rendering_key,
)
from dfo_apis.datasets.wire.records.versions import ArtifactRecord
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.stores.artifacts.errors import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactStoreError,
)
from dfo_apis.stores.artifacts.store import ArtifactStore, RenewingArtifactStore, Tier
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    WORKING_TIER_RETENTION,
    LiveSnapshotReader,
    StoredArtifactLocation,
    working_tier_expired,
)
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

if TYPE_CHECKING:
    from dfo_apis.presentation.frames.admission import RowsPastBound


def _frame1_only_versions(store: DatasetStore) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of every version linking a frame1 document and no
    canonical frame with a pinned location, in order. A pinned canonical frame outlives every
    copy, so these are the versions `_exposed_frame1` reads the locations of."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT DISTINCT va.subject_id AS subject_id, va.content_version AS content_version "
            "FROM datasets.version_artifact va "
            "WHERE va.media_type = %s AND NOT EXISTS ("
            "SELECT 1 FROM datasets.version_artifact frame "
            "JOIN datasets.artifact_location pinned "
            "ON pinned.artifact_digest = frame.artifact_digest AND pinned.tier = 'pinned' "
            "WHERE frame.subject_id = va.subject_id "
            "AND frame.content_version = va.content_version "
            "AND frame.rendering_key = %s) "
            "ORDER BY va.subject_id, va.content_version",
            (FRAME1_MEDIA_TYPE, rendering_key(CANONICAL_FRAME_RENDERING)),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


class Frame1Exposure(StrEnum):
    """Which copy of a version's frame1 document could serve once no canonical copy does
    (`_exposed_frame1`), the most durable first."""

    pinned = "pinned"
    """A pinned copy, which serves for good."""
    working = "working"
    """A working copy within retention."""
    aged = "aged"
    """A working copy past retention whose object is still in the bucket, which a read renews
    (`doors.files._renew`) and then serves for another retention period."""


def _outlives(canonical: StoredArtifactLocation, frame1: StoredArtifactLocation) -> bool:
    """Whether the canonical copy `canonical` stays servable at least as long as the frame1 copy
    `frame1`. A pinned copy serves for good. A working copy serves until its retention ends, so
    it outlives only a working frame1 copy stored no later than it."""
    if canonical.tier == Tier.pinned:
        return True
    return frame1.tier == Tier.working and canonical.stored_at >= frame1.stored_at


def _exposed_frame1(
    locations: Sequence[StoredArtifactLocation],
    *,
    now: datetime,
    working_objects: Callable[[], frozenset[str]],
) -> tuple[Frame1Exposure, StoredArtifactLocation] | None:
    """The most durable frame1 copy among a version's `locations` that no canonical copy
    outlives (`_outlives`), and its `Frame1Exposure`, or `None` when every frame1 copy that
    could serve has such a canonical copy. A read prefers a canonical frame to a frame1
    document only while both serve, so an exposed copy serves a frame1 document, and meets the
    decode cap, once the canonical copies beside it expire. A working copy past retention counts
    only while `working_objects`, the working bucket's object names, has its object."""
    canonical = [
        location for location in locations if is_canonical_frame_rendering(location.rendering)
    ]
    exposed = [
        location
        for location in locations
        if location.media_type == FRAME1_MEDIA_TYPE
        and not any(_outlives(copy, location) for copy in canonical)
    ]
    pinned = next((location for location in exposed if location.tier == Tier.pinned), None)
    if pinned is not None:
        return Frame1Exposure.pinned, pinned
    working = [location for location in exposed if location.tier == Tier.working]
    live = next(
        (location for location in working if not working_tier_expired(location.stored_at, now=now)),
        None,
    )
    if live is not None:
        return Frame1Exposure.working, live
    aged = next(
        (
            location
            for location in working
            if _could_serve(location, now=now, working_objects=working_objects)
        ),
        None,
    )
    return None if aged is None else (Frame1Exposure.aged, aged)


def _could_serve(
    location: StoredArtifactLocation,
    *,
    now: datetime,
    working_objects: Callable[[], frozenset[str]],
) -> bool:
    """Whether a read could still serve the copy at `location`: a pinned copy, a working copy
    within retention, or one past it whose object `working_objects`, the working bucket's
    object names, is still valid. A read renews it (`doors.files._renew`)."""
    if location.tier == Tier.pinned or not working_tier_expired(location.stored_at, now=now):
        return True
    return location.object_name in working_objects()


def _bucket_listings(artifact_store: ArtifactStore) -> Callable[[Tier], frozenset[str]]:
    """Each tier's object names (`ArtifactStore.list`), listed once, on first ask."""
    listed = {tier: cache(partial(artifact_store.list, tier=tier)) for tier in Tier}
    return lambda tier: listed[tier]()


def _frame1_exposures(
    store: DatasetStore, *, now: datetime, objects: Callable[[Tier], frozenset[str]]
) -> Iterator[tuple[str, str, Frame1Exposure, StoredArtifactLocation]]:
    """`(subject_id, content_version, exposure, location)` of every version with a frame1 copy
    no canonical copy outlives (`_exposed_frame1`), in order. The working bucket's listing
    (`objects`) is read only when a version's sole exposed copies are past retention. A version
    a run has converted is left out, so a rerun selects nothing for it."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    working_objects = partial(objects, Tier.working)
    for subject_id, content_version in _frame1_only_versions(store):
        exposed = _exposed_frame1(
            reader.read_artifact_locations(subject_id, content_version),
            now=now,
            working_objects=working_objects,
        )
        if exposed is not None:
            yield subject_id, content_version, *exposed


def _hashless_versions(store: DatasetStore) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of every version recording no `frame_sha256` that links
    a canonical frame, in order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version "
            "FROM datasets.version_record v "
            "WHERE v.frame_sha256 IS NULL AND EXISTS ("
            "SELECT 1 FROM datasets.version_artifact frame "
            "WHERE frame.subject_id = v.subject_id "
            "AND frame.content_version = v.content_version "
            "AND frame.rendering_key = %s) "
            "ORDER BY v.subject_id, v.content_version",
            (rendering_key(CANONICAL_FRAME_RENDERING),),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _hashless_frames(
    store: DatasetStore,
    *,
    now: datetime,
    objects: Callable[[Tier], frozenset[str]],
    leaving: frozenset[tuple[str, str]] = frozenset(),
) -> Iterator[tuple[str, str, list[StoredArtifactLocation]]]:
    """`(subject_id, content_version, copies)` of every version recording no `frame_sha256`
    with a canonical copy a read could still serve (`_could_serve`), in order, but those in
    `leaving`. `copies` are those canonical copies, pinned first, then the newest working copy
    first. A version whose canonical copies are all gone has no frame a read decodes, so it
    is left out. The working bucket's listing (`objects`) is read only when a version's copies
    are all past retention."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    working_objects = partial(objects, Tier.working)
    for subject_id, content_version in _hashless_versions(store):
        if (subject_id, content_version) in leaving:
            continue
        canonical = sorted(
            (
                location
                for location in reader.read_artifact_locations(subject_id, content_version)
                if is_canonical_frame_rendering(location.rendering)
            ),
            key=lambda location: (location.tier != Tier.pinned, -location.stored_at.timestamp()),
        )
        live = [
            location
            for location in canonical
            if location.tier == Tier.pinned or not working_tier_expired(location.stored_at, now=now)
        ]
        copies = live or [
            location
            for location in canonical
            if _could_serve(location, now=now, working_objects=working_objects)
        ]
        if copies:
            yield subject_id, content_version, copies


def _stat_vars_unrecorded(
    store: DatasetStore, *, now: datetime
) -> Iterator[tuple[str, str, StoredArtifactLocation, int | None]]:
    """`(subject_id, content_version, location, rows)` of every version whose analysis read
    would count its statistical variables from its stored frame, in order: one whose trace counts no
    observations, that records no statistical variables (`datasets.version_stat_vars`), and whose stored
    frame a read could serve, at `location` (`analysis_roots.stat_vars_frame`). `rows` are the
    rows the version records, or `None` if unknown. Read one version's trace at a time,
    with at most one active reservation."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version "
            "FROM datasets.version_record v "
            "WHERE v.trace IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM datasets.version_stat_vars s "
            "WHERE s.subject_id = v.subject_id AND s.content_version = v.content_version) "
            "ORDER BY v.subject_id, v.content_version"
        )
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    for row in rows:
        subject_id, content_version = str(row["subject_id"]), str(row["content_version"])
        with store.transaction() as tx:
            facts = tx.fetch_one(
                "SELECT trace, coverage FROM datasets.version_record "
                "WHERE subject_id = %s AND content_version = %s",
                (subject_id, content_version),
            )
        if facts is None:
            continue
        location = stat_vars_frame(
            cast("Mapping[str, Any]", facts["trace"]),
            reader.read_artifact_locations(subject_id, content_version),
            now=now,
        )
        if location is not None:
            rows = cast("Mapping[str, object]", facts["coverage"] or {}).get("rows")
            yield (
                subject_id,
                content_version,
                location,
                rows if isinstance(rows, int) else None,
            )


def _canonical_frame_sha256(
    copies: Sequence[StoredArtifactLocation], *, artifact_store: ArtifactStore, max_rows: int
) -> str:
    """The frame hash (`dfo_frame_grammar.frame_sha256`, as a publish computes it) of the
    canonical frame the first of `copies` whose object reads has. The frame's rows are read
    from its Parquet footer first, and a frame past `max_rows`, the most rows a decode within
    the job's budget has (`job_decode_rows`), is refused before any cell is decoded.

    Raises:
        ArtifactNotFoundError, ArtifactIntegrityError: No copy's object reads, as the last
            copy's read raised.
        OverCeilingError: `rows`, past `max_rows`.
        StoredFrameUnreadable: The bytes do not decode as a canonical frame.
    """
    unread: ArtifactStoreError | None = None
    for copy in copies:
        try:
            data = artifact_store.get(artifact_digest=copy.artifact_digest, tier=Tier(copy.tier))
        except (ArtifactNotFoundError, ArtifactIntegrityError) as exc:
            unread = exc
            continue
        rows = stored_frame_row_count(data, media_type=copy.media_type, digest=copy.artifact_digest)
        if rows is not None and rows > max_rows:
            raise OverCeilingError(
                f"canonical frame {copy.artifact_digest} holds {rows} rows, past the "
                f"{max_rows} a decode within the job's budget holds",
                ceiling_kind="rows",
                count=rows,
                cap=max_rows,
            )
        frame = read_stored_frame(data, media_type=copy.media_type, digest=copy.artifact_digest)
        del data
        return frame_sha256(frame)
    assert unread is not None, "no canonical copy to read"
    raise unread


def job_decode_rows(budget: int) -> int:
    """The most rows of a canonical frame whose decode fits `budget`, the job's one-holder
    ledger (`job_budget_bytes`), as a render that folds none has them
    (`config.stored_render_rows_fitting`)."""
    return stored_render_rows_fitting(budget, folds=False, fold_max_rows=0)


def job_budget_bytes() -> int:
    """The budget of the one-holder ledger a maintenance job sizes from its memory, as
    `render-ahead` and the operations worker build it
    (`config.DatasetsBuildSettings.single_holder_bytes`): the most one serial holder can reserve
    within the job's instance, well past the flat charge a serving read decodes within.

    Raises:
        DatasetsConfigError: A Datasets setting does not load, or `worker_groupby_fold_max_rows`
            is set below `async_max_rows` (`DatasetsBuildSettings.one_holder_fold_max_rows`).
        ValueError: `DFO_PUBLIC_SITE_URL`, which the settings read, does not load.
    """
    return DatasetsBuildSettings.from_env().single_holder_bytes


def check_one_holder(build: DatasetsBuildSettings, *, task: str) -> None:
    """Refuse `task`'s start where its one-holder ledger refuses: a worker fold ceiling below
    `async_max_rows` (`DatasetsBuildSettings.one_holder_fold_max_rows`), or a ledger that,
    beside the idle process, passes the container's memory limit
    (`config.refuse_ledger_past_memory`). A limit that is unknown logs one
    `datasets_memory_limit_unknown` line.

    Raises:
        DatasetsConfigError: Either refuses."""
    if refuse_ledger_past_memory(build) is None:
        emit(
            "datasets_memory_limit_unknown",
            severity="WARNING",
            task=task,
            ledger_bytes=build.single_holder_bytes,
            idle_bytes=build.process_idle_bytes,
        )


def configured_job_budget(task: str) -> int | None:
    """`job_budget_bytes`, checked for `task`'s start (`check_one_holder`), or `None` with one
    `ERROR` `datasets_maintenance_failed` line naming `task` when a setting it reads does not
    load or the check refuses."""
    try:
        build = DatasetsBuildSettings.from_env()
        check_one_holder(build, task=task)
    except (DatasetsConfigError, ValueError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=failure_text(exc))
        return None
    return build.single_holder_bytes


def frame1_unconvertible(location: StoredArtifactLocation, *, budget: int) -> bool:
    """Whether the decode of the frame1 document at `location` (`pricing.frame1_decode_bytes`)
    passes `budget`, the job's one-holder ledger (`job_budget_bytes`), so no run converts it
    and no serving read, whose decode bound is smaller, reads it."""
    return pricing.frame1_decode_bytes(location) > budget


def _emit_unconvertible(
    subject_id: str,
    content_version: str,
    exposure: Frame1Exposure,
    location: StoredArtifactLocation,
    *,
    budget: int,
) -> None:
    """Emit one `ERROR` `datasets_frame1_backfill_unconvertible` line naming a version whose
    frame1 document no run decodes within `budget`. No read can serve that version once the
    decode cap applies, so it blocks the deploy until it is repaired by hand."""
    emit(
        "datasets_frame1_backfill_unconvertible",
        severity="ERROR",
        subject_id=subject_id,
        content_version=content_version,
        exposure=exposure.value,
        artifact_digest=location.artifact_digest,
        size_bytes=location.size_bytes,
        decode_bytes=pricing.frame1_decode_bytes(location),
        budget_bytes=budget,
    )


def card_load_frame1_max_bytes() -> int:
    """The frame1 decode cap Presentation's card load reads a frame1 document within
    (`dfo_apis.presentation.config.PresentationSettings`), read from the environment."""
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes


def _unpresentable(
    location: StoredArtifactLocation, *, rows: int | None, frame1_max_bytes: int
) -> RowsPastBound | None:
    """Why Presentation's card load would refuse a canonical copy of `rows` rows of the frame1
    document at `location` while it reads the document itself, or `None` when it would not: the
    load prefers a canonical copy, so linking that copy would turn a card that loads into one
    that does not (`dfo_apis.presentation.frames.admission.frame_refusal`). A document the load refuses
    on its `frame1_max_bytes` gains nothing from staying unconverted, and `None` rows judge
    nothing."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.frames.admission import RowsPastBound, frame_refusal

    if rows is None:
        return None
    if (
        frame_refusal(
            location.media_type, size_bytes=location.size_bytes, frame1_max_bytes=frame1_max_bytes
        )
        is not None
    ):
        return None
    refusal = frame_refusal(CANONICAL_FRAME_MEDIA_TYPE, rows=rows)
    return refusal if isinstance(refusal, RowsPastBound) else None


def _exposure_unpresentable(
    reader: LiveSnapshotReader,
    location: StoredArtifactLocation,
    *,
    subject_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
    frame1_max_bytes: int,
) -> RowsPastBound | None:
    """`_unpresentable` of the version's exposed frame1 copy at `location`, at the rows its
    record states, or, for a version stating none such as a published frame, the rows of the
    document itself, read and decoded. A document that does not read is left to the run, which
    fails on it."""
    rows = recorded_rows(reader, subject_id, content_version)
    if rows is None:
        try:
            rows = read_stored_frame(
                artifact_store.get(
                    artifact_digest=location.artifact_digest, tier=Tier(location.tier)
                ),
                media_type=FRAME1_MEDIA_TYPE,
                digest=location.artifact_digest,
            ).table.num_rows
        except (ArtifactStoreError, StoredFrameUnreadable):
            return None
    return _unpresentable(location, rows=rows, frame1_max_bytes=frame1_max_bytes)


def _warn_unpresentable(
    subject_id: str,
    content_version: str,
    exposure: Frame1Exposure,
    location: StoredArtifactLocation,
    refusal: RowsPastBound,
) -> None:
    """Emit one `WARNING` `datasets_frame1_backfill_unpresentable` line naming a version left
    unconverted because Presentation's card load would refuse its canonical copy
    (`_unpresentable`). Its frame1 copy keeps serving."""
    emit(
        "datasets_frame1_backfill_unpresentable",
        severity="WARNING",
        subject_id=subject_id,
        content_version=content_version,
        exposure=exposure.value,
        artifact_digest=location.artifact_digest,
        rows=refusal.rows,
        max_rows=refusal.max_rows,
    )


def _nearest_rank(sizes: Sequence[int], percent: int) -> int:
    """The nearest-rank `percent` percentile of the sorted, non-empty `sizes`."""
    return sizes[-(-len(sizes) * percent // 100) - 1]


def _exposure_counts(exposures: Iterable[Frame1Exposure]) -> dict[str, int]:
    """How many of `exposures` each `Frame1Exposure` is, zeros included."""
    tally = Counter(exposures)
    return {exposure.value: tally[exposure] for exposure in Frame1Exposure}


def _emit_frame1_plan(
    planned: list[tuple[Frame1Exposure, int]],
    *,
    unconvertible: int,
    unpresentable: int,
    hashless: int,
    unhashable: int,
    stat_vars_unrecorded: int,
    stat_vars_unreadable: int,
) -> None:
    """Emit the count, the count per `Frame1Exposure` and the size distribution of the frame1
    copies a run would convert, `planned` with each one's exposure and recorded size, the
    count of `unconvertible` and `unpresentable` versions it would leave unconverted, of `hashless` versions it would hash and not convert and of `unhashable` ones it would
    leave unread, and the count of versions whose statistical variables it would read and record
    (`stat_vars_unrecorded`) and would leave unread (`stat_vars_unreadable`)."""
    sizes = sorted(size for _, size in planned)
    emit(
        "datasets_frame1_backfill_planned",
        versions=len(sizes),
        **_exposure_counts(exposure for exposure, _ in planned),
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashless=hashless,
        unhashable=unhashable,
        stat_vars_unrecorded=stat_vars_unrecorded,
        stat_vars_unreadable=stat_vars_unreadable,
        total_bytes=sum(sizes),
        p50_bytes=_nearest_rank(sizes, 50) if sizes else None,
        p90_bytes=_nearest_rank(sizes, 90) if sizes else None,
        max_bytes=sizes[-1] if sizes else None,
    )


class Unreadable(StrEnum):
    """Why a backfill cannot compute a missing frame hash (`_unhashable`) or record
    missing statistical variables (`_stat_vars_unreadable`)."""

    object_missing = "object_missing"
    """No stored copy a read could serve has its object in its bucket."""
    past_decode_bound = "past_decode_bound"
    """The version records more rows than a decode within the job's budget holds."""


def _unhashable(
    copies: Sequence[StoredArtifactLocation],
    *,
    rows: int | None,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> Unreadable | None:
    """Why a run cannot hash the version whose canonical `copies` `_hashless_frames` lists,
    from records and bucket listings alone, or `None` when it can: no copy has its object in
    its tier's listing (`objects`), or the `rows` the version records pass `max_rows`, which
    `_canonical_frame_sha256` refuses before it decodes. A version recording no rows is left
    to the run."""
    if not any(copy.object_name in objects(Tier(copy.tier)) for copy in copies):
        return Unreadable.object_missing
    if rows is not None and rows > max_rows:
        return Unreadable.past_decode_bound
    return None


def recorded_rows(reader: LiveSnapshotReader, subject_id: str, content_version: str) -> int | None:
    """The rows the version's record states its frame has, `None` when it states none."""
    version = reader.read_version(subject_id, content_version)
    if version is None or not isinstance(version.facts, ManifestFacts):
        return None
    rows = version.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None


def _warn_unreadable(
    event: str,
    *,
    subject_id: str,
    content_version: str,
    artifact_digest: str,
    reason: Unreadable,
    rows: int | None,
    max_rows: int,
) -> None:
    """Emit one `WARNING` `event` line naming a version no run can hash or record statistical variables
    for, and why (`Unreadable`)."""
    emit(
        event,
        severity="WARNING",
        subject_id=subject_id,
        content_version=content_version,
        artifact_digest=artifact_digest,
        reason=reason.value,
        rows=rows,
        max_rows=max_rows,
    )


def _verify_frame1(
    store: DatasetStore,
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    max_rows: int,
    budget: int,
) -> int:
    """Emit one `datasets_frame1_backfill_unconverted` `ERROR` line per version with a frame1
    copy no canonical copy outlives whose decode fits `budget`, one
    `datasets_frame1_backfill_unconvertible` `ERROR` line per such version whose decode does
    not (`frame1_unconvertible`), one `datasets_frame1_backfill_unpresentable` `WARNING` line per
    such version a run leaves unconverted for the card load (`_exposure_unpresentable`), which
    reads the frame1 document of a version recording no rows, one `datasets_frame1_backfill_hashless` `ERROR` line per
    other version a run would hash (`_hashless_frames`) and can, one
    `datasets_frame1_backfill_unhashable` `WARNING` line per such version it cannot, naming why
    (`_unhashable`), the statistical variables lines (`_verify_stat_vars`), and one
    `datasets_frame1_backfill_verified` line with the count of the first in all and per
    `Frame1Exposure`, of the unconvertible ones as `unconvertible`, of the unpresentable ones
    as `unpresentable`, of the second as
    `hashless`, of the third as `unhashable`, and of the versions whose statistical variables a run can and
    cannot record as `stat_vars_unrecorded` and `stat_vars_unreadable`. Return the count of the
    versions a run can convert, hash or record statistical variables for, and of the unconvertible ones: no
    read can serve an unconvertible version once the decode cap applies, so it fails the
    verify until it is repaired by hand. No run changes the unpresentable, unhashable and
    unreadable ones, and a read still serves them, so they never fail it."""
    exposures: list[Frame1Exposure] = []
    exposed: set[tuple[str, str]] = set()
    unconvertible = unpresentable = 0
    objects = _bucket_listings(artifact_store)
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    frame1_max_bytes = card_load_frame1_max_bytes()
    for subject_id, content_version, exposure, location in _frame1_exposures(
        store, now=now, objects=objects
    ):
        if frame1_unconvertible(location, budget=budget):
            unconvertible += 1
            _emit_unconvertible(subject_id, content_version, exposure, location, budget=budget)
            continue
        refusal = _exposure_unpresentable(
            reader,
            location,
            subject_id=subject_id,
            content_version=content_version,
            artifact_store=artifact_store,
            frame1_max_bytes=frame1_max_bytes,
        )
        if refusal is not None:
            unpresentable += 1
            _warn_unpresentable(subject_id, content_version, exposure, location, refusal)
            continue
        exposures.append(exposure)
        exposed.add((subject_id, content_version))
        emit(
            "datasets_frame1_backfill_unconverted",
            severity="ERROR",
            subject_id=subject_id,
            content_version=content_version,
            exposure=exposure.value,
            artifact_digest=location.artifact_digest,
            size_bytes=location.size_bytes,
        )
    hashless = unhashable = 0
    for subject_id, content_version, copies in _hashless_frames(
        store, now=now, objects=objects, leaving=frozenset(exposed)
    ):
        rows = recorded_rows(reader, subject_id, content_version)
        reason = _unhashable(copies, rows=rows, max_rows=max_rows, objects=objects)
        if reason is not None:
            unhashable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_unhashable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=copies[0].artifact_digest,
                reason=reason,
                rows=rows,
                max_rows=max_rows,
            )
            continue
        hashless += 1
        emit(
            "datasets_frame1_backfill_hashless",
            severity="ERROR",
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=copies[0].artifact_digest,
        )
    unrecorded, unreadable = _verify_stat_vars(store, now=now, max_rows=max_rows, objects=objects)
    remaining = len(exposures) + unconvertible + hashless + unrecorded
    emit(
        "datasets_frame1_backfill_verified",
        severity="ERROR" if remaining else "INFO",
        versions=len(exposures),
        **_exposure_counts(exposures),
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashless=hashless,
        unhashable=unhashable,
        stat_vars_unrecorded=unrecorded,
        stat_vars_unreadable=unreadable,
    )
    return remaining


def _stat_vars_unreadable(
    location: StoredArtifactLocation,
    *,
    rows: int | None,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> Unreadable | None:
    """Why a run cannot record the statistical variables of the version whose stored frame is at
    `location`, from records and bucket listings alone, or `None` when it can: the frame has
    no object in its tier's listing (`objects`), or the `rows` the version records pass
    `max_rows`, which the run leaves unread (`_record_stat_vars`). A version recording no rows
    is left to the run."""
    if location.object_name not in objects(Tier(location.tier)):
        return Unreadable.object_missing
    if rows is not None and rows > max_rows:
        return Unreadable.past_decode_bound
    return None


def _verify_stat_vars(
    store: DatasetStore,
    *,
    now: datetime,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> tuple[int, int]:
    """Emit one `datasets_frame1_backfill_stat_vars_unrecorded` `ERROR` line per version whose
    statistical variables a run would record (`_stat_vars_unrecorded`) and can, and one
    `datasets_frame1_backfill_stat_vars_unreadable` `WARNING` line per such version it cannot,
    naming why (`_stat_vars_unreadable`), and return the count of each."""
    unrecorded = unreadable = 0
    for subject_id, content_version, location, rows in _stat_vars_unrecorded(store, now=now):
        reason = _stat_vars_unreadable(location, rows=rows, max_rows=max_rows, objects=objects)
        if reason is not None:
            unreadable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_stat_vars_unreadable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=location.artifact_digest,
                reason=reason,
                rows=rows,
                max_rows=max_rows,
            )
            continue
        unrecorded += 1
        emit(
            "datasets_frame1_backfill_stat_vars_unrecorded",
            severity="ERROR",
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
            rows=rows,
        )
    return unrecorded, unreadable


def _stored_canonical_frame(
    frame: Frame, *, subject_id: str, content_version: str, artifact_store: ArtifactStore
) -> ArtifactRecord:
    """Store `frame`, read from a frame1 document, as the version's canonical frame, and check
    that the stored frame reads back as `frame`, so a conversion never changes content. The
    frame is compared, not the document's digest: a document that predates a column the frame
    contains has a different digest from the frame's frame1 bytes.

    Raises:
        ValueError: The stored canonical frame reads back as another frame.
    """
    record = render_and_store_canonical_frame(
        frame_chunks=(frame,),
        subject_id=subject_id,
        content_version=content_version,
        artifact_store=artifact_store,
    )
    stored = read_stored_frame(
        artifact_store.get(artifact_digest=record.artifact_digest, tier=Tier.working),
        media_type=record.media_type,
        digest=record.artifact_digest,
    )
    if stored != frame:
        raise ValueError(f"canonical frame {record.artifact_digest} reads back as another frame")
    return record


def _plan_frame1(
    store: DatasetStore,
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    max_rows: int,
    budget: int,
) -> None:
    """Emit what a run would do (`_emit_frame1_plan`), counting the versions a run would
    convert or leave unconvertible (`frame1_unconvertible`) or unpresentable
    (`_exposure_unpresentable`), hash or leave unhashable
    (`_unhashable`), and record statistical variables for or leave unreadable (`_stat_vars_unreadable`), as
    the verify does, on one listing of each bucket."""
    objects = _bucket_listings(artifact_store)
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    frame1_max_bytes = card_load_frame1_max_bytes()
    planned: list[tuple[str, str, Frame1Exposure, StoredArtifactLocation]] = []
    unconvertible = unpresentable = 0
    for exposed in _frame1_exposures(store, now=now, objects=objects):
        subject_id, content_version, _, location = exposed
        if frame1_unconvertible(location, budget=budget):
            unconvertible += 1
        elif _exposure_unpresentable(
            reader,
            location,
            subject_id=subject_id,
            content_version=content_version,
            artifact_store=artifact_store,
            frame1_max_bytes=frame1_max_bytes,
        ):
            unpresentable += 1
        else:
            planned.append(exposed)
    hashless = unhashable = 0
    for subject_id, content_version, copies in _hashless_frames(
        store,
        now=now,
        objects=objects,
        leaving=frozenset(
            (subject_id, content_version) for subject_id, content_version, *_ in planned
        ),
    ):
        rows = recorded_rows(reader, subject_id, content_version)
        if _unhashable(copies, rows=rows, max_rows=max_rows, objects=objects) is None:
            hashless += 1
        else:
            unhashable += 1
    unrecorded = unreadable = 0
    for *_, location, rows in _stat_vars_unrecorded(store, now=now):
        if _stat_vars_unreadable(location, rows=rows, max_rows=max_rows, objects=objects) is None:
            unrecorded += 1
        else:
            unreadable += 1
    _emit_frame1_plan(
        [(exposure, location.size_bytes) for _, _, exposure, location in planned],
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashless=hashless,
        unhashable=unhashable,
        stat_vars_unrecorded=unrecorded,
        stat_vars_unreadable=unreadable,
    )


def _working_writer(
    artifact_store: ArtifactStore, *, frame1: StoredArtifactLocation, now: datetime
) -> ArtifactStore:
    """The store a working canonical copy outliving the working frame1 copy `frame1` is
    written through. Bytes already in the working tier deduplicate and keep their `stored_at`,
    so a renewing view (`RenewingArtifactStore.renewing`) judges retention as far ahead as
    `frame1` has left, and renews a canonical copy stored before `frame1`."""
    if not isinstance(artifact_store, RenewingArtifactStore):
        return artifact_store
    left = frame1.stored_at + WORKING_TIER_RETENTION - now
    return artifact_store.renewing(within=max(left, timedelta(0)))


def run_backfill_frame1(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    dry_run: bool = False,
    verify: bool = False,
    max_rows: int | None = None,
    budget_bytes: int | None = None,
    now: Clock = utc_now,
) -> int:
    """Give every version with a frame1 copy no canonical copy outlives (`_frame1_exposures`)
    a canonical frame that does, emit the counts, and return the number of versions it could
    not convert. The frame is read from that frame1 copy and its canonical frame is stored in
    the working tier, then copied to the pinned tier when the copy is pinned, or written
    through `_working_writer` when it is not, so the new copy outlives it. In one transaction
    the canonical frame is linked, given the references of the frame1 document it replaces,
    and its hash (`dfo_frame_grammar.frame_sha256`, as a publish computes it) recorded as the
    version's `frame_sha256` when the version has none. A version that fails, its document
    unreadable included, emits `datasets_frame1_backfill_failed` naming it, and the run goes on
    to the next. Each version commits independently, so a run cut short resumes from the versions
    still unconverted. Each document's decode is priced from its recorded size
    (`pricing.frame1_decode_bytes`) before it is read, against `budget_bytes`, the budget of
    the job's one-holder ledger (`job_budget_bytes` unless given), so a document past the
    serving decode cap converts while its decode fits the job's memory. A document past the
    budget is left unread with the verify's `ERROR` `datasets_frame1_backfill_unconvertible`
    line, counted `unconvertible` and returned with the failures, since no run converts it and
    no read serves it. A version whose canonical copy Presentation's card load would refuse
    while it reads the frame1 document (`_unpresentable`) is left unconverted, judged on the
    rows its record states before the document is read and on the rows the document has
    once it is, with the verify's `WARNING` `datasets_frame1_backfill_unpresentable` line, and
    counted `unpresentable`, since its frame1 copy keeps serving.

    It then records the frame hash of every version still recording none whose canonical frame
    a read could serve (`_hashless_frames`), a version converted before conversions recorded
    it among them, read from its canonical frame within `max_rows`, the rows a decode within
    the budget has (`job_decode_rows`) unless given (`_canonical_frame_sha256`), with the same guard. A version the verify lists as
    unhashable (`_unhashable`) is left unread with the verify's `WARNING`
    `datasets_frame1_backfill_unhashable` line, since no run changes it. A version that fails
    emits `datasets_frame1_backfill_failed` with `step` `hash`, those of the conversion
    with `convert`, and `datasets_frame1_backfilled` counts the `hashed` and `unhashable`
    versions beside the `converted` and `unconvertible` ones.

    Last it records the statistical variables of every version whose analysis read would count them from
    its stored frame (`_stat_vars_unrecorded`): a version whose trace counts no observations,
    with no statistical variables recorded and a stored frame a read could serve. It reads that frame's
    `stat_var` column (`analysis_roots.frame_stat_vars`) and records the statistical variables as the read
    would (`VersionLister.record_frame_stat_vars`), so serving reads them from records and
    never from the frame. A version the verify lists as unreadable (`_stat_vars_unreadable`:
    its frame's object is not in its bucket, or it records more rows than `max_rows`) is left
    unread with the verify's `WARNING` `datasets_frame1_backfill_stat_vars_unreadable` line,
    and a canonical frame past `max_rows` is refused on its Parquet row count before any cell
    is decoded. A version that fails, its bytes gone after the listing included, emits
    `datasets_frame1_backfill_failed` with `step` `stat_vars`, and
    `datasets_frame1_backfilled` counts the `stat_vars_recorded` and `stat_vars_unreadable`.
    It returns the failed and unconvertible versions, so a run exits 0 whenever its verify
    would.

    With `dry_run` it writes nothing and emits `datasets_frame1_backfill_planned`
    (`_plan_frame1`): the count of the versions it would convert, in all and per
    `Frame1Exposure`, the total, median, 90th-percentile and largest recorded size of their
    frame1 copies, the count of the other versions it would hash (`hashless`) and would leave
    unhashable (`unhashable`), and of the versions whose statistical variables it would read and record
    (`stat_vars_unrecorded`) and would leave unreadable (`stat_vars_unreadable`), with the
    `unpresentable` count, so its counts are the verify's. With `verify` it writes nothing and returns the count of
    the versions a run can still convert, hash or record statistical variables for (`_verify_frame1`),
    within `max_rows` as the run reads, so the job fails while any remain."""
    budget = job_budget_bytes() if budget_bytes is None else budget_bytes
    rows = job_decode_rows(budget) if max_rows is None else max_rows
    if verify:
        return _verify_frame1(
            store, artifact_store=artifact_store, now=now(), max_rows=rows, budget=budget
        )
    if dry_run:
        _plan_frame1(store, artifact_store=artifact_store, now=now(), max_rows=rows, budget=budget)
        return 0
    writer = LiveVersionRecordWriter(store=store)
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    frame1_max_bytes = card_load_frame1_max_bytes()
    converted = unconvertible = unpresentable = failed = 0
    for subject_id, content_version, exposure, location in _frame1_exposures(
        store, now=now(), objects=_bucket_listings(artifact_store)
    ):
        digest = location.artifact_digest
        if frame1_unconvertible(location, budget=budget):
            unconvertible += 1
            _emit_unconvertible(subject_id, content_version, exposure, location, budget=budget)
            continue
        refusal = _unpresentable(
            location,
            rows=recorded_rows(reader, subject_id, content_version),
            frame1_max_bytes=frame1_max_bytes,
        )
        if refusal is not None:
            unpresentable += 1
            _warn_unpresentable(subject_id, content_version, exposure, location, refusal)
            continue
        try:
            frame = read_stored_frame(
                artifact_store.get(artifact_digest=digest, tier=Tier(location.tier)),
                media_type=FRAME1_MEDIA_TYPE,
                digest=digest,
            )
            refusal = _unpresentable(
                location, rows=frame.table.num_rows, frame1_max_bytes=frame1_max_bytes
            )
            if refusal is not None:
                unpresentable += 1
                _warn_unpresentable(subject_id, content_version, exposure, location, refusal)
                continue
            record = _stored_canonical_frame(
                frame,
                subject_id=subject_id,
                content_version=content_version,
                artifact_store=(
                    artifact_store
                    if exposure == Frame1Exposure.pinned
                    else _working_writer(artifact_store, frame1=location, now=now())
                ),
            )
            if exposure == Frame1Exposure.pinned:
                artifact_store.copy(
                    record.artifact_digest, from_tier=Tier.working, to_tier=Tier.pinned
                )
            writer.record_replacement_artifact(
                subject_id=subject_id,
                content_version=content_version,
                artifact=ArtifactRecord(
                    artifact_digest=record.artifact_digest,
                    rendering=record.rendering,
                    media_type=record.media_type,
                ),
                replaces=digest,
                frame_sha256=frame_sha256(frame),
            )
        except (
            ArtifactStoreError,
            DatasetsStoreUnavailable,
            StoredFrameUnreadable,
            ValueError,
        ) as exc:
            failed += 1
            emit(
                "datasets_frame1_backfill_failed",
                severity="ERROR",
                step="convert",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=digest,
                error=failure_text(exc),
            )
            continue
        converted += 1
    # Listed after the conversions, so the canonical copies they stored are in the listing.
    objects = _bucket_listings(artifact_store)
    hashed = unhashable = 0
    for subject_id, content_version, copies in _hashless_frames(store, now=now(), objects=objects):
        version_rows = recorded_rows(reader, subject_id, content_version)
        reason = _unhashable(copies, rows=version_rows, max_rows=rows, objects=objects)
        if reason is not None:
            unhashable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_unhashable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=copies[0].artifact_digest,
                reason=reason,
                rows=version_rows,
                max_rows=rows,
            )
            continue
        try:
            writer.record_frame_sha256(
                subject_id=subject_id,
                content_version=content_version,
                frame_sha256=_canonical_frame_sha256(
                    copies, artifact_store=artifact_store, max_rows=rows
                ),
            )
        except (
            ArtifactStoreError,
            DatasetsStoreUnavailable,
            OverCeilingError,
            StoredFrameUnreadable,
        ) as exc:
            failed += 1
            emit(
                "datasets_frame1_backfill_failed",
                severity="ERROR",
                step="hash",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=copies[0].artifact_digest,
                error=failure_text(exc),
            )
            continue
        hashed += 1
    recorded, unreadable, stat_vars_failed = _record_stat_vars(
        store, artifact_store=artifact_store, now=now, max_rows=rows, objects=objects
    )
    failed += stat_vars_failed
    emit(
        "datasets_frame1_backfilled",
        converted=converted,
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashed=hashed,
        stat_vars_recorded=recorded,
        unhashable=unhashable,
        stat_vars_unreadable=unreadable,
        failed=failed,
    )
    return failed + unconvertible


def _record_stat_vars(
    store: DatasetStore,
    *,
    artifact_store: ArtifactStore,
    now: Clock,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> tuple[int, int, int]:
    """Record the statistical variables of every version `_stat_vars_unrecorded` names, read from its
    stored frame (`analysis_roots.frame_stat_vars`), and return how many it recorded, how many
    it left unread and how many failed. A version whose statistical variables the verify lists as
    unreadable (`_stat_vars_unreadable`: its frame's object is not in `objects`, or it records
    more rows than `max_rows`) is left unread with the verify's `WARNING`
    `datasets_frame1_backfill_stat_vars_unreadable` line, and each failure is logged as one
    `datasets_frame1_backfill_failed` `ERROR` line with `step` `stat_vars`."""
    lister = LiveVersionLister(store=store)
    recorded = unreadable = failed = 0
    for subject_id, content_version, location, rows in _stat_vars_unrecorded(store, now=now()):
        reason = _stat_vars_unreadable(location, rows=rows, max_rows=max_rows, objects=objects)
        if reason is not None:
            unreadable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_stat_vars_unreadable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=location.artifact_digest,
                reason=reason,
                rows=rows,
                max_rows=max_rows,
            )
            continue
        try:
            stat_vars = frame_stat_vars(location, artifact_store=artifact_store, max_rows=max_rows)
            if stat_vars is not None:
                lister.record_frame_stat_vars(
                    subject_id, content_version, stat_vars=stat_vars, recorded_at=now()
                )
        except (
            ArtifactStoreError,
            DatasetsStoreUnavailable,
            OverCeilingError,
            StoredFrameUnreadable,
        ) as exc:
            error = failure_text(exc)
        else:
            if stat_vars is not None:
                recorded += 1
                continue
            error = "the stored frame's bytes are gone"
        failed += 1
        emit(
            "datasets_frame1_backfill_failed",
            severity="ERROR",
            step="stat_vars",
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
            error=error,
        )
    return recorded, unreadable, failed


def backfill_frame1(dry_run: bool, verify: bool) -> int:
    budget = configured_job_budget("backfill-frame1")
    if budget is None:
        return 1
    return run_over_artifacts(
        "backfill-frame1",
        partial(run_backfill_frame1, dry_run=dry_run, verify=verify, budget_bytes=budget),
    )
