"""`LiveFrameStore` resolves frames from dataset snapshots and digest-verified artefacts.

Label and citation graph reads stop a little before the door's wait ends. Frame bytes are cached for
good, but words go stale with the graph generation or catalogue build and are re-read; a failed
re-read keeps the cached words, so no card falls back where it already has a label. A load whose
graph label read failed is not cached. A failed description record read fails the load, so no frame
loads without the record its version has.
"""

from __future__ import annotations

import datetime
import logging
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import cast

from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
)
from pydantic import ValidationError

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.admission.pricing import MAX_OUTPUT_ROWS
from dfo_apis.datasets.analysis.derived import served_run_warnings
from dfo_apis.datasets.analysis.recipes.forms import RecipeRecord
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.render.recorded_rendering import RenderingNotRecorded, rendering_of
from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.datasets.versions.manifests.description_record import (
    served_record,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    version_document,
)
from dfo_apis.presentation.frames import citations, locate, pins
from dfo_apis.presentation.frames import labels as frame_labels
from dfo_apis.presentation.frames.admission import (
    frame_refusal,
    recorded_frame_rows,
    refused,
)
from dfo_apis.presentation.frames.cache import FRAME_CACHE_MAX_BYTES, CachedFrame, FrameCache
from dfo_apis.presentation.frames.decode import decode_frame, stored_structural_view
from dfo_apis.presentation.frames.deps import DescriptionReader, FrameStoreDeps
from dfo_apis.presentation.frames.refs import (
    DERIVED_SPEC_PREFIX,
    capped_refs,
    code_labels,
    codes_by_label,
    composed_of,
    overlapping_under,
    provenance_cells,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactReferenceWriter,
    ServableVersion,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.assembler.core.frame_view import (
    continuation_known,
    frame_continuation,
)
from dfo_data_tools.assembler.core.ports import (
    FrameRef,
    LeftOutSeries,
    ResolvedFrame,
    RollingAnchor,
)
from dfo_data_tools.assembler.intents.bind import role_columns, series_label
from dfo_data_tools.assembler.mint.provenance import warned_provenance_refs, warned_refs
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.indexes.binding.catalogue import current_words_build
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.wire.caller import Caller

__all__ = [
    "FRAME1_MEDIA_TYPE",
    "LiveFrameStore",
    "frame_reads_bounded_by",
    "input_versions",
]

logger = logging.getLogger(__name__)

RECHECK = datetime.timedelta(seconds=60)
"""At most one retry of a failed or unfinished read per frame in this time."""

_READ_BUDGET_SECONDS = 30.0
"""Matches the default of both doors' `PRESENTATION_*_TIMEOUT_SECONDS`."""

door_read_deadline: ContextVar[float | None] = ContextVar(
    "presentation_frame_read_deadline", default=None
)


def input_versions(record: DescriptionRecord) -> list[tuple[str, str]]:
    if record.computed is None:
        return []
    return list(
        dict.fromkeys(
            (one.id, one.content_version) for one in record.computed.inputs if one.id is not None
        )
    )


def _graph_deadline(seconds: float) -> float:
    """A grace of one second or a tenth, whichever is smaller, before the door's wait ends."""
    return time.monotonic() + max(0.0, seconds - min(1.0, seconds * 0.1))


@contextmanager
def frame_reads_bounded_by(*, timeout_seconds: float) -> Generator[None]:
    """A door enters this before it submits a job it waits `timeout_seconds` for."""
    token = door_read_deadline.set(_graph_deadline(timeout_seconds))
    try:
        yield
    finally:
        door_read_deadline.reset(token)


def _settled(record: DescriptionRecord) -> bool:
    """A computed record with `steps: null` is not settled."""
    return record.computed is None or record.steps is not None


def _dataset_rendering(
    frame_ref: FrameRef, *, servable: ServableVersion
) -> Mapping[str, object] | None:
    try:
        rendering = rendering_of(
            spec_id=frame_ref.spec_id,
            version=servable.version,
            renderings=[
                location.rendering for location in (*servable.servable, *servable.aged_out)
            ],
        )
    except RenderingNotRecorded:
        return None
    return rendering.to_record()


def _left_out_label(coordinates: Mapping[str, str], *, labels: Mapping[str, str]) -> str:
    """Falls back to the raw coordinates, so a stored recipe never fails its frame's load."""
    columns = tuple(coordinates)
    if STAT_VAR_COLUMN in coordinates or role_columns(columns=columns):
        return series_label(coordinates=coordinates, columns=columns, labels=labels)
    return ", ".join(f"{column}={value}" for column, value in coordinates.items())


@dataclass(frozen=True)
class _LoadPass:
    frame: ResolvedFrame
    size_bytes: int
    record: DescriptionRecord | None
    inputs: Sequence[DescriptionRecord]
    labels_resolved: bool
    unread: tuple[str, ...]
    ref_labels: Mapping[str, str] | None
    described_read: bool
    described_retry_at: datetime.datetime | None
    citation_due: bool
    citation_retry_at: datetime.datetime | None
    anchor_final: bool
    recheck_at: datetime.datetime | None
    words_read_at: datetime.datetime
    refreshing: bool
    record_changed: bool


class LiveFrameStore:
    """`None` for `graph`, `spec_reader`, `recipe_reader` or `description_reader` disables what it
    reads; without `spec_reader` the revocation check covers the ref's id alone.

    `allowances` has no default: `None` pins without spending, for an operator's import, and must be
    passed as such. `frame_max_rows` and `frame1_max_bytes` refuse `missing_rendering`;
    `frame1_max_bytes` must match Datasets' so both surfaces serve or refuse a document alike.
    """

    def __init__(
        self,
        *,
        snapshots: SnapshotReader,
        artifacts: ArtifactStore,
        graph: GraphReader | None,
        reference_writer: ArtifactReferenceWriter,
        allowances: SharedAllowanceLedger | None,
        spec_reader: SpecReader | None = None,
        recipe_reader: RecipeReader | None = None,
        description_reader: DescriptionReader | None = None,
        code_index: CodeIndex | None = None,
        measure_index: MeasureIndex | None = None,
        now: Clock = utc_now,
        cache_max_bytes: int = FRAME_CACHE_MAX_BYTES,
        read_budget_seconds: float = _READ_BUDGET_SECONDS,
        frame_max_rows: int = MAX_OUTPUT_ROWS,
        frame1_max_bytes: int = DEFAULT_FRAME1_DECODE_MAX_BYTES,
        keeping: KeepingDeps | None = None,
    ) -> None:
        self._deps = FrameStoreDeps(
            snapshots=snapshots,
            artifacts=artifacts,
            graph=graph,
            reference_writer=reference_writer,
            allowances=allowances,
            spec_reader=spec_reader,
            recipe_reader=recipe_reader,
            description_reader=description_reader,
            given_code_index=code_index,
            given_measure_index=measure_index,
            now=now,
            keeping=keeping,
        )
        self._read_budget_seconds = read_budget_seconds
        self._frame_max_rows = frame_max_rows
        self._frame1_max_bytes = frame1_max_bytes
        self._cache = FrameCache(max_bytes=cache_max_bytes)

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        # Recheck revocation and servability on every load; only bytes, words and record are cached.
        deadline = _graph_deadline(self._read_budget_seconds)
        door_deadline = door_read_deadline.get()
        if door_deadline is not None:
            deadline = min(deadline, door_deadline)
        servable, canonical = locate.canonical_location(self._deps, frame_ref)
        if frame_ref.spec_id.startswith(DERIVED_SPEC_PREFIX):
            return self._cached_or_resolved(
                frame_ref, stored=servable.version, canonical=canonical, deadline=deadline
            )
        rendering = _dataset_rendering(frame_ref, servable=servable)
        frame = self._cached_or_resolved(
            frame_ref,
            stored=servable.version,
            canonical=canonical,
            deadline=deadline,
            rendering=rendering,
        )
        # A file of another rendering was linked under the version since the frame was cached.
        return frame if frame.rendering == rendering else replace(frame, rendering=rendering)

    def _cached_or_resolved(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        deadline: float,
        rendering: Mapping[str, object] | None = None,
    ) -> ResolvedFrame:
        frame = self._cached_or_resolved_frame(
            frame_ref, stored=stored, canonical=canonical, deadline=deadline, rendering=rendering
        )
        return self._with_stored_record(
            (frame_ref.spec_id, frame_ref.content_version), frame, stored
        )

    def _with_stored_record(
        self, cache_key: tuple[str, str], frame: ResolvedFrame, stored: StoredVersion
    ) -> ResolvedFrame:
        """`frame` with the stored `incomplete_after` and the current reporter verdict, read on
        every load because a later mint or backfill rewrites them. The cache keeps the stored
        record, so a recheck compares stored with stored.
        """
        held = stored.facts.incomplete_after
        record = None if held is None else [dict(entry) for entry in held]
        if frame.manifest.get("incomplete_after") != record:
            manifest = {k: v for k, v in frame.manifest.items() if k != "incomplete_after"}
            if record is not None:
                manifest["incomplete_after"] = record
            updated = replace(frame, manifest=manifest)
            entry = self._cache.get(cache_key)
            if entry is not None and entry.resolved is frame:
                self._cache.put(cache_key, replace(entry, resolved=updated), expected=entry)
            frame = updated
        described = self._served_record(
            frame.description_record,
            stored=stored,
            frame_ref=FrameRef(spec_id=cache_key[0], content_version=cache_key[1]),
        )
        if described is frame.description_record:
            return frame
        return replace(frame, description_record=described)

    def _cached_or_resolved_frame(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        deadline: float,
        rendering: Mapping[str, object] | None = None,
    ) -> ResolvedFrame:
        cache_key = (frame_ref.spec_id, frame_ref.content_version)
        cached = self._cache.get(cache_key)
        if cached is None:
            return self._resolve(
                frame_ref,
                stored=stored,
                canonical=canonical,
                cached=None,
                deadline=deadline,
                rendering=rendering,
            )
        if self._fresh(cached, now=self._deps.now()):
            return cached.resolved
        with self._cache.refresh_turn(cache_key, deadline=deadline) as turn:
            if not turn:
                # Another load's refresh outlasted this load's budget, so serve the cached words.
                return cached.resolved
            # A load that waited takes the entry the refresh before it left.
            cached = self._cache.get(cache_key)
            if cached is not None and self._fresh(cached, now=self._deps.now()):
                return cached.resolved
            return self._resolve(
                frame_ref,
                stored=stored,
                canonical=canonical,
                cached=cached,
                deadline=deadline,
                rendering=rendering,
            )

    def _fresh(self, cached: CachedFrame, *, now: datetime.datetime) -> bool:
        return (
            not cached.citation_due(now)
            and cached.anchor_final
            and not cached.description_due(now)
            and not cached.described_due(now)
            and not self._words_stale(cached, now=now)
        )

    def _served_record(
        self, record: DescriptionRecord | None, *, stored: StoredVersion, frame_ref: FrameRef
    ) -> DescriptionRecord | None:
        """A computed version's record is left as stored with no `recipe_reader`."""
        if record is None:
            return None
        facts = stored.facts
        if isinstance(facts, ManifestFacts):
            return served_record(record, warnings=facts.warnings)
        if self._deps.recipe_reader is None:
            return record
        return served_record(
            record,
            warnings=served_run_warnings(
                self._deps.recipe_reader,
                spec_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                serving_policy=overlapping_reporters(self._deps.code_index),
            ),
        )

    def _resolve(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        cached: CachedFrame | None,
        deadline: float,
        rendering: Mapping[str, object] | None,
    ) -> ResolvedFrame:
        """Load afresh when `cached` is `None`, else refresh what is due."""
        cache_key = (frame_ref.spec_id, frame_ref.content_version)
        now = self._deps.now()
        document = version_document(stored)
        if cached is None:
            load = self._loaded_afresh(
                frame_ref,
                stored=stored,
                canonical=canonical,
                deadline=deadline,
                rendering=rendering,
                now=now,
                document=document,
            )
        else:
            load = self._refreshed(
                cached,
                frame_ref,
                stored=stored,
                canonical=canonical,
                deadline=deadline,
                now=now,
                document=document,
            )
        (
            frame,
            size_bytes,
            labels_resolved,
            unread,
            ref_labels,
            described_read,
            described_retry_at,
            citation_due,
            citation_retry_at,
            anchor_final,
            recheck_at,
            words_read_at,
            refreshing,
            record_changed,
        ) = (
            load.frame,
            load.size_bytes,
            load.labels_resolved,
            load.unread,
            load.ref_labels,
            load.described_read,
            load.described_retry_at,
            load.citation_due,
            load.citation_retry_at,
            load.anchor_final,
            load.recheck_at,
            load.words_read_at,
            load.refreshing,
            load.record_changed,
        )

        if not anchor_final:
            recipe, anchor, anchor_final, anchor_labelled = self._recipe_facts(
                frame, deadline=deadline
            )
            if recipe is not None and frame.replay_key is None:
                # A recipe written after the frame was cached names the roots it cites.
                citation_due = True
            frame = replace(
                frame, replay_key=recipe.replay_key if recipe is not None else None, anchor=anchor
            )
            labels_resolved = labels_resolved and anchor_labelled
        if citation_due:
            manifest, documents, citation_complete = citations.cited_manifest(
                self._deps, frame, stored_manifest=document, deadline=deadline
            )
            frame = replace(frame, manifest=manifest, source_documents=documents)
            citation_retry_at = None if citation_complete else now + RECHECK
        if (
            cached is not None
            and refreshing
            and not (labels_resolved and citation_retry_at is None)
        ):
            # A failed refresh keeps the cached words and stamps, and retries after `RECHECK`.
            self._cache.put(
                cache_key,
                replace(
                    cached,
                    description_recheck_at=recheck_at,
                    words_retry_at=now + RECHECK,
                    # The refresh that retries the words retries the unread refs with them.
                    described_retry_at=(
                        now + RECHECK if cached.described_retry_at is not None else None
                    ),
                ),
                expected=cached,
            )
            return cached.resolved
        # A load that read no words keeps a failed refresh's retry time.
        words_retry_at = (
            cached.words_retry_at
            if cached is not None and not (refreshing or record_changed)
            else None
        )
        # Unread refs are read again alone after `RECHECK`, so a card words them at mint for a
        # minute at most.
        if described_read:
            described_retry_at = now + RECHECK if unread else None
        relabel_failed = record_changed and not labels_resolved
        if relabel_failed:
            # A record that changed under a failed label read is cached with its words and both are
            # retried.
            recheck_at = words_retry_at = now + RECHECK
        if labels_resolved or relabel_failed:
            self._cache.put(
                cache_key,
                CachedFrame(
                    size_bytes=size_bytes,
                    resolved=frame,
                    citation_retry_at=citation_retry_at,
                    anchor_final=anchor_final,
                    description_recheck_at=recheck_at,
                    words_read_at=words_read_at,
                    words_retry_at=words_retry_at,
                    unread_described=unread,
                    ref_labels=ref_labels if unread else None,
                    described_retry_at=described_retry_at,
                ),
                expected=cached,
            )
        return frame

    def _loaded_afresh(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        deadline: float,
        rendering: Mapping[str, object] | None,
        now: datetime.datetime,
        document: dict[str, object],
    ) -> _LoadPass:
        refusal = frame_refusal(
            canonical.media_type,
            size_bytes=canonical.size_bytes,
            rows=recorded_frame_rows(stored),
            max_rows=self._frame_max_rows,
            frame1_max_bytes=self._frame1_max_bytes,
        )
        if refusal is not None:
            raise refused(canonical, refusal)
        record, inputs, description_final = self._description_records(frame_ref)
        data = locate.fetch_bytes(self._deps, canonical)
        doc, size_bytes = decode_frame(data, location=canonical, max_rows=self._frame_max_rows)
        continuation = frame_continuation(manifest=document)
        structural_view = stored_structural_view(doc, continuation=continuation, location=canonical)
        graph_generation, catalogue_build = self._read_under()
        words = frame_labels.resolve_labels(
            self._deps,
            doc,
            record=record,
            composed=composed_of(record, stored=stored),
            inputs=inputs,
            warned=warned_refs(manifest=document),
            warned_provenances=warned_provenance_refs(manifest=document),
            deadline=deadline,
        )
        frame = ResolvedFrame(
            frame_ref=frame_ref,
            frame=doc,
            structural_view=structural_view,
            continuation=continuation,
            manifest=document,
            labels=words.labels,
            descriptions=words.descriptions,
            retrieved_on=canonical.created_at.astimezone(datetime.UTC).date(),
            description_record=record,
            input_records=inputs,
            graph_generation=graph_generation,
            catalogue_build=catalogue_build,
            rendering=rendering,
            codes_by_label=codes_by_label(
                columns=cast("Sequence[str]", doc["columns"]),
                rows=cast("Sequence[Sequence[object]]", doc["rows"]),
                index=lambda: self._deps.code_index,
            ),
            overlapping_reporters=overlapping_under(doc, index=lambda: self._deps.code_index),
        )
        citation_due, citation_retry_at, anchor_final = True, None, False
        recheck_at = (
            None if description_final and continuation_known(manifest=document) else now + RECHECK
        )
        words_read_at = now
        labels_resolved, unread, ref_labels = words.resolved, words.unread, words.ref_labels
        described_read, described_retry_at = True, None
        refreshing = record_changed = False
        return _LoadPass(
            frame=frame,
            size_bytes=size_bytes,
            record=record,
            inputs=inputs,
            labels_resolved=labels_resolved,
            unread=unread,
            ref_labels=ref_labels,
            described_read=described_read,
            described_retry_at=described_retry_at,
            citation_due=citation_due,
            citation_retry_at=citation_retry_at,
            anchor_final=anchor_final,
            recheck_at=recheck_at,
            words_read_at=words_read_at,
            refreshing=refreshing,
            record_changed=record_changed,
        )

    def _refreshed(
        self,
        cached: CachedFrame,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        deadline: float,
        now: datetime.datetime,
        document: dict[str, object],
    ) -> _LoadPass:
        frame, size_bytes, labels_resolved = cached.resolved, cached.size_bytes, True
        unread, ref_labels = cached.unread_described, cached.ref_labels
        described_read, described_retry_at = False, cached.described_retry_at
        citation_due, citation_retry_at = cached.citation_due(now), cached.citation_retry_at
        anchor_final = cached.anchor_final
        recheck_at, words_read_at = cached.description_recheck_at, cached.words_read_at
        record, inputs = frame.description_record, frame.input_records
        if cached.description_due(now):
            record, inputs, description_final = self._description_records(frame_ref)
            recheck_at = (
                None
                if description_final and continuation_known(manifest=document)
                else now + RECHECK
            )
        record_changed = (record, inputs) != (frame.description_record, frame.input_records)
        continuation = frame_continuation(manifest=document)
        if continuation != frame.continuation:
            # A version published without steps gets replacement continuations when its steps are
            # filled.
            frame = replace(
                frame,
                structural_view=stored_structural_view(
                    frame.frame, continuation=continuation, location=canonical
                ),
                continuation=continuation,
            )
        refreshing = not record_changed and self._words_stale(cached, now=now)
        if record_changed or refreshing:
            # Re-read every word under one stamp. A new record widens the citation to every cited
            # source.
            citation_due, anchor_final = True, False
            words_read_at = now
            graph_generation, catalogue_build = self._read_under()
            words = frame_labels.resolve_labels(
                self._deps,
                frame.frame,
                record=record,
                composed=composed_of(record, stored=stored),
                inputs=inputs,
                warned=warned_refs(manifest=document),
                warned_provenances=warned_provenance_refs(manifest=document),
                deadline=deadline,
            )
            labels, descriptions, labels_resolved = (
                words.labels,
                words.descriptions,
                words.resolved,
            )
            unread, ref_labels, described_read = words.unread, words.ref_labels, True
            if record_changed and not labels_resolved:
                # The new record's names stand over cached labels. The cached stamps keep the words
                # due.
                labels = {**frame.labels, **labels}
                descriptions = {**frame.descriptions, **descriptions}
                graph_generation, catalogue_build = (
                    frame.graph_generation,
                    frame.catalogue_build,
                )
                words_read_at = cached.words_read_at
            elif unread:
                # A failed description read keeps the labels earlier good reads gave.
                kept = {ref: frame.labels[ref] for ref in unread if ref in frame.labels}
                labels, ref_labels = {**kept, **labels}, {**kept, **ref_labels}
            frame = replace(
                frame,
                description_record=record,
                input_records=inputs,
                labels=labels,
                descriptions=descriptions,
                graph_generation=graph_generation,
                catalogue_build=catalogue_build,
            )
        elif cached.described_due(now) and ref_labels is not None:
            # Only unread refs are read again. A ref confirmed nameless drops the label kept for it.
            retried = unread
            read, unread = frame_labels.read_described(self._deps, retried, deadline=deadline)
            nameless = set(retried).difference(read, unread)
            ref_labels = {
                ref: label for ref, label in {**ref_labels, **read}.items() if ref not in nameless
            }
            composed = composed_of(record, stored=stored)
            frame = replace(
                frame,
                labels={
                    **ref_labels,
                    **frame_labels.computed_labels(
                        self._deps,
                        record,
                        composed=composed,
                        inputs=inputs,
                        labels=ref_labels,
                        variables=frame_labels.row_variables(frame.frame),
                    ),
                },
            )
            described_read = True
        return _LoadPass(
            frame=frame,
            size_bytes=size_bytes,
            record=record,
            inputs=inputs,
            labels_resolved=labels_resolved,
            unread=unread,
            ref_labels=ref_labels,
            described_read=described_read,
            described_retry_at=described_retry_at,
            citation_due=citation_due,
            citation_retry_at=citation_retry_at,
            anchor_final=anchor_final,
            recheck_at=recheck_at,
            words_read_at=words_read_at,
            refreshing=refreshing,
            record_changed=record_changed,
        )

    def _words_stale(self, cached: CachedFrame, *, now: datetime.datetime) -> bool:
        """Stale once the graph generation or catalogue build moves, or past the generation's cache
        lifetime, as the graph client's caches expire. After a failed read, only from
        `words_retry_at`.
        """
        if self._deps.graph is None:
            return False
        if cached.words_retry_at is not None:
            return now >= cached.words_retry_at
        frame = cached.resolved
        if (frame.graph_generation, frame.catalogue_build) != self._read_under():
            return True
        lifetime = GenerationStamp(token=frame.graph_generation).max_age_s
        return now - cached.words_read_at >= datetime.timedelta(seconds=lifetime)

    def _read_under(self) -> tuple[str | None, str | None]:
        if self._deps.graph is None:
            return None, None
        return self._deps.graph.generation_stamp().token, current_words_build()

    def _description_records(
        self, frame_ref: FrameRef
    ) -> tuple[DescriptionRecord | None, tuple[DescriptionRecord, ...], bool]:
        """The version's record, its inputs' records, and whether that answer is final.

        An invalid stored record is logged and counts as none, finally. A frame loaded without its
        record would mint a card with no description, which the card keeps, so a failed read raises.

        Raises:
            DatasetsStoreUnavailable: The record or an input record could not be read.
        """
        if self._deps.description_reader is None:
            return None, (), True
        try:
            record = self._deps.description_reader.read_description(
                id=frame_ref.spec_id, content_version=frame_ref.content_version
            )
        except ValidationError:
            logger.error(
                "Description record for spec_id %s content_version %s failed validation; "
                "serving the frame without one",
                frame_ref.spec_id,
                frame_ref.content_version,
                exc_info=True,
            )
            return None, (), True
        if record is None:
            return None, (), False
        inputs, inputs_final = self._input_records(record, reader=self._deps.description_reader)
        return record, inputs, inputs_final and _settled(record)

    def _input_records(
        self, record: DescriptionRecord, *, reader: DescriptionReader
    ) -> tuple[tuple[DescriptionRecord, ...], bool]:
        """An input without an id is left out finally; one with no record is left out, not final.

        Raises:
            DatasetsStoreUnavailable: The read failed.
        """
        versions = input_versions(record)
        if not versions:
            return (), True
        try:
            found = reader.read_descriptions(versions=versions)
        except ValidationError:
            logger.error(
                "An input description record of spec_id %s content_version %s failed "
                "validation; naming its inputs by id",
                record.id,
                record.content_version,
                exc_info=True,
            )
            return (), True
        held = tuple(found[version] for version in versions if version in found)
        return held, len(held) == len(versions) and all(_settled(one) for one in held)

    def _recipe_facts(
        self, frame: ResolvedFrame, *, deadline: float
    ) -> tuple[RecipeRecord | None, RollingAnchor | None, bool, bool]:
        """The derived frame's recipe, rolling anchor, whether that is final, and whether labels
        read.

        A derived frame with no recipe is not final, since one can be written after publishing.
        """
        spec_id = frame.frame_ref.spec_id
        if self._deps.recipe_reader is None or not spec_id.startswith(DERIVED_SPEC_PREFIX):
            return None, None, True, True
        recipe = self._deps.recipe_reader.read_recipe(
            spec_id=spec_id, content_version=frame.frame_ref.content_version
        )
        if recipe is None:
            return None, None, False, True
        body = cast("Mapping[str, object] | None", recipe.body.get("anchor"))
        if body is None:
            return recipe, None, True, True

        left_out = cast("Sequence[Mapping[str, object]]", body["left_out"])
        coordinates = [cast("Mapping[str, str]", one["coordinates"]) for one in left_out]
        columns = tuple(dict.fromkeys(column for one in coordinates for column in one))
        rows = [[one.get(column) for column in columns] for one in coordinates]
        coded = code_labels(columns=columns, rows=rows, index=lambda: self._deps.code_index)
        refs = {
            ref: bare
            for ref, bare in capped_refs(columns=columns, rows=rows).items()
            if ref not in frame.labels and ref not in coded
        }
        read, labelled, _ = frame_labels.label_refs(
            self._deps,
            refs,
            provenances=provenance_cells(columns=columns, rows=rows),
            deadline=deadline,
        )
        labels = {**frame.labels, **coded, **read}
        anchor = RollingAnchor(
            period=cast(str, body["period"]),
            rule=cast(str, body["rule"]),
            left_out=tuple(
                LeftOutSeries(
                    root=cast(int, one["root"]),
                    coordinates=series,
                    label=cast("str | None", one.get("label"))
                    or _left_out_label(series, labels=labels),
                )
                for one, series in zip(left_out, coordinates, strict=True)
            ),
        )
        return recipe, anchor, True, labelled

    def pin(
        self,
        *,
        frame_ref: FrameRef,
        component_id: str,
        caller: Caller | None = None,
        holder: Holder | None = None,
    ) -> bool:
        """Pin `frame_ref` for `component_id` and every root a derived recipe names; returns whether
        any reference was created or reactivated.

        Recipes are read first and the frame pins before its roots, so a refusal there pins nothing.
        A root that aged out, was revoked or cannot be read is left unpinned; a transient root
        failure raises. Copies made before a spent budget stand.

        Raises:
            FrameUnavailable, PinBudgetExhausted, OpenPinBudgetExhausted, PinUnitHeld,
            AllowanceExhausted
        """
        return pins.pin(
            self._deps,
            frame_ref=frame_ref,
            component_id=component_id,
            caller=caller,
            holder=holder,
        )

    def keep_shown(self, *, frame_ref: FrameRef) -> None:
        pins.keep_shown(self._deps, frame_ref)
