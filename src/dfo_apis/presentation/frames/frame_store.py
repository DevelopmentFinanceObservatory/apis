"""`LiveFrameStore` resolves frames from dataset snapshots and digest-verified artefacts.
It resolves best-effort labels for frames.

The citation read, the label reads, the decoding of a stored frame, the cache and the pins
are in the modules beside this one (`dfo_apis.presentation.frames.citations`,
`dfo_apis.presentation.frames.labels`, `dfo_apis.presentation.frames.decode`,
`dfo_apis.presentation.frames.cache` and `dfo_apis.presentation.frames.pins`), each with the
rules it follows.

The label and citation graph reads stop at the earlier of two deadlines: the store's
`read_budget_seconds` from the start of `load()`, and the deadline a door sets with
`frame_reads_bounded_by` before it submits the job that calls `load()`. Each is less a grace of
one second or a tenth of its budget, whichever is smaller, so the graph reads stop before the
door's wait ends. A load whose graph label read or family definition read failed is not
cached, so the next load reads again. A quarantined family identity is a lasting state, so its
missing label is cached. The load that reads the labels stamps the frame with the graph
generation the read starts under and the build of the catalogue the load is bound to, with the
bound release (`ResolvedFrame.graph_generation`,
`ResolvedFrame.catalogue_build`), and the cached frame keeps
both, so a card's vocabulary revision names the read its labels came from. A cached frame's
words, its labels, its anchor's left-out labels, its citation and its source documents, are
read again from its cached bytes once the graph generation or the bound catalogue build moves
past those stamps, or once they are older than that generation's graph cache lifetime (a day
for a known generation, an hour for an unknown one), as the graph client's caches expire.
A load that re-reads them stamps the frame afresh. A re-read whose label, left-out label or
citation read fails keeps the cached words and their stamps and is tried again once
`RECHECK` has passed. Cards keep the cached wording in the meantime, even if an
intervening load retries a citation or a record. A card revision
already issued keeps the description it was issued with.

With a `recipe_reader`, `load()` reads a published `ops_` frame's recipe and attaches its
replay key as `ResolvedFrame.replay_key` and its `anchor` as `ResolvedFrame.anchor`: the period "latest" identifies for that frame and the observation groups the rule
left out. A left-out observation group is absent from the derived frame, so its label is built here
from its coordinates as an observation group label is, through the same graph and family reads as the
frame's refs, with the raw ref where they have no name. A recipe that states a label keeps
it. Stored coordinates that name no observation groups are labelled by their raw content, so no stored
recipe fails a load. A frame with no recipe, or a recipe with a null anchor, loads with no anchor.

With a `description_reader`, `load()` reads the version's description record and attaches it as
`ResolvedFrame.description_record`. A version with no record yet loads with none, and a load
`RECHECK` (a minute) or more later reads the record again, as it does for a
computed version's record with `steps: null`, which a later publish fills. A failed record
read raises `DatasetsStoreUnavailable`, as a failed version read does, so no frame loads
without the record its version has. A stored record that fails validation is logged as an
error, and its frame loads and is cached with none.

A computed version's record identifies the versions it was computed from. The load that reads the
record reads theirs too, in one batched read (`DescriptionReader.read_descriptions`), and
attaches them as `ResolvedFrame.input_records`, so a card identifies each input by its title. The
refs each input's title names (`dfo_apis.datasets.versions.manifests.description_steps.title_named`) join the frame's
label read under their bare dcids, within the label read's cap. An input with no record yet
is left out, and an input record with `steps: null` is stored, and either leaves the frame's
record not final, so a later load reads the inputs again. A
failed input read raises as a failed record read does.

A frame's continuation (`ResolvedFrame.continuation`, `dfo_data_tools.assembler.core.frame_view.frame_continuation`)
comes from its stored version alone: a dataset version's `trace.continuations`, or the
`continuations` a computed version stored when it was published, inherited from the versions it
was computed from, so a derived frame over an observation group its source's estimates continue groups
those rows into one observation group, as the root does, from its first load. Description records arriving
later do not change it. A computed version published without steps stores the continuations its
lineage gives, and the publish that fills its steps replaces them with those its retrieved
versions give; its record has `steps: null` until then, so a cached frame of it is read again
at most once per `RECHECK`, and a load that finds the stored continuations changed computes the
structural view again. A computed version published before continuation storage marks them unknown (`continuations: null`, `dfo_data_tools.assembler.core.frame_view.continuation_known`) until the
`backfill-descriptions` task fills them; it loads ungrouped meanwhile, and its cached frame is not
final, so it is read again at most once per `RECHECK` and groups once the backfill lands.

`load()` states the frame's rendering as `ResolvedFrame.rendering`. A dataset frame's is read
on every load from the version record and the files linked under it, the read the revocation
check makes (`dfo_apis.datasets.render.recorded_rendering.rendering_of`, as `StoredRendering.to_record`), since
a later fetch can link a file of another rendering under the same version. A version whose
records do not say has none. A derived frame has none: its recipe row in the recipe store has
its identity, which the render routes read there (`dfo_apis.presentation.doors.render`).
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
from dfo_apis.datasets.analysis.derived import served_run_warnings
from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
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
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactReferenceWriter,
    ServableVersion,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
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
"""How long a cached frame serves a description record that is not final, or words whose
refresh failed, before a load reads them again: at most one such read a minute for each frame,
however often it loads."""

_READ_BUDGET_SECONDS = 30.0
"""Default seconds a `load()` call may spend before its graph reads stop: the default of both
`PRESENTATION_COMPONENTS_TIMEOUT_SECONDS` and `PRESENTATION_FRAMES_TIMEOUT_SECONDS`, the doors
that call `load()`."""

door_read_deadline: ContextVar[float | None] = ContextVar(
    "presentation_frame_read_deadline", default=None
)


def input_versions(record: DescriptionRecord) -> list[tuple[str, str]]:
    """The `(id, content_version)` of each version a computed version's record names as an
    input, once each, in its order: the inputs a card drawn from it is described with. An
    input recorded without an id, and every input of a dataset version's record, is left
    out."""
    if record.computed is None:
        return []
    return list(
        dict.fromkeys(
            (one.id, one.content_version) for one in record.computed.inputs if one.id is not None
        )
    )


def _graph_deadline(seconds: float) -> float:
    """The absolute monotonic time `seconds` from now, less a grace of one second or a tenth of
    `seconds`, whichever is smaller."""
    return time.monotonic() + max(0.0, seconds - min(1.0, seconds * 0.1))


@contextmanager
def frame_reads_bounded_by(*, timeout_seconds: float) -> Generator[None]:
    """Bound the graph reads of every `LiveFrameStore.load()` run in this context, or in a copy
    of it such as `dfo_data_tools.platform.runtime.executor.submit_with_context` takes, to `timeout_seconds` from
    now, less the grace. A door enters it before it submits a job it waits `timeout_seconds`
    for."""
    token = door_read_deadline.set(_graph_deadline(timeout_seconds))
    try:
        yield
    finally:
        door_read_deadline.reset(token)


def _settled(record: DescriptionRecord) -> bool:
    """Whether `record` has every member Datasets fills after the write. A computed record
    with `steps: null` does not, since a later publish fills its steps
    (`dfo_apis.datasets.versions.manifests.version_descriptions.PublishDescriber.settle`)."""
    return record.computed is None or record.steps is not None


def _dataset_rendering(
    frame_ref: FrameRef, *, servable: ServableVersion
) -> Mapping[str, object] | None:
    """The rendering a dataset frame's version record and linked files say it is, or `None`
    when they do not say (`RenderingNotRecorded`)."""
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
    """An omitted observation group's label, built as in `dfo_data_tools.assembler.intents.bind.series_label`.
    Coordinates that have neither `stat_var` nor an entity role are labelled by their raw
    content, so a stored recipe never fails its frame's load."""
    columns = tuple(coordinates)
    if STAT_VAR_COLUMN in coordinates or role_columns(columns=columns):
        return series_label(coordinates=coordinates, columns=columns, labels=labels)
    return ", ".join(f"{column}={value}" for column, value in coordinates.items())


@dataclass(frozen=True)
class _LoadPass:
    """What a load of a frame has when `LiveFrameStore._resolve` goes on to its recipe, its
    citation and the cache: the frame and its bytes' size, the records it read, how its words
    and description label read went, and which reads are due again and when."""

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
    """`graph` supplies entity/provenance labels, and `None` disables them. `spec_reader`
    supplies family labels and the served id a frame ref's revocation check covers. `None`
    disables those labels and narrows the check to the ref's id. Every other dependency is
    required.
    `recipe_reader` supplies a derived frame's rolling anchor, and `None` loads every frame
    without one. `description_reader` supplies each version's description record, and `None`
    loads every frame without one. `allowances` is the ledger each new pinned copy `pin()` makes
    spends from. It has no default: `None` pins without spending, for an operator's import, and
    must be passed as such.
    `dfo_data_tools.indexes.code_index` and `measure_index` are fixed when given. Left out, each read takes the
    indexes the request reads (`get_index`, `get_measure_index`), which can change between
    requests. `now` supplies the clock for expiry checks and reference timestamps.
    `read_budget_seconds` bounds the graph reads of one `load()` from its start, as the module
    docstring describes, for a caller that does not set any door deadline. `frame_max_rows` bounds the
    rows of a canonical frame `load()` decodes, since the whole frame is built in memory. A
    larger frame refuses `missing_rendering`, before its object is fetched when the version's
    facts record its row count. `frame1_max_bytes` is Datasets' `frame1_decode_max_bytes`
    (`dfo_apis.datasets.runtime.config.Frame1DecodeSettings`), which bounds a frame1 document by its
    recorded size as a Datasets read bounds it. A larger document refuses
    `missing_rendering` before its object is fetched, so one stored document is served or
    refused by both surfaces alike. `keeping` is what a pin of a v2 version keeps through
    under `DFO_V2_KEEPING` (`dfo_apis.presentation.frames.pins`), what a release of one ends
    its `hold` row through with the setting on or off, and what a load of one reads its row and
    files through (`dfo_apis.presentation.frames.locate`). `None` pins, releases and loads
    every version on the v1 path.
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
        frame_max_rows: int = PUBLISH_MAX_ROWS,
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

    # -- FrameStore ---------------------------------------------------

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        # Recheck revocation and servability on every load. The cache keeps the frame bytes for
        # good and re-reads the frame's words and description record as they go stale.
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
        # A file of another rendering linked under the version since the frame was cached. The
        # frame loaded afresh includes `rendering`, so the usual load returns the cached frame
        # itself and copies it only after such a link.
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
        """Return `_cached_or_resolved_frame` with the stored `incomplete_after` in its
        manifest (`_with_stored_record`)."""
        frame = self._cached_or_resolved_frame(
            frame_ref, stored=stored, canonical=canonical, deadline=deadline, rendering=rendering
        )
        return self._with_stored_record(
            (frame_ref.spec_id, frame_ref.content_version), frame, stored
        )

    def _with_stored_record(
        self, cache_key: tuple[str, str], frame: ResolvedFrame, stored: StoredVersion
    ) -> ResolvedFrame:
        """`frame` with the `incomplete_after` its version stores, read with the version every
        load reads, and on the way out the reporter verdict its manifest serves
        (`_served_record`). A later mint of a dataset version replaces the first
        (`dfo_apis.datasets.versions.storage.version_store`), so a cached frame takes it on its next load, as it takes
        a version's changed continuations, and the cache keeps the frame that has it. The
        cache keeps the stored description record, so a recheck compares stored with stored,
        and every load states the verdict afresh: a backfill rewrites a dataset version's
        warnings and a run a computed version's run warning row. Neither reads a frame. A
        computed version's verdict reads its recipe and run warning rows in one store read."""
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
        """The cached frame while it is fresh, else the frame `_resolve` loads or refreshes,
        a frame loaded afresh with `rendering`."""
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
                # Another load's refresh of this frame outlasted this load's budget, so this
                # load serves the words the cache has, as a failed refresh does.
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
        """Whether a load at `now` serves `cached` as it stands, reading nothing."""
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
        """`record` with the reporter verdict the version's manifest serves, as the description
        door states it (`description_record.served_record`): a dataset version's stored
        warnings, which reads nothing, or a computed version's derived manifest warnings from
        its serving run row (`derived.served_run_warnings`), left as stored with no
        `recipe_reader`."""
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
        """Load the frame afresh when `cached` is `None`, or refresh what `cached` has that is
        due, and cache the result in place of `cached` if the cache still has it. A frame
        loaded afresh includes `rendering`."""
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
            # A failed refresh of stale words keeps the cached words and their stamps, so no
            # card falls back where it already has a label, and tries again once
            # `RECHECK` has passed.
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
        # Refs the description label read left unread are cached, and read again alone once
        # `RECHECK` has passed, so a card words them at mint for a minute at most.
        if described_read:
            described_retry_at = now + RECHECK if unread else None
        relabel_failed = record_changed and not labels_resolved
        if relabel_failed:
            # A record that changed under a failed label read is cached with its words, which
            # are tried again, and the record read again, once `RECHECK` has passed.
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
        """The load of a frame the cache does not have, for `_resolve`: its refusal checked,
        its record and input records, bytes, structural view and words read, and every word
        due afresh. The frame includes `rendering`."""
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
        """The load of a frame the cache has, for `_resolve`: its record read again when due,
        its structural view computed again when its continuation changed, and its words read
        again when the record changed or they are stale, or else only the refs the last
        description label read left unread, when due. The bytes stay cached."""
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
            # The late steps of a version published without them replace its stored
            # continuations, in the write that fills its record's steps, and the backfill
            # fills those of a version recorded before versions stored them.
            frame = replace(
                frame,
                structural_view=stored_structural_view(
                    frame.frame, continuation=continuation, location=canonical
                ),
                continuation=continuation,
            )
        refreshing = not record_changed and self._words_stale(cached, now=now)
        if record_changed or refreshing:
            # Re-read every word of the cached frame under one stamp: its labels, its
            # anchor's left-out labels, and its citation and source documents, which a
            # record arriving widens to every cited source. The bytes stay cached.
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
                # The new record's names stand, over the cached labels of the refs the
                # failed read left unlabelled. The cached stamps keep the words due.
                labels = {**frame.labels, **labels}
                descriptions = {**frame.descriptions, **descriptions}
                graph_generation, catalogue_build = (
                    frame.graph_generation,
                    frame.catalogue_build,
                )
                words_read_at = cached.words_read_at
            elif unread:
                # A failed description read keeps the labels the cached frame's good reads
                # gave the refs it left unread.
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
            # Only the refs the last description label read left unread are read again,
            # under the cached words' stamps, and the computed variables named afresh. A ref
            # the read confirms has no name drops the label a refresh kept for it.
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
        """Whether a load at `now` reads the cached frame's words again, as the graph client's
        caches decide for their entries: once the graph generation or the bound catalogue
        build differs from the one they were read under (`_read_under`, read without I/O), or
        once they are older than that generation's cache lifetime
        (`dfo_data_tools.platform.generation.stamp.GenerationStamp.max_age_s`: a day for a known generation, an
        hour for an unknown one). Words whose last read failed are stale from `words_retry_at`
        on, and not before. A store with no graph reads no words that can change."""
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
        """The graph generation token a graph read starts under now, and the build of the
        catalogue this load is bound to, joined to the bound release (`current_words_build`), or
        `(None, None)` for a store with no graph."""
        if self._deps.graph is None:
            return None, None
        return self._deps.graph.generation_stamp().token, current_words_build()

    def _description_records(
        self, frame_ref: FrameRef
    ) -> tuple[DescriptionRecord | None, tuple[DescriptionRecord, ...], bool]:
        """The version's description record, the records of the inputs it was computed from
        (`_input_records`), and whether that answer is final. A store with no description
        reader has none, finally. A version with no record yet has none, not final, so a later
        load reads again. A record is final once it and each of its inputs' records is settled
        (`_settled`) and it found every input's record. A stored record that fails validation is logged
        as an error and counts as none, finally, since reading it again returns the same record.

        A failed read raises `DatasetsStoreUnavailable`, which the doors answer as a retryable
        503, as they answer the version read every load makes from the same store. A frame
        loaded without its stored record would mint a card with no description and its
        computed variables named by ref, and the card keeps both.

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
        """The records of the versions a computed version was computed from, in the order its
        record lists them, read in one batch, and whether that answer is final. An input
        without an id is left out, finally. An input with no record yet is left out, not final,
        since the backfill (`dfo_apis.maintenance.descriptions.run_backfill_descriptions`) can write one
        later. An input record that is not settled (`_settled`) is kept for now, since a
        later publish fills its steps. A stored input record that fails validation is logged as an error and leaves
        none, finally. A failed read raises `DatasetsStoreUnavailable`."""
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
        """A derived frame's recipe and the rolling anchor it records, whether that answer is
        final, and whether every label read behind it succeeded.

        A frame that is not derived, and any frame of a store with no recipe reader, has no
        recipe and no anchor, finally. A derived frame with no recipe has none yet, since a recipe can be
        written after the frame is published. Each left-out observation group is labelled from its
        coordinates (`_left_out_label`), over the frame's labels plus one `dfo_apis.presentation.frames.labels.label_refs` read of
        the refs the frame does not label. A label the recipe states is kept."""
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
        """Pin `frame_ref` for `component_id`, and, for a derived frame, each root version its
        recipe names, through every derived root down to the datasets. Returns whether any
        reference was created or reactivated. A v2 version is kept for `holder`, the component
        when `None` (`dfo_apis.presentation.frames.pins`).

        Each frame or root not pinned yet is copied through
        `retention_admission.copy_to_pinned`, spending the pin budget and, for an open `caller`,
        the open callers' budget and its `pin` limit. A spent budget or limit refuses
        the call at the copy it stops, and the copies made before it stand with their units.

        The frame `frame_ref` names is what the card draws, so it must pin or the call refuses.
        Its roots pin so the data it was computed from stays fetchable, and the frame is stored
        without them. The recipes are read first, so a refusal over them pins nothing. A
        derived frame, or a derived root, whose recipe is not written yet refuses
        `recipe_pending`, since the recipe a publish writes after its frame, or a later recipe
        write, makes a retry pin the roots. A derived frame with no recipe that a reference
        already names pins with no roots (`dfo_apis.presentation.frames.pins.recipe_roots`). A store with no recipe reader, and
        a recipe root that names no dataset version, refuse `recipe_unreadable`, a server
        fault no retry clears (`dfo_apis.presentation.wire.refusals`). Then the frame pins,
        and a refusal there pins nothing either. Then each root pins while it is still available: a
        root that aged out of the working tier, was revoked, or cannot be read is left unpinned
        and logged. A root whose pin fails transiently (`TRANSIENT_FRAME_REASONS`) raises it, and
        a retry pins what is left.

        Raises:
            FrameUnavailable: The frame cannot be pinned, its roots cannot be named, or a
                root's pin failed transiently.
            PinBudgetExhausted: The day's pin budget is spent.
            OpenPinBudgetExhausted: The open callers' pin budget is spent.
            PinUnitHeld: A claim has the last unit of a limit.
            CopyClaimUnsettled: The copy ran out of lease before it began.
            AllowanceExhausted: `caller`'s `pin` limit is spent.
        """
        return pins.pin(
            self._deps,
            frame_ref=frame_ref,
            component_id=component_id,
            caller=caller,
            holder=holder,
        )

    def keep_shown(self, *, frame_ref: FrameRef) -> None:
        """Pin the v1 frame a live share slot shows (`pins.keep_shown`)."""
        pins.keep_shown(self._deps, frame_ref)

    def release_pin(self, *, frame_ref: FrameRef, component_id: str) -> None:
        """Remove this component's reference after resolving the artefact digest. The pinned
        copy stays available for other references or inventory sweeps.
        """
        pins.release_pin(self._deps, frame_ref=frame_ref, component_id=component_id)
