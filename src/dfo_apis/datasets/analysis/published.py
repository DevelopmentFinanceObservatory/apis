from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from dfo_frame_grammar import UNIT_COLUMN, Frame, unit_cell_to_json, unit_cells, unit_codes

from dfo_apis.datasets.analysis.recipes.forms import RecipeRecord
from dfo_apis.datasets.analysis.recipes.store import RecipeStore, RecipeWritten, RunWarnings
from dfo_apis.datasets.models.recipe import MAX_ECHO_CHARS, Recipe
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
    render_and_store_frame_file,
)
from dfo_apis.datasets.render.renditions import (
    is_canonical_frame_rendering,
)
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.versions.manifests.description_record import (
    PublishedFrameFacts,
    published_frame_facts,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    computed_inputs,
)
from dfo_apis.datasets.versions.manifests.lineage_incomplete import derived_incomplete_after
from dfo_apis.datasets.versions.manifests.version_descriptions import publish_describer
from dfo_apis.datasets.wire.records.lineage_continuations import (
    derived_continuations,
    lineage_inputs,
)
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    DescriptionDiverges,
    VersionRecord,
    VersionRecordWriter,
)
from dfo_apis.stores.artifacts.inventory import InventoryBatch, InventoryEntry
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
)
from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.output.unit_cells import shared_unit_key
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.wire.problem import Refusal

__all__ = [
    "PublishBytesDiverge",
    "PublishFrameInvalid",
    "PublishLineageDiverge",
    "PublishRecordMissing",
    "PublishResult",
    "StoredFrame",
    "StoredFrameHash",
    "comparable_frame_copies",
    "record_published_frame",
    "store_published_frame",
    "write_frame_recipe",
]


# Fixed row ceiling for publish admission. Coverage cannot estimate the rows analysis-mcp
# computes, and the door builds the whole frame in memory before storing it.
PUBLISH_MAX_ROWS = 250_000


class PublishFrameInvalid(Refusal):
    """Frame grammar rejected `role_keys` or `rows`, or the built frame is one no reader can
    open. Maps to non-retryable `request_invalid` (400), like schema validation failures.
    """

    code = "request_invalid"

    def __init__(self, *, category: str, message: str, pointer: str | None = None) -> None:
        self.category = category
        self.pointer = pointer
        super().__init__(message)


class PublishBytesDiverge(Refusal):
    """This pair already has different frame bytes in storage. Maps to non-retryable
    `publish_conflict` (409). The caller must use the recorded bytes or a new id.
    """

    code = "publish_conflict"
    constraint_id = "publish_requires_matching_frame1_bytes"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} already holds a "
            "stored frame whose content differs from this publish call's frame; refusing "
            "to report success for a digest that was not actually recorded under this "
            "pair. This most likely means the analysis engine that minted this "
            "content_version did not reproduce the same frame on a second run -- publish "
            "the frame already held under this id, or mint a new content_version for the "
            "corrected recipe; retrying with this same frame will refuse identically"
        )


class PublishLineageDiverge(Refusal):
    """This pair has identical stored frame bytes but a different
    `input_content_versions` trace, or step records whose facts differ from the posted
    `steps` (`steps_message`, with `pointer` `/steps`). Because `ocv_` identifies a recipe,
    reporting success would discard the new lineage. Maps to non-retryable
    `publish_conflict` (409), distinguished from byte conflicts by `constraint_id`.
    """

    code = "publish_conflict"
    constraint_id = "publish_requires_matching_input_content_versions"

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        steps_message: str | None = None,
        pointer: str | None = None,
    ) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.pointer = pointer
        if steps_message is not None:
            super().__init__(
                f"{steps_message}; refusing to report success for step records that were not "
                "recorded under this pair. Publish the steps already held under this id, or "
                "mint a new content_version for the other derivation"
            )
            return
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} already holds a "
            "stored frame with this publish call's content but a different input_content_versions "
            "derivation trace than this publish call's own; refusing to report success "
            "for a derivation trace that was not actually recorded under this pair. "
            "This most likely means this content_version was minted twice for genuinely "
            "different inputs -- mint a new content_version for the corrected derivation, "
            "or publish the input_content_versions already held under this id; retrying "
            "with these same claimed inputs will refuse identically"
        )


class PublishRecordMissing(Refusal):
    """The post-write read returned `None` for the version row. The frame
    artefact is stored. This signals a writer/reader mismatch or failed insert.
    Maps to non-retryable `internal_error` (500). Retries with the same wiring
    fail identically.
    """

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} rendered and wrote "
            "its canonical frame to the artifact store, but no version row is readable back "
            "through this door's own snapshot_reader immediately after recording one; this "
            "publish door was composed with a version_writer that does not share "
            "snapshot_reader's own store, or that writer's insert silently failed to land -- "
            "retrying will refuse identically under the same wiring"
        )


@dataclass(frozen=True)
class PublishResult:
    spec_id: str
    content_version: str
    artifact_digest: str
    created: bool
    # The recipe write's outcome, `None` when the publish had no recipe.
    recipe: RecipeWritten | None = None


def frame_lineage(
    *, input_content_versions: Sequence[str], continuations: Sequence[Mapping[str, object]] = ()
) -> FrameLineage:
    """The facts a derived frame stores: its lineage and the continuations of its observation groups."""
    return FrameLineage(
        input_content_versions=list(input_content_versions), continuations=list(continuations)
    )


def _stored_input_content_versions(stored: StoredVersion) -> Sequence[str] | None:
    """The lineage a stored version records, `None` for a dataset version."""
    if isinstance(stored.facts, FrameLineage):
        return stored.facts.input_content_versions
    return None


def write_frame_recipe(
    *,
    recipe_store: RecipeStore,
    spec_id: str,
    content_version: str,
    recipe: Recipe,
    run_warnings: RunWarnings | None = None,
) -> RecipeWritten:
    """Store `recipe` for the frame and index its replay key, with the warnings an Analysis
    run of it raised, `run_warnings` (`RecipeStore.write_recipe`). Return whether this call
    creates the row and the hashes the row has, which for a frame already with a matching
    recipe are the stored row's.
    """
    return recipe_store.write_recipe(
        published_recipe_record(spec_id=spec_id, content_version=content_version, recipe=recipe),
        route="recipe",
        run_warnings=run_warnings,
    )


def published_recipe_record(*, spec_id: str, content_version: str, recipe: Recipe) -> RecipeRecord:
    """The record `write_frame_recipe` stores for `recipe` under the frame's pair."""
    return RecipeRecord(
        spec_id=spec_id,
        content_version=content_version,
        normal_form_hash=recipe.normal_form_hash,
        replay_key=recipe.replay_key,
        body=recipe.stored_body(),
    )


def _root_frames(body: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """The dataset and version of each root of the recipe `body`, with an empty text for what a
    root leaves out (`VersionRecord.recipe_roots`)."""
    roots = body.get("roots")
    named: list[tuple[str, str]] = []
    for root in roots if isinstance(roots, list) else []:
        dataset = root.get("dataset") if isinstance(root, Mapping) else None
        held = dataset if isinstance(dataset, Mapping) else {}
        spec_id, version = held.get("spec_id"), held.get("content_version")
        named.append(
            (
                spec_id if isinstance(spec_id, str) else "",
                version if isinstance(version, str) else "",
            )
        )
    return tuple(named)


def rows_over_ceiling(count: int, *, ceiling: int) -> OverCeilingError:
    """The `over_ceiling` refusal of a frame of `count` rows, more than `ceiling`."""
    detail = (
        f"published frame has {count} rows, exceeding the sync materialisation ceiling of "
        f"{ceiling} rows"
    )
    return OverCeilingError(detail, detail=detail, ceiling_kind="rows", count=count, cap=ceiling)


type StoredFrameHash = Callable[[Sequence[StoredArtifactLocation]], str | None]
"""The frame hash of a pair's stored frame, read from the pair's links
(`render.stored_frame_sha256`), as `record_published_frame` compares a pair recorded without
one."""


@dataclass(frozen=True)
class StoredFrame:
    """A frame `store_published_frame` stored, as `record_published_frame` records it.

    It has no frame. `canonical` and `frame_file` are the two artefacts stored, `inventory`
    the rows their writes owe (`artifact_store.InventoryBatch.entries`), and `facts` what the
    record and checks read of the frame (`description_record.PublishedFrameFacts`), whose size
    follows the frame's distinct cells and its distinct provenance, unit and method sequences,
    as the records written from it do."""

    spec_id: str
    content_version: str
    canonical: ArtifactRecord
    frame_file: ArtifactRecord
    inventory: tuple[InventoryEntry, ...]
    facts: PublishedFrameFacts


def store_published_frame(
    *,
    frame: Frame,
    spec_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
    site: PublicSiteSettings,
    prepared_at: datetime,
    ceiling: int = PUBLISH_MAX_ROWS,
) -> StoredFrame:
    """Store `frame` as the canonical frame and frame file of `spec_id` at `content_version`,
    and read what its record and checks need of it, so the caller can free it before any
    record is read or written (`StoredFrame`). It runs inside the publish's reservation and
    neither reads nor writes a record: its stores write through a `deferred` view
    (`artifact_store.ArtifactStore.deferred`), whose inventory rows `record_published_frame`
    writes.

    Raises:
        OverCeilingError: `rows`, `frame` has more than `ceiling` rows.
        PublishFrameInvalid: `invalid_unit` at `/rows`, a unit ref in `frame` spells the key
            text of a converted or composed unit (`dfo_data_tools.materialise.output.unit_cells.shared_unit_key`).
    """
    if frame.num_rows > ceiling:
        raise rows_over_ceiling(frame.num_rows, ceiling=ceiling)

    unit_column = frame.table.column(UNIT_COLUMN)
    shared = shared_unit_key(
        cells=[unit_cell_to_json(cell) for cell in unit_cells(unit_column, unit_codes(unit_column))]
    )
    if shared is not None:
        # Presentation groups rows by each unit's key text and refuses a frame that shares one.
        raise PublishFrameInvalid(
            category="invalid_unit",
            message=(
                f"the unit ref {shared[:MAX_ECHO_CHARS]!r} reads as the same text as a converted or composed "
                "unit in this frame; units must read apart"
            ),
            pointer="/rows",
        )

    batch = InventoryBatch()
    deferred = artifact_store.deferred(batch)
    canonical = render_and_store_canonical_frame(
        frame_chunks=(frame,),
        subject_id=spec_id,
        content_version=content_version,
        artifact_store=deferred,
    )
    frame_file = render_and_store_frame_file(
        frame_chunks=lambda: iter((frame,)),
        subject_id=spec_id,
        content_version=content_version,
        prepared_at=prepared_at,
        site=site,
        artifact_store=deferred,
    )
    return StoredFrame(
        spec_id=spec_id,
        content_version=content_version,
        canonical=canonical,
        frame_file=frame_file,
        inventory=batch.entries,
        facts=published_frame_facts(frame),
    )


def comparable_frame_copies(
    locations: Sequence[StoredArtifactLocation], *, frame1_max_bytes: int
) -> list[StoredArtifactLocation]:
    """The links of a pair a read of its stored frame may request
    (`render.linked_stored_frame`): its canonical frames, and its frame1 documents within
    `frame1_max_bytes`, which the read passes over unread past it. These are the copies a
    comparison prices (`pricing.stored_frame_compare`)."""
    return [
        location
        for location in locations
        if is_canonical_frame_rendering(location.rendering)
        or (location.media_type == FRAME1_MEDIA_TYPE and location.size_bytes <= frame1_max_bytes)
    ]


def record_published_frame(
    stored: StoredFrame,
    *,
    input_content_versions: Sequence[str],
    snapshot_reader: SnapshotReader,
    version_writer: VersionRecordWriter,
    stored_frame_hash: StoredFrameHash,
    trace_id: str | None = None,
    recipe: Recipe | None = None,
    recipe_store: RecipeStore | None = None,
    run_warnings: RunWarnings | None = None,
    steps: Sequence[Step] | None = None,
    enrichment: EnrichmentLookup | None = None,
    refuse_steps: Callable[[], None] | None = None,
) -> PublishResult:
    """Record the frame `stored` names and verify the stored version, with no reservation.

    In order: write the inventory rows `stored` owes (`VersionRecordWriter.write_inventory`),
    derive the lineage, then check for an existing version. Revocation of the version, or the
    withdrawal at any depth of one it was computed from, takes precedence. The transaction that
    records a version judges it, with the roots of `recipe`, so a first publish so refused leaves
    no version behind. A
    matching frame and lineage link this call's canonical frame and frame file where the
    pair's have no servable location and return `created=False`, while divergence raises the
    matching conflict. Otherwise record the version, its links and its description in one
    transaction (`VersionRecordWriter.record_version`), then reread it to verify the winning
    frame, lineage, and revocation state. `created` comes from the writer's insert result.
    Missing read-back raises `PublishRecordMissing`. `artifact_digest` is the digest the stored
    pair links as its frame file (`render.FRAME_FILE_OPTIONS`), the file a format 2 ref names,
    which is another call's when that call's encoding of the file is linked.

    Frames match by the stored version's frame hash. A pair that records none is compared by
    `stored_frame_hash` over its links.

    A `recipe` goes to `recipe_store` after the version is verified, whether this call or an
    earlier one recorded it, with `run_warnings`, the warnings the analysis runner's run raised
    (`RecipeStore.write_recipe`). It does not take any part in the body comparison. The caller refuses a
    `recipe` with no `recipe_store` before it stores anything (`PublishRecipeStoreMissing`). A
    `recipe` the store refuses (`RecipeStore.write_refusal`) raises `RecipeFormRefused` once the
    inventory rows are written and before anything else is recorded, so a refused publish
    does not leave any version behind and its stored objects inventoried, which the sweep counts: one
    stating version 2 outside the canonical form (`recipe_store.form_refusal`, which the doors
    also ask before they store anything) and, while the write fence is on, a version 1 recipe
    the sweep cannot bring to version 2, which is otherwise stored as sent and logged
    (`RecipeStore.write_recipe`). The check can read records, so it runs here, with
    nothing, and the stored bytes stay unlinked in the working tier.

    `refuse_steps`, when given, runs once the inventory rows are written and the recipe is
    accepted, and raises to refuse the posted `steps` (the door's `reporters_summed` check), so
    that refusal leaves the stored objects inventoried too.

    `steps` go to the version's description record, written in the version row's transaction
    (`version_descriptions.publish_describer`), `None` when the publish included none. A pair
    already recorded gets its record when it has none, and a record with `steps: null`
    takes the posted steps once. Posted steps whose facts differ from the recorded ones raise
    `PublishLineageDiverge` at `/steps` before anything is linked, and a publish without steps
    leaves recorded steps as they are. `enrichment` reads the labels the record names. `None`
    reads none.
    """
    spec_id, content_version = stored.spec_id, stored.content_version
    canonical, frame_file = stored.canonical, stored.frame_file
    published_frame_sha256 = stored.facts.frame_sha256
    recipe_record = (
        None
        if recipe is None
        else published_recipe_record(
            spec_id=spec_id, content_version=content_version, recipe=recipe
        )
    )
    if stored.inventory:
        with phase("record"):
            version_writer.write_inventory(
                stored.inventory, subject_id=spec_id, content_version=content_version
            )
    if recipe_record is not None and recipe_store is not None:
        with phase("recipe"):
            refused = recipe_store.write_refusal(recipe_record)
        if refused is not None:
            raise refused
    if refuse_steps is not None:
        refuse_steps()

    with phase("lineage"):
        inputs = lineage_inputs(
            steps_inputs=None if steps is None else computed_inputs(steps),
            lineage=FrameLineage(input_content_versions=input_content_versions),
        )
        continuations = derived_continuations(inputs, reader=snapshot_reader)
        incomplete = derived_incomplete_after(
            inputs, reader=snapshot_reader, cells=stored.facts.cells
        )
    requested = replace(
        frame_lineage(input_content_versions=input_content_versions, continuations=continuations),
        incomplete_after=None if incomplete is None else incomplete.entries,
        incomplete_after_built_at=None if incomplete is None else incomplete.built_at,
    )
    version = VersionRecord(
        subject_id=spec_id,
        subject_kind="spec",
        content_version=content_version,
        schema_version=1,
        facts=requested,
        artifacts=(canonical, frame_file),
        frame_sha256=published_frame_sha256,
        recipe_roots=() if recipe_record is None else _root_frames(recipe_record.body),
    )

    def _described() -> VersionRecord:
        """`version` with its describer, whose label read waits on the graph
        (`version_descriptions.publish_describer`)."""
        return replace(
            version,
            describer=publish_describer(
                version, steps=steps, facts=stored.facts, enrichment=enrichment
            ),
        )

    def _record_described(record: VersionRecord) -> bool:
        """Record `record` with its description, refusing steps the stored record
        contradicts."""
        try:
            return version_writer.record_version(record, trace_id=trace_id)
        except DescriptionDiverges as exc:
            raise PublishLineageDiverge(
                spec_id=spec_id,
                content_version=content_version,
                steps_message=str(exc),
                pointer=exc.pointer,
            ) from exc

    def _recorded_frame_matches(
        existing: StoredVersion, locations: Sequence[StoredArtifactLocation] | None = None
    ) -> bool:
        """Whether `existing` has this call's frame, by its frame hash, else by the hash of
        its stored frame (`stored_frame_hash`). A version with no hash to name its frame by
        does not match. `locations` are the pair's when the caller has them, else they are
        read."""
        if existing.frame_sha256 is not None:
            return existing.frame_sha256 == published_frame_sha256
        if locations is None:
            locations = snapshot_reader.read_artifact_locations(spec_id, content_version)
        return stored_frame_hash(locations) == published_frame_sha256

    def _raise_if_revoked(state: VersionState | None) -> None:
        """Refuse a version that is withdrawn, or was computed from one that is."""
        if state is not None and state.revocation is not None:
            raise SnapshotRevoked(
                id=spec_id, content_version=content_version, reason=state.revocation.reason
            )

    def _raise_if_diverges(existing: StoredVersion) -> None:
        """Compare stored lineage after the caller confirms the frame bytes match."""
        stored_lineage = _stored_input_content_versions(existing)
        if stored_lineage is None or list(stored_lineage) != list(requested.input_content_versions):
            raise PublishLineageDiverge(spec_id=spec_id, content_version=content_version)

    def _store_recipe() -> RecipeWritten | None:
        if recipe_record is None or recipe_store is None:
            return None
        with phase("recipe"):
            return recipe_store.write_recipe(
                recipe_record, route="publish", run_warnings=run_warnings
            )

    with phase("check"):
        existing_version = snapshot_reader.read_version(spec_id, content_version)
        if existing_version is not None:
            _raise_if_revoked(snapshot_reader.read_version_state(spec_id, content_version))
            if not _recorded_frame_matches(existing_version):
                raise PublishBytesDiverge(spec_id=spec_id, content_version=content_version)
            _raise_if_diverges(existing_version)
            # The version row stands. This writes or settles its description record only.
            with phase("record"):
                _record_described(replace(_described(), artifacts=()))
            # Each link is kept while its file has a servable location.
            with phase("record"):
                linked = [
                    version_writer.record_artifact(
                        subject_id=spec_id,
                        content_version=content_version,
                        artifact=artifact,
                        trace_id=trace_id,
                    )
                    for artifact in (canonical, frame_file)
                ]
            linked_digest = linked[-1]
            written = _store_recipe()
            return PublishResult(
                spec_id=spec_id,
                content_version=content_version,
                artifact_digest=linked_digest,
                created=False,
                recipe=written,
            )

    with phase("record"):
        created = _record_described(_described())

    with phase("verify"):
        recorded = snapshot_reader.read_version_state(spec_id, content_version)
    if recorded is None:
        raise PublishRecordMissing(spec_id=spec_id, content_version=content_version)
    _raise_if_revoked(recorded)
    if not _recorded_frame_matches(recorded.version, recorded.locations):
        raise PublishBytesDiverge(spec_id=spec_id, content_version=content_version)
    _raise_if_diverges(recorded.version)
    # A concurrent first publish can link another encoding of the file, which the link keeps.
    linked_digest = next(
        (
            location.artifact_digest
            for location in recorded.locations
            if location.rendering == frame_file.rendering
        ),
        None,
    )
    if linked_digest is None:
        raise PublishRecordMissing(spec_id=spec_id, content_version=content_version)
    written = _store_recipe()

    return PublishResult(
        spec_id=spec_id,
        content_version=content_version,
        artifact_digest=linked_digest,
        created=created,
        recipe=written,
    )
