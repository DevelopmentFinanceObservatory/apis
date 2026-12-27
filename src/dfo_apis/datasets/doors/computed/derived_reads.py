"""Reads of a derived frame: a frame the analysis runner, or a client through the publish door,
stored under an `ops_` id and an `ocv_` content version.

`read_derived_manifest` gives the facts a client builds a Dataset from, in one read:

- `retention`: the frame's retention (`retention.version_retention`), `pinned` or `held_until`;
- `recipe`: the stored recipe's `schema_version` as stored, its hashes, execution identity,
  `tree` and `roots`;
- `roots`: each root dataset version once, with the rendering its frame was read with,
  `groupby` included, and `party_totals_left_out`, the entries of the root version's
  `trace.party_totals_left_out` (`root_reads`), absent when that version's read did not leave any group
  total out.
- `resolved_periods`: each period the recipe states relative to the latest, with the period it
  resolved to (`analysis.resolved_periods`), and `anchor`, the recipe's rolling anchor;
- `left_out`: every observation group a step of the recipe dropped for a data gap, each naming its
  coordinates, its step (verb and node index), the step input it came from, the reason and its
  rows, as the run that stored the recipe recorded them (`analysis.left_out_of`), with
  `left_out_complete`. Both are null for a recipe stored without them, as one a client
  published, and `recipe` is null, with no roots, for a frame published
  without a recipe.
- `citation`: the sources of every root, the merged root-version citations, each source
  once.
- `move_facts`: the record of the frame's move facts stored for its frame file under the
  serving stamp (`datasets.move_facts`, `VersionRecordWriter.read_derived_facts`),
  written by the last analysis run under that stamp that computed the frame
  (`manifest_models.derived_frame_facts`, `analysis.derived_facts_stamp`). The read takes the
  frame file already in the version's servable listing and reads that one record, so it
  reads no answer, no recipe hash, no root and no frame. The record
  describes the frame's bytes, so a recipe rewrite leaves it. Null for a file with no record
  under the serving stamp, as for a frame a client published, one no run has computed since
  the stamp moved, or one whose servable listing has no frame file, for a run whose result
  stated none, and for a record this build cannot read;
- `warnings`: the warnings Analysis runs of the recipe raised under an overlap policy the
  request serves, one per code (`frame_warnings`), empty for a frame stored without a recipe.

A version with no record, or whose inputs the store cannot name, refuses `snapshot_not_found`,
one revoked or computed at any depth from a withdrawn version `snapshot_revoked`, and a frame
past retention `artifact_expired`. A check the store cannot make answers a retryable
`service_unavailable` (`store_errors.store_answering`).

`render_derived_file` writes the frame in the format the file selector names
(`doors.files.selector_options`): `csv`, `xlsx` or `parquet`, alone or in a bundle zip beside the
Data Package documents in a dataset bundle (`dfo_data_tools.materialise.download.bundle.assemble_bundle`), citing the
sources the frame's `provenance` column names from its roots' citations. A declared composite
there is cited by its component tables (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`), as its
root's citation names them, and named with what it adds or reads
(`dfo_data_tools.materialise.download.bundle_sources.composite_notes`). A derived frame's files
have the frame's grammar columns, the frame layout, so `layout` takes only `frame`. Bare
Parquet is the frame file the publish stored beside the canonical frame
(`render.render_and_store_frame_file`), the file a format 2 ref's `artifact.digest` names, as a
dataset version's file selector serves the file its ref names: a flat file whose `unit` is
text, a ref as its string and a converted or composed unit as its JCS text. A frame whose file
is gone, past retention or published before frames stored one, renders it again from the
canonical frame, which gives the same bytes, and stores it through the caller's deferred view of
the artefact store, inside the caller's ledger reservation. Once the reservation ends the caller
writes the file's inventory rows and links it under the version (`link_frame_file`), so the next
request reads it in place of rendering it again. Every other file renders from the canonical
frame and is not stored.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from dfo_frame_grammar import Frame

from dfo_apis.datasets.analysis.derived import (
    frame_warnings,
    merged_citation,
    recipe_citation,
    recipe_roots,
    root_citation,
    root_facts,
    stored_recipe_roots,
)
from dfo_apis.datasets.analysis.recipes.forms import (
    RecipeRecord,
)
from dfo_apis.datasets.analysis.recipes.store import (
    RecipeReader,
    RunWarnings,
    check_stored_recipe,
)
from dfo_apis.datasets.analysis.runner.requests import resolved_periods
from dfo_apis.datasets.frames.party_totals import TRACE_KEY
from dfo_apis.datasets.models.manifest import (
    CitationModel,
    MoveFactsModel,
    RecordRead,
    RetentionModel,
    derived_frame_facts,
)
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.models.recipe import Recipe
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_frame_file,
)
from dfo_apis.datasets.render.renditions import (
    frame_file_location,
    refuse_frame1_past_decode_bound,
    stored_frame_location,
)
from dfo_apis.datasets.render.retention import version_retention
from dfo_apis.datasets.store_errors import (
    DatasetsStoreUnavailable,
    read_stored_frame,
    store_answering,
)
from dfo_apis.datasets.versions.manifests.description_facts import reader_warnings
from dfo_apis.datasets.wire.codes.snapshot import ArtifactExpired
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecordWriter
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import InventoryBatch
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotReader,
    StoredArtifactLocation,
    read_servable_version,
)
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import overlapping_reporters
from dfo_data_tools.materialise.download.bundle import (
    ArtifactEntry,
    BundleContext,
    BundleLinks,
    MemberProvenance,
    assemble_bundle,
)
from dfo_data_tools.materialise.download.bundle_columns import TableScan, column_docs, summary_line
from dfo_data_tools.materialise.download.bundle_naming import (
    bare_file_name,
    sources_slug,
    zip_file_name,
)
from dfo_data_tools.materialise.download.bundle_sources import composite_notes, source_provenance
from dfo_data_tools.materialise.output.formats import (
    Rendering,
    Table,
    column_cells,
    frame_entity_columns,
    table_schema_for,
    write_csv,
    write_excel,
    write_parquet,
)
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_PLAIN = Rendering()
_WRITERS = {"csv": write_csv, "xlsx": write_excel, "parquet": write_parquet}
_TAG_LENGTH = 6

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class DerivedReads:
    """The stores a derived read reads, and `version_writer`, which links a frame file a read
    stored again."""

    snapshot_reader: SnapshotReader
    version_writer: VersionRecordWriter
    artifact_store: ArtifactStore
    recipe_reader: RecipeReader
    facts_stamp: str
    """The stamp a derived frame's move facts record is read under
    (`analysis.derived_facts_stamp`)."""
    now: Clock
    frame1_max_bytes: int
    """`DatasetsBuildSettings.frame1_decode_max_bytes`, the largest frame1 document a read
    decodes."""


def root_reads(
    reader: SnapshotReader, roots: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], CitationModel]:
    """`roots` as the derived manifest serves them, and their citations merged
    (`roots_citation`), from one version read per root. A root whose version's trace lists
    `party_totals_left_out` entries includes them under that key. Any other root is served as
    the recipe names it. Ref roots keep the recipe's shape, so the key belongs to the derived
    manifest alone."""
    served: list[dict[str, Any]] = []
    citations: list[CitationModel] = []
    for root in roots:
        facts = root_facts(reader, root)
        if facts is None:
            served.append(dict(root))
            continue
        citations.append(CitationModel.model_validate(facts.citation))
        left_out = facts.trace.get(TRACE_KEY)
        served.append(
            {**root, TRACE_KEY: list(cast("Sequence[Any]", left_out))} if left_out else dict(root)
        )
    return served, merged_citation(citations)


def full_recipe_citation(
    reader: SnapshotReader, record: RecipeRecord | None
) -> CitationModel | None:
    """`recipe_citation` when the recipe has roots and each of them can be cited, else `None`,
    for a caller that must name every source of the frame."""
    roots = stored_recipe_roots(record)
    citations = [root_citation(reader, root) for root in roots]
    cited = [citation for citation in citations if citation is not None]
    if not roots or len(cited) != len(roots):
        return None
    return merged_citation(cited)


@dataclass(frozen=True, kw_only=True)
class DerivedManifestFacts:
    """What `read_derived_manifest` gives. See the module docstring."""

    spec_id: str
    content_version: str
    retention: RetentionModel
    recipe: Recipe | None
    roots: list[dict[str, Any]]
    citation: CitationModel
    move_facts: MoveFactsModel | None
    warnings: list[dict[str, Any]]


def read_derived_manifest(
    *,
    spec_id: str,
    content_version: str,
    reads: DerivedReads,
    site: PublicSiteSettings,
    serving_policy: frozenset[str],
    read_facts: bool = True,
) -> DerivedManifestFacts:
    """The facts of the derived frame `{spec_id, content_version}`, its frame file named under
    `site` and its warnings read under `serving_policy` (`frame_warnings`):
    `analysis.overlapping_reporters` of the code index the request reads
    (`deps.Deps.code_index`), the set an Analysis run of the same request evaluates with and
    keys its answer on. See the module docstring. With `read_facts` false the move facts record is left
    unread and `move_facts` is `None`, for a caller that states a record it read already.

    Raises:
        SnapshotNotFound: The version has no record, or the store cannot name its inputs.
        SnapshotRevoked: The version, or one it was computed from at any depth, is taken down.
        DatasetsStoreUnavailable: The store could not be read, so nothing is served.
        ArtifactExpired: No servable stored frame is left.
        StoredRecipeInvalid: An anchored recipe has a rolling entry that does not parse.
    """
    now = reads.now()
    with store_answering("the check of a derived frame"):
        stored = read_servable_version(
            reads.snapshot_reader, subject_id=spec_id, content_version=content_version, now=now
        )
    if stored_frame_location(stored.servable) is None:
        raise ArtifactExpired(id=spec_id, content_version=content_version)
    retention = version_retention(
        reads.snapshot_reader, subject_id=spec_id, content_version=content_version, now=now
    )
    stored_recipe = reads.recipe_reader.read_recipe_with_warnings(
        spec_id=spec_id, content_version=content_version
    )
    record, rows = (None, []) if stored_recipe is None else stored_recipe
    recipe = None if record is None else Recipe.model_validate(record.body)
    if record is not None and recipe is not None and recipe.anchor is not None:
        # Only a recipe with a rolling anchor has its tree walked here, for the periods it
        # states (`resolved_periods`), so only its entries need to parse.
        check_stored_recipe(record.body, spec_id=spec_id, content_version=content_version)
    roots, citation = root_reads(
        reads.snapshot_reader,
        [] if recipe is None else recipe_roots(recipe.model_dump(mode="json")["roots"]),
    )
    return DerivedManifestFacts(
        spec_id=spec_id,
        content_version=content_version,
        retention=retention,
        recipe=recipe,
        roots=roots,
        citation=citation,
        move_facts=_recorded_facts(
            stored.servable,
            spec_id=spec_id,
            content_version=content_version,
            reads=reads,
            site=site,
        )
        if read_facts
        else None,
        warnings=frame_warnings(rows, serving_policy=serving_policy),
    )


def _recorded_facts(
    servable: Sequence[StoredArtifactLocation],
    *,
    spec_id: str,
    content_version: str,
    reads: DerivedReads,
    site: PublicSiteSettings,
) -> MoveFactsModel | None:
    """The facts the record of the frame file among `servable`, the version's servable
    listing, states under the serving stamp (`VersionRecordWriter.read_derived_facts`,
    `manifest_models.derived_frame_facts`), `None` for no frame file, a record unread or a
    record of none."""
    location = frame_file_location(servable, site=site)
    if location is None:
        return None
    return record_facts(
        derived_frame_facts(
            reads.version_writer.read_derived_facts(
                subject_id=spec_id,
                content_version=content_version,
                artifact_digest=location.artifact_digest,
                stamp=reads.facts_stamp,
            ),
            subject_id=spec_id,
            artifact_digest=location.artifact_digest,
        )
    )


def record_facts(record: RecordRead | None) -> MoveFactsModel | None:
    """The facts `record`, a derived frame's record read under the serving stamp, states:
    `None` for a record unread, unreadable or of none."""
    if record is None or record.facts is None:
        return None
    return MoveFactsModel.model_validate(record.facts)


def manifest_body(facts: DerivedManifestFacts) -> dict[str, Any]:
    """`facts` as the derived manifest route answers them (`doors.derived.DerivedManifest`)."""
    body: dict[str, Any] = {
        "spec_id": facts.spec_id,
        "content_version": facts.content_version,
        "retention": facts.retention.model_dump(mode="json"),
        "citation": facts.citation.model_dump(mode="json"),
        "roots": facts.roots,
        "recipe": None,
        "resolved_periods": [],
        "anchor": None,
        "left_out": None,
        "left_out_complete": None,
        "move_facts": None
        if facts.move_facts is None
        else facts.move_facts.model_dump(mode="json"),
        "warnings": [],
    }
    recipe = facts.recipe
    if recipe is None:
        return body
    anchor, left_out = recipe.anchor, recipe.left_out
    return {
        **body,
        "recipe": {
            "schema_version": recipe.schema_version,
            "normal_form_hash": recipe.normal_form_hash,
            "replay_key": recipe.replay_key,
            "execution_identity": recipe.execution_identity,
            "tree": recipe.tree,
            "roots": recipe.roots,
            # The owner's mark, which tells an accepted version 1 row from one the sweep may
            # still settle (`replay_verdict.FrozenReason.ACCEPTED`).
            **({} if recipe.frozen is None else {"frozen": recipe.frozen}),
        },
        "resolved_periods": list(
            resolved_periods(
                recipe.tree,
                period=None if anchor is None else anchor.period,
                rule=None if anchor is None else anchor.rule,
            )
        ),
        "anchor": None if anchor is None else anchor.model_dump(mode="json"),
        "left_out": None
        if left_out is None
        else [series.model_dump(mode="json") for series in left_out.series],
        "left_out_complete": None if left_out is None else left_out.complete,
        "warnings": facts.warnings,
    }


# --- Files ---------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class DerivedFile:
    """One rendered file of a derived frame, with the rows and columns of its data table.
    `stored_again` is the frame file this render stored again because its stored copy was
    gone, which its caller links once its reservation ends (`link_frame_file`), else `None`."""

    data: bytes
    media_type: str
    file_name: str
    rows: int
    columns: int
    stored_again: ArtifactRecord | None = None


@dataclass(frozen=True, kw_only=True)
class _StoredFrame:
    """The derived version's stored frame, when its bytes were first stored, and the version's
    servable locations."""

    table: Frame
    stored_on: datetime
    servable: Sequence[StoredArtifactLocation]


@dataclass(frozen=True, kw_only=True)
class DerivedFrameSource:
    """Where the derived version's stored frame is read from (`locate_derived_frame`): its
    location, the version's servable locations, the citation of its stored recipe's roots
    (`recipe_citation`) and its run warning rows, each read from records before the frame is."""

    spec_id: str
    content_version: str
    location: StoredArtifactLocation
    servable: Sequence[StoredArtifactLocation]
    citation: CitationModel
    run_warnings: Sequence[RunWarnings]


def locate_derived_frame(
    *, spec_id: str, content_version: str, reads: DerivedReads
) -> DerivedFrameSource:
    """The stored frame of the derived version, located from its record before any byte is
    read, with the citation of its stored recipe's roots (`recipe_citation`) and the warnings of
    its runs, so a caller makes
    these refusals and these record reads before it takes a ledger reservation (`pricing`,
    rules 2 and 3).

    Raises:
        SnapshotNotFound: The version has no record, or the store cannot name its inputs.
        SnapshotRevoked: The version, or one it was computed from at any depth, is taken down.
        DatasetsStoreUnavailable: The store could not be read, so nothing is served.
        ArtifactExpired: No servable stored frame is left.
        OverCeilingError: `bytes`, for a frame1 document past `reads.frame1_max_bytes`.
    """
    with store_answering("the check of a derived frame"):
        stored = read_servable_version(
            reads.snapshot_reader,
            subject_id=spec_id,
            content_version=content_version,
            now=reads.now(),
        )
    location = stored_frame_location(stored.servable)
    if location is None:
        raise ArtifactExpired(id=spec_id, content_version=content_version)
    refuse_frame1_past_decode_bound(location, max_bytes=reads.frame1_max_bytes)
    stored_recipe = reads.recipe_reader.read_recipe_with_warnings(
        spec_id=spec_id, content_version=content_version
    )
    record, rows = (None, []) if stored_recipe is None else stored_recipe
    return DerivedFrameSource(
        spec_id=spec_id,
        content_version=content_version,
        location=location,
        servable=stored.servable,
        citation=recipe_citation(reads.snapshot_reader, record),
        run_warnings=rows,
    )


def _read_stored_frame(source: DerivedFrameSource, *, reads: DerivedReads) -> _StoredFrame:
    """The stored frame `source` locates.

    Raises:
        ArtifactExpired: The stored frame's bytes are gone.
        StoredFrameUnreadable: The stored frame's bytes do not read as a frame.
    """
    location = source.location
    try:
        data = reads.artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        raise ArtifactExpired(id=source.spec_id, content_version=source.content_version) from None
    created = location.created_at
    # A store that drops the zone records UTC, as every write stamps it.
    stored_on = created if created.tzinfo is not None else created.replace(tzinfo=UTC)
    return _StoredFrame(
        table=read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        ),
        stored_on=stored_on,
        servable=source.servable,
    )


def _frame_file(
    frame: _StoredFrame,
    *,
    spec_id: str,
    content_version: str,
    reads: DerivedReads,
    site: PublicSiteSettings,
) -> tuple[bytes, str, ArtifactRecord | None]:
    """The bytes and media type of the derived version's frame file, and the file stored again
    when it was: the stored one, else one rendered again from `frame` and stored through
    `reads.artifact_store` (`render.render_and_store_frame_file`), the same bytes, which the
    caller links once its reservation ends (`link_frame_file`)."""
    location = frame_file_location(frame.servable, site=site)
    if location is not None:
        try:
            data = reads.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except ArtifactNotFoundError:
            pass
        else:
            return data, location.media_type, None
    rendered = render_and_store_frame_file(
        frame_chunks=lambda: iter((frame.table,)),
        subject_id=spec_id,
        content_version=content_version,
        prepared_at=frame.stored_on,
        site=site,
        artifact_store=reads.artifact_store,
    )
    data = reads.artifact_store.get(artifact_digest=rendered.artifact_digest, tier=Tier.working)
    return data, rendered.media_type, rendered


def restore_frame_file(
    source: DerivedFrameSource, *, reads: DerivedReads, site: PublicSiteSettings
) -> ArtifactRecord | None:
    """Store the derived version's frame file again from the stored frame `source` locates, as
    `_frame_file` does for a file that is gone, the same bytes under the same digest, and
    return it for the caller to link once its reservation ends (`link_frame_file`), or `None`
    when the stored file was there after all. The digest link of a derived member renews
    through this (`doors.derived.renew_derived_link`).

    Raises:
        ArtifactExpired, StoredFrameUnreadable: As `_read_stored_frame`.
    """
    frame = _read_stored_frame(source, reads=reads)
    return _frame_file(
        frame,
        spec_id=source.spec_id,
        content_version=source.content_version,
        reads=reads,
        site=site,
    )[2]


def link_frame_file(
    stored_again: ArtifactRecord | None,
    batch: InventoryBatch,
    *,
    spec_id: str,
    content_version: str,
    reads: DerivedReads,
) -> None:
    """Write the inventory rows in `batch`, those a derived render's deferred stores owe
    (`ArtifactStore.deferred`), then link `stored_again`, the frame file it stored again, under
    the version. Its caller's reservation has ended, so neither write waits under it. A write
    that fails is logged, and the bytes the render made are served all the same."""
    try:
        if batch.entries:
            reads.version_writer.write_inventory(
                batch.entries, subject_id=spec_id, content_version=content_version
            )
        if stored_again is not None:
            reads.version_writer.record_artifact(
                subject_id=spec_id, content_version=content_version, artifact=stored_again
            )
    except DatasetsStoreUnavailable as exc:
        logger.warning("Linking the frame file of %s %s failed: %s", spec_id, content_version, exc)


def _provenance_refs(table: Table) -> list[str]:
    """The distinct refs of `table`'s `provenance` column, in first-seen order."""
    if PROVENANCE_COLUMN not in table.columns:
        return []
    refs = column_cells(table, PROVENANCE_COLUMN)
    return [ref for ref in dict.fromkeys(refs) if isinstance(ref, str)]


def render_derived_file(
    source: DerivedFrameSource,
    *,
    options: MintOptions,
    reads: DerivedReads,
    site: PublicSiteSettings,
    code_index: CodeIndex,
) -> DerivedFile:
    """The derived frame's file in `options`' format, alone or in a bundle, from the frame
    `source` locates (`locate_derived_frame`), citing the sources `source` includes, so the
    render reads no record. A bundle's composite notes read the serving code index,
    `dfo_data_tools.indexes.code_index`, and its README states the warnings the derived manifest
    serves under that index (`frame_warnings`), those about how DFO prepared the frame left out
    (`description_facts.reader_warnings`). A bare Parquet file whose stored copy is gone is stored again
    through `reads.artifact_store`, the caller's deferred view, and named in
    `DerivedFile.stored_again` for the caller to link (`link_frame_file`). See the module
    docstring.

    Raises:
        ArtifactExpired, StoredFrameUnreadable: As `_read_stored_frame`.
        ExcelLimitError, ExcelIllegalCharacterError, ParquetSizeBoundError: The writer's.
    """
    spec_id, content_version = source.spec_id, source.content_version
    frame = _read_stored_frame(source, reads=reads)
    table, prepared_at = frame.table, frame.stored_on
    rows, columns = table.num_rows, len(table.columns)
    citation = source.citation.sources_by_ref()
    provenance_refs = _provenance_refs(table)
    sources = tuple(
        source_provenance(
            ref, cited.model_dump(mode="json") if (cited := citation.get(ref)) else None
        )
        for ref in dict.fromkeys(
            dataset for ref in provenance_refs for dataset in provenance_datasets(ref)
        )
    )
    slug = sources_slug([source.name for source in sources])
    tag = content_version.removeprefix("ocv_")[:_TAG_LENGTH]
    if not options.bundle:
        stored_again = None
        if options.format == "parquet":
            data, media_type, stored_again = _frame_file(
                frame, spec_id=spec_id, content_version=content_version, reads=reads, site=site
            )
        else:
            buffer = io.BytesIO()
            written = _WRITERS[options.format]((table,), rendering=_PLAIN, sink=buffer)
            data, media_type = buffer.getvalue(), written.media_type
        return DerivedFile(
            data=data,
            media_type=media_type,
            file_name=bare_file_name(
                slug=slug, prepared=prepared_at.date(), tag=tag, extension=options.format
            ),
            rows=rows,
            columns=columns,
            stored_again=stored_again,
        )

    scan = TableScan(role_columns=frame_entity_columns(table.columns))
    data_path = f"data/{slug}.{options.format}"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        with zf.open(zipfile.ZipInfo(data_path, date_time=_ZIP_FIXED_DATE_TIME), mode="w") as entry:
            written = _WRITERS[options.format](scan.observe((table,)), rendering=_PLAIN, sink=entry)
        member = MemberProvenance(
            spec_id=spec_id,
            title=f"Computed by DFO from {', '.join(source.name for source in sources) or 'DFO data'}",
            artifact=ArtifactEntry(
                path=data_path,
                bytes=written.size_bytes,
                digest=written.digest,
                media_type=written.media_type,
                table_schema=table_schema_for(table, rendering=_PLAIN),
            ),
            sources=sources,
            columns=column_docs(scan, code_system_names={}),
            composites=composite_notes(provenance_refs, index=code_index),
        )
        warnings = frame_warnings(
            source.run_warnings, serving_policy=overlapping_reporters(code_index)
        )
        origin = site.public_site_url
        documents = assemble_bundle(
            spec={"spec_id": spec_id},
            members=(member,),
            reproducing_call=None,
            context=BundleContext(
                heading=member.title,
                summary=summary_line((scan,), codes=()),
                slug=slug,
                version=content_version,
                prepared_at=prepared_at,
                site_url=origin,
                links=BundleLinks(
                    version=f"{origin}/api/datasets/derived/{spec_id}/{content_version}"
                ),
                warnings=tuple(
                    str(warning["message"]) for warning in reader_warnings({"warnings": warnings})
                ),
                emit_v2_paths=site.emit_v2_paths,
            ),
            codes=(),
        )
        for path, body in documents.items():
            zf.writestr(zipfile.ZipInfo(path, date_time=_ZIP_FIXED_DATE_TIME), body)
    return DerivedFile(
        data=out.getvalue(),
        media_type="application/zip",
        file_name=zip_file_name(
            slug=slug, prepared=prepared_at.date(), format=options.format, tag=tag
        ),
        rows=rows,
        columns=columns,
    )
