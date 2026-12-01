"""Reads of a derived frame: a frame the analysis runner, or a client through the publish door,
stored under an `ops_` id and an `ocv_` content version.

`read_derived_manifest` gives the facts a client builds a Dataset from, in one read:

- `retention`: the frame's own (`retention.version_retention`), `pinned` or `held_until`;
- `recipe`: the stored recipe's `schema_version` as stored, its hashes, execution identity,
  `tree` and `roots`;
- `roots`: each root dataset version once, with the rendering its frame was read with,
  `groupby` included, and `party_totals_left_out`, the entries of the root version's own
  `trace.party_totals_left_out` (`root_reads`), absent when that version's read left no group
  total out;
- `resolved_periods`: each period the recipe states relative to the latest, with the period it
  resolved to (`analysis.resolved_periods`), and `anchor`, the recipe's rolling anchor;
- `left_out`: every series a step of the recipe dropped for a data gap, each naming its
  coordinates, its step (verb and node index), the step input it came from, the reason and its
  rows, as the run that stored the recipe recorded them (`analysis.left_out_of`), with
  `left_out_complete`. Both are null for a recipe stored without them, as one a client
  published, and `recipe` is null, with no roots, for a frame published without a recipe;
- `citation`: the sources of every root, the root versions' own citations merged, each source
  once;
- `move_facts`: the move facts of the frame the analysis route stated in the `summary` of the
  newest answer it stored naming the pair under the serving answer format and execution
  identity (`recipe_store.AnswerFactsReader`), stated again under the facts the links its
  roots read carry now (`analysis.restated_answer_facts`), as a repeat of that analysis states
  them. The answer's facts basis names those links (`analysis.FactsLink`), a file a root
  read or the files whose shared facts it carried (`manifest_models.shared_move_facts`), so
  the read resolves no root and reads no frame. Null when: no such answer names the pair, as for a
  frame a client published or one only an earlier format or engine computed; that answer
  states no facts; it was stored before facts bases named their links; a root's link was
  not named, is gone, or stores facts this build cannot read (a shape it does not read, or a
  member missing, `manifest_models.stored_move_facts`); a link could not be read; the links'
  facts now move the frame's `complete_through`, or flip `dimensionless` under a stated growth
  or additivity under a stated rank (`calls.restated_facts`), which only a recompute states;
  or the answer's ref names recipe hashes other than the pair's recipe record's.

A version with no record refuses `snapshot_not_found`, a revoked one `snapshot_revoked`, and a
frame past retention `artifact_expired`.

`render_derived_file` writes the frame in the format the file selector names
(`doors.files.selector_options`): `csv`, `xlsx` or `parquet`, alone or in a bundle zip beside the
Data Package documents a dataset bundle holds (`materialise.bundle.assemble_bundle`), citing the
sources the frame's `provenance` column names from its roots' citations. A declared composite
there is cited by its component tables (`code_index.composites.provenance_datasets`), as its
root's citation names them, and named with what it adds or reads
(`materialise.bundle_sources.composite_notes`). A derived frame's files
hold the frame's own grammar columns, the frame layout, so `layout` takes only `frame`. Bare
Parquet is the frame file the publish stored beside the canonical frame
(`render.render_and_store_frame_file`), the file a format 2 ref's `artifact.digest` names, as a
dataset version's file selector serves the file its ref names: a flat file whose `unit` is
text, a ref as its string and a converted or composed unit as its JCS text. A frame whose file
is gone, past retention or published before frames stored one, renders it again from the
canonical frame, which gives the same bytes, and links the stored file under the version, so the
next request reads it in place of rendering it again. Every other file renders from the canonical frame
and is not stored.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from dfo_frame_grammar import Frame
from pydantic import ValidationError

from artifact_store import ArtifactStore, Tier
from artifact_store.errors import ArtifactNotFoundError
from code_index.composites import provenance_datasets
from code_index.shared import get_index
from dataset_store.clock import Clock
from dataset_store.snapshot import (
    ManifestFacts,
    SnapshotReader,
    StoredArtifactLocation,
    read_servable_version,
)
from datasets_api.analysis import (
    ANSWER_FORMAT,
    resolved_periods,
    restated_answer_facts,
)
from datasets_api.codes_snapshot import ArtifactExpired
from datasets_api.manifest_models import (
    CitationModel,
    CitationSource,
    MoveFactsModel,
    RetentionModel,
    move_facts_read,
    shared_move_facts,
    stored_move_facts,
)
from datasets_api.mint_models import MintOptions
from datasets_api.party_totals import TRACE_KEY
from datasets_api.publish_models import Recipe
from datasets_api.recipe_store import AnswerFactsReader, RecipeReader, RecipeRecord
from datasets_api.render import (
    frame_file_location,
    refuse_frame1_past_decode_bound,
    render_and_store_frame_file,
    stored_frame_location,
)
from datasets_api.retention import version_retention
from datasets_api.store_errors import DatasetsStoreUnavailable, read_stored_frame
from datasets_api.versions import VersionRecordWriter
from dfo_analysis_engine.calls import CarriedFacts
from dfo_analysis_engine.execution_identity import current_execution_identity
from dfo_platform.columns import PROVENANCE_COLUMN
from dfo_platform.config import PublicSiteSettings
from materialise import EnrichmentLookup
from materialise.bundle import (
    ArtifactEntry,
    BundleContext,
    BundleLinks,
    MemberProvenance,
    assemble_bundle,
)
from materialise.bundle_columns import TableScan, column_docs, summary_line
from materialise.bundle_naming import bare_file_name, sources_slug, zip_file_name
from materialise.bundle_sources import composite_notes, source_provenance
from materialise.formats import (
    Rendering,
    Table,
    column_cells,
    frame_entity_columns,
    table_schema_for,
    write_csv,
    write_excel,
    write_parquet,
)

_RENDERING_KEYS = ("format", "bundle", "layout")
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
    answer_reader: AnswerFactsReader
    """Reads the move facts the analysis route stored for a pair (`read_derived_manifest`)."""
    facts_stamp: str
    """The stamp of the facts the serving code index reads (`move_facts.facts_stamp`), which a
    link's stored facts must hold to state facts (`manifest_models.move_facts_read`)."""
    enrichment: EnrichmentLookup
    now: Clock
    frame1_max_bytes: int
    """`DatasetsBuildSettings.frame1_decode_max_bytes`, the largest frame1 document a read
    decodes."""


def root_rendering(options: Mapping[str, Any]) -> dict[str, Any]:
    """The ref rendering of a root a recipe read with mint `options`: its format, bundle and
    layout, `without_party_totals` when true, and `groupby` when set."""
    rendering = {key: options[key] for key in _RENDERING_KEYS if key in options}
    if options.get("without_party_totals") is True:
        rendering["without_party_totals"] = True
    if options.get("groupby") is not None:
        rendering["groupby"] = options["groupby"]
    return rendering


def recipe_roots(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each root dataset version a recipe's stored `roots` `records` name, once, in their
    order, with its rendering."""
    roots: list[dict[str, Any]] = []
    for record in records:
        dataset = record["dataset"]
        options = record.get("options") or {}
        root = {
            "spec_id": dataset["spec_id"],
            "content_version": dataset["content_version"],
            "rendering": root_rendering(options),
        }
        if root not in roots:
            roots.append(root)
    return roots


def _root_facts(reader: SnapshotReader, root: Mapping[str, Any]) -> ManifestFacts | None:
    """The manifest facts of `root`'s version, `None` for a root with no stored manifest
    record."""
    stored = reader.read_version(root["spec_id"], root["content_version"])
    if stored is None or not isinstance(stored.facts, ManifestFacts):
        return None
    return stored.facts


def _root_citation(reader: SnapshotReader, root: Mapping[str, Any]) -> CitationModel | None:
    """The citation of `root`'s version, `None` for a root with no stored manifest record."""
    facts = _root_facts(reader, root)
    return None if facts is None else CitationModel.model_validate(facts.citation)


def _merged_citation(citations: Iterable[CitationModel]) -> CitationModel:
    """`citations` merged: each text once, and each source once by
    `(ref, processing_level)`, in order."""
    texts: list[str] = []
    sources: dict[tuple[str, str | None], CitationSource] = {}
    for citation in citations:
        if citation.text not in texts:
            texts.append(citation.text)
        for source in citation.sources:
            sources.setdefault((source.ref, source.processing_level), source)
    return CitationModel(text="\n\n".join(texts), sources=list(sources.values()))


def roots_citation(reader: SnapshotReader, roots: Sequence[Mapping[str, Any]]) -> CitationModel:
    """The citations of `roots` merged, in root order. A root with no stored record cites
    nothing."""
    citations = (_root_citation(reader, root) for root in roots)
    return _merged_citation(citation for citation in citations if citation is not None)


def root_reads(
    reader: SnapshotReader, roots: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], CitationModel]:
    """`roots` as the derived manifest serves them, and their citations merged
    (`roots_citation`), from one version read per root. A root whose version's trace lists
    `party_totals_left_out` entries carries them under that key. Any other root is served as
    the recipe names it. Ref roots keep the recipe's shape, so the key belongs to the derived
    manifest alone."""
    served: list[dict[str, Any]] = []
    citations: list[CitationModel] = []
    for root in roots:
        facts = _root_facts(reader, root)
        if facts is None:
            served.append(dict(root))
            continue
        citations.append(CitationModel.model_validate(facts.citation))
        left_out = facts.trace.get(TRACE_KEY)
        served.append(
            {**root, TRACE_KEY: list(cast("Sequence[Any]", left_out))} if left_out else dict(root)
        )
    return served, _merged_citation(citations)


def stored_recipe_roots(record: RecipeRecord | None) -> list[dict[str, Any]]:
    """The roots of the stored recipe `record` (`recipe_roots`), none for a frame with no
    recipe."""
    if record is None:
        return []
    return recipe_roots(cast("Sequence[Mapping[str, Any]]", record.body.get("roots") or []))


def recipe_citation(reader: SnapshotReader, record: RecipeRecord | None) -> CitationModel:
    """The citation of the derived frame whose stored recipe is `record`: its roots' citations
    merged (`roots_citation`), and no source for a frame with no recipe."""
    return roots_citation(reader, stored_recipe_roots(record))


def full_recipe_citation(
    reader: SnapshotReader, record: RecipeRecord | None
) -> CitationModel | None:
    """`recipe_citation` when the recipe has roots and each of them can be cited, else `None`,
    for a caller that must name every source of the frame."""
    roots = stored_recipe_roots(record)
    citations = [_root_citation(reader, root) for root in roots]
    cited = [citation for citation in citations if citation is not None]
    if not roots or len(cited) != len(roots):
        return None
    return _merged_citation(cited)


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


def _stated_facts(
    reads: DerivedReads, *, spec_id: str, content_version: str, record: RecipeRecord | None
) -> MoveFactsModel | None:
    """The move facts the newest analysis answer stored naming the pair under the serving
    answer format and execution identity states under the facts the links its roots read
    carry now (`_linked_roots`, `analysis.restated_answer_facts`). `None` when it states none,
    when its basis names no links (an answer stored before bases kept them), when a link is
    unnamed, gone or unreadable, when the links' facts move them, and when the answer's ref
    names recipe hashes other than `record`'s, as `analysis.stored_answer` refuses it. Facts of
    a shape this build does not read are none, logged with the pair."""
    stored = reads.answer_reader.read_answer_facts(
        spec_id=spec_id,
        content_version=content_version,
        answer_format=ANSWER_FORMAT,
        execution_identity=current_execution_identity().canonical_string(),
    )
    if stored is None or stored.move_facts is None:
        return None
    if record is None or dict(stored.recipe or {}) != {
        "normal_form_hash": record.normal_form_hash,
        "replay_key": record.replay_key,
    }:
        return None
    roots: Sequence[CarriedFacts] | None = ()
    if stored.facts_basis is not None:
        try:
            roots = _linked_roots(reads, stored.facts_basis)
        except DatasetsStoreUnavailable:
            logger.warning(
                "derived move facts links unread spec_id=%s content_version=%s",
                spec_id,
                content_version,
                exc_info=True,
            )
            return None
    if roots is None:
        return None
    restated = restated_answer_facts(stored.move_facts, stored.facts_basis, roots)
    if restated is None or restated.facts is None:
        return None
    try:
        return MoveFactsModel.model_validate(restated.facts)
    except ValidationError:
        logger.warning(
            "stored answer move facts unreadable spec_id=%s content_version=%s",
            spec_id,
            content_version,
            exc_info=True,
        )
        return None


def _linked_roots(reads: DerivedReads, basis: Mapping[str, object]) -> list[CarriedFacts] | None:
    """The facts each root index of `basis` carries now, read from the link it was read from
    (`analysis.FactsLink`), with no root resolved and no frame read. `None` when the basis
    names no links or any link's facts cannot be read (`_link_facts`).

    Raises:
        DatasetsStoreUnavailable: A link could not be read.
    """
    links = basis.get("links")
    if not isinstance(links, list):
        return None
    carried: list[CarriedFacts] = []
    for link in links:
        facts = _link_facts(reads, link)
        if facts is None:
            return None
        carried.append(facts)
    return carried


def _link_facts(reads: DerivedReads, link: object) -> CarriedFacts | None:
    """The facts the link `link` (`analysis.FactsLink` as JSON) carries now, read as the run's
    root source read them (`analysis_roots._root`): the facts the first of its
    `artifact_digests` whose link states facts under the serving index stores, else, when it
    names `shared_digests`, the facts those files share now (`manifest_models.
    shared_move_facts`, the rule of `Manifest.move_facts`), else every fact unknown. `None`
    when `link` names no version, a file it names is no longer linked, or a file's stored
    facts are unreadable (`manifest_models.stored_move_facts`)."""
    if not isinstance(link, Mapping):
        return None
    named = cast("Mapping[str, Any]", link)
    spec_id, content_version = str(named["spec_id"]), str(named["content_version"])
    digests = [str(digest) for digest in named.get("artifact_digests") or ()]
    shared = named.get("shared_digests")
    listed = [] if shared is None else [str(digest) for digest in shared]
    locations = {
        location.artifact_digest: location
        for location in reads.snapshot_reader.read_artifact_locations(spec_id, content_version)
    }
    read: dict[str, MoveFactsModel | None] = {}
    for digest in [*digests, *listed]:
        location = locations.get(digest)
        if location is None:
            return None
        stored = location.move_facts
        if stored is None or not move_facts_read(
            stored, artifact_digest=digest, stamp=reads.facts_stamp
        ):
            read[digest] = None
            continue
        facts = stored_move_facts(
            stored.get("facts"), row=f"subject_id={spec_id} artifact_digest={digest}"
        )
        if facts is None and stored.get("facts") is not None:
            return None
        read[digest] = facts
    facts = next((read[digest] for digest in digests if read[digest] is not None), None)
    if facts is None and shared is not None:
        facts = shared_move_facts((locations[digest].rendering, read[digest]) for digest in listed)
    if facts is None:
        return CarriedFacts()
    return CarriedFacts(
        additive_across_entities=facts.additive_across_entities,
        dimensionless=facts.dimensionless,
        complete_through=facts.periods.complete_through,
    )


def read_derived_manifest(
    *, spec_id: str, content_version: str, reads: DerivedReads, read_facts: bool = True
) -> DerivedManifestFacts:
    """The facts of the derived frame `{spec_id, content_version}`. See the module docstring.
    With `read_facts` false `move_facts` is left null and nothing is read for it, for a caller
    that states the facts of its own answer.

    Raises:
        SnapshotNotFound, SnapshotRevoked: The version has no record, or is taken down.
        ArtifactExpired: No servable stored frame is left.
    """
    now = reads.now()
    stored = read_servable_version(
        reads.snapshot_reader, subject_id=spec_id, content_version=content_version, now=now
    )
    if stored_frame_location(stored.servable) is None:
        raise ArtifactExpired(id=spec_id, content_version=content_version)
    retention = version_retention(
        reads.snapshot_reader, subject_id=spec_id, content_version=content_version, now=now
    )
    record = reads.recipe_reader.read_recipe(spec_id=spec_id, content_version=content_version)
    recipe = None if record is None else Recipe.model_validate(record.body)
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
        move_facts=_stated_facts(
            reads,
            spec_id=spec_id,
            content_version=content_version,
            record=record,
        )
        if read_facts
        else None,
    )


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
            resolved_periods(recipe.tree, rule=None if anchor is None else anchor.rule)
        ),
        "anchor": None if anchor is None else anchor.model_dump(mode="json"),
        "left_out": None
        if left_out is None
        else [series.model_dump(mode="json") for series in left_out.series],
        "left_out_complete": None if left_out is None else left_out.complete,
    }


# --- Files ---------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class DerivedFile:
    """One rendered file of a derived frame, with the rows and columns of its data table."""

    data: bytes
    media_type: str
    file_name: str
    rows: int
    columns: int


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
    location and the version's servable locations."""

    spec_id: str
    content_version: str
    location: StoredArtifactLocation
    servable: Sequence[StoredArtifactLocation]


def locate_derived_frame(
    *, spec_id: str, content_version: str, reads: DerivedReads
) -> DerivedFrameSource:
    """The stored frame of the derived version, located from its record before any byte is
    read, so a caller makes these refusals before it takes a ledger reservation.

    Raises:
        SnapshotNotFound, SnapshotRevoked: The version has no record, or is taken down.
        ArtifactExpired: No servable stored frame is left.
        OverCeilingError: `bytes`, for a frame1 document past `reads.frame1_max_bytes`.
    """
    stored = read_servable_version(
        reads.snapshot_reader, subject_id=spec_id, content_version=content_version, now=reads.now()
    )
    location = stored_frame_location(stored.servable)
    if location is None:
        raise ArtifactExpired(id=spec_id, content_version=content_version)
    refuse_frame1_past_decode_bound(location, max_bytes=reads.frame1_max_bytes)
    return DerivedFrameSource(
        spec_id=spec_id,
        content_version=content_version,
        location=location,
        servable=stored.servable,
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
) -> tuple[bytes, str]:
    """The bytes and media type of the derived version's frame file: the stored one, else one
    rendered again from `frame` (`render.render_and_store_frame_file`), the same bytes, and
    linked under the version. A link that fails to write is logged, and the bytes are served."""
    location = frame_file_location(frame.servable, site=site)
    if location is not None:
        try:
            data = reads.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except ArtifactNotFoundError:
            pass
        else:
            return data, location.media_type
    rendered = render_and_store_frame_file(
        frame_chunks=lambda: iter((frame.table,)),
        subject_id=spec_id,
        content_version=content_version,
        prepared_at=frame.stored_on,
        site=site,
        artifact_store=reads.artifact_store,
        enrichment=reads.enrichment,
    )
    try:
        reads.version_writer.record_artifact(
            subject_id=spec_id, content_version=content_version, artifact=rendered
        )
    except DatasetsStoreUnavailable as exc:
        logger.warning("Linking the frame file of %s %s failed: %s", spec_id, content_version, exc)
    data = reads.artifact_store.get(artifact_digest=rendered.artifact_digest, tier=Tier.working)
    return data, rendered.media_type


def restore_frame_file(
    source: DerivedFrameSource, *, reads: DerivedReads, site: PublicSiteSettings
) -> None:
    """Store and link the derived version's frame file again from the stored frame `source`
    locates, as `_frame_file` does for a file that is gone, the same bytes under the same
    digest. The digest link of a derived member renews through this
    (`doors.derived.renew_derived_link`).

    Raises:
        ArtifactExpired, StoredFrameUnreadable: As `_read_stored_frame`.
    """
    frame = _read_stored_frame(source, reads=reads)
    _frame_file(
        frame,
        spec_id=source.spec_id,
        content_version=source.content_version,
        reads=reads,
        site=site,
    )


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
) -> DerivedFile:
    """The derived frame's file in `options`' format, alone or in a bundle, from the frame
    `source` locates (`locate_derived_frame`). See the module docstring.

    Raises:
        ArtifactExpired, StoredFrameUnreadable: As `_read_stored_frame`.
        ExcelLimitError, ExcelIllegalCharacterError, ParquetSizeBoundError: The writer's.
    """
    spec_id, content_version = source.spec_id, source.content_version
    frame = _read_stored_frame(source, reads=reads)
    table, prepared_at = frame.table, frame.stored_on
    rows, columns = table.num_rows, len(table.columns)
    record = reads.recipe_reader.read_recipe(spec_id=spec_id, content_version=content_version)
    citation = recipe_citation(reads.snapshot_reader, record).sources_by_ref()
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
        if options.format == "parquet":
            data, media_type = _frame_file(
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
            composites=composite_notes(provenance_refs, index=get_index()),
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
