"""Assembles manifests, records the facts each version stores, and assembles a stored
version's manifest from its facts at read time.

`assemble_manifest` combines registry records, materialisation results, artefacts, citations,
warnings, and output options. `manifest_facts` builds the facts a version stores
(`dfo_apis.stores.dataset_records.version_facts.ManifestFacts`). Every read of a stored
version assembles its wire manifest from those facts in `stored_manifest`, so a wire change is a
read-side change.

A version stores its `OutputProfile` and leaves out artefacts and deployment-specific
`output_options`. Reads derive options from the stored profile and current capabilities
(`stored_output_profile`). A version without a profile returns `output_options=None`. A profile
whose label read failed (`ManifestFacts.labels_incomplete`) counts every ref as missing each
graph field, so its options offer those fields as `partial` with nothing covered. A converted
definition also stores one conversion record per observation group (`dfo_data_tools.materialise.conversion.series_conversion`), off the
wire and outside the content-version preimage, and `stored_series_conversions` reads them. A
definition also stores whether the mint's default place scope was plural
(`ManifestFacts.default_scope_plural`), which decides the stored version's preview mode. Definition
records include a canonical frame artefact that the response omits. Snapshot manifests list all
servable renderings. A version's `coverage` also sets its frame's one year beside the years
around it, counted from the coverage index its run elected over (`year_coverage`) and stored
with the version.

Each serve call reads the name, url, licence, source, Data Commons and documentation of every
dispatched provenance ref once (`dfo_data_tools.materialise.reads.provenance_doc.read_source_citations`), and every
manifest's citation is built from it. Every manifest includes the `prepared_at` its caller passes,
the instant of the version's first mint, which a re-mint reads back from the stored record.

A manifest's `diagnostics` are facts about how the response was produced, which a version does
not store. The graph has no processing-level convention, so `processing_level` is `None` and
each non-empty citation adds `processing_level_undeclared`. Every new manifest's trace records
the request's origin catalogue build as `origin_catalogue_build_id`, and a stale catalogue adds
`origin_catalogue_stale` (`dfo_apis.datasets.versions.manifests.origin`). What a mint chose and summed, and the
conversion terms it projected, are steps and caveats of the version's description record,
built from the trace (`dfo_apis.datasets.versions.manifests.description_record`), so a new manifest does not raise any
`facet_default_selected`, `stat_vars_summed` or `deflator_projected` warning. A stored manifest
serves the warnings it was minted with.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import cast

from dfo_apis.datasets.frames.decode import statvar_code_systems
from dfo_apis.datasets.frames.output_options import derive_output_options
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    ChangeModel,
    CitationModel,
    CitationSource,
    CitedDataCommons,
    CitedDocumentation,
    CitedSourceNode,
    CoverageModel,
    DefinitionModel,
    DiagnosticModel,
    Manifest,
    OutputOptionsModel,
    ReleaseModel,
    TransformationStepModel,
    WarningModel,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.manifests.coverage import (
    MintFacts,
    citation_diagnostics,
    coverage_model,
    logger,
    stale_diagnostics,
    warning_model,
)
from dfo_apis.datasets.versions.manifests.description_facts import minted_flow_family
from dfo_apis.datasets.versions.manifests.description_steps import mint_steps
from dfo_apis.datasets.versions.manifests.origin import catalogue_build_id
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    VersionRecord,
    link_digest,
)
from dfo_apis.datasets.wire.warnings import (
    served_reporter_verdict,
)
from dfo_apis.stores.database.version_facts import (
    FrameLineage,
    ManifestFacts,
)
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.description.text.citation import citation_line, figures_processed
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.conversion.series_conversion import (
    SeriesConversion,
    SeriesKey,
    decode_series_conversion_entries,
    encode_series_conversions,
)
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.reads.cadence import cadence_label
from dfo_data_tools.materialise.reads.provenance_doc import (
    CoverageFacts,
    ProvenanceDoc,
    SourceCitation,
    coverage_facts_from_index,
)
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace


def cited_documentation(doc: ProvenanceDoc) -> CitedDocumentation:
    """The wire snapshot of a source's documentation. `attribution` is the document's
    `citation` (`licenseAttribution`) and `update_cadence` the display label of its
    `sourceReleaseFrequency` token (`dfo_data_tools.materialise.reads.cadence.cadence_label`)."""
    return CitedDocumentation(
        publisher=doc.publisher,
        description=doc.description,
        source_data_url=doc.source_data_url,
        attribution=doc.citation,
        update_cadence=cadence_label(doc.update_cadence),
        last_update=doc.last_update,
        years_covered=doc.years_covered,
        granularity=doc.granularity,
        currencies=list(doc.currencies),
        transformation_log=[
            TransformationStepModel(transformation=step.title, description=step.description)
            for step in doc.transformation_log
        ],
        version_history=[
            ReleaseModel(
                date=release.date.isoformat(),
                title=release.title,
                changes=[
                    ChangeModel(kind=change.kind.value, note=change.note)
                    for change in release.changes
                ],
            )
            for release in doc.version_history
        ],
    )


def cited_source(
    ref: str, *, processing_level: str | None, citation: SourceCitation | None
) -> CitationSource:
    """The `CitationSource` a mint stores for `ref` at `processing_level` from its live citation
    (`read_source_citations` output), or from `ref` alone when there is none."""
    if citation is None:
        return CitationSource(ref=ref, label=ref, processing_level=processing_level)
    return CitationSource(
        ref=ref,
        label=citation.name or ref,
        processing_level=processing_level,
        license=citation.licence,
        license_type=citation.licence_type,
        license_url=citation.licence_url,
        url=citation.url,
        source=(
            CitedSourceNode(ref=citation.source.ref, label=citation.source.label)
            if citation.source is not None
            else None
        ),
        data_commons=(
            CitedDataCommons(id=citation.data_commons.id, label=citation.data_commons.label)
            if citation.data_commons is not None
            else None
        ),
        documentation=(
            cited_documentation(citation.documentation)
            if citation.documentation is not None
            else None
        ),
    )


def build_citation(
    *,
    provenance_refs: Sequence[str],
    source_citations: Mapping[str, SourceCitation],
    retrieved: date,
    processed: bool,
    processing_levels: Sequence[str | None] | None = None,
) -> tuple[CitationModel, tuple[DiagnosticModel, ...]]:
    """Builds one source per distinct `(ref, processing_level)` in first-seen order, with its
    diagnostics (`citation_diagnostics`).

    Levels parallel `provenance_refs` and default to `None`. `text` is
    `dfo_data_tools.description.text.citation.citation_line` over the distinct source labels, the `retrieved` date
    and whether the DFO changed the version's numbers (`processed`, from
    `dfo_data_tools.description.text.citation.figures_processed`). `source_citations` is
    `read_source_citations` output for at least `provenance_refs`. `label` falls back to the
    ref, and the licence fields, `url`, `source`, `data_commons` and `documentation` stay
    `None` where the citation has none.
    """
    levels = processing_levels if processing_levels is not None else [None] * len(provenance_refs)
    sources: list[CitationSource] = []
    seen: set[tuple[str, str | None]] = set()
    for ref, level in zip(provenance_refs, levels, strict=True):
        key = (ref, level)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            cited_source(ref, processing_level=level, citation=source_citations.get(ref))
        )
    citation = CitationModel(
        text=citation_line(retrieved=retrieved, sources=_labels(sources), processed=processed),
        sources=sources,
    )
    return citation, citation_diagnostics(citation)


def _labels(sources: Sequence[CitationSource]) -> list[str]:
    """The label of each distinct ref among `sources`, in first-seen order."""
    return list({source.ref: source.label for source in sources}.values())


def minted_figures_processed(
    *, spec_id: str, trace: Mapping[str, object], definition: Mapping[str, object]
) -> bool:
    """Whether the DFO changed the numbers of a minted version of `spec_id` with `trace` and
    `definition` (`dfo_data_tools.description.text.citation.figures_processed`), read from the steps its
    description record has (`dfo_apis.datasets.versions.manifests.description_steps.mint_steps`). Steps that
    cannot be built count as unknown, as they do for the description, so the mint goes on
    and cites the route of a version whose steps are unknown."""
    try:
        steps = mint_steps(trace=trace, definition=definition)
    except Exception:
        logger.warning(
            "manifest citation route: steps unbuildable, citing unknown steps spec_id=%s",
            spec_id,
            exc_info=True,
        )
        steps = []
    return figures_processed(version_id=spec_id, steps=steps)


def coverage_facts_of(
    coverage_index: CoverageIndex | None,
) -> Callable[[tuple[str, ...]], CoverageFacts] | None:
    """The currencies-and-granularity lookup a source's documentation reads from this mint's
    coverage snapshot, `None` without one."""
    if coverage_index is None:
        return None
    return functools.partial(coverage_facts_from_index, coverage_index)


HEALED_FIELDS = tuple(
    name for name in CitationSource.model_fields if name not in {"ref", "label", "processing_level"}
)
"""Every `CitationSource` field a live read can supply. `ref`, `label` and `processing_level`
record what the mint cited and keep their stored values."""


def _needs_healing(source: CitationSource) -> bool:
    return any(getattr(source, name) is None for name in HEALED_FIELDS)


def citation_healed_from(
    citation: CitationModel, live: Mapping[str, SourceCitation]
) -> CitationModel:
    """`citation` with the `None` `HEALED_FIELDS` of each source filled from its `live` citation
    (`read_source_citations` output), turned into a `CitationSource` by `cited_source` as a
    first mint does. Every set field stands, and a source absent from `live` is kept as
    stored."""
    sources: list[CitationSource] = []
    for stored in citation.sources:
        read = live.get(stored.ref) if _needs_healing(stored) else None
        if read is None:
            sources.append(stored)
            continue
        cited = cited_source(stored.ref, processing_level=stored.processing_level, citation=read)
        sources.append(
            stored.model_copy(
                update={
                    name: getattr(cited, name)
                    for name in HEALED_FIELDS
                    if getattr(stored, name) is None
                }
            )
        )
    return citation.model_copy(update={"sources": sources})


def code_index_stamp_entry(code_index: CodeIndex) -> dict[str, object]:
    """Returns the three code-index stamp fields included in the trace. `exported_at` is the
    bound release's read time, the index's lineage."""
    return {
        "content_hash": code_index.stamp.content_hash,
        "exported_at": current_release().exported_at,
        "graph_endpoint": code_index.stamp.graph_endpoint,
    }


def assemble_manifest(
    *,
    stored: StoredDefinition,
    materialisation: MintFacts,
    artifacts: Sequence[ArtifactEntryModel],
    provenance_refs: Sequence[str],
    source_citations: Mapping[str, SourceCitation],
    prepared_at: datetime,
    capability_version: str,
    materialiser_build: str,
    code_index: CodeIndex,
    settings: DatasetsBuildSettings,
    extra_warnings: Sequence[WarningModel] = (),
    coverage_stamp: str | None = None,
    year_coverage: Mapping[str, object] | None = None,
) -> Manifest:
    """Builds a definition manifest. `definition_version_record` encodes it for storage.

    `year_coverage` has the year members of its `coverage` (`year_coverage`), counted by
    the caller that ran the materialisation. `None` states none.

    Uses the caller's `CodeIndex` for rendering and the trace stamp. `coverage_stamp` is
    admission-time lineage, excluded from `content_version`. `None` leaves it unset.
    `prepared_at` is the version's first-mint instant. `provenance_refs` are the sources the
    citation names (`source_refs_of`): a composite's component tables.

    `warnings` has the materialisation's warnings, then `extra_warnings`. `diagnostics` contains
    the citation's (`citation_diagnostics`), then a stale origin catalogue's. A choice of source,
    a sum and a projected conversion term are no warning: the version's description record
    states them from the trace (`dfo_apis.datasets.versions.manifests.description_record`).
    """
    warnings = [warning_model(w) for w in materialisation.warnings] + list(extra_warnings)

    trace = replace(
        materialisation.trace,
        code_index_stamp=code_index_stamp_entry(code_index),
        origin_catalogue_build_id=catalogue_build_id(),
    ).to_dict()
    definition = DefinitionModel(
        schema_version=stored.schema_version, spec_id=stored.spec_id, identity=stored.identity
    )
    citation, citation_diagnostics_ = build_citation(
        provenance_refs=provenance_refs,
        source_citations=source_citations,
        retrieved=prepared_at.astimezone(UTC).date(),
        processed=minted_figures_processed(
            spec_id=stored.spec_id,
            trace=trace,
            definition=definition.model_dump(mode="json"),
        ),
    )

    return Manifest(
        definition=definition,
        content_version=materialisation.content_version,
        prepared_at=prepared_at,
        coverage=CoverageModel.model_validate(
            coverage_model(
                materialisation.coverage,
                family=minted_flow_family(stored.identity, trace, code_index=code_index),
            ).model_dump(mode="json")
            | dict(year_coverage or {})
        ),
        citation=citation,
        trace=trace,
        warnings=warnings,
        diagnostics=[*citation_diagnostics_, *stale_diagnostics()],
        artifacts=list(artifacts),
        # The statistics artefact is in `artifacts`. This field includes only its count.
        series_count=materialisation.series_statistics.series_count,
        output_options=manifest_output_options(
            materialisation,
            stored=stored,
            capability_version=capability_version,
            materialiser_build=materialiser_build,
            code_index=code_index,
            settings=settings,
        ),
        series_coverage_stamp=coverage_stamp,
    )


def manifest_output_options(
    materialisation: MintFacts,
    *,
    stored: StoredDefinition,
    capability_version: str,
    materialiser_build: str,
    code_index: CodeIndex,
    settings: DatasetsBuildSettings,
) -> OutputOptionsModel:
    """The output options a manifest of `materialisation` offers (`derive_output_options`)."""
    capabilities = build_capabilities(
        capability_version=capability_version,
        build=materialiser_build,
        code_index_stamp=code_index.stamp,
        exported_at=current_release().exported_at,
        declarations=code_index.declarations,
        settings=settings,
    )
    return derive_output_options(
        materialisation.output_profile,
        identity=stored.identity,
        capabilities=capabilities,
        parties=code_index.parties,
        datasets=source_refs_of(materialisation.trace),
        code_systems=frame_code_systems(materialisation.trace, index=code_index),
    )


def manifest_facts(
    manifest: Manifest,
    *,
    output_profile: OutputProfile | None = None,
    series_conversions: Mapping[SeriesKey, SeriesConversion] | None = None,
    default_scope: Sequence[str] | None = None,
    incomplete_after: Sequence[Mapping[str, object]] | None = None,
    incomplete_after_built_at: datetime | None = None,
    labels_incomplete: str | None = None,
) -> ManifestFacts:
    """The facts a definition version stores for `manifest`: every manifest member but
    `artifacts`, `output_options` and `content_version` (the record's column), with
    `output_profile` in place of options. The citation is stored as
    `CitationModel.stored_json` gives it.

    `series_conversions`, when non-empty, stores one entry per converted observation group
    (`dfo_data_tools.materialise.conversion.series_conversion.encode_series_conversions`), and an unconverted version
    stores `None`. `default_scope`, the places of the mint's default place scope
    (`MaterialisationResult.default_scope`), stores whether it has more than one place, so
    the worldwide total alone and a bound place store `False`. `None` stores `None`.
    `incomplete_after`, `incomplete_after_built_at` and `labels_incomplete` are stored as given
    (`ManifestFacts.incomplete_after`, `ManifestFacts.incomplete_after_built_at`,
    `ManifestFacts.labels_incomplete`).
    """
    dumped = manifest.model_dump(
        mode="json", include={"definition", "coverage", "trace", "warnings"}
    )
    return ManifestFacts(
        prepared_at=manifest.prepared_at,
        definition=dumped["definition"],
        coverage=dumped["coverage"],
        citation=manifest.citation.stored_json(),
        trace=dumped["trace"],
        warnings=dumped["warnings"],
        series_count=manifest.series_count,
        series_coverage_stamp=manifest.series_coverage_stamp,
        output_profile=output_profile.to_json() if output_profile is not None else None,
        series_conversions=(
            encode_series_conversions(series_conversions) if series_conversions else None
        ),
        default_scope_plural=len(default_scope) > 1 if default_scope is not None else None,
        incomplete_after=None if incomplete_after is None else list(incomplete_after),
        incomplete_after_built_at=incomplete_after_built_at,
        labels_incomplete=labels_incomplete,
    )


def frame_code_systems(
    trace: ManifestTrace | Mapping[str, object], *, index: CodeIndex
) -> frozenset[str] | None:
    """The declared code systems the statistical variables of a version's `trace.resolved_stat_vars` include
    (`decode.statvar_code_systems`), the axes its frame can sum over, or `None` for a stored
    trace that records no `resolved_stat_vars` or records statistical variables the index has no row
    of. `trace` is a live `ManifestTrace` or a stored or wire trace mapping."""
    if isinstance(trace, ManifestTrace):
        entries: Iterable[Mapping[str, object]] | None = trace.resolved_stat_vars
    else:
        entries = cast("Iterable[Mapping[str, object]] | None", trace.get("resolved_stat_vars"))
    if entries is None:
        return None
    return statvar_code_systems((cast(str, entry["ref"]) for entry in entries), index=index)


def stored_manifest_facts(stored: StoredVersion) -> ManifestFacts:
    """The facts of a stored dataset version. A published frame's lineage assembles no
    manifest and raises `TypeError`."""
    if not isinstance(stored.facts, ManifestFacts):
        raise TypeError(
            f"subject_id {stored.subject_id!r} content_version {stored.content_version!r} is a "
            "published frame, which stores no manifest facts"
        )
    return stored.facts


def _stored_manifest_fields(stored: StoredVersion) -> dict[str, object]:
    facts = stored_manifest_facts(stored)
    return {
        "definition": facts.definition,
        "content_version": stored.content_version,
        "prepared_at": facts.prepared_at,
        "coverage": facts.coverage,
        "citation": facts.citation,
        "trace": facts.trace,
        "warnings": served_reporter_verdict(facts.warnings),
        "series_count": facts.series_count,
        "series_coverage_stamp": facts.series_coverage_stamp,
    }


def stored_manifest(
    stored: StoredVersion, *, output_options: OutputOptionsModel | None = None
) -> Manifest:
    """The manifest a stored dataset version's facts assemble, with no artefacts and
    `output_options`, and its citation's diagnostics (`citation_diagnostics`). Every read of a
    stored version assembles its manifest here."""
    manifest = Manifest.model_validate(
        {
            **_stored_manifest_fields(stored),
            "artifacts": [],
            "output_options": (
                output_options.model_dump(mode="json") if output_options is not None else None
            ),
        }
    )
    return manifest.model_copy(
        update={"diagnostics": list(citation_diagnostics(manifest.citation))}
    )


def stored_output_profile(facts: ManifestFacts) -> OutputProfile | None:
    """The version's `OutputProfile`, or `None` for a version minted before versions stored
    it. A read derives `output_options` from it and current capabilities."""
    if facts.output_profile is None:
        return None
    return OutputProfile.from_json(facts.output_profile)


def stored_series_conversions(facts: ManifestFacts) -> dict[SeriesKey, SeriesConversion]:
    """The per-group conversion records a definition version stores, keyed by bare `StatVar`
    and role tuple. Empty for an unconverted version and for a converted version minted
    before versions stored them, which a reader tells apart by `trace.conversion`."""
    if facts.series_conversions is None:
        return {}
    return decode_series_conversion_entries(facts.series_conversions)


def version_document(stored: StoredVersion) -> dict[str, object]:
    """The JSON document a Presentation frame includes as its manifest: a dataset version's
    manifest without `artifacts`, `output_options`, `diagnostics` and `retention`, or a
    published frame's `op_spec_hash` (its subject id), `input_content_versions` and
    `continuations` (`FrameLineage.continuations`): its entries when it stores any, `null` while
    they are unknown, on a version recorded before versions stored them, and left out when none of its observation groups has a continuation. Either
    adds `incomplete_after`, how complete the version's rows are, judged per source
    (`ManifestFacts.incomplete_after`, `FrameLineage.incomplete_after`), left out while unknown.
    Its `citation` is the served form, `licence*` members included."""
    if isinstance(stored.facts, FrameLineage):
        document: dict[str, object] = {
            "op_spec_hash": stored.subject_id,
            "input_content_versions": list(stored.facts.input_content_versions),
        }
        continuations = stored.facts.continuations
        if continuations is None:
            document["continuations"] = None
        elif continuations:
            document["continuations"] = [dict(entry) for entry in continuations]
    else:
        document = stored_manifest(stored).model_dump(
            mode="json", exclude={"artifacts", "output_options", "diagnostics", "retention"}
        )
    if stored.facts.incomplete_after is not None:
        document["incomplete_after"] = [dict(entry) for entry in stored.facts.incomplete_after]
    return document


def definition_version_record(
    *,
    manifest: Manifest,
    stored: StoredDefinition,
    materialisation: MintFacts,
    artifacts: Sequence[ArtifactEntryModel],
    incomplete_after: Sequence[Mapping[str, object]] | None = None,
    incomplete_after_built_at: datetime | None = None,
    labels_incomplete: str | None = None,
) -> VersionRecord:
    """The version record of a definition materialisation, with the facts and `artifacts` of
    `manifest`. `incomplete_after` is how complete the version's rows are (`incomplete_after`),
    `None` when unjudged, and `incomplete_after_built_at` the `built_at` of the catalogue build
    that judged it. With the `held_back` runs of `manifest.coverage` they are the version's judged
    record. `labels_incomplete` says why the graph read of the profile's labels failed, `None` when
    it did not (`ManifestFacts.labels_incomplete`).

    Each of `artifacts` has the salt of its `enrichment_stamp` (`versions.link_digest`)."""
    return VersionRecord(
        subject_id=stored.spec_id,
        content_version=materialisation.content_version,
        facts=manifest_facts(
            manifest,
            output_profile=materialisation.output_profile,
            series_conversions=materialisation.series_conversions,
            default_scope=materialisation.default_scope,
            incomplete_after=incomplete_after,
            incomplete_after_built_at=incomplete_after_built_at,
            labels_incomplete=labels_incomplete,
        ),
        artifacts=tuple(
            ArtifactRecord(
                artifact_digest=artifact.artifact_digest,
                rendering=artifact.rendering,
                media_type=artifact.media_type,
                enrichment_digest=link_digest(artifact.rendering, stamp=artifact.enrichment_stamp),
                move_facts=artifact.stored_move_facts(),
            )
            for artifact in artifacts
        ),
    )
