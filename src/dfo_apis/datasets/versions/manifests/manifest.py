"""Assembles manifests and the facts each version stores. Every read of a stored version goes
through `stored_manifest`, so a wire change is a read-side change.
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
    VersionRecord,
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
    diagnostics. `processing_levels` parallel `provenance_refs`.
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
    return list({source.ref: source.label for source in sources}.values())


def minted_figures_processed(
    *, spec_id: str, trace: Mapping[str, object], definition: Mapping[str, object]
) -> bool:
    """Whether the DFO changed the numbers of this minted version. Steps that cannot be built count
    as unknown and do not fail the mint.
    """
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
    if coverage_index is None:
        return None
    return functools.partial(coverage_facts_from_index, coverage_index)


HEALED_FIELDS = tuple(
    name for name in CitationSource.model_fields if name not in {"ref", "label", "processing_level"}
)
"""`ref`, `label` and `processing_level` record what the mint cited and keep their stored values."""


def _needs_healing(source: CitationSource) -> bool:
    return any(getattr(source, name) is None for name in HEALED_FIELDS)


def citation_healed_from(
    citation: CitationModel, live: Mapping[str, SourceCitation]
) -> CitationModel:
    """`citation` with each source's `None` `HEALED_FIELDS` filled from its `live` citation. Every
    set field stands.
    """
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
    """`exported_at` is the bound release's read time, the index's lineage."""
    return {
        "content_hash": code_index.stamp.content_hash,
        "exported_at": current_release().exported_at,
        "graph_endpoint": code_index.stamp.graph_endpoint,
    }


def assemble_manifest(
    *,
    stored: StoredDefinition,
    materialisation: MintFacts,
    provenance_refs: Sequence[str],
    source_citations: Mapping[str, SourceCitation],
    prepared_at: datetime,
    capability_version: str,
    materialiser_build: str,
    code_index: CodeIndex,
    settings: DatasetsBuildSettings,
    extra_warnings: Sequence[WarningModel] = (),
    year_coverage: Mapping[str, object] | None = None,
) -> Manifest:
    """Builds a definition manifest.

    Pass the same `CodeIndex` that renders, since it also stamps the trace. `prepared_at` is the
    version's first-mint instant, which a re-mint reads back from the stored record. A choice of
    source, a sum and a projected conversion term raise no warning: the version's description record
    states them from the trace.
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
        artifacts=[],
        series_count=materialisation.series_statistics.series_count,
        output_options=manifest_output_options(
            materialisation,
            stored=stored,
            capability_version=capability_version,
            materialiser_build=materialiser_build,
            code_index=code_index,
            settings=settings,
        ),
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
    """The facts a definition version stores for `manifest`: every member but `artifacts`,
    `output_options` and `content_version`.

    `series_conversions` stay off the wire and outside the content-version preimage.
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
    """The code systems of the variables in `trace.resolved_stat_vars`, or `None` when the trace
    records none or the index has no row of them.
    """
    if isinstance(trace, ManifestTrace):
        entries: Iterable[Mapping[str, object]] | None = trace.resolved_stat_vars
    else:
        entries = cast("Iterable[Mapping[str, object]] | None", trace.get("resolved_stat_vars"))
    if entries is None:
        return None
    return statvar_code_systems((cast(str, entry["ref"]) for entry in entries), index=index)


def stored_manifest_facts(stored: StoredVersion) -> ManifestFacts:
    """A published frame's lineage assembles no manifest and raises `TypeError`."""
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
    """`None` for a version minted before versions stored its `OutputProfile`."""
    if facts.output_profile is None:
        return None
    return OutputProfile.from_json(facts.output_profile)


def stored_series_conversions(facts: ManifestFacts) -> dict[SeriesKey, SeriesConversion]:
    """Empty for an unconverted version, and for a converted one minted before versions stored the
    records. `trace.conversion` tells the two apart.
    """
    if facts.series_conversions is None:
        return {}
    return decode_series_conversion_entries(facts.series_conversions)


def version_document(stored: StoredVersion) -> dict[str, object]:
    """The manifest that a Presentation frame includes, as a JSON document.

    `continuations` is `null` on a version recorded before versions stored them, and left out when
    no observation group has one. `incomplete_after` is left out while unknown.
    """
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
    incomplete_after: Sequence[Mapping[str, object]] | None = None,
    incomplete_after_built_at: datetime | None = None,
    labels_incomplete: str | None = None,
) -> VersionRecord:
    """`incomplete_after` is `None` when unjudged. `labels_incomplete` says why the graph read of
    the profile's labels failed.
    """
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
    )
