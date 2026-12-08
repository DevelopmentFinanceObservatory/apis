"""Assembles manifests, records the facts each version stores, and assembles a stored
version's manifest from its facts at read time.

`assemble_manifest` combines registry records, materialisation results, artefacts, citations,
warnings, and output options. Matching `record_*_version` functions write version records, whose
facts `manifest_facts` builds (`dfo_apis.stores.dataset_records.snapshot.ManifestFacts`). Every read of a stored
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
from typing import TYPE_CHECKING, cast

from dfo_frame_grammar import FRAME_GRAMMAR_VERSION

from dfo_apis.datasets.frames.decode import statvar_code_systems
from dfo_apis.datasets.frames.output_options import derive_output_options
from dfo_apis.datasets.frames.party_totals import TRACE_KEY
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.versions.manifests.coverage import (
    MintFacts,
    _stale_diagnostics,
    citation_diagnostics,
    coverage_model,
    logger,
    merged_warnings,
    warning_model,
    with_reporter_verdict,
)
from dfo_apis.datasets.versions.manifests.description_facts import minted_flow_family
from dfo_apis.datasets.versions.manifests.description_steps import mint_steps
from dfo_apis.datasets.versions.manifests.origin import catalogue_build_id
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.models.manifest import (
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
from dfo_apis.datasets.wire.records.versions import (
    NULL_VERSION_RECORD_WRITER,
    ArtifactRecord,
    VersionDescriber,
    VersionRecord,
    VersionRecordWriter,
    link_digest,
    unlinked_state,
)
from dfo_apis.datasets.wire.warnings import (
    served_reporter_verdict,
)
from dfo_apis.stores.dataset_records.snapshot import (
    FrameLineage,
    ManifestFacts,
    StoredVersion,
    stored_coverage,
)
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.text.citation import citation_line, figures_processed
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.index import (
    CoverageIndex,
)
from dfo_data_tools.materialise.conversion.series_conversion import (
    SeriesConversion,
    SeriesKey,
    decode_series_conversion_entries,
    encode_series_conversions,
)
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.reads.cadence import cadence_label
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.provenance_doc import (
    CoverageFacts,
    ProvenanceDoc,
    SourceCitation,
    coverage_facts_from_index,
    read_source_citations,
)
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace

if TYPE_CHECKING:
    from dfo_apis.datasets.render.reshape import DerivedVersion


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


def collapsed_citation(citation: CitationModel, *, base: Manifest) -> CitationModel:
    """The citation of a multi-contributor collapse of the version `base` describes, whose
    citation, as recorded or as this mint assembles it, is `citation`: its sources and
    `base`'s retrieval date, with the line rewritten for the collapse's steps, which sum the
    version's variables."""
    text = citation_line(
        retrieved=base.prepared_at.astimezone(UTC).date(),
        sources=_labels(citation.sources),
        # A collapse always ends in a `sum_variables` step (`collapse_steps`), which
        # changes numbers.
        processed=True,
    )
    return citation.model_copy(update={"text": text})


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


def healed_citation(
    citation: CitationModel,
    *,
    graph: GraphReader,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
) -> tuple[CitationModel, bool]:
    """A stored citation as a bundle or card export cites it, and whether every read answered.

    A source with a `HEALED_FIELDS` member that is `None` (a body stored before that field
    existed, a first mint whose documentation read failed, or a source the catalogue and graph
    declare nothing for) is cited again with its documentation (`read_source_citations`: from
    the origin catalogue with no graph read for a source it lists, else from the graph within
    `deadline`), turned into a `CitationSource` by `cited_source` as a first mint does, and only
    its `None` fields are filled from that. Every set field stands, so a source with every field
    set reads nothing. The stored body is left as it is. The second value is `False` when a
    graph read raised `GraphReadError` or a documentation read failed. A source nothing
    documents counts as answered. `GraphCapExceededError` propagates.
    """
    refs = list(dict.fromkeys(source.ref for source in citation.sources if _needs_healing(source)))
    if not refs:
        return citation, True
    try:
        with phase("citation"):
            live = read_source_citations(
                graph,
                refs,
                catalogue=current_catalogue(),
                deadline=deadline,
                documented=True,
                coverage_facts_of=coverage_facts_of(coverage_index),
            )
    except GraphReadError:
        logger.warning(
            "Citation read failed for refs=%s; rendering the stored citation", refs, exc_info=True
        )
        return citation, False
    complete = not any(live[ref].documentation_read_failed for ref in refs if ref in live)
    return citation_healed_from(citation, live), complete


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


def _code_index_stamp_entry(code_index: CodeIndex) -> dict[str, object]:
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
        code_index_stamp=_code_index_stamp_entry(code_index),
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
        diagnostics=[*citation_diagnostics_, *_stale_diagnostics()],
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


def recorded_output_options(
    stored: StoredVersion,
    *,
    served: OutputOptionsModel | None,
    capability_version: str,
    materialiser_build: str,
    code_index: CodeIndex,
    settings: DatasetsBuildSettings,
) -> OutputOptionsModel | None:
    """The output options a write that found `stored` on record answers: those its stored
    profile offers (`stored_output_profile`, `derive_output_options`), as a snapshot read of it
    derives them, or `served`, this call's, when the stored profile's labels were not read
    (`ManifestFacts.labels_incomplete`) or the version stores no profile. A call whose label
    read failed then answers a labelled version's options as recorded."""
    facts = stored.facts
    if not isinstance(facts, ManifestFacts) or facts.labels_incomplete is not None:
        return served
    profile = stored_output_profile(facts)
    if profile is None:
        return served
    capabilities = build_capabilities(
        capability_version=capability_version,
        build=materialiser_build,
        code_index_stamp=code_index.stamp,
        exported_at=current_release().exported_at,
        declarations=code_index.declarations,
        settings=settings,
    )
    return derive_output_options(
        profile,
        identity=cast("Mapping[str, object]", facts.definition.get("identity", {})),
        capabilities=capabilities,
        parties=code_index.parties,
        datasets=source_refs_of(facts.trace),
        code_systems=frame_code_systems(facts.trace, index=code_index),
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


def provenance_refs_of(facets: Iterable[Mapping[str, object]]) -> list[str]:
    """The provenance refs live or stored `trace.facets` entries select: the one a
    materialisation dispatched, and none for one whose facet probe was empty
    (`MaterialisationResult.probe_empty`), which selects no facet."""
    return [cast(str, facet["ref"]) for facet in facets if facet["axis"] == "provenance"]


def source_refs_of(trace: ManifestTrace | Mapping[str, object]) -> list[str]:
    """The provenance refs a version's numbers come from, in first-seen order: for a composite
    each component's (`trace.components`), whose tables its citation names, and otherwise the
    dataset its rows include (`provenance_refs_of`), a plain table's provenance or a declared
    dataset's id, which every row of its member provenances includes. A live `ManifestTrace` or
    a stored or wire trace mapping. The citation cites these, and the parties of their datasets
    decide which rows are totals; `provenance_refs_of` gives what the rows include, which the
    render's source guards read."""
    if isinstance(trace, ManifestTrace):
        components: Sequence[Mapping[str, object]] = trace.components
        facets: Iterable[Mapping[str, object]] = trace.facets
    else:
        components = cast("Sequence[Mapping[str, object]]", trace.get("components") or ())
        facets = cast("Iterable[Mapping[str, object]]", trace.get("facets", ()))
    if components:
        return list(
            dict.fromkeys(
                cast(str, component["provenance"])
                for component in components
                if component.get("provenance") is not None
            )
        )
    return provenance_refs_of(facets)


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


_WITHIN_TRACE = "stat_vars_within_trace"


def with_stat_vars_within_trace(
    profile: Mapping[str, object] | None, *, of: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    """The stored output `profile` stating what the profile `of` states on whether every
    `StatVar` of the frame is among its trace's (`OutputProfile.stat_vars_within_trace`), and
    stating nothing where `of` does not, as a profile stored before profiles recorded it. Both
    profiles describe one frame, and the word goes with the trace members it was said of, so a
    record that takes another build's members takes its word."""
    if profile is None:
        return None
    word = None if of is None else of.get(_WITHIN_TRACE)
    kept = {key: value for key, value in profile.items() if key != _WITHIN_TRACE}
    return kept if word is None else {**kept, _WITHIN_TRACE: word}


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
    they are unknown, on a version recorded before versions stored them until
    `backfill-descriptions` fills them, and left out when none of its observation groups has a continuation. Either
    adds `incomplete_after`, how complete the version's rows are, judged per source
    (`ManifestFacts.incomplete_after`, `FrameLineage.incomplete_after`), left out while unknown.
    Its `citation` is the served form, `licence*` members included. `version_body` stores the
    citation through `CitationModel.stored_json`, which drops them."""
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


def version_body(record: VersionRecord) -> dict[str, object]:
    """The `immutable_body` `record`'s facts encode, the JSON an image reading bodies reads.

    A dataset version's body is its `version_document` with its citation as stored
    (`CitationModel.stored_json`), and `output_profile` and a non-null `default_scope_plural`
    added. The `series_conversions` column alone has the per-group
    conversion records, which run to tens of megabytes on a wide converted mint. A published
    frame's body is its `version_document`, which has its `continuations` when they are known and some continue
    its observation groups, with a non-empty `composed_stat_vars` added. An absent fact omits its key. Neither
    has `incomplete_after`, which its column alone stores, nor its coverage's
    `missing_year`, which its column stores too, so a body stays one the previous image
    decodes. Nothing in this image reads the body.
    """
    body = version_document(unlinked_state(record).version)
    body.pop("incomplete_after", None)
    if isinstance(coverage := body.get("coverage"), Mapping):
        # `missing_year` is stored in its column (`snapshot.stored_coverage`).
        body["coverage"] = stored_coverage(cast("Mapping[str, object]", coverage))
    facts = record.facts
    if isinstance(facts, FrameLineage):
        if facts.continuations is None:
            # A body states known continuations only, as the previous image's bodies have none.
            del body["continuations"]
        if facts.composed_stat_vars:
            body["composed_stat_vars"] = [dict(entry) for entry in facts.composed_stat_vars]
        return body
    body["citation"] = CitationModel.model_validate(body["citation"]).stored_json()
    if facts.output_profile is not None:
        body["output_profile"] = dict(facts.output_profile)
    if facts.default_scope_plural is not None:
        body["default_scope_plural"] = facts.default_scope_plural
    return body


def persisted_manifest(
    *,
    stored: StoredVersion,
    served: Manifest,
    reshape_warnings: Sequence[WarningModel] = (),
) -> Manifest:
    """The manifest a write returns when its version record already existed.

    Every field comes from the stored version's facts (`stored_manifest`), so a re-mint after
    a graph rename keeps the stored citation, and its warnings, the origin findings recorded at
    mint included. From `served` it takes only `artifacts`, `output_options`,
    `series_coverage_stamp` and `diagnostics`, this call's. A `reshape_warnings` entry (this
    call's, `reshape_warning_models`) is appended when no stored warning has its `code` and
    `message`. A stored `origin_catalogue_stale` warning is dropped, since this call's
    diagnostics state the staleness of the catalogue bound to it. A `reshape_warnings`
    reporter warning for the collapse, replaces the stored one (`merged_warnings`).
    """
    manifest = stored_manifest(stored)
    stored_warnings = [
        warning for warning in manifest.warnings if warning.code != "origin_catalogue_stale"
    ]
    keys = {(warning.code, warning.message) for warning in stored_warnings}
    added: list[WarningModel] = []
    for warning in reshape_warnings:
        if (warning.code, warning.message) not in keys:
            keys.add((warning.code, warning.message))
            added.append(warning)
    return manifest.model_copy(
        update={
            "warnings": merged_warnings(stored_warnings, added),
            "diagnostics": list(served.diagnostics),
            "artifacts": list(served.artifacts),
            "output_options": served.output_options,
            "series_coverage_stamp": served.series_coverage_stamp,
        }
    )


def definition_version_record(
    *,
    manifest: Manifest,
    stored: StoredDefinition,
    materialisation: MintFacts,
    artifacts: Sequence[ArtifactEntryModel],
    record_only_artifacts: Sequence[ArtifactRecord] = (),
    base_content_version: str | None = None,
    frame_summed: bool | None = None,
    code_index_stamp: str | None = None,
    reporter_policy_key: str | None = None,
    incomplete_after: Sequence[Mapping[str, object]] | None = None,
    incomplete_after_built_at: datetime | None = None,
    labels_incomplete: str | None = None,
) -> VersionRecord:
    """The version record of a definition materialisation, linking `artifacts` and
    `record_only_artifacts`. A derived version stores the raw version it was rendered from as
    `base_content_version`, whether its frame has its summed rows as `frame_summed`
    (`render.DerivedVersion.summed`), and the stamp of the code index and render format it was
    rendered under (`versions.rendering_stamp`) as `code_index_stamp`. A raw version passes none of
    them. `reporter_policy_key` is the key of the overlap policy its reporter warning was
    counted under (`reporter_counts.policy_key_of`). `incomplete_after` is how complete the version's rows are (`incomplete_after`), `None`
    when unjudged, and `incomplete_after_built_at` the `built_at` of the catalogue build that
    judged it. With the `held_back` runs of `manifest.coverage` they are the version's judged
    record, which a later write refreshes together (`version_store._refresh_judged_record`).
    A derived version's runs are its base call's, since runs are stated whatever the window.
    `labels_incomplete` says why the graph read of the profile's labels failed, `None` when it
    did not (`ManifestFacts.labels_incomplete`). Only a raw version stores the per-group conversion records. A derived version's rows are
    not those observation groups, and the observations door, their reader, serves raw versions alone.

    Each of `artifacts`, rendered by this call, is linked under the key its `enrichment_stamp`
    salts (`versions.link_digest`). `record_only_artifacts` include their salt."""
    return VersionRecord(
        subject_id=stored.spec_id,
        subject_kind="spec",
        content_version=materialisation.content_version,
        schema_version=stored.schema_version,
        facts=manifest_facts(
            manifest,
            output_profile=materialisation.output_profile,
            series_conversions=(
                materialisation.series_conversions if base_content_version is None else None
            ),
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
        )
        + tuple(record_only_artifacts),
        base_content_version=base_content_version,
        frame_grammar_version=materialisation.trace.frame_grammar_version,
        frame_sha256=materialisation.frame_sha256,
        frame_summed=frame_summed,
        code_index_stamp=code_index_stamp,
        reporter_policy_key=reporter_policy_key,
    )


def collapsed_head_manifest(
    *,
    manifest: Manifest,
    derived: DerivedVersion,
    artifact: ArtifactEntryModel,
    statistics_artifact: ArtifactEntryModel,
    series_count: int,
    output_options: OutputOptionsModel | None,
    extra_warnings: Sequence[WarningModel] = (),
    reporter_warnings: Sequence[WarningModel] = (),
) -> Manifest:
    """Patches a raw head manifest for a derived identity (`render.DerivedVersion`) without a
    fresh materialisation.

    Updates content version, row count and the dimension counts the derived frame counts anew,
    observation-group count, artefacts, output options, and warnings: the raw version's and
    `extra_warnings`, the rendering's, with `reporter_warnings`, the warning for the derived version
    verdict on its reporting organisations, in place of any reporter warning already present in either
    (`with_reporter_verdict`). A party-totals cut adds the totals it left out to the trace
    (`party_totals.TRACE_KEY`), and a collapse rewrites the citation line for its sum
    (`collapsed_citation`). The cited sources, the rest of the trace, definition and
    `prepared_at` remain unchanged because a derived version preserves provenance and scope and
    renders from the raw version's record.
    """
    coverage = manifest.coverage.model_copy(
        update={
            "rows": derived.rows,
            "dimensions": [
                dimension.model_copy(
                    update={"count": derived.distinct.get(dimension.label, dimension.count)}
                )
                for dimension in manifest.coverage.dimensions
            ],
        }
    )
    trace = (
        {**manifest.trace, TRACE_KEY: list(derived.party_totals_left_out)}
        if derived.party_totals_left_out
        else manifest.trace
    )
    return manifest.model_copy(
        update={
            "content_version": derived.content_version,
            "citation": collapsed_citation(manifest.citation, base=manifest)
            if derived.summed
            else manifest.citation,
            "coverage": coverage,
            "trace": trace,
            "series_count": series_count,
            "warnings": with_reporter_verdict(
                [*manifest.warnings, *extra_warnings], reporter_warnings
            ),
            "artifacts": [artifact, statistics_artifact],
            "output_options": output_options,
        }
    )


def record_collapsed_head_version(
    *,
    manifest: Manifest,
    subject_id: str,
    schema_version: int,
    base_content_version: str,
    output_profile: OutputProfile,
    frame_sha256: str,
    frame_summed: bool,
    code_index_stamp: str,
    reporter_policy_key: str,
    incomplete_after: Sequence[Mapping[str, object]] | None = None,
    incomplete_after_built_at: datetime | None = None,
    labels_incomplete: str | None = None,
    record_only_artifacts: Sequence[ArtifactRecord] = (),
    version_writer: VersionRecordWriter = NULL_VERSION_RECORD_WRITER,
    trace_id: str | None = None,
    describer_for: Callable[[VersionRecord], VersionDescriber | None] | None = None,
) -> bool:
    """Records a head-hit collapse without a fresh materialisation result and returns `False` if
    the record already existed.

    `manifest` is already patched. `base_content_version` names the raw materialisation, and
    `output_profile`, `frame_sha256` and `frame_summed` (`render.DerivedVersion.summed`) are the
    collapsed frame's, `code_index_stamp` the stamp of the code index and render format it was
    rendered under (`versions.rendering_stamp`), `reporter_policy_key` the key of the overlap
    policy its reporter warning was counted under (`reporter_counts.policy_key_of`),
    `incomplete_after` its record
    (`collapsed_incomplete_after`), and `incomplete_after_built_at` the `built_at` of the build
    that judged the base's, and `labels_incomplete` why the graph read of `output_profile`'s
    labels failed (`ManifestFacts.labels_incomplete`). The `held_back` runs of
    `manifest.coverage` are the base's, which
    a write of a version already on record stores with `incomplete_after`
    (`version_store._refresh_judged_record`). The artefacts in `manifest`
    are linked as `definition_version_record` links its `artifacts`. `ON CONFLICT DO NOTHING`
    makes repeated writes idempotent. `describer_for` gives the describer that writes the
    version's description record in the same transaction, from the record this call stores;
    `None`, or a describer of `None`, writes none.
    """
    record = VersionRecord(
        subject_id=subject_id,
        subject_kind="spec",
        content_version=manifest.content_version,
        schema_version=schema_version,
        facts=manifest_facts(
            manifest,
            output_profile=output_profile,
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
            for artifact in manifest.artifacts
        )
        + tuple(record_only_artifacts),
        base_content_version=base_content_version,
        frame_grammar_version=FRAME_GRAMMAR_VERSION,
        frame_sha256=frame_sha256,
        frame_summed=frame_summed,
        code_index_stamp=code_index_stamp,
        reporter_policy_key=reporter_policy_key,
    )
    if describer_for is not None:
        record = replace(record, describer=describer_for(record))
    with phase("record"):
        return version_writer.record_version(record, trace_id=trace_id)
