"""Read source documentation and the source catalogue.

Documents are cached per dcid, origin catalogue build and graph generation. Currency and granularity
stay out of the cached document and are looked up on each response, so a release swap shows at once.
The release's coverage view has only variables that declare roles, so a Provenance without rows
reads as unknown.
"""

from __future__ import annotations

import functools
import logging
import time
from concurrent.futures import Executor
from typing import TYPE_CHECKING

from dfo_provenance_docs import DocumentErrorReason

from dfo_apis.graph.config import GRAPH_NODE_TIMEOUT_SECONDS, GRAPH_PROVENANCE_DOC_CACHE_SIZE
from dfo_apis.graph.nodes.origin_models import GraphDataCommonsRef, SourceNodeRef
from dfo_apis.graph.nodes.source_models import (
    ChangeEntry,
    DatasetEntry,
    DocumentErrorEntry,
    Exclusion,
    Methodology,
    ProvenanceEntry,
    ScopeAndUnits,
    SourceCatalogue,
    SourceCatalogueEntry,
    SourceDetails,
    SourceDocumentation,
    SourceLicense,
    TransformationLogEntry,
    VersionHistoryEntry,
)
from dfo_apis.graph.nodes.usage import usage_document
from dfo_apis.graph.reads.deps import GraphDeps, log_queue_wait
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CardFacts,
    Catalogue,
    ProvenanceRow,
    SourceRef,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    BASE,
    DFO,
    UN_SYSTEM,
    DataCommons,
)
from dfo_data_tools.indexes.origin_catalogue.tables.registry import Exclusion as RegistryExclusion
from dfo_data_tools.indexes.origin_catalogue.tables.registry import (
    Registry,
    load_registry,
)
from dfo_data_tools.materialise.reads.cadence import cadence_label
from dfo_data_tools.materialise.reads.provenance_doc import (
    CoverageFacts,
    NotASourceNode,
    ProvenanceDoc,
    SourceDocumentNotFound,
    TooManyChildProvenances,
    coverage_facts_from_index,
    read_provenance_doc,
    with_coverage_facts,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache
from dfo_data_tools.platform.web.static_response import (
    FrozenJSON,
    freeze_public_json,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)


def to_wire(doc: ProvenanceDoc) -> SourceDocumentation:
    return SourceDocumentation(
        details=SourceDetails(
            name_of_source=doc.name_of_source,
            publisher=doc.publisher,
            source=SourceNodeRef.of(doc.source) if doc.source is not None else None,
            data_commons=(
                GraphDataCommonsRef.of(doc.data_commons) if doc.data_commons is not None else None
            ),
            description=doc.description,
            source_url=doc.source_url,
            source_data_url=doc.source_data_url,
            citation=doc.citation,
        ),
        license=SourceLicense(
            type=doc.license_type,
            url=doc.license_url,
            update_cadence=cadence_label(doc.update_cadence),
            last_update=doc.last_update,
            next_expected_update=doc.next_expected_update,
        ),
        scope_and_units=ScopeAndUnits(
            countries=[],
            years_covered=doc.years_covered,
            granularity=doc.granularity,
            currencies=list(doc.currencies),
        ),
        methodology=Methodology(description=doc.methodology),
        data_notes=list(doc.data_notes),
        usage=usage_document(),
        transformation_log=[
            TransformationLogEntry(transformation=step.title, description=step.description)
            for step in doc.transformation_log
        ],
        version_history=[
            VersionHistoryEntry(
                date=release.date.isoformat(),
                title=release.title,
                changes=[
                    ChangeEntry(kind=change.kind.value, note=change.note)
                    for change in release.changes
                ],
            )
            for release in doc.version_history
        ],
        gaps=list(doc.gaps),
        document_errors=[
            DocumentErrorEntry(
                member=issue.member,
                line=issue.line,
                reason=(
                    issue.reason.value
                    if isinstance(issue.reason, DocumentErrorReason)
                    else issue.reason
                ),
            )
            for issue in doc.document_errors
        ],
    )


def _coverage_facts_of(
    deps: GraphDeps, provenance_dcids: tuple[str, ...]
) -> tuple[CoverageFacts, bool]:
    """Return the coverage facts, and whether the index could not be read, which makes their gaps
    transient.

    Runs on the event loop, since `current()` does no I/O. Both facts come from one snapshot, so a
    release swap cannot mix two builds.
    """
    try:
        index = deps.coverage.current()
    except Exception:
        logger.warning(
            "Graph sources door could not read the coverage index for Provenances %s; "
            "currencies serve [] and granularity serves null",
            list(provenance_dcids),
            exc_info=True,
        )
        return CoverageFacts(), True
    return coverage_facts_from_index(index, provenance_dcids), False


def new_provenance_doc_cache(
    *, executor: Executor, generation: GenerationProvider
) -> SingleFlightCache[tuple[str, str], ProvenanceDoc]:
    return SingleFlightCache(
        maxsize=GRAPH_PROVENANCE_DOC_CACHE_SIZE,
        flight_timeout_s=GRAPH_NODE_TIMEOUT_SECONDS,
        executor=executor,
        generation=generation,
    )


async def _read_provenance_doc(deps: GraphDeps, dcid: str) -> ProvenanceDoc:
    """The key includes the catalogue build, which decides the children the document covers. The
    generation is refreshed first, so the stamp is fresh after an idle gap.
    """
    await deps.generation.refresh_if_stale()
    deadline = time.monotonic() + GRAPH_NODE_TIMEOUT_SECONDS
    catalogue = current_catalogue()

    def read(flight_deadline: float) -> ProvenanceDoc:
        return read_provenance_doc(deps.graph, dcid, deadline=flight_deadline, catalogue=catalogue)

    return await deps.provenance_docs.aget_or_fetch(
        (dcid, catalogue.build_id), log_queue_wait(read), deadline=deadline
    )


async def read_source_documentation(deps: GraphDeps, dcid: str) -> tuple[SourceDocumentation, bool]:
    doc = await _read_provenance_doc(deps, dcid)
    facts, transient_gap = _coverage_facts_of(deps, doc.provenances)
    return to_wire(with_coverage_facts(doc, facts)), transient_gap


def sources_failure(
    exc: BaseException,
) -> SourceDocumentNotFound | NotASourceNode | TooManyChildProvenances | GraphReadError | None:
    if isinstance(
        exc, SourceDocumentNotFound | NotASourceNode | TooManyChildProvenances | GraphReadError
    ):
        return exc
    return None


def _exclusion(exclusion: RegistryExclusion) -> Exclusion:
    return Exclusion(ref=exclusion.provenance, reason=exclusion.reason)


_NO_FACTS = CardFacts()


def _dataset_entry(ref: str, label: str, facts: CardFacts) -> DatasetEntry:
    return DatasetEntry(
        ref=ref,
        label=label,
        provenances=[],
        description=facts.description,
        license_type=facts.license_type,
        update_cadence=cadence_label(facts.update_cadence),
        years_covered=facts.years_covered,
        source_url=facts.source_url,
    )


def _datasets(rows: Iterable[ProvenanceRow], catalogue: Catalogue) -> list[DatasetEntry]:
    """A row with no Dataset forms a separate group."""
    groups: dict[str, DatasetEntry] = {}
    for row in rows:
        ref = entry_ref(row)
        group = groups.get(ref)
        if group is None:
            label = row.dataset.label if row.dataset is not None else row.name
            facts = catalogue.dataset_facts(ref) or _NO_FACTS
            group = groups[ref] = _dataset_entry(ref, label, facts)
        group.provenances.append(ProvenanceEntry(ref=row.id, label=row.name))
    return list(groups.values())


def build_source_catalogue(*, registry: Registry, catalogue: Catalogue) -> SourceCatalogue:
    """A provenance the registry excludes is never also listed as admitted. An entry with nothing
    listed serves empty `provenances`, as when the registry is newer than the build.
    """
    excluded = {
        exclusion.provenance for base in registry.base for exclusion in base.exclusions or ()
    }
    rows_by_source: dict[tuple[DataCommons, str], list[ProvenanceRow]] = {}
    for row in catalogue.provenance_rows():
        if row.id not in excluded:
            rows_by_source.setdefault((row.data_commons, row.source.ref), []).append(row)

    def entry(
        source: SourceRef,
        origin: DataCommons,
        exclusions: tuple[Exclusion, ...] = (),
    ) -> SourceCatalogueEntry:
        return SourceCatalogueEntry(
            source=SourceNodeRef.of(source),
            data_commons=GraphDataCommonsRef.of(origin),
            datasets=_datasets(rows_by_source.get((origin, source.ref), ()), catalogue),
            exclusions=list(exclusions),
        )

    dfo_sources = dict.fromkeys(
        row.source for row in catalogue.provenance_rows() if row.data_commons == DFO
    )
    return SourceCatalogue(
        sources=[
            *(entry(source, DFO) for source in dfo_sources),
            *(
                entry(
                    SourceRef(ref=base.source, label=base.label),
                    BASE,
                    tuple(_exclusion(exclusion) for exclusion in base.exclusions or ()),
                )
                for base in registry.base
            ),
            *(
                entry(SourceRef(ref=agency.provenance, label=agency.label), UN_SYSTEM)
                for agency in (registry.un_system if catalogue.un_system_enabled else ())
            ),
        ]
    )


@functools.cache
def _packaged_registry() -> Registry:
    return load_registry()


@functools.lru_cache(maxsize=1)
def frozen_source_catalogue(build_id: str) -> FrozenJSON:
    """`build_id` keys the cache and must identify the bound catalogue. The packaged registry is
    fixed for the process.
    """
    catalogue = current_catalogue()
    document = build_source_catalogue(registry=_packaged_registry(), catalogue=catalogue)
    return freeze_public_json(document.model_dump(mode="json"), max_age=300)
