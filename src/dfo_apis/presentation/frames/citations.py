"""The citation a frame loads with, and what each source it cites documents.

A derived frame is cited by its recipe roots' citations, else by the sources its `provenance` column
names. A dataset version's stored citation has its empty fields filled from the graph.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from typing import cast

from dfo_apis.datasets.analysis.derived import recipe_citation
from dfo_apis.datasets.models.manifest import CitationModel
from dfo_apis.datasets.versions.manifests.manifest import (
    HEALED_FIELDS,
    build_citation,
    citation_healed_from,
)
from dfo_apis.presentation.frames.refs import DERIVED_SPEC_PREFIX
from dfo_data_tools.assembler.core.ports import FrameRef, ResolvedFrame
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.citation import figures_processed
from dfo_data_tools.description.words.vocabulary import SourceDocumentFacts
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.materialise.reads.provenance_doc import SourceCitation, read_source_citations
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

logger = logging.getLogger(__name__)

CITATION_READ_CAP = 300
"""Distinct source refs read per `load()`. A derived frame's ref past the cap is cited by ref alone;
a root frame's keeps its stored fields and documents nothing.
"""


def _source_documents(live: Mapping[str, SourceCitation]) -> dict[str, SourceDocumentFacts]:
    return {
        ref: SourceDocumentFacts(
            publisher=doc.source.ref if doc.source is not None else None,
            last_downloaded=doc.last_update,
            next_release=doc.next_expected_update,
        )
        for ref, cited in live.items()
        if (doc := cited.documentation) is not None
    }


def _documented(live: Mapping[str, SourceCitation]) -> bool:
    return not any(cited.documentation_read_failed for cited in live.values())


def cited_manifest(
    deps, frame: ResolvedFrame, *, stored_manifest: Mapping[str, object], deadline: float
) -> tuple[Mapping[str, object], dict[str, SourceDocumentFacts], bool]:
    """The manifest with its live citation, each source's document facts, and whether every read
    completed.

    With no graph, or no stored citation on a root frame, the stored manifest stands and counts as
    complete.

    Raises:
        ValueError: A derived frame has no `retrieved_on`, which the frame store always sets.
    """
    frame_ref = frame.frame_ref
    if frame_ref.spec_id.startswith(DERIVED_SPEC_PREFIX):
        cited = roots_citation(deps, frame_ref)
        if cited is None:
            if frame.retrieved_on is None:
                raise ValueError(f"{frame_ref.spec_id} has no date to cite its sources by")
            return derived_citation(
                deps,
                frame.frame,
                stored_manifest=stored_manifest,
                frame_ref=frame_ref,
                steps=()
                if frame.description_record is None
                else frame.description_record.known_steps,
                retrieved=frame.retrieved_on,
                deadline=deadline,
            )
        stored_manifest = {**stored_manifest, "citation": cited.model_dump(mode="json")}
    if deps.graph is None or "citation" not in stored_manifest:
        return stored_manifest, {}, True
    stored_citation = CitationModel.model_validate(stored_manifest["citation"])
    described = frame.description_record is not None
    refs = list(
        dict.fromkeys(
            source.ref
            for source in stored_citation.sources
            if described or any(getattr(source, name) is None for name in HEALED_FIELDS)
        )
    )
    if not refs:
        return stored_manifest, {}, True
    live = source_citations(deps, refs[:CITATION_READ_CAP], frame_ref=frame_ref, deadline=deadline)
    if live is None:
        return stored_manifest, {}, False
    citation = citation_healed_from(stored_citation, live)
    if citation != stored_citation:
        stored_manifest = {**stored_manifest, "citation": citation.model_dump(mode="json")}
    return stored_manifest, _source_documents(live), _documented(live)


def roots_citation(deps, frame_ref: FrameRef) -> CitationModel | None:
    """`None` when recipes are not read, the frame has none yet, or its roots cite no source."""
    if deps.recipe_reader is None:
        return None
    record = deps.recipe_reader.read_recipe(
        spec_id=frame_ref.spec_id, content_version=frame_ref.content_version
    )
    citation = recipe_citation(deps.snapshots, record)
    return citation if citation.sources else None


def derived_citation(
    deps,
    doc: Mapping[str, object],
    *,
    stored_manifest: Mapping[str, object],
    frame_ref: FrameRef,
    steps: Sequence[Step],
    retrieved: datetime.date,
    deadline: float,
) -> tuple[Mapping[str, object], dict[str, SourceDocumentFacts], bool]:
    """Cite a derived frame from its `provenance` refs, in the shape of a manifest's `citation`.

    A failed or overdue read leaves the citation or a source's `documentation` out and is not
    complete, so `load` retries. A source the graph documents nothing for is complete.
    """
    columns = tuple(cast("Sequence[str]", doc["columns"]))
    refs: list[str] = []
    if PROVENANCE_COLUMN in columns:
        index = columns.index(PROVENANCE_COLUMN)
        rows = cast("Sequence[Sequence[object]]", doc["rows"])
        refs = list(
            dict.fromkeys(
                dataset
                for row in rows
                if row[index]
                for dataset in provenance_datasets(cast(str, row[index]))
            )
        )
    live: dict[str, SourceCitation] = {}
    if deps.graph is not None and refs:
        read = source_citations(
            deps, refs[:CITATION_READ_CAP], frame_ref=frame_ref, deadline=deadline
        )
        if read is None:
            return stored_manifest, {}, False
        live = read
    citation, _ = build_citation(
        provenance_refs=refs,
        source_citations=live,
        retrieved=retrieved,
        processed=figures_processed(version_id=frame_ref.spec_id, steps=steps),
    )
    manifest = {**stored_manifest, "citation": citation.model_dump(mode="json")}
    return manifest, _source_documents(live), _documented(live)


def source_citations(
    deps, refs: Sequence[str], *, frame_ref: FrameRef, deadline: float
) -> dict[str, SourceCitation] | None:
    """`None` when the read failed or passed `deadline` (monotonic), which is logged."""
    assert deps.graph is not None
    try:
        with phase("citation"):
            return read_source_citations(
                deps.graph,
                refs,
                catalogue=current_catalogue(),
                deadline=deadline,
                documented=True,
            )
    except GraphReadError:
        logger.warning(
            "Citation read failed for spec_id %s content_version %s (%d refs); "
            "serving the frame with its stored citation, if any",
            frame_ref.spec_id,
            frame_ref.content_version,
            len(refs),
            exc_info=True,
        )
        return None
