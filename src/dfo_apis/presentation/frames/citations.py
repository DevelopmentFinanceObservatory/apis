"""The citation a frame loads with, and what each source it cites documents, read for
`dfo_apis.presentation.frames.frame_store.LiveFrameStore.load`.

A published `ops_` frame's version stores only its lineage, so `load()` adds a citation as
`manifest["citation"]`. A frame whose recipe names roots that cite sources is cited as the
derived manifest cites it, its roots' citations merged (`dfo_apis.datasets.analysis.derived.recipe_citation`),
and those are filled as a dataset version's stored citation is. A frame with no recipe, or
whose roots cite nothing, is cited with the sources its `provenance` column names, read from
the graph. That read covers the first 300 distinct refs in row order. Later refs are cited by
their ref alone. A dataset version's stored citation is served with its empty documentation and licence fields
filled from a live read of the sources with an empty field
(`dfo_apis.datasets.versions.manifests.manifest.citation_healed_from`), as a Datasets bundle cites it; a stored
citation with every field set reads nothing. A frame that has a description record reads
every cited source, since its card words what each source's document says. Either citation
read documents each source it reads, one read per load, and the frame includes what each
source's document says, its publisher, last download and next release, as
`ResolvedFrame.source_documents`.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from typing import cast

from dfo_apis.datasets.analysis.derived import recipe_citation
from dfo_apis.datasets.versions.manifests.manifest import (
    HEALED_FIELDS,
    build_citation,
    citation_healed_from,
)
from dfo_apis.datasets.wire.models.manifest import CitationModel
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
"""Distinct source refs `cited_manifest` sends to `read_source_citations` in one `load()` call:
a derived frame's provenance refs in row order, a root frame's stored citation sources in their
order. On a derived frame a ref beyond the cap is cited by its ref alone, as a ref the graph does
not hold is. On a root frame a source beyond the cap keeps its stored fields and documents
nothing."""


def _source_documents(live: Mapping[str, SourceCitation]) -> dict[str, SourceDocumentFacts]:
    """What each documented source's document says, by provenance dcid, as the Datasets
    description door reads it: its publisher, its last download and its next release."""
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
    """Whether every documentation read behind `live` answered."""
    return not any(cited.documentation_read_failed for cited in live.values())


def cited_manifest(
    deps, frame: ResolvedFrame, *, stored_manifest: Mapping[str, object], deadline: float
) -> tuple[Mapping[str, object], dict[str, SourceDocumentFacts], bool]:
    """The manifest with its live citation, what each cited source's document says, and
    whether every citation read completed. One documented citation read
    (`source_citations`) serves both. A derived frame whose recipe roots cite sources
    (`roots_citation`) is cited with them, filled as a root frame's stored citation is.
    Any other derived frame cites its provenance refs from the graph. A root frame's stored
    citation has its empty fields filled
    (`dfo_apis.datasets.versions.manifests.manifest.citation_healed_from`) from a read of its distinct sources with
    an empty `HEALED_FIELDS` member, or of all its distinct sources when the frame has a
    description record, whose card words what each source's document says. The read
    covers the first `CITATION_READ_CAP` of those. A source beyond the cap stands as
    stored and documents nothing. A root frame with no source to read reads nothing. With no
    graph, or no stored citation on a root frame, the stored manifest stands, documents
    nothing and is complete.

    Raises:
        ValueError: a derived frame has no `retrieved_on`, which the frame store always sets.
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
    """A derived frame's citation as the derived manifest gives it, its recipe roots'
    citations merged (`dfo_apis.datasets.analysis.derived.recipe_citation`), or `None` when the store
    reads no recipes, the frame has no recipe yet, or its roots cite no source."""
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
    """`stored_manifest` with the citation of a derived frame's distinct `provenance` refs,
    in row order, a declared composite's cited by its component tables
    (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`) as a version of it is, shaped as a dataset
    version manifest's `citation`, each source with its documentation and the text written
    for the `retrieved` date; what each source's document says, and whether every read
    behind them completed. The line routes through the DFO as the steps its description
    the record's `steps` decide
    (`dfo_data_tools.description.text.citation.figures_processed`). The read covers the first
    `CITATION_READ_CAP` refs. With no graph, and for refs beyond the cap, each source is
    named by its ref alone. A failed or overdue citation read leaves the citation out and
    is not complete, so `load` retries it. A failed documentation read leaves only that
    source's `documentation` out and is not complete either. A source the graph documents
    nothing for is complete.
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
    """Each of `refs` cited with its documentation (`read_source_citations` with
    `documented`), read from the origin catalogue, else the graph, within the absolute
    monotonic `deadline` and timed as the call's `citation` phase, or `None` when the read
    failed, which is logged. The store has a graph."""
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
