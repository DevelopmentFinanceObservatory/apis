from __future__ import annotations

from collections.abc import Mapping

from dfo_data_tools.description.words.vocabulary import SourceDocumentFacts
from dfo_data_tools.materialise.reads.provenance_doc import SourceCitation

_CITATION_READ_CAP = 300
"""Distinct source refs `_cited_manifest` sends to `read_source_citations` in one `load()` call:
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
