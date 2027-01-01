"""What builds the description record of a dataset build's version.

A describer builds the record (`dfo_apis.datasets.versions.manifests.description_record`) and
reads nothing. `mint_describer` reads the labels of every dcid the record names first, in one
batched graph read (`read_labels`), so a record
stores each label it could read, dated by the day of the read. A failed read stores none, and
the composer words those refs from today's vocabulary or leaves a gap.

A defect while building a record never fails the build: the failure is logged once at error level
(`versions.log_description_build_failure`), and the version is stored without a record and
described when it is read (`dfo_apis.datasets.analysis.builds.version_descriptions`)."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from dfo_apis.datasets.versions.manifests.description_record import mint_record
from dfo_apis.datasets.versions.manifests.description_steps import (
    named_refs,
    with_labels,
)
from dfo_apis.datasets.wire.records.versions import (
    VersionRecord,
    log_description_build_failure,
)
from dfo_apis.stores.database.clock import utc_now
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.description.text.compose import version_title
from dfo_data_tools.description.words.vocabulary import Vocabulary, build_vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.materialise.frames.statistics import SeriesFigures
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)


def read_labels(
    enrichment: EnrichmentLookup, refs: Iterable[str], *, deadline: float | None
) -> dict[str, str]:
    """The graph label of each of `refs` that has one, in one batched read bounded by the
    absolute monotonic `deadline`. A failed read, including one past its deadline or its size
    cap, does not give any label."""
    requested = sorted(set(refs))
    if not requested:
        return {}
    try:
        fields = enrichment.lookup(requested, deadline=deadline)
    except (GraphReadError, GraphCapExceededError):
        logger.warning(
            "description record label read failed refs=%d", len(requested), exc_info=True
        )
        return {}
    return {ref: label for ref, read in fields.items() if (label := read.get("label"))}


def release_vocabulary(labels: Mapping[str, str]) -> Vocabulary:
    """The words of the bound release, with `labels` for every other node."""
    views = current_release().views
    return build_vocabulary(
        index=views.code_index,
        measure_index=views.measure_index,
        labels=labels,
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )


def mint_title(
    record: DescriptionRecord, *, labels: Mapping[str, str], code_index: CodeIndex
) -> str | None:
    """The title the composer gives `record`, which has no title, in the words
    `labels` and the code index have, or `None` when they cannot word it. It composes the title
    alone, by the rule `describe_version` titles a version by (`version_title`). Only the title
    leaves, and the record stores its labels dated by their read, so no graph generation or
    catalogue build joins the vocabulary's revision."""
    assert record.evidence.title is None, "a record composing its mint title holds none"
    vocabulary = build_vocabulary(
        index=code_index,
        measure_index=get_measure_index(),
        labels=labels,
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )
    return version_title(record, vocabulary)


@dataclass(frozen=True)
class MintDescriber:
    """A `spec_` version's record, built from its stored facts and this mint's numbers."""

    figures: SeriesFigures
    code_index: CodeIndex
    title: str | None
    labels: Mapping[str, str]
    read: datetime.date

    def describe(self, version: VersionRecord) -> DescriptionRecord:
        record = mint_record(
            version, figures=self.figures, code_index=self.code_index, title=self.title
        )
        return with_labels(record, self.labels, read=self.read)


def mint_describer(
    version: VersionRecord,
    *,
    figures: SeriesFigures,
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
) -> MintDescriber | None:
    """The describer of a mint of `version`, with the labels its record names read in one batch
    and the title they compose, or `None` after logging its failure: a defect in it leaves the
    version without a record and never fails its write."""
    try:
        return _mint_describer(
            version,
            figures=figures,
            code_index=code_index,
            enrichment=enrichment,
            deadline=deadline,
        )
    except Exception:
        log_description_build_failure(version)
        return None


def _mint_describer(
    version: VersionRecord,
    *,
    figures: SeriesFigures,
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
) -> MintDescriber:
    provisional = mint_record(version, figures=figures, code_index=code_index, title=None)
    labels = read_labels(enrichment, named_refs(provisional), deadline=deadline)
    read = utc_now().date()
    title = mint_title(
        with_labels(provisional, labels, read=read), labels=labels, code_index=code_index
    )
    return MintDescriber(
        figures=figures, code_index=code_index, title=title, labels=labels, read=read
    )
