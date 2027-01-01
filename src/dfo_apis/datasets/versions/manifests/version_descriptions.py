"""The `VersionDescriber` each version-writing site hands its version write.

A describer builds the version's description record (`dfo_apis.datasets.versions.manifests.description_record`) inside
the transaction that writes the version row, from the version as stored, and settles a record
the version already has. It reads nothing there. Its site reads the labels of every dcid the
record names before the transaction, in one batched graph read (`read_labels`), so a record
stores each label it could read, dated by the day of the read. A failed read stores none, and
the composer words those refs from today's vocabulary or leaves a gap.

- `mint_describers`: a `spec_` mint's record, with the title its labels compose, and the record
  of a collapse at mint, derived from the raw version's record.
- `collapse_describer`: a collapsed head's record, derived from its base version's record.

A defect while building a record, here or inside the transaction, never fails the version
write: the failure is logged once at error level (`versions.log_description_build_failure`),
and the version is stored without a record. A read of that version states no description. Only a
`datasets.v2_version` row stored without one is described when it is read
(`dfo_apis.datasets.analysis.builds.version_descriptions`). A factory then does not give any describer.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from dfo_apis.datasets.models.options import GroupbyOptions
from dfo_apis.datasets.versions.manifests.description_record import (
    collapsed_record,
    mint_record,
    selected_summed_refs,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    named_refs,
    with_labels,
)
from dfo_apis.datasets.wire.records.versions import (
    LateFields,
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

    def describe(
        self, version: VersionRecord, *, base: DescriptionRecord | None
    ) -> DescriptionRecord:
        record = mint_record(
            version, figures=self.figures, code_index=self.code_index, title=self.title
        )
        return with_labels(record, self.labels, read=self.read)

    def settle(self, stored: DescriptionRecord, *, version: VersionRecord) -> LateFields | None:
        return None


@dataclass(frozen=True)
class CollapseDescriber:
    """A derived version's record, derived from its base version's stored record. A base that
    has no record leaves the derived version without one. `summed` is set for a
    multi-contributor collapse (`description_record.collapsed_record`). `variables` are the
    statistical variables a `groupby.codes` selection kept (`description_record.selected_summed_refs`),
    `None` for a sum of every `StatVar` with data. `reporters_summed` says a total of the
    collapse adds the rows of two or more reporting organisations."""

    figures: SeriesFigures
    labels: Mapping[str, str]
    read: datetime.date
    summed: bool = True
    adds: bool = True
    variables: tuple[str, ...] | None = None
    reporters_summed: bool = False

    def describe(
        self, version: VersionRecord, *, base: DescriptionRecord | None
    ) -> DescriptionRecord | None:
        if base is None:
            logger.warning(
                "description record not built: the base holds no record id=%s "
                "content_version=%s base_content_version=%s",
                version.subject_id,
                version.content_version,
                version.base_content_version,
            )
            return None
        record = collapsed_record(
            base,
            version,
            figures=self.figures,
            summed=self.summed,
            adds=self.adds,
            variables=self.variables,
            reporters_summed=self.reporters_summed,
        )
        return with_labels(record, self.labels, read=self.read)

    def settle(self, stored: DescriptionRecord, *, version: VersionRecord) -> LateFields | None:
        return None


@dataclass(frozen=True)
class MintDescribers:
    """The describers of one mint: its version's and, for a collapse, the collapsed one's.
    Both are `None` when building them failed."""

    version: MintDescriber | None
    collapsed: CollapseDescriber | None


def mint_describers(
    version: VersionRecord,
    *,
    figures: SeriesFigures,
    collapsed: tuple[VersionRecord, SeriesFigures] | None,
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    collapsed_summed: bool = True,
    collapsed_adds: bool = True,
    collapsed_groupby: GroupbyOptions | None = None,
    collapsed_reporters_summed: bool = False,
) -> MintDescribers:
    """The describers of a mint of `version`, and of the derived version it renders, which
    `collapsed_summed` says sums the definition's variables and `collapsed_groupby` summed,
    adding the rows of two or more reporting organisations into one total where
    `collapsed_reporters_summed` says so,
    with the labels both records name read in one batch, and the title they compose. A build
    that fails gives neither."""

    def build() -> MintDescribers:
        return _mint_describers(
            version,
            figures=figures,
            collapsed=collapsed,
            collapsed_summed=collapsed_summed,
            collapsed_adds=collapsed_adds,
            collapsed_groupby=collapsed_groupby,
            collapsed_reporters_summed=collapsed_reporters_summed,
            code_index=code_index,
            enrichment=enrichment,
            deadline=deadline,
        )

    built = _guarded(version, build)
    return built if built is not None else MintDescribers(version=None, collapsed=None)


def _mint_describers(
    version: VersionRecord,
    *,
    figures: SeriesFigures,
    collapsed: tuple[VersionRecord, SeriesFigures] | None,
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    collapsed_summed: bool,
    collapsed_adds: bool = True,
    collapsed_groupby: GroupbyOptions | None = None,
    collapsed_reporters_summed: bool = False,
) -> MintDescribers:
    provisional = mint_record(version, figures=figures, code_index=code_index, title=None)
    refs = named_refs(provisional)
    variables: tuple[str, ...] | None = None
    if collapsed is not None:
        collapsed_version, collapsed_figures = collapsed
        variables = _variables(collapsed_version, collapsed_groupby, code_index)
        refs += named_refs(
            collapsed_record(
                provisional,
                collapsed_version,
                figures=collapsed_figures,
                summed=collapsed_summed,
                adds=collapsed_adds,
                variables=variables,
                reporters_summed=collapsed_reporters_summed,
            )
        )
    labels = read_labels(enrichment, refs, deadline=deadline)
    read = utc_now().date()
    title = mint_title(
        with_labels(provisional, labels, read=read), labels=labels, code_index=code_index
    )
    return MintDescribers(
        version=MintDescriber(
            figures=figures, code_index=code_index, title=title, labels=labels, read=read
        ),
        collapsed=None
        if collapsed is None
        else CollapseDescriber(
            figures=collapsed[1],
            labels=labels,
            read=read,
            summed=collapsed_summed,
            adds=collapsed_adds,
            variables=variables,
            reporters_summed=collapsed_reporters_summed,
        ),
    )


def _variables(
    version: VersionRecord, groupby: GroupbyOptions | None, code_index: CodeIndex
) -> tuple[str, ...] | None:
    selected = selected_summed_refs(version, groupby=groupby, code_index=code_index)
    return None if selected is None else tuple(selected)


def collapse_describer(
    version: VersionRecord,
    *,
    figures: SeriesFigures,
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    summed: bool = True,
    adds: bool = True,
    groupby: GroupbyOptions | None = None,
    reporters_summed: bool = False,
) -> CollapseDescriber | None:
    """The describer of a head's derived `version`, which `summed` says sums the definition's
    variables and `groupby` summed, adding the rows of two or more reporting organisations
    into one total where `reporters_summed` says so, with the labels of what it names, or
    `None` when building it failed. The version's facts have its base's trace, which stands in for the base's
    record here."""

    def build() -> CollapseDescriber:
        base = mint_record(version, figures=figures, code_index=code_index, title=None)
        variables = _variables(version, groupby, code_index)
        refs = named_refs(
            collapsed_record(
                base,
                version,
                figures=figures,
                summed=summed,
                adds=adds,
                variables=variables,
                reporters_summed=reporters_summed,
            )
        )
        return CollapseDescriber(
            figures=figures,
            labels=read_labels(enrichment, refs, deadline=deadline),
            read=utc_now().date(),
            summed=summed,
            adds=adds,
            variables=variables,
            reporters_summed=reporters_summed,
        )

    return _guarded(version, build)


def _guarded[T](version: VersionRecord, build: Callable[[], T]) -> T | None:
    """`build()`, or `None` after logging its failure: a defect in a record's builder leaves
    the version without a record and never fails its write."""
    try:
        return build()
    except Exception:
        log_description_build_failure(version)
        return None
