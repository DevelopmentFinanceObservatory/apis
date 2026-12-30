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
- `publish_describer`: an `ops_` publish's record, with the posted step records. On a version
  that already has a record without steps it fills them once, together with what derives
  from them, replacing the inputs its lineage listed with those its steps retrieve, the
  observation-group facts with those counted under the continuations those inputs include, and the version
  row's continuations with them, and it refuses steps whose facts differ from the stored
  ones (`step_facts`). Steps whose labels or notes alone differ leave the stored ones as they
  are.

A defect while building a record, here or inside the transaction, never fails the version
write: the failure is logged once at error level (`versions.log_description_build_failure`),
and the version is stored without a record. A read of that version states no description. Only a
`datasets.v2_version` row stored without one is described when it is read
(`dfo_apis.datasets.analysis.builds.version_descriptions`). A mint or collapse factory then does not give any describer. A publish factory gives
one that describes nothing and still refuses posted steps that differ from stored ones, since
comparing them does not need any record built. It fills no late steps.
"""

from __future__ import annotations

import datetime
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

from pydantic import MISSING, BaseModel, JsonValue

from dfo_analysis_engine.spec.steps import NOTE_COUNTS, NOTE_PARAMS
from dfo_apis.datasets.models.options import GroupbyOptions
from dfo_apis.datasets.versions.manifests.description_record import (
    PublishedFrameFacts,
    collapsed_record,
    mint_record,
    publish_record_of,
    selected_summed_refs,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    named_refs,
    with_labels,
)
from dfo_apis.datasets.wire.records.versions import (
    DescriptionDiverges,
    LateFields,
    VersionRecord,
    log_description_build_failure,
)
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.dataset_records.snapshot import FrameLineage
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.compose import version_title
from dfo_data_tools.description.words.vocabulary import Vocabulary, build_vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.materialise.frames.statistics import SeriesFigures
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)

# Members a republish may change: those that word a fact without stating one, and a step's
# reporter verdicts, `reporters_summed` and `reporters_combined`, which a read states from the
# warnings the version's manifest serves whatever the record stores
# (`description_record.served_record`), and the counts a run takes from its day's code index.
_WORDING_MEMBERS = (
    frozenset({"label", "at_mint", "reporters_summed", "reporters_combined"}) | NOTE_COUNTS
)

# A publish's label read has the description route's bound (`doors.description`).
_PUBLISH_LABEL_READ_SECONDS: Final = 10.0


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


@dataclass(frozen=True)
class PublishDescriber:
    """An `ops_` version's record, built from what this publish read of its frame (`facts`)
    and its posted steps.

    It describes and settles only a stored version with this publish's frame and lineage,
    which the door verifies apart. A version without a record gets one, unless `describes` is
    false because building it failed. A record with `steps: null` takes the posted steps
    once, with the caveats, label evidence and inputs a first publish with them records, the
    inputs replacing those the lineage listed, and with `continuations`, those the publish
    derived from the versions the steps retrieve, which replace the version row's and the
    record's observation-group facts counted under the earlier ones. A
    record with steps refuses posted steps whose facts differ. A publish without steps
    settles nothing. `built` is the posted lineage and the record built from it before the
    write, which a stored version with that lineage takes as it is; one with another
    lineage, as a stored version with composed variables does (the door posts none), gets a
    record built from that lineage.
    """

    steps: tuple[Step, ...] | None
    facts: PublishedFrameFacts
    input_content_versions: tuple[str, ...]
    computed_at: datetime.datetime
    labels: Mapping[str, str]
    describes: bool = True
    built: tuple[FrameLineage, DescriptionRecord] | None = None
    continuations: tuple[Mapping[str, object], ...] = ()

    def describe(
        self, version: VersionRecord, *, base: DescriptionRecord | None
    ) -> DescriptionRecord | None:
        if not self.describes or not self._holds_this_frame(version):
            return None
        if self.built is not None and self.built[0] == version.facts:
            record = self.built[1]
        else:
            record = publish_record_of(
                version, steps=self.steps, facts=self.facts, computed_at=self.computed_at
            )
        return with_labels(record, self.labels, read=self.computed_at.date())

    def settle(self, stored: DescriptionRecord, *, version: VersionRecord) -> LateFields | None:
        if self.steps is None or not self._holds_this_frame(version):
            return None
        if stored.steps is None:
            lineage = version.facts
            assert isinstance(lineage, FrameLineage)
            described = self.describe(
                replace(version, facts=replace(lineage, continuations=list(self.continuations))),
                base=None,
            )
            if described is None:
                return None
            return _late_steps(described, continuations=self.continuations)
        if step_facts(stored.steps) != step_facts(self.steps):
            raise DescriptionDiverges(
                f"id {stored.id!r} content_version {stored.content_version!r} holds step "
                "records whose inputs, operations, policies, parameters, units or counts differ "
                "from this publish call's steps",
                pointer="/steps",
            )
        return None

    def _holds_this_frame(self, version: VersionRecord) -> bool:
        lineage = version.facts
        return (
            isinstance(lineage, FrameLineage)
            and tuple(lineage.input_content_versions) == self.input_content_versions
            and version.frame_sha256 == self.facts.frame_sha256
        )


def publish_describer(
    version: VersionRecord,
    *,
    steps: Sequence[Step] | None,
    facts: PublishedFrameFacts,
    enrichment: EnrichmentLookup | None,
) -> PublishDescriber:
    """The describer of a publish of `version`, computed now from `facts`, what the publish
    read of its frame, with the labels its record names, read within
    `_PUBLISH_LABEL_READ_SECONDS`. `version` has this publish's lineage and frame hash.
    `enrichment` `None` reads no label. When building the record fails, the describer
    describes nothing and still settles a stored record. The describer has no frame, so a
    publish reads the labels with no ledger reservation."""
    assert version.frame_sha256 is not None
    lineage = version.facts
    assert isinstance(lineage, FrameLineage)
    computed_at = utc_now()
    posted = None if steps is None else tuple(steps)
    describer = PublishDescriber(
        steps=posted,
        facts=facts,
        input_content_versions=tuple(lineage.input_content_versions),
        computed_at=computed_at,
        labels={},
        continuations=tuple(lineage.continuations or ()),
    )
    if enrichment is None:
        return describer

    def labelled() -> PublishDescriber:
        record = publish_record_of(version, steps=posted, facts=facts, computed_at=computed_at)
        refs = named_refs(record)
        deadline = time.monotonic() + _PUBLISH_LABEL_READ_SECONDS
        labels = read_labels(enrichment, refs, deadline=deadline)
        return replace(describer, labels=labels, built=(lineage, record))

    built = _guarded(version, labelled)
    return built if built is not None else replace(describer, describes=False)


def _late_steps(
    record: DescriptionRecord, *, continuations: Sequence[Mapping[str, object]]
) -> LateFields:
    """The members a late `steps` fills from `record`, a publish's record with steps: the
    steps, the caveats and label evidence that derive from them, and the inputs they retrieve,
    which replace the lineage's inputs with unknown ids in the same write, as the observation-group facts
    counted under `continuations`, those the retrieved inputs include, replace the record's and
    `continuations` the version row's."""
    assert record.computed is not None, "a published record holds what it was computed from"
    return LateFields(
        values={
            "steps": _json(record.steps),
            "caveats": _json(record.caveats),
            "evidence.labels": _json(record.evidence.labels),
        },
        derived={
            "computed.inputs": _json(record.computed.inputs),
            "series": record.series.model_dump(mode="json"),
        },
        basis="publish",
        continuations=list(continuations),
    )


def _json(items: Sequence[BaseModel] | None) -> JsonValue:
    return None if items is None else [item.model_dump(mode="json") for item in items]


def _guarded[T](version: VersionRecord, build: Callable[[], T]) -> T | None:
    """`build()`, or `None` after logging its failure: a defect in a record's builder leaves
    the version without a record and never fails its write."""
    try:
        return build()
    except Exception:
        log_description_build_failure(version)
        return None


def step_facts(steps: Sequence[Step]) -> list[object]:
    """The facts `steps` state, without the labels that word them and the notes a run adds to
    explain itself (`NOTE_PARAMS`, `NOTE_COUNTS`), for comparing two lists."""
    return [
        _facts(
            step.model_copy(
                update={
                    "params": {
                        name: value
                        for name, value in step.params.items()
                        if name not in NOTE_PARAMS
                    }
                }
            )
            if isinstance(step.params, dict)
            else step
        )
        for step in steps
    ]


def _facts(value: object) -> object:
    if isinstance(value, BaseModel):
        return {
            name: _facts(member)
            for name in type(value).model_fields
            if name not in _WORDING_MEMBERS and (member := getattr(value, name)) is not MISSING
        }
    if isinstance(value, list):
        return [_facts(item) for item in value]
    if isinstance(value, dict):
        return {key: _facts(item) for key, item in value.items()}
    return value
