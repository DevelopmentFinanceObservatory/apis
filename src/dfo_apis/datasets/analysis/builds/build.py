"""Builds and publishes a version of a derived dataset from the versions of its inputs.

Faults that can refuse the build are found before anything is computed. Each read of input rows and
the evaluation run under a ledger reservation of their price, which for the tree lasts until the
files are written. File names are registered before anything is uploaded, so a withdrawn input
refuses first and a takedown can find them. A failed graph read in the check of what values count
twice ends the build for a retry unless the finding is certain without it, because a stored version
keeps its facts.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, cast

from dfo_descriptions.structure import StepsError
from dfo_frame_grammar import Frame, stream_frame_sha256
from pydantic import ValidationError

from dfo_analysis_engine.definition.lines import Lines, by_words, left_out_words, output_lines
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_analysis_engine.run.one_year import OneYearMembers
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.builds import reader_words
from dfo_apis.datasets.analysis.builds.absent_codes import (
    AbsentCodes,
)
from dfo_apis.datasets.analysis.builds.added_codes import codes_lacking
from dfo_apis.datasets.analysis.builds.base_years import places_unchecked
from dfo_apis.datasets.analysis.builds.calculation_facts import (
    CalculationSentence,
    calculation_sentence,
    one_year_entries,
    one_year_facts,
)
from dfo_apis.datasets.analysis.builds.currency_years import last_years_before
from dfo_apis.datasets.analysis.builds.derived_version import (
    IdentifiedVersion,
    NamedVersion,
    derived_facts,
    named_version,
    unworded,
)
from dfo_apis.datasets.analysis.builds.description import calculation_description
from dfo_apis.datasets.analysis.builds.findings import (
    Checked,
    Finding,
    TotalsLeftOut,
    Words,
    findings_of_run,
    worded,
)
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.analysis.builds.growth_starts import growth_starts
from dfo_apis.datasets.analysis.builds.input_cautions import (
    cautions_passed_on,
    certain_fault,
    follows_open,
)
from dfo_apis.datasets.analysis.builds.input_measures import (
    Measured,
    dataset_measure,
    measure_names,
    measured,
)
from dfo_apis.datasets.analysis.builds.inputs_again import compares_amounts, read_inputs_again
from dfo_apis.datasets.analysis.builds.passed_on import reads_others
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, compute_plan
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded, lines_left_out, resolution
from dfo_apis.datasets.analysis.builds.shared_series import (
    Asked,
    SeriesWords,
    certain_faults,
    faulty_input,
    named_refs,
    open_again,
    refused,
    series_faults,
    unlisted_series,
)
from dfo_apis.datasets.analysis.builds.step_kinds import (
    adds_years,
    checks_amounts,
    chooses_by_value,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.summed_roots import summed_whole
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    calculation_plan,
    refuse_added_wholes,
)
from dfo_apis.datasets.analysis.builds.variable_names import (
    CalculationWords,
    LabelsRead,
    labels_under,
)
from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads, with_sums
from dfo_apis.datasets.analysis.builds.version_frames import (
    without_columns,
)
from dfo_apis.datasets.analysis.builds.written_by import written_by
from dfo_apis.datasets.analysis.builds.years_read import ALL_YEARS, years_read
from dfo_apis.datasets.analysis.counted_twice import (
    series_facts,
)
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Computed,
    Permit,
)
from dfo_apis.datasets.analysis.runner.planning import described_steps
from dfo_apis.datasets.analysis.runner.requests import AnalysisBounds
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
)
from dfo_apis.datasets.frames.withheld import checked_rows
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.builds.build import (
    BuildServices,
    JobProgress,
    release_observation,
    release_read_time,
)
from dfo_apis.datasets.serving.builds.facts import (
    read_build_fields,
)
from dfo_apis.datasets.serving.builds.files import (
    CsvEnrichment,
    attempt_names,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.keeping import lost_files
from dfo_apis.datasets.serving.builds.price_basis import (
    stored_amounts,
)
from dfo_apis.datasets.serving.builds.publication import (
    BuiltVersion,
    Publication,
    began_reading_at,
    fenced_withdrawal,
    publish_version,
    refuse_withdrawn,
)
from dfo_apis.datasets.serving.builds.refused_reads import RefusedRead
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck, cautions_read
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.serving.reads.changed_sums import changes_a_sum
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.other_amounts import names_under
from dfo_apis.datasets.versions.manifests.member_names import names_to_read, with_known_names
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.datasets.versions.storage.withheld_inputs import refused_input, v2_base
from dfo_apis.stores.artifacts.named import ObjectNameTaken
from dfo_apis.stores.database import takedown_causes, v2_versions, withheld_rows, write_grants
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.stored_facts import (
    CALCULATION_RULES,
    BuildFacts,
    Caution,
    findings_of,
)
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    RecordedFile,
    VersionSource,
)
from dfo_apis.stores.database.version_id import derived_version_id
from dfo_apis.stores.database.withheld_rows import RowsChecked, WithheldRows
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.series_relations import SeriesDefinition
from dfo_data_tools.indexes.code_index.views.members import overlapping_reporters
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_digest
from dfo_data_tools.release.serving.service import Release

logger = logging.getLogger(__name__)


def derived_definition(stored: StoredDefinition | None) -> dict[str, Any] | None:
    if stored is None or stored.identity_version != "2":
        return None
    definition = json.loads(stored.identity_bytes)
    return definition if "steps" in definition else None


def named_row(
    versions: Mapping[str, InputVersion],
    *,
    read_at: datetime,
    stored_inputs: StoredInputs,
    deps: DefinitionDeps,
    services: BuildServices,
) -> tuple[WithheldRows | None, RowsChecked]:
    """A row an operator named under `versions`, for which a build that began reading at `read_at`
    is refused, with what was compared.
    """
    with services.store.transaction() as tx:
        named = withheld_rows.refusing(tx, read_at=read_at)
    bases = [
        v2_base(each)
        for version_id in sorted({version.version_id for version in versions.values()})
        for each in stored_inputs.under(version_id)
        if not each.inputs
    ]
    rows = refused_input(bases, named, reads=services.reads, index=deps.code_index)
    return rows, checked_rows(named, [base.variables for base in bases])


def build_derived(
    *,
    job: Job,
    definition: Mapping[str, Any],
    versions: Mapping[str, InputVersion],
    recorded: Recorded,
    stored_inputs: StoredInputs,
    deps: DefinitionDeps,
    services: BuildServices,
    progress: JobProgress | None = None,
    stored_fault: AnalysisRefused | None = None,
) -> Publication:
    """Build and publish the version of `job.dataset` over the input `versions`.

    With `stored_fault`, it gives the recorded version again, with a warning.

    Raises:
        AnalysisRefused: `stored_fault`, where the build gives another version.
        DefinitionNotBuildable: A summed root sums nothing.
        GraphReadError: The graph failed a check or the labels.
        InputUnreadable: An input version cannot be read.
        SharedAmountsRefused: A step surely counts amounts twice in a version not already stored.
    """
    release = current_release()
    read_at = began_reading_at(services.store, job)
    stored_inputs.read(version.version_id for version in versions.values())
    lines = stored_inputs.lines(versions)
    if stored_fault is None:
        refuse_added_wholes(definition, lines=lines)
    rows, checked = named_row(
        versions, read_at=read_at, stored_inputs=stored_inputs, deps=deps, services=services
    )
    if rows is not None:
        if progress is not None:
            progress.stop()
        return refuse_withdrawn(
            services.store,
            job=job,
            dataset_id=job.dataset,
            version_id=None,
            observation=release_observation(release, read_at=read_at),
            sources=(),
            inputs=[version.version_id for version in versions.values()],
            read=RefusedRead(
                version_id=None,
                uncut=(),
                knows_source=True,
                rows=rows,
                activation=release.activation,
                read_at=read_at,
                # A rebuild reads the versions that its own version recorded.
                followed={
                    version.dataset_id: version.version_id
                    for name, version in versions.items()
                    if job.mode == "latest" and isinstance(definition["inputs"][name], str)
                },
            ),
        )
    source = StoredVersions(
        stored_inputs=stored_inputs,
        reads=services.reads,
        enrichment=deps.enrichment,
        groupby_index=deps.code_index,
        deadline=deps.deadline,
        recorded_years=recorded.years_reported,
        recorded_left_out=recorded.left_out,
        serving=ServingRelease.of(release),
        coverage=deps.coverage.current,
        checks_codes=checks_amounts(definition["steps"]),
        units_as_stated=stored_fault is not None,
    ).reading(definition, lines=lines, period=recorded.period)
    permit, ledger = derived_permit(deps), deps.materialise_ledger
    with phase("read_inputs"):
        read_inputs_again(source, definition, versions, permit=permit, ledger=ledger)
    growth_from = growth_starts(
        definition,
        recorded=recorded.growth_from,
        versions=versions,
        lines=lines,
        source=source,
        permit=permit,
        ledger=ledger,
    )
    build = DerivedBuild(
        job=job,
        definition=definition,
        versions=versions,
        recorded=recorded,
        stored_fault=stored_fault,
        lines=lines,
        growth_from=growth_from,
        source=source,
        deps=deps,
        services=services,
        progress=progress,
        release=release,
        read_at=read_at,
        rows_checked=checked,
    )
    plan = calculation_plan(
        definition,
        versions=versions,
        lines=lines,
        growth_from=growth_from,
        period=recorded.period,
        counts_pairs=True,
    )
    # Read before the run, whose permit holds memory other builds wait for.
    with phase("labels"):
        before = build.read_before()
    built = evaluate_derived(
        plan,
        source=source,
        deps=deps,
        measured_inputs=build.measured,
        unlisted=(before.unlisted or {}) if before.compares else None,
        permit=permit,
        ledger=ledger,
        then=lambda computed: build.version(computed, before),
    )
    return build.published(built)


def evaluate_derived[T](
    plan: CalculationPlan,
    *,
    source: StoredVersions,
    deps: DefinitionDeps,
    measured_inputs: Mapping[str, Measured],
    unlisted: Mapping[str, SeriesDefinition] | None,
    permit: Permit,
    ledger: ByteLedger | None,
    then: Callable[[Computed[FrameFacts]], T],
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
) -> T:
    memberships = replace(source.memberships, states_result=True)
    if unlisted is not None:
        memberships = replace(memberships, series=series_facts(deps.code_index, unlisted=unlisted))
    with source.explains(measured_inputs):
        return compute_plan(
            plan,
            source=source,
            permit=permit,
            ledger=ledger,
            bounds=bounds,
            memberships=memberships,
            overlapping=overlapping_reporters(deps.code_index),
            beside=source.held_bytes,
            then=then,
        )


def derived_rows(
    evaluation: Evaluation[FrameFacts],
    *,
    dataset_id: str,
    source: StoredVersions,
    versions: Mapping[str, InputVersion],
    recorded: Recorded,
    growth_from: Mapping[str, str],
    columns: Collection[str],
) -> tuple[Frame, str, dict[str, Any] | None, str]:
    supplied = source.run.temporary_fields
    frame = without_columns(
        evaluation.frame,
        [name for name in evaluation.frame.columns if supplied.get(name) and name not in columns],
    )
    resolved = resolution(
        evaluation.resolved_periods,
        recorded=recorded,
        growth_from=growth_from,
        left_out=lines_left_out(evaluation, versions),
    )
    rows_sha256 = stream_frame_sha256(iter((frame,)))
    inputs = {name: each.version_id for name, each in versions.items()}
    version_id = derived_version_id(
        dataset_id=dataset_id,
        rows_sha256=rows_sha256,
        inputs=inputs,
        resolved_periods=resolved,
        party_totals_left_out=any(
            source.unstated_parties(source.version(each)) for each in sorted(set(inputs.values()))
        ),
        left_out=[each.document for each in source.left_out],
    )
    return frame, rows_sha256, resolved, version_id


def _leaves_out_places(definition: Mapping[str, Any]) -> bool:
    """Whether a sum of `definition` adds places up without some, which the others can include."""
    return any(
        "place" in left_out_words(step) and "place" not in by_words(step)
        for step in definition["steps"]
    )


@dataclass(frozen=True)
class _Withdrawn:
    """A build whose `cv_` or an input is withdrawn: it uploads nothing more."""

    version_id: str
    sources: tuple[VersionSource, ...]


@dataclass(frozen=True, kw_only=True)
class _ReadBefore:
    """`descriptions` is `None` where they cannot be read, and `unlisted` where that read failed."""

    labels: LabelsRead
    descriptions: Mapping[str, StoredDescription] | None
    compares: bool
    unlisted: Mapping[str, SeriesDefinition] | None


@dataclass(frozen=True, kw_only=True)
class DerivedBuild:
    job: Job
    definition: Mapping[str, Any]
    versions: Mapping[str, InputVersion]
    recorded: Recorded
    stored_fault: AnalysisRefused | None
    lines: Mapping[str, Lines]
    growth_from: Mapping[str, str]
    source: StoredVersions
    deps: DefinitionDeps
    services: BuildServices
    progress: JobProgress | None
    release: Release
    read_at: datetime
    rows_checked: RowsChecked

    @property
    def stored_inputs(self) -> StoredInputs:
        return self.source.stored_inputs

    @functools.cached_property
    def inputs(self) -> dict[str, str]:
        return {name: version.version_id for name, version in sorted(self.versions.items())}

    @functools.cached_property
    def input_ids(self) -> list[str]:
        return sorted(set(self.inputs.values()))

    @functools.cached_property
    def measured(self) -> dict[str, Measured]:
        return {
            name: measured(version, inputs=self.stored_inputs, index=self.deps.code_index)
            for name, version in self.versions.items()
        }

    @functools.cached_property
    def held(self) -> dict[str, frozenset[str]]:
        return {
            name: self.stored_inputs.variables_under(version.version_id)
            for name, version in self.versions.items()
        }

    @functools.cached_property
    def takedown(self) -> takedown_causes.Build:
        return takedown_causes.Build(read_at=self.read_at, knows_source=True)

    def has_step(self, such: Callable[[Mapping[str, Any]], bool]) -> bool:
        """Also looks in the calculations the definition is made from."""
        return any(map(such, self.definition["steps"])) or any(
            self.stored_inputs.has_step(version_id, such) for version_id in self.input_ids
        )

    def read_before(self) -> _ReadBefore:
        deps, dataset_id = self.deps, self.job.dataset
        labels = labels_under(
            v2_versions.Naming("", dataset_id, self.inputs),
            lineage=self.stored_inputs.lineage,
            enrichment=deps.enrichment,
            deadline=deps.deadline,
        )
        descriptions = _input_descriptions(
            self.input_ids, dataset_id=dataset_id, deps=deps, store=self.services.store
        )
        unlisted: Mapping[str, SeriesDefinition] | None = {}
        compares = compares_amounts(self.definition, self.versions, inputs=self.stored_inputs)
        if compares:
            unlisted = unlisted_series(
                frozenset().union(*self.held.values()),
                index=deps.code_index,
                graph=deps.graph,
                deadline=deps.deadline,
            )
        return _ReadBefore(
            labels=labels, descriptions=descriptions, compares=compares, unlisted=unlisted
        )

    def version(
        self, computed: Computed[FrameFacts], before: _ReadBefore
    ) -> BuiltVersion | _Withdrawn:
        evaluation = computed.evaluation
        absent = codes_lacking(self.source, computed, chooses=self.has_step(chooses_by_value))
        if self.recorded.version_id is None:
            # Nothing the run resolves can make the version one that is stored.
            self._refuse_certain_faults(evaluation)
        self._raise_unread(evaluation)
        made = self._identified(evaluation)
        if isinstance(made, _Withdrawn):
            return made
        root_years = self._root_years(computed)
        years = self._years_read(computed, held=root_years)
        checked = self._checked(evaluation, made, absent=absent, years=years, root_years=root_years)
        one_year = self._one_year(evaluation)
        found = findings_of_run(
            evaluation,
            checked,
            definition=self.definition,
            lines=self.lines,
            parties=self.deps.code_index.parties,
            one_year=one_year or (),
        )
        named = named_version(
            made,
            divided=evaluation.divided,
            named=[
                *self._series_refs(evaluation),
                *names_to_read(ref for each in found for ref in each.refs),
            ],
            attributes=frozenset().union(*self.source.asked.attributes.values()),
            lineage=self.stored_inputs.lineage,
            labels=before.labels,
            deps=self.deps,
        )
        with phase("write_files"):
            files = self._files(made, named)
        if files is None:
            return _Withdrawn(version_id=made.version_id, sources=made.sources)
        words, stated = self._cautions(made, named, found=found, years=years)
        settled = (
            not open_again(evaluation, asked=checked.asked, all_defined=before.unlisted is not None)
            and not checked.unchecked_inputs
            and not follows_open(self.definition, self.versions, inputs=self.stored_inputs)
        )
        facts = self._facts(
            made,
            named,
            files=files,
            stated=stated,
            one_year=None if one_year is None else one_year_facts(one_year, versions=self.versions),
            left_out=[
                words.node(party)
                for party in sorted({party for each in checked.cuts for party in each.cut.parties})
            ],
            settled=settled,
        )
        return BuiltVersion(
            dataset_id=self.job.dataset,
            version_id=made.version_id,
            read_at=self.read_at,
            release=self.release.release_id,
            release_read_at=release_read_time(self.release),
            activation=self.release.activation,
            files=files,
            facts=facts,
            sources=made.sources,
            window_end=None,
            resolved_periods=made.resolved,
            inputs=self.inputs,
            rows_checked=self.rows_checked,
            inputs_built_at={each: self.source.version(each).built_at for each in self.input_ids},
            manifest=None,
            description=self._description(
                computed, made, words=named.words, read=before.descriptions
            ),
        )

    def published(self, built: BuiltVersion | _Withdrawn) -> Publication:
        store = self.services.store
        if self.progress is not None:
            self.progress.stop()
        if isinstance(built, _Withdrawn):
            return refuse_withdrawn(
                store,
                job=self.job,
                dataset_id=self.job.dataset,
                version_id=built.version_id,
                observation=release_observation(self.release, read_at=self.read_at),
                sources=built.sources,
                inputs=self.input_ids,
            )
        release = self.release
        served = release.service.snapshot() if release.service is not None else release
        with phase("publish"):
            return publish_version(
                store,
                job=self.job,
                built=built,
                serving=ServingRelease.of(served),
                copies=self.services.copies,
                lost=lost_files(store, self.services.reads, built.version_id),
            )

    def _refuse_faulty_inputs(self) -> None:
        """Refuse an input certain to count amounts twice, which only a version stored before builds
        refused such steps can do. A first version is refused for a wrong unit too.
        """
        with self.services.store.transaction() as tx:
            first = not v2_versions.has_version(tx, self.job.dataset)
        for name, version in sorted(self.versions.items()):
            under = self.stored_inputs.under(version.version_id)
            if (found := certain_fault(under, wrong_units=first)) is not None:
                definition_of = self.stored_inputs.definition
                raise faulty_input(
                    found,
                    input_name=name,
                    measure=dataset_measure(
                        found.dataset_id, definition_of=definition_of, index=self.deps.code_index
                    ),
                    calculated=bool(definition_of(found.dataset_id).get("steps")),
                )

    def _refuse_certain_faults(self, evaluation: Evaluation[FrameFacts]) -> None:
        self._refuse_faulty_inputs()
        if not (faults := certain_faults(evaluation)):
            return
        fields = read_build_fields(
            self.deps.enrichment, self._series_refs(evaluation), deadline=self.deps.deadline
        )
        sides = Sides(self.definition["steps"], measure_names(self.measured, fields=fields))
        raise refused(faults, evaluation=evaluation, words=self._series_words(sides, fields))

    def _one_year(
        self, evaluation: Evaluation[FrameFacts]
    ) -> list[tuple[str, OneYearMembers]] | None:
        """`None` where the rows of a sum that a change reads are not known."""
        if any(sums is None for sums in self.source.shared.sums.values()):
            return None
        return one_year_entries(evaluation, self.definition, versions=self.versions)

    def _changes_a_sum(self) -> bool:
        found = changes_a_sum(
            self.definition["steps"],
            {name: each.version_id for name, each in self.versions.items()},
            version=self.stored_inputs.version,
            steps_of=self.stored_inputs.steps_of,
        )
        return found is not False

    def _raise_unread(self, evaluation: Evaluation[FrameFacts]) -> None:
        """End the build for a retry where a graph read of the double-count check failed, unless
        what it found is certain without it.
        """
        found = evaluation.counted_twice.found
        unread = self.source.overlap_reads.unread
        if unread is not None and (
            found is None or found.doubt or _leaves_out_places(self.definition)
        ):
            raise unread

    def _series_refs(self, evaluation: Evaluation[FrameFacts]) -> list[str]:
        refs = {
            variable
            for ref in named_refs(series_faults(evaluation))
            for variable in self.source.run.summed_variables.get(bare_dcid(ref), (ref,))
        }
        refs.update(found.variable for found in self.measured.values() if found.variable)
        return sorted(map(bare_dcid, refs))

    def _series_words(self, sides: Sides, fields: Mapping[str, Mapping[str, str]]) -> SeriesWords:
        return SeriesWords(
            definition=self.definition,
            sides=sides,
            held=self.held,
            stands_for=self.source.run.summed_variables,
            names={ref: label for ref, read in fields.items() if (label := read.get("label"))},
            codes=self.deps.code_index,
        )

    def _identified(self, evaluation: Evaluation[FrameFacts]) -> IdentifiedVersion | _Withdrawn:
        """Register the names of the version's files.

        Raises:
            AnalysisRefused: The version is not the recorded one and has a certain fault, or the stored
                one was to be given again.
        """
        frame, rows_sha256, resolved, version_id = derived_rows(
            evaluation,
            dataset_id=self.job.dataset,
            source=self.source,
            versions=self.versions,
            recorded=self.recorded,
            growth_from=self.growth_from,
            columns=output_lines(self.definition, self.lines).names,
        )
        if version_id != self.recorded.version_id:
            if self.stored_fault is not None:
                raise self.stored_fault
            if self.recorded.version_id is not None:
                self._refuse_certain_faults(evaluation)
        with self.services.store.transaction() as tx:
            grant = write_grants.register(
                tx,
                version_id,
                "working",
                attempt_names(
                    version_id=version_id, job_id=self.job.id, attempt=self.job.attempt_count
                ),
                inputs=self.input_ids,
                build=self.takedown,
            )
            sources = v2_versions.sources_of_versions(tx, list(self.inputs.values()))
        if isinstance(grant, v2_versions.Withdrawal):
            return _Withdrawn(version_id=version_id, sources=sources)
        return IdentifiedVersion(
            naming=v2_versions.Naming(
                version_id,
                self.job.dataset,
                self.inputs,
                written_by=written_by(self.definition["steps"], evaluation.tree),
            ),
            frame=frame,
            rows_sha256=rows_sha256,
            resolved=resolved,
            known=evaluation.known,
            grant=grant,
            sources=sources,
            continuing=self.stored_inputs.continuations(self.inputs.values()),
        )

    def _root_years(self, computed: Computed[FrameFacts]) -> dict[int, frozenset[int]]:
        """A root whose version records no years, or whose rows do not each name one, has no entry."""
        held = {}
        for index, root in enumerate(computed.roots):
            version_id = root.dataset.content_version
            span = v2_versions.covered_years(self.source.version(version_id).facts.get("coverage"))
            if span is not None and not self._mixes_years(version_id):
                held[index] = frozenset(range(span[0], span[1] + 1))
        return held

    def _years_read(
        self, computed: Computed[FrameFacts], *, held: Mapping[int, frozenset[int]]
    ) -> dict[str, frozenset[int]]:
        """Every year of a version whose rows do not tell the years they come from."""
        years = {
            each: ALL_YEARS if self._mixes_years(each) else frozenset[int]()
            for each in self.input_ids
        }
        for root, read in years_read(computed.evaluation.tree, held=held)[1].items():
            years[computed.roots[root].dataset.content_version] |= read
        return years

    def _mixes_years(self, version_id: str) -> bool:
        return self.stored_inputs.has_step(
            version_id,
            lambda step: (
                step["op"] == "growth"
                or adds_years(step)
                or (step["op"] == "rank" and not step.get("per_period"))
            ),
        )

    def _checked(
        self,
        evaluation: Evaluation[FrameFacts],
        made: IdentifiedVersion,
        *,
        absent: AbsentCodes,
        years: Mapping[str, frozenset[int]],
        root_years: Mapping[int, frozenset[int]],
    ) -> Checked:
        run, version = self.source.run, self.source.version
        known = made.known
        return Checked(
            asked=Asked(years=self.has_step(adds_years), share="share" in known.prices.not_amounts),
            held=self.held,
            stored_fault=None if self.stored_fault is None else self.stored_fault.code.value,
            unchecked_at=places_unchecked(
                evaluation,
                inputs=map(version, self.input_ids),
                each_place_alone=not self.has_step(reads_others),
            ),
            before_the_euro=last_years_before(
                evaluation,
                inputs=[(version(each), years[each]) for each in self.input_ids],
                held=root_years,
            ),
            cuts=[
                TotalsLeftOut(name, run.cuts[version_id])
                for name, version_id in self.inputs.items()
                if version_id in run.cuts
            ],
            resolved=made.resolved,
            absent=absent,
            measures=self.stored_inputs.measures_mixed(evaluation, self.versions),
            reporters_added=bool(run.adds_reporters),
            unchecked_inputs=tuple(
                name for name, version in self.versions.items() if version.unchecked
            ),
            basis_of=known.stored_prices.named_basis(),
        )

    def _cautions(
        self,
        made: IdentifiedVersion,
        named: NamedVersion,
        *,
        found: Sequence[Finding],
        years: Mapping[str, frozenset[int]],
    ) -> tuple[Words, list[Caution]]:
        periods = cast("list[str]", made.frame.table.column("time_period").unique().to_pylist())
        sides = Sides(
            self.definition["steps"],
            measure_names(self.measured, fields=named.fields),
            period=reader_words.period_word(periods),
        )
        fields = with_known_names(
            named.fields,
            [ref for each in found for ref in each.refs],
            index=self.deps.code_index,
        )
        words = Words(fields=fields, series=self._series_words(sides, named.fields))
        own = worded(found, words)
        passed = cautions_passed_on(
            self.source,
            self.definition,
            versions=self.versions,
            lines=self.lines,
            own=own,
            sides=sides,
            years=years,
        )
        return words, [*own, *passed]

    def _files(
        self, made: IdentifiedVersion, named: NamedVersion
    ) -> Mapping[FileFormat, RecordedFile] | None:
        """`None` where a takedown took their names."""
        services = self.services
        try:
            return write_version_files(
                made.chunks,
                version_id=made.version_id,
                job_id=self.job.id,
                attempt=self.job.attempt_count,
                objects=services.objects,
                grant=made.grant,
                enrichment=CsvEnrichment(
                    fields=named.row_fields,
                    code_index=self.deps.code_index,
                    units=named.units,
                    amounts=None if named.share is None else named.share.values,
                ),
                progress=self.progress,
            )
        except ObjectNameTaken:
            withdrawn = fenced_withdrawal(
                services.store, made.version_id, inputs=self.input_ids, build=self.takedown
            )
            if withdrawn is None:
                raise
            return None

    def _facts(
        self,
        made: IdentifiedVersion,
        named: NamedVersion,
        *,
        files: Mapping[FileFormat, RecordedFile],
        stated: Sequence[Caution],
        left_out: Sequence[Mapping[str, object]],
        one_year: Sequence[Mapping[str, object]] | None,
        settled: bool,
    ) -> dict[str, object]:
        """`settled` says no check of the version is left open."""
        source = self.source
        under, definitions = self.stored_inputs.lineage(made.naming, also=())
        bases = [source.version(each) for each, row in under.items() if not row.inputs]

        def sentence(
            coverage: Mapping[str, object], unit: Mapping[str, object] | None
        ) -> CalculationSentence | None:
            if named.words is not None:
                with unworded(made.version_id):
                    return calculation_sentence(
                        named.words,
                        bases=bases,
                        definition=self.definition,
                        definitions=definitions,
                        inputs={
                            name: source.version(version.version_id)
                            for name, version in self.versions.items()
                        },
                        lines=self.lines,
                        findings=[each.finding for each in stated],
                        coverage=coverage,
                        unit=unit,
                    )
            return None

        with self.services.store.transaction() as tx:
            stored = v2_versions.get_version(tx, made.version_id)
        declared = names_under(
            map(source.version, self.input_ids), lambda ids: map(source.version, ids)
        )
        return derived_facts(
            made.chunks,
            rows_sha256=made.rows_sha256,
            fields=named.row_fields,
            files=files,
            release=self.release.release_id,
            continuing=made.continuing,
            units=named.units,
            warnings=[each.warning for each in stated],
            party_totals_left_out=left_out,
            one_year_members=one_year,
            changes_a_sum=self._changes_a_sum(),
            share=named.share,
            sentence=sentence,
            bases=bases,
            build=BuildFacts(
                rules=CALCULATION_RULES,
                declared=declared_digest(declared),
                check=AmountsCheck.after(stored, settled=settled).stated,
                amounts=stored_amounts(made.known.stored_prices),
                units=tuple(named.units.stored.values()),
                variables=named.variables,
                names=named.names,
                years_reported=source.years_reported,
                left_out=source.left_out,
                findings=findings_of(stated),
                input_cautions=cautions_read(map(source.version, self.input_ids)),
            ),
        )

    def _description(
        self,
        computed: Computed[FrameFacts],
        made: IdentifiedVersion,
        *,
        words: CalculationWords | None,
        read: Mapping[str, StoredDescription] | None,
    ) -> StoredDescription | None:
        """`None` where the inputs' descriptions are not known, or it goes past what a description
        may contain, which is logged and does not stop the build.
        """
        if read is None:
            return None
        run = self.source.run
        roots = with_sums(
            computed.roots,
            summed=summed_whole(self.stored_inputs, run=run, shared=self.source.shared),
            reporters=run.adds_reporters,
        )
        try:
            return calculation_description(
                dataset_id=self.job.dataset,
                version_id=made.version_id,
                computed=self.read_at.date(),
                frame=made.frame,
                continuing=made.continuing,
                steps=described_steps(computed.evaluation, roots),
                inputs={each: self.source.version(each).dataset_id for each in self.input_ids},
                read=read,
                titles={} if words is None else words.titles,
                labels={} if words is None else words.labels,
            )
        except (StepsError, ValidationError):
            logger.exception("the version %s is stored without a description", made.version_id)
            return None


def _input_descriptions(
    version_ids: Sequence[str], *, dataset_id: str, deps: DefinitionDeps, store: DatasetStore
) -> Mapping[str, StoredDescription] | None:
    """`None` where one goes past what a description may contain, which is logged."""
    reads = DescriptionReads(
        datasets=store,
        code_index=deps.code_index,
        enrichment=deps.enrichment,
        deadline=deps.deadline,
    )
    try:
        return reads.read(version_ids)
    except (StepsError, ValidationError):
        logger.exception("a version of %s is stored without a description", dataset_id)
        return None


def derived_permit(deps: DefinitionDeps) -> Permit:
    def permit(price: Price) -> AbstractContextManager[object]:
        return bounded_materialise_slot(
            deps.materialise_ledger,
            charge=price,
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        )

    return permit


__all__ = [
    "DerivedBuild",
    "build_derived",
    "derived_definition",
    "derived_permit",
]
