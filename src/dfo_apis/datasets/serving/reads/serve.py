"""Materialises a stored definition's requests and reads what a build records beside the frame.

`materialise_definition` runs one request or the resolved members of a described spec into one
result and stores nothing. A plain identity runs under its pinned provenances
(`materialise_scoped`) and a composite one runs once per component (`materialise_components`).
The caller runs it inside a ledger reservation, whose charge prices the rows its SDMX and graph
reads produce, the empty-probe refusal checks included. Group members materialise across
`member_concurrency` workers, and the materialise timing covers the full fan-out.

The rest reads the graph and holds no frame: `labelled_profile` the output profile's labels,
recording why when the read fails, and `origin_findings` and `component_findings` the origin
warnings and the places they name. `ServeDeps.deadline` bounds every SDMX and graph read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from functools import partial
from typing import cast

from dfo_apis.datasets.identities.adapter import (
    composite_components,
    identity_requested_window,
    pinned_provenance_scope,
)
from dfo_apis.datasets.models.manifest import (
    WarningModel,
)
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.reads.persisted_responses import (
    PROFILE_LABELS_INCOMPLETE_MARKER,
    ServeDeps,
    logger,
)
from dfo_apis.datasets.versions.manifests.origin import (
    OriginGap,
    official_donors_warnings,
    refuse_unserved_empty_probe,
    refuse_unserved_selection,
    un_unavailable_gaps,
    un_unavailable_warnings,
    withheld_finding,
)
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import (
    UnBlockedPlaces,
    recording_un_blocked_places,
)
from dfo_data_tools.indexes.code_index.model.composites import (
    ComponentIdentity,
    composite_digest,
    composite_ref,
    population_check,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.code_index.views.members import absent_reads_zero_in
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.facets.candidates import (
    CollectionFacetProbe,
)
from dfo_data_tools.materialise.output.profile import (
    MeasuredProfile,
    OutputProfile,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import (
    EnrichmentLookup,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.composite import (
    ComponentResult,
    ComponentYears,
    compose_components,
    read_table_years,
    rows_in_years,
    stacked_years,
)
from dfo_data_tools.materialise.run.pipeline import (
    materialise_group,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    MaterialisationResult,
)
from dfo_data_tools.materialise.vocabulary.ceiling import check_ceiling
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    DestinationUnclassifiedError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.progress import (
    RowProgress,
)
from dfo_data_tools.materialise.vocabulary.window import Coverage


def prepared_now() -> datetime:
    """The `prepared_at` a version gets at its first mint: now in UTC, to the second."""
    return utc_now().replace(microsecond=0)


class LabelsIncomplete(StrEnum):
    """Why the graph read of an output profile's labels failed (`labelled_profile`), as a
    version records it (`ManifestFacts.labels_incomplete`)."""

    deadline = "deadline"
    """The read ran past the call's deadline (`GraphDeadlineExceededError`)."""
    graph_error = "graph_error"
    """The graph failed the read (`GraphReadError`), or its response passed the client's byte
    cap (`GraphCapExceededError`)."""


def labelled_profile(
    profile: MeasuredProfile,
    *,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    subject_id: str,
    content_version: str,
    resolved_stat_vars: Iterable[str] | None = None,
) -> tuple[OutputProfile, LabelsIncomplete | None]:
    """`profile` with its graph fields read through `enrichment` within `deadline`
    (`MeasuredProfile.labelled`), stating whether its frame's statistical variables are all among
    `resolved_stat_vars`, the trace's, when they are given, and `None`. A read the graph
    client fails, by
    `GraphReadError` or `GraphCapExceededError`, gives the profile with every
    ref missing each graph field (`MeasuredProfile.unlabelled`) and why it failed, logged as
    `PROFILE_LABELS_INCOMPLETE_MARKER`, so a call whose frame and statistics are stored still
    records the version and answers. The version records the reason with the profile, and a
    later write of it whose read succeeds replaces the profile
    (`version_store._refresh_labelled_profile`)."""
    try:
        return (
            profile.labelled(enrichment, deadline=deadline, resolved_stat_vars=resolved_stat_vars),
            None,
        )
    except (GraphReadError, GraphCapExceededError) as exc:
        reason = (
            LabelsIncomplete.deadline
            if isinstance(exc, GraphDeadlineExceededError)
            else LabelsIncomplete.graph_error
        )
        logger.warning(
            "%s spec_id=%s content_version=%s reason=%s",
            PROFILE_LABELS_INCOMPLETE_MARKER,
            subject_id,
            content_version,
            reason,
            exc_info=True,
        )
        return profile.unlabelled(resolved_stat_vars=resolved_stat_vars), reason


@dataclass(frozen=True)
class OriginFindings:
    """The origin warnings a materialisation's reads found (`dfo_apis.datasets.versions.manifests.origin`) and the
    places they name, which the trace records."""

    warnings: tuple[WarningModel, ...]
    gaps: tuple[OriginGap, ...]


@dataclass(frozen=True)
class _ComponentRun:
    """What `origin_findings` reads of one composite component's materialisation. The run's frame
    is not kept."""

    identity: Mapping[str, object]
    requests: Sequence[MaterialisationRequest]
    probe_empty: bool
    coverage: Coverage
    default_scope: tuple[str, ...]
    un_blocked: UnBlockedPlaces


def materialise_scoped(
    requests: Sequence[MaterialisationRequest],
    *,
    ceiling: int,
    precomputed_probe: CollectionFacetProbe | None,
    sdmx: SdmxClient,
    graph: GraphReader,
    materialiser_build: str,
    capability_version: str,
    member_concurrency: int,
    rate_cache: RateTableCache,
    coverage_index: CoverageIndex | None,
    deadline: float | None,
    progress: RowProgress | None,
    code_index: CodeIndex,
) -> tuple[MaterialisationResult, UnBlockedPlaces]:
    """`materialise_group` over `requests` under the read scope in context, and the UN reads
    it recorded as unserved. A member's `default_facet_undefined` refusal and an empty probe
    become the UN or registry refusal where those explain them
    (`origin.refuse_unserved_selection`, `origin.refuse_unserved_empty_probe`)."""
    with recording_un_blocked_places() as un_blocked:
        try:
            with phase("materialise"):
                result = materialise_group(
                    requests,
                    sdmx=sdmx,
                    graph=graph,
                    ceiling=ceiling,
                    materialiser_build=materialiser_build,
                    capability_version=capability_version,
                    parties=code_index.parties,
                    member_concurrency=member_concurrency,
                    rate_cache=rate_cache,
                    coverage=coverage_index,
                    precomputed_probe=precomputed_probe,
                    deadline=deadline,
                    progress=progress,
                    absent_reads_zero=partial(
                        absent_reads_zero_in,
                        code_index,
                        held_years=None
                        if coverage_index is None
                        else coverage_index.provenance_years,
                    ),
                )
        except DefaultFacetUndefinedError as exc:
            if exc.request is not None:
                refuse_unserved_selection(
                    un_blocked, exc.request, graph, availability=sdmx, deadline=deadline
                )
            raise
        if result.probe_empty:
            refuse_unserved_empty_probe(
                un_blocked, requests, graph, availability=sdmx, deadline=deadline
            )
    return result, un_blocked


def origin_findings(
    requests: Sequence[MaterialisationRequest],
    *,
    probe_empty: bool,
    coverage: Coverage,
    default_scope: Sequence[str],
    un_blocked: UnBlockedPlaces,
    graph: GraphReader,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
    code_index: CodeIndex,
) -> OriginFindings:
    """The withheld and UN-unavailable findings of a materialisation's reads, from its
    `probe_empty`, `coverage` and `default_scope`, made under the read scope in context, and
    the private providers a request's provider side leaves out of an official-finance measure, open,
    totalled or named (`origin.official_donors_warnings`). An empty probe's withheld re-read was made by
    `refuse_unserved_empty_probe`."""
    withheld = (
        None
        if probe_empty
        else withheld_finding(
            graph,
            [(request, coverage) for request in requests],
            default_scope=default_scope,
            deadline=deadline,
        )
    )
    return OriginFindings(
        warnings=(() if withheld is None else (withheld[1],))
        + un_unavailable_warnings(un_blocked)
        + official_donors_warnings(requests, coverage_index=coverage_index, code_index=code_index),
        gaps=(() if withheld is None else (withheld[2],)) + un_unavailable_gaps(un_blocked),
    )


def materialise_components(
    requests: Sequence[MaterialisationRequest],
    *,
    components: Sequence[ComponentIdentity],
    ceiling: int,
    materialise: Callable[..., tuple[MaterialisationResult, UnBlockedPlaces]],
    stored: StoredDefinition,
    code_index: CodeIndex,
    graph: GraphReader,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
) -> tuple[MaterialisationResult, tuple[_ComponentRun, ...]]:
    """A composite's result and its component runs: each component's requests materialised
    under the component identity's pinned provenances (`adapter.pinned_provenance_scope`), in
    declaration order, sharing `ceiling`, then composed into one frame
    (`dfo_data_tools.materialise.run.composite.compose_components`), whose rows, zero rows included, must fit
    `ceiling` (`dfo_data_tools.materialise.vocabulary.ceiling.check_ceiling`). Each run gets the rows the runs before
    it may keep: a stacked composite keeps rows only in years every component's table covers
    in `coverage_index` (`dfo_data_tools.materialise.run.composite.read_table_years`), each read before any run
    under its pinned provenances, as its rows are, so a run is charged its rows in those
    years. The composite's years are then settled from the rows the runs read
    (`dfo_data_tools.materialise.run.composite.stacked_years`), and the composed frame's rows checked against
    `ceiling`. A run leaves out the rows of a year its conversion lacks an exchange rate for
    (`MaterialisationRequest.leave_out_missing_rates`), and composing refuses where the
    composite serves that year. Composing reads no graph: its output profile is measured, and
    `labelled_profile` reads its labels. `component_findings` reads the runs' origin findings. A component no request names, a spliced one whose periods the window does not reach, is
    left out. Raises `MaterialisationUsageError` without `coverage_index`, which a composite's
    years are read from, and `DestinationUnclassifiedError` before any read when a component
    reads a population `coverage_index` has a destination outside of, or cannot list the
    recipients of (`dfo_data_tools.indexes.code_index.model.composites.population_check`)."""
    if coverage_index is None:
        raise MaterialisationUsageError(
            "a composite reads its components' years from the coverage snapshot"
        )
    ref = cast(str, composite_ref(stored.identity))
    unavailable = population_check(code_index, coverage_index).refusal(ref)
    if unavailable is not None:
        raise DestinationUnclassifiedError(
            destinations=unavailable.destinations,
            dataset=unavailable.dataset,
            variables=unavailable.unlisted,
        )
    composite = cast("CompositeDeclaration", code_index.composite(ref))
    covered = (
        {
            component.role: read_table_years(code_index, coverage_index, component)
            for component in components
        }
        if composite.kind == "stacked"
        else {}
    )
    kept = (
        stacked_years(ComponentYears(table=years, held=None) for years in covered.values())
        if covered
        else None
    )
    results: list[ComponentResult] = []
    runs: list[_ComponentRun] = []
    remaining = ceiling
    seconds = 0.0
    for component in components:
        part = [
            replace(request, leave_out_missing_rates=True)
            for request in requests
            if request.component == component.role
        ]
        if not part:
            continue
        with pinned_provenance_scope(component.identity, code_index=code_index):
            result, un_blocked = materialise(part, ceiling=remaining, precomputed_probe=None)
        runs.append(
            _ComponentRun(
                identity=component.identity,
                requests=part,
                probe_empty=result.probe_empty,
                coverage=result.coverage,
                default_scope=result.default_scope,
                un_blocked=un_blocked,
            )
        )
        charged = result.coverage.rows if kept is None else rows_in_years(result.frame_chunks, kept)
        remaining = max(remaining - charged, 0)
        seconds += result.output_profile_seconds
        results.append(
            ComponentResult(
                role=component.role,
                recipe=component.recipe,
                requests=part,
                result=result,
                table_years=covered.get(component.role),
            )
        )
    with phase("materialise"):
        composed = compose_components(
            results,
            composite=composite,
            window=identity_requested_window(stored.identity),
            role_columns=requests[0].declared_roles,
            parties=code_index.parties,
            digest=composite_digest(composite, index=code_index),
        )
    check_ceiling(composed.coverage, ceiling=ceiling)
    return replace(composed, output_profile_seconds=seconds), tuple(runs)


def component_findings(
    runs: Sequence[_ComponentRun],
    *,
    graph: GraphReader,
    code_index: CodeIndex,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
) -> OriginFindings:
    """The origin findings of a composite's component runs, each read under its component
    identity's pinned provenances, its warnings once each and its gaps in run order."""
    warnings: list[WarningModel] = []
    gaps: list[OriginGap] = []
    for run in runs:
        with pinned_provenance_scope(run.identity, code_index=code_index):
            findings = origin_findings(
                run.requests,
                probe_empty=run.probe_empty,
                coverage=run.coverage,
                default_scope=run.default_scope,
                un_blocked=run.un_blocked,
                graph=graph,
                deadline=deadline,
                coverage_index=coverage_index,
                code_index=code_index,
            )
        warnings.extend(warning for warning in findings.warnings if warning not in warnings)
        gaps.extend(findings.gaps)
    return OriginFindings(warnings=tuple(warnings), gaps=tuple(gaps))


@dataclass(frozen=True)
class MaterialisedDefinition:
    """A definition's materialisation (`materialise_definition`): its result, which has the
    frame, and what the origin reads of a describe stage take of it. `un_blocked` is set for a
    plain identity and `component_runs` for a composite one."""

    result: MaterialisationResult
    un_blocked: UnBlockedPlaces | None
    component_runs: tuple[_ComponentRun, ...] | None

    @property
    def unsettled(self) -> bool:
        """Whether the frame lacks places that a later run can serve: its default scope was a
        countries fallback (`Dependencies.scope_unsettled`), or a UN read failed while the
        rest of its read served. A place the UN refuses is no such place."""
        records = (self.un_blocked, *(run.un_blocked for run in self.component_runs or ()))
        return self.result.dependencies.scope_unsettled or any(
            record is not None and record.failures() for record in records
        )


def materialise_definition(
    *,
    stored: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: ServeDeps,
    ceiling: int,
    precomputed_probe: CollectionFacetProbe | None = None,
    coverage_index: CoverageIndex | None = None,
    progress: RowProgress | None = None,
) -> MaterialisedDefinition:
    """Materialise one pinned request or the resolved members of a described-arm spec into one
    result, storing nothing: a plain identity under its pinned provenances
    (`materialise_scoped`), a composite one per component (`materialise_components`). A v2
    build (`dfo_apis.datasets.serving.builds.build`) starts here. A result whose facet probe was
    empty refuses when the UN could not serve its places, the registry withholds their data, or
    the read that would tell failed (`origin.refuse_unserved_empty_probe`)."""
    components = composite_components(stored.identity, code_index=deps.code_index)
    materialise = partial(
        materialise_scoped,
        sdmx=deps.sdmx,
        graph=deps.graph,
        materialiser_build=deps.materialiser_build,
        capability_version=deps.capability_version,
        member_concurrency=deps.member_concurrency,
        rate_cache=deps.rate_cache,
        coverage_index=coverage_index,
        deadline=deps.deadline,
        progress=progress,
        code_index=deps.code_index,
    )
    if components is None:
        with pinned_provenance_scope(stored.identity, code_index=deps.code_index):
            result, un_blocked = materialise(
                requests, ceiling=ceiling, precomputed_probe=precomputed_probe
            )
        return MaterialisedDefinition(result=result, un_blocked=un_blocked, component_runs=None)
    result, runs = materialise_components(
        requests,
        components=components,
        ceiling=ceiling,
        materialise=materialise,
        stored=stored,
        code_index=deps.code_index,
        graph=deps.graph,
        deadline=deps.deadline,
        coverage_index=coverage_index,
    )
    return MaterialisedDefinition(result=result, un_blocked=None, component_runs=runs)
