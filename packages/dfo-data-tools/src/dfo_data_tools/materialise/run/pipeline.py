"""Materialisation entry points, result types and request validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.materialise.conversion.member_conversion import (
    decide_member_conversion,
    refuse_if_every_row_omitted,
)
from dfo_data_tools.materialise.facets.candidates import (
    FacetBinding,
    MemberProbe,
    admitted_candidates,
    binds_no_place,
)
from dfo_data_tools.materialise.facets.facets import (
    probe_facets,
)
from dfo_data_tools.materialise.facets.group_facets import (
    group_breadth,
    group_variable_breadth,
    select_group_facets,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.default_presence import read_default_presence
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.dependencies import build_dependencies
from dfo_data_tools.materialise.run.finish import (
    build_warnings,
    finish_group,
    finish_member,
)
from dfo_data_tools.materialise.run.generation import (
    AbsentRule,
    absent_zero_members,
    dispatched_provenances,
    generate_member,
)
from dfo_data_tools.materialise.run.group_generation import (
    generate_group,
)
from dfo_data_tools.materialise.run.preview_generation import (
    PreviewOutcome,
    SpanRead,
    finish_preview_member,
    prepare_preview_member,
)
from dfo_data_tools.materialise.run.request import (
    DEFAULT_MEMBER_CONCURRENCY,
    MaterialisationRequest,
    MaterialisationResult,
    PreparedPreview,
    PreviewResult,
)
from dfo_data_tools.materialise.run.served_rows import (
    bare_stat_var_ref,
    flatten_bound_entities,
    select_member_facets,
)
from dfo_data_tools.materialise.vocabulary.ceiling import DEFAULT_SYNC_CEILING_ROWS
from dfo_data_tools.materialise.vocabulary.errors import (
    FacetBindingUnsupportedError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.progress import RowProgress

if TYPE_CHECKING:
    # Lazy: it imports NumPy, absent from pure installs.
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex


def materialise_group(
    requests: Sequence[MaterialisationRequest],
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int = DEFAULT_SYNC_CEILING_ROWS,
    materialiser_build: str,
    capability_version: str,
    parties: Mapping[str, PartyRow],
    member_concurrency: int = DEFAULT_MEMBER_CONCURRENCY,
    rate_cache: RateTableCache | None = None,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
    absent_reads_zero: AbsentRule | None = None,
) -> MaterialisationResult:
    """One frame, trace and content version covering every member.

    Bad requests raise `MaterialisationUsageError` or `FacetBindingUnsupportedError` before any
    network call. A `latest` window serves one period for the whole group. `deadline` is absolute
    monotonic time shared by every stream and retry. Unit requests need `rate_cache`, and
    role-bearing requests need `coverage`. Every member converts against one version of each rate
    table. A group with no row left after conversion omissions refuses `currency_unmapped` or
    `deflator_missing`. A member that `absent_reads_zero` reads as zero in every requested year
    raises no warning.
    """
    if not requests:
        raise MaterialisationUsageError("materialise_group requires at least one member")
    _check_group_role_agreement(requests)
    _check_group_stat_var_uniqueness(requests)
    _check_group_unit_binding_agreement(requests)
    _refuse_group_national_currency(requests)
    rate_cache = rate_cache.for_request() if rate_cache is not None else None
    graph_revision = graph.generation_stamp().token

    if len(requests) == 1:
        outcome = generate_member(
            requests[0],
            sdmx=sdmx,
            graph=graph,
            ceiling=ceiling,
            rate_cache=rate_cache,
            coverage=coverage,
            deadline=deadline,
            progress=progress,
        )
        refuse_if_every_row_omitted(
            served_rows=outcome.coverage.rows, records=(outcome.conversion_record,)
        )
        return finish_member(
            requests[0],
            outcome,
            graph_revision=graph_revision,
            materialiser_build=materialiser_build,
            capability_version=capability_version,
            parties=parties,
            dependencies=build_dependencies(
                requests,
                source_refs=dispatched_provenances(outcome.selections),
                provenance_refresh=outcome.provenance_refresh,
                conversion_records=(outcome.conversion_record,),
                latest_years=outcome.latest_years,
                candidate_provenances=outcome.candidate_provenances,
                scope_settled=outcome.default_scope.settled,
            ),
        )

    outcome = generate_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        ceiling=ceiling,
        member_concurrency=member_concurrency,
        rate_cache=rate_cache,
        coverage_index=coverage,
        deadline=deadline,
        progress=progress,
    )
    refuse_if_every_row_omitted(
        served_rows=outcome.coverage.rows, records=outcome.member_conversion_records.values()
    )
    served = dispatched_provenances(outcome.selections)
    return finish_group(
        requests,
        outcome,
        graph_revision=graph_revision,
        materialiser_build=materialiser_build,
        capability_version=capability_version,
        parties=parties,
        zero_absent_members=absent_zero_members(
            outcome.selections,
            absent_reads_zero,
            member_provenances={
                member: outcome.member_provenances.get(member, frozenset())
                for member in outcome.out_of_window_members
            },
            window=outcome.applied_window,
        ),
        dependencies=build_dependencies(
            requests,
            source_refs=served,
            provenance_refresh=outcome.provenance_refresh,
            conversion_records=outcome.member_conversion_records.values(),
            latest_years=outcome.latest_years,
            candidate_provenances=outcome.candidate_provenances,
            scope_settled=outcome.default_scope.settled,
        ),
    )


def materialise_spec(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int = DEFAULT_SYNC_CEILING_ROWS,
    materialiser_build: str,
    capability_version: str,
    parties: Mapping[str, PartyRow],
    rate_cache: RateTableCache | None = None,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
) -> MaterialisationResult:
    """Only unit requests use `rate_cache`. No rows gives `empty_result` and no applied window."""
    return materialise_group(
        [request],
        sdmx=sdmx,
        graph=graph,
        ceiling=ceiling,
        materialiser_build=materialiser_build,
        capability_version=capability_version,
        parties=parties,
        rate_cache=rate_cache,
        coverage=coverage,
        deadline=deadline,
        progress=progress,
    )


def decide_member_unit(
    request: MaterialisationRequest,
    *,
    graph: GraphReader,
    sdmx: SdmxClient,
    coverage: CoverageIndex,
    settle: bool,
    deadline: float | None = None,
    on_unsettled_scope: Callable[[str], None] | None = None,
) -> Mapping[str, FacetSelection]:
    (selections,) = decide_group_unit(
        [request],
        [None],
        graph=graph,
        sdmx=sdmx,
        coverage=coverage,
        settle=settle,
        deadline=deadline,
        on_unsettled_scope=on_unsettled_scope,
    )
    assert selections is not None  # A member's election serves it or refuses.
    return selections


def decide_group_unit(
    requests: Sequence[MaterialisationRequest],
    probes: Sequence[MemberProbe | None],
    *,
    graph: GraphReader,
    sdmx: SdmxClient,
    coverage: CoverageIndex,
    settle: bool,
    deadline: float | None = None,
    on_unsettled_scope: Callable[[str], None] | None = None,
) -> tuple[Mapping[str, FacetSelection] | None, ...]:
    """The facets each member dispatches and its conversion check, as a mint would decide them.

    A member the group leaves out gets `None`. No observations or rate tables are read.
    `on_unsettled_scope` is told each member probed at a fallback default scope.
    """
    # Read in one call, so the request waits one window for all of them.
    unbound = [
        bare_stat_var_ref(request.stat_var)
        for request, probe in zip(requests, probes, strict=True)
        if probe is None and binds_no_place(request.role_bindings, request.declared_roles)
    ]
    presence = (
        read_default_presence(
            graph=graph,
            availability=sdmx,
            stat_vars=unbound,
            consulted=unbound if settle else (),
            deadline=deadline,
            settle=settle,
        )
        if unbound
        else None
    )
    probed = [
        probe
        if probe is not None
        else probe_facets(
            stat_var=bare_stat_var_ref(request.stat_var),
            bound_entities=flatten_bound_entities(request.role_bindings),
            graph=graph,
            availability=sdmx,
            settle=settle,
            declared_roles=request.declared_roles,
            role_bindings=request.role_bindings,
            coverage=coverage,
            window=request.window,
            deadline=deadline,
            presence=presence,
        )
        for request, probe in zip(requests, probes, strict=True)
    ]
    if on_unsettled_scope is not None:
        for request, given, probe in zip(requests, probes, probed, strict=True):
            if given is None and not probe.settled:
                on_unsettled_scope(bare_stat_var_ref(request.stat_var))
    # No rows are fetched, so candidates need no place admission.
    candidates = [
        admitted_candidates(probe.candidates, request.candidate_filter)
        for request, probe in zip(requests, probed, strict=True)
    ]
    window = requests[0].window
    if len(requests) == 1:
        served: tuple[int, ...] = (0,)
        selections = select_member_facets(
            requests[0],
            candidates[0],
            graph=graph,
            breadth=probed[0].breadth_in(window),
            variable_breadth=probed[0].variable_breadth,
        ).selections
    else:
        group = select_group_facets(
            requests,
            candidates,
            graph=graph,
            breadth=group_breadth(probed, window=window),
            variable_breadth=group_variable_breadth(probed),
        )
        selections = group.election.selections
        served = tuple(index for index in range(len(requests)) if index not in group.unserved)
    for index in served:
        decide_member_conversion(
            request=requests[index], selections=selections, graph=graph, deadline=deadline
        )
    return tuple(selections if index in served else None for index in range(len(requests)))


def prepare_materialise_preview(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    limit: int,
    ceiling: int = DEFAULT_SYNC_CEILING_ROWS,
    rate_cache: RateTableCache | None = None,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
    precomputed: Sequence[Facet] | None = None,
    series_roles: Sequence[str] = (),
    series_limit: int | None = None,
    allowed_series_keys: frozenset[tuple[str, ...]] | None = None,
    elected_year: int | None = None,
) -> PreparedPreview:
    """Read and reduce a preview without conversion, so a caller can pick one period first."""
    if limit < 1:
        raise MaterialisationUsageError(f"materialise_preview requires limit >= 1, got {limit!r}")
    if series_roles and (series_limit is None or series_limit < 1):
        raise MaterialisationUsageError(
            "materialise_preview with series_roles requires series_limit >= 1, "
            f"got {series_limit!r}"
        )
    if allowed_series_keys is not None:
        if not series_roles:
            raise MaterialisationUsageError("allowed_series_keys requires at least one series role")
        undeclared_roles = set(series_roles).difference(request.declared_roles)
        if undeclared_roles:
            raise MaterialisationUsageError(
                f"series_roles must be declared on the request, got {sorted(undeclared_roles)!r}"
            )
        key_length = len(series_roles)
        if any(len(key) != key_length for key in allowed_series_keys):
            raise MaterialisationUsageError(
                f"allowed_series_keys must match the number of series_roles, got {key_length} roles"
            )
    prepared = prepare_preview_member(
        request,
        sdmx=sdmx,
        graph=graph,
        limit=limit,
        ceiling=ceiling,
        rate_cache=rate_cache.for_request() if rate_cache is not None else None,
        coverage_index=coverage,
        deadline=deadline,
        precomputed=precomputed,
        series_roles=series_roles,
        series_limit=series_limit,
        allowed_series_keys=allowed_series_keys,
        elect=lambda _omitted: elected_year,
    )
    return PreparedPreview(prepared)


def finish_materialise_preview(
    prepared: PreparedPreview, *, time_period: str | None = None
) -> PreviewResult:
    """At `time_period`, else the elected period when a row has it, else every period."""
    outcome = finish_preview_member(prepared._prepared, time_period=time_period)
    return _preview_result(outcome, prepared._prepared.request)


def materialise_preview(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    limit: int,
    ceiling: int = DEFAULT_SYNC_CEILING_ROWS,
    with_content_version: bool = False,
    rate_cache: RateTableCache | None = None,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
    precomputed: Sequence[Facet] | None = None,
    series_roles: Sequence[str] = (),
    series_limit: int | None = None,
    refuse_when_every_row_omitted: bool = True,
    span: SpanRead | None = None,
) -> PreviewResult:
    """A write-free single-member preview through a mint's facet selection and dispatch.

    Every survivor is read and counted; `limit` bounds only the rows delivered, and past `20 *
    ceiling` raw rows it raises `SdmxCapExceededError`. With `with_content_version`, the version
    matches a mint's. `series_roles` names open roles whose every dcid is a separate observation
    group, each keeping its latest period and `series_limit` rows. A caller previewing part of a
    request passes `refuse_when_every_row_omitted=False` and decides for the whole. A `span` outside
    the window raises `MaterialisationUsageError`.
    """
    if limit < 1:
        raise MaterialisationUsageError(f"materialise_preview requires limit >= 1, got {limit!r}")
    if series_roles and (series_limit is None or series_limit < 1):
        raise MaterialisationUsageError(
            f"materialise_preview with series_roles requires series_limit >= 1, "
            f"got {series_limit!r}"
        )
    if span is not None:
        span.check(request.window)

    def _generate() -> PreviewOutcome:
        prepared = prepare_preview_member(
            request,
            sdmx=sdmx,
            graph=graph,
            limit=limit,
            ceiling=ceiling,
            rate_cache=rate_cache.for_request() if rate_cache is not None else None,
            coverage_index=coverage,
            deadline=deadline,
            mint_full_frame=with_content_version,
            precomputed=precomputed,
            series_roles=series_roles,
            series_limit=series_limit,
            span=span,
        )
        return finish_preview_member(prepared, span=span)

    outcome = _generate()
    if refuse_when_every_row_omitted:
        refuse_if_every_row_omitted(
            served_rows=outcome.coverage.rows, records=(outcome.conversion_record,)
        )
    return _preview_result(outcome, request)


def _preview_result(outcome: PreviewOutcome, request: MaterialisationRequest) -> PreviewResult:
    """`content_version` is minted over the full frame, and is `None` without one."""
    full_frame = outcome.full_frame
    content_version = mint_version(full_frame) if full_frame is not None else None
    return PreviewResult(
        frame=outcome.frame,
        coverage=outcome.coverage,
        total_rows=outcome.total_rows,
        truncated=outcome.truncated,
        selections=outcome.selections,
        warnings=build_warnings(request, outcome),
        conversion_record=outcome.conversion_record,
        conversion_recipe_id=outcome.conversion_recipe_id,
        content_version=content_version,
        default_scope=outcome.default_scope.places,
        series_conversion_records=outcome.series_conversion_records,
        series_total_rows=outcome.series_total_rows,
    )


def _check_group_role_agreement(requests: Sequence[MaterialisationRequest]) -> None:
    role_sets = {frozenset(request.declared_roles) for request in requests}
    if len(role_sets) > 1:
        raise MaterialisationUsageError(
            "materialise_group got members with disagreeing declared_roles: "
            f"{sorted(tuple(sorted(roles)) for roles in role_sets)!r}"
        )


def _check_group_stat_var_uniqueness(requests: Sequence[MaterialisationRequest]) -> None:
    """Counts are keyed by `stat_var`, so duplicates would share one member's count."""
    seen: set[str] = set()
    for request in requests:
        if request.stat_var in seen:
            raise MaterialisationUsageError(
                f"materialise_group got two members sharing stat_var {request.stat_var!r}"
            )
        seen.add(request.stat_var)


def _refuse_group_national_currency(requests: Sequence[MaterialisationRequest]) -> None:
    """Group selection elects one unit, and this binding serves one subject-only variable."""
    unit = requests[0].facet_bindings.get("unit")
    if len(requests) > 1 and unit is not None and unit.state == "national_currency":
        raise FacetBindingUnsupportedError(
            f"a national-currency unit binding serves one variable; this definition resolves "
            f"to {len(requests)}",
            facet_pointer="/facets/unit",
        )


def _check_group_unit_binding_agreement(requests: Sequence[MaterialisationRequest]) -> None:
    """The shared facet pool uses the first request's unit preference, so members must agree."""
    first = requests[0].facet_bindings.get("unit", FacetBinding(state="unbound"))
    for other in requests[1:]:
        binding = other.facet_bindings.get("unit", FacetBinding(state="unbound"))
        if binding != first:
            raise MaterialisationUsageError(
                "materialise_group got members binding different values on facet_bindings "
                f"axis 'unit': {first!r} != {binding!r}"
            )
