"""Fetch and shape observation previews for standard and role-bearing queries.

A pair preview reads the groups served by `plan_kinds.PairPlan.served`, each keyed by
variable and role tuple. Materialise can elect only from the plan's candidates for each
group. Group reads by member and bound role tuple (`_Dispatch`). Read open roles unfiltered
and split the rows by role dcid. Under `latest`, use SDMX `LATEST` and read the elected year
if a group extends past it (`dfo_data_tools.materialise.run.pipeline.prepare_materialise_preview`). Prepare rows without
arithmetic. Choose the newest period returned in any member's elected year. If no read
returns such a period, use the newest overall. Finalise and convert each read for it. With
no elected year this can serve a period newer than the coverage index. A read that returns
facets outside its planned group is a plan mismatch. Log it and count its groups as failed.

Run pair reads in a bounded thread pool under a process-wide semaphore. Enforce
`observation_settings().obs_preview_max_pairs` over role products, served groups and
dispatched reads. When a role-bearing preview has more reads than workers, stream SDMX
rows from one bulk request per time period (`bulk_pair_reads.BulkPairSdmx`). Each read takes
the rows its request would return. Scope-defaulted queries read the scope plan's one facet
(`PairPlan.scope_facet_id`). Role-bearing queries over the pair cap use the bulk plan's
elected candidate and year list (`plan_kinds.BulkPlan`). A native unit request narrows the
plan before either read. A converting request converts the returned points
(`bulk_conversion`). Neither bulk branch elects a facet.

`_build_observations` stays synchronous because resubmit calls it from a worker thread with
no event loop. Its per-pair fan-out uses `ThreadPoolExecutor`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NOTHING_TO_PROBE,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.coverage import (
    Headline,
    HeadlineYear,
)
from dfo_apis.search.models.spec.observations import (
    ServedLatest,
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.render.observations import (
    PreviewMode,
    assemble_per_series,
    currency_unit_ref,
    preview_mode,
)
from dfo_apis.search.resolve.grounding.observations.bulk_scope import BulkScope
from dfo_apis.search.resolve.grounding.observations.fetch_dispatch import (
    _READ_UPSTREAM_RESPONSE,
    _at_latest_periods,
    _bound_filter,
    _bulk_pair_sdmx,
    _bulk_scope_dispatch,
    _declared_roles,
    _Dispatch,
    _dispatched_facet_ids,
    _dispatched_selection_ids,
    _dispatches,
    _every_row_omitted,
    _finish_preview_one,
    _in_years,
    _log_span_reads,
    _no_pairs_succeeded_omission,
    _no_points_in_years,
    _PairFetchOutcome,
    _preview_permit,
    _read_named_by,
    _role_bearing_bulk_dispatch,
    _role_bearing_pairs,
    _scope_read_in_years,
    _series_read,
    _series_too_large,
    _SeriesKey,
    _SeriesRead,
    _shared_spans,
    _split_series,
    _standard_pairs,
    logger,
)
from dfo_apis.search.resolve.grounding.observations.served_years import (
    no_points_in_served_years,
)
from dfo_apis.search.resolve.records.result import FacetAxisFilter
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.plans.coverage import (
    answer_headline,
    counted_rows,
    coverage_exclusions,
    headline_from_coverage_index,
    held_rows,
    latest_election,
    latest_missing_year,
    latest_unread_at,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanSeries,
    PlanYears,
    plan_window,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    read_in_years,
    served_latest,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import UPSTREAM_READ_ERRORS, GraphInfraError
from dfo_apis.search.runtime.observation_settings import (
    observation_settings,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.reads.latest import LatestRead, series_keys
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.materialise.facets.candidates import (
    UnitRequest,
    merge_facets_by_series,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.frames.stated_unit import StatedUnit, stated_unit_of
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    cause_from_recipe_error,
)
from dfo_data_tools.materialise.reads.graph import (
    GraphReader,
)
from dfo_data_tools.materialise.run.pipeline import (
    materialise_preview,
    prepare_materialise_preview,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    PreparedPreview,
    PreviewResult,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
)
from dfo_data_tools.materialise.vocabulary.window import latest_period
from dfo_data_tools.platform.runtime.executor import submit_with_context

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

# `obs_preview_max_pairs` caps role products, served groups, and dispatched reads. Overflow
# skips the preview because partial groups would misstate coverage.
#
# Reads run in a pool of at most `obs_preview_concurrency` workers (about 0.2 s per
# `materialise_preview` call) under the process-wide semaphore. Permit waits end after
# `graph_timeout_s` or at the deadline (`_preview_permit`). Bulk reads and label lookups
# are outside this gate, except the bulk SDMX request of a role-bearing pair preview
# (`_bulk_pair_sdmx`), which the first read needing it makes under its permit.


def _stated_unit(
    stat_var: str, member_facts: Mapping[str, MemberFacts] | None
) -> StatedUnit | None:
    """The unit the rows of `stat_var` (a bare dcid) with none are in, as a mint of the answer
    states it (`dfo_data_tools.materialise.frames.stated_unit.stated_unit_of`): from the `statType` its graph facts
    read."""
    facts = (member_facts or {}).get(stat_var)
    return stated_unit_of(None if facts is None else facts.read_five_tuple().stat_type_dcid)


def _stated_units(
    sv_dcids: Iterable[str], member_facts: Mapping[str, MemberFacts] | None
) -> dict[str, str]:
    """The unit each of `sv_dcids` states for its rows with none (`_stated_unit`), by bare
    dcid, for the preview assemblers (`dfo_apis.search.render.observations.assemble_per_series`). A member
    whose `statType` fixes no unit has no entry."""
    stated: dict[str, str] = {}
    for sv in sv_dcids:
        bare = sv.removeprefix("dcid:")
        unit = _stated_unit(bare, member_facts)
        if unit is not None:
            stated[bare] = unit.unit
    return stated


def _preview_one(
    dispatch: _Dispatch,
    *,
    unit_request: UnitRequest | None,
    materialise_sdmx: MaterialiseSdmxClient,
    materialise_graph: GraphReader,
    deadline: float | None,
    rate_cache: RateTableCache | None,
    coverage_index: CoverageIndex,
    member_facts: Mapping[str, MemberFacts] | None,
    prepare_only: bool = False,
) -> PreviewResult | PreparedPreview:
    """Build and dispatch one materialisation request on a pool worker.

    Materialise reads the plan's candidates for the requested groups instead of probing,
    merged by facet id and narrowed to the member's planned group, so it elects nothing the
    plan did not. The request binds the read's bound roles and leaves any other role open,
    naming it in `series_roles` so that materialise keeps each observation group's separate conversion record.
    It reads the dispatch's `years`. Under `latest` it prepares SDMX `LATEST` rows, and the
    rows in the dispatch's `elected_year` when an observation group ends after it, which the caller
    finalises at the read's one period before converting. Each observation group the read
    returns keeps its most recent `obs_preview_max_rows` rows (`series_limit`), and the read's
    `limit` and `ceiling`, which sizes its raw fetch, are that many per planned group. Shared
    inputs are passed explicitly. Only the permit wait reads the bound request deadline. Resolve
    `materialise_preview` at call time so tests can patch this module global. The process-wide
    permit covers only the upstream call (`_preview_permit`), and a wait that runs out fails
    this read, while other reads continue. A read whose conversion
    omitted every row returns them empty, with the omitted entities on its conversion records:
    whether the request refuses is the bound-unit gate's decision
    (`convertibility.unit_coverage`).
    """
    sv = dispatch.stat_var
    role_bindings = {role: list(dcids) for role, dcids in _bound_filter(dispatch.bound)}
    declared_roles = _declared_roles(dispatch, member_facts)
    group_ids = dispatch.group_ids
    by_series = {"|".join(s.key): s.candidates for s in dispatch.series}
    request = MaterialisationRequest(
        stat_var=f"dcid:{sv}",
        role_bindings=role_bindings,
        declared_roles=declared_roles,
        facet_bindings=dispatch.bindings(unit_request),
        window=plan_window(dispatch.years),
        candidate_filter=lambda facet: facet.facet_id in group_ids,
        # An answer may state that its facet names no source.
        requires_provenance=False,
        stated_unit=_stated_unit(sv, member_facts),
    )
    with _preview_permit(deadline):
        if prepare_only:
            return prepare_materialise_preview(
                request,
                sdmx=materialise_sdmx,
                graph=materialise_graph,
                limit=settings().obs_preview_max_rows * len(dispatch.series),
                ceiling=settings().obs_preview_max_rows * len(dispatch.series),
                series_limit=settings().obs_preview_max_rows,
                rate_cache=rate_cache,
                coverage=coverage_index,
                deadline=deadline,
                precomputed=merge_facets_by_series(by_series, list(by_series)),
                series_roles=dispatch.open_roles,
                allowed_series_keys=(
                    frozenset(
                        tuple(dict(series.role_tuple)[role] for role in dispatch.open_roles)
                        for series in dispatch.series
                    )
                    if dispatch.open_roles
                    else None
                ),
                elected_year=dispatch.elected_year,
            )
        return materialise_preview(
            request,
            sdmx=materialise_sdmx,
            graph=materialise_graph,
            limit=settings().obs_preview_max_rows * len(dispatch.series),
            ceiling=settings().obs_preview_max_rows * len(dispatch.series),
            series_limit=settings().obs_preview_max_rows,
            rate_cache=rate_cache,
            coverage=coverage_index,
            deadline=deadline,
            precomputed=merge_facets_by_series(by_series, list(by_series)),
            series_roles=dispatch.open_roles,
            refuse_when_every_row_omitted=False,
            span=dispatch.span,
        )


def _collect_pair_results(
    pool: ThreadPoolExecutor,
    dispatches: list[_Dispatch],
    *,
    unit_request: UnitRequest | None,
    materialise_sdmx: MaterialiseSdmxClient,
    materialise_graph: GraphReader,
    deadline: float | None,
    rate_cache: RateTableCache | None,
    coverage_index: CoverageIndex,
    member_facts: Mapping[str, MemberFacts] | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
) -> _PairFetchOutcome:
    """Run every read and return the observation groups and their failure counts.

    Futures are read in dispatch order for deterministic results. One failure does not stop
    other reads. Count a failed dispatch once per group it would have served.

    - `FacetNotAvailableError` is a facet rejection with a filter or a unit request.
      Otherwise it is an unfiltered empty read. `DefaultFacetUndefinedError` means no
      candidate is viable: a rejection under a unit request, which can empty the pool, and
      otherwise a hard failure. Materialise prefers it when both errors arise.
    - `RecipeNotDeclaredError`, `RateCoverageGapError`, and `NonCurrencyUnitError` are
      conversion rejections. Report recipe causes or the unsupported unit. The aggregate
      warning keeps the last rejection cause. `RateTableInvalidError` and
      `UpstreamVersionChangedError` propagate because they invalidate shared recipe tables.
      `MaterialisationUsageError` propagates as a code error.
    - `UPSTREAM_READ_ERRORS` (`GraphReadError`, `SdmxClientError`, `UpstreamResponseError`)
      count as hard failures and identify the failing read. `TimeoutError` has a separate count for upstream
      deadline expiry. Engine checkpoints occur outside the worker and propagate.

    Materialise elects among the member's planned group alone, with or without a unit
    request. A result whose selections dispatched a facet outside that group is a plan
    mismatch: logged at WARNING, counted as failed groups (`plan_mismatched_pairs`), and
    never served. An observation group whose rows a conversion into each entity's currency all
    omitted is left out uncounted, since the answer's `currency_unmapped_omitted` warning
    already names its entities, and so is one whose rows a missing deflator all omitted,
    which the answer's `deflator_missing_omitted` warning names (`_every_row_omitted`).

    Under `latest` every read is prepared first, then every read is finalised at the read's
    one period, as a mint of the answer's Spec serves it
    (`dfo_data_tools.materialise.run.group_generation.GroupRowStreamer`): the newest period returned in any member's
    elected year (`PreparedPreview.elected_period`) or, if none match, the newest overall
    (`PreparedPreview.latest_period`).
    The second case, for a read that elected, means coverage states a year SDMX has no
    row in, and is logged.
    """
    pair_results: dict[_SeriesKey, _SeriesRead] = {}
    hard_failed_pairs = 0
    hard_failed_reads: set[str] = set()
    timed_out_pairs = 0
    facet_rejected_pairs = 0
    conversion_rejected_pairs = 0
    conversion_rejected_cause: str | None = None
    unfiltered_empty_pairs = 0
    plan_mismatched_pairs = 0
    read_series: set[_SeriesKey] = set()
    prepared_reads: list[tuple[_Dispatch, PreparedPreview]] = []

    futures = [
        submit_with_context(
            pool,
            _preview_one,
            dispatch,
            unit_request=unit_request,
            materialise_sdmx=materialise_sdmx,
            materialise_graph=materialise_graph,
            deadline=deadline,
            rate_cache=rate_cache,
            coverage_index=coverage_index,
            member_facts=member_facts,
            prepare_only=dispatch.years == "latest",
        )
        for dispatch in dispatches
    ]
    for dispatch, future in zip(dispatches, futures, strict=True):
        sv, bound, count = dispatch.stat_var, dispatch.bound, len(dispatch.series)
        try:
            result = future.result()
        except FacetNotAvailableError:
            if facet_filter or unit_request is not None:
                facet_rejected_pairs += count
            else:
                unfiltered_empty_pairs += count
            continue
        except DefaultFacetUndefinedError:
            if unit_request is not None:
                facet_rejected_pairs += count
            else:
                logger.warning(
                    "observation preview read sv=%r role_tuple=%r found no "
                    "dispatchable facet axis (no bound axis and no declared "
                    "default)",
                    sv,
                    bound,
                    exc_info=True,
                )
                hard_failed_pairs += count
            continue
        except (RecipeNotDeclaredError, RateCoverageGapError) as exc:
            conversion_rejected_pairs += count
            conversion_rejected_cause = cause_from_recipe_error(exc).code
            logger.warning(
                "observation preview read sv=%r role_tuple=%r refused the "
                "requested currency conversion (cause=%r)",
                sv,
                bound,
                conversion_rejected_cause,
            )
            continue
        except NonCurrencyUnitError as exc:
            conversion_rejected_pairs += count
            conversion_rejected_cause = f"facet_binding_unsupported:{exc.unit}"
            logger.warning(
                "observation preview read sv=%r role_tuple=%r refused the "
                "requested currency conversion (unit %r is not a CurrencyUnit)",
                sv,
                bound,
                exc.unit,
            )
            continue
        except UPSTREAM_READ_ERRORS as exc:
            logger.warning(
                "observation preview read sv=%r role_tuple=%r failed",
                sv,
                bound,
                exc_info=True,
            )
            hard_failed_pairs += count
            hard_failed_reads.add(_read_named_by(exc))
            continue
        except TimeoutError:
            logger.warning(
                "observation preview read sv=%r role_tuple=%r crossed the request deadline",
                sv,
                bound,
                exc_info=True,
            )
            timed_out_pairs += count
            continue
        if dispatch.years == "latest":
            assert isinstance(result, PreparedPreview)
            if not _dispatched_selection_ids(result.selections) <= dispatch.group_ids:
                plan_mismatched_pairs += count
                logger.warning(
                    "observation preview read sv=%r role_tuple=%r dispatched facets %r outside "
                    "its planned group %r; not served",
                    sv,
                    bound,
                    sorted(_dispatched_selection_ids(result.selections)),
                    sorted(dispatch.group_ids),
                )
                continue
            prepared_reads.append((dispatch, result))
            continue
        assert isinstance(result, PreviewResult)
        if not _dispatched_facet_ids(result) <= dispatch.group_ids:
            plan_mismatched_pairs += count
            logger.warning(
                "observation preview read sv=%r role_tuple=%r dispatched facets %r outside "
                "its planned group %r; not served (%d plan mismatches in this preview)",
                sv,
                bound,
                sorted(_dispatched_facet_ids(result)),
                sorted(dispatch.group_ids),
                plan_mismatched_pairs,
            )
            continue
        read_series.update((s.stat_var, s.role_tuple) for s in dispatch.series)
        pair_results.update(
            (key, read)
            for key, read in _split_series(dispatch, result).items()
            if not _every_row_omitted(read)
        )

    if prepared_reads:
        newest = latest_period(prepared.latest_period for _dispatch, prepared in prepared_reads)
        elected = latest_period(prepared.elected_period for _dispatch, prepared in prepared_reads)
        fell_back = sorted(
            {
                dispatch.stat_var
                for dispatch, _prepared in prepared_reads
                if dispatch.elected_year is not None
            }
        )
        if elected is None and newest is not None and fell_back:
            logger.warning(
                "coverage index and the observations read disagree: %r returned no row in "
                "the year coverage elects; serving the newest period of the read",
                fell_back,
            )
        period = elected if elected is not None else newest
        finish_futures = [
            submit_with_context(pool, _finish_preview_one, prepared, time_period=period)
            for _dispatch, prepared in prepared_reads
        ]
        for (dispatch, _prepared), future in zip(prepared_reads, finish_futures, strict=True):
            count = len(dispatch.series)
            try:
                result = future.result()
            except (RecipeNotDeclaredError, RateCoverageGapError) as exc:
                conversion_rejected_pairs += count
                conversion_rejected_cause = cause_from_recipe_error(exc).code
                continue
            except NonCurrencyUnitError as exc:
                conversion_rejected_pairs += count
                conversion_rejected_cause = f"facet_binding_unsupported:{exc.unit}"
                continue
            except UPSTREAM_READ_ERRORS:
                hard_failed_pairs += count
                hard_failed_reads.add(_READ_UPSTREAM_RESPONSE)
                continue
            except TimeoutError:
                timed_out_pairs += count
                continue
            if not _dispatched_facet_ids(result) <= dispatch.group_ids:
                plan_mismatched_pairs += count
                continue
            read_series.update((s.stat_var, s.role_tuple) for s in dispatch.series)
            pair_results.update(
                (key, read)
                for key, read in _split_series(dispatch, result).items()
                if not _every_row_omitted(read)
            )

    return _PairFetchOutcome(
        pair_results=pair_results,
        hard_failed_pairs=hard_failed_pairs + plan_mismatched_pairs,
        hard_failed_reads=frozenset(hard_failed_reads),
        timed_out_pairs=timed_out_pairs,
        facet_rejected_pairs=facet_rejected_pairs,
        conversion_rejected_pairs=conversion_rejected_pairs,
        conversion_rejected_cause=conversion_rejected_cause,
        unfiltered_empty_pairs=unfiltered_empty_pairs,
        plan_mismatched_pairs=plan_mismatched_pairs,
        read_series=frozenset(read_series),
    )


def _run_pair_fetch_pool(
    series: Sequence[PlanSeries],
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    elected: Mapping[str, int],
    served: TimeWindow | None,
    selections: Mapping[str, frozenset[str]],
    unit_request: UnitRequest | None,
    materialise_graph: GraphReader,
    deadline: float | None,
    materialise_sdmx: MaterialiseSdmxClient,
    rate_cache: RateTableCache | None,
    coverage_index: CoverageIndex,
    member_facts: Mapping[str, MemberFacts] | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
) -> _PairFetchOutcome | tuple[SpecObservations, Warning]:
    """Dispatch reads for the planned groups and manage the worker pool.

    The pool has at most `obs_preview_concurrency` workers. Check the planned group
    count against `obs_preview_max_pairs` before grouping them into reads (`_dispatches`).
    This count includes groups retained in `plan.held` for a
    `latest` read. Overflow omits the whole preview and returns
    `OBSERVATIONS_PREVIEW_TOO_LARGE` without partial results. A role-bearing preview with more reads than
    `obs_preview_concurrency` reads their SDMX rows through `_bulk_pair_sdmx`. Shutdown
    cancels queued work and waits for active reads, whose permit wait is bounded by
    `graph_timeout_s`, so no fetch outlives this call.
    """
    if len(series) > observation_settings().obs_preview_max_pairs:
        return _series_too_large(len(series), sv_dcids, obs_entities)
    dispatches = _dispatches(
        series, obs_entities, years=years, elected=elected, served=served, selections=selections
    )
    widened = 0
    if (
        "observationAbout" not in obs_entities
        and len(dispatches) > settings().obs_preview_concurrency
    ):
        shared = _shared_spans(dispatches, member_facts=member_facts)
        widened = sum(after is not before for before, after in zip(dispatches, shared, strict=True))
        dispatches = shared
        materialise_sdmx = _bulk_pair_sdmx(
            dispatches, inner=materialise_sdmx, member_facts=member_facts, deadline=deadline
        )
    _log_span_reads(dispatches, widened=widened)
    with ThreadPoolExecutor(
        max_workers=max(1, min(settings().obs_preview_concurrency, len(dispatches))),
        thread_name_prefix="obs-preview",
    ) as pool:
        try:
            return _collect_pair_results(
                pool,
                dispatches,
                unit_request=unit_request,
                materialise_sdmx=materialise_sdmx,
                materialise_graph=materialise_graph,
                deadline=deadline,
                rate_cache=rate_cache,
                coverage_index=coverage_index,
                member_facts=member_facts,
                facet_filter=facet_filter,
            )
        finally:
            # Cancel queued reads and wait for active ones, even if a fetch raises.
            pool.shutdown(wait=True, cancel_futures=True)


def _assemble_pair_series(
    outcome: _PairFetchOutcome,
    requested: int,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    member_constraints: Mapping[str, Mapping[str, str]],
    graph: EngineGraphClient,
    target_currency_ref: str | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    elected_mode: bool,
) -> tuple[SpecObservations, Warning | None]:
    """Build observation groups from successful pairs (`dfo_apis.search.render.observations.assemble_per_series`) and
    add any partial-result warning.

    A `GraphInfraError` from the label batch returns `OBSERVATIONS_PROBE_FAILED` rather than
    failing the resolved answer. Warning priority is hard failure, timeout, then rejected
    filter/conversion when other pairs succeeded.
    """
    pair_results = outcome.pair_results
    try:
        observations = assemble_per_series(
            {key: _series_read(read) for key, read in pair_results.items()},
            label_source=graph,
            on_names_unread=partial(note_degraded_read, "provenance names"),
            index=get_index(),
            member_constraints=member_constraints,
            target_currency_ref=target_currency_ref,
        )
    except GraphInfraError:
        logger.warning(
            "observations fetch failed for sv_dcids=%r entities=%r; returning no observations",
            sv_dcids,
            obs_entities,
            exc_info=True,
        )
        _message = "observations fetch failed; Spec.resolved.observations was not populated."
        return (
            omitted_observations(OBSERVATIONS_PROBE_FAILED, _message),
            Warning(code=OBSERVATIONS_PROBE_FAILED, severity="warn", message=_message),
        )

    if unserved := outcome.hard_failed_pairs + outcome.short_of_latest_pairs:
        # Covers upstream failures, pairs with no dispatchable facet and groups a
        # `latest` read found short of their `StatVar`'s latest period.
        warn = Warning(
            code=OBSERVATIONS_PROBE_FAILED,
            severity="warn",
            message=(
                f"{len(pair_results)} of {requested} requested series are "
                f"included; {unserved} could not be served."
            ),
        )
    elif outcome.timed_out_pairs:
        # Some pairs succeeded. Report the rest that crossed the deadline.
        warn = Warning(
            code=OBSERVATIONS_TIMED_OUT,
            severity="warn",
            message=(
                f"{len(pair_results)} of {requested} requested series are "
                f"included; {outcome.timed_out_pairs} crossed the request deadline."
            ),
        )
    elif (facet_filter or elected_mode) and (
        outcome.facet_rejected_pairs or outcome.conversion_rejected_pairs
    ):
        # Reuse the no-matching-source code for partial filter and conversion rejects.
        rejected_total = outcome.facet_rejected_pairs + outcome.conversion_rejected_pairs
        message = (
            f"{rejected_total} of {requested} requested series had "
            "no observations available from the requested source(s)."
        )
        if outcome.conversion_rejected_pairs:
            message += (
                f" {outcome.conversion_rejected_pairs} refused the requested currency "
                f"conversion (cause={outcome.conversion_rejected_cause})."
            )
        warn = Warning(
            code=OBSERVATIONS_NO_MATCHING_SOURCE,
            severity="warn",
            message=message,
        )
    else:
        warn = None
    return observations, warn


def _dispatched_series(plan: PairPlan, sv_dcids: Sequence[str]) -> list[PlanSeries]:
    """Return dispatchable groups for `sv_dcids` from `plan.held` for `latest` and
    `plan.served` otherwise. For `latest`, use the larger set because the coverage index's
    predicted year or winner can be stale. Determine the period SDMX reports before converting."""
    members = set(sv_dcids)
    return [
        s for s in (plan.held if plan.years == "latest" else plan.served) if s.stat_var in members
    ]


def _places_defaulted(plan: ReadPlan | None, scope: BulkScope | None) -> bool:
    """Whether `plan`, a standard answer's, reads a plural default scope (`PairPlan.scope`)
    that `scope`, the answer's bulk scope read (`bulk_scope_for`), serves: the answers
    `_preview_mode` reads in `PreviewMode.SCOPE_BULK`."""
    return isinstance(plan, PairPlan) and plan.scope and scope is not None


def _preview_mode(
    plan: ReadPlan | None,
    sv_dcids: Sequence[str],
    *,
    role_bearing: bool,
    scope: BulkScope | None,
    bound_pairs: int,
) -> PreviewMode:
    """The mode `_build_observations` previews `plan` in (`dfo_apis.search.render.observations.preview_mode`).

    A role-bearing plan includes its mode. `read_plan.plan_role_read` decided it through
    `preview_mode` over the coverage index's observation group count, which this read does not include, and
    recorded `ROLE_BULK` as a `BulkPlan` and `PER_SERIES` as a `PairPlan`. Any other answer
    decides here. Its places are defaulted when its plan reads a plural default scope
    (`PairPlan.scope`) and the answer has a bulk scope read (`bulk_scope_for`). Count the
    groups a pair read dispatches (`_dispatched_series`).
    """
    if role_bearing and plan is not None:
        return PreviewMode.ROLE_BULK if isinstance(plan, BulkPlan) else PreviewMode.PER_SERIES
    return preview_mode(
        role_bearing=role_bearing,
        places_defaulted=_places_defaulted(plan, scope),
        bound_pairs=bound_pairs,
        series_count=lambda: (
            len(_dispatched_series(plan, sv_dcids)) if isinstance(plan, PairPlan) else 0
        ),
    )


def _fetch_pair_observations(
    plan: PairPlan,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader,
    materialise_sdmx: MaterialiseSdmxClient,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    deadline: float | None,
    member_facts: Mapping[str, MemberFacts] | None,
    rate_cache: RateTableCache | None,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    coverage: CoverageSnapshot,
    member_constraints: Mapping[str, Mapping[str, str]],
) -> tuple[SpecObservations, Warning | None]:
    """Fetch each observation group `plan` serves over the plan's years, one read per member and bound
    role tuple (`_dispatches`), reduce a `latest` read's groups to its one period
    (`_at_latest_periods`), keep only the points in the years a plan
    `read_in_years` narrowed serves (`_in_years`), then assemble the result. A planned
    group that reduction drops is logged and counted in the partial-result warning.

    A narrowed plan's reads elect, mask and collapse under the window it elected under
    (`PairPlan.election_years`) and keep their rows in the span of the years it serves
    (`_Dispatch.span`), so the row limit and `total_rows` read that span. `_in_years`
    then leaves out the points of a year inside the span the plan does not serve. An observation group
    left with no point in the served years counts as fetched and empty, as one whose read
    has no row.

    Each `materialise_preview` call elects from the planned candidates, keeping at most
    `obs_preview_max_rows` rows per group. The bulk `role_series` row cap and `obs_inline_max`
    display limit apply separately. If a facet filter removes all candidates, count the group
    as rejected without reading it. Count a group with data but no dispatchable facet
    (`PlanSeries.unservable`) as failed without reading it. When the planned groups
    have no point in the plan's years the preview is complete and empty.

    With both `unit_request` and `elected`, every read binds `unit` in `state="request"`
    and converts the planned group's rows. The caller narrows `plan` to the elected units
    first (`facets.filters.FacetAdmission`), so a `StatVar` with no election does not keep any
    candidate and its groups count as rejected.
    """
    elected_mode = unit_request is not None and elected is not None
    translated_unit_request = None
    if unit_request is not None and elected is not None:
        # Deferred to avoid the import cycle with `convertibility`.
        from dfo_apis.search.resolve.facets.convertibility import unit_request_for_materialise

        translated_unit_request = unit_request_for_materialise(unit_request)
    target_currency_ref = currency_unit_ref(
        translated_unit_request.currency if translated_unit_request is not None else None
    )

    members = set(sv_dcids)
    planned = [s for s in plan.series if s.stat_var in members]
    series = _dispatched_series(plan, sv_dcids)
    # A narrowed plan still lists groups whose candidates the filter removed.
    filter_rejected = sum(1 for s in planned if not s.candidates)
    # Coverage counts a group with data but no dispatchable facet as failed without a read.
    undispatchable = sum(1 for s in plan.unservable if s.stat_var in members)
    if not series and not undispatchable and any(s.group for s in planned):
        # The planned groups have no point in the plan's years: a complete, empty preview.
        return SpecObservations(series=[], total_obs=0, truncated=False), None

    pool_result = _run_pair_fetch_pool(
        series,
        sv_dcids,
        obs_entities,
        years=plan.election_years,
        elected=plan.elected_years or {},
        served=None if plan.served_years is None else plan.served_years.span,
        selections=plan.selections,
        unit_request=translated_unit_request,
        materialise_graph=materialise_graph,
        deadline=deadline,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        coverage_index=coverage.index,
        member_facts=member_facts,
        facet_filter=facet_filter,
    )
    if not isinstance(pool_result, _PairFetchOutcome):
        return pool_result
    pair_results, short_of_latest = pool_result.pair_results, ()
    expected = {(s.stat_var, s.role_tuple) for s in plan.served if s.stat_var in members}
    if plan.years == "latest":
        pair_results, short_of_latest = _at_latest_periods(pair_results)
        # Groups that coverage already knew were older are intentionally
        # fetched to find the actual winner, but are not partial failures.
        short_of_latest = tuple(key for key in short_of_latest if key in expected)
        if short_of_latest:
            logger.warning(
                "coverage index and the observations read disagree: %d planned series "
                "held no point at the read's latest period and are not served: %r",
                len(short_of_latest),
                sorted(short_of_latest),
            )
    served_empty = 0
    if plan.served_years is not None:
        # An observation group `read_in_years` keeps can have no point in the served years once the
        # reads cut its rows under the window it elected under, as a continuation's mask
        # cuts estimates the selection's later years supersede. It is served empty.
        in_years = _in_years(pair_results, plan.served_years.years)
        served_empty = len(pair_results) - len(in_years)
        pair_results = in_years
    outcome = replace(
        pool_result,
        pair_results=pair_results,
        unfiltered_empty_pairs=pool_result.unfiltered_empty_pairs + served_empty,
        facet_rejected_pairs=pool_result.facet_rejected_pairs + filter_rejected,
        hard_failed_pairs=pool_result.hard_failed_pairs + undispatchable,
        short_of_latest_pairs=len(short_of_latest),
    )
    requested = (
        max(
            len(series),
            len(pair_results) + len(short_of_latest),
        )
        + filter_rejected
        + undispatchable
    )

    if not outcome.pair_results:
        return _no_pairs_succeeded_omission(
            requested,
            outcome,
            facet_filter=facet_filter,
            elected_mode=elected_mode,
            served_years=None if plan.served_years is None else plan.served_years.years,
        )
    observations, warning = _assemble_pair_series(
        outcome,
        requested,
        sv_dcids,
        obs_entities,
        member_constraints=member_constraints,
        graph=graph,
        target_currency_ref=target_currency_ref,
        facet_filter=facet_filter,
        elected_mode=elected_mode,
    )
    # Restate the headline if the read falls back or finds that a group has no data in the year.
    read_series = outcome.read_series
    counted = served_latest(
        plan,
        {key: read.points for key, read in outcome.pair_results.items()},
        read=read_series,
        as_planned=outcome.pair_results.keys() == expected & read_series,
    )
    if counted is not None:
        observations = observations.stating_served_latest(counted)
    return observations, warning


def _build_observations(
    plan: ReadPlan | None,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None = None,
    scope: BulkScope | None = None,
    sdmx: EngineSdmxClient | None = None,
    deadline: float | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
    rate_cache: RateTableCache | None = None,
    unit_request: IdentityUnitRequest | None = None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None,
    coverage: CoverageSnapshot,
    years: frozenset[int] | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """The preview `_read_observations` reads, with the headline it restates when its plan's
    `latest` read fell back to the newest period across the read (`_restated_headline`)."""
    observations, warning = _read_observations(
        plan,
        sv_dcids,
        obs_entities,
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        facet_filter=facet_filter,
        scope=scope,
        sdmx=sdmx,
        deadline=deadline,
        member_facts=member_facts,
        rate_cache=rate_cache,
        unit_request=unit_request,
        elected=elected,
        coverage=coverage,
        years=years,
    )
    served = observations.served_latest
    if (
        plan is not None
        and served is not None
        and (restated := _restated_headline(plan, served, coverage.index)) is not None
    ):
        observations = observations.stating_headline(restated)
    return observations, warning


def _restated_headline(
    plan: ReadPlan, served: ServedLatest, coverage_index: CoverageIndex
) -> Headline | None:
    """The headline of a `latest` read of `plan` restated for what it served, `served`, or
    None where the headline its plan counted (`retrieval.coverage.answer_headline`) already
    describes it. Its `missing_year` counts the groups the plan reads against what the read
    observed (`ServedLatest.served`, `ServedLatest.read`), dated by the index
    (`retrieval.coverage.latest_missing_year`), as a mint of the Spec states it. A group
    the read did not read keeps the index's dating.

    A read serving its plan's year states the coverage index's headline of that year
    (`retrieval.coverage.headline_from_coverage_index`) without the groups it read and did
    not serve there, which the year's counts leave out.

    A read that served another year, the newest period across the read in place of the
    year its plan elected, states that year and its served groups and role counts, as a
    mint of the Spec serves them, with each unread group that the index dates in
    that year (`retrieval.coverage.latest_unread_at`). Its `recent_years` are the coverage index's counts of that
    year and the two before it."""
    assert plan.roles is not None
    coverage_role = {graph: role for role, graph in plan.roles.role_names.items()}

    def key(stat_var: str, role_tuple: tuple[tuple[str, str], ...]) -> tuple[str, str, str]:
        by_role = {coverage_role.get(role): dcid for role, dcid in role_tuple}
        return (
            stat_var,
            by_role.get("recipient", ABSENT_ENTITY),
            by_role.get("donor", ABSENT_ENTITY),
        )

    latest_read = LatestRead(
        served=series_keys(key(*series) for series in served.served),
        read=None if served.read is None else series_keys(key(*series) for series in served.read),
    )
    counted_by = partial(
        headline_from_coverage_index,
        coverage_index,
        variables=plan.members,
        bound=plan.roles.bound,
        role_dcid_by_coverage_role=plan.roles.role_names,
        date_request=None,
        excluded=coverage_exclusions(plan),
    )
    planned = answer_headline(plan, coverage_index, date_request=None)
    missing = latest_missing_year(plan, coverage_index, year=served.year, latest_read=latest_read)
    if planned is not None and planned.year == served.year:
        elected = latest_election(plan, plan.years)
        restated = counted_by(
            served=counted_rows(plan, elected), elected=elected, latest_read=latest_read
        )
        if restated is not None:
            restated = restated.model_copy(update={"missing_year": missing})
            return None if restated == planned else restated
    recent: list[HeadlineYear] = []
    for year in range(served.year, served.year - 3, -1):
        at_year = counted_by(served=held_rows(plan), first_year=year, last_year=year)
        if at_year is not None and at_year.recent_years[0].year == year:
            recent.append(at_year.recent_years[0])
        else:
            recent.append(HeadlineYear(year=year, observations=0, series=0, role_counts={}))
    # An observation group the read did not read has the served year as the index dates it there.
    unread = latest_unread_at(plan, coverage_index, year=served.year, latest_read=latest_read)
    role_counts = dict(served.role_counts)
    if unread:
        graph_roles = set(plan.roles.role_names.values())
        by_role: dict[str, set[str]] = {}
        for _stat_var, role_tuple in served.served:
            for role, dcid in role_tuple:
                if role in graph_roles and dcid != ABSENT_ENTITY:
                    by_role.setdefault(role, set()).add(dcid)
        for _variable, *dcids in unread:
            for index_role, dcid in zip(("recipient", "donor"), dcids, strict=True):
                role = plan.roles.role_names.get(index_role)
                if role is not None and dcid != ABSENT_ENTITY:
                    by_role.setdefault(role, set()).add(dcid)
        role_counts = {role: len(dcids) for role, dcids in by_role.items()}
    return Headline(
        year=served.year,
        year_named=False,
        observations=served.series + len(unread),
        series=served.series + len(unread),
        role_counts=role_counts,
        recent_years=recent,
        missing_year=missing,
    )


def _read_observations(
    plan: ReadPlan | None,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None = None,
    scope: BulkScope | None = None,
    sdmx: EngineSdmxClient | None = None,
    deadline: float | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
    rate_cache: RateTableCache | None = None,
    unit_request: IdentityUnitRequest | None = None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None,
    coverage: CoverageSnapshot,
    years: frozenset[int] | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Fetch a resolved query's observation preview from its read plan. Every path returns
    `SpecObservations`; omissions include a reason code, which matches any accompanying
    warning.

    `plan` is resolve's read plan (`retrieval.read_plan`): the antichain-minimal members the
    preview reads, the years it reads, and the facets it serves per group or in bulk. The
    preview reads `plan.members` among `sv_dcids`, and elects nothing the plan did not. The
    preview mode rule picks the read (`_preview_mode`). A scope-defaulted plan with `scope`
    reads one facet across every place (`_bulk_scope_dispatch`). A bulk role plan reads its facet across every pair
    (`_role_bearing_bulk_dispatch`, which needs `sdmx`). A pair plan reads each observation group
    it serves (`_fetch_pair_observations`, which needs the materialise clients and returns
    `OBSERVATIONS_CLIENTS_UNAVAILABLE` without a warning when they are missing). An answer
    without a plan read no facets: its preview returns `OBSERVATIONS_NOTHING_TO_PROBE`, or for
    a role-bearing product over the pair cap `OBSERVATIONS_PREVIEW_TOO_LARGE`.

    `obs_entities` maps declared roles to confirmed entity dcids. Missing statistical variables or
    entities return `OBSERVATIONS_NOTHING_TO_PROBE` without a warning. `facet_filter` tests
    provenance, measurement method, or unit; the plan is already narrowed to it, and it
    classifies empty reads as no matching source. `deadline` is passed to upstream reads. A
    read past it raises `TimeoutError`. `member_facts` supplies row labels, declared
    roles and each member's `statType`, for the unit a row with none is in
    (`_stated_units`). `rate_cache` shares conversion tables across pair reads.

    `unit_request` and `elected` convert the plan's groups on the pair path, whose
    plan the caller narrows to the elected units, and the read's points on both bulk paths
    (`_bulk_unit`), which narrow the plan to the elected native units when nothing needs
    converting.
    `coverage` supplies the index role-bearing materialisation reads.

    `years`, where set, are the years the preview reads rows in, a composite component's
    served years (`scope.composite.component_preview`). The plan reads a range or every
    date, and `read_plan.read_in_years` narrows it to the span of those years while every
    election keeps the window it elected under (`plan_series.ServedYears`). A pair read
    elects and collapses each observation group under that window, keeps its rows in the span, and
    keeps its points in the years (`_fetch_pair_observations`). A bulk role read narrows
    its plan once `_bulk_unit` has elected under the plan's years, lists the years
    alone to SDMX, and ranks and cuts its facets over coverage in the window
    (`bulk_role_series._served_pairs`). The counts follow the span of the served years and
    are exact when the served years are contiguous: a bulk read's population and unread row
    counts and its fixed-order pair choice, and a pair read's `total_rows`, also count
    rows of the span's other years. After the nothing-to-probe checks, a plan whose years
    contain none of them, or a pair plan with no group that has a point in them,
    returns `OBSERVATIONS_NO_POINTS` with no read. A scope-defaulted read serves one latest
    point per place, which served years cannot narrow, so it refuses
    `OBSERVATIONS_PROBE_FAILED` with a warning and an error log (`_scope_read_in_years`).
    None reads the plan's years.
    """
    if not sv_dcids or not obs_entities:
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: no confirmed "
                "StatVar or no entity was resolved to observe.",
            ),
            None,
        )
    role_bearing = "observationAbout" not in obs_entities
    member_constraints: Mapping[str, Mapping[str, str]] = {
        sv: mf.read_constraints() for sv, mf in (member_facts or {}).items()
    }
    stated_units = _stated_units(sv_dcids, member_facts)
    # A planned read names the members it reads. An answer without a plan names the members
    # its resolver elected.
    if plan is not None:
        requested = set(sv_dcids)
        sv_dcids = [sv for sv in plan.members if sv in requested]
    pairs = (
        _role_bearing_pairs(sv_dcids, obs_entities)
        if role_bearing
        else _standard_pairs(sv_dcids, obs_entities.get("observationAbout", ()))
    )
    if not pairs:
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: no (stat_var, "
                "entity) pair could be built from the resolved members and "
                "entities.",
            ),
            None,
        )
    if years is not None and not role_bearing and _places_defaulted(plan, scope):
        return _scope_read_in_years(years)
    narrowed = plan
    if years is not None and plan is not None:
        narrowed = read_in_years(plan, years)
        if narrowed is None:
            return _no_points_in_years(years)
        if isinstance(narrowed, PairPlan) and not narrowed.series:
            assert narrowed.served_years is not None  # `read_in_years`
            return no_points_in_served_years(
                narrowed.served_years.years, dispatched=0, empty=0
            ), None
    mode = _preview_mode(
        narrowed, sv_dcids, role_bearing=role_bearing, scope=scope, bound_pairs=len(pairs)
    )
    if mode is PreviewMode.SCOPE_BULK:
        assert isinstance(plan, PairPlan) and scope is not None  # `_preview_mode`
        return _bulk_scope_dispatch(
            plan,
            sv_dcids,
            obs_entities,
            scope=scope,
            graph=graph,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            facet_filter=facet_filter,
            unit_request=unit_request,
            elected=elected,
            member_constraints=member_constraints,
            stated_units=stated_units,
            deadline=deadline,
        )
    if mode is PreviewMode.ROLE_BULK:
        return _role_bearing_bulk_dispatch(
            plan,
            sv_dcids,
            obs_entities,
            pairs,
            sdmx=sdmx,
            graph=graph,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            facet_filter=facet_filter,
            unit_request=unit_request,
            elected=elected,
            member_constraints=member_constraints,
            stated_units=stated_units,
            deadline=deadline,
            years=years,
        )
    plan = narrowed
    if not isinstance(plan, PairPlan):
        # Every resolver that reads facets plans its read. An answer without a plan read none.
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: the answer read no facets "
                "to plan its series from.",
            ),
            None,
        )
    if materialise_graph is None or materialise_sdmx is None:
        # Missing clients are not an upstream failure. Avoid a false probe-failed warning.
        logger.info(
            "observations fetch skipped for sv_dcids=%r entities=%r: no materialise "
            "graph/sdmx client was supplied; returning no observations",
            sv_dcids,
            obs_entities,
        )
        return (
            omitted_observations(
                OBSERVATIONS_CLIENTS_UNAVAILABLE,
                "the observation preview was not fetched: no materialise "
                "graph/sdmx client was supplied.",
            ),
            None,
        )
    if mode is PreviewMode.TOO_LARGE:
        return _series_too_large(len(_dispatched_series(plan, sv_dcids)), sv_dcids, obs_entities)
    return _fetch_pair_observations(
        plan,
        sv_dcids,
        obs_entities,
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        facet_filter=facet_filter,
        deadline=deadline,
        member_facts=member_facts,
        rate_cache=rate_cache,
        unit_request=unit_request,
        elected=elected,
        coverage=coverage,
        member_constraints=member_constraints,
    )
