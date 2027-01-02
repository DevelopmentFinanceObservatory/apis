"""Fetch role-bearing previews when the pair product exceeds the per-pair cap.

The read plan names one facet, the facets continuing it past its last year, and its years. When the
rows fit `role_bulk_rank_max_rows`, one call reads every observation group and ranks them
(`ranked`). Above that, or converting into each entity's currency, it reads only
`role_bulk_series_max` pairs chosen from coverage (`fixed`), since a population can reach 1.6M
pairs. A `latest` read serves one period for the whole read.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_NO_DISPATCHABLE_FACET,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_SERIES_TRUNCATED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.terms.vocab import (
    PreviewOrder,
)
from dfo_apis.search.render.observations import (
    SeriesRead,
    assemble_role_bulk,
    fixed_selection,
    member_year_order,
    role_bulk_order,
    role_bulk_shown,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import (
    EngineSdmxClient,
    RoleTimePeriod,
    RoleTuple,
    official_role_series,
)
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_apis.search.retrieval.plans.facet_election import (
    RoleBulkCandidate,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    YearBounds,
    kept_points,
    opt_in,
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    served_latest,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_lost_read
from dfo_apis.search.runtime.errors import (
    READ_DEADLINE_ERRORS,
    UPSTREAM_READ_ERRORS,
    GraphInfraError,
    RoleNotDeclaredError,
    RoleSignatureError,
)
from dfo_apis.search.runtime.observation_settings import (
    observation_settings,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.datacommons.sdmx.results import is_observed
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.source_facts.member_folds import status_of
from dfo_data_tools.materialise.frames.facet_collapse import (
    CollapseCell,
    FacetRank,
    FacetRankStats,
    facet_rank,
    keep_mask,
)
from dfo_data_tools.materialise.vocabulary.window import latest_period
from search.engine.region.facets import candidate_facet_refs
from search.engine.region.observations.bulk_conversion import (
    BulkConversion,
    ConvertedPairs,
    conversion_failed_omission,
    convert_pairs,
    left_out_omission,
    left_out_warning,
)
from search.engine.region.observations.party_totals import (
    CoverageRead,
    KeptYears,
    LeftOutTotals,
    holds_declared_total,
    sampled_cut,
    without_party_totals,
)
from search.engine.region.observations.served_years import no_points_in_served_years
from search.engine.region.result import FacetAxisFilter

logger = logging.getLogger(__name__)

type _RoleRows = Mapping[str, Mapping[RoleTuple, Sequence[Facet]]]

# Bulk requests can hit role or facet limits that the bounded confirm read avoids.
_FETCH_FAILURE_EXCEPTIONS = (
    GraphInfraError,
    RoleNotDeclaredError,
    RoleSignatureError,
    SdmxCapExceededError,
)


def _bulk_fetch_timed_out(
    sv_dcids: list[str], where: str, facet_id: str | None = None
) -> tuple[SpecObservations, Warning]:
    logger.warning(
        "bulk role-keyed %s read for sv_dcids=%r%s crossed the request deadline; "
        "delivering no observations",
        where,
        sv_dcids,
        f" facet_id={facet_id!r}" if facet_id is not None else "",
        exc_info=True,
    )
    _message = (
        "the bulk observation fetch for a role-bearing destination set did not finish "
        "before the request deadline; coverage stands, series were not populated."
    )
    return (
        omitted_observations(OBSERVATIONS_TIMED_OUT, _message),
        Warning(code=OBSERVATIONS_TIMED_OUT, severity="warn", message=_message),
    )


def _points_from_facets(facets: list[Facet]) -> list[tuple[str, float | None]]:
    """Points with an observation (`is_observed`), the rule a mint drops a row by."""
    return [
        (d, v) for f in facets for d, v in zip(f.dates, f.values, strict=True) if is_observed(v)
    ]


_Point = tuple[str, float | None, str]
_PairRows = dict[tuple[str, RoleTuple], list[_Point]]


def _pair_rows(
    sv: str, facets: list[Facet], *, plan: BulkPlan, include: frozenset[str] | None
) -> list[_Point]:
    """The observed points of one pair under the facets that can serve it.

    `include` judges each point by the source and method its rows state, before continuation or
    collapse, as a mint does. None keeps every point, for a `latest` read.
    """
    serving = {*plan.selected.get(sv, ()), *plan.continuing}
    points: list[_Point] = []
    for f in facets:
        if f.facet_id not in serving:
            continue
        observed = _points_from_facets([f])
        if include is not None:
            kept = set(kept_points(f, (date for date, _value in observed), include=include))
            observed = [(date, value) for date, value in observed if date in kept]
        points.extend((date, value, f.facet_id) for date, value in observed)
    return points


class _Served(NamedTuple):
    points: dict[tuple[str, RoleTuple], list[tuple[str, float | None]]]
    stated: dict[tuple[str, RoleTuple], dict[str, str]]
    estimated: frozenset[tuple[str, RoleTuple]]


def _within_years(served: _Served, years: frozenset[int]) -> _Served:
    points = {
        pair: kept
        for pair, held in served.points.items()
        if (kept := [p for p in held if year_of(p[0]) in years])
    }
    return _Served(
        points=points,
        stated={pair: refs for pair, refs in served.stated.items() if pair in points},
        estimated=served.estimated & points.keys(),
    )


def _served_pairs(
    plan: BulkPlan,
    rows: Mapping[tuple[str, RoleTuple], list[_Point]],
    *,
    ranked_by_series: Collection[str],
    estimated: frozenset[str],
    fell_back: Collection[str] = (),
) -> _Served:
    """The points each pair serves, as a mint of its member keeps its rows.

    Selected facets come first, then continuing facets past their last point, then collapse across
    pairs. Facet ranks count the member's rows across all its pairs from coverage, so the winner
    does not depend on which pairs were fetched, except where conversion ranks each observation
    group alone. Under `latest`, `rows` arrive already cut to each member's period. A plan
    `read_in_years` narrowed still ranks and cuts over the whole window, as a mint of a composite's
    component does. Refs and the estimate flag read only the served points.
    """
    kept_by_sv: dict[str, list[tuple[RoleTuple, _Point]]] = {}
    members = {sv for sv, _role_tuple in rows}
    ends = {sv: plan.selected_ends(sv) for sv in members} if plan.served_years else {}
    for (sv, role_tuple), points in rows.items():
        ids = frozenset(plan.selected.get(sv, ()))
        selected = [point for point in points if point[2] in ids]
        last = max((point[0] for point in selected), default=None)
        end = ends.get(sv, {}).get(role_tuple)
        kept = [
            *selected,
            *(
                p
                for p in points
                if p[2] not in ids and (last is None or p[0] > last) and _after(p[0], end)
            ),
        ]
        kept_by_sv.setdefault(sv, []).extend((role_tuple, point) for point in kept)
    served: dict[tuple[str, RoleTuple], list[_Point]] = {}
    for sv, entries in kept_by_sv.items():
        cells = [
            _collapse_cell(sv, role_tuple, point, plan.candidates) for role_tuple, point in entries
        ]
        facet_ids = {point[2] for _rt, point in entries}
        if sv not in ranked_by_series:
            if sv in fell_back:
                year = year_of(entries[0][1][0])
                years: YearBounds = (year, year)
            else:
                years = plan.election_bounds(sv)
            ranks = _member_ranks(plan, sv, facet_ids, years)
            mask = keep_mask(cells, rank_within_series=False, ranks=ranks)
        elif plan.served_years is not None:
            ranked = _series_ranks(plan, sv, facet_ids, plan.election_bounds(sv))
            mask = _series_keep_mask(plan, entries, cells, ranked)
        else:
            mask = keep_mask(cells, rank_within_series=True)
        for (role_tuple, point), keep in zip(entries, mask, strict=True):
            if keep:
                served.setdefault((sv, role_tuple), []).append(point)
    stated: dict[tuple[str, RoleTuple], dict[str, str]] = {}
    for (sv, role_tuple), points in served.items():
        ids = list(dict.fromkeys(point[2] for point in points))
        stating = [i for i in ids if i in plan.selected.get(sv, ())] or ids
        stated[(sv, role_tuple)] = _series_refs([plan.candidates[i] for i in stating])
    return _Served(
        points={pair: [(d, v) for d, v, _f in points] for pair, points in served.items()},
        stated=stated,
        estimated=frozenset(
            pair for pair, points in served.items() if any(p[2] in estimated for p in points)
        ),
    )


def _after(date: str, end: int | None) -> bool:
    """A point with no leading year, or a pair with no end, passes."""
    year = year_of(date)
    return end is None or year is None or year > end


def _series_ranks(
    plan: BulkPlan, sv: str, facet_ids: Collection[str], years: YearBounds
) -> dict[RoleTuple, dict[str | None, FacetRank]]:
    """Collapse ranks per role tuple, counted from coverage at that tuple alone."""
    first, last = years
    selected = plan.selected.get(sv, ())
    held: dict[RoleTuple, dict[str, list[tuple[int, int]]]] = {}
    for facet_id in facet_ids:
        if facet_id not in selected:
            continue
        for c in plan.candidates[facet_id].by_sv.get(sv, ()):
            for role_tuple, by_year in c.pairs.year_counts(first_year=first, last_year=last):
                held.setdefault(role_tuple, {}).setdefault(facet_id, []).extend(by_year)
    if any(facet_id not in selected for facet_id in facet_ids):
        for facet_id, role_tuple, by_year in plan.continued_years(sv, years):
            if facet_id in facet_ids:
                held.setdefault(role_tuple, {}).setdefault(facet_id, []).extend(by_year)
    return {
        role_tuple: {
            facet_id: _rank(
                plan,
                facet_id,
                rows=sum(n for _year, n in by_facet.get(facet_id, ())),
                spans=[(year, year) for year, _n in by_facet.get(facet_id, ())],
            )
            for facet_id in facet_ids
        }
        for role_tuple, by_facet in held.items()
    }


def _series_keep_mask(
    plan: BulkPlan,
    entries: Sequence[tuple[RoleTuple, _Point]],
    cells: Sequence[CollapseCell],
    ranks: Mapping[RoleTuple, Mapping[str | None, FacetRank]],
) -> list[bool]:
    """Collapse within each role tuple, as a mint collapses each observation group independently."""
    by_tuple: dict[RoleTuple, list[int]] = {}
    for index, (role_tuple, _point) in enumerate(entries):
        by_tuple.setdefault(role_tuple, []).append(index)
    mask = [True] * len(entries)
    for role_tuple, indices in by_tuple.items():
        held = ranks.get(role_tuple, {})
        tuple_ranks = {
            facet_id: held.get(facet_id) or _rank(plan, facet_id, rows=0, spans=[])
            for facet_id in {cells[i].facet_id for i in indices}
        }
        kept = keep_mask([cells[i] for i in indices], rank_within_series=False, ranks=tuple_ranks)
        for index, keep in zip(indices, kept, strict=True):
            mask[index] = keep
    return mask


def _member_ranks(
    plan: BulkPlan, sv: str, facet_ids: Collection[str], years: YearBounds
) -> dict[str | None, FacetRank]:
    """Each facet's collapse rank over the rows a mint of `sv` keeps across all its pairs, from
    coverage.

    A continuing facet counts only what continuation keeps, and a facet coverage has no row of ranks
    with none.
    """
    first, last = years
    selected = plan.selected.get(sv, ())
    continued: dict[str, list[tuple[int, int]]] = {}
    if any(facet_id not in selected for facet_id in facet_ids):
        for facet_id, _role_tuple, by_year in plan.continued_years(sv, years):
            continued.setdefault(facet_id, []).extend(by_year)
    ranks: dict[str | None, FacetRank] = {}
    for facet_id in facet_ids:
        if facet_id in selected:
            held = plan.candidates[facet_id].by_sv.get(sv, ())
            rows = sum(c.pairs.n_obs(first_year=first, last_year=last) for c in held)
            spans = [
                span
                for c in held
                if (span := c.pairs.year_span(first_year=first, last_year=last)) is not None
            ]
        else:
            by_year = continued.get(facet_id, [])
            rows = sum(n for _year, n in by_year)
            spans = [(year, year) for year, _n in by_year]
        ranks[facet_id] = _rank(plan, facet_id, rows=rows, spans=spans)
    return ranks


def _rank(
    plan: BulkPlan, facet_id: str | None, *, rows: int, spans: Sequence[tuple[int, int]]
) -> FacetRank:
    candidate = plan.candidates.get(facet_id) if facet_id is not None else None
    return facet_rank(
        FacetRankStats(
            facet_id=facet_id,
            has_period=candidate is not None and candidate.observation_period is not None,
            rows=rows,
            span_years=(
                max(end for _start, end in spans) - min(start for start, _end in spans)
                if spans
                else -1
            ),
        )
    )


def _collapse_cell(
    sv: str, role_tuple: RoleTuple, point: _Point, candidates: Mapping[str, RoleBulkCandidate]
) -> CollapseCell:
    date, _value, facet_id = point
    candidate = candidates[facet_id]
    return CollapseCell(
        variable=sv,
        role_values=tuple(dcid for _role, dcid in role_tuple),
        time_period=date,
        unit=candidate.unit,
        measurement_method=candidate.measurement_method,
        provenance=provenance_axis(candidate),
        observation_period=candidate.observation_period,
        facet_id=facet_id,
    )


def _series_refs(stating: Sequence[RoleBulkCandidate]) -> dict[str, str]:
    """The refs every facet declares alike, so a group served under two methods states no method."""
    refs = [candidate_facet_refs(c) for c in stating]
    if not refs:
        return {}
    return {axis: ref for axis, ref in refs[0].items() if all(r.get(axis) == ref for r in refs)}


def _preview_pairs(
    plan: BulkPlan,
    limit: int,
    *,
    member_year: Callable[[str], int | None],
    skip: Callable[[str, RoleTuple], bool] | None = None,
) -> list[tuple[tuple[str, RoleTuple], int]]:
    """The first `limit` pairs with data in their member's years, with their observation counts.

    Variables go newest year first and are taken round-robin, reading lazily so the population
    beyond the preview is never materialised. Pairs `skip` names are passed over.
    """
    columns: list[list[tuple[tuple[str, RoleTuple], int]]] = []
    ordered = member_year_order({sv: member_year(sv) for sv in plan.served_members})
    for sv in ordered[:limit]:
        first_year, last_year = plan.member_years(sv)
        counted: dict[RoleTuple, int] = {}
        if plan.merges:
            counted.update(plan.counted_pairs[sv])
        else:
            head = limit if skip is None else limit * _SKIP_HEADROOM
            for c in plan.served_candidates(sv):
                for role_tuple, n_obs in c.pairs.head(
                    head, first_year=first_year, last_year=last_year, with_data=True
                ):
                    counted.setdefault(role_tuple, n_obs)
        kept = (
            sorted(counted.items())
            if skip is None
            else [(rt, n) for rt, n in sorted(counted.items()) if not skip(sv, rt)]
        )
        columns.append([((sv, rt), n) for rt, n in kept[:limit]])
    return fixed_selection(columns, limit)


_SKIP_HEADROOM = 4
"""How many times its tuple limit a `StatVar` reads when totals are passed over, so it can
still fill its column.
"""


def _declared_total(
    plan: BulkPlan, left_out: LeftOutTotals, sv: str, role_tuple: RoleTuple
) -> bool:
    cut = left_out.cut([role_tuple])
    return cut is not None and holds_declared_total(
        role_tuple, cut, provenances={c.provenance_id for c in plan.served_candidates(sv)}
    )


def _newest_year_with_data(plan: BulkPlan, sv: str) -> int | None:
    """The year the Datasets observations door orders a snapshot's statistical variables by."""
    first_year, last_year = plan.member_years(sv)
    spans = (
        c.pairs.year_span(first_year=first_year, last_year=last_year)
        for c in plan.served_candidates(sv)
    )
    return max((span[1] for span in spans if span is not None), default=None)


def _population_pairs(plan: BulkPlan) -> list[tuple[tuple[str, RoleTuple], int]]:
    if plan.merges:
        return [
            ((sv, role_tuple), n_obs)
            for sv, counts in plan.counted_pairs.items()
            for role_tuple, n_obs in counts.items()
        ]
    pairs: dict[tuple[str, RoleTuple], int] = {}
    for sv, c, (first_year, last_year) in plan.member_pairs():
        n_with_data = c.pairs.n_with_data(first_year=first_year, last_year=last_year)
        for role_tuple, n_obs in c.pairs.head(
            n_with_data, first_year=first_year, last_year=last_year, with_data=True
        ):
            pairs.setdefault((sv, role_tuple), n_obs)
    return list(pairs.items())


@dataclass(frozen=True)
class _RoleBulkFetchPlan:
    """The pairs `_bulk_role_series` dispatches and how it chose them (`order`).

    `total_population` counts one observation group per role tuple with data in its member's years,
    and `population_n_obs` is the row count `order` was gated on.
    """

    to_fetch: list[tuple[str, RoleTuple]]
    facet_svs: list[str]
    entities_for_series: Mapping[str, Sequence[str]]
    total_population: int
    population_n_obs: int
    preview_n_obs: int
    order: PreviewOrder
    # None where coverage did not decide the cut.
    kept: KeptYears | None = None


def _coverage_kept(
    plan: BulkPlan, left_out: LeftOutTotals, coverage: CoverageIndex
) -> KeptYears | None:
    """The cut a build makes of `plan`'s population, read from coverage.

    None where the plan has no roles or the cut is not decided.
    """
    if plan.roles is None:
        return None
    reads: dict[str, CoverageRead] = {}
    rows = 0
    for sv in plan.served_members:
        first, last = plan.member_years(sv)
        candidates = plan.served_candidates(sv)
        rows += sum(c.pair_count for c in candidates)
        facets = frozenset(c.facet_id for c in candidates)
        reads[sv] = CoverageRead(
            facets=facets,
            first_year=first,
            last_year=last,
            continuing=facets & frozenset(plan.continuing) - frozenset(plan.selected.get(sv, ())),
        )
    return sampled_cut(
        coverage,
        reads,
        bound=plan.roles.bound,
        role_names=plan.roles.role_names,
        left_out=left_out,
        include=opt_in(plan.years),
        estimated_rows=rows,
    )


def _plan_role_bulk_fetch(
    plan: BulkPlan,
    *,
    converts_to_role_currency: bool = False,
    left_out: LeftOutTotals | None = None,
    converted: bool = False,
    coverage: CoverageIndex | None = None,
) -> _RoleBulkFetchPlan:
    """Choose the pairs to read from the coverage-confirmed population.

    `ranked` filters on the bound roles, or, when there are none, on the narrowest common role,
    since SDMX refuses a read with no entity filter. `fixed` picks pairs and filters on every role.
    With `left_out` it applies the build's cut from coverage, and where coverage cannot decide it
    (as under conversion, which a build applies before its cut) it passes over declared-total pairs.
    """
    order = role_bulk_order(
        rows=plan.observation_count, converts_to_role_currency=converts_to_role_currency
    )
    population = plan.population
    ranked = order == "ranked"
    kept = None
    if left_out is not None and not ranked:
        if converted:
            logger.info(
                "party totals of a sampled preview of %s drop whole: a unit conversion runs "
                "before the cut",
                sorted(
                    {
                        str(c.provenance_id)
                        for sv in plan.served_members
                        for c in plan.served_candidates(sv)
                    }
                ),
            )
        elif coverage is None:
            logger.info(
                "party totals of a sampled preview of %s drop whole: no coverage index to "
                "decide them",
                sorted(plan.served_members),
            )
        else:
            kept = _coverage_kept(plan, left_out, coverage)
    skip: Callable[[str, RoleTuple], bool] | None = None
    if kept is not None:
        decided = kept

        skip = decided.emptied
    elif left_out is not None:
        skip = partial(_declared_total, plan, left_out)
    preview = (
        _population_pairs(plan)
        if ranked
        else _preview_pairs(
            plan,
            observation_settings().role_bulk_series_max,
            member_year=lambda sv: _newest_year_with_data(plan, sv),
            skip=skip,
        )
    )
    to_fetch = [pair for pair, _n_obs in preview]
    facet_svs = list(dict.fromkeys(sv for sv, _role_tuple in to_fetch))
    open_roles = (
        {name for role, name in plan.roles.role_names.items() if role not in plan.roles.bound}
        if ranked and plan.roles is not None
        else set()
    )
    narrowed_entities: dict[str, list[str]] = {}
    for _sv, role_tuple in to_fetch:
        for role, dcid in role_tuple:
            if role not in open_roles:
                narrowed_entities.setdefault(role, []).append(dcid)
    entities_for_series: Mapping[str, Sequence[str]] = {
        role: sorted(set(dcids)) for role, dcids in narrowed_entities.items()
    }
    if not entities_for_series and to_fetch:
        entities_for_series = _narrowest_common_role(to_fetch)
    if kept is None:
        population_n_obs = plan.observation_count
        preview_n_obs = sum(n_obs for _pair, n_obs in preview)
    else:
        # The counts are the cut's, so the groups it empties and the rows it leaves out go.
        population -= kept.emptied_groups()
        population_n_obs = plan.observation_count - kept.lost_rows()
        preview_n_obs = sum(n_obs - kept.lost(*pair) for pair, n_obs in preview)
    return _RoleBulkFetchPlan(
        to_fetch=to_fetch,
        facet_svs=facet_svs,
        entities_for_series=entities_for_series,
        total_population=population,
        population_n_obs=population_n_obs,
        preview_n_obs=preview_n_obs,
        order=order,
        kept=kept,
    )


def _narrowest_common_role(to_fetch: Sequence[tuple[str, RoleTuple]]) -> dict[str, list[str]]:
    """The read filter when every role is open: the common role with the fewest distinct dcids.

    Filtering on a role some pairs lack drops their rows, so raises `ValueError` when none is
    common.
    """
    dcids_by_role: dict[str, set[str]] = {}
    for _sv, role_tuple in to_fetch:
        for role, dcid in role_tuple:
            dcids_by_role.setdefault(role, set()).add(dcid)
    common = set(dcids_by_role)
    for _sv, role_tuple in to_fetch:
        common &= {role for role, _dcid in role_tuple}
    if not common:
        raise ValueError(f"no role is common to every dispatched pair: {to_fetch[:5]!r}")
    role = min(common, key=lambda r: (len(dcids_by_role[r]), r))
    return {role: sorted(dcids_by_role[role])}


_TRUNCATED_ORDER = {
    "ranked": "the most recent and largest first",
    "fixed": "a fixed selection, newest year first across variables, not ranked by value",
}


def _assemble_role_bulk_series(
    stated: Mapping[tuple[str, RoleTuple], Mapping[str, str]],
    plan: _RoleBulkFetchPlan,
    pair_points: Mapping[tuple[str, RoleTuple], list[tuple[str, float | None]]],
    *,
    member_constraints: Mapping[str, Mapping[str, str]] | None,
    stated_units: Mapping[str, str],
    graph: EngineGraphClient,
    converted: ConvertedPairs | None = None,
    target_unit_ref: str | None = None,
    estimated: frozenset[tuple[str, RoleTuple]] = frozenset(),
    served_years: frozenset[int] | None = None,
    left_out: LeftOutTotals | None = None,
    whole: bool = False,
) -> tuple[SpecObservations, Warning | None]:
    """Build observation groups from the dispatched pairs and return any warning.

    Converted units are omitted for conversion into each entity's currency. `total_obs` adds the
    unread coverage counts, so no second SDMX read is needed. `left_out` first drops party totals,
    by the frame's cut when the read is `whole`, else every declared total.
    """
    if left_out is not None and pair_points:
        pair_points, plan = _without_party_totals(
            pair_points, plan, stated=stated, left_out=left_out, whole=whole
        )
    if not pair_points and converted is not None and converted.leaves_out:
        return left_out_omission(converted)
    if not pair_points and served_years is not None:
        dispatched = len(plan.to_fetch)
        return (
            no_points_in_served_years(served_years, dispatched=dispatched, empty=dispatched),
            None,
        )
    if not pair_points:
        return (
            omitted_observations(
                OBSERVATIONS_NO_POINTS,
                f"the bulk observation fetch for a role-bearing destination set returned "
                f"no rows for any of the {len(plan.to_fetch)} (stat_var, role_tuple) "
                "pairs dispatched for this facet.",
                dispatched=len(plan.to_fetch),
                empty=len(plan.to_fetch),
            ),
            None,
        )

    conversions = converted.conversions if converted is not None else {}
    reads = {
        pair: SeriesRead(
            points=sorted(points, key=lambda p: p[0]),
            total_rows=len(points),
            facets=dict(stated.get(pair, {})),
            conversion=conversions.get(pair),
            holds_estimates=pair in estimated,
        )
        for pair, points in pair_points.items()
    }
    observations = assemble_role_bulk(
        reads,
        label_source=graph,
        on_names_unread=partial(note_lost_read, "preview names", beside=True),
        index=get_index(),
        member_constraints=member_constraints or {},
        stated_units=stated_units,
        order=plan.order,
        unread_obs=plan.population_n_obs - plan.preview_n_obs,
        total_series=plan.total_population,
        target_currency_ref=target_unit_ref,
    )

    shown = len(role_bulk_shown(reads, order=plan.order))
    total_confirmed = plan.total_population
    warn: Warning | None = None
    if shown < total_confirmed:
        warn = Warning(
            code=OBSERVATIONS_SERIES_TRUNCATED,
            severity="warn",
            message=(
                f"showing {shown} of {total_confirmed} confirmed series "
                f"({_TRUNCATED_ORDER[plan.order]}); the rest are not shown."
            ),
            params={"shown": shown, "total": total_confirmed, "order": plan.order},
        )
    return observations, left_out_warning(converted, also=warn)


def _without_party_totals(
    pair_points: Mapping[tuple[str, RoleTuple], list[tuple[str, float | None]]],
    plan: _RoleBulkFetchPlan,
    *,
    stated: Mapping[tuple[str, RoleTuple], Mapping[str, str]],
    left_out: LeftOutTotals,
    whole: bool,
) -> tuple[dict[tuple[str, RoleTuple], list[tuple[str, float | None]]], _RoleBulkFetchPlan]:
    """`pair_points` less what a build leaves out, and `plan` recounted for a `whole` read."""
    cut = left_out.cut([role_tuple for _sv, role_tuple in pair_points])
    if cut is None:
        return dict(pair_points), plan
    if not whole and (decided := plan.kept) is not None:
        return {
            pair: kept
            for pair, points in pair_points.items()
            if (kept := decided.points(*pair, points)) is not None
        }, plan
    reads = {
        pair: SeriesRead(points=points, total_rows=len(points), facets=dict(stated.get(pair, {})))
        for pair, points in pair_points.items()
    }
    kept = without_party_totals(reads, cut, whole=whole)
    lost = sum(len(points) for points in pair_points.values()) - sum(
        read.total_rows for read in kept.values()
    )
    if whole:
        plan = replace(
            plan,
            total_population=plan.total_population - (len(reads) - len(kept)),
            population_n_obs=plan.population_n_obs - lost,
            preview_n_obs=plan.preview_n_obs - lost,
        )
    return {pair: list(read.points) for pair, read in kept.items()}, plan


def _bulk_role_series(
    plan: BulkPlan,
    sv_dcids: list[str],
    *,
    sdmx: EngineSdmxClient,
    graph: EngineGraphClient,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    deadline: float | None = None,
    member_constraints: Mapping[str, Mapping[str, str]] | None = None,
    stated_units: Mapping[str, str],
    conversion: BulkConversion | None = None,
    left_out: LeftOutTotals | None = None,
    coverage: CoverageIndex | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Serve `plan`'s elected facet across its pairs in bulk, converting and assembling.

    The read elects nothing. Read failures return an omitted payload with a warning, so coverage
    stays valid, and a crossed deadline bypasses 503 escalation. A variable the origin catalogue
    places upstream raises `UpstreamVariableRoutedToSdmx`. `latest` serves one period: when no
    dispatched pair has the elected year, `ranked` re-reads every member over the bound roles and
    only then falls back to the newest period, while `fixed` serves nothing.
    """
    best = plan.elected
    if best is None:
        if facet_filter:
            _message = "no observations available from the requested source(s)."
            return (
                omitted_observations(OBSERVATIONS_NO_MATCHING_SOURCE, _message),
                Warning(code=OBSERVATIONS_NO_MATCHING_SOURCE, severity="warn", message=_message),
            )
        _message = (
            "the observation preview was not fetched: no source across the "
            "role-bearing destination set could be dispatched as a single facet."
        )
        return (
            omitted_observations(OBSERVATIONS_NO_DISPATCHABLE_FACET, _message),
            Warning(code=OBSERVATIONS_NO_DISPATCHABLE_FACET, severity="warn", message=_message),
        )

    started = time.monotonic()
    fetch_plan = _plan_role_bulk_fetch(
        plan,
        converts_to_role_currency=conversion is not None and conversion.target_unit_ref is None,
        left_out=left_out,
        converted=conversion is not None,
        coverage=coverage,
    )
    try:
        if not fetch_plan.to_fetch:
            # No pair to read, and SDMX refuses a read with no entity filter.
            return _assemble_role_bulk_series(
                {},
                fetch_plan,
                {},
                member_constraints=member_constraints,
                stated_units=stated_units,
                graph=graph,
                served_years=None if plan.served_years is None else plan.served_years.years,
            )
        return _read_and_assemble(
            plan,
            fetch_plan,
            best,
            sv_dcids,
            sdmx=sdmx,
            graph=graph,
            deadline=deadline,
            member_constraints=member_constraints,
            stated_units=stated_units,
            conversion=conversion,
            left_out=left_out,
        )
    finally:
        logger.info(
            "bulk role read for sv_dcids=%r facet_id=%r: %d rows by coverage against a gate "
            "of %d, order=%s, %d pairs dispatched, %.3fs",
            sv_dcids,
            best.facet_id,
            fetch_plan.population_n_obs,
            observation_settings().role_bulk_rank_max_rows,
            fetch_plan.order,
            len(fetch_plan.to_fetch),
            time.monotonic() - started,
        )


def _read_and_assemble(
    plan: BulkPlan,
    fetch_plan: _RoleBulkFetchPlan,
    best: RoleBulkCandidate,
    sv_dcids: list[str],
    *,
    sdmx: EngineSdmxClient,
    graph: EngineGraphClient,
    deadline: float | None,
    member_constraints: Mapping[str, Mapping[str, str]] | None,
    stated_units: Mapping[str, str],
    conversion: BulkConversion | None,
    left_out: LeftOutTotals | None = None,
) -> tuple[SpecObservations, Warning | None]:
    latest = plan.years == "latest"
    include = None if latest else opt_in(plan.years)
    # A dispatched pair names every role its variable declares, so rows match on the full role
    # tuple.
    dispatched_pairs = set(fetch_plan.to_fetch)

    def read(
        variables: Sequence[str],
        time_period: RoleTimePeriod,
        entities: Mapping[str, Sequence[str]] = fetch_plan.entities_for_series,
    ) -> _RoleRows:
        # A widened or fallback read keeps every pair returned, so left-out providers' rows go here
        # first.
        return official_role_series(
            sdmx.role_series(
                variables=variables,
                entities=entities,
                facet_ids={*plan.served_facet_ids, *plan.continuing},
                time_period=time_period,
                max_rows=settings().sdmx_max_rows,
                max_bytes=settings().sdmx_max_bytes,
                deadline=deadline,
            )
        )

    estimated_ids = frozenset(
        c.facet_id
        for c in (*plan.served_facets, *(plan.candidates[facet_id] for facet_id in plan.continuing))
        if status_of(c.measurement_method, c.provenance_id) == "estimated"
    )

    def pair_rows(rows: _RoleRows, *, every_pair_of: Collection[str] = ()) -> _PairRows:
        """A member in `every_pair_of` reads every pair `rows` has for it that the plan does not
        omit.
        """
        found: _PairRows = {}
        for sv in dict.fromkeys([*fetch_plan.facet_svs, *every_pair_of]):
            for role_tuple, facets in rows.get(sv, {}).items():
                if (sv, role_tuple) not in dispatched_pairs and (
                    sv not in every_pair_of or _omitted(plan, sv, role_tuple)
                ):
                    continue
                if points := _pair_rows(sv, facets, plan=plan, include=include):
                    found[(sv, role_tuple)] = points
        return found

    fell_back: Sequence[str] = ()
    widened: Sequence[str] = ()
    try:
        if latest:
            newest = read(fetch_plan.facet_svs, "LATEST")
            rows = dict(newest)
            pair_points = pair_rows(rows)
            year = _elected_year(plan)
            if year is not None and (lagging := _ending_after(plan, pair_points, year)):
                rows.update(read(lagging, [str(year)]))
                pair_points = pair_rows(rows)
            if year is not None and not _holds_year(pair_points, year):
                without = list(fetch_plan.facet_svs)
                if fetch_plan.order == "ranked":
                    members = list(plan.served_members)
                    entities = _bound_entities(plan, fetch_plan)
                    wider = entities != fetch_plan.entities_for_series or bool(
                        set(members) - set(fetch_plan.facet_svs)
                    )
                    if wider:
                        # A pair the index dated before the year can contain it, so ask again over
                        # the whole bound roles before falling back.
                        at_year = read(members, [str(year)], entities)
                        held = pair_rows(
                            {**rows, **{sv: at_year.get(sv, {}) for sv in members}},
                            every_pair_of=members,
                        )
                        if _holds_year(held, year):
                            widened, pair_points = members, held
                if not widened and fetch_plan.order == "ranked":
                    logger.warning(
                        "coverage index and the bulk role read disagree: %r returned no point "
                        "in the year coverage elects; serving the newest period of the read",
                        without,
                    )
                    # The newest period can sit at a pair the index dated before the year, so read
                    # every member's `LATEST` rows over the whole bound roles, unless the first read
                    # covered them.
                    fell_back = members
                    if wider:
                        newest = read(fell_back, "LATEST", entities)
                    rows.update({sv: newest.get(sv, {}) for sv in fell_back})
                    pair_points = pair_rows(rows, every_pair_of=fell_back)
                elif not widened:
                    # A `fixed` read has only some pairs, and the newest period can sit at one it
                    # did not read.
                    logger.warning(
                        "coverage index and the bulk role read disagree: %r returned no point "
                        "in the year coverage elects; omitting their series",
                        without,
                    )
                    pair_points = {}
        else:
            pair_points = pair_rows(
                read(
                    fetch_plan.facet_svs,
                    list(plan.read_years) if plan.read_years is not None else None,
                )
            )
    except READ_DEADLINE_ERRORS:
        # The narrowed data read crossed this call's shared deadline.
        return _bulk_fetch_timed_out(sv_dcids, "series", facet_id=best.facet_id)
    except _FETCH_FAILURE_EXCEPTIONS:
        logger.warning(
            "bulk role-keyed series read failed for sv_dcids=%r facet_id=%r; "
            "delivering no observations",
            sv_dcids,
            best.facet_id,
            exc_info=True,
        )
        _message = (
            "the bulk observation fetch for a role-bearing destination set "
            "failed; coverage stands, series were not populated."
        )
        return (
            omitted_observations(OBSERVATIONS_BULK_FETCH_FAILED, _message),
            Warning(code=OBSERVATIONS_BULK_FETCH_FAILED, severity="warn", message=_message),
        )

    short: list[tuple[str, RoleTuple]] = []
    if latest:
        at_latest = _at_member_latest(plan, pair_points, undated=fell_back)
        if short := sorted(
            pair for pair in pair_points.keys() - at_latest.keys() if pair[0] not in fell_back
        ):
            # A pair left short means coverage and SDMX disagree, and the truncation warning counts
            # it.
            logger.warning(
                "coverage index and the bulk role read disagree: %d dispatched pairs held "
                "no point at their member's latest period and are not served: %r",
                len(short),
                short,
            )
        pair_points = at_latest
    served = _served_pairs(
        plan,
        pair_points,
        ranked_by_series=(
            {sv for sv in plan.members if conversion.converts_under(sv, best)}
            if conversion is not None
            else ()
        ),
        estimated=estimated_ids,
        fell_back=fell_back,
    )
    if plan.served_years is not None:
        # Keep the served years only after the whole window is masked and collapsed.
        served = _within_years(served, plan.served_years.years)
    converted = None
    if conversion is not None:
        try:
            converted = convert_pairs(served.points, facet=best, conversion=conversion)
        except (*UPSTREAM_READ_ERRORS, TimeoutError) as exc:
            return conversion_failed_omission(exc)
    kept = converted.points if converted is not None else served.points
    if fell_back or widened:
        fetch_plan = replace(
            fetch_plan,
            total_population=len(kept),
            population_n_obs=sum(len(points) for points in kept.values()),
            preview_n_obs=sum(len(points) for points in kept.values()),
        )
    observations, warning = _assemble_role_bulk_series(
        served.stated,
        fetch_plan,
        kept,
        member_constraints=member_constraints,
        stated_units=stated_units,
        graph=graph,
        converted=converted,
        target_unit_ref=conversion.target_unit_ref if conversion is not None else None,
        estimated=served.estimated,
        served_years=None if plan.served_years is None else plan.served_years.years,
        left_out=left_out,
        whole=bool(fell_back or widened) or fetch_plan.order == "ranked",
    )
    # A widened or fallback read covers every observation group. Otherwise the kept pairs are
    # dispatched ones, so equal counts mean all were served, and pairs not dispatched keep the
    # coverage index's dating.
    everything = bool(fell_back or widened)
    read_pairs = None if everything else dispatched_pairs
    as_planned = not everything and len(kept) == len(dispatched_pairs)
    if (counted := served_latest(plan, kept, read=read_pairs, as_planned=as_planned)) is not None:
        observations = observations.stating_served_latest(counted)
    return observations, warning


def _elected_year(plan: BulkPlan) -> int | None:
    return next(iter((plan.elected_years or {}).values()), None)


def _ending_after(plan: BulkPlan, pair_points: _PairRows, year: int) -> list[str]:
    """Members with a `LATEST` row dated after `year`, which must be read again at `year`."""
    after = {
        sv
        for (sv, _role_tuple), points in pair_points.items()
        if any((held := year_of(point[0])) is not None and held > year for point in points)
    }
    return [sv for sv in plan.members if sv in after]


def _omitted(plan: BulkPlan, sv: str, role_tuple: RoleTuple) -> bool:
    return any((sv, role, dcid) in plan.omitted for role, dcid in role_tuple)


def _bound_entities(plan: BulkPlan, fetch_plan: _RoleBulkFetchPlan) -> Mapping[str, Sequence[str]]:
    """The filter of a `ranked` fallback read: every bound entity, not only dated pairs' entities.

    With every role open, the newest period can sit at a pair with no point in the elected year.
    """
    if plan.roles is not None and plan.roles.bound:
        return {
            plan.roles.role_names[role]: sorted(dcids)
            for role, dcids in plan.roles.bound.items()
            if role in plan.roles.role_names
        }
    if pairs := _every_pair(plan):
        return _narrowest_common_role(pairs)
    return fetch_plan.entities_for_series


def _every_pair(plan: BulkPlan) -> list[tuple[str, RoleTuple]]:
    pairs: dict[tuple[str, RoleTuple], None] = {}
    for sv, candidate, _years in plan.member_pairs():
        held = candidate.pairs.n_with_data(first_year=None, last_year=None)
        for role_tuple, _n_obs in candidate.pairs.head(
            held, first_year=None, last_year=None, with_data=True
        ):
            pairs.setdefault((sv, role_tuple), None)
    return list(pairs)


def _holds_year(pair_points: _PairRows, year: int) -> bool:
    return any(year_of(point[0]) == year for points in pair_points.values() for point in points)


def _at_member_latest(
    plan: BulkPlan, pair_points: _PairRows, *, undated: Collection[str] = ()
) -> _PairRows:
    """Keep every member's points at the read's one period, as a mint of the group does.

    A member in `undated` offers its points of any year.
    """
    years = {
        sv: str(year)
        for sv in {sv for sv, _rt in pair_points}
        if (year := plan.member_year(sv)) is not None
    }
    in_year = {
        pair: [
            point for point in points if pair[0] in undated or point[0][:4] == years.get(pair[0])
        ]
        for pair, points in pair_points.items()
    }
    latest = latest_period(point[0] for points in in_year.values() for point in points)
    return {
        pair: kept
        for pair, points in in_year.items()
        if (kept := [point for point in points if point[0] == latest])
    }
