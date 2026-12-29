"""Fetch role-bearing previews when the pair product exceeds the per-pair cap.

The read plan (`plan_kinds.BulkPlan`) names the one facet the read serves, the facets
continuing it past its last year, and its years. One `sdmx.role_series` call reads the
points, and each pair serves a continuing facet's points only after its last elected one
(`_served_pairs`), as a mint of the answer's Spec does. Coverage counts the rows the answer
keeps before any read (`BulkPlan.observation_count`). When they fit `role_bulk_rank_max_rows`, the call
reads every observation group with the open role left unfiltered (or, with every role open, filtered
on the population's values of its narrowest role), and the preview shows the first
`role_bulk_series_max` by `dfo_apis.search.render.observations.series_rank` (`ranked`). Above the gate, or
under a conversion into each entity's currency, the call reads only
`role_bulk_series_max` pairs chosen from coverage, statistical variables newest year first and taken
round-robin (`fixed`), since the full population can reach 1.6M pairs. A range reads the
plan's year list. A `latest` read serves one period for the whole read, in the year the
plan dates it (`BulkPlan.member_year`): the year it elected over the pooled observation groups of every
member, or with none the year of the newest period across the read. It reads each pair's
latest point with SDMX `LATEST`, then reads again, in one read naming that year alone, the
members one of whose pairs ends after it (`_ending_after`), as a mint reads every chunk at
the year. A member with no point in the year serves nothing. A read none of whose pairs
has a point in the elected year (`_holds_year`) falls back under `ranked`, which reads
every member's `LATEST` rows again over the plan's bound roles (`_bound_entities`), the
pairs the index dates before the year included: it serves the newest period among them, as
a mint of the group falls back (`dfo_data_tools.materialise.run.group_generation.GroupRowStreamer`).
Under `fixed` the read has only some pairs, and the newest period can sit at one it did
not read, so the preview is omitted as `OBSERVATIONS_NO_POINTS`. A dispatched pair left
with no point counts as not shown in the truncation warning.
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

# One `role_series` read: each variable's facets by role tuple.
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
    """Return a timed-out omission and warning while preserving coverage.

    `where` names the read in the log and message. `facet_id` identifies the selected facet.
    """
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
    """The date-value points of `facets` that have an observation (`dfo_data_tools.datacommons.sdmx.results.is_observed`),
    the rule a mint drops a row by (`dfo_data_tools.materialise.frames.columnar.survivor_mask`). `role_series`
    parses each row's value by it, so an empty or unparseable value contains none."""
    return [
        (d, v) for f in facets for d, v in zip(f.dates, f.values, strict=True) if is_observed(v)
    ]


_Point = tuple[str, float | None, str]
"""One observed point a bulk read returned: its date, its value and the facet id it is
read under, which the read keeps until it has fixed the points a pair serves."""

_PairRows = dict[tuple[str, RoleTuple], list[_Point]]


def _pair_rows(
    sv: str, facets: list[Facet], *, plan: BulkPlan, include: frozenset[str] | None
) -> list[_Point]:
    """The observed points (`_points_from_facets`) the read returned for one pair of `sv`
    under the facets that can serve it: those the group's selection serves `sv`
    (`BulkPlan.selected`) and those continuing the lead (`BulkPlan.continuing`). A returned
    facet in neither, such as another member's selection, serves nothing here.

    With `include` set, each facet's points exclude those a read opting in to it leaves out
    (`plan_series.kept_points`), judged by the source and method its rows include, as a mint
    masks its rows before it continues or collapses them (`dfo_data_tools.materialise.frames.columnar.
    selected_mask`). None keeps every point, for a `latest` read, whose plan elects a year
    its exclusion filter already serves (`BulkPlan.member_year`)."""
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
    """The points each pair serves, the refs its observation group states, and the pairs with a
    point of an estimated method (`_served_pairs`)."""

    points: dict[tuple[str, RoleTuple], list[tuple[str, float | None]]]
    stated: dict[tuple[str, RoleTuple], dict[str, str]]
    estimated: frozenset[tuple[str, RoleTuple]]


def _within_years(served: _Served, years: frozenset[int]) -> _Served:
    """`served` keeping the points dated in `years`, and the pairs that have one."""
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
    """The points each pair of `rows` serves, as a mint of its member keeps its rows. Under
    `latest` `rows` arrive cut to each member's period (`_at_member_latest`), as a mint cuts
    its rows before it masks or collapses them.

    Each pair keeps its selected facets' points, then those of the facets continuing the
    lead dated after the last of them, or all of theirs where the selection contains none
    (`dfo_data_tools.materialise.frames.columnar.continuation_mask`). Each member's kept points then collapse
    across every pair the read has at once (`dfo_data_tools.materialise.frames.facet_collapse.keep_mask`): on a
    date two facets contest at one pair under one unit, method and provenance, the
    best-ranked facet keeps it, and points of different methods both stay.

    A member in `ranked_by_series`, whose conversion runs arithmetic
    (`BulkConversion.converts_under`), ranks each facet over its points at the pair alone,
    as a mint ranks within each observation group then (`dfo_data_tools.materialise.run.served_rows.convert_by_series`).
    the read has every point of a pair it reads. Any other member ranks each facet over
    the rows a mint of the member keeps of it across all its pairs, counted from coverage
    (`_member_ranks`), so the winner does not depend on which pairs the read fetched. A
    member in `fell_back` serves its newest period in place of the year coverage elected,
    and ranks over coverage in that period's year.

    A plan `read_in_years` narrowed reads the years it serves alone, while a mint of a
    composite's component masks and collapses the rows of the component's whole window
    before it keeps those years. Every rank and cut then reads that window from coverage
    (`BulkPlan.election_bounds`): a continuing facet's points count only after the
    selected facets' last year in it (`BulkPlan.selected_ends`), and a member in
    `ranked_by_series` ranks each facet over its coverage at the pair (`_series_ranks`).

    An observation group states the refs its pair's served facets share (`_series_refs`): the selected
    facets with a served point, else the continuing ones. A pair has estimates when a
    served point comes from one of the `estimated` facet ids. Refs and the flag read only
    the points served, so a point the period cut or the collapse drops shapes neither."""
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
    """Whether a point dated `date` falls after `end`, the selected facets' last year at
    its pair (`BulkPlan.selected_ends`). A point with no leading year, or a pair with no
    end, passes."""
    year = year_of(date)
    return end is None or year is None or year > end


def _series_ranks(
    plan: BulkPlan, sv: str, facet_ids: Collection[str], years: YearBounds
) -> dict[RoleTuple, dict[str | None, FacetRank]]:
    """Each role tuple of `sv` with each of `facet_ids`' collapse rank over the rows a mint
    of `sv` keeps of it at that tuple alone, counted from coverage in `years`, as
    `_member_ranks` counts them across every tuple: a facet the selection serves `sv` its
    rows there, a facet continuing the lead those its continuation keeps
    (`BulkPlan.continued_years`). A facet with no row at a tuple ranks with none."""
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
    """`keep_mask` over `cells`, the cells of `entries`, collapsed within each role tuple
    under that tuple's ranks (`_series_ranks`), as a mint collapses each observation group independently.
    A facet coverage has no row of at the tuple ranks with none."""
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
    """Each of `facet_ids`' collapse rank (`dfo_data_tools.materialise.frames.facet_collapse.facet_rank`) over the
    rows a mint of `sv` keeps of it across all `sv`'s pairs, counted from coverage in
    `years`: its rows the observations counted and its span the years between the first and
    last of them. A facet the selection serves `sv` counts every pair the plan includes there.
    A facet continuing the lead counts only what the continuation keeps after the selected
    facets' last year at each pair (`BulkPlan.continued_years`), as a mint ranks rows its
    continuation mask has already cut. Coverage counts one observation per year. Coverage
    that has no row of a facet in `years`, as when it disagrees with SDMX over a member's
    latest year, ranks it with no rows."""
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
    """`facet_id`'s collapse rank (`dfo_data_tools.materialise.frames.facet_collapse.facet_rank`) over `rows`
    rows spanning the years from the first start to the last end of `spans`."""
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
    """`point` of `sv` at `role_tuple` as the mint's collapse keys and ranks a row
    (`dfo_data_tools.materialise.frames.facet_collapse.CollapseCell`), its facet's unit, method, provenance axis
    value (`elected_dataset.provenance_axis`, the cell a mint's row includes) and period read
    off its candidate. The pair's dcids are the row's role values, so its grain
    key keeps places apart."""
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
    """The axis refs every facet of `stating` declares alike (`candidate_facet_refs`), so an
    observation group served under two methods states its source and unit and no method."""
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
    """The first `limit` (sv, role_tuple) pairs `plan` serves with data inside their
    `StatVar`'s years (`BulkPlan.member_years`), in `dfo_apis.search.render.observations.fixed_selection`
    order, each with its coverage observation count there.

    statistical variables go newest `member_year` first (`member_year_order`), each with its role
    tuples in sorted order, and are taken round-robin. Only the first `limit` statistical variables can
    contribute, and each reads at most `limit` of its role tuples (RolePairs.head), so
    the population beyond the preview is never turned into Python objects. A plan whose
    plan whose pairs read several facets counts each tuple once across them
    (`BulkPlan.counted_pairs`), which has decoded them already. A pair `skip` names is passed
    over, every `StatVar` then reading up to `_SKIP_HEADROOM` times `limit` tuples to fill its
    column."""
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
"""How many times its share of tuples a `fixed` read's `StatVar` reads when it passes over
declared totals, so a member whose first tuples are totals still fills its column."""


def _declared_total(
    plan: BulkPlan, left_out: LeftOutTotals, sv: str, role_tuple: RoleTuple
) -> bool:
    """Whether a party of `role_tuple` on an open party role is a total the code index
    declares in the dataset of one of the facets that serve `sv`
    (`party_totals.holds_declared_total`)."""
    cut = left_out.cut([role_tuple])
    return cut is not None and holds_declared_total(
        role_tuple, cut, provenances={c.provenance_id for c in plan.served_candidates(sv)}
    )


def _newest_year_with_data(plan: BulkPlan, sv: str) -> int | None:
    """The newest year `sv` has an observation in its member's years under the facets the
    read dispatches (`BulkPlan.served_candidates`, `BulkPlan.member_years`), the year the
    Datasets observations door orders a snapshot's statistical variables by. None when it contains none
    there."""
    first_year, last_year = plan.member_years(sv)
    spans = (
        c.pairs.year_span(first_year=first_year, last_year=last_year)
        for c in plan.served_candidates(sv)
    )
    return max((span[1] for span in spans if span is not None), default=None)


def _population_pairs(plan: BulkPlan) -> list[tuple[tuple[str, RoleTuple], int]]:
    """Every (sv, role_tuple) pair of `plan` with data in its member's years
    (`BulkPlan.member_pairs`, or `BulkPlan.counted_pairs` when its pairs read several
    facets), each with its coverage observation count there: the population
    `BulkPlan.population` counts."""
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
    """The (stat_var, role_tuple) pairs `_bulk_role_series` dispatches for `best`'s
    facet_id, and how it chose them (`order`). `ranked` dispatches the whole
    coverage-confirmed population, `fixed` at most
    `observation_settings().role_bulk_series_max` of it, since the population can run to
    1.6M pairs on an open query. Also includes the population accounting
    assembly uses without a second read: `total_population` counts the observation groups eligible for
    the answer, one per full role tuple with data in its member's years (under `latest` the
    member's latest year), and the observation counts cover the same years.
    `population_n_obs` is also the row count `order` was gated on.
    """

    to_fetch: list[tuple[str, RoleTuple]]
    facet_svs: list[str]
    entities_for_series: Mapping[str, Sequence[str]]
    total_population: int
    population_n_obs: int
    preview_n_obs: int
    order: PreviewOrder
    # The years every observation group with a total party keeps through the cut a build
    # makes, decided from coverage (`_coverage_kept`), None where it was not decided.
    kept: KeptYears | None = None


def _coverage_kept(
    plan: BulkPlan, left_out: LeftOutTotals, coverage: CoverageIndex
) -> KeptYears | None:
    """The cut a build makes of `plan`'s population (`party_totals.sampled_cut`), read from
    `coverage` as a count reads it. It covers every served member's facets in the member's years, under
    the withheld-period cut its years opt in to, and its continuing facets past the served facets' last
    year. None where the plan has no roles or the cut is not decided."""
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
    """Choose the pairs `_bulk_role_series` reads from the coverage-confirmed population of
    the facets `plan` dispatches in each member's years (`BulkPlan.member_years`), under
    `dfo_apis.search.render.observations.role_bulk_order` of the rows the answer keeps
    (`BulkPlan.observation_count`), the count the Datasets observations door gates its
    frame's rows on.

    `ranked` takes every observation group of the population (`_population_pairs`) and filters the
    read on the bound roles alone (`PlanRoles.bound`), leaving the open role unfiltered.
    When that filter comes out empty, as with every role open, the read filters on the
    narrowest role every pair includes (`_narrowest_common_role`), since SDMX refuses a read
    with no entity filter.
    `fixed` takes `role_bulk_series_max` pairs by `_preview_pairs`, statistical variables ordered by
    their newest year with data in their member's years (`_newest_year_with_data`), read
    lazily rather than materialising the whole population, filtered on every role. Both
    pass over pairs with no observation in their member's years. The population and its
    observation count are the plan's (`BulkPlan.population`, `BulkPlan.observation_count`).
    With `left_out`, `fixed` reads the cut a build makes from coverage (`_coverage_kept`),
    passes over the pairs it empties, and counts the population, its rows and the preview's
    rows as the cut leaves them. Where coverage does not decide it, as under a unit
    conversion (`converted`), which a build applies before its cut, `fixed` passes over every
    pair. That is every pair whose party is a total the code index declares in a dataset of the member's facets
    (`_declared_total`).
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
    """The read filter for pairs whose every role is open.

    It names the role every pair in `to_fetch` includes with the fewest distinct dcids there
    (ties by role name) and lists those dcids. Every pair has one of them, so the read
    returns each pair's rows as an unfiltered read would. Raises `ValueError` when no role is
    common to every pair, since filtering on a role some pairs lack drops those pairs' rows."""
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
    """Build observation groups from the dispatched pairs and return any warning. The pairs in
    `estimated` serve a point of an estimated method (`SeriesRead.holds_estimates`).
    `served_years` are the years a narrowed plan serves (`ServedYears.years`), which every
    pair is read in alone.

    `converted` gives each pair's conversion. Its observation group reports the conversion
    and uses `target_unit_ref`. Omit the unit for conversion into each entity's currency,
    as a pair read does.

    No returned pairs yields `OBSERVATIONS_NO_POINTS` without a warning, stating no point in
    `served_years` where set (`served_years.no_points_in_served_years`), whether SDMX
    returned zero rows for a pair or the served years cut every returned row, or, when
    `converted` left out statistical variables or pairs (`ConvertedPairs.leaves_out`), an
    `OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED` omission naming them. Otherwise each pair
    is an observation group stating the refs its pair's serving facets share (`stated`, `_series_refs`),
    assembled by `dfo_apis.search.render.observations.assemble_role_bulk`,
    which shows at most `role_bulk_series_max` of them under `plan.order`. A population
    larger than the shown observation groups warns, its `params.order` naming the order, and statistical variables
    and pairs the conversion left out warn under
    `OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED`, which includes the truncation's message when
    both apply. `total_obs` adds the population's unread in-window coverage
    counts to the points read, so no second SDMX read is needed.

    `left_out` first leaves the group totals of the read's open party roles out of
    `pair_points` (`party_totals.without_party_totals`). That is the cut of their frame when the read
    has its whole population (`whole`), which then counts the groups and points the cut keeps
    as its population. Otherwise it drops every point whose party is a declared total.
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
        on_names_unread=partial(note_lost_read, "preview names"),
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
    """`pair_points` less the points a build leaves out (`_assemble_role_bulk_series`), and
    `plan` counting what a `whole` read keeps as its population. A sampled read keeps of
    every group with a total party the years the build's cut keeps (`_RoleBulkFetchPlan.kept`)
    where coverage decided it."""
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
    """Serve the facet `plan` elected across its pairs, continued past each pair's last
    point by the facets `plan` names (`BulkPlan.continuing`), in one `role_series` call for every
    pair (`ranked`) or for at most `observation_settings().role_bulk_series_max` pairs
    (`fixed`, `_plan_role_bulk_fetch`), convert the points under a unit request
    (`conversion`, `bulk_conversion.convert_pairs`), then assemble the result. Each read logs
    the gate's row count, the order chosen and its elapsed time.

    The read elects nothing: `plan` already narrowed to any facet filter, and with no elected
    facet the read returns `OBSERVATIONS_NO_MATCHING_SOURCE` under `facet_filter`, else
    `OBSERVATIONS_NO_DISPATCHABLE_FACET`. A range reads the plan's year list
    (`BulkPlan.read_years`). `latest` reads the pairs with a point in the read's one year
    (`BulkPlan.member_year`), each pair's latest point with SDMX `LATEST` and then, in one
    read naming that year alone, the members a pair of which ends after the elected year
    (`_ending_after`), and keeps every member's points at the read's one period alone
    (`_at_member_latest`). A member with no point in that year serves nothing. A read none of
    whose pairs has a point in the elected year (`_holds_year`) reads further. Under
    `ranked` it first reads every member at the elected year over the plan's bound roles
    (`_bound_entities`), as a mint reads every chunk at that year, and serves that year when
    a pair contains it. Only when none does it falls back: it reads every member's `LATEST`
    rows over the same roles and serves the newest period among them, as a mint of the
    group falls back. A read serving pairs beyond the population the plan counted states
    the observation groups it serves after conversion as its population, so its truncation warning and
    headline count what it serves. Under `fixed`, which reads only some of
    its pairs, it serves no observation groups, and returns `OBSERVATIONS_NO_POINTS`. A dateless read
    takes every year.

    A plan that dispatches no pair reads nothing and returns `OBSERVATIONS_NO_POINTS`.
    Read failures in `_FETCH_FAILURE_EXCEPTIONS` return `OBSERVATIONS_BULK_FETCH_FAILED`
    with a warning. Coverage stays valid and bound-unit handling escalates the failure.
    A read that crosses the deadline (`READ_DEADLINE_ERRORS`) returns
    `OBSERVATIONS_TIMED_OUT` with a warning and bypasses 503 escalation. The request deadline handles it. A read the conversion makes that fails
    or crosses the deadline omits the preview the same way
    (`bulk_conversion.conversion_failed_omission`). Every path returns a payload.

    `member_constraints` labels each observation group, falling back to the resolved `StatVar` label,
    and `stated_units` gives the unit each member's rows with none are in, by bare dcid
    (`dfo_apis.search.render.observations.assemble_role_bulk`).
    A variable the origin catalogue places upstream raises `UpstreamVariableRoutedToSdmx`
    before the read.

    `left_out` leaves the group totals of the read's open party roles out, as a build of a
    definition that leaves party totals out cuts its frame. A `fixed` read picks no pair whose
    party is a declared total (`_plan_role_bulk_fetch`), and every read cuts its groups before
    it assembles them (`_assemble_role_bulk_series`).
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
    """`_bulk_role_series`'s read of `fetch_plan`, its conversion and its assembly. The preview is
    incomplete (`SpecObservations.incomplete`) when the conversion left out a point or a `latest`
    read found a dispatched pair with no point in the read's period."""
    latest = plan.years == "latest"
    include = None if latest else opt_in(plan.years)
    # A dispatched pair names every role its variable declares, an open origin's creditor
    # included (the role index binds every role the shape places), so each row matches its
    # pair on the full role tuple, whether or not the read filtered on the open role.
    dispatched_pairs = set(fetch_plan.to_fetch)

    def read(
        variables: Sequence[str],
        time_period: RoleTimePeriod,
        entities: Mapping[str, Sequence[str]] = fetch_plan.entities_for_series,
    ) -> _RoleRows:
        # A widened or fallback read keeps every pair the read returns (`every_pair_of`), so
        # the rows of a provider the variable leaves out go here, before any pair is chosen.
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
        """Each dispatched pair's points in `rows` under the facets that can serve it
        (`_pair_rows`). A member in `every_pair_of` reads every pair `rows` contains for it
        that the plan does not omit (`_omitted`)."""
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
    # The members whose pairs a widened read of the elected year served beyond the ones the
    # plan dispatched.
    widened: Sequence[str] = ()
    try:
        if latest:
            newest = read(fetch_plan.facet_svs, "LATEST")
            rows = dict(newest)
            pair_points = pair_rows(rows)
            year = _elected_year(plan)
            if year is not None and (lagging := _ending_after(plan, pair_points, year)):
                # One read names every lagging member the read's one year.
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
                        # A pair the index dated before the year can contain it, as a mint
                        # reading every chunk at the elected year finds, so the read asks
                        # for the year again over the plan's whole bound roles first.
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
                    # The newest period can sit at a pair the index dated before the year,
                    # which the read dispatched none of, so it reads every member's `LATEST`
                    # rows again over the plan's whole bound roles, as a mint reads every
                    # chunk again, unless the first read already covered them.
                    fell_back = members
                    if wider:
                        newest = read(fell_back, "LATEST", entities)
                    rows.update({sv: newest.get(sv, {}) for sv in fell_back})
                    pair_points = pair_rows(rows, every_pair_of=fell_back)
                elif not widened:
                    # A `fixed` read has some of a member's pairs, and the newest period a
                    # mint falls back to can sit at one it did not read, so it serves none.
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
        # Apply the same over-deadline degrade as the index read above. This
        # narrowed data read crossed this call's shared deadline.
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
            # The plan serves every dispatched pair in its member's latest year, so a pair
            # left short means coverage and SDMX disagree. The truncation warning counts it
            # as not shown. A member that fell back is logged above.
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
        # A read of the whole window (`fetch._role_bearing_bulk_dispatch`) masks and collapses every
        # row of it. The served years are kept once it has.
        served = _within_years(served, plan.served_years.years)
    converted = None
    if conversion is not None:
        try:
            converted = convert_pairs(served.points, facet=best, conversion=conversion)
        except (*UPSTREAM_READ_ERRORS, TimeoutError) as exc:
            return conversion_failed_omission(exc)
    kept = converted.points if converted is not None else served.points
    if fell_back or widened:
        # The read served pairs beyond the population the plan counted in the elected year,
        # so report the groups served after conversion as the population.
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
    # The read covers the pairs it dispatched. A widened or fallen-back read, which only a
    # `ranked` read makes, read every member again over the plan's whole bound roles, so it
    # covers every observation group. A `fixed` read dispatches part of the population, and the pairs
    # it did not dispatch keep the coverage index's dating. Otherwise the kept pairs are
    # dispatched ones, so equal counts mean the read served every pair it dispatched.
    everything = bool(fell_back or widened)
    unserved = latest and not everything and bool(dispatched_pairs - pair_points.keys())
    observations = observations.stating_incomplete(
        unserved or (converted is not None and converted.incomplete)
    )
    read_pairs = None if everything else dispatched_pairs
    as_planned = not everything and len(kept) == len(dispatched_pairs)
    if (counted := served_latest(plan, kept, read=read_pairs, as_planned=as_planned)) is not None:
        # The read restates the headline when it differs from the plan
        # (`fetch._restated_headline`).
        observations = observations.stating_served_latest(counted)
    return observations, warning


def _elected_year(plan: BulkPlan) -> int | None:
    """The one year `plan`'s `latest` read elected for every member (`BulkPlan.elected_years`),
    None when it elected none."""
    return next(iter((plan.elected_years or {}).values()), None)


def _ending_after(plan: BulkPlan, pair_points: _PairRows, year: int) -> list[str]:
    """The members one of whose pairs in `pair_points`, each pair's `LATEST` row, is dated
    after `year`, the year the read elected: the `LATEST` read cannot return that pair's
    point in `year`, so the member is read again there, as a mint reads every chunk at the
    year. In member order."""
    after = {
        sv
        for (sv, _role_tuple), points in pair_points.items()
        if any((held := year_of(point[0])) is not None and held > year for point in points)
    }
    return [sv for sv in plan.members if sv in after]


def _omitted(plan: BulkPlan, sv: str, role_tuple: RoleTuple) -> bool:
    """Whether `role_tuple` binds an entity whose rows the plan leaves out of `sv`
    (`BulkPlan.omitted`)."""
    return any((sv, role, dcid) in plan.omitted for role, dcid in role_tuple)


def _bound_entities(plan: BulkPlan, fetch_plan: _RoleBulkFetchPlan) -> Mapping[str, Sequence[str]]:
    """The read filter of a `ranked` fallback read: every entity the plan binds on each of its
    bound roles (`PlanRoles.bound`), by graph role, the open roles unfiltered, where the
    dispatched pairs' filter (`_RoleBulkFetchPlan.entities_for_series`) names only the
    entities of pairs dated in the elected year. With every role open, the narrowest role
    every pair of the plan includes in any year (`_narrowest_common_role` over
    `_every_pair`), since the newest period can sit at a pair with no point in that year."""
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
    """Every (sv, role_tuple) pair of `plan`'s served members with data in any year, under
    the facets the read dispatches (`BulkPlan.member_pairs`), each once."""
    pairs: dict[tuple[str, RoleTuple], None] = {}
    for sv, candidate, _years in plan.member_pairs():
        held = candidate.pairs.n_with_data(first_year=None, last_year=None)
        for role_tuple, _n_obs in candidate.pairs.head(
            held, first_year=None, last_year=None, with_data=True
        ):
            pairs.setdefault((sv, role_tuple), None)
    return list(pairs)


def _holds_year(pair_points: _PairRows, year: int) -> bool:
    """Whether any pair in `pair_points` serves a point in `year`, the year the read
    elected. A read none of whose pairs does serves the newest period across the read, as a
    mint of the group does when no member has a row of its year."""
    return any(year_of(point[0]) == year for points in pair_points.values() for point in points)


def _at_member_latest(
    plan: BulkPlan, pair_points: _PairRows, *, undated: Collection[str] = ()
) -> _PairRows:
    """`pair_points` at the read's one period, as a mint of the group keeps every member's
    rows (`dfo_data_tools.materialise.run.group_generation.GroupRowStreamer`): the plan fixes the read's year
    (`BulkPlan.member_year`, the year it elected or else the year coverage dates the newest
    period across the read in), and the newest period with points inside that year
    (`dfo_data_tools.materialise.vocabulary.window.latest_period`) is the one served. A member in `undated` offers
    its points of any year. A pair left with no point is dropped, and so is every other
    pair of a member coverage dates no year for."""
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
