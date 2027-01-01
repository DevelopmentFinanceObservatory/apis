"""`materialisation`: check each definite part's stated coverage against the data.

Counting must read facets, `latest` periods and continuations as the engine and a mint do. It reads
the graph per part, so it runs on the modal sample alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast, get_args

from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow, in_window
from dfo_apis.search.retrieval.materialise.role_scope import (
    facet_from_coverage,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    CompositeNotServable,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, SeriesSelection
from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.candidates import (
    read_as_datasets,
)
from dfo_data_tools.materialise.facets.facets import (
    Cadence,
    at_cadence,
    cadences_by_member,
    continuation,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow, latest_period
from search.eval.cases import Case, StatusExpect
from search.eval.checks.base import (
    PASS,
    READ_ERRORS,
    MembersRefused,
    PartView,
    Result,
    ScoreContext,
    Verdict,
    by_part,
    expected_parts,
    fail,
    infra_error,
    part_pairs,
    register,
    run_part,
    unreached,
    unverifiable,
)
from search.eval.checks.native import dataset_ids, refused_members
from search.eval.checks.native_composite import CompositeUnproven, composite_row_count

_FACET_AXIS_FIELDS = {
    "provenance": "provenance_id",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}
type _DatasetOf = Callable[[str], str]
type _Stated = Mapping[str, str | None]
"""None where the definition binds nothing on the axis."""

type _FacetGroup = tuple[tuple[str | None, ...], Cadence | None]


def _admits(stated: _Stated, values: Sequence[str | None]) -> bool:
    return all(
        stated[axis] is None or stated[axis] == value
        for axis, value in zip(_FACET_AXIS_FIELDS, values, strict=True)
    )


def _axis_values(facet: object, dataset_of: _DatasetOf) -> tuple[str | None, ...]:
    values = []
    for axis, attribute in _FACET_AXIS_FIELDS.items():
        value = cast("str | None", getattr(facet, attribute, None))
        values.append(dataset_of(value) if axis == "provenance" and value is not None else value)
    return tuple(values)


def _stated_groups(
    facets: Sequence[Facet], stated: _Stated, dataset_of: _DatasetOf
) -> dict[_FacetGroup, list[Facet]]:
    """The admitted facets of one observation group, by group, since a dispatch serves one period
    per group.
    """
    (cadence_of,) = cadences_by_member([facets])
    groups: dict[_FacetGroup, list[Facet]] = {}
    for facet in facets:
        values = _axis_values(facet, dataset_of)
        if _admits(stated, values):
            key = (values, cadence_of.get(facet.facet_id or ""))
            groups.setdefault(key, []).append(facet)
    return groups


def _group_points(group: Sequence[Facet], *, window: TimeWindow) -> int:
    return len({d for f in group for d in f.dates if in_window(d, window)})


def _series_points(group: Sequence[Facet], facets: Sequence[Facet], *, window: TimeWindow) -> int:
    """Points served by `group` and by facets continuing it past its last period, chosen as the
    engine and a mint choose them.
    """
    points = _group_points(group, window=window)
    if window.end_year is None:
        return points
    group, facets = read_as_datasets(group), read_as_datasets(facets)
    (cadence_of,) = cadences_by_member([facets])
    cadence = cadence_of.get(group[0].facet_id or "")
    continuing = continuation(
        group,
        facets,
        window=RequestedWindow(
            kind="range",
            start_year=window.start_year,
            end_year=window.end_year,
            include=window.opt_in,
        ),
        serves=lambda facet_id: at_cadence(facet_id, cadence=cadence, cadence_of=cadence_of),
    )
    last = _group_latest(group)
    later = {
        d
        for f in continuing
        for d in f.dates
        if in_window(d, window) and (last is None or d > last)
    }
    return points + len(later)


def _group_latest(group: Sequence[Facet]) -> str | None:
    return latest_period(f.latest_date or max(f.dates, default=None) for f in group)


def _add_totals(totals: int, other: int) -> int:
    sums = 0
    while other:
        low = other & -other
        sums |= totals << (low.bit_length() - 1)
        other ^= low
    return sums


def _latest_totals(series_latest: Sequence[Sequence[str | None]], window: TimeWindow) -> int:
    """Bitset of totals under `latest`, as `PairPlan.served` serves: each period `p` any group
    reaches is a branch.
    """
    totals = 0
    for period in {p for groups in series_latest for p in groups if p is not None}:
        branch = 1
        for groups in series_latest:
            points = 0
            for g in groups:
                if g is None or latest_period((g, period)) == period:
                    points |= 1 << (g == period)
            branch = _add_totals(branch, points)
        branch &= ~1
        if branch:
            totals |= branch if in_window(period, window) else 1
    if all(None in groups for groups in series_latest):
        totals |= 1
    return totals


def _elected_totals(
    series_groups: Sequence[Sequence[Sequence[Facet]]], year: int, window: TimeWindow
) -> int:
    if not in_window(str(year), window):
        return 1
    at_year = TimeWindow(start_year=year, end_year=year)
    totals = 1
    for groups in series_groups:
        points = 0
        for group in groups:
            points |= 1 << min(1, _group_points(group, window=at_year))
        totals = _add_totals(totals, points or 1)
    return totals


def _reachable_totals(
    facets_by_series: Sequence[tuple[str, Sequence[Facet]]],
    stated: _Stated,
    *,
    window: TimeWindow,
    latest: bool,
    elected: int | None,
    dataset_of: _DatasetOf,
) -> int | None:
    """Bitset of possible totals: bit `t` is set if one facet selection per observation group sums
    to `t` points. None when the graph supplies no facets.
    """
    if not any(facets for _sv, facets in facets_by_series):
        return None
    totals = 1
    if latest:
        series_groups = [
            list(_stated_groups(facets, stated, dataset_of).values())
            for _sv, facets in facets_by_series
        ]
        if elected is not None:
            return _elected_totals(series_groups, elected, window)
        series_latest = [[_group_latest(g) for g in groups] or [None] for groups in series_groups]
        return _latest_totals(series_latest, window)
    for _sv, facets in facets_by_series:
        points = 0
        for group in _stated_groups(facets, stated, dataset_of).values():
            points |= 1 << _series_points(group, facets, window=window)
        totals = _add_totals(totals, points or 1)
    return totals


def _nearest_total(totals: int, count: int) -> int:
    # Bound the mask by the observations, independently of the wire count.
    if count >= totals.bit_length():
        return totals.bit_length() - 1
    below = (totals & ((1 << (count + 1)) - 1)).bit_length() - 1
    above_bits = totals >> count
    above = count + (above_bits & -above_bits).bit_length() - 1 if above_bits else -1
    if below < 0:
        return above
    if above < 0 or count - below <= above - count:
        return below
    return above


def _tolerance(count: int) -> float:
    return max(1, count * 0.05)


def _within_bound(proved: str, count: int, bound: int) -> Result:
    """`rows_exact: false` allows fewer rows than `bound` without saying how many, so a loose bound
    neither confirms nor contradicts.
    """
    detail = f"{proved}, upper bound={bound}"
    if bound - count > _tolerance(count):
        return unverifiable(f"materialisation: the bound is loose: {detail}")
    return Result(Verdict.PASS, detail)


def _count_result(totals: int, expected_count: int, *, upper_bound: bool) -> Result:
    if upper_bound:
        largest = totals.bit_length() - 1
        smallest = (totals & -totals).bit_length() - 1
        if largest <= 0 or smallest > expected_count:
            return fail(
                f"no positive total within upper bound {expected_count}: {smallest}..{largest}"
            )
        if smallest == 0 or largest > expected_count:
            return unverifiable(
                f"materialisation: ambiguous totals {smallest}..{largest} for upper bound {expected_count}"
            )
        return _within_bound(f"maximum={largest}", largest, expected_count)
    observed = _nearest_total(totals, expected_count)
    reachable = totals.bit_count()
    nearest = f", nearest of {reachable} reachable totals" if reachable > 1 else ""
    tolerance = _tolerance(expected_count)
    if abs(observed - expected_count) > tolerance:
        return fail(
            f"exact: count mismatch: observed={observed}, expected={expected_count}, "
            f"tolerance={tolerance:.1f}{nearest}"
        )
    return Result(
        Verdict.PASS, f"exact: observed={observed}, expected={expected_count} (within 5%){nearest}"
    )


def _role_series_facets(
    stat_vars: Sequence[str], bound: BoundRoles, coverage: CoverageSnapshot
) -> list[tuple[str, list[Facet]]]:
    """One group per `StatVar`, recipient and provider that `bound` admits, as the read plan serves
    them.
    """
    index = coverage.index
    per_pair = index.pair_facet_candidates(
        variables=stat_vars, bound=bound, pair_roles=("recipient", "donor")
    )
    metadata = index.facet_metadata
    return [
        (sv, [facet_from_coverage(facet, metadata.get(facet.facet_id)) for facet in facets])
        for (sv, _dcids), facets in per_pair.items()
    ]


def _stated_admits(
    stated: _Stated, coverage: CoverageSnapshot, dataset_of: _DatasetOf
) -> Callable[[str, str], bool]:
    metadata = coverage.index.facet_metadata

    def admits(_variable: str, facet_id: str) -> bool:
        return _admits(stated, _axis_values(metadata.get(facet_id), dataset_of))

    return admits


class _UnknownInclude(ValueError):
    """A window's `include` is not a list of opt-in observation kinds."""


_HELD_KINDS: frozenset[str] = frozenset(get_args(HeldKind.__value__))


def _held_kinds(include: object) -> list[HeldKind] | None:
    """Raises `_UnknownInclude` for anything but a list of opt-in kinds."""
    if include is None:
        return None
    if not isinstance(include, list) or not all(kind in _HELD_KINDS for kind in include):
        raise _UnknownInclude(f"requested window include {include!r}")
    return cast(list[HeldKind], include)


@dataclass(frozen=True)
class _CountedRead:
    stat_vars: list[str]
    stated: _Stated
    window: TimeWindow


def _role_count(
    read: _CountedRead,
    bound: BoundRoles,
    snapshot: CoverageSnapshot,
    expected_count: int,
    latest: bool,
    dataset_of: _DatasetOf,
    *,
    upper_bound: bool,
) -> Result:
    elected = (
        snapshot.index.elected_family_year(
            selections=[SeriesSelection(variables=read.stat_vars, bound=bound)],
            admits=_stated_admits(read.stated, snapshot, dataset_of),
        )
        if latest
        else None
    )
    totals = _reachable_totals(
        _role_series_facets(read.stat_vars, bound, snapshot),
        read.stated,
        window=read.window,
        latest=latest,
        elected=elected,
        dataset_of=dataset_of,
    )
    if totals is None:
        return unverifiable("materialisation: no coverage for the named roles")
    return _count_result(totals, expected_count, upper_bound=upper_bound)


# Bound the number of observation series requested by one recorded answer.
_MAX_PLACE_SERIES = 4096


def _place_count(
    read: _CountedRead,
    places: list[str],
    expected_count: int,
    latest: bool,
    dataset_of: _DatasetOf,
    ctx: ScoreContext,
    *,
    upper_bound: bool,
) -> Result:
    stat_vars = read.stat_vars
    if ctx.graph is None:
        return infra_error("materialisation needs a graph client")
    if len(stat_vars) * len(places) > _MAX_PLACE_SERIES:
        return unverifiable("materialisation: too many place and variable pairs")
    try:
        by_sv = ctx.graph.observation_facets_batch(stat_vars, places, needs_dates=True)
    except READ_ERRORS as exc:
        return infra_error(f"graph observation_facets_batch: {type(exc).__name__}: {exc}")
    if any(not by_sv.get(sv, {}).get(place) for sv in stat_vars for place in places):
        return unverifiable("materialisation: incomplete observation facets")
    totals = _reachable_totals(
        [(sv, by_sv[sv][place]) for sv in stat_vars for place in places],
        read.stated,
        window=read.window,
        latest=latest,
        elected=None,
        dataset_of=dataset_of,
    )
    if totals is None:
        return unverifiable("materialisation: no observation facets for the named places")
    return _count_result(totals, expected_count, upper_bound=upper_bound)


def _native_count(part: PartView, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    coverage = part.body.get("coverage")
    ids = dataset_ids(part)
    if not isinstance(coverage, Mapping) or not ids or len(ids) != 1:
        return unverifiable("materialisation: no dataset or coverage")
    release = bound_release_or_none()
    if release is None or not release.release_id or response.get("release") != release.release_id:
        return unverifiable("materialisation: answer and evaluator need the same release")
    if ctx.datasets is None or ctx.members is None:
        return infra_error("materialisation needs dataset and records readers")
    (key,) = ids
    try:
        dataset = ctx.datasets(key)
        definition = dataset.get("definition")
        if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
            return unverifiable("materialisation: missing base definition")
        variables = ctx.members(key, definition)
    except MembersRefused as exc:
        return refused_members(exc).at("materialisation")
    except READ_ERRORS as exc:
        return infra_error(f"materialisation: {type(exc).__name__}: {exc}")
    members = part.body.get("members")
    if not isinstance(members, Mapping) or type(members.get("served")) is not int:
        return unverifiable("materialisation: no served member count")
    if not variables or members["served"] != len(variables):
        return fail("materialisation: served StatVars disagree with recorded membership")
    rows = coverage.get("rows")
    if type(coverage.get("rows_exact")) is not bool or type(rows) is not int:
        return unverifiable("materialisation: unknown download count")
    if not coverage["rows_exact"] and coverage.get("kind") != "exact":
        return unverifiable("materialisation: no series evidence for the download bound")
    if rows <= 0:
        return fail("materialisation: definite part has no rows")
    if coverage.get("kind") == "breadth":
        axes = part.body.get("entity_axes", [])
        dimensions = [coverage.get("series"), *(axis.get("members") for axis in axes)]
        if any(type(n) is not int for n in dimensions):
            return unverifiable("materialisation: unknown breadth dimension")
        return PASS if min(dimensions) > 0 else fail("materialisation: empty breadth dimension")
    if coverage.get("kind") != "exact":
        return unverifiable("materialisation: no exact or breadth coverage")
    # A member departure describes the loss in words and does not identify every series still
    # counted.
    if any(d.get("code") == "member_unavailable" for d in part.body.get("departures", [])):
        return unverifiable("materialisation: partial series allocation")
    facets = definition.get("facets")
    if (
        isinstance(facets, Mapping)
        and isinstance(provenance := facets.get("provenance"), str)
        and provenance in DECLARED_COMPOSITES
    ):
        return _native_composite(definition, variables, coverage, ctx, release.release_id)
    return _native_exact(definition, variables, coverage, ctx, release.release_id)


def _native_composite(
    definition: Mapping[str, Any],
    variables: list[str],
    coverage: Mapping[str, Any],
    ctx: ScoreContext,
    release: str,
) -> Result:
    if coverage["rows_exact"]:
        return unverifiable("materialisation: composite counts are stated as upper bounds")
    if ctx.coverage is None:
        return infra_error("materialisation needs the coverage snapshot")
    try:
        snapshot = ctx.coverage.snapshot()
        if snapshot.stamp != release:
            return unverifiable("materialisation: coverage stamp differs from the answer release")
        count = composite_row_count(definition, variables, snapshot.index)
    except (CompositeUnproven, CompositeNotServable, IdentityError, CatalogueNotBound) as exc:
        return unverifiable(f"materialisation: {exc}")
    except READ_ERRORS as exc:
        return infra_error(f"materialisation: {type(exc).__name__}: {exc}")
    claimed = coverage["rows"]
    proved = f"composite annual rows={count}"
    if not 0 < count <= claimed:
        return fail(f"{proved}, upper bound={claimed}")
    return _within_bound(proved, count, claimed)


def _native_exact(
    definition: Mapping[str, Any],
    variables: list[str],
    coverage: Mapping[str, Any],
    ctx: ScoreContext,
    release: str,
) -> Result:
    roles = definition.get("roles", {})
    if (
        not isinstance(roles, Mapping)
        or not roles
        or not set(roles) <= {"provider", "recipient", "place"}
    ):
        return unverifiable("materialisation: no explicit role bindings")
    if any(
        not isinstance(refs, list)
        or not refs
        or not all(isinstance(ref, str) and ref for ref in refs)
        or len(refs) != len(set(refs))
        for refs in roles.values()
    ):
        return unverifiable("materialisation: invalid role bindings")
    facets = definition.get("facets", {})
    if not isinstance(facets, Mapping) or not all(
        isinstance(value, str) and value for value in facets.values()
    ):
        return unverifiable("materialisation: facet selection is not a single binding")
    if definition.get("unit"):
        return unverifiable("materialisation: composite or converted rows need their allocation")
    # The stored definition is canonical, so only an explicit cut removes totals from the unbound
    # side.
    if (
        "place" not in roles
        and len(roles) < 2
        and definition.get("party_totals") not in (None, "kept")
    ):
        return unverifiable("materialisation: retained party totals are unknown")
    requested = definition.get("window", {})
    if not isinstance(requested, Mapping) or requested.get("kind", "all") not in (
        "all",
        "range",
        "latest",
    ):
        return unverifiable("materialisation: unsupported requested window")
    start, end = coverage.get("from"), coverage.get("to")
    if type(start) is not int or type(end) is not int or start > end:
        return unverifiable("materialisation: no complete coverage window")
    try:
        include = _held_kinds(requested.get("include"))
    except _UnknownInclude as exc:
        return unverifiable(str(exc))
    window = TimeWindow(start_year=start, end_year=end, include=include)
    stated = {
        axis: facets.get(key)
        for axis, key in (
            ("provenance", "provenance"),
            ("unit", "unit"),
            ("measurementMethod", "measurement_method"),
        )
    }
    read = _CountedRead(variables, stated, window)
    latest = requested.get("kind") == "latest"
    if latest and any(not run.get("served") for run in coverage.get("held_back_runs", [])):
        return unverifiable("materialisation: latest election excludes held-back periods")
    dataset_of = get_index().dataset_of
    if "place" in roles:
        if len(roles) != 1 or definition.get("open_roles"):
            return unverifiable("materialisation: the full set of places is unknown")
        return _place_count(
            read,
            roles["place"],
            coverage["rows"],
            latest,
            dataset_of,
            ctx,
            upper_bound=not coverage["rows_exact"],
        )
    if ctx.coverage is None:
        return infra_error("materialisation needs the coverage snapshot")
    try:
        snapshot = ctx.coverage.snapshot()
    except READ_ERRORS as exc:
        return infra_error(f"coverage snapshot: {type(exc).__name__}: {exc}")
    if snapshot.stamp != release:
        return unverifiable("materialisation: coverage stamp differs from the answer release")
    bound: dict[CoverageRole, frozenset[str]] = {}
    if "provider" in roles:
        bound["donor"] = frozenset(roles["provider"])
    if "recipient" in roles:
        bound["recipient"] = frozenset(roles["recipient"])
    return _role_count(
        read,
        bound,
        snapshot,
        coverage["rows"],
        latest,
        dataset_of,
        upper_bound=not coverage["rows_exact"],
    )


def _part(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    return _native_count(part, response, ctx)


@register("materialisation", modal_only=True)
def materialisation(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """A pass or n/a keeps each part's count or reason in its detail."""
    expected = expected_parts(case, response, ctx)
    results = [
        (part, run_part(_part, block, part, response, ctx))
        for block, part in part_pairs(expected)
        if part.status == "definite"
    ]
    missed = unreached(case, expected, check="materialisation")
    combined = by_part(case, ((part.index, result) for part, result in results), missed)
    if combined.verdict not in (Verdict.PASS, Verdict.NA):
        return combined
    details = [f"parts[{part.index}]: {r.detail}" for part, r in results if r.detail]
    return Result(combined.verdict, "; ".join(details))
