"""``materialisation``: check each definite part's stated coverage against the data.

Reads, on each definite part's spec (``parts[].spec``):

- ``resolved.coverage.{kind, has_data, dimensions[].{label, count}, observation_count,
  window.{start_year, end_year}}`` and ``resolved.coverage_stamp``.
- ``resolved.facets.<axis>.{ref, request_basis}`` for the provenance, measurementMethod and
  unit axes.
- ``resolved.entities[].{ref, role}``, ``resolved.observations.series[].entities[].ref``
  and ``resolved.scope.{axis, members[].ref}``.
- ``definition`` and ``definition.identity.requested_window.{kind, include}``.
- ``spec_id`` with ``diagnostics.warnings[].{code, spec_id}`` and
  ``parts[].warnings[].{code, spec_id}``.

A bare answer passes on ``has_data`` and a breadth answer on every dimension counting
something. An exact count is checked, within 5 per cent, against the oracle's count of
the facets the answer states it serves, inside the coverage window under the requested
window's opt-in (``definition.identity.requested_window.include``), and under a ``latest``
request at the read's one period. A facet's provenance is read as the dataset it is a
member of in the bound release's code index (``CodeIndex.dataset_of``), the ref an answer
states. Under `latest` for an answer with roles, the coverage index elects one year across all
`StatVar` groups matching those facets and role bindings
(`CoverageIndex.elected_family_year`). The answer serves groups with data in that
year. Under `latest`, a place-keyed answer or an answer without an elected year uses the newest
period any group reaches and serves the groups that reach it. An observation group whose
stated facets end before the coverage window does also counts the points after its last
one from the same source's estimates continuing it (``dfo_data_tools.materialise.facets.facets.continuation``),
which the answer serves without stating their method. The statistical variables are those
the responding app states for the spec (``base.served_stat_vars``). statistical variables and places
listed twice count once. A non-role answer is counted from ``ctx.graph`` at each `StatVar` and
served place (``_served_places``). A role-bearing answer is counted from
``ctx.coverage.snapshot()``, one observation group per `StatVar` and bound role tuple, as Search reads it.
For a declared composite provenance, sum
its components' counts. The bound release's code index derives each component from the definition
(``dfo_data_tools.indexes.code_index.model.composites.component_identities``). Count each under its table's provenance
inside its years, with an open role read within the population the component binds it
to (``_counted_reads``).

If the coverage stamp differs (`coverage_stamp_mismatch`), this check cannot verify
the answer. A base mismatch cannot count as a baseline pass. A head mismatch is n/a
and cannot count as a regression. A part
the check cannot count is n/a, with the reason in the detail: a role-bearing answer mixing
``observationAbout`` with a flow role; a converted answer whose conversion left rows out of
its count. A non-role answer with a partial preview whose planned places are not on the
wire. A non-role answer naming no place at all. A non-role answer at whose places the
graph has no records, as at a region node; a requested window whose ``include`` has a
kind the read does not recognise as opt-in (``unknown_window_include``), and a composite answer whose
components the code index cannot derive. A failed graph, coverage or members read
(``base.READ_ERRORS``), a missing client, or no bound release to read a facet's dataset
from, is an infrastructure result. Any other error propagates.

The check reads the graph once per definite part, so it registers ``modal_only``: the driver
runs it on the modal sample alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast, get_args

from dfo_apis.search.eval.checks.base import (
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
    read_path,
    register,
    run_part,
    served_stat_vars,
    unreached,
    unverifiable,
)
from dfo_apis.search.eval.checks.specs import SpecView
from dfo_apis.search.eval.corpus.cases import Case, StatusExpect
from dfo_apis.search.families.identity_edit import population_members
from dfo_apis.search.models.parts.warning_codes import (
    CURRENCY_UNMAPPED_OMITTED,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_SERIES_TRUNCATED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow, in_window
from dfo_apis.search.retrieval.materialise.role_scope import (
    COVERAGE_ROLE_FOR_AXIS,
    facet_from_coverage,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.release import ReleaseNotBound
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    CompositeNotServable,
    component_identities,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    SourceNotInFamily,
    identity_family_query,
    index_family,
)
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

_FACET_AXIS_FIELDS = {
    "provenance": "provenance_id",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}
"""The `Facet` field holding each axis of `resolved.facets`."""

type _DatasetOf = Callable[[str], str]
"""The dataset a provenance's rows carry (`CodeIndex.dataset_of` of the bound release)."""

type _Stated = tuple[str | None, bool]
"""One axis of `resolved.facets`: its `ref`, and whether a `request_basis` binds it."""

type _FacetGroup = tuple[tuple[str | None, ...], Cadence | None]
"""A facet's provenance, measurement method and unit, and its cadence
(`materialise.facets.cadences_by_member`): what the facets one dispatch serves share."""

_PARTIAL_PREVIEW_CODES = frozenset(
    {OBSERVATIONS_PROBE_FAILED, OBSERVATIONS_TIMED_OUT, OBSERVATIONS_SERIES_TRUNCATED}
)
"""Warnings a preview carries when it delivered some of its planned series, whose count the
engine states over every planned series."""


def _axis_admits(stated: _Stated | None, value: str | None) -> bool:
    """Whether a facet including `value` on an axis is one the answer states it serves there.

    An axis stating a `ref` admits the facets including it, and an axis the answer omits
    admits the facets declaring no value on it. An axis stating `per_series` names no
    value, and a unit bound through the request form states the currency it converts to,
    so both admit every value.
    """
    if stated is None:
        return value is None
    ref, converts = stated
    if ref is None or converts:
        return True
    return value == ref


def _axis_values(facet: object, dataset_of: _DatasetOf) -> tuple[str | None, ...]:
    """`facet`'s value on each axis of `_FACET_AXIS_FIELDS`, its provenance read as the
    dataset it is a member of (`dataset_of`), the value an answer states."""
    values = []
    for axis, attribute in _FACET_AXIS_FIELDS.items():
        value = cast("str | None", getattr(facet, attribute, None))
        values.append(dataset_of(value) if axis == "provenance" and value is not None else value)
    return tuple(values)


def _stated_groups(
    facets: Sequence[Facet], stated: Mapping[str, _Stated], dataset_of: _DatasetOf
) -> dict[_FacetGroup, list[Facet]]:
    """The facets of one observation group that `stated` admits on every axis (`_axis_admits`), by
    group. A group is one cadence of one provenance, measurement method and unit, since a
    dispatch serves one observation period per group (`dfo_data_tools.materialise.facets.group_facets.group_served`).
    An observation group whose admitted facets form several groups is one the answer does not pin to a
    single group."""
    (cadence_of,) = cadences_by_member([facets])
    groups: dict[_FacetGroup, list[Facet]] = {}
    for facet in facets:
        values = _axis_values(facet, dataset_of)
        if all(
            _axis_admits(stated.get(axis), value)
            for axis, value in zip(_FACET_AXIS_FIELDS, values, strict=True)
        ):
            key = (values, cadence_of.get(facet.facet_id or ""))
            groups.setdefault(key, []).append(facet)
    return groups


def _group_points(group: Sequence[Facet], *, window: TimeWindow | None) -> int:
    """The points one observation group serves from `group` inside `window`, one per distinct date
    across the group's facets. Without a window, if a facet has observations and incomplete dates, sum the
    observation counts of all facets in the group."""
    if window is None and any(
        f.obs_count > 0 and not (f.dates and f.dates_complete) for f in group
    ):
        return sum(f.obs_count for f in group)
    return len({d for f in group for d in f.dates if in_window(d, window)})


def _series_points(
    group: Sequence[Facet], facets: Sequence[Facet], *, window: TimeWindow | None
) -> int:
    """The points one observation group serves from `group` (`_group_points`) and from the facets of
    the observation group's `facets` continuing it past its last period inside `window`, chosen as the
    engine and a mint choose them (`dfo_data_tools.materialise.facets.facets.continuation`, at the cadence of the
    group's lead facet). A continuing facet serves only its dates after the group's last
    period (`dfo_data_tools.materialise.frames.columnar.continuation_mask`). Both are read as their datasets'
    (`dfo_data_tools.materialise.facets.candidates.read_as_datasets`), so a facet of another member of the group's
    declared dataset continues it, as in a mint."""
    points = _group_points(group, window=window)
    if window is None or window.end_year is None:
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
    """The newest period `group`'s facets state (`dfo_data_tools.materialise.vocabulary.window.latest_period`), which a read of that group alone serves
    under `latest`."""
    return latest_period(f.latest_date or max(f.dates, default=None) for f in group)


def _add_totals(totals: int, other: int) -> int:
    """The bitset of every sum of a total in `totals` and one in `other`."""
    sums = 0
    while other:
        low = other & -other
        sums |= totals << (low.bit_length() - 1)
        other ^= low
    return sums


def _latest_totals(series_latest: Sequence[Sequence[str | None]], window: TimeWindow | None) -> int:
    """Bitset of totals under `latest`, using the newest periods available to each
    observation group under its facet selections (`_group_latest`).

    The read serves the newest period any group's facets reach, and one point from
    each observation group whose selected facets reach it (`dfo_data_tools.materialise.vocabulary.window.latest_period`, the rule
    `dfo_apis.search.retrieval.plans.plan_kinds.PairPlan.served` applies). An observation group whose selected facets end
    earlier serves nothing, and a period outside `window` gives nothing. Each period `p` a
    group reaches is a branch: every observation group takes a group ending no later than `p`, and at
    least one takes a group ending at it.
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
    series_groups: Sequence[Sequence[Sequence[Facet]]], year: int, window: TimeWindow | None
) -> int:
    """Bitset of totals under `latest` at the elected `year`, using each read group's
    possible facet selections.

    An observation group serves one point when its selected facets include a point in `year` and nothing
    otherwise (`dfo_apis.search.retrieval.plans.plan_kinds.PairPlan.served`), so an observation group left with
    several groups branches on each. A year outside `window` gives nothing.
    """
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
    stated: Mapping[str, _Stated],
    *,
    window: TimeWindow | None,
    latest: bool,
    elected: int | None,
    dataset_of: _DatasetOf,
) -> int | None:
    """Bitset of possible totals across `facets_by_series`. Bit `t` is set if one facet
    selection per observation group sums to `t` points. Each group is keyed by its
    `StatVar`. Return None when the graph supplies zero facets.

    Each observation group serves the points of one stated group and of the estimates continuing it
    (`_stated_groups`, `_series_points`), and nothing when no facet matches. An observation group
    pinned to one group adds its points to every total, and an observation group left with several
    groups branches into one total per group.
    Under `latest` the read serves one period across all groups: the year `elected`
    names (`_elected_totals`), or the newest period any group reaches (`_latest_totals`). The set has at most one bit per observation the largest
    groups contain in total.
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
    """The total in the non-empty bitset `totals` nearest to `count`, the smaller on a tie."""
    below = (totals & ((1 << (count + 1)) - 1)).bit_length() - 1
    above_bits = totals >> count
    above = count + (above_bits & -above_bits).bit_length() - 1 if above_bits else -1
    if below < 0:
        return above
    if above < 0 or count - below <= above - count:
        return below
    return above


def _count_result(totals: int, expected_count: int) -> Result:
    """Score `expected_count` against the reachable total in `totals` nearest to it, within
    5 per cent."""
    observed = _nearest_total(totals, expected_count)
    reachable = totals.bit_count()
    nearest = f", nearest of {reachable} reachable totals" if reachable > 1 else ""
    tolerance = max(1, expected_count * 0.05)
    if abs(observed - expected_count) > tolerance:
        return fail(
            f"exact: count mismatch: observed={observed}, expected={expected_count}, "
            f"tolerance={tolerance:.1f}{nearest}"
        )
    return Result(
        Verdict.PASS, f"exact: observed={observed}, expected={expected_count} (within 5%){nearest}"
    )


def _unchecked(reason: str, detail: str) -> Result:
    """A definite part whose count the check cannot verify."""
    return Result(Verdict.NA, f"{reason}: {detail}")


def _role_series_facets(
    stat_vars: Sequence[str], bound: BoundRoles, coverage: CoverageSnapshot
) -> list[tuple[str, list[Facet]]]:
    """Variable and coverage facets for each group served by the read plan
    (`role_scope.pair_series`). Each group is one `StatVar` at a recipient and provider
    that match `bound`. Without a provider role there is one group per recipient."""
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
    stated: Mapping[str, _Stated], coverage: CoverageSnapshot, dataset_of: _DatasetOf
) -> Callable[[str, str], bool]:
    """Whether a coverage row's facet is one the answer states it serves on every axis
    (`_axis_admits`), given the row's variable and facet id, as `_stated_groups` admits
    the facets of an observation group."""
    metadata = coverage.index.facet_metadata

    def admits(_variable: str, facet_id: str) -> bool:
        values = _axis_values(metadata.get(facet_id), dataset_of)
        return all(
            _axis_admits(stated.get(axis), value)
            for axis, value in zip(_FACET_AXIS_FIELDS, values, strict=True)
        )

    return admits


def _spec_warning_codes(response: Mapping[str, Any], spec_id: str, ctx: ScoreContext) -> set[str]:
    """The warning codes concerning the spec `spec_id`: those naming it in the envelope or
    any part, and those naming no spec on a definite part including it. A part folded into an
    earlier part's spec shares that part's warnings, and the other parts of a conjunction
    keep separate warnings."""
    at = "diagnostics.warnings[]"
    codes = {
        read_path(w, "code", ctx, at=at)
        for w in read_path(response, "diagnostics.warnings", ctx) or []
        if read_path(w, "spec_id", ctx, at=at) == spec_id
    }
    at = f"{PartView.path}.warnings[]"
    for part in read_path(response, "parts", ctx) or []:
        carries = (
            read_path(part, "status", ctx, at=PartView.path) == "definite"
            and read_path(part, "spec.spec_id", ctx, at=PartView.path) == spec_id
        )
        for w in read_path(part, "warnings", ctx, at=PartView.path) or []:
            named = read_path(w, "spec_id", ctx, at=at)
            if named == spec_id or (named is None and carries):
                codes.add(read_path(w, "code", ctx, at=at))
    return codes


def _stated_facets(spec: SpecView, ctx: ScoreContext) -> dict[str, _Stated]:
    stated = {}
    for axis in _FACET_AXIS_FIELDS:
        facet = spec.read(f"resolved.facets.{axis}", ctx)
        if facet is not None:
            at = f"{spec.at}.resolved.facets.{axis}"
            stated[axis] = (
                read_path(facet, "ref", ctx, at=at),
                read_path(facet, "request_basis", ctx, at=at) is not None,
            )
    return stated


def _refs(items: list[Mapping[str, Any]] | None, path: str, at: str, ctx: ScoreContext) -> list:
    return [read_path(item, path, ctx, at=at) for item in items or []]


def _served_places(
    spec: SpecView, ctx: ScoreContext, *, preview_complete: bool
) -> list[str] | None:
    """Places a non-role answer serves. Use places listed in a complete preview when present.
    Otherwise use resolved entities and any `observationAbout` scope members. A region
    answer lists member places only in its observations, and an answer with no named
    place lists them only in its scope. If a partial preview names a place outside
    the entities and scope, the wire omits the full list and this returns None."""
    resolved = f"{spec.at}.resolved"
    series_at = f"{resolved}.observations.series[]"
    series_refs = [
        ref
        for series in spec.read("resolved.observations.series", ctx) or []
        for ref in _refs(
            read_path(series, "entities", ctx, at=series_at), "ref", f"{series_at}.entities[]", ctx
        )
    ]
    if preview_complete and series_refs:
        return list(dict.fromkeys(series_refs))
    planned = _refs(spec.read("resolved.entities", ctx), "ref", f"{resolved}.entities[]", ctx)
    if spec.read("resolved.scope.axis", ctx) == "observationAbout":
        members = spec.read("resolved.scope.members", ctx)
        planned += _refs(members, "ref", f"{resolved}.scope.members[]", ctx)
    if not set(series_refs) <= set(planned):
        return None
    return list(dict.fromkeys(planned))


class _UnknownInclude(ValueError):
    """A requested window's `include` has an invalid list of opt-in observation kinds."""


_HELD_KINDS: frozenset[str] = frozenset(get_args(HeldKind.__value__))


def _held_kinds(include: object) -> list[HeldKind] | None:
    """A requested window document's `include` as a list of opt-in observation kinds. Anything else raises
    `_UnknownInclude` naming the value."""
    if include is None:
        return None
    if not isinstance(include, list) or not all(kind in _HELD_KINDS for kind in include):
        raise _UnknownInclude(f"requested window include {include!r}")
    return cast(list[HeldKind], include)


def _coverage_window(spec: SpecView, ctx: ScoreContext) -> TimeWindow | None:
    """The coverage window's years with the opt-in of the requested window, which coverage
    states on the identity alone (`dfo_apis.search.retrieval.plans.coverage.stated_window`), so a
    range that opts in to projected years counts the projections continuing its observations."""
    start = spec.read("resolved.coverage.window.start_year", ctx)
    end = spec.read("resolved.coverage.window.end_year", ctx)
    if start is None and end is None:
        return None
    include = _held_kinds(spec.read("definition.identity.requested_window.include", ctx))
    return TimeWindow(start_year=start, end_year=end, include=include)


@dataclass(frozen=True)
class _CountedRead:
    """One read an exact count sums: the served statistical variables it counts, the facets it admits on
    each axis, the window it counts inside, and the parties each coverage role it leaves open
    is read within: a composite component's population
    (`dfo_data_tools.indexes.code_index.model.composites.ComponentIdentity.populations`), as Search reads it."""

    stat_vars: list[str]
    stated: Mapping[str, _Stated]
    window: TimeWindow | None
    within: Mapping[CoverageRole, frozenset[str]] = field(default_factory=dict)


def _counted_reads(
    spec: SpecView,
    stat_vars: list[str],
    stated: Mapping[str, _Stated],
    window: TimeWindow | None,
    ctx: ScoreContext,
) -> list[_CountedRead] | Result:
    """The reads an exact count sums: one read of `stat_vars` under `stated` inside `window`,
    or, for an answer whose provenance facet identifies a declared composite, one read per
    component the bound release's code index derives from the definition
    (`dfo_data_tools.indexes.code_index.model.composites.component_identities`, as Search and the Datasets mint derive
    them). Graph observations use component provenances, so each component reads the
    served statistical variables of its family under its table's provenance, inside the answer's
    window clipped to the component's, and within the population each open role binds. A
    composite whose components the index cannot derive, or a component whose family it does
    not decide, is n/a with the reason; an unbound release is an infrastructure result."""
    composite = (stated.get("provenance") or (None, False))[0]
    if composite not in DECLARED_COMPOSITES:
        return [_CountedRead(stat_vars, stated, window)]
    try:
        index = get_index()
    except ReleaseNotBound:
        return infra_error(f"composite {composite!r} derives its components from a bound release")
    try:
        components = component_identities(index, spec.read("definition.identity", ctx))
    except CompositeNotServable as exc:
        return _unchecked("composite_not_servable", f"{composite}: {exc}")
    if components is None:
        return _unchecked(
            "composite_not_bound", f"{composite} is stated but the definition binds no composite"
        )
    reads = []
    for component in components:
        try:
            family = index_family(index, identity_family_query(index, component.identity))
        except SourceNotInFamily:
            family = None
        if family is None or not family.rows:
            return _unchecked(
                "composite_component_unresolved",
                f"the code index decides no family for {composite}'s {component.role} component",
            )
        members = {row.dcid for row in family.rows}
        within = {
            COVERAGE_ROLE_FOR_AXIS[axis]: members
            for axis, members in population_members(component.populations).items()
        }
        reads.append(
            _CountedRead(
                [sv for sv in stat_vars if sv in members],
                {**stated, "provenance": (component.recipe.dataset, False)},
                clipped_window(window, component.identity.get("requested_window")),
                within,
            )
        )
    return reads


def clipped_window(window: TimeWindow | None, requested: object) -> TimeWindow | None:
    """`window` clipped to a component's `requested` window document, under the coverage
    window's opt-in or, with no coverage window, the requested window's; a window that is not
    a range clips nothing."""
    if not isinstance(requested, Mapping) or requested.get("kind") != "range":
        return window
    bounds = [(requested.get("start_year"), requested.get("end_year"))]
    if window is not None:
        bounds.append((window.start_year, window.end_year))
    start = max((s for s, _ in bounds if isinstance(s, int)), default=None)
    end = min((e for _, e in bounds if isinstance(e, int)), default=None)
    include = _held_kinds(requested.get("include")) if window is None else window.include
    return TimeWindow(start_year=start, end_year=end, include=include)


def _exact(spec: SpecView, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    stated = _stated_facets(spec, ctx)
    warning_codes = _spec_warning_codes(response, spec.read("spec_id", ctx), ctx)
    unit = stated.get("unit")
    if unit is not None and unit[1] and CURRENCY_UNMAPPED_OMITTED in warning_codes:
        return _unchecked(
            "conversion_omitted", "the count leaves out the rows the conversion omitted"
        )
    resolved = f"{spec.at}.resolved"
    try:
        served = served_stat_vars(spec, ctx)
    except MembersRefused as exc:
        return fail(str(exc))
    except READ_ERRORS as exc:
        return infra_error(f"members door: {type(exc).__name__}: {exc}")
    if served is None:
        return infra_error("an exact count reads the served StatVars; no members door")
    stat_vars = list(dict.fromkeys(served))
    latest = spec.read("definition.identity.requested_window.kind", ctx) == "latest"
    expected_count = spec.read("resolved.coverage.observation_count", ctx)
    entities_at = f"{resolved}.entities[]"
    entities = [
        (read_path(e, "ref", ctx, at=entities_at), read_path(e, "role", ctx, at=entities_at))
        for e in spec.read("resolved.entities", ctx) or []
    ]
    try:
        reads = _counted_reads(spec, stat_vars, stated, _coverage_window(spec, ctx), ctx)
    except _UnknownInclude as exc:
        return _unchecked("unknown_window_include", str(exc))
    if isinstance(reads, Result):
        return reads
    try:
        dataset_of = get_index().dataset_of
    except ReleaseNotBound:
        return infra_error("an exact count reads facets as their datasets from a bound release")

    if any(role in COVERAGE_ROLE_FOR_AXIS for _ref, role in entities):
        if ctx.coverage is None:
            return infra_error(
                "a role-bearing answer is counted from coverage; no coverage service"
            )
        try:
            snapshot = ctx.coverage.snapshot()
        except READ_ERRORS as exc:
            return infra_error(f"coverage snapshot: {type(exc).__name__}: {exc}")
        stamp = spec.read("resolved.coverage_stamp", ctx)
        if stamp is not None and stamp != snapshot.stamp:
            detail = f"answer stamp {stamp!r}, eval stamp {snapshot.stamp!r}"
            if ctx.side == "base":
                return unverifiable(f"coverage_stamp_mismatch: {detail}")
            return _unchecked("coverage_stamp_mismatch", detail)
        if not all(role in COVERAGE_ROLE_FOR_AXIS for _ref, role in entities):
            return _unchecked("mixed_entity_roles", "observationAbout beside a flow role")
        bound: dict[CoverageRole, frozenset[str]] = {}
        for ref, role in entities:
            if role != "observationAbout":
                coverage_role = COVERAGE_ROLE_FOR_AXIS[role]
                bound[coverage_role] = bound.get(coverage_role, frozenset()) | {ref}
        totals = 1
        for read in reads:
            read_bound = {**bound, **read.within}
            facets_by_series = _role_series_facets(read.stat_vars, read_bound, snapshot)
            # The rows a conversion leaves out of the election make the answer unchecked above.
            elected = (
                snapshot.index.elected_family_year(
                    selections=[SeriesSelection(variables=read.stat_vars, bound=read_bound)],
                    admits=_stated_admits(read.stated, snapshot, dataset_of),
                )
                if latest
                else None
            )
            # Without rows for the bound tuples, the only reachable total is zero.
            served_totals = _reachable_totals(
                facets_by_series,
                read.stated,
                window=read.window,
                latest=latest,
                elected=elected,
                dataset_of=dataset_of,
            )
            totals = _add_totals(totals, served_totals or 1)
        return _count_result(totals, expected_count)

    places = _served_places(spec, ctx, preview_complete=not warning_codes & _PARTIAL_PREVIEW_CODES)
    if places is None:
        return _unchecked(
            "partial_preview",
            "the partial preview's series name places outside its entities and scope",
        )
    if not places:
        return _unchecked("no_places", "the answer names no entity, series place or scope member")
    if ctx.graph is None:
        return infra_error("materialisation needs a graph client")
    try:
        by_sv = ctx.graph.observation_facets_batch(stat_vars, places, needs_dates=True)
    except READ_ERRORS as exc:
        return infra_error(f"graph observation_facets_batch: {type(exc).__name__}: {exc}")
    totals: int | None = None
    for read in reads:
        served_totals = _reachable_totals(
            [(sv, by_sv.get(sv, {}).get(place, [])) for sv in read.stat_vars for place in places],
            read.stated,
            window=read.window,
            latest=latest,
            elected=None,
            dataset_of=dataset_of,
        )
        if served_totals is not None:
            totals = served_totals if totals is None else _add_totals(totals, served_totals)
    if totals is None:
        return _unchecked("no_records", f"the graph holds no facet at {len(places)} place(s)")
    return _count_result(totals, expected_count)


def _part(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    spec = SpecView(
        f"{PartView.path}.spec",
        f"/parts/{part.index}/spec",
        read_path(part.body, "spec", ctx, at=PartView.path),
    )
    kind = spec.read("resolved.coverage.kind", ctx)
    if spec.read("resolved.coverage.has_data", ctx) is not True:
        return fail("coverage.has_data is not true")
    match kind:
        case "bare":
            return PASS
        case "breadth":
            at = f"{spec.at}.resolved.coverage.dimensions[]"
            dimensions = spec.read("resolved.coverage.dimensions", ctx) or []
            empty = [
                read_path(d, "label", ctx, at=at)
                for d in dimensions
                if (read_path(d, "count", ctx, at=at) or 0) <= 0
            ]
            return fail(f"breadth dimensions with count<=0: {empty}") if empty else PASS
        case "exact":
            return _exact(spec, response, ctx)
    return fail(f"unknown coverage kind {kind!r}")


@register("materialisation", modal_only=True)
def materialisation(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """Check each definite part's coverage in the graph or coverage index. A pass or
    n/a keeps each part's count or reason in its detail. A ``definite`` or ``mixed`` block
    asserts the check (``cases.assertion_checks``), so a part pairing with no block reads
    unreached."""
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
