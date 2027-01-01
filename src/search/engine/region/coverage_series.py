"""Whether a role-bearing shape has observations at given places, read from the request's coverage
snapshot.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.families.series.member_facts import (
    ArcsMemberFacts,
    IndexMemberFacts,
    MemberFacts,
)
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    bound_value_filter_facts,
)
from dfo_apis.search.families.values.measure_election import (
    bound_values_from_bindings,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    observed_measure_values,
)
from dfo_apis.search.families.values.walked_members import (
    part_member_rows,
)
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.materialise.role_scope import COVERAGE_ROLE_FOR_AXIS
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.region.place_set import PlaceSet

if TYPE_CHECKING:
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from search.engine.region.state import ResolveState


def requested_window(date_request: DateRequest | None) -> TimeWindow | None:
    """The years a part judges stored data in before its answer settles, None for no years or the
    latest. It opts in to every excluded year the request may serve.
    """
    return None if date_request is None or date_request.latest else date_request.judged.read


def _held_query(
    coverage: CoverageIndex,
    variables: Iterable[str],
    bound: Mapping[RoleAxis, Collection[str]],
) -> tuple[list[str], BoundRoles] | None:
    by_role = {
        COVERAGE_ROLE_FOR_AXIS[axis]: frozenset(dcids)
        for axis, dcids in bound.items()
        if axis in COVERAGE_ROLE_FOR_AXIS and dcids
    }
    covered = [dcid for dcid in variables if coverage.covers(dcid)]
    if not by_role or not covered:
        return None
    return covered, by_role


def series_held(
    coverage: CoverageIndex,
    *,
    variables: Iterable[str],
    bound: Mapping[RoleAxis, Collection[str]],
    window: TimeWindow | None,
) -> bool | None:
    """Whether `variables` have data at the bound places within `window`, after excluded years are
    cut. None when no flow axis binds a place or coverage has none of the variables.
    """
    query = _held_query(coverage, variables, bound)
    if query is None:
        return None
    covered, by_role = query
    return coverage.has_series(
        variables=covered,
        bound=by_role,
        first_year=None if window is None else window.start_year,
        last_year=None if window is None else window.end_year,
        include=frozenset() if window is None else window.opt_in,
    )


def series_span(
    coverage: CoverageIndex,
    *,
    variables: Iterable[str],
    bound: Mapping[RoleAxis, Collection[str]],
    window: TimeWindow | None,
) -> tuple[int, int] | None:
    """The first and last year of data at the bound places over all years, less those a read of
    `window` excludes. None when there are none.
    """
    query = _held_query(coverage, variables, bound)
    if query is None:
        return None
    covered, by_role = query
    years = coverage.years_held(
        variables=covered,
        bound=by_role,
        include=frozenset() if window is None else window.opt_in,
    )
    if not years:
        return None
    return min(years), max(years)


def _elected_members(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> dict[str, MemberFacts]:
    """The members of `shape`'s family that no value of `bindings` contradicts."""
    rows = part_member_rows(shape, get_index())
    members: dict[str, MemberFacts] = (
        {row.dcid: IndexMemberFacts(row=row) for row in rows}
        if rows
        else {dcid: ArcsMemberFacts(arcs=arcs) for dcid, arcs in (shape.sv_arc_facts or {}).items()}
    )
    return bound_value_filter_facts(members, bound_values_from_bindings(bindings))


def _elected_variables(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> list[str]:
    if bound_values_from_bindings(bindings):
        return list(_elected_members(shape, bindings))
    return _family_variables(shape)


def _family_at(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
    bindings: Sequence[SlotBindingDraft],
) -> tuple[list[str], dict[RoleAxis, list[str]]]:
    bound = {
        axis: [
            dcid
            for place_set in placed
            for dcid in (*place_set.dcids("default"), *place_set.dcids("members"))
        ]
        for axis, placed in sets.items()
        if axis in COVERAGE_ROLE_FOR_AXIS
    }
    return _elected_variables(shape, bindings), bound


def holds_series(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
    *,
    bindings: Sequence[SlotBindingDraft] = (),
) -> bool | None:
    """Whether the family has observations at `sets` within the requested years. None when no flow
    role binds a place or coverage has no such member.
    """
    variables, bound = _family_at(state, shape, sets, bindings)
    return series_held(
        state.coverage.index,
        variables=variables,
        bound=bound,
        window=requested_window(state.date_request),
    )


def reporters_at(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
    *,
    provenances: Collection[str],
) -> frozenset[str]:
    """The provenances among `provenances` that file observations for the family at `sets` within
    the requested window.
    """
    coverage = state.coverage.index
    variables, bound = _family_at(state, shape, sets, ())
    query = _held_query(coverage, variables, bound)
    if query is None:
        return frozenset()
    covered, by_role = query
    return _filing_provenances(
        coverage,
        variables=covered,
        bound=by_role,
        provenances=frozenset(provenances),
        window=requested_window(state.date_request),
    )


def _filing_provenances(
    coverage: CoverageIndex,
    *,
    variables: Sequence[str],
    bound: BoundRoles,
    provenances: frozenset[str],
    window: TimeWindow | None,
) -> frozenset[str]:
    metadata = coverage.facet_metadata

    def admits(_variable: str, facet: str) -> bool:
        named = metadata.get(facet)
        return named is not None and named.provenance_id in provenances

    found = coverage.series_years(
        variables=variables,
        bound=bound,
        admits=admits,
        first_year=None if window is None else window.start_year,
        last_year=None if window is None else window.end_year,
        include=frozenset() if window is None else window.opt_in,
    )
    if found is None:
        return frozenset()
    return frozenset(
        named.provenance_id
        for kept in found.variables.values()
        for facet in kept.facet_ids
        if (named := metadata.get(facet)) is not None and named.provenance_id is not None
    )


def elected_measure_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> MeasurePartition | None:
    """The measure-axis values the elected members share, None where there are none or they
    disagree.
    """
    members = list(_elected_members(shape, bindings).values())
    return observed_measure_values(get_measure_index().axes, members)


def _family_variables(shape: ShapeDraft) -> list[str]:
    rows = part_member_rows(shape, get_index())
    return list(dict.fromkeys(row.dcid for row in rows)) if rows else list(shape.sv_arc_facts or ())


def years_held_anywhere(state: ResolveState, shape: ShapeDraft) -> frozenset[int]:
    """The years the family has at any place, less those the requested years exclude."""
    return variables_years_held_anywhere(state, _family_variables(shape))


def variables_years_held_anywhere(state: ResolveState, variables: Sequence[str]) -> frozenset[int]:
    window = requested_window(state.date_request)
    return state.coverage.index.years_held(
        variables=variables, include=frozenset() if window is None else window.opt_in
    )


def series_reach(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
    *,
    bindings: Sequence[SlotBindingDraft] = (),
    window: TimeWindow | None,
) -> tuple[bool | None, tuple[int, int] | None]:
    """Whether the family has data at `sets` within `window`, and where it has none there, the first
    and last year it has at them over all years.
    """
    variables, bound = _family_at(state, shape, sets, bindings)
    coverage = state.coverage.index
    held = series_held(coverage, variables=variables, bound=bound, window=window)
    if held is not False or window is None:
        return held, None
    return held, series_span(coverage, variables=variables, bound=bound, window=window)
