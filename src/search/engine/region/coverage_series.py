"""Whether a role-bearing shape has observations at given places, read from the request's
coverage snapshot.

The availability read asks it of the places a part names (`availability.series_at_places`),
and binding repair asks it of a whole total beside them (`place_roles.holds_whole_total`),
under the slot bindings for the total's role keys. A side binds the source's total
only if one of the selected variables has observations there. A Spec that lists a side member by member asks
the same of its variables before it states the side's total
(`whole_totals.whole_total_warnings`, `series_held`). Binding repair also reads the years
in the full span of a passed-over total (`series_reach`), which the answer reports.
The pass that answers a late question from a table declaring `default_after_others` reads
the years a shape's family or a list of variables has at any place
(`years_held_anywhere`, `variables_years_held_anywhere`) and the measure
values the members its bindings elect share (`elected_measure_values`).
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
    """The years a part judges whether data is stored in before its answer settles, `None`
    when it names none or asks for the latest: for a trailing span, the years its newest
    year may lie in (`dates.DateRequest.judged`). It opts in to every excluded year the
    request may serve (`dates.DateRequest.read`), which `series_held` counts."""
    return None if date_request is None or date_request.latest else date_request.judged.read


def _held_query(
    coverage: CoverageIndex,
    variables: Iterable[str],
    bound: Mapping[RoleAxis, Collection[str]],
) -> tuple[list[str], BoundRoles] | None:
    """The variables included in `coverage` and the places `bound` gives each flow
    axis, keyed by coverage role. `None` when no flow axis binds a place or the coverage
    index contains none of `variables`."""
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
    """Whether `coverage` has an observation group of one of `variables` at the places `bound` gives
    each flow axis, serving a year within `window` once the years a read of it excludes
    are cut (`CoverageIndex.has_series`, under `window`'s opt-in). `None` when no flow
    axis binds a place or the coverage index contains none of `variables`."""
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
    """The first and last year across observations for `variables` that `coverage` has at the
        places `bound` gives each flow axis, whatever years a part asks for, less the years a
        read of `window` excludes, as `series_held` cuts them (`CoverageIndex.years_held`,
    under `window`'s opt-in). `None` when it has no such observations, no flow axis binds a
        place, or the coverage index contains none of `variables`."""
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
    """The members of `shape`'s family no value of `bindings` contradicts
    (`bound_values.bound_value_filter_facts`). The family is the rows its part may answer
    from (`part_member_rows`), else its recalled members."""
    rows = part_member_rows(shape, get_index())
    members: dict[str, MemberFacts] = (
        {row.dcid: IndexMemberFacts(row=row) for row in rows}
        if rows
        else {dcid: ArcsMemberFacts(arcs=arcs) for dcid, arcs in (shape.sv_arc_facts or {}).items()}
    )
    return bound_value_filter_facts(members, bound_values_from_bindings(bindings))


def _elected_variables(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> list[str]:
    """The dcids of `_elected_members`. `bindings` that bind no value contradict no member,
    so none is read."""
    if bound_values_from_bindings(bindings):
        return list(_elected_members(shape, bindings))
    rows = part_member_rows(shape, get_index())
    return list(dict.fromkeys(row.dcid for row in rows) if rows else shape.sv_arc_facts or ())


def _family_at(
    state: ResolveState,
    shape: ShapeDraft,
    sets: Mapping[EntityRoleKey, Sequence[PlaceSet]],
    bindings: Sequence[SlotBindingDraft],
) -> tuple[list[str], dict[RoleAxis, list[str]]]:
    """The variables of role-bearing `shape`'s family `bindings` elect, and the places
    `sets` bind on each flow axis, as `holds_series` and `series_reach` read them."""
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
    """Whether role-bearing `shape`'s family has observations at `sets`, the place sets bound
    on each role, within the part's requested years (`series_held`). A set gives its node
    and its members. The family is the rows its part may answer from (`part_member_rows`),
    else its recalled members, less those asserting a value `bindings` does not bind
    (`bound_values.bound_value_filter_facts`). `None` when no flow role binds a place or
    the coverage index has no such member."""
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
    """The reporting provenances in `provenances` that file observations for
    `shape`'s family at the places bound on each role in `sets`,
    serving a year within the part's requested window (`requested_window`), read from the
    request's coverage snapshot (`CoverageIndex.series_years`, keeping the facets each
    provenance names in `CoverageIndex.facet_metadata`). Empty when no flow role binds a
    place or the coverage index contains none of the family."""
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
    """The provenances of `provenances` with a facet among those one read of `variables`
    under `bound` serves inside `window` (`CoverageIndex.series_years`). The read filters
    roles, window and excluded years once, and a row keeps or loses its year independently
    facet, so the facets left name each provenance that files an observation group."""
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
    """The values the members of `shape`'s family `bindings` elect (`_elected_members`)
    share on the measure index's axes, such as flow type and netting basis
    (`measure_families.observed_measure_values`). `None` when they elect no member or the
    members disagree."""
    members = list(_elected_members(shape, bindings).values())
    return observed_measure_values(get_measure_index().axes, members)


def years_held_anywhere(state: ResolveState, shape: ShapeDraft) -> frozenset[int]:
    """The years any observation for `shape`'s family has at any place, less the years a read
    of the part's requested years excludes (`CoverageIndex.years_held`, under the
    window's opt-in). The family is the rows its part may answer from (`part_member_rows`),
    else its recalled members. Empty when the coverage index has no year of them."""
    rows = part_member_rows(shape, get_index())
    variables = [row.dcid for row in rows] if rows else list(shape.sv_arc_facts or ())
    return variables_years_held_anywhere(state, variables)


def variables_years_held_anywhere(state: ResolveState, variables: Sequence[str]) -> frozenset[int]:
    """The years any observation for `variables` has at any place, less the years a read of the
    part's requested years excludes (`CoverageIndex.years_held`, under the window's
    opt-in). Empty when the coverage index has no year of them."""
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
    """Whether `shape`'s family, as `holds_series` reads it, has an observation group at `sets` within
    `window`, and where it contains none there and `window` names years, the first and last
    year it has an observation group at `sets` over every year (`series_span`). The span is `None`
    otherwise, or where it has no observations there at all."""
    variables, bound = _family_at(state, shape, sets, bindings)
    coverage = state.coverage.index
    held = series_held(coverage, variables=variables, bound=bound, window=window)
    if held is not False or window is None:
        return held, None
    return held, series_span(coverage, variables=variables, bound=bound, window=window)
