"""The availability read: whether each admissible reading of a part has data where the question
asks, D(x) under `region.status_rule`.

A read that finds nothing settles D as absent only when it covered every place the part names. A
failed read, or one of fewer places, leaves D unknown, which is no evidence either way. A
role-bearing reading with no place also leaves D unknown, and its read decides.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Protocol

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.series.reading_coverage import (
    ReadingCoverage,
    holds_in,
    observed_years,
)
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    role_classes_tie,
)
from dfo_apis.search.families.values.measure_election import (
    shape_query,
)
from dfo_apis.search.families.values.measure_families import (
    index_carries_shape,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.materialise.standard_members import facet_reads
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.region.coverage_series import holds_series, requested_window
from search.engine.region.place_roles import (
    PlaceAssignment,
    bind_place_roles,
    names_a_place,
    undirected_readings,
)
from search.engine.region.place_set import PlaceSet
from search.engine.region.state import ResolveState

type _ShapeGroupKey = tuple[str, str, str, str, str | None, str | None, bool, frozenset[str]]


def _shape_group_key(shape: ShapeDraft) -> _ShapeGroupKey:
    return (
        shape.shape_id,
        shape.pop_type_dcid,
        shape.meas_prop_dcid,
        shape.stat_type_dcid,
        shape.meas_qual_dcid,
        shape.meas_denom_dcid,
        shape.meas_denom_unresolved,
        shape.omitted_slots,
    )


def reading_key(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> tuple[object, ...]:
    """What tells alternates apart: the shape group and constraint slot values. Place slots are left
    out, since reading an alternate settles them.
    """
    bound = sorted(
        (b.property_dcid, tuple(b.value_dcids))
        for b in bindings
        if b.property_dcid is not None and b.value_dcids
    )
    return (*_shape_group_key(shape), *bound)


def asked_places(place_sets: Mapping[str, PlaceSet]) -> list[str]:
    places: list[str] = []
    for place_set in place_sets.values():
        if place_set.node is not None:
            places.append(place_set.node.dcid)
        places.extend(place_set.members or ())
    return list(dict.fromkeys(places))


def menu_read_places(
    place_sets: Mapping[str, PlaceSet], derive_places: Sequence[str] | None
) -> list[str]:
    """The places the menu's availability read covers, empty when derive's probe already read them
    all.
    """
    places = asked_places(place_sets)
    return [] if set(places) <= set(derive_places or ()) else places


def read_menu_availability(
    shapes: Sequence[ShapeDraft],
    *,
    graph: EngineGraphClient,
    places: Sequence[str],
    deadline: float | None,
) -> tuple[list[ShapeDraft], bool]:
    """`shapes` with each subject-only one's coverage at `places`, and whether the read failed.

    A failed read is noted as lost and leaves every shape as it was. Role-bearing shapes are
    skipped, since subject facets do not have their observations.
    """
    subject = [shape for shape in shapes if not is_role_bearing(shape)]
    stat_vars = list(dict.fromkeys(sv for shape in subject for sv in (shape.sv_arc_facts or {})))
    if not stat_vars or not places:
        return list(shapes), False
    coverage = read_coverage(
        stat_vars, graph=graph, places=places, deadline=deadline, read="menu availability"
    )
    if coverage is None:
        return list(shapes), True
    read: list[ShapeDraft] = []
    for shape in shapes:
        if is_role_bearing(shape):
            read.append(shape)
            continue
        at = {sv: coverage.get(sv, {}) for sv in (shape.sv_arc_facts or {})}
        read.append(
            dataclasses.replace(
                shape, named_place_coverage=at, availability_places=frozenset(places)
            )
        )
    return read, False


def read_coverage(
    stat_vars: Sequence[str],
    *,
    graph: EngineGraphClient,
    places: Sequence[str],
    deadline: float | None,
    read: str,
) -> dict[str, ReadingCoverage] | None:
    """The places at which each of `stat_vars` has observations, with the years its facets contain.

    None when any chunk's read fails, noted as the lost `read`. All chunks share one fail-open
    budget.
    """
    probe: dict[str, dict[str, list[Facet]]] | None = None
    with fail_open_reads(
        read,
        budget_s=settings().fail_open_read_budget_s,
        about={"stat_vars": len(stat_vars), "places": len(places)},
    ):
        read_facets: dict[str, dict[str, list[Facet]]] = {}
        for chunk in facet_reads(stat_vars, places):
            read_facets.update(
                graph.observation_facets_batch(
                    chunk,
                    list(places),
                    False,
                    max_bytes=settings().sdmx_max_bytes,
                    deadline=deadline,
                )
            )
        probe = read_facets
    if probe is None:
        return None
    return {
        sv: {
            place: years
            for place, facets in by_place.items()
            if (years := observed_years(facets)) is not None
        }
        for sv, by_place in probe.items()
    }


class SeriesReader(Protocol):
    def __call__(
        self,
        shape: ShapeDraft,
        assignment: PlaceAssignment | None = None,
        /,
        *,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> bool | None: ...


def series_at_places(state: ResolveState) -> SeriesReader:
    """Whether each role-bearing shape's family has observations at the part's places. None for a
    subject-only shape, one that refuses or binds no place, or no member in the coverage index.
    """

    def read(
        shape: ShapeDraft,
        assignment: PlaceAssignment | None = None,
        /,
        *,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> bool | None:
        if not is_role_bearing(shape):
            return None
        bound_roles = bind_place_roles(state, shape) if assignment is None else assignment
        if isinstance(bound_roles, str) or bound_roles.binds_no_place:
            return None
        return holds_series(state, shape, bound_roles.sets, bindings=bindings)

    return read


def role_classes_tie_at(state: ResolveState) -> Callable[[ShapeDraft], bool]:
    """Whether a role-bearing shape's members tie in the role-class election, before any slot is
    bound.
    """

    def read(shape: ShapeDraft) -> bool:
        if not is_role_bearing(shape):
            return False
        bound_roles = bind_place_roles(state, shape)
        if isinstance(bound_roles, str) or bound_roles.binds_no_place:
            return False
        keys = bound_roles.role_keys
        return role_classes_tie(shape, shape_query(shape, (), keys.bound, open_role_keys=keys.open))

    return read


def undirected_series(
    state: ResolveState, shapes: Sequence[ShapeDraft]
) -> Mapping[RoleAxis, frozenset[bool | None]]:
    """What the coverage read finds on each flow axis for a place named without a direction: True,
    False, or None where it cannot tell. An axis no shape can place it on is absent.
    """
    series = series_at_places(state)
    reads: dict[RoleAxis, set[bool | None]] = {}
    for shape in shapes:
        for axis, reading in undirected_readings(state, shape):
            reads.setdefault(axis, set()).add(series(shape, reading))
    return {axis: frozenset(found) for axis, found in reads.items()}


def _in_window(coverage: Mapping[str, ReadingCoverage], window: TimeWindow) -> bool:
    """Whether a member may have a point inside `window`. A span without stated years counts when it
    overlaps.
    """
    return any(holds_in(by_place, window) for by_place in coverage.values())


def _subject_has_data(
    shape: ShapeDraft, date_request: DateRequest | None, *, asked: Collection[str]
) -> bool | None:
    """D at `asked` for a subject-only shape.

    Absence is settled only where the read covered every asked place, and never for an index shape
    that found nothing, since its family has members recall did not return.
    """
    if shape.named_place_coverage is not None:
        coverage: Mapping[str, ReadingCoverage] | None = shape.named_place_coverage
        available: bool | None = any(coverage.values())
    else:
        coverage = shape.member_coverage
        available = shape.place_available
    covered = shape.availability_places.issuperset(asked)
    if available is False and (not covered or index_carries_shape(shape)):
        return None
    if not available:
        return available
    window = requested_window(date_request)
    if window is None or coverage is None or _in_window(coverage, window):
        return True
    return False if covered else None


def _default_scope_has_data(shape: ShapeDraft, presence: ConsultedPresence | None) -> bool | None:
    """D in a subject-only shape's default scope, unknown when the presence read misses a member."""
    members = list(shape.sv_arc_facts or ())
    if presence is None or not members or not all(presence.covers(sv) for sv in members):
        return None
    return presence.consulted_any_places(members)


def has_data_where_asked(
    state: ResolveState,
    shape: ShapeDraft,
    *,
    series: SeriesReader | None = None,
    assignment: PlaceAssignment | None = None,
) -> bool | None:
    """Whether `shape` has data where the part asks, None when no read settled it."""
    if names_a_place(state):
        if is_role_bearing(shape):
            read = series if series is not None else series_at_places(state)
            return read(shape, assignment)
        return _subject_has_data(shape, state.date_request, asked=asked_places(state.place_sets))
    if is_role_bearing(shape):
        return None
    return _default_scope_has_data(shape, state.default_presence)
