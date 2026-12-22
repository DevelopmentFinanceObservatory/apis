"""The availability read: whether each admissible reading of a part has data where the
question asks, D(x) under the status rule (`region.status_rule`).

A part that names places reads D at them: a subject-only reading from the observations at
the named countries, the nodes of the sets the part names and their members, within the
requested years where the probe states them. A role-bearing reading from the coverage
snapshot, on the roles the places bind (`series_at_places`). A part that names no place
reads D in the default scope each subject-only reading declares, from the default-scope
presence read (`place.read_default_presence`): data anywhere in that scope. A role-bearing
reading with no place leaves D unknown, and its read decides.

Derive reads the named countries for every recalled `StatVar` (`ShapeDraft.place_available`),
so a part naming only countries does not make any further read for D. A part naming a set makes one
more at every place the part names (`read_menu_availability`), over the menu's subject-only
statistical variables. That read covers every member of every set: a sample can show data present but
never absent. The request deadline and a response byte cap bound it.
Each read stamps the places it covered on the shape (`ShapeDraft.availability_places`), and
a read that did not find any data settles D as absent only when it covered every place the part
names (`asked_places`). A failed read, a slow or oversized one among them, leaves D unknown,
which is no evidence either way, and so does a read of fewer places than the part names.

One more read settles no D. Where `max_candidates` cuts the breakdowns of a family with no
total, the family's members recall did not return are read at the shape's
`availability_places`, countries alone included, so the cut ranks each breakdown by its
data in the years asked for (`phase_place_materialise._breakdown_coverage`). That read
stamps nothing on the shape, and a part naming no place makes none.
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
    """Return a collision-free key for one derived shape group. Each copy of a shape
    narrowed to another breakdown (`ShapeDraft.omitted_slots`) is a separate group."""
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
    """What tells one alternate's reading from another's: its shape's group
    (`_shape_group_key`) and the values its constraint slots bind, which differ
    between the copies of one shape offered per currency. Its place slots are left out, since
    reading an alternate settles them."""
    bound = sorted(
        (b.property_dcid, tuple(b.value_dcids))
        for b in bindings
        if b.property_dcid is not None and b.value_dcids
    )
    return (*_shape_group_key(shape), *bound)


def asked_places(place_sets: Mapping[str, PlaceSet]) -> list[str]:
    """Every place the part names: each set's node, then its members, without repeats."""
    places: list[str] = []
    for place_set in place_sets.values():
        if place_set.node is not None:
            places.append(place_set.node.dcid)
        places.extend(place_set.members or ())
    return list(dict.fromkeys(places))


def menu_read_places(
    place_sets: Mapping[str, PlaceSet], derive_places: Sequence[str] | None
) -> list[str]:
    """The places the menu's availability read covers, empty when derive's probe at
    `derive_places`, the named countries, already read every place the part names. Else
    every place the part names (`asked_places`)."""
    places = asked_places(place_sets)
    return [] if set(places) <= set(derive_places or ()) else places


def read_menu_availability(
    shapes: Sequence[ShapeDraft],
    *,
    graph: EngineGraphClient,
    places: Sequence[str],
    deadline: float | None,
) -> tuple[list[ShapeDraft], bool]:
    """`shapes` with each subject-only one's coverage at `places`
    (`ShapeDraft.named_place_coverage`) and those places (`ShapeDraft.availability_places`),
    from one batched facet read over their statistical variables, and whether that read failed.

    The read is bounded by `deadline`, the request's monotonic deadline, by the
    fail-open budget (`read_coverage`) and by the response byte cap
    (`sdmx_max_bytes`). A failed read, a slow or oversized one among
    them, is noted as lost (`degraded_reads.note_degraded_read`) and leaves every shape as
    it was. Derive's read covers fewer places than `places`, so an absence it found settles
    nothing there (`_subject_has_data`) and D stays unknown. Role-bearing shapes are left as
    they are: the subject facets this read sees do not have their observations. Derive's
    availability at the named countries (`ShapeDraft.place_available`), which the slot
    defaults read, stays as derive read it."""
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
    """The places among `places` at which each of `stat_vars` has observations, each with
    the years its facets contain (`reading_coverage.observed_years`), from batched facet
    reads in the chunks standard retrieval reads (`standard_members.facet_reads`), each bounded by
    `deadline`, the fail-open budget from the first read on, shared by every chunk
    (`degraded_reads.fail_open_reads`), and the response byte
    cap (`sdmx_max_bytes`). `None` when a read fails, a slow or oversized one among them,
    noted as the lost `read` (`degraded_reads.note_degraded_read`)."""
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
    """Reads whether a role-bearing shape has observations at the part's places
    (`series_at_places`)."""

    def __call__(
        self,
        shape: ShapeDraft,
        assignment: PlaceAssignment | None = None,
        /,
        *,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> bool | None: ...


def series_at_places(state: ResolveState) -> SeriesReader:
    """Whether each role-bearing shape's family, less the members asserting a value
    `bindings` does not bind, has observations at the places the part names, on the roles an
    assignment binds them to, else on those `bind_place_roles` gives
    (`coverage_series.holds_series`). `None` when the shape is subject-only, refuses the
    places, binds none, or has no member in the coverage index."""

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
    """Whether a role-bearing shape's members tie in the role-class election for the roles
    `bind_place_roles` binds the part's places to, before any slot is bound
    (`bound_values.role_classes_tie`). `False` for a subject-only shape and one that
    refuses the places or binds none."""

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
    """What the coverage read finds on each flow axis with the place the part names without
    a direction on it, the read `undirected.settle_undirected_axis` settles the axis from.
    A shape reads each axis it can place the place on (`place_roles.undirected_readings`):
    `True` where that reading has observations at the places, `False` where it has none,
    `None` where the read cannot tell (`series_at_places`). An axis no shape can place the
    place on is absent. The read uses the in-process coverage snapshot alone."""
    series = series_at_places(state)
    reads: dict[RoleAxis, set[bool | None]] = {}
    for shape in shapes:
        for axis, reading in undirected_readings(state, shape):
            reads.setdefault(axis, set()).add(series(shape, reading))
    return {axis: frozenset(found) for axis, found in reads.items()}


def _in_window(coverage: Mapping[str, ReadingCoverage], window: TimeWindow) -> bool:
    """Whether some member has a point at some place inside `window`, or may: a span the
    probe states without its years counts when it overlaps the window."""
    return any(holds_in(by_place, window) for by_place in coverage.values())


def _subject_has_data(
    shape: ShapeDraft, date_request: DateRequest | None, *, asked: Collection[str]
) -> bool | None:
    """D at `asked`, the places the part names, for a subject-only shape: whether a member
    contains data at a place the probe read, inside the requested years when the probe states
    them.

    The menu read over every place the part names (`ShapeDraft.named_place_coverage`)
    settles D where it ran, else derive's read at the named countries. Both reads cover the
    shape's recalled members and state each facet's first and last years. A read that found
    nothing, or nothing inside the requested years, settles D as absent only where it
    covered every asked place (`ShapeDraft.availability_places`). Else D stays unknown. So
    does a read that found nothing for a shape the code index includes, whose family contains
    members recall did not return."""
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
    """D in the default scope a subject-only shape declares: whether a member's default
    scope has a place. Unknown when the presence read does not cover every member."""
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
    """D(x) for `shape`: whether it has data where the part asks, `None` when no read
    settled it. `series` is the part's coverage reader (`series_at_places`), built once per
    caller, and `assignment` the role assignment to read a role-bearing shape on, else the
    one `bind_place_roles` gives."""
    if names_a_place(state):
        if is_role_bearing(shape):
            read = series if series is not None else series_at_places(state)
            return read(shape, assignment)
        return _subject_has_data(shape, state.date_request, asked=asked_places(state.place_sets))
    if is_role_bearing(shape):
        return None
    return _default_scope_has_data(shape, state.default_presence)
