"""Assign the query's place sets to a shape's roles, and settle each set to the places a Spec binds.

The elected shape and every alternate assign through `bind_place_roles`, so an alternate's role keys
follow its role declaration. Assignment keeps each set whole. `settle_place_sets` then gives it one
reading, its node, total or members. A set is one place key (`place_key`): two texts that name one
node are one set on every role and in every reading. A shape also binds a whole total
(`whole_totals`) on at most one side.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

from dfo_apis.search.binding.bind_repair import word_stated
from dfo_apis.search.binding.whole_reading import (
    WholeReading,
    total_label,
    whole_population,
    whole_reading,
)
from dfo_apis.search.families.places.named_group import NamedGroup
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.series_declarations import declared_side
from dfo_apis.search.families.shape import (
    ShapeDraft,
    declared_role_names,
    entities_by_role,
    is_role_bearing,
    required_role_names,
    role_names_by_axis,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    declared_datasets,
    ratio_base_axis,
    shape_part_datasets,
    shape_vocabulary,
)
from dfo_apis.search.families.values.measure_families import (
    shape_datasets,
    shape_family,
    shape_five_tuple,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    phrases_within,
)
from dfo_apis.search.models.request import (
    MAX_DIRECTION_READINGS,
)
from dfo_apis.search.models.spec.scope import (
    Entry,
)
from dfo_apis.search.models.terms.role_kinds import entity_kind_of, role_takes
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.reading.matches.qualifier_lookup import CONNECTIVES
from dfo_apis.search.reading.matches.qualifier_match import read_by_vocabulary
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
)
from dfo_apis.search.reading.words.role_text import (
    asks_members,
    axis_parties,
    role_contradicted,
)
from dfo_apis.search.render.facts.departure_fact import UndirectedRule
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved
from dfo_apis.search.scope.axes.region import (
    REGION_RULE,
    counts_oecd_region,
    published_residuals,
    sums_recipients,
)
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.vocabulary import REGION_MEMBERS_AND_RESIDUALS, REGION_MEMBERS_ONLY
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow, PartyWord
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize, word_tokens
from dfo_data_tools.indexes.code_index.views.donor_classes import table_exclusions
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.indexes.code_index.views.members import (
    family_declares_roles,
    reports_overlapping_accounts,
)
from dfo_data_tools.indexes.entity_resolution.types import Group, Kind, Resolved, entity_kind
from dfo_data_tools.platform.vocabulary.roles import (
    FlowFamily,
    RoleAxis,
    axis_for_role,
    role_axis_for_text,
)
from search.engine.region.coverage_series import holds_series, reporters_at
from search.engine.region.decisions import PlaceSetNotAdmittedError, PlaceSetTooLargeError
from search.engine.region.place_set import PlaceNode, PlaceReading, PlaceSet
from search.engine.region.whole_totals import (
    containing_reading,
    covers_unpublished,
    named_whole_label,
    requested_years,
)

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex

    # `ResolveState` has a `PlaceContext`, which has `PlaceRoles`.
    from search.engine.region.state import ResolveState

logger = logging.getLogger(__name__)

PlaceRoleRefusal = Literal["role_incompatible", "role_not_resolved"]


@dataclass(frozen=True)
class PlaceAssignment:
    # A self-flow lists one set on both axes. Each place key has one `PlaceSet` here, and a place
    # read as its members on one end and whole on the other is one set per end (`PlaceSet.end`).
    sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]] = field(default_factory=dict)
    members_asked: frozenset[str] = frozenset()
    # A set absent here binds its members alone.
    residuals: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    open_axes: frozenset[RoleAxis] = frozenset()
    discarded_directions: tuple[tuple[str, RoleAxis, str], ...] = ()
    inferred_directions: frozenset[str] = frozenset()
    direction_words: Mapping[str, str] = field(default_factory=dict)
    whole: WholeReading | None = None
    # Sides with no named place where a named whole population reads as unnamed or is listed, so no
    # `role_scope_defaulted` warning says the request named nothing there.
    unnamed_wholes: frozenset[RoleAxis] = frozenset()

    @property
    def role_keys(self) -> RoleKeys:
        bound = frozenset(key for key, sets in self.sets.items() if sets)
        return RoleKeys(bound=bound, open=frozenset(self.open_axes) - bound)

    @property
    def binds_no_place(self) -> bool:
        return not any(self.sets.values())

    def roles_of(self, place_set: PlaceSet) -> tuple[EntityRoleKey, ...]:
        return tuple(key for key, sets in self.sets.items() if place_set in sets)

    @property
    def distinct_sets(self) -> tuple[PlaceSet, ...]:
        return tuple({place_key(s): s for sets in self.sets.values() for s in sets}.values())


@dataclass(frozen=True)
class PlaceRoles:
    destination_dcids: list[str]
    origin_dcids: list[str]
    # Keyed by the shape's declared role names, as `dfo_data_tools.materialise` reads them.
    resolved_entities: dict[str, list[str]]
    # A self-flow lists one dcid twice.
    roles: list[tuple[str, EntityRoleKey]]
    # Destinations on a role-bearing shape, every place on a subject-only one.
    where_dcids: list[str]
    obs_destination_dcid: str | None
    discarded_directions: tuple[tuple[str, RoleAxis], ...] = ()
    inferred_directions: frozenset[str] = frozenset()
    direction_words: Mapping[str, str] = field(default_factory=dict)
    # After election, keep only axes the elected members declare, since role keys use these.
    open_axes: frozenset[RoleAxis] = frozenset()
    # Places the request named independently, so a set member is named as the request named it.
    named_alone: frozenset[tuple[EntityRoleKey, str]] = frozenset()
    whole: WholeReading | None = None
    unnamed_wholes: frozenset[RoleAxis] = frozenset()
    # Each set the binding read otherwise than the request's set, by place key. The answer's groups
    # and refs must read it as the binding did.
    readings: Mapping[str, PlaceSet] = field(default_factory=dict)
    # Closures that two or more reporting organisations file. The answer names no group for them, so
    # each party stands apart.
    reported_apart: frozenset[str] = frozenset()


def _required_role_axis(shape: ShapeDraft) -> RoleAxis | None:
    required = required_role_names(shape)
    return axis_for_role(required[0]) if len(required) == 1 else None


# These outrank a shape's one required role.
_QUERY_RULES: frozenset[UndirectedRule] = frozenset({"operation", "complement"})


def _undirected_place_axis(
    state: ResolveState, shape: ShapeDraft, place_set: PlaceSet
) -> RoleAxis | None:
    """The flow axis an undirected `place_set` fills on `shape`, by rules in order of precedence.

    A rule the query's structure settles (`operation`, `complement`) comes first. Next is the
    shape's one required role, if no directed place fills it. Then, on a shape that leaves the
    direction open, a rule read from data (`coverage`, `declaration`). An alternate otherwise takes
    the axis the elected shape assigned: it reads the variable another way, not the place, so a debt
    total's recipient stays the recipient. That axis comes from `state.elected_place_roles`, taken
    before the role-class election, since the narrowed shape can require two roles.
    """
    names = role_names_by_axis(shape)
    settled = state.undirected
    if settled is not None and settled.rule in _QUERY_RULES and settled.axis in names:
        return settled.axis
    axis = _required_role_axis(shape)
    if axis is not None and axis not in directed_axes(state):
        return axis
    if settled is not None and settled.axis in names:
        return settled.axis
    base = ratio_base_axis(shape, get_index())
    if base is not None and base in names:
        return base
    if state.shape_draft is None or state.shape_draft is shape:
        return None
    elected = state.elected_place_roles
    if elected is None:
        return None
    elected_axis: RoleAxis | None = next(
        (
            axis
            for axis in ("destination", "origin")
            if any(
                place_key(placed) == place_key(place_set) for placed in elected.sets.get(axis, ())
            )
        ),
        None,
    )
    return elected_axis if elected_axis in role_names_by_axis(shape) else None


def direction_assignments(
    state: ResolveState, shape: ShapeDraft
) -> tuple[tuple[RoleAxis, PlaceAssignment], ...]:
    """When `shape` refuses only because one set has no direction that a rule places, the assignment
    placing it on each axis not yet filled, origin first.
    """
    if not is_role_bearing(shape) or bind_place_roles(state, shape) != "role_not_resolved":
        return ()
    readings: list[tuple[RoleAxis, PlaceAssignment]] = []
    for axis in ("origin", "destination"):
        assignment = bind_place_roles(state, shape, direction=axis)
        if isinstance(assignment, PlaceAssignment):
            readings.append((axis, assignment))
    return tuple(readings)


def undirected_readings(
    state: ResolveState, shape: ShapeDraft
) -> tuple[tuple[RoleAxis, PlaceAssignment], ...]:
    """Each flow axis `shape` can place the one undirected set on, with that assignment."""
    bound = bind_place_roles(state, shape)
    if isinstance(bound, PlaceAssignment):
        return tuple((axis, bound) for axis in sorted(undirected_place_axes(state, bound)))
    if bound == "role_not_resolved":
        return direction_assignments(state, shape)
    return ()


def undirected_place_name(state: ResolveState) -> str | None:
    place_set = undirected_set(state)
    return state.words_of(place_set.name) if place_set is not None else None


def undirected_place_axes(state: ResolveState, assignment: PlaceAssignment) -> set[RoleAxis]:
    """The flow axes a rule of the shape places the one undirected set on."""
    place_set = undirected_set(state)
    if place_set is None:
        return set()
    key = place_key(place_set)
    return {
        axis
        for axis in ("origin", "destination")
        if any(place_key(placed) == key for placed in assignment.sets.get(axis, ()))
    }


def undirected_set(state: ResolveState) -> PlaceSet | None:
    named = part_sets(state)
    directed = {
        place_key(state.place_sets[name])
        for name in state.entities
        if name in state.place_sets and state.entity_roles.get(name)
    }
    undirected = [key for key in named if key not in directed]
    return named[undirected[0]] if len(undirected) == 1 else None


def subject_shapes_refused(state: ResolveState) -> bool:
    """Whether every subject-only shape refuses `role_incompatible`: a role-bearing shape outranks
    them and the places name both flow ends, which one subject slot cannot have.
    """
    if not state.role_bearing_outranks:
        return False
    query_directions = {
        role.axis
        for name in state.entities
        if name in state.place_sets
        for role in state.entity_roles.get(name) or ()
    }
    return {"origin", "destination"} <= query_directions | named_whole_axes(state)


def query_role_axes(state: ResolveState) -> frozenset[RoleAxis]:
    """The flow axes a role-bearing shape must declare for this query. An axis requested in full is
    only a preference (`without_open_axis_gaps`).
    """
    return directed_axes(state) | named_whole_axes(state) | operation_axes(state)


def _declares_axes(shape: ShapeDraft, axes: frozenset[RoleAxis]) -> bool:
    """Whether role-bearing `shape` declares a role on each of `axes`.

    An indexed shape declares the axes of any dataset the part may answer it from, whichever members
    recall confirmed, which is the test the dataset election applies.
    """
    index = get_index()
    family = shape_family(shape, index)
    if family is None:
        return axes <= role_names_by_axis(shape).keys()
    return family_declares_roles(index, family, axes, datasets=shape_part_datasets(shape, index))


def lacks_query_axis(state: ResolveState, shape: ShapeDraft) -> bool:
    """Whether `shape` cannot have an axis the query needs, so admissibility refuses it.

    A ratio over another party's total lacks the axes when that party's axis is not among them, and
    a one-way subject-only variable when its declared side is not. Any other subject-only shape
    lacks none: it binds a directed place as its subject.
    """
    axes = query_role_axes(state)
    if not axes:
        return False
    if is_role_bearing(shape):
        if not _declares_axes(shape, axes):
            return True
    elif (side := declared_side(shape.pop_type_dcid)) is not None and side not in axes:
        return True
    return other_party_base(state, shape) is not None


def other_party_base(state: ResolveState, shape: ShapeDraft) -> RoleAxis | None:
    """The flow axis whose party's total ratio `shape` divides by, when the query names the party on
    the other axis. An axis requested in full counts as named.
    """
    axes = query_role_axes(state)
    if state.undirected_axis is not None:
        axes |= {state.undirected_axis}
    if not axes:
        return None
    base = ratio_base_axis(shape, get_index())
    return None if base is None or base in axes | state.open_axes else base


def refused_ratio_base(state: ResolveState, shape: ShapeDraft) -> RoleAxis | None:
    """`other_party_base` of a role-bearing `shape` that lacks nothing else the query needs. A place
    still without a direction could be the base's party, so it returns `None`.
    """
    if not is_role_bearing(shape) or not _declares_axes(shape, query_role_axes(state)):
        return None
    if undirected_set(state) is not None and state.undirected_axis is None:
        return None
    return other_party_base(state, shape)


def without_unasked_axes(
    state: ResolveState,
    shapes: Sequence[ShapeDraft],
    phrases_read: Callable[[ShapeDraft], AbstractSet[str]],
) -> list[ShapeDraft]:
    """`shapes` less each role-bearing shape with an unasked flow axis where another reads as much
    of the query without it. The converse of `lacks_query_axis`.

    A shape leaves when another declares a proper subset of its unasked axes and reads every query
    phrase it reads. A shape added by recall for its five-tuple (`ShapeDraft.rival`) displaces only
    that five-tuple, since the query did not recall it. Both must be indexed: any other has only a
    sample of its family, and its empty reading would lie within any other's. Nothing is dropped
    while a named place has no direction a rule settles.
    """
    undirected = any(
        name in state.place_sets and not state.entity_roles.get(name) for name in state.entities
    )
    if undirected and state.undirected_axis is None:
        return list(shapes)
    asked = query_role_axes(state) | state.open_axes
    if undirected and state.undirected_axis is not None:
        asked |= {state.undirected_axis}
    flow_axes: tuple[RoleAxis, ...] = ("origin", "destination")
    unasked = {
        id(shape): frozenset(
            axis
            for axis in flow_axes
            if axis not in asked and _declares_axes(shape, frozenset({axis}))
        )
        for shape in shapes
        if is_role_bearing(shape) and shape_family(shape) is not None
    }

    def leaves(shape: ShapeDraft) -> bool:
        return id(shape) in unasked and any(
            other is not shape
            and id(other) in unasked
            and unasked[id(other)] < unasked[id(shape)]
            and (not other.rival or shape_five_tuple(other) == shape_five_tuple(shape))
            and phrases_within(phrases_read(shape), phrases_read(other))
            for other in shapes
        )

    return [shape for shape in shapes if not leaves(shape)]


def directed_axes(state: ResolveState) -> frozenset[RoleAxis]:
    return frozenset(
        role.axis
        for name in state.entities
        if name in state.place_sets
        for role in state.entity_roles.get(name) or ()
    )


def operation_axes(state: ResolveState) -> frozenset[RoleAxis]:
    return frozenset(
        operation.over
        for operation in state.operations
        if operation.over == "origin" or operation.over == "destination"
    )


def on_undirected_axis(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[ShapeDraft]:
    """`shapes` less each role-bearing shape whose every flow axis a directed place already fills,
    once a rule settles the axis of the undirected place.

    Electing such a shape would merge that place into a named side or refuse its direction. Every
    shape stays when none would survive.
    """
    if state.undirected_axis is None:
        return list(shapes)
    directed = directed_axes(state)

    def merges(shape: ShapeDraft) -> bool:
        axes = role_names_by_axis(shape).keys()
        return is_role_bearing(shape) and bool(axes) and axes <= directed

    kept = [shape for shape in shapes if not merges(shape)]
    return kept or list(shapes)


def without_open_axis_gaps(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[ShapeDraft]:
    """For axes requested in full, drop an indexed role-bearing shape lacking any needed axis only
    if another role-bearing shape covers them all.

    An unindexed shape stays, as recall gives only a sample of its family. A subject-only shape
    stays unless the query names one flow end, asks across the other and a role-bearing shape
    outranks it.
    """
    needed = query_role_axes(state)
    kept = list(shapes)
    ends = needed | state.open_axes
    if state.role_bearing_outranks and directed_axes(state) and len(ends) > 1:
        flows = [s for s in kept if is_role_bearing(s)]
        if any(_declares_axes(s, ends) for s in flows):
            kept = flows
    for axis in sorted(state.open_axes - needed):
        axes = needed | {axis}
        declares = {id(s): _declares_axes(s, axes) for s in kept if is_role_bearing(s)}
        if any(declares.values()):
            kept = [s for s in kept if declares.get(id(s), True) or shape_family(s) is None]
    return kept


def names_a_place(state: ResolveState) -> bool:
    return any(name in state.place_sets for name in state.entities)


def first_spellings(names: Iterable[str], place_sets: Mapping[str, PlaceSet]) -> dict[str, str]:
    """Each place's first spelling in `names`. Region members and group nodes are skipped."""
    spelled: dict[str, str] = {}
    for name in names:
        place_set = place_sets.get(name)
        if place_set is None:
            continue
        if place_set.kind == "group":
            for dcid in place_set.members or ():
                spelled.setdefault(dcid, name)
        elif place_set.node is not None:
            spelled.setdefault(place_set.node.dcid, name)
    return spelled


def place_texts(names: Iterable[str], place_sets: Mapping[str, PlaceSet]) -> dict[str, str]:
    """Each place's first spelling in `names`, whichever Spec binds it. A member without one has no
    text, so its reader takes the graph's label.
    """
    texts: dict[str, str] = {}
    for dcid, name in first_spellings(names, place_sets).items():
        place_set = place_sets[name]
        text = place_set.member_names.get(dcid) if place_set.kind == "group" else name
        if text is not None:
            texts[dcid] = text
    return texts


def named_place(place_set: PlaceSet) -> str:
    """A set without a node is a resolver group, so its sorted members identify it."""
    if place_set.node is not None:
        return place_set.node.dcid
    return "members:" + ",".join(sorted(place_set.members or ()))


def place_key(place_set: PlaceSet) -> str:
    place = named_place(place_set)
    return place if place_set.end is None else f"{place}@{place_set.end}"


def part_sets(state: ResolveState) -> dict[str, PlaceSet]:
    """The place sets the part names, by place key, in query order.

    Texts naming one place merge whatever their order: the set expands if any text's does (so a
    group's pinned dcid beside its name is the group), takes the members if any asked for them, and
    is named by its first text that is no pin, so a refusal quotes the request's words.
    """
    texts: dict[str, list[PlaceSet]] = {}
    for name in state.entities:
        place_set = state.place_sets.get(name)
        if place_set is not None:
            texts.setdefault(place_key(place_set), []).append(place_set)
    sets: dict[str, PlaceSet] = {}
    for key, named in texts.items():
        whole = next((place_set for place_set in named if place_set.expands), named[0])
        asked = any(place_set.reading == "members" for place_set in named)
        sets[key] = dataclasses.replace(
            whole,
            name=next((s.name for s in named if _pin_label(state, s.name) is None), named[0].name),
            reading="members" if asked else whole.reading,
        )
    return sets


def _asks_members(state: ResolveState, name: str, axis: RoleAxis) -> bool:
    resolution = None if state.rcl is None else state.rcl.resolutions.get(name)
    if isinstance(resolution, Resolved | Group) and resolution.reading == "members":
        return True
    roles = state.entity_roles.get(name) or ()
    return asks_members(roles, axis, asked=state.place_sets[name].reading == "members")


def _pin_label(state: ResolveState, name: str) -> str | None:
    """A pin's text is only the key the caller pinned the dcid under, so use the graph's label."""
    resolution = None if state.rcl is None else state.rcl.resolutions.get(name)
    return resolution.entity.name if isinstance(resolution, PinnedResolved) else None


def _members_asked(
    state: ResolveState,
    sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]],
    named: Mapping[str, PlaceSet],
) -> frozenset[str]:
    """The place keys requested as members: a set named for them, or one a `rank` runs over, since
    one place cannot be ranked.
    """
    ranked = {
        operation.over
        for operation in state.operations
        if operation.verb == "rank" and operation.over in ("place", "origin", "destination")
    }
    expanding = {key for key, place_set in named.items() if place_set.expands}
    asked: set[str] = set()
    for role_key, placed in sets.items():
        over_axis = bool(ranked) if role_key == "observationAbout" else role_key in ranked
        for place_set in placed:
            only_set = "place" in ranked and expanding == {named_place(place_set)}
            if place_set.reading == "members" or over_axis or only_set:
                asked.add(place_key(place_set))
    return frozenset(asked)


def _node_kind(state: ResolveState, place_set: PlaceSet) -> Kind | None:
    """Found by dcid, since a pinned place's set is named by its graph label and its resolution by
    the caller's text.
    """
    node = place_set.node
    if node is None:
        return None
    resolutions = state.rcl.resolutions.values() if state.rcl is not None else ()
    return next(
        (
            resolution.entity.kind
            for resolution in resolutions
            if isinstance(resolution, Resolved) and resolution.entity.dcid == node.dcid
        ),
        entity_kind(node.graph_types) if node.graph_types else None,
    )


def place_set_kinds(
    state: ResolveState,
    place_set: PlaceSet,
    choice: SetChoice | None,
    roles: Sequence[EntityRoleKey],
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> frozenset[Kind | None]:
    """The entity kinds of every reading `place_set` can settle to on `roles`, `None` for one
    nothing states.

    A group that can settle whole at an admitted node has both the node's kind and its members' (the
    EU's node is an organisation), since the Spec's read decides.
    """
    members = entity_kind((place_set.member_type,)) if place_set.member_type else None
    if choice is None:
        return frozenset()
    if place_set.party_closure:
        return frozenset({_node_kind(state, place_set)})
    if choice == "members":
        return frozenset({members})
    if choice == "node":
        return frozenset({_node_kind(state, place_set)})
    node = place_set.node
    if node is not None and _node_admitted(node, roles, admits=admits, index=index):
        return frozenset({members, _node_kind(state, place_set)})
    return frozenset({members})


def parties_of_kind(state: ResolveState, shape: ShapeDraft, where: Mapping[RoleAxis, str]) -> bool:
    """Whether the named places fill every axis of `where` with sets whose every reading is of that
    kind. A role admission not yet asked counts as admitted.
    """
    assignment = assign_named_places(state, shape)
    return not isinstance(assignment, str) and _fills_with_kind(state, shape, assignment, where)


def _fills_with_kind(
    state: ResolveState,
    shape: ShapeDraft,
    assignment: PlaceAssignment,
    where: Mapping[RoleAxis, str],
) -> bool:
    names = role_names_by_axis(shape)

    def admits(key: EntityRoleKey, graph_type: str) -> bool:
        role = "observationAbout" if key == "observationAbout" else names[key]
        return state.node_admissions.get((role, graph_type), True)

    index = get_index()
    choices = set_choices(assignment, admits=admits, index=index)
    return all(
        bool(sets := assignment.sets.get(axis))
        and all(
            place_set_kinds(
                state,
                place_set,
                choices[place_key(place_set)],
                assignment.roles_of(place_set),
                admits=admits,
                index=index,
            )
            == {kind}
            for place_set in sets
        )
        for axis, kind in where.items()
    )


def stated_party_words(state: ResolveState) -> tuple[PartyWord, ...]:
    """Dataset party words the part states on a flow axis the request leaves unnamed, while a name
    is directed to each axis of the declaration's `where`.

    Recall searches without these words and intake reads the place set of each one's party.
    "Multilateral ODA to Kenya" states "multilateral" on the unnamed provider axis.
    """
    if state.party_words_off:
        return ()
    index = get_index()
    directed = {role.axis for name in state.entities for role in state.entity_roles.get(name) or ()}
    taken = directed | {operation.over for operation in state.operations} | state.open_axes
    declared: list[PartyWord] = []
    for dataset in index.datasets.values():
        declared.extend(
            named
            for named in dataset.party_words
            if named.axis not in taken
            and directed.issuperset(named.where)
            and named not in declared
        )
    return tuple(named for named in declared if part_states(state, named.word))


def part_states(state: ResolveState, word: str) -> bool:
    return word_stated(word, (state.variable, *(coded.phrase for coded in state.qualifiers or ())))


def held_party_words(state: ResolveState, shape: ShapeDraft) -> tuple[PartyWord, ...]:
    if not state.party_sets:
        return ()
    assignment = assign_named_places(state, shape)
    if isinstance(assignment, str):
        return ()
    return _held_party_words(state, shape, assignment)


def _held_party_words(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> tuple[PartyWord, ...]:
    """The stated party words that name a party on `shape` beside its named places.

    A word does so only when every dataset the shape answers from declares it for the measured
    property, its `where` is filled with parties of the named kind, intake read the party, and the
    shape declares its axis with nothing there, an undirected place included. It must also stand
    apart from words the shape does not read: "multilateral development bank ODA" names a kind of
    lender no table declares.
    """
    if not state.party_sets or not is_role_bearing(shape):
        return ()
    datasets = declared_datasets(shape, get_index())
    if not datasets:
        return ()
    unnamed = role_names_by_axis(shape).keys() - assignment.sets.keys()
    stated = stated_party_words(state)

    def holds(named: PartyWord) -> bool:
        return (
            named in stated
            and named.party in state.party_sets
            and named.axis in unnamed
            and named.measured_property == shape.meas_prop_dcid
            and all(named in dataset.party_words for dataset in datasets[1:])
            and _fills_with_kind(state, shape, assignment, named.where)
            and _beside_words_read(state.variable, shape, named.word)
        )

    return tuple(named for named in datasets[0].party_words if holds(named))


def _beside_words_read(variable: str, shape: ShapeDraft, word: str) -> bool:
    """Whether `shape` reads every word of `variable` next to the casefolded `word`, with no
    separator between them.
    """
    index = get_index()
    vocabulary = shape_vocabulary(shape)
    (reading,) = read_by_vocabulary(
        [variable],
        index,
        get_measure_index(),
        vocabularies=[vocabulary],
        datasets={vocabulary: shape_datasets(shape, index)},
    )
    spans = reading.by_vocabulary[vocabulary].spans
    declarations = [index.declarations[prop] for prop in vocabulary if prop in index.declarations]
    known = set(FUNCTION_WORDS | CONNECTIVES | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS)
    for declaration in declarations:
        known |= {token.text.casefold() for token in word_tokens(declaration.plain_name)}
        for default in declaration.defaults:
            known |= {named.casefold() for named in default.when_named}

    def read(token: Token) -> bool:
        return token.text.casefold() in known or any(
            span.start <= token.start and token.end <= span.end for span in spans
        )

    tokens = tokenize(variable)
    return all(
        read(tokens[beside])
        for position, token in enumerate(tokens)
        if token.kind == "word" and token.text.casefold() == word
        for beside in (position - 1, position + 1)
        if 0 <= beside < len(tokens) and tokens[beside].kind == "word"
    )


class PlacedRoles(NamedTuple):
    """`region_record` is None where no recipient region binds or the part already has a selection."""

    assignment: PlaceAssignment | PlaceRoleRefusal
    region_record: AxisRecord | None = None


def bind_place_roles(
    state: ResolveState, shape: ShapeDraft, *, direction: RoleAxis | None = None
) -> PlaceAssignment | PlaceRoleRefusal:
    """`placed_roles`, writing its region record to the scope selection. The first shape that binds
    a recipient region writes it.
    """
    placed = placed_roles(state, shape, direction=direction)
    if placed.region_record is not None:
        state.scope_selection.write(placed.region_record)
    return placed.assignment


def placed_roles(
    state: ResolveState, shape: ShapeDraft, *, direction: RoleAxis | None = None
) -> PlacedRoles:
    """Assign the query's place sets to `shape`'s roles with the named whole populations and party
    words, or name the refusal. Writes nothing to `state`.

    No total is bound on a side the part leaves unnamed. Binding repair offers one there and keeps
    it only when the settled bindings have data for it.
    """
    assignment = assign_named_places(state, shape, direction=direction)
    if isinstance(assignment, str):
        return PlacedRoles(assignment)
    assignment, record = _with_region_residuals(state, shape, assignment)
    assignment = _named_wholes(state, shape, assignment)
    listed = frozenset(state.whole_listed.values()) - assignment.sets.keys()
    if listed:
        assignment = dataclasses.replace(
            assignment, unnamed_wholes=assignment.unnamed_wholes | listed
        )
    parties: dict[EntityRoleKey, tuple[PlaceSet, ...]] = {
        named.axis: (state.party_sets[named.party],)
        for named in _held_party_words(state, shape, assignment)
    }
    if not parties:
        return PlacedRoles(assignment, record)
    return PlacedRoles(
        _in_axis_order(dataclasses.replace(assignment, sets={**assignment.sets, **parties})),
        record,
    )


def _region_sets(assignment: PlaceAssignment) -> tuple[tuple[PlaceSet, PartyRow], ...]:
    parties = get_index().parties
    found = []
    for place_set in assignment.sets.get("destination", ()):
        total = None if place_set.total is None else parties.get(place_set.total)
        if place_set.members and total is not None and total.sums_members and total.residuals:
            found.append((place_set, total))
    return tuple(found)


def region_selection(state: ResolveState, assignment: PlaceAssignment) -> tuple[str, Entry | None]:
    """The region option the recipient sets take, and the entry that settled it (None for the
    default).

    An explicit entry wins, then a set named for its members, then an included entry, then members
    and residuals. A part that does not sum recipients takes members alone whatever an entry asked.
    """
    entries = state.scope_selection.entries_on("region")
    named = next(
        (place_set for place_set, _ in _region_sets(assignment) if place_set.reading == "members"),
        None,
    )
    if entries and entries[0].provenance == "explicit":
        entry: Entry | None = entries[0]
    elif named is not None:
        entry = _members_entry(state, named)
    else:
        entry = entries[0] if entries else None
    wanted = REGION_MEMBERS_AND_RESIDUALS if entry is None else entry.option_id
    if wanted == REGION_MEMBERS_AND_RESIDUALS and not sums_recipients(state.operations):
        return REGION_MEMBERS_ONLY, None
    return wanted, entry


def _with_region_residuals(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> tuple[PlaceAssignment, AxisRecord | None]:
    """`assignment` with the residuals each recipient set binds beside its members, and the part's
    region record.

    The first record written stands. A set with an OECD reading reads as the OECD's region only
    where the part takes members and residuals on a dataset that counts that region. Elsewhere, as
    in a ranking, it keeps the graph region's members.
    """
    index = get_index()
    datasets = shape_part_datasets(shape, index)
    as_oecd = _with_oecd_readings(assignment, datasets)
    regions = _region_sets(as_oecd)
    if not regions:
        return assignment, None
    option, entry = region_selection(state, as_oecd)
    record = None
    if "region" not in state.scope_selection.records:
        record = AxisRecord(
            axis="region",
            rule=REGION_RULE,
            active=option,
            provenance="default" if entry is None else entry.provenance,
            entry=entry,
        )
    if option != REGION_MEMBERS_AND_RESIDUALS:
        return assignment, record
    residuals = {
        place_key(place_set): found
        for place_set, total in regions
        if (found := published_residuals(total, datasets=datasets, index=index))
    }
    return (dataclasses.replace(as_oecd, residuals=residuals) if residuals else as_oecd), record


def _with_oecd_readings(assignment: PlaceAssignment, datasets: Collection[str]) -> PlaceAssignment:
    """The OECD reading keeps the set's node, reading and end, so its place key is the set's."""
    index = get_index()
    readings = {
        place_key(place_set): dataclasses.replace(
            place_set.oecd, reading=place_set.reading, end=place_set.end
        )
        for place_set in assignment.sets.get("destination", ())
        if place_set.oecd is not None
        and place_set.oecd.total is not None
        and (total := index.parties.get(place_set.oecd.total)) is not None
        and counts_oecd_region(total, datasets=datasets, index=index)
    }
    if not readings:
        return assignment
    return dataclasses.replace(
        assignment,
        sets={
            key: tuple(readings.get(place_key(s), s) for s in sets)
            for key, sets in assignment.sets.items()
        },
    )


def _members_entry(state: ResolveState, place_set: PlaceSet) -> Entry:
    return Entry(
        axis="region",
        option_id=REGION_MEMBERS_ONLY,
        provenance="explicit",
        origin=state.scope_selection.origin_of(state.words_of(place_set.name)),
    )


def _in_axis_order(assignment: PlaceAssignment) -> PlaceAssignment:
    sets = assignment.sets
    ordered = {axis: sets[axis] for axis in ("destination", "origin") if axis in sets}
    return dataclasses.replace(assignment, sets=ordered)


def _named_wholes(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> PlaceAssignment:
    """`assignment` with the sets of each named whole population on its side, which bind as named
    parties do.

    A side with one population reads it whole where every dataset marks it whole. That is only a
    label, and the Spec reads it again over its window as a resubmit does, so it depends only on the
    identity and its roles. A side stays unnamed where no dataset publishes any such population's
    total and it covers every party reported there, since summing the side then gives it.
    """
    if not state.whole_named or not is_role_bearing(shape):
        return assignment
    declared = role_names_by_axis(shape)
    datasets = [dataset.id for dataset in declared_datasets(shape, get_index())]
    parties = get_index().parties
    populations = {
        text: official_members(dcids, datasets=datasets)
        for text, dcids in state.whole_named.items()
    }
    covered: dict[RoleAxis, bool] = {}
    for dcids in populations.values():
        axis = parties[dcids[0]].sole_axis()
        if axis in declared and axis not in assignment.sets:
            covered[axis] = covered.get(axis, True) and covers_unpublished(
                dcids, datasets=datasets, variables=tuple(shape.sv_arc_facts or ())
            )
    unnamed = frozenset(axis for axis, covers in covered.items() if covers)
    sets = dict(assignment.sets)
    named: dict[RoleAxis, list[tuple[str, ...]]] = {}
    for dcids in dict.fromkeys(populations.values()):
        axis = parties[dcids[0]].sole_axis()
        if axis not in declared or axis in unnamed:
            continue
        named.setdefault(axis, []).append(dcids)
        sets[axis] = (*sets.get(axis, ()), *(state.whole_sets[dcid] for dcid in dcids))
    if not named:
        return dataclasses.replace(assignment, unnamed_wholes=unnamed)
    whole = next(
        (
            reading
            for axis, populations in named.items()
            if axis not in assignment.sets and len(populations) == 1
            if (reading := whole_population(populations[0], datasets=datasets)) is not None
        ),
        None,
    )
    return _in_axis_order(
        dataclasses.replace(
            assignment,
            sets=sets,
            open_axes=assignment.open_axes - named.keys(),
            whole=whole,
            unnamed_wholes=unnamed,
        )
    )


def official_members(dcids: tuple[str, ...], *, datasets: Sequence[str]) -> tuple[str, ...]:
    """`dcids` less each party every dataset publishing it excludes from all its variables. A
    population excluded entirely keeps them all and binds as a named party with no data.
    """
    index = get_index()
    excluded = table_exclusions(index)

    def left_out(dcid: str) -> bool:
        party = index.parties[dcid]
        tables = [table for table in datasets if party.publishes(party.sole_axis(), (table,))]
        return bool(tables) and all(dcid in excluded.get(table, ()) for table in tables)

    kept = tuple(dcid for dcid in dcids if not left_out(dcid))
    return kept or dcids


def totalled_axes(state: ResolveState) -> tuple[RoleAxis, ...]:
    """The flow axes the part totals, origin first.

    An operation over an axis needs every member's value, so the side's total cannot stand in for
    them, not even for an `aggregate`.
    """
    directed = {role.axis for name in state.entities for role in state.entity_roles.get(name) or ()}
    over = {operation.over for operation in state.operations}
    return tuple(
        axis
        for axis in ("origin", "destination")
        if axis not in directed and axis not in over and axis not in state.open_axes
    )


def named_whole_axes(state: ResolveState) -> frozenset[RoleAxis]:
    parties = get_index().parties
    return frozenset(parties[dcids[0]].sole_axis() for dcids in state.whole_named.values())


def whole_total_candidates(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> tuple[PlaceAssignment, ...]:
    """`assignment` with each whole total a role-bearing `shape` offers on an unnamed side, origin
    first, in the order binding repair tries them.

    Reads no binding or coverage, so each candidate's role keys are fixed before settling. Only one
    side takes a total, since sources publish nothing between two whole totals, so a side naming a
    whole population offers none. A bilateral destinations total has no whole marker, and leaves the
    provider total on offer.
    """
    named_axes = named_whole_axes(state)
    parties = get_index().parties
    marked_axes = frozenset(
        parties[dcids[0]].sole_axis()
        for dcids in state.whole_named.values()
        if any(parties[dcid].whole for dcid in dcids)
    )
    if not state.whole_sets or not is_role_bearing(shape) or marked_axes & assignment.sets.keys():
        return ()
    datasets = [dataset.id for dataset in declared_datasets(shape, get_index())]
    declared = role_names_by_axis(shape)
    years = requested_years(state.date_request, horizon=state.coverage.index.horizon)

    def offered(dcids: Sequence[str]) -> WholeReading | None:
        reading = whole_reading(dcids, datasets=datasets, years=years)
        if reading is None and len(dcids) == 1:
            reading = containing_reading(dcids[0], datasets=datasets)
        if reading is None or reading.axis not in declared or reading.axis in assignment.sets:
            return None
        return reading

    wholes: dict[RoleAxis, WholeReading] = {}
    for axis in totalled_axes(state):
        if axis in named_axes:
            continue
        for dcid in state.whole_sets:
            if (whole := offered((dcid,))) is not None and whole.axis == axis:
                wholes[axis] = whole
                break
    return tuple(_with_whole(state, assignment, whole) for whole in wholes.values())


def _with_whole(
    state: ResolveState, assignment: PlaceAssignment, whole: WholeReading
) -> PlaceAssignment:
    sets = tuple(state.whole_sets[dcid] for dcid in whole.members)
    return _in_axis_order(
        dataclasses.replace(
            assignment,
            sets={**assignment.sets, whole.axis: sets},
            open_axes=assignment.open_axes - {whole.axis},
            whole=whole,
        )
    )


def holds_whole_total(
    state: ResolveState,
    shape: ShapeDraft,
    candidate: PlaceAssignment,
    bindings: Sequence[SlotBindingDraft],
) -> bool:
    """Absent or unknown coverage leaves the side to its parties. `bindings` must be as settled
    under `candidate`'s role keys.
    """
    return bool(holds_series(state, shape, candidate.sets, bindings=bindings))


def assign_named_places(
    state: ResolveState, shape: ShapeDraft, *, direction: RoleAxis | None = None
) -> PlaceAssignment | PlaceRoleRefusal:
    """Assign the query's place sets to `shape`'s roles, or name the refusal.

    A subject-only shape takes every set as its subject and drops directions. On a role-bearing
    shape a set fills each axis its texts direct it to. Where it reads as members on one axis only,
    each axis has its set, so "aid from African countries to Africa" reads Africa whole as the
    recipient. A filled axis is never open. A set with no direction that fills the one open axis
    reads as its members. `direction` places an undirected set that no rule places.
    """
    place_sets = state.place_sets
    named = part_sets(state)

    if not is_role_bearing(shape) and subject_shapes_refused(state):
        return "role_incompatible"

    if is_role_bearing(shape):
        # A self-flow has both.
        axes_of: dict[str, dict[RoleAxis, bool]] = {key: {} for key in named}
        for name in state.entities:
            if name not in place_sets:
                continue
            axes = axes_of[place_key(place_sets[name])]
            for role in state.entity_roles.get(name) or ():
                axes[role.axis] = axes.get(role.axis, False) or _asks_members(
                    state, name, role.axis
                )
        undirected = [key for key, axes in axes_of.items() if not axes]
        if undirected:
            if len(undirected) > 1:
                return "role_not_resolved"
            undirected_axis = (
                _undirected_place_axis(state, shape, named[undirected[0]]) or direction
            )
            directed_axes = {axis for axes in axes_of.values() for axis in axes}
            if undirected_axis is None or undirected_axis in directed_axes:
                return "role_not_resolved"
            place_set = named[undirected[0]]
            if state.open_axes == {undirected_axis} and place_set.members:
                place_set = dataclasses.replace(place_set, reading="members")
                named[undirected[0]] = place_set
            axes_of[undirected[0]][undirected_axis] = place_set.reading == "members"
        if _contradicted_names(
            state, (name for name in state.entities if name in place_sets), shape=shape
        ):
            return "role_not_resolved"
        by_axis: dict[RoleAxis, list[PlaceSet]] = {"destination": [], "origin": []}
        for key, axes in axes_of.items():
            by_end = len(set(axes.values())) > 1
            for axis, asked in axes.items():
                place_set = named[key]
                if by_end:
                    reading: PlaceReading = "members" if asked else "default"
                    place_set = dataclasses.replace(place_set, reading=reading, end=axis)
                by_axis["origin" if axis == "origin" else "destination"].append(place_set)
        declared = role_names_by_axis(shape)
        sets: dict[EntityRoleKey, tuple[PlaceSet, ...]] = {
            axis: tuple(placed) for axis, placed in by_axis.items() if placed
        }
        if any(axis not in declared for axis in sets):
            return "role_incompatible"
        sets = _with_party_closures(shape, sets)
        return PlaceAssignment(
            sets=sets,
            members_asked=_members_asked(state, sets, named)
            | _closures_reported_apart(state, shape, sets),
            open_axes=state.open_axes - frozenset(sets),
        )

    subject = tuple(named.values())
    sets: dict[EntityRoleKey, tuple[PlaceSet, ...]] = (
        {"observationAbout": subject} if subject else {}
    )
    discarded: list[tuple[str, RoleAxis, str]] = []
    inferred: set[str] = set()
    for name in dict.fromkeys(state.entities):
        if name not in place_sets or not state.entity_roles.get(name):
            continue
        first = state.entity_roles[name][0]
        discarded.append((name, first.axis, place_key(place_sets[name])))
        if not first.stated:
            inferred.add(name)
    return PlaceAssignment(
        sets=sets,
        members_asked=_members_asked(state, sets, named),
        discarded_directions=tuple(discarded),
        inferred_directions=frozenset(inferred),
        direction_words={
            name: words
            for name, _axis, _key in discarded
            if (words := state.words_of(name)) != name
        },
    )


def _with_party_closures(
    shape: ShapeDraft, sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]]
) -> dict[EntityRoleKey, tuple[PlaceSet, ...]]:
    """Read each origin party with its descendants where datasets publish them: "UK aid" on IATI
    binds the departments' rows. Expanding and destination sets take no closure.
    """
    origin = sets.get("origin", ())
    if not origin:
        return dict(sets)
    index = get_index()
    datasets = shape_part_datasets(shape, index)
    elsewhere = {place_key(s) for key, placed in sets.items() if key != "origin" for s in placed}

    def closed(place_set: PlaceSet) -> PlaceSet:
        node = place_set.node
        if node is None or place_set.expands or place_key(place_set) in elsewhere:
            return place_set
        parties = index.party_closure(node.dcid, axis="origin", datasets=datasets)
        if parties == (node.dcid,):
            return place_set
        return dataclasses.replace(place_set, members=parties, party_closure=True)

    return {**sets, "origin": tuple(closed(place_set) for place_set in origin)}


def _closures_reported_apart(
    state: ResolveState, shape: ShapeDraft, sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]]
) -> frozenset[str]:
    """The party closures whose parties two or more reporting organisations file, in a dataset whose
    members report overlapping accounts.

    Their accounts can count one flow twice, so omit the group and read each party separately. An
    explicit aggregate sums them anyway and lists the organisations.
    """
    closures = [s for placed in sets.values() for s in placed if s.party_closure]
    if not closures or any(
        operation.verb == "aggregate" and operation.over in ("origin", "place")
        for operation in state.operations
    ):
        return frozenset()
    index = get_index()
    overlapping = [
        index.provenances_of(dataset)
        for dataset in shape_part_datasets(shape, index)
        if reports_overlapping_accounts(index, dataset)
    ]
    return frozenset(
        place_key(closure)
        for closure in closures
        if any(
            len(reporters_at(state, shape, {**sets, "origin": (closure,)}, provenances=members)) > 1
            for members in overlapping
        )
    )


type PlaceLists = dict[EntityRoleKey, tuple[str, ...]]


def _members_reading(place_set: PlaceSet, residuals: tuple[str, ...] = ()) -> tuple[str, ...]:
    if not place_set.members:
        return place_set.dcids("default")
    return (*place_set.members, *residuals)


# `either` means the Spec's read decides.
type SetChoice = Literal["node", "members", "either"]


def _wholes(
    place_set: PlaceSet,
    roles: Sequence[EntityRoleKey],
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> tuple[str, ...]:
    """The places that can read `place_set` whole, in the order a Spec tries them. A total is
    admitted by no type: the Spec's read decides whether it is published on the role.
    """
    wholes: list[str] = []
    node = place_set.node
    if node is not None and _node_admitted(node, roles, admits=admits, index=index):
        wholes.append(node.dcid)
    if place_set.total is not None and roles and "observationAbout" not in roles:
        wholes.append(place_set.total)
    return tuple(wholes)


def _roles_take(node: PlaceNode, roles: Sequence[EntityRoleKey], *, index: CodeIndex) -> bool:
    """The rule a resubmit and the Datasets mint refuse a bound entity by, so no answer binds a node
    its resubmit refuses.
    """
    kind = node.kind
    if kind is None:
        kind = entity_kind_of(node.dcid, node.graph_types, code_index=index)
    return all(
        role_takes(node.dcid, kind, role, code_index=index)
        for role in roles
        if role != "observationAbout"
    )


def _node_admitted(
    node: PlaceNode,
    roles: Sequence[EntityRoleKey],
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> bool:
    return all(
        any(admits(role, graph_type) for graph_type in node.graph_types) for role in roles
    ) and _roles_take(node, roles, index=index)


def set_choices(
    assignment: PlaceAssignment,
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> dict[str, SetChoice | None]:
    """The readings one Spec can give each set, by place key, None for none. `admits(role key, graph
    type)` says whether a role admits a type.

    Members of no shared type are admitted nowhere. A party closure reads its parties as one
    reading, since the node alone would drop its descendants' rows.
    """
    choices: dict[str, SetChoice | None] = {}
    for place_set in assignment.distinct_sets:
        key = place_key(place_set)
        roles = assignment.roles_of(place_set)
        node = place_set.node
        if place_set.party_closure:
            choices[key] = "members"
            continue
        if not place_set.members:
            choices[key] = "node" if node is None or _roles_take(node, roles, index=index) else None
            continue
        node_ok = node is not None and _node_admitted(node, roles, admits=admits, index=index)
        member_type = place_set.member_type
        members_ok = member_type is not None and all(admits(role, member_type) for role in roles)
        if key in assignment.members_asked:
            choices[key] = "members" if members_ok else None
        elif members_ok and _wholes(place_set, roles, admits=admits, index=index):
            choices[key] = "either"
        elif node_ok:
            choices[key] = "node"
        else:
            choices[key] = "members" if members_ok else None
    return choices


def undecided_sets(
    assignment: PlaceAssignment,
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> tuple[PlaceSet, ...]:
    choices = set_choices(assignment, admits=admits, index=index)
    return tuple(s for s in assignment.distinct_sets if choices[place_key(s)] == "either")


def settle_place_sets(
    assignment: PlaceAssignment,
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
    has_data: Callable[[PlaceLists], bool],
    bound: int | None,
) -> PlaceLists:
    """Settle each set to one reading for one Spec and return the places bound per role key.

    A set that can read either way binds whole where `has_data` finds data, else its members. Sets
    filling different roles are first tried whole together (aid between two subregions). If several
    read whole but together have no data, all bind members.

    A `has_data` that raises propagates. Raises `PlaceSetNotAdmittedError` before any read for sets
    with no reading, and `PlaceSetTooLargeError` when the chosen places exceed `bound`.
    """
    choices = set_choices(assignment, admits=admits, index=index)
    if refused := tuple(s for s in assignment.distinct_sets if choices[place_key(s)] is None):
        raise PlaceSetNotAdmittedError(refused)
    nodes = {
        place_key(s): (s.node.dcid,)
        for s in assignment.distinct_sets
        if choices[place_key(s)] == "node" and s.node is not None
    }
    readings = {
        place_key(s): _members_reading(s, assignment.residuals.get(place_key(s), ()))
        for s in assignment.distinct_sets
    } | nodes

    def places(readings: Mapping[str, tuple[str, ...]]) -> PlaceLists:
        return {
            key: tuple(place_order(dcid for s in placed for dcid in readings[place_key(s)]))
            for key, placed in assignment.sets.items()
            if placed
        }

    members = places(readings)
    undecided = [s for s in assignment.distinct_sets if choices[place_key(s)] == "either"]
    wholes = {
        place_key(s): _wholes(s, assignment.roles_of(s), admits=admits, index=index)
        for s in undecided
    }
    filled = [role for s in undecided for role in assignment.roles_of(s)]
    if len(undecided) > 1 and len(filled) == len(set(filled)):
        keys = [place_key(s) for s in undecided]
        for combination in itertools.product(*(wholes[key] for key in keys)):
            paired = places(
                {
                    **readings,
                    **{key: (whole,) for key, whole in zip(keys, combination, strict=True)},
                }
            )
            if has_data(paired):
                return _within_bound(paired, bound)
    at_whole: dict[str, tuple[str, ...]] = {}
    for place_set in undecided:
        key = place_key(place_set)
        for whole in wholes[key]:
            alone = {**members, **dict.fromkeys(assignment.roles_of(place_set), (whole,))}
            if has_data(alone):
                at_whole[key] = (whole,)
                break
    settled = places({**readings, **at_whole})
    if len(at_whole) > 1 and not has_data(settled):
        settled = members
    return _within_bound(settled, bound)


def _within_bound(places: PlaceLists, bound: int | None) -> PlaceLists:
    count = sum(len(dcids) for dcids in places.values())
    if bound is not None and count > bound:
        raise PlaceSetTooLargeError(count=count, bound=bound)
    return places


def settled_roles(shape: ShapeDraft, assignment: PlaceAssignment, places: PlaceLists) -> PlaceRoles:
    """The binding of `shape` to the places `settle_place_sets` chose. `places` can leave out a set
    whose role another set's node was tested on alone.
    """
    named_alone = frozenset(
        (key, place_set.node.dcid)
        for key, placed in assignment.sets.items()
        for place_set in placed
        if place_set.node is not None and not place_set.expands
    )
    readings = {
        place_key(s): s
        for s in assignment.distinct_sets
        if s.oecd_read or s.end is not None or s.party_closure
    }
    if is_role_bearing(shape):
        destination_dcids = list(places.get("destination", ()))
        origin_dcids = list(places.get("origin", ()))
        return PlaceRoles(
            destination_dcids=destination_dcids,
            origin_dcids=origin_dcids,
            open_axes=assignment.open_axes,
            named_alone=named_alone,
            whole=assignment.whole,
            unnamed_wholes=assignment.unnamed_wholes,
            resolved_entities=entities_by_role(
                shape=shape, by_axis={"destination": destination_dcids, "origin": origin_dcids}
            ),
            roles=[(dcid, "destination") for dcid in destination_dcids]
            + [(dcid, "origin") for dcid in origin_dcids],
            where_dcids=destination_dcids,
            obs_destination_dcid=destination_dcids[0] if destination_dcids else None,
            readings=readings,
            reported_apart=frozenset(
                key
                for key, place_set in readings.items()
                if place_set.party_closure and key in assignment.members_asked
            ),
        )
    subject = list(places.get("observationAbout", ()))
    bound = set(subject)
    by_key = {place_key(s): s for s in assignment.distinct_sets}

    def first_place(key: str) -> str | None:
        place_set = by_key[key]
        if place_set.node is not None and place_set.node.dcid in bound:
            return place_set.node.dcid
        return min((dcid for dcid in place_set.members or () if dcid in bound), default=None)

    def place_order_of(dropped: tuple[str, RoleAxis, str]) -> tuple[bool, str, str, str]:
        """Sets that bind no place sort last."""
        name, axis, key = dropped
        place = first_place(key)
        return place is None, place or "", name, axis

    return PlaceRoles(
        destination_dcids=[],
        origin_dcids=[],
        open_axes=frozenset(),
        resolved_entities=entities_by_role(shape=shape, subject=subject) if subject else {},
        roles=[(dcid, "observationAbout") for dcid in subject],
        where_dcids=subject,
        obs_destination_dcid=subject[0] if subject else None,
        discarded_directions=tuple(
            (name, axis)
            for name, axis, key in sorted(assignment.discarded_directions, key=place_order_of)
        ),
        inferred_directions=assignment.inferred_directions,
        direction_words=assignment.direction_words,
        named_alone=named_alone,
    )


def untold_direction_names(state: ResolveState) -> tuple[str, ...]:
    untold = {name for texts in untold_direction_groups(state) for name in texts}
    return tuple(name for name in dict.fromkeys(state.entities) if name in untold)


def untold_direction_groups(state: ResolveState) -> tuple[tuple[str, ...], ...]:
    """One tuple per place, so a refusal names one set read under several texts once."""
    return tuple(tuple(texts) for texts in _untold_groups(state, _text_groups(state)).values())


def untold_direction_labels(state: ResolveState) -> tuple[str | None, ...]:
    """A refusal identifies a place by its label where two are written alike."""
    return tuple(
        _place_label(state, texts[0])
        for texts in _untold_groups(state, _text_groups(state)).values()
    )


def _place_label(state: ResolveState, name: str) -> str | None:
    place_set = state.place_sets.get(name)
    if place_set is None:
        return None
    if place_set.label:
        return place_set.label
    resolution = None if state.rcl is None else state.rcl.resolutions.get(name)
    if isinstance(resolution, Resolved):
        return resolution.entity.name
    return resolution.label if isinstance(resolution, Group) else None


def _text_groups(state: ResolveState) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name in dict.fromkeys(state.entities):
        place_set = state.place_sets.get(name)
        groups.setdefault(name if place_set is None else place_key(place_set), []).append(name)
    return groups


def _untold_groups(state: ResolveState, groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """The groups with no direction stated, else those whose stated direction the query's wording
    contradicts. A whole population's text has no direction to tell.
    """
    undirected = {
        key: texts
        for key, texts in groups.items()
        if not any(state.entity_roles.get(name) for name in texts) and not _whole_text(state, texts)
    }
    if undirected:
        return undirected
    return {
        key: texts
        for key, texts in groups.items()
        if _contradicted_names(state, texts, shape=state.shape_draft)
    }


def _whole_text(state: ResolveState, texts: list[str]) -> bool:
    return (
        len(texts) == 1
        and texts[0] not in state.place_sets
        and (texts[0] in state.whole_named or texts[0] in state.whole_listed)
    )


def direction_readings(state: ResolveState) -> tuple[dict[str, RoleAxis], ...]:
    """The readings a `role_not_resolved` refusal offers for the untold directions, each mapping
    every untold text to a flow axis.

    A reading is kept when every axis the elected shape declares, and the part does not ask open,
    then has a set. Empty when there are more than `MAX_DIRECTION_READINGS`.
    """
    shape = state.shape_draft
    if shape is None or not is_role_bearing(shape):
        return ()
    groups = _text_groups(state)
    texts = {key: names for key, names in groups.items() if names[0] in state.place_sets}
    untold = [key for key in _untold_groups(state, groups) if key in texts]
    if not untold:
        return ()
    directed = {
        key: {role.axis for name in names for role in state.entity_roles.get(name) or ()}
        for key, names in texts.items()
    }
    over = {operation.over for operation in state.operations}
    declared = role_names_by_axis(shape)
    axes: tuple[RoleAxis, ...] = tuple(
        axis
        for axis in ("origin", "destination")
        if axis in declared and axis not in state.open_axes and axis not in over
    )
    held = {
        axis for key, told in directed.items() if key not in untold for axis in told
    } | named_whole_axes(state)
    needed = set(axes) - held
    readings: list[dict[str, RoleAxis]] = []
    for choice in itertools.product(axes, repeat=len(untold)):
        if not needed <= set(choice):
            continue
        if len(readings) == MAX_DIRECTION_READINGS:
            return ()
        readings.append(
            {text: axis for key, axis in zip(untold, choice, strict=True) for text in texts[key]}
        )
    return tuple(readings)


def _contradicted_names(
    state: ResolveState, names: Iterable[str], *, shape: ShapeDraft | None
) -> tuple[str, ...]:
    """The names with a stated direction the query's wording contradicts. A role whose door named no
    party is read against the shape's flow family: "to China" leaves China a debt's creditor.
    """
    family = None if shape is None else shape_flow_family(shape)
    declared = (
        set()
        if shape is None
        else {role_axis_for_text(name) for name in declared_role_names(shape)}
    )
    return tuple(
        name
        for name in names
        if any(
            role_contradicted(
                role,
                query=state.role_query,
                parties=None
                if shape is None
                else axis_parties(family if role.axis in declared else None, role.axis),
            )
            for role in state.entity_roles.get(name) or ()
        )
    )


def shape_flow_family(shape: ShapeDraft) -> FlowFamily | None:
    arcs = shape.sv_arc_facts or {}
    return flow_family(
        index=get_index(),
        population_type=shape.pop_type_dcid or None,
        stat_vars=list(arcs),
        members=[read_constraints(member_arcs) for member_arcs in arcs.values()],
    )


def request_named_groups(state: ResolveState, roles: PlaceRoles) -> tuple[NamedGroup, ...]:
    """The groups the query named, each with the members its name binds.

    A set read as the OECD's region is named by its registry group with no node, so a resubmit
    restores it from the registry. A party closure that two or more organisations file is marked
    `reported_apart`: no role names it, but a departure still knows the request named the party and
    none of its agencies.
    """

    parties = get_index().parties

    def group(place_set: PlaceSet) -> NamedGroup:
        members = place_set.members or ()
        total = None if place_set.total is None else parties.get(place_set.total)
        held = {*members, *(() if total is None else total.residuals)}
        return NamedGroup(
            label=place_set.label or _pin_label(state, place_set.name) or place_set.name,
            dcid=None if place_set.node is None or place_set.oecd_read else place_set.node.dcid,
            entity_type=(
                None if place_set.node is None or place_set.oecd_read else place_set.node.graph_type
            ),
            member_dcids=frozenset(members),
            named_alone=frozenset((role, dcid) for role, dcid in roles.named_alone if dcid in held),
            total=place_set.total,
            group_id=(
                place_set.group_id if place_set.node is None or place_set.oecd_read else None
            ),
            reported_apart=place_key(place_set) in roles.reported_apart,
        )

    return tuple(
        named
        for place_set in part_sets(state).values()
        for named in dict.fromkeys(
            group(s) for s in _bound_readings(roles.readings, place_set) if s.members
        )
    ) + (() if roles.whole is None else (roles.whole.named_group(),))


def _bound_readings(readings: Mapping[str, PlaceSet], place_set: PlaceSet) -> tuple[PlaceSet, ...]:
    place = named_place(place_set)
    by_end = tuple(s for s in readings.values() if s.end is not None and named_place(s) == place)
    return by_end or (readings.get(place, place_set),)


def _whole_bound(place_set: PlaceSet, bound: Collection[str]) -> str | None:
    node = None if place_set.node is None else place_set.node.dcid
    return next((d for d in (node, place_set.total) if d is not None and d in bound), None)


def _end_reading(readings: Mapping[str, PlaceSet], place_set: PlaceSet, axis: RoleAxis) -> PlaceSet:
    by_end = readings.get(place_key(dataclasses.replace(place_set, end=axis)))
    return by_end or readings.get(named_place(place_set), place_set)


def group_request_names(state: ResolveState) -> dict[str, str]:
    """The query's name for each group `request_named_groups` labels otherwise ("EU" for "European
    Union"), so a departure uses the request's words. Labels posted as separate texts are
    skipped.
    """
    groups = {
        label: named.name
        for named in part_sets(state).values()
        for place_set in (named, named.oecd)
        if place_set is not None and place_set.members
        for label in _set_labels(place_set)
        if label != named.name and label not in state.entities
    }
    wholes = {
        label: text
        for text, dcids in state.whole_named.items()
        if (label := named_whole_label(dcids)) is not None
    }
    # A population read as its official members alone has their label: "official donors (DAC)".
    shapes = [] if state.shape_draft is None else [state.shape_draft, *state.capped_shapes]
    for shape in shapes:
        datasets = [dataset.id for dataset in declared_datasets(shape, get_index())]
        for text, dcids in state.whole_named.items():
            kept = official_members(dcids, datasets=datasets)
            if kept != dcids and (label := named_whole_label(kept)) is not None:
                wholes.setdefault(label, text)
    return {**groups, **wholes}


def _set_labels(place_set: PlaceSet) -> Iterator[str]:
    if place_set.label is not None:
        yield place_set.label
    if place_set.total is not None:
        yield total_label(place_set.total)


def single_node_dcids(state: ResolveState) -> dict[str, str]:
    """The node each name resolved to alone. Groups, member sets and unresolved names are left out,
    since re-resolving such a text keeps its members or candidates.
    """
    return {
        name: place_set.node.dcid
        for name in dict.fromkeys(state.entities)
        if (place_set := state.place_sets.get(name)) is not None
        and place_set.kind != "group"
        and place_set.reading != "members"
        and place_set.node is not None
    }


def bound_entity_refs(state: ResolveState) -> dict[str, tuple[str, ...]]:
    """The places the settled binding assigns to each entity text, read on the ends it is directed
    to where bound.

    A set bound as members states its ref and then its members, else its node or total. A part
    refused before places are installed states the node each text names alone.
    """
    if not state.places_bound:
        return {text: (dcid,) for text, dcid in single_node_dcids(state).items()}
    on_role: dict[EntityRoleKey, set[str]] = {}
    for dcid, role in state.place.roles.roles:
        on_role.setdefault(role, set()).add(dcid)
    bound = {dcid for dcids in on_role.values() for dcid in dcids}
    readings = state.place.roles.readings
    refs: dict[str, tuple[str, ...]] = {}
    for text, request_set in state.place_sets.items():
        axes = dict.fromkeys(role.axis for role in state.entity_roles.get(text) or ())
        ends = [
            (on_role[axis], _end_reading(readings, request_set, axis))
            for axis in axes
            if axis in on_role
        ] or [(bound, readings.get(named_place(request_set), request_set))]
        wholes = [_whole_bound(place_set, end) for end, place_set in ends]
        by_members = [s for (_end, s), whole in zip(ends, wholes, strict=True) if whole is None]
        held = place_order(
            d
            for (end, place_set), whole in zip(ends, wholes, strict=True)
            if whole is None
            for d in place_set.members or ()
            if d in end
        )
        stated = (_own_ref(by_members[0]), *held) if held else wholes
        if text_refs := tuple(dict.fromkeys(d for d in stated if d is not None)):
            refs[text] = text_refs
    for text, dcids in state.whole_named.items():
        if held := place_order(d for d in dcids if d in bound):
            refs[text] = tuple(held)
    refs.update(state.whole_listed_parties)
    return refs


def _own_ref(place_set: PlaceSet) -> str | None:
    node = None if place_set.node is None else place_set.node.dcid
    owns = (place_set.total, place_set.group_id) if place_set.oecd_read else (node,)
    return next((d for d in (*owns, place_set.total, place_set.group_id) if d), None)


def place_order(dcids: Iterable[str]) -> list[str]:
    """Sorted, as the identity core stores them (`spec_id._entities_member`), so a first answer and
    its resubmit name and probe places alike.
    """
    return sorted(set(dcids))


def where_binding(where_dcids: list[str]) -> SlotBindingDraft | None:
    if not where_dcids:
        return None
    if len(where_dcids) == 1:
        return SlotBindingDraft(
            axis="where", property_dcid=None, kind="value", value_dcids=[where_dcids[0]]
        )
    return SlotBindingDraft(
        axis="where", property_dcid=None, kind="set", value_dcids=list(where_dcids)
    )


def bound_after_election(
    state: ResolveState, admitted: ShapeDraft, roles: PlaceAssignment, elected: ShapeDraft
) -> PlaceAssignment | PlaceRoleRefusal:
    """The assignment of the places to `elected`, the shape the role-class election returned.

    Assigned again only when the shape turns from role-bearing to subject-only or the reverse. A
    shape narrowed to another role class keeps `roles`, since that class can require roles the
    query's places do not name and so give an undirected place none.
    """
    if is_role_bearing(elected) == is_role_bearing(admitted):
        return roles
    return bind_place_roles(state, elected)


def bind_alternate_place_roles(
    state: ResolveState, alternates: Iterable[tuple[int, ShapeDraft]]
) -> tuple[dict[int, PlaceAssignment], dict[int, str]]:
    """Each alternate's assignments and refusal reasons, by index. A refused shape must stay out of
    the candidates rather than answer under another shape's roles.
    """
    bound: dict[int, PlaceAssignment] = {}
    refused: dict[int, str] = {}
    for index, shape in alternates:
        outcome = bind_place_roles(state, shape)
        if isinstance(outcome, PlaceAssignment):
            bound[index] = outcome
            continue
        refused[index] = f"places: the query's places do not bind to this shape's roles ({outcome})"
        logger.info(
            "shape %r cannot bind the query's places to its roles (%s)",
            shape.shape_id,
            outcome,
        )
    return bound, refused
