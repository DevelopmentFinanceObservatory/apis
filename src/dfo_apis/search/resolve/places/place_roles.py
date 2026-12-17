"""Assign the query's place sets to one shape's roles, and settle each set to the places
a Spec binds for it.

The elected shape and every alternate assign through `bind_place_roles`, so an alternate's
role keys follow its role declaration. Beside the places the query names, a shape binds
the party a word of the part names on an axis the query leaves unnamed (`held_party_words`).
The elected shape turns a refusal into its no-data outcome. An alternate that refuses is
dropped from the candidates. An assignment has each set whole. `settle_place_sets` then
gives each set of one Spec one reading, its node or its members, and `settled_roles` builds
the Spec's binding from the result.

A set is one place key (`place_key`): two texts of one request that name one node are one
set, on every role and in every reading.

A shape also binds a whole total (`whole_totals`) on at most one side. A text of the part
naming a whole population (`"official donors"`) binds its parties on its side as named parties
(`_named_wholes`). Where no text names one, binding repair offers the first side the part
totals (`totalled_axes`), origin first, if every dataset the shape answers from serves the
total as a whole (`whole_total_candidates`). Keep it if the coverage snapshot confirms data
under the bindings settled for the total's role keys (`holds_whole_total`).
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING

from dfo_apis.search.binding.whole_reading import (
    WholeReading,
    total_label,
    whole_reading,
)
from dfo_apis.search.families.places.named_group import NamedGroup
from dfo_apis.search.families.series_declarations import declared_side
from dfo_apis.search.families.shape import (
    ShapeDraft,
    entities_by_role,
    is_role_bearing,
    role_names_by_axis,
)
from dfo_apis.search.families.values.measure_election import (
    declared_datasets,
    ratio_base_axis,
    shape_part_datasets,
)
from dfo_apis.search.families.values.measure_families import (
    shape_family,
    shape_five_tuple,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    phrases_within,
)
from dfo_apis.search.models.doors.request import (
    MAX_DIRECTION_READINGS,
)
from dfo_apis.search.models.parts.asked import (
    AskedReading,
    AskedReadingKind,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.resolve.places.decisions import PlaceSetNotAdmittedError, PlaceSetTooLargeError
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
    PlacedRoles,
    PlaceRoleRefusal,
    PlaceRoles,
    _asks_members,
    _closures_reported_apart,
    _contradicted_names,
    _fills_with_kind,
    _held_party_words,
    _in_axis_order,
    _members_asked,
    _named_wholes,
    _pin_label,
    _undirected_place_axis,
    _wholes,
    _with_party_closures,
    _with_region_residuals,
    directed_axes,
    named_place,
    named_whole_axes,
    official_members,
    part_sets,
    place_key,
    set_choices,
    subject_shapes_refused,
)
from dfo_apis.search.resolve.places.place_set import PlaceReading, PlaceSet
from dfo_apis.search.resolve.places.wholes.coverage_series import holds_series
from dfo_apis.search.resolve.places.wholes.whole_totals import (
    containing_reading,
    named_whole_label,
    requested_years,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyWord
from dfo_data_tools.indexes.code_index.views.members import (
    family_declares_roles,
)
from dfo_data_tools.indexes.entity_resolution.types import Group, Resolved
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

if TYPE_CHECKING:
    # `ResolveState` has a `PlaceContext`, which has `PlaceRoles`.
    from dfo_apis.search.resolve.grounding.state import ResolveState
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex

logger = logging.getLogger(__name__)


def direction_assignments(
    state: ResolveState, shape: ShapeDraft
) -> tuple[tuple[RoleAxis, PlaceAssignment], ...]:
    """The readings of a direction the question leaves unstated: when `shape` refuses the
    query's places only because one set is named without a direction that no rule places
    (`_undirected_place_axis`), the assignment placing that set on each axis the shape
    declares that a directed set has not filled, origin first, each with its axis. Empty when the
    places bind without one, or refuse for another reason."""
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
    """Each flow axis `shape` can place the one set the request names without a direction
    on, with the assignment that places it there: the axes a rule of the shape places it on
    (`undirected_place_axes`), or where the shape leaves its direction open, each axis it
    may take (`direction_assignments`). Empty when the shape places it on no flow axis."""
    bound = bind_place_roles(state, shape)
    if isinstance(bound, PlaceAssignment):
        return tuple((axis, bound) for axis in sorted(undirected_place_axes(state, bound)))
    if bound == "role_not_resolved":
        return direction_assignments(state, shape)
    return ()


def undirected_place_name(state: ResolveState) -> str | None:
    """The request's words for the one place set it names without a direction
    (`ResolveState.words_of`), `None` when it names none or several."""
    place_set = undirected_set(state)
    return state.words_of(place_set.name) if place_set is not None else None


def undirected_place_axes(state: ResolveState, assignment: PlaceAssignment) -> set[RoleAxis]:
    """The flow axes `assignment` places the one set the request names without a direction
    on, as a rule of the shape places it (one required role, the open axis, the base of a
    ratio). Empty when the request names none or several."""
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
    """The one place set the request names without a direction (`part_sets`), `None` when
    it names none or several."""
    named = part_sets(state)
    directed = {
        place_key(state.place_sets[name])
        for name in state.entities
        if name in state.place_sets and state.entity_roles.get(name)
    }
    undirected = [key for key in named if key not in directed]
    return named[undirected[0]] if len(undirected) == 1 else None


def query_role_axes(state: ResolveState) -> frozenset[RoleAxis]:
    """The flow axes the query needs a role-bearing shape to declare a role on: each axis
    a resolved place is directed to ("to Kenya" needs the destination), the side of each
    whole population a text names ("to all recipients" needs the destination,
    `named_whole_axes`), and each flow axis an operation runs across ("top recipients" needs
    the destination). An axis requested in full (`state.open_axes`) is a
    preference among the shapes that have these (`without_open_axis_gaps`)."""
    return directed_axes(state) | named_whole_axes(state) | operation_axes(state)


def _declares_axes(shape: ShapeDraft, axes: frozenset[RoleAxis]) -> bool:
    """Whether role-bearing `shape` declares a role on each of `axes`.

    A shape the index includes declares the axes some dataset the part may answer it from
    (`shape_part_datasets`) declares in its index family (`shape_family`,
    `dfo_data_tools.indexes.code_index.views.members.family_declares_roles`), the test the dataset election applies,
    whichever members recall confirmed: a shape of a part naming a provider-only table lacks
    the recipient though another table of the family contains it. A family no dataset
    publishes declares the axes in its rows. Any other shape declares the axes of its
    members' roles (`role_names_by_axis`)."""
    index = get_index()
    family = shape_family(shape, index)
    if family is None:
        return axes <= role_names_by_axis(shape).keys()
    return family_declares_roles(index, family, axes, datasets=shape_part_datasets(shape, index))


def lacks_query_axis(state: ResolveState, shape: ShapeDraft) -> bool:
    """Whether `shape` cannot have an axis the query needs (`query_role_axes`): a
    role-bearing shape that declares no role on it (`_declares_axes`), such as a
    provider-only shape for "aid to Kenya" or "top recipients of US aid", or a one-way
    subject-only variable whose declared side (`series_declarations.declared_side`) is not
    among the query's axes, such as climate finance provided for "climate
    finance to Bangladesh". A ratio whose datasets declare the axis whose party's total
    it divides by (`measure_election.ratio_base_axis`) lacks the query's axes when that axis is
    not among them, as DAC2a's ODA as a share of the recipient's GNI does for "ODA as a
    share of GNI from Norway", which asks for Norway's GNI. It could not place the query's places, or its
    answer could not run the operation, so admissibility refuses it `role_incompatible`
    (`admissibility.judge_measure_and_roles`). Any other subject-only shape lacks no axis:
    it binds a directed place as its subject."""
    axes = query_role_axes(state)
    if not axes:
        return False
    if is_role_bearing(shape):
        if not _declares_axes(shape, axes):
            return True
    elif (side := declared_side(shape)) is not None and side not in axes:
        return True
    base = ratio_base_axis(shape, get_index())
    return base is not None and base not in axes


def without_unasked_axes(
    state: ResolveState,
    shapes: Sequence[ShapeDraft],
    phrases_read: Callable[[ShapeDraft], AbstractSet[str]],
) -> list[ShapeDraft]:
    """`shapes` less each role-bearing shape that publishes on an axis the query does not
    ask for where another role-bearing shape of `shapes` reads as much of the query without
    it, the converse of `lacks_query_axis`.

    A shape's unasked axes are the flow axes it declares a role on (`_declares_axes`) beyond
    those the query needs (`query_role_axes`) or asks every member of (`state.open_axes`). A
    shape leaves when another declares a proper subset of its unasked axes and reads every
    query phrase it reads (`phrases_read`, compared by `walked_members.phrases_within`). "Aid
    from Japan" leaves DAC2a and CRS disbursements, which publish recipients, for DAC1's
    provider totals, since all three read "aid" alike, while "imputed multilateral ODA from
    Germany" keeps DAC2a's imputed table, whose "imputed" DAC1 does not read.

    Shapes of other five-tuples compare too, since a question that names no measure can
    recall a table of another one. "ODA from Japan" leaves CRS commitments, which publish
    recipients and read only "ODA", for DAC1's provider disbursements. A measure word reads
    only on the five-tuple or constraint value it names (`bound_values.held_codes`), so
    "ODA commitments from Japan" keeps commitments over DAC1's disbursements, and
    `"aid attributed to donors via multilaterals"` keeps the imputed tables, whose measure reads
    `"attributed to donors"`.
    "Grant equivalent ODA from France" elects DAC1's grant-equivalent total over the CRS
    grant equivalents: recall adds a row of that DAC1 family beside the CRS hits
    (`clients/graph.with_rival_families`, applied by `recall_hits`), it reads the measure
    word as the CRS does, and it declares no recipient axis. A query naming no measure word
    reads none on any table, so "aid from France" leaves an imputed table of another
    five-tuple for DAC1 as it leaves CRS. A shape recall added for its five-tuple
    (`ShapeDraft.rival`) displaces only shapes of that five-tuple: the query did not recall
    it, so "adolescent birth rate", whose recall cut includes CRS commitments and flows, keeps the CRS
    flows beside the DAC1 commitments total added for the commitments.

    Both shapes must be ones the index includes (`shape_family`). Any other has its
    recalled members alone, a sample of its family, as in `without_open_axis_gaps`. Its
    axes are the sample's, and it reads no index code, so its empty reading would lie within
    any other's ("debt from France" would leave a debt measure for DAC1 aid). The rule
    stands down when a named place has no direction that a rule settles: "imputed rent
    Kenya" leaves the axis the place fills open, so no axis is unasked. A place whose
    direction a rule settles (`ResolveState.undirected_axis`) asks for that axis, so "ODA
    in Germany" leaves DAC2a for DAC1 as "ODA from Germany" does.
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


def operation_axes(state: ResolveState) -> frozenset[RoleAxis]:
    """The flow axes the part's operations run over (`"top donors"` ranks over the origin)."""
    return frozenset(
        operation.over
        for operation in state.operations
        if operation.over == "origin" or operation.over == "destination"
    )


def on_undirected_axis(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[ShapeDraft]:
    """`shapes` less each role-bearing shape whose every flow axis has a place the request
    names with a direction, once a rule settles the axis of the place it names without
    one (`ResolveState.undirected_axis`). Such a shape leaves that place no separate axis,
    so electing it would merge the place into a named side or refuse its direction.

    "Aid from Germany in Kenya" reads Kenya as the recipient. DAC1's provider totals declare
    only the provider axis, already filled by Germany, so they could read Kenya only as a second
    provider, "from Germany and Kenya", and they leave the menu for DAC2a. "Germany external
    debt stocks" names no directed place, so the debt stocks stay though a currency share
    by creditor places Germany as a creditor and settles that axis, and their one required
    role reads Germany as the debtor (`_undirected_place_axis`).

    It runs only once the axis is settled, the case where the part reads the place on one
    side. Every shape stays when none would survive."""
    if state.undirected_axis is None:
        return list(shapes)
    directed = directed_axes(state)

    def merges(shape: ShapeDraft) -> bool:
        axes = role_names_by_axis(shape).keys()
        return is_role_bearing(shape) and bool(axes) and axes <= directed

    kept = [shape for shape in shapes if not merges(shape)]
    return kept or list(shapes)


def without_open_axis_gaps(state: ResolveState, shapes: Sequence[ShapeDraft]) -> list[ShapeDraft]:
    """Consider each axis requested in full (`state.open_axes`) alongside every required
    axis (`query_role_axes`). Drop an indexed role-bearing shape lacking any of those axes
    only if another role-bearing shape covers them all (`_declares_axes`).

    "aid from France to every recipient" leaves a provider-only shape
    for one that lists recipients, and with no such shape the provider-only one stays and
    answers France's total. A subject-only shape stays, and so does a role-bearing shape
    the index does not include: its recalled members are a sample of its family, so a debt
    shape recalled by its totals alone can still have their by-creditor twins."""
    needed = query_role_axes(state)
    kept = list(shapes)
    for axis in sorted(state.open_axes - needed):
        axes = needed | {axis}
        declares = {id(s): _declares_axes(s, axes) for s in kept if is_role_bearing(s)}
        if any(declares.values()):
            kept = [s for s in kept if declares.get(id(s), True) or shape_family(s) is None]
    return kept


def names_a_place(state: ResolveState) -> bool:
    """Whether the query identifies a place that resolved."""
    return any(name in state.place_sets for name in state.entities)


def first_spellings(names: Iterable[str], place_sets: Mapping[str, PlaceSet]) -> dict[str, str]:
    """Map each place to its first spelling in `names`. Use group members and other sets'
    nodes. Skip region members and group nodes."""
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
    """Use each place's first spelling in `names` (`first_spellings`). Use the set's name
    for its node and the resolver's name for a group member, whichever Spec binds the place."""
    return {
        dcid: (
            place_sets[name].member_names.get(dcid, dcid)
            if place_sets[name].kind == "group"
            else name
        )
        for dcid, name in first_spellings(names, place_sets).items()
    }


def parties_of_kind(state: ResolveState, shape: ShapeDraft, where: Mapping[RoleAxis, str]) -> bool:
    """Whether the places the query names, as `assign_named_places` assigns them to `shape`,
    fill every axis of `where` with sets whose every reading is of the named kind
    (`place_set_kinds`). An axis the part leaves open, one no set fills, and a part
    `assign_named_places` refuses do not satisfy it. A role admission the request has not
    asked (`ResolveState.node_admissions`) counts as admitted, so a reading it might allow is
    judged too."""
    assignment = assign_named_places(state, shape)
    return not isinstance(assignment, str) and _fills_with_kind(state, shape, assignment, where)


def held_party_words(state: ResolveState, shape: ShapeDraft) -> tuple[PartyWord, ...]:
    """The words of the part that name a party `shape` binds (`bind_place_roles`), as the
    places the query names assign to it (`assign_named_places`). Empty when they refuse, and
    with no assignment when the part states no such word."""
    if not state.party_sets:
        return ()
    assignment = assign_named_places(state, shape)
    if isinstance(assignment, str):
        return ()
    return _held_party_words(state, shape, assignment)


def bind_place_roles(
    state: ResolveState, shape: ShapeDraft, *, direction: RoleAxis | None = None
) -> PlaceAssignment | PlaceRoleRefusal:
    """The query's places assigned to `shape`'s roles, or the refusal (`placed_roles`), with
    the part's region record they settle written to its scope selection
    (`ResolveState.scope_selection`): the first shape that binds a recipient region writes
    it."""
    placed = placed_roles(state, shape, direction=direction)
    if placed.region_record is not None:
        state.scope_selection.write(placed.region_record)
    return placed.assignment


def placed_roles(
    state: ResolveState, shape: ShapeDraft, *, direction: RoleAxis | None = None
) -> PlacedRoles:
    """Assign the query's place sets to `shape`'s roles (`assign_named_places`), or name the
    refusal, with each whole population a text names on its side (`_named_wholes`), and on
    each flow axis they leave unnamed the party a word of the part names there
    (`_held_party_words`) as the axis's one set: "multilateral ODA to Kenya" fills the
    provider axis of a DAC2a shape with its multilaterals total. The axes keep the order
    `assign_named_places` gives them, destination first. `direction` is
    `assign_named_places`'s. Writes nothing to `state`. The region record the assignment
    settles is returned beside it (`PlacedRoles.region_record`).

    The assignment binds no total on a side the part leaves unnamed. Binding repair offers
    one there (`whole_total_candidates`) and keeps it only when the settled bindings have
    data for the total (`holds_whole_total`). Before repair or an alternate's walk, read
    only the named places."""
    assignment = assign_named_places(state, shape, direction=direction)
    if isinstance(assignment, str):
        return PlacedRoles(assignment)
    assignment, record = _with_region_residuals(state, shape, assignment)
    assignment = _named_wholes(state, shape, assignment)
    # A side a listed population opens was named in the request's words.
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


def totalled_axes(state: ResolveState) -> tuple[RoleAxis, ...]:
    """The flow axes the part totals, origin first, read from the part alone: no name of
    the part is directed to the axis, no operation runs over it, and the part does not ask
    every member of it (`ResolveState.open_axes`). An operation over an axis needs every
    member's value (`Operation.over`): it may filter, rank or count them, so the side's
    total cannot stand in for them, an `aggregate` included. "ODA to Ethiopia" and a sum
    over no axis total the providers. `"ODA to Ethiopia by donor"`, `"top donors to Ethiopia"`,
    a sum over the providers and a share or growth over them list them."""
    directed = {role.axis for name in state.entities for role in state.entity_roles.get(name) or ()}
    over = {operation.over for operation in state.operations}
    return tuple(
        axis
        for axis in ("origin", "destination")
        if axis not in directed and axis not in over and axis not in state.open_axes
    )


def whole_total_candidates(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> tuple[PlaceAssignment, ...]:
    """`assignment` with each whole total role-bearing `shape` offers on a side it leaves
    unnamed, in the order binding repair tries them: its parties' sets fill that side, which
    leaves `open_axes`, and its reading is `PlaceAssignment.whole`. Empty when the shape
    offers none. Each side offers at most one total, so there are at most two candidates.

    The candidates read no binding and no coverage, so the role keys each gives are fixed
    before any binding is settled under them. A side offers a total where every dataset the
    shape answers from (`measure_election.declared_datasets`) reads its parties whole over the
    part's period (`whole_reading.whole_reading`), or serves it as the side's containing
    total (`whole_totals.containing_reading`: DAC1's DAC countries' total), the shape
    declares a role on that side, and `assignment` leaves it unnamed. Each side the part totals (`totalled_axes`) offers
    the total of every party there, origin first: both sides unnamed offer the providers'
    total, then the recipients' total, one at a time, since the source publishes no figure
    between two whole totals. For the same reason a side a text names a whole population on
    (`"official donors"`) offers none, and once that population binds there (`_named_wholes`)
    neither side does. A total of the bilateral destinations ("developing countries",
    `scope_conventions.bilateral_side_total`) has no whole marker, and the source
    publishes the providers' total to it, so bound there it leaves the provider side's total on
    offer. Use the first candidate with data under the bindings settled for its role keys
    (`holds_whole_total`)."""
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
    """`assignment` with the sets of `whole`'s parties on its side, which leaves
    `open_axes`, and `whole` as its reading."""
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
    """Check the coverage snapshot for data in `shape`'s family at `candidate`'s whole total
    and other places (`coverage_series.holds_series`). Use `bindings` as settled under
    `candidate`'s role keys. Absent or unknown coverage leaves that side to its parties."""
    return bool(holds_series(state, shape, candidate.sets, bindings=bindings))


def assign_named_places(
    state: ResolveState, shape: ShapeDraft, *, direction: RoleAxis | None = None
) -> PlaceAssignment | PlaceRoleRefusal:
    """Assign the query's place sets to `shape`'s roles, or name the refusal.

    ``role_incompatible`` covers a subject-only shape when the query identifies both flow ends
    (`subject_shapes_refused`), and a place on an axis the shape declares no role on.
    ``role_not_resolved`` covers a missing or contradicted axis.

    A role-bearing shape has no subject slot: each set takes its door-resolved axis, and
    origins are kept for nearest-real probes. A set with no axis fills the axis the part
    settles for it (`ResolveState.undirected_axis`), else the shape's one required role
    while no directed set has its axis, or on an alternate that requires two the axis the
    elected shape assigns it
    (`_undirected_place_axis`). It is ambiguous when no such axis exists, when a second set
    also lacks an axis, or when a directed set already has that axis. Raw text compares
    extractor roles with the query wording. Parsed role text has no separate preposition
    channel, though wording inside ``variable_text`` can contradict it.

    A subject-only shape takes every set as its subject, and a directed set drops its
    direction (`discarded_directions`).

    Texts that name one place are one set (`part_sets`). On a role-bearing shape it fills
    each axis any of its texts is directed to, and is undirected only when none of them
    includes a direction. It reads as its members on an axis where a text directed there
    asks for them (`_asks_members`). Where it reads as its members on one axis and not the
    other, each axis has its set (`PlaceSet.end`), so "aid from African countries to
    Africa" reads Africa's members as the providers and Africa whole as the recipient. A
    subject-only shape drops a direction for each text that includes one.

    A role-bearing shape leaves open each axis of `state.open_axes` that no set fills. A
    filled axis wins over an open one (`PlaceAssignment.open_axes`).

    `direction` places a set named without a direction that no rule places on that axis,
    one reading of the direction the question leaves unstated (`direction_assignments`).
    """
    place_sets = state.place_sets
    named = part_sets(state)

    if not is_role_bearing(shape) and subject_shapes_refused(state):
        return "role_incompatible"

    if is_role_bearing(shape):
        # The axes each set's texts direct it to, in query order, each with whether a text
        # directed there asks for the set's members. A self-flow has both.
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
            axes_of[undirected[0]][undirected_axis] = named[undirected[0]].reading == "members"
        # Check each occurrence's span. Either contradictory axis refuses the query.
        if _contradicted_names(state, (name for name in state.entities if name in place_sets)):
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
        # Use the first axis when a name occurs at both flow ends.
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


# The places one Spec binds on each role key, in `place_order`.
type PlaceLists = dict[EntityRoleKey, tuple[str, ...]]


def _members_reading(place_set: PlaceSet, residuals: tuple[str, ...] = ()) -> tuple[str, ...]:
    """The set's members and the `residuals` it binds beside them as one sum
    (`PlaceAssignment.residuals`), or its node when it does not expand or has no member."""
    if not place_set.members:
        return place_set.dcids("default")
    return (*place_set.members, *residuals)


def undecided_sets(
    assignment: PlaceAssignment,
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> tuple[PlaceSet, ...]:
    """The sets of `assignment` whose reading a Spec's read decides, those that can
    read either whole or as their members (`set_choices`)."""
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
    """Settle each set of `assignment` to one reading for one Spec, its node, its total or its
    members, and return the places the Spec binds on each role key.

    A set with one reading (`set_choices`) takes it. A set that can read either binds itself
    whole when the Spec contains data there, trying its node, then its total (`_wholes`):
    `has_data` is the Spec's read over the places it is given. So a group binds the total
    its dataset publishes for it ("Africa (DAC)") only when that dataset publishes the total
    on the role, and its members otherwise. When such sets fill different roles, one each,
    they are first read together whole, each combination of their wholes in order, and bind
    the first with data: observations between two nodes, aid from one subregion to
    another, or between two totals, G7 aid to Africa, is that pairing. Otherwise each is read
    whole on each role it fills, every other set at its members. A set on two roles is read
    whole on both and takes one reading. Two sets on one role settle apart, so the role can
    have one set's node beside another's members. When more than one set reads whole and the
    Spec has no data at the places they give together, every one of them binds its members.
    Every read here shares the Spec's one batch (`UnsettledPlace.settle`).

    A `has_data` that raises does not leave any reading chosen. The failure is the Spec's read
    failing.

    Raises `PlaceSetNotAdmittedError` naming the sets with no reading, before any read.
    Role admission keeps only shapes that give every set a reading
    (`phase_intake._prune_shapes_by_admission`), so this is reached only by a shape whose
    assignment the prune could not build, or one the election narrowed or re-assigned.
    Raises `PlaceSetTooLargeError` when the places chosen exceed `bound`, counted as the
    distinct dcids on each role summed over the roles. The count is of the reading chosen,
    so a set with more members than `bound` binds a node or total that contains data. `None`
    checks no bound.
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
    """`places`, or `PlaceSetTooLargeError` when their distinct dcids per role, summed over
    the roles, exceed `bound`."""
    count = sum(len(dcids) for dcids in places.values())
    if bound is not None and count > bound:
        raise PlaceSetTooLargeError(count=count, bound=bound)
    return places


def settled_roles(shape: ShapeDraft, assignment: PlaceAssignment, places: PlaceLists) -> PlaceRoles:
    """The binding of `shape` to `places`, the places `settle_place_sets` chose for
    `assignment` on each role key.

    A role-bearing shape binds its destinations as the where places and keeps its origins.
    A subject-only shape binds every place as its subject, and states each direction it
    drops in place order, at the first place of the set its text names. `places` can leave
    a do not set any place, since the read that tests one set's node binds that node alone on its
    role. Such a set's direction is stated after the others.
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
        """The first place the set at `key` binds: its node when bound, else its first
        member, else `None`."""
        place_set = by_key[key]
        if place_set.node is not None and place_set.node.dcid in bound:
            return place_set.node.dcid
        return min((dcid for dcid in place_set.members or () if dcid in bound), default=None)

    def place_order_of(dropped: tuple[str, RoleAxis, str]) -> tuple[bool, str, str, str]:
        """Where a dropped direction is stated: at its set's first place, those whose set
        binds none last, then by text and axis."""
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
    """The request texts whose flow direction a `role_not_resolved` refusal could not tell,
    in query order: every text of each untold group (`untold_direction_groups`). Empty when
    every name's direction is told, as when materialisation refuses the roles."""
    untold = {name for texts in untold_direction_groups(state) for name in texts}
    return tuple(name for name in dict.fromkeys(state.entities) if name in untold)


def untold_direction_groups(state: ResolveState) -> tuple[tuple[str, ...], ...]:
    """The request texts of each place a `role_not_resolved` refusal could not tell the
    flow direction of, one tuple per untold group (`_untold_groups`), each in query order,
    so a refusal identifies one place set read under several texts as one place."""
    return tuple(tuple(texts) for texts in _untold_groups(state, _text_groups(state)).values())


def untold_direction_labels(state: ResolveState) -> tuple[str | None, ...]:
    """The graph's label for each place `untold_direction_groups` names, parallel to it:
    the set's label (`PlaceSet.label`), else the resolver's name for its entity, else
    the registry's label for its group. ``None`` for a text that resolved to no set. A
    refusal identifies a place by it where two places are written alike."""
    return tuple(
        _place_label(state, texts[0])
        for texts in _untold_groups(state, _text_groups(state)).values()
    )


def _place_label(state: ResolveState, name: str) -> str | None:
    """The graph's label for the place set `name` resolved to (`untold_direction_labels`)."""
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
    """The request texts in groups, by group key, in query order: the texts that name one
    place set under its place key, and each text that resolved to no set alone under
    the text."""
    groups: dict[str, list[str]] = {}
    for name in dict.fromkeys(state.entities):
        place_set = state.place_sets.get(name)
        groups.setdefault(name if place_set is None else place_key(place_set), []).append(name)
    return groups


def _untold_groups(state: ResolveState, groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """The `groups` whose flow direction the question leaves untold, in their order: those
    no text of which includes a direction, a text that resolved to no set and names a whole
    population (`ResolveState.whole_named`, `ResolveState.whole_listed`) aside, else those
    one of whose texts states a direction the query's wording contradicts
    (`role_text.role_contradicted`)."""
    undirected = {
        key: texts
        for key, texts in groups.items()
        if not any(state.entity_roles.get(name) for name in texts) and not _whole_text(state, texts)
    }
    if undirected:
        return undirected
    return {key: texts for key, texts in groups.items() if _contradicted_names(state, texts)}


def _whole_text(state: ResolveState, texts: list[str]) -> bool:
    """Whether `texts` is one text that resolved to no place set and names a whole
    population, which binds on its side and has no direction to tell."""
    return (
        len(texts) == 1
        and texts[0] not in state.place_sets
        and (texts[0] in state.whole_named or texts[0] in state.whole_listed)
    )


def direction_readings(state: ResolveState) -> tuple[dict[str, RoleAxis], ...]:
    """The readings a `role_not_resolved` refusal offers for the directions the question
    leaves untold, each mapping every request text of every untold set to one flow axis.

    The untold sets are the place sets among the untold groups (`_untold_groups`): those no
    text of which includes a direction, else those whose stated direction the query's
    wording contradicts. Each takes one axis on which the elected shape declares a role and
    that the part does not ask open (`ResolveState.open_axes`, or an operation's `over`); an
    open axis counts as named and does not take any set. A reading is kept when every such axis then
    has a set, a directed one or a whole population a text names (`named_whole_axes`)
    included. Readings run over the sets in query order, origin first. Empty when the shape
    declares no role, no set is untold, or more than `MAX_DIRECTION_READINGS` readings are
    kept. The count stops there, so no reading past it is built."""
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


def request_named_groups(state: ResolveState, roles: PlaceRoles) -> tuple[NamedGroup, ...]:
    """The groups the query named, each with the members its name binds: every resolver
    group, continent and subregion that has a member, then the whole population the
    binding reads on one side (`PlaceRoles.whole`, `WholeReading.named_group`).

    `build_spec` names a role by one of these when the role binds exactly its members or its
    total (`PlaceSet.total`), and by the total's label where it binds the total
    (`spec_build.role_entity_groups`). A set the binding read as the OECD's region
    (`PlaceRoles.readings`) is that reading, named by its registry group (`PlaceSet.group_id`)
    and the registry's label, with no node, so a resubmit restores it from the registry. A
    group with its graph node takes that node's type and the graph's label for it. A
    resolver group without one takes the registry's label and names its registry id
    (`PlaceSet.group_id`). A group whose node the graph does not give any label keeps the query's
    name, or a pin's graph label. List group members named separately, on the roles
    they fill in the Spec (`PlaceRoles.named_alone`). A place read on each
    end alone names the group of each end's reading once, so "aid from sub-Saharan African
    countries to sub-Saharan Africa" read as the OECD's region on the recipient end names
    the graph region and the OECD's. A party read with its descendants
    (`PlaceSet.party_closure`) is named as its party's group, with the party's node, when one
    reporting organisation files its parties, so a planner can sum the data. Omit the group
    where two or more file them (`PlaceRoles.reported_apart`). Read each party separately
    in either case.
    """

    def group(place_set: PlaceSet) -> NamedGroup:
        members = place_set.members or ()
        return NamedGroup(
            label=place_set.label or _pin_label(state, place_set.name) or place_set.name,
            dcid=None if place_set.node is None or place_set.oecd_read else place_set.node.dcid,
            entity_type=(
                None if place_set.node is None or place_set.oecd_read else place_set.node.graph_type
            ),
            member_dcids=frozenset(members),
            named_alone=frozenset(
                (role, dcid) for role, dcid in roles.named_alone if dcid in members
            ),
            total=place_set.total,
            group_id=(
                place_set.group_id if place_set.node is None or place_set.oecd_read else None
            ),
        )

    return tuple(
        named
        for place_set in part_sets(state).values()
        for named in dict.fromkeys(
            group(s)
            for s in _bound_readings(roles.readings, place_set)
            if s.members and place_key(s) not in roles.reported_apart
        )
    ) + (() if roles.whole is None else (roles.whole.named_group(),))


def _bound_readings(readings: Mapping[str, PlaceSet], place_set: PlaceSet) -> tuple[PlaceSet, ...]:
    """The sets the binding read the request's `place_set` as (`PlaceRoles.readings`): the
    set of each end for a place read on each end alone, else its one reading, else
    `place_set` itself."""
    place = named_place(place_set)
    by_end = tuple(s for s in readings.values() if s.end is not None and named_place(s) == place)
    return by_end or (readings.get(place, place_set),)


def _whole_bound(place_set: PlaceSet, bound: Collection[str]) -> str | None:
    """Return `place_set`'s node if in `bound`, otherwise its total if bound, or `None`."""
    node = None if place_set.node is None else place_set.node.dcid
    return next((d for d in (node, place_set.total) if d is not None and d in bound), None)


def _end_reading(readings: Mapping[str, PlaceSet], place_set: PlaceSet, axis: RoleAxis) -> PlaceSet:
    """The set the binding read the request's `place_set` as on the `axis` end: the set of
    that end for a place read on each end alone, else its one reading, else `place_set`."""
    by_end = readings.get(place_key(dataclasses.replace(place_set, end=axis)))
    return by_end or readings.get(named_place(place_set), place_set)


def group_request_names(state: ResolveState) -> dict[str, tuple[str, AskedReading | None]]:
    """The query's name for each group `request_named_groups` labels otherwise, keyed by that
    label ("EU" for "European Union"), so a departure asks for the group in the request's
    words (`RegionResult.entity_words`), with the reading of the set the label names
    (`RegionResult.entity_readings`). Key each set by its label, its OECD reading's label
    (`PlaceSet.oecd`, the registry's label for the DAC group: "South
    of Sahara (DAC)" for "Sub-Saharan Africa"), and its total's and its OECD reading's total's
    (`whole_reading.total_label`: "DAC countries" for "DAC"). Every label maps to the set's
    name (`part_sets`), the words of its first text that is no pin, whichever text gave the
    set its reading. Skip labels already posted as separate query texts. A whole population
    the query names (`"all donors"`, `ResolveState.whole_named`) is keyed by the label the side reading it includes
    (`whole_totals.named_whole_label`), with no reading, since it names several parties, and
    by the label of its official members where the datasets of the elected shape or of a bind
    menu alternate read those alone (`official_members`). A label a reading and its total share ("South of Sahara (DAC)")
    names the reading."""
    groups = {
        label: (named.name, _label_reading(named, place_set, kind))
        for named in part_sets(state).values()
        for place_set in (named, named.oecd)
        if place_set is not None and place_set.members
        for label, kind in _set_labels(place_set)
        if label != named.name and label not in state.entities
    }
    wholes = {
        label: (text, None)
        for text, dcids in state.whole_named.items()
        if (label := named_whole_label(dcids)) is not None
    }
    # A population some shape the part may answer from, the elected one or an alternate of
    # the bind menu, reads as its official members alone (`official_members`, as
    # `_named_wholes` reads it over that shape's datasets) includes their label: on DAC2a
    # "all donors" reads "official donors (DAC)".
    shapes = [] if state.shape_draft is None else [state.shape_draft, *state.capped_shapes]
    for shape in shapes:
        datasets = [dataset.id for dataset in declared_datasets(shape, get_index())]
        for text, dcids in state.whole_named.items():
            kept = official_members(dcids, datasets=datasets)
            if kept != dcids and (label := named_whole_label(kept)) is not None:
                wholes.setdefault(label, (text, None))
    return {**groups, **wholes}


def _set_labels(place_set: PlaceSet) -> Iterator[tuple[str, AskedReadingKind]]:
    """The labels `place_set` lists with the reading each names, its label first and
    its total's second. A label the two share names the set's reading."""
    own = place_set.label
    if own is not None:
        yield own, "oecd" if place_set.oecd_read else "node"
    if place_set.total is not None and (total := total_label(place_set.total)) != own:
        yield total, "total"


def _label_reading(
    named: PlaceSet, place_set: PlaceSet, kind: AskedReadingKind
) -> AskedReading | None:
    """The reading a label of `place_set`, the set `named` or its OECD reading, names as
    `kind`, stated against `named`'s ref: its node, else its registry id, else its
    total. None for a set with none of them."""
    node = None if named.node is None else named.node.dcid
    ref = next((d for d in (node, named.group_id, named.total) if d), None)
    if ref is None:
        return None
    return AskedReading(reading=kind, ref=ref, total=place_set.total, group_id=place_set.group_id)


def single_node_dcids(state: ResolveState) -> dict[str, str]:
    """The node each entity name of the part resolved to alone, in query order: a set with
    a node that is neither a group nor read as its members. A group, a set read as its
    members, and an ambiguous or unresolved name are left out, since re-resolving such a
    text keeps its members or its candidates."""
    return {
        name: place_set.node.dcid
        for name in dict.fromkeys(state.entities)
        if (place_set := state.place_sets.get(name)) is not None
        and place_set.kind != "group"
        and place_set.reading != "members"
        and place_set.node is not None
    }


def bound_entity_refs(state: ResolveState) -> dict[str, tuple[str, ...]]:
    """The places the part's settled binding (`ResolveState.place`) assigns to each entity
    text (`RegionResult.entity_refs`).

    A text is read on the flow ends it is directed to where the binding has them, and on
    every role otherwise. On each, its set as the binding read that end
    (`PlaceRoles.readings`) binds one reading (`settle_place_sets`): its node when the
    binding contains it there, else its total (`PlaceSet.total`), else its members present
    in the binding. If no end binds it as members, return its node or total refs from the
    ends that bind it whole. If any end binds its members, return the set's ref from the
    first end read as members (`_own_ref`), followed by those members in `place_order`.
    A text naming a whole population (`"all donors"`, `ResolveState.whole_named`) binds
    the parties it names that are present in the binding, and one
    asked member by member (`ResolveState.whole_listed_parties`) states the parties it names,
    whose side the answer lists open, so "developing countries" states
    `DACDevelopingCountries` read whole or listed. A text no end binds, ambiguous or
    unresolved, is left out.

    A part refused before a shape's places are installed (`ResolveState.places_bound`),
    whether before election or after it, states the node each text names alone
    (`single_node_dcids`).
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
    """The ref a set read as its members states for itself: for an OECD reading its total,
    else its registry id; otherwise its node, else its total, else its registry id."""
    node = None if place_set.node is None else place_set.node.dcid
    owns = (place_set.total, place_set.group_id) if place_set.oecd_read else (node,)
    return next((d for d in (*owns, place_set.total, place_set.group_id) if d), None)


def place_order(dcids: Iterable[str]) -> list[str]:
    """The order every answer states a set of places in: distinct dcids, sorted, as the
    identity core stores them (`spec_id._entities_member`). A first answer and a resubmit of
    it, which has no naming order, name and probe their places alike."""
    return sorted(set(dcids))


def where_binding(where_dcids: list[str]) -> SlotBindingDraft | None:
    """The where-slot binding for a shape's bound places: a value, a set, or none."""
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
    """The assignment of the query's places to `elected`, the shape the role-class election
    returned for `admitted`, whose places were assigned as `roles`.

    The election can narrow a role-bearing shape to a class that requires roles the query's
    places do not name: a debt shape with a recipient-only total and its by-creditor
    variants takes an undirected Kenya as the recipient, and the by-creditor class it can
    narrow to gives Kenya no role. So a shape that stays role-bearing, or stays
    subject-only, keeps the assignment it was admitted with. A shape the mint's walk turns
    from one kind into the other is assigned again (`bind_place_roles`): an assignment to
    flow roles does not describe a subject's places, nor the reverse."""
    if is_role_bearing(elected) == is_role_bearing(admitted):
        return roles
    return bind_place_roles(state, elected)


def bind_alternate_place_roles(
    state: ResolveState, alternates: Iterable[tuple[int, ShapeDraft]]
) -> tuple[dict[int, PlaceAssignment], dict[int, str]]:
    """Assign each alternate's places, returning assignments and refusal reasons by index.

    A shape whose places include a direction it cannot take refuses here and is logged. The
    caller keeps it out of the candidates rather than answer under another shape's roles.
    The caller may pass shapes nobody nominated, so the log identifies the binding failure only.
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
