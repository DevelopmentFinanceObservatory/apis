"""The flow axis a place named without a direction is read on, settled once before the menu seats so
that every reader agrees.

While no rule settles it, the part offers each reading that has data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, role_names_by_axis
from dfo_apis.search.families.values.measure_election import shape_part_datasets
from dfo_apis.search.render.facts.departure_fact import UndirectedReading, UndirectedRule
from dfo_apis.search.scope.axes.region import policy_members
from dfo_data_tools.indexes.code_index.model.declarations import TOTAL_GROUPS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.region.availability import undirected_series
from search.engine.region.place_roles import directed_axes, operation_axes, undirected_set
from search.engine.region.place_set import PlaceSet
from search.engine.region.state import ResolveState


def settle_undirected_axis(
    state: ResolveState, shapes: Sequence[ShapeDraft]
) -> UndirectedReading | None:
    """The axis the one undirected place set is read on, by the first rule that settles it.
    1. `operation`: an operation over one flow axis beside a single place takes the other, whatever
      coverage or shapes say ("Korea's top donors"). A group can scope the ranked axis, so this
      needs a single place.
    2. `complement`: directed places stand on one axis and coverage finds the undirected place on
      the other.
    3. `coverage`: only one axis has observations.
    4. `declaration`: a dataset declares every place of the set a provider. Rules after the first
      choose only among open axes, so "aid from Germany and France" never seats France beside
      Germany. None when there are no or several such sets, or no rule applies.
    """
    place_set = undirected_set(state)
    if place_set is None:
        return None
    open_axes = _open_axes(state, place_set, shapes)
    complement = _complement_axis(state, place_set, shapes)
    if complement is not None and complement[1] == "operation":
        return UndirectedReading(*complement)
    if complement is not None and complement[0] not in open_axes:
        complement = None
    reads = undirected_series(state, shapes)
    if complement is not None and True in reads.get(complement[0], frozenset()):
        return UndirectedReading(*complement)
    held = [axis for axis, found in reads.items() if True in found and axis in open_axes]
    if len(held) == 1:
        return UndirectedReading(held[0], "coverage")
    if "origin" in open_axes and (datasets := declaring_datasets(place_set, shapes)):
        return UndirectedReading("origin", "declaration", listed_by=datasets)
    return None


def _open_axes(
    state: ResolveState, place_set: PlaceSet, shapes: Sequence[ShapeDraft]
) -> frozenset[RoleAxis]:
    declared = frozenset(
        axis for shape in shapes if is_role_bearing(shape) for axis in role_names_by_axis(shape)
    )
    ranked = operation_axes(state) if not place_set.members else frozenset()
    return declared - ranked - directed_axes(state)


def _complement_axis(
    state: ResolveState, place_set: PlaceSet, shapes: Sequence[ShapeDraft]
) -> tuple[RoleAxis, UndirectedRule] | None:
    directed = directed_axes(state)
    taken = directed | (operation_axes(state) if not place_set.members else frozenset())
    if len(taken) != 1:
        return None
    other: RoleAxis = "destination" if "origin" in taken else "origin"
    if not directed:
        return (other, "operation") if any(is_role_bearing(shape) for shape in shapes) else None
    if not any(is_role_bearing(shape) and len(role_names_by_axis(shape)) == 2 for shape in shapes):
        return None
    return other, "complement"


def declaring_datasets(place_set: PlaceSet, shapes: Sequence[ShapeDraft]) -> tuple[str, ...]:
    places = place_set.dcids()
    if not places:
        return ()
    index = get_index()
    providers = declared_providers(index)
    answering = frozenset(
        dataset
        for shape in shapes
        if is_role_bearing(shape) and "origin" in role_names_by_axis(shape)
        for dataset in shape_part_datasets(shape, index)
    )
    declaring = answering.intersection(*(providers.get(place, frozenset()) for place in places))
    return tuple(sorted(declaring))


@per_index
def declared_providers(index: CodeIndex) -> Mapping[str, frozenset[str]]:
    """The places datasets declare providers: members of a group whose total declares providers, and
    private parties published on the origin axis.
    """
    declared: dict[str, set[str]] = {}
    for row in index.parties.values():
        if row.kind == "party" and row.party_class == "private":
            members: frozenset[str] = frozenset((row.dcid,))
        elif (
            (total := TOTAL_GROUPS.get(row.dcid)) is not None
            and total.declares_providers
            and row.totals is not None
        ):
            members = policy_members(row.totals)
        else:
            continue
        for member in members:
            declared.setdefault(member, set()).update(
                dataset for dataset, axis in row.published if axis == "origin"
            )
    return {member: frozenset(datasets) for member, datasets in declared.items()}
