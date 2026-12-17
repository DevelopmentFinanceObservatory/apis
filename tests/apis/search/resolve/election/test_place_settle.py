"""How one Spec settles each place set it names to its node or its members.

`settle_place_sets` is the rule, tested over assignments built by hand and a read that
answers from a table of the places holding data. `bind_place_roles` decides which sets a
request asks the members of. `UnsettledPlace.settle` runs the rule over a Spec's own read,
tested through `standard_resolve` on a small graph.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.binding.whole_reading import total_label
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.models.doors.request import (
    Operation,
)
from dfo_apis.search.models.parts.asked import (
    MAX_ASKED_NAMES,
    AskedReading,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.resolve.election.phase_intake import oecd_reading
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.places import place_assignment, place_roles
from dfo_apis.search.resolve.places.decisions import PlaceSetNotAdmittedError, PlaceSetTooLargeError
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
    part_sets,
    place_key,
)
from dfo_apis.search.resolve.places.place_context import PlaceContext, UnsettledPlace
from dfo_apis.search.resolve.places.place_roles import (
    PlaceLists,
    bind_place_roles,
    bound_entity_refs,
    group_request_names,
    request_named_groups,
    settle_place_sets,
    settled_roles,
)
from dfo_apis.search.resolve.places.place_set import PlaceNode, PlaceSet
from dfo_apis.search.resolve.places.wholes.whole_totals import named_whole_label
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.standard import FacetBatch, standard_resolve
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.scope.state import ScopeState
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.scope_conventions import REGION_READINGS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.entity_resolution.types import Entity
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_GHA, _KEN, _TZA = "country/GHA", "country/KEN", "country/TZA"
_DEU, _FRA = "country/DEU", "country/FRA"
_IDN, _IND = "country/IDN", "country/IND"

_KENYA = PlaceSet(name="Kenya", kind="place", node=PlaceNode(_KEN, ("Country",)))
_AFRICA = PlaceSet(
    name="Africa",
    kind="region",
    node=PlaceNode("africa", ("Continent",)),
    members=(_GHA, _KEN, _TZA),
    member_type="Country",
)
_ASIA = PlaceSet(
    name="Asia",
    kind="region",
    node=PlaceNode("asia", ("Continent",)),
    members=(_IDN, _IND),
    member_type="Country",
)
_EU = PlaceSet(
    name="European Union",
    kind="group",
    node=PlaceNode("EuropeanUnion", ("ContinentalUnion",)),
    members=(_DEU, _FRA),
    member_type="Country",
)
_AFRICAN_UNION = PlaceSet(
    name="African Union", kind="group", node=None, members=(_GHA, _KEN), member_type="Country"
)


def _admits_every_type(_key: str, _graph_type: str) -> bool:
    return True


def _subject_holds(*held: str) -> Callable[[PlaceLists], bool]:
    """A subject series holding data at `held`."""
    return lambda places: any(dcid in held for dcid in places["observationAbout"])


def _flow_holds(*rows: tuple[str, str]) -> Callable[[PlaceLists], bool]:
    """A flow series holding the `(origin, destination)` rows."""
    return lambda places: any(
        (origin, destination) in rows
        for origin in places["origin"]
        for destination in places["destination"]
    )


def _settle(
    assignment: PlaceAssignment,
    has_data: Callable[[PlaceLists], bool],
    *,
    admits: Callable[[str, str], bool] = _admits_every_type,
    bound: int | None = None,
) -> PlaceLists:
    return settle_place_sets(
        assignment, admits=admits, index=get_index(), has_data=has_data, bound=bound
    )


# One set on two roles.


_EU_NODE = "EuropeanUnion"


@pytest.mark.parametrize(
    ("place_set", "rows", "refused_role", "expected"),
    [
        pytest.param(
            _EU, [(_EU_NODE, _EU_NODE)], None, (_EU_NODE,), id="node-holds-rows-on-both-roles"
        ),
        pytest.param(
            _EU,
            [(_EU_NODE, _FRA), (_DEU, _EU_NODE)],
            None,
            (_DEU, _FRA),
            id="node-holds-rows-on-one-role-at-a-time",
        ),
        pytest.param(
            _EU,
            [(_EU_NODE, _EU_NODE)],
            "destination",
            (_DEU, _FRA),
            id="one-role-refuses-the-node",
        ),
        pytest.param(
            _AFRICA,
            [("africa", "africa")],
            None,
            (_GHA, _KEN, _TZA),
            id="the-provider-role-takes-no-continent",
        ),
    ],
)
def test_a_set_on_two_roles_takes_one_reading(place_set, rows, refused_role, expected) -> None:
    """A set named once that fills both flow roles binds its node only when both roles
    admit the node, by its type and by its kind (`role_kinds.role_takes`), and the series
    holds rows with the node on both. Otherwise it binds its members on both. No release
    lists a continent as a provider, so Africa binds its members though its node holds rows
    on both roles."""
    assignment = PlaceAssignment(sets={"origin": (place_set,), "destination": (place_set,)})
    node = cast(PlaceNode, place_set.node)

    settled = _settle(
        assignment,
        _flow_holds(*rows),
        admits=lambda key, graph_type: not (key == refused_role and graph_type == node.graph_type),
    )

    assert settled == {"origin": expected, "destination": expected}


def test_a_set_with_no_members_reads_its_node_only_on_a_flow_role_that_takes_it() -> None:
    """A set with no members reads its node. Kenya, a country, does so on the provider role,
    but a continent the membership policy holds no members for has no reading there, since
    the provider role takes no continent (`role_kinds.role_takes`), so settling refuses it
    before any read."""
    reads: list[PlaceLists] = []
    africa = PlaceSet(name="Africa", kind="region", node=PlaceNode("africa", ("Continent",)))

    def has_data(places: PlaceLists) -> bool:
        reads.append(places)
        return True

    assert _settle(PlaceAssignment(sets={"origin": (_KENYA,)}), has_data) == {"origin": (_KEN,)}
    with pytest.raises(PlaceSetNotAdmittedError):
        _settle(PlaceAssignment(sets={"origin": (africa,)}), has_data)
    assert reads == []


def test_a_node_no_role_admits_is_not_read() -> None:
    read: list[PlaceLists] = []
    assignment = PlaceAssignment(sets={"destination": (_AFRICA,)})

    settled = _settle(
        assignment,
        lambda places: bool(read.append(places)),
        admits=lambda _key, graph_type: graph_type != "Continent",
    )

    assert settled == {"destination": (_GHA, _KEN, _TZA)}
    assert read == []


# Two sets.


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [("EuropeanUnion", _KEN)],
            {"origin": ("EuropeanUnion",), "destination": (_GHA, _KEN, _TZA)},
            id="one-node-holds-rows-to-the-others-members",
        ),
        pytest.param(
            [("EuropeanUnion", _KEN), (_FRA, "africa"), ("EuropeanUnion", "africa")],
            {"origin": ("EuropeanUnion",), "destination": ("africa",)},
            id="both-nodes-hold-rows-together",
        ),
        pytest.param(
            [("EuropeanUnion", _KEN), (_FRA, "africa")],
            {"origin": (_DEU, _FRA), "destination": (_GHA, _KEN, _TZA)},
            id="both-nodes-hold-rows-apart-and-none-together",
        ),
        pytest.param(
            [(_FRA, _KEN)],
            {"origin": (_DEU, _FRA), "destination": (_GHA, _KEN, _TZA)},
            id="neither-node-holds-rows",
        ),
    ],
)
def test_two_sets_on_two_roles_are_each_read_against_the_others_members(rows, expected) -> None:
    """Each set's node is read with the other set at its members. When both take their
    node and the series holds no row between the two nodes, both bind their members."""
    assignment = PlaceAssignment(sets={"origin": (_EU,), "destination": (_AFRICA,)})

    assert _settle(assignment, _flow_holds(*rows)) == expected


def test_two_sets_on_one_role_settle_apart() -> None:
    """Africa's node holds the series and Asia's does not, so the role binds Africa's node
    beside Asia's members and the country named with them."""
    assignment = PlaceAssignment(sets={"observationAbout": (_AFRICA, _ASIA, _KENYA)})

    settled = _settle(assignment, _subject_holds("africa", _IDN, _KEN))

    assert settled == {"observationAbout": ("africa", _IDN, _IND, _KEN)}


def test_a_node_is_read_alone_on_its_role() -> None:
    """Kenya holds the series and Africa's node does not. Africa is read at its node alone,
    so Kenya's data does not bind the node."""
    assignment = PlaceAssignment(sets={"observationAbout": (_AFRICA, _KENYA)})

    assert _settle(assignment, _subject_holds(_KEN)) == {"observationAbout": (_GHA, _KEN, _TZA)}


# A group's published total.

_FRANCE = PlaceSet(name="France", kind="place", node=PlaceNode(_FRA, ("Country",)))
_AFRICA_TOTAL = dataclasses.replace(_AFRICA, total="DACAfrica")
_G7_TOTAL = PlaceSet(
    name="G7",
    kind="group",
    node=None,
    members=(_DEU, _FRA),
    member_type="Country",
    total="GroupOfSeven",
)


def _continent_not_admitted(_key: str, graph_type: str) -> bool:
    return graph_type != "Continent"


@pytest.mark.parametrize(
    ("rows", "admits", "expected"),
    [
        pytest.param(
            [(_FRA, "DACAfrica"), (_FRA, _KEN)],
            _continent_not_admitted,
            ("DACAfrica",),
            id="the-dataset-publishes-the-total",
        ),
        pytest.param(
            [(_FRA, _KEN)],
            _continent_not_admitted,
            (_GHA, _KEN, _TZA),
            id="the-dataset-publishes-no-total",
        ),
        pytest.param(
            [(_FRA, "africa"), (_FRA, "DACAfrica")],
            _admits_every_type,
            ("africa",),
            id="the-node-is-tried-before-the-total",
        ),
    ],
)
def test_a_group_binds_its_total_only_where_the_dataset_publishes_it(
    rows, admits, expected
) -> None:
    """A group whose node no flow role admits reads its total when the Spec's own read holds
    data there, and its members otherwise."""
    assignment = PlaceAssignment(sets={"origin": (_FRANCE,), "destination": (_AFRICA_TOTAL,)})

    settled = _settle(assignment, _flow_holds(*rows), admits=admits)

    assert settled == {"origin": (_FRA,), "destination": expected}


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [("GroupOfSeven", "DACAfrica"), (_FRA, _KEN)],
            {"origin": ("GroupOfSeven",), "destination": ("DACAfrica",)},
            id="both-totals-together",
        ),
        pytest.param(
            [("GroupOfSeven", _KEN)],
            {"origin": ("GroupOfSeven",), "destination": (_GHA, _KEN, _TZA)},
            id="a-donor-total-to-recipient-members",
        ),
    ],
)
def test_two_groups_read_their_totals_together(rows, expected) -> None:
    assignment = PlaceAssignment(sets={"origin": (_G7_TOTAL,), "destination": (_AFRICA_TOTAL,)})

    assert _settle(assignment, _flow_holds(*rows), admits=_continent_not_admitted) == expected


def test_a_group_asked_for_its_members_reads_no_total() -> None:
    def unread(_places: PlaceLists) -> bool:
        raise AssertionError("no read decides a set asked for its members")

    assignment = PlaceAssignment(
        sets={"origin": (_FRANCE,), "destination": (_AFRICA_TOTAL,)},
        members_asked=frozenset({place_key(_AFRICA_TOTAL)}),
    )

    assert _settle(assignment, unread, admits=_continent_not_admitted) == {
        "origin": (_FRA,),
        "destination": (_GHA, _KEN, _TZA),
    }


def test_a_subject_reads_no_total() -> None:
    """A total is a party of a flow, so a subject role never binds it."""
    assignment = PlaceAssignment(sets={"observationAbout": (_AFRICA_TOTAL,)})

    settled = _settle(assignment, _subject_holds("DACAfrica", _KEN), admits=_continent_not_admitted)

    assert settled == {"observationAbout": (_GHA, _KEN, _TZA)}


# Sets with one reading.


@pytest.mark.parametrize(
    ("place_set", "members_asked", "expected"),
    [
        pytest.param(_KENYA, False, (_KEN,), id="a-place-binds-itself"),
        pytest.param(_KENYA, True, (_KEN,), id="a-place-asked-for-its-members-binds-itself"),
        pytest.param(_AFRICAN_UNION, False, (_GHA, _KEN), id="a-set-with-no-node"),
        pytest.param(_AFRICA, True, (_GHA, _KEN, _TZA), id="a-set-asked-for-its-members"),
        pytest.param(
            PlaceSet(
                name="Nowhere", kind="region", node=PlaceNode("nowhere", ("Continent",)), members=()
            ),
            False,
            ("nowhere",),
            id="a-set-with-no-member",
        ),
    ],
)
def test_a_set_with_one_reading_settles_without_a_read(place_set, members_asked, expected) -> None:
    def unread(_places: PlaceLists) -> bool:
        raise AssertionError("no read decides this set")

    assignment = PlaceAssignment(
        sets={"observationAbout": (place_set,)},
        members_asked=frozenset({place_key(place_set)}) if members_asked else frozenset(),
    )

    assert _settle(assignment, unread) == {"observationAbout": expected}


# A failed read.


def test_a_failed_node_read_fails_the_settling_and_reads_nothing_else() -> None:
    """The node read raising is the Spec's read failing. No members are read in its place,
    and no reading is chosen."""
    read: list[PlaceLists] = []

    def failing(places: PlaceLists) -> bool:
        read.append(places)
        raise GraphInfraError("the graph did not answer")

    assignment = PlaceAssignment(sets={"observationAbout": (_AFRICA,)})

    with pytest.raises(GraphInfraError):
        _settle(assignment, failing)
    assert read == [{"observationAbout": ("africa",)}]


# The bound.


@pytest.mark.parametrize(
    ("held", "bound", "expected"),
    [
        pytest.param(["africa"], 2, ("africa",), id="oversized-set-with-data-at-its-node"),
        pytest.param([_KEN], 3, (_GHA, _KEN, _TZA), id="members-at-the-bound"),
        pytest.param([_KEN], 2, 3, id="members-over-the-bound"),
    ],
)
def test_the_bound_counts_the_reading_chosen(held, bound, expected) -> None:
    """Africa has three members. Under a bound of two it binds a node that holds the
    series. Where the node holds none, its three members are over the bound and are
    refused whole."""
    assignment = PlaceAssignment(sets={"observationAbout": (_AFRICA,)})

    if isinstance(expected, int):
        with pytest.raises(PlaceSetTooLargeError) as refusal:
            _settle(assignment, _subject_holds(*held), bound=bound)
        assert (refusal.value.count, refusal.value.bound) == (expected, bound)
    else:
        assert _settle(assignment, _subject_holds(*held), bound=bound) == {
            "observationAbout": expected
        }


def test_the_bound_sums_the_places_of_every_role() -> None:
    """Two origins and three destinations are five places. Neither role exceeds a bound of
    four alone, and their sum does."""
    assignment = PlaceAssignment(sets={"origin": (_EU,), "destination": (_AFRICA,)})

    assert sum(len(dcids) for dcids in _settle(assignment, _flow_holds(), bound=5).values()) == 5
    with pytest.raises(PlaceSetTooLargeError) as refusal:
        _settle(assignment, _flow_holds(), bound=4)
    assert refusal.value.count == 5


def _places(*dcids: str) -> tuple[PlaceSet, ...]:
    return tuple(
        PlaceSet(name=dcid, kind="place", node=PlaceNode(dcid, ("Country",))) for dcid in dcids
    )


_EMPTY_REGION = PlaceSet(
    name="Empty", kind="region", node=PlaceNode("empty", ("Continent",)), members=()
)


@pytest.mark.parametrize(
    "sets",
    [
        pytest.param({"observationAbout": _places(_KEN, _GHA, _TZA, _DEU)}, id="four-subjects"),
        pytest.param(
            {"observationAbout": (_AFRICA, *_places(_GHA, _DEU))},
            id="a-set-s-member-named-beside-it-counts-once",
        ),
        pytest.param(
            {"destination": _places(_KEN, _TZA), "origin": _places(_GHA, _DEU)},
            id="two-roles-of-two",
        ),
        pytest.param(
            {"destination": _places(_KEN, _TZA), "origin": _places(_KEN, _TZA)},
            id="self-flow-of-two",
        ),
        pytest.param(
            {"destination": (_EMPTY_REGION,), "origin": _places(_KEN, _TZA, _GHA)},
            id="memberless-region-beside-three-origins",
        ),
    ],
)
def test_places_over_the_bound_refuse_whole(sets) -> None:
    """The bound counts distinct dcids per role, summed over the roles. Four places fit a
    bound of four and refuse under a bound of three. Nothing is truncated."""
    assignment = PlaceAssignment(sets=sets)

    settled = _settle(assignment, lambda _places: False, bound=4)
    assert sum(len(dcids) for dcids in settled.values()) == 4

    with pytest.raises(PlaceSetTooLargeError) as refusal:
        _settle(assignment, lambda _places: False, bound=3)
    assert (refusal.value.count, refusal.value.bound) == (4, 3)


# Which sets a request asks the members of.

_PROVIDER_RECIPIENT = ("financingProvider", "financingRecipient")


def _shape(*roles: str) -> ShapeDraft:
    return ShapeDraft(
        shape_id="settle_shape",
        label="Settle shape",
        pop_type_dcid="SettleFixture",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={"Amount_SettleFixture": {}},
        declared_roles=roles or None,
    )


def _state(
    sets: Sequence[PlaceSet],
    *,
    axes: Mapping[str, str] | None = None,
    operations: Sequence[Operation] = (),
    pins: Mapping[str, str] | None = None,
    scope_entries: Sequence[Entry] = (),
) -> ResolveState:
    """A resolve state naming `sets`, each directed to the flow axis `axes` gives it. The
    caller pinned each text in `pins` to its set's node, which the graph labels as
    `pins` gives."""
    roles = {
        name: [DoorRole(axis=cast(RoleAxis, axis), span=name, stated=True)]
        for name, axis in (axes or {}).items()
    }
    return cast(
        ResolveState,
        SimpleNamespace(
            entities=[place_set.name for place_set in sets],
            place_sets={place_set.name: place_set for place_set in sets},
            party_sets={},
            whole_sets={},
            whole_named={},
            whole_listed={},
            whole_listed_parties={},
            entity_roles=roles,
            operations=tuple(operations),
            open_axes=frozenset(),
            role_bearing_outranks=False,
            role_query="",
            words_of=lambda name: name,
            scope_selection=ScopeState(entries=tuple(scope_entries)),
            shape_draft=None,
            elected_place_roles=None,
            rcl=SimpleNamespace(
                resolutions={
                    place_set.name: PinnedResolved(
                        entity=Entity(
                            dcid=cast(PlaceNode, place_set.node).dcid,
                            name=pins[place_set.name],
                            kind="place",
                            graph_types=cast(PlaceNode, place_set.node).graph_types,
                        )
                    )
                    for place_set in sets
                    if place_set.name in (pins or {})
                }
            ),
        ),
    )


def _rank(over: str) -> Operation:
    return Operation.model_validate({"verb": "rank", "phrase": "top", "over": over})


_TOTAL = Operation(verb="aggregate", phrase="total", over="place")


@pytest.mark.parametrize(
    ("operations", "asked"),
    [
        pytest.param([], False, id="no-operation"),
        pytest.param([_TOTAL], False, id="aggregate-over-place"),
        pytest.param([_rank("year")], False, id="rank-over-year"),
        pytest.param([_rank("category")], False, id="rank-over-category"),
        pytest.param([_rank("place")], True, id="rank-over-place"),
        pytest.param([_rank("origin")], True, id="rank-over-origin"),
        pytest.param([_rank("destination")], True, id="rank-over-destination"),
        pytest.param([_rank("place"), _TOTAL], True, id="rank-and-aggregate-over-place"),
    ],
)
def test_a_rank_over_a_place_axis_asks_a_subjects_members(operations, asked) -> None:
    """A subject-only shape names its subject on every place axis, so a rank over any of
    them asks for the members of a set it binds. An aggregate asks for none. The settle
    rule decides, and a node holding the figure binds."""
    assignment = bind_place_roles(_state([_AFRICA], operations=operations), _shape())

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.members_asked == (frozenset({place_key(_AFRICA)}) if asked else frozenset())
    assert _settle(assignment, _subject_holds("africa")) == {
        "observationAbout": (_GHA, _KEN, _TZA) if asked else ("africa",)
    }


@pytest.mark.parametrize(
    ("over", "asked"),
    [
        pytest.param("destination", {place_key(_AFRICA)}, id="the-axis-one-set-fills"),
        pytest.param("origin", {place_key(_EU)}, id="the-axis-the-other-set-fills"),
        pytest.param("place", set(), id="place-with-two-sets"),
        pytest.param("category", set(), id="category"),
    ],
)
def test_a_rank_over_a_flow_axis_asks_the_members_of_the_set_on_it(over, asked) -> None:
    state = _state(
        [_EU, _AFRICA],
        axes={"European Union": "origin", "Africa": "destination"},
        operations=[_rank(over)],
    )

    assignment = bind_place_roles(state, _shape(*_PROVIDER_RECIPIENT))

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.members_asked == asked


# Africa under a second text of the request.
_AFRIQUE = dataclasses.replace(_AFRICA, name="Afrique")


@pytest.mark.parametrize(
    "destinations", [[_AFRICA], [_AFRICA, _AFRIQUE]], ids=["named-once", "named-twice"]
)
def test_a_rank_over_place_asks_the_members_of_a_parts_only_set(destinations) -> None:
    """France beside Africa on a flow shape, ranked over place: Africa is the only set of
    the part that expands, so the rank asks for its members. Africa named by two texts is
    still the only set."""
    france = PlaceSet(name="France", kind="place", node=PlaceNode(_FRA, ("Country",)))
    state = _state(
        [france, *destinations],
        axes={"France": "origin"} | {named.name: "destination" for named in destinations},
        operations=[_rank("place")],
    )

    assignment = bind_place_roles(state, _shape(*_PROVIDER_RECIPIENT))

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.sets["destination"] == (_AFRICA,)
    assert assignment.members_asked == {place_key(_AFRICA)}


def test_a_set_named_by_two_texts_on_two_roles_takes_one_reading() -> None:
    """Africa as the origin under one text and the destination under another is one set
    on both roles. The series holds rows from the node to a member and none from the node
    to itself, so the set binds its members on both roles."""
    state = _state([_AFRICA, _AFRIQUE], axes={"Africa": "origin", "Afrique": "destination"})

    assignment = bind_place_roles(state, _shape(*_PROVIDER_RECIPIENT))

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.distinct_sets == (_AFRICA,)
    members = (_GHA, _KEN, _TZA)
    assert _settle(assignment, _flow_holds(("africa", _KEN))) == {
        "origin": members,
        "destination": members,
    }


@pytest.mark.parametrize("members_first", [False, True], ids=["asked-second", "asked-first"])
@pytest.mark.parametrize("roles", [(), _PROVIDER_RECIPIENT], ids=["subject", "flow"])
def test_a_set_takes_the_members_reading_any_of_its_texts_asks_for(members_first, roles) -> None:
    """Africa named by one text for its node and by another for its members, in either
    order, is one set under the first text's name that reads its members. The series holds
    data at the node, and the set binds its members all the same."""
    texts = [_AFRICA, dataclasses.replace(_AFRIQUE, reading="members")]
    if members_first:
        texts.reverse()
    state = _state(
        texts, axes=dict.fromkeys(("Africa", "Afrique"), "destination") if roles else None
    )

    assignment = bind_place_roles(state, _shape(*roles))

    assert isinstance(assignment, PlaceAssignment)
    ((key, (placed,)),) = assignment.sets.items()
    assert (placed.name, placed.reading) == (texts[0].name, "members")
    assert assignment.members_asked == {place_key(_AFRICA)}
    assert _settle(assignment, lambda _places: True) == {key: (_GHA, _KEN, _TZA)}


@pytest.mark.parametrize("pin_first", [True, False], ids=["pin-first", "name-first"])
def test_a_set_expands_when_any_of_its_texts_does(pin_first) -> None:
    """The European Union's node pinned as one place under a text of the caller's, beside
    the union's name. The part's one set is the group, under the union's name. The pin
    alone is one place under its own identity, which a refusal quotes in the request's
    words (`ResolveState.words_of`)."""
    pin = PlaceSet(name="the union", kind="place", node=_EU.node)
    texts = [pin, _EU] if pin_first else [_EU, pin]
    pins = {pin.name: "European Union (graph)"}

    (merged,) = part_sets(_state(texts, pins=pins)).values()

    assert merged == _EU
    assert part_sets(_state([pin], pins=pins)) == {place_key(pin): pin}


@pytest.mark.parametrize("other_text", [None, "Africa"], ids=["alone", "beside-a-text-equal-to-it"])
def test_a_group_is_asked_in_the_request_s_words_unless_its_label_is_a_text(other_text) -> None:
    """Africa named "Afrique" is asked as "Afrique" where an answer labels it "Africa". When
    the request posts "Africa" itself for another set, "Africa" stays the request's own
    text and is not read as "Afrique"."""
    afrique = dataclasses.replace(_AFRICA, name="Afrique", label="Africa")
    other = PlaceSet(
        name="Africa",
        kind="region",
        node=PlaceNode("SubSaharanAfrica", ("UNGeoRegion",)),
        members=(_GHA, _KEN),
        member_type="Country",
    )

    words = group_request_names(_state([afrique, other] if other_text else [afrique]))

    assert {label: words for label, (words, _reading) in words.items()} == (
        {} if other_text else {"Africa": "Afrique"}
    )


def test_group_labels_keep_each_sets_own_label_before_its_total_s() -> None:
    """The labels run in the order the question record bounds them (`MAX_ASKED_NAMES`):
    each set's own label, then its total's, set by set."""
    sets = [
        dataclasses.replace(
            _AFRICA,
            name=f"set {i}",
            label=f"label {i}",
            node=PlaceNode(f"node{i}", ("Continent",)),
            total=f"DACTotal{i}",
        )
        for i in range(MAX_ASKED_NAMES)
    ]

    names = group_request_names(_state(sets))

    assert list(names) == [
        label
        for i in range(MAX_ASKED_NAMES)
        for label in (f"label {i}", total_label(f"DACTotal{i}"))
    ]
    first, second = list(names.values())[:2]
    assert first[1] == AskedReading(reading="node", ref="node0", total="DACTotal0")
    assert second[1] == AskedReading(reading="total", ref="node0", total="DACTotal0")


def _sub_saharan_africa() -> PlaceSet:
    """Sub-Saharan Africa as place resolution gives it: the graph region's members, with the
    OECD's reading of the region (`phase_intake.oecd_reading`)."""
    policy = shared_membership_policy()
    members = policy.members("SubSaharanAfrica").members
    assert isinstance(members, tuple)
    region = PlaceSet(
        name="Sub-Saharan Africa",
        kind="region",
        node=PlaceNode("SubSaharanAfrica", ("UNGeoRegion",)),
        members=members,
        member_type="Country",
    )
    return dataclasses.replace(region, oecd=oecd_reading(region, membership=policy))


def test_each_group_label_states_the_reading_it_names() -> None:
    """Each label of a named set states the reading it names against the set's own ref,
    whatever the answer binds. Africa's total label names the DAC's regional total of the
    graph node, the DAC's registry label names the group and "DAC countries" its published
    total, and sub-Saharan Africa's OECD label names the DAC group the region reads as, though
    the group's total carries it too. A label naming a whole population names several parties
    and states no reading."""
    dac = PlaceSet(
        name="DAC",
        kind="group",
        node=None,
        label="OECD Development Assistance Committee",
        members=(_DEU, _FRA),
        member_type="Country",
        total="DACCountriesTotal",
        group_id="groups/OECD.DAC",
    )
    sub_saharan = _sub_saharan_africa()
    oecd = sub_saharan.oecd
    assert oecd is not None and oecd.label is not None and oecd.total is not None
    state = _state([dataclasses.replace(_AFRICA, total="DACAfrica"), dac, sub_saharan])
    state.whole_named = {"all donors": ("DACOfficialDonors",)}

    names = group_request_names(state)

    readings = {label: reading for label, (_words, reading) in names.items()}
    # The registry labels the OECD's group and its total alike, and the label names the group.
    assert oecd.label == total_label(oecd.total)
    assert readings == {
        total_label("DACAfrica"): AskedReading(reading="total", ref="africa", total="DACAfrica"),
        "OECD Development Assistance Committee": AskedReading(
            reading="node",
            ref="groups/OECD.DAC",
            total="DACCountriesTotal",
            group_id="groups/OECD.DAC",
        ),
        "DAC countries": AskedReading(
            reading="total",
            ref="groups/OECD.DAC",
            total="DACCountriesTotal",
            group_id="groups/OECD.DAC",
        ),
        oecd.label: AskedReading(
            reading="oecd", ref="SubSaharanAfrica", total=oecd.total, group_id=oecd.group_id
        ),
        named_whole_label(("DACOfficialDonors",)): None,
    }
    assert names["DAC countries"][0] == "DAC"


def test_a_set_named_for_its_members_is_asked_for_them() -> None:
    members_of_africa = PlaceSet(
        name="Africa",
        kind="region",
        node=_AFRICA.node,
        members=_AFRICA.members,
        member_type="Country",
        reading="members",
    )

    assignment = bind_place_roles(_state([members_of_africa]), _shape())

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.members_asked == {place_key(_AFRICA)}


# A recipient region read as one sum binds its residual buckets beside its members.

_CRS = "provenance/OECDCreditorReportingSystem"
_AFRICA_DAC = dataclasses.replace(_AFRICA, total="DACAfrica")
_AFRICA_RESIDUALS = (
    "DACAfricaUnallocated",
    "DACEasternAfricaUnallocated",
    "DACMiddleAfricaUnallocated",
    "DACNorthOfSaharaUnallocated",
    "DACSouthOfSaharaUnallocated",
    "DACSouthernAfricaUnallocated",
    "DACWesternAfricaUnallocated",
)
_MEMBERS_ONLY = "region:members_only"
_WITH_RESIDUALS = "region:members_and_residuals"


def _region_entry(option_id: str, provenance: str) -> Entry:
    return Entry(
        axis="region",
        option_id=option_id,
        provenance=provenance,
        origin=ChoiceOrigin(choice_id="earlier:region"),
    )


@pytest.mark.parametrize(
    ("africa", "operations", "entries", "residuals", "record"),
    [
        pytest.param(_AFRICA_DAC, [], [], True, (_WITH_RESIDUALS, "default"), id="no-operation"),
        pytest.param(
            _AFRICA_DAC,
            [Operation(verb="aggregate", phrase="total", over="destination")],
            [],
            True,
            (_WITH_RESIDUALS, "default"),
            id="aggregate-over-the-recipients",
        ),
        pytest.param(
            _AFRICA_DAC,
            [_rank("destination")],
            [],
            False,
            (_MEMBERS_ONLY, "default"),
            id="ranking-the-recipients",
        ),
        pytest.param(
            _AFRICA_DAC,
            [_rank("origin")],
            [],
            True,
            (_WITH_RESIDUALS, "default"),
            id="ranking-the-donors",
        ),
        pytest.param(
            dataclasses.replace(_AFRICA_DAC, reading="members"),
            [],
            [],
            False,
            (_MEMBERS_ONLY, "explicit"),
            id="named-for-its-members",
        ),
        pytest.param(
            _AFRICA_DAC,
            [],
            [_region_entry(_MEMBERS_ONLY, "carried")],
            False,
            (_MEMBERS_ONLY, "carried"),
            id="carried-members-only",
        ),
        pytest.param(
            _AFRICA_DAC,
            [_rank("destination")],
            [_region_entry(_WITH_RESIDUALS, "carried")],
            False,
            (_MEMBERS_ONLY, "default"),
            id="carried-residuals-on-a-ranking",
        ),
    ],
)
def test_a_summed_recipient_region_binds_its_residuals_beside_its_members(
    africa, operations, entries, residuals, record
) -> None:
    """Africa to France on a CRS shape. Where the part sums the recipients, Africa binds
    its seven residual buckets beside its members when its total holds no data, and its
    total when it does. A ranking over the recipients, a set named for its members and a
    members-only entry bind the members alone. The part records the region option it took
    and what settled it; a set named for its members is an explicit entry."""
    state = _state(
        [_FRANCE, africa],
        axes={"France": "origin", "Africa": "destination"},
        operations=operations,
        scope_entries=entries,
    )
    shape = dataclasses.replace(_shape(*_PROVIDER_RECIPIENT), datasets=(_CRS,))

    assignment = bind_place_roles(state, shape)

    assert isinstance(assignment, PlaceAssignment)
    members = (_GHA, _KEN, _TZA)
    expected = tuple(sorted((*members, *_AFRICA_RESIDUALS))) if residuals else members
    assert _settle(assignment, _flow_holds((_FRA, _KEN)))["destination"] == expected
    asked = place_key(africa) in assignment.members_asked
    assert _settle(assignment, _flow_holds((_FRA, "DACAfrica")))["destination"] == (
        members if asked else ("DACAfrica",)
    )
    written = state.scope_selection.records["region"]
    assert (written.active, written.provenance) == record
    if record[1] == "explicit":
        assert written.entry is not None
        assert (written.entry.option_id, written.entry.origin.kind) == (_MEMBERS_ONLY, "text")


def test_a_region_whose_dataset_publishes_no_residual_binds_its_members() -> None:
    """A shape answering from a dataset that publishes none of Africa's residuals on the
    recipient axis binds the members alone, as one with no dataset does."""
    state = _state([_FRANCE, _AFRICA_DAC], axes={"France": "origin", "Africa": "destination"})
    shape = dataclasses.replace(_shape(*_PROVIDER_RECIPIENT), datasets=("provenance/OECDDAC1",))

    assignment = bind_place_roles(state, shape)

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.residuals == {}
    assert _settle(assignment, lambda _places: False)["destination"] == (_GHA, _KEN, _TZA)


# A graph region the OECD counts with other members reads as the OECD's region where a DAC
# dataset sums it.

_SDN = "country/SDN"
_SSA = PlaceSet(
    name="sub-Saharan Africa",
    kind="region",
    node=PlaceNode("SubSaharanAfrica", ("UNGeoRegion",)),
    members=(_GHA, _KEN, _TZA),
    member_type="Country",
    label="Sub-Saharan Africa",
)
_SSA_AS_OECD = dataclasses.replace(
    _SSA,
    members=(_GHA, _KEN, _SDN, _TZA),
    total="DACSouthOfSahara",
    group_id="groups/OECD.DAC.Region.SouthOfSahara",
    oecd_read=True,
)
_SSA_RESIDUALS = (
    "DACEasternAfricaUnallocated",
    "DACMiddleAfricaUnallocated",
    "DACSouthOfSaharaUnallocated",
    "DACSouthernAfricaUnallocated",
    "DACWesternAfricaUnallocated",
)


@pytest.mark.parametrize(
    ("datasets", "operations", "expected", "record"),
    [
        pytest.param(
            (_CRS,),
            [],
            tuple(sorted((_GHA, _KEN, _SDN, _TZA, *_SSA_RESIDUALS))),
            _WITH_RESIDUALS,
            id="summed-on-the-crs",
        ),
        pytest.param(
            (_CRS,), [_rank("destination")], (_GHA, _KEN, _TZA), _MEMBERS_ONLY, id="ranked"
        ),
        pytest.param(
            ("provenance/SettleFixture",), [], (_GHA, _KEN, _TZA), None, id="no-dac-dataset"
        ),
    ],
)
def test_a_graph_region_the_oecd_counts_otherwise_reads_as_the_oecds_on_dac_data(
    datasets, operations, expected, record
) -> None:
    """Sub-saharan Africa to France. Summed on the CRS, which publishes the South of Sahara
    total, it binds the OECD's members, Sudan among them, and the region's residuals, and
    the answer names the region by its registry group. A ranking over the recipients and a
    dataset publishing no DAC total keep the graph region's members and name its node."""
    region = dataclasses.replace(_SSA, oecd=_SSA_AS_OECD)
    state = _state(
        [_FRANCE, region],
        axes={"France": "origin", "sub-Saharan Africa": "destination"},
        operations=operations,
    )
    shape = dataclasses.replace(_shape(*_PROVIDER_RECIPIENT), datasets=datasets)

    assignment = bind_place_roles(state, shape)

    assert isinstance(assignment, PlaceAssignment)
    places = _settle(assignment, _flow_holds((_FRA, _KEN)))
    assert places["destination"] == expected
    written = state.scope_selection.records.get("region")
    assert (None if written is None else written.active) == record
    roles = settled_roles(shape, assignment, places)
    (group,) = request_named_groups(state, roles)
    if record == _WITH_RESIDUALS:
        assert (group.dcid, group.group_id, group.total) == (
            None,
            "groups/OECD.DAC.Region.SouthOfSahara",
            "DACSouthOfSahara",
        )
        assert group.member_dcids == {_GHA, _KEN, _SDN, _TZA}
    else:
        assert (group.dcid, group.group_id) == ("SubSaharanAfrica", None)
        assert group.member_dcids == {_GHA, _KEN, _TZA}


def test_a_subject_reads_a_graph_region_as_the_graph_does() -> None:
    """ "Population of sub-Saharan Africa" reads the graph region's node or members, whatever
    the OECD counts."""
    region = dataclasses.replace(_SSA, oecd=_SSA_AS_OECD)
    shape = dataclasses.replace(_shape(), datasets=(_CRS,))

    assignment = bind_place_roles(_state([region]), shape)

    assert isinstance(assignment, PlaceAssignment)
    assert _settle(assignment, _subject_holds("SubSaharanAfrica")) == {
        "observationAbout": ("SubSaharanAfrica",)
    }


def test_a_region_split_by_end_reads_as_the_oecds_on_the_recipient_end_alone() -> None:
    """Aid from sub-Saharan African countries to sub-Saharan Africa, summed on the CRS. The
    recipient end reads the OECD's region and binds its members, Sudan among them, and its
    residuals. The provider end binds the graph region's members, and the text's ref and
    the provider's group name the graph region, after the recipient's registry group."""
    name = "sub-Saharan Africa"
    region = dataclasses.replace(_SSA, oecd=_SSA_AS_OECD, reading="members")
    state = _state([region])
    state.entity_roles = {
        name: [
            DoorRole(axis="origin", span=name, members=True),
            DoorRole(axis="destination", span=name),
        ]
    }
    shape = dataclasses.replace(_shape(*_PROVIDER_RECIPIENT), datasets=(_CRS,))

    assignment = bind_place_roles(state, shape)

    assert isinstance(assignment, PlaceAssignment)
    places = _settle(assignment, _flow_holds((_KEN, _SDN)))
    graph_members = (_GHA, _KEN, _TZA)
    assert places == {
        "origin": graph_members,
        "destination": tuple(sorted((_GHA, _KEN, _SDN, _TZA, *_SSA_RESIDUALS))),
    }
    roles = settled_roles(shape, assignment, places)
    assert [
        (group.dcid, group.group_id, group.member_dcids)
        for group in request_named_groups(state, roles)
    ] == [
        (None, "groups/OECD.DAC.Region.SouthOfSahara", {_GHA, _KEN, _SDN, _TZA}),
        ("SubSaharanAfrica", None, set(graph_members)),
    ]
    state.places_bound = True
    state.place = SimpleNamespace(roles=roles)
    assert bound_entity_refs(state) == {name: ("SubSaharanAfrica", _GHA, _KEN, _SDN, _TZA)}


@pytest.mark.parametrize(
    ("recipients", "expected"),
    [
        pytest.param((_DEU,), ("africa",), id="no-member-on-the-other-end"),
        pytest.param((_DEU, _KEN), ("africa", _KEN), id="a-member-on-the-other-end"),
    ],
)
def test_a_text_bound_whole_on_one_end_keeps_that_ref(
    recipients: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    """Aid within Africa, bound to the continent's node as provider and to `recipients` as
    recipient. The text keeps the node its provider end binds, and the members its
    recipient end holds."""
    state = _state([_AFRICA])
    state.entity_roles = {
        "Africa": [
            DoorRole(axis="origin", span="Africa", stated=True),
            DoorRole(axis="destination", span="Africa", stated=True),
        ]
    }
    state.places_bound = True
    state.place = SimpleNamespace(
        roles=SimpleNamespace(
            roles=[("africa", "origin"), *((dcid, "destination") for dcid in recipients)],
            readings={},
        )
    )
    assert bound_entity_refs(state) == {"Africa": expected}


# Settling over a Spec's own read.

_SERIES = "Amount_SettleSeries"
_NODE_YEAR, _COUNTRY_YEAR = "2005", "2018"


def _facet(year: str) -> dict:
    return {
        "earliestDate": year,
        "latestDate": year,
        "obsCount": 1,
        "provenanceId": "dc/base/SettleFixture",
        "dates": [year],
        "values": [1.0],
    }


class _CountingGraph(FakeGraph):
    """Counts the facet reads and the places each names."""

    def __init__(self, obs: dict) -> None:
        super().__init__(
            nodes={
                _SERIES: {
                    "label": "Settle series",
                    "type": "StatisticalVariable",
                    "arcs": {
                        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                        "name": {"nodes": [{"value": "Settle series"}]},
                        "populationType": {"nodes": [{"dcid": "SettleFixture"}]},
                        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
                        "statType": {"nodes": [{"dcid": "measuredValue"}]},
                    },
                }
            },
            obs=obs,
            detect={},
            resolve={},
        )
        self.facet_reads: list[list[str]] = []

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs: Any):
        self.facet_reads.append(list(entities))
        return super().observation_facets_batch(stat_vars, entities, needs_dates, **kwargs)


def _settled_read(
    graph: _CountingGraph, *, year: str | None, sets: Sequence[PlaceSet] = (_AFRICA,)
) -> tuple[PlaceContext, object]:
    """Settle `sets` as the subject of the series over its own `standard_resolve`."""
    (shape,) = derive_shapes(confirmed_svs=[_SERIES], graph=graph)
    date_request = (
        None
        if year is None
        else DateRequest(window=TimeWindow(start_year=int(year), end_year=int(year)), latest=False)
    )
    unsettled = UnsettledPlace(
        shape,
        PlaceAssignment(sets={"observationAbout": tuple(sets)}),
        get_index(),
        admitted=frozenset({("observationAbout", "Continent"), ("observationAbout", "Country")}),
    )

    def read(place: PlaceContext, facet_batch: FacetBatch | None) -> object:
        return standard_resolve(
            shape=shape,
            bindings=[],
            entities=place.roles.resolved_entities,
            graph=graph,
            date_request=date_request,
            place_dcids=place.probe_places,
            facet_batch=facet_batch,
        )

    return unsettled.settle(read)


_NODE_AND_COUNTRIES = {
    f"{_SERIES}|africa": [_facet(_NODE_YEAR)],
    f"{_SERIES}|{_KEN}": [_facet(_COUNTRY_YEAR)],
}


@pytest.mark.parametrize(
    ("obs", "year", "bound"),
    [
        pytest.param(_NODE_AND_COUNTRIES, None, ["africa"], id="no-window-reads-every-year"),
        pytest.param(_NODE_AND_COUNTRIES, _NODE_YEAR, ["africa"], id="a-year-the-node-holds"),
        pytest.param(
            _NODE_AND_COUNTRIES, _COUNTRY_YEAR, [_GHA, _KEN, _TZA], id="a-year-only-members-hold"
        ),
        pytest.param(_NODE_AND_COUNTRIES, "1990", [_GHA, _KEN, _TZA], id="a-year-no-place-holds"),
        pytest.param(
            {f"{_SERIES}|{_KEN}": [_facet(_COUNTRY_YEAR)]},
            None,
            [_GHA, _KEN, _TZA],
            id="no-observation-at-the-node",
        ),
    ],
)
def test_a_spec_settles_on_its_own_read_in_one_facet_read(obs, year, bound) -> None:
    """The node binds when the Spec's own resolve holds data there in the years asked for,
    every year when none is asked. The node and the members are read together, so the
    resolve at the members adds no request."""
    graph = _CountingGraph(obs)

    place, result = _settled_read(graph, year=year)

    assert place.roles.resolved_entities == {"observationAbout": bound}
    assert place.roles.where_dcids == bound
    assert place.probe_dcids == (None if len(bound) == 1 else tuple(bound))
    assert isinstance(result, Materialised)
    assert result.has_data is (year != "1990")
    assert graph.facet_reads == [["africa", _GHA, _KEN, _TZA]]


def test_a_spec_with_no_set_to_decide_is_read_once_at_its_places() -> None:
    graph = _CountingGraph({f"{_SERIES}|{_KEN}": [_facet(_COUNTRY_YEAR)]})

    place, _result = _settled_read(graph, year=None, sets=[_KENYA])

    assert place.roles.where_dcids == [_KEN]
    assert graph.facet_reads == [[_KEN]]


def test_members_over_the_bound_are_refused_after_one_read_of_the_node(search_settings) -> None:
    """Africa's three members are over a bound of two. Its node is read alone, and where
    the node holds no data the Spec is refused without a read of the members."""
    search_settings(max_child_places=2)
    graph = _CountingGraph({f"{_SERIES}|{_KEN}": [_facet(_COUNTRY_YEAR)]})

    with pytest.raises(PlaceSetTooLargeError) as refusal:
        _settled_read(graph, year=None)

    assert (refusal.value.count, refusal.value.bound) == (3, 2)
    assert graph.facet_reads == [["africa"]]


def test_a_failed_facet_read_fails_the_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one facet read failing is the Spec's read failing, as it fails a Spec that
    names a country."""
    graph = _CountingGraph(_NODE_AND_COUNTRIES)

    def failing(*_args: object, **_kwargs: object) -> None:
        raise GraphInfraError("the graph did not answer")

    monkeypatch.setattr(graph, "observation_facets_batch", failing)

    with pytest.raises(GraphInfraError):
        _settled_read(graph, year=None)


def test_the_context_before_the_read_holds_each_undecided_set_at_its_members(
    search_settings,
) -> None:
    """Before the read, a set the read decides stands at its members and no bound applies
    to it, since its node may bind. A shape with no such set is settled there, and the
    bound applies."""
    search_settings(max_child_places=2)
    shape = _shape()
    undecided = UnsettledPlace(
        shape,
        PlaceAssignment(sets={"observationAbout": (_AFRICA,)}),
        get_index(),
        admitted=frozenset({("observationAbout", "Continent"), ("observationAbout", "Country")}),
    )
    refused_node = UnsettledPlace(
        shape,
        PlaceAssignment(sets={"observationAbout": (_AFRICA,)}),
        get_index(),
        admitted=frozenset({("observationAbout", "Country")}),
    )

    assert not undecided.decided
    assert undecided.unread().roles.where_dcids == [_GHA, _KEN, _TZA]
    assert undecided.admission_questions == {
        ("observationAbout", "Continent"),
        ("observationAbout", "Country"),
    }
    assert refused_node.decided
    with pytest.raises(PlaceSetTooLargeError):
        refused_node.unread()


@pytest.mark.parametrize("row", REGION_READINGS, ids=[row.region for row in REGION_READINGS])
def test_place_resolution_gives_each_declared_region_the_oecds_reading(row) -> None:
    """A graph region a reading declares carries the OECD's members, total and registry group
    under its own node; Africa, whose total the graph place keys, carries none."""
    policy = shared_membership_policy()
    graph_members = policy.members(row.region).members
    assert isinstance(graph_members, tuple)
    place = PlaceSet(
        name=row.name,
        kind="region",
        node=PlaceNode(row.region, ("UNGeoRegion",)),
        members=graph_members,
        member_type="Country",
    )
    total = get_index().parties[row.total]
    assert total.totals is not None

    reading = oecd_reading(place, membership=policy)

    assert reading is not None
    assert (reading.node, reading.total, reading.group_id, reading.oecd_read) == (
        place.node,
        row.total,
        total.totals,
        True,
    )
    assert reading.members == policy.members(total.totals).members
    assert oecd_reading(dataclasses.replace(_AFRICA, total="DACAfrica"), membership=policy) is None


# A party read with its `parentEntity` descendants on the origin axis.

_GBR, _SWE = "country/GBR", "country/SWE"
_FCDO, _BII, _SIDA = (
    "ForeignCommonwealthAndDevelopmentOffice",
    "BritishInternationalInvestment",
    "Sida",
)
_PUBLISHERS = "dataset/Publishers"
_PUBLISHER_MEMBERS = (
    "provenance/PublisherFCDO",
    "provenance/PublisherBII",
    "provenance/PublisherSida",
)
_CRS = "provenance/OECDCreditorReportingSystem"
_UK = PlaceSet(name="the UK", kind="place", node=PlaceNode(_GBR, ("Country",)))
_SWEDEN = PlaceSet(name="Sweden", kind="place", node=PlaceNode(_SWE, ("Country",)))


def _party(dcid: str, types: list[str], *published: tuple[str, str], parent: str | None = None):
    return {
        "dcid": dcid,
        "kind": "party",
        "party_class": "official",
        "totals": None,
        "types": types,
        "published": [{"dataset": dataset, "axis": axis} for dataset, axis in published],
        **({"parent": parent} if parent else {}),
    }


def _closure_index():
    """The small code-index fixture with a dataset of three publisher provenances declaring
    `members_report_overlapping_accounts`, the UK on the CRS with the FCDO and BII under it
    in that dataset, and Sweden keyed in that dataset beside Sida under it."""
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["datasets"].append(
        {
            **payload["datasets"][0],
            "id": _PUBLISHERS,
            "label": "Publishers",
            "rank": 1,
            "opt_in": True,
            "members": sorted(_PUBLISHER_MEMBERS),
            "members_report_overlapping_accounts": True,
        }
    )
    statvar = payload["statvars"][0]
    payload["statvars"].append(
        {**statvar, "dcid": f"{statvar['dcid']}_Publishers", "datasets": [_PUBLISHERS]}
    )
    payload["party_types"] = [
        {"type": "Country", "kind": "party"},
        {"type": "Organization", "kind": "party"},
    ]
    payload["parties"] = [
        _party(_GBR, ["Country"], (_CRS, "origin")),
        _party(_FCDO, ["Organization"], (_PUBLISHERS, "origin"), parent=_GBR),
        _party(_BII, ["Organization"], (_PUBLISHERS, "origin"), parent=_GBR),
        _party(_SWE, ["Country"], (_CRS, "origin"), (_PUBLISHERS, "origin")),
        _party(_SIDA, ["Organization"], (_PUBLISHERS, "origin"), parent=_SWE),
        _party(_KEN, ["Country"], (_CRS, "destination"), (_PUBLISHERS, "destination")),
    ]
    return parse_index(payload)


def _closure_state(
    donor: PlaceSet, filers: Sequence[str], operations: Sequence[Operation] = ()
) -> ResolveState:
    """A part naming `donor` as the provider and Kenya as the recipient, whose coverage has
    each of `filers`, a provenance, file every series in every year."""
    state = _state(
        [donor, _KENYA],
        axes={donor.name: "origin", _KENYA.name: "destination"},
        operations=operations,
    )
    metadata = {provenance: FacetMetadata(provenance_id=provenance) for provenance in filers}

    def series_years(*, variables, admits, **_):
        kept = {
            variable: SimpleNamespace(facet_ids=facets)
            for variable in variables
            if (facets := tuple(facet for facet in metadata if admits(variable, facet)))
        }
        return SimpleNamespace(variables=kept) if kept else None

    index = SimpleNamespace(
        covers=lambda _variable: True, facet_metadata=metadata, series_years=series_years
    )
    cast(Any, state).coverage = SimpleNamespace(index=index)
    cast(Any, state).date_request = None
    return state


def _closure_shape(dataset: str) -> ShapeDraft:
    return dataclasses.replace(_shape(*_PROVIDER_RECIPIENT), datasets=(dataset,))


@pytest.fixture
def closure_index(monkeypatch: pytest.MonkeyPatch):
    index = _closure_index()
    monkeypatch.setattr(place_roles, "get_index", lambda: index)
    monkeypatch.setattr(place_assignment, "get_index", lambda: index)
    return index


def _closure_settle(assignment: PlaceAssignment, index) -> tuple[PlaceLists, int]:
    """The places `assignment` settles to, and how many reads the settling made."""
    reads: list[PlaceLists] = []

    def has_data(places: PlaceLists) -> bool:
        reads.append(places)
        return True

    places = settle_place_sets(
        assignment, admits=_admits_every_type, index=index, has_data=has_data, bound=None
    )
    return places, len(reads)


@pytest.mark.parametrize(
    ("donor", "filers", "operations", "origin", "asked"),
    [
        pytest.param(
            _UK,
            _PUBLISHER_MEMBERS[:2],
            (),
            (_BII, _FCDO),
            True,
            id="two-publishers-under-a-country-list-apart",
        ),
        pytest.param(
            _SWEDEN,
            _PUBLISHER_MEMBERS[2:],
            (),
            (_SIDA, _SWE),
            False,
            id="one-publisher-keying-the-country-and-its-agency-sums",
        ),
        pytest.param(
            _UK,
            _PUBLISHER_MEMBERS[:2],
            (Operation(verb="aggregate", phrase="total", over="origin"),),
            (_BII, _FCDO),
            False,
            id="a-stated-total-sums-two-publishers",
        ),
    ],
)
def test_a_party_on_the_origin_axis_reads_its_descendants_the_dataset_publishes(
    closure_index, donor, filers, operations, origin, asked
) -> None:
    """A country on the origin axis binds itself, where the dataset publishes it, and every
    party under it the dataset publishes there, as one reading with no read to choose it.
    Where two reporting organisations file those parties of a dataset whose members' accounts
    overlap, the answer lists them apart and names no group for them, unless the part states
    a total over them; one organisation's parties are named as the country's group."""
    state = _closure_state(donor, filers, operations)
    shape = _closure_shape(_PUBLISHERS)
    assignment = bind_place_roles(state, shape)

    assert isinstance(assignment, PlaceAssignment)
    (closure,) = assignment.sets["origin"]
    assert closure.party_closure
    assert (place_key(closure) in assignment.members_asked) is asked
    places, reads = _closure_settle(assignment, closure_index)
    assert (places, reads) == ({"destination": (_KEN,), "origin": origin}, 0)
    groups = request_named_groups(state, settled_roles(shape, assignment, places))
    assert [(group.dcid, group.member_dcids) for group in groups] == (
        [] if asked else [(donor.node.dcid, frozenset(origin))]
    )


def test_a_party_on_the_crs_reads_itself_alone(closure_index) -> None:
    """The CRS publishes no party under the UK, so the UK reads its own node alone."""
    assignment = bind_place_roles(_closure_state(_UK, _PUBLISHER_MEMBERS[:2]), _closure_shape(_CRS))

    assert isinstance(assignment, PlaceAssignment)
    assert assignment.sets["origin"] == (_UK,)
    assert assignment.members_asked == frozenset()
    assert _closure_settle(assignment, closure_index) == (
        {"destination": (_KEN,), "origin": (_GBR,)},
        0,
    )
