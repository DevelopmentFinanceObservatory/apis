"""The rules a place set (a continent, a subregion or a named group) keeps at every door, checked
against the small world in `_place_set_world`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pytest

from dfo_apis.search.models.request import (
    Operation,
    ParsedEntity,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    ResolveResponse,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.runtime.errors import EngineInputError, GraphInfraError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import acquire_shared, release_shared
from tests.apis.search.support import _place_set_world as world
from tests.apis.search.support._place_set_world import (
    AFRICA,
    AFRICA_ALIAS,
    AFRICAN_UNION,
    AID,
    ASIA,
    COUNTRY_YEAR,
    DEBT,
    DEU,
    EU,
    EXPANSION,
    FLOW_DATA,
    FRA,
    GHA,
    ITA,
    KEN,
    LABEL,
    NGA,
    NODE_TYPE,
    NODE_YEAR,
    PROVIDER,
    RECIPIENT,
    ROLE_RANGE,
    SHN,
    SUB_SAHARAN,
    SUB_SAHARAN_ALIAS,
    UN_SERIES,
    WDI,
    WHO,
    Doors,
    Unavailable,
    bound,
    check_first_answer,
    check_groups,
    check_minted,
    check_posted,
    check_reading,
    check_three_doors,
    departure_asks,
    destination,
    flow_reading,
    group,
    held_observations,
    members,
    members_reading,
    no_data_reason,
    no_data_terms,
    origin,
    pinned,
    places_with_data,
    subject_reading,
    the_readings,
    the_spec,
    the_specs,
    unavailable,
    warning_codes,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SUBJECT = "observationAbout"


@pytest.fixture
def doors(monkeypatch: pytest.MonkeyPatch) -> Doors:
    return Doors(monkeypatch)


def _named(*names: str) -> tuple[str, ...]:
    return tuple(LABEL[dcid] for dcid in names)


@pytest.mark.parametrize(
    ("ref", "held"), [(EU, EXPANSION[EU]), ("groups/AU", AFRICAN_UNION)], ids=["eu", "au"]
)
def test_the_worlds_groups_hold_the_registrys_members(ref: str, held: tuple[str, ...]) -> None:
    shared = acquire_shared()
    try:
        assert shared.groups.get(ref).places() == held
    finally:
        release_shared(shared)


_REQUESTS: dict[str, tuple[str, Sequence[str | ParsedEntity], int | None]] = {
    "one-country": (WDI, ["Kenya"], None),
    "one-country-in-a-year": (WDI, ["Kenya"], COUNTRY_YEAR),
    "countries-named-one-by-one": (WDI, _named(*EXPANSION[AFRICA]), None),
    "group-with-a-node": (WDI, ["European Union"], None),
    "group-with-a-node-in-a-year-its-node-lacks": (WHO, ["European Union"], COUNTRY_YEAR),
    "group-with-no-node": (WDI, ["African Union"], None),
    "group-and-one-of-its-members": (WDI, ["European Union", "France"], None),
    "flow-between-two-countries": (AID, [origin("France"), destination("Kenya")], None),
    "flow-to-countries-named-one-by-one": (
        AID,
        [origin("France"), *(destination(name) for name in _named(GHA, KEN, NGA))],
        None,
    ),
    "flow-to-one-country": (DEBT, ["Kenya"], None),
    "region-series-at-members": (WDI, ["Africa"], None),
    "subregion-series-at-members": (WDI, ["Sub-Saharan Africa"], None),
    "region-year-only-members-hold": (WHO, ["Africa"], COUNTRY_YEAR),
    "region-with-no-node-data": (WHO, ["Asia"], None),
    "region-and-one-of-its-members": (WDI, ["Africa", "Kenya"], None),
    "region-and-an-outside-country": (WDI, ["Africa", "France"], None),
    "region-series-at-node": (WHO, ["Africa"], None),
    "region-year-only-node-holds": (WHO, ["Africa"], NODE_YEAR),
    "region-node-and-a-country": (WHO, ["Africa", "Kenya"], None),
    "two-regions-settling-apart": (WHO, ["Africa", "Asia"], None),
    "group-series-at-node": (WHO, ["European Union"], None),
    "group-year-only-node-holds": (WHO, ["European Union"], NODE_YEAR),
    "flow-to-a-region": (DEBT, ["Africa"], None),
    "flow-from-a-country-to-a-region": (AID, [origin("France"), destination("Africa")], None),
    "flow-from-a-group-to-a-region": (
        AID,
        [origin("European Union"), destination("Africa")],
        None,
    ),
    "region-asked-for-its-members": (WHO, [members("Africa")], None),
    "group-asked-for-its-members": (WHO, [members("European Union")], None),
    "two-regions-asked-for-their-members": (WHO, [members("Africa"), members("Asia")], None),
}


@pytest.mark.parametrize("name", list(_REQUESTS))
def test_every_door_reads_a_spec_at_the_dcids_it_binds(doors: Doors, name: str) -> None:
    stat_var, entities, year = _REQUESTS[name]

    spec = the_spec(doors.first_answer(stat_var, *entities, year=year))

    check_three_doors(doors, stat_var, spec, year)


_TWO_READINGS = [
    pytest.param(order, names, id=f"{elected}-elected-{label}")
    for elected, order in (("node", (WHO, WDI)), ("members", (WDI, WHO)))
    for label, names in (
        ("region", [AFRICA]),
        ("region-and-one-of-its-members", [AFRICA, KEN]),
        ("group", [EU]),
        ("two-regions", [AFRICA, ASIA]),
    )
]


@pytest.mark.parametrize(("stat_vars", "named"), _TWO_READINGS)
def test_each_offered_reading_is_read_at_the_dcids_it_binds(
    doors: Doors, stat_vars: tuple[str, str], named: list[str]
) -> None:
    """Each offered reading settles its sets on a separate read, so one binds a set's node and the
    other its members.
    """
    specs = the_readings(doors.readings(stat_vars, *_named(*named)))

    assert set(specs) == set(stat_vars)
    for stat_var, spec in specs.items():
        sets = [node for node in named if node in EXPANSION]
        places = [dcid for dcid in named if dcid not in EXPANSION]
        assert bound(spec) == {
            _SUBJECT: sorted(
                {*places, *(d for node in sets for d in subject_reading(stat_var, node))}
            )
        }
        check_reading(doors, stat_var, spec)
    assert bound(specs[WHO]) != bound(specs[WDI])


_DIRECTED = [
    pytest.param(stat_var, node, place, set_first, id=f"{held}-{kind}-{order}")
    for held, stat_var in (("node", WHO), ("members", WDI))
    for kind, node, place in (("region", AFRICA, FRA), ("group", EU, KEN))
    for order, set_first in (("set-to-place", True), ("place-to-set", False))
]


@pytest.mark.parametrize(("stat_var", "node", "place", "set_first"), _DIRECTED)
def test_a_directed_place_beside_a_directed_set_binds_both_as_subjects(
    doors: Doors, stat_var: str, node: str, place: str, set_first: bool
) -> None:
    first, second = (node, place) if set_first else (place, node)

    spec = the_spec(doors.first_answer(stat_var, origin(LABEL[first]), destination(LABEL[second])))

    assert place in bound(spec)[_SUBJECT]
    assert bound(spec) == {_SUBJECT: sorted({place, *subject_reading(stat_var, node)})}
    check_three_doors(doors, stat_var, spec)


_POSTED = [
    pytest.param(WHO, AFRICA, None, id="region-node-held"),
    pytest.param(WDI, AFRICA, None, id="region-node-empty"),
    pytest.param(WHO, AFRICA, COUNTRY_YEAR, id="region-year-empty"),
    pytest.param(WDI, SUB_SAHARAN, None, id="subregion-node-empty"),
    pytest.param(WHO, EU, None, id="group-node-held"),
    pytest.param(WDI, KEN, None, id="country"),
]


@pytest.mark.parametrize(("stat_var", "dcid", "year"), _POSTED)
def test_a_resubmitted_identity_is_read_at_its_own_dcids(
    doors: Doors, stat_var: str, dcid: str, year: int | None
) -> None:
    identity = doors.identity(stat_var, {_SUBJECT: [dcid]}, year=year)

    if held_observations(stat_var, {_SUBJECT: [dcid]}, year):
        check_posted(doors, stat_var, identity, year=year)
    else:
        assert no_data_reason(doors.resubmit(identity)) == "no_observations"
        assert all(read.dcids <= {dcid} for read in doors.reads("resubmit"))


@pytest.mark.parametrize(
    ("stat_var", "dcid", "year"),
    [
        pytest.param(WHO, AFRICA, None, id="region-node-held"),
        pytest.param(WDI, AFRICA, None, id="region-node-empty"),
        pytest.param(WHO, AFRICA, COUNTRY_YEAR, id="region-year-empty"),
        pytest.param(WHO, EU, None, id="group-node-held"),
        pytest.param(WDI, KEN, None, id="country"),
    ],
)
def test_a_minted_identity_is_read_at_its_own_dcids(
    doors: Doors, stat_var: str, dcid: str, year: int | None
) -> None:
    identity = doors.identity(stat_var, {_SUBJECT: [dcid]}, year=year)

    manifest = check_minted(doors, stat_var, identity, year)

    assert ("empty_result" in warning_codes(manifest)) == (
        held_observations(stat_var, {_SUBJECT: [dcid]}, year) == 0
    )


def test_a_un_series_with_no_observation_and_no_refusal_is_an_empty_result(doors: Doors) -> None:
    identity = doors.identity(UN_SERIES, {_SUBJECT: [KEN]})

    manifest = check_minted(doors, UN_SERIES, identity)

    assert "empty_result" in warning_codes(manifest)


def test_un_refusal_is_a_retryable_upstream_failure_in_the_shared_mint(doors: Doors) -> None:
    from dfo_apis.datasets.wire.codes.materialise import UnSystemUnavailable

    identity = doors.identity(UN_SERIES, {_SUBJECT: [KEN]})
    doors.mint_graph.un_refused = frozenset({KEN})
    with pytest.raises(UnSystemUnavailable) as failure:
        doors.mint_core(identity)
    assert (failure.value.status, failure.value.code, failure.value.retryable) == (
        502,
        "upstream_error",
        True,
    )


def test_withheld_registry_data_refuses_in_the_shared_mint(doors: Doors) -> None:
    from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry

    identity = doors.identity(WDI, {_SUBJECT: [AFRICA]})
    doors.mint_graph.withheld = ("dc/base/PlaceSetWithheld",)
    with pytest.raises(ExcludedByRegistry) as failure:
        doors.mint_core(identity)
    assert (failure.value.status, failure.value.code) == (422, "excluded_by_registry")


_SETTLED = [
    pytest.param(WDI, AFRICA, None, id="region-wdi"),
    pytest.param(WHO, AFRICA, None, id="region-who"),
    pytest.param(WHO, AFRICA, NODE_YEAR, id="region-who-node-year"),
    pytest.param(WHO, AFRICA, COUNTRY_YEAR, id="region-who-country-year"),
    pytest.param(WDI, SUB_SAHARAN, None, id="subregion-wdi"),
    pytest.param(WHO, SUB_SAHARAN, None, id="subregion-who"),
    pytest.param(WHO, ASIA, None, id="second-region-who"),
    pytest.param(WDI, EU, None, id="group-wdi"),
    pytest.param(WHO, EU, None, id="group-who"),
    pytest.param(WHO, EU, NODE_YEAR, id="group-who-node-year"),
    pytest.param(WHO, EU, COUNTRY_YEAR, id="group-who-country-year"),
]


@pytest.mark.parametrize(("stat_var", "node", "year"), _SETTLED)
def test_a_set_binds_its_node_only_where_the_series_holds_an_observation_there(
    doors: Doors, stat_var: str, node: str, year: int | None
) -> None:
    spec = the_spec(doors.first_answer(stat_var, LABEL[node], year=year))

    assert bound(spec) == {_SUBJECT: subject_reading(stat_var, node, year)}


def _debt_to_africa(doors: Doors) -> tuple[ResolveResponse, Mapping[str, list[str]]]:
    return doors.first_answer(DEBT, "Africa"), {
        "destination": flow_reading(DEBT, AFRICA, RECIPIENT)
    }


def _aid_from_france_to_africa(doors: Doors) -> tuple[ResolveResponse, Mapping[str, list[str]]]:
    return doors.first_answer(AID, origin("France"), destination("Africa")), {
        "origin": [FRA],
        "destination": flow_reading(AID, AFRICA, RECIPIENT, [FRA]),
    }


def _aid_from_the_eu_to_kenya(doors: Doors) -> tuple[ResolveResponse, Mapping[str, list[str]]]:
    return doors.first_answer(AID, origin("European Union"), destination("Kenya")), {
        "origin": flow_reading(AID, EU, PROVIDER, [KEN]),
        "destination": [KEN],
    }


def _aid_from_the_eu_to_nigeria(doors: Doors) -> tuple[ResolveResponse, Mapping[str, list[str]]]:
    return doors.first_answer(AID, origin("European Union"), destination("Nigeria")), {
        "origin": flow_reading(AID, EU, PROVIDER, [NGA]),
        "destination": [NGA],
    }


@pytest.mark.parametrize(
    "ask",
    [
        _debt_to_africa,
        _aid_from_france_to_africa,
        _aid_from_the_eu_to_kenya,
        _aid_from_the_eu_to_nigeria,
    ],
)
def test_a_set_on_a_flow_role_binds_its_node_only_where_the_role_admits_and_holds_it(
    doors: Doors, ask: Callable[[Doors], tuple[ResolveResponse, Mapping[str, list[str]]]]
) -> None:
    response, expected = ask(doors)

    spec = the_spec(response)

    assert bound(spec) == expected
    assert AFRICA not in bound(spec).get("destination", [])


def test_a_set_on_two_roles_takes_one_reading(doors: Doors) -> None:
    assert NODE_TYPE[SUB_SAHARAN] in ROLE_RANGE[PROVIDER]
    assert NODE_TYPE[SUB_SAHARAN] in ROLE_RANGE[RECIPIENT]
    assert flow_reading(AID, SUB_SAHARAN, PROVIDER, EXPANSION[SUB_SAHARAN]) == [SUB_SAHARAN]
    assert flow_reading(AID, SUB_SAHARAN, RECIPIENT, EXPANSION[SUB_SAHARAN]) == [SUB_SAHARAN]
    assert (SUB_SAHARAN, SUB_SAHARAN) not in FLOW_DATA[AID]

    spec = the_spec(
        doors.first_answer(AID, origin(LABEL[SUB_SAHARAN]), destination(LABEL[SUB_SAHARAN]))
    )

    members = sorted(EXPANSION[SUB_SAHARAN])
    assert bound(spec) == {"origin": members, "destination": members}
    check_three_doors(doors, AID, spec)


def test_a_subregion_named_as_the_provider_binds_its_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No release lists a subregion as a provider (`role_kinds.role_takes`), though the world's
    provider range admits one and its node has a row.
    """
    rows = (*world.FLOW_DATA[AID], (SUB_SAHARAN, KEN))
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, AID: rows})
    doors = Doors(monkeypatch)
    assert NODE_TYPE[SUB_SAHARAN] in ROLE_RANGE[PROVIDER]
    assert flow_reading(AID, SUB_SAHARAN, PROVIDER, [KEN]) == [SUB_SAHARAN]

    spec = the_spec(doors.first_answer(AID, origin(LABEL[SUB_SAHARAN]), destination("Kenya")))

    assert bound(spec) == {"origin": sorted(EXPANSION[SUB_SAHARAN]), "destination": [KEN]}
    check_three_doors(doors, AID, spec)


@pytest.mark.parametrize(
    "provider",
    [
        origin("San Marino"),
        ParsedEntity(text="San Marino", role_text="from", dcid="country/SMR"),
    ],
    ids=["named", "pinned"],
)
def test_a_country_whose_first_graph_type_is_generic_binds_as_the_provider(
    monkeypatch: pytest.MonkeyPatch, provider: ParsedEntity
) -> None:
    """The code index lists San Marino on no axis and the graph types it `("Place", "Country")`, so
    role admission has to go by its second type.
    """
    san_marino = "country/SMR"
    assert san_marino not in get_index().parties
    assert "Place" not in ROLE_RANGE[PROVIDER]
    node = {
        "label": "San Marino",
        "type": "Place",
        "arcs": {"typeOf": {"nodes": [{"dcid": "Place"}, {"dcid": "Country"}]}},
    }
    monkeypatch.setattr(world, "NODES", {**world.NODES, san_marino: node})
    rows = (*world.FLOW_DATA[AID], (san_marino, KEN))
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, AID: rows})
    doors = Doors(monkeypatch)

    spec = the_spec(doors.first_answer(AID, provider, destination("Kenya")))

    assert bound(spec) == {"origin": [san_marino], "destination": [KEN]}
    check_three_doors(doors, AID, spec)


def test_a_set_named_by_two_texts_on_two_roles_takes_one_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = tuple(row for row in world.FLOW_DATA[AID] if row != (KEN, SUB_SAHARAN))
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, AID: rows})
    doors = Doors(monkeypatch)
    members = EXPANSION[SUB_SAHARAN]
    assert flow_reading(AID, SUB_SAHARAN, PROVIDER, members) == [SUB_SAHARAN]
    assert flow_reading(AID, SUB_SAHARAN, RECIPIENT, members) == sorted(members)

    once = the_spec(
        doors.first_answer(AID, origin(LABEL[SUB_SAHARAN]), destination(LABEL[SUB_SAHARAN]))
    )
    twice = the_spec(
        doors.first_answer(AID, origin(LABEL[SUB_SAHARAN]), destination(SUB_SAHARAN_ALIAS))
    )

    assert (
        bound(twice) == bound(once) == {"origin": sorted(members), "destination": sorted(members)}
    )
    assert twice.spec_id == once.spec_id
    assert twice.resolved.entity_groups == once.resolved.entity_groups
    check_three_doors(doors, AID, twice)


@pytest.mark.parametrize("members_end", ["origin", "destination"])
@pytest.mark.parametrize(
    "whole_text", [LABEL[SUB_SAHARAN], SUB_SAHARAN_ALIAS], ids=["one-text", "two-texts"]
)
def test_a_set_asked_for_its_members_on_one_end_reads_whole_where_the_other_role_takes_it(
    doors: Doors, members_end: str, whole_text: str
) -> None:
    """The provider role takes no subregion (`role_kinds.role_takes`), so the set binds its members
    there though its node has rows.
    """
    members = sorted(EXPANSION[SUB_SAHARAN])
    assert flow_reading(AID, SUB_SAHARAN, PROVIDER, members) == [SUB_SAHARAN]
    assert flow_reading(AID, SUB_SAHARAN, RECIPIENT, members) == [SUB_SAHARAN]
    whole_end = "destination" if members_end == "origin" else "origin"
    named = {"origin": origin, "destination": destination}
    words = {"origin": "from", "destination": "to"}

    response = doors.first_answer(
        AID,
        named[members_end](LABEL[SUB_SAHARAN], members=True),
        named[whole_end](whole_text),
    )

    spec = the_spec(response)
    whole = [SUB_SAHARAN] if whole_end == "destination" else members
    assert bound(spec) == {members_end: members, whole_end: whole}
    (part,) = response.parts
    assert part.restatement is not None
    assert [
        entity.model_dump(mode="json", exclude_none=True)
        for entity in part.restatement.entities or []
    ] == [
        {"text": LABEL[SUB_SAHARAN], "role_text": words[members_end], "members": True},
        {"text": whole_text, "role_text": words[whole_end]},
    ]
    assert the_spec(doors.post(part.restatement)).spec_id == spec.spec_id
    check_three_doors(doors, AID, spec)


@pytest.mark.parametrize("directed_first", [True, False], ids=["directed-first", "directed-last"])
@pytest.mark.parametrize("stat_var", [AID, DEBT])
@pytest.mark.parametrize(
    ("name", "alias"),
    [(LABEL[SUB_SAHARAN], SUB_SAHARAN_ALIAS), ("African Union", "african union")],
    ids=["subregion", "group-with-no-node"],
)
def test_a_set_one_of_whose_texts_is_directed_fills_that_axis(
    doors: Doors, stat_var: str, directed_first: bool, name: str, alias: str
) -> None:
    others = [origin("France")] if stat_var == AID else []
    texts = [destination(name), alias]
    if not directed_first:
        texts.reverse()

    once = the_spec(doors.first_answer(stat_var, *others, destination(name)))
    twice = the_spec(doors.first_answer(stat_var, *others, *texts))

    assert twice.spec_id == once.spec_id
    assert twice.resolved.entity_groups == once.resolved.entity_groups
    check_three_doors(doors, stat_var, twice)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            ((EU, SUB_SAHARAN),),
            {"origin": [EU], "destination": [SUB_SAHARAN]},
            id="data-only-between-the-nodes",
        ),
        pytest.param(
            ((EU, SUB_SAHARAN), (EU, KEN)),
            {"origin": [EU], "destination": [SUB_SAHARAN]},
            id="the-node-pairing-wins-over-a-node-with-members",
        ),
    ],
)
def test_two_sets_on_two_roles_read_their_nodes_together_first(
    monkeypatch: pytest.MonkeyPatch, rows: tuple[tuple[str, str], ...], expected: dict
) -> None:
    assert NODE_TYPE[EU] in ROLE_RANGE[PROVIDER]
    assert NODE_TYPE[SUB_SAHARAN] in ROLE_RANGE[RECIPIENT]
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, AID: rows})
    doors = Doors(monkeypatch)

    spec = the_spec(doors.first_answer(AID, origin(LABEL[EU]), destination(LABEL[SUB_SAHARAN])))

    assert bound(spec) == expected
    check_three_doors(doors, AID, spec)


def _provider_admits(doors: Doors, *types: str) -> None:
    doors.graph._nodes[PROVIDER] = {
        **doors.graph._nodes[PROVIDER],
        "arcs": {"rangeIncludes": {"nodes": [{"dcid": t} for t in types]}},
    }


_OVER_ORIGIN = Operation(verb="rank", phrase="gave the most", over="origin")


@pytest.mark.parametrize(
    ("admitted", "names", "operations", "answer"),
    [
        pytest.param(
            (NODE_TYPE[EU],),
            [origin(LABEL[EU]), destination("Kenya")],
            [_OVER_ORIGIN],
            ("no_data", "entity_role_not_admitted", [LABEL[EU]]),
            id="members-asked-on-a-role-that-admits-only-the-node",
        ),
        pytest.param(
            (NODE_TYPE[EU],),
            [origin(LABEL[EU]), destination("Kenya")],
            [],
            ("no_data", "no_observations", []),
            id="node-without-data-on-a-role-that-admits-only-the-node",
        ),
        pytest.param(
            ("Country",),
            [origin(LABEL[EU]), destination("Kenya")],
            [],
            ("definite", {"origin": sorted(EXPANSION[EU]), "destination": [KEN]}),
            id="a-role-that-admits-only-the-members",
        ),
    ],
)
def test_a_set_takes_only_a_reading_every_role_it_fills_admits(
    monkeypatch: pytest.MonkeyPatch,
    admitted: tuple[str, ...],
    names: list[ParsedEntity],
    operations: list[Operation],
    answer: tuple,
) -> None:
    rows = tuple(row for row in world.FLOW_DATA[AID] if row != (EU, KEN))
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, AID: rows})
    doors = Doors(monkeypatch)
    _provider_admits(doors, *admitted)

    response = doors.first_answer(AID, *names, operations=operations)

    if answer[0] == "definite":
        assert bound(the_spec(response)) == answer[1]
    else:
        reason, terms = answer[1], answer[2]
        assert no_data_terms(response) == (reason, terms)


@pytest.mark.parametrize("order", [(AID, WDI), (WDI, AID)], ids=["aid-first", "wdi-first"])
@pytest.mark.parametrize("ask", ["rank", "flag"])
def test_a_reading_that_cannot_serve_a_members_ask_is_dropped_before_election(
    doors: Doors, order: tuple[str, str], ask: str
) -> None:
    _provider_admits(doors, NODE_TYPE[EU])
    union = origin(LABEL[EU], members=ask == "flag")

    response = doors.readings(order, union, operations=[_OVER_ORIGIN] if ask == "rank" else [])

    spec = the_spec(response)
    assert (
        spec.definition.identity.shape.population_type
        == the_spec(doors.first_answer(WDI, LABEL[EU])).definition.identity.shape.population_type
    )
    assert bound(spec) == {_SUBJECT: sorted(EXPANSION[EU])}


def test_two_sets_on_two_roles_bind_their_members_when_their_nodes_hold_no_row_together(
    doors: Doors,
) -> None:
    assert flow_reading(AID, EU, PROVIDER, EXPANSION[SUB_SAHARAN]) == [EU]
    assert flow_reading(AID, SUB_SAHARAN, RECIPIENT, EXPANSION[EU]) == [SUB_SAHARAN]
    assert held_observations(AID, {"origin": [EU], "destination": [SUB_SAHARAN]}) == 0

    spec = the_spec(doors.first_answer(AID, origin(LABEL[EU]), destination(LABEL[SUB_SAHARAN])))

    assert bound(spec) == {
        "origin": sorted(EXPANSION[EU]),
        "destination": sorted(EXPANSION[SUB_SAHARAN]),
    }
    check_three_doors(doors, AID, spec)


def test_a_lost_read_of_a_sets_node_fails_the_answer(doors: Doors) -> None:
    """A lost read fails the answer: it must not read the node as empty and bind the members."""
    assert subject_reading(WHO, AFRICA) == [AFRICA]
    assert places_with_data(WHO, EXPANSION[AFRICA])
    doors.graph.lose_node_read = True

    with pytest.raises(GraphInfraError):
        doors.first_answer(WHO, "Africa")

    assert not doors.graph.lose_node_read
    assert bound(the_spec(doors.first_answer(WHO, "Africa"))) == {_SUBJECT: [AFRICA]}


_RANK = Operation(verb="rank", phrase="highest", over="place")
_TOTAL = Operation(verb="aggregate", phrase="total", over="place")


@pytest.mark.parametrize(
    ("operations", "members"),
    [
        pytest.param([_RANK], True),
        pytest.param(
            [Operation(verb="rank", phrase="received the most", over="destination")], True
        ),
        pytest.param([_RANK, _TOTAL], True),
        pytest.param([Operation(verb="rank", phrase="best year", over="year")], False),
        pytest.param([_TOTAL], False),
    ],
    ids=[
        "rank-over-place",
        "rank-over-destination",
        "rank-and-aggregate",
        "rank-over-year",
        "aggregate",
    ],
)
def test_a_rank_over_the_axis_a_set_fills_binds_its_members(
    doors: Doors, operations: list[Operation], members: bool
) -> None:
    spec = the_spec(doors.first_answer(WHO, "Africa", operations=operations))

    assert subject_reading(WHO, AFRICA) == [AFRICA]
    assert bound(spec) == {_SUBJECT: sorted(EXPANSION[AFRICA]) if members else [AFRICA]}


@pytest.mark.parametrize(
    "nodes",
    [[AFRICA], [EU], [AFRICA, ASIA]],
    ids=["region-whose-node-holds", "group-whose-node-holds", "two-regions"],
)
def test_a_set_asked_for_its_members_binds_them(doors: Doors, nodes: list[str]) -> None:
    names = [LABEL[node] for node in nodes]

    asked = the_spec(doors.first_answer(WHO, *(members(name) for name in names)))
    whole = the_spec(doors.first_answer(WHO, *names))

    assert bound(asked) == {_SUBJECT: members_reading(*nodes)}
    assert bound(whole) == {
        _SUBJECT: sorted(dcid for node in nodes for dcid in subject_reading(WHO, node))
    }
    assert bound(asked) != bound(whole)


@pytest.mark.parametrize(
    ("texts", "node"),
    [
        pytest.param(("EU member states", "European Union"), EU, id="wording-names-members"),
        pytest.param((members(AFRICA_ALIAS), "Africa"), AFRICA, id="one-text-states-the-flag"),
    ],
)
def test_a_set_named_by_two_texts_binds_its_members_when_either_asks(
    doors: Doors, texts: tuple[str | ParsedEntity, str], node: str
) -> None:
    assert subject_reading(WHO, node) == [node]
    alone = the_spec(doors.first_answer(WHO, members(LABEL[node])))

    for named in (texts, texts[::-1]):
        spec = the_spec(doors.first_answer(WHO, *named))

        assert bound(spec) == {_SUBJECT: members_reading(node)}
        assert spec.spec_id == alone.spec_id
        assert group(spec) == {
            "ref": node,
            "label": LABEL[node],
            "entity_type": NODE_TYPE[node],
            "total": None,
            "group_id": None,
        }


@pytest.mark.parametrize(
    ("node", "role", "axis", "across"),
    [
        pytest.param(EU, PROVIDER, "origin", KEN, id="group-as-origin"),
        pytest.param(SUB_SAHARAN, RECIPIENT, "destination", FRA, id="subregion-as-destination"),
    ],
)
def test_a_set_on_a_flow_role_asked_for_its_members_binds_them(
    doors: Doors, node: str, role: str, axis: str, across: str
) -> None:
    assert flow_reading(AID, node, role, [across]) == [node]
    other_axis = "destination" if axis == "origin" else "origin"

    def ask(*, members: bool | None) -> Spec:
        named = {
            "origin": origin(LABEL[node], members=members),
            "destination": destination(LABEL[node], members=members),
        }[axis]
        other = {"origin": origin, "destination": destination}[other_axis](LABEL[across])
        return the_spec(doors.first_answer(AID, named, other))

    asked = ask(members=True)

    assert bound(asked) == {axis: sorted(EXPANSION[node]), other_axis: [across]}
    assert group(asked, axis) == {
        "ref": node,
        "label": LABEL[node],
        "entity_type": NODE_TYPE[node],
        "total": None,
        "group_id": None,
    }
    check_three_doors(doors, AID, asked)

    whole = ask(members=None)

    assert bound(whole) == {axis: [node], other_axis: [across]}
    assert group(whole, axis) is None


def test_a_set_named_by_two_texts_on_one_flow_role_takes_the_members_either_asks_for(
    doors: Doors,
) -> None:
    assert flow_reading(AID, EU, PROVIDER, [KEN]) == [EU]
    alone = the_spec(doors.first_answer(AID, origin(LABEL[EU], members=True), destination("Kenya")))
    texts = (origin("EU member states"), origin(LABEL[EU]))

    for named in (texts, texts[::-1]):
        spec = the_spec(doors.first_answer(AID, *named, destination("Kenya")))

        assert bound(spec) == {"origin": sorted(EXPANSION[EU]), "destination": [KEN]}
        assert spec.spec_id == alone.spec_id


@pytest.mark.parametrize("stat_vars", [(WHO, WDI), (WDI, WHO)], ids=["node-held", "members-held"])
def test_a_set_asked_for_its_members_binds_them_on_every_offered_reading(
    doors: Doors, stat_vars: tuple[str, str]
) -> None:
    specs = the_readings(doors.readings(stat_vars, members("Africa")))

    assert set(specs) == set(stat_vars)
    assert subject_reading(WHO, AFRICA) == [AFRICA]
    for stat_var, spec in specs.items():
        assert bound(spec) == {_SUBJECT: members_reading(AFRICA)}
        check_reading(doors, stat_var, spec)


def test_each_part_reads_a_set_as_its_own_entity_asks(doors: Doors) -> None:
    asked, whole = (WHO, [members("Africa")]), (WHO, ["Africa"])

    for parts in ((asked, whole), (whole, asked)):
        specs = the_specs(doors.parts(*parts))

        assert [bound(spec) for spec in specs] == [
            {_SUBJECT: members_reading(AFRICA) if part is asked else [AFRICA]} for part in parts
        ]


@pytest.mark.parametrize(
    ("entity", "places"),
    [
        pytest.param(ParsedEntity(text="Kenya"), [KEN], id="one-country"),
        pytest.param(ParsedEntity(text="African Union"), AFRICAN_UNION, id="group-with-no-node"),
        pytest.param(pinned(KEN), [KEN], id="pinned-country"),
    ],
)
def test_asking_for_the_members_of_a_set_with_one_reading_changes_nothing(
    doors: Doors, entity: ParsedEntity, places: Sequence[str]
) -> None:
    asked = the_spec(doors.first_answer(WDI, entity.model_copy(update={"members": True})))
    whole = the_spec(doors.first_answer(WDI, entity))

    assert bound(asked) == {_SUBJECT: sorted(places)}
    assert asked.spec_id == whole.spec_id


@pytest.mark.parametrize("node", [AFRICA, SUB_SAHARAN])
def test_a_pinned_region_asked_for_its_members_binds_them(doors: Doors, node: str) -> None:
    spec = the_spec(doors.first_answer(WHO, pinned(node, members=True)))

    assert bound(spec) == {_SUBJECT: members_reading(node)}


def test_a_pinned_group_node_is_one_place_and_refuses_members(doors: Doors) -> None:
    """A pin skips the name resolution that gives a group its members."""
    assert bound(the_spec(doors.first_answer(WHO, pinned(EU)))) == {_SUBJECT: [EU]}

    with pytest.raises(EngineInputError) as refused:
        doors.first_answer(WHO, "Kenya", pinned(EU, members=True))

    assert refused.value.code == "request_invalid"
    assert refused.value.pointer == "/input/parts/0/entities/1"


def test_a_set_named_by_two_texts_is_the_only_set_a_rank_over_place_finds(doors: Doors) -> None:
    assert flow_reading(AID, SUB_SAHARAN, RECIPIENT, [FRA]) == [SUB_SAHARAN]
    named = [origin("France"), destination(LABEL[SUB_SAHARAN])]

    once = the_spec(doors.first_answer(AID, *named, operations=[_RANK]))
    twice = the_spec(
        doors.first_answer(AID, *named, destination(SUB_SAHARAN_ALIAS), operations=[_RANK])
    )

    assert (
        bound(twice)
        == bound(once)
        == {"origin": [FRA], "destination": sorted(EXPANSION[SUB_SAHARAN])}
    )
    assert twice.spec_id == once.spec_id
    assert twice.resolved.entity_groups == once.resolved.entity_groups
    check_three_doors(doors, AID, twice)


@pytest.mark.parametrize(
    ("stat_var", "sets", "others"),
    [
        pytest.param(WDI, [AFRICA], []),
        pytest.param(WDI, [SUB_SAHARAN], []),
        pytest.param(WDI, [AFRICA], [KEN]),
        pytest.param(WDI, [EU], []),
        pytest.param(WHO, [AFRICA], []),
        pytest.param(WHO, [EU], []),
        pytest.param(WDI, [AFRICA], [FRA]),
        pytest.param(WHO, [AFRICA, ASIA], []),
    ],
    ids=[
        "region-as-members",
        "subregion-as-members",
        "region-and-one-of-its-members",
        "group-as-members",
        "region-as-node",
        "group-as-node",
        "region-and-an-outside-country",
        "two-regions-settling-apart",
    ],
)
def test_a_role_carries_a_group_only_when_it_binds_that_sets_members(
    doors: Doors, stat_var: str, sets: list[str], others: list[str]
) -> None:
    spec = the_spec(doors.first_answer(stat_var, *_named(*sets, *others)))

    dcids = sorted({*others, *(d for node in sets for d in subject_reading(stat_var, node))})
    carrier = next((node for node in sets if sorted(EXPANSION[node]) == dcids), None)
    assert bound(spec) == {_SUBJECT: dcids}
    check_groups(spec)
    assert group(spec) == (
        None
        if carrier is None
        else {
            "ref": carrier,
            "label": LABEL[carrier],
            "entity_type": NODE_TYPE[carrier],
            "total": None,
            "group_id": None,
        }
    )


def test_a_region_named_in_other_words_carries_the_graphs_label(doors: Doors) -> None:
    response = doors.first_answer(WDI, AFRICA_ALIAS)
    spec = the_spec(response)

    assert LABEL[AFRICA] != AFRICA_ALIAS
    assert bound(spec) == {_SUBJECT: sorted(EXPANSION[AFRICA])}
    assert len(places_with_data(WDI, EXPANSION[AFRICA])) < len(EXPANSION[AFRICA])
    assert departure_asks(response, "entity_unavailable") == [AFRICA_ALIAS]
    assert group(spec) == {
        "ref": AFRICA,
        "label": LABEL[AFRICA],
        "entity_type": NODE_TYPE[AFRICA],
        "total": None,
        "group_id": None,
    }


@pytest.mark.parametrize("stat_vars", [(WHO, WDI), (WDI, WHO)], ids=["elected", "alternate"])
def test_a_reading_labels_its_places_alike_elected_or_offered(
    doors: Doors, stat_vars: tuple[str, str]
) -> None:
    spec = the_readings(doors.readings(stat_vars, AFRICA_ALIAS))[WHO]

    assert bound(spec) == {_SUBJECT: [AFRICA]}
    assert [entity.label for entity in spec.resolved.entities] == [AFRICA_ALIAS]


_THE_UNION = "the union"


@pytest.mark.parametrize("pin_first", [True, False], ids=["pin-first", "name-first"])
def test_a_groups_pinned_node_beside_its_name_is_the_group(doors: Doors, pin_first: bool) -> None:
    texts = [pinned(EU, _THE_UNION), LABEL[EU]]
    if not pin_first:
        texts.reverse()

    named = the_spec(doors.first_answer(WDI, LABEL[EU]))
    spec = the_spec(doors.first_answer(WDI, *texts))

    assert bound(spec) == {_SUBJECT: sorted(EXPANSION[EU])}
    assert spec.spec_id == named.spec_id
    assert group(spec) == group(named)
    check_three_doors(doors, WDI, spec)


@pytest.mark.parametrize("pin_first", [True, False], ids=["pin-first", "name-first"])
def test_a_groups_pinned_node_beside_its_name_is_admitted_as_the_group(
    monkeypatch: pytest.MonkeyPatch, pin_first: bool
) -> None:
    assert NODE_TYPE[EU] not in ROLE_RANGE[RECIPIENT]
    rows = (*world.FLOW_DATA[DEBT], ("", DEU))
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, DEBT: rows})
    doors = Doors(monkeypatch)
    texts = [pinned(EU, _THE_UNION), LABEL[EU]]
    if not pin_first:
        texts.reverse()

    named = the_spec(doors.first_answer(DEBT, LABEL[EU]))
    spec = the_spec(doors.first_answer(DEBT, *texts))

    assert bound(spec) == {"destination": sorted(EXPANSION[EU])}
    assert spec.spec_id == named.spec_id


_SSA_TEXTS = [LABEL[SUB_SAHARAN], SUB_SAHARAN_ALIAS]


@pytest.mark.parametrize("reverse", [False, True], ids=["as-listed", "reversed"])
@pytest.mark.parametrize(
    ("texts", "others", "untold"),
    [
        pytest.param([AFRICA_ALIAS, "Africa"], [origin("France")], None, id="region-and-alias"),
        pytest.param(_SSA_TEXTS, [origin("France")], None, id="two-spellings"),
        pytest.param(
            ["African Union", "african union"],
            [origin("France")],
            None,
            id="group-with-no-node-two-spellings",
        ),
        pytest.param(
            [pinned(EU, _THE_UNION), LABEL[EU]],
            [destination("Kenya")],
            None,
            id="pinned-node-and-name",
        ),
        pytest.param(
            [destination(LABEL[SUB_SAHARAN]), SUB_SAHARAN_ALIAS],
            ["Ghana"],
            ["Ghana"],
            id="directed-and-undirected-beside-a-country",
        ),
    ],
)
def test_a_direction_refusal_names_every_text_of_each_untold_set(
    monkeypatch: pytest.MonkeyPatch,
    texts: list[str | ParsedEntity],
    others: list[str | ParsedEntity],
    untold: list[str] | None,
    reverse: bool,
) -> None:
    monkeypatch.setattr(world, "FLOW_DATA", {**world.FLOW_DATA, AID: ()})
    doors = Doors(monkeypatch)
    ordered = texts[::-1] if reverse else texts

    response = doors.first_answer(AID, *ordered, *others)

    expected = untold or [text if isinstance(text, str) else text.text for text in ordered]
    assert no_data_terms(response) == ("role_not_resolved", expected)


def test_a_set_named_without_a_direction_takes_the_one_role_left_that_holds_data(
    doors: Doors,
) -> None:
    response = doors.first_answer(AID, "Africa", origin("France"))

    spec = the_spec(response)
    assert sorted(bound(spec)) == ["destination", "origin"]
    (part,) = response.parts
    assert [(d.code, d.asked) for d in part.departures if d.code == "direction_inferred"] == [
        ("direction_inferred", "Africa")
    ]


def test_a_groups_pinned_node_alone_is_one_place(doors: Doors) -> None:
    assert places_with_data(WDI, EXPANSION[EU])

    assert bound(the_spec(doors.first_answer(WHO, pinned(EU, _THE_UNION)))) == {_SUBJECT: [EU]}
    assert no_data_reason(doors.first_answer(WDI, pinned(EU, _THE_UNION))) == "no_observations"


@pytest.mark.parametrize(
    ("entities", "dropped"),
    [
        pytest.param([origin("Africa"), destination(AFRICA_ALIAS)], ["Africa", AFRICA_ALIAS]),
        pytest.param([destination(AFRICA_ALIAS), origin("Africa")], ["Africa", AFRICA_ALIAS]),
        pytest.param([AFRICA_ALIAS, destination("Africa")], ["Africa"]),
        pytest.param([destination("Africa"), AFRICA_ALIAS], ["Africa"]),
    ],
    ids=["both-directed", "both-directed-reversed", "directed-last", "directed-first"],
)
def test_a_dropped_direction_is_stated_for_each_text_that_carried_one(
    doors: Doors, entities: list[str | ParsedEntity], dropped: list[str]
) -> None:
    response = doors.first_answer(WDI, *entities)

    assert bound(the_spec(response)) == {_SUBJECT: sorted(EXPANSION[AFRICA])}
    assert sorted(departure_asks(response, "direction_discarded")) == dropped


def test_members_without_values_count_against_the_set_they_came_from(doors: Doors) -> None:
    """Africa, served at its node, is no part of the departure."""
    response = doors.first_answer(WHO, "Africa", "African Union", "Saint Helena")
    spec = the_spec(response)

    dcids = sorted({AFRICA, *AFRICAN_UNION, SHN})
    assert bound(spec) == {_SUBJECT: dcids}
    assert set(EXPANSION[AFRICA]) <= set(dcids)
    without = set(dcids) - set(places_with_data(WHO, dcids))
    assert SHN in without
    assert without & set(AFRICAN_UNION)
    assert departure_asks(response, "entity_unavailable") == ["Saint Helena, African Union"]


_SAINT_HELENA = ["Saint Helena, Africa"], [(("Saint Helena",), (("Africa", 2, 5),))]


@pytest.mark.parametrize(
    ("stat_var", "names", "asked", "counted", "group_asked"),
    [
        pytest.param(WDI, ["Africa", "Saint Helena"], *_SAINT_HELENA, ["Africa"], id="group"),
        pytest.param(WDI, ["Saint Helena", "Africa"], *_SAINT_HELENA, ["Africa"], id="group-rev"),
        pytest.param(WDI, ["Africa", "Saint Helena", "France"], *_SAINT_HELENA, [], id="no-group"),
        pytest.param(
            WDI, ["France", "Saint Helena", "Africa"], *_SAINT_HELENA, [], id="no-group-rev"
        ),
        pytest.param(
            AID,
            [origin("Africa"), origin("Nigeria"), destination("Kenya")],
            ["Nigeria, Africa"],
            [(("Nigeria",), (("Africa", 4, 5),))],
            ["Africa"],
            id="flow-origin",
        ),
        pytest.param(
            AID,
            [origin("Ghana"), destination("Africa")],
            ["Africa"],
            [((), (("Africa", 4, 5),))],
            ["Africa"],
            id="alone-on-the-other-role",
        ),
        pytest.param(
            AID,
            [destination("Africa"), origin("Ghana")],
            ["Africa"],
            [((), (("Africa", 4, 5),))],
            ["Africa"],
            id="alone-on-the-other-role-rev",
        ),
        pytest.param(
            AID,
            [origin("Ghana"), destination("Africa"), destination("Ghana")],
            ["Ghana, Africa"],
            [(("Ghana",), (("Africa", 4, 5),))],
            ["Africa"],
            id="alone-on-both-roles",
        ),
    ],
)
def test_a_member_named_on_its_own_is_named_beside_its_set(
    doors: Doors,
    stat_var: str,
    names: list[str | ParsedEntity],
    asked: list[str],
    counted: list[Unavailable],
    group_asked: list[str],
) -> None:
    assert set(EXPANSION[AFRICA]) - set(places_with_data(WDI, EXPANSION[AFRICA])) == {NGA, SHN}
    assert (GHA, GHA) not in FLOW_DATA[AID]

    response = doors.first_answer(stat_var, *names)

    assert departure_asks(response, "entity_unavailable") == asked
    assert unavailable(the_spec(response)) == counted
    assert departure_asks(response, "group_read_as_members") == group_asked


def test_a_group_with_no_node_carries_its_name_and_no_dcid(doors: Doors) -> None:
    spec = the_spec(doors.first_answer(WDI, "African Union"))

    assert bound(spec) == {_SUBJECT: sorted(AFRICAN_UNION)}
    served = group(spec)
    assert served is not None
    assert served["ref"] is None


# "african union" names the registry's `groups/AU`, whose label is "African Union".
_AU_WORDS = "african union"
_AU_LABEL = "African Union"


@pytest.mark.parametrize(
    ("stat_var", "names"),
    [
        pytest.param(WDI, [_AU_WORDS], id="group"),
        pytest.param(WDI, [_AU_WORDS, "France"], id="set-beside-a-country"),
        pytest.param(
            AID,
            [origin(_AU_WORDS), origin("France"), destination("Kenya")],
            id="set-on-a-flow-side",
        ),
    ],
)
def test_a_group_with_no_node_departs_in_the_questions_words(
    doors: Doors, stat_var: str, names: list[str | ParsedEntity]
) -> None:
    (part,) = doors.first_answer(stat_var, *names).parts

    assert isinstance(part, DefinitePart)
    assert _AU_WORDS in {d.asked for d in part.departures}


def test_a_group_with_no_node_reads_its_members_in_the_questions_words(doors: Doors) -> None:
    response = doors.first_answer(WDI, _AU_WORDS)
    served = group(the_spec(response))
    assert served is not None
    assert (served["ref"], served["label"], served["group_id"]) == (None, _AU_LABEL, "groups/AU")
    assert departure_asks(response, "group_read_as_members") == [_AU_WORDS]


def _named_groups(spec: Spec) -> dict[str, tuple[str, str]]:
    return {
        role: (served.ref, served.label)
        for role, served in (spec.resolved.entity_groups or {}).items()
        if served.ref is not None
    }


_ROUND_TRIPS = [
    pytest.param(WDI, ["Kenya"], None, id="country"),
    pytest.param(WDI, ["European Union"], EU, id="group-with-a-node"),
    pytest.param(WDI, ["African Union"], None, id="group-with-no-node"),
    pytest.param(WDI, ["European Union", "France"], EU, id="group-and-one-of-its-members"),
    pytest.param(WHO, ["Africa"], None, id="region-as-node"),
    pytest.param(WDI, ["Africa"], AFRICA, id="region-as-members"),
    pytest.param(WDI, ["Africa", "Kenya"], AFRICA, id="region-and-one-of-its-members"),
    pytest.param(WDI, ["Sub-Saharan Africa"], SUB_SAHARAN, id="subregion-as-members"),
]


@pytest.mark.parametrize(("stat_var", "names", "group_dcid"), _ROUND_TRIPS)
def test_a_served_definition_resubmits_to_itself_with_its_groups(
    doors: Doors, stat_var: str, names: list[str], group_dcid: str | None
) -> None:
    spec = the_spec(doors.first_answer(stat_var, *names))
    assert {dcid for dcid, _label in _named_groups(spec).values()} == (
        {group_dcid} if group_dcid else set()
    )

    again = the_spec(doors.resubmit(spec.definition.identity, spec.resolved.entity_groups))

    assert again.spec_id == spec.spec_id
    assert _named_groups(again) == _named_groups(spec)


def test_a_flow_definition_naming_a_region_resubmits_with_its_group(doors: Doors) -> None:
    spec = the_spec(doors.first_answer(AID, origin("France"), destination("Africa")))
    assert _named_groups(spec) == {"destination": (AFRICA, LABEL[AFRICA])}

    again = the_spec(doors.resubmit(spec.definition.identity, spec.resolved.entity_groups))

    assert again.spec_id == spec.spec_id
    assert _named_groups(again) == _named_groups(spec)


@pytest.mark.parametrize("node", [AFRICA, SUB_SAHARAN, EU])
def test_a_resubmit_states_a_kept_group_as_the_graph_does(doors: Doors, node: str) -> None:
    identity = doors.identity(WDI, {_SUBJECT: EXPANSION[node]})
    posted = {_SUBJECT: EntityGroup(ref=node, label="a label of the caller's own")}

    again = check_posted(doors, WDI, identity, posted)

    assert group(again) == {
        "ref": node,
        "label": LABEL[node],
        "entity_type": NODE_TYPE[node],
        "total": None,
        "group_id": None,
    }


def _dcids_bound(spec: Spec) -> int:
    return sum(len(set(dcids)) for dcids in bound(spec).values())


def test_a_region_with_more_members_than_the_bound_is_refused_whole(
    doors: Doors, search_settings
) -> None:
    search_settings(max_child_places=len(EXPANSION[AFRICA]) - 1)

    response = doors.first_answer(WDI, "Africa")

    assert no_data_reason(response) == "entity_set_too_large"


def test_a_region_with_as_many_members_as_the_bound_binds_them_all(
    doors: Doors, search_settings
) -> None:
    search_settings(max_child_places=len(EXPANSION[AFRICA]))

    spec = the_spec(doors.first_answer(WDI, "Africa"))

    assert bound(spec) == {_SUBJECT: sorted(EXPANSION[AFRICA])}
    assert _dcids_bound(spec) == len(EXPANSION[AFRICA])


def test_a_region_over_the_bound_whose_node_holds_the_series_binds_its_node(
    doors: Doors, search_settings
) -> None:
    search_settings(max_child_places=len(EXPANSION[AFRICA]) - 1)

    spec = the_spec(doors.first_answer(WHO, "Africa"))

    assert bound(spec) == {_SUBJECT: [AFRICA]}
    check_first_answer(doors, WHO, spec)


def test_the_bound_counts_the_members_a_set_is_asked_for(doors: Doors, search_settings) -> None:
    search_settings(max_child_places=len(EXPANSION[AFRICA]) - 1)
    assert no_data_reason(doors.first_answer(WHO, members("Africa"))) == "entity_set_too_large"

    both = len(EXPANSION[AFRICA]) + len(EXPANSION[ASIA])
    search_settings(max_child_places=both)
    spec = the_spec(doors.first_answer(WHO, members("Africa"), members("Asia")))
    assert bound(spec) == {_SUBJECT: members_reading(AFRICA, ASIA)}
    assert _dcids_bound(spec) == both


def test_the_bound_is_summed_over_a_specs_roles(doors: Doors, search_settings) -> None:
    origins = (DEU, FRA, ITA)
    entities = [*(origin(name) for name in _named(*origins)), destination("Africa")]
    total = len(origins) + len(EXPANSION[AFRICA])

    search_settings(max_child_places=total)
    spec = the_spec(doors.first_answer(AID, *entities))
    assert bound(spec) == {"origin": sorted(origins), "destination": sorted(EXPANSION[AFRICA])}

    search_settings(max_child_places=total - 1)
    assert no_data_reason(doors.first_answer(AID, *entities)) == "entity_set_too_large"


def test_an_open_role_is_outside_the_bound(doors: Doors, search_settings) -> None:
    search_settings(max_child_places=1)

    spec = the_spec(doors.first_answer(AID, origin("France")))

    assert bound(spec) == {"origin": [FRA]}
    assert spec.resolved.scope is not None
    assert len(spec.resolved.scope.members) > 1


@pytest.mark.parametrize(
    ("stat_var", "entities", "pointer"),
    [
        (WDI, {_SUBJECT: EXPANSION[AFRICA]}, "/identity/entities/observationAbout"),
        (AID, {"origin": (DEU, FRA, ITA), "destination": (GHA, KEN, NGA)}, "/identity/entities"),
    ],
    ids=["one-role-over", "the-sum-over"],
)
def test_a_resubmit_binding_more_dcids_than_the_bound_is_refused(
    doors: Doors, search_settings, stat_var: str, entities: dict, pointer: str
) -> None:
    identity = doors.identity(stat_var, entities)
    search_settings(max_child_places=sum(len(dcids) for dcids in entities.values()) - 1)

    with pytest.raises(EngineInputError) as refused:
        doors.resubmit(identity)

    assert refused.value.code == "request_invalid"
    assert refused.value.pointer is not None
    assert refused.value.pointer.endswith(pointer)


def test_a_set_named_first_without_a_direction_answers_as_its_directed_twin(
    doors: Doors,
) -> None:
    """`undirected.settle_undirected_axis` gives the undirected set the role the donor leaves free."""
    undirected = the_spec(doors.first_answer(AID, "Africa", origin("Germany")))
    directed = the_spec(doors.first_answer(AID, origin("Germany"), destination("Africa")))

    assert undirected.definition.identity == directed.definition.identity
    assert bound(undirected)["origin"] == [DEU]
    assert set(bound(undirected)["destination"]) <= {AFRICA, *EXPANSION[AFRICA]}


def test_a_place_beside_a_rank_over_the_donors_reads_as_the_recipient(doors: Doors) -> None:
    spec = the_spec(doors.first_answer(AID, "Kenya", operations=[_OVER_ORIGIN]))

    assert bound(spec) == {"destination": [KEN]}
