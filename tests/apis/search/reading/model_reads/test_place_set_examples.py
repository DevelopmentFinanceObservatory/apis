"""Requests that name a place set, one per test, on the world in `_place_set_world`.

Each test asks one door one question and compares the answer with what the world's tables
imply: which dcids the set settles to, the observations held there, and the group the
role carries. `test_place_set_invariants` holds the rules these requests follow and the
requests a rule's own grid already asks.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.request import (
    Operation,
    ParsedEntity,
    ParsedPart,
)
from dfo_apis.search.models.response import (
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_data_tools.indexes.entity_resolution import resolver as entity_resolver
from dfo_data_tools.indexes.entity_resolution.group_wordings import QueryAlias
from dfo_data_tools.indexes.entity_resolution.pack.membership import NotRecorded
from dfo_data_tools.indexes.entity_resolution.shared import acquire_shared, release_shared
from tests.apis.search.support import _place_set_world as world
from tests.apis.search.support._place_set_world import (
    AFRICA,
    AID,
    EU,
    EXPANSION,
    FRA,
    KEN,
    LABEL,
    NO_YEAR,
    PROVIDER,
    RECIPIENT,
    SUB_SAHARAN,
    WDI,
    WHO,
    Doors,
    bound,
    check_first_answer,
    check_minted,
    check_posted,
    destination,
    flow_reading,
    group,
    held_observations,
    members,
    members_reading,
    no_data_reason,
    origin,
    places_with_data,
    subject_reading,
    the_spec,
    warning_codes,
)
from tests.apis.search.support._reading import entity

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SUBJECT = "observationAbout"
_AFRICAS_MEMBERS = sorted(EXPANSION[AFRICA])


def _registry_members(group_ref: str) -> list[str]:
    """The group's members under the `countries` projection, from the membership registry the
    resolver reads, sorted."""
    shared = acquire_shared()
    try:
        found = shared.groups.get(group_ref).members()
    finally:
        release_shared(shared)
    assert not isinstance(found, NotRecorded)
    return sorted(found)


@pytest.fixture
def doors(monkeypatch: pytest.MonkeyPatch) -> Doors:
    return Doors(monkeypatch)


def _restated_entities(response: ResolveResponse) -> list[dict]:
    """Each entity of the one part's restatement, as the wire carries it."""
    (part,) = response.parts
    assert part.restatement is not None
    return [
        entity.model_dump(mode="json", exclude_none=True)
        for entity in part.restatement.entities or []
    ]


def test_a_series_held_at_countries_answers_for_africas_members_by_name(doors: Doors) -> None:
    """Africa's node holds none of the series, so the Spec binds Africa's members. Its
    heading states how many and names Africa, and its mint writes the rows of the members
    that hold data and warns that the rest hold none."""
    spec = the_spec(doors.first_answer(WDI, "Africa"))

    assert bound(spec) == {_SUBJECT: _AFRICAS_MEMBERS}
    (where,) = [token.text for token in spec.resolved.sentence_plan or [] if token.axis == "where"]
    assert str(len(_AFRICAS_MEMBERS)) in where
    assert LABEL[AFRICA] in where
    manifest = check_minted(doors, WDI, spec.definition.identity)
    assert len(places_with_data(WDI, _AFRICAS_MEMBERS)) < len(_AFRICAS_MEMBERS)
    assert "coverage_below_scope" in warning_codes(manifest)


def test_a_series_held_at_africas_node_answers_from_the_node(doors: Doors) -> None:
    """The Spec binds `africa`, states the node's own observations at one place, and its
    mint writes those rows."""
    spec = the_spec(doors.first_answer(WHO, "Africa"))

    assert bound(spec) == {_SUBJECT: subject_reading(WHO, AFRICA)} == {_SUBJECT: [AFRICA]}
    check_first_answer(doors, WHO, spec)
    check_minted(doors, WHO, spec.definition.identity)


def test_a_series_held_at_africas_node_answers_for_its_members_when_asked(doors: Doors) -> None:
    """Africa posted with `members` binds Africa's members though the node holds the
    series. The Spec states the members' observations, and its mint writes their rows."""
    spec = the_spec(doors.first_answer(WHO, members("Africa")))

    assert bound(spec) == {_SUBJECT: members_reading(AFRICA)} == {_SUBJECT: _AFRICAS_MEMBERS}
    check_first_answer(doors, WHO, spec)
    check_minted(doors, WHO, spec.definition.identity)


@pytest.mark.parametrize(
    ("posted", "restated"),
    [
        pytest.param({}, {"text": "Africa"}, id="omitted"),
        pytest.param({"members": False}, {"text": "Africa", "members": False}, id="false"),
        pytest.param({"members": True}, {"text": "Africa", "members": True}, id="true"),
    ],
)
def test_a_parts_restatement_carries_members_as_posted(
    doors: Doors, posted: dict, restated: dict
) -> None:
    """On the wire a part restates its entity's `members` as it posted it: no key where it
    posted none, and true or false where it posted one."""
    entity = ParsedEntity.model_validate({"text": "Africa", **posted})

    assert _restated_entities(doors.first_answer(WHO, entity)) == [restated]


@pytest.mark.parametrize(
    ("query", "listed", "providers"),
    [
        pytest.param("total aid from EU member states to Kenya", [], [EU], id="total"),
        pytest.param(
            "aid to Kenya from EU member states by donor",
            ["origin"],
            sorted(EXPANSION[EU]),
            id="by-donor",
        ),
        pytest.param("total aid from EU countries to Kenya", [], [EU], id="other-wording"),
    ],
)
def test_a_member_noun_on_the_raw_text_door_lists_members_only_where_the_reading_does(
    doors: Doors, query: str, listed: list[str], providers: list[str]
) -> None:
    """ "EU member states" and "EU countries" name the European Union by a noun for its
    members, which the resolver reads as an ask for them. On the raw-text door the reading
    decides: a total lists no member axis, so the union binds whole as the provider, and
    "by donor" lists the origin, so the provider side binds the members. The restatement
    states the reading, and posted back it answers with the same Spec."""
    text = query.split(" from ")[1].removesuffix(" to Kenya").removesuffix(" by donor")
    response = doors.raw_text(
        query, AID, entity(text, "origin"), entity("Kenya", "destination"), members=listed
    )

    spec = the_spec(response)
    assert bound(spec) == {"origin": providers, "destination": [KEN]}
    (part,) = response.parts
    assert part.restatement is not None
    assert the_spec(doors.post(part.restatement)).spec_id == spec.spec_id


@pytest.mark.parametrize("listed", [[], ["destination"]], ids=["total", "by-recipient"])
def test_the_borrowers_of_a_region_answer_as_its_countries(doors: Doors, listed: list[str]) -> None:
    """ "Sub-Saharan African borrowers" on the receiving side answers with the Spec, groups and
    sentence of "Sub-Saharan African countries", save that the sentence quotes the question's
    own words. Its restatement posted back answers with the same Spec."""
    borrowers, countries = (
        doors.raw_text(
            f"total aid from France to {text}",
            AID,
            entity("France", "origin"),
            entity(text, "destination"),
            members=listed,
        )
        for text in ("Sub-Saharan African borrowers", "Sub-Saharan African countries")
    )
    spec, expected = the_spec(borrowers), the_spec(countries)

    assert spec.spec_id == expected.spec_id
    assert spec.resolved.entity_groups == expected.resolved.entity_groups
    assert borrowers.rendered_sentence is not None
    assert borrowers.rendered_sentence.replace("borrowers", "countries") == (
        countries.rendered_sentence
    )
    (part,) = borrowers.parts
    assert part.assumptions == countries.parts[0].assumptions
    (posted,) = [e for e in part.restatement.entities or () if e.role_text == "to"]
    assert posted.text == "Sub-Saharan African borrowers"
    assert the_spec(doors.post(part.restatement)).spec_id == spec.spec_id


def test_a_member_noun_posted_with_members_false_binds_the_group_whole(doors: Doors) -> None:
    """A client that posts "EU member states" with `members: false` states the reading, so
    the union binds whole as its node, where the wording alone would ask for its members;
    the restatement keeps the flag, so posted back it answers with the same Spec."""
    stated = ParsedEntity(text="EU member states", members=False)

    response = doors.first_answer(WHO, stated)

    spec = the_spec(response)
    assert bound(spec) == {_SUBJECT: [EU]}
    assert _restated_entities(response) == [{"text": "EU member states", "members": False}]
    (part,) = response.parts
    assert part.restatement is not None
    assert the_spec(doors.post(part.restatement)).spec_id == spec.spec_id


def test_wording_that_names_a_groups_members_binds_them_without_the_flag(doors: Doors) -> None:
    """ "EU member states" names the European Union's members, so the Spec binds the 27 the
    membership registry lists where "European Union" binds the union's node."""
    spec = the_spec(doors.first_answer(WHO, "EU member states"))
    eu_members = _registry_members(EU)

    assert subject_reading(WHO, EU) == [EU]
    assert len(eu_members) == 27
    assert bound(spec) == {_SUBJECT: eu_members}


def test_raw_text_that_asks_for_africas_members_binds_them(doors: Doors) -> None:
    """ "how much do African countries spend on their own health care?" The reader's part
    lists the place axis among its `members`, so the Spec binds Africa's members though the
    node holds the series, and the part's restatement states the reading. The same reading
    listing no axis binds the node, and its restatement states `members` false. Two mentions
    of Africa fold to one reading of its members, under the same spelling or another."""
    query = "how much do African countries spend on their own health care?"
    africa = entity("Africa")
    respelled = entity("africa")

    asked = doors.raw_text(query, WHO, africa, members=["place"])
    spec = the_spec(asked)

    assert bound(spec) == {_SUBJECT: members_reading(AFRICA)} == {_SUBJECT: _AFRICAS_MEMBERS}
    check_first_answer(doors, WHO, spec)
    assert _restated_entities(asked) == [{"text": "Africa", "members": True}]

    unasked = doors.raw_text(query, WHO, africa)
    assert bound(the_spec(unasked)) == {_SUBJECT: [AFRICA]}
    assert _restated_entities(unasked) == [{"text": "Africa", "members": False}]

    folded = doors.raw_text(query, WHO, africa, africa, members=["place"])
    assert bound(the_spec(folded)) == {_SUBJECT: _AFRICAS_MEMBERS}
    assert _restated_entities(folded) == [{"text": "Africa", "members": True}]

    for mentions in ((africa, respelled), (respelled, africa)):
        merged = the_spec(doors.raw_text(query, WHO, *mentions, members=["place"]))
        assert bound(merged) == {_SUBJECT: _AFRICAS_MEMBERS}
        assert merged.spec_id == spec.spec_id


def test_raw_text_asking_for_a_regions_members_on_one_end_reads_it_whole_on_the_other(
    doors: Doors,
) -> None:
    """ "aid from Sub-Saharan African countries to Sub-Saharan Africa" names one place on
    both ends, and the reader's part lists the origin axis alone among its `members`. The Spec
    binds the region's members as the providers and its node as the recipient, the
    restatement asks for the members on the provider's end alone, and posted back it
    answers with the same Spec."""
    query = "aid from Sub-Saharan African countries to Sub-Saharan Africa"
    name = LABEL[SUB_SAHARAN]
    providers = entity(name, "origin")
    recipient = entity(name, "destination")

    response = doors.raw_text(query, AID, providers, recipient, members=["origin"])

    spec = the_spec(response)
    assert bound(spec) == {"origin": sorted(EXPANSION[SUB_SAHARAN]), "destination": [SUB_SAHARAN]}
    assert _restated_entities(response) == [
        {"text": name, "role_text": "from", "members": True},
        {"text": name, "role_text": "to", "members": False},
    ]
    (part,) = response.parts
    assert part.restatement is not None
    assert the_spec(doors.post(part.restatement)).spec_id == spec.spec_id


def test_a_total_over_africa_is_the_figure_its_node_holds(doors: Doors) -> None:
    """An aggregate over place leaves the node bound: where the node holds a figure, that
    figure is the total asked for."""
    total = Operation(verb="aggregate", phrase="total", over="place")

    spec = the_spec(doors.first_answer(WHO, "Africa", operations=[total]))

    assert bound(spec) == {_SUBJECT: [AFRICA]}
    check_first_answer(doors, WHO, spec)


def test_africa_and_kenya_are_read_as_the_node_and_the_country(doors: Doors) -> None:
    """Africa's node holds the series, so the Spec binds the node beside Kenya and states
    the observations of those two places."""
    spec = the_spec(doors.first_answer(WHO, "Africa", "Kenya"))

    assert bound(spec) == {_SUBJECT: sorted([*subject_reading(WHO, AFRICA), KEN])}
    check_first_answer(doors, WHO, spec)


def test_a_rank_over_recipients_offers_both_readings_of_africa_named_with_no_direction(
    doors: Doors,
) -> None:
    """The series requires a provider and a recipient. Africa named with no direction
    beside a rank over the recipients can name the providers or scope the ranked recipients,
    and both hold data, so the answer offers both, the second as a `direction` candidate:
    a client asks which direction was meant."""
    most = Operation(verb="rank", phrase="received the most", over="destination")

    response = doors.first_answer(AID, "Africa", operations=[most])

    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert part.status == "candidates"
    assert [
        (spec.resolved.basis, sorted(spec.definition.identity.entities))
        for spec in part.candidates.specs
    ] == [(None, ["origin"]), ("direction", ["destination"])]


@pytest.mark.parametrize("members", [True, False], ids=["members-stated", "members-unstated"])
def test_a_rank_over_recipients_binds_the_members_of_africa_named_as_the_recipient(
    doors: Doors, members: bool
) -> None:
    """Africa is named as the recipient beside a rank over the recipients. The rank runs over
    the axis Africa fills, so Africa's members bind as destinations, whether or not the part
    states `members`, and the provider role binds nothing."""
    most = Operation(verb="rank", phrase="received the most", over="destination")

    spec = the_spec(
        doors.first_answer(AID, destination("Africa", members=members), operations=[most])
    )

    assert bound(spec) == {"destination": _AFRICAS_MEMBERS}


def test_a_flow_between_two_sets_tests_each_node_against_the_others_members(
    doors: Doors,
) -> None:
    """Aid from the European Union to Africa. The union's node holds rows to Africa's
    members, so it binds its node. `africa` holds none from the union's members, and the
    recipient role does not admit a continent, so Africa binds its members."""
    spec = the_spec(doors.first_answer(AID, origin("European Union"), destination("Africa")))

    assert bound(spec) == {
        "origin": flow_reading(AID, EU, PROVIDER, EXPANSION[AFRICA]),
        "destination": flow_reading(AID, AFRICA, RECIPIENT, EXPANSION[EU]),
    }
    assert bound(spec) == {"origin": [EU], "destination": _AFRICAS_MEMBERS}


def test_a_group_named_beside_one_of_its_members_binds_the_groups_members(doors: Doors) -> None:
    """The European Union and France, for a series the union's node lacks. The role binds
    the union's 27 registry members, France among them, and carries the union as its group."""
    spec = the_spec(doors.first_answer(WDI, "European Union", "France"))
    eu_members = _registry_members(EU)

    assert subject_reading(WDI, EU) != [EU]
    assert FRA in eu_members
    assert bound(spec) == {_SUBJECT: eu_members}
    served = group(spec)
    assert served is not None
    assert served["ref"] == EU


def test_a_continents_adjective_wording_binds_its_members(doors: Doors) -> None:
    """ "African countries" is a wording of Africa that names its members, so it binds
    Africa's member countries."""
    spec = the_spec(doors.first_answer(WDI, "African countries"))

    assert bound(spec) == {_SUBJECT: _AFRICAS_MEMBERS}


def test_a_year_no_place_of_a_set_holds_answers_as_its_members_do(doors: Doors) -> None:
    """Neither `africa` nor any member holds the series in the year asked for. The answer
    is the one the members named one by one get."""
    members = [LABEL[dcid] for dcid in _AFRICAS_MEMBERS]
    assert held_observations(WHO, {_SUBJECT: [AFRICA, *_AFRICAS_MEMBERS]}, NO_YEAR) == 0

    region = doors.first_answer(WHO, "Africa", year=NO_YEAR)

    assert no_data_reason(region) == no_data_reason(doors.first_answer(WHO, *members, year=NO_YEAR))


def test_a_regions_members_alone_name_the_region(doors: Doors) -> None:
    """A stored definition binding Africa's members states no group, and answers with the same
    `spec_id` and with Africa as the group its members name."""
    identity = doors.identity(WDI, {_SUBJECT: _AFRICAS_MEMBERS})

    again = check_posted(doors, WDI, identity)

    groups = again.resolved.entity_groups
    assert groups is not None
    assert (groups[_SUBJECT].ref, groups[_SUBJECT].label) == (AFRICA, LABEL[AFRICA])


def test_a_group_whose_members_differ_from_the_graphs_is_dropped(doors: Doors) -> None:
    """Africa's group is posted beside all but one of Africa's members. The resubmit answers
    for the dcids posted and drops the group."""
    identity = doors.identity(WDI, {_SUBJECT: _AFRICAS_MEMBERS[:-1]})
    posted = {_SUBJECT: EntityGroup(ref=AFRICA, label=LABEL[AFRICA])}

    again = check_posted(doors, WDI, identity, posted)

    assert again.resolved.entity_groups is None


def test_a_regions_node_posted_with_its_group_is_read_at_the_node(doors: Doors) -> None:
    """`africa` is posted with Africa's group beside it. The role binds one dcid, which
    differs from Africa's members, so the group is dropped and the answer is the node's observations."""
    identity = doors.identity(WHO, {_SUBJECT: [AFRICA]})
    posted = {_SUBJECT: EntityGroup(ref=AFRICA, label=LABEL[AFRICA])}

    again = check_posted(doors, WHO, identity, posted)

    assert again.resolved.entity_groups is None


# Two countries the resolver offers for "Congo". The world's graph holds them only in the
# tests that name Congo, since the resolver's African Union counts both among its members.
_CONGOS = ("country/COD", "country/COG")


def _option(response: ResolveResponse, dcid: str) -> ParsedPart:
    """The one part of the option of an `entity_ambiguous` answer that picks `dcid`."""
    (part,) = response.parts
    assert part.status == "no_data", part.status
    assert part.no_data.reason == "entity_ambiguous"
    (query_part,) = [
        option.data_query.parts[0]
        for option in part.no_data.options
        if any(entity.dcid == dcid for entity in option.data_query.parts[0].entities or ())
    ]
    return query_part


@pytest.mark.parametrize(
    ("africa", "echoed", "places"),
    [
        pytest.param(
            members("Africa"),
            ("Africa", None, True),
            _AFRICAS_MEMBERS,
            id="flag",
        ),
        pytest.param(
            ParsedEntity(text="African nations"),
            ("African nations", None, False),
            _AFRICAS_MEMBERS,
            id="alias-row-declaring-members",
        ),
        pytest.param(
            ParsedEntity(text="Africa"),
            ("Africa", AFRICA, False),
            [AFRICA],
            id="whole",
        ),
    ],
)
def test_an_option_posted_back_keeps_the_reading_of_each_set(
    monkeypatch: pytest.MonkeyPatch,
    africa: ParsedEntity,
    echoed: tuple[str, str | None, bool],
    places: list[str],
) -> None:
    """Africa beside the ambiguous "Congo": the answer is `entity_ambiguous`, and each of
    its options states `members` where the part asked for Africa's members and leaves out
    the flag where it did not. A set read as its members, by the flag or through an alias
    row that declares its text names members, is echoed unpinned, and Africa read whole is
    pinned to its node. Posted back with Congo picked, the part binds what the same request
    with the pick in hand binds, under the same definition."""
    for dcid in _CONGOS:
        monkeypatch.setitem(world.NODES, dcid, {"label": dcid, "type": "Country", "arcs": {}})
    doors = Doors(monkeypatch)
    monkeypatch.setitem(
        entity_resolver.QUERY_ALIASES,
        "african nations",
        QueryAlias(name="Africa", members=True),
    )
    assert subject_reading(WHO, AFRICA) == [AFRICA]
    picked = ParsedEntity(text="Congo", dcid=_CONGOS[0])

    query_part = _option(doors.first_answer(WHO, africa, "Congo"), _CONGOS[0])

    entity = query_part.entities[0]
    assert (entity.text, entity.dcid, bool(entity.members)) == echoed
    again = the_spec(doors.post(query_part))
    direct = the_spec(doors.first_answer(WHO, africa, picked))
    assert bound(again) == bound(direct) == {_SUBJECT: sorted([*places, _CONGOS[0]])}
    assert again.spec_id == direct.spec_id
