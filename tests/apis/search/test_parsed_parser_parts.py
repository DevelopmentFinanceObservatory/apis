"""Pins how the parsed door reads a request the parser service read from a raw_text query,
so it reaches the engine state the raw-text door's extraction of the same query reaches:
an unplaced party class stays in the measure (`parser_parts._unplaced`), a group named as a
party of its side reads as the total the source publishes for it (`parser_parts._reads_whole`),
and a role is stated only where the query words one (`role_text.states_direction`).

Each request is the parser service's recorded reply for the corpus case it names."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time
from pathlib import Path

import pytest

from dfo_apis.search.models.request import ParsedInput, ParsedPart, ResolveRequest
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.reading.words.role_text import parsed_role_query, role_contradicted
from dfo_apis.search.render.parts.departures import departure_text
from dfo_apis.search.runtime.clients.parser_contract import Target, to_parsed
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.v2.answer.request_map import ask_body, to_resolve_request
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    Ambiguous,
    Entity,
    Group,
    NotFound,
    Resolved,
)
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.corrections import read_parser_query
from search.engine.entry.interpreted import InterpretedPart, InterpretedRequest, finished_region
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parser_parts import (
    parser_name_corrections,
    read_parser_parts,
    with_sectors_read_as_places,
)
from search.engine.entry.sector_words import sectors_named
from search.engine.region import result
from search.engine.region.result import RegionResult, with_dropped_open_roles
from tests.apis.search.support._assemble_fixtures import make_spec
from tests.apis.search.support._reading import reader_of
from tests.fixtures import FakeGraph, make_resolver

# The parser service's whole replies, each with the query it read.
_REPLIES = Path(__file__).parents[2] / "fixtures" / "parser_replies"

_COUNTRY = Entity(dcid="country/GHA", name="Ghana", kind="country", graph_types=("Country",))
_KENYA = Entity(dcid="country/KEN", name="Kenya", kind="country", graph_types=("Country",))
_IDA = Entity(
    dcid="InternationalDevelopmentAssociation",
    name="International Development Association",
    kind="organisation",
    graph_types=("Organization",),
)
_MEMBERS = (
    Entity(dcid="country/FRA", name="France", kind="country", graph_types=("Country",)),
    Entity(dcid="country/DEU", name="Germany", kind="country", graph_types=("Country",)),
)
_DAC = Group(members=_MEMBERS, entity=None, dcid="groups/OECD.DAC", label="DAC")
_EU = Group(members=_MEMBERS, entity=None, dcid="EuropeanUnion", label="European Union")


class _Resolver:
    """Answers each text from `answers`, recording the texts of each call."""

    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers
        self.calls: list[list[str]] = []

    async def resolve(self, texts, **_: object):
        self.calls.append(list(texts))
        return [self.answers[text] for text in texts]


def _request(query: str, part: dict) -> ParsedInput:
    return ParsedInput.model_validate(
        {"kind": "parsed", "raw_query": query, "user_message": query, "parts": [part]}
    )


def _read(request: ParsedInput, resolver: _Resolver | EntityResolver) -> list[ParsedPart]:
    query = request.raw_query or ""
    return asyncio.run(
        read_parser_parts(
            read_parser_query(request.parts, query=query).parts,
            query=query,
            resolver=resolver,  # ty: ignore[invalid-argument-type]
            deadline=time.monotonic() + 5,
        )
    )


@pytest.mark.parametrize(
    ("words", "role"),
    [
        ("multilateral creditors", "origin"),
        ("commercial banks", "origin"),
        ("commercial creditors", "origin"),
        ("bilateral lenders", "origin"),
        ("private creditors", "origin"),
        ("creditors", "origin"),
        ("debtors", "destination"),
        ("all debtors", "destination"),
    ],
)
def test_a_party_class_with_no_place_stays_in_the_measure(words, role) -> None:
    measure = f"debt service to {words}"
    request = _request(
        f"Ghana {measure}",
        {
            "variable_text": "debt service",
            "entities": [
                {"text": "Ghana", "role_text": "destination"},
                {"text": words, "role_text": role},
            ],
        },
    )
    (part,) = _read(request, make_resolver(FakeGraph()))
    assert part.variable_text == measure
    assert [(e.text, e.role_text) for e in part.entities or ()] == [("Ghana", "destination")]


@pytest.mark.parametrize(
    ("words", "role", "read"),
    [
        ("Sub-Saharan African debtors", "debtor", "Sub-Saharan African countries"),
        ("Latin American borrowers", "destination", "Latin American countries"),
        ("Asian recipients", "destination", "Asian countries"),
        ("African debtor countries", "destination", "African countries"),
        ("every African borrower", "destination", "every African country"),
        ("borrowers in Africa", "destination", "countries in Africa"),
        ("European funders", "origin", "European countries"),
        ("LDC debtors", "destination", "LDC countries"),
        ("G7 borrowers", "destination", "G7 countries"),
        ("low-income debtors", "destination", "low-income countries"),
        ("all low-income debtors", "destination", "all low-income countries"),
        # The resolver knows these words as written.
        ("Asian creditors", "origin", None),
        # A noun of the other side.
        ("Asian creditors", "destination", None),
        ("Asian borrowers", "origin", None),
        # Another word narrows the place.
        ("low-income African debtors", "destination", None),
        ("debtors among low-income countries in Africa", "destination", None),
        ("Japanese multilateral creditors", "origin", None),
        # One party of a region, or the parties of one country.
        ("African borrower", "destination", None),
        ("Kenyan borrowers", "destination", None),
        ("Japanese lenders", "origin", None),
        ("Kenyan banks", "destination", None),
        # Every party of the side.
        ("official donors", "origin", None),
        ("recipients", "destination", None),
    ],
)
def test_a_party_class_that_names_a_place_or_a_side_stays_an_entity(words, role, read) -> None:
    """The words never join the measure. The parties of a region or group on their own side
    resolve as its countries, in the words the question wrote, and any other class keeps its
    words alone."""
    request = _request(
        f"external debt of {words}",
        {
            "variable_text": "external debt",
            "entities": [{"text": words, "role_text": role, "members": True}],
        },
    )
    (part,) = _read(request, make_resolver(FakeGraph()))
    assert part.variable_text == "external debt"
    (entity,) = part.entities or ()
    assert (entity.text, entity.name) == (words, read)
    assert (entity.role_text, entity.members) == (role, True)


def test_a_region_named_two_ways_in_a_part_is_one_set() -> None:
    """The recipients read as the countries the part already names, under that row's words, so
    the part keeps one text for the set and the door takes it."""
    request = _request(
        "flows from African countries to African recipients",
        {
            "variable_text": "flows",
            "entities": [
                {"text": "African countries", "role_text": "origin"},
                {"text": "African recipients", "role_text": "destination"},
            ],
        },
    )
    parts = _read(request, make_resolver(FakeGraph()))
    (read,) = interpret_parts(parts, pointer_prefixes=["/input/parts/0"]).parts
    roles = read.entity_roles["African countries"]
    assert [role.axis for role in roles] == ["origin", "destination"]


def _entity(text: str, role: str | None = None, *, members: bool = False, **more: object) -> dict:
    return {"text": text, "role_text": role, "members": members, **more}


_KENYA_ROW = _entity("Kenya", members=True)
_SPARED = _entity("Kenya", "to", excluded=True)


@pytest.mark.parametrize(
    ("entities", "open_roles", "kept", "opened"),
    [
        pytest.param([_entity("all countries", members=True)], None, [], None, id="every-place"),
        pytest.param([_entity("countries", members=True)], None, [], None, id="no-quantifier"),
        pytest.param(
            [_entity("all countries", "from", members=True)], None, [], ["origin"], id="from-each"
        ),
        pytest.param(
            [_entity("all countries", "to")], None, [], None, id="one-figure-opens-no-side"
        ),
        pytest.param(
            [_entity("all donor countries", members=True)],
            None,
            ["all donor countries"],
            None,
            id="a-role-word-on-no-side",
        ),
        pytest.param(
            [_entity("all donors", "from", members=True), _entity("all countries", "to")],
            None,
            ["all donors"],
            None,
            id="a-role-word-on-its-side",
        ),
        pytest.param(
            [_entity("France", "from"), _entity("all donors", "to", members=True)],
            None,
            ["France", "all donors"],
            None,
            id="a-role-word-on-the-other-side",
        ),
        pytest.param(
            [_entity("all donors", "from")],
            None,
            ["all donors"],
            None,
            id="a-role-word-for-one-figure",
        ),
        pytest.param([_entity("world")], ["destination"], [], ["destination"], id="world-sideless"),
        pytest.param([_entity("World", members=True)], None, [], None, id="world-by-country"),
        pytest.param([_entity("World")], None, ["World"], None, id="world-total"),
        pytest.param(
            [_entity("World", "to")], ["origin"], ["World"], ["origin"], id="world-on-its-side"
        ),
        pytest.param(
            [_entity("all low income countries", members=True)],
            None,
            ["all low income countries"],
            None,
            id="narrowed",
        ),
        pytest.param(
            [_KENYA_ROW, _entity("all countries", members=True)],
            None,
            ["Kenya", "all countries"],
            None,
            id="beside-a-place",
        ),
        pytest.param(
            [_entity("Kenya", "to"), _entity("place")],
            None,
            ["Kenya", "place"],
            None,
            id="sideless-beside-a-place-on-a-side",
        ),
        pytest.param(
            [_entity("Kenya"), _entity("all countries", "to", members=True)],
            None,
            ["Kenya", "all countries"],
            None,
            id="on-a-side-beside-a-sideless-place",
        ),
        pytest.param(
            [_entity("Kenya", "from"), _entity("all countries", "to", members=True)],
            None,
            ["Kenya"],
            ["destination"],
            id="on-the-other-side-of-a-place",
        ),
        pytest.param(
            [_entity("all countries", "to", members=True), _SPARED],
            None,
            ["Kenya"],
            ["destination"],
            id="less-an-excluded-place",
        ),
    ],
)
def test_a_whole_set_posted_as_an_entity_opens_its_side(entities, open_roles, kept, opened) -> None:
    """The parser posts the words of a question about every country, or the World, as an
    entity on some wordings and only the part's members on others. Both read as the open
    scope; the World of one figure, a narrowed set, a set named by a role word and a set
    beside a place stay."""
    request = _request(
        "GDP", {"variable_text": "GDP", "entities": entities, "open_roles": open_roles}
    )
    answers = {entity["text"]: Resolved(_COUNTRY) for entity in entities}
    (part,) = _read(request, _Resolver(answers))
    assert [entity.text for entity in part.entities or ()] == kept
    assert part.open_roles == opened
    assert part.variable_text == "GDP"


@pytest.mark.parametrize(
    ("query", "members", "entities", "kept", "opened"),
    [
        ("exports by recipient", ["destination"], [("destination", None)], [], ["recipient"]),
        ("exports by recipient", ["destination"], [("place", "destination")], [], ["recipient"]),
        (
            "aid to Kenya by donor",
            ["origin"],
            [("Kenya", "destination"), ("origin", "origin")],
            ["Kenya"],
            ["donor"],
        ),
        (
            "exports of Kenya and every recipient",
            ["destination"],
            [("Kenya", None), ("destination", None)],
            ["Kenya", "destination"],
            ["recipient"],
        ),
        ("exports to a destination", [], [("destination", None)], ["destination"], None),
        (
            "aid from recipient countries to each recipient",
            ["destination"],
            [("destination", "origin")],
            ["destination"],
            ["recipient"],
        ),
        (
            "GDP by country of origin and aid of every donor",
            ["origin"],
            [("origin", None)],
            [],
            ["origin"],
        ),
        ("GDP and aid of every donor", ["origin"], [("origin", None)], [], ["donor"]),
        ("GDP and aid from all donors", ["origin"], [("origin", None)], [], ["donor"]),
    ],
    ids=[
        "open-side",
        "place-on-an-open-side",
        "beside-a-place-on-the-other-side",
        "beside-a-place-with-no-side",
        "a-side-not-asked-for",
        "on-the-other-side",
        "another-word-for-the-side-in-several-parts",
        "one-word-for-the-givers-of-several-parts",
        "all-of-the-givers-of-several-parts",
    ],
)
def test_an_axis_word_posted_as_an_entity_leaves_only_a_side_the_part_opens(
    query, members, entities, kept, opened
) -> None:
    """The parser writes its own word for a side where the question names no place. The word
    leaves where the open side asks for the same places. It stays, and the part refuses, where a
    named place would answer in its place, or where the part does not ask for that side."""
    measures = ["GDP", "aid"] if query.startswith("GDP") else ["aid"]
    reply = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [{"measure": measure, "members": members} for measure in measures],
            "entities": [{"text": text, "role": role} for text, role in entities],
        }
    )
    answers = {"Kenya": Resolved(_KENYA), "destination": NotFound(), "origin": NotFound()}
    for part in _read(to_parsed(reply, query=query), _Resolver(answers)):
        assert [entity.text for entity in part.entities or ()] == kept
        assert part.open_roles == opened


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize(
    ("reply", "opened", "refusals"),
    [
        ("gdp_and_aid_donor", [["donor"], ["donor"]], 2),
        ("gdp_donor", [["donor"]], 1),
        ("economy_by_donor", [["donor"]], 1),
        ("exports", [None], 0),
        ("debt", [["destination"], None], 0),
    ],
)
def test_a_series_that_marks_no_givers_refuses_a_part_that_asks_for_them_alone(
    reply, opened, refusals
) -> None:
    """Over the parser service's recorded replies: "GDP and aid of every donor" opens the giving
    side of both parts, "GDP of every donor" of its one, and the other two ask for no givers. An
    answer that marks no side refuses for the word, and its restatement, posted back without the
    query on either door, refuses the same. The repost hands the binder the sides and
    phrases the question did, so it elects the same series. An answer whose data has sides opens
    none it was not asked for, and states no word."""
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    parts = _read(request, _Resolver({}))
    assert [part.open_roles for part in parts] == opened

    read = interpret_parts(
        parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        query=query,
        reader=reader_of(query),
    )
    ended = [_answered(read, part, role="observationAbout") for part in read.parts]
    givers = [region.unmarked_givers for region in ended]
    assert [word for word in givers if word] == ["donors"] * refusals

    restated = ParsedInput(
        kind="parsed", parts=[part for region in ended if (part := region.restatement)]
    )
    v2 = to_resolve_request(ask_body(restated)).input
    assert isinstance(v2, ParsedInput)
    for posted in (restated, v2):
        repost = interpret_parts(
            posted.parts,
            pointer_prefixes=[f"/input/parts/{i}" for i in range(len(posted.parts))],
            query=posted.raw_query or "",
        )
        again = [_answered(repost, part, role="observationAbout") for part in repost.parts]
        assert [region.unmarked_givers for region in again] == givers
        assert list(map(_asked_of_the_binder, repost.parts)) == list(
            map(_asked_of_the_binder, read.parts)
        )

    sided = [_answered(read, part, role="donor").restatement for part in read.parts]
    assert [part and (part.open_roles, part.qualifiers) for part in sided] == [
        (roles, []) for roles in opened
    ]


_NOT_MARKED = "This data doesn't mark which places are"
_NAMED = "The figures cover the places in the question."
_UNNAMED = 'For donors alone, name a group such as "DAC countries".'


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize(
    ("query", "part", "status", "note", "again"),
    [
        ("GDP of all countries by donor", {"open_roles": ["donor"]}, "definite", _NAMED, _UNNAMED),
        ("GDP of all countries, of every donor", {}, "definite", _NAMED, _UNNAMED),
        ("GDP worldwide by donor", {}, "definite", _NAMED, _UNNAMED),
        ("GDP of every recipient country by donor", {}, "definite", _NAMED, _UNNAMED),
        ("GDP of every donor country", {}, "no_data", None, None),
        ("GDP of all donors", {}, "no_data", None, None),
        ("GDP of all the donors", {}, "no_data", None, None),
        # Their total, of which every place's figure is more than a part.
        ("government debt owed to all creditors", {}, "definite", "", ""),
        ("health spending from all donors", {}, "definite", _UNNAMED, _UNNAMED),
        ("health spending from all the donors", {}, "definite", _UNNAMED, _UNNAMED),
        (
            "health spending from all donors",
            {"open_roles": ["donor"]},
            "definite",
            _UNNAMED,
            _UNNAMED,
        ),
        ("health spending from all donors, by donor", {}, "definite", _UNNAMED, _UNNAMED),
        ("government debt of countries by creditor", {}, "definite", _NAMED, ""),
        ("government debt across countries by creditor", {}, "definite", _NAMED, ""),
        ("which countries have the highest debt by creditor", {}, "definite", _NAMED, ""),
        # A named place needs no such step.
        (
            "government debt of Kenya and Ghana by country and creditor",
            {"entities": [{"text": "Kenya"}, {"text": "Ghana"}]},
            "definite",
            _NAMED,
            _NAMED,
        ),
    ],
)
def test_a_question_that_names_every_place_or_every_giver_as_one_answers(
    query, part, status, note, again
) -> None:
    """The parser drops "all countries" from the entities. The restatement cannot name them, so
    it asks for the donors as one, and answers the same places with a note."""
    (posted,) = _request(query, {"variable_text": "GDP", **part}).parts
    read = interpret_parts(
        [posted], pointer_prefixes=["/input/parts/0"], query=query, reader=reader_of(query)
    )
    answer = _answered(read, read.parts[0], role="observationAbout")
    assert (answer.status, _note_of(answer)) == (status, note)

    assert answer.restatement is not None
    repost = interpret_parts([answer.restatement], pointer_prefixes=["/input/parts/0"])
    assert repost.parts[0].open_axes == read.parts[0].open_axes
    reposted = _answered(repost, repost.parts[0], role="observationAbout")
    assert (reposted.status, _note_of(reposted)) == (status, again)


def _note_of(region: RegionResult) -> str | None:
    """What the note on the givers of `region` says of its places, "" where it says nothing."""
    notes = [
        text
        for fact in region.departure_facts.values()
        if _NOT_MARKED in (text := departure_text(fact, family=None, shows_data=True))
    ]
    return " ".join(notes[0].split(". ", 2)[2:]) if notes else None


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize(
    ("reply", "outcomes"),
    [
        ("debt_and_gdp_creditors", ["creditors noted"]),
        ("health_and_gdp_donors", ["donors noted", "donors noted"]),
        ("gdp_and_aid_donor", ["refused", "refused"]),
        # The phrase "all donors" leaves out the question's "from".
        ("gdp_and_health_donors", ["donors noted", "donors noted"]),
        # A word for givers is enough, in no closed form.
        ("which_donors_highest_gdp", ["donors noted"]),
        ("top_10_donors_by_gdp", ["donors noted"]),
        ("gdp_of_the_largest_donors", ["donors noted"]),
        ("gdp_of_the_donors", ["donors noted"]),
        ("gdp_of_donors", ["donors noted"]),
        # The debtors are the places.
        ("debt_by_debtor_and_creditor", ["creditors noted"]),
        # Each part's own word.
        ("debt_by_creditor_and_gdp_by_donor", ["creditors noted", "donors noted"]),
        # No part has the donors.
        ("gdp_and_population_donor", ["donors noted", "donors noted"]),
        ("gdp_and_population_by_donor", ["donors noted", "donors noted"]),
        ("gdp_and_population_every_donor", ["donors noted", "donors noted"]),
        ("kenya_population_and_ghana_gdp_donor", ["donors noted", "donors noted"]),
        # The aid names its donor.
        ("france_aid_and_gdp_donor", ["plain", "donors noted"]),
    ],
)
def test_a_question_with_a_word_for_givers_notes_them_on_either_read(reply, outcomes) -> None:
    """Over the parser service's recorded replies. Each part answers with the note, also when
    posted back, unless it names its giver. It refuses only where the part itself asks for a
    figure of each, in words the question does not use another way."""
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    # The first reply reads "creditors" and "GDP" as lenders, which name no lender.
    lenders = ["creditors", "GDP", "debtor", "creditor"]
    names = {"France": Resolved(_MEMBERS[0])} | dict.fromkeys(lenders, NotFound())
    parts = _read(request, _Resolver(names))
    read = interpret_parts(
        parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        query=query,
        reader=reader_of(query),
    )
    ended = [_answered(read, part, role="observationAbout") for part in read.parts]
    assert list(map(_outcome, ended)) == outcomes

    restated = [region.restatement for region in ended if region.restatement is not None]
    repost = interpret_parts(
        restated, pointer_prefixes=[f"/input/parts/{i}" for i in range(len(restated))]
    )
    again = [_answered(repost, part, role="observationAbout") for part in repost.parts]
    assert list(map(_outcome, again)) == outcomes


_KENYA_PART = {"variable_text": "population", "entities": [{"text": "Kenya"}]}
_ALL_DONORS = {"variable_text": "GDP", "qualifiers": ["all donors"]}


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize(
    ("query", "parts", "outcomes"),
    [
        # The parser gives the donors to no part, so the parts that name no place note them.
        (
            "population of Kenya and GDP by donor",
            [_KENYA_PART, {"variable_text": "GDP"}],
            ["plain", "donors noted"],
        ),
        # One phrase, in the question twice after different words.
        (
            "GDP of all donors and aid from all donors",
            [_ALL_DONORS, {**_ALL_DONORS, "variable_text": "aid"}],
            ["donors noted", "donors noted"],
        ),
    ],
)
def test_the_question_places_the_givers_of_its_parts(query, parts, outcomes) -> None:
    request = ParsedInput.model_validate(
        {"kind": "parsed", "raw_query": query, "user_message": query, "parts": parts}
    )
    read = interpret_parts(
        request.parts,
        pointer_prefixes=["/input/parts/0", "/input/parts/1"],
        query=query,
        reader=reader_of(query),
    )
    ended = [_answered(read, part, role="observationAbout") for part in read.parts]
    assert list(map(_outcome, ended)) == outcomes


def test_a_posted_phrase_that_names_some_givers_is_noted_and_restated_as_posted() -> None:
    part = {"variable_text": "GDP", "qualifiers": ["top 5 donors"]}
    (posted,) = _request("GDP", part).parts
    request = interpret_parts([posted], pointer_prefixes=["/input/parts/0"])
    answer = _answered(request, request.parts[0], role="observationAbout")
    assert _outcome(answer) == "donors noted"
    assert answer.restatement is not None
    assert answer.restatement.qualifiers == ["top 5 donors"]


def test_a_posted_phrase_that_leaves_givers_out_asks_for_none() -> None:
    part = {"variable_text": "GDP", "qualifiers": ["excluding multilateral donors"]}
    (posted,) = _request("GDP", part).parts
    (read,) = interpret_parts([posted], pointer_prefixes=["/input/parts/0"]).parts
    assert read.giving_role is None


def test_a_side_opened_with_no_word_for_givers_is_noted_in_general_terms() -> None:
    (posted,) = _request("GDP", {"variable_text": "GDP", "open_roles": ["origin"]}).parts
    request = interpret_parts([posted], pointer_prefixes=["/input/parts/0"])
    answer = _answered(request, request.parts[0], role="observationAbout")
    assert _outcome(answer) == "places of origin noted"


@pytest.mark.parametrize(
    ("reply", "opened"),
    [
        ("aid_by_donor", [["donor"]]),
        ("aid_per_donor", [["donor"]]),
        ("aid_by_donors", [["donor"]]),
        ("total_aid_by_donor", [["donor"]]),
        # The words may ask for the other part too, so the side opens by no word that refuses.
        ("population_and_total_aid_by_donor", [None, ["origin"]]),
        ("aid_by_donor_annually", [["donor"]]),
        ("aid_by_donor_chart", [["donor"]]),
        ("aid_across_donors", [["donor"]]),
        ("aid_across_the_donors", [["donor"]]),
        ("total_debt_of_kenya_by_creditors", [["creditor"]]),
        ("total_aid_in_2022_by_donors", [["donor"]]),
        ("total_aid_to_kenya_by_donors", [["donor"]]),
        # The total is the GNI's.
        ("aid_given_by_donors_share_of_total_gni", [["donor"]]),
        # One amount is asked for, which the donors gave.
        ("how_much_aid_given_by_donors", [None]),
        ("total_aid_given_by_donors_to_kenya", [None]),
        # The receiving side follows the same rule.
        ("total_aid_by_recipients", [["recipient"]]),
        ("total_aid_in_2022_by_recipient_countries", [["recipient"]]),
        ("total_aid_received_by_recipient_countries", [None]),
        # Each part stands at its own words.
        ("food_aid_by_donor_and_total_aid", [["origin"], None]),
        (
            "climate_finance_by_donor_and_by_recipient",
            [["donor", "destination"], ["recipient"]],
        ),
        # The first part names its giver.
        ("france_aid_and_gdp_donor", [None, ["origin"]]),
        ("total_aid_not_by_donor", [None]),
        ("total_aid_not_by_recipient", [None]),
    ],
)
def test_a_side_the_parser_left_closed_opens_where_the_query_lists_its_members(
    reply, opened
) -> None:
    """Over the parser service's recorded replies, whose answer would else be the one total of
    the DAC countries."""
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    reading = read_parser_query(request.parts, query=query)
    assert [part.open_roles for part in reading.parts] == opened


@pytest.mark.parametrize(
    ("reply", "departs"),
    [
        ("climate_finance_every_donor", [True, True]),
        # "From all donors" asks for the total.
        ("climate_finance_all_donors", [False, False]),
        ("climate_finance_per_donor", [True, True]),
    ],
)
def test_the_world_total_departs_only_where_it_was_asked_by_donor(
    monkeypatch, reply, departs
) -> None:
    """Over the parser service's recorded replies, each answered with the World alone by a series
    of what the places provide, then posted back."""
    monkeypatch.setattr(result, "places_give", lambda _spec, _role: "all")
    monkeypatch.setattr(result, "_one_total", lambda _spec: True)
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    parts = read_parser_query(request.parts, query=query).parts
    read = interpret_parts(
        parts, pointer_prefixes=["/input/parts/0"], query=query, reader=reader_of(query)
    )
    answer = _answered(read, read.parts[0], role="observationAbout")
    assert answer.restatement is not None
    repost = interpret_parts([answer.restatement], pointer_prefixes=["/input/parts/0"])
    again = _answered(repost, repost.parts[0], role="observationAbout")
    for region, departed in zip((answer, again), departs, strict=True):
        assert region.status == "definite"
        assert [(f.code, f.places) for f in region.departure_facts.values()] == (
            [("breakdown_not_applied", None)] if departed else []
        )


@pytest.mark.parametrize(
    ("reply", "departs"),
    [
        ("climate_finance_by_recipient", [["destination"]]),
        ("climate_finance_by_country", [["destination"]]),
        ("climate_finance_by_donor_and_by_recipient", [["origin"], ["destination"]]),
        ("total_aid_in_2022_by_recipient_countries", [["destination"]]),
        # These ask for the total.
        ("total_aid_received_by_recipient_countries", [[]]),
        ("climate_finance_to_all_recipients", [[]]),
        ("climate_finance_to_all_countries", [[]]),
    ],
)
def test_the_world_total_departs_only_where_it_was_asked_by_recipient(
    monkeypatch, reply, departs
) -> None:
    """Over the parser service's recorded replies, each answered with the World alone by a series
    of what the places provide. A part posted back asks for what it asked for."""
    monkeypatch.setattr(result, "places_give", lambda _spec, _role: "all")
    monkeypatch.setattr(result, "_one_total", lambda _spec: True)
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    parts = read_parser_query(request.parts, query=query).parts
    read = interpret_parts(
        parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        query=query,
        reader=reader_of(query),
    )
    answers = [_answered(read, part, role="observationAbout") for part in read.parts]
    asked = [[fact.over for fact in a.departure_facts.values()] for a in answers]
    assert asked == departs
    for answer, sides in zip(answers, departs, strict=True):
        assert answer.restatement is not None
        repost = interpret_parts([answer.restatement], pointer_prefixes=["/input/parts/0"])
        again = _answered(repost, repost.parts[0], role="observationAbout")
        over = [fact.over for fact in again.departure_facts.values()]
        assert ("destination" in over) == ("destination" in sides)


def test_a_part_that_names_its_receiver_opens_no_receiving_side() -> None:
    """The open side would refuse the part, whose place is bound on it."""
    part = {"variable_text": "aid", "entities": [_entity("Kenya", "to")]}
    query = "aid to Kenya by recipient"
    (read,) = read_parser_query(_request(query, part).parts, query=query).parts
    assert read.open_roles is None


def _outcome(region: RegionResult) -> str:
    if region.unmarked_givers is not None:
        return "refused"
    asked = [fact.asked for fact in region.departure_facts.values()]
    return f"{asked[0]} noted" if asked else "plain"


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize(
    "reply",
    [
        "world_gdp_by_donor",
        "world_exports_by_donor",
        "gdp_of_the_world_each_donor",
        "gdp_by_donor_worldwide",
    ],
)
def test_the_world_by_donor_answers_for_every_place_with_a_note(reply) -> None:
    """Over the parser service's recorded replies: the World leaves the part as every place, and
    the part still says the question named it. Data with no givers answers and notes them, and
    the restatement, posted back on either door, answers the same places."""
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    reading = read_parser_query(request.parts, query=query)
    assert [part.entities for part in reading.parts] == [None]
    read = interpret_parts(
        reading.parts,
        pointer_prefixes=["/input/parts/0"],
        query=query,
        reader=dataclasses.replace(reader_of(query), reading=reading),
    )
    answer = _answered(read, read.parts[0], role="observationAbout")
    assert (answer.status, answer.unmarked_givers) == ("definite", None)
    assert _note_of(answer) == _NAMED

    assert answer.restatement is not None
    restated = ParsedInput(kind="parsed", parts=[answer.restatement])
    v2 = to_resolve_request(ask_body(restated)).input
    assert isinstance(v2, ParsedInput)
    for posted in (restated, v2):
        repost = interpret_parts(posted.parts, pointer_prefixes=["/input/parts/0"])
        assert repost.parts[0].open_axes == read.parts[0].open_axes
        again = _answered(repost, repost.parts[0], role="observationAbout")
        assert (again.status, _note_of(again)) == ("definite", _UNNAMED)


def test_only_a_part_whose_entity_named_every_place_says_so() -> None:
    """Another part's World, one figure's World and the contract's own "place" do not count."""
    parts = [
        ParsedPart.model_validate({"variable_text": text, "open_roles": roles, "entities": named})
        for text, roles, named in (
            ("GDP", ["origin"], [{"text": "Kenya", "role_text": "to"}]),
            ("exports", ["origin"], [{"text": "World"}]),
            ("population", None, [{"text": "World"}]),
            ("aid", ["origin"], [{"text": "place"}]),
        )
    ]
    reading = read_parser_query(parts, query="GDP, exports, population and aid of every donor")
    assert reading.every_place == {1}


def test_a_word_for_donors_alone_is_applied_where_the_answer_lists_them() -> None:
    """The parser posts "donor" as a phrase of "food aid by donor and total aid", whose first
    part lists its donors."""
    recorded = json.loads((_REPLIES / "food_aid_by_donor_and_total_aid.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    parts = read_parser_query(request.parts, query=query).parts
    read = interpret_parts(
        parts, pointer_prefixes=["/parts/0", "/parts/1"], query=query, reader=reader_of(query)
    )
    assert [part.by_giver for part in read.parts] == [True, False]
    listed = _answered(read, read.parts[0], role="financingProvider")
    unlisted = dataclasses.replace(read.parts[0], open_axes=frozenset())
    total = _answered(read, unlisted, role="financingProvider")
    asked = [[f.asked for f in region.departure_facts.values()] for region in (listed, total)]
    assert ["donor" in words for words in asked] == [False, True]


# How the bind reads "provider", the word `/v2` has for every giver but a creditor.
_ANY_GIVER = "provider or donor"


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize("one_total", [False, True], ids=["places", "one-total"])
@pytest.mark.parametrize("role", ["observationAbout", "financingProvider"])
@pytest.mark.parametrize(
    ("reply", "bound_by", "bound_on_v2_by"),
    [
        (
            "health_spending_by_donor",
            ["health spending by donor"],
            [f"health spending by {_ANY_GIVER}"],
        ),
        (
            "government_debt_by_creditor",
            ["government debt by creditor"],
            ["government debt by creditor"],
        ),
        (
            "climate_finance_per_donor",
            ["climate finance by donor"],
            [f"climate finance by {_ANY_GIVER}"],
        ),
        (
            "climate_finance_all_donors",
            ["climate finance by donor"],
            [f"climate finance by {_ANY_GIVER}"],
        ),
        (
            "climate_finance_by_recipient",
            ["climate finance by recipient"],
            ["climate finance by recipient"],
        ),
        (
            "gdp_and_aid_donor",
            ["GDP by donor", "aid by donor"],
            [f"GDP by {_ANY_GIVER}", f"aid by {_ANY_GIVER}"],
        ),
        # The parser gives the donors to neither part, or opens a side the question words for
        # the other part. `/v2` has no word for a side opened so.
        ("gdp_and_population_by_donor", ["GDP", "population"], None),
        (
            "climate_finance_by_donor_and_by_recipient",
            ["climate finance by donor", "climate finance by recipient"],
            None,
        ),
    ],
)
def test_a_restatement_posted_back_gives_the_outcome_of_its_question(
    monkeypatch, reply, bound_by, bound_on_v2_by, role, one_total
) -> None:
    """Over the parser service's recorded replies, each answered by data that marks the givers
    and by data that marks no side, with a figure for each place or the World alone. The repost
    has the status, open sides and departures of its question, and its bind reads the words for
    the sides, as each part of several does. So does the repost through `/v2`, whose word
    for givers other than creditors is "provider". A post cannot name every place, so how many places
    a note covers is left out."""

    def outcome(region: RegionResult) -> tuple:
        facts = region.departure_facts.values()
        return region.status, region.unmarked_givers, [(f.code, f.over) for f in facts]

    if one_total:
        monkeypatch.setattr(result, "places_give", lambda _spec, _role: "all")
        monkeypatch.setattr(result, "_one_total", lambda _spec: True)
    recorded = json.loads((_REPLIES / f"{reply}.json").read_text())
    query = recorded["parsed"]["raw_query"]
    request = to_parsed(Target.model_validate(recorded["target"]), query=query)
    parts = read_parser_query(request.parts, query=query).parts
    read = interpret_parts(
        parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        query=query,
        reader=reader_of(query),
    )
    assert [part.bind_query for part in read.parts] == bound_by
    for i, part in enumerate(read.parts):
        first = _answered(read, part, role=role)
        assert first.restatement is not None
        reposts = [(first.restatement, bound_by[i])]
        if bound_on_v2_by is not None:
            mapped = to_resolve_request(ask_body(ParsedInput(parts=[first.restatement])))
            assert isinstance(mapped, ResolveRequest)
            assert isinstance(mapped.input, ParsedInput)
            reposts.append((mapped.input.parts[0], bound_on_v2_by[i]))
        for restated, words in reposts:
            repost = interpret_parts([restated], pointer_prefixes=["/input/parts/0"])
            (posted,) = repost.parts
            assert outcome(_answered(repost, posted, role=role)) == outcome(first)
            assert (posted.open_axes, posted.bind_query) == (part.open_axes, words)


@pytest.mark.parametrize("role", ["provider", "Provider"])
def test_provider_is_bound_with_donor(role) -> None:
    part = ParsedPart(variable_text="health spending", open_roles=[role])
    (read,) = interpret_parts([part], pointer_prefixes=["/input/parts/0"]).parts
    assert read.bind_query == f"health spending by {_ANY_GIVER}"


def _asked_of_the_binder(part: InterpretedPart) -> tuple:
    """What `part` gives the election besides its measure and places."""
    return part.open_axes, part.bind_phrases, part.coded_qualifiers, part.measure_qualifiers


_WHOLE = EntityGroup(ref="DACOfficialDonors", label="Official Donors, Total", whole_of=["official"])


@pytest.mark.parametrize(
    ("phrase", "giver", "whole", "reported"),
    [
        ("from all donors", "DACOfficialDonors", True, False),
        ("from all donors", None, False, False),
        ("from all donors", "country/FRA", False, True),
        ("of every donor", "DACOfficialDonors", True, True),
        ("of every donor", None, False, True),
    ],
)
def test_a_phrase_for_donors_is_reported_where_the_answer_does_not_meet_it(
    phrase, giver, whole, reported
) -> None:
    """A client's phrase opens no side, so an answer by side lists no donor. The total over
    the donors meets a phrase for all of them, whether the answer binds it or leaves the side
    out."""
    part = ParsedPart(variable_text="aid", qualifiers=[phrase])
    read = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    (asked,) = read.parts
    assert (asked.open_axes, asked.bind_phrases) == (frozenset(), ())
    entities = {"recipient": ["country/KEN"], **({"financingProvider": [giver]} if giver else {})}
    groups = {"financingProvider": _WHOLE} if whole else None
    answer = _answered(read, asked, role="financingProvider", entities=entities, groups=groups)
    assert ("query_qualifier_dropped" in [w.code for w in answer.warnings]) is reported


@pytest.mark.usefixtures("subjects_declared")
@pytest.mark.parametrize(
    ("phrase", "refused"), [("from all donors", None), ("of every donor", "donors")]
)
def test_a_phrase_for_donors_is_noted_or_refused_where_the_data_has_no_side(
    phrase, refused
) -> None:
    """Health spending holds more than the donors' part of it, which the note on the total
    says. It has no figure of each donor's."""
    part = ParsedPart(variable_text="health spending", qualifiers=[phrase])
    read = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    answer = _answered(read, read.parts[0], role="observationAbout")
    assert answer.unmarked_givers == refused
    noted = [fact.asked for fact in answer.departure_facts.values()]
    assert noted == ([] if refused else ["donors"])


def _answered(
    request: InterpretedRequest,
    part: InterpretedPart,
    *,
    role: str,
    entities: dict[str, list[str]] | None = None,
    groups: dict[str, EntityGroup] | None = None,
) -> RegionResult:
    """The finished leg of `part`, answered by a series that declares `role` alone, at
    `entities`, read as `groups`, else at the places the part names, or for every place."""
    if entities is None and part.entities:
        entities = {role: [f"country/{name}" for name in part.entities]}
    spec = make_spec(sv_dcid="Count_Person", purpose_dcid="p", place_dcid="country/KEN")
    identity = spec.definition.identity.model_copy(update={"entities": entities or {}})
    definition = spec.definition.model_copy(update={"identity": identity})
    resolved = spec.resolved.model_copy(update={"entity_groups": groups})
    spec = spec.model_copy(update={"definition": definition, "resolved": resolved})
    region = RegionResult(
        variable_text=part.variable_text,
        status="definite",
        specs=(spec,),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        answered_roles=(role,),
    )
    region = with_dropped_open_roles(
        region,
        part.open_axes,
        giving_role=part.giving_role,
        every_place=part.every_place,
        each_giver=part.each_giver,
        by_giver=part.by_giver,
        by_receiver=part.by_receiver,
    )
    return finished_region(region, part, request=request)


def test_an_axis_word_beside_a_place_on_its_side_is_no_word_of_the_measure() -> None:
    """The word is the parser's, so the part keeps it as an entity, which refuses, and does not
    answer for Kenya alone under "aid destination"."""
    part = {
        "variable_text": "aid",
        "entities": [_entity("Kenya", "to"), _entity("destination", "to")],
    }
    answers = {"Kenya": Resolved(_KENYA), "destination": NotFound()}
    (read,) = _read(_request("aid to Kenya and every recipient", part), _Resolver(answers))
    assert read.variable_text == "aid"
    assert [e.text for e in read.entities or ()] == ["Kenya", "destination"]


def test_an_axis_word_posted_as_a_place_leaves_the_part_and_its_restatement() -> None:
    """The parser service's recorded reply names the recipients "destination", which no
    resolver finds. The part that lists them asks for them by its open side alone."""
    recorded = json.loads((_REPLIES / "debt.json").read_text())
    query = recorded["parsed"]["raw_query"]
    reply = Target.model_validate(recorded["target"])
    debt, _ = interpret_parts(
        read_parser_query(to_parsed(reply, query=query).parts, query=query).parts,
        pointer_prefixes=["/input/parts/0", "/input/parts/1"],
        reader=reader_of(query),
    ).parts
    assert (debt.entities, debt.open_axes) == ((), {"destination"})
    assert debt.restatement is not None
    assert (debt.restatement.entities, debt.restatement.open_roles) == (None, ["destination"])


def test_an_excluded_party_class_stays_an_entity() -> None:
    """A party class the query leaves out keeps its row, so the exclusion reads it as a
    stretch (`parsed_fields.parsed_exclusions`); it never joins the measure as a term."""
    words = "multilateral creditors"
    request = _request(
        f"Ghana debt service excluding {words}",
        {
            "variable_text": "debt service",
            "entities": [
                {"text": "Ghana", "role_text": "destination"},
                {"text": words, "role_text": "origin", "excluded": True},
            ],
        },
    )
    (part,) = _read(request, _Resolver({"Ghana": Resolved(_COUNTRY), words: NotFound()}))
    assert part == request.parts[0]


@pytest.mark.parametrize(
    ("words", "stays"), [("recipient code 236", True), ("donor 5", True), ("top 10 donors", False)]
)
def test_a_party_named_by_a_number_stays_an_entity(words, stays) -> None:
    """It names one party, so the part refuses it as a place."""
    entity = {"text": words, "role_text": "destination"}
    request = _request(f"Aid to {words}", {"variable_text": "aid", "entities": [entity]})
    (part,) = _read(request, _Resolver({words: NotFound()}))
    assert bool(part.entities) == stays


def test_a_misspelt_place_stays_an_entity() -> None:
    """A name the resolver offers a near match for is a place, and refuses as one."""
    request = _request(
        "debt service to Keyna",
        {"variable_text": "debt service", "entities": [{"text": "Keyna", "role_text": "origin"}]},
    )
    (part,) = _read(request, _Resolver({"Keyna": NotFound(near_matches=(_KENYA,))}))
    assert part == request.parts[0]


@pytest.mark.parametrize(
    ("query", "text", "group"),
    [
        ("Imputed multilateral ODA from DAC donors", "DAC", _DAC),
        ("Imputed multilateral ODA from EU members", "EU", _EU),
    ],
    ids=["dq-mls-006", "dq-mls-007"],
)
def test_a_group_a_member_noun_names_lists_its_members(query, text, group) -> None:
    """A plural member noun ("DAC donors", "EU members") lists the group's members, even
    where the source publishes the group's total."""
    request = _request(
        query,
        {
            "variable_text": "imputed multilateral ODA",
            "entities": [{"text": text, "role_text": "origin", "members": True}],
        },
    )
    (part,) = _read(request, _Resolver({text: group}))
    assert part == request.parts[0]
    (interpreted,) = interpret_parts([part], pointer_prefixes=["/input/parts/0"], query=query).parts
    assert text in interpreted.member_entities


@pytest.mark.parametrize(
    ("query", "part", "stated"),
    [
        (
            "World Bank IDA concessional flows to Kenya",
            {
                "variable_text": "concessional flows",
                "entities": [
                    {"text": "World Bank IDA", "role_text": "origin"},
                    {"text": "Kenya", "role_text": "destination"},
                ],
            },
            {"World Bank IDA": False, "Kenya": True},
        ),
        (
            "Ghana debt service to multilateral creditors",
            {
                "variable_text": "debt service to multilateral creditors",
                "entities": [{"text": "Ghana", "role_text": "destination"}],
            },
            {"Ghana": False},
        ),
        (
            "Imputed multilateral ODA from DAC donors",
            {
                "variable_text": "imputed multilateral ODA",
                "entities": [{"text": "DAC", "role_text": "origin"}],
            },
            {"DAC": True},
        ),
        (
            "World Bank debt service from Kenya to the IMF",
            {
                "variable_text": "debt service",
                "entities": [
                    {"text": "Kenya", "role_text": "destination"},
                    {"text": "IMF", "role_text": "origin"},
                ],
            },
            {"Kenya": True, "IMF": True},
        ),
        (
            "net flows on external debt for Kenya",
            {
                "variable_text": "net flows on external debt",
                "entities": [{"text": "Kenya", "role_text": "destination"}],
            },
            {"Kenya": True},
        ),
        (
            "ODA received by the Malawi government",
            {
                "variable_text": "ODA",
                "entities": [{"text": "Malawi", "role_text": "destination"}],
            },
            {"Malawi": True},
        ),
        (
            "external debt of Kenya",
            {
                "variable_text": "external debt",
                "entities": [{"text": "Kenya", "role_text": "destination"}],
            },
            {"Kenya": False},
        ),
    ],
    ids=["dq-crs-008", "dq-ids-009", "dq-mls-006", "dq-ids-066", "dq-ids-062", "by", "of"],
)
def test_a_parser_role_is_stated_only_where_the_query_words_it(query, part, stated) -> None:
    """A client's role text always states its direction; a role the parser read is stated
    only where a direction word stands beside the place's words."""
    (posted,) = _request(query, part).parts
    (read,) = interpret_parts(
        [posted], pointer_prefixes=["/input/parts/0"], reader=reader_of(query)
    ).parts
    (posted_by_client,) = interpret_parts([posted], pointer_prefixes=["/input/parts/0"]).parts
    roles = read.entity_roles
    assert {name: occurrences[0].stated for name, occurrences in roles.items()} == stated
    assert all(o.stated for os in posted_by_client.entity_roles.values() for o in os)


@pytest.mark.parametrize(
    ("unread", "qualifiers", "dropped"),
    [
        ("Kenya census", [], ["Kenya census"]),
        ("Kenya census", ["Kenya census 2019"], ["Kenya census 2019"]),
        ("IDS", ["AIDS programmes"], ["AIDS programmes", "IDS"]),
    ],
    ids=["disclosed", "held-by-a-qualifier", "inside-a-word"],
)
def test_a_source_the_parser_read_drops_is_disclosed(
    monkeypatch, unread, qualifiers, dropped
) -> None:
    """A source the query writes that no part reads (`source_scan.unread_posted_sources`)
    joins a parser-read part's dropped phrases, which warn as not applied, unless a phrase
    the part drops holds its words as whole words; a client's post scans nothing."""
    monkeypatch.setattr(parsed_entry, "unread_posted_sources", lambda *_, **__: (unread,))
    (part,) = _request(
        "Kenya census 2019",
        {"variable_text": "population", "entities": [{"text": "Kenya"}], "qualifiers": qualifiers},
    ).parts
    (read,) = interpret_parts(
        [part], pointer_prefixes=["/input/parts/0"], reader=reader_of("Kenya census 2019")
    ).parts
    (posted,) = interpret_parts([part], pointer_prefixes=["/input/parts/0"]).parts
    assert list(read.bind_phrases) == dropped
    assert list(posted.bind_phrases) == qualifiers


_GERMANY = Entity(dcid="country/DEU", name="Germany", kind="country", graph_types=("Country",))


@pytest.mark.parametrize(
    ("query", "answers", "corrections"),
    [
        (
            "GDP of Germny",
            {"Germany": Resolved(_GERMANY), "Germny": NotFound(near_matches=(_GERMANY,))},
            [("Germny", "country/DEU")],
        ),
        # The resolver lists "Deutschland" as Germany's own name: a translation corrects nothing.
        ("Deutschland GDP", {"Germany": Resolved(_GERMANY), "Deutschland": Resolved(_GERMANY)}, []),
        # Words that do not offer the entity are no words for it.
        ("GDP of Germny", {"Germany": Resolved(_GERMANY), "Germny": NotFound()}, []),
        # A name the query writes is its own words, and nothing is resolved.
        ("GDP of Germany", {}, []),
    ],
    ids=["misspelt", "translated", "no-near-match", "written"],
)
def test_a_name_the_parser_corrected_is_stated(query, answers, corrections) -> None:
    (part,) = _request(query, {"variable_text": "GDP", "entities": [{"text": "Germany"}]}).parts
    resolver = _Resolver(answers)
    read = asyncio.run(
        parser_name_corrections(
            [part],
            query=query,
            unclaimed=read_parser_query([part], query=query).unclaimed,
            resolver=resolver,  # ty: ignore[invalid-argument-type]
            deadline=time.monotonic() + 5,
        )
    )
    assert [(c.asked, c.ref) for c in read] == corrections
    assert bool(resolver.calls) is bool(answers)


class _Failing:
    """Raises `exc` from every resolve."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def resolve(self, texts, **_: object):
        raise self.exc


def _misspelt_and_directed() -> list[ParsedPart]:
    return _request(
        "Ghana debt service to multilateral creditors from Germny",
        {
            "variable_text": "debt service",
            "entities": [
                {"text": "multilateral creditors", "role_text": "origin"},
                {"text": "Germany"},
            ],
        },
    ).parts


def _read_both(resolver: object) -> tuple[list[ParsedPart], tuple]:
    parts = _misspelt_and_directed()
    query = "Ghana debt service to multilateral creditors from Germny"
    deadline = time.monotonic() + 5

    async def both():
        read = await read_parser_parts(
            parts,
            query=query,
            resolver=resolver,  # ty: ignore[invalid-argument-type]
            deadline=deadline,
        )
        corrections = await parser_name_corrections(
            parts,
            query=query,
            unclaimed=read_parser_query(parts, query=query).unclaimed,
            resolver=resolver,  # ty: ignore[invalid-argument-type]
            deadline=deadline,
        )
        return read, corrections

    return asyncio.run(both())


def test_a_lost_resolver_read_reads_the_parts_as_posted_and_stores_nothing() -> None:
    """A resolve lost to its deadline leaves the parts as posted and corrects no name, and
    each lost read is noted, so no cache stores the answer."""
    with recording_degraded_reads() as record:
        read, corrections = _read_both(_Failing(TimeoutError("resolver deadline")))
    assert (read, corrections) == (_misspelt_and_directed(), ())
    assert record.cut == ["parser_parts", "parser_name_corrections"]
    assert not record.storable


def test_a_fault_in_the_resolver_read_raises() -> None:
    with pytest.raises(AttributeError):
        _read_both(_Failing(AttributeError("resolve")))


@pytest.mark.parametrize(
    ("query", "separate", "unclaimed"),
    [
        ("health ODA versus education ODA to Kenya", [True, True], ()),
        ("health ODA and education ODA to Kenya", [False, False], ()),
        ("net health ODA and education ODA to Kenya", [False, False], ("net",)),
    ],
    ids=["compared", "joined", "unclaimed-word"],
)
def test_the_query_marks_compared_parts_and_leaves_unclaimed_words(
    query, separate, unclaimed
) -> None:
    """Parts the query compares are marked separate (`source_spans.read_sources`), so they
    never fold into one set answer, and the query's words no field claims are read, less the
    connective that marked a comparison, as the raw-text door reads its extraction."""
    parts = [
        ParsedPart.model_validate({"variable_text": text, "entities": [{"text": "Kenya"}]})
        for text in ("health ODA", "education ODA")
    ]
    reading = read_parser_query(parts, query=query)
    assert [part.separate for part in reading.parts] == separate
    assert reading.unclaimed == unclaimed


@pytest.mark.parametrize(
    ("query", "contradicted"),
    [("debt service from Kenya", True), ("debt service to Kenya", False)],
    ids=["contradicting", "agreeing"],
)
def test_a_parser_role_the_query_words_against_is_vetoed(query, contradicted) -> None:
    """A parser-read role carries the word before each occurrence of its place, so the
    direction veto (`role_text.role_contradicted`) reads the query's own wording: "from
    Kenya" contradicts Kenya posted as the destination."""
    (posted,) = _request(
        query,
        {
            "variable_text": "debt service",
            "entities": [{"text": "Kenya", "role_text": "destination"}],
        },
    ).parts
    (read,) = interpret_parts(
        [posted], pointer_prefixes=["/input/parts/0"], reader=reader_of(query)
    ).parts
    (role,) = read.entity_roles["Kenya"]
    assert role_contradicted(role, query=parsed_role_query(posted)) is contradicted


@pytest.mark.parametrize(
    ("query", "open_roles", "stated"),
    [
        ("government debt by creditor", [["origin"]], [["creditor"]]),
        ("GDP by donor and recipient", [["destination", "origin"]], [["recipient", "donor"]]),
        ("GDP by country of origin", [["origin"]], [["origin"]]),
        # A side the parser leaves closed opens where the query asks for each giver.
        ("donors' ODA", [None], [["donor"]]),
        ("ODA from all donors", [None], [None]),
        # "Country" names no side, so it opens none.
        ("GDP by country", [None], [None]),
        # The word can belong to either part.
        (
            "refugees by country of origin and GDP by donor",
            [["origin"], ["origin"]],
            [["origin"], ["origin"]],
        ),
    ],
    ids=[
        "creditor",
        "both-sides",
        "no-role-word",
        "closed",
        "closed-total",
        "country",
        "two-parts",
    ],
)
def test_a_lone_part_states_its_open_sides_by_the_words_asked(query, open_roles, stated) -> None:
    parts = [ParsedPart(variable_text="GDP", open_roles=roles) for roles in open_roles]
    assert [part.open_roles for part in read_parser_query(parts, query=query).parts] == stated


def _sector_part(measure: str, *places: str, **fields) -> ParsedPart:
    return ParsedPart.model_validate(
        {"variable_text": measure, "entities": [{"text": place} for place in places], **fields}
    )


@pytest.mark.parametrize(
    ("query", "parts", "expected"),
    [
        (
            "Aid to Kenya for Communications",
            [_sector_part("aid", "Kenya", "Communications")],
            [("aid", ["220"], [], ["Kenya"])],
        ),
        (
            "Aid to Kenya for Communications and Tourism",
            [_sector_part("aid", "Kenya", "Communications and Tourism")],
            [("aid for Communications and Tourism", [], [], ["Kenya"])],
        ),
        # "health" stands for a group of codes.
        (
            "Aid to Kenya for health",
            [_sector_part("aid", "Kenya", "health")],
            [("aid for health", [], [], ["Kenya"])],
        ),
        # Another measure in one list with the aid has the sector too, in either order.
        *(
            (
                f"{first} and {second} to Kenya for Communications",
                [
                    _sector_part(measure.lower(), "Kenya", "Communications")
                    for measure in (first, second)
                ],
                [
                    ("aid", ["220"], [], ["Kenya"])
                    if measure.lower() == "aid"
                    else ("exports", [], ["Communications"], ["Kenya"])
                    for measure in (first, second)
                ],
            )
            for first, second in (("Exports", "aid"), ("Aid", "exports"))
        ),
        # The part that asks for aid has the sector, and the other loses the entity.
        (
            "Aid to Kenya for Communications and GDP of Kenya",
            [
                _sector_part("aid", "Kenya", "Communications"),
                _sector_part("GDP", "Kenya", "Communications"),
            ],
            [("aid", ["220"], [], ["Kenya"]), ("GDP", [], [], ["Kenya"])],
        ),
        # Beside another measure it is a qualifier, which the answer applies or warns of.
        (
            "Disbursements to Kenya for Communications",
            [_sector_part("disbursements", "Kenya", "Communications")],
            [("disbursements", [], ["Communications"], ["Kenya"])],
        ),
        # The measure has the sector.
        (
            "Aid to Kenya for Communications",
            [_sector_part("aid for Communications", "Kenya", "Communications")],
            [("aid for Communications", [], [], ["Kenya"])],
        ),
        # A name of something the graph has stays an entity, as does one that is no sector's.
        (
            "Aid to Kenya for Energy",
            [_sector_part("aid", "Kenya", "Energy")],
            [("aid", [], [], ["Kenya", "Energy"])],
        ),
        (
            "Aid to Kenya and Communications Islands",
            [_sector_part("aid", "Kenya", "Communications Islands")],
            [("aid", [], [], ["Kenya", "Communications Islands"])],
        ),
    ],
)
def test_a_sector_read_as_a_place_is_the_sector(query, parts, expected) -> None:
    missing = ("Communications", "Communications and Tourism", "health")
    resolver = _Resolver({"Energy": Resolved(entity=_IDA), **dict.fromkeys(missing, NotFound())})
    read = asyncio.run(
        with_sectors_read_as_places(
            parts, query=query, resolver=resolver, deadline=time.monotonic() + 5
        )
    )
    read = read_parser_query(read, query=query).parts
    assert [
        (p.variable_text, p.purpose_codes, p.qualifiers, [e.text for e in p.entities or ()])
        for p in read
    ] == expected
    # A place is left to the parts' own resolution.
    assert all("Kenya" not in texts for texts in resolver.calls)


def test_a_sector_that_names_only_another_kind_of_node_is_the_sector() -> None:
    other = Resolved(
        entity=Entity(dcid="dc/topic/Tourism", name="Tourism", kind="other", graph_types=("Topic",))
    )

    class _ByKind(_Resolver):
        async def resolve(self, texts, *, kinds=None, **_: object):
            return [other if kinds is None or other.entity.kind in kinds else NotFound()]

    parts = [_sector_part("aid", "Kenya", "Tourism")]
    read = asyncio.run(
        with_sectors_read_as_places(
            parts, query="", resolver=_ByKind({}), deadline=time.monotonic() + 5
        )
    )
    assert read[0].purpose_codes == ["332"]


def test_a_sector_stays_a_place_where_its_resolution_is_lost() -> None:
    class _Lost(_Resolver):
        async def resolve(self, texts, **_: object):
            raise TimeoutError

    parts = [_sector_part("aid", "Kenya", "Communications")]
    with recording_degraded_reads() as reads:
        read = asyncio.run(
            with_sectors_read_as_places(
                parts, query="", resolver=_Lost({}), deadline=time.monotonic() + 5
            )
        )
    assert read == parts
    assert reads.cut or reads.degraded


_TOWN = Entity(dcid="geoId/0636490", name="Industry", kind="place_other", graph_types=("City",))
# An organisation that no dataset lists as a party.
_SADC = Entity(
    dcid="SouthernAfricanDevelopmentCommunity",
    name="Southern African Development Community",
    kind="organisation",
    graph_types=("Organization",),
)
_TOWNS = Ambiguous(candidates=(_TOWN, dataclasses.replace(_TOWN, dcid="geoId/4835612")))


@pytest.mark.parametrize(
    ("answer", "measure", "entities", "codes"),
    [
        (Resolved(entity=_TOWN), "aid", [("Ghana", "destination"), ("Industry", None)], ["321"]),
        (_TOWNS, "aid", [("Ghana", None), ("Industry", "destination")], ["321"]),
        # With no other recipient, or for another measure, it stays the town.
        (_TOWNS, "aid", [("Industry", "destination")], []),
        (_TOWNS, "aid", [("Germany", "origin"), ("Industry", "destination")], []),
        (_TOWNS, "population", [("Ghana", None), ("Industry", None)], []),
        # An organisation, a party of a dataset, or a group stays what it is.
        (Resolved(entity=_SADC), "aid", [("Ghana", "destination"), ("Industry", None)], []),
        (Resolved(entity=_IDA), "aid", [("Ghana", "destination"), ("Industry", None)], []),
        (
            Ambiguous(candidates=(_TOWN, _KENYA)),
            "aid",
            [("Ghana", "destination"), ("Industry", None)],
            [],
        ),
        (_DAC, "aid", [("Ghana", "destination"), ("Industry", None)], []),
    ],
)
def test_a_town_with_a_sector_s_name_is_the_sector_of_aid(answer, measure, entities, codes) -> None:
    posted = [{"text": text, "role_text": role} for text, role in entities]
    part = ParsedPart.model_validate({"variable_text": measure, "entities": posted})
    (read,) = asyncio.run(
        with_sectors_read_as_places(
            [part],
            query="",
            resolver=_Resolver({"Industry": answer}),
            deadline=time.monotonic() + 5,
        )
    )
    assert read.purpose_codes == codes
    assert ("Industry" in [entity.text for entity in read.entities or ()]) == (not codes)


def test_no_party_of_the_code_index_reads_as_a_sector() -> None:
    index = get_index()
    labels = [row.label for row in index.parties.values() if row.label]
    assert "World Food Programme" in labels
    assert [label for label in labels if sectors_named(label)] == []


@pytest.mark.parametrize(
    ("text", "party"),
    [
        ("SADC", True),
        ("HIPC", True),
        ("hipc", True),
        ("Heavily Indebted Poor Countries", True),
        ("ACP/EU", True),
        ("commercial banks", True),
        ("HIV/AIDS control", False),
        ("STI control", False),
        ("ICT", False),
    ],
)
def test_a_group_that_nothing_resolves_is_no_sector(text, party) -> None:
    part = _sector_part("aid", text)
    resolver = _Resolver({text: NotFound()})
    (read,) = asyncio.run(
        with_sectors_read_as_places(
            [part], query=f"Aid to {text}", resolver=resolver, deadline=time.monotonic() + 5
        )
    )
    assert (read == part) == party
    assert bool(read.purpose_codes) != party


def test_each_abbreviation_that_names_a_purpose_is_a_party_or_a_sector() -> None:
    """A new one in the code index is to be put on one side."""
    index = get_index()
    names = {
        text
        for row in index.codes
        if row.code_system == "crsPurpose"
        for text in row.synonyms
        if re.fullmatch(r"[A-Z]{2,}(/[A-Z]{2,})*", text)
    }
    assert {text for text in names if not sectors_named(text)} == {
        "ACP/EU", "ASEAN", "FTAA", "HIPC", "SADC", "UNDPA", "UNDPKO", "WFP", "WTO",
    }  # fmt: skip
    assert names >= {"AIDS", "HIV", "ICT", "STD"}
