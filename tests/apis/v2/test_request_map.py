"""Route 4 bodies to the engine's `ResolveRequest` and back, over the eval corpus's
parsed-door cases and the re-asks the recorded client exchanges hold."""

import json
import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from dfo_apis import contract
from dfo_apis.search.models.request import (
    ParsedDate,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    ParsedUnit,
    RawTextInput,
    ResolveRequest,
)
from dfo_apis.search.models.spec.scope import ChoiceOrigin
from dfo_apis.search.reading.words.dates import dates_to_request
from dfo_apis.search.reading.words.posted_unit import unit_text
from dfo_apis.search.reading.words.role_text import _preceding_contradicts, party_for_text
from dfo_apis.v2.answer.request_map import (
    _ROLE_TEXT,
    ENTITY_FIELDS,
    INPUT_FIELDS,
    PART_FIELDS,
    BaseRequest,
    NotAskable,
    RequestInvalid,
    _v2_role,
    ask_body,
    query_text,
    to_resolve_request,
)
from dfo_data_tools.platform.vocabulary.roles import ROLE_TEXT_AXES, role_axis_for_text
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parsed_fields import extracted_dates, part_dates
from search.eval.cases import load_cases
from tests.apis.search.test_reader_closure import _misses, _read, _readings

RECORDED = Path(__file__).resolve().parents[2] / "fixtures" / "recorded_answers"
CORPUS_PARSED = [case for case in load_cases() if case.door == "parsed"]


OPEN_START_AND_POINT = [ParsedDate(kind="range", end=2015), ParsedDate(kind="point", start=2020)]


def _parsed_inputs(value: object) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if value.get("kind") == "parsed" and "parts" in value:
            yield value
        for member in value.values():
            yield from _parsed_inputs(member)
    elif isinstance(value, list):
        for member in value:
            yield from _parsed_inputs(member)


def _recorded_reasks() -> dict[str, ParsedInput]:
    reasks: dict[str, ParsedInput] = {}
    for path in sorted(RECORDED.glob("*.json")):
        for raw in _parsed_inputs(json.loads(path.read_text())):
            parsed = ParsedInput.model_validate(raw)
            reasks.setdefault(parsed.model_dump_json(), parsed)
    return reasks


RECORDED_REASKS = list(_recorded_reasks().values())


def _reading(part: ParsedPart) -> dict[str, Any]:
    """What the parsed door reads from `part`: its dump with each entity role word as its
    axis and debt party, the only party the engine reads (`role_text.contradicts`), and each
    open role word as its axis (`parsed._open_axes_for_part`). `source_text` and
    `provenance` are already folded into `sources`."""
    dump = part.model_dump(exclude={"source_text", "provenance"})
    if dump["open_roles"] is not None:
        dump["open_roles"] = [role_axis_for_text(word) for word in dump["open_roles"]]
    for entity in dump.get("entities") or ():
        role_text = entity["role_text"]
        entity["role_text"] = (
            (role_axis_for_text(role_text), _debt_party(role_text)) if role_text else None
        )
    return dump


def _debt_party(role_text: str) -> str | None:
    party = party_for_text(role_text)
    return party if party in ("creditor", "debtor") else None


def _round_trip(parsed: ParsedInput) -> ParsedInput:
    request = to_resolve_request(ask_body(parsed))
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    return request.input


@pytest.mark.parametrize("case", CORPUS_PARSED, ids=lambda case: case.id)
def test_a_corpus_parsed_case_round_trips(case) -> None:
    assert case.parsed is not None
    parsed = ParsedInput(parts=case.parsed)
    back = _round_trip(parsed)
    assert [_reading(part) for part in back.parts] == [_reading(part) for part in parsed.parts]


@pytest.mark.parametrize("parsed", RECORDED_REASKS)
def test_a_recorded_reask_round_trips(parsed: ParsedInput) -> None:
    back = _round_trip(parsed)
    assert [_reading(part) for part in back.parts] == [_reading(part) for part in parsed.parts]


def test_the_recordings_hold_pinned_and_unpinned_reasks() -> None:
    assert len(RECORDED_REASKS) == 15
    entities = [e for p in RECORDED_REASKS for part in p.parts for e in part.entities or ()]
    assert any(entity.dcid is None for entity in entities)
    assert any(entity.dcid is not None for entity in entities)
    assert any(part.time_text for p in RECORDED_REASKS for part in p.parts)


def test_every_role_word_and_its_route_4_word_read_the_same_in_the_engine() -> None:
    """Route 4 states a role word as its axis's word or its debt party
    (`request_map._v2_role`). The engine reads a party from a role word only through
    `role_text._preceding_contradicts`, which answers the same for every word of the lexicon
    and its mapped word, under each preposition."""
    words = sorted(ROLE_TEXT_AXES)
    assert words
    for word in words:
        mapped = _ROLE_TEXT[_v2_role(word)]
        assert mapped is not None
        axis = role_axis_for_text(word)
        assert axis is not None and role_axis_for_text(mapped) == axis
        parties = (party_for_text(word), party_for_text(mapped))
        for preceding in ([], ["from"], ["to"], ["from", "to"]):
            assert _preceding_contradicts(
                preceding, axis=axis, party=parties[0]
            ) == _preceding_contradicts(preceding, axis=axis, party=parties[1]), (word, preceding)
        kenya = ParsedEntity(text="Kenya", role_text=word)
        parsed = ParsedInput(parts=[ParsedPart(variable_text="aid", entities=[kenya])])
        (back,) = _round_trip(parsed).parts
        assert _reading(back) == _reading(parsed.parts[0]), word


def test_a_congo_reask_becomes_a_one_part_ask() -> None:
    reask = ParsedInput(
        parts=[
            ParsedPart(
                variable_text="official development assistance",
                entities=[ParsedEntity(text="Congo", role_text="to", dcid="country/COD")],
            )
        ]
    )
    assert ask_body(reask) == {
        "parts": [
            {
                "text": "official development assistance",
                "entities": [{"text": "Congo", "node": "country/COD", "role": "recipient"}],
            }
        ]
    }


@pytest.mark.parametrize(
    ("words", "v2"),
    [
        (["origin"], ["provider"]),
        (["destination"], ["recipient"]),
        (["creditor", "debtor"], ["creditor", "debtor"]),
        (["lender", "borrower"], ["creditor", "debtor"]),
        (["donor"], ["provider"]),
        (["creditor", "donor"], ["creditor"]),
    ],
)
def test_a_reask_states_its_open_roles_in_v2_words(words: list[str], v2: list[str]) -> None:
    reask = ParsedInput(parts=[ParsedPart(variable_text="aid", open_roles=words)])
    assert ask_body(reask)["parts"][0]["open_roles"] == v2


@pytest.mark.parametrize(
    ("v2", "axes"),
    [
        (["provider"], ["provider"]),
        (["recipient", "provider"], ["recipient", "provider"]),
        (["creditor", "debtor"], ["creditor", "debtor"]),
    ],
)
def test_a_parts_body_asks_its_open_roles_as_the_engines_axes(
    v2: list[str], axes: list[str]
) -> None:
    request = to_resolve_request({"parts": [{"text": "aid", "open_roles": v2}]})
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    assert request.input.parts[0].open_roles == axes


def test_a_raw_text_reask_becomes_a_question() -> None:
    assert ask_body(RawTextInput(query="aid to Kenya")) == {"question": "aid to Kenya"}


@pytest.mark.parametrize(
    "parsed",
    [
        ParsedInput(
            parts=[
                ParsedPart(
                    variable_text="aid",
                    entities=[ParsedEntity(text="Kenya", role_text="partner")],
                )
            ]
        ),
        ParsedInput(parts=[ParsedPart(variable_text="aid", open_roles=["partner"])]),
        ParsedInput(parts=[ParsedPart(variable_text="aid", dates=OPEN_START_AND_POINT)]),
    ],
    ids=["unrecognised_role", "unrecognised_open_role", "open_start_beside_a_year"],
)
def test_a_reask_v2_cannot_state_is_not_askable(parsed: ParsedInput) -> None:
    with pytest.raises(NotAskable):
        ask_body(parsed)


@pytest.mark.parametrize(
    ("dates", "time"),
    [
        ([ParsedDate(kind="point", start=2015)], "2015"),
        ([ParsedDate(kind="range", start=2015, end=2020)], "2015 to 2020"),
        ([ParsedDate(kind="range", start=2015)], "since 2015"),
        ([ParsedDate(kind="range", end=2015)], "until 2015"),
        ([ParsedDate(kind="latest")], "latest"),
        ([ParsedDate(kind="recent", years=5)], "last 5 years"),
        ([ParsedDate(kind="point", start=2020), ParsedDate(kind="point", start=2000)], None),
    ],
)
def test_a_reask_states_its_dates_in_the_time_words_that_read_the_same(dates, time) -> None:
    body = ask_body(ParsedInput(parts=[ParsedPart(variable_text="aid", dates=dates)]))
    (part,) = body["parts"]
    asked = to_resolve_request(body)
    assert isinstance(asked, ResolveRequest) and isinstance(asked.input, ParsedInput)
    read = part_dates(asked.input.parts[0], current_year=2026)
    posted = extracted_dates(dates, current_year=2026)
    assert dates_to_request(read) == dates_to_request(posted)
    assert time is None or part["time"] == time


@pytest.mark.parametrize(
    ("time", "end"),
    [
        ("until 2015", 2015),
        ("Up to 2015", 2015),
        ("to 2015", 2015),
        ("through 2015", 2015),
        ("before 2016", 2015),
        ("prior to 2016", 2015),
        ("jusqu'à 2015", 2015),
        ("avant 2016", 2015),
        ("hasta 2015", 2015),
        ("antes de 2016", 2015),
    ],
)
def test_a_part_with_a_last_year_alone_asks_for_the_years_to_it(time: str, end: int) -> None:
    request = to_resolve_request({"parts": [{"text": "aid", "time": time}]})
    assert isinstance(request, ResolveRequest) and isinstance(request.input, ParsedInput)
    assert request.input.parts[0].dates == [ParsedDate(kind="range", end=end)]


def test_a_reask_states_its_unit_and_form_in_words() -> None:
    reask = ParsedPart(
        variable_text="GDP per capita",
        unit=ParsedUnit(currency="EUR", base_year=2015),
        quantity=ParsedQuantity(form="per_person"),
    )
    (part,) = ask_body(ParsedInput(parts=[reask]))["parts"]
    form = {"quantity": {"form": "per_person"}}
    assert part == {"text": "GDP per capita", "unit": unit_text(reask.unit).text} | form
    ppp = reask.model_copy(update={"unit": ParsedUnit(currency="PPP")})
    assert ask_body(ParsedInput(parts=[ppp]))["parts"] == [{"text": "GDP per capita PPP"} | form]


_MEMBER_PARTS = [
    ({"qualifiers": ["in fragile states"]}, {"qualifiers": ["in fragile states"]}),
    ({"qualifiers": ["excluding loans"]}, {"qualifiers": ["excluding loans"]}),
    ({"qualifiers": ["top 5 donors"]}, {"qualifiers": ["top 5 donors"]}),
    ({"breakdowns": ["sex", "donor"]}, {"breakdowns": ["sex", "donor"]}),
    ({"purpose_codes": ["151", "15110"]}, {"purpose_codes": ["151", "15110"]}),
    ({"quantity": ParsedQuantity(form="per_person")}, {"quantity": {"form": "per_person"}}),
    (
        {"quantity": ParsedQuantity(form="per_head_base", scale=1000)},
        {"quantity": {"form": "per_head_base", "scale": 1000}},
    ),
    (
        {"quantity": ParsedQuantity(form="share", base="GDP")},
        {"quantity": {"form": "share", "base": "GDP"}},
    ),
    (
        {"entities": [ParsedEntity(text="Africa"), ParsedEntity(text="Egypt", excluded=True)]},
        {"entities": [{"text": "Africa"}, {"text": "Egypt", "exclude": True}]},
    ),
    (
        {"variable_text": "bilateral aid", "qualifiers": ["bilateral"]},
        {"text": "bilateral aid", "qualifiers": ["bilateral"]},
    ),
    (
        {
            "variable_text": "official development assistance excluding debt relief",
            "qualifiers": ["excluding debt relief"],
        },
        {
            "text": "official development assistance excluding debt relief",
            "qualifiers": ["excluding debt relief"],
        },
    ),
]


@pytest.mark.parametrize(("fields", "members"), _MEMBER_PARTS)
def test_a_parser_member_round_trips_through_its_v2_member(fields, members) -> None:
    """Each of the parser's members a v2 part has a member for goes out as that member and
    comes back as the same `ParsedPart`, `variable_text` included where it writes a member
    phrase too."""
    parsed = ParsedInput(parts=[ParsedPart.model_validate({"variable_text": "aid"} | fields)])
    assert ask_body(parsed)["parts"] == [{"text": "aid"} | members]
    assert _round_trip(parsed).parts == parsed.parts


@pytest.mark.parametrize(
    ("member", "value"),
    [
        ("quantity", {"form": "per_year"}),
        ("quantity", {"form": "share", "base": ""}),
        ("quantity", {"form": "share", "base": "G" * 121}),
        ("quantity", {"form": "per_head_base", "scale": 1}),
        ("quantity", {"form": "per_person", "base": "GDP"}),
        ("quantity", {"form": "share", "base": "GDP", "scale": 1000}),
        ("qualifiers", ["bilateral"] * 9),
        ("qualifiers", [""]),
        ("qualifiers", ["q" * 201]),
        ("qualifiers", ["in fragile\nstates"]),
        ("qualifiers", ["in fragile\tstates"]),
        ("qualifiers", ["in fragile\u2028states"]),
        ("qualifiers", ["   "]),
        ("breakdowns", ["sex"] * 9),
        ("breakdowns", [""]),
        ("breakdowns", ["b" * 201]),
        ("breakdowns", ["age\rgroup"]),
        ("purpose_codes", ["151"] * 9),
        ("purpose_codes", ["1511"]),
        ("purpose_codes", ["15a"]),
    ],
)
def test_a_member_outside_its_bounds_refuses_at_that_member(member: str, value: Any) -> None:
    with pytest.raises(RequestInvalid) as raised:
        to_resolve_request({"parts": [{"text": "aid", member: value}]})
    assert raised.value.pointer.startswith(f"/parts/0/{member}")


@pytest.mark.parametrize(("extra", "refused"), [(188, False), (189, True)])
def test_a_parts_body_holds_at_most_2000_characters_of_query(extra: int, refused: bool) -> None:
    """The engine's query writes each part's text and member phrases (`query_text`), and
    holds at most 2,000 characters: 200 of text, 8 qualifiers of 200, and a breakdown."""
    qualifiers = [chr(ord("b") + i) * 200 for i in range(8)]
    part = {"text": "a" * 200, "qualifiers": qualifiers, "breakdowns": ["z" * extra]}
    assert len(query_text([part])) == 1812 + extra
    if not refused:
        to_resolve_request({"parts": [part]})
        return
    with pytest.raises(RequestInvalid) as raised:
        to_resolve_request({"parts": [part]})
    assert raised.value.pointer == "/parts"


@pytest.mark.parametrize(
    ("part", "query"),
    [
        ({"text": "aid"}, "aid"),
        ({"text": "aid", "qualifiers": ["in fragile states"]}, "aid in fragile states"),
        ({"text": "aid", "breakdowns": ["sex"]}, "aid by sex"),
        ({"text": "aid", "purpose_codes": ["15110"]}, "aid purpose code 15110"),
        (
            {"text": "aid", "entities": [{"text": "Africa"}, {"text": "Egypt", "exclude": True}]},
            "aid except Egypt",
        ),
        ({"text": "aid", "quantity": {"form": "per_person"}}, "aid"),
        (
            {"text": "Bilateral aid", "qualifiers": ["bilateral", "in fragile states"]},
            "Bilateral aid in fragile states",
        ),
        ({"text": "aid by sex", "breakdowns": ["sex"]}, "aid by sex"),
    ],
    ids=[
        "none",
        "qualifier",
        "breakdown",
        "purpose_code",
        "exclude",
        "quantity",
        "written",
        "written_breakdown",
    ],
)
def test_a_part_keeps_its_text_and_states_each_member_phrase_once_in_the_query(
    part: dict[str, Any], query: str
) -> None:
    """`variable_text` is the text as sent, and the query adds each member phrase the text
    does not write."""
    request = to_resolve_request({"parts": [part]})
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    assert request.input.parts[0].variable_text == part["text"]
    assert request.input.raw_query == query


def _interpreted(body: dict[str, Any]):
    request = to_resolve_request(body)
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    prefixes = [f"/input/parts/{i}" for i in range(len(request.input.parts))]
    return interpret_parts(
        request.input.parts, pointer_prefixes=prefixes, query=request.input.raw_query or ""
    ).parts


def test_two_parts_that_leave_out_one_place_each_keep_their_exclusion() -> None:
    excluded = {"text": "Egypt", "exclude": True}
    parts = [
        {"text": "health aid", "entities": [{"text": "Africa"}, excluded]},
        {"text": "education aid", "entities": [{"text": "Africa"}, excluded]},
    ]
    first, second = _interpreted({"parts": parts})
    assert first.exclusions == second.exclusions
    assert first.exclusions.stretches


def test_a_qualifier_naming_a_source_adds_no_source() -> None:
    (part,) = _interpreted({"parts": [{"text": "debt", "qualifiers": ["IMF"]}]})
    assert part.source_scope is None


def test_a_recorded_readings_reask_reads_as_the_reading_does() -> None:
    """Each part a reader read from the corpus, asked again through its v2 body, over the
    banks of `test_reader_closure` in about 5 seconds. The two requests differ only in where
    the dates and the unit sit: a point's end and the unit's leniency are the structured
    fields' own, and the measure gains the words of a unit posted in members. The phrases
    and the form the part posts apart reach the engine as the same members. A v2 part
    opens a side by a debt party or its flow axis, so it does not keep "donor", which asks for a
    figure of each, or "destination", which asks for no list."""
    moved = {"restatement", "role_query", "bind_query", "dates", "unit_best_effort"}
    worded = 0
    for reader, query, target in _readings():
        request = _read(reader, query, target)
        for part in request.parts if request is not None else ():
            assert part.restatement is not None
            try:
                body = ask_body(ParsedInput(parts=[part.restatement]))
            except NotAskable:
                continue
            asked = to_resolve_request(body)
            assert not isinstance(asked, BaseRequest)
            assert isinstance(asked.input, ParsedInput)
            (posted,) = interpret_parts(
                [part.restatement], pointer_prefixes=["/input/parts/0"]
            ).parts
            (again,) = interpret_parts(
                asked.input.parts,
                pointer_prefixes=["/input/parts/0"],
                query=asked.input.raw_query or "",
            ).parts
            unit_words = {"variable_text"} if part.restatement.unit is not None else set()
            role_word = (
                {"giving_role", "each_giver", "by_giver"}
                if posted.giving_role is not None
                else set()
            )
            side_words = {"by_receiver"} if part.restatement.open_roles else set()
            assert _misses(posted, again) <= moved | unit_words | role_word | side_words, query
            assert posted.date_request == again.date_request, query
            restated = part.restatement
            worded += bool(
                restated.qualifiers
                or restated.breakdowns
                or restated.purpose_codes
                or restated.quantity
            )
    assert worded > 100


def test_a_question_maps_to_raw_text_with_routing_skip_cache_observations_and_skills() -> None:
    request = to_resolve_request({"question": "aid to Kenya", "route": True, "skip_cache": True})
    assert not isinstance(request, BaseRequest)
    assert request.input == RawTextInput(query="aid to Kenya", studio_routing=True)
    assert request.response_options is not None
    assert request.response_options.skip_cache is True
    assert request.response_options.include_observations is True
    assert request.response_options.include_skills is True


@pytest.mark.parametrize(("length", "refused"), [(2000, False), (2001, True)])
def test_a_question_holds_at_most_2000_characters(length: int, refused: bool) -> None:
    body = {"question": "a" * length}
    if not refused:
        to_resolve_request(body)
        return
    with pytest.raises(RequestInvalid) as raised:
        to_resolve_request(body)
    assert raised.value.pointer == "/question"


@pytest.mark.parametrize(
    ("count", "coded", "refused"),
    [(6, 0, False), (7, 0, True), (7, 6, True), (32, 32, False), (33, 33, True)],
)
def test_a_parts_body_holds_6_parts_or_32_that_each_have_a_code(
    count: int, coded: int, refused: bool
) -> None:
    parts = [{"text": f"aid {i}"} | ({"code": f"C{i}"} if i < coded else {}) for i in range(count)]
    body = {"parts": parts}
    assert _ANSWER_REQUEST.is_valid(body) is not refused
    if not refused:
        to_resolve_request(body)
        return
    with pytest.raises(RequestInvalid) as raised:
        to_resolve_request(body)
    assert raised.value.pointer == "/parts"


def test_an_engine_bound_refuses_at_the_part_member() -> None:
    body = {"parts": [{"text": "aid"}, {"text": "aid", "entities": [{"text": "K" * 129}]}]}
    with pytest.raises(RequestInvalid) as raised:
        to_resolve_request(body)
    assert raised.value.pointer == "/parts/1/entities/0/text"


def test_a_parts_body_states_the_texts_joined_as_its_question() -> None:
    request = to_resolve_request({"parts": [{"text": "health ODA"}, {"text": "education ODA"}]})
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    assert request.input.raw_query == "health ODA; education ODA"


def test_every_v2_part_member_reaches_the_parsed_part() -> None:
    request = to_resolve_request(
        {
            "parts": [
                {
                    "text": "aid",
                    "separate": True,
                    "open_roles": ["provider"],
                    "entities": [
                        {"text": "the EU", "name": "European Union", "members": True},
                        {"text": "Congo", "node": "country/COD", "role": "recipient"},
                        {"text": "Zambia", "role": "debtor"},
                    ],
                    "time": "2015 to 2020",
                    "unit": "constant 2022 US dollars",
                    "sources": [{"text": "OECD"}, {"node": "dc/d/X", "exclude": True}],
                    "code": "dt.tds.degg.cd",
                    "steps": [{"verb": "forecast", "phrase": "forecast to 2050", "period": 2050}],
                }
            ]
        }
    )
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    part = request.input.parts[0]
    assert part.separate is True
    assert part.open_roles == ["provider"]
    assert part.entities is not None
    assert part.entities[0].name == "European Union"
    assert part.entities[0].members is True
    assert part.entities[0].role_text is None
    assert (part.entities[1].dcid, part.entities[1].role_text) == ("country/COD", "to")
    assert part.entities[2].role_text == "debtor"
    assert (part.time_text, part.unit_text) == ("2015 to 2020", "constant 2022 US dollars")
    assert [(s.text, s.ref, s.polarity) for s in part.sources] == [
        ("OECD", None, "include"),
        (None, "dc/d/X", "exclude"),
    ]
    assert part.source_code == "DT.TDS.DEGG.CD"
    assert [(o.verb, o.target_year) for o in part.operations] == [("forecast", 2050)]


def test_a_base_body_is_returned_for_route_4() -> None:
    assert to_resolve_request({"base": "spec_abc"}) == BaseRequest(
        base="spec_abc", skip_cache=False
    )


def test_the_field_tables_name_every_engine_field() -> None:
    assert PART_FIELDS.keys() == ParsedPart.model_fields.keys()
    assert ENTITY_FIELDS.keys() == ParsedEntity.model_fields.keys()
    assert INPUT_FIELDS.keys() | {"kind", "parts"} == ParsedInput.model_fields.keys()


CARRIED = {
    "axis": "measure_basis",
    "option_id": "measure_basis:net",
    "provenance": "carried",
    "concept": "oda",
    "origin": {"kind": "choice", "choice_id": "part-0/measure_basis"},
}
CONTEXT = {"user_message": "what about bilateral aid in 2019", "carried_entries": [CARRIED]}


def test_a_parts_body_context_reaches_the_engine_as_v1_parsed_input_states_it() -> None:
    parts = [{"text": "aid", "entities": [{"text": "Kenya", "role": "recipient"}]}]
    request = to_resolve_request({"parts": parts, "context": CONTEXT})
    assert not isinstance(request, BaseRequest)
    assert isinstance(request.input, ParsedInput)
    v1 = ResolveRequest.model_validate(
        {"input": {"kind": "parsed", "parts": [{"variable_text": "aid"}], **CONTEXT}}
    )
    assert isinstance(v1.input, ParsedInput)
    assert request.input.user_message == v1.input.user_message
    assert request.input.carried_entries == v1.input.carried_entries


def test_a_carried_entry_without_its_origin_reaches_the_engine_switched_on_its_member() -> None:
    """Route 4's carried entry may omit its origin, which v1's scope entry states."""
    bare = {key: value for key, value in CARRIED.items() if key != "origin"}
    context = {"carried_entries": [CARRIED, bare]}
    request = to_resolve_request({"parts": [{"text": "aid"}], "context": context})
    assert isinstance(request.input, ParsedInput)
    assert [entry.origin for entry in request.input.carried_entries or ()] == [
        ChoiceOrigin(choice_id="part-0/measure_basis"),
        ChoiceOrigin(choice_id="/context/carried_entries/1"),
    ]


def test_a_reask_with_conversation_context_round_trips() -> None:
    parsed = ParsedInput.model_validate({"parts": [{"variable_text": "aid"}], **CONTEXT})
    body = ask_body(parsed)
    assert body["context"] == CONTEXT
    back = _round_trip(parsed)
    assert (back.user_message, back.carried_entries) == (
        parsed.user_message,
        parsed.carried_entries,
    )


def test_an_entry_off_its_axis_refuses_at_the_context_member() -> None:
    entry = {**CARRIED, "option_id": "sector:health"}
    with pytest.raises(RequestInvalid) as raised:
        to_resolve_request({"parts": [{"text": "aid"}], "context": {"carried_entries": [entry]}})
    assert raised.value.pointer == "/context/carried_entries/0"


# ---------------------------------------------------------------- schema-valid bodies

_CONTRACT = contract.document()
_ANSWER_REQUEST = jsonschema.Draft202012Validator(
    {**_CONTRACT, "$ref": "#/components/schemas/AnswerRequest"}
)
_CHARS = "aZ09 -/:.é"
_EDGE_CHARS = ("\u00a0", "\n", "\u2028", "\x7f", " ")
_PATTERN_SAMPLES = {
    "^(sector|region|measure_basis|flow_scope|donor|recipient):[A-Za-z0-9_+]+$": [
        f"{axis}:{value}"
        for axis in ("sector", "region", "measure_basis", "flow_scope", "donor", "recipient")
        for value in ("net", "a_1+")
    ]
}
"""Strings for a pattern random text does not match. Text under any other pattern is
drawn as usual, and the body's validation drops what the pattern refuses."""


def _resolve(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    while "$ref" in schema:
        target: Any = _CONTRACT
        for step in schema["$ref"].removeprefix("#/").split("/"):
            target = target[step]
        schema = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
    return schema


def _string(schema: Mapping[str, Any], rng: random.Random) -> str:
    if (samples := _PATTERN_SAMPLES.get(schema.get("pattern", ""))) is not None:
        return rng.choice(samples)
    low = schema.get("minLength", 0)
    high = schema.get("maxLength", 300)
    length = rng.choice([low, max(low, 1), high, rng.randint(low, high)])
    text = "".join(rng.choice(_CHARS) for _ in range(length))
    if text and rng.random() < 0.3:
        at = rng.randrange(len(text))
        text = text[:at] + rng.choice(_EDGE_CHARS) + text[at + 1 :]
    if text and rng.random() < 0.1:
        text = " " * len(text)
    return text


def _any_json(rng: random.Random) -> Any:
    return rng.choice([2050, "2050", {"year": 2050}, [2050], None, True, 1.5])


def _sample(schema: Mapping[str, Any], rng: random.Random) -> Any:
    """A value the schema likely accepts, with bounds at their edges. Keywords that relate
    members (`not`, `anyOf` beside properties, `if`) are left to the caller's validation."""
    schema = _resolve(schema)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if "oneOf" in schema and "type" not in schema:
        return _sample(rng.choice(schema["oneOf"]), rng)
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties", {})
        required = set(schema.get("required", ()))
        return {
            name: _sample(member, rng)
            for name, member in properties.items()
            if name in required or rng.random() < 0.5
        }
    if kind == "array":
        low = schema.get("minItems", 0)
        high = min(schema.get("maxItems", 3), 3) if rng.random() < 0.8 else schema["maxItems"]
        return [_sample(schema["items"], rng) for _ in range(rng.randint(low, max(low, high)))]
    if kind == "string":
        return _string(schema, rng)
    if kind == "integer":
        low, high = schema.get("minimum", -5), schema.get("maximum", 3000)
        return rng.choice([low, high, rng.randint(low, high)])
    if kind == "boolean":
        return rng.random() < 0.5
    if kind is None and not schema.keys() - {"description", "x-provisional", "x-note"}:
        return _any_json(rng)
    raise AssertionError(f"the generator cannot sample {dict(schema)}")


def _schema_valid_bodies(count: int) -> Iterator[dict[str, Any]]:
    """`count` route 4 parts and question bodies the contract's `AnswerRequest` accepts, from a
    fixed seed. Entity and source texts are numbered within a part, so two rows never share
    words: one name under two texts is a rule between rows (`ParsedEntity.name`), which the
    schema does not state."""
    rng = random.Random(856)
    branches = _resolve(_CONTRACT["components"]["schemas"]["AnswerRequest"])["oneOf"]
    made = tried = 0
    while made < count:
        tried += 1
        assert tried < count * 50, "the generator makes too few schema-valid bodies"
        body = _sample(branches[0 if rng.random() < 0.1 else 1], rng)
        for part in body.get("parts", ()):
            for i, row in enumerate(part.get("entities", ())):
                row["text"] = f"{i}{row['text']}"[:128]
                if "name" in row:
                    row["name"] = f"{i}{row['name']}"[:128]
        # The query's 2,000-character total spans members (`query_text`), which the schema
        # cannot bound, so the generator stays within it.
        if _ANSWER_REQUEST.is_valid(body) and len(query_text(body.get("parts", ()))) <= 2000:
            made += 1
            yield body


def test_a_schema_valid_body_maps_without_a_refusal() -> None:
    """Every body the advertised schema accepts reaches the engine: the mapper refuses only
    what the schema refuses, so a client generated from the contract never meets a 400."""
    refused = []
    for body in _schema_valid_bodies(1000):
        try:
            to_resolve_request(body)
        except RequestInvalid as exc:
            refused.append((exc.pointer, str(exc), body))
    assert not refused, refused[:3]


@pytest.mark.parametrize(
    "part",
    [
        {"text": "aid", "sources": [{"text": "S" * 121}]},
        {"text": "aid", "steps": [{"verb": "tabulate", "phrase": "tabulate it"}]},
        {
            "text": "aid",
            "steps": [{"verb": "forecast", "phrase": "to 2050", "period": {"y": 2050}}],
        },
        {"text": "aid", "steps": [{"verb": "rank", "phrase": "top 5", "period": 2050}]},
    ],
    ids=["source_121", "verb", "period_object", "period_off_forecast"],
)
def test_the_schema_refuses_what_the_mapper_refuses(part: dict[str, Any]) -> None:
    body = {"parts": [part]}
    assert not _ANSWER_REQUEST.is_valid(body)
    with pytest.raises(RequestInvalid):
        to_resolve_request(body)


@pytest.mark.parametrize(
    ("roles", "accepted"),
    [
        (["creditor", "debtor"], True),
        (["creditor", "recipient"], True),
        (["provider", "creditor"], False),
        (["debtor", "recipient"], False),
    ],
)
def test_the_schema_takes_one_word_for_each_open_side(roles: list[str], accepted: bool) -> None:
    body = {"parts": [{"text": "debt", "open_roles": roles}]}
    assert _ANSWER_REQUEST.is_valid(body) is accepted
