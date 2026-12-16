"""Route 4 bodies to the engine's `ResolveRequest` and back, over the eval corpus's
parsed-door cases and the re-asks the contract's recorded client scenarios hold."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from dfo_apis.search.models.doors.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveRequest,
)
from dfo_apis.search.models.spec.scope import ChoiceOrigin
from dfo_apis.search.reading.words.role_text import party_for_text
from dfo_apis.v2.answer.request_map import (
    ENTITY_FIELDS,
    INPUT_FIELDS,
    PART_FIELDS,
    BaseRequest,
    NotAskable,
    RequestInvalid,
    ask_body,
    to_resolve_request,
)
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from search.eval.cases import load_cases

SCENARIOS = Path(__file__).resolve().parents[3] / "contract" / "client" / "scenarios"
CORPUS_PARSED = [case for case in load_cases() if case.door == "parsed"]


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
    for path in sorted(SCENARIOS.glob("*.json")):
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


def test_the_scenarios_hold_pinned_and_unpinned_reasks() -> None:
    entities = [e for p in RECORDED_REASKS for part in p.parts for e in part.entities or ()]
    assert any(entity.dcid is None for entity in entities)
    assert any(entity.dcid is not None for entity in entities)
    assert any(part.time_text for p in RECORDED_REASKS for part in p.parts)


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
        (["creditor", "debtor"], ["provider", "recipient"]),
        (["donor"], ["provider"]),
    ],
)
def test_a_reask_states_its_open_roles_in_v2_words(words: list[str], v2: list[str]) -> None:
    reask = ParsedInput(parts=[ParsedPart(variable_text="aid", open_roles=words)])
    assert ask_body(reask)["parts"][0]["open_roles"] == v2


@pytest.mark.parametrize(
    ("v2", "axes"),
    [(["provider"], ["origin"]), (["recipient", "provider"], ["destination", "origin"])],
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
    ],
    ids=["unrecognised_role", "unrecognised_open_role"],
)
def test_a_reask_v2_cannot_state_is_not_askable(parsed: ParsedInput) -> None:
    with pytest.raises(NotAskable):
        ask_body(parsed)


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


@pytest.mark.parametrize(("count", "refused"), [(6, False), (7, True)])
def test_a_parts_body_holds_at_most_6_parts(count: int, refused: bool) -> None:
    body = {"parts": [{"text": f"aid {i}"} for i in range(count)]}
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
    assert part.open_roles == ["origin"]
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
