"""The parser contract: parity with search-ft's export, and `to_parsed` onto the parsed door."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, ValidationError

from dfo_apis.search.models.doors.request import PARSED_MAX_PART_DATES, ParsedDate, ParsedPart
from dfo_apis.search.reading.words.dates import dates_to_request
from dfo_apis.search.runtime.clients.parser_contract import (
    PROMPT,
    Target,
    TargetDate,
    TargetEntity,
    TargetPart,
    TargetQuantity,
    TargetUnit,
    door_date,
    door_request,
    exported_schema,
    fallback_message,
    part_scopes,
    to_parsed,
)
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from search.engine.entry.operations import forecast_reading
from search.engine.entry.parsed_fields import extracted_dates

AID = TargetPart(measure="aid")


def _models(model: type[BaseModel]) -> list[type[BaseModel]]:
    """`model` and every model its fields nest, each once."""
    found = [model]
    for field in model.model_fields.values():
        for arg in [field.annotation, *getattr(field.annotation, "__args__", ())]:
            for inner in [arg, *getattr(arg, "__args__", ())]:
                if isinstance(inner, type) and issubclass(inner, BaseModel):
                    found += [m for m in _models(inner) if m not in found]
    return found


def test_models_match_the_exported_schema():
    """search-ft's `python -m parser.contract export` wrote schema.json; a change to its
    `Target` lands here only with the models copied again."""
    assert Target.model_json_schema() == exported_schema()


def test_prompt_states_every_field_description_of_the_models():
    models = _models(Target)
    assert {m.__name__ for m in models} == {
        "Target",
        "TargetPart",
        "TargetEntity",
        "TargetDate",
        "TargetUnit",
        "TargetQuantity",
        "TargetSource",
    }
    for model in models:
        assert f"{model.__name__}: {model.__doc__}" in PROMPT
        for name, field in model.model_fields.items():
            assert f"- {name}: {field.description}\n" in PROMPT


def test_fallback_message_gives_the_year_and_the_query_as_json():
    year_line, blank, query = fallback_message('aid to "Chad"', year=2026).split("\n")
    assert (year_line, blank, json.loads(query)) == (
        "The current year is 2026.",
        "",
        'aid to "Chad"',
    )


# Per-part places and dates: Germany in 2015 and Japan in 2020, both GDP.
SPLIT = Target(
    kind="resolution",
    parts=[
        TargetPart(measure="GDP", entities=[TargetEntity(text="Germany")]),
        TargetPart(
            measure="GDP",
            entities=[TargetEntity(text="Japan")],
            dates=[TargetDate(kind="point", start="2020", end="2020")],
        ),
    ],
    dates=[TargetDate(kind="point", start="2015", end="2015")],
)


def _parts(target: Target) -> list[ParsedPart]:
    return to_parsed(target, query="q").parts


def test_to_parsed_posts_each_part_its_own_places_and_dates():
    request = to_parsed(SPLIT, query="Germany's GDP in 2015 and Japan's GDP in 2020")
    assert request.raw_query == request.user_message
    assert request.parts == [
        ParsedPart.model_validate(
            {
                "variable_text": "GDP",
                "entities": [{"text": text, "members": False}],
                "dates": [date],
            }
        )
        for text, date in [
            ("Germany", {"kind": "point", "start": 2015}),
            ("Japan", {"kind": "point", "start": 2020}),
        ]
    ]


@pytest.mark.parametrize(
    ("part", "posted"),
    [
        (
            TargetPart(code="DT.AMT.MLAT.CD"),
            {"variable_text": "DT.AMT.MLAT.CD", "source_code": "DT.AMT.MLAT.CD"},
        ),
        (
            TargetPart(measure="debt service", code="dt.tds.degg.cd"),
            {"variable_text": "debt service", "source_code": "DT.TDS.DEGG.CD"},
        ),
        (TargetPart(measure="debt service"), {"variable_text": "debt service"}),
    ],
)
def test_to_parsed_posts_the_code_as_the_source_code(part, posted):
    assert _parts(Target(kind="resolution", parts=[part])) == [ParsedPart.model_validate(posted)]


def test_to_parsed_posts_roles_members_exclusions_sources_and_scale():
    part = TargetPart(
        measure="homicides per 100,000 people",
        quantity=TargetQuantity(form="per_head_base", scale=100000),
        sources=[{"name": "CRS"}, {"name": "WDI", "exclude": True}],
        members=["destination"],
    )
    entities = [
        TargetEntity(text="Africa", role="destination"),
        TargetEntity(text="Nigeria", excluded=True),
    ]
    (posted,) = _parts(Target(kind="resolution", parts=[part], entities=entities))
    assert posted == ParsedPart.model_validate(
        {
            "variable_text": "homicides per 100,000 people",
            "quantity": {"form": "per_head_base", "scale": 100000},
            "sources": [
                {"text": "CRS", "polarity": "include"},
                {"text": "WDI", "polarity": "exclude"},
            ],
            "entities": [
                {"text": "Africa", "role_text": "to", "members": True},
                {"text": "Nigeria", "members": False, "excluded": True},
            ],
        }
    )


def test_to_parsed_posts_each_side_as_the_role_word_the_door_reads_back():
    """A side posts as the role lexicon's word for it, "from" for the origin and "to" for
    the destination, so the part's restatement echoes a role word the query could write,
    and a repost reads the same side."""
    query = "ODA commitments from the Asian Development Bank to Kenya"
    entities = [
        TargetEntity(text="Asian Development Bank", role="origin"),
        TargetEntity(text="Kenya", role="destination"),
    ]
    (part,) = to_parsed(
        Target(kind="resolution", parts=[AID], entities=entities), query=query
    ).parts
    posted = {e.text: e.role_text for e in part.entities or []}
    assert posted == {"Asian Development Bank": "from", "Kenya": "to"}
    assert {text: role_axis_for_text(word) for text, word in posted.items()} == {
        "Asian Development Bank": "origin",
        "Kenya": "destination",
    }


@pytest.mark.parametrize(
    ("entities", "posted"),
    [
        (
            [
                TargetEntity(text="Africa", role="destination"),
                TargetEntity(text="Africa", role="destination"),
            ],
            [{"text": "Africa", "role_text": "to", "members": True}],
        ),
        (
            [TargetEntity(text="Africa", role="destination"), TargetEntity(text="Africa")],
            [
                {"text": "Africa", "role_text": "to", "members": True},
                {"text": "Africa", "members": False},
            ],
        ),
    ],
    ids=["same-side-folds", "other-side-stays"],
)
def test_to_parsed_folds_a_place_mentioned_twice_on_one_side(entities, posted):
    """A place mentioned twice on one side posts once, so the door never reads one end
    that both asks and does not ask for its members."""
    part = TargetPart(measure="aid", members=["destination"])
    (posted_part,) = _parts(Target(kind="resolution", parts=[part], entities=entities))
    assert posted_part == ParsedPart.model_validate({"variable_text": "aid", "entities": posted})


_TO_KENYA = TargetEntity(text="Kenya", role="destination")
_LDCS = TargetEntity(text="LDCs", role="destination")
_DAC = TargetEntity(text="DAC countries", role="origin")
_AFRICAN = TargetEntity(text="African countries")
_NIGERIA = TargetEntity(text="Nigeria", excluded=True)
_EXCEPT_KENYA = TargetEntity(text="Kenya", role="destination", excluded=True)


@pytest.mark.parametrize(
    ("members", "entities", "posted_entities", "open_roles"),
    [
        (
            ["origin"],
            [_TO_KENYA],
            [{"text": "Kenya", "role_text": "to", "members": False}],
            ["origin"],
        ),
        (
            ["destination"],
            [_LDCS],
            [{"text": "LDCs", "role_text": "to", "members": True}],
            None,
        ),
        (
            [],
            [_DAC],
            [{"text": "DAC countries", "role_text": "from", "members": False}],
            None,
        ),
        (
            ["place"],
            [_AFRICAN, _NIGERIA],
            [
                {"text": "African countries", "members": True},
                {"text": "Nigeria", "members": False, "excluded": True},
            ],
            None,
        ),
        (
            ["origin", "destination"],
            [_TO_KENYA, _DAC],
            [
                {"text": "Kenya", "role_text": "to", "members": True},
                {"text": "DAC countries", "role_text": "from", "members": True},
            ],
            None,
        ),
        (
            ["destination"],
            [_EXCEPT_KENYA],
            [{"text": "Kenya", "role_text": "to", "members": False, "excluded": True}],
            ["destination"],
        ),
    ],
    ids=[
        "open-side",
        "bound-side",
        "total",
        "place-less-excluded",
        "both-sides",
        "excluded-side-stays-open",
    ],
)
def test_to_parsed_posts_a_parts_member_axes_on_its_entities_and_open_roles(
    members, entities, posted_entities, open_roles
):
    """A part's member axes ask for the members of each entity on that axis (its role, or
    place without one) that the query does not leave out, and a side no entity binds posts
    as an open role. An excluded entity binds no side, so "aid to each recipient except
    Kenya" keeps destination open. A part listing no axis, a total, asks for none, and the entity keeps
    the member noun as its text. Every entity posts `members`, false where it is read whole,
    so the door never reads a member noun's words as an ask the reading did not make."""
    part = TargetPart(measure="aid", members=members)
    (posted,) = _parts(Target(kind="resolution", parts=[part], entities=entities))
    assert posted == ParsedPart.model_validate(
        {"variable_text": "aid", "entities": posted_entities, "open_roles": open_roles}
    )


@pytest.mark.parametrize(
    ("purpose", "posted"),
    [
        ([], None),
        (["15110"], ["15110"]),
        (["151", "15110", "151"], ["151", "15110"]),
    ],
    ids=["none", "one", "repeated"],
)
def test_to_parsed_posts_a_parts_purpose_codes(purpose, posted):
    """A part's purpose codes post as its `purpose_codes`, once each, in the query's order;
    the code names its purpose, so no name goes with it."""
    part = TargetPart(measure="aid", purpose=purpose)
    (parsed,) = _parts(Target(kind="resolution", parts=[part]))
    assert parsed.purpose_codes == (posted or [])
    assert parsed.variable_text == "aid"


def test_a_part_refuses_a_purpose_code_that_is_not_three_or_five_digits():
    with pytest.raises(ValidationError):
        TargetPart(measure="aid", purpose=["1511"])


@pytest.mark.parametrize(
    ("reading", "members", "entities"),
    [
        (
            {
                "kind": "resolution",
                "parts": [{"measure": "aid"}],
                "entities": [
                    {"text": "Africa", "role": "destination", "members": True},
                    {"text": "Nigeria", "role": "destination", "members": True, "excluded": True},
                    {"text": "France", "role": "origin", "members": False},
                ],
            },
            [["destination"]],
            ["Africa", "Nigeria", "France"],
        ),
        (
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "GDP", "entities": [{"text": "G7", "members": True}]},
                    {"measure": "GDP", "entities": [{"text": "Kenya"}]},
                ],
            },
            [["place"], []],
            [],
        ),
        (
            {
                "kind": "catalogue",
                "parts": [{"measure": "health"}],
                "entities": [{"text": "Africa", "members": True}],
            },
            [[]],
            ["Africa"],
        ),
    ],
    ids=["top-level", "per-part", "catalogue-drops"],
)
def test_a_reading_recorded_under_schema_5_lifts_its_entity_members_onto_the_parts(
    reading, members, entities
):
    """A reading whose entities carry version 5's `members` flag still validates: each true
    flag, less on an excluded place, adds the entity's axis to the parts it applies to, and
    a catalogue drops it."""
    target = Target.model_validate(reading)
    assert [part.members for part in target.parts] == members
    assert [entity.text for entity in target.entities] == entities


_KENYA = {"text": "Kenya"}
_KENYA_AID = {"text": "Kenya", "role": "destination"}
_Y2020 = {"kind": "point", "start": "2020", "end": "2020"}
_Y2021 = {"kind": "point", "start": "2021", "end": "2021"}


@pytest.mark.parametrize(
    ("reading", "canonical"),
    [
        (
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "education aid", "entities": [_KENYA_AID]},
                    {"measure": "primary completion rate"},
                ],
                "entities": [_KENYA],
            },
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "education aid", "entities": [_KENYA_AID]},
                    {"measure": "primary completion rate", "entities": [_KENYA]},
                ],
            },
        ),
        (
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "GDP", "dates": [_Y2020, _Y2021]},
                    {"measure": "inflation"},
                ],
                "dates": [_Y2020],
            },
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "GDP", "dates": [_Y2020, _Y2021]},
                    {"measure": "inflation", "dates": [_Y2020]},
                ],
            },
        ),
        (
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "external debt", "entities": [_KENYA]},
                    {"measure": "GDP", "entities": [_KENYA, {"text": "Chad"}]},
                ],
                "entities": [_KENYA],
            },
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "external debt", "entities": [_KENYA]},
                    {"measure": "GDP", "entities": [_KENYA, {"text": "Chad"}]},
                ],
            },
        ),
        (
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "GDP", "dates": [_Y2020]},
                    {"measure": "external debt", "dates": [_Y2021]},
                ],
                "dates": [_Y2020],
            },
            {
                "kind": "resolution",
                "parts": [
                    {"measure": "GDP", "dates": [_Y2020]},
                    {"measure": "external debt", "dates": [_Y2021]},
                ],
            },
        ),
    ],
    ids=["entity", "date", "entity-every-part-holds-it", "date-every-part-holds-it"],
)
def test_a_part_repeating_a_top_level_entry_reads_as_each_part_scoped(reading, canonical):
    """A reading in which a part repeats a top-level entity or date reads as the same scopes
    stated part by part: the top-level list moves to every part without its own, so each
    part keeps the scope it had (`part_scopes`), and the door posts what the canonical form
    posts. dq-ext-039's fallback reply has this shape, Kenya as the aid's destination in one
    part and Kenya with no role at the top for the other."""
    query = "education aid to Kenya and the primary completion rate"
    as_written = Target.model_construct(
        kind="resolution",
        parts=[TargetPart.model_validate(part) for part in reading["parts"]],
        entities=[TargetEntity.model_validate(e) for e in reading.get("entities", [])],
        dates=[TargetDate.model_validate(d) for d in reading.get("dates", [])],
        analysis="none",
    )
    target = Target.model_validate(reading)
    assert target == Target.model_validate(canonical)
    assert part_scopes(target) == part_scopes(as_written)
    assert door_request(target, query=query) == door_request(
        Target.model_validate(canonical), query=query
    )


@pytest.mark.parametrize(
    "reading",
    [
        {
            "kind": "resolution",
            "parts": [{"measure": "external debt", "entities": [_KENYA]}],
            "entities": [_KENYA, {"text": "Chad"}],
        },
        {
            "kind": "resolution",
            "parts": [{"measure": "GDP", "dates": [_Y2020]}],
            "dates": [_Y2020, _Y2021],
        },
    ],
    ids=["entity", "date"],
)
def test_a_repeated_top_level_list_no_empty_part_can_take_is_refused(reading):
    """With every part holding its own list, a top-level list one part repeats has nowhere
    to move, and dropping it would lose Chad or 2021, so the reading is refused."""
    with pytest.raises(ValidationError):
        Target.model_validate(reading)


@pytest.mark.parametrize(
    ("unit", "dates", "posted"),
    [
        (TargetUnit(), [], {"variable_text": "aid"}),
        (
            TargetUnit(currency="USD", prices="current", base_year=2015),
            [],
            {"variable_text": "aid", "unit": {"currency": "USD", "prices": "current"}},
        ),
        (
            TargetUnit(prices="constant", base_year=2015),
            [],
            {"variable_text": "aid", "unit": {"prices": "constant", "base_year": 2015}},
        ),
        (None, [TargetDate(kind="range")], {"variable_text": "aid"}),
    ],
)
def test_to_parsed_leaves_out_what_the_door_would_refuse(unit, dates, posted):
    """An empty unit, a base year on current prices and a range with no year: the door
    refuses each, so the request leaves it out."""
    part = TargetPart(measure="aid", unit=unit, dates=dates)
    assert _parts(Target(kind="resolution", parts=[part])) == [ParsedPart.model_validate(posted)]


@pytest.mark.parametrize(
    ("kind", "analysis", "route"),
    [
        ("resolution", "none", "none"),
        ("resolution", "helpful", "offer"),
        ("resolution", "needed", "auto"),
        ("requires_analysis", "needed", "auto"),
    ],
)
def test_to_parsed_posts_analysis_as_its_studio_route(kind, analysis, route):
    parts = [AID] if kind == "resolution" else []
    request = to_parsed(Target(kind=kind, parts=parts, analysis=analysis), query="q")
    assert (request.target_kind, request.analysis) == (kind, route)


def test_to_parsed_posts_breakdowns_and_catalogue_topics():
    by = TargetPart(measure="child mortality", breakdowns=["sex", "wealth quintile"])
    (posted,) = _parts(Target(kind="resolution", parts=[by]))
    assert posted.breakdowns == ["sex", "wealth quintile"]
    kenya = TargetEntity(text="Kenya")
    topic = to_parsed(
        Target(kind="catalogue", parts=[TargetPart(measure="health")], entities=[kenya]),
        query="q",
    )
    assert topic.target_kind == "catalogue"
    # A catalogue's topics take its places too, as every part without its own does.
    assert topic.parts == [
        ParsedPart.model_validate(
            {"variable_text": "health", "entities": [{"text": "Kenya", "members": False}]}
        )
    ]
    assert topic.entities is not None
    assert [e.text for e in topic.entities] == ["Kenya"]
    assert to_parsed(Target(kind="catalogue"), query="q").parts == []


@pytest.mark.parametrize(
    "dates",
    [
        [TargetDate(kind="point", start=str(year)) for year in range(2010, 2021)],
        [
            TargetDate(kind="latest"),
            TargetDate(kind="range", end="2005"),
            *(TargetDate(kind="point", start=str(year)) for year in range(2010, 2018)),
            TargetDate(kind="recent", years=3),
        ],
        [TargetDate(kind="point", start=str(year)) for year in range(2020, 2031)],
    ],
    ids=["eleven-points", "points-ranges-latest-recent", "past-and-future-points"],
)
def test_to_parsed_folds_dates_past_the_door_cap_into_the_window_they_read(dates):
    """Past the door's cap the earliest points and ranges post as one range, so the request
    is accepted, reads the same window, and asks for the same forecast with the same years
    left to fetch."""
    (posted,) = _parts(Target(kind="resolution", parts=[TargetPart(measure="aid", dates=dates)]))
    assert posted.dates is not None and len(posted.dates) <= PARSED_MAX_PART_DATES
    unfolded = [entry for entry in map(door_date, dates) if entry]
    read = extracted_dates(posted.dates, current_year=2026)
    asked = extracted_dates([ParsedDate.model_validate(e) for e in unfolded], current_year=2026)
    assert dates_to_request(read) == dates_to_request(asked)
    read_dates, read_forecast = forecast_reading(read, stated=None, today_year=2026)
    asked_dates, asked_forecast = forecast_reading(asked, stated=None, today_year=2026)
    assert read_forecast == asked_forecast
    assert dates_to_request(read_dates) == dates_to_request(asked_dates)


@pytest.mark.parametrize(
    ("part", "kept"),
    [
        ({"purpose": ["tourism"]}, {"qualifiers": ["tourism"]}),
        ({"purpose": ["1511", "230"]}, {"purpose": ["230"], "qualifiers": ["1511"]}),
        # The measure has the word, or another field the number.
        ({"measure": "energy aid", "purpose": ["energy"]}, {"measure": "energy aid"}),
        (
            {"purpose": ["120"], "dates": [{"kind": "point", "start": "120", "end": "120"}]},
            {"purpose": ["120"]},
        ),
        ({"dates": [{"kind": "point", "start": "0120"}]}, {"qualifiers": ["120"]}),
        (
            {"dates": [{"kind": "range", "start": "2019", "end": "2009"}, {"kind": "latest"}]},
            {"qualifiers": ["2019 to 2009"], "dates": [{"kind": "latest"}]},
        ),
        (
            {"unit": {"currency": "euros", "prices": "constant"}},
            {"unit": {"prices": "constant"}, "qualifiers": ["euros"]},
        ),
        # A form keeps what it takes, and a share in per cent says nothing more.
        (
            {"measure": "health aid", "quantity": {"form": "share", "base": "aid", "scale": 100}},
            {"measure": "health aid", "quantity": {"form": "share", "base": "aid"}},
        ),
        ({"quantity": {"form": "share", "scale": "100"}}, {"quantity": {"form": "share"}}),
        (
            {"quantity": {"form": "per_person", "scale": 1000}},
            {"quantity": {"form": "per_person"}, "qualifiers": ["per 1,000"]},
        ),
        (
            {"quantity": {"form": "per_person", "base": "population"}},
            {"quantity": {"form": "per_person"}, "qualifiers": ["population"]},
        ),
        # A form that is none is said by its own name.
        (
            {"quantity": {"form": "percentage", "base": "aid"}},
            {"qualifiers": ["percentage of aid"]},
        ),
        ({"quantity": "per_person"}, {"qualifiers": ["per_person"]}),
        ({"quantity": {"base": "GNI"}}, {"qualifiers": ["relative to GNI"]}),
        # Several malformed fields of one part, two of them no lists.
        (
            {"quantity": {"form": "per_person", "base": "x"}, "purpose": 120},
            {"quantity": {"form": "per_person"}, "qualifiers": ["x", "120"]},
        ),
        ({"purpose": ["energy"], "qualifiers": "tourism"}, {"qualifiers": ["tourism", "energy"]}),
        ({"qualifiers": ["", "top 5"]}, {"qualifiers": ["top 5"]}),
        ({"members": ["donor"]}, {"qualifiers": ["by donor"]}),
        ({"sources": [{"name": "CRS", "note": "x"}]}, {"qualifiers": ["CRS"]}),
        (
            {"sources": [{"name": "CRS", "exclude": True, "note": "x"}]},
            {"qualifiers": ["excluding CRS"]},
        ),
        ({"measure": None, "code": "DT TDS"}, {"measure": "DT TDS"}),
    ],
)
def test_a_malformed_field_is_a_qualifier_of_its_part(part, kept) -> None:
    rest = {"entities": [{"text": "Kenya"}]}
    target = Target.model_validate(
        {"kind": "resolution", "parts": [{"measure": "aid", **part}], **rest}
    )
    expected = {"kind": "resolution", "parts": [{"measure": "aid", **kept}], **rest}
    assert target.model_dump() == Target.model_validate(expected).model_dump()
    assert target.unread == ()


def test_a_malformed_date_for_every_part_is_on_each_without_its_own() -> None:
    target = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [{"measure": "aid"}, {"measure": "GDP", "dates": [{"kind": "latest"}]}],
            "dates": [{"kind": "point", "start": "120"}],
        }
    )
    assert [part.qualifiers for part in target.parts] == [["120"], []]


def test_a_part_with_no_measure_is_none_and_its_words_are_unread() -> None:
    target = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [{"measure": "aid"}, {"measure": "", "entities": [{"text": "Mali"}]}],
        }
    )
    assert [part.measure for part in target.parts] == ["aid"]
    assert target.unread == ("Mali",)


@pytest.mark.parametrize(
    "reading",
    [
        {"kind": "resolution", "parts": [{"measure": ""}]},
        {"kind": "resolution", "parts": [{"measure": "aid", "entities": [{"text": ""}]}]},
        {"kind": "resolution", "parts": [{"measure": "aid"}], "entities": [{"role": "origin"}]},
        {"kind": "resolution", "parts": "aid"},
        {"kind": "figures", "parts": [{"measure": "aid"}]},
        {"kind": "resolution", "parts": [{"measure": "aid", "channel": "NGO"}]},
        # A source that may be one to leave out.
        {
            "kind": "resolution",
            "parts": [{"measure": "aid", "sources": [{"name": "CRS", "exclude": "maybe"}]}],
        },
        # The date of the others would replace the part's own.
        {
            "kind": "resolution",
            "parts": [
                {"measure": "GDP"},
                {"measure": "aid", "dates": [{"kind": "point", "start": "20155"}]},
            ],
            "dates": [{"kind": "point", "start": "2020"}],
        },
    ],
)
def test_a_reading_without_a_measure_or_with_a_malformed_place_is_refused(reading) -> None:
    with pytest.raises(ValidationError):
        Target.model_validate(reading)
