"""The parser contract: parity with search-ft's export, and `to_parsed` onto the parsed door."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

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
    exported_schema,
    fallback_message,
    to_parsed,
)
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from search.engine.entry.parsed_fields import extracted_dates, forecast_reading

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
            {"variable_text": "GDP", "entities": [{"text": text}], "dates": [date]}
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
    )
    entities = [
        TargetEntity(text="Africa", role="destination", members=True),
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
                {"text": "Nigeria", "excluded": True},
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
                TargetEntity(text="Africa", role="destination", members=True),
            ],
            [{"text": "Africa", "role_text": "to", "members": True}],
        ),
        (
            [TargetEntity(text="Africa", role="destination"), TargetEntity(text="Africa")],
            [{"text": "Africa", "role_text": "to"}, {"text": "Africa"}],
        ),
    ],
    ids=["same-side-folds", "other-side-stays"],
)
def test_to_parsed_folds_a_place_mentioned_twice_on_one_side(entities, posted):
    """A place mentioned twice on one side posts once, asking for its members when any
    mention does, since the door refuses one end that both asks and does not ask for them."""
    (part,) = _parts(Target(kind="resolution", parts=[AID], entities=entities))
    assert part == ParsedPart.model_validate({"variable_text": "aid", "entities": posted})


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
        ParsedPart.model_validate({"variable_text": "health", "entities": [{"text": "Kenya"}]})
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
    read_dates, read_forecast = forecast_reading(read, (), today_year=2026)
    asked_dates, asked_forecast = forecast_reading(asked, (), today_year=2026)
    assert read_forecast == asked_forecast
    assert dates_to_request(read_dates) == dates_to_request(asked_dates)
