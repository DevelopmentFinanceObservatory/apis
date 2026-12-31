"""The sectors of a list that a reader cut, split or widened are asked for, or said."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.request import ParsedEntity, ParsedPart
from search.engine.entry.corrections import read_parser_query


def _part(measure: str, *codes: str, places=("Kenya",), qualifiers=()) -> ParsedPart:
    entities = [ParsedEntity(text=place) for place in places]
    return ParsedPart(
        variable_text=measure,
        purpose_codes=[*codes],
        entities=entities,
        qualifiers=[*qualifiers],
    )


def _read(query: str, parts: list[ParsedPart]) -> tuple[list[str], list[list[str]], set[str]]:
    """The measures and codes of `parts` as corrected, and the words that they say they leave
    out."""
    reading = read_parser_query(parts, query=query)
    said = {text for own in (*reading.unapplied, *reading.unread_sectors) for text in own}
    said |= {text for part in reading.parts for text in part.qualifiers}
    return (
        [part.variable_text for part in reading.parts],
        [part.purpose_codes for part in reading.parts],
        said,
    )


_THREE = "basic health care, primary education and basic drinking water supply"
_ALL_THREE = "basic health care and primary education and basic drinking water supply"


@pytest.mark.parametrize(
    ("listed", "measures", "read"),
    [
        # Cut, bare, and split without the flow.
        (_THREE, ["aid for basic health care"], [f"aid for {_ALL_THREE}"]),
        (_THREE, ["aid"], [f"aid for {_ALL_THREE}"]),
        (
            _THREE,
            [
                "aid for basic health care",
                "aid for primary education",
                "basic drinking water supply",
            ],
            [
                "aid for basic health care",
                "aid for primary education",
                "aid for basic drinking water supply",
            ],
        ),
        # The last of the parts that differ in their sectors alone takes the missing one.
        (
            "energy, education and tourism",
            ["ODA grants for energy", "ODA grants for tourism"],
            ["ODA grants for energy", "ODA grants for tourism and education"],
        ),
        (
            "primary education as well as basic nutrition",
            ["aid for primary education"],
            ["aid for primary education and basic nutrition"],
        ),
        # The question's own words stand in place of a wider sector, and for the search to refuse.
        (
            "primary education and basic health",
            ["aid for education and health"],
            ["aid for primary education and basic health"],
        ),
        (
            "basic health care and primery education",
            ["aid for basic health care and education"],
            ["aid for basic health care and primery education"],
        ),
        ("rural energy", ["aid for energy"], ["aid for rural energy"]),
        (
            "primary and secondary education",
            ["aid for education"],
            ["aid for primary education and secondary education"],
        ),
        # "Non" in a sector's name leaves nothing out.
        (
            "non-renewable energy generation and family planning",
            ["aid for family planning"],
            ["aid for non-renewable energy generation and family planning"],
        ),
        (
            "humanitarian aid or energy",
            ["aid for energy"],
            ["aid for humanitarian aid and energy"],
        ),
        # One noun for several, and lists with "sector" or a line for each.
        (
            "primary, secondary and higher education",
            ["aid for education"],
            ["aid for primary education and secondary education and higher education"],
        ),
        (
            "the health sector and the education sector",
            ["aid for the health sector"],
            ["aid for health and education"],
        ),
        (
            "health\neducation\nenergy",
            ["aid for health"],
            ["aid for health and education and energy"],
        ),
        (
            "\n- health\n- education\n- energy",
            ["aid for health"],
            ["aid for health and education and energy"],
        ),
        (
            "basic and reproductive health care",
            ["aid for reproductive health care"],
            ["aid for basic health care and reproductive health care"],
        ),
        (
            "rural primary and secondary education",
            ["aid for secondary education"],
            ["aid for rural primary education and secondary education"],
        ),
        # What another part asks for is no sector of the aid, but for one the list has too.
        (
            "energy, education and health, and education spending",
            ["aid for energy", "education spending"],
            ["aid for energy and education and health", "education spending"],
        ),
        (
            "health, energy and tourism arrivals",
            ["aid for health", "tourism arrivals"],
            ["aid for health and energy", "tourism arrivals"],
        ),
        # A name of two readings, a possessive, and a sector around another.
        ("sanitation and energy", ["aid for sanitation"], ["aid for sanitation and energy"]),
        (
            "girls' education and tourism",
            ["aid for girls' education"],
            ["aid for girls' education and tourism"],
        ),
        (
            "education and multisector education & training",
            ["aid for multisector education & training"],
            ["aid for education and multisector education and training"],
        ),
        # Another measure of the question keeps to itself, and a synonym of a purpose is one.
        (
            "health, energy and GDP",
            ["aid for health", "GDP"],
            ["aid for health and energy", "GDP"],
        ),
        ("health and remittances", *[["aid for health", "remittances"]] * 2),
        (
            "rural and urban development",
            ["aid for rural and urban development"],
            ["aid for rural development and urban development"],
        ),
        # The narrower sector first.
        (
            "basic nutrition and health",
            ["aid for basic nutrition"],
            ["aid for basic nutrition and health"],
        ),
    ],
)
def test_a_list_is_asked_for_whole(listed, measures, read) -> None:
    query = f"Aid to Kenya in 2019 for {listed}"
    parts = [_part(measure) for measure in measures]
    assert _read(query, parts) == (read, [[] for _ in parts], set())


@pytest.mark.parametrize(
    ("query", "part", "codes"),
    [
        ("Aid to Kenya for health and energy", _part("aid", "120"), []),
        ("Aid to Kenya for 110, energy and tourism", _part("aid", "110"), ["110"]),
    ],
)
def test_names_replace_the_codes_a_reader_gave_for_them(query, part, codes) -> None:
    (measure,), (left,), _ = _read(query, [part])
    assert ("energy" in measure, left) == (True, codes)


@pytest.mark.parametrize(
    ("query", "measures", "said"),
    [
        # Words of a sector's name that share no noun with the next item are an item.
        (
            "Aid to Kenya for gender equality and education",
            ["aid for education"],
            {"gender equality"},
        ),
        (
            "Aid to Kenya for infrastructure, health and education",
            ["aid for health", "aid for education"],
            {"infrastructure"},
        ),
        (
            "Aid to Kenya for infrastructure, power and education",
            ["aid for energy and education"],
            {"infrastructure", "power"},
        ),
        # A line that names no sector is no item.
        (
            "Aid to Kenya for health and education\nSource: OECD",
            ["aid for health and education"],
            set(),
        ),
        # The reader's own word for an item is none it leaves out.
        ("Aid to Kenya for power and transport", ["aid for energy and transport sector"], set()),
        # Another word of the question can ask for the sectors apart, or for something else.
        ("Does Kenya get more aid for energy or tourism?", ["aid for energy"], {"tourism"}),
        (
            "Which of health, education and energy gets the most aid to Kenya?",
            ["aid for health"],
            {"education", "energy"},
        ),
        ("Rank health and education aid to Kenya", ["health aid"], {"education"}),
        (
            "Aid to Kenya for energy, education and tourism separately",
            ["aid for energy", "aid for tourism"],
            {"education"},
        ),
        (
            "Aid to Kenya for basic health care and secondary education doubled",
            ["aid for basic health care"],
            {"secondary education"},
        ),
        ("For my thesis, health and education aid to Kenya", ["health aid"], {"education"}),
        ("Aid from Norad to Kenya for health and education", ["aid for health"], {"education"}),
        (
            "Aid to the Ministry of Health and for education and energy in Kenya",
            ["aid for education"],
            {"Health", "energy"},
        ),
        # Two lists.
        (
            "Aid to Kenya for health and education and to Uganda for health and energy",
            ["aid for health", "aid for health"],
            {"education", "energy"},
        ),
        # An item that names no sector.
        ("Aid to Kenya for tourizm, energy and health", ["aid for health"], {"tourizm", "energy"}),
        ("Aid to Kenya for energy and infrastructure", ["aid for energy"], {"infrastructure"}),
        # An exclusion ends at the next flow or list.
        (
            "Excluding debt relief, aid to Kenya for health and education",
            ["aid for health"],
            {"education"},
        ),
        ("Instead of GDP, health and education aid to Kenya", ["health aid"], {"education"}),
        ("Aid to Kenya for energy, instead of tourism", ["aid for energy"], set()),
        (
            "Aid to Kenya for health, excluding energy and tourism",
            ["aid for health"],
            set(),
        ),
        # A list that neither "for" nor the flow introduces is of measures.
        ("ODA, remittances and FDI to Kenya", ["ODA", "FDI"], set()),
        ("Aid and tourism in Kenya", ["aid", "tourism"], set()),
        # Words that ask for no other sector.
        ("Aid to Kenya for education, grants and loans", ["aid for education"], set()),
        ("Aid to Kenya for education, especially primary education", ["aid for education"], set()),
        ("Which donors lead health aid to Kenya?", ["health aid"], set()),
        ("Did health aid to Kenya fall after the election?", ["health aid"], set()),
        ("Aid to Kenya for health, bar chart", ["aid for health"], set()),
        ("When did aid to Kenya for health peak?", ["aid for health"], set()),
        # A measure under another name may stand for the item.
        (
            "Energy use per capita and health aid to Kenya",
            ["electric power consumption", "health aid"],
            set(),
        ),
    ],
)
def test_a_reading_that_stays_says_what_it_leaves_out(query, measures, said) -> None:
    parts = [_part(measure) for measure in measures]
    assert _read(query, parts) == (measures, [[] for _ in parts], said)


def test_parts_that_ask_for_different_sectors_take_none() -> None:
    parts = [_part("aid for health", qualifiers=["rural"]), _part("aid for education")]
    measures, _, said = _read("Aid to Kenya for rural health, education and energy", parts)
    assert measures == ["aid for health", "aid for education"]
    assert "energy" in said


def test_each_place_keeps_its_own_question() -> None:
    parts = [_part("aid", places=("Ghana",)), _part("aid")]
    query = "Total aid to Ghana, and aid to Kenya for health and education"
    assert _read(query, parts) == (["aid", "aid"], [[], []], {"health and education"})


def test_a_list_of_givers_asks_for_no_sector() -> None:
    parts = [_part("aid")]
    assert _read("Aid from WTO and WFP to Kenya", parts) == (["aid"], [[]], set())


def test_a_sector_the_measure_has_no_room_for_is_said() -> None:
    listed = ", ".join(
        (
            "agricultural education and training",
            "business policy and administration",
            "disaster prevention and preparedness",
            "energy education and training",
            "general environment protection",
        )
    )
    measure = f"aid for {listed}"
    measures, _, said = _read(f"Aid to Kenya for {listed} and tourism", [_part(measure)])
    assert (measures, said) == ([measure], {"tourism"})
