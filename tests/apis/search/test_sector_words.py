"""Pins how a reader's part keeps a sector the query names in words
(`sector_words.with_sector_words`): a purpose code that the query neither writes nor names is
dropped, and the words it stood for are back in the part they are sure to belong to, or in a
warning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import (
    PARSED_MAX_PART_QUALIFIERS,
    ParsedEntity,
    ParsedPart,
)
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from search.engine.entry.corrections import normalise_read, read_parser_query
from search.engine.entry.interpreted import ReaderContext
from search.engine.entry.parsed_fields import read_qualifiers
from search.engine.entry.parser_read import _request
from search.engine.entry.part_caps import within_caps
from search.engine.entry.question_words import question_words
from search.engine.entry.sector_words import (
    compared_sectors,
    with_compared_apart,
    with_sector_words,
    with_written_codes,
)

# The fallback's reading of "Aid to Kenya for <name>" for the OECD's name of each CRS sector.
_OFFICIAL = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "sector_name_readings.json").read_text()
)

# "Industry" is posted as a place, which claims the word. "Government & Civil Society-general" and
# "Disaster Prevention & Preparedness" are no sector's name in the index.
_LEFT_AS_READ = {"321"}
_UNNAMED = {"151", "740"}


def _part(measure: str, *codes: str, places: tuple[str, ...] = ("Kenya",), **fields) -> ParsedPart:
    entities = [{"text": place} for place in places]
    return ParsedPart.model_validate(
        {
            "variable_text": measure,
            "purpose_codes": list(codes),
            "entities": entities,
            **fields,
        }
    )


@pytest.mark.parametrize("row", _OFFICIAL, ids=[row["code"] for row in _OFFICIAL])
def test_an_official_sector_name_is_the_code_or_in_the_measure(row) -> None:
    part = _part(row["measure"], *row["purpose"], places=tuple(row.get("entities", ["Kenya"])))
    reading = read_parser_query([part], query=f"Aid to Kenya for {row['name']}")
    (read,) = reading.parts
    if row["code"] in _LEFT_AS_READ:
        assert read == part
        return
    if read.purpose_codes:
        assert (read.variable_text, read.purpose_codes) == (row["measure"], [row["code"]])
        return
    if row["code"] in _UNNAMED:
        assert read.variable_text == row["measure"]
        assert [set(folded_words(text)) for text in read.qualifiers] == [
            set(folded_words(row["name"])) | {"and"}
        ]
        return
    assert set(folded_words(read.variable_text)) >= set(folded_words(row["name"]))
    assert read.qualifiers == []
    assert reading.unclaimed == ()


_CPS = "Conflict, Peace & Security"
_EDUCATION = "education, level unspecified"


@pytest.mark.parametrize(
    ("query", "part", "measure", "codes", "qualifiers"),
    [
        # A number the query writes stays, at the level written.
        ("aid for 151 in Kenya", _part("aid", "151"), "aid", ["151"], []),
        ("Aid for health (120) to Kenya", _part("aid", "120"), "aid", ["120"], []),
        ("Aid to Kenya for 23110,23210", _part("aid", "23110"), "aid", ["23110"], []),
        ("Aid to Kenya for 110,120", _part("aid", "110", "120"), "aid", ["110", "120"], []),
        ("Aid for 151 projects in Kenya", _part("aid", "151"), "aid", ["151"], []),
        ("Aid to Kenya for energy policy (23110)", _part("aid", "23110"), "aid", ["23110"], []),
        ("Aid to Kenya for 99999", _part("aid", "99999"), "aid", ["99999"], []),
        ("Energy aid (230) to Kenya", _part("energy aid", "230"), "energy aid", ["230"], []),
        # So does the code of a whole name that no field holds, wherever the name stands.
        (
            "Education aid to Kenya for basic education",
            _part("education aid", "112"),
            "education aid",
            ["112"],
            [],
        ),
        (
            "Disbursements to Kenya for energy",
            _part("disbursements", "230"),
            "disbursements",
            ["230"],
            [],
        ),
        ("Energy aid to Kenya", _part("aid", "230"), "aid", ["230"], []),
        ("Aid to Kenya for Transport & Storage", _part("aid", "210"), "aid", ["210"], []),
        (f"Which donors lead aid to Kenya for {_CPS}?", _part("aid", "152"), "aid", ["152"], []),
        ("Basic nutrition aid to Kenya", _part("aid", "12240"), "aid", ["12240"], []),
        # A name that stands for a group of codes is in the measure.
        ("Aid to Kenya for health", _part("aid", "120"), "aid for health", [], []),
        # Digits of another number, and an amount, write no code.
        ("aid for 15110 in Kenya", _part("aid", "151"), "aid", [], ["15110"]),
        ("Aid to Kenya of 1,120 shillings", _part("aid", "120"), "aid", [], ["shillings"]),
        ("Aid of 430,000 to Kenya", _part("aid", "430"), "aid", [], []),
        ("Aid to Kenya over 120 million", _part("aid", "120"), "aid", [], ["million"]),
        # A name that a sector and a purpose within it have is the sector's.
        ("Energy policy aid to Kenya", _part("aid", "23110"), "aid", ["231"], []),
        # The longest name at a place alone states a code.
        (
            "Aid to Kenya for Agriculture, Forestry, Fishing",
            _part("aid", "311"),
            "aid for Agriculture, Forestry, Fishing",
            [],
            [],
        ),
        # A word that says what kind of thing the name is of is read with it.
        ("Aid to Kenya for the education sector", _part("aid", "110"), "aid", ["110"], []),
        ("Aid to Kenya for education projects", _part("aid", "110"), "aid", ["110"], []),
        (
            "Aid to Kenya for rural energy programmes",
            _part("aid", "230"),
            "aid",
            ["230"],
            ["rural"],
        ),
        (
            "Aid to Kenya for education sector reform",
            _part("aid", "110"),
            "aid",
            ["110"],
            ["reform"],
        ),
        ("Aid to Kenya for the health sector", _part("aid", "120"), "aid for health", [], []),
        # So is a group's name beside a measure that has no room for it, and its code.
        (
            "Disbursements to Kenya for health",
            _part("disbursements", "120"),
            "disbursements",
            ["120"],
            ["health"],
        ),
        # The names of a list stand in the measure in place of the codes a reader gave for them.
        *(
            (
                f"Aid to Kenya for {sectors}",
                _part("aid", *codes),
                measure,
                [*filter(sectors.__contains__, codes)],
                [],
            )
            for sectors, codes, measure in (
                ("energy and tourism", ["230"], "aid for energy and tourism"),
                ("energy and tourism", [], "aid for energy and tourism"),
                (
                    "basic health care, primery education and basic nutrition",
                    ["12220", "110"],
                    "aid for basic health care and primery education and basic nutrition",
                ),
                (
                    "basic health care as well as basic nutrition",
                    ["12220", "12110"],
                    "aid for basic health care and basic nutrition",
                ),
                ("110, tourism and energy", ["110"], "aid for tourism and energy"),
                ("health and purpose code 110", ["110"], "aid for health"),
                ("health projects and energy programmes", [], "aid for health and energy"),
            )
        ),
        # Codes of every name of the list stay, and the group of codes that "health" is.
        *(
            (f"Aid to Kenya for {sectors}", _part("aid", *codes), measure, left, [])
            for sectors, codes, measure, left in (
                (
                    "education and vocational training",
                    ["110", "11330"],
                    "aid",
                    ["110", "11330"],
                ),
                (
                    "health projects and education programmes",
                    ["120", "110"],
                    "aid for health",
                    ["110"],
                ),
            )
        ),
        # A word before the first name that may say whose aid is asked is no part of the sector.
        *(
            ("Bilateral education and health aid to Kenya", _part("aid", *codes), *read)
            for codes, read in (
                (["110", "120"], ("health aid", ["110"], ["Bilateral"])),
                (["110"], ("aid for education and health", [], ["Bilateral"])),
            )
        ),
        (
            "Aid to Kenya for the education sector and the energy sector",
            _part("aid", "110", "230"),
            "aid",
            ["110", "230"],
            [],
        ),
        (
            "How did aid to Kenya for health and education change?",
            _part("aid", "110", "120"),
            "aid for health",
            ["110"],
            ["change"],
        ),
        # Items share the noun at the end of the last.
        (
            "Aid to Kenya for primary and secondary education",
            _part("aid", "11220", "11320"),
            "aid for primary education and secondary education",
            [],
            [],
        ),
        *(
            (f"Aid to Kenya for {levels} education", _part("aid", *codes), measure, [], [])
            for levels, codes, measure in (
                (
                    "primary, secondary and higher",
                    ["11220", "11320", "11420"],
                    "aid for primary education and secondary education and higher education",
                ),
                (
                    "primary/secondary",
                    ["11220"],
                    "aid for primary education and secondary education",
                ),
            )
        ),
        *(
            (
                f"Aid to Kenya for girls{sign} education and tourism",
                _part("aid"),
                f"aid for girls{sign} education and tourism",
                [],
                [],
            )
            for sign in ("", "'", "\u2019")
        ),
        (
            "Aid from the World Health Organization to Kenya for education and health",
            _part("aid", places=("World Health Organization", "Kenya")),
            "aid for education and health",
            [],
            [],
        ),
        # A sector in a list of its own, an item without one, and a word that opens the question are
        # qualifiers, which the search reads or says.
        *(
            (query, _part("aid", *codes), measure, codes, qualifiers)
            for query, codes, measure, qualifiers in (
                (
                    "Aid to Kenya for energy and tourism (and education)",
                    [],
                    "aid for energy and tourism",
                    ["education"],
                ),
                (
                    "Aid to Kenya for energy, tourism and also education",
                    [],
                    "aid for energy and tourism and education",
                    [],
                ),
                (
                    "Aid to Kenya for malaria, tuberculosis and health",
                    [],
                    "aid for health",
                    ["malaria", "tuberculosis"],
                ),
                (
                    "Summarise energy and tourism aid to Kenya",
                    [],
                    "aid for energy and tourism",
                    ["Summarise"],
                ),
                ("Aid to Kenya for energy and infrastructure", ["230"], "aid", ["infrastructure"]),
            )
        ),
        # Who gives, and a party with a sector's name, are no list of sectors.
        ("Aid from WTO and WFP to Kenya", _part("aid"), "aid", [], []),
        (
            "Aid from the energy companies and education charities to Kenya",
            _part("aid"),
            "aid",
            [],
            ["energy companies and education charities"],
        ),
        # A name stands before the measure or after "for", "in" or "on".
        ("Health aid to Kenya", _part("aid", "998"), "Health aid", [], []),
        (
            "Aid to Kenya for basic nutrition",
            _part("aid", "998"),
            "aid for basic nutrition",
            [],
            [],
        ),
        # A purpose within a sector counts only after a preposition.
        ("Basic nutrition aid to Kenya", _part("aid", "998"), "aid", [], ["Basic nutrition"]),
        (
            f"According to official statistics, aid to Kenya for {_CPS}",
            _part("aid", "998"),
            "aid for Conflict, Peace and Security",
            [],
            [],
        ),
        # The words beside a name, and another sector, are its qualifiers. A time is none, nor is
        # a word that may be the place under another name.
        (
            "aid to Kenya for rural water supply and sanitation",
            _part("aid", "998"),
            "aid for water supply and sanitation",
            [],
            ["rural"],
        ),
        (
            "Energy and tourism aid to Kenya",
            _part("aid", "998"),
            "aid for Energy and tourism",
            [],
            [],
        ),
        (
            "Aid to Kenya for Communications last year",
            _part("aid", "998"),
            "aid for Communications",
            [],
            [],
        ),
        ("Kenyan energy aid", _part("aid", "998"), "energy aid", [], []),
        # Words that are no purpose's name are qualifiers.
        ("aid to Kenya for widgets", _part("aid", "998"), "aid", [], ["widgets"]),
        # The measure has the sector, so its code adds nothing.
        (
            "French health aid to Kenya",
            _part("health aid", "120", places=("France", "Kenya")),
            "health aid",
            [],
            [],
        ),
        (
            "Health aid to Kenya in the last decade",
            _part("health aid", "120"),
            "health aid",
            [],
            [],
        ),
        # Unless the query says more of its name.
        (
            "Education aid to Kenya, secondary level",
            _part("education aid", "113"),
            "education aid",
            [],
            ["secondary level"],
        ),
        # With no code lost, a sector's name counts alone.
        ("aid to Kenya for tourism", _part("aid"), "aid for tourism", [], []),
        # A purpose within one is left to the search.
        ("aid to Kenya for basic nutrition", _part("aid"), "aid", [], ["basic nutrition"]),
        ("Unallocated aid to Kenya in 1998", _part("aid", "998"), "aid", ["998"], []),
        ("aid to Kenya for my report", _part("aid"), "aid", [], []),
        ("aid to Kenya for 330 million people", _part("aid"), "aid", [], []),
        # "AIDS" is a name of 13040.
        ("aids to Kenya", _part("aid"), "aid", [], []),
        # A measure that is no aid has no sector to lose.
        ("GDP of Kenya for my essay on education", _part("GDP"), "GDP", [], []),
        ("Population of Kenya for a project on forests", _part("population"), "population", [], []),
        ("GDP of Kenya in PPP dollars", _part("GDP"), "GDP", [], []),
        # A word that names a sector before "sector" alone is written with it, wherever the
        # reader put it.
        ("Agricultural aid to Kenya", _part("agricultural aid"), "agricultural sector aid", [], []),
        ("Transport aid to Kenya", _part("aid"), "Transport sector aid", [], []),
        (
            "Trade aid to Kenya",
            _part("aid", qualifiers=["Trade"]),
            "aid",
            [],
            ["Trade sector"],
        ),
        # A part of a sector's name that the reader left out is in the measure, and so is a name
        # of `SECTOR_CHOICES` with the words beside it, a lost code or none.
        ("Water supply aid to Kenya", _part("aid"), "aid for Water supply", [], []),
        (
            "Vaccination campaign aid to Kenya",
            _part("aid"),
            "aid for Vaccination campaign",
            [],
            [],
        ),
        (
            "aid for democratic governance in Kenya",
            _part("aid", "151"),
            "aid for democratic governance",
            [],
            [],
        ),
        # A qualifier has them, or a place does.
        (
            "democracy promotion aid to Kenya",
            _part("aid", qualifiers=["democracy promotion"]),
            "aid",
            [],
            ["democracy promotion"],
        ),
        (
            "aid to Kenya from the Vaccination Fund",
            _part("aid", places=("Kenya", "Vaccination Fund")),
            "aid",
            [],
            [],
        ),
        ("Foreign aid to Kenya", _part("aid"), "aid", [], []),
        # Not one that other codes' names hold, nor one within a longer name.
        ("Financial aid to Kenya", _part("financial aid"), "financial aid", [], []),
        (
            "Capacity building aid to Kenya",
            _part("capacity building aid"),
            "capacity building aid",
            [],
            [],
        ),
        ("Trade balance of Kenya", _part("trade balance"), "trade balance", [], []),
        # The items of a list that no field has are in the measure, a sector's name or not.
        *(
            (query, _part(measure), listed, [], [])
            for query, measure, listed in (
                (
                    "Aid to Kenya for basic health care, primery education and basic drinking "
                    "water supply",
                    "aid for basic health care",
                    "aid for basic health care and primery education and basic drinking water "
                    "supply",
                ),
                (
                    "Aid to Kenya for primary education as well as basic nutrition",
                    "aid for primary education",
                    "aid for primary education and basic nutrition",
                ),
                (
                    "For my thesis, health and education aid to Kenya",
                    "health aid",
                    "health and education aid",
                ),
                # One whose words other items have between them, or whose name one has within its
                # own, is still in no field.
                (
                    "Aid to Kenya for primary education, basic health care and basic education",
                    "aid for primary education and basic health care",
                    "aid for primary education and basic health care and basic education",
                ),
                (
                    "Aid to Kenya for secondary education and primery education",
                    "aid for secondary education",
                    "aid for secondary education and primery education",
                ),
                (
                    "Aid to Kenya for education and multisector education & training",
                    "aid for multisector education & training",
                    "aid for multisector education & training and education",
                ),
                # "Programme" is a word of a sector's name.
                (
                    "Aid to Kenya for household food security programmes and budget support",
                    "aid for household food security programmes",
                    "aid for household food security programmes and budget support",
                ),
                # "Information" is the first word of a sector's name.
                (
                    "Aid to Kenya for information services and forestry service",
                    "aid for information services",
                    "aid for information services and forestry service",
                ),
            )
        ),
        ("Foreign health aid to Kenya", _part("health aid"), "health aid", [], []),
        # Words beside a sector the measure has, and those after a comma alone, are no item.
        *(
            (f"Aid to Kenya for {rest}", _part(measure), measure, [], [])
            for rest, measure in (
                ("health, bar chart", "aid for health"),
                ("health and education combined", "aid for health and education"),
                ("rural energy", "aid for energy"),
                ("basic nutrition in primary education", "aid for basic nutrition"),
                ("agriculture, forestry and fishing", "aid for agriculture, forestry and fishing"),
            )
        ),
    ],
)
def test_a_lone_part_reads_the_sectors_the_query_writes(
    query, part, measure, codes, qualifiers
) -> None:
    (read,) = read_parser_query([part], query=query).parts
    assert (read.variable_text, read.purpose_codes, read.qualifiers) == (measure, codes, qualifiers)


@pytest.mark.parametrize(
    ("query", "parts", "expected"),
    [
        # A part has the name of its own code, and one that lost none is as the reader read it.
        (
            "Aid to Uganda for tourism and total aid to Kenya",
            [_part("aid", "332", places=("Uganda",)), _part("total aid")],
            [("aid", ["332"], [], ()), ("total aid", [], [], ())],
        ),
        (
            f"Aid to Kenya for {_CPS} as a share of total aid to Kenya",
            [_part("aid", "152"), _part("total aid")],
            [("aid", ["152"], [], ()), ("total aid", [], [], ())],
        ),
        (
            "Aid to Kenya for energy, aid to Uganda for tourism, and aid to Mali",
            [
                _part("aid", "230"),
                _part("aid", "332", places=("Uganda",)),
                _part("aid", places=("Mali",)),
            ],
            [("aid", ["230"], [], ()), ("aid", ["332"], [], ()), ("aid", [], [], ())],
        ),
        (
            "French aid to Kenya for energy and German aid to Kenya for tourism",
            [
                _part("aid", "230", places=("France", "Kenya")),
                _part("aid", "332", places=("Germany", "Kenya")),
            ],
            [("aid", ["230"], [], ()), ("aid", ["332"], [], ())],
        ),
        (
            "Aid to Kenya for energy policy and tourism",
            [_part("aid", "231"), _part("aid", "332")],
            [("aid", ["231"], [], ()), ("aid", ["332"], [], ())],
        ),
        # So does one whose name another part's measure holds.
        (
            "Aid to Kenya for tourism versus aid to Uganda for tourism",
            [_part("aid for tourism"), _part("aid", "332", places=("Uganda",))],
            [("aid for tourism", [], [], ()), ("aid", ["332"], [], ())],
        ),
        # Unless a name no field holds has a word of it.
        (
            f"Aid to Kenya for {_EDUCATION} and aid to Uganda for education",
            [_part("aid", "110"), _part("aid for education", places=("Uganda",))],
            [("aid", [], [], ("level unspecified",)), ("aid for education", [], [], ())],
        ),
        # The name of a lost code settles whose the words are.
        (
            "Aid to Kenya for Agriculture, Forestry, Fishing and aid to Uganda for tourism",
            [_part("aid", "311"), _part("aid", "332", places=("Uganda",))],
            [
                ("aid for Agriculture, Forestry, Fishing", [], [], ()),
                ("aid", ["332"], [], ()),
            ],
        ),
        (
            "Aid to Kenya for secondary education and aid to Uganda for tourism",
            [_part("aid", "113"), _part("aid", "332", places=("Uganda",))],
            [("aid for education", [], ["secondary"], ()), ("aid", ["332"], [], ())],
        ),
        (
            "Aid to Kenya for secondary education and aid to Uganda for basic education",
            [_part("aid", "113"), _part("aid", "112", places=("Uganda",))],
            [("aid for education", [], ["secondary"], ()), ("aid", ["112"], [], ())],
        ),
        (
            "Aid to Kenya for secondary education and aid to Uganda for forests",
            [_part("disbursements", "113"), _part("aid", "998", places=("Uganda",))],
            [("disbursements", [], ["secondary education"], ()), ("aid", [], [], ("forests",))],
        ),
        # A part takes the place of its name that has no other part's words beside it.
        (
            "Aid to Kenya for secondary education and aid to Uganda for education",
            [_part("aid", "113"), _part("aid", "110", places=("Uganda",))],
            [("aid for education", [], ["secondary"], ()), ("aid", ["110"], [], ())],
        ),
        # Words that could be either part's, or that no lost code has, are said.
        (
            "Aid to Kenya for secondary education and aid to Uganda for technical education",
            [_part("aid", "113"), _part("aid", "112", places=("Uganda",))],
            [("aid", [], [], ("secondary education", "technical education"))] * 2,
        ),
        (
            "Aid to Kenya for health and education",
            [_part("aid", "998"), _part("aid", "998")],
            [("aid", [], [], ("health and education",))] * 2,
        ),
        (
            "Aid to Uganda for tourism and total aid to Kenya",
            [_part("aid", places=("Uganda",)), _part("total aid", "998")],
            [("aid", [], [], ("tourism",)), ("total aid", [], [], ("tourism",))],
        ),
        # A name written for each of two parts is read twice.
        (
            "Aid to Kenya for energy, aid to Uganda for energy, and total aid to Mali",
            [
                _part("aid", "230"),
                _part("aid", "230", places=("Uganda",)),
                _part("total aid", places=("Mali",)),
            ],
            [("aid", ["230"], [], ()), ("aid", ["230"], [], ()), ("total aid", [], [], ())],
        ),
        (
            "Aid to Kenya for rural energy, aid to Uganda for urban energy",
            [_part("aid", "230"), _part("aid", "230", places=("Uganda",))],
            [("aid", ["230"], ["rural"], ()), ("aid", ["230"], ["urban"], ())],
        ),
        # Of one whose sector a part reads and one it does not, the second is said.
        (
            "Aid to Kenya for energy and tourism, and GDP of Kenya",
            [_part("aid", "230"), _part("GDP")],
            [("aid", ["230"], [], ("tourism",)), ("GDP", [], [], ())],
        ),
        (
            "Disbursements to Kenya for health and GDP of Kenya",
            [_part("disbursements", "120"), _part("GDP")],
            [("disbursements", ["120"], ["health"], ()), ("GDP", [], [], ())],
        ),
        # A group's name keeps the words beside it when it replaces the code.
        (
            "Aid to Kenya for the health sector reform and GDP of Kenya",
            [_part("aid", "120"), _part("GDP")],
            [("aid for health", [], ["reform"], ()), ("GDP", [], [], ())],
        ),
        # A sector no part reads is said by each part that asks for aid and names none.
        (
            "GDP and aid to Kenya for communications",
            [_part("GDP"), _part("aid")],
            [("GDP", [], [], ()), ("aid", [], [], ("communications",))],
        ),
        # A sector split from its list has the flow of the others. Another measure has none.
        *(
            (
                f"Aid to Kenya for {rest}",
                [_part(measure) for measure in measures],
                [(measure, [], [], unapplied) for measure in read],
            )
            for rest, measures, read, unapplied in (
                (
                    "basic health care, primary education and basic drinking water supply",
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
                    (),
                ),
                ("health and GDP", *[["aid for health", "GDP"]] * 2, ()),
                # An item with no sector's name is said, unless another measure can stand for it.
                (
                    "tourizm, energy and health",
                    ["aid for health"],
                    ["aid for health and energy"],
                    ("tourizm",),
                ),
                (
                    "health and preveniton of violent extremism",
                    *[["aid for health"]] * 2,
                    ("preveniton of violent extremism",),
                ),
                (
                    "education and the largest donors",
                    *[["aid for education"]] * 2,
                    ("largest donors",),
                ),
                ("health and economic growth", *[["aid for health", "GDP growth"]] * 2, ()),
                (
                    "health, energy and GDP",
                    ["aid for health", "GDP"],
                    ["aid for health and energy", "GDP"],
                    (),
                ),
                # Words that introduce a list, and one before "for", are no item of it.
                ("both health and education", *[["aid for health and education"]] * 2, ()),
                ("both health and education", ["aid"], ["aid for health and education"], ()),
                # A word that a part leaves out beside its sector's name is said.
                ("rural energy", *[["aid for energy"]] * 2, ("rural",)),
                ("energy projects", *[["aid for energy"]] * 2, ()),
                # A synonym of a purpose may be another measure's name.
                ("health and remittances", *[["aid for health", "remittances"]] * 2, ()),
                ("health and trade", *[["aid for health", "trade"]] * 2, ()),
                ("education and literacy rate", *[["aid for education", "literacy rate"]] * 2, ()),
                # An item in no field joins the last of the parts, which the search counts together.
                (
                    "basic health care, primary education, primery education and basic nutrition",
                    ["aid for basic health care", "aid for basic nutrition"],
                    [
                        "aid for basic health care",
                        "aid for basic nutrition and primary education and primery education",
                    ],
                    (),
                ),
                # Compared parts are not counted together.
                (
                    "basic health care, primary education and basic nutrition compared",
                    *[["aid for basic health care", "aid for basic nutrition"]] * 2,
                    ("primary education",),
                ),
            )
        ),
        # A measure the question does not write may be what an item asks for.
        *(
            (
                f"Aid to Kenya for health and {item}",
                [_part("aid for health"), _part(measure)],
                [("aid for health", [], [], (item,)), (measure, [], [], ())],
            )
            for item, measure in (
                ("energy consumption", "electricity consumption"),
                ("remittances", "personal transfers received"),
            )
        ),
        # The flow of "humanitarian aid" is in the sector's name.
        (
            "Humanitarian aid, basic nutrition and primary education in Kenya",
            [_part("humanitarian aid"), _part("basic nutrition")],
            [
                ("humanitarian aid", [], [], ()),
                ("aid for basic nutrition and primary education", [], [], ()),
            ],
        ),
        # A sector that several parts could take is of none.
        (
            "Aid to Kenya for rural health, education and energy",
            [_part("aid for health", qualifiers=["rural"]), _part("aid for education")],
            [
                ("aid for health", [], ["rural"], ("energy",)),
                ("aid for education", [], [], ("energy",)),
            ],
        ),
        (
            "Aid to Kenya for primary and secondary education and energy",
            [_part("aid for primary and secondary education"), _part("aid for energy")],
            [
                ("aid for primary and secondary education", [], [], ()),
                ("aid for energy", [], [], ()),
            ],
        ),
        # Each place keeps its own sector.
        (
            "Health and education aid to Kenya and Ghana respectively",
            [
                _part(measure).model_copy(update={"entities": [ParsedEntity(text=place)]})
                for measure, place in (("health aid", "Kenya"), ("education aid", "Ghana"))
            ],
            [("health aid", [], [], ()), ("education aid", [], [], ())],
        ),
        (
            "How did aid to Kenya for health and education change?",
            [_part("aid for health")],
            [("aid for health and education", [], [], ("change",))],
        ),
        # Each flow has the sectors of the list, and a share of one is no other sector.
        (
            "ODA commitments and disbursements for health and education to Kenya",
            [_part("ODA commitments for health"), _part("ODA disbursements for health")],
            [
                ("ODA commitments for health and education", [], [], ()),
                ("ODA disbursements for health and education", [], [], ()),
            ],
        ),
        (
            "Aid to Kenya for health and education, and the share of health",
            [_part("aid for health and education"), _part("aid for health")],
            [("aid for health and education", [], [], ()), ("aid for health", [], [], ())],
        ),
        # A part that two lists fit has the sectors of neither.
        (
            "Aid to Kenya for health and education and to Uganda for health and energy",
            [_part("aid for health"), _part("aid for health")],
            [("aid for health", [], [], ("education", "energy"))] * 2,
        ),
        # Sectors weighed against each other are not added up.
        *(
            (query, [_part("aid for energy")], [("aid for energy", [], [], ("tourism",))])
            for query in (
                "Does Kenya get more aid for energy or tourism?",
                "Difference between aid to Kenya for energy and tourism",
            )
        ),
        *(
            (query, [_part(measure)], [(read, [], [], ())])
            for query, measure, read in (
                (
                    "Aid to Kenya for energy, higher education or tourism",
                    "aid for energy",
                    "aid for energy and higher education and tourism",
                ),
                # A sector that one beside it narrows is not asked for whole.
                *(
                    (f"Aid to Kenya {rest}", *["aid for primary education"] * 2)
                    for rest in (
                        "for education, specifically primary education",
                        "in the education sector, primary education only",
                    )
                ),
                (
                    "Aid to Kenya for primary education and secondary education",
                    "aid for primary education",
                    "aid for primary education and secondary education",
                ),
                (
                    "Aid to Kenya for primary and secondary education",
                    "aid for primary education",
                    "aid for primary education and secondary education",
                ),
                (
                    "Aid to Kenya for energy, HIV/AIDS and tourism",
                    "aid for energy",
                    "aid for energy and HIV and AIDS and tourism",
                ),
                *(
                    (f"Aid to Kenya for {people}'s health", *[f"aid for {people}'s health"] * 2)
                    for people in ("women", "children")
                ),
                (
                    "US aids to Kenya for health and education",
                    "aids for health",
                    "aids for health and education",
                ),
                (
                    "Humanitarian aid and health aid to Kenya",
                    "health aid",
                    "health and Humanitarian aid",
                ),
                (
                    "Aid to Kenya for the agricultural sector and the energy sector",
                    "aid for the energy sector",
                    "aid for the energy sector and agricultural sector",
                ),
            )
        ),
        # The aid that a share is of keeps its own sector.
        *(
            (
                f"What share of education aid to Kenya goes to {first} and basic nutrition?",
                [_part(f"aid for {first}"), _part("education aid")],
                [
                    (f"aid for {first} and basic nutrition", [], [], ()),
                    ("education aid", [], [], ()),
                ],
            )
            for first in ("primary education", "secondary education")
        ),
        # "USAID" is the United States, which a part posts under another name.
        (
            "USAID education and health aid to Kenya",
            [
                _part("health aid").model_copy(
                    update={"entities": [ParsedEntity(text="United States")]}
                )
            ],
            [("health and education aid", [], [], ())],
        ),
        *(
            (query, [_part("aid for education")], [("aid for education", [], [], ())])
            for query in (
                "Aid projects for education in Kenya",
                "ODA grants and loans for education to Kenya",
                "German and Kenyan education aid",
            )
        ),
        (
            "Compare health and education aid to Kenya",
            [_part("health aid")],
            [("health aid", [], [], ("education",))],
        ),
        # A code stays for a sector that the question names outside the list.
        (
            "Aid for energy in Kenya, for education and tourism",
            [_part("aid", "230", "110")],
            [("aid for education and tourism", ["230"], [], ())],
        ),
        (
            "Aid to Kenya excluding energy and tourism",
            [_part("aid")],
            [("aid", [], ["excluding energy and tourism"], ())],
        ),
        (
            "Aid to Kenya for rural energy and tourism",
            [_part("aid for energy"), _part("aid for tourism")],
            [("aid for energy", [], [], ("rural",)), ("aid for tourism", [], [], ())],
        ),
        # A word after a sector, or the noun two share, is no part of either's name.
        (
            "How has aid to Kenya for basic health care and secondary education evolved?",
            [_part("aid for basic health care")],
            [("aid for basic health care and secondary education", [], [], ("evolved",))],
        ),
        (
            "Aid to Kenya for energy and sanitation doubled",
            [_part("aid for energy")],
            [("aid for energy and sanitation", [], [], ("doubled",))],
        ),
        (
            "Aid to Kenya for rural and urban development",
            [_part("aid", "43040", "43030")],
            [("aid for rural development and urban development", [], [], ())],
        ),
        (
            "Aid to Kenya for sanitation and energy",
            [_part("aid for sanitation")],
            [("aid for sanitation and energy", [], [], ())],
        ),
        # A question that may ask for its sectors apart, or leaves one out, gets no sum of them.
        *(
            (query, [_part("aid for energy")], [("aid for energy", [], [], unread)])
            for query, unread in (
                ("Does Kenya get the most aid for energy or tourism?", ("tourism",)),
                ("Aid to Kenya for energy, instead of tourism", ()),
            )
        ),
        (
            "Aid to Kenya for energy, education and tourism separately",
            [_part("aid for energy"), _part("aid for tourism")],
            [
                ("aid for energy", [], [], ("education",)),
                ("aid for tourism", [], [], ("separately", "education")),
            ],
        ),
        (
            "Net ODA disbursements to Kenya for energy, education and tourism",
            [_part("ODA for energy"), _part("ODA for tourism")],
            [("ODA for energy", [], [], ()), ("ODA for tourism and education", [], [], ())],
        ),
        # A list goes on after an exclusion, a giver under another name, and an office. A name in
        # none of the lists is said.
        *(
            (query, [_part(measure, places=("Norway", "Kenya"))], [(read, [], [], unread)])
            for query, measure, read, unread in (
                (
                    "Aid From Norad To Kenya For Health And Education",
                    "aid for health",
                    "aid for health and Education",
                    (),
                ),
                (
                    "Aid from Norad for Health and Education",
                    "aid for health",
                    "aid for health and Education",
                    (),
                ),
                (
                    "Instead of GDP, health and education aid to Kenya",
                    "aid for health",
                    "aid for health and education",
                    (),
                ),
                (
                    "Aid to the Ministry of Health and for education and energy in Kenya",
                    "aid for education",
                    "aid for education and energy",
                    ("Health",),
                ),
                (
                    "Aid to the Ministry of Agriculture, health and education in Kenya",
                    "aid for health",
                    "aid for health",
                    ("Agriculture", "education"),
                ),
                (
                    "What is the most recent aid to Kenya for health or education?",
                    "aid for health",
                    "aid for health and education",
                    (),
                ),
                (
                    "Aid to Kenya for health and education, each year individually",
                    "aid for health",
                    "aid for health and education",
                    (),
                ),
                (
                    "Aid to Kenya for energy subsidies",
                    "aid for energy",
                    "aid for energy",
                    ("subsidies",),
                ),
                (
                    "Aid to Kenya for health policy, basic health care and energy",
                    "aid for health policy and health",
                    "aid for health policy and basic health care and energy",
                    (),
                ),
                (
                    "Aid to Kenya for primary, secondary and higher education",
                    "aid for education",
                    "aid for primary education and secondary education and higher education",
                    (),
                ),
                (
                    "Aid to Kenya for transport and basic education",
                    "aid",
                    "aid for transport sector and basic education",
                    (),
                ),
            )
        ),
        # A sector wider than the one the question names is the reader's word for it.
        *(
            (f"Aid to Kenya for {rest}", [_part(measure)], [(f"aid for {read}", [], [], ())])
            for rest, measure, read in (
                (
                    "basic health care and education",
                    "aid for health",
                    "basic health care and education",
                ),
                (
                    "primary and secondary education",
                    "aid for education",
                    "primary education and secondary education",
                ),
            )
        ),
        *(
            (query, [_part("aid for health")], [("aid for health", [], [], unread)])
            for query, unread in (
                (
                    "Which of health, education and energy gets the most aid to Kenya?",
                    ("gets", "education", "energy"),
                ),
                ("Rank health and education aid to Kenya", ("education",)),
                ("Aid to Kenya for health and education separately", ("separately", "education")),
                # Words beside the one sector that cannot narrow it.
                ("When did aid to Kenya for health peak?", ()),
                ("Aid to Kenya for health rather than net", ()),
            )
        ),
        *(
            (
                query,
                [_part("aid for health", places=("United States", "Kenya"))],
                [("aid for health and education", [], [], ())],
            )
            for query in (
                "Aid from USAID to Kenya for health and education",
                "Excluding debt relief, aid to Kenya for health and education",
                "Aid to Kenya, not humanitarian aid, for health and education",
            )
        ),
        (
            "Aid to Kenya through the Ministry of Health and Education",
            [_part("aid")],
            [("aid", [], ["Ministry of Health and Education"], ())],
        ),
        # The name of a giver goes on after its entity's text.
        (
            "Aid to Kenya from the Global Fund to Fight AIDS, Tuberculosis and Malaria",
            [_part("aid", places=("Global Fund", "Kenya"))],
            [("aid", [], [], ())],
        ),
        (
            "Aid from World Bank to Energy and Education",
            [_part("aid", places=("World Bank",))],
            [("aid for Energy and Education", [], [], ())],
        ),
    ],
)
def test_among_several_parts_a_lost_code_settles_whose_the_words_are(
    query, parts, expected
) -> None:
    reading = read_parser_query(parts, query=query)
    assert [
        (part.variable_text, part.purpose_codes, part.qualifiers, (*unapplied, *unread))
        for part, unapplied, unread in zip(
            reading.parts, reading.unapplied, reading.unread_sectors, strict=True
        )
    ] == expected


@pytest.mark.parametrize(
    "query",
    [
        "Aid to Uganda for {} and total aid to Kenya",
        "Total aid to Kenya and aid to Uganda for {}",
        "{} aid to Uganda and total aid to Kenya",
    ],
)
@pytest.mark.parametrize("lost", ["own", "998", None])
def test_no_official_name_reaches_the_part_for_all_aid(query, lost) -> None:
    """Whichever code the reader posts for the sector, the total stays as read, and the
    sector's part has its code, its name, or a warning. The total has a warning only where
    the sector's part does not read the sector."""
    total = _part("total aid")
    for row in _OFFICIAL:
        codes = [row["code"] if lost == "own" else lost] if lost else []
        part = _part("aid", *codes, places=("Uganda",))
        parts = [total, part] if query.startswith("Total") else [part, total]
        reading = read_parser_query(parts, query=query.format(row["name"]))
        i = parts.index(part)
        assert reading.parts[1 - i] == total, row["name"]
        read = reading.parts[i]
        reads = read.purpose_codes or read.qualifiers or read.variable_text != "aid"
        assert not (reads and reading.unapplied[1 - i]), row["name"]
        stated = read.purpose_codes or read.qualifiers or reading.unapplied[i]
        assert not codes or stated or read.variable_text != "aid", row["name"]


def test_a_measure_with_its_sector_keeps_its_place_in_the_query() -> None:
    """ "By donor" stands beside the measure posted, which the sector's name would hide."""
    parts = [_part("aid", "220"), _part("GDP")]
    query = "Aid by donor to Kenya for Communications and GDP of Kenya"
    aid, gdp = read_parser_query(parts, query=query).parts
    assert (aid.variable_text, aid.purpose_codes) == ("aid", ["220"])
    assert (aid.open_roles, gdp.open_roles) == (["origin"], None)


def test_words_a_part_does_not_apply_are_its_warnings() -> None:
    parts = [_part("aid", "998"), _part("total aid")]
    reading = read_parser_query(parts, query="Aid to Kenya for widgets and total aid to Kenya")
    reader = ReaderContext(query="", reader="parser", reading=reading)
    normal, warnings = normalise_read(reading.parts, reader=reader)
    assert [part.qualifiers for part in normal] == [[], []]
    assert [[warning.code for warning in own] for own in warnings] == [
        [QUERY_QUALIFIER_DROPPED],
        [],
    ]
    assert "widgets" in warnings[0][0].message


@pytest.mark.parametrize(
    ("query", "shown"),
    [
        ("Aid to Kenya for tourism", "tourism"),
        ("Tourism aid to Kenya in 1332", "tourism"),
        ("Aid to Kenya for 332", "332"),
        ("", "332"),
    ],
)
def test_a_code_the_query_does_not_write_is_shown_by_its_name(query, shown) -> None:
    index = get_index()
    reading = read_qualifiers(
        _part("aid", "332"), query=query, index=index, measure_index=get_measure_index()
    )
    assert [(coded.phrase, coded.shown) for coded in reading.coded] == [("332", shown)]


def test_an_ampersand_in_a_readers_measure_is_and() -> None:
    parts = [_part("aid for Government & Civil Society"), _part("R&D spending")]
    reader = ReaderContext(query="", reader="parser")
    normal, _ = normalise_read(parts, reader=reader)
    assert [part.variable_text for part in normal] == [
        "aid for Government and Civil Society",
        "R&D spending",
    ]


def test_words_past_the_cap_are_counted_in_a_warning() -> None:
    own = [f"kind {i}" for i in range(PARSED_MAX_PART_QUALIFIERS)]
    (read,) = read_parser_query(
        [_part("aid", "998", qualifiers=own)], query="aid to Kenya for widgets"
    ).parts
    cut, warnings = within_caps(read)
    assert cut.qualifiers == ["widgets", *own[:-1]]
    assert len(warnings) == 1


_COMPARED = [
    "Compare aid to Kenya for 120 and 110",
    "Compare aid for 120 with 110",
    "Compare aid for 120 and 110 to Kenya",
    "Compare aid for 120 and 110 in Kenya and Uganda",
    "Aid to Kenya for 120 versus 110",
    "Aid to Kenya for 120 vs 110",
    "Aid to Kenya for 120 compared with aid for 110",
    "Compare health and education aid to Kenya",
    "Aid to Kenya for the health sector compared with education",
]
_NOT_COMPARED = [
    "Aid to Kenya for 120 and 110",
    "Kenya compared with Ghana: aid for 110 and 120",
    "Compare Kenya and Ghana: aid for 110 and 120",
    "Aid for 120 and 110, Kenya compared with Uganda",
    "GDP compared with aid for health and education",
    "Compare GDP with aid for health and education",
    "Aid for 120 and 110 compared with 2015",
    "Compare aid for 120 and 110 with 2015",
    "Compare aid for 120 and 110 to GDP",
    "Aid for 120 to Kenya and Uganda versus 110",
]


@pytest.mark.parametrize(
    ("query", "compared"),
    [*((query, True) for query in _COMPARED), *((query, False) for query in _NOT_COMPARED)],
)
def test_only_sectors_a_question_compares_have_an_answer_each(query, compared) -> None:
    both = _part("aid", "120", "110", places=("Kenya", "Uganda"))
    parts = with_compared_apart(question_words(query), [both], most=5)
    codes = [["120"], ["110"]] if compared else [["120", "110"]]
    assert [(p.purpose_codes, p.separate) for p in parts] == [(c, compared) for c in codes]

    apart = [both.model_copy(update={"purpose_codes": [code]}) for code in ("120", "110")]
    reading = read_parser_query(apart, query=query)
    assert [part.separate for part in reading.parts] == [compared] * 2


_WHO = "World Health Organization"
_FAO = "Food and Agriculture Organization"


@pytest.mark.parametrize(
    ("query", "parts", "read"),
    [
        (
            f"{_WHO} aid to Kenya for health and GDP of Kenya",
            [_part("aid", "120", places=(_WHO, "Kenya")), _part("GDP")],
            [("aid for health", []), ("GDP", [])],
        ),
        (
            f"Aid from the {_WHO} to Kenya for health versus education",
            [_part("aid", code, places=(_WHO, "Kenya")) for code in ("120", "110")],
            [("aid for health", []), ("aid", ["110"])],
        ),
        (
            f"{_FAO} aid to Kenya for agriculture and tourism",
            [_part("aid", code, places=(_FAO, "Kenya")) for code in ("311", "332")],
            [("aid", ["311"]), ("aid", ["332"])],
        ),
        (f"{_WHO} aid to Kenya", [_part("aid", places=(_WHO, "Kenya"))], [("aid", [])]),
        # A code the reader takes from the organisation's name is no sector asked for.
        (f"{_WHO} aid to Kenya", [_part("aid", "120", places=(_WHO, "Kenya"))], [("aid", [])]),
        ("WHO aid for health", [_part("aid", places=("WHO",))], [("aid for health", [])]),
        ("WHO aid for health", [_part("aid", "120", places=(_WHO,))], [("aid for health", [])]),
        # The question spells the organisation another way than its entity.
        (
            "World Health Organisation aid to Kenya",
            [_part("aid", places=(_WHO, "Kenya"))],
            [("aid", [])],
        ),
        (
            "World Health Organisation aid to Kenya for health",
            [_part("aid", "120", places=(_WHO, "Kenya"))],
            [("aid for health", [])],
        ),
    ],
)
def test_a_sector_inside_an_organisations_name_is_not_the_question_s(query, parts, read) -> None:
    reading = read_parser_query(parts, query=query)
    assert [(part.variable_text, part.purpose_codes) for part in reading.parts] == read
    assert not any([*reading.unapplied, *reading.unread_sectors])
    assert not any(part.qualifiers for part in reading.parts)


def test_the_word_of_a_comparison_made_is_no_qualifier() -> None:
    parts = [_part("aid", "120", qualifiers=["versus", "rural"]), _part("aid", "110")]
    reading = read_parser_query(parts, query="Aid to Kenya for rural 120 versus 110")
    assert [part.qualifiers for part in reading.parts] == [["rural"], []]


def test_a_code_the_question_does_not_write_has_no_part_of_its_own() -> None:
    query = "Compare health and education aid to Kenya"
    part = _part("aid", "120", "12220", "110")
    parts = with_compared_apart(question_words(query), [part], most=5)
    assert [part.purpose_codes for part in parts] == [["120", "12220"], ["110"]]
    read = read_parser_query(parts, query=query).parts
    assert [(part.variable_text, part.purpose_codes, part.separate) for part in read] == [
        ("aid for health", [], True),
        ("aid", ["110"], True),
    ]


def test_codes_of_one_name_stay_together() -> None:
    query = "Compare health and education aid to Kenya"
    part = _part("aid", "120", "110", "130")
    parts = with_compared_apart(question_words(query), [part], most=5)
    assert [part.purpose_codes for part in parts] == [["120", "130"], ["110"]]


def test_one_sector_in_two_places_is_not_compared() -> None:
    query = "Compare health disbursements to Kenya with health disbursements to Uganda"
    part = _part("health disbursements", "120", places=("Kenya", "Uganda"))
    assert not compared_sectors(question_words(query), [part]).codes


def test_compared_codes_stay_one_part_past_the_cap() -> None:
    part, query = _part("aid", "120", "110"), "Compare aid to Kenya for 120 and 110"
    assert with_compared_apart(question_words(query), [part], most=1) == [part]
    assert compared_sectors(question_words(query), [part]).codes == {"120", "110"}


@pytest.mark.parametrize(
    ("query", "parts", "unread"),
    [
        (
            "Disbursements to Kenya for health and GDP of Kenya",
            [_part("disbursements"), _part("GDP")],
            (("health",), ()),
        ),
        ("Funding to Kenya for tourism", [_part("funding")], (("tourism",),)),
        # A name in a measure's own words is read.
        ("Health expenditure of Kenya", [_part("health expenditure")], ((),)),
        ("Spending on education in Kenya", [_part("spending on education")], ((),)),
        ("Disbursements to Kenya for health", [_part("disbursements", "120")], ((),)),
        ("Disbursements to Kenya for 120", [_part("disbursements")], (("purpose code 120",),)),
        # A part that asks for aid posts or says the name itself.
        ("Aid to Kenya for health and GDP", [_part("aid"), _part("GDP")], ((), ())),
        # One with another sector of the list leaves it to the search, which may apply it.
        (
            "Does Kenya get more aid for energy or tourism?",
            [_part("aid for energy")],
            (("tourism",),),
        ),
    ],
)
def test_a_sector_beside_another_measure_is_unread(query, parts, unread) -> None:
    assert read_parser_query(parts, query=query).unread_sectors == unread


_WHO = "World Health Organisation"
_LEFT_OUT = [_part("GDP"), _part("aid", places=(_WHO, "Kenya"))]


@pytest.mark.parametrize(
    ("query", "parts", "codes", "unapplied"),
    [
        # A code the reader leaves out is on the part it stands with.
        (f"GDP of Kenya and {_WHO} aid to Kenya for 120", _LEFT_OUT, [[], ["120"]], [(), ()]),
        (f"{_WHO} aid to Kenya for 120, and the GDP of Kenya", _LEFT_OUT, [[], ["120"]], [(), ()]),
        ("Aid to Kenya for 120 and 110", [_part("aid", "120")], [["120", "110"]], [()]),
        ("Aid for 12220 to Kenya in 2020", [_part("aid")], [["12220"]], [()]),
        ("Aid to Kenya, sector 120, since 2015", [_part("aid")], [["120"]], [()]),
        ("In 2020, what aid for 120 did Kenya get?", [_part("aid")], [["120"]], [()]),
        (
            "Aid to Uganda for 120 and total aid to Kenya",
            [_part("aid", places=("Uganda",)), _part("total aid")],
            [["120"], []],
            [(), ()],
        ),
        # One in a qualifier is a code of that part.
        ("Aid to Kenya for 120", [_part("aid", qualifiers=["120"])], [["120"]], [()]),
        (
            "Aid to Kenya and GDP of Kenya, for 120",
            [_part("aid", qualifiers=["120"]), _part("GDP", qualifiers=["120"])],
            [["120"], []],
            [(), ()],
        ),
        # Another part keeps a sector that the query writes for it too, or for both.
        (
            "Employment in tourism and aid for tourism in Kenya",
            [_part("employment", qualifiers=["tourism"]), _part("aid", qualifiers=["tourism"])],
            [[], ["332"]],
            [(), ()],
        ),
        (
            "Exports and aid for agriculture to Kenya",
            [
                _part("exports", qualifiers=["agriculture"]),
                _part("aid", qualifiers=["agriculture"]),
            ],
            [[], ["311"]],
            [(), ()],
        ),
        (
            "Aid and exports for agriculture in Kenya",
            [
                _part("aid", qualifiers=["agriculture"]),
                _part("exports", qualifiers=["agriculture"]),
            ],
            [["311"], []],
            [(), ()],
        ),
        # So is a sector's name in one.
        (
            "Aid to Uganda for tourism and total aid to Kenya",
            [_part("aid", places=("Uganda",), qualifiers=["tourism"]), _part("total aid")],
            [["332"], []],
            [(), ()],
        ),
        (
            "Aid to Kenya for energy and tourism, and GDP of Kenya",
            [_part("aid", qualifiers=["energy"]), _part("aid", qualifiers=["tourism"])],
            [["230"], ["332"]],
            [(), ()],
        ),
        (
            "aid to all countries unspecified",
            [_part("aid", qualifiers=["unspecified"])],
            [[]],
            [()],
        ),
        # One that could be another part's is said.
        (
            "Aid to Kenya for 120 and aid to Uganda for 110",
            [_part("aid"), _part("aid", "110", places=("Uganda",))],
            [[], ["110"]],
            [("purpose code 120",), ()],
        ),
        (
            "Aid to Kenya and GDP of Kenya, for 120",
            [_part("aid"), _part("GDP")],
            [[], []],
            [("purpose code 120",), ()],
        ),
        (
            "Support to Kenya and aid to Uganda for 120",
            [_part("ODA"), _part("aid", places=("Uganda",))],
            [[], []],
            [("purpose code 120",)] * 2,
        ),
        # So is one that may be no code.
        *(
            (query, [_part("aid", places=(place,))], [[]], [(f"purpose code {code}",)])
            for query, place, code in (
                ("Aid to 151 in Ethiopia", "Ethiopia", "151"),
                ("Aid to Kenya, 12220", "Kenya", "12220"),
                ("Aid to Kenya in 120", "Kenya", "120"),
                ("120 aid to Kenya", "Kenya", "120"),
                ("Aid for 120 Kenya 2020", "Kenya", "120"),
                ("Aid to Algeria (130) in 2020", "Algeria", "130"),
            )
        ),
        # So is another system's number, which the reader's own code does not make a sector.
        *(
            (query, [_part("aid", *codes, places=("Algeria",))], [kept], [said])
            for query, codes, kept, said in (
                ("Aid to Algeria (130) in 2020", ["130"], [], ("purpose code 130",)),
                # A recipient's code is a place of the part, which refuses it by its words.
                ("Aid to recipient code 236", ["236"], [], ()),
                ("Aid to recipient code 236", [], [], ()),
                ("Aid to the recipient with code 236", [], [], ()),
                ("Aid by donor 110 to Algeria", ["110"], [], ("donor 110",)),
                ("Aid through channel code 41000 for 110", ["110"], ["110"], ()),
                # The query writes the number, or its name, for a sector too.
                ("Aid to Algeria (130) for 130", ["130"], ["130"], ()),
                ("Education aid to Algeria (110)", ["110"], ["110"], ()),
                ("Aid to Algeria for health code 120", ["120"], ["120"], ()),
                ("Aid to Algeria, OECD code 120", ["120"], ["120"], ()),
                ("Aid to 151 in Algeria", ["151"], ["151"], ()),
            )
        ),
        # The number of a sector's name is the code, for a name that alone stands for several.
        *(
            (query, [_part(measure, *codes, qualifiers=qualifiers)], [["120"]], [()])
            for query, measure, codes, qualifiers in (
                ("Aid to Kenya for health (120)", "health aid", [], []),
                ("Aid to Kenya for health (120)", "aid for health (120)", [], []),
                ("Aid to Kenya for health, code 120", "health aid", ["120"], []),
                ("Aid to Kenya, health sector code 120", "aid", [], ["health"]),
                ("Health (120) aid to Kenya", "aid", [], ["health (120)"]),
                ("Aid to Kenya for 120 (health)", "health aid", [], []),
            )
        ),
        (
            "Aid for health (120) to Kenya and aid for health to Ghana",
            [_part("health aid"), _part("health aid", places=("Ghana",))],
            [["120"], []],
            [(), ()],
        ),
        # By its name alone, and beside a number that counts, it keeps the group.
        ("Aid to Kenya for health", [_part("health aid", "120")], [[]], [()]),
        ("Aid to Kenya for health 120 projects", [_part("health aid")], [[]], [()]),
        # A number that counts is no code.
        (
            "How much aid went to Kenya in 110 World Bank projects?",
            [_part("aid", places=("Kenya", "World Bank"))],
            [[]],
            [()],
        ),
        (
            "Aid to Kenya for 110 World Bank projects",
            [_part("aid", places=("Kenya", "World Bank"))],
            [[]],
            [()],
        ),
        ("How much were the 120 ODA grants to Kenya worth?", [_part("ODA grants")], [[]], [()]),
        *(
            (query, [_part("aid")], [[]], [()])
            for query in (
                "Aid to Kenya from the 110 largest donors",
                "Aid in 120 countries",
                "Aid in 110, 120 and 130 countries",
                "Aid to Kenya in 2020 for 140 projects",
                "Aid to Kenya for 110 or more projects",
                "Aid to Kenya for 120 to 150 projects",
                "Aid to Kenya for 120 million people",
                "Aid to Kenya for $120",
                "Aid to Kenya for 120 $",
                "Aid of USD 120 to Kenya",
                "Aid to Kenya for USD 120",
                "Aid to Kenya for 999",
                "Aid of 120 to Kenya",
                "The 120 aid projects of Kenya",
            )
        ),
        # So is one beside a measure that is no aid, or whose sector it is.
        ("GDP of Kenya for 120", [_part("GDP")], [[]], [()]),
        ("Energy aid (230) to Kenya", [_part("energy aid")], [[]], [()]),
    ],
)
def test_a_code_the_reader_leaves_out_is_posted_or_said(query, parts, codes, unapplied) -> None:
    posted = with_written_codes(question_words(query), parts)
    reading = read_parser_query(posted, query=query)
    assert [part.purpose_codes for part in reading.parts] == codes
    assert list(reading.unapplied) == unapplied
    # A part with the code has no name of the group beside it, which would read the group too.
    if codes == [["120"]] and "health" in query.casefold():
        said = [(part.variable_text, part.qualifiers) for part in reading.parts]
        assert said == [("aid", [])]
    # A sector posted for one part leaves another's own words to it.
    for part, own in zip(reading.parts, parts, strict=True):
        if own.variable_text in {"employment", "exports"}:
            assert part.qualifiers == own.qualifiers


@pytest.mark.parametrize(
    ("query", "parts", "entities"),
    [
        ("Aid from donor code 5", [("aid", ())], [[("donor code 5", "origin")]]),
        (
            "Aid by provider code: 918 in 2020",
            [("aid", ())],
            [[("provider code: 918", "origin")]],
        ),
        ("GDP of country code 404", [("GDP", ())], [[("country code 404", None)]]),
        ("Aid to partner code 248", [("aid", ())], [[("partner code 248", None)]]),
        # It is one of the part that it stands with.
        (
            "World population and aid to recipient code 236",
            [("population", ()), ("aid", ())],
            [[], [("recipient code 236", "destination")]],
        ),
        # A place that the reader states stands.
        ("Aid to Kenya, recipient code 248", [("aid", ("Kenya",))], [[("Kenya", None)]]),
        # The code explains a place that stands before it, or in brackets after it.
        *(
            (query, [("aid", ("Kenya",))], [[("Kenya", None)]])
            for query in (
                "Aid to Kenya in 2020, recipient code 248",
                "Aid to Kenya for health, recipient code 248",
                "Aid to recipient code 248 (Kenya)",
            )
        ),
        # It does not explain another party, on whichever side the reader has it.
        *(
            (query, [("aid", (place,))], [[(place, None), (code, "destination")]])
            for query, place, code in (
                ("US aid to recipient code 248", "US", "recipient code 248"),
                ("US aid, recipient code 248", "US", "recipient code 248"),
                # The query does not write the place that the reader has.
                ("Aid to recipient code 236", "Algeria", "recipient code 236"),
                ("Aid to the recipient with code 236", "Algeria", "recipient with code 236"),
                ("Aid from Norway to recipient code 625", "Norway", "recipient code 625"),
                ("Aid from donor code 5 to recipient code 5", "donor code 5", "recipient code 5"),
            )
        ),
        # Neither the code of something else, nor a number without the word "code".
        *(
            (query, [("aid", ())], [[]])
            for query in (
                "Aid for purpose code 230",
                "Aid for sector code 230",
                "Aid through channel code 41000",
                "Aid for project code 12220",
                "Aid, OECD code 120",
                "Aid by donor 110",
                "Aid by recipient code 2020",
                "Aid by donor code in 2020",
                "Aid by donor code, 120",
                "Aid with a country code 120 million",
            )
        ),
    ],
)
def test_the_code_of_a_party_the_reader_leaves_out_is_a_place(query, parts, entities) -> None:
    parts = [_part(measure, places=places) for measure, places in parts]
    read = with_written_codes(question_words(query), parts)
    assert [
        [(entity.text, entity.role_text) for entity in part.entities or ()] for part in read
    ] == entities


@pytest.mark.parametrize(
    ("query", "places", "code"),
    [
        ("Aid from Germany to recipient code 236", {"Germany": "origin"}, "recipient code 236"),
        ("German aid to recipient code 236 for 15120", {"Germany": "origin"}, "recipient code 236"),
        ("Aid from Germany to country code 404", {"Germany": "origin"}, "country code 404"),
        ("Aid from donor code 5 to Kenya", {"Kenya": "destination"}, "donor code 5"),
        ("US aid to recipient code 248", {"US": "destination"}, "recipient code 248"),
        ("Aid to Kenya, recipient code 248", {"Kenya": "destination"}, None),
        (
            "Aid from Germany to Kenya and to recipient code 236",
            {"Germany": "origin", "Kenya": "destination"},
            "recipient code 236",
        ),
        # A second code, after the one the reader states.
        (
            "Aid from donor code 5 to recipient code 236",
            {"donor code 5": "origin"},
            "recipient code 236",
        ),
        # The code of the place beside it, one the reader states, and no party's.
        (
            "Aid from Germany to Kenya (recipient code 248)",
            {"Germany": "origin", "Kenya": "destination"},
            None,
        ),
        (
            "Aid from Germany to recipient code 236",
            {"Germany": "origin", "recipient code 236": "destination"},
            None,
        ),
        (
            "Aid from Germany to Kenya for 15120",
            {"Germany": "origin", "Kenya": "destination"},
            None,
        ),
        ("Aid from Germany for project code 236", {"Germany": "origin"}, None),
    ],
)
def test_the_code_of_a_party_stands_beside_the_other_party(query, places, code) -> None:
    entities = [{"text": text, "role": role} for text, role in places.items()]
    target = Target.model_validate(
        {"kind": "resolution", "parts": [{"measure": "aid"}], "entities": entities}
    )
    request, _ = _request(target, query=query, routing=False, route_record=None)
    (part,) = request.parts
    assert [entity.text for entity in part.entities or ()] == [*places, *([code] if code else [])]
    assert part.purpose_codes == (["15120"] if "15120" in query else [])


def test_the_door_posts_the_code_a_reader_leaves_out() -> None:
    target = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [{"measure": "GDP"}, {"measure": "aid"}],
            "entities": [{"text": "Kenya"}],
        }
    )
    query = "GDP of Kenya and aid to Kenya for 120"
    request, _ = _request(target, query=query, routing=False, route_record=None)
    assert [part.purpose_codes for part in request.parts] == [[], ["120"]]


def test_the_scan_grows_with_the_query_not_its_square(monkeypatch) -> None:
    calls = 0
    looked_up = CodeIndex.codes_by_tokens

    def counted(self, tokens):
        nonlocal calls
        calls += 1
        return looked_up(self, tokens)

    monkeypatch.setattr(CodeIndex, "codes_by_tokens", counted)
    counts = []
    for words in (150, 300):
        calls = 0
        with_sector_words(question_words("aid " + "word " * words), [_part("aid")])
        counts.append(calls)
    assert 0 < counts[1] <= 2.1 * counts[0]


def test_an_official_name_put_back_reads_whole_as_its_code() -> None:
    index = get_index()
    for row in _OFFICIAL:
        if row["measure"] != "aid":
            continue
        (read,) = read_parser_query(
            [_part("aid", *row["purpose"])], query=f"Aid to Kenya for {row['name']}"
        ).parts
        if not read.variable_text.startswith("aid for "):
            continue
        named = {code.code for code in index.codes_by_text(read.variable_text[len("aid for ") :])}
        assert row["code"] in named, row["name"]


def test_each_place_of_a_question_is_asked_for_a_sector_the_reader_left_out() -> None:
    parts = [
        _part("aid for health").model_copy(update={"entities": [ParsedEntity(text=place)]})
        for place in ("Kenya", "Uganda")
    ]
    reading = read_parser_query(parts, query="Aid to Kenya and to Uganda for health and education")
    assert [part.variable_text for part in reading.parts] == ["aid for health and education"] * 2
