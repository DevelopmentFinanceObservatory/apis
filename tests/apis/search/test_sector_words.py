"""Pins how a reader's part keeps a sector the query names in words
(`sector_words.with_sector_words`): a purpose code the query does not write is dropped, and the
name it stood for, or one the reader left out, is in the measure it stands beside, and
elsewhere a qualifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dfo_apis.search.models.doors.request import PARSED_MAX_PART_QUALIFIERS, ParsedPart
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.entry.interpreted import ReaderContext
from search.engine.entry.normal_form import normalise_read
from search.engine.entry.parser_parts import read_parser_query
from search.engine.entry.part_caps import within_caps
from search.engine.entry.sector_words import with_sector_words

# The fallback's reading of "Aid to Kenya for <name>" for the OECD's name of each CRS sector.
_OFFICIAL = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "sector_name_readings.json").read_text()
)

# "Industry" is posted as a place, which claims the word. "Government & Civil Society-general" and
# "Disaster Prevention & Preparedness" are no purpose's name in the index, and the second's
# reading posts no code to show it is missing.
_LEFT_AS_READ = {"321", "740"}
_UNNAMED = {"151"}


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
def test_an_official_sector_name_is_in_the_measure(row) -> None:
    part = _part(row["measure"], *row["purpose"], places=tuple(row.get("entities", ["Kenya"])))
    reading = read_parser_query([part], query=f"Aid to Kenya for {row['name']}")
    (read,) = reading.parts
    assert read.purpose_codes == []
    if row["code"] in _LEFT_AS_READ:
        assert read == part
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
        # A number the query writes is asked for, whatever name stands beside it.
        ("aid for 151 in Kenya", _part("aid", "151"), "aid", ["151"], []),
        ("Aid for health (120) to Kenya", _part("aid", "120"), "aid", ["120"], []),
        ("12220 primary care aid to Kenya", _part("aid", "12220"), "aid", ["12220"], []),
        # Digits of another number, and a number that counts something, write no code.
        ("aid for 15110 in Kenya", _part("aid", "151"), "aid", [], ["15110"]),
        ("Aid to Kenya of 1,120 million", _part("aid", "120"), "aid", [], ["million"]),
        (
            "Aid to 430 districts of Kenya for tourism",
            _part("aid", "430"),
            "aid for tourism",
            [],
            [],
        ),
        # A name stands before the measure or after "for", "in" or "on".
        ("Energy policy aid to Kenya", _part("aid", "23110"), "Energy policy aid", [], []),
        ("Food aid to Kenya", _part("aid", "520"), "Food aid", [], []),
        (
            "Aid to Kenya for basic nutrition",
            _part("aid", "12240"),
            "aid for basic nutrition",
            [],
            [],
        ),
        # A purpose within a sector counts only after a preposition.
        ("Basic nutrition aid to Kenya", _part("aid", "12240"), "aid", [], ["Basic nutrition"]),
        (
            f"Which donors lead aid to Kenya for {_CPS}?",
            _part("aid", "152"),
            "aid for Conflict, Peace and Security",
            [],
            [],
        ),
        (
            f"According to official statistics, aid to Kenya for {_CPS}",
            _part("aid", "152"),
            "aid for Conflict, Peace and Security",
            [],
            [],
        ),
        # The words beside a name, and another sector, are its qualifiers. A time is none, nor is
        # a word that may be the place under another name.
        (
            "aid to Kenya for rural water supply and sanitation",
            _part("aid", "140"),
            "aid for water supply and sanitation",
            [],
            ["rural"],
        ),
        ("Energy and tourism aid to Kenya", _part("aid", "230"), "tourism aid", [], ["Energy"]),
        (
            "Aid to Kenya for Communications last year",
            _part("aid", "220"),
            "aid for Communications",
            [],
            [],
        ),
        ("Kenyan energy aid", _part("aid", "230"), "energy aid", [], []),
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
        ("aid to Kenya for basic nutrition", _part("aid"), "aid", [], []),
        ("aid to Kenya for my report", _part("aid"), "aid", [], []),
        ("aid to Kenya for 330 million people", _part("aid"), "aid", [], []),
        # "AIDS" is a name of 13040.
        ("aids to Kenya", _part("aid"), "aid", [], []),
        # A measure that is no aid has no sector to lose.
        ("GDP of Kenya for my essay on education", _part("GDP"), "GDP", [], []),
        ("Population of Kenya for a project on forests", _part("population"), "population", [], []),
        ("GDP of Kenya in PPP dollars", _part("GDP"), "GDP", [], []),
    ],
)
def test_a_purpose_code_is_one_the_query_writes(query, part, measure, codes, qualifiers) -> None:
    (read,) = read_parser_query([part], query=query).parts
    assert (read.variable_text, read.purpose_codes, read.qualifiers) == (measure, codes, qualifiers)


@pytest.mark.parametrize(
    ("query", "parts", "expected"),
    [
        # A name joins the measure it stands before, else the nearest one before it.
        (
            "GDP and aid to Kenya for communications",
            [_part("GDP"), _part("aid")],
            [("GDP", []), ("aid for communications", [])],
        ),
        (
            "Health aid and aid for communications to Kenya",
            [_part("health aid", "120"), _part("aid")],
            [("health aid", []), ("aid for communications", [])],
        ),
        (
            f"Education aid by sub-sector and {_EDUCATION} aid to Kenya",
            [_part("education aid"), _part("aid", "110")],
            [("education aid", []), (f"{_EDUCATION} aid", [])],
        ),
        # That measure is no aid, so the name joins none.
        (
            "Aid to Kenya and GDP of Kenya for my essay on education",
            [_part("aid"), _part("GDP")],
            [("aid", ["education"]), ("GDP", [])],
        ),
        # A part that lost a code says so, whatever its measure asks for.
        (
            "Disbursements to Kenya for energy",
            [_part("disbursements", "230")],
            [("disbursements", ["energy"])],
        ),
        (
            "Aid to Kenya and energy disbursements to Uganda",
            [_part("aid"), _part("disbursements", "230", places=("Uganda",))],
            [("aid", ["energy"]), ("disbursements", ["energy"])],
        ),
        # Another aid part that names no sector has the name as a qualifier.
        (
            "Compare aid to Kenya and aid to Uganda for tourism",
            [_part("aid"), _part("aid", places=("Uganda",))],
            [("aid", ["tourism"]), ("aid for tourism", [])],
        ),
        (
            "Aid to Kenya for tourism versus aid to Uganda for tourism",
            [_part("aid for tourism"), _part("aid", "332", places=("Uganda",))],
            [("aid for tourism", []), ("aid", ["tourism"])],
        ),
        (
            "Aid to Kenya for widgets and aid to Uganda for tourism",
            [_part("aid", "998"), _part("aid for tourism", places=("Uganda",))],
            [("aid", ["widgets"]), ("aid for tourism", [])],
        ),
        # One place for two measures.
        (
            f"Aid to Kenya for Communications and for {_CPS}",
            [_part("aid"), _part("aid", "152")],
            [("aid", ["Communications", "Conflict, Peace and Security"])] * 2,
        ),
        # Parts posted in another order than the query asks them.
        (
            "Aid to Kenya for energy policy and aid to Uganda for tourism",
            [_part("aid", "332", places=("Uganda",)), _part("aid", "23110")],
            [("aid for tourism", []), ("aid for energy policy", [])],
        ),
        # The places do not say which "aid" is whose.
        (
            "Uganda and Kenya: aid to Kenya for energy and aid to Uganda for tourism",
            [_part("aid", "230"), _part("aid", "332", places=("Uganda",))],
            [("aid", ["energy", "tourism"])] * 2,
        ),
    ],
)
def test_a_name_joins_the_measure_it_stands_beside(query, parts, expected) -> None:
    read = read_parser_query(parts, query=query).parts
    assert [(part.variable_text, part.qualifiers) for part in read] == expected
    assert all(part.purpose_codes == [] for part in read)


@pytest.mark.parametrize(
    "query",
    ["Aid to Kenya for {} and aid to Uganda for {}", "{} aid to Kenya and {} aid to Uganda"],
)
@pytest.mark.parametrize("coded", [(True, True), (True, False), (False, True), (False, False)])
def test_no_name_joins_the_other_parts_measure(query, coded) -> None:
    """Each official name asked first beside the next in the list asked second: no measure has a
    word of the other's name alone, and a part that lost a code has its name or a qualifier."""
    names = [row["name"] for row in _OFFICIAL]
    for pair in zip(names, [*names[1:], names[0]], strict=True):
        parts = [
            _part("aid", *(["999"] if code else []), places=(place,))
            for code, place in zip(coded, ("Kenya", "Uganda"), strict=True)
        ]
        read = read_parser_query(parts, query=query.format(*pair)).parts
        for i, part in enumerate(read):
            held, own, other = (
                set(folded_words(text)) for text in (part.variable_text, pair[i], pair[1 - i])
            )
            assert not held & (other - own - {"and"}), pair
            assert not coded[i] or held >= own or part.qualifiers, pair


def test_an_ampersand_in_a_readers_measure_is_and() -> None:
    parts = [_part("aid for Government & Civil Society"), _part("R&D spending")]
    reader = ReaderContext(query="", reader="parser", unclaimed=(), every_place=frozenset())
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
        with_sector_words(
            [_part("aid")], query="aid " + "word " * words, claimed=["aid"], index=get_index()
        )
        counts.append(calls)
    assert 0 < counts[1] <= 2.1 * counts[0]


def test_an_official_name_put_back_reads_whole_as_its_code() -> None:
    index = get_index()
    for row in _OFFICIAL:
        if row["measure"] != "aid" or row["code"] in _UNNAMED | {"740"}:
            continue
        (read,) = read_parser_query(
            [_part("aid", *row["purpose"])], query=f"Aid to Kenya for {row['name']}"
        ).parts
        named = {code.code for code in index.codes_by_text(read.variable_text[len("aid for ") :])}
        assert row["code"] in named, row["name"]
