"""The names of `SECTOR_CHOICES` a part asks for aid by, and what reads them."""

import pytest

from dfo_apis.search.models.doors.request import ParsedPart
from dfo_data_tools.indexes.code_index.model.scope_conventions import SECTOR_CHOICES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.entry.parsed import interpret_parts
from search.engine.region.phase_rank_bind import _closest_sectors, _purpose_words
from search.engine.sector_choices import named_choices, sector_readings


def test_every_reading_is_of_codes_the_index_holds():
    codes = {c for choice in SECTOR_CHOICES for reading in choice.readings for c in reading}
    assert not [c for c in codes if get_index().code_by_code("crsPurpose", c) is None]


@pytest.mark.parametrize("word", [w for choice in SECTOR_CHOICES for w in choice.words])
def test_a_name_beside_an_official_flow_is_read(word):
    assert [name.text for name in named_choices(f"ODA disbursements for {word}")] == [word]


@pytest.mark.parametrize(
    ("text", "qualifiers", "names"),
    [
        ("aid to refugees", [], ["refugees"]),
        ("democracy and justice aid", [], ["democracy", "justice"]),
        ("aid", ["democracy"], ["democracy"]),
        ("food security aid", [], ["food security"]),
        ("literacy rate", [], []),
        ("hospital beds", [], []),
        ("community justice aid", [], []),
        ("aid excluding democracy", [], []),
        ("water supply and sanitation aid", [], []),
    ],
)
def test_a_part_asks_by_a_name_only_where_it_says_no_more(text, qualifiers, names):
    assert [name.text for name in named_choices(text, qualifiers)] == names


@pytest.mark.parametrize(
    ("names", "codes"),
    [
        (
            "democracy and hospital",
            [[first, second] for first in ("15150", "151", "150") for second in ("12230", "12191")],
        ),
        # 15150 lies in 151, and 151 in 150.
        ("democracy and governance", [["151"], ["150"]]),
        ("justice and security", [["15130", "152"], ["15130", "15210"], ["152"]]),
        ("refugee and emergency", [["930", "720"], ["930", "700"], ["720"], ["700"]]),
    ],
)
def test_each_reading_posts_its_codes_in_place_of_the_names(names, codes):
    part = ParsedPart(variable_text=f"net {names} ODA")
    _, readings = sector_readings(part)
    assert [reading.purpose_codes for _, reading in readings] == codes
    assert [label.count('"') for label, _ in readings] == [2 * len(posted) for posted in codes]
    assert {reading.variable_text for _, reading in readings} == {"net ODA"}
    assert sector_readings(readings[0][1]) == ((), [])
    assert sector_readings(ParsedPart(variable_text="civil society aid")) == ((), [])


def test_a_name_of_one_reading_is_read_as_its_codes():
    posted = ParsedPart(variable_text="secondary education aid")
    (part,) = interpret_parts([posted], pointer_prefixes=["/input/parts/0"]).parts
    assert part.restatement is not None
    assert part.restatement.purpose_codes == ["113", "11260"]


@pytest.mark.parametrize("words", [["democracy"], ["democracy", "promotion"]])
def test_the_guard_reads_a_name_no_code_has(words):
    index = get_index()
    assert "democracy" in _purpose_words(index, frozenset(), frozenset())
    assert [ref.ref for ref in _closest_sectors(words, index)] == [
        "CRSPurposeCode15150",
        "CRSPurposeCode151",
        "CRSPurposeCode150",
    ]
