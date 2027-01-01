"""The names of `SECTOR_CHOICES` a part asks for aid by, and what reads them."""

import gc
import weakref

import pytest

from dfo_apis.search.models.request import ParsedPart
from dfo_data_tools.indexes.code_index.model.scope_conventions import SECTOR_CHOICES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.question_words import _longest_name, _records
from search.engine.purpose_words import following_words, other_name_pairs, purpose_only_words
from search.engine.region.phase_rank_bind import (
    _closest_sectors,
    _purpose_word_readers,
    _purpose_words,
)
from search.engine.sector_choices import (
    _flow_names,
    named_choices,
    sector_readings,
    with_added_codes,
)
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH
from tests.data_tools.indexes.code_index.support import load_index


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
        ("aid for primary education, basic nutrition and sanitation", [], ["sanitation"]),
        ("aid for basic nutrition and the hospitals", [], ["hospitals"]),
        ("aid", ["basic nutrition and hospitals"], ["hospitals"]),
        ("aid for basic education in schools", [], []),
        ("aid for basic nutrition", ["hospitals"], []),
        ("aid for rural energy and hospitals", [], []),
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


@pytest.mark.parametrize(
    ("text", "readings"),
    [
        (
            "aid for primary education, basic drinking water supply and sanitation",
            [
                (["140"], "aid for primary education"),
                (["14022", "14032"], "aid for primary education and basic drinking water supply"),
            ],
        ),
        (
            "basic drinking water supply and sanitation aid",
            [(["140"], "aid"), (["14022", "14032"], "basic drinking water supply aid")],
        ),
        (
            "aid for basic health care and secondary education",
            [(["113", "11260"], "aid for basic health care")],
        ),
        # 113 and 11260 lie in 110, as do both sectors of "schools".
        ("aid for education and secondary education", [([], "aid for education")]),
        ("aid for education and schools", [([], "aid for education")]),
        # "Health" is 120 and 130, which hold both meanings of "maternal health".
        ("aid for health and maternal health", [([], "aid for health")]),
    ],
)
def test_official_names_in_the_list_stay_beside_the_codes(text, readings):
    part = ParsedPart(variable_text=text)
    _, asked = sector_readings(part)
    assert [(own.purpose_codes, own.variable_text) for _, own in asked] == readings
    assert all(label.strip('"') for label, _ in asked)
    assert with_added_codes(part) == (asked[0][1] if len(asked) == 1 else part)


@pytest.mark.parametrize(
    ("text", "readings"),
    [
        (
            "emergency food aid and refugees",
            [("emergency food aid", ["930"]), ("aid", ["720"])],
        ),
        # Two meanings of one label are one.
        ("aid for humanitarian aid and emergency", [("aid for humanitarian aid", [])]),
    ],
)
def test_a_flow_inside_a_name_leaves_readings_that_can_be_asked(text, readings):
    _, asked = sector_readings(ParsedPart(variable_text=text))
    assert [(part.variable_text, part.purpose_codes) for _, part in asked] == readings


def test_a_long_list_of_names_that_can_mean_several_sectors_has_no_readings():
    names = [choice.words[0] for choice in SECTOR_CHOICES if len(choice.readings) > 1][:8]
    part = ParsedPart(variable_text=f"aid for {' and '.join(names)}")
    assert len(named_choices(part.variable_text)) == 8
    assert sector_readings(part) == ((), [])
    assert with_added_codes(part) == part


def test_a_qualifier_keeps_its_official_names():
    part = ParsedPart(variable_text="aid", qualifiers=["basic nutrition and secondary education"])
    read = with_added_codes(part)
    assert (read.variable_text, read.qualifiers) == ("aid", ["basic nutrition"])
    assert read.purpose_codes == ["113", "11260"]


@pytest.mark.parametrize("words", [["democracy"], ["democracy", "promotion"]])
def test_the_guard_reads_a_name_no_code_has(words):
    index = get_index()
    assert "democracy" in _purpose_words(index, frozenset(), frozenset())
    assert [ref.ref for ref in _closest_sectors(words, index)] == [
        "CRSPurposeCode15150",
        "CRSPurposeCode151",
        "CRSPurposeCode150",
    ]


def test_no_word_memo_keeps_a_replaced_index_alive():
    index = load_index(FIXTURE_PATH)
    _records(index)("aid for primary education")
    _purpose_word_readers(index)(frozenset(), frozenset())
    for memo in (_longest_name, other_name_pairs, purpose_only_words, following_words, _flow_names):
        memo(index)
    held = weakref.ref(index)
    del index
    gc.collect()

    assert held() is None
