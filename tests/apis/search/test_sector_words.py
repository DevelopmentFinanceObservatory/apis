"""Pins how a reader's part keeps a sector the query names in words
(`sector_words.with_sector_words`): a purpose code the query does not write is dropped, and the
name it stood for, or one the reader left out, is in the part's measure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dfo_apis.search.models.doors.request import ParsedPart
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.entry.parser_parts import read_parser_query

# The fallback's reading of "Aid to Kenya for <name>" for the OECD's name of each CRS sector.
_OFFICIAL = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "sector_name_readings.json").read_text()
)

# "Industry" is posted as a place, which claims the word. "Disaster Prevention & Preparedness"
# is no purpose's name in the index, and its reading posts no code to show it is missing.
_LEFT_AS_READ = {"321", "740"}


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
    held = set(folded_words(read.variable_text))
    assert held >= set(folded_words(row["name"]))
    assert reading.unclaimed == ()


@pytest.mark.parametrize(
    ("query", "part", "measure", "codes", "qualifiers"),
    [
        # A number the query writes is asked for.
        ("aid for 151 in Kenya", _part("aid", "151"), "aid", ["151"], []),
        # Part of a longer number is none.
        ("aid for 15110 in Kenya", _part("aid", "151"), "aid for 15110", [], []),
        # A name before its measure goes back before it.
        ("Energy policy aid to Kenya", _part("aid", "23110"), "Energy policy aid", [], []),
        ("Food aid to Kenya", _part("aid", "520"), "Food aid", [], []),
        # The words beside a name stay with it, for the coverage rule to judge.
        (
            "aid to Kenya for rural tourism",
            _part("aid", "332"),
            "aid for rural tourism",
            [],
            [],
        ),
        # One of them may be the posted place under another name.
        (
            "Kenyan energy aid",
            _part("aid", "230"),
            "energy aid",
            [],
            [],
        ),
        # A phrase that names no purpose, standing where a sector does.
        ("aid to Kenya for widgets", _part("aid", "998"), "aid for widgets", [], []),
        # Elsewhere, it is a qualifier, which the answer applies or says it did not.
        ("aid to Kenya, widgets", _part("aid", "998"), "aid", [], ["widgets"]),
        # The measure has the sector, so its code adds nothing.
        ("health aid to Kenya", _part("health aid", "120"), "health aid", [], []),
        # With no code: a sector's name where a sector stands, and nothing else.
        ("aid to Kenya for tourism", _part("aid"), "aid for tourism", [], []),
        ("aid to Kenya for my report", _part("aid"), "aid", [], []),
        ("GDP of Kenya in PPP dollars", _part("GDP"), "GDP", [], []),
        # A word of the measure, in the plural, names no purpose: "AIDS" is one of 13040's.
        ("aids to Kenya", _part("aid"), "aid", [], []),
    ],
)
def test_a_purpose_code_is_one_the_query_writes(query, part, measure, codes, qualifiers) -> None:
    (read,) = read_parser_query([part], query=query).parts
    assert (read.variable_text, read.purpose_codes, read.qualifiers) == (measure, codes, qualifiers)


@pytest.mark.parametrize(
    ("query", "measures"),
    [
        ("Energy policy aid and tourism aid to Kenya", ["Energy policy aid", "tourism aid"]),
        # Three names for two parts: no word says whose each is.
        ("aid for energy, tourism and forestry to Kenya", ["aid", "aid"]),
    ],
)
def test_parts_take_names_in_query_order_or_none(query, measures) -> None:
    parts = [_part("aid", "231"), _part("aid", "332")]
    read = read_parser_query(parts, query=query).parts
    assert [part.variable_text for part in read] == measures
    assert all(part.purpose_codes == [] for part in read)


def test_an_official_name_put_back_reads_whole_as_its_code() -> None:
    index = get_index()
    put_back = [row for row in _OFFICIAL if row["measure"] == "aid"]
    # Neither name is a purpose's in the index.
    unnamed = {"151", "740"}
    for row in put_back:
        (read,) = read_parser_query(
            [_part("aid", *row["purpose"])], query=f"Aid to Kenya for {row['name']}"
        ).parts
        named = {code.code for code in index.codes_by_text(read.variable_text[len("aid for ") :])}
        assert (row["code"] in named) is (row["code"] not in unnamed), row["name"]
