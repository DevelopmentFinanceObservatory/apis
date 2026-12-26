"""An interpreted part refuses to exist when it breaks the reading's invariants
(`InterpretedPart.__post_init__`, `parsed._check_phrase_partition`). Every recorded
reading keeps them (`test_reader_closure.py`)."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.doors.request import Operation, ParsedPart
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.scope.state import ScopeIntake
from search.engine.entry.interpreted import InterpretedPart, ReaderContext
from search.engine.entry.parsed import _check_phrase_partition, interpret_parts
from search.engine.entry.parsed_fields import QualifierReading
from tests.apis.search.support._reading import entity, target
from tests.apis.search.test_reader_closure import _read


def _part() -> InterpretedPart:
    request = _read(
        "parser",
        "aid to Kenya in 2020",
        target(
            measures=["aid"],
            entities=[entity("Kenya", "destination")],
            dates=[{"kind": "point", "start": "2020"}],
        ),
    )
    assert request is not None
    return request.parts[0]


def test_a_read_part_keeps_the_invariants() -> None:
    part = _part()
    assert dataclasses.replace(part) == part


@pytest.mark.parametrize(
    "change",
    [
        {"open_axes": frozenset({"destination"})},
        {
            "operations": (Operation(verb="forecast", phrase="2050", target_year=2050),),
            "dates": (ExtractedDate(kind="point", start="2050", end="2050"),),
        },
    ],
    ids=["axis-open-and-bound", "forecast-keeps-its-target"],
)
def test_a_part_breaking_an_invariant_is_refused(change: dict) -> None:
    """A side open while an entity's role binds it, and a forecast whose target year stays
    among the dates, are faults of the code that built the part."""
    with pytest.raises(AssertionError, match="/input/parts/0"):
        dataclasses.replace(_part(), **change)


@pytest.mark.parametrize(
    ("reading", "consumed", "bind", "lands"),
    [
        (QualifierReading(dropped=("top 5",)), (), ("top 5",), True),
        (QualifierReading(dropped=("top 5",)), ("top 5",), ("top 5",), False),
        (QualifierReading(), (), (), False),
    ],
    ids=["once", "twice", "nowhere"],
)
def test_each_posted_phrase_lands_in_exactly_one_place(
    reading: QualifierReading, consumed: tuple[str, ...], bind: tuple[str, ...], lands: bool
) -> None:
    """A phrase an operation states and the bind reads as well, or one no place holds, is
    refused."""
    part = ParsedPart(variable_text="aid", qualifiers=["top 5"])

    def check() -> None:
        _check_phrase_partition(
            part,
            pointer="/input/parts/0",
            reading=reading,
            consumed=consumed,
            intake=ScopeIntake(),
            bind=bind,
        )

    if lands:
        check()
    else:
        with pytest.raises(AssertionError, match="/input/parts/0"):
            check()


@pytest.mark.parametrize("reader", [None, "parser"], ids=["posted", "read"])
@pytest.mark.parametrize(
    "fields",
    [
        {"qualifiers": ["120"], "purpose_codes": ["120"]},
        {"qualifiers": ["secondary education", "113"]},
        {"qualifiers": ["top 5 donors", "Top 5 donors"]},
        {"qualifiers": ["By top 5 donors"], "breakdowns": ["top 5 donors"]},
    ],
    ids=["code", "name-and-its-code", "rank-in-two-cases", "rank-and-breakdown"],
)
def test_a_phrase_posted_twice_is_read_once(fields: dict, reader: str | None) -> None:
    """A purpose code or a rank owns the phrase, so the bind does not read it again and warn."""
    (part,) = interpret_parts(
        [ParsedPart.model_validate({"variable_text": "aid", **fields})],
        pointer_prefixes=["/input/parts/0"],
        reader=ReaderContext(query="", reader=reader) if reader else None,
    ).parts
    assert part.bind_phrases == ()
