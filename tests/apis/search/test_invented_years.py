"""Pins which years of a reader's the raw_text door leaves out or reads as a last year."""

from __future__ import annotations

import pytest

from dfo_apis.search.runtime.answer_profile import V2, answering
from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.entry.parser_read import _request

_POINT_2026 = [{"kind": "point", "start": "2026", "end": "2026"}]
_WHO = "World Health Organisation"


def _aid(**fields: object) -> dict:
    return {"measure": "aid", "entities": [{"text": "Kenya", "role": "destination"}], **fields}


def _gdp(**fields: object) -> dict:
    return {"measure": "GDP", "entities": [{"text": "Kenya"}], **fields}


def _dates(query: str, parts: list[dict]) -> list[list[tuple]]:
    target = Target.model_validate({"kind": "resolution", "parts": parts})
    request, _ = _request(target, query=query, routing=False, route_record=None)
    return [[(d.kind, d.start) for d in part.dates or ()] for part in request.parts]


@pytest.mark.parametrize(
    ("query", "parts"),
    [
        (
            f"{_WHO} aid to Kenya for 120, and the GDP of Kenya",
            [
                _aid(purpose=["120"], entities=[{"text": _WHO}, {"text": "Kenya"}]),
                _gdp(dates=_POINT_2026),
            ],
        ),
        (
            f"{_WHO} aid to Kenya for 120, and the GDP of Kenya?",
            [
                _aid(
                    purpose=["120"],
                    entities=[{"text": _WHO}, {"text": "Kenya"}],
                    dates=_POINT_2026,
                ),
                _gdp(dates=_POINT_2026),
            ],
        ),
        (
            "Aid to Kenya for energy and tourism, and GDP of Kenya",
            [
                _aid(purpose=["energy"], dates=_POINT_2026),
                _aid(purpose=["tourism"], dates=_POINT_2026),
                _gdp(dates=_POINT_2026),
            ],
        ),
        # A reader writes the currency as a code, so no field holds "euros".
        (
            "Aid to Kenya for 120 in euros",
            [_aid(purpose=["120"], unit={"currency": "EUR"}, dates=_POINT_2026)],
        ),
        ("Aid in 120 countries", [{"measure": "aid", "dates": _POINT_2026}]),
        (
            "ODA commitments of Japan for 210 to Vietnam",
            [
                {
                    "measure": "ODA commitments",
                    "purpose": ["210"],
                    "entities": [{"text": "Japan"}, {"text": "Vietnam"}],
                    "dates": [{"kind": "point", "start": "2010"}],
                }
            ],
        ),
    ],
)
def test_a_year_the_question_does_not_give_is_left_out(query, parts) -> None:
    assert not any(_dates(query, parts))


@pytest.mark.parametrize(
    ("query", "date"),
    [
        ("Aid to Kenya in 2020", {"kind": "point", "start": "2020"}),
        ("Aid to Kenya in FY19", {"kind": "point", "start": "2019"}),
        ("Aid to Kenya last year", {"kind": "point", "start": "2025"}),
        ("Aid to Kenya now", {"kind": "point", "start": "2026"}),
        # "current" can mean the prices, and the year stays all the same.
        ("Aid to Kenya in current prices", {"kind": "point", "start": "2026"}),
        # A word that no field holds may be what the year comes from.
        ("Aid to Kenya after the earthquake", {"kind": "point", "start": "2010"}),
        ("Aid to Kenya at independence", {"kind": "point", "start": "1963"}),
        # A range, of which the question can write one end.
        ("Aid to Kenya since 2015", {"kind": "range", "start": "2015", "end": "2026"}),
        ("Aid to Kenya", {"kind": "range", "start": "2015"}),
        ("Aid to Kenya", {"kind": "latest"}),
    ],
)
def test_a_year_the_question_may_give_stays(query, date) -> None:
    ((kept,),) = _dates(query, [_aid(dates=[date])])
    assert kept == (date["kind"], int(date["start"]) if "start" in date else None)


@pytest.mark.parametrize(
    ("query", "year", "bound"),
    [
        ("GDP of Kenya by 2015", "2015", True),
        ("GDP of Kenya in 2015", "2015", False),
        # The question also names the year itself.
        ("GDP of Kenya in 2015 and what it came to by 2015", "2015", False),
        # A forecast's target.
        ("GDP of Kenya by 2090", "2090", False),
    ],
)
def test_a_past_year_after_by_is_the_last_of_an_open_range(query, year, bound) -> None:
    parts = [_gdp(dates=[{"kind": "point", "start": year}])]
    with answering(V2):
        ((read,),) = _dates(query, parts)
    assert read == (("range", None) if bound else ("point", int(year)))
    assert _dates(query, parts) == [[("point", int(year))]]
