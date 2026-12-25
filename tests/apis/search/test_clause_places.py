"""Pins that each part of a question has the places of its own clause (`clause_places`), and that
a reading which has lost a place or a clause goes to the second reader. The readings are the
parser model's own of these questions."""

from __future__ import annotations

import asyncio
import time

import pytest

from dfo_apis.search.models.doors.request import ParsedInput
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_fallback import FallbackRead
from search.engine.entry import parser_read
from search.engine.entry.clause_places import lost_places
from tests.fixtures import FakeLLM


def _target(*parts: tuple[str, str], shared: str = "") -> Target:
    """A reading of `parts`, each a measure and its places, and the places they share. A place is
    written with its side, and "!" where it is left out: "to Africa, !to Kenya"."""
    return Target.model_validate(
        {
            "kind": "resolution",
            "parts": [{"measure": m, "entities": _entities(places)} for m, places in parts],
            "entities": _entities(shared),
        }
    )


def _entities(places: str) -> list[dict]:
    roles = {"to": "destination", "from": "origin", "in": None}
    split = [place.split(" ", 1) for place in places.split(", ") if place]
    return [
        {"text": text, "role": roles[side.lstrip("!")], "excluded": side.startswith("!")}
        for side, text in split
    ]


def _places(request: ParsedInput) -> list[str]:
    return [
        ", ".join(
            f"{'!' if entity.excluded else ''}{entity.role_text or 'in'} {entity.text}"
            for entity in part.entities or ()
        )
        for part in request.parts
    ]


def _read(target: Target, query: str) -> ParsedInput:
    return parser_read._request(target, query=query, routing=False, route_record=None)[0]


_HEALTH, _EDUCATION, _ENERGY = "aid for health", "aid for education", "aid for energy"


@pytest.mark.parametrize(
    ("query", "target", "places"),
    [
        (
            "Aid to Kenya for health and aid to Uganda for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Kenya"),
            ["to Kenya", "to Uganda"],
        ),
        (
            "Aid to Kenya for health and to Uganda for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Kenya"),
            ["to Kenya", "to Uganda"],
        ),
        (
            "Aid to Kenya for health and aid to Uganda for conflict, peace & security",
            _target((_HEALTH, ""), ("aid for conflict, peace & security", ""), shared="to Kenya"),
            ["to Kenya", "to Uganda"],
        ),
        # The reader's words for the sector are the last of its name, after a comma.
        (
            "Aid to Kenya for health and aid to Uganda for conflict, peace & security",
            _target((_HEALTH, ""), ("aid for peace and security", ""), shared="to Kenya"),
            ["to Kenya", "to Uganda"],
        ),
        (
            "Aid to Kenya for schools and aid to Uganda for clinics",
            _target(("aid for school", ""), ("aid for clinics", ""), shared="to Kenya"),
            ["to Kenya", "to Uganda"],
        ),
        (
            "Aid from Germany for health and aid from France for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="from Germany"),
            ["from Germany", "from France"],
        ),
        (
            "Aid from Germany for health and from France for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="from Germany, from France"),
            ["from Germany", "from France"],
        ),
        (
            "German aid for health and French aid for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="from Germany"),
            ["from Germany", "from France"],
        ),
        (
            "Aid from Germany to Kenya for health and to Uganda for education",
            _target((_HEALTH, "from Germany"), (_EDUCATION, "to Uganda")),
            ["from Germany, to Kenya", "to Uganda, from Germany"],
        ),
        (
            "Aid from Japan to Kenya for health in 2020, to Uganda for education in 2021 "
            "and to Ghana for energy in 2022",
            _target((_HEALTH, "from Japan"), (_EDUCATION, "to Uganda"), (_ENERGY, "to Ghana")),
            ["from Japan, to Kenya", "to Uganda, from Japan", "to Ghana, from Japan"],
        ),
        # A clause that writes its measure has no donor of the clause before it.
        (
            "Aid from Germany to Kenya for health and aid to Uganda for education",
            _target((_HEALTH, "from Germany"), (_EDUCATION, "to Uganda")),
            ["from Germany, to Kenya", "to Uganda"],
        ),
        (
            "Aid to Kenya for health and Uganda for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Kenya"),
            ["to Kenya", "to Uganda"],
        ),
        (
            "Aid to Africa except Kenya for health and to Kenya for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Africa, !to Kenya"),
            ["to Africa, !to Kenya", "to Kenya"],
        ),
        (
            "Aid from Germany to Mali for health and aid from France to Mali for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="from Germany, to Mali"),
            ["from Germany, to Mali", "to Mali, from France"],
        ),
        (
            "Aid to Kenya for health, aid to Uganda for education and aid to Ghana for energy",
            _target((_HEALTH, ""), (_EDUCATION, ""), (_ENERGY, ""), shared="to Kenya"),
            ["to Kenya", "to Uganda", "to Ghana"],
        ),
    ],
)
def test_a_part_has_the_places_of_its_own_clause(query, target, places) -> None:
    assert _places(_read(target, query)) == places


@pytest.mark.parametrize(
    ("query", "target"),
    [
        (f"Aid to Kenya for health and {rest}", _target((_HEALTH, ""), (_EDUCATION, ""), shared=to))
        for rest, to in (
            ("education", "to Kenya"),
            ("for education", "to Kenya"),
            ("aid for education", "to Kenya"),
        )
    ]
    + [
        (
            "Aid to Kenya and Uganda for health and education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Kenya, to Uganda"),
        ),
        (
            "Aid to Kenya, Uganda and Ghana for health",
            _target((_HEALTH, "to Kenya, to Uganda, to Ghana")),
        ),
        ("Aid to Kenya and aid to Uganda", _target(("aid", "to Kenya, to Uganda"))),
        (
            "Health aid to Kenya and education aid to Uganda",
            _target(("health aid", "to Kenya"), ("education aid", "to Uganda")),
        ),
        (
            "Number of Syrian refugees in Turkey and asylum seekers in Germany",
            _target(("number of Syrian refugees", "in Turkey"), ("asylum seekers", "in Germany")),
        ),
        (
            "Aid to Turkey per Syrian refugee for health and to Jordan for education",
            _target(
                ("aid per Syrian refugee for health", "to Turkey"),
                ("aid per Syrian refugee for education", "to Jordan"),
            ),
        ),
        (
            "Aid to Africa except Kenya for health and to Asia for education",
            _target((_HEALTH, "to Africa, !to Kenya"), (_EDUCATION, "to Asia")),
        ),
        (
            "Loans from China to Kenya for energy and grants to Uganda for health",
            _target(
                ("loans for energy", "from China, to Kenya"), ("grants for health", "to Uganda")
            ),
        ),
        (
            "Aid from Germany to Mali for health and aid from France to Mali for education",
            _target((_HEALTH, "from Germany, to Mali"), (_EDUCATION, "from France, to Mali")),
        ),
        (
            "German health aid to Kenya and French education aid to Mali",
            _target(
                ("health aid", "from Germany, to Kenya"), ("education aid", "from France, to Mali")
            ),
        ),
        (
            "Zimbabwe debt service to China % of all debt service",
            _target(
                ("debt service", "to Zimbabwe, from China"), ("all debt service", "to Zimbabwe")
            ),
        ),
        # A place next to both measures is in neither clause for sure.
        (
            "unemployment rate in Czech Republic and U.S. ODA",
            _target(("unemployment rate", "in Czech Republic"), ("ODA", "from U.S.")),
        ),
        # "US" is a currency here, "PS" and "EST" pieces of codes, and "AND" is Andorra's code.
        (
            "imports in US$ and ratio of health expenditure to GDP of Montenegro",
            _target(
                ("imports", ""), ("ratio of health expenditure to GDP", ""), shared="in Montenegro"
            ),
        ),
        (
            "show me MALARIA_EST_MORTALITY vs DT.TDS.PROP.PS.CD for Morocco",
            _target(("MALARIA_EST_MORTALITY", ""), ("DT.TDS.PROP.PS.CD", ""), shared="in Morocco"),
        ),
        (
            "SELECT gdp, population FROM stats WHERE country = 'Turkey' AND year >= 2020",
            _target(("GDP", ""), ("population", ""), shared="in Turkey"),
        ),
    ],
)
def test_a_right_reading_stays(monkeypatch, query, target) -> None:
    read = _read(target, query)
    monkeypatch.setattr(parser_read, "with_clause_places", lambda parts, **_: list(parts))
    assert read == _read(target, query)
    assert _reason(monkeypatch, query, target)[0] is None


def _reason(monkeypatch, query: str, target: Target):
    """Why the second reader reads `query` after the parser read `target`, or None, and what is
    stated as wrong when it reads the same."""

    async def parse(*_args, **_kwargs) -> parser_service.ParserReply:
        return parser_service.ParserReply(target, model="test", route="fast", service_ms=1.0)

    async def gemini(*_args, **_kwargs) -> FallbackRead:
        return FallbackRead(target=target, reader="test", usage=None)

    update = {"parser_service_url": "http://parser.test"}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))
    monkeypatch.setattr(parser_service, "parse", parse)
    monkeypatch.setattr(parser_read, "read_with_gemini", gemini)
    read = asyncio.run(
        parser_read.read_query(query, llm=FakeLLM(), deadline=time.monotonic() + 30, routing=False)
    )
    return read.fallback_reason, [w for w in read.by.warnings if w.code == QUERY_QUALIFIER_DROPPED]


@pytest.mark.parametrize(
    ("query", "target", "reason"),
    [
        (
            "Aid to Haiti for schools, aid to Ghana for clinics and aid to Mali for energy",
            _target(
                ("aid for schools", ""),
                ("aid for clinics", ""),
                ("aid for Mali", ""),
                shared="to Haiti",
            ),
            "entity_dropped",
        ),
        (
            "Aid from Sweden for clinics and aid from the United States for education",
            _target(("aid for clinics and aid for the United States for education", "from Sweden")),
            "entity_dropped",
        ),
        (
            "Aid from Sweden for health and aid from Japan for agriculture",
            _target(("aid for health and aid for agriculture", "from Sweden, from Japan")),
            "clauses_misread",
        ),
        (
            "Aid for basic nutrition to Mali and for transport & storage to Malawi",
            _target(("aid for basic nutrition", "to Mali, to Malawi")),
            "clauses_misread",
        ),
        (
            "Aid to Mali for education and aid to Nepal for energy and aid to Haiti for agriculture",
            _target(
                (_EDUCATION, ""), ("aid for agriculture", ""), shared="to Mali, to Nepal, to Haiti"
            ),
            "clauses_misread",
        ),
        # The second sector is read as a place.
        (
            "Aid for schools to Nepal and for transport & storage to Ghana",
            _target(("aid for schools", "to Nepal, to transport & storage, to Ghana")),
            "clauses_misread",
        ),
        (
            "Aid to Kenya and Uganda for health and aid to Ghana for education",
            _target((_HEALTH, "to Kenya"), (_EDUCATION, "to Uganda")),
            "entity_dropped",
        ),
        # "French" is written unlike the place it would stand in for, so its side is not known.
        (
            "German aid to Kenya for health and French aid to Uganda for education",
            _target((_HEALTH, "from Germany"), (_EDUCATION, "to Kenya")),
            "entity_dropped",
        ),
        (
            "German aid to Kenya for health and French to Uganda for education",
            _target((_HEALTH, "from Germany"), (_EDUCATION, "to Kenya")),
            "entity_dropped",
        ),
        (
            "Aid to Kenya for health and Germany's aid for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Kenya"),
            "entity_dropped",
        ),
        (
            "Aid to Africa except Kenya for health and to Asia for education",
            _target((_HEALTH, "to Africa"), (_EDUCATION, "to Asia")),
            "entity_dropped",
        ),
        (
            "Ayuda para salud en Kenia y para educación en Uganda",
            _target(("aid for salud", ""), ("aid for educación", ""), shared="to Kenya"),
            "entity_dropped",
        ),
        (
            "Global GDP and GDP of Kenya and Uganda",
            _target(("GDP", "in World"), ("GDP", "in Kenya")),
            "entity_dropped",
        ),
        # The place a part lacks is in the other part.
        (
            "Aid to Kenya for health and aid to Uganda and Kenya for education",
            _target((_HEALTH, "to Kenya"), (_EDUCATION, "to Uganda")),
            "clauses_misread",
        ),
        (
            "Aid to Africa except Kenya for health and to Kenya for education",
            _target((_HEALTH, "to Africa"), (_EDUCATION, "to Kenya")),
            "clauses_misread",
        ),
        # The words leave open whether the donor is that of both clauses.
        (
            "Aid from Germany to Kenya and aid to Uganda",
            _target(("aid", "from Germany, to Kenya, to Uganda")),
            "clauses_misread",
        ),
        (
            "Aid from Germany to Kenya for health and aid to Uganda for education",
            _target((_HEALTH, "from Germany, to Kenya"), (_EDUCATION, "from Germany, to Uganda")),
            "clauses_misread",
        ),
    ],
)
def test_a_reading_that_lost_a_place_or_a_clause_is_read_again(
    monkeypatch, query, target, reason
) -> None:
    assert _reason(monkeypatch, query, target)[0] == reason


def test_a_place_neither_reader_has_is_stated(monkeypatch) -> None:
    lost = _target(("aid", "to Kenya"))
    reason, warnings = _reason(monkeypatch, "aid to Kenya, also aid to Uganda", lost)
    assert reason == "entity_dropped"
    assert ["Uganda" in warning.message for warning in warnings] == [True]


def test_clauses_neither_reader_has_are_stated_once(monkeypatch) -> None:
    merged = _target(("aid for basic nutrition", "to Mali, to Malawi"))
    query = "Aid for basic nutrition to Mali and for transport & storage to Malawi"
    assert len(_reason(monkeypatch, query, merged)[1]) == 1


def test_a_sector_read_as_another_code_is_no_merged_clause(monkeypatch) -> None:
    query = "Aid to Kenya for energy and aid to Uganda for government & civil society"
    target = _target(("aid", "to Kenya"), ("aid", "to Uganda"))
    target.parts[0].purpose, target.parts[1].purpose = ["230"], ["151"]
    assert _reason(monkeypatch, query, target) == ("clauses_misread", [])


def test_a_donor_the_second_reader_settles_is_not_stated(monkeypatch) -> None:
    shared = _target(("aid", "from Germany, to Kenya, to Uganda"))
    query = "Aid from Germany to Kenya and aid to Uganda"
    assert _reason(monkeypatch, query, shared) == ("clauses_misread", [])


@pytest.mark.parametrize(
    ("query", "part"),
    [
        ("lending to African governments", ("lending", "to African governments")),
        ("GDP of Kenya in US dollars", ("GDP", "in Kenya")),
        ("PIB du Kenya en dollars US", ("GDP", "in Kenya")),
        ("aid to Turkey per Syrian refugee", ("aid per Syrian refugee", "to Turkey")),
        ("turkey meat imports", ("turkey meat imports", "")),
        (
            "atrasos de deuda de Francia con el Banco Africano de Desarrollo",
            ("debt arrears", "to France, from African Development Bank"),
        ),
    ],
)
def test_a_place_read_as_something_else_is_not_lost(query, part) -> None:
    assert lost_places(_read(_target(part), query).parts, query=query) == ()


@pytest.mark.parametrize(
    ("query", "part"),
    [
        ("Bank of Uganda figures for aid to Kenya", ("aid", "to Kenya")),
        ("aid to Kenya since the Ukraine war", ("aid", "to Kenya")),
        ("CSO Ireland data on aid to Kenya", ("aid", "to Kenya")),
        ("loans of the Inter-American Development Bank to Kenya", ("loans", "to Kenya")),
        ("tourism revenue of the island of Malta", ("tourism revenue", "in Malta")),
        ("turkey meat exports of Brazil", ("turkey meat exports", "in Brazil")),
        (
            "aid to East African countries except Kenya",
            ("aid", "to East African countries, !to Kenya"),
        ),
    ],
)
def test_a_name_that_is_no_place_of_the_question_is_not_stated(monkeypatch, query, part) -> None:
    assert _reason(monkeypatch, query, _target(part))[1] == []


def test_a_place_to_leave_out_is_not_added() -> None:
    query = "Aid to Africa except Kenya for health and aid to Asia for education"
    read = _read(_target((_HEALTH, "to Africa"), (_EDUCATION, "to Asia")), query)
    assert _places(read) == ["to Africa", "to Asia"]
