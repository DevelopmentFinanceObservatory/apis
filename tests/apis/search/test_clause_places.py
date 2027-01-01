"""Pins that a reading which has lost a place or a clause goes to the second reader, and what is
stated when that reading does not fit either (`clause_places`)."""

from __future__ import annotations

import asyncio
import time

import pytest

from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import ParsedInput
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_fallback import FallbackRead
from dfo_apis.search.runtime.errors import (
    EngineInputError,
    LLMInfraError,
    LLMOutputInvalid,
    QuestionUnread,
)
from search.engine.entry import parser_read
from search.engine.entry.clause_places import lost_places
from search.engine.entry.question_words import question_words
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


def _read(target: Target, query: str) -> ParsedInput:
    return parser_read._request(target, query=query, routing=False, route_record=None)[0]


_HEALTH, _EDUCATION, _ENERGY = "aid for health", "aid for education", "aid for energy"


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
            "ODA loans to Vietnam and grants from Japan",
            _target(("ODA loans", "to Vietnam"), ("grants", "from Japan")),
        ),
        (
            "UK aid via FCDO for education in Pakistan",
            _target(("aid for education", "from UK, from FCDO, to Pakistan")),
        ),
        (
            "debt of Ghana and Zambia, total, and Sri Lanka",
            _target(("total debt", "to Ghana, to Zambia, to Sri Lanka")),
        ),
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
    assert _reason(monkeypatch, query, target)[0] is None


def _reason(monkeypatch, query: str, target: Target):
    """Why the second reader reads `query` after the parser read `target`, or None, and what is
    stated as wrong when it reads the same."""
    read = _query_read(monkeypatch, query, target, second=target)
    return read.fallback_reason, [w for w in read.by.warnings if w.code == QUERY_QUALIFIER_DROPPED]


def _query_read(
    monkeypatch, query: str, target: Target, *, second: Target | Exception, left_s: float = 30
) -> parser_read.QueryRead:
    """How `query` is read, with `left_s` seconds left, when the parser reads `target` and the
    second reader reads or raises `second`."""

    async def parse(*_args, **_kwargs) -> parser_service.ParserReply:
        return parser_service.ParserReply(target, model="test", route="fast", service_ms=1.0)

    async def gemini(*_args, **_kwargs) -> FallbackRead:
        if isinstance(second, Exception):
            raise second
        return FallbackRead(target=second, reader="test", usage={"input_tokens": 7})

    update = {"parser_service_url": "http://parser.test"}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))
    monkeypatch.setattr(parser_service, "parse", parse)
    monkeypatch.setattr(parser_read, "read_with_gemini", gemini)
    deadline = time.monotonic() + left_s
    return asyncio.run(
        parser_read.read_query(query, llm=FakeLLM(), deadline=deadline, routing=False)
    )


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
        (
            "Aid to Kenya for health and aid to Uganda for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="to Kenya"),
            "entity_dropped",
        ),
        (
            "Aid from Germany for health and from France for education",
            _target((_HEALTH, ""), (_EDUCATION, ""), shared="from Germany, from France"),
            "clauses_misread",
        ),
        # A place of the other clause on another side than the part's own.
        (
            "ODA loans to Vietnam and grants from Japan",
            _target(("ODA loans", ""), ("grants", ""), shared="to Vietnam, from Japan"),
            "clauses_misread",
        ),
        (
            "Aid to Turkey for refugees from Syria and to Jordan for education",
            _target(("aid for refugees", "to Turkey"), (_EDUCATION, "to Jordan")),
            "entity_dropped",
        ),
    ],
)
def test_a_reading_that_lost_a_place_or_a_clause_is_read_again(
    monkeypatch, query, target, reason
) -> None:
    assert _reason(monkeypatch, query, target)[0] == reason
    # No part has a place its reader did not give it: "refugees from Syria" are no Syrian aid.
    given = [[e.text for e in part.entities or target.entities] for part in target.parts]
    assert [[e.text for e in p.entities or ()] for p in _read(target, query).parts] == given


@pytest.mark.parametrize(
    ("query", "part"),
    [
        ("aid to Kenya, also aid to Uganda", ("aid", "to Kenya")),
        ("Kenya GDP and Uganda inflation", ("GDP", "in Kenya")),
    ],
)
def test_a_place_neither_reader_has_is_stated(monkeypatch, query, part) -> None:
    reason, warnings = _reason(monkeypatch, query, _target(part))
    assert reason == "entity_dropped"
    assert ["Uganda" in warning.message for warning in warnings] == [True]


# Past the door's 128-character cap on an entity's text.
_REFUSED = _target(("aid", "to " + "Kenya " * 30))


@pytest.mark.parametrize(
    ("second", "usage"),
    [
        (LLMInfraError("down"), None),
        (LLMOutputInvalid("broken"), None),
        (TimeoutError(), None),
        (_REFUSED, {"input_tokens": 7}),
    ],
    ids=["failed", "broken-twice", "timed-out", "refused"],
)
def test_a_misreading_stands_in_for_a_second_reading_that_is_not_there(
    monkeypatch, second, usage
) -> None:
    """It names the place it lost, under a reader of its own, which no cache takes for the
    parser's."""
    query, lost = "aid to Kenya, also aid to Uganda", _target(("aid", "to Kenya"))
    read = _query_read(monkeypatch, query, lost, second=second)
    assert read.request is not None
    assert [e.text for part in read.request.parts for e in part.entities or ()] == ["Kenya"]
    (warning,) = read.by.warnings
    assert "Uganda" in warning.message
    assert read.by.reader not in {parser_read.parser_reader(), parser_read.fallback_reader_id()}
    assert (read.fallback_reason, read.by.usage) == ("entity_dropped", usage)

    # Without a warning for what is wrong, or without time to answer, the question is unread.
    merged = _target(("aid", "to Kenya"), ("aid", "to Uganda"))
    merged.parts[0].purpose, merged.parts[1].purpose = ["230"], ["151"]
    unstated = "Aid to Kenya for energy and aid to Uganda for government & civil society"
    for asked, target, left_s in ((unstated, merged, 30), (query, lost, 0)):
        with pytest.raises((QuestionUnread, EngineInputError)):
            _query_read(monkeypatch, asked, target, second=second, left_s=left_s)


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
    query = "Aid from Germany to Kenya for health and to Uganda for education"
    shared = _target((_HEALTH, "to Kenya"), (_EDUCATION, "to Uganda"))
    for part in shared.parts:
        part.entities.append(_target(("aid", "from Germany")).parts[0].entities[0])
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
            "how much does Nigeria's government spend on health",
            ("health spending", "in Nigeria's government"),
        ),
        (
            "atrasos de deuda de Francia con el Banco Africano de Desarrollo",
            ("debt arrears", "to France, from African Development Bank"),
        ),
    ],
)
def test_a_place_read_as_something_else_is_not_lost(query, part) -> None:
    assert lost_places(question_words(query), _read(_target(part), query).parts) == ()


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
