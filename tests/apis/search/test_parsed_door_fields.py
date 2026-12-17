"""Pins the parsed door's structured fields: `target_kind` routed before parts, excluded
entities, posted dates, units, quantities and qualifiers, each read as the raw-text door
reads the same request (`search.engine.entry.parsed_fields`)."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
from pydantic import ValidationError

from dfo_apis.search.binding.binders.base import QuantityRequest
from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedDate,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    ParsedUnit,
    ResolveRequest,
    asked_open_axes,
)
from dfo_apis.search.models.doors.response import CatalogueAnswer, DeclinedAnswer
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.quantity import QuantityOutput
from dfo_apis.search.reading.words.dates import dates_to_request
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_ISO_CODES
from dfo_apis.search.reading.words.unit_text import _Assembled, _parse
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from search.engine.core import resolve_async
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parsed_fields import (
    extracted_dates,
    measure_text_base,
    quantity_output,
    unit_text,
    with_posted_quantities,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _resolve(inp: ParsedInput):
    return asyncio.run(
        resolve_async(
            ResolveRequest(input=inp),
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
        )
    )


@pytest.mark.parametrize(
    "body",
    [
        {"parts": []},
        {"target_kind": "out_of_scope", "parts": [{"variable_text": "GDP"}]},
        {"parts": [{"variable_text": "GDP"}], "entities": [{"text": "Chad"}]},
        {"parts": [{"variable_text": "GDP", "time_text": "2020", "dates": [{"kind": "latest"}]}]},
        {"parts": [{"variable_text": "GDP", "unit_text": "euros", "unit": {"currency": "EUR"}}]},
        {
            "parts": [
                {"variable_text": "GDP", "unit": {"currency": "EUR"}},
                {"variable_text": "debt", "unit_text": "euros"},
            ]
        },
        {
            "parts": [
                {"variable_text": "GDP", "dates": [{"kind": "point", "start": 2020, "end": 2020}]}
            ]
        },
        {"parts": [{"variable_text": "GDP", "dates": [{"kind": "range"}]}]},
        {
            "parts": [
                {"variable_text": "GDP", "dates": [{"kind": "range", "start": 2020, "end": 2010}]}
            ]
        },
        {"parts": [{"variable_text": "GDP", "dates": [{"kind": "recent"}]}]},
        {"parts": [{"variable_text": "GDP", "dates": [{"kind": "latest", "years": 3}]}]},
        {"parts": [{"variable_text": "GDP", "unit": {}}]},
        {"parts": [{"variable_text": "GDP", "unit": {"prices": "current", "base_year": 2015}}]},
        {"parts": [{"variable_text": "GDP", "quantity": {"form": "per_person", "base": "GDP"}}]},
        {"parts": [{"variable_text": "GDP", "qualifiers": ["two\nlines"]}]},
        {"parts": [{"variable_text": "GDP", "quantity": {"form": "rate", "scale": 1000}}]},
        {"parts": [{"variable_text": "GDP", "breakdowns": ["two\nlines"]}]},
        {"parts": [{"variable_text": "GDP"}], "analysis": "needed"},
    ],
    ids=[
        "resolution-without-parts",
        "out-of-scope-with-parts",
        "resolution-with-request-entities",
        "dates-beside-time-text",
        "unit-beside-unit-text",
        "units-posted-two-ways",
        "point-with-end",
        "range-without-bounds",
        "range-reversed",
        "recent-without-years",
        "years-off-recent",
        "empty-unit",
        "base-year-at-current-prices",
        "base-off-a-ratio",
        "qualifier-breaks-a-line",
        "scale-off-per-head-base",
        "breakdown-breaks-a-line",
        "analysis-not-a-route",
    ],
)
def test_the_door_refuses_a_body_its_fields_contradict(body: dict) -> None:
    with pytest.raises(ValidationError):
        ParsedInput.model_validate(body)


def test_a_body_without_the_new_fields_dumps_as_before() -> None:
    """The new fields drop out of a dump at their defaults, so a request posting none of
    them keys the response cache (`parsed_key`) as it did before they existed."""
    body = {"parts": [{"variable_text": "GDP", "entities": [{"text": "Kenya"}]}]}
    dumped = ParsedInput.model_validate(body).model_dump(mode="json")
    assert set(dumped) == {"kind", "parts", "raw_query", "user_message", "carried_entries"}
    assert set(dumped["parts"][0]["entities"][0]) == {
        "text",
        "name",
        "role_text",
        "dcid",
        "members",
    }
    assert not {"dates", "unit", "quantity", "qualifiers", "breakdowns"} & set(dumped["parts"][0])


_Q = "infant deaths per 1,000 births by sex in Kenya and Uganda except Nigeria"


@pytest.mark.parametrize(
    "body",
    [
        {
            "kind": "parsed",
            "raw_query": _Q,
            "user_message": _Q,
            "analysis": "offer",
            "parts": [
                {
                    "variable_text": "infant deaths",
                    "entities": [
                        {"text": "Kenya", "role_text": "destination", "members": True},
                        {"text": "Nigeria", "excluded": True},
                    ],
                    "dates": [{"kind": "range", "start": 2010}, {"kind": "recent", "years": 5}],
                    "unit": {"currency": "local", "prices": "constant", "base_year": 2015},
                    "quantity": {"form": "per_head_base", "scale": 1000},
                    "sources": [
                        {"text": "WDI", "polarity": "include"},
                        {"text": "CRS", "polarity": "exclude"},
                    ],
                    "qualifiers": ["excluding loans"],
                    "breakdowns": ["sex", "wealth quintile"],
                }
            ],
        },
        {
            "kind": "parsed",
            "raw_query": "DT.TDS.DEGG.CD for Ghana",
            "user_message": "DT.TDS.DEGG.CD for Ghana",
            "parts": [
                {
                    "variable_text": "DT.TDS.DEGG.CD",
                    "source_code": "DT.TDS.DEGG.CD",
                    "entities": [{"text": "Ghana"}],
                    "dates": [{"kind": "latest"}],
                }
            ],
        },
        {
            "kind": "parsed",
            "raw_query": "what data do you have on health in Kenya",
            "user_message": "what data do you have on health in Kenya",
            "target_kind": "catalogue",
            "entities": [{"text": "Kenya"}],
            "parts": [{"variable_text": "health", "entities": [{"text": "Kenya"}]}],
        },
        {
            "kind": "parsed",
            "raw_query": "is Ghana at high risk of debt distress?",
            "user_message": "is Ghana at high risk of debt distress?",
            "analysis": "auto",
            "target_kind": "requires_analysis",
            "entities": [{"text": "Ghana"}],
        },
        {
            "kind": "parsed",
            "raw_query": "Ghana debt distress risk",
            "user_message": "Ghana debt distress risk",
            "analysis": "auto",
            "parts": [{"variable_text": "debt distress risk", "entities": [{"text": "Ghana"}]}],
        },
    ],
    ids=["every-part-field", "source-code", "catalogue-topics", "requires-analysis", "auto"],
)
def test_the_door_accepts_each_body_the_parser_posts(body: dict) -> None:
    """Bodies shaped as the parser's `to_parsed` writes them validate, and a dump posted
    back reads as the same request, so the parsed door keys and restates them whole."""
    request = ParsedInput.model_validate(body)
    assert ParsedInput.model_validate(request.model_dump(mode="json")) == request


@pytest.mark.parametrize(
    ("breakdowns", "dropped", "opens_axis"),
    [
        (["age group"], ["by age group"], False),
        (["donor"], [], True),
    ],
    ids=["dimension", "flow-role"],
)
def test_a_breakdown_reads_as_a_by_phrase(breakdowns, dropped, opens_axis) -> None:
    """A breakdown reads as the qualifier 'by <breakdown>': a flow role opens its axis, and
    any other dimension reaches the bind as a dropped phrase. Its restatement keeps it."""
    plain, split = (
        interpret_parts(
            [ParsedPart(variable_text="ODA", breakdowns=b)], pointer_prefixes=["/p"], query="ODA"
        )
        for b in ([], breakdowns)
    )
    assert split.dropped_phrases == [dropped]
    assert (split.open_axes != plain.open_axes) is opens_axis
    restated = split.restatements[0]
    assert restated is not None and restated.breakdowns == breakdowns


_PRICES = [
    (None, None, None),
    ("current", None, "current"),
    ("constant", None, "constant"),
    (None, 2015, "constant"),
    ("constant", 2015, "constant"),
]


@pytest.mark.parametrize(("prices", "base_year", "read_prices"), _PRICES)
def test_a_posted_unit_reads_back_as_its_members(prices, base_year, read_prices) -> None:
    """Every registered currency, with each price basis, written by `unit_text`, parses to
    exactly the posted members, so no member is lost or added on the way through text."""
    failures = []
    for code in sorted(ISO_4217_CODES):
        read = unit_text(ParsedUnit(currency=code, prices=prices, base_year=base_year))
        text, left = read.text, [*read.measure_words, *read.dropped]
        expected = _Assembled(currency=code, prices=read_prices, base_year=base_year)
        if text is None and code in AMBIGUOUS_ISO_CODES and left == [code]:
            continue  # a colliding code with no registered name cannot be written
        if left or text is None or _parse(text, bound_roles=frozenset()) != expected:
            failures.append(code)
    assert failures == []


@pytest.mark.parametrize(
    ("dates", "window"),
    [
        ([ParsedDate(kind="point", start=2020)], (2020, 2020)),
        ([ParsedDate(kind="range", end=2015)], (None, 2015)),
        ([ParsedDate(kind="range", start=2015)], (2015, None)),
        (
            [ParsedDate(kind="point", start=2000), ParsedDate(kind="point", start=2020)],
            (2000, 2020),
        ),
    ],
    ids=["point", "open-start", "open-end", "two-points"],
)
def test_posted_dates_read_as_the_raw_text_doors_extracted_dates(dates, window) -> None:
    request = dates_to_request(extracted_dates(dates, current_year=2026))
    assert request is not None and request.window is not None
    assert (request.window.start_year, request.window.end_year) == window


def test_a_recent_span_reads_as_last_n_years() -> None:
    request = dates_to_request(
        extracted_dates([ParsedDate(kind="recent", years=5)], current_year=2026)
    )
    assert request is not None and request.trailing is not None
    assert request.trailing.years == 5


def test_latest_reads_as_latest() -> None:
    request = dates_to_request(extracted_dates([ParsedDate(kind="latest")], current_year=2026))
    assert request is not None and request.latest and request.window is None


_DENOMINATORS = [
    GraphRef(ref="dc/gdp", label="Gross domestic product (current US$)"),
    GraphRef(ref="dc/exports", label="Exports of goods and services"),
    GraphRef(ref="dc/exports_g", label="Exports of goods"),
]


@pytest.mark.parametrize(
    ("base", "index"),
    [
        ("GDP", 0),
        ("gross domestic product", 0),
        ("Exports of goods", 2),
        ("exports", 3),
        ("tax revenue", 3),
    ],
    ids=["alias", "opening-words", "exact-label", "two-labels-open-so", "unheld"],
)
def test_a_posted_base_names_the_denominator_its_name_matches(base, index) -> None:
    output = quantity_output(ParsedQuantity(form="rate", base=base), _DENOMINATORS)
    assert output == QuantityOutput(stated_form="rate", base_words=base, denominator_index=index)


@pytest.mark.parametrize(
    ("variable", "base", "index"),
    [
        ("debt to GDP ratio", "GDP", 0),
        ("debt-to-GDP ratio", "GDP", 0),
        ("military spending as a share of GDP", "GDP", 0),
        ("tax revenue to GNI", "GNI", 3),
        ("GDP per capita", None, None),
        ("growth of GDP", None, None),
        ("aid to education", None, None),
    ],
    ids=["to", "hyphenated", "share-of", "unlisted", "measure", "of-alone", "no-measure"],
)
def test_a_measure_posted_with_no_quantity_names_the_base_after_a_ratio_cue(
    variable, base, index
) -> None:
    """With no quantity posted, a declared measure after "to" or a share word and "of"
    is the base, matched to the listed denominators; any other text names none."""
    output = measure_text_base(variable, _DENOMINATORS)
    assert output == QuantityOutput(base_words=base, denominator_index=index)


class _Binder:
    def __init__(self) -> None:
        self.reads: list[int | None] = []
        self.starts: list[int | None] = []

    async def read_quantity(self, request, *, llm):
        self.reads.append(request.part)
        return QuantityOutput(), {"input_tokens": 1}

    def start_quantity(self, request) -> None:
        self.starts.append(request.part)


@pytest.mark.parametrize(
    ("plain_when_none", "model_reads"),
    [(False, [1]), (True, [])],
    ids=["parsed-client", "parser-path"],
)
def test_a_posted_quantity_is_read_without_the_binder_and_the_rest_through_it(
    plain_when_none, model_reads
) -> None:
    """A posted quantity never asks the model, early or late. A part posting none asks it
    for a parsed client, and on the parser path reads as a plain amount with no call."""
    inner = _Binder()
    binder = with_posted_quantities(
        inner,
        [ParsedQuantity(form="per_person"), None],
        plain_when_none=plain_when_none,
    )
    request = QuantityRequest(variable="x", denominators=(), bind_variable="x", query_text=None)

    for part in (0, 1):
        binder.start_quantity(dataclasses.replace(request, part=part))  # ty: ignore[missing-attribute]  (a FallbackBinder method, absent from Binder)
    posted = asyncio.run(binder.read_quantity(dataclasses.replace(request, part=0), llm=None))
    rest = asyncio.run(binder.read_quantity(dataclasses.replace(request, part=1), llm=None))

    assert posted == (QuantityOutput(stated_form="per_person"), None)
    assert rest == (QuantityOutput(), {"input_tokens": 1} if model_reads else None)
    assert inner.reads == inner.starts == model_reads
    assert type(binder) is _Binder
    assert (
        with_posted_quantities(inner, [None, None], plain_when_none=plain_when_none) is inner
    ) is not plain_when_none


@pytest.mark.parametrize(
    ("kind", "answer"),
    [
        ("catalogue", CatalogueAnswer),
        ("out_of_scope", DeclinedAnswer),
        ("requires_analysis", DeclinedAnswer),
    ],
)
def test_a_disposition_kind_answers_without_parts(kind, answer) -> None:
    response = _resolve(
        ParsedInput(
            target_kind=kind,
            entities=[ParsedEntity(text="Kenya")],
            raw_query="What can I find on Kenya?",
        )
    )
    assert isinstance(response, answer)
    assert response.query_echo.entry_path == "parsed"
    assert response.scope.place == GraphRef(ref="country/KEN", label="Kenya")
    if isinstance(response, DeclinedAnswer):
        assert response.reason == kind


_SRI_LANKA = ParsedEntity(text="Sri Lanka", role_text="recipient")
_JAPAN = ParsedEntity(text="Japan", role_text="donor")


@pytest.mark.parametrize(
    ("qualifier", "entity", "side"),
    [
        ("top 10 donors", _SRI_LANKA, "origin"),
        ("top donors", _SRI_LANKA, "origin"),
        ("top 5 recipients", _JAPAN, "destination"),
        ("the largest donor countries", _SRI_LANKA, "origin"),
        ("top ten creditors.", _SRI_LANKA, "origin"),
        ("top 5 sectors", _SRI_LANKA, None),
        ("donors", _SRI_LANKA, None),
        ("top 5 donantes", _SRI_LANKA, "origin"),
        ("los cinco principales receptores", _JAPAN, "destination"),
        ("les plus grands bailleurs", _SRI_LANKA, "origin"),
        ("5 maiores doadores", _SRI_LANKA, "origin"),
        ("die größten Gläubiger", _SRI_LANKA, "origin"),
        ("wafadhili 5 wakuu", _SRI_LANKA, "origin"),
        ("los donantes", _SRI_LANKA, None),
    ],
    ids=[
        "top-donors",
        "top-donors-no-count",
        "top-recipients",
        "largest-donor-countries",
        "number-word",
        "sectors",
        "no-cue",
        "es-top-donors",
        "es-main-recipients",
        "fr-largest-donors",
        "pt-largest-donors",
        "de-largest-creditors",
        "sw-top-donors",
        "es-no-cue",
    ],
)
def test_a_ranked_party_qualifier_ranks_over_its_side(qualifier, entity, side) -> None:
    """A rank cue beside a side's party nouns, in English or another language the parser
    serves, reads as the raw-text door's extraction reads it, a rank over that side, which opens the side and leaves the bind's unread phrases.
    Any other qualifier stays a phrase the bind reads."""
    read = interpret_parts(
        [ParsedPart(variable_text="ODA", entities=[entity], qualifiers=[qualifier])],
        pointer_prefixes=["/p"],
        query=f"{qualifier} ODA",
    )
    opened = asked_open_axes(read.open_axes[0], read.operations[0])
    if side is None:
        assert read.operations == [()]
        assert opened == frozenset()
        assert read.dropped_phrases == [[qualifier]]
    else:
        assert read.operations == [(Operation(verb="rank", phrase=qualifier, over=side),)]
        assert opened == {side}
        assert read.dropped_phrases == [[]]


def test_a_catalogue_reads_its_place_from_its_topics() -> None:
    """A catalogue's topic parts are not resolved; their places scope the answer."""
    response = _resolve(
        ParsedInput(
            target_kind="catalogue",
            parts=[ParsedPart(variable_text="health", entities=[ParsedEntity(text="Kenya")])],
            raw_query="what data do you have on health in Kenya",
        )
    )
    assert isinstance(response, CatalogueAnswer)
    assert response.scope.place == GraphRef(ref="country/KEN", label="Kenya")


_FERTILITY = [ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])]


@pytest.mark.parametrize(
    ("kind", "analysis", "route"),
    [
        ("resolution", "auto", "offer"),
        ("resolution", "offer", "offer"),
        ("resolution", "none", None),
        ("requires_analysis", "auto", "auto"),
        ("catalogue", "offer", None),
    ],
)
def test_analysis_routes_the_answer_and_a_resolution_still_answers(kind, analysis, route) -> None:
    """A resolution the parser reads as needing analysis still resolves its parts, offering
    Studio beside them; a requires-analysis request declines and moves to Studio."""
    parts = _FERTILITY if kind == "resolution" else []
    entities = None if kind == "resolution" else [ParsedEntity(text="Kenya")]
    response = _resolve(
        ParsedInput(target_kind=kind, analysis=analysis, parts=parts, entities=entities)
    )
    assert (response.route.mode if response.route is not None else None) == route
    if response.route is not None:
        assert response.route.probability is None
    if kind == "resolution":
        assert response.parts[0].status == "definite"


def test_an_excluded_place_is_left_out_of_the_answer_and_reported() -> None:
    kept = ParsedEntity(text="Kenya")
    plain = _resolve(
        ParsedInput(parts=[ParsedPart(variable_text="fertility rate", entities=[kept])])
    )
    with_excluded = _resolve(
        ParsedInput(
            parts=[
                ParsedPart(
                    variable_text="fertility rate",
                    entities=[kept, ParsedEntity(text="Uganda", excluded=True)],
                )
            ]
        )
    )
    assert with_excluded.parts[0].spec.spec_id == plain.parts[0].spec.spec_id
    codes = [w.code for w in with_excluded.parts[0].warnings or ()]
    assert codes.count("query_qualifier_dropped") == 1
    assert "query_qualifier_dropped" not in [w.code for w in plain.parts[0].warnings or ()]
    restated = with_excluded.parts[0].restatement
    assert restated is not None
    assert [e.excluded for e in restated.entities or ()] == [False, True]


def test_posted_dates_read_as_the_same_time_text() -> None:
    """A part posting `dates` asks the fan-out for the window its time text asks for."""
    by_text, by_dates = (
        interpret_parts([part], pointer_prefixes=["/p"])
        for part in (
            ParsedPart(variable_text="fertility rate", time_text="2010 to 2020"),
            ParsedPart(
                variable_text="fertility rate",
                dates=[ParsedDate(kind="range", start=2010, end=2020)],
            ),
        )
    )
    assert by_dates.date_requests == by_text.date_requests
    assert by_dates.warnings == by_text.warnings == [[]]
