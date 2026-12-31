"""Tests the operations the door reads from a request's parts (`entry.operations`).

Each case is a part as a reader posts it, read through `parsed.interpret_parts` as the
raw_text door reads it, so the operation it carries and the phrases its bind reads are
the ones the fan-out gets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dfo_apis.search.models.request import (
    Operation,
    ParsedDate,
    ParsedEntity,
    ParsedPart,
)
from dfo_apis.search.runtime.clients.parser_contract import Target, to_parsed
from search.engine.entry.operations import read_operations, with_forecast
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parsed_fields import extracted_dates
from tests.apis.search.support._reading import reader_of

pytestmark = pytest.mark.usefixtures("_pin_extract_date")

_KENYA = ParsedEntity(text="Kenya", role_text="to")


def _read(*parts: ParsedPart, query: str = "the query"):
    return interpret_parts(
        list(parts),
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        reader=reader_of(query),
    ).parts


@pytest.mark.parametrize(
    ("part", "operations"),
    [
        pytest.param(
            ParsedPart(variable_text="aid", entities=[_KENYA], qualifiers=["top 5 donors"]),
            [Operation(verb="rank", phrase="top 5 donors", over="origin")],
            id="party-noun",
        ),
        pytest.param(
            ParsedPart(
                variable_text="aid", entities=[_KENYA], qualifiers=["los 5 principales donantes"]
            ),
            [Operation(verb="rank", phrase="los 5 principales donantes", over="origin")],
            id="party-noun-spanish",
        ),
        pytest.param(
            ParsedPart(
                variable_text="imputed multilateral ODA",
                entities=[ParsedEntity(text="UK", role_text="from")],
                qualifiers=["which sectors get the most"],
            ),
            [Operation(verb="rank", phrase="which sectors get the most", over="category")],
            id="category-noun",
        ),
        pytest.param(
            ParsedPart(
                variable_text="aid", entities=[_KENYA], qualifiers=["most"], breakdowns=["sector"]
            ),
            [Operation(verb="rank", phrase="most", over="category")],
            id="cue-beside-a-breakdown",
        ),
        pytest.param(
            ParsedPart(
                variable_text="investment share of GDP",
                entities=[ParsedEntity(text="G20", members=True)],
                qualifiers=["rank"],
            ),
            [Operation(verb="rank", phrase="rank", over="place")],
            id="cue-over-a-listed-group",
        ),
        pytest.param(
            ParsedPart(variable_text="external debt stocks", qualifiers=["top 10 countries"]),
            [Operation(verb="rank", phrase="top 10 countries", over="place")],
            id="place-noun",
        ),
        pytest.param(
            ParsedPart(
                variable_text="imputed multilateral ODA",
                entities=[ParsedEntity(text="Ethiopia", role_text="to")],
                qualifiers=["the most"],
                open_roles=["donor"],
            ),
            [Operation(verb="rank", phrase="the most", over="origin")],
            id="cue-over-an-open-side",
        ),
        pytest.param(
            ParsedPart(
                variable_text="ODA as a share of GNI",
                entities=[ParsedEntity(text="DAC", role_text="from", members=True)],
                qualifiers=["above 0.7%"],
            ),
            [Operation(verb="rank", phrase="above 0.7%", over="origin")],
            id="threshold-over-a-listed-group",
        ),
        pytest.param(
            ParsedPart(variable_text="aid", entities=[_KENYA], qualifiers=["above 1 billion"]),
            [],
            id="threshold-over-no-set",
        ),
        pytest.param(
            ParsedPart(variable_text="humanitarian aid", qualifiers=["most"]),
            [],
            id="cue-over-no-set",
        ),
        pytest.param(
            ParsedPart(
                variable_text="aid",
                entities=[ParsedEntity(text="France", role_text="from")],
                qualifiers=["top donors"],
            ),
            [],
            id="party-bound-by-an-entity",
        ),
    ],
)
def test_a_qualifier_reads_as_the_rank_it_states(part, operations):
    (read,) = _read(part)
    assert list(read.operations) == operations
    rank_phrases = {op.phrase for op in operations if not op.phrase.startswith("above")}
    assert not rank_phrases & set(read.bind_phrases)


def test_a_threshold_keeps_its_phrase_for_the_bind():
    """A threshold over a set ranks it and still reaches the bind, which reads the bar."""
    part = ParsedPart(
        variable_text="ODA as a share of GNI",
        entities=[ParsedEntity(text="DAC", role_text="from", members=True)],
        qualifiers=["above 0.7%"],
    )
    (read,) = _read(part)
    assert "above 0.7%" in read.bind_phrases


_2050 = [ParsedDate(kind="point", start=2050)]


def test_a_stated_forecast_is_its_part_alone():
    """'forecast standard grants and population in Kenya in 2050': where no source projects
    2050, the grants forecast to it and population has no other answer."""
    grants, population = _read(
        ParsedPart(
            variable_text="standard grants", entities=[_KENYA], qualifiers=["forecast"], dates=_2050
        ),
        ParsedPart(variable_text="population", entities=[_KENYA], dates=_2050),
    )
    assert [d.start for d in grants.dates] == ["2050"]
    fallback = with_forecast(grants)
    assert list(fallback.operations) == [
        Operation(verb="forecast", phrase="forecast", target_year=2050)
    ]
    assert fallback.dates == ()
    assert "forecast" not in grants.bind_phrases
    assert (list(population.operations), population.unprojected) == ([], None)
    assert [d.start for d in population.dates] == ["2050"]


def test_with_no_stated_forecast_each_future_part_asks_for_one():
    grants, population = _read(
        ParsedPart(variable_text="standard grants", entities=[_KENYA], dates=_2050),
        ParsedPart(variable_text="population", entities=[_KENYA], dates=_2050),
    )
    forecast = Operation(verb="forecast", phrase="2050", target_year=2050)
    assert (grants.unprojected, population.unprojected) == (forecast, forecast)
    assert (grants.operations, population.operations) == ((), ())


def test_a_restated_forecast_posts_back_as_the_same_forecast():
    """The restatement states the forecast beside its qualifier; posted back by a client,
    the forecast is taken as given and its qualifier reaches no bind."""
    (dated,) = _read(
        ParsedPart(
            variable_text="population", entities=[_KENYA], qualifiers=["forecast"], dates=_2050
        )
    )
    read = with_forecast(dated)
    assert read.restatement is not None
    (reposted,) = interpret_parts([read.restatement], pointer_prefixes=["/input/parts/0"]).parts
    assert reposted.operations == read.operations
    assert "forecast" not in reposted.bind_phrases


_CORPUS = Path(__file__).parents[3] / "corpus"


def _expected_operations() -> dict[str, list[dict]]:
    """Each corpus query's expected operations, where its case states them."""
    expected: dict[str, list[dict]] = {}
    for path in sorted(_CORPUS.glob("*.yaml")):
        for case in yaml.safe_load(path.read_text()) or ():
            outcome = next(
                (
                    case["expect"][kind]
                    for kind in ("definite", "candidates")
                    if isinstance((case.get("expect") or {}).get(kind), dict)
                ),
                {},
            )
            if "operations" in outcome:
                expected.setdefault(case["query"], outcome["operations"])
    return expected


def _matches(derived: set[tuple[str, str | None]], expected: list[dict]) -> bool:
    """Whether `derived`, the (verb, axis) pairs read for a query, holds exactly the rank,
    forecast and share verbs `expected` asks for, each rank over its stated axis."""
    verbs = {"rank", "forecast", "share_of"}
    if {verb for verb, _ in derived} != {op["verb"] for op in expected} & verbs:
        return False
    return all(
        (op["verb"], op["over"]) in derived
        for op in expected
        if op["verb"] == "rank" and "over" in op
    )


def test_the_cue_lists_on_the_recorded_reader_bank():
    """The operations read from every recorded resolution reading of `corpus/readers.jsonl`,
    the exp9-D-all bank (962 readings), against the 168 readings whose corpus case states its
    operations: all match on verb and rank axis. A part's forecast of a year that a source may
    project (`PartOperations.unprojected`) matches a case whether it states the forecast or
    not, since the data decides."""
    expected = _expected_operations()
    stated = matched = readings = 0
    for line in (_CORPUS / "readers.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["stage"] != "parser":
            continue
        target = Target.model_validate(row["value"]["target"])
        if target.kind != "resolution" or not target.parts:
            continue
        readings += 1
        parts = to_parsed(target, query=row["query"]).parts
        dates = [extracted_dates(p.dates or [], current_year=row["year"]) for p in parts]
        read = read_operations(parts, dates, query=row["query"], read=True, today_year=row["year"])
        derived = {(op.verb, op.over) for part in read for op in part.operations}
        either = derived | {("forecast", None) for part in read if part.unprojected}
        if row["query"] in expected:
            stated += 1
            matched += any(_matches(ops, expected[row["query"]]) for ops in (derived, either))
    assert (readings, stated, matched) == (962, 168, 168)
