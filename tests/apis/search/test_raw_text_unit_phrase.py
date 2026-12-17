"""A currency a raw-text reading posts on a part reaches that part's leg as its unit text,
best effort, as a parsed part's `unit` does."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import RawTextInput
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from search.engine.entry import raw_text
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._reading import READ_WITH_GEMINI, fallback_read, target
from tests.apis.search.test_raw_text_handle_close_order import (
    fake_combined_regions,
    params,
    stub_region,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


async def _legs_unit_texts(
    reading: dict, *, query: str
) -> list[tuple[str, str | None, bool, list[str]]]:
    """Each leg's variable, unit text, best-effort flag and dropped phrases, for `query`
    read as `reading`."""
    legs: list[tuple[str, str | None, bool, list[str]]] = []

    async def _resolve_variable(variable, **kwargs):
        legs.append(
            (
                variable,
                kwargs["unit_text"],
                kwargs["unit_text_best_effort"],
                kwargs["dropped_qualifier_phrases"],
            )
        )
        return stub_region(variable)

    graph = FakeGraph()
    with (
        patch(READ_WITH_GEMINI, fallback_read(reading)),
        patch("search.engine.fanout.resolve_variable", _resolve_variable),
        patch("search.engine.entry.parsed._stream_combined_regions", fake_combined_regions([])),
    ):
        async with scoped_concurrency():
            async for _ in raw_text.handle(
                RawTextInput(query=query),
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params(),
            ):
                pass
    return sorted(legs)


@pytest.mark.parametrize(
    ("variables", "query"),
    [(["aid"], "aid in euros"), (["aid", "debt"], "aid and debt in euros")],
)
def test_every_variable_leg_receives_the_unit_text(variables, query):
    reading = target(measures=[{"measure": m, "unit": {"currency": "EUR"}} for m in variables])

    legs = asyncio.run(_legs_unit_texts(reading, query=query))

    # A reader's unit is best effort, so data that cannot convert answers without it.
    assert legs == [(variable, "EUR", True, []) for variable in sorted(variables)]


@pytest.mark.parametrize(
    ("query", "units", "expected"),
    [
        pytest.param(
            "GDP in euros and population",
            {"GDP": {"currency": "EUR"}, "population": None},
            {"GDP": "EUR", "population": None},
            id="own-unit-stays-on-its-part",
        ),
        pytest.param(
            "GDP in euros and debt in US dollars",
            {"GDP": {"currency": "EUR"}, "debt": {"currency": "USD"}},
            {"GDP": "EUR", "debt": "USD"},
            id="each-part-its-own-currency",
        ),
    ],
)
def test_a_parts_unit_text_reaches_only_its_own_part(query, units, expected):
    reading = target(
        measures=[
            {"measure": m} if unit is None else {"measure": m, "unit": unit}
            for m, unit in units.items()
        ]
    )

    legs = asyncio.run(_legs_unit_texts(reading, query=query))

    assert {variable: unit_text for variable, unit_text, _, _ in legs} == expected
