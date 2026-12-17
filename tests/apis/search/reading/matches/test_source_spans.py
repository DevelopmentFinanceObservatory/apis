"""The raw-text door marks the variables its query compares `separate`, by their own words.

`source_spans.read_sources` locates each extracted variable in the raw query and marks two
located variables a comparison connective governs. The marks reach the fan-out legs and the
layer-2 key as `ParsedPart.separate` does on the parsed door.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import RawTextInput
from dfo_apis.search.reading.matches.source_spans import (
    locate_variables,
    read_sources,
    unclaimed_stretches,
    unclaimed_words,
)
from dfo_apis.search.reading.model_reads.exclusion_read import (
    ExcludedItem,
    Exclusion,
    ExclusionRead,
)
from dfo_apis.search.reading.model_reads.extract import (
    Extraction,
    ExtractionResult,
)
from dfo_apis.search.reading.model_reads.extracted import (
    ExtractedEntity,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.clients.llm_clients import FixedAgreement
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.service.entry import extraction_prep, raw_text
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from tests.apis.search.service.cache_flow.test_response_cache_flow import make_scope
from tests.apis.search.service.entry.test_raw_text_handle_close_order import params, stub_region
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_COMPARE = "compare aid to health and education"


@pytest.mark.parametrize(
    ("query", "variables", "separate"),
    [
        pytest.param(_COMPARE, ["health aid", "education aid"], (True, True), id="compare-verb"),
        pytest.param(
            "health versus education aid",
            ["health aid", "education aid"],
            (True, True),
            id="versus",
        ),
        pytest.param(
            "health and education aid",
            ["health aid", "education aid"],
            (False, False),
            id="union",
        ),
        pytest.param(
            _COMPARE, ["health aid", "schooling aid"], (False, False), id="one-not-located"
        ),
        pytest.param(
            "compare aid to health, education and water",
            ["health aid", "education aid", "water aid"],
            (True, True, True),
            id="three-compared",
        ),
        pytest.param(
            "health aid and education aid compared to 2010",
            ["health aid", "education aid"],
            (False, False),
            id="compared-to-a-year",
        ),
        pytest.param(_COMPARE, ["health aid"], (False,), id="one-variable"),
        pytest.param(
            "compare health aid and education aid",
            ["health aid", "education aid"],
            (True, True),
            id="compare-across-a-shared-word",
        ),
        pytest.param(
            "compare health aid with education aid in Kenya",
            ["health aid", "education aid"],
            (True, True),
            id="compare-a-run-joined-by-with",
        ),
        pytest.param(
            "ODA to health vs. ODA to education",
            ["ODA to health", "ODA to education"],
            (True, True),
            id="versus-before-shared-words",
        ),
        pytest.param(
            "health aid and education aid",
            ["health aid", "education aid"],
            (False, False),
            id="union-across-a-shared-word",
        ),
        pytest.param(
            "compare health ODA with basic health ODA",
            ["health ODA", "basic health ODA"],
            (True, True),
            id="compare-a-variable-whose-words-another-holds",
        ),
        pytest.param(
            "compare health ODA with basic health ODA",
            ["basic health ODA", "health ODA"],
            (True, True),
            id="compare-nested-variables-in-reverse-extraction-order",
        ),
        pytest.param(
            "health ODA vs. basic health ODA",
            ["basic health ODA", "health ODA"],
            (True, True),
            id="punctuated-versus-nested-variables-in-reverse-extraction-order",
        ),
        pytest.param(
            "health ODA vs. health ODA",
            ["health ODA", "health ODA"],
            (True, True),
            id="identical-variables-at-repeated-raw-phrases",
        ),
        pytest.param(
            "How much ODA did Kenya receive? Compare health ODA with education ODA",
            ["health ODA", "education ODA"],
            (True, True),
            id="compare-after-a-shared-word",
        ),
        pytest.param(
            "For ODA to Kenya, compare health with education",
            ["health ODA", "education ODA"],
            (True, True),
            id="compare-after-a-shared-word-each-part-one-word",
        ),
        pytest.param(
            "aid to Kenya, compared between health and education",
            ["health aid", "education aid"],
            (True, True),
            id="compared-after-a-shared-word",
        ),
        pytest.param(
            "ODA to Kenya in 2020: compare health, education and water",
            ["health ODA", "education ODA", "water ODA"],
            (True, True, True),
            id="compare-three-after-a-shared-word",
        ),
        pytest.param(
            "How much ODA did Kenya receive? Compare health ODA with basic health ODA",
            ["health ODA", "basic health ODA"],
            (True, True),
            id="compare-after-a-shared-word-a-variable-whose-words-another-holds",
        ),
        pytest.param(
            "ODA to health vs. ODA to education",
            ["ODA to education", "ODA to health"],
            (True, True),
            id="versus-variables-out-of-query-order",
        ),
        pytest.param(
            "health ODA vs education ODA",
            ["education ODA", "health ODA"],
            (True, True),
            id="versus-out-of-query-order",
        ),
        pytest.param(
            "health and education aid",
            ["education aid", "health aid"],
            (False, False),
            id="union-out-of-query-order",
        ),
    ],
)
def test_a_comparison_connective_governing_two_located_variables_marks_both(
    query, variables, separate
):
    assert read_sources(query, variables).separate == separate


@pytest.mark.parametrize(
    ("query", "variables", "spans"),
    [
        pytest.param(
            _COMPARE,
            ["health aid", "education aid", "schooling aid"],
            ["aid to health", "education", None],
            id="a-shared-word-before-both",
        ),
        pytest.param(
            "health and education aid",
            ["health aid", "education aid"],
            ["health", "education aid"],
            id="a-shared-word-after-both",
        ),
        pytest.param(
            "compare health ODA with basic health ODA",
            ["health ODA", "basic health ODA"],
            ["health ODA", "basic health ODA"],
            id="one-variable-holds-the-others-words",
        ),
        pytest.param(
            "compare health ODA with basic health ODA",
            ["basic health ODA", "health ODA"],
            ["basic health ODA", "health ODA"],
            id="one-variable-holds-the-others-words-in-reverse-extraction-order",
        ),
        pytest.param(
            "health ODA vs. health ODA",
            ["health ODA", "health ODA"],
            ["health ODA", "health ODA"],
            id="identical-variables-at-repeated-raw-phrases",
        ),
        pytest.param(
            "health and education aid",
            ["education aid", "health aid"],
            ["education aid", "health"],
            id="out-of-query-order",
        ),
        pytest.param(
            "For ODA to Kenya, compare health ODA with basic health ODA",
            ["health ODA", "basic health ODA"],
            ["health ODA", "basic health ODA"],
            id="a-shared-word-before-a-comparison-connective",
        ),
        pytest.param(
            "How much ODA did Kenya receive? Compare health ODA with education ODA",
            ["health ODA", "education ODA"],
            ["health ODA", "education ODA"],
            id="a-span-stops-at-a-comparison-connective",
        ),
    ],
)
def test_variables_align_to_the_query_words(query, variables, spans):
    """Each variable spans its own words and stops at a word only another variable holds,
    a word it has read already or a comparison connective. `spans` holds the query text
    each variable spans. Spans never overlap."""
    located = locate_variables(query, variables)
    assert [None if span is None else query[span.start : span.end] for span in located] == spans
    ordered = sorted((span.start, span.end) for span in located if span is not None)
    assert all(end <= start for (_, end), (start, _) in itertools.pairwise(ordered))


@pytest.mark.parametrize(
    ("query", "claimed", "read", "unclaimed", "stretches"),
    [
        pytest.param(_COMPARE, ["health aid", "education aid"], {0}, (), (), id="all-claimed"),
        pytest.param(
            _COMPARE,
            ["health aid", "education aid"],
            set(),
            ("compare",),
            ("compare",),
            id="connective-unread",
        ),
        pytest.param(
            "maternal health ODA to Kenya in 2020",
            ["health ODA", "Kenya", "2020"],
            set(),
            ("maternal",),
            ("maternal",),
            id="modifier",
        ),
        pytest.param(
            "Germany attributed climate finance commitments 2022",
            ["climate finance commitments", "Germany", "2022"],
            set(),
            ("attributed",),
            ("attributed",),
            id="a-measure-word-outside-the-variable",
        ),
        pytest.param(
            "aid attributed to donors from Japan, in real terms",
            ["aid", "Japan"],
            set(),
            ("attributed", "donors", "real", "terms"),
            ("attributed to donors", "real terms"),
            id="a-function-word-joins-a-stretch",
        ),
    ],
)
def test_unclaimed_words_are_the_content_words_nothing_claims(
    query, claimed, read, unclaimed, stretches
):
    """A claimed word or a read connective ends a stretch, and a function word joins the
    words around it."""
    read_connectives = frozenset(read)
    assert unclaimed_words(query, claimed=claimed, read_connectives=read_connectives) == unclaimed
    assert (
        unclaimed_stretches(query, claimed=claimed, read_connectives=read_connectives) == stretches
    )


async def _legs_unclaimed(
    query: str, extraction: Extraction, excluded: Exclusion | None
) -> list[tuple[str, ...]]:
    """The `unclaimed` stretches each fan-out leg of `query` receives, the exclusion read
    reporting `excluded`."""
    legs: list[tuple[str, ...]] = []

    async def _extract(query, *, llm):
        return ExtractionResult(extraction=extraction, qualifiers={}), None

    async def _read_exclusions(query, *, llm, sources=None):
        return ExclusionRead(exclusions=[excluded] if excluded else []), None, FixedAgreement(True)

    async def _resolve_variable(variable, **kwargs):
        legs.append(kwargs["unclaimed"])
        return stub_region(variable)

    async def _combiner(regions, **kwargs):
        yield None

    graph = FakeGraph()
    with (
        patch("dfo_apis.search.service.entry.raw_text.extract", _extract),
        patch("dfo_apis.search.service.entry.raw_text.read_exclusions", _read_exclusions),
        patch("dfo_apis.search.service.fanout.resolve_variable", _resolve_variable),
        patch("dfo_apis.search.service.entry.raw_text._stream_combined_regions", _combiner),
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
    return legs


_EXCLUDED = Exclusion(
    phrase="excluding attributed amounts",
    items=[
        ExcludedItem(
            span="attributed amounts", text="attributed amounts", kind="other", publisher=False
        )
    ],
)


@pytest.mark.parametrize(
    ("query", "variables", "excluded", "legs"),
    [
        pytest.param(
            "Germany attributed climate finance commitments 2022",
            ["climate finance commitments"],
            None,
            [("attributed",)],
            id="one-part",
        ),
        pytest.param(
            "Germany climate finance commitments 2022 excluding attributed amounts",
            ["climate finance commitments"],
            _EXCLUDED,
            [()],
            id="an-excluded-word-is-blanked",
        ),
        pytest.param(
            "Germany attributed climate finance commitments and ODA 2022",
            ["climate finance commitments", "ODA"],
            None,
            [(), ()],
            id="two-parts-own-no-stretch",
        ),
    ],
)
def test_a_single_part_receives_the_stretches_no_reader_claims(query, variables, excluded, legs):
    """The part of a single-variable request reads the measure word extraction left outside
    its variable. A stretch the exclusion read leaves out is blanked first, and a stretch of
    a request with two parts has no one owner, so neither part reads it."""
    extraction = Extraction(
        kind="resolution",
        variables=variables,
        entities=[ExtractedEntity(text="Germany", span="Germany")],
        dates=[ExtractedDate(kind="point", start="2022")],
    )

    assert asyncio.run(_legs_unclaimed(query, extraction, excluded)) == legs


class _RecordingScope:
    """A cache scope that misses and records the `separate` marks its lookup keyed on."""

    def __init__(self) -> None:
        self.separate: list[bool] | None = None

    async def lookup_parsed(self, **kwargs):
        self.separate = list(kwargs["separate"])
        return None

    def hold_samples(self, llm):
        return llm

    def note_extraction(self, *agreed) -> None:
        pass

    def note_health(self, *, timed_out: bool, degraded_leg: bool) -> None:
        pass


async def _handle(query: str, variables: list[str], scope: _RecordingScope) -> list[bool]:
    extraction = Extraction(kind="resolution", variables=variables)
    combined: list[bool] = []

    async def _extract(query, *, llm):
        return ExtractionResult(extraction=extraction, qualifiers={}), None

    async def _resolve_variable(variable, **kwargs):
        return stub_region(variable)

    async def _combiner(regions, **kwargs):
        combined.extend(region.separate for region in regions)
        yield None

    graph = FakeGraph()
    with (
        patch("dfo_apis.search.service.entry.raw_text.extract", _extract),
        patch("dfo_apis.search.service.fanout.resolve_variable", _resolve_variable),
        patch("dfo_apis.search.service.entry.raw_text._stream_combined_regions", _combiner),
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
                scope=scope,  # ty: ignore[invalid-argument-type]
            ):
                pass
    return combined


@pytest.mark.parametrize(
    ("query", "variables"),
    [
        (_COMPARE, ["health aid", "education aid"]),
        ("compare health ODA with basic health ODA", ["health ODA", "basic health ODA"]),
        ("health ODA vs. basic health ODA", ["basic health ODA", "health ODA"]),
    ],
)
def test_the_raw_door_carries_the_marks_to_the_legs_and_the_cache_lookup(caplog, query, variables):
    scope = _RecordingScope()
    caplog.set_level(logging.INFO, logger=extraction_prep.__name__)

    legs = asyncio.run(_handle(query, variables, scope))

    assert legs == [True, True]
    assert scope.separate == [True, True]
    assert not [r for r in caplog.records if r.getMessage().startswith("raw_query_coverage")]


def test_the_raw_door_logs_the_words_no_part_claims(caplog):
    caplog.set_level(logging.INFO, logger=extraction_prep.__name__)

    asyncio.run(_handle("maternal health aid and debt", ["health aid", "debt"], _RecordingScope()))

    assert [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("raw_query_coverage")
    ] == ["raw_query_coverage unclaimed=maternal"]


def test_a_marked_variable_keys_layer2_apart_from_the_unmarked_extraction():
    async def _key(separate: list[bool]) -> str | None:
        cache = ResponseCache(max_bytes=10_000_000, max_entry_bytes=10_000_000, ttl_s=60)
        scope = make_scope(cache)
        await scope.lookup_parsed(
            variables=["health aid", "education aid"],
            entities=[],
            dates=[],
            dropped_qualifiers=[],
            variable_qualifiers=[(), ()],
            operations=[(), ()],
            query=_COMPARE,
            entity_roles=(),
            sources=[(), ()],
            query_text=None,
            separate=separate,
        )
        await scope.release()
        return scope._layer2_key

    marked, unmarked = asyncio.run(_key([True, True])), asyncio.run(_key([False, False]))

    assert marked is not None
    assert marked != unmarked
