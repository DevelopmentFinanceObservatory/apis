"""A relative date the raw-text extraction cannot read leaves the request dateless and
says so with `time_text_not_parsed`, as the parsed door does."""

from __future__ import annotations

import pytest

from dfo_apis.search.reading.model_reads.extract import _EXTRACTION_SYSTEM_PROMPT, Extraction
from dfo_apis.search.reading.words.time_bind import TIME_TEXT_NOT_PARSED
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.fixtures import FakeGraph, FakeLLM
from tests.fixtures.keys import fixture_key

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_an_unread_relative_date_reaches_the_envelope_as_a_warning():
    query = "aid to Brazil over the last 0 years"
    llm = FakeLLM(
        responses={
            fixture_key(Extraction, _EXTRACTION_SYSTEM_PROMPT, query): {
                "kind": "resolution",
                "variables": ["aid"],
                "entities": [{"text": "Brazil", "span": "Brazil"}],
                "dates": [{"kind": "range", "relative": "over the last 0 years"}],
            }
        }
    )
    graph = FakeGraph(detect={}, resolve={"Brazil": "country/BRA"})
    result = offline_resolve(make_request(query), graph=graph, llm=llm)
    assert TIME_TEXT_NOT_PARSED in [w.code for w in result.diagnostics.warnings]
