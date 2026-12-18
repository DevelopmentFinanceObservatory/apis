"""A catalogue question naming two countries answers with no `scope.place`."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.response import CatalogueAnswer
from tests.apis.search.test_dispositions import (
    ReadingOnlyLLM,
    StubResolver,
    raw_text_events,
    reading,
    response_of,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_a_catalogue_question_naming_two_countries_has_no_place():
    llm = ReadingOnlyLLM(reading("catalogue", entities=["Kenya", "Uganda"]))

    response = response_of(
        raw_text_events("What data do you have on Kenya and Uganda?", llm, StubResolver())
    )

    assert isinstance(response, CatalogueAnswer)
    assert response.scope.place is None
