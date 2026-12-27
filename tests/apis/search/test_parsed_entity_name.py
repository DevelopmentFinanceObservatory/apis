"""A parsed entity's `name` is its identity within the part, and resolution reads its
`text` beside the name as the raw-text door reads a query's words beside an extracted
name (`ParsedEntity.name`).

Every case posts through the composed search app in process over offline doubles."""

from __future__ import annotations

import pytest

from tests.apis.search.test_choice_options import (
    FERTILITY,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DRC = "Democratic Republic of the Congo"
_ROC = "Republic of the Congo"


_KENYA_PART = {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}]}
