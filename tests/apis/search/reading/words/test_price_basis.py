"""Tests which dropped phrases name a price basis."""

from __future__ import annotations

import pytest

from dfo_apis.search.reading.words.unit_text import names_price_basis

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("constant 2022 dollars", True),
        ("in real terms", True),
        ("at current prices", True),
        ("in euros", False),
        ("by sector", False),
    ],
)
def test_names_price_basis(text: str, expected: bool) -> None:
    assert names_price_basis(text) is expected
