"""A new unit warning replaces the corresponding stored warning."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.wire.warnings import with_rebuilt_warnings


@pytest.mark.parametrize("code", ["unit_not_as_stated", "unit_conversion_unavailable"])
def test_a_rebuilt_unit_warning_takes_the_place_of_one_stored_under_either_code(code):
    other = {"code": "empty_result", "message": "No rows."}
    rebuilt = {"code": "unit_not_as_stated", "message": "In another unit."}

    stored = [{"code": code, "message": "As before."}, other]

    assert with_rebuilt_warnings(stored, [rebuilt]) == [rebuilt, other]
