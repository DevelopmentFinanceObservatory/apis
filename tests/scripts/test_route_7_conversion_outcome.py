"""`project_consumer_fixtures._conversion_equal`: route 7's `currency` and `base_year` pages
against the v1 part's `unit_conversion`."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.models.spec.resolved_facts import ConversionCurrency, UnitConversion
from dfo_apis.search.models.terms.grammar import TimeWindow
from scripts.project_consumer_fixtures import _conversion_equal

_CONVERSION = UnitConversion(
    currencies=[
        ConversionCurrency(
            code="EUR",
            noun="euros",
            current_years=TimeWindow(start_year=2015, end_year=2022),
            constant_years=TimeWindow(start_year=2016, end_year=2022),
            base_year_min=2019,
            base_year_max=2021,
        ),
        ConversionCurrency(
            code="GTQ",
            noun="Guatemalan quetzales",
            current_years=TimeWindow(start_year=2015, end_year=2022),
            constant_years=None,
            base_year_min=None,
            base_year_max=None,
        ),
    ],
    default_base_year=2020,
    role_currencies={"destination": "GTQ"},
)
_PART = DefinitePart.model_construct(
    spec=SimpleNamespace(resolved=SimpleNamespace(unit_conversion=_CONVERSION))
)


def _v1(**changes: Any) -> dict[str, Any]:
    """The v1 wire form of `_CONVERSION`, its first currency's members replaced by `changes`
    (`default_base_year` and `role_currencies` replace the conversion's own)."""
    v1 = copy.deepcopy(_CONVERSION.model_dump(mode="json"))
    for key in ("default_base_year", "role_currencies"):
        if key in changes:
            v1[key] = changes.pop(key)
    v1["currencies"][0] |= changes
    return v1


def test_the_pages_state_the_conversion_the_part_states():
    assert _conversion_equal(_PART, _v1())


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"code": "CHF"}, id="code"),
        pytest.param({"noun": "Euro"}, id="noun"),
        pytest.param({"current_years": {"start_year": 2014, "end_year": 2022}}, id="current"),
        pytest.param({"constant_years": {"start_year": 2017, "end_year": 2022}}, id="constant"),
        pytest.param({"base_year_min": 2018}, id="base-year-min"),
        pytest.param({"base_year_max": 2022}, id="base-year-max"),
        pytest.param({"default_base_year": 2019}, id="default-base-year"),
        pytest.param({"role_currencies": {}}, id="role-currencies"),
    ],
)
def test_a_member_the_pages_do_not_state_is_different(changes: dict[str, Any]):
    assert not _conversion_equal(_PART, _v1(**changes))
