"""`project_consumer_fixtures._conversion_equal`: route 7's `currency` and `base_year` pages
against the v1 part's `unit_conversion`, and `route_7_outcome`, which judges each register row
on the route 7 lists it reads."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.models.spec.options import SlotOptions
from dfo_apis.search.models.spec.resolved_facts import ConversionCurrency, UnitConversion
from dfo_apis.search.models.terms.grammar import TimeWindow
from scripts.consumer_equality import ROUTE_7, load_register
from scripts.project_consumer_fixtures import (
    Pair,
    _conversion_equal,
    route_7_lists,
    route_7_outcome,
)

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
    spec=SimpleNamespace(
        resolved=SimpleNamespace(
            unit_conversion=_CONVERSION,
            facets={},
            price_bases=None,
            entity_options=[],
            facet_options=[],
            slot_options=[],
        )
    )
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


@pytest.mark.parametrize(
    ("member", "outcome"),
    [
        pytest.param("UnitConversion.default_base_year", "different", id="conversion-row"),
        pytest.param("ConversionCurrency.code", "different", id="currency-row"),
        pytest.param("EntityOptions.options", "not_evidenced", id="entity-row"),
        pytest.param("FacetOptions.options", "not_evidenced", id="facet-row"),
    ],
)
def test_a_route_7_row_is_judged_on_the_list_it_reads(member: str, outcome: str):
    """A conversion mismatch marks the conversion rows alone: an entity menu, which route 7
    lists through the options door, and a list the v1 part states nothing in are not
    evidenced on the same pair."""
    (row,) = (r for r in load_register() if r["member"] == member)
    assert row["v2_path"] == ROUTE_7
    resolved = {
        "unit_conversion": _v1(default_base_year=2019),
        "entity_options": [{"role": "destination", "options": []}],
    }
    pair = Pair(
        id="p",
        v1={"parts": [{"spec": {"resolved": resolved}}]},
        v2={"parts": [{"dataset": {"id": "spec_x"}}]},
        response=SimpleNamespace(parts=[_PART]),
    )
    assert route_7_outcome(pair, route_7_lists(row)) == outcome


def test_every_route_7_row_reads_a_route_7_list():
    assert all(route_7_lists(r) for r in load_register() if r["v2_path"] == ROUTE_7)


_MENU = {
    "key": {
        "axis": "how",
        "property": {"ref": "crsCooperationModality", "label": "modality"},
        "label": "modality",
    },
    "options": [
        {
            "value": {"ref": {"ref": "ModalityB", "label": "pooled"}, "value_kind": "enum_value"},
            "relation": "root",
            "served_rows": 7,
            "served_rows_exact": True,
        },
        {
            "value": {
                "ref": {"ref": "ModalityB03", "label": "earmarked"},
                "value_kind": "enum_value",
            },
            "relation": "child",
            "parent": "ModalityB",
            "served_rows": 1,
            "served_rows_exact": True,
        },
    ],
    "truncated": False,
    "source": "observed",
}


@pytest.mark.parametrize(
    ("member", "value", "outcome"),
    [
        pytest.param(None, None, "equal", id="as-recorded"),
        pytest.param("served_rows", 8, "different", id="count"),
        pytest.param("served_rows_exact", False, "different", id="exactness"),
        pytest.param("parent", "ModalityC", "different", id="parent"),
    ],
)
def test_a_slot_row_compares_each_option_count_exactness_and_parent(member, value, outcome):
    """The page route 7 serves over the recorded part against the v1 menu, the option's
    id unchanged and one of its other members replaced."""
    (row,) = (r for r in load_register() if r["member"] == "SlotOption.served_rows")
    menu = SlotOptions.model_validate(_MENU)
    part = DefinitePart.model_construct(
        spec=SimpleNamespace(
            resolved=SimpleNamespace(slots=[], slot_options=[menu], facet_options=[])
        )
    )
    stated = copy.deepcopy(_MENU)
    if member is not None:
        stated["options"][1][member] = value
    pair = Pair(
        id="p",
        v1={"parts": [{"spec": {"resolved": {"slot_options": [stated]}}}]},
        v2={"parts": [{"dataset": {"id": "spec_x"}}]},
        response=SimpleNamespace(parts=[part]),
    )
    assert route_7_outcome(pair, route_7_lists(row)) == outcome
