"""`project_consumer_fixtures._conversion_equal`: route 7's `currency` and `base_year` pages
against the v1 part's `unit_conversion`, and `route_7_outcome`, which judges each register row
on the route 7 lists it reads against the pages the replay read from route 7."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.search.models.response import DefinitePart
from dfo_apis.search.models.spec.options import SlotOptions
from dfo_apis.search.models.spec.resolved_facts import ConversionCurrency, UnitConversion
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.v2.answer.edits import public_of
from dfo_apis.v2.edit_checks import unchecked
from dfo_apis.v2.options import role_items
from scripts.consumer_equality import ROUTE_7, load_register
from scripts.project_consumer_fixtures import (
    Pair,
    _conversion_equal,
    route_7_calls,
    route_7_lists,
    route_7_outcome,
)

_CONVERSION = UnitConversion(
    currencies=[
        ConversionCurrency(
            code="EUR",
            noun="euros",
            current_years=TimeWindow(start_year=2015, end_year=2022),
            current_shown=TimeWindow(start_year=2015, end_year=2022),
            constant_years=TimeWindow(start_year=2016, end_year=2022),
            constant_shown=TimeWindow(start_year=2016, end_year=2022),
            base_year_min=2019,
            base_year_max=2021,
            base_years=[2019, 2020, 2021],
        ),
        ConversionCurrency(
            code="GTQ",
            noun="Guatemalan quetzales",
            current_years=TimeWindow(start_year=2015, end_year=2022),
            current_shown=TimeWindow(start_year=2015, end_year=2022),
            constant_years=None,
            base_year_min=None,
            base_year_max=None,
        ),
    ],
    default_base_year=2020,
    role_currencies={"destination": "GTQ"},
)
_IDENTITY = json.loads(
    (
        Path(__file__).resolve().parents[2] / "contract/client/scenarios/answer-definite-fetch.json"
    ).read_bytes()
)["exchanges"][0]["response"]["json"]["parts"][0]["spec"]["definition"]["identity"]
_DEFINITION = SimpleNamespace(identity=BaseIdentity.model_validate(_IDENTITY))
_TRACE = SimpleNamespace(resolved_sources=[])
_PART = DefinitePart.model_construct(
    spec=SimpleNamespace(
        definition=_DEFINITION,
        resolved=SimpleNamespace(
            scope=None,
            served_variables=None,
            unit_conversion=_CONVERSION,
            facets={},
            price_bases=None,
            entity_options=[],
            facet_options=[],
            slot_options=[],
            slots=[],
            trace=_TRACE,
        ),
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


_BASE = public_of(_IDENTITY) | {"unit": {"currency": "EUR", "prices": "current"}}
"""The public definition of a dataset that states current euros."""


def _served(part: Any, *, base: Any = None) -> Any:
    """The items route 7 serves for a role of the dataset whose described part is `part` and
    whose public definition is `base`."""

    def items(role: str, currency: str | None = None) -> list[dict[str, Any]]:
        with unchecked():
            return role_items(part, role, base_id="spec_x", base=base, currency=currency)

    return items


def _pages(part: Any, v1: dict[str, Any], v2: dict[str, Any]) -> list[dict[str, Any]]:
    """Route 7's `200` page for every read the replay makes on the pair, served over
    `part`."""
    return [
        {
            "part": call.part,
            "role": call.role,
            "currency": call.currency,
            "status": 200,
            "items": _served(part)(call.role, call.currency),
            "partial": False,
        }
        for call in route_7_calls(v1, v2)
    ]


def _edit(page: str, code: str, **edit: Any) -> Any:
    """Replace on `code` the edit at `current` or `constant` prices, or that of its first base
    year, by `edit`, or drop it when `edit` is empty."""

    def change(role: str, currency: str | None, items: list[dict[str, Any]]) -> None:
        if role == "base_year" and page == role and currency == code:
            offers, prices = items[0]["edits"], "constant"
        elif role == "currency" and page != "base_year":
            offers, prices = next(i for i in items if i["id"] == code)["edits"], page
        else:
            return
        offer = next(offer for offer in offers if offer["prices"] == prices)
        if edit:
            offer["edit"] = edit
        else:
            offers.remove(offer)

    return change


@pytest.mark.parametrize(
    ("change", "equal"),
    [
        pytest.param(None, True, id="as-served"),
        pytest.param(_edit("constant", "EUR"), False, id="offer-without-its-edit"),
        pytest.param(_edit("base_year", "EUR"), False, id="base-year-without-its-edit"),
        pytest.param(
            _edit(
                "current",
                "GTQ",
                base="spec_x",
                set={"unit": {"currency": "EUR", "prices": "constant", "base_year": 2020}},
            ),
            False,
            id="edit-to-another-unit",
        ),
        pytest.param(
            _edit(
                "current",
                "GTQ",
                base="spec_y",
                set={"unit": {"currency": "GTQ", "prices": "current"}},
            ),
            False,
            id="edit-of-another-dataset",
        ),
    ],
)
def test_the_pages_state_the_conversion_and_the_edit_to_each_unit(change, equal):
    """The dataset states current euros, so that offer alone has no edit."""
    served = _served(_PART, base=_BASE)

    def items(role: str, currency: str | None = None) -> list[dict[str, Any]]:
        page = copy.deepcopy(served(role, currency))
        if change is not None:
            change(role, currency, page)
        return page

    assert [offer["prices"] for offer in served("currency")[0]["edits"]] == ["constant"]
    assert _conversion_equal(_v1(), items, dataset="spec_x", base=_BASE) is equal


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
    assert not _conversion_equal(_v1(**changes), _served(_PART), dataset="spec_x", base=None)


@pytest.mark.parametrize(
    ("member", "outcome"),
    [
        pytest.param("UnitConversion.default_base_year", "different", id="conversion-row"),
        pytest.param("ConversionCurrency.code", "different", id="currency-row"),
        pytest.param("EntityOptions.options", "equal", id="entity-row"),
        pytest.param("FacetOptions.options", "not_evidenced", id="facet-row"),
    ],
)
def test_a_route_7_row_is_judged_on_the_list_it_reads(member: str, outcome: str):
    """A conversion mismatch marks the conversion rows alone: the entity menu, whose page
    lists what it lists, is equal, and a list the v1 part states nothing in is not evidenced
    on the same pair."""
    (row,) = (r for r in load_register() if r["member"] == member)
    assert row["v2_path"] == ROUTE_7
    resolved = {
        "unit_conversion": _v1(default_base_year=2019),
        "entity_options": [{"role": "destination", "options": []}],
    }
    v1 = {"parts": [{"spec": {"resolved": resolved}}]}
    v2 = {"parts": [{"dataset": {"id": "spec_x"}}]}
    served = _served(_PART)
    pages = [
        {
            "part": 0,
            "role": "recipient",
            "currency": None,
            "status": 200,
            "items": [],
            "partial": False,
        },
        {"part": 0, "role": "currency", "currency": None, "status": 200, "partial": False},
        {"part": 0, "role": "base_year", "currency": "EUR", "status": 200, "partial": False},
        {"part": 0, "role": "base_year", "currency": "GTQ", "status": 200, "partial": False},
    ]
    for page in pages[1:]:
        page["items"] = served(page["role"], page["currency"])
    pair = Pair(id="p", v1=v1, v2=v2, response=None, route_7=pages)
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


def _slot_part(menu: dict[str, Any]) -> Any:
    return DefinitePart.model_construct(
        spec=SimpleNamespace(
            definition=_DEFINITION,
            resolved=SimpleNamespace(
                scope=None,
                served_variables=None,
                slots=[],
                slot_options=[SlotOptions.model_validate(menu)],
                facet_options=[],
                trace=_TRACE,
            ),
        )
    )


def _slot_pair(stated: dict[str, Any], served: dict[str, Any]) -> Pair:
    """The pair whose v1 part states the menu `stated`, with route 7's page for its slot
    served over a part whose menu is `served`."""
    v1 = {"parts": [{"spec": {"resolved": {"slot_options": [stated]}}}]}
    v2 = {"parts": [{"dataset": {"id": "spec_x"}}]}
    return Pair(id="p", v1=v1, v2=v2, response=None, route_7=_pages(_slot_part(served), v1, v2))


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
    """The page route 7 serves against the v1 menu, the option's id unchanged and one of
    its other members replaced."""
    (row,) = (r for r in load_register() if r["member"] == "SlotOption.served_rows")
    stated = copy.deepcopy(_MENU)
    if member is not None:
        stated["options"][1][member] = value
    assert route_7_outcome(_slot_pair(stated, _MENU), route_7_lists(row)) == outcome


def test_a_slot_row_differs_where_route_7_lists_other_codes_than_the_v1_part():
    """Route 7 re-describes the stored dataset: where its page lists another code than the
    menu the v1 part states, the slot rows differ, though the v1 part's own menu restates
    itself."""
    served = copy.deepcopy(_MENU)
    served["options"][1]["value"]["ref"] = {"ref": "ModalityB04", "label": "basket"}
    for member in ("SlotOption.value", "SlotOption.served_rows"):
        (row,) = (r for r in load_register() if r["member"] == member)
        assert route_7_outcome(_slot_pair(_MENU, served), route_7_lists(row)) == "different"
        assert route_7_outcome(_slot_pair(_MENU, _MENU), route_7_lists(row)) == "equal"


@pytest.mark.parametrize(
    "pages",
    [
        pytest.param([], id="no-page"),
        pytest.param(
            [
                {
                    "part": 0,
                    "role": "crsCooperationModality",
                    "currency": None,
                    "status": 400,
                    "code": "request_invalid",
                }
            ],
            id="problem",
        ),
    ],
)
def test_a_menu_route_7_serves_no_page_for_differs(pages):
    (row,) = (r for r in load_register() if r["member"] == "SlotOption.value")
    pair = _slot_pair(_MENU, _MENU)
    pair = Pair(id="p", v1=pair.v1, v2=pair.v2, response=None, route_7=pages)
    assert route_7_outcome(pair, route_7_lists(row)) == "different"


def test_a_projected_pair_reads_no_route_7_and_evidences_no_route_7_row():
    pair = _slot_pair(_MENU, _MENU)
    pair = Pair(id="p", v1=pair.v1, v2=pair.v2, response=None)
    (row,) = (r for r in load_register() if r["member"] == "SlotOption.value")
    assert route_7_outcome(pair, route_7_lists(row)) == "not_evidenced"


def _entity(ref: str, label: str, *, has_data: bool = True) -> dict[str, Any]:
    window = {"start_year": 2015, "end_year": 2022}
    return {
        "value": {"ref": {"ref": ref, "label": label}, "value_kind": "entity"},
        "coverage": {"has_data": has_data, "window": window if has_data else None},
    }


_RECIPIENTS = {
    "role": "destination",
    "entity_ref": "country/KEN",
    "options": [
        _entity("country/KEN", "Kenya"),
        _entity("country/UGA", "Uganda"),
        _entity("country/SSD", "South Sudan", has_data=False),
    ],
    "truncated": False,
    "source": "observed",
}


def _entity_item(ref: str, label: str) -> dict[str, Any]:
    return {
        "id": ref,
        "label": label,
        "coverage": {"from": 2015, "to": 2022},
        "edits": [
            {
                "label": edit_label,
                "change": change,
                "edit": {"base": "spec_x", "set": {"roles": {"recipient": members}}},
            }
            for edit_label, change, members in (
                (label, "set", [ref]),
                (f"Add {label}", "add", ["country/GHA", ref]),
            )
        ],
    }


@pytest.mark.parametrize(
    ("items", "outcome"),
    [
        pytest.param(
            [_entity_item("country/KEN", "Kenya"), _entity_item("country/UGA", "Uganda")],
            "equal",
            id="options-with-data",
        ),
        pytest.param([_entity_item("country/KEN", "Kenya")], "different", id="option-missing"),
        pytest.param(
            [_entity_item("country/UGA", "Uganda"), _entity_item("country/KEN", "Kenya")],
            "different",
            id="order",
        ),
    ],
)
def test_an_entity_row_is_judged_against_route_7s_page_for_its_role(items, outcome):
    """The v1 recipient menu against route 7's `role=recipient` page: the options with data,
    in order, each with its id, label and coverage; route 7 lists no option without data."""
    scenario = (
        Path(__file__).resolve().parents[2] / "contract/client/scenarios/answer-definite-fetch.json"
    )
    spec = json.loads(scenario.read_bytes())["exchanges"][0]["response"]["json"]["parts"][0]["spec"]
    spec["definition"]["identity"]["entities"]["destination"] = ["country/GHA"]
    spec["resolved"] = {"entity_options": [_RECIPIENTS]}
    v1 = {"parts": [{"spec": spec}]}
    v2 = {"parts": [{"dataset": {"id": "spec_x"}}]}
    page = {
        "part": 0,
        "role": "recipient",
        "currency": None,
        "status": 200,
        "items": items,
        "partial": False,
    }
    pair = Pair(id="p", v1=v1, v2=v2, response=None, route_7=[page])
    assert [(c.role, c.dataset) for c in route_7_calls(v1, v2)] == [("recipient", "spec_x")]
    for row in load_register():
        if row["v2_path"] == ROUTE_7 and route_7_lists(row) == {"entity"}:
            assert route_7_outcome(pair, route_7_lists(row)) == outcome, row["member"]
