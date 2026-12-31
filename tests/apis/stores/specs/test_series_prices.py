"""Every amount of money the packaged taxonomy serves has its prices stated or declared."""

from __future__ import annotations

import copy
import functools
import re
import tomllib
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.origin_catalogue.tables import series_prices
from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesAmount,
    base_year_not_checked,
    declared_amount,
    declared_digest,
    in_constant_dollars,
    no_one_base_year,
    packaged_series_prices,
    publisher_name,
    without_constant_dollars,
)

# The ends that the World Bank gives the codes of amounts: current and constant, in dollars and in
# local currency. The UN's copies of its series keep them.
_AMOUNT = re.compile(r"_(CD|KD|CN|KN|LCU|USD|PPP|XDC)(_AD)?$")
# Indexes of arms traded, whose titles name no currency.
_INDEXES = {"worldBank/MS_MIL_MPRT_KD", "worldBank/MS_MIL_XPRT_KD"}


def _names(five_tuple: str) -> tuple[str, str, str]:
    population, measure, *_ = five_tuple.split("|")
    return measure, population, five_tuple


def _listed() -> dict[str, Any]:
    return tomllib.loads(packaged_series_prices().read_text("utf-8"))


def test_every_series_named_as_an_amount_is_declared_or_listed_as_no_money():
    no_money = _INDEXES.union(_listed()["not_money"])
    amounts = {
        name: _names(family.five_tuple)
        for family in runtime_rules().working.families
        if family.five_tuple.split("|")[3] not in PRICES_BY_QUALIFIER
        for name in _names(family.five_tuple)[:2]
        if _AMOUNT.search(name)
    }

    assert len(amounts) > 300
    assert {name for name, each in amounts.items() if declared_amount(each) is None} <= no_money
    assert not {name for name in no_money if declared_amount([name])}


def test_the_listed_series_are_served_and_are_declared_once():
    listed = _listed()
    every = [series for each in listed["amounts"] for series in each["series"]]
    every += listed["not_money"]
    served = {
        name for family in runtime_rules().working.families for name in _names(family.five_tuple)
    }
    # A variable of the World Health Organization with no breakdown has its population type's code.
    served |= {name.replace("WHO_", "who/", 1) for name in served if name.startswith("WHO_")}

    assert len(every) == len(set(every))
    assert served.issuperset(every)


def test_every_series_has_a_currency_that_its_source_states():
    listed = {series for each in _listed()["amounts"] for series in each["series"]}
    declared = listed | set(load_registry().series_declarations())

    unknown = {
        name for name in declared if (at := declared_amount([name])) and at.currency == "not_known"
    }

    # The variables of a family's five-tuple state their currencies in their units.
    assert not {name for name in unknown if "|" not in name}


_WDI = "World Development Indicators"


@pytest.mark.parametrize(
    ("name", "amount"),
    [
        ("worldBank/NY_GDP_MKTP_KD", SeriesAmount("USD", "constant", _WDI, 2015)),
        ("worldBank/NE_EXP_GNFS_KD", SeriesAmount("USD", "constant", _WDI, 2015)),
        # Aid is kept at another base year than output.
        ("worldBank/DT_ODA_ODAT_KD", SeriesAmount("USD", "constant", "World Bank aid", 2023)),
        ("worldBank/NY_GDP_MKTP_CD", SeriesAmount("USD", "current")),
        ("worldBank/NY_GDP_MKTP_CN", SeriesAmount("local", "current", _WDI)),
        ("worldBank/NY_GDP_MKTP_KN", SeriesAmount("local", "constant", _WDI)),
        ("worldBank/NY_GDP_MKTP_PP_CD", SeriesAmount("international", "current", _WDI)),
        # A series that the World Bank's list of its indicators does not have.
        ("worldBank/EA_PRD_AGRI_KD", SeriesAmount("USD", "constant")),
        ("undata/unido/SERIES-NA_CUD", SeriesAmount("USD", "current")),
        ("undata/ilo/SERIES-EAR_EMTA_NB_LCU", SeriesAmount("local", "not_known")),
        ("undata/sdg/SERIES-GF_COM_PPPI_KD", SeriesAmount("USD", "constant")),
        ("who/GHED_CHE_pc_US_SHA2011", SeriesAmount("USD", "not_known")),
        ("who/GDO_q18x2x1_1", SeriesAmount("local", "not_known")),
        # A growth rate, for which the registry declares the prices of the output.
        ("undata/sdg/SERIES-NY_GDP_PCAP", None),
        ("undata/ilo/SERIES-GDP_211P_NB", SeriesAmount("international", "not_known")),
        ("worldBank/HF_UHC_NOP1_CG", SeriesAmount("international", "not_known")),
        ("worldBank/HF_UHC_NOP1_ZS", None),
        ("worldBank/NY_GDP_MKTP_KD_ZG", None),
        ("worldBank/PA_NUS_FCRF", None),
    ],
)
def test_a_series_is_declared_as_its_publisher_states_it(name, amount):
    assert declared_amount([name]) == amount


@pytest.mark.parametrize(
    ("series", "in_local"),
    [
        ("NY_GDP_MKTP_KN", True),
        ("NY_GDP_MKTP_CN", False),
        ("NY_GDP_MKTP_KD", False),
        ("NY_GDP_MKTP_PP_KD", False),
    ],
)
def test_places_with_no_one_base_year_are_of_constant_local_currency_alone(series, in_local):
    amount = declared_amount([f"worldBank/{series}"])
    assert amount is not None
    apart, unsure = no_one_base_year(amount), base_year_not_checked([f"worldBank/{series}"])

    assert ({"country/JAM", "country/USA"} <= apart) is in_local
    assert ("country/AFG" in unsure) is in_local
    # Its output equals its pair at current prices in the base year of the country.
    assert "country/VEN" not in unsure
    assert (bool(apart), bool(unsure)) == (in_local, in_local)
    assert not apart & unsure and "country/KEN" not in apart | unsure


def test_a_series_with_no_value_in_the_base_year_of_a_place_is_not_checked_there():
    assert "country/VEN" in base_year_not_checked(["worldBank/NV_AGR_TOTL_KN"])
    assert base_year_not_checked(["Count_Person"]) == frozenset()


def test_a_series_in_constant_dollars_is_not_named_where_it_has_no_values():
    assert "country/PNG" in without_constant_dollars("worldBank/NE_EXP_GNFS_KD")
    assert "country/JAM" not in without_constant_dollars("worldBank/NE_EXP_GNFS_KD")
    assert not without_constant_dollars("worldBank/NY_GDP_MKTP_KD")


def test_each_series_in_constant_dollars_is_served_at_one_base_year():
    for series, dollars in _listed()["in_constant_dollars"].items():
        assert declared_amount([series]) == SeriesAmount("local", "constant", _WDI)
        assert declared_amount([dollars]) == SeriesAmount("USD", "constant", _WDI, 2015)
        assert in_constant_dollars(series) == dollars


def test_a_misnamed_series_has_the_name_that_states_the_base_year_of_its_amounts():
    misnamed = _listed()["misnamed"]

    assert len({each["series"] for each in misnamed}) == len(misnamed) == 11
    for each in misnamed:
        assert publisher_name(each["series"]) == each["name"]
        if each["series"] == "undata/sdg/SI_POV_DAY1":
            # A poverty rate has no base year of its own, and its name states that of its line.
            assert "$" in each["name"] and "$" not in each["name_in_graph"]
            continue
        amount = declared_amount([each["series"]])
        assert amount is not None
        assert f"constant {amount.base_year} " in each["name"]
        assert f"constant {amount.base_year} " not in each["name_in_graph"]
    assert publisher_name("worldBank/NY_GDP_MKTP_CD") is None


def _of(rows: list[dict[str, Any]], series: str) -> dict[str, Any]:
    return next(each for each in rows if series in each["series"])


_EDITS: dict[str, tuple[Callable[[Any], object], set[str]]] = {
    # An edit of each section of the file, and those of `_WATCHED` that it concerns.
    "not_money": (lambda held: held.append("worldBank/SP_POP_TOTL"), {"worldBank/SP_POP_TOTL"}),
    "exchange_rates": (
        lambda held: held.update({"worldBank/PA_NUS_FCRF": "international"}),
        {"worldBank/PA_NUS_FCRF"},
    ),
    "in_current_dollars": (
        lambda held: held.pop("worldBank/NV_IND_MANF_KD"),
        {"worldBank/NV_IND_MANF_KD"},
    ),
    "in_constant_dollars": (
        lambda held: held.update({"worldBank/NY_GDP_MKTP_KN": "worldBank/OTHER"}),
        {"worldBank/NY_GDP_MKTP_KN"},
    ),
    "amounts": (
        lambda held: held.append(
            {"currency": "USD", "prices": "current", "series": ["worldBank/SP_POP_TOTL"]}
        ),
        {"worldBank/SP_POP_TOTL"},
    ),
    "misnamed": (
        lambda held: _of(held, "worldBank/DC_ODA_TOTL_KD").update(name="Other"),
        {"worldBank/DC_ODA_TOTL_KD"},
    ),
    "known_wrong": (
        lambda held: _of(held, "worldBank/NV_IND_MANF_KD")["years"].update({"country/KEN": [2016]}),
        {"worldBank/NV_IND_MANF_KD"},
    ),
    "shared_currencies": (
        lambda held: held["World Development Indicators"]["CurrencyEUR"].popitem(),
        {"worldBank/NY_GDP_MKTP_CN", "provenance/IMFWorldEconomicOutlook"},
    ),
    "local_base_years": (
        lambda held: held["World Development Indicators"].pop("country/AFG"),
        {"worldBank/NY_GDP_MKTP_KN"},
    ),
}
_WATCHED = set[str]().union(*(concerned for _, concerned in _EDITS.values()))


def test_an_edit_of_the_file_changes_the_digest_of_the_series_it_concerns_alone(monkeypatch):
    listed = _listed()
    assert _EDITS.keys() == listed.keys()
    before = {each: declared_digest([each]) for each in _WATCHED}
    assert declared_digest(["worldBank/SP_POP_TOTL", ""]) == ""

    for section, (edit, concerned) in _EDITS.items():
        edited = copy.deepcopy(listed)
        edit(edited[section])
        with monkeypatch.context() as patch:
            patch.setattr(series_prices, "_listed", lambda edited=edited: edited)
            for name in ("_series_amounts", "_entries", "euro_since"):
                cached = getattr(series_prices, name)
                patch.setattr(series_prices, name, functools.cache(cached.__wrapped__))
            changed = {each for each in _WATCHED if declared_digest([each]) != before[each]}
        assert changed == concerned, section


def test_the_digest_has_what_the_registry_declares_and_excludes(monkeypatch):
    registry = load_registry()
    [series, *_] = (
        name for name, each in registry.series_declarations().items() if each.measurement_qualifier
    )
    [excluded, *_] = registry.excluded_series()
    assert declared_digest([series]) and declared_digest([excluded])
    before = [declared_digest([each]) for each in (series, excluded)]
    bare = SimpleNamespace(series_declarations=dict, excluded_series=dict)
    monkeypatch.setattr(series_prices, "load_registry", lambda: bare)
    for name in ("_series_amounts", "_entries", "euro_since"):
        cached = getattr(series_prices, name)
        monkeypatch.setattr(series_prices, name, functools.cache(cached.__wrapped__))

    after = [declared_digest([each]) for each in (series, excluded)]

    assert all(old != new for old, new in zip(before, after, strict=True))
