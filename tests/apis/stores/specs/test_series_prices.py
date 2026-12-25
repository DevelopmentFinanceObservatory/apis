"""Every amount of money the packaged taxonomy serves has its prices stated or declared."""

from __future__ import annotations

import re
import tomllib

import pytest

from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    declared_prices,
    packaged_series_prices,
)

# The ends that the World Bank gives the codes of amounts: current and constant, in dollars and in
# local currency. The UN's copies of its series keep them.
_AMOUNT = re.compile(r"_(CD|KD|CN|KN|LCU|USD|XDC)(_AD)?$")
_NO_AMOUNT = {
    "worldBank/EG_EGY_PRIM_PP_KD",  # Energy for each dollar of output.
    "worldBank/MS_MIL_MPRT_KD",  # An index of arms traded.
    "worldBank/MS_MIL_XPRT_KD",
    "undata/sdg/SERIES-NV_IND_MANF_CD",  # A share of output.
}


def _names(five_tuple: str) -> tuple[str, str, str]:
    population, measure, *_ = five_tuple.split("|")
    return measure, population, five_tuple


def test_every_series_named_as_an_amount_has_its_prices_or_is_listed_as_not_known():
    amounts = {
        name: _names(family.five_tuple)
        for family in runtime_rules().working.families
        if family.five_tuple.split("|")[3] not in PRICES_BY_QUALIFIER
        for name in _names(family.five_tuple)[:2]
        if _AMOUNT.search(name)
    }

    assert len(amounts) > 300
    assert {name for name, each in amounts.items() if declared_prices(each) is None} == _NO_AMOUNT


def test_the_listed_series_are_served_and_have_one_price():
    listed = tomllib.loads(packaged_series_prices().read_text("utf-8"))
    every = [series for each in listed.values() for series in each]
    served = {
        name for family in runtime_rules().working.families for name in _names(family.five_tuple)
    }

    assert len(every) == len(set(every))
    assert served.issuperset(every)


@pytest.mark.parametrize(
    ("name", "prices"),
    [
        ("worldBank/NY_GDP_MKTP_KD", "constant"),
        ("worldBank/NY_GDP_MKTP_CD", "current"),
        ("worldBank/NY_GDP_MKTP_CN", "current"),
        ("undata/unido/SERIES-NA_CUD", "current"),
        # The registry alone declares this one.
        ("undata/sdg/SERIES-GF_COM_PPPI_KD", "constant"),
        ("worldBank/OECD_TSAL_1_E0", "not_known"),
        ("worldBank/NY_GDP_MKTP_KD_ZG", None),
        ("worldBank/SP_POP_TOTL", None),
    ],
)
def test_the_prices_of_a_series_are_those_its_publisher_states(name, prices):
    assert declared_prices([name]) == prices
